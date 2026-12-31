//! Training with the CUDA step. The losses stay close to the interpreter's
//! and the C step's, two runs give the same bits, resuming continues a run
//! exactly, and steps with dropout, steps that accumulate gradients, steps
//! that recompute and steps that store activations in bf16 or f16 or
//! optimizer state in int8 train as they do in C.
//!
//! Without a GPU the step is compiled as C, which runs the threads of
//! every kernel one after another on the CPU. With `FRUGL_CUDA_NVCC=1` it
//! is built with `nvcc` and runs on the GPU. Tests pass with a note when
//! there is no `cc`, unless `FRUGL_REQUIRE_TOOLS=1` is set.

use crate::lora::of_three_values;
use crate::small::portable;
use crate::tools::{have_cc, largest};
use frugl_interp::Env;
use frugl_ir::DType;
use frugl_plan::{Allow, FitError};
use frugl_sched::Target;
use frugl_train::{
    Batch, Device, Draw, Feed, Kv, Log, Lora, NewOptions, Rng, Run, RunOptions, Sampler, Sampling,
    Saved, SavedData, TokenSampling, Trainer, Weights, hf_program,
};
use std::sync::Arc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const SHAKESPEARE: &str = include_str!("../../../examples/shakespeare/shakespeare.frugl");
const GPT_3M: &str = include_str!("../../../bench/gpt_3m.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// One layer, 16 channels and smaller batches, as in train.rs.
const SIZES: [(&str, &str); 4] = [
    ("const C = 32;", "const C = 16;"),
    ("const L = 2; ", "const L = 1; "),
    ("const B = 8; ", "const B = 4; "),
    ("const T = 16;", "const T = 8;"),
];

/// Dropout where GPT-2 has it, as in dropout.rs.
const DROPOUT: [(&str, &str); 4] = [
    (
        "var x = m.wte[idx] + m.wpe[0:T];",
        "var x = dropout(m.wte[idx] + m.wpe[0:T], 0.1);",
    ),
    (
        "let p = softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1);",
        "let p = dropout(softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1), 0.1);",
    ),
    (
        "m.attn_w[l], m.attn_b[l]);",
        "m.attn_w[l], m.attn_b[l]).dropout(0.1);",
    ),
    (
        "m.proj_w[l], m.proj_b[l]);",
        "m.proj_w[l], m.proj_b[l]).dropout(0.1);",
    ),
];

/// True if the tests build with `nvcc` and run on the GPU.
fn on_gpu() -> bool {
    std::env::var_os("FRUGL_CUDA_NVCC").is_some_and(|v| v == "1")
}

fn device() -> Device {
    if on_gpu() {
        Device::Cuda
    } else {
        Device::CudaEmulated
    }
}

/// `src` with `edits`, trained on the nursery rhymes with the given
/// storage `allow`.
fn trainer(src: &str, edits: &[(&str, &str)], allow: Allow) -> Trainer {
    let mut src = src.to_string();
    for &(from, to) in edits {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src).unwrap();
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    t.allow = allow;
    t
}

fn tiny(allow: Allow) -> Trainer {
    trainer(TINY, &[], allow)
}

fn small() -> Trainer {
    trainer(TINY, &SIZES, Allow::default())
}

/// `t` for runs that write no text, whose models take long to compile.
fn mute(mut t: Trainer) -> Trainer {
    t.write_no_text();
    t
}

/// `t` with a KV cache stored as `cache` and a prefill that reads `chunk`
/// tokens at once, or as many as `t` reads.
fn cached(mut t: Trainer, chunk: Option<usize>, cache: DType) -> Trainer {
    let logits = t.fwd.outputs.iter().find(|o| o.name == "logits");
    let chunk = chunk.unwrap_or(t.kv.as_ref().unwrap().chunk);
    t.kv = Ok(Kv::new(&t.fwd, logits.unwrap().node, chunk, cache).unwrap());
    t
}

/// The dtypes of a KV cache: f32, and f16 as `frugl serve` keeps it on a
/// GPU. C stores an f16 cache too, so its values are the reference.
const CACHES: [DType; 2] = [DType::F32, DType::F16];

/// The largest error of a logit of the CUDA models against C's with a KV
/// cache stored as `cache`: `tol` for one in f32 that runs as C. A value
/// about halfway between two f16 values is rounded to the other one if its
/// last bit in f32 differs, as it does where the sums of a kernel are added
/// in another order. C's logits with Accelerate and with the portable GEMM
/// differ by 3e-5 with an f16 cache and by 7e-7 with one in f32.
fn limit(cache: DType, tol: f64) -> f64 {
    match cache {
        _ if on_gpu() => 1e-3,
        DType::F16 => 5e-4,
        _ => tol,
    }
}

/// The largest error of the logits, relative to the largest one, after a
/// prefill whose matmuls round their input and the weights to f16. The
/// mixture of experts comes within 9.1e-3 with q8 weights and 3.9e-3 with
/// bf16 and q4, on a T4 and as C, and within 5.1e-5 without the rounding.
const ROUNDED: f64 = 2e-2;

fn native(t: &Trainer, o: &RunOptions, device: Device) -> (Vec<Log>, Run<f32>) {
    let c = t.build_native(&portable(), device, || {}).unwrap();
    let mut logs = Vec::new();
    let run = t.run_c(&c, o.clone(), |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

fn cuda(t: &Trainer, o: &RunOptions) -> (Vec<Log>, Run<f32>) {
    native(t, o, device())
}

fn c_step(t: &Trainer, o: &RunOptions) -> Vec<Log> {
    native(t, o, Device::Cpu).0
}

fn same(a: &(Vec<Log>, Run<f32>), b: &(Vec<Log>, Run<f32>)) {
    assert_eq!(a.0, b.0);
    assert_eq!(a.1.env.params, b.1.env.params);
    assert_eq!(a.1.env.states, b.1.env.states);
}

/// Requires every training and evaluation loss of `got` within `tol` of
/// `want`, relative to it, and returns the largest such error.
fn close(what: &str, got: &[Log], want: &[Log], tol: f64) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0f64;
    for (g, w) in got.iter().zip(want) {
        let pairs = [(Some(g.loss), Some(w.loss)), (g.val, w.val)];
        for (gv, wv) in pairs.into_iter().filter_map(|(g, w)| Some((g?, w?))) {
            let e = (gv - wv).abs() / wv.abs();
            assert!(e < tol, "{what} step {}: CUDA {gv}, reference {wv}", g.step);
            worst = worst.max(e);
        }
        assert_eq!(g.val.is_some(), w.val.is_some());
    }
    worst
}

/// `got` of a run on `from` has the losses of the interpreter, and not just those of
/// another run that reads its weights with the same kernels.
fn close_to_interpreter(t: &Trainer, o: RunOptions, got: &[Log]) {
    let mut want = Vec::new();
    t.run::<f32>(o, |l| want.push(l.clone())).unwrap();
    close("against the interpreter", got, &want, 1e-4);
}

/// The losses of the tiny example stay close to the interpreter's and the
/// C step's, with evaluations, and two runs give the same bits.
#[test]
fn tiny_is_close_to_the_interpreter_and_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = mute(tiny(Allow::default()));
    let o = RunOptions::new(50, 2);
    let got = cuda(&t, &o);
    same(&got, &cuda(&t, &o));
    assert!(got.0.iter().any(|l| l.val.is_some()));
    let mut interp = Vec::new();
    t.run::<f32>(o.clone(), |l| interp.push(l.clone())).unwrap();
    let a = close("tiny against the interpreter", &got.0, &interp, 1e-4);
    let b = close("tiny against C", &got.0, &c_step(&t, &o), 1e-4);
    eprintln!(
        "tiny, 50 steps, two runs identical: largest loss error {a:.1e} against the interpreter, {b:.1e} against C"
    );
}

/// The 3.2M-param GPT of bench/ stays close to the C step. It has batches of
/// 4 windows instead of 16, as the threads of a kernel run one after another
/// here.
#[test]
fn gpt_3m_is_close_to_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let edits = [("const B = 16; ", "const B = 4; ")];
    let t = mute(trainer(GPT_3M, &edits, Allow::default()));
    let o = RunOptions::new(4, 0);
    let worst = close("gpt_3m", &cuda(&t, &o).0, &c_step(&t, &o), 1e-4);
    eprintln!("gpt_3m, 4 steps: largest loss error {worst:.1e} against C");
}

/// With its large matmuls in f16 the same GPT stays close to C too. What
/// they read is in the arena, so the step takes no memory outside it, and a
/// step that recomputes to save memory stays as close. The batches keep their
/// size, since smaller matmuls stay in f32, which is off by about 1e-6.
#[test]
fn gpt_3m_trains_with_f16_matmuls() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let half = || {
        let mut t = mute(trainer(GPT_3M, &[], Allow::default()));
        t.f16_matmuls = true;
        t
    };
    let (t, mut least) = (half(), half());
    let o = RunOptions::new(2, 0);
    let got = cuda(&t, &o);
    let full = mute(trainer(GPT_3M, &[], Allow::default()));
    let worst = close("gpt_3m in f16", &got.0, &c_step(&full, &o), 1e-3);
    assert!(worst > 1e-5, "no matmul ran in f16");
    let gpu = Device::Cuda.step_target(true);
    let budget = smallest(&mut least, gpu);
    let f = least.fit_for(Some(budget), gpu).unwrap();
    assert!(
        !f.recompute.all.is_empty() || !f.recompute.worth.is_empty(),
        "{}",
        f.recompute
    );
    assert_eq!(f.outside, 0);
    close(
        "gpt_3m in f16, recomputed",
        &cuda(&least, &o).0,
        &got.0,
        1e-3,
    );
    eprintln!("gpt_3m in f16, 2 steps: largest loss error {worst:.1e} against C");
}

/// On two GPUs a step uploads the sums of the gradients before the update,
/// so the next step makes the f16 copies of the params that the update wrote,
/// as on one.
#[test]
fn f16_matmuls_on_two_devices_train_as_on_one() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let run = |devices| {
        let steps = ("  steps ", "  accumulate 2;\n  steps ");
        let mut t = mute(trainer(GPT_3M, &[steps], Allow::default()));
        (t.f16_matmuls, t.devices) = (true, devices);
        cuda(&t, &RunOptions::new(2, 0))
    };
    same(&run(2), &run(1));
}

/// A step that accumulates the gradients of 2 batches and clips them
/// gives each batch its number and its own dropout masks, as the
/// interpreter and the C step do: a wrong mask changes a loss by far more
/// than rounding does.
#[test]
fn accumulation_with_dropout_and_clipping_is_close_to_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let grads = [
        (
            "  steps     200;",
            "  accumulate 2; clip_grad_norm 1.0;\n  steps     200;",
        ),
        ("eval      every 50", "eval      every 10"),
    ];
    let edits = [&SIZES[..], &DROPOUT[..], &grads[..]].concat();
    let t = mute(trainer(TINY, &edits, Allow::default()));
    assert_eq!(t.accumulate, 2);
    let o = RunOptions::new(30, 2);
    let got = cuda(&t, &o);
    assert!(got.0.iter().any(|l| l.val.is_some()));
    let mut interp = Vec::new();
    t.run::<f32>(o.clone(), |l| interp.push(l.clone())).unwrap();
    let a = close("accumulate against the interpreter", &got.0, &interp, 1e-4);
    let b = close("accumulate against C", &got.0, &c_step(&t, &o), 1e-4);
    eprintln!(
        "accumulate, 30 steps: largest loss error {a:.1e} against the interpreter, {b:.1e} against C"
    );
}

/// A loss that divides by the targets that count, in a step of 2 batches:
/// the loss of each step stays close to the interpreter's, where 3 targets
/// count in the first batch and 25 in the second. The step keeps the sums of
/// the losses and of these numbers in states of one element. accumulate.rs
/// checks the weights themselves.
#[test]
fn accumulation_weighs_every_target_the_same() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let masked = [
        (
            "mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));",
            "sum(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V) * batch.mask) / sum(batch.mask);",
        ),
        ("  steps     200;", "  accumulate 2;\n  steps     200;"),
    ];
    let t = mute(trainer(
        TINY,
        &[&SIZES[..], &masked].concat(),
        Allow::default(),
    ));
    let mask = (0..2 * 4 * 8).map(|i| f64::from(i % 8 < [1, 1, 1, 0, 8, 8, 8, 1][i / 8]));
    let batch = Batch {
        mask: Some(mask.collect()),
        ..frugl_train::batch(
            t.sources[0].1.tokens().unwrap(),
            8,
            &[5, 102, 199, 296, 393, 490, 587, 684],
        )
    };
    let o = RunOptions {
        batch: Some(&batch),
        ..RunOptions::new(30, 2)
    };
    let mut interp = Vec::new();
    t.run::<f32>(o.clone(), |l| interp.push(l.clone())).unwrap();
    let worst = close("targets", &cuda(&t, &o).0, &interp, 1e-4);
    eprintln!("30 steps: largest loss error {worst:.1e} against the interpreter");
}

/// Training 30 steps, saving and resuming for 20 more gives exactly the
/// losses and values of training 50 steps. The trained values come from
/// device memory and a resumed run uploads them again.
#[test]
fn resuming_continues_the_run_exactly() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = mute(small());
    let whole = cuda(&t, &RunOptions::new(50, 4));
    let first = cuda(&t, &RunOptions::new(30, 4));
    let ck = t.checkpoint(first.1.env, 30).unwrap();
    let o = RunOptions {
        resume: Some(ck),
        ..RunOptions::new(20, 4)
    };
    let rest = cuda(&t, &o);
    assert_eq!(rest.0[..], whole.0[30..]);
    assert_eq!(rest.1.env.params, whole.1.env.params);
    assert_eq!(rest.1.env.states, whole.1.env.states);
}

/// A run whose frozen weights wait in host memory stops and goes on with the
/// bits of one that never stopped. It can also start with all weights on the
/// GPU and go on with less memory free. That plan runs other kernels, which
/// round differently, so the losses are only close.
#[test]
fn a_run_with_weights_in_host_memory_stops_and_goes_on() {
    stops_and_goes_on(&LARGE, Weights::Q4);
}

/// The same with matrices in fp4.
#[test]
fn a_run_with_fp4_weights_in_host_memory_stops_and_goes_on() {
    stops_and_goes_on(&[LARGE[0], LARGE[1], FP4], Weights::Q8);
}

fn stops_and_goes_on(edits: &[(&str, &str)], weights: Weights) {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let fitted = |budget| {
        let mut t = lora(edits, weights);
        let f = t.fit_for(budget, Target::Cuda).unwrap();
        (t, f.hosted.is_some())
    };
    let least = smallest(&mut lora(edits, weights), Target::Cuda);
    let ((roomy, waits), (small, less)) = (fitted(None), fitted(Some(least)));
    assert!(!waits && less);
    let want = cuda(&small, &RunOptions::new(12, 4));
    for (start, exact) in [(&small, true), (&roomy, false)] {
        let first = cuda(start, &RunOptions::new(7, 4));
        let o = RunOptions {
            resume: Some(start.checkpoint(first.1.env, 7).unwrap()),
            ..RunOptions::new(5, 4)
        };
        let rest = cuda(&small, &o);
        close("resumed", &rest.0, &want.0[7..], 1e-3);
        if exact {
            assert_eq!(rest.0[..], want.0[7..]);
            assert_eq!(rest.1.env.params, want.1.env.params);
            assert_eq!(rest.1.env.states, want.1.env.states);
        }
    }
}

/// A step with dropout drops the elements the C step drops, evaluates
/// without dropout, and its forward model gives the C model's loss, logits
/// and, with the KV cache, text. So do the models that sample on their
/// own.
#[test]
fn dropout_trains_like_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let edits = [&SIZES[..], &DROPOUT[..]].concat();
    let t = trainer(TINY, &edits, Allow::default());
    let o = RunOptions::new(50, 2);
    let got = cuda(&t, &o);
    assert!(got.0.iter().any(|l| l.val.is_some()));
    // A wrong mask bit changes a loss by far more than rounding does.
    let worst = close("dropout", &got.0, &c_step(&t, &o), 1e-4);
    eprintln!("dropout, 50 steps: largest loss error {worst:.1e} against C");

    let tokens: Vec<f64> = (0..33).map(|i| (i * 7 % 30) as f64).collect();
    let batch = Batch {
        idx: tokens[..32].to_vec(),
        tgt: tokens[1..].to_vec(),
        mask: None,
        adv: None,
    };
    let c = t.build_c(&portable()).unwrap();
    let g = t.build_native(&portable(), device(), || {}).unwrap();
    let env = &got.1.env;
    let (want_loss, want) = t.forward_c(&c, env, &batch).unwrap();
    let (loss, logits) = t.forward_c(&g, env, &batch).unwrap();
    assert!((loss - want_loss).abs() < 1e-4 * want_loss.abs());
    let max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (a, b) in logits.iter().zip(&want) {
        assert!((a - b).abs() <= 1e-4 * max, "logit {a}, C {b}");
    }
    assert!(t.kv.is_ok());
    let s = Sampling {
        prompt: "mary ".into(),
        tokens: 24,
        temperature: 0.0,
        seed: 5,
    };
    let text = t.sample_c(&g, env, &s).unwrap();
    assert_eq!(text, t.sample_c(&c, env, &s).unwrap());
    let sampler = t
        .build_sampler(&portable(), device(), Weights::F32, || {})
        .unwrap();
    let params = t.checkpoint(env.clone(), 0).unwrap().params;
    assert_eq!(t.sample_from(&sampler, params.clone(), &s).unwrap(), text);
    // A bf16 B runs in frugl's own kernel, which adds the products in order
    // of k as the portable C GEMM does, so the text is C's with bf16
    // weights.
    let bf16 = t
        .build_sampler(&portable(), device(), Weights::Bf16, || {})
        .unwrap();
    let c_bf16 = t
        .build_sampler(&portable(), Device::Cpu, Weights::Bf16, || {})
        .unwrap();
    assert_eq!(
        t.sample_from(&bf16, params.clone(), &s).unwrap(),
        t.sample_from(&c_bf16, params, &s).unwrap()
    );
}

/// Sampling several rows at once gives each text that C generates for it
/// alone, with every way to store the weights, two of them with a KV cache
/// in f32 and two with one in f16: prompts of different lengths, and a row that ends before the
/// others. 12 rows are more than a kernel reads stored weights for, so their
/// matmuls unpack bf16 and q4 weights to f16.
#[test]
fn rows_sample_as_c_samples_each_row_alone() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = tiny(Allow::default());
    let params = (t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap()).params;
    let all: Vec<Sampling> = [("mary ", 10, 0.0), ("m", 5, 0.8), ("little lamb", 4, 0.8)]
        .into_iter()
        .cycle()
        .zip(0..12)
        .map(|((prompt, tokens, temperature), seed)| Sampling {
            prompt: prompt.into(),
            tokens,
            temperature,
            seed,
        })
        .collect();
    let t = CACHES.map(|cache| cached(tiny(Allow::default()), None, cache));
    let [wide, half] = &t;
    for (t, cache, weights) in [
        (wide, DType::F32, Weights::F32),
        (wide, DType::F32, Weights::Q8),
        (half, DType::F16, Weights::Bf16),
        (half, DType::F16, Weights::Q4),
    ] {
        let c = t
            .build_sampler(&portable(), Device::Cpu, weights, || {})
            .unwrap();
        let want: Vec<String> = (all.iter())
            .map(|s| t.sample_from(&c, params.clone(), s).unwrap())
            .collect();
        for rows in [2, 4, 12] {
            let sampler = t
                .build_row_sampler(&portable(), device(), weights, rows, usize::MAX, || {})
                .unwrap();
            let texts = t.sample_rows_from(&sampler, params.clone(), 0, &all);
            assert_eq!(
                texts.unwrap(),
                want,
                "{weights:?}, {cache} cache, {rows} rows"
            );
        }
    }
}

/// A prefill of chunks of 16 tokens gives the logits of the whole forward
/// model, which has no cache, however far the cache is filled: with one
/// token, around the end of a chunk and up to a full cache, from position
/// 0 and after tokens the cache holds. Before each prompt the cache is
/// filled with other tokens, which attention must not read. With a cache
/// in f16 the reference is the same prefill in C, which reads the whole
/// prompt. Each way to store the weights has one of the caches. The model
/// has 2 of the 4 layers, which have a cache each.
#[test]
fn prefill_reads_only_the_filled_cache() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let model = || {
        let edits = [("const L = 4; ", "const L = 2; ")];
        trainer(SHAKESPEARE, &edits, Allow::default())
    };
    let t = model();
    let params = (t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap()).params;
    let full = t.shape[1];
    let mut forward = model();
    forward.kv = Err("turned off".into());
    let [kv, half] = CACHES.map(|cache| cached(model(), Some(16), cache));
    let tokens =
        |by: usize| -> Vec<u32> { (0..full).map(|i| ((i * by + 3) % 20) as u32).collect() };
    let (prompt, other) = (tokens(7), tokens(11));
    let fills = [1, 2, 15, 16, 17, 31, 32, 33, full - 1, full];
    for (cache, t, reference, on, weights) in [
        (DType::F32, &kv, &forward, device(), Weights::F32),
        (DType::F32, &kv, &forward, device(), Weights::Q8),
        (DType::F16, &half, &half, Device::Cpu, Weights::Bf16),
        (DType::F16, &half, &half, Device::Cpu, Weights::Q4),
    ] {
        let wholes = reference
            .build_sampler(&portable(), on, weights, || {})
            .unwrap();
        let want: Vec<Vec<f64>> = reference
            .with_sampler(&wholes, params.clone(), 0, |m, kept| {
                assert_eq!(kept, reference.kv.is_ok());
                (fills.iter())
                    .map(|&n| m.logits(Feed::Window(&prompt[..n], 0)))
                    .collect()
            })
            .unwrap();
        let sampler = t
            .build_sampler(&portable(), device(), weights, || {})
            .unwrap();
        t.with_sampler(&sampler, params.clone(), 0, |m, kept| {
            assert!(kept);
            for (&n, want) in fills.iter().zip(&want) {
                for from in [0, 1, 9, 16, 30].into_iter().filter(|&from| from < n) {
                    m.logits(Feed::Window(&other, 0))?;
                    if from > 0 {
                        m.logits(Feed::Window(&prompt[..from], 0))?;
                    }
                    let got = m.logits(Feed::Window(&prompt[..n], from))?;
                    // The two models round differently, and the matmuls
                    // over weights that are not f32 round to f16.
                    let tol = match weights {
                        Weights::F32 => limit(cache, 1e-5),
                        _ => 1e-3,
                    };
                    let off = (got.iter().zip(want)).map(|(g, w)| (g - w).abs());
                    let off = largest(off);
                    assert!(
                        off <= tol,
                        "{weights:?}, {cache} cache, {n} tokens after {from}: off by {off}"
                    );
                }
            }
            Ok(())
        })
        .unwrap();
    }
}

/// The softmax of a prefill stops at the filled part of the cache and
/// stores no zeros past it: the GEMM that reads its rows stops there too.
/// It stores them for a GEMM that reads on.
#[test]
fn a_prefill_stores_no_zeros_past_the_cache() {
    let edits = [
        ("const maxT = 64;", "const maxT = 256;"),
        ("const T = 64;", "const T = 256;"),
    ];
    let t = cached(
        trainer(SHAKESPEARE, &edits, Allow::default()),
        None,
        DType::F16,
    );
    let prefill = &t.kv.as_ref().unwrap().prefill;
    let mut p = frugl_sched::schedule_for(prefill, Target::Cuda).unwrap();
    // The scores of a chunk have too many rows for a GEMV, so cuBLAS reads them.
    let chunk = p.kernels.iter().any(|k| match &k.body {
        frugl_sched::KernelBody::Gemm(g) => g.k_limit.is_some() && g.m > 8,
        _ => false,
    });
    assert!(chunk);
    let zeros = |p: &frugl_sched::KernelProgram| {
        let layout = frugl_plan::plan_for(p, Target::Cuda).layout;
        let opts = frugl_codegen_c::Options::named("prefill");
        let files = frugl_codegen_cuda::emit(p, &layout, &opts).unwrap().files;
        let cu = files.iter().find(|f| f.0 == "prefill.cu").unwrap();
        assert!(cu.1.contains("for (; n_ < e_; "));
        cu.1.matches("] = 0;\n").count()
    };
    assert_eq!(zeros(&p), 0);
    for k in &mut p.kernels {
        if let frugl_sched::KernelBody::Gemm(g) = &mut Arc::make_mut(k).body {
            g.k_limit = None;
        }
    }
    assert!(zeros(&p) > 0);
}

/// `frugl serve` keeps the KV cache in f16 on CUDA, in half the bytes, and
/// the C backend keeps f32. Each prefill of a model with a long context,
/// the one of 256 tokens and the one of 64, gives C's logits with it, for
/// a new prompt and for the rest of one whose first tokens the cache
/// holds, as from the turn before. They are within the rounding of f16 of
/// those with an f32 cache.
#[test]
fn both_prefills_read_an_f16_cache() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    assert_eq!(Device::Cpu.kv_cache(), DType::F32);
    assert_eq!(Device::Cuda.kv_cache(), DType::F16);
    assert_eq!(Device::CudaEmulated.kv_cache(), DType::F16);
    let edits = [
        ("const maxT = 64;", "const maxT = 256;"),
        ("const T = 64;", "const T = 256;"),
    ];
    let [wide, half] = CACHES.map(|cache| {
        let t = trainer(SHAKESPEARE, &edits, Allow::default());
        cached(t, None, cache)
    });
    let bytes = |t: &Trainer| -> u64 {
        let kv = t.kv.as_ref().unwrap();
        assert!(kv.short.is_some());
        kv.step.states.iter().map(|s| s.ty.bytes()).sum()
    };
    assert_eq!(2 * bytes(&half), bytes(&wide));
    let params = (half.checkpoint(Env::<f32>::new(&half.step, 1), 0).unwrap()).params;
    let tokens = |by: usize| -> Vec<u32> { (0..255).map(|i| ((i * by + 3) % 20) as u32).collect() };
    let (prompt, other) = (tokens(7), tokens(11));
    // The tokens of each prompt and how many of them the cache holds.
    let cases = [
        (1, 0),
        (64, 0),
        (65, 0),
        (130, 3),
        (200, 5),
        (255, 0),
        (255, 100),
        (255, 254),
    ];
    let run = |t: &Trainer, device: Device| -> Vec<Vec<f64>> {
        let sampler = t.build_sampler(&portable(), device, Weights::F32, || {});
        t.with_sampler(&sampler.unwrap(), params.clone(), 0, |m, cache| {
            assert!(cache);
            (cases.iter())
                .map(|&(n, from)| {
                    m.logits(Feed::Window(&other, 0))?;
                    if from > 0 {
                        m.logits(Feed::Window(&prompt[..from], 0))?;
                    }
                    m.logits(Feed::Window(&prompt[..n], from))
                })
                .collect()
        })
        .unwrap()
    };
    let got = run(&half, device());
    let references = [
        ("C", run(&half, Device::Cpu), limit(DType::F16, 0.0)),
        ("an f32 cache", run(&wide, device()), 1e-2),
    ];
    for (what, want, tol) in references {
        let mut worst = 0f64;
        for ((got, want), case) in got.iter().zip(&want).zip(&cases) {
            let top = want.iter().fold(0f64, |m, w| m.max(w.abs()));
            let off = (got.iter().zip(want)).map(|(g, w)| (g - w).abs());
            let off = largest(off) / top;
            assert!(off <= tol, "{case:?}: off by {off} of {top} from {what}");
            worst = worst.max(off);
        }
        assert!(worst > 0.0 || what == "C", "the f16 cache rounds nothing");
        eprintln!("an f16 cache: logits within {worst:.1e} of the largest of {what}");
    }
}

/// A prompt read into an f16 cache computes each attention in one kernel,
/// whose rounding moves no logit further from C's than one part in a thousand
/// of the largest. Query heads share key heads and some layers see only a
/// window of the prompt, whose cache holds the last tokens in turn. The last
/// layer computes one row and keeps its kernels, as does a model whose heads
/// are too wide for the kernel or whose cache is in f32.
#[test]
fn a_prompt_reads_shared_heads_and_windows_in_one_kernel() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let config = |arch: &str, heads: &str, size: usize| {
        format!(
            r#"{{"architectures": ["{arch}"], "head_dim": {size}, "hidden_size": 32,
                "intermediate_size": 48, "num_attention_heads": 4, "num_hidden_layers": 3,
                "rms_norm_eps": 1e-06, "tie_word_embeddings": true, "vocab_size": 30, {heads}}}"#
        )
    };
    let gemma = r#""num_key_value_heads": 1, "sliding_window": 40,
        "layer_types": ["sliding_attention", "full_attention", "full_attention"]"#;
    let model = |config: &str, chunk: usize| {
        let o = NewOptions {
            batch: 1,
            context: 256,
            file: "model.frugl".into(),
            sharded: false,
            lora: None,
            tune: frugl_train::Tune::Text,
        };
        let src = hf_program(config.as_bytes(), &o).unwrap();
        let edits = [
            ("\"train.bin\"", "\"rhymes.txt\""),
            ("\"val.bin\"", "\"rhymes_val.txt\""),
        ];
        let t = trainer(&src, &edits, Allow::default());
        cached(t, Some(chunk), DType::F16)
    };
    let fused = |t: &Trainer| {
        let kv = t.kv.as_ref().unwrap();
        let count = |g| {
            let (p, ..) = frugl_plan::prepare(g, Target::Cuda).unwrap();
            let one = |k: &&Arc<frugl_sched::Kernel>| {
                matches!(k.body, frugl_sched::KernelBody::Attention(_))
            };
            p.kernels.iter().filter(one).count()
        };
        (count(&kv.prefill), count(&kv.step))
    };
    let shared = r#""num_key_value_heads": 2"#;
    let wide = model(&config("Qwen3ForCausalLM", shared, 256), 96);
    assert_eq!(fused(&wide), (0, 0));
    let whole = model(&config("Qwen3ForCausalLM", shared, 16), 256);
    assert_eq!(fused(&cached(whole, None, DType::F32)), (0, 0));
    for (arch, heads, chunk) in [
        ("Qwen3ForCausalLM", shared, 256),
        ("Qwen3ForCausalLM", shared, 96),
        ("Gemma3ForCausalLM", gemma, 96),
    ] {
        let t = model(&config(arch, heads, 16), chunk);
        assert_eq!(fused(&t), (2, 0), "{arch}");
        let params = (t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap()).params;
        let tokens: Vec<u32> = (0..256).map(|i| ((i * 7 + i / 9) % 30) as u32).collect();
        let run = |device: Device| -> Vec<Vec<f64>> {
            let sampler = t.build_sampler(&portable(), device, Weights::F32, || {});
            t.with_sampler(&sampler.unwrap(), params.clone(), 0, |m, _| {
                [(10, 0), (100, 10), (130, 100), (256, 130), (256, 0)]
                    .map(|(n, from)| m.logits(Feed::Window(&tokens[..n], from)))
                    .into_iter()
                    .collect()
            })
            .unwrap()
        };
        let mut worst = 0f64;
        for (got, want) in run(device()).iter().zip(&run(Device::Cpu)) {
            let top = want.iter().fold(0f64, |m, w| m.max(w.abs()));
            let off = largest((got.iter().zip(want)).map(|(g, w)| (g - w).abs())) / top;
            assert!(off <= 1e-3, "{arch}, chunk {chunk}: off by {off} of {top}");
            worst = worst.max(off);
        }
        eprintln!("{arch}, chunk {chunk}: logits within {worst:.1e} of C's largest");
    }
}

/// Generating one token at a time with q8 and q4 weights gives C's logits
/// at every position. Each matmul is then a matrix-vector product, which
/// reads the weights as stored instead of widening them for cuBLAS. So
/// are the products with a KV cache, in f32 or f16.
#[test]
fn quantized_weights_decode_with_the_logits_of_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let [t, half] =
        CACHES.map(|cache| cached(trainer(SHAKESPEARE, &[], Allow::default()), None, cache));
    let params = (t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap()).params;
    let tokens: Vec<u32> = (0..40).map(|i| ((i * 7 + 3) % 20) as u32).collect();
    for (t, cache, weights) in [
        (&t, DType::F32, Weights::Q8),
        (&t, DType::F32, Weights::Q4),
        (&half, DType::F16, Weights::F32),
        (&half, DType::F16, Weights::Q4),
    ] {
        let decode = |device| -> Vec<Vec<f64>> {
            let sampler = t
                .build_sampler(&portable(), device, weights, || {})
                .unwrap();
            t.with_sampler(&sampler, params.clone(), 0, |m, cache| {
                assert!(cache);
                (tokens.iter().enumerate())
                    .map(|(at, &token)| m.logits(Feed::Next(token, at)))
                    .collect()
            })
            .unwrap()
        };
        let (got, want) = (decode(device()), decode(Device::Cpu));
        // The matrix-vector kernels add products in another order.
        let tol = limit(cache, 1e-5);
        let mut worst = 0f64;
        for (at, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got.len(), want.len());
            let off = (got.iter().zip(want)).map(|(g, w)| (g - w).abs());
            let off = largest(off);
            assert!(
                off <= tol,
                "{weights:?}, {cache} cache, position {at}: off by {off}"
            );
            worst = worst.max(off);
        }
        eprintln!("{weights:?}, {cache} cache, 40 tokens: logits within {worst:.1e} of C");
    }
}

/// A mixture of experts, the model of `frugl new` for the config of
/// qwen3_moe.rs with a context of 16, gives C's logits for every way to
/// store the weights, and with a KV cache in f16: after a prefill of the
/// first tokens and after each token fed alone. The matmuls of the experts
/// read the weights that the tokens picked where the arena holds them. At
/// temperature 0 the steps queued ahead give the text of waited steps.
#[test]
fn mixture_of_experts_decodes_with_the_logits_of_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let o = NewOptions {
        batch: 1,
        context: 16,
        file: "moe.frugl".into(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Text,
    };
    let config = include_str!("qwen3_moe_config.json");
    let src = hf_program(config.as_bytes(), &o).unwrap();
    let edits = [
        ("\"train.bin\"", "\"rhymes.txt\""),
        ("\"val.bin\"", "\"rhymes_val.txt\""),
    ];
    let [t, half] =
        CACHES.map(|cache| cached(trainer(&src, &edits, Allow::default()), None, cache));
    // Params times 3 spread the router's probabilities, so that tokens
    // pick different experts.
    let loud = |p: Saved| Saved {
        data: SavedData::F32(p.data.to_f32().iter().map(|v| v * 3.0).collect()),
        ..p
    };
    let params = (t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap()).params;
    let params: Vec<Saved> = params.into_iter().map(loud).collect();
    let tokens: Vec<u32> = (0..16).map(|i| ((i * 7 + 3) % 30) as u32).collect();
    for (t, cache, weights) in [
        (&t, DType::F32, Weights::F32),
        (&t, DType::F32, Weights::Bf16),
        (&t, DType::F32, Weights::Q8),
        (&t, DType::F32, Weights::Q4),
        (&half, DType::F16, Weights::F32),
        (&half, DType::F16, Weights::Q4),
    ] {
        let mut sampler = t
            .build_sampler(&portable(), device(), weights, || {})
            .unwrap();
        let decode = |sampler| -> Vec<Vec<f64>> {
            t.with_sampler(sampler, params.clone(), 0, |m, cache| {
                assert!(cache);
                let first = m.logits(Feed::Window(&tokens[..5], 0));
                let rest = (5..16).map(|at| m.logits(Feed::Next(tokens[at], at)));
                std::iter::once(first).chain(rest).collect()
            })
            .unwrap()
        };
        let cpu = t
            .build_sampler(&portable(), Device::Cpu, weights, || {})
            .unwrap();
        let (got, want) = (decode(&sampler), decode(&cpu));
        // The matrix-vector kernels add products in another order. The
        // logits of these params are larger than a model's, so the error
        // is taken relative to the largest.
        let tol = match weights {
            Weights::F32 => limit(cache, 5e-5),
            _ => ROUNDED,
        };
        let mut worst = 0f64;
        for (at, (got, want)) in got.iter().zip(&want).enumerate() {
            let off = (got.iter().zip(want)).map(|(g, w)| (g - w).abs());
            let top = want.iter().fold(0.0, |m: f64, w| m.max(w.abs()));
            let off = largest(off) / top;
            assert!(
                off <= tol,
                "{weights:?}, {cache} cache, call {at}: off by {off} of {top}"
            );
            worst = worst.max(off);
        }
        eprintln!(
            "{weights:?}, {cache} cache, 16 tokens: logits within {worst:.1e} of C's largest"
        );
        assert!(sampler.overlap, "{weights:?}: no steps are queued");
        let s = Sampling {
            prompt: "mary".into(),
            tokens: 12,
            temperature: 0.0,
            seed: 0,
        };
        let mut text = |overlap: bool| {
            sampler.overlap = overlap;
            t.sample_from(&sampler, params.clone(), &s).unwrap()
        };
        assert_eq!(text(true), text(false), "{weights:?}");
    }
}

/// At temperature 0 the model that picks each token itself runs with its
/// steps queued ahead, so the GPU never waits for the host. The text is
/// the one that the next-token model gives when the host picks each token
/// from its logits, for every way to store the weights and with a KV cache
/// in f32 and f16, and the same when a reply stops early at a token or
/// fills the context.
#[test]
fn queued_steps_give_the_text_of_waited_steps() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let cases = [
        (TINY, DType::F32, Weights::F32, 40),
        (SHAKESPEARE, DType::F32, Weights::Bf16, 100),
        (SHAKESPEARE, DType::F16, Weights::Q8, 30),
        (TINY, DType::F16, Weights::Q4, 40),
    ];
    for (src, cache, weights, tokens) in cases {
        let t = cached(trainer(src, &[], Allow::default()), None, cache);
        // Params times 25 put the logits of an untrained model far apart,
        // so the text is more than one letter.
        let loud = |p: Saved| Saved {
            data: SavedData::F32(p.data.to_f32().iter().map(|v| v * 25.0).collect()),
            ..p
        };
        let params = (t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap()).params;
        let params: Vec<Saved> = params.into_iter().map(loud).collect();
        let mut sampler = t
            .build_sampler(&portable(), device(), weights, || {})
            .unwrap();
        assert!(sampler.overlap, "{weights:?}: no steps are queued");
        for prompt in ["ma", "mary had a little lamb"] {
            let s = Sampling {
                prompt: prompt.into(),
                tokens,
                temperature: 0.0,
                seed: 0,
            };
            let mut text = |overlap: bool| {
                sampler.overlap = overlap;
                t.sample_from(&sampler, params.clone(), &s).unwrap()
            };
            let (ahead, waited) = (text(true), text(false));
            assert_eq!(ahead, waited, "{weights:?}, after {prompt:?}");
            assert_eq!(ahead.chars().count(), tokens);
        }
    }
}

/// Above temperature 0 the draw model draws each token on the GPU with
/// its steps queued ahead. It draws the tokens that the host draws from
/// the logits of the next-token model, from every token, with `top_k`,
/// `top_p` and `min_p` and with `top_p` or `min_p` alone, and a reply
/// that stops early stops at the same token.
#[test]
fn queued_draws_give_the_text_of_waited_draws() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = cached(
        trainer(SHAKESPEARE, &[], Allow::default()),
        None,
        DType::F16,
    );
    // Params times 5 spread the logits of an untrained model, so that the
    // draws differ from the most likely tokens and from each other.
    let louder = |p: Saved| Saved {
        data: SavedData::F32(p.data.to_f32().iter().map(|v| v * 5.0).collect()),
        ..p
    };
    let params = (t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap()).params;
    let params: Vec<Saved> = params.into_iter().map(louder).collect();
    let mut sampler = t
        .build_sampler(&portable(), device(), Weights::Q4, || {})
        .unwrap();
    assert!(sampler.overlap, "no steps are queued");
    let s = Sampling {
        prompt: "mary had a little lamb".into(),
        tokens: 80,
        temperature: 0.8,
        seed: 3,
    };
    let text = |sampler: &mut Sampler, overlap: bool| {
        sampler.overlap = overlap;
        t.sample_from(sampler, params.clone(), &s).unwrap()
    };
    let (ahead, waited) = (text(&mut sampler, true), text(&mut sampler, false));
    assert_eq!(ahead, waited);
    assert_eq!(ahead.chars().count(), 80);
    let draws = [
        Draw {
            top_k: 20,
            top_p: 0.8,
            ..Draw::new(0.7, 60)
        },
        Draw {
            top_k: 64,
            min_p: 0.05,
            ..Draw::new(1.5, 60)
        },
        Draw {
            top_p: 0.9,
            ..Draw::new(0.7, 60)
        },
        Draw {
            min_p: 0.05,
            ..Draw::new(1.5, 60)
        },
    ];
    for draw in draws {
        let mut tokens = |overlap: bool| {
            sampler.overlap = overlap;
            t.with_sampler(&sampler, params.clone(), 0, |m, _| {
                let mut c = t.context(device());
                c.append(&[5, 9, 2, 7]);
                let mut n = 0;
                let mut each = |_, _: Option<&[f64]>| {
                    n += 1;
                    n < 50
                };
                c.generate(m, true, &draw, &[], &mut Rng(11), &mut each)?;
                Ok(c.tokens().to_vec())
            })
            .unwrap()
        };
        let (ahead, waited) = (tokens(true), tokens(false));
        assert_eq!(ahead, waited, "{draw:?}");
        assert_eq!(ahead.len(), 4 + 50);
    }
}

/// Sampling at each evaluation runs the KV models in the step's arena on
/// the trained params, gives C's text and leaves the run as it was.
#[test]
fn sampling_during_training_leaves_the_run_unchanged() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = small();
    assert!(t.kv.is_ok());
    let s = Sampling {
        prompt: "mary ".into(),
        tokens: 24,
        temperature: 0.0,
        seed: 5,
    };
    let o = RunOptions {
        sample: Some(&s),
        ..RunOptions::new(50, 4)
    };
    let got = cuda(&t, &o);
    let texts =
        |logs: &[Log]| -> Vec<String> { logs.iter().filter_map(|l| l.sample.clone()).collect() };
    assert!(!texts(&got.0).is_empty());
    assert_eq!(texts(&got.0), texts(&c_step(&t, &o)));
    let plain = cuda(&t, &RunOptions::new(50, 4));
    let losses = |logs: &[Log]| -> Vec<(f64, Option<f64>)> {
        logs.iter().map(|l| (l.loss, l.val)).collect()
    };
    assert_eq!(losses(&got.0), losses(&plain.0));
    assert_eq!(got.1.env.params, plain.1.env.params);
    assert_eq!(got.1.env.states, plain.1.env.states);
}

/// The smallest budget any plan of `t` fits on `target`.
fn smallest(t: &mut Trainer, target: Target) -> u64 {
    match t.fit_for(Some(1), target) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    }
}

/// A step fitted for the GPU runs the program and memory plan that were
/// fitted, recomputing forward values, with the bits of the step that
/// keeps them. It is not built as C, whose program has another size.
#[test]
fn fitted_steps_run_as_planned_and_give_the_same_bits() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let gpu = Target::Cuda;
    let mut base = mute(tiny(Allow::default()));
    base.fit_for(None, gpu).unwrap();
    let mut least = mute(tiny(Allow::default()));
    let budget = smallest(&mut least, gpu);
    let f = least.fit_for(Some(budget), gpu).unwrap();
    assert!(
        !f.recompute.all.is_empty() || !f.recompute.worth.is_empty(),
        "{}",
        f.recompute
    );
    let c = least.build_native(&portable(), device(), || {}).unwrap();
    // The arena holds a 64-byte header before the planned memory.
    assert_eq!(c.step_arena_bytes as u64, f.total_bytes() - f.outside + 64);
    let e = least.build_c(&portable()).err().unwrap();
    assert!(e.contains("fitted to its budget for CUDA"), "{e}");
    let o = RunOptions::new(30, 1);
    same(&cuda(&base, &o), &cuda(&least, &o));
}

/// The tests above and below that write no text compile no model for it. Those
/// models still have to fit in the arena beside every kind of step, without a
/// budget and in the smallest one, which planning them checks.
// Slow: it plans 12 kinds of step twice and searches the smallest budget of each.
#[test]
fn the_models_that_write_text_fit_beside_each_step() {
    let accumulate = [("  steps ", "  accumulate 2; clip_grad_norm 1.0;\n  steps ")];
    let grads = [&SIZES[..], &DROPOUT[..], &accumulate[..]].concat();
    let allow = |activations, optimizer| Allow {
        activations,
        optimizer,
    };
    let grouped = || {
        let m = frugl_front::compile(GROUPED).unwrap();
        Trainer::from_texts(&m, &[RHYMES.repeat(2).as_str(); 2]).unwrap()
    };
    let several = || {
        let mut t = trainer(TINY, &grads, Allow::default());
        t.devices = 2;
        t
    };
    let steps: [(&str, &dyn Fn() -> Trainer, bool); 12] = [
        ("tiny", &|| tiny(Allow::default()), false),
        (
            "accumulated",
            &|| trainer(TINY, &grads, Allow::default()),
            false,
        ),
        ("on two devices", &several, false),
        (
            "f16 matmuls",
            &|| trainer(GPT_3M, &[], Allow::default()),
            true,
        ),
        ("bf16", &|| tiny(allow(Some(DType::BF16), None)), false),
        ("f16", &|| tiny(allow(Some(DType::F16), None)), false),
        ("int8", &|| tiny(allow(None, Some(DType::I8))), false),
        ("in parts", &grouped, false),
        ("LoRA in bf16", &|| lora(&[], Weights::Bf16), false),
        ("LoRA in f16", &|| lora(&[], Weights::F16), false),
        ("LoRA in q8", &|| lora(&[], Weights::Q8), false),
        ("LoRA in q4", &|| lora(&[], Weights::Q4), false),
    ];
    for (what, new, half) in steps {
        let target = Device::Cuda.step_target(half);
        for small in [false, true] {
            let mut t = new();
            t.f16_matmuls = half;
            let budget = small.then(|| smallest(&mut t, target));
            let fit = t.fit_for(budget, target).unwrap();
            let run = t.plan_run(&fit, None, true).unwrap();
            assert!(run.text_bytes > 0, "{what} has no model that writes text");
        }
    }
}

/// The tiny program with `edits` and LoRA in each layer. Every other param
/// is frozen and stored as `weights`.
fn lora(edits: &[(&str, &str)], weights: Weights) -> Trainer {
    let mut src = tiny_lora(4);
    for (from, to) in edits {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src).unwrap();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    Trainer::with_weights(&m, &dir, None, weights).unwrap()
}

/// Most frozen matrices of [`lora`] in fp4, next to other weights in q8.
const FP4: (&str, &str) = (
    "  steps",
    "  store q8 for frozen, fp4 for wte, qkv_w, fc_w;\n  steps",
);

/// Weights that are large next to the values of a step, as in a real model.
const LARGE: [(&str, &str); 2] = [
    ("const B = 8;", "const B = 1;"),
    ("const C = 32;", "const C = 128;"),
];

/// Frozen weights wait in host memory only on CUDA and only in budgets
/// that no plan with all of them on the GPU fits. No budget has more of them
/// wait or copies more than the smallest one.
#[test]
fn frozen_weights_wait_only_if_nothing_else_fits() {
    for weights in [
        Weights::Bf16,
        Weights::F16,
        Weights::Q8,
        Weights::Q4,
        Weights::Ternary,
    ] {
        let mut t = lora(&LARGE, weights);
        let least = smallest(&mut t, Target::Cuda);
        let most = t.fit_for(None, Target::Cuda).unwrap().total_bytes();
        let mut fits = Vec::new();
        for i in 0..=24 {
            let budget = least + (most - least) * i / 24;
            let f = lora(&LARGE, weights).fit_for(Some(budget), Target::Cuda);
            let f = f.unwrap_or_else(|e| panic!("{weights:?} in {budget}: {e}"));
            assert!(f.total_bytes() <= budget, "{weights:?} in {budget}");
            fits.push(f);
        }
        let waits = |f: &frugl_plan::Fit| f.hosted.is_some();
        assert!(waits(&fits[0]) && !waits(&fits[24]), "{weights:?}");
        assert!(fits.is_sorted_by_key(|f| !waits(f)), "{weights:?}");
        let all = fits[0].hosted.as_ref().unwrap();
        for h in fits.iter().filter_map(|f| f.hosted.as_ref()) {
            assert!(h.bytes <= all.bytes && h.copied <= all.copied);
            assert!(h.names.iter().all(|n| n != "lora_up" && n != "lora_down"));
        }
        // The smallest plan without them fits a budget of its own size.
        let first = fits.iter().find(|f| !waits(f)).unwrap().total_bytes();
        let again = lora(&LARGE, weights).fit_for(Some(first), Target::Cuda);
        assert!(!waits(&again.unwrap()), "{weights:?}");
        // The CPU has one memory, so nothing waits there.
        let least = smallest(&mut lora(&LARGE, weights), Target::Cpu);
        let f = lora(&LARGE, weights).fit_for(Some(least), Target::Cpu);
        assert!(!waits(&f.unwrap()), "{weights:?}");
    }
}

/// The memory that a plan with waiting weights is said to take is what the run
/// takes. Evaluation needs more than the step here, but less than it would if
/// every frozen weight waited.
#[test]
fn a_plan_with_waiting_weights_counts_the_evaluation_beside_it() {
    let edits = [
        ("const L = 2; ", "const L = 4; "),
        ("const Vp = 32;", "const Vp = 2048;"),
    ];
    let new = || lora(&[&LARGE[..], &edits].concat(), Weights::Bf16);
    let least = smallest(&mut new(), Target::Cuda);
    for more in [0, 160_000, 320_000, 640_000] {
        let mut t = new();
        let f = t.fit_for(Some(least + more), Target::Cuda).unwrap();
        assert!(f.hosted.is_some());
        let run = t.plan_run(&f, None, false).unwrap().total_bytes();
        assert_eq!(f.total_bytes(), run, "in {more} bytes more than {least}");
    }
}

/// Frozen weights wait in host memory if no plan with all of them on the
/// GPU fits. The step then gives the bits of the same step with all of them
/// there, with an evaluation and a text after every second step in the same
/// arena, and takes no more of the GPU than planned. The smallest budget that
/// an error names fits.
fn same_bits_with_host_memory(weights: Weights, more: &[(&str, &str)]) {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let gpu = Target::Cuda;
    let often = ("  eval      every 50", "  eval      every 2");
    let [rows, wide] = LARGE;
    let edits = &[more, &[rows, wide, often]].concat()[..];
    let least = smallest(&mut lora(edits, weights), gpu);
    let e = lora(edits, weights).fit_for(Some(least - 1), gpu);
    let Err(FitError::TooBig { best, .. }) = &e else {
        panic!("{weights:?} fits in less than its smallest plan");
    };
    let all = best.hosted.as_ref();
    let all = all.unwrap_or_else(|| panic!("{weights:?}: no weights wait in {least} bytes"));
    let text = e.as_ref().err().unwrap().to_string();
    assert!(
        text.contains("states and gradients in host memory"),
        "{text}"
    );
    // Between that and what a plan without them takes, fewer wait.
    let mut few = 0;
    let from = (weights == Weights::Ternary).then(|| of_three_values(&lora(edits, Weights::F32)));
    let fp4 = (lora(edits, weights).step.params.iter()).any(|p| p.ty.dtype == DType::Fp4);
    assert_eq!(fp4, more.contains(&FP4));
    for budget in [least, least + all.bytes / 3] {
        let mut t = lora(edits, weights);
        let f = t.fit_for(Some(budget), gpu).unwrap();
        assert!(f.total_bytes() <= budget);
        let Some(h) = &f.hosted else { continue };
        assert!(h.bytes <= all.bytes && h.copied > 0, "{h}");
        few += (h.names.len() < all.names.len()) as usize;
        assert!(f.describe().unwrap().contains(&h.to_string()));
        let s = Sampling {
            prompt: "mary ".into(),
            tokens: 12,
            temperature: 0.0,
            seed: 5,
        };
        let o = RunOptions {
            sample: Some(&s),
            from: from.clone(),
            ..RunOptions::new(8, 3)
        };
        let c = t.build_native(&portable(), device(), || {}).unwrap();
        // Each tensor starts at a multiple of 64.
        assert!((0..64 * 60).contains(&(c.host_bytes as u64 - h.bytes)));
        // The arena has a header and starts each part at a multiple of 64.
        assert!(c.step_arena_bytes as u64 <= f.total_bytes() - f.outside + 3 * 64);
        let mut on_gpu = lora(edits, weights);
        on_gpu.step = f.graph.clone();
        let (want, got) = (cuda(&on_gpu, &o), cuda(&t, &o));
        assert!(want.0.iter().any(|l| l.val.is_some() && l.sample.is_some()));
        same(&want, &got);
        if weights == Weights::Ternary || fp4 {
            let o = RunOptions {
                from: from.clone(),
                ..RunOptions::new(8, 3)
            };
            close_to_interpreter(&on_gpu, o, &got.0);
        }
        if !matches!(weights, Weights::Q4 | Weights::Ternary) && !fp4 {
            continue;
        }
        // Text on several rows at once reads the weights there too.
        let s = [1, 9].map(|id| TokenSampling {
            prompt: vec![id; 3],
            tokens: 8,
            temperature: 0.0,
            seed: 0,
            stops: Vec::new(),
            logprob: false,
        });
        let [want, got] = [&on_gpu, &t].map(|t| {
            let c = t.build_with_rows(&portable(), device(), 2, || {}).unwrap();
            let mut texts = Vec::new();
            t.sample_tokens_c(&c, &got.1.env, &s, |mut g| {
                texts.append(&mut g);
                Ok(())
            })
            .unwrap();
            texts
        });
        assert!(want.len() == 2 && want == got, "{want:?} {got:?}");
    }
    assert!(few > 0, "{weights:?}: every weight waits at each budget");
}

/// The same bits for a LoRA of a model that has a mixture of experts and
/// recurrent layers, in training and in a text.
#[test]
fn experts_and_recurrent_layers_read_host_memory() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let o = NewOptions {
        batch: 1,
        context: 16,
        file: "m.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(2, Lora::targets("q,k,v,o").unwrap())),
        tune: frugl_train::Tune::Text,
    };
    let src = hf_program(include_bytes!("qwen3_5_moe_config.json"), &o).unwrap();
    let src = src.replace("train.bin", "rhymes.txt");
    let m = frugl_front::compile(&src.replace("val.bin", "rhymes_val.txt")).unwrap();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let new = || Trainer::with_weights(&m, &dir, None, Weights::Bf16).unwrap();
    let least = smallest(&mut new(), Target::Cuda);
    let (mut t, mut on_gpu) = (new(), new());
    let f = t.fit_for(Some(least), Target::Cuda).unwrap();
    assert!(f.hosted.is_some() && t.one_row());
    on_gpu.step = f.graph.clone();
    let run = |t: &Trainer| {
        let c = t.build_native(&portable(), device(), || {}).unwrap();
        let mut logs = Vec::new();
        let run = t.run_c(&c, RunOptions::new(3, 3), |l| logs.push(l.clone()));
        let env = run.unwrap().env;
        let s = Sampling {
            prompt: "mary ".into(),
            tokens: 8,
            temperature: 0.0,
            seed: 5,
        };
        let text = t.sample_c(&c, &env, &s).unwrap();
        (logs, env.params, env.states, text)
    };
    let (want, got) = std::thread::scope(|s| {
        let want = s.spawn(|| run(&on_gpu));
        let got = run(&t);
        (want.join().unwrap(), got)
    });
    assert!(want == got, "{:?} {:?}", want.0, got.0);
}

/// A LoRA of a small dense Qwen3 with `layers` layers.
fn dense_lora(layers: &str, weights: Weights) -> Trainer {
    dense_lora_of(&[("num_hidden_layers", layers)], 32, weights)
}

/// A LoRA of a small dense Qwen3 whose config has `more` in it, on rows of
/// `context` tokens.
fn dense_lora_of(more: &[(&str, &str)], context: usize, weights: Weights) -> Trainer {
    dense_lora_from(more, context, weights, |src| src)
}

/// The same after `edit` changed the text of its program.
fn dense_lora_from(
    more: &[(&str, &str)],
    context: usize,
    weights: Weights,
    edit: impl Fn(String) -> String,
) -> Trainer {
    let config = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 64,
        "intermediate_size": 320, "num_attention_heads": 8, "num_key_value_heads": 1,
        "head_dim": 16, "num_hidden_layers": 2, "rms_norm_eps": 1e-06,
        "rope_theta": 1000000, "tie_word_embeddings": false, "vocab_size": 512,
        "hidden_act": "silu", "max_position_embeddings": 512}"#;
    let o = NewOptions {
        batch: 1,
        context,
        file: "m.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(4, Lora::targets("q,k,v,o,gate,up,down").unwrap())),
        tune: frugl_train::Tune::Text,
    };
    let mut config = config.to_string();
    for (key, value) in more {
        let at = config.find(&format!("\"{key}\"")).unwrap() + key.len() + 4;
        let end = at + config[at..].find(',').unwrap();
        config.replace_range(at..end, value);
    }
    let src = hf_program(config.as_bytes(), &o).unwrap();
    let src = edit(src).replace("train.bin", "rhymes.txt");
    let m = frugl_front::compile(&src.replace("val.bin", "rhymes_val.txt")).unwrap();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    Trainer::with_weights(&m, &dir, None, weights).unwrap()
}

/// A LoRA step of a dense Qwen3 whose layers come from host memory one after
/// another gives the losses and the bits of the step with all weights on the GPU.
#[test]
fn a_dense_model_reads_its_layers_from_host_memory() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let new = || dense_lora("2", Weights::Q4);
    let least = smallest(&mut new(), Target::Cuda);
    let (mut waits, mut same_step, all_there) = (new(), new(), new());
    let f = waits.fit_for(Some(least), Target::Cuda).unwrap();
    let hosted = f.hosted.as_ref().expect("no weights wait");
    // A layer is on the GPU only while it is read.
    assert!(hosted.names.iter().any(|n| n == "gate_w"), "{hosted}");
    same_step.step = f.graph.clone();
    let runs = [&waits, &same_step, &all_there];
    let [got, want, plain] = std::thread::scope(|s| {
        let runs = runs.map(|t| s.spawn(|| cuda(t, &RunOptions::new(4, 3))));
        runs.map(|r| r.join().unwrap())
    });
    same(&got, &want);
    close("streamed", &got.0, &plain.0, 1e-4);
}

/// With more room for the step more weights wait than have to if that saves more
/// time than it copies. The step gives the bits of the one with all weights on the
/// GPU and the losses of one that computes nothing twice.
// Slow: builds three steps of four layers.
#[test]
fn more_weights_wait_in_place_of_recomputation() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let sizes = [
        ("num_hidden_layers", "4"),
        ("hidden_size", "256"),
        ("intermediate_size", "1280"),
    ];
    let new = || dense_lora_of(&sizes, 400, Weights::Q4);
    let least = smallest(&mut new(), Target::Cuda);
    let (mut waits, mut same_step, mut plain) = (new(), new(), new());
    // With this much room the fewest that have to wait leave the step as it is
    // with less.
    let less = new().fit_for(Some(least + least * 3 / 16), Target::Cuda);
    let f = waits.fit_for(Some(least + least / 4), Target::Cuda);
    let (less, f) = (less.unwrap(), f.unwrap());
    assert!(f.flops < less.flops, "{:?}", f.hosted);
    let hosted = f.hosted.as_ref().expect("no weights wait");
    assert!(hosted.names.iter().any(|n| n == "gate_w"), "{hosted}");
    // They do only where the computer has room for them.
    let keeps = hosted.in_memory();
    let with = |spare| {
        let mut t = new();
        t.spare = Some(spare);
        t.fit_for(Some(least + least / 4), Target::Cuda).unwrap()
    };
    let (few, more) = (with(keeps - 1), with(keeps));
    let of_few = few.hosted.as_ref().expect("no weights wait");
    assert!(of_few.in_memory() < keeps && of_few.disk == 0, "{of_few}");
    assert_eq!((few.flops, few.faster), (less.flops, Some(keeps)));
    assert_eq!((more.flops, more.faster), (f.flops, None));
    assert_eq!(more.hosted, f.hosted);
    plain.fit_for(None, Target::Cuda).unwrap();
    let mut on_gpu = f;
    let all_there = frugl_plan::prepare(&on_gpu.graph, Target::Cuda).unwrap();
    (on_gpu.program, on_gpu.in_place, on_gpu.plan) = all_there;
    on_gpu.hosted = None;
    assert!(on_gpu.program.host.is_empty());
    same_step.use_plan(&on_gpu, Target::Cuda);
    let runs = [&waits, &same_step, &plain];
    let [got, want, plain] = std::thread::scope(|s| {
        let runs = runs.map(|t| s.spawn(|| cuda(t, &RunOptions::new(4, 3))));
        runs.map(|r| r.join().unwrap())
    });
    same(&got, &want);
    close("streamed", &got.0, &plain.0, 1e-4);
}

/// Four steps of `t` from the params `from`, or from its own, with an evaluation and
/// a text at the end.
fn cuda_with_text(t: &Trainer, from: Option<Vec<Saved>>) -> (Vec<Log>, Run<f32>) {
    let s = Sampling {
        prompt: "mary ".into(),
        tokens: 6,
        temperature: 0.0,
        seed: 5,
    };
    let o = RunOptions {
        sample: Some(&s),
        from,
        ..RunOptions::new(4, 3)
    };
    cuda(t, &o)
}

/// A LoRA step of a dense Qwen3 whose layers have no room in host memory reads
/// them from the disk and gives the bits of the step with all weights on the GPU,
/// in training, in evaluation and in a text.
// Slow: builds one step with its layers on the disk and one without.
#[test]
fn a_dense_model_reads_its_layers_from_the_disk() {
    layers_from_the_disk(|weights| dense_lora("4", weights), Weights::Q4);
}

/// The same for weights in fp4.
#[test]
fn an_fp4_model_reads_its_layers_from_the_disk() {
    let store = |src: String| {
        let store = "  store q8 for frozen, fp4 for wte, *_w, lm_head;\n  steps ";
        src.replacen("  steps ", store, 1)
    };
    let new = |weights| dense_lora_from(&[("num_hidden_layers", "4")], 32, weights, store);
    let fp4 = |p: &&frugl_ir::ParamInfo| p.ty.dtype == DType::Fp4;
    assert!(new(Weights::Q8).step.params.iter().filter(fp4).count() > 7);
    layers_from_the_disk(new, Weights::Q8);
}

/// The same for weights of three values.
#[test]
fn a_ternary_model_reads_its_layers_from_the_disk() {
    let sizes = [
        ("num_hidden_layers", "4"),
        ("hidden_size", "128"),
        ("intermediate_size", "384"),
    ];
    let new = |weights| dense_lora_of(&sizes, 32, weights);
    layers_from_the_disk(new, Weights::Ternary);
}

fn layers_from_the_disk(new: impl Fn(Weights) -> Trainer, weights: Weights) {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let from = (weights == Weights::Ternary).then(|| of_three_values(&new(Weights::F32)));
    let new = || new(weights);
    let least = smallest(&mut new(), Target::Cuda);
    let mut in_memory = new();
    let all = in_memory.fit_for(Some(least), Target::Cuda).unwrap();
    let all = all.hosted.expect("no weights wait");
    assert!(all.disk == 0 && all.read == 0 && all.in_memory() == all.bytes);
    let mut few = new();
    few.host_memory = Some(1024);
    let e = few.plan_for(&few.step, Some(least), Target::Cuda);
    let e = e.expect_err("the step runs in 1 KiB").to_string();
    assert!(e.contains("Write --host-memory 1MiB or more"), "{e}");
    let budget = Some(least + least / 8);
    let fits = |room: &u64| {
        let mut t = new();
        t.host_memory = Some(*room);
        t.plan_for(&t.step, budget, Target::Cuda).is_ok()
    };
    // The least host memory that the step runs in.
    let room = (1..64).map(|i| i * all.bytes / 64).find(fits).unwrap();
    let (mut t, mut same_step) = (new(), new());
    t.host_memory = Some(room);
    let f = t.fit_for(budget, Target::Cuda).unwrap();
    let h = f.hosted.as_ref().expect("no weights wait");
    assert!(h.in_memory() <= room && h.disk > 0, "{room}: {h}");
    assert!(h.to_string().contains("on the disk"), "{h}");
    assert!(h.read > h.disk, "forward and backward read it: {h}");
    same_step.step = f.graph.clone();
    let runs = [&t, &same_step];
    let [got, want] = std::thread::scope(|scope| {
        let runs = runs.map(|t| scope.spawn(|| cuda_with_text(t, from.clone())));
        runs.map(|r| r.join().unwrap())
    });
    same(&got, &want);
    if weights != Weights::Q4 {
        let o = RunOptions {
            from,
            ..RunOptions::new(4, 3)
        };
        close_to_interpreter(&t, o, &got.0);
    }
}

/// The bytes of host memory that hold what is nowhere else, of the arena whose
/// part on the disk is `disk` bytes. The system can take back all others: they
/// are pages of a file that it has written. Where the file system `keeps_dirty` pages
/// those of the file say nothing, so only the rest of the arena counts.
#[cfg(target_os = "linux")]
fn needed(maps: &str, disk: u64, keeps_dirty: bool) -> u64 {
    let of_run = format!("/weights-{}-0x", std::process::id());
    // The dirty bytes of the mapping before and where it ends.
    let (mut before, mut last) = (0, "");
    // The range, whether it is the file, and the dirty bytes of this one.
    let (mut range, mut is_file, mut dirty) = ("", false, 0);
    for line in maps.lines().chain(["-"]) {
        let first = line.split(' ').next().unwrap();
        if first.contains('-') {
            let (from, to) = range.split_once('-').unwrap_or_default();
            if is_file {
                let of_file = if keeps_dirty { 0 } else { dirty };
                return of_file + if last == from { before } else { 0 };
            }
            (before, last, dirty) = (dirty, to, 0);
            range = first;
            let size = || {
                let (from, to) = first.split_once('-').unwrap();
                let at = |s| u64::from_str_radix(s, 16).unwrap();
                at(to) - at(from)
            };
            // That of a model in parts stays for the next run. Other tests of
            // this process may have such a file too.
            let file = line.contains(&of_run) || line.contains("/disk-");
            is_file = file && (disk..disk + (1 << 16)).contains(&size());
        } else if matches!(first, "Private_Dirty:" | "Shared_Dirty:") {
            let kib = line.split_whitespace().nth(1).unwrap();
            dirty += kib.parse::<u64>().unwrap() << 10;
        }
    }
    0
}

/// Whether the file system of the cache folder calls a page dirty that it has written
/// and nobody changed since. One in memory such as tmpfs does, as it has no other place
/// for the page. Each weight that a step reads from such a file looked like memory that
/// the run needs, by chance up to 1.5 MiB at the moment of a look.
#[cfg(target_os = "linux")]
fn keeps_dirty() -> bool {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn mmap(at: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn munmap(at: *mut u8, len: usize) -> i32;
    }
    const LEN: usize = 1 << 20;
    const READ: i32 = 1;
    const SHARED: i32 = 1;
    let dir = frugl_train::default_cache().unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("dirty-{}", std::process::id()));
    std::fs::write(&path, vec![1u8; LEN]).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    file.sync_all().unwrap();
    // SAFETY: a new mapping of an open file of this size, which nothing else uses. It is
    // read and goes before the file does.
    let (sum, maps) = unsafe {
        let at = mmap(std::ptr::null_mut(), LEN, READ, SHARED, file.as_raw_fd(), 0);
        assert_ne!(at as isize, -1, "cannot map {}", path.display());
        let sum: usize = (0..LEN)
            .step_by(4096)
            .map(|i| at.add(i).read_volatile() as usize)
            .sum();
        let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        assert_eq!(munmap(at, LEN), 0);
        (sum, maps)
    };
    std::fs::remove_file(&path).unwrap();
    assert_eq!(sum, LEN / 4096);
    let name = path.file_name().unwrap().to_str().unwrap();
    let mut lines = maps.lines().skip_while(|l| !l.ends_with(name)).skip(1);
    let mut lines = lines
        .by_ref()
        .take_while(|l| l.split(' ').next().unwrap().ends_with(':'));
    lines.any(|l| l.contains("_Dirty:") && !l.contains(" 0 kB"))
}

/// Pages of a file count as memory that the run needs only where the file system says
/// which ones it has written.
#[test]
#[cfg(target_os = "linux")]
fn pages_of_a_file_in_memory_are_not_what_a_run_needs() {
    let file = format!("/c/weights-{}-0x1 (deleted)", std::process::id());
    let maps = format!(
        "1000-3000 rw-p 0 00:00 0\nPrivate_Dirty: 8 kB\n\
         3000-7000 rw-s 0 00:19 7 {file}\nPrivate_Dirty: 12 kB\nShared_Dirty: 0 kB\n"
    );
    assert_eq!(needed(&maps, 0x4000, false), 20 << 10);
    assert_eq!(needed(&maps, 0x4000, true), 8 << 10);
}

/// Prints every mapping in `maps`, a copy of `/proc/self/smaps`, with more than
/// 256 KiB in memory: its range, its size, what of it is in memory and what
/// the system cannot take back, in KiB, and its name.
#[cfg(target_os = "linux")]
fn print_mappings(maps: &str) {
    let (mut head, mut size, mut rss, mut dirty) = ("", 0, 0, 0);
    let (mut all, mut all_dirty) = (0, 0);
    for line in maps.lines().chain(["-"]) {
        let mut words = line.split_whitespace();
        let first = words.next().unwrap_or_default();
        let kib = || line.split_whitespace().nth(1).unwrap().parse::<u64>();
        match first {
            "Size:" => size = kib().unwrap(),
            "Rss:" => rss = kib().unwrap(),
            "Private_Dirty:" | "Shared_Dirty:" => dirty += kib().unwrap(),
            _ if first.contains('-') => {
                if rss > 256 {
                    let range = head.split(' ').next().unwrap();
                    let name = head.split_whitespace().skip(5).collect::<Vec<_>>();
                    // The file of the arena comes right after the rest of it.
                    let end = format!("{}-", range.split('-').nth(1).unwrap());
                    let name = match name.is_empty() {
                        true if line.starts_with(&end)
                            && (line.contains("/weights-") || line.contains("/disk-")) =>
                        {
                            "the arena".to_string()
                        }
                        true => "no name".to_string(),
                        false => name.join(" "),
                    };
                    eprintln!("MAPPING {range} size {size} rss {rss} dirty {dirty} {name}");
                }
                (all, all_dirty) = (all + rss, all_dirty + dirty);
                (head, size, rss, dirty) = (line, 0, 0, 0);
            }
            _ => {}
        }
    }
    eprintln!("MAPPING all rss {all} dirty {all_dirty}");
}

/// The files of a model in another folder, for a run that opens one at a time.
#[cfg(target_os = "linux")]
pub struct Elsewhere(pub std::path::PathBuf);

#[cfg(target_os = "linux")]
impl frugl_train::Files for Elsewhere {
    fn head(&self, name: &str) -> Result<(std::fs::File, u64), String> {
        let file = self.bring(name)?;
        let bytes = file.metadata().map_err(|e| e.to_string())?.len();
        Ok((file, bytes))
    }

    fn bring(&self, name: &str) -> Result<std::fs::File, String> {
        std::fs::File::open(self.0.join(name)).map_err(|e| e.to_string())
    }

    /// The whole file holds each piece at its place.
    fn piece(&self, name: &str, _: std::ops::Range<u64>) -> Result<std::fs::File, String> {
        self.bring(name)
    }

    fn check(&self) -> Result<(), String> {
        Ok(())
    }

    fn left(&self) -> u64 {
        0
    }

    fn end(&self) {}

    fn model(&self) -> String {
        format!("{} {}", self.0.display(), std::process::id())
    }
}

/// Splits the safetensors file `whole` into `N` files in `dir`, the one that
/// `part` says for each tensor by its place and its name, and writes their
/// index to `index`.
#[cfg(target_os = "linux")]
fn split<const N: usize>(
    whole: &std::path::Path,
    dir: &std::path::Path,
    index: &std::path::Path,
    part: impl Fn(usize, &str) -> usize,
) {
    let mut st = frugl_train::safetensors::SafeTensors::open(whole).unwrap();
    // The characters of the text that the model learned.
    let vocab = st.meta("frugl.vocab").map_or(String::new(), |v| {
        format!(r#""__metadata__": {{"frugl.vocab": "{v}"}}"#)
    });
    let mut heads = [const { Vec::new() }; N];
    if !vocab.is_empty() {
        heads.fill(vec![vocab]);
    }
    let (mut data, mut map) = ([const { Vec::new() }; N], Vec::new());
    for (i, t) in st.tensors.clone().iter().enumerate() {
        let k = part(i, &t.name);
        let from = data[k].len();
        let values = st.read(t).unwrap();
        data[k].extend(values.iter().flat_map(|v| v.to_le_bytes()));
        let (name, shape, to) = (&t.name, &t.shape, data[k].len());
        heads[k].push(format!(
            r#""{name}": {{"dtype": "F32", "shape": {shape:?}, "data_offsets": [{from}, {to}]}}"#
        ));
        map.push(format!(r#""{name}": "{k}.safetensors""#));
    }
    for (k, (head, data)) in heads.iter().zip(data).enumerate() {
        let head = format!("{{{}}}", head.join(", "));
        let len = (head.len() as u64).to_le_bytes();
        let file = [&len[..], head.as_bytes(), &data].concat();
        std::fs::write(dir.join(format!("{k}.safetensors")), file).unwrap();
    }
    let map = format!(r#"{{"weight_map": {{{}}}}}"#, map.join(", "));
    std::fs::write(index, map).unwrap();
}

/// The memory that the system cannot take back stays within `--host-memory`
/// while a model loads from its file and in every step, and the losses are
/// those of the step without the limit. So it is for a model in two files that
/// are read one after another, each with some layers of every weight.
// Slow: builds and trains the same model with and without the limit.
#[test]
#[cfg(target_os = "linux")]
fn loading_and_steps_stay_within_the_host_memory() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let sizes = [
        ("hidden_size", "512"),
        ("intermediate_size", "4096"),
        ("num_hidden_layers", "12"),
        ("vocab_size", "8192"),
    ];
    let new = || dense_lora_of(&sizes, 32, Weights::Q4);
    let least = smallest(&mut new(), Target::Cuda);
    let (mut t, mut in_memory) = (new(), new());
    // Less than what waits in memory and one weight, which holds all layers.
    let limit = 13 << 20;
    t.host_memory = Some(limit);
    let mut f = t.fit_for(Some(least + least / 2), Target::Cuda).unwrap();
    let h = f.hosted.take().expect("no weights wait");
    eprintln!("{h}");
    assert!(h.disk > limit / 2, "{h}");
    // The same step with all that waits in memory.
    f.program.disk = 0;
    f.plan = frugl_plan::plan_for(&f.program, Target::Cuda);
    in_memory.use_plan(&f, Target::Cuda);
    let env = in_memory.start_env::<f32>(RunOptions::new(0, 7)).unwrap();
    let params = in_memory.checkpoint(env, 0).unwrap().params;
    let dir = std::env::temp_dir().join(format!("frugl-host-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("parts")).unwrap();
    let path = dir.join("m.safetensors");
    in_memory.write_safetensors(&params, &path, false).unwrap();
    drop(params);
    let index = dir.join("m.safetensors.index.json");
    split::<2>(&path, &dir.join("parts"), &index, |i, _| i % 2);

    // `at` hears of each step and then, with `true`, that they are done.
    let run = |t: &Trainer, path: &std::path::Path, at: &mut dyn FnMut(bool)| {
        let c = t.build_native(&portable(), device(), || {}).unwrap();
        let from = t.open_from(path).unwrap();
        let run = t.train_from(&c, from, RunOptions::new(4, 3), |_| at(false));
        at(true);
        run.unwrap().into_run()
    };
    let want = run(&in_memory, &path, &mut |_| {});
    let keeps_dirty = keeps_dirty();
    eprintln!("the file system keeps written pages dirty: {keeps_dirty}");
    for from in [&path, &index] {
        let in_parts = from == &index;
        t.files = in_parts.then(|| Arc::new(Elsewhere(dir.join("parts"))) as _);
        // The most while the model loads and the first step runs, and after that.
        let mut most = [0, 0].map(|n: u64| (n, String::new()));
        let (stepped, done) = (AtomicBool::new(false), AtomicBool::new(false));
        let got = std::thread::scope(|s| {
            let run = s.spawn(|| {
                run(&t, from, &mut |all| match all {
                    true => done.store(true, SeqCst),
                    false => stepped.store(true, SeqCst),
                })
            });
            while !run.is_finished() && !done.load(SeqCst) {
                let part = stepped.load(SeqCst) as usize;
                let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
                let now = needed(&maps, h.disk, keeps_dirty);
                // After the last step the run copies its params back.
                if !done.load(SeqCst) && now > most[part].0 {
                    most[part] = (now, maps);
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            run.join().unwrap()
        });
        assert_eq!(got.losses, want.losses, "in parts: {in_parts}");
        assert_eq!(got.env.params, want.env.params, "in parts: {in_parts}");
        for (when, (bytes, maps)) in ["loading", "a step"].iter().zip(&most) {
            eprintln!("PEAK {when}: {bytes} bytes of the arena");
            print_mappings(maps);
        }
        let most = most.map(|m| m.0);
        eprintln!(
            "in parts: {in_parts}, limit {limit}, loading {}, steps {} and {} of buffers",
            most[0], most[1], h.staged
        );
        assert!(most[0] > 0, "the arena was not found");
        // The buffers for what comes from the disk are made by the first step.
        let steps = most[1] + h.staged;
        for (when, most) in [("loading", most[0]), ("a step", steps)] {
            assert!(
                most <= limit * 11 / 10,
                "{when} needs {most} bytes of {limit}, in parts: {in_parts}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The files of a model in a folder, for a run that the file `fails` stops. It
/// writes down which come.
#[cfg(target_os = "linux")]
struct Counted {
    from: Elsewhere,
    fails: Option<&'static str>,
    left: u64,
    came: std::sync::Mutex<Vec<String>>,
}

#[cfg(target_os = "linux")]
impl frugl_train::Files for Counted {
    fn head(&self, name: &str) -> Result<(std::fs::File, u64), String> {
        self.from.head(name)
    }

    fn bring(&self, name: &str) -> Result<std::fs::File, String> {
        if self.fails == Some(name) {
            return Err(format!("{name} does not come"));
        }
        self.came.lock().unwrap().push(name.into());
        self.from.bring(name)
    }

    fn piece(&self, name: &str, range: std::ops::Range<u64>) -> Result<std::fs::File, String> {
        self.from.piece(name, range)
    }

    fn check(&self) -> Result<(), String> {
        self.from.check()
    }

    fn left(&self) -> u64 {
        self.left
    }

    fn end(&self) {}

    fn model(&self) -> String {
        self.from.model()
    }
}

/// Weights of three values that a run stored on the disk are there for the next
/// one, which learns the bits of a run that has all files.
#[test]
#[cfg(target_os = "linux")]
fn a_ternary_run_goes_on_with_the_weights_that_are_stored() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let sizes = [
        ("num_hidden_layers", "4"),
        ("hidden_size", "128"),
        ("intermediate_size", "384"),
    ];
    let new = |weights| dense_lora_of(&sizes, 32, weights);
    let params = of_three_values(&new(Weights::F32));
    let least = smallest(&mut new(Weights::Ternary), Target::Cuda);
    let mut t = new(Weights::Ternary);
    t.host_memory = Some(400 << 10);
    let f = t.fit_for(Some(least + least / 8), Target::Cuda).unwrap();
    let disk = f.hosted.expect("no weights wait").on_disk;
    let lies = |name: &str| {
        let on_disk = |w: &String| name.contains(&format!("{}_proj.weight", &w[..w.len() - 2]));
        disk.iter().any(on_disk) && !name.contains("lora")
    };
    assert!(lies("up_proj.weight") && !lies("k_proj.weight"));
    let dir = std::env::temp_dir().join(format!("frugl-stored-3-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("parts")).unwrap();
    let path = dir.join("m.safetensors");
    let index = dir.join("m.safetensors.index.json");
    t.write_safetensors(&params, &path, false).unwrap();
    // The first two files hold only what lies on the disk.
    split::<3>(&path, &dir.join("parts"), &index, |i, name| {
        match lies(name) {
            true => i % 2,
            false => 2,
        }
    });
    let c = t.build_native(&portable(), device(), || {}).unwrap();
    let mut run = |stop: bool| {
        let files = Arc::new(Counted {
            from: Elsewhere(dir.join("parts")),
            fails: None,
            left: u64::MAX,
            came: Default::default(),
        });
        t.files = Some(files.clone());
        let stopped = std::sync::atomic::AtomicBool::new(false);
        let o = RunOptions {
            stop: Some(&stopped),
            ..RunOptions::new(3, 3)
        };
        let after = |_: &frugl_train::Log| stopped.store(stop, std::sync::atomic::Ordering::SeqCst);
        let run = t.train_from(&c, t.open_from(&index).unwrap(), o, after);
        let run = run.unwrap().into_run();
        let came = files.came.lock().unwrap().len();
        (came, (run.losses, run.env.params))
    };
    let (came, want) = run(false);
    assert_eq!(came, 3);
    assert_eq!(run(true).0, 3);
    let (came, got) = run(false);
    assert_eq!(came, 1);
    assert!(got == want);
    let o = RunOptions {
        from: Some(params),
        ..RunOptions::new(3, 3)
    };
    let whole = t.run_c(&c, o, |_| {}).unwrap();
    assert!((whole.losses, whole.env.params) == want);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run that something ended leaves the weights that it stored on the disk. The
/// next one brings only the other files and learns the same bits, also after a run
/// that stores other values in the same places. A run that did all its steps leaves
/// nothing.
#[test]
#[cfg(target_os = "linux")]
fn a_run_goes_on_with_the_weights_that_are_stored() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let sizes = [("num_hidden_layers", "4")];
    let new = || dense_lora_of(&sizes, 32, Weights::Q4);
    let least = smallest(&mut new(), Target::Cuda);
    let mut t = new();
    t.host_memory = Some(300 << 10);
    let f = t.fit_for(Some(least + least / 8), Target::Cuda).unwrap();
    let on_disk = f.hosted.expect("no weights wait").on_disk;
    let env = t.start_env::<f32>(RunOptions::new(0, 7)).unwrap();
    let params = t.checkpoint(env, 0).unwrap().params;
    let dir = std::env::temp_dir().join(format!("frugl-stored-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("parts")).unwrap();
    let (path, index) = (
        dir.join("m.safetensors"),
        dir.join("m.safetensors.index.json"),
    );
    t.write_safetensors(&params, &path, false).unwrap();
    // The first two files hold only what lies on the disk.
    assert_eq!(on_disk, ["gate_w", "up_w", "down_w"]);
    split::<3>(&path, &dir.join("parts"), &index, |i, name| {
        match name.contains(".mlp.") && !name.contains("lora") {
            true => i % 2,
            false => 2,
        }
    });
    // A program that takes two weights from the tensors of each other.
    let mut swapped = dense_lora_from(&sizes, 32, Weights::Q4, |src| {
        let src = src
            .replace("gate_proj", "other")
            .replace("up_proj", "gate_proj");
        src.replace("other", "up_proj")
    });
    swapped.host_memory = t.host_memory;
    swapped
        .fit_for(Some(least + least / 8), Target::Cuda)
        .unwrap();
    let c = t.build_native(&portable(), device(), || {}).unwrap();
    // The files that came and what the run learned, with a stop after `stop` steps.
    let of = |t: &mut Trainer, start: &std::path::Path, fails, stop: Option<usize>| {
        let from = Elsewhere(dir.join("parts"));
        let files = Arc::new(Counted {
            from,
            fails,
            left: 1000,
            came: Default::default(),
        });
        t.files = Some(files.clone());
        // What the run before left makes room for the largest file.
        let params = t.open_from(start).unwrap();
        assert_eq!(params.room(), params.downloads().1 - 1000);
        let stopped = std::sync::atomic::AtomicBool::new(stop == Some(0));
        let o = RunOptions {
            stop: Some(&stopped),
            ..RunOptions::new(3, 3)
        };
        let run = t.open_from(start).and_then(|f| {
            let after = |_: &frugl_train::Log| {
                stopped.store(stop.is_some(), std::sync::atomic::Ordering::SeqCst)
            };
            t.train_from(&c, f, o, after)
        });
        let run = run.map(|r| r.into_run()).map(|r| (r.losses, r.env.params));
        (files.came.lock().unwrap().clone(), run)
    };
    let mut run = |fails, stop| of(&mut t, &index, fails, stop);
    // The index names the third file first.
    let all = ["2.safetensors", "1.safetensors", "0.safetensors"];
    let (came, want) = run(None, None);
    assert_eq!(
        (&came[..], want.is_ok()),
        (&all.map(String::from)[..], true)
    );
    // It deleted them after the last step.
    let (came, failed) = run(Some(all[2]), None);
    assert_eq!(came, all[..2]);
    assert_eq!(failed.unwrap_err(), "0.safetensors does not come");
    // It does not wait for the rest of the download.
    let (came, early) = run(None, Some(0));
    assert_eq!(came, all[..1]);
    assert!(
        early
            .unwrap_err()
            .starts_with("stopped before the first step")
    );
    // The third file has weights that are on the GPU.
    let (came, stopped) = run(None, Some(1));
    assert_eq!(came, [all[0], all[2]]);
    assert_eq!(stopped.unwrap().0, want.as_ref().unwrap().0[..1]);
    let (came, got) = run(None, None);
    assert_eq!(came, all[..1]);
    assert!(got == want);
    // A checkpoint that had the same weights in 8 bits, which round to others in 4.
    let named = |src: String| src.replace("model.safetensors", index.to_str().unwrap());
    let ck = dir.join("q8.ck");
    let q8 = dense_lora_from(&sizes, 32, Weights::Q8, named);
    let mut from = q8.open_from(&path).unwrap();
    let base = q8
        .base(&ck, &mut from)
        .unwrap()
        .expect("no weights are frozen");
    let c8 = q8.build_native(&portable(), Device::Cpu, || {}).unwrap();
    let mut learned = q8
        .train_from(&c8, from, RunOptions::new(1, 3), |_| {})
        .unwrap();
    learned.save_on(&base, &ck, 1).unwrap();
    let mut twice = dense_lora_from(&sizes, 32, Weights::Q4, named);
    twice.host_memory = t.host_memory;
    twice
        .fit_for(Some(least + least / 8), Target::Cuda)
        .unwrap();
    // Another run in between neither takes what the first one stored nor changes it.
    for (other, start) in [(&mut swapped, &index), (&mut twice, &ck)] {
        assert_eq!(of(&mut t, &index, None, Some(1)).0, all);
        assert_eq!(of(other, start, None, Some(1)).0, all);
        let (came, got) = of(&mut t, &index, None, None);
        assert_eq!(came, all[..1]);
        assert!(got == want);
        assert_eq!(of(other, start, None, None).0, all[..1]);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The caches of a text can need more than a step with weights in host
/// memory. More of them wait then, so that both fit. In a budget that has no
/// room for the text it is known before the run.
#[test]
fn weights_wait_to_make_room_for_text() {
    let deep = |layers: &str| {
        let long = [
            ("const T = 16;", "const T = 64;"),
            ("const maxT = 16;", "const maxT = 64;"),
            ("const L = 2; ", layers),
        ];
        lora(&[&LARGE[..], &long].concat(), Weights::Bf16)
    };
    let needs = |t: &Trainer, f: &frugl_plan::Fit| t.plan_run(f, None, true).unwrap().total_bytes();
    let hosted = |f: &frugl_plan::Fit| f.hosted.as_ref().unwrap().bytes;
    let new = || deep("const L = 12; ");
    let least = smallest(&mut new(), Target::Cuda);
    let most = new().fit_for(None, Target::Cuda).unwrap().total_bytes();
    let budget = least + (most - least) * 3 / 10;
    let (mut silent, mut t) = (new(), new());
    silent.write_no_text();
    let step = silent.fit_for(Some(budget), Target::Cuda).unwrap();
    assert!(needs(&new(), &step) > budget, "the text fits anyway");
    // Copies that start early take no memory from the caches, however much a
    // step has.
    let mut large = step.clone();
    large.plan.layout.transient_bytes += 1 << 30;
    for rows in [None, Some(4.into())] {
        let plan = |f| new().plan_run(f, rows, true).unwrap();
        let (a, b) = (plan(&step), plan(&large));
        assert_eq!(a.text_bytes, b.text_bytes);
        assert_eq!(a.rows_bytes, b.rows_bytes);
    }
    let both = t.fit_for(Some(budget), Target::Cuda).unwrap();
    let text = needs(&t, &both);
    assert!(text <= budget && hosted(&both) > hosted(&step));
    if have_cc() {
        let c = t.build_native(&portable(), device(), || {}).unwrap();
        let gpu = (c.arena_bytes - c.host_bytes) as u64;
        // The arena has a header and starts each part at a multiple of 64.
        assert!(gpu <= text - both.outside + 3 * 64, "{gpu} {text}");
    }

    let new = || deep("const L = 24; ");
    let least = smallest(&mut new(), Target::Cuda);
    let mut t = new();
    let fit = t.fit_for(Some(least), Target::Cuda).unwrap();
    assert!(needs(&t, &fit) > least);
}

/// Two GPUs train a copy of the step each or split its layers. Both take no
/// more than the budget on each GPU, also if weights of the copies wait in
/// host memory.
#[test]
fn both_ways_to_use_two_gpus_fit_in_each() {
    let deep = ("const L = 2; ", "const L = 6; ");
    let sums = ("  steps     200;", "  accumulate 2;\n  steps     200;");
    let new = |edits: &[_]| {
        let mut t = lora(&[&LARGE[..], &[deep], edits].concat(), Weights::Bf16);
        t.write_no_text();
        t
    };
    // The copies add up the gradients of a batch each.
    let copy = || {
        let mut t = new(&[sums]);
        t.devices = 2;
        t
    };
    let least = smallest(&mut copy(), Target::Cuda);
    let most = copy().fit_for(None, Target::Cuda).unwrap().total_bytes();
    let mut both = 0;
    for part in 0..4 {
        let budget = least + (most - least) * part / 4;
        let mut t = copy();
        let fit = t.fit_for(Some(budget), Target::Cuda).unwrap();
        let run = t.plan_run(&fit, None, false).unwrap();
        assert!(run.total_bytes() <= budget, "a copy: {run:?}, {budget}");
        if have_cc() && part < 2 {
            let c = t.build_native(&portable(), device(), || {}).unwrap();
            let gpu = (c.arena_bytes - c.host_bytes) as u64 + fit.outside;
            // The arena has a header and starts each part at a multiple of 64.
            assert!(gpu <= budget + 3 * 64, "a copy takes {gpu} of {budget}");
        }
        let Ok(split) = new(&[]).split_for(Some(budget), Target::Cuda) else {
            continue;
        };
        for card in &split {
            assert!(card.total_bytes() <= budget, "a split, {budget}");
        }
        both += usize::from(fit.hosted.is_some());
    }
    assert!(both > 0, "no budget has weights that wait and a split");
}

#[test]
fn bf16_weights_in_host_memory_give_the_same_bits() {
    same_bits_with_host_memory(Weights::Bf16, &[]);
}

/// CUDA steps store frozen weights in f16 unless the user says otherwise.
#[test]
fn f16_weights_in_host_memory_give_the_same_bits() {
    same_bits_with_host_memory(Weights::F16, &[]);
}

#[test]
fn q8_weights_in_host_memory_give_the_same_bits() {
    let accumulate = ("  steps     200;", "  accumulate 2;\n  steps     200;");
    same_bits_with_host_memory(Weights::Q8, &[&DROPOUT[..], &[accumulate]].concat());
}

#[test]
fn q4_weights_in_host_memory_give_the_same_bits() {
    same_bits_with_host_memory(Weights::Q4, &[]);
}

#[test]
fn fp4_weights_in_host_memory_give_the_same_bits() {
    same_bits_with_host_memory(Weights::Q8, &[FP4]);
}

#[test]
fn ternary_weights_in_host_memory_give_the_same_bits() {
    same_bits_with_host_memory(Weights::Ternary, &[]);
}

/// The scores of attention over 1,100 tokens take 55 MiB in each layer. A
/// step in a budget that has no room for them computes them again and runs
/// attention for some of the heads at a time. It gives the bits of the step
/// that keeps them, also with dropout on the scores, whose kernel needs to
/// know which head it is at, and if each head reads the scores of the one
/// before it.
#[test]
fn attention_in_parts_gives_the_same_bits() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let softmax = "softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1)";
    let dropout = format!("dropout({softmax}, 0.2)");
    let shift = format!("{softmax} + shift({softmax}, 1, axis=1)");
    for (what, scores, b) in [
        ("attention", softmax, 3),
        ("dropout on the scores", &dropout, 3),
        ("scores of the head before", &shift, 3),
        // The kernel that reads the head before is whole in one sequence.
        ("scores of the head before in one sequence", &shift, 1),
    ] {
        let mut src = TINY.to_string();
        for (from, to) in [
            ("const B = 8;", &*format!("const B = {b};")),
            ("const T = 16;", "const T = 1100;"),
            ("const maxT = 16;", "const maxT = 1100;"),
            (softmax, scores),
        ] {
            assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
            src = src.replacen(from, to, 1);
        }
        let m = frugl_front::compile(&src).unwrap();
        let text = RHYMES.repeat(2);
        let new = || {
            let mut t = mute(Trainer::from_texts(&m, &[text.as_str(); 2]).unwrap());
            t.allow = Allow::default();
            t
        };
        let (mut base, mut parts) = (new(), new());
        let whole = base.fit_for(None, Target::Cuda).unwrap();
        let count = |f: &frugl_plan::Fit| {
            let labels = f.program.kernels.iter().map(|k| &k.label);
            labels.filter(|l| l.contains(", part 1 of")).count()
        };
        let budget = match b {
            1 => smallest(&mut parts, Target::Cuda),
            _ => whole.total_bytes() * 6 / 10,
        };
        let f = parts.fit_for(Some(budget), Target::Cuda).unwrap();
        match b {
            1 => {
                let mut labels = f.program.kernels.iter().map(|k| &k.label);
                let split = labels.any(|l| l.starts_with("pad ") && l.contains(", part"));
                assert!(!split, "{what}");
            }
            _ => assert!(count(&f) > count(&whole), "{what}"),
        }
        if scores == softmax {
            assert!(!f.recompute.scores.is_empty(), "{}", f.recompute);
        }
        let o = RunOptions::new(1, 1);
        let got = cuda(&parts, &o);
        same(&cuda(&base, &o), &got);
        close(what, &got.0, &c_step(&new(), &o), 1e-3);
    }
}

/// A model with 8 query heads over 4 key/value heads that reads one sequence
/// of 800 tokens. The scores of a layer take 20 MiB. The optimizer is plain
/// SGD, so a step changes each param by its gradient.
const GROUPED: &str = "const V = 32; const C = 64; const L = 2; const NH = 8; const HS = C / NH;
    const NKV = 4; const G = NH / NKV; const KC = NKV * HS; const B = 1; const T = 800;
    model M {
      param wte: f32[V, C]      = normal(0.02);
      param q_w: f32[L, C, C]   = normal(0.2);
      param k_w: f32[L, KC, C]  = normal(0.2);
      param v_w: f32[L, KC, C]  = normal(0.2);
      param o_w: f32[L, C, C]   = normal(0.2);
      param u_w: f32[L, 2*C, C] = normal(0.2);
      param d_w: f32[L, C, 2*C] = normal(0.2);
    }
    fn attention(q: f32[B, T, C], k: f32[B, T, KC], v: f32[B, T, KC], idx: i32[B, T]) -> f32[B, T, C] {
      let turn = cos(arange(T)).reshape(T, 1);
      let q = q.reshape(B, T, NKV, G, HS).permute(0, 2, 3, 1, 4) * turn;
      let k = k.reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4) * turn;
      let v = v.reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
      let s = q @ k.T * (1.0 / sqrt(HS));
      let p = softmax(causal_mask(s), -1);
      return (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, C);
    }
    fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
      var x = m.wte[idx];
      for l in 0..L {
        x = x + attention(x @ m.q_w[l].T, x @ m.k_w[l].T, x @ m.v_w[l].T, idx) @ m.o_w[l].T;
        x = x + tanh(x @ m.u_w[l].T) @ m.d_w[l].T;
      }
      return x @ m.wte.T;
    }
    optimizer Sgd(lr: f32) { step(p, g, t) { p = p - lr * g; } }
    train t {
      model M;
      data train = tokens(\"a.txt\", B, T), val = tokens(\"a.txt\", B, T);
      loss mean(cross_entropy(forward(model, batch.idx), batch.tgt));
      optimizer Sgd(lr = 1.0);
      steps 1;
    }";

/// Trains [`GROUPED`] with `edits` for a step in its smallest budget, which
/// must be at most `most` bytes, and without a budget. Both give the same bits
/// on CUDA and in the interpreter, and CUDA's gradients are close to the
/// interpreter's.
fn grouped_in_parts(edits: &[(&str, &str)], most: u64) {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    grouped_in_budgets(edits, most);
}

/// Does what [`grouped_in_parts`] says and returns the plans without a budget
/// and in the smallest one.
fn grouped_in_budgets(edits: &[(&str, &str)], most: u64) -> [frugl_plan::Fit; 2] {
    let mut src = GROUPED.to_string();
    for (from, to) in edits {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src).unwrap();
    let text = RHYMES.repeat(2);
    let new = || mute(Trainer::from_texts(&m, &[text.as_str(); 2]).unwrap());
    let (mut base, mut least) = (new(), new());
    let whole = base.fit_for(None, Target::Cuda).unwrap();
    let budget = smallest(&mut least, Target::Cuda);
    assert!(budget <= most, "the smallest plan takes {budget} bytes");
    let small = least.fit_for(Some(budget), Target::Cuda).unwrap();
    let o = RunOptions::new(1, 0);
    let got = cuda(&least, &o);
    same(&cuda(&base, &o), &got);
    let interp = |t: &Trainer| {
        let mut logs = Vec::new();
        let run = t.run::<f32>(o.clone(), |l| logs.push(l.clone())).unwrap();
        (logs, run)
    };
    let want = interp(&base);
    same(&want, &interp(&least));
    close("grouped heads", &got.0, &want.0, 1e-4);
    let start = base.start_env::<f32>(o.clone()).unwrap();
    let params = got.1.env.params.iter().zip(&want.1.env.params);
    let trained = base.step.params.iter().map(|p| p.ty.dtype == DType::F32);
    let params = params.zip(&start.params).zip(trained);
    for ((got, want), start) in params.filter(|p| p.1).map(|p| p.0) {
        // A layer of a param is part of the whole param, which holds it.
        let [Some(got), Some(want), Some(start)] = [got, want, start].map(|p| p.as_ref()) else {
            continue;
        };
        let [got, want, start] = [got, want, start].map(|p| &p.data);
        let off = largest(got.iter().zip(want).map(|(g, w)| (g - w).abs() as f64));
        let most = largest(want.iter().zip(start).map(|(w, s)| (w - s).abs() as f64));
        // What the param rounds off when the step changes it.
        let round = f32::EPSILON as f64 * largest(start.iter().map(|s| s.abs() as f64));
        assert!(most > 0.0 && off <= 1e-3 * most + round, "{off} of {most}");
    }
    [whole, small]
}

#[test]
fn grouped_heads_of_one_sequence_run_in_parts() {
    grouped_in_parts(&[], 23_000_000);
}

/// Edits of [`GROUPED`] for a LoRA of the queries and 4 heads.
const QUERIES: [(&str, &str); 5] = [
    (
        "param o_w:",
        "param down: f32[L, 4, C] = normal(0.2);
      param up:  f32[L, C, 4]  = normal(0.2);
      param o_w:",
    ),
    (
        "attention(x @ m.q_w[l].T,",
        "attention(x @ m.q_w[l].T + (x @ m.down[l].T) @ m.up[l].T,",
    ),
    ("steps 1;", "freeze wte, *_w; steps 1;"),
    ("const NH = 8;", "const NH = 4;"),
    ("const NKV = 4;", "const NKV = 2;"),
];

/// How many matmuls of the heads of an attention `f` computes in f16, each
/// counted once if it runs in parts.
fn heads(f: &frugl_plan::Fit) -> usize {
    let half = |k: &&Arc<frugl_sched::Kernel>| match &k.body {
        frugl_sched::KernelBody::Gemm(g) => {
            g.batch > 1 && [&g.a, &g.b].iter().all(|m| m.dtype == DType::F16)
        }
        _ => false,
    };
    let labels = f.program.kernels.iter().filter(half).map(|k| &k.label);
    let once = |l: &&String| !l.contains(", part ") || l.contains(", part 1 of");
    labels.filter(once).count()
}

/// A LoRA step on `b` rows of `t` tokens multiplies `all` matmuls of the heads
/// of its attention in f16, in the largest plan and in the smallest.
fn heads_in_f16(b: usize, t: usize, all: usize) {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let size = [
        ("const B = 1;", &*format!("const B = {b};")),
        ("const T = 800;", &format!("const T = {t};")),
    ];
    let [whole, small] = grouped_in_budgets(&[&QUERIES[..], &size].concat(), 1 << 30);
    assert_eq!(heads(&whole), all);
    assert!(heads(&small) >= all);
}

/// The budgets that compute parts of the attention again give the same bits.
// Slow: it plans and runs a step in three budgets.
#[test]
fn a_lora_step_of_the_queries_gives_the_same_bits_in_each_budget() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let size = [
        ("const B = 1;", "const B = 16;"),
        ("const T = 800;", "const T = 256;"),
    ];
    let mut src = GROUPED.to_string();
    for (from, to) in QUERIES.iter().chain(&size) {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replace(from, to);
    }
    let m = frugl_front::compile(&src).unwrap();
    let text = RHYMES.repeat(2);
    let new = || mute(Trainer::from_texts(&m, &[text.as_str(); 2]).unwrap());
    let most = new().fit_for(None, Target::Cuda).unwrap().total_bytes();
    let least = smallest(&mut new(), Target::Cuda);
    let run = |budget| {
        let mut t = new();
        t.fit_for(Some(budget), Target::Cuda).unwrap();
        cuda(&t, &RunOptions::new(1, 0))
    };
    let first = run(most);
    for budget in [most - (most - least) / 8, least] {
        same(&first, &run(budget));
    }
}

/// The matmuls of a layer are the scores and the values of the forward pass,
/// then the gradients of the softmax, the queries, the values and the keys. The
/// first layer needs no gradient of the last two.
// Slow: it searches the smallest budget of a step with many ways to run.
#[test]
fn a_lora_step_multiplies_its_heads_in_f16() {
    heads_in_f16(16, 256, 4 + 6);
}

/// With more tokens the gradients of the scores are computed in parts and stay
/// in f32, and so do the products with them. The scores of each layer are
/// products of queries and keys that the step rounds to f16 itself.
#[test]
fn a_lora_step_keeps_gradients_in_parts_in_f32() {
    heads_in_f16(3, 800, 2 + 2 + 3);
}

/// Keys that a matmul picks from a table stay in f32, and so do the weights of
/// the attention with their dropout. The matmuls that read neither read f16, as
/// do the gradients of the picked keys and of the queries and keys, since the
/// step rounds queries, keys and values itself.
#[test]
fn a_lora_step_leaves_picked_keys_and_dropout_in_f32() {
    let softmax = "softmax(causal_mask(s), -1)";
    let dropout = format!("dropout({softmax}, 0.2)");
    let picked = "let q = q.reshape(B*NKV, G*T, HS);
      let k = k.reshape(B*NKV, T, HS)[(arange(B*NKV) as i32)];
      let s = (q @ k.T).reshape(B, NKV, G, T, T)";
    let size = [
        ("const B = 1;", "const B = 16;"),
        ("const T = 800;", "const T = 256;"),
    ];
    for (all, edit) in [(6, ("let s = q @ k.T", picked)), (7, (softmax, &*dropout))] {
        let mut src = GROUPED.to_string();
        for (from, to) in QUERIES.iter().chain(&size).chain([&edit]) {
            assert!(src.contains(from), "the program no longer has `{from}`");
            src = src.replacen(from, to, 1);
        }
        let m = frugl_front::compile(&src).unwrap();
        let mut t = Trainer::from_texts(&m, &[RHYMES.repeat(2).as_str(); 2]).unwrap();
        let f = t.fit_for(None, Target::Cuda).unwrap();
        assert_eq!(heads(&f), all);
    }
}

/// A token that is padding is left out of the attention and of the loss.
#[test]
fn a_padding_mask_runs_in_parts() {
    let edits = [
        (
            "let s =",
            "let pad = (idx == 3).reshape(B, 1, 1, 1, T); let s =",
        ),
        ("causal_mask(s)", "causal_mask(where(pad, -1e9, s))"),
        (
            "mean(cross_entropy(forward(model, batch.idx), batch.tgt))",
            "sum(cross_entropy(forward(model, batch.idx), batch.tgt) * where(batch.tgt == 3, 0.0, 1.0))
             / sum(where(batch.tgt == 3, 0.0, 1.0))",
        ),
    ];
    grouped_in_parts(&edits, 23_000_000);
}

/// Dropout after the attention and in the MLP.
#[test]
fn a_layer_with_dropout_runs_in_parts() {
    let edits = [
        ("idx) @ m.o_w[l].T;", "idx).dropout(0.2) @ m.o_w[l].T;"),
        ("tanh(x @ m.u_w[l].T)", "dropout(tanh(x @ m.u_w[l].T), 0.2)"),
    ];
    grouped_in_parts(&edits, 23_000_000);
}

/// The kernel of a dropout on the scores needs to know which head it is at, so
/// it does not run in parts. The kernels that compute them again do.
#[test]
fn dropout_on_scores_leaves_them_whole() {
    let softmax = "softmax(causal_mask(s), -1)";
    let dropout = format!("dropout({softmax}, 0.2)");
    grouped_in_parts(&[(softmax, &dropout)], 43_000_000);
}

#[test]
fn accumulated_steps_run_in_parts() {
    grouped_in_parts(&[("steps 1;", "steps 1; accumulate 2;")], 23_000_000);
}

/// Values of more than 16 MiB that are no scores of attention: a sum over
/// rows of 96 columns runs in one order, however large the budget is.
#[test]
fn a_budget_does_not_change_the_order_of_a_sum() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let src = "const V = 32; const C = 96; const L = 2; const B = 64; const T = 1024;
        model M {
          param w: f32[V, C] = normal(0.02);
          param a: f32[L, C] = ones;
          param b: f32[L, C] = zeros;
        }
        fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
          var x = m.w[idx];
          for l in 0..L {
            let y = tanh(x * m.a[l] + m.b[l]);
            x = x + y * softmax(y, -1);
          }
          return x[:, :, 0:V];
        }
        optimizer Sgd(lr: f32) { state m = zeros; step(p, g, t) { m = 0.9 * m + g; p = p - lr * m; } }
        train t {
          model M;
          data train = tokens(\"a.txt\", B, T), val = tokens(\"a.txt\", B, T);
          loss mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
          optimizer Sgd(lr = 0.1);
          steps 2;
        }";
    let m = frugl_front::compile(src).unwrap();
    let text = RHYMES.repeat(2);
    let new = || mute(Trainer::from_texts(&m, &[text.as_str(); 2]).unwrap());
    let (mut base, mut least) = (new(), new());
    base.fit_for(None, Target::Cuda).unwrap();
    let budget = smallest(&mut least, Target::Cuda);
    least.fit_for(Some(budget), Target::Cuda).unwrap();
    let o = RunOptions::new(2, 1);
    same(&cuda(&base, &o), &cuda(&least, &o));
}

/// Steps planned within the smallest budget that stores activations in
/// bf16 or f16, or optimizer state in int8, stay close to the C step.
#[test]
fn lower_precision_steps_are_close_to_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let o = RunOptions::new(20, 1);
    for (name, activations, optimizer) in [
        ("bf16", Some(DType::BF16), None),
        ("f16", Some(DType::F16), None),
        ("int8", None, Some(DType::I8)),
    ] {
        let allow = Allow {
            activations,
            optimizer,
        };
        // Each is fitted for the target it runs on.
        let mut c = mute(tiny(allow));
        let budget = smallest(&mut c, Target::Cpu);
        c.fit(Some(budget)).unwrap();
        let mut t = mute(tiny(allow));
        let budget = smallest(&mut t, Target::Cuda);
        let f = t.fit_for(Some(budget), Target::Cuda).unwrap();
        assert!(f.lowered.is_some() || f.quantized.is_some(), "{name}");
        let worst = close(name, &cuda(&t, &o).0, &c_step(&c, &o), 1e-3);
        eprintln!("{name}: 20 steps, largest loss error {worst:.1e} against C");
    }
}

/// The tiny program with a LoRA on the matmul of the queries, keys and
/// values and with every other param frozen.
fn tiny_lora(rank: usize) -> String {
    let params = format!(
        "  param lnf_b:  f32[C]          = zeros;\n  param lora_down: f32[L, {rank}, C] = normal(0.02);\n  param lora_up:   f32[L, 3*C, {rank}] = zeros;\n"
    );
    let lora = [
        (
            "  param lnf_b:  f32[C]          = zeros;\n",
            params.as_str(),
        ),
        (
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]))",
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.lora_down[l].T) @ m.lora_up[l].T)",
        ),
        ("  steps", "  freeze wte, wpe, *_w, *_b;\n  steps"),
    ];
    let mut src = TINY.to_string();
    for (from, to) in lora {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    src
}

/// LoRA on the tiny program with every other param frozen and stored in
/// bf16 or f16, or in q8 or q4 as QLoRA trains, stays close to the
/// interpreter and to C for 50 steps and an evaluation. Its GEMMs widen
/// the frozen weights for cuBLAS, which reads those in f16 as they are.
/// Those of bf16, f16 and q4 weights round the step's activations to f16.
#[test]
fn narrow_frozen_params_train_as_in_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let m = frugl_front::compile(&tiny_lora(4)).unwrap();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    for weights in [Weights::Bf16, Weights::F16, Weights::Q8, Weights::Q4] {
        let t = mute(Trainer::with_weights(&m, &dir, None, weights).unwrap());
        assert!(t.step.params.iter().any(|p| p.ty.dtype == weights.dtype()));
        let o = RunOptions::new(50, 3);
        let got = cuda(&t, &o);
        assert!(got.0.iter().any(|l| l.val.is_some()));
        let mut interp = Vec::new();
        t.run::<f32>(o.clone(), |l| interp.push(l.clone())).unwrap();
        let a = close("LoRA against the interpreter", &got.0, &interp, 1e-4);
        let b = close("LoRA against C", &got.0, &c_step(&t, &o), 1e-4);
        eprintln!(
            "{weights:?}, 50 steps: largest loss error {a:.1e} against the interpreter, {b:.1e} against C"
        );
    }
}

/// What frozen weights multiply can be small or large. A LoRA step trains
/// the same then, as in C.
#[test]
fn a_lora_trains_on_small_and_large_activations() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let src = tiny_lora(4);
    let from = "linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.lora_down[l].T) @ m.lora_up[l].T";
    let to = "(linear(sized(h), m.qkv_w[l], m.qkv_b[l] * SIZE) + (sized(h) @ m.lora_down[l].T) @ m.lora_up[l].T) * (1.0 / SIZE)";
    assert!(src.contains(from));
    let src = src.replacen(from, to, 1);
    for (size, weights) in [("0.00000001", Weights::F16), ("100000000.0", Weights::Q4)] {
        let sized = format!(
            "const SIZE = {size};\nfn sized[..S](h: f32[..S]) -> f32[..S] {{\n  return h * SIZE * exp(h * 0.01);\n}}\n"
        );
        let m = frugl_front::compile(&(sized + &src)).unwrap();
        let t = mute(Trainer::with_weights(&m, &dir, None, weights).unwrap());
        let o = RunOptions::new(5, 1);
        let what = format!("activations times {size} with {weights:?} weights");
        close(&what, &cuda(&t, &o).0, &c_step(&t, &o), 1e-4);
    }
}

/// A step rounds what frozen weights multiply to f16. The held-out loss is
/// computed in f32, also in a budget that computes it in pieces.
#[test]
fn a_budget_does_not_change_the_held_out_loss_of_a_lora() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let mut src = tiny_lora(4);
    for (from, to) in [
        ("const Vp = 32;", "const Vp = 8192;"),
        ("const T = 16;", "const T = 64;"),
        ("const maxT = 16;", "const maxT = 64;"),
        ("every 50 on val batches 4", "every 1 on val batches 1"),
    ] {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src).unwrap();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    for weights in [Weights::Bf16, Weights::F16] {
        let new = || {
            let mut t = Trainer::with_weights(&m, &dir, None, weights).unwrap();
            t.allow = Allow::default();
            t
        };
        let (mut base, mut least) = (new(), new());
        base.fit_for(None, Target::Cuda).unwrap();
        let budget = smallest(&mut least, Target::Cuda);
        let f = least.fit_for(Some(budget), Target::Cuda).unwrap();
        assert!(f.pieces.is_some());
        let o = RunOptions::new(1, 1);
        let want = cuda(&base, &o);
        assert!(want.0.iter().any(|l| l.val.is_some()));
        let got = cuda(&least, &o);
        // cuBLAS may add up a product of fewer rows in another order.
        match on_gpu() {
            true => drop(close("a LoRA in pieces", &got.0, &want.0, 1e-5)),
            false => same(&want, &got),
        }
    }
}

/// The smallest plan of a LoRA step computes activations again and stores
/// those that frozen weights multiply in f16, as the plan that keeps them
/// does. Both give the same bits.
#[test]
fn a_lora_step_gives_the_same_bits_in_its_smallest_budget() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let m = frugl_front::compile(&tiny_lora(12)).unwrap();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    for weights in [Weights::Bf16, Weights::F16, Weights::Q4] {
        let new = || {
            let mut t = mute(Trainer::with_weights(&m, &dir, None, weights).unwrap());
            t.allow = Allow::default();
            t
        };
        let (mut base, mut least) = (new(), new());
        base.fit_for(None, Target::Cuda).unwrap();
        let budget = smallest(&mut least, Target::Cuda);
        let f = least.fit_for(Some(budget), Target::Cuda).unwrap();
        assert!(
            !f.recompute.all.is_empty() || !f.recompute.worth.is_empty(),
            "{}",
            f.recompute
        );
        let o = RunOptions::new(30, 1);
        same(&cuda(&base, &o), &cuda(&least, &o));
    }
}

/// The tiny program with a LoRA and values that are large enough to be rounded
/// to f16 in the forward pass, after `edits`.
fn wide_lora(edits: &[(&str, &str)], weights: Weights) -> Trainer {
    let size = [
        ("const C = 32;", "const C = 512;"),
        ("const T = 16;", "const T = 32;"),
        ("const maxT = 16;", "const maxT = 32;"),
    ];
    let mut t = mute(lora(&[&size, edits].concat(), weights));
    t.allow = Allow::default();
    t
}

/// How many values the forward pass of `g` rounds to f16.
fn rounded(g: &frugl_ir::Graph) -> usize {
    rounded_in(g, frugl_ir::Phase::Forward)
}

fn rounded_in(g: &frugl_ir::Graph, phase: frugl_ir::Phase) -> usize {
    let half = |n: &&frugl_ir::Node| {
        n.op == frugl_ir::Op::Cast && n.ty.dtype == DType::F16 && n.origin.phase == phase
    };
    g.nodes.iter().filter(half).count()
}

/// A LoRA step for CUDA rounds the large values of its forward pass to f16, for
/// that pass too. The rounding is a part of the step: the interpreter gives the
/// same losses, and a budget that computes the values again gives the same
/// bits. With `f32_values` it rounds none.
#[test]
fn a_lora_step_rounds_its_large_forward_values() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    // The product with the frozen weights and that of the LoRA are one sum.
    let from = "linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.lora_down[l].T) @ m.lora_up[l].T";
    let to = "h @ m.qkv_w[l].T + (h @ m.lora_down[l].T) @ m.lora_up[l].T + m.qkv_b[l]";
    let [mut base, mut least, mut wide] = [(); 3].map(|_| wide_lora(&[(from, to)], Weights::F16));
    let whole = base.fit_for(None, Target::Cuda).unwrap();
    assert!(rounded(&whole.graph) >= 4, "{}", rounded(&whole.graph));
    wide.f32_values = true;
    let plain = wide.fit_for(None, Target::Cuda).unwrap();
    assert_eq!(rounded(&plain.graph), 0);
    assert_eq!(rounded_in(&plain.graph, frugl_ir::Phase::Backward), 0);
    let [half, full] = [&whole, &plain].map(|f| f.plan.layout.transient_bytes);
    assert!(half < full, "{half} bytes and {full} in f32");
    let budget = smallest(&mut least, Target::Cuda);
    let small = least.fit_for(Some(budget), Target::Cuda).unwrap();
    assert!(small.total_bytes() < whole.total_bytes());
    assert!(checks_first(&whole) && checks_first(&small));
    // The products are stored in f16 by the GEMMs of the frozen weights and of
    // the LoRA, and what reads them checks them.
    let narrow = |adds: bool| {
        let c = |k: &&std::sync::Arc<frugl_sched::Kernel>| {
            matches!(&k.body, frugl_sched::KernelBody::Gemm(m)
                if m.c.dtype == DType::F16 && (m.beta == 1.0) == adds)
        };
        whole.program.kernels.iter().filter(c).count()
    };
    assert!(narrow(false) >= 2 && narrow(true) >= 2);
    let o = RunOptions::new(3, 1);
    let got = cuda(&base, &o);
    same(&got, &cuda(&least, &o));
    let mut interp = Vec::new();
    base.run::<f32>(o.clone(), |l| interp.push(l.clone()))
        .unwrap();
    close("rounded values", &got.0, &interp, 1e-4);
    close("values in f32", &cuda(&wide, &o).0, &interp, 1e-2);
}

/// Whether each kernel of `f`, joined as they run, that may find a value too
/// large for f16 comes before all that write params or states, so that a step
/// that fails changed nothing. None that finds one writes them itself.
fn checks_first(f: &frugl_plan::Fit) -> bool {
    let p = frugl_codegen_cuda::joined_kernels(&f.program, &f.plan.layout);
    let writes = |k: &std::sync::Arc<frugl_sched::Kernel>| {
        let stored = k.writes();
        (stored.iter()).any(|&b| p.buffer(b).kind.is_persistent())
    };
    let first = p.kernels.iter().position(writes).unwrap();
    p.kernels[first..].iter().all(|k| match &k.body {
        frugl_sched::KernelBody::Loop(l) => {
            (l.passes.iter()).all(|p| p.finite.is_empty() && p.stores.iter().all(|s| !s.checked))
        }
        _ => true,
    })
}

/// Whether the backward pass of `f` starts a kernel of its own as they run
/// joined. The status of one that finds a value too large then says whether a
/// smaller scale can help.
fn backward_starts_a_kernel(f: &frugl_plan::Fit) -> bool {
    let first = |p: &frugl_sched::KernelProgram| {
        let back =
            |k: &&std::sync::Arc<frugl_sched::Kernel>| k.origin.phase == frugl_ir::Phase::Backward;
        p.kernels.iter().find(back).unwrap().label.clone()
    };
    let p = frugl_codegen_cuda::joined_kernels(&f.program, &f.plan.layout);
    first(&p).starts_with(&first(&f.program))
}

/// The large gradients of a LoRA step are rounded to f16 too, times a scale. In
/// a step whose gradients do not fit with the first scale, that is halved until
/// they do. The run then has the bits of one that starts with the scale it gets
/// to, also in a small budget and with accumulated gradients. A checkpoint keeps
/// the scale, so a resumed run has the bits of one that goes on.
#[test]
fn a_gradient_too_large_for_f16_halves_the_scale() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    // The gradient of the product is 10^4 times that of what reads it.
    let large = (
        "linear(h, m.qkv_w[l], m.qkv_b[l])",
        "((h * 1e-4) @ m.qkv_w[l].T * 1e4 + m.qkv_b[l])",
    );
    let twice = ("  steps ", "  accumulate 2;\n  steps ");
    for (n, edits) in [&[large][..], &[large, twice]].into_iter().enumerate() {
        let mut t = wide_lora(edits, Weights::F16);
        let fit = t.fit_for(None, Target::Cuda).unwrap();
        assert!(rounded_in(&fit.graph, frugl_ir::Phase::Backward) >= 4);
        assert!(checks_first(&fit) && backward_starts_a_kernel(&fit));
        let dir = std::env::temp_dir().join(format!("frugl-scale-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let c = t.build_native(&portable(), device(), || {}).unwrap();
        // The run to step `to` from `from`, and the text of its checkpoint up to
        // the first tensor.
        let run = |from: Option<&std::path::Path>, steps: u64, to: &str| {
            let o = RunOptions::new(steps, 1);
            let mut logs = Vec::new();
            let log = |l: &Log| logs.push(l.clone());
            let mut run = match from {
                Some(from) => {
                    let ck = t.open_checkpoint(from).unwrap();
                    t.resume_from(&c, ck, o, log).unwrap()
                }
                None => t.train_c(&c, o, log).unwrap(),
            };
            let path = dir.join(to);
            let step = logs.last().unwrap().step;
            run.save_as(&frugl_train::Saves::All, &path, step).unwrap();
            (logs, run.into_run())
        };
        let scale = |file: &str| -> Option<u64> {
            let bytes = std::fs::read(dir.join(file)).unwrap();
            let text = String::from_utf8_lossy(&bytes);
            let line = text.lines().find_map(|l| l.strip_prefix("scale "));
            line.map(|n| n.parse().unwrap())
        };
        let whole = run(None, 3, "whole");
        let got = scale("whole").expect("the scale was halved");
        assert!((1..1 << 16).contains(&got), "{got}");

        // Two runs, one after the other.
        run(None, 1, "first");
        assert_eq!(scale("first"), Some(got));
        let rest = run(Some(&dir.join("first")), 2, "rest");
        assert_eq!(rest.0, whole.0[1..]);
        assert_eq!(rest.1.env.params, whole.1.env.params);
        assert_eq!(rest.1.env.states, whole.1.env.states);

        // One that starts with the scale.
        let new = Env::<f32>::try_new(&t.step, 1).unwrap();
        let start = dir.join("start");
        t.checkpoint(new, 0).unwrap().write(&start).unwrap();
        let bytes = std::fs::read(&start).unwrap();
        let at = bytes.windows(7).position(|w| w == b"step 0\n").unwrap() + 7;
        let line = format!("scale {got}\n");
        let bytes = [&bytes[..at], line.as_bytes(), &bytes[at..]].concat();
        std::fs::write(&start, bytes).unwrap();
        same(&run(Some(&start), 3, "from"), &whole);
        std::fs::remove_dir_all(&dir).unwrap();

        let mut least = wide_lora(edits, Weights::F16);
        let budget = smallest(&mut least, Target::Cuda);
        let small = least.fit_for(Some(budget), Target::Cuda).unwrap();
        assert!(small.total_bytes() < fit.total_bytes());
        assert!(checks_first(&small) && backward_starts_a_kernel(&small));
        same(&cuda(&least, &RunOptions::new(3, 1)), &whole);
        let mut wide = wide_lora(edits, Weights::F16);
        wide.f32_values = true;
        wide.fit_for(None, Target::Cuda).unwrap();
        close(
            "f32 gradients",
            &whole.0,
            &cuda(&wide, &RunOptions::new(3, 1)).0,
            1e-2,
        );
    }
}

/// The backward pass stays in f32 if a scale of the gradient of the
/// cross-entropy is not one of every gradient, as with a loss of another kind,
/// and on several devices, which cannot run a batch again on their own.
#[test]
fn a_lora_step_that_cannot_scale_keeps_its_gradients_in_f32() {
    let backward = |edits: &[(&str, &str)], devices: usize| {
        let mut t = wide_lora(edits, Weights::F16);
        t.devices = devices;
        let g = t.fit_for(None, Target::Cuda).unwrap().graph;
        assert!(rounded(&g) >= 4);
        rounded_in(&g, frugl_ir::Phase::Backward)
    };
    let whole =
        "  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));";
    let more = "  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V)) \
                + 1e-3 * mean(forward(model, batch.idx) * forward(model, batch.idx));";
    let twice = ("  steps ", "  accumulate 2;\n  steps ");
    assert!(backward(&[twice], 1) > 0);
    assert_eq!(backward(&[twice], 2), 0);
    assert_eq!(backward(&[(whole, more)], 1), 0);
}

/// A gradient that does not fit f16 with any scale stops the step.
#[test]
fn a_gradient_too_large_for_every_scale_names_the_option() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let from = "linear(h, m.qkv_w[l], m.qkv_b[l])";
    let to = "((h * 1e-12) @ m.qkv_w[l].T * 1e12 + m.qkv_b[l])";
    let mut t = wide_lora(&[(from, to)], Weights::F16);
    t.fit_for(None, Target::Cuda).unwrap();
    let c = t.build_native(&portable(), device(), || {}).unwrap();
    let e = (t.run_c(&c, RunOptions::new(1, 1), |_| {})).err().unwrap();
    assert!(
        e.contains("a gradient is too large") && e.contains("--matmul f32"),
        "{e}"
    );
}

/// A forward value that f16 cannot hold stops the step with an error that says
/// how to train, and with that option the step runs.
#[test]
fn a_forward_value_too_large_for_f16_names_the_option() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let from = "linear(h, m.qkv_w[l], m.qkv_b[l])";
    let large = "linear(h * 1e6 * exp(h * 0.01), m.qkv_w[l], m.qkv_b[l]) * 1e-6";
    for f32_values in [false, true] {
        let mut t = wide_lora(&[(from, large)], Weights::F16);
        t.f32_values = f32_values;
        t.fit_for(None, Target::Cuda).unwrap();
        let c = t.build_native(&portable(), device(), || {}).unwrap();
        let run = t.run_c(&c, RunOptions::new(1, 1), |_| {});
        match f32_values {
            true => drop(run.unwrap()),
            // It is no gradient, so the step does not run again.
            false => {
                let e = run.err().unwrap();
                assert!(e.contains("an activation is too large"), "{e}");
                assert!(e.contains("again with --matmul f32"), "{e}");
            }
        }
    }
}

/// A matmul whose operands f16 holds and whose sums it does not stops the step
/// too: in the loop that reads its result, or if only another matmul reads that,
/// in the loop that reads the result of the other one.
#[test]
fn a_product_too_large_for_f16_stops_the_step() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let products = [
        (
            (
                "linear(h, m.qkv_w[l], m.qkv_b[l])",
                "qkv_w[l].T + m.qkv_b[l]",
            ),
            ("3*C, C]  = normal(0.02)", "3*C, C]  = normal(1.0)"),
        ),
        (
            ("gelu(linear(h, m.fc_w[l], m.fc_b[l]))", "fc_w[l].T"),
            ("4*C, C]  = normal(0.02)", "4*C, C]  = normal(1.0)"),
        ),
    ];
    for ((from, by), (weights, ones)) in products {
        for (x, fits) in [("1e2", true), ("6e3", false)] {
            let to = format!("((h * {x} * exp(h * 0.01)) @ m.{by})");
            let mut t = wide_lora(&[(from, &to), (weights, ones)], Weights::F16);
            t.fit_for(None, Target::Cuda).unwrap();
            let c = t.build_native(&portable(), device(), || {}).unwrap();
            let run = t.run_c(&c, RunOptions::new(1, 1), |_| {});
            match fits {
                true => drop(run.unwrap()),
                false => assert!(run.err().unwrap().contains("--matmul f32")),
            }
        }
    }
}

/// Frozen weights that a matmul first unpacks to f16 store their products in
/// f16 too.
#[test]
fn unpacked_weights_store_their_products_in_f16() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    for weights in [Weights::Bf16, Weights::Q4] {
        let mut t = wide_lora(&[], weights);
        let f = t.fit_for(None, Target::Cuda).unwrap();
        let narrow = f.program.kernels.iter().filter(|k| {
            matches!(&k.body, frugl_sched::KernelBody::Gemm(m)
                if m.c.dtype == DType::F16 && m.b.dtype != DType::F16 && m.b.dtype != DType::F32)
        });
        assert!(narrow.count() >= 6);
        let o = RunOptions::new(1, 1);
        let mut interp = Vec::new();
        t.run::<f32>(o.clone(), |l| interp.push(l.clone())).unwrap();
        close("unpacked weights", &cuda(&t, &o).0, &interp, 1e-4);
    }
}

/// Two adapters that read the same value in each layer, with every other
/// param frozen: the planned step joins their products, the gradients of
/// their first matrices and their parts of the gradient of the value. It
/// stays close to C for 30 steps, without a budget, in the smallest one,
/// and with gradients that are accumulated and clipped, which are read
/// later.
#[test]
fn joined_adapters_train_as_in_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let adapters = [
        (
            "  param lnf_b:  f32[C]          = zeros;\n",
            "  param lnf_b:  f32[C]          = zeros;\n  param down1: f32[L, 4, C] = normal(0.02);\n  param up1: f32[L, 3*C, 4] = zeros;\n  param down2: f32[L, 6, C] = normal(0.02);\n  param up2: f32[L, 3*C, 6] = zeros;\n",
        ),
        (
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]))",
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.down1[l].T) @ m.up1[l].T + (h @ m.down2[l].T) @ m.up2[l].T)",
        ),
        ("  steps", "  freeze wte, wpe, *_w, *_b;\n  steps"),
    ];
    let gathered = ("  steps", "  accumulate 2;\n  clip_grad_norm 1.0;\n  steps");
    let gemms = |t: &Trainer, target: Target| {
        let p = frugl_sched::schedule_for(&t.step, target).unwrap();
        let gemm =
            |k: &&Arc<frugl_sched::Kernel>| matches!(k.body, frugl_sched::KernelBody::Gemm(_));
        p.kernels.iter().filter(gemm).count()
    };
    // The first layer has no gradient of the value, as the embeddings are
    // frozen.
    for (name, edits, budget, saved) in [
        ("no budget", &adapters[..], false, 2 * 2 + 1),
        ("the smallest budget", &adapters[..], true, 2),
        (
            "accumulation",
            &[&adapters[..], &[gathered]].concat()[..],
            false,
            2 * 2 + 1,
        ),
    ] {
        let mut t = mute(trainer(TINY, edits, Allow::default()));
        let budget = budget.then(|| smallest(&mut t, Target::Cuda));
        let o = RunOptions::new(30, 5);
        let want = c_step(&t, &o);
        t.fit_for(budget, Target::Cuda).unwrap();
        let fewer = gemms(&t, Target::Gpu) - gemms(&t, Target::Cuda);
        eprintln!("{name}: {fewer} fewer GEMMs");
        assert!(fewer >= saved, "{name}: {fewer} fewer GEMMs");
        let worst = close(name, &cuda(&t, &o).0, &want, 1e-4);
        eprintln!("{name}: 30 steps, largest loss error {worst:.1e} against C");
    }
}

/// Adapters written as `(h @ a) @ b` multiply the same activation in the
/// forward and the backward pass. A budget that computes it again moves
/// the two apart and gives the same bits.
#[test]
fn adapters_in_either_order_give_the_same_bits_in_a_budget() {
    let adapters = [
        ("const C = 32;", "const C = 512;"),
        (
            "  param lnf_b:  f32[C]          = zeros;\n",
            "  param lnf_b:  f32[C]          = zeros;\n  param down: f32[L, C, 4] = normal(0.02);\n  param up: f32[L, 4, 3*C] = normal(0.02);\n",
        ),
        (
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]))",
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.down[l]) @ m.up[l])",
        ),
        ("  steps", "  freeze wte, wpe, *_w, *_b;\n  steps"),
    ];
    let mut t = trainer(TINY, &adapters, Allow::default());
    let step = t.step.clone();
    t.fit_for(None, Target::Cuda).unwrap();
    let o = RunOptions::new(5, 1);
    let whole = cuda(&t, &o);
    t.step = step;
    let least = smallest(&mut t, Target::Cuda);
    t.fit_for(Some(least), Target::Cuda).unwrap();
    same(&whole, &cuda(&t, &o));
}

/// The gradient of the logits is that of the C backend where the logit of
/// the target is masked with a large negative value or an infinity. It takes
/// about 15 seconds, since each mask compiles a step for both.
#[test]
fn masked_targets_train_as_in_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let head = "return layernorm(x, m.lnf_w, m.lnf_b) @ m.wte.T;";
    let loss = "mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V))";
    let without = "mean(where(batch.tgt == 5, 0.0, cross_entropy(forward(model, batch.idx), batch.tgt, classes = V)))";
    for (mask, loss_of) in [("1e9", loss), ("1e38 * 100.0", without)] {
        let masked = format!(
            "let z = layernorm(x, m.lnf_w, m.lnf_b) @ m.wte.T;\n  return where(arange(Vp) == 5, 0.0 * z - {mask}, z);"
        );
        let edits = [
            (head, masked.as_str()),
            (loss, loss_of),
            ("AdamW(lr = 3e-3, wd = 0.1)", "SGD(lr = 0.1)"),
            (
                "train tiny {",
                "optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }\n\ntrain tiny {",
            ),
        ];
        let t = trainer(TINY, &edits, Allow::default());
        let o = RunOptions::new(1, 1);
        let [got, want] = [device(), Device::Cpu].map(|d| native(&t, &o, d).1.env.params);
        let floats = |p: Vec<Option<frugl_interp::Tensor<f32>>>| {
            p.into_iter().flatten().flat_map(|p| p.data)
        };
        let (got, want) = (floats(got), floats(want));
        let worst = got.zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, |w, d| {
            assert!(!d.is_nan(), "a param is NaN with a mask of {mask}");
            f32::max(w, d)
        });
        assert!(worst < 1e-5, "{worst:.1e} from C with a mask of {mask}");
    }
}
