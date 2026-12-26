//! Training with the step's kernels on the GPU. The losses stay close to the
//! interpreter's and the C step's, two runs give the same bits, resuming
//! continues a run exactly, and steps that recompute, store activations in
//! bf16 or f16 or store optimizer state in int8 train as they do in C. Tests
//! pass with a note when there is no `cc` or no Metal device, unless
//! `FRUGL_REQUIRE_TOOLS=1` is set.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_interp::{Env, Float};
use frugl_ir::DType;
use frugl_plan::{Allow, FitError};
use frugl_sched::Target;
use frugl_train::{
    Batch, COptions, Checkpoint, Device, Feed, Log, NewOptions, Run, RunOptions, Sampling, Saved,
    SavedData, Trainer, Weights, hf_program,
};
use tools::{have_cc, have_metal, largest};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const GPT_3M: &str = include_str!("../../../bench/gpt_3m.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// True if the tests can build and run Metal steps, or else says why not.
fn can_run() -> bool {
    if have_cc() && have_metal() {
        return true;
    }
    eprintln!("skipped, needs `cc` and a Metal device");
    false
}

/// A program trained on the nursery rhymes, with the given storage `allow`.
fn trainer(src: &str, allow: Allow) -> Trainer {
    let m = frugl_front::compile(src).unwrap();
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    t.allow = allow;
    t
}

/// The tiny program with one layer, 16 channels and smaller batches, as
/// in train.rs.
fn small() -> Trainer {
    small_with(&[])
}

/// [`small`] with `edits`.
fn small_with(edits: &[(&str, &str)]) -> Trainer {
    let mut src = TINY.to_string();
    let sizes = [
        ("const C = 32;", "const C = 16;"),
        ("const L = 2; ", "const L = 1; "),
        ("const B = 8; ", "const B = 4; "),
        ("const T = 16;", "const T = 8;"),
    ];
    for &(from, to) in sizes.iter().chain(edits) {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    trainer(&src, Allow::default())
}

fn interp<F: Float>(t: &Trainer, o: &RunOptions) -> (Vec<Log>, Run<F>) {
    let mut logs = Vec::new();
    let run = t.run::<F>(o.clone(), |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

/// Trains with the C step and its portable GEMM, or with `metal` on the
/// GPU with the tiled GEMM. Only the GEMMs of the 3.2M GPT have enough
/// tiles to run tiled.
fn native(t: &Trainer, o: &RunOptions, metal: bool) -> (Vec<Log>, Run<f32>) {
    let opts = COptions {
        portable_gemm: !metal,
        ..COptions::default()
    };
    let c = if metal {
        t.build_metal(&opts)
    } else {
        t.build_c(&opts)
    };
    let mut logs = Vec::new();
    let run = t
        .run_c(&c.unwrap(), o.clone(), |l| logs.push(l.clone()))
        .unwrap();
    (logs, run)
}

fn metal(t: &Trainer, o: &RunOptions) -> (Vec<Log>, Run<f32>) {
    native(t, o, true)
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
            assert!(
                e < tol,
                "{what} step {}: Metal {gv}, reference {wv}",
                g.step
            );
            worst = worst.max(e);
        }
        assert_eq!(g.val.is_some(), w.val.is_some());
    }
    worst
}

/// With the whole step on the GPU, the losses stay close to the
/// interpreter's. Two runs give the same bits.
#[test]
fn tiny_is_close_to_the_interpreter() {
    if !can_run() {
        return;
    }
    let t = small();
    let o = RunOptions::new(50, 2);
    let want = interp::<f32>(&t, &o).0;
    let got = metal(&t, &o);
    same(&got, &metal(&t, &o));
    let worst = close("tiny", &got.0, &want, 1e-4);
    eprintln!("50 steps, two runs identical: max relative loss error {worst:.1e}");
}

/// A loss that divides by the targets that count, in a step of 2 batches:
/// the loss of each step stays close to the interpreter's, where 3 targets
/// count in the first batch and 25 in the second. The step keeps the sums of
/// the losses and of these numbers in states of one element. accumulate.rs
/// checks the weights themselves.
#[test]
fn accumulation_weighs_every_target_the_same() {
    if !can_run() {
        return;
    }
    let masked = [
        (
            "mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));",
            "sum(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V) * batch.mask) / sum(batch.mask);",
        ),
        ("  steps     200;", "  accumulate 2;\n  steps     200;"),
    ];
    let t = small_with(&masked);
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
    let worst = close("targets", &metal(&t, &o).0, &interp, 1e-4);
    eprintln!("30 steps: largest loss error {worst:.1e} against the interpreter");
}

/// The 3.2M-param GPT of bench/ stays close to the C step. Two runs
/// give the same bits. Its losses are sensitive to rounding: from step 14
/// on, those of the C step with Accelerate differ from the portable GEMM's
/// by up to 6e-4, and the GPU's by up to 4e-3.
#[test]
fn gpt_3m_is_close_to_c() {
    if !can_run() {
        return;
    }
    let t = trainer(GPT_3M, Allow::default());
    let o = RunOptions::new(50, 0);
    let want = native(&t, &o, false).0;
    let got = metal(&t, &o);
    same(&got, &metal(&t, &o));
    close("gpt_3m", &got.0[..10], &want[..10], 1e-3);
    let worst = close("gpt_3m", &got.0, &want, 1e-2);
    eprintln!("gpt_3m: 50 steps, two runs identical: max relative loss error {worst:.1e}");
}

/// Training 30 steps, saving and resuming for 20 more gives exactly the
/// losses and values of training 50 steps on the GPU.
#[test]
fn resuming_continues_the_run_exactly() {
    if !can_run() {
        return;
    }
    let t = small();
    let whole = metal(&t, &RunOptions::new(50, 4));
    let first = metal(&t, &RunOptions::new(30, 4));
    let ck = t.checkpoint(first.1.env, 30).unwrap();
    let o = RunOptions {
        resume: Some(ck.clone()),
        ..RunOptions::new(20, 4)
    };
    let rest = metal(&t, &o);
    assert_eq!(rest.0[..], whole.0[30..]);
    assert_eq!(rest.1.env.params, whole.1.env.params);
    assert_eq!(rest.1.env.states, whole.1.env.states);
}

/// A run on the GPU saves its checkpoint and then samples where its params
/// are, as `frugl train` does. The checkpoint holds the trained values and
/// sampling from it gives the same text, in the step's arena and with the
/// models that sample on their own, as `frugl sample` does.
#[test]
fn runs_save_then_sample() {
    if !can_run() {
        return;
    }
    let t = small();
    let opts = COptions {
        portable_gemm: false,
        ..COptions::default()
    };
    let c = t.build_metal(&opts).unwrap();
    let o = RunOptions::new(10, 0);
    let s = Sampling {
        prompt: "mary ".into(),
        tokens: 20,
        temperature: 0.0,
        seed: 0,
    };
    let path = std::env::temp_dir().join(format!("frugl-metal-{}.ck", std::process::id()));
    let mut run = t.train_c(&c, o.clone(), |_| {}).unwrap();
    run.save(&path, 10).unwrap();
    let text = run.sample(&s).unwrap();
    drop(run);
    let ck = Checkpoint::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(ck.step, 10);
    let params = ck.params.clone();
    let env = t.restore::<f32>(ck).unwrap();
    let want = metal(&t, &o).1.env;
    assert_eq!(env.params, want.params);
    assert_eq!(env.states, want.states);
    assert_eq!(text.chars().count(), 20);
    assert_eq!(t.sample_c(&c, &env, &s).unwrap(), text);
    let sampler = t
        .build_sampler(&opts, Device::Metal, Weights::F32, || {})
        .unwrap();
    assert_eq!(t.sample_from(&sampler, params.clone(), &s).unwrap(), text);
    // With bf16 weights the GEMMs widen each weight where they read it, so
    // the text is that of f32 weights rounded to bf16.
    let bf16 = t
        .build_sampler(&opts, Device::Metal, Weights::Bf16, || {})
        .unwrap();
    let rounded: Vec<_> = (params.iter())
        .map(|p| Saved {
            data: p.data.clone().into_bf16(),
            ..p.clone()
        })
        .collect();
    assert_eq!(
        t.sample_from(&bf16, params, &s).unwrap(),
        t.sample_from(&sampler, rounded, &s).unwrap()
    );
}

/// With q8 and q4 weights the Metal sampler generates the text of the f32
/// sampler on the params rounded as q8 and q4 store them, since the GEMV
/// and the GEMMs widen each weight where they read it. The params are
/// drawn and scaled up, so that the text depends on small changes of the
/// weights.
#[test]
fn quantized_weights_sample_as_f32_on_rounded_params() {
    if !can_run() {
        return;
    }
    let t = trainer(TINY, Allow::default());
    let opts = COptions::default();
    let f32 = t
        .build_sampler(&opts, Device::Metal, Weights::F32, || {})
        .unwrap();
    let scale = |p: Saved| Saved {
        data: SavedData::F32(p.data.to_f32().iter().map(|v| v * 25.0).collect()),
        ..p
    };
    let drawn = t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap().params;
    let params: Vec<Saved> = drawn.into_iter().map(scale).collect();
    for weights in [Weights::Q8, Weights::Q4] {
        let q = t
            .build_sampler(&opts, Device::Metal, weights, || {})
            .unwrap();
        let mut stored = params.clone();
        t.store_weights(&mut stored, weights);
        for temperature in [0.0, 0.8] {
            let s = Sampling {
                prompt: "mary ".into(),
                tokens: 40,
                temperature,
                seed: 5,
            };
            assert_eq!(
                t.sample_from(&q, params.clone(), &s).unwrap(),
                t.sample_from(&f32, stored.clone(), &s).unwrap(),
                "{weights:?} at temperature {temperature}"
            );
        }
    }
}

/// A mixture of experts, the model of `frugl new` for the config of
/// qwen3_moe.rs with a context of 16, gives C's logits on Metal with bf16
/// and q4 weights, after a prefill of the first tokens and after each
/// token fed alone. The matmuls of the experts run as C
/// functions between the GPU's kernels.
#[test]
fn mixture_of_experts_decodes_with_the_logits_of_c() {
    if !can_run() {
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
    let src = src.replace("\"train.bin\"", "\"rhymes.txt\"");
    let t = trainer(
        &src.replace("\"val.bin\"", "\"rhymes_val.txt\""),
        Allow::default(),
    );
    // Params times 3 spread the router's probabilities, so that tokens
    // pick different experts.
    let scale = |p: Saved| Saved {
        data: SavedData::F32(p.data.to_f32().iter().map(|v| v * 3.0).collect()),
        ..p
    };
    let drawn = t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap().params;
    let params: Vec<Saved> = drawn.into_iter().map(scale).collect();
    let tokens: Vec<u32> = (0..16).map(|i| ((i * 7 + 3) % 30) as u32).collect();
    for weights in [Weights::Bf16, Weights::Q4] {
        let decode = |device| -> Vec<Vec<f64>> {
            let sampler = t
                .build_sampler(&COptions::default(), device, weights, || {})
                .unwrap();
            t.with_sampler(&sampler, params.clone(), 0, |m, cache| {
                assert!(cache);
                let first = m.logits(Feed::Window(&tokens[..5], 0));
                let rest = (5..16).map(|at| m.logits(Feed::Next(tokens[at], at)));
                std::iter::once(first).chain(rest).collect()
            })
            .unwrap()
        };
        let (got, want) = (decode(Device::Metal), decode(Device::Cpu));
        for (at, (got, want)) in got.iter().zip(&want).enumerate() {
            let off = (got.iter().zip(want)).map(|(g, w)| (g - w).abs());
            let top = want.iter().fold(0.0, |m: f64, w| m.max(w.abs()));
            let off = largest(off) / top;
            assert!(off <= 1e-3, "{weights:?}, call {at}: off by {off} of {top}");
        }
    }
}

/// The smallest budget any plan of `t` fits on `target`.
fn smallest(t: &Trainer, target: Target) -> u64 {
    match frugl_plan::fit_for(&t.step, Some(1), t.allow, target) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    }
}

/// A step fitted for the GPU runs the program and memory plan that were
/// fitted, and is not built as C, whose program has another size.
#[test]
fn steps_run_on_the_target_they_were_fitted_for() {
    if !can_run() {
        return;
    }
    let mut t = trainer(TINY, Allow::default());
    let gpu = Target::Gpu;
    let f = t.fit_for(Some(smallest(&t, gpu)), gpu).unwrap();
    let opts = COptions {
        portable_gemm: false,
        ..COptions::default()
    };
    let c = t.build_metal(&opts).unwrap();
    // The arena holds a 64-byte header before the planned memory.
    assert_eq!(c.step_arena_bytes as u64, f.total_bytes() + 64);
    let e = t.build_c(&opts).err().unwrap();
    assert!(e.contains("fitted to its budget for Metal"), "{e}");
}

/// A step that recomputes forward values gives the bits of the step that
/// keeps them on the GPU too, since the GPU never contracts `a * b + c`.
#[test]
fn recomputed_steps_give_the_same_bits() {
    if !can_run() {
        return;
    }
    let gpu = Target::Gpu;
    let mut base = trainer(TINY, Allow::default());
    let plain = base.fit_for(None, gpu).unwrap();
    let mut first = trainer(TINY, Allow::default());
    let f = first.fit_for(Some(plain.total_bytes() - 1), gpu).unwrap();
    assert_eq!(f.recompute.to_string(), "cheap ops in layer 0");
    let mut least = trainer(TINY, Allow::default());
    let f = least.fit_for(Some(smallest(&least, gpu)), gpu).unwrap();
    assert!(
        !f.recompute.all.is_empty() || !f.recompute.worth.is_empty(),
        "{}",
        f.recompute
    );
    let o = RunOptions::new(30, 1);
    let want = metal(&base, &o);
    same(&want, &metal(&first, &o));
    same(&want, &metal(&least, &o));
}

/// Steps planned within the smallest budget that stores activations in
/// bf16 or f16, or optimizer state in int8, stay close to the C step. In
/// int8, 10 steps and 10 more after a checkpoint give the same bits as 20.
#[test]
fn lower_precision_steps_are_close_to_c() {
    if !can_run() {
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
        // Each is fitted for the target it runs on, which plans the same
        // lower-precision storage.
        let mut c = trainer(TINY, allow);
        let fc = c.fit(Some(smallest(&c, Target::Cpu))).unwrap();
        let mut t = trainer(TINY, allow);
        let f = t
            .fit_for(Some(smallest(&t, Target::Gpu)), Target::Gpu)
            .unwrap();
        assert!(f.lowered.is_some() || f.quantized.is_some(), "{name}");
        let lowered = |f: &frugl_plan::Fit| f.lowered.as_ref().map(|l| (l.dtype, l.values));
        let quantized = |f: &frugl_plan::Fit| f.quantized.as_ref().map(|q| q.states.len());
        assert_eq!(lowered(&f), lowered(&fc), "{name}");
        assert_eq!(quantized(&f), quantized(&fc), "{name}");
        let want = native(&c, &o, false).0;
        let got = metal(&t, &o);
        let worst = close(name, &got.0, &want, 1e-3);
        eprintln!("{name}: 20 steps, max relative loss error {worst:.1e}");
        if name == "int8" {
            let first = metal(&t, &RunOptions::new(10, 1));
            let ck = t.checkpoint(first.1.env, 10).unwrap();
            let resume = RunOptions {
                resume: Some(ck.clone()),
                ..RunOptions::new(10, 1)
            };
            let rest = metal(&t, &resume);
            assert_eq!(rest.0[..], got.0[10..]);
            assert_eq!(rest.1.env.params, got.1.env.params);
            assert_eq!(rest.1.env.states, got.1.env.states);
        }
    }
}
