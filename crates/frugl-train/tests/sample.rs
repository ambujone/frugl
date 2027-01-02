//! Sampling with the KV-cache graphs of `Kv`, checked against running the
//! whole forward graph for every token.

use crate::small::portable;
use crate::tools::{have_cc, have_metal, largest};
use frugl_front::Module;
use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_ir::{DType, Graph, Op};
use frugl_sched::{ALIGN, BufKind, BufferId, KernelBody, KernelProgram, Target};
use frugl_train::safetensors::SafeTensors;
use frugl_train::{
    Batch, COptions, Device, Draw, Feed, Feeds, Kv, NewOptions, Replies, Rng, RunOptions, Sampled,
    Sampling, Saved, SavedData, Stop, TokenSampling, Trainer, Weights, hf_program, plan_sampling,
};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const SHAKESPEARE: &str = include_str!("../../../examples/shakespeare/shakespeare.frugl");
const LLAMA: &str = include_str!("models/llama.frugl");
const QWEN2: &str = include_str!("models/qwen2.5.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// `src` with `edits`, compiled.
fn module(src: &str, edits: &[(&str, &str)]) -> Module {
    let mut src = src.to_string();
    for (from, to) in edits {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "test.frugl", &src)))
}

/// `src` with `edits`, trained on the nursery rhymes.
fn trainer(src: &str, edits: &[(&str, &str)]) -> Trainer {
    Trainer::from_texts(&module(src, edits), &[RHYMES, RHYMES_VAL]).unwrap()
}

fn tiny() -> Trainer {
    trainer(TINY, &[])
}

/// The Shakespeare model at full size, 0.8M params with a context of 64.
fn shakespeare() -> Trainer {
    trainer(SHAKESPEARE, &[])
}

/// The Llama example with 2 layers, 16 channels and a context of 8.
fn llama() -> Trainer {
    small_llama(LLAMA)
}

/// `src`, the Llama example or a variant of it, at the size of [`llama`].
fn small_llama(src: &str) -> Trainer {
    trainer(src, &SMALL_LLAMA)
}

/// The edits that make the Llama example the size of [`llama`].
const SMALL_LLAMA: [(&str, &str); 8] = [
    (
        "const V = 50257;  const Vp = 50304;",
        "const V = 30;  const Vp = 32;",
    ),
    ("const C = 128;", "const C = 16;"),
    ("const L = 6; ", "const L = 2; "),
    ("const H = 352;", "const H = 44;"),
    ("const B = 16; ", "const B = 4; "),
    ("const T = 128;", "const T = 8;"),
    ("\"TinyStories_train.bin\"", "\"rhymes.txt\""),
    ("\"TinyStories_val.bin\"", "\"rhymes_val.txt\""),
];

/// `edits` and then `more`.
fn and(
    edits: &[(&'static str, &'static str)],
    more: &[(&'static str, &'static str)],
) -> Vec<(&'static str, &'static str)> {
    edits.iter().chain(more).copied().collect()
}

/// The Llama example at the size of [`llama`] with 32 channels and a
/// hidden size of 64, so that each row of its matmul weights is whole
/// blocks of q8 and q4.
fn llama_blocks() -> Vec<(&'static str, &'static str)> {
    and(
        &SMALL_LLAMA,
        &[
            ("const C = 16;", "const C = 32;"),
            ("const H = 44;", "const H = 64;"),
        ],
    )
}

/// The Qwen2.5 example at the size of [`SMALL_QWEN2`] with 32 channels
/// and a hidden size of 32, as [`llama_blocks`].
fn qwen2_blocks() -> Vec<(&'static str, &'static str)> {
    and(
        &SMALL_QWEN2,
        &[
            ("const C = 16;", "const C = 32;"),
            ("const H = 24;", "const H = 32;"),
        ],
    )
}

/// The edits that make the Qwen2.5 example small: 2 layers of 16
/// channels and 4 query heads over 2 key/value heads, with a context of 8.
const SMALL_QWEN2: [(&str, &str); 6] = [
    (
        "const V = 151665; const Vp = 151936;",
        "const V = 30; const Vp = 32;",
    ),
    (
        "const C = 896;    const L = 24;      const NH = 14;",
        "const C = 16;    const L = 2;      const NH = 4;",
    ),
    ("const H = 4864;", "const H = 24;"),
    (
        "const B = 4;      const T = 128;",
        "const B = 2;      const T = 8;",
    ),
    ("\"train.bin\"", "\"rhymes.txt\""),
    ("\"val.bin\"", "\"rhymes_val.txt\""),
];

/// The Qwen2.5 example at the size of [`SMALL_QWEN2`], whose attention
/// has groups of query heads.
fn qwen2() -> Trainer {
    trainer(QWEN2, &SMALL_QWEN2)
}

/// The program that `frugl new` writes for Gemma 3 at toy size: 3 layers
/// of 16 channels, 4 query heads over 2 key/value heads of 6 channels, a
/// sliding window of 3 tokens in layers 0 and 2 and a context of 8.
fn gemma3() -> Trainer {
    gemma(
        r#"{"architectures": ["Gemma3ForCausalLM"], "vocab_size": 32,
        "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 3,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 6,
        "sliding_window": 3,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention"]}"#,
    )
}

/// As [`gemma3`] for the model of gemma4.rs: 8 layers of 32 channels, the
/// last 3 of which read the keys and values of layers 3 and 4, and a
/// sliding window of 3 tokens in 5 of them.
fn gemma4() -> Trainer {
    let config = include_str!("gemma4_config.json");
    gemma(&config.replace("\": 64", "\": 32"))
}

fn gemma(config: &str) -> Trainer {
    trainer(&new_program(config), &ON_RHYMES)
}

/// The program that `frugl new` writes for `config`, with 2 rows of 8 tokens.
fn new_program(config: &str) -> String {
    let o = NewOptions {
        batch: 2,
        context: 8,
        file: "model.frugl".into(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Text,
    };
    hf_program(config.as_bytes(), &o).unwrap()
}

/// The program that `frugl new` writes for a Qwen3 mixture-of-experts
/// model at toy size, that of qwen3_moe.rs: 2 layers of 32 channels, each
/// with 8 experts of 32 channels of which a token goes through 3, and a
/// context of 8.
fn qwen3_moe_src() -> String {
    new_program(include_str!("qwen3_moe_config.json"))
}

/// The edits that make a program of `frugl new` train on the rhymes.
const ON_RHYMES: [(&str, &str); 2] = [
    ("\"train.bin\"", "\"rhymes.txt\""),
    ("\"val.bin\"", "\"rhymes_val.txt\""),
];

fn qwen3_moe() -> Trainer {
    trainer(&qwen3_moe_src(), &ON_RHYMES)
}

/// The Llama example with the two halves of RoPE joined by `concat`, as
/// most Llama implementations do, instead of kept apart.
fn llama_concat() -> Trainer {
    let apart = "(q_lo @ k_lo.T + q_hi @ k_hi.T)";
    let joined = "(concat(q_lo, q_hi, axis = -1) @ concat(k_lo, k_hi, axis = -1).T)";
    assert!(
        LLAMA.contains(apart),
        "the Llama example no longer has its RoPE"
    );
    small_llama(&LLAMA.replacen(apart, joined, 1))
}

/// The same program, sampling with the whole forward graph.
fn without_kv(mut t: Trainer) -> Trainer {
    t.kv = Err("turned off".into());
    t
}

/// The graphs of `t` with a prefill that reads `chunk` tokens at a time.
fn kv_of(t: &Trainer, chunk: usize) -> Kv {
    let logits = t.fwd.outputs.iter().find(|o| o.name == "logits");
    let kv = Kv::new(&t.fwd, logits.unwrap().node, chunk, DType::F32).unwrap();
    assert_eq!(kv.chunk, chunk);
    kv
}

/// The same program, with a prefill that reads `chunk` tokens at a time.
fn chunked(mut t: Trainer, chunk: usize) -> Trainer {
    t.kv = Ok(kv_of(&t, chunk));
    t
}

fn bits<F: Float>(v: &[F]) -> Vec<u64> {
    v.iter().map(|x| x.to_f64().to_bits()).collect()
}

/// The prefill and step graphs give the forward graph's logits for row 0,
/// bit for bit: prefill at every position, steps from an empty cache and
/// steps that continue a prefill of the first 3 tokens. So does a prefill
/// that reads 3 tokens at a time, in the calls of [`Kv::reads`], for
/// prompts of every length, from position 0 or after a cache that holds
/// the first tokens, and steps that continue one of 5 tokens.
fn same_logits<F: Float>(t: &Trainer) {
    let kv = t.kv.as_ref().unwrap();
    let three = kv_of(t, 3);
    let env = Env::<F>::new(&t.step, 3);
    let [rows, cols] = t.shape;
    let idx: Vec<f64> = (0..rows * cols)
        .map(|i| ((i * 7 + 3) % 30) as f64)
        .collect();
    let batch = Batch {
        idx: idx.clone(),
        tgt: vec![0.0; rows * cols],
        mask: None,
        adv: None,
    };
    let (_, want) = t.forward(&env, &batch).unwrap();
    let width = want.len() / (rows * cols);
    let want = |p: usize| bits(&want[p * width..][..width]);

    let n = t.fwd.params.len();
    let mut kenv = Env {
        params: env.params[..n].to_vec(),
        states: Vec::new(),
        inputs: vec![None; 2],
        scalars: Vec::new(),
    };
    let clear = |kenv: &mut Env<F>| {
        kenv.states = (kv.step.states.iter())
            .map(|s| Tensor::full(s.ty.shape.clone(), F::from_f64(0.0)))
            .collect();
    };
    let eval = |kenv: &mut Env<F>, g, idx: &[f64], p: usize| {
        kenv.set(g, "idx", Tensor::from_f64(vec![1, idx.len()], idx))
            .unwrap();
        kenv.set(g, "pos", Tensor::from_f64(vec![1], &[p as f64]))
            .unwrap();
        let out = eval_graph(g, kenv).unwrap();
        bits(&out[0].data)
    };
    let run = |kenv: &mut Env<F>, prefill: bool, p: usize, len: usize| match prefill {
        true => {
            let mut w = idx[..len].to_vec();
            w.resize(cols, 0.0);
            eval(kenv, &kv.prefill, &w, p)
        }
        false => eval(kenv, &kv.step, &[idx[p]], p),
    };
    // The calls that read the tokens from `from` to `len`, 3 at a time.
    let chunks = |kenv: &mut Env<F>, from: usize, len: usize| {
        let mut out = Vec::new();
        for (_, start, p) in Kv::reads(three.chunk, None, None, from, len) {
            let mut w = idx[start..len].to_vec();
            w.resize(3, 0.0);
            out = eval(kenv, &three.prefill, &w, p);
        }
        out
    };
    clear(&mut kenv);
    for p in 0..cols {
        assert_eq!(run(&mut kenv, true, p, p + 1), want(p), "prefill at {p}");
    }
    clear(&mut kenv);
    for p in 0..cols {
        assert_eq!(run(&mut kenv, false, p, p + 1), want(p), "step at {p}");
    }
    clear(&mut kenv);
    assert_eq!(run(&mut kenv, true, 2, 3), want(2), "prefill of 3");
    for p in 3..cols {
        assert_eq!(run(&mut kenv, false, p, p + 1), want(p), "step at {p}");
    }
    for len in 1..=cols {
        clear(&mut kenv);
        assert_eq!(chunks(&mut kenv, 0, len), want(len - 1), "chunks of {len}");
        for from in 1..len {
            clear(&mut kenv);
            chunks(&mut kenv, 0, from);
            let got = chunks(&mut kenv, from, len);
            assert_eq!(got, want(len - 1), "chunks of {len} after {from}");
        }
    }
    clear(&mut kenv);
    chunks(&mut kenv, 0, 5);
    for p in 5..cols {
        assert_eq!(
            run(&mut kenv, false, p, p + 1),
            want(p),
            "step after chunks"
        );
    }
}

#[test]
fn kv_graphs_give_the_forward_logits() {
    for t in [
        tiny(),
        llama(),
        llama_concat(),
        qwen2(),
        gemma3(),
        gemma4(),
        qwen3_moe(),
    ] {
        same_logits::<f32>(&t);
        same_logits::<f64>(&t);
    }
}

/// The tiny model whose tokens read only the pair of tokens before them with
/// the largest score in `s`, which `mask` makes of the scores, and those of
/// a pair that is not whole yet. The score of a pair is that of its second
/// token.
fn picked(mask: &str) -> Trainer {
    let new = format!(
        "let scores = q @ k.T * (1.0 / sqrt(HS));
  let s = {mask};
  let second = min(((arange(T) * 0.5) as i32) as f32 * 2.0 + 1.0, T - 1.0) as i32;
  let pair = s.permute(3, 0, 1, 2)[second].permute(1, 2, 3, 0);
  let read = where(pair < -1e30, 1e30, pair) >= max(pair, axis = -1, keep);
  let p = softmax(causal_mask(where(read, scores, -1e39)), -1);"
    );
    let old = "let p = softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1);";
    trainer(TINY, &[(old, &new)])
}

/// Which keys a token reads may come from its scores once they are masked,
/// also after a sum over the keys or a lookup of some. From scores that see
/// later tokens it may not.
#[test]
fn an_attention_may_pick_its_keys_by_masked_scores() {
    let t = picked("causal_mask(scores)");
    same_logits::<f32>(&t);
    same_logits::<f64>(&t);
    for mask in ["scores", "causal_mask(scores) * 0.0 + scores"] {
        let why = picked(mask).kv.unwrap_err();
        assert!(why.contains("looks up rows or positions"), "{mask}: {why}");
    }
}

/// With grouped-query attention, the cache holds the keys and values of
/// each key/value head once, not once for each query head: 2 x L x NKV x
/// HS values per token.
#[test]
fn grouped_query_cache_holds_each_key_value_head_once() {
    let t = qwen2();
    let kv = t.kv.as_ref().unwrap();
    let cached: usize = kv.step.states.iter().map(|s| s.ty.elems()).sum();
    let (l, nkv, hs, tokens) = (2, 2, 4, 8);
    assert_eq!(cached, 2 * l * nkv * hs * tokens);
}

/// `frugl sample` runs the models that `frugl plan --sample` plans, on
/// their own. Their arena is a 64-byte header and the planned memory: the
/// params, the KV cache and the larger transient memory of the prefill
/// and next-token models. It has no room for the training step's
/// optimizer state. With bf16 weights the params take half the bytes.
#[test]
fn sampler_arena_is_the_sampling_plan() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let bytes = |p: &KernelProgram, kind: BufKind| -> u64 {
        (p.persistent.iter().map(|&b| p.buffer(b)))
            .filter(|b| b.kind == kind)
            .map(|b| b.bytes().next_multiple_of(ALIGN))
            .sum()
    };
    let cases = [
        (module(TINY, &[]), tiny()),
        (module(QWEN2, &SMALL_QWEN2), qwen2()),
    ];
    for ((m, t), weights) in cases
        .iter()
        .flat_map(|c| [(c, Weights::F32), (c, Weights::Bf16)])
    {
        let plan = plan_sampling(m, Target::Cpu, weights).unwrap();
        assert!(plan.no_kv.is_none());
        let sampler = t
            .build_sampler(&COptions::default(), Device::Cpu, weights, || {})
            .unwrap();
        assert_eq!(sampler.arena_bytes as u64, 64 + plan.total_bytes());
        let size = match weights {
            Weights::F32 => 4,
            _ => 2,
        };
        let params: usize = t.fwd.params.iter().map(|p| p.ty.elems()).sum();
        let (_, p, _) = &plan.models[0];
        let held: usize = (p.persistent.iter().map(|&b| p.buffer(b)))
            .filter(|b| b.kind == BufKind::Param)
            .map(|b| b.bytes() as usize)
            .sum();
        assert_eq!(held, size * params);
        // The persistent memory is the params and the KV cache.
        let (_, p, pre) = &plan.models[0];
        let kv = t.kv.as_ref().unwrap();
        let cache: u64 = (kv.step.states.iter())
            .map(|s| (s.ty.elems() * 4).next_multiple_of(ALIGN as usize) as u64)
            .sum();
        assert_eq!(bytes(p, BufKind::State), cache);
        assert_eq!(
            pre.layout.persistent_bytes,
            bytes(p, BufKind::Param) + cache
        );
        // The step keeps optimizer state, which sampling leaves out.
        let (step, _, step_plan) = frugl_plan::prepare(&t.step, Target::Cpu).unwrap();
        let state = step_plan.layout.persistent_bytes - bytes(&step, BufKind::Param);
        assert!(state >= 2 * bytes(p, BufKind::Param), "AdamW keeps m and v");
    }
}

/// With q8 and q4 weights the sampler's arena is still the sampling plan.
/// Every weight that a matmul or the token embedding reads is quantized,
/// and the norm weights and biases are bf16. The plan counts the scales.
#[test]
fn quantized_weights_hold_matmul_weights_in_blocks() {
    let kept = |name: &str| name.ends_with("_norm") || name.ends_with("_b") || name == "norm_w";
    for (src, edits) in [(LLAMA, llama_blocks()), (QWEN2, qwen2_blocks())] {
        let m = module(src, &edits);
        let t = trainer(src, &edits);
        for weights in [Weights::Q8, Weights::Q4] {
            let d = weights.dtype();
            let plan = plan_sampling(&m, Target::Cpu, weights).unwrap();
            let want: u64 = (t.fwd.params.iter())
                .map(|p| match kept(&p.name) {
                    true => 2 * p.ty.elems() as u64,
                    false => d.bytes(p.ty.elems()),
                })
                .sum();
            for (what, p, _) in &plan.models {
                let params: Vec<_> = (p.persistent.iter().map(|&b| p.buffer(b)))
                    .filter(|b| b.kind == BufKind::Param)
                    .collect();
                for b in &params {
                    let dtype = if kept(&b.name) { DType::BF16 } else { d };
                    assert_eq!(b.dtype, dtype, "{d} {what}: `{}`", b.name);
                }
                let held: u64 = params.iter().map(|b| b.bytes()).sum();
                assert_eq!(held, want, "{d} {what}");
            }
            if have_cc() {
                let sampler = t
                    .build_sampler(&COptions::default(), Device::Cpu, weights, || {})
                    .unwrap();
                assert_eq!(sampler.arena_bytes as u64, 64 + plan.total_bytes());
            }
        }
    }
}

/// The models that sample from a mixture of experts read the weights of
/// the experts a token picked where the params hold them, in q4 too: the
/// only kernels that read the weights of the experts are GEMMs that pick
/// their B from them, three for each layer wherever a model runs its
/// experts.
#[test]
fn experts_are_read_where_the_params_hold_them() {
    let m = module(&qwen3_moe_src(), &ON_RHYMES);
    for target in [Target::Cpu, Target::Gpu] {
        let plan = plan_sampling(&m, target, Weights::Q4).unwrap();
        assert!(plan.no_kv.is_none());
        for (what, p, _) in &plan.models {
            let mut picks = 0;
            for name in ["gate_w", "up_w", "down_w"] {
                let at = p.buffers.iter().position(|b| b.name == name).unwrap();
                assert_eq!(p.buffers[at].dtype, DType::Q4, "{what}: `{name}`");
                let readers =
                    (p.kernels.iter()).filter(|k| k.reads().contains(&BufferId(at as u32)));
                for k in readers {
                    let picked = matches!(&k.body, KernelBody::Gemm(g) if g.pick.is_some());
                    assert!(picked, "{what}: {} reads `{name}`", k.label);
                    picks += 1;
                }
            }
            assert!(picks >= 3 * 2 && picks % 3 == 0, "{what}: {picks}");
        }
    }
}

/// With q8 and q4 weights and the portable GEMM, the sampler generates the
/// same text as the f32 sampler and the interpreter on the params rounded
/// as q8 and q4 store them, for models with and without a KV cache.
#[test]
fn quantized_weights_sample_as_f32_on_rounded_params() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let opts = portable();
    let models = [
        trainer(LLAMA, &llama_blocks()),
        trainer(QWEN2, &qwen2_blocks()),
        without_kv(trainer(LLAMA, &llama_blocks())),
        qwen3_moe(),
    ];
    for t in &models {
        let f32 = t
            .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
            .unwrap();
        let params = loud(t);
        for weights in [Weights::Q8, Weights::Q4] {
            let q = t.build_sampler(&opts, Device::Cpu, weights, || {}).unwrap();
            let mut stored = params.clone();
            t.store_weights(&mut stored, weights).unwrap();
            assert_ne!(stored, rounded(&params), "{weights:?} rounds as bf16 does");
            for s in [sampling(40, 0.0, 0), sampling(40, 0.8, 5)] {
                let text = t.sample_from(&q, params.clone(), &s).unwrap();
                assert_eq!(text, t.sample_from(&f32, stored.clone(), &s).unwrap());
                let start = RunOptions {
                    from: Some(stored.clone()),
                    ..RunOptions::new(1, s.seed)
                };
                let env = t.start_env::<f32>(start).unwrap();
                assert_eq!(text, t.sample(&env, &s).unwrap(), "{weights:?}");
            }
        }
    }
}

/// A weight that is too large for f16 is named. The model would compute NaN
/// with it and write nothing.
#[test]
fn a_weight_beyond_f16_is_named() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = trainer(LLAMA, &llama_blocks());
    let mut params = drawn(&t);
    let mut data = params[1].data.to_f32().to_vec();
    data[3] = -70000.0;
    params[1].data = SavedData::F32(data);
    let sample = |weights| {
        let q = t
            .build_sampler(&COptions::default(), Device::Cpu, weights, || {})
            .unwrap();
        t.sample_from(&q, params.clone(), &sampling(4, 0.0, 0))
    };
    let e = sample(Weights::F16).unwrap_err();
    let want = format!("`{}` has a value beyond 65504", params[1].name);
    assert!(e.contains(&want) && e.contains("--weights bf16"), "{e}");
    sample(Weights::Bf16).unwrap();
}

/// The params of `t` drawn with seed 1, named as the program names them.
fn drawn(t: &Trainer) -> Vec<Saved> {
    t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap().params
}

/// The params of [`drawn`] times 25. The logits of an untrained model are
/// then far enough apart that its text changes when its weights change by
/// a step of q8.
fn loud(t: &Trainer) -> Vec<Saved> {
    scaled(t, 25.0)
}

/// The params of [`drawn`] times `by`.
fn scaled(t: &Trainer, by: f32) -> Vec<Saved> {
    let scale = |p: Saved| Saved {
        data: SavedData::F32(p.data.to_f32().iter().map(|v| v * by).collect()),
        ..p
    };
    drawn(t).into_iter().map(scale).collect()
}

/// `params` rounded to bf16.
fn rounded(params: &[Saved]) -> Vec<Saved> {
    let round = |p: &Saved| Saved {
        data: p.data.clone().into_bf16(),
        ..p.clone()
    };
    params.iter().map(round).collect()
}

/// With params stored in bf16 and the portable GEMM, the sampler generates
/// the same text as the f32 sampler and the interpreter with the params
/// rounded to bf16, for models with and without a KV cache.
#[test]
fn bf16_weights_sample_as_f32_on_rounded_params() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let opts = portable();
    for t in [tiny(), llama(), qwen2(), without_kv(tiny())] {
        let bf16 = t
            .build_sampler(&opts, Device::Cpu, Weights::Bf16, || {})
            .unwrap();
        let f32 = t
            .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
            .unwrap();
        let params = drawn(&t);
        for s in [sampling(40, 0.0, 0), sampling(40, 0.8, 5)] {
            let text = t.sample_from(&bf16, params.clone(), &s).unwrap();
            assert_eq!(text, t.sample_from(&f32, rounded(&params), &s).unwrap());
            let start = RunOptions {
                from: Some(rounded(&params)),
                ..RunOptions::new(1, s.seed)
            };
            let env = t.start_env::<f32>(start).unwrap();
            assert_eq!(text, t.sample(&env, &s).unwrap());
        }
    }
}

/// A safetensors file of bf16 tensors, named as Hugging Face names them,
/// loads as their bits, and a sampler with bf16 weights generates the same
/// text from it as one with f32 weights, which widens each value exactly.
#[test]
fn bf16_files_keep_their_bits() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = qwen2();
    let want = rounded(&drawn(&t));
    // The file that `frugl export` writes, with each tensor made bf16.
    let dir = std::env::temp_dir();
    let (f32_path, path) = (
        dir.join(format!("frugl-bf16-{}-f32.safetensors", std::process::id())),
        dir.join(format!("frugl-bf16-{}.safetensors", std::process::id())),
    );
    let widened: Vec<Saved> = (want.iter())
        .map(|p| Saved {
            data: SavedData::F32(p.data.to_f32().into_owned()),
            ..p.clone()
        })
        .collect();
    t.write_safetensors(&widened, &f32_path, false).unwrap();
    let mut st = SafeTensors::open(&f32_path).unwrap();
    let (mut head, mut data) = (Vec::new(), Vec::new());
    for info in st.tensors.clone() {
        let start = data.len();
        let values = st.read(&info).unwrap();
        // Each value is a bf16 value, so its top 16 bits are all of it.
        data.extend(
            values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()),
        );
        head.push(format!(
            "\"{}\":{{\"dtype\":\"BF16\",\"shape\":{:?},\"data_offsets\":[{start},{}]}}",
            info.name,
            info.shape,
            data.len()
        ));
    }
    let meta: Vec<String> = (st.metadata.iter())
        .map(|(k, v)| format!("\"{k}\":\"{v}\""))
        .collect();
    head.push(format!("\"__metadata__\":{{{}}}", meta.join(",")));
    let head = format!("{{{}}}", head.join(","));
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head.as_bytes());
    file.extend(data);
    std::fs::write(&path, file).unwrap();
    let loaded = t.load_from(&path).unwrap();
    std::fs::remove_file(&f32_path).unwrap();
    assert_eq!(loaded, want);

    let opts = portable();
    let bf16 = t
        .build_sampler(&opts, Device::Cpu, Weights::Bf16, || {})
        .unwrap();
    let f32 = t
        .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
        .unwrap();
    for s in [sampling(40, 0.0, 0), sampling(40, 0.8, 5)] {
        let text = t.sample_from(&bf16, loaded.clone(), &s).unwrap();
        assert_eq!(text, t.sample_from(&f32, loaded.clone(), &s).unwrap());
    }
    // Params that stay in the file until the sampler reads them a piece at
    // a time give the same text as params read whole.
    for weights in [Weights::Bf16, Weights::Q8, Weights::Q4] {
        let q = t.build_sampler(&opts, Device::Cpu, weights, || {}).unwrap();
        let s = sampling(40, 0.0, 0);
        let text = t.sample_from(&q, loaded.clone(), &s).unwrap();
        let open = t.open_from(&path).unwrap();
        assert_eq!(t.sample_from(&q, open, &s).unwrap(), text, "{weights:?}");
    }
    std::fs::remove_file(&path).unwrap();
}

/// The sampler generates from the params that it reads one at a time the
/// same text as the models in the training step's arena, for models with
/// and without a KV cache.
#[test]
fn sampler_samples_match_the_training_arena() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let opts = portable();
    for t in [tiny(), qwen2(), without_kv(tiny())] {
        let c = t.build_c(&opts).unwrap();
        let sampler = t
            .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
            .unwrap();
        let env = Env::<f32>::new(&t.step, 1);
        for s in [sampling(40, 0.0, 0), sampling(40, 0.8, 5)] {
            let params = t.checkpoint(env.clone(), 0).unwrap().params;
            let text = t.sample_from(&sampler, params, &s).unwrap();
            assert_eq!(text, t.sample_c(&c, &env, &s).unwrap());
        }
    }
    // A param that the file does not hold starts from its init, drawn with
    // the seed, as it does in the training arena.
    let t = tiny();
    let c = t.build_c(&opts).unwrap();
    let sampler = t
        .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
        .unwrap();
    let mut params = t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap().params;
    params.retain(|p| p.name != "qkv_w");
    assert_eq!(t.missing_params(&params.clone().into()), ["qkv_w"]);
    for s in [sampling(40, 0.0, 0), sampling(40, 0.8, 5)] {
        let text = t.sample_from(&sampler, params.clone(), &s).unwrap();
        let start = RunOptions {
            from: Some(params.clone()),
            ..RunOptions::new(1, s.seed)
        };
        let env = t.start_env::<f32>(start).unwrap();
        assert_eq!(text, t.sample_c(&c, &env, &s).unwrap());
    }
    // Params that the program does not have fail.
    let t = tiny();
    let sampler = t
        .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
        .unwrap();
    let mut params = t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap().params;
    params[0].name = "nope".into();
    let e = t.sample_from(&sampler, params, &sampling(5, 0.0, 0));
    assert!(
        e.unwrap_err()
            .contains("the checkpoint has `nope`, which is no param of the program")
    );
}

fn sampling(tokens: usize, temperature: f64, seed: u64) -> Sampling {
    Sampling {
        prompt: "ma".into(),
        tokens,
        temperature,
        seed,
    }
}

/// The interpreter generates the same text as with the whole forward
/// graph, past the end of the context.
#[test]
fn interpreter_samples_match_the_forward_graph() {
    for (t, full) in [(tiny(), without_kv(tiny())), (llama(), without_kv(llama()))] {
        assert!(t.kv.is_ok());
        let env = Env::<f32>::new(&t.step, 1);
        for s in [sampling(40, 0.0, 0), sampling(40, 0.8, 5)] {
            assert_eq!(t.sample(&env, &s).unwrap(), full.sample(&env, &s).unwrap());
        }
    }
}

/// With a prompt of many tokens, `model` compiled with a KV cache, whose
/// attention reads only the positions filled so far, generates the same
/// text as its compiled forward model, which reads every position. So does
/// `model` with a prefill that reads the prompt `chunk` tokens at a time.
fn long_prompts_sample_as_the_forward_model(model: fn() -> Trainer, chunk: usize, device: Device) {
    if !have_cc() || device == Device::Metal && !have_metal() {
        eprintln!("skipped, needs `cc` and for Metal its device");
        return;
    }
    let opts = portable();
    let samplings = [(0.0, 0), (0.8, 5)].map(|(temperature, seed)| Sampling {
        prompt: "mary had a little lamb its fleece was".into(),
        ..sampling(60, temperature, seed)
    });
    let texts = |t: Trainer| {
        let c = t.build_native(&opts, device, || {}).unwrap();
        let env = Env::<f32>::new(&t.step, 1);
        samplings
            .each_ref()
            .map(|s| t.sample_c(&c, &env, s).unwrap())
    };
    let want = texts(without_kv(model()));
    assert_eq!(texts(model()), want);
    assert_eq!(texts(chunked(model(), chunk)), want, "chunks of {chunk}");
}

// Each model and device is a test of its own, since together they run for
// minutes on GitHub's macOS runners.

#[test]
fn long_prompts_of_shakespeare_in_c() {
    // Half the layers, so that `cc` has half the work.
    let model = || trainer(SHAKESPEARE, &[("const L = 4; ", "const L = 2; ")]);
    long_prompts_sample_as_the_forward_model(model, 16, Device::Cpu);
}

#[test]
fn long_prompts_of_shakespeare_on_metal() {
    long_prompts_sample_as_the_forward_model(shakespeare, 16, Device::Metal);
}

#[test]
fn long_prompts_of_qwen2_in_c() {
    long_prompts_sample_as_the_forward_model(qwen2, 3, Device::Cpu);
}

#[test]
fn long_prompts_of_qwen2_on_metal() {
    long_prompts_sample_as_the_forward_model(qwen2, 3, Device::Metal);
}

#[test]
fn long_prompts_of_gemma3_in_c() {
    long_prompts_sample_as_the_forward_model(gemma3, 3, Device::Cpu);
}

#[test]
fn long_prompts_of_gemma3_on_metal() {
    long_prompts_sample_as_the_forward_model(gemma3, 3, Device::Metal);
}

#[test]
fn long_prompts_of_gemma4_in_c() {
    long_prompts_sample_as_the_forward_model(gemma4, 3, Device::Cpu);
}

#[test]
fn long_prompts_of_gemma4_on_metal() {
    long_prompts_sample_as_the_forward_model(gemma4, 3, Device::Metal);
}

/// A compiled model with a cache that holds the first tokens of a prompt
/// reads the rest in the chunks of its prefill and gives the logits, bit
/// for bit, that it gives when it reads the whole prompt, in C and on the
/// GPU.
#[test]
fn compiled_prefill_reads_after_the_cache() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let opts = portable();
    let mut devices = vec![Device::Cpu];
    if have_metal() {
        devices.push(Device::Metal);
    }
    let bits = |row: Vec<f64>| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for device in devices {
        for t in [
            chunked(shakespeare(), 16),
            chunked(qwen2(), 3),
            chunked(gemma3(), 3),
            chunked(gemma4(), 3),
        ] {
            let sampler = t.build_sampler(&opts, device, Weights::F32, || {}).unwrap();
            let n = t.shape[1] - 1;
            let prompt: Vec<u32> = (0..n).map(|i| (i * 7 + 3) as u32 % 20).collect();
            t.with_sampler(&sampler, loud(&t), 0, |m, cache| {
                assert!(cache);
                let whole = bits(m.logits(Feed::Window(&prompt, 0))?);
                for from in [1, 2, 3, 5, n - 1] {
                    m.logits(Feed::Window(&prompt[..from], 0))?;
                    let rest = bits(m.logits(Feed::Window(&prompt, from))?);
                    assert!(rest == whole, "{device:?}, after {from}");
                }
                Ok(())
            })
            .unwrap();
        }
    }
}

/// On Metal, a KV cache in f16 holds half the bytes of one in f32, and the
/// logits stay within its rounding of those with the f32 cache. A prefill
/// that reads the rest of a prompt after a cache that holds its first
/// tokens gives the same bits as one that reads the whole prompt, since
/// each reads the cached values as rounded to f16.
#[test]
fn metal_f16_cache_gives_the_logits_within_rounding() {
    if !have_cc() || !have_metal() {
        eprintln!("skipped, needs `cc` and a Metal device");
        return;
    }
    let opts = COptions::default();
    let models: [(fn() -> Trainer, usize); 2] = [(shakespeare, 16), (qwen2, 3)];
    for (model, chunk) in models {
        let (f32_, mut half) = (chunked(model(), chunk), model());
        let logits = f32_.fwd.outputs.iter().find(|o| o.name == "logits");
        half.kv = Ok(Kv::new(&half.fwd, logits.unwrap().node, chunk, DType::F16).unwrap());
        let bytes = |t: &Trainer| -> u64 {
            let kv = t.kv.as_ref().unwrap();
            kv.step.states.iter().map(|s| s.ty.bytes()).sum()
        };
        assert_eq!(2 * bytes(&half), bytes(&f32_));
        let n = half.shape[1] - 1;
        let prompt: Vec<u32> = (0..n).map(|i| (i * 7 + 3) as u32 % 20).collect();
        let run = |t: &Trainer| {
            let sampler = t.build_sampler(&opts, Device::Metal, Weights::F32, || {});
            let mut rows = Vec::new();
            t.with_sampler(&sampler.unwrap(), loud(t), 0, |m, cache| {
                assert!(cache);
                let whole = m.logits(Feed::Window(&prompt, 0))?;
                for from in [1, 5, n - 1] {
                    m.logits(Feed::Window(&prompt[..from], 0))?;
                    let rest = m.logits(Feed::Window(&prompt, from))?;
                    assert!(bits(&rest) == bits(&whole), "after {from}");
                }
                rows.push(whole);
                Ok(())
            })
            .unwrap();
            rows.pop().unwrap()
        };
        let (want, got) = (run(&f32_), run(&half));
        let top = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let err = largest((want.iter().zip(&got)).map(|(x, y)| (x - y).abs()));
        assert!(err <= 1e-2 * top, "{err} of {top}");
    }
}

/// A model whose prefill reads 256 tokens at once also has one
/// that reads 64, for a short prompt and for the end of a longer one. It
/// gives the logits of the long prefill alone, within rounding, since the
/// two run some GEMMs in different kernels. Before each prompt the cache
/// is filled with other tokens, which attention must not read.
/// Returns whether any logits differ in their bits.
fn short_prefill_gives_the_logits_of_the_long_one(device: Device) -> bool {
    let edits = [
        ("const maxT = 64;", "const maxT = 256;"),
        ("const T = 64;", "const T = 256;"),
    ];
    let mut t = trainer(SHAKESPEARE, &edits);
    assert!(t.kv.as_ref().unwrap().short.is_some());
    let tokens = |by: usize| -> Vec<u32> { (0..255).map(|i| ((i * by + 3) % 20) as u32).collect() };
    let (prompt, other) = (tokens(7), tokens(11));
    // The tokens of each prompt and how many of them the cache holds.
    let cases = [
        (1, 0),
        (17, 0),
        (64, 0),
        (65, 0),
        (130, 3),
        (192, 0),
        (200, 5),
        (255, 0),
        (255, 100),
    ];
    let run = |t: &Trainer| {
        let sampler = t
            .build_sampler(&COptions::default(), device, Weights::F32, || {})
            .unwrap();
        t.with_sampler(&sampler, drawn(t), 0, |m, cache| {
            assert!(cache);
            let logits = |&(n, from): &(usize, usize)| {
                m.logits(Feed::Window(&other, 0))?;
                if from > 0 {
                    m.logits(Feed::Window(&prompt[..from], 0))?;
                }
                m.logits(Feed::Window(&prompt[..n], from))
            };
            cases.iter().map(logits).collect::<Result<Vec<_>, _>>()
        })
        .unwrap()
    };
    let got = run(&t);
    t.kv.as_mut().unwrap().short = None;
    let want = run(&t);
    let mut differ = false;
    for ((got, want), case) in got.iter().zip(&want).zip(cases) {
        let off = (got.iter().zip(want)).map(|(g, w)| (g - w).abs());
        let off = largest(off);
        assert!(off <= 1e-5, "{case:?}: off by {off}");
        differ |= got != want;
    }
    differ
}

#[test]
fn metal_short_prefill() {
    if !have_cc() || !have_metal() {
        eprintln!("skipped, needs `cc` and a Metal device");
        return;
    }
    let differ = short_prefill_gives_the_logits_of_the_long_one(Device::Metal);
    assert!(differ, "the short prefill read no prompt");
}

/// The C backend has the short prefill too, so a prompt of 22 new tokens is
/// read in it and not one token at a time.
#[test]
fn c_short_prefill() {
    if !have_cc() {
        eprintln!("skipped, needs `cc`");
        return;
    }
    // On some processors the two prefills give the same bits.
    short_prefill_gives_the_logits_of_the_long_one(Device::Cpu);
    let edits = [
        ("const maxT = 64;", "const maxT = 256;"),
        ("const T = 64;", "const T = 256;"),
    ];
    let t = trainer(SHAKESPEARE, &edits);
    let mut widths = Vec::new();
    let mut logits = |feed: Feed| {
        widths.push(match feed {
            Feed::Window(w, from) => w.len() - from,
            Feed::Next(..) => 1,
        });
        Ok(vec![1.0; 100])
    };
    let mut c = t.context(Device::Cpu);
    c.append(&[1; 22]);
    let draw = frugl_train::Draw::new(0.0, 1);
    c.generate(&mut logits, true, &draw, &[], &mut Rng(0), &mut |_, _| true)
        .unwrap();
    assert_eq!(widths, [22]);
}

/// On Metal, sampling at temperature 0 queues the step of the next token
/// while the GPU runs the current one, and the GPU picks each token. The
/// text is the same as when every step waits and the host picks, also past
/// the end of the context, where the prefill reads the window again, and
/// for a model with more classes than its tokenizer has tokens. It is also
/// the same when all logits are equal, as with params of zero. When they are
/// NaN both ways fail with the same error.
#[test]
fn metal_steps_run_ahead_with_the_same_text() {
    if !have_cc() || !have_metal() {
        eprintln!("skipped, needs `cc` and a Metal device");
        return;
    }
    let cases = [
        (tiny(), Weights::F32, 40),
        (shakespeare(), Weights::Bf16, 100),
        (qwen2(), Weights::Q8, 40),
        (gemma4(), Weights::Q4, 40),
    ];
    for (t, weights, tokens) in cases {
        let mut sampler = t
            .build_sampler(&COptions::default(), Device::Metal, weights, || {})
            .unwrap();
        assert!(sampler.overlap, "{weights:?}: no steps are queued");
        for prompt in ["ma", "mary had a little lamb"] {
            let s = Sampling {
                prompt: prompt.into(),
                ..sampling(tokens, 0.0, 0)
            };
            let mut text = |overlap: bool| {
                sampler.overlap = overlap;
                t.sample_from(&sampler, loud(&t), &s).unwrap()
            };
            let (ahead, waited) = (text(true), text(false));
            assert_eq!(ahead, waited, "{weights:?}");
            assert_eq!(ahead.chars().count(), tokens);
        }
    }
    let t = tiny();
    let mut sampler = t
        .build_sampler(&COptions::default(), Device::Metal, Weights::F32, || {})
        .unwrap();
    for by in [0.0, f32::NAN] {
        let mut text = |overlap: bool| {
            sampler.overlap = overlap;
            let s = sampling(10, 0.0, 0);
            t.sample_from(&sampler, scaled(&t, by), &s)
        };
        let (ahead, waited) = (text(true), text(false));
        assert_eq!(ahead, waited, "params times {by}");
        match by.is_nan() {
            true => assert!(ahead.unwrap_err().starts_with("the model computes NaN")),
            false => assert_eq!(ahead.unwrap().chars().count(), 10),
        }
    }
}

/// A run of queued steps that stops early, as at a token that ends a
/// reply, has by then fed that token to the model. The next feed at that
/// position writes over it, so later runs give the tokens they give when
/// every step waits: after a stop at the third token, at the first one and
/// after a run that took all its steps.
#[test]
fn metal_steps_stop_early_and_go_on() {
    if !have_cc() || !have_metal() {
        eprintln!("skipped, needs `cc` and a Metal device");
        return;
    }
    let t = shakespeare();
    let mut sampler = t
        .build_sampler(&COptions::default(), Device::Metal, Weights::Bf16, || {})
        .unwrap();
    assert!(sampler.overlap);
    let classes = 20;
    let first = |row: &[f64]| {
        let max = row[..classes].iter().copied().fold(f64::MIN, f64::max);
        row.iter().position(|&x| x == max).unwrap() as u32
    };
    let mut talk = |overlap: bool| {
        sampler.overlap = overlap;
        t.with_sampler(&sampler, loud(&t), 0, |m, cache| {
            assert!(cache);
            let mut all: Vec<u32> = Vec::new();
            let mut pos = 4;
            let mut token = first(&m.logits(Feed::Window(&[3, 1, 4, 1], 0))?);
            // Each turn takes at most `steps` tokens and stops after
            // `stop` of them. Then two tokens of a new message follow.
            for (steps, stop) in [(8, 3), (6, 1), (5, 9), (1, 1), (7, 7)] {
                let mut got = 0;
                let greedy = Draw::new(0.0, steps);
                m.steps(token, pos, classes, &greedy, &mut Rng(0), steps, &mut |k| {
                    all.push(k);
                    got += 1;
                    got < stop
                })?;
                // The token that stopped the run was not kept.
                pos += got;
                m.logits(Feed::Next(7, pos))?;
                token = first(&m.logits(Feed::Next(2, pos + 1))?);
                pos += 2;
            }
            Ok(all)
        })
        .unwrap()
    };
    let (ahead, waited) = (talk(true), talk(false));
    assert_eq!(ahead, waited);
    assert_eq!(ahead.len(), 3 + 1 + 5 + 1 + 7);
    assert!(ahead.iter().all(|&k| (k as usize) < classes));
}

/// The prefill reads a long context in chunks, so its attention scores
/// are a chunk by the context, and its memory grows linearly with the
/// context. For the Llama example at 16384 tokens, it plans less than one
/// head's 16384 x 16384 scores, and 4 times the context of 4096 takes at
/// most 4 times the memory.
#[test]
fn prefill_memory_grows_linearly_with_the_context() {
    let prefill = |t: usize| {
        let m = module(LLAMA, &[("const T = 128;", &format!("const T = {t};"))]);
        let plan = plan_sampling(&m, Target::Cpu, Weights::Bf16).unwrap();
        plan.models[0].2.layout.transient_bytes
    };
    let (short, long) = (prefill(4096), prefill(16384));
    assert!(long < 4 * 16384 * 16384, "{long}");
    assert!(long <= 4 * short, "{short} then {long}");
}

/// Without a causal mask, every position reads later ones, so a cache
/// cannot give the same logits. Such a model samples with the whole
/// forward graph.
#[test]
fn models_that_read_later_tokens_have_no_cache() {
    let edits = [(
        "softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1)",
        "softmax(q @ k.T * (1.0 / sqrt(HS)), -1)",
    )];
    let t = trainer(TINY, &edits);
    let e = t.kv.as_ref().unwrap_err();
    assert!(e.contains("normalizes over"), "{e}");
    let env = Env::<f32>::new(&t.step, 1);
    let text = t.sample(&env, &sampling(20, 0.0, 0)).unwrap();
    assert_eq!(text.chars().count(), 20);
    // Its sampling plan is that of the forward model.
    let plan = plan_sampling(&module(TINY, &edits), Target::Cpu, Weights::F32).unwrap();
    assert_eq!(plan.no_kv.as_ref(), Some(e));
    assert_eq!(plan.models.len(), 1);
    let text = plan.text(None).unwrap();
    assert!(
        text.starts_with("sampling with f32 weights and no KV cache"),
        "{text}"
    );
}

/// The edit that makes the loss of the tiny model read `logits` and `tgt`,
/// where `x` stands for the logits of every token.
fn loss(logits: &str, tgt: &str) -> [(&'static str, String); 1] {
    let logits = logits.replace('x', "forward(model, batch.idx)");
    let new = format!("cross_entropy({logits}, {tgt}, classes = V)");
    let old = "cross_entropy(forward(model, batch.idx), batch.tgt, classes = V)";
    [(old, new)]
}

/// A model trains if its loss reads the logits of only some tokens, with
/// the same losses in C as in the interpreter. It cannot write text, which
/// every way to sample says.
fn trains_without_text(logits: &str, tgt: &str) {
    let edit = loss(logits, tgt);
    let edits = [(edit[0].0, edit[0].1.as_str())];
    let t = trainer(TINY, &edits);
    let mut losses = Vec::new();
    let o = RunOptions::new(3, 0);
    let run = t.run::<f32>(o.clone(), |l| losses.push(l.loss)).unwrap();
    assert_eq!(losses.len(), 3);
    let refused = |e: String| {
        assert!(e.starts_with("cannot generate text: "), "{logits}: {e}");
        let instead = "as in `cross_entropy(forward(model, batch.idx), batch.tgt)`";
        assert!(e.ends_with(instead), "{logits}: {e}");
    };
    let s = sampling(5, 0.0, 0);
    refused(t.check_sampling(&s).unwrap_err());
    refused(t.sample(&run.env, &s).unwrap_err());
    refused(t.with_env(&run.env, |_, _| Ok(())).unwrap_err());
    let plan = plan_sampling(&module(TINY, &edits), Target::Cpu, Weights::F32);
    refused(plan.err().unwrap());
    if !have_cc() {
        eprintln!("skipped the C step, no `cc` found");
        return;
    }
    let opts = portable();
    let c = t.build_c(&opts).unwrap();
    let mut compiled = Vec::new();
    let run = t.run_c(&c, o, |l| compiled.push(l.loss)).unwrap();
    assert_eq!(compiled, losses, "{logits}");
    refused(t.sample_c(&c, &run.env, &s).unwrap_err());
    let sampler = t.build_sampler(&opts, Device::Cpu, Weights::F32, || {});
    refused(sampler.err().unwrap());
}

#[test]
fn losses_of_some_tokens_train_without_text() {
    trains_without_text("x[:, T-1]", "batch.tgt[:, T-1]");
    trains_without_text("x[0]", "batch.tgt[0]");
}

/// Without a KV cache too, a model writes the same text whichever way its
/// logits or its last activations are laid out: on one
/// axis, positions first or both.
#[test]
fn logits_in_any_order_give_the_same_text() {
    let plain = tiny();
    let env = Env::<f32>::new(&plain.step, 1);
    let s = sampling(24, 0.8, 1);
    let want = plain.sample(&env, &s).unwrap();
    let head = "return layernorm(x, m.lnf_w, m.lnf_b) @ m.wte.T;";
    for (logits, tgt) in [
        ("x.reshape(B*T, Vp)", "batch.tgt.reshape(B*T)"),
        ("x.reshape(T, B, Vp)", "batch.tgt.reshape(T, B)"),
        ("x.permute(1, 0, 2)", "batch.tgt.permute(1, 0)"),
        (
            "x.permute(1, 0, 2).reshape(B*T, Vp)",
            "batch.tgt.permute(1, 0).reshape(B*T)",
        ),
        (
            "x.permute(1, 0, 2).reshape(T, 2, B/2, Vp)",
            "batch.tgt.permute(1, 0).reshape(T, 2, B/2)",
        ),
    ] {
        let edit = loss(logits, tgt);
        let mut t = trainer(TINY, &[(edit[0].0, &edit[0].1)]);
        assert_eq!(t.sample(&env, &s).unwrap(), want, "{logits}");
        t.kv = Err("turned off".into());
        assert_eq!(t.sample(&env, &s).unwrap(), want, "{logits}, no cache");
        if have_cc() {
            let opts = portable();
            let c = t.build_c(&opts).unwrap();
            assert_eq!(t.sample_c(&c, &env, &s).unwrap(), want, "{logits}, C");
        }
    }
    // The last matmul on the rows of all tokens, positions first.
    let new = "let y = layernorm(x, m.lnf_w, m.lnf_b);\n  return y.permute(1, 0, 2).reshape(B*T, C) @ m.wte.T;";
    let edit = loss("x", "batch.tgt.permute(1, 0).reshape(B*T)");
    let edits = [
        (head, new),
        ("-> f32[B, T, Vp]", "-> f32[B*T, Vp]"),
        (edit[0].0, &edit[0].1),
    ];
    let t = trainer(TINY, &edits);
    assert!(t.kv.is_err());
    assert_eq!(t.sample(&env, &s).unwrap(), want);
}

/// Rows in an order that is neither texts first nor positions first are an
/// error and not the text of another token.
#[test]
fn logits_in_a_mixed_order_give_no_text() {
    trains_without_text(
        "x.reshape(B, 2, T/2, Vp).permute(1, 0, 2, 3)",
        "batch.tgt.reshape(B, 2, T/2).permute(1, 0, 2)",
    );
}

/// With a second loss on some of the tokens the model samples as without it,
/// whichever comes first.
#[test]
fn a_second_loss_of_some_tokens_keeps_the_text() {
    let all = "cross_entropy(forward(model, batch.idx), batch.tgt, classes = V)";
    let last = loss("x[:, T-1]", "batch.tgt[:, T-1]")[0].1.clone();
    let mean = format!("mean({all})");
    let (s, plain) = (sampling(20, 0.8, 1), tiny());
    let env = Env::<f32>::new(&plain.step, 1);
    let want = plain.sample(&env, &s).unwrap();
    for new in [
        format!("mean({last}) + {mean}"),
        format!("{mean} + mean({last})"),
    ] {
        let t = trainer(TINY, &[(&mean, &new)]);
        assert!(t.kv.is_ok(), "{new}");
        assert_eq!(t.sample(&env, &s).unwrap(), want, "{new}");
    }
}

/// Logits with a single axis, those of one token, have no axis of tokens.
#[test]
fn losses_of_one_token_train_without_text() {
    trains_without_text("x[0, T-1]", "batch.tgt[0, T-1]");
    trains_without_text("mean(mean(x, 1), 0)", "batch.tgt[0, 0]");
}

/// A sample at an evaluation during C training uses the params of that
/// step, like `sample_c` with the trained params after it.
#[test]
fn compiled_training_samples_at_evaluations() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = tiny();
    let opts = portable();
    let c = t.build_c(&opts).unwrap();
    let s = sampling(40, 0.8, 2);
    let o = RunOptions {
        sample: Some(&s),
        ..RunOptions::new(50, 0)
    };
    let mut samples = Vec::new();
    let run = t
        .run_c(&c, o.clone(), |l| samples.extend(l.sample.clone()))
        .unwrap();
    assert_eq!(samples, [t.sample_c(&c, &run.env, &s).unwrap()]);
}

/// Every shipped example samples with a KV cache.
#[test]
fn examples_have_a_cache() {
    let examples = [
        TINY,
        SHAKESPEARE,
        LLAMA,
        include_str!("models/stories.frugl"),
        include_str!("../../../examples/gpt2-124m/gpt2.frugl"),
    ];
    for src in examples {
        let m = frugl_front::compile(src).unwrap();
        let t = Trainer::from_texts(&m, &[RHYMES, RHYMES]).unwrap();
        assert!(t.kv.is_ok(), "{:?}", t.kv.err());
    }
}

/// The graphs of `Kv::rows` give each row the logits that the graphs of
/// one row give it alone, bit for bit, with the rows at different
/// positions: a prefill of prompts of different lengths, then steps until
/// every row is at the end of its context. A row that has ended is fed
/// its last token again and gives the same logits again.
fn same_logits_on_rows<F: Float>(t: &Trainer) {
    const ROWS: usize = 3;
    let kv = t.kv.as_ref().unwrap();
    let rows = kv.rows(ROWS).unwrap();
    let env = Env::<F>::new(&t.step, 3);
    let cols = t.shape[1];
    let token = |r: usize, p: usize| ((r * 11 + p * 7 + 3) % 30) as f64;
    let prompts = [1, cols.min(3), cols - 1];
    let n = t.fwd.params.len();
    let states = |kv: &frugl_train::Kv| -> Vec<Tensor<F>> {
        (kv.step.states.iter())
            .map(|s| Tensor::full(s.ty.shape.clone(), F::from_f64(0.0)))
            .collect()
    };
    let new_env = |kv: &frugl_train::Kv| Env {
        params: env.params[..n].to_vec(),
        states: states(kv),
        inputs: vec![None; kv.step.inputs.len().max(kv.prefill.inputs.len())],
        scalars: Vec::new(),
    };

    // Each row alone: the logits after its prompt and after each step.
    let mut alone: Vec<Vec<Vec<u64>>> = Vec::new();
    for (r, &len) in prompts.iter().enumerate() {
        let mut kenv = new_env(kv);
        let mut run = |g, idx: Vec<f64>, p: usize| {
            kenv.set(g, "idx", Tensor::from_f64(vec![1, idx.len()], &idx))
                .unwrap();
            kenv.set(g, "pos", Tensor::from_f64(vec![1], &[p as f64]))
                .unwrap();
            bits(&eval_graph(g, &mut kenv).unwrap()[0].data)
        };
        let mut w: Vec<f64> = (0..len).map(|p| token(r, p)).collect();
        w.resize(cols, 0.0);
        let mut out = vec![run(&kv.prefill, w, len - 1)];
        for p in len..cols {
            out.push(run(&kv.step, vec![token(r, p)], p));
        }
        alone.push(out);
    }

    let mut kenv = new_env(&rows);
    let mut run = |g, idx: Vec<f64>, pos: Vec<f64>| {
        let width = idx.len() / ROWS;
        kenv.set(g, "idx", Tensor::from_f64(vec![ROWS, 1, width], &idx))
            .unwrap();
        let last = pos.iter().copied().fold(0.0, f64::max);
        kenv.set(g, "pos", Tensor::from_f64(vec![ROWS, 1], &pos))
            .unwrap();
        kenv.set(g, "last", Tensor::from_f64(vec![1], &[last]))
            .unwrap();
        let out = bits(&eval_graph(g, &mut kenv).unwrap()[0].data);
        let width = out.len() / ROWS;
        out.chunks(width).map(<[u64]>::to_vec).collect::<Vec<_>>()
    };
    let mut idx = vec![0.0; ROWS * cols];
    for (r, &len) in prompts.iter().enumerate() {
        for p in 0..len {
            idx[r * cols + p] = token(r, p);
        }
    }
    let ends = prompts.iter().map(|&len| (len - 1) as f64).collect();
    let out = run(&rows.prefill, idx, ends);
    for r in 0..ROWS {
        assert_eq!(out[r], alone[r][0], "prefill of row {r}");
    }
    for k in 1..cols {
        // Row r is at step k of its own, or at its last one.
        let at: Vec<usize> = (0..ROWS).map(|r| k.min(cols - prompts[r])).collect();
        let pos: Vec<usize> = (0..ROWS).map(|r| prompts[r] - 1 + at[r]).collect();
        // A row that took no step yet has its last prompt token again.
        let idx = (0..ROWS).map(|r| token(r, pos[r])).collect();
        let out = run(&rows.step, idx, pos.iter().map(|&p| p as f64).collect());
        for r in 0..ROWS {
            if at[r] > 0 {
                assert_eq!(out[r], alone[r][at[r]], "step {k} of row {r}");
            }
        }
    }
}

#[test]
fn row_graphs_give_the_logits_of_each_row_alone() {
    for t in [tiny(), llama(), llama_concat(), qwen2(), gemma3(), gemma4()] {
        same_logits_on_rows::<f32>(&t);
        same_logits_on_rows::<f64>(&t);
    }
}

/// Attention on rows stops at the last position of all rows, as that of
/// one row stops at its position: each GEMM of the step and the prefills
/// of one row that stops at a limit stops at one on rows too, and at an
/// input if that of one row does, as cuBLAS needs it on the host.
#[test]
fn attention_on_rows_stops_at_the_last_position() {
    let limits = |g: &Graph, target| {
        let p = frugl_sched::schedule_for(g, target).unwrap();
        let mut n = [0, 0, 0];
        for k in &p.kernels {
            if let KernelBody::Gemm(g) = &k.body {
                n[0] += g.n_limit.is_some() as usize;
                n[1] += g.k_limit.is_some() as usize;
                n[2] += g.limits().filter(|l| p.inputs.contains(&l.buf)).count();
            }
        }
        n
    };
    for t in [tiny(), llama(), qwen2(), gemma3()] {
        let kv = t.kv.as_ref().unwrap();
        let rows = kv.rows(3).unwrap();
        for target in [Target::Cpu, Target::Gpu] {
            let short = kv.short.iter().zip(&rows.short);
            let pairs = [(&kv.step, &rows.step), (&kv.prefill, &rows.prefill)];
            for (one, on_rows) in pairs.into_iter().chain(short) {
                let want = limits(one, target);
                assert!(want.iter().all(|&n| n > 0), "{target:?}");
                assert_eq!(limits(on_rows, target), want, "{target:?}");
            }
        }
    }
}

/// The step and the prefill write only the slots of the positions they
/// read into the cache, in place, in f32 and in f16, one row alone and on
/// rows: one iteration for each element of a slot of each token of each
/// row.
#[test]
fn caches_write_only_the_slots_they_read() {
    const ROWS: usize = 3;
    for t in [tiny(), llama_concat(), qwen2()] {
        let logits = t.fwd.outputs.iter().find(|o| o.name == "logits");
        for cache in [DType::F32, DType::F16] {
            let kv = Kv::new(&t.fwd, logits.unwrap().node, 3, cache).unwrap();
            let rows = kv.rows(ROWS).unwrap();
            for (g, slots) in [(&kv.step, 1), (&kv.prefill, kv.chunk)] {
                writes_slots_in_place(g, t.shape[1], slots);
            }
            for (g, slots) in [(&rows.step, 1), (&rows.prefill, kv.chunk)] {
                writes_slots_in_place(g, t.shape[1], slots);
            }
        }
    }
}

/// Prefills that several replies share write the cache of every reply in
/// place, only the slots of the prompt's tokens.
#[test]
fn shared_prefills_write_the_cache_of_every_reply() {
    let replies = Replies {
        prompts: 2,
        each: 3,
    };
    for t in [tiny(), llama_concat(), qwen2()] {
        let logits = t.fwd.outputs.iter().find(|o| o.name == "logits");
        for cache in [DType::F32, DType::F16] {
            let kv = Kv::new(&t.fwd, logits.unwrap().node, 3, cache).unwrap();
            let shared = kv.rows(replies).unwrap();
            assert_eq!(shared.prefill.inputs[0].ty.shape[0], 2);
            assert_eq!(shared.step.inputs[0].ty.shape[0], 6);
            assert_eq!(shared.prefill.states, shared.step.states);
            writes_slots_in_place(&shared.prefill, t.shape[1], kv.chunk);
        }
    }
}

/// The prefill multiplies by each weight once, on its chunk or at `pos`,
/// and so computes each attention once, as the step does.
#[test]
fn prefill_computes_each_matmul_once() {
    let matmuls = |g: &Graph| {
        (g.nodes.iter())
            .filter(|n| matches!(n.op, Op::MatMul { .. }))
            .count()
    };
    for t in [tiny(), llama_concat(), qwen2()] {
        let kv = kv_of(&t, 3);
        assert_eq!(matmuls(&kv.prefill), matmuls(&kv.step));
    }
}

/// Asserts that one loop kernel writes each cache of `g`, a model with a
/// context of `cols`, with `slots` slots of each row in place.
fn writes_slots_in_place(g: &Graph, cols: usize, slots: usize) {
    for target in [Target::Cpu, Target::Gpu] {
        let p = frugl_sched::schedule_for(g, target).unwrap();
        let states = (0..p.buffers.len())
            .map(|i| BufferId(i as u32))
            .filter(|&b| p.buffer(b).kind == BufKind::State);
        for s in states {
            let writers: Vec<_> = (p.kernels.iter())
                .filter(|k| k.writes().contains(&s))
                .collect();
            assert_eq!(writers.len(), 1, "{target:?}");
            let KernelBody::Loop(l) = &writers[0].body else {
                panic!("{target:?}: a GEMM writes the cache");
            };
            let elems = p.buffer(s).elems / cols * slots;
            assert_eq!(l.outer.iter().product::<usize>(), elems, "{target:?}");
            assert!(l.passes[0].stores[0].access.index.is_some(), "{target:?}");
        }
    }
}

/// Prompts of different lengths, token counts, temperatures and seeds.
/// The last asks for more tokens than its context has room for.
fn row_samplings() -> Vec<Sampling> {
    let s = |prompt: &str, tokens, temperature, seed| Sampling {
        prompt: prompt.into(),
        tokens,
        temperature,
        seed,
    };
    vec![
        s("ma", 5, 0.0, 0),
        s("m", 6, 0.8, 5),
        s("mary", 3, 0.0, 1),
        s("ha", 0, 0.8, 2),
        s("had a", 2, 0.8, 9),
        s("li", 6, 0.0, 3),
        s("lamb", 300, 0.0, 4),
    ]
}

/// What sampling on rows gives for `s` when one row alone gives `text`:
/// the same, up to the end of the context of `t` tokens.
fn until_full(s: &Sampling, text: &str, t: usize) -> String {
    let room = t + 1 - s.prompt.chars().count();
    text.chars().take(room).collect()
}

/// The interpreter generates on rows what it generates for each row
/// alone, with fewer texts than rows and with more, also with prefills
/// that read the prompts in chunks, where rows have different numbers of
/// chunks.
#[test]
fn interpreter_samples_rows_as_each_row_alone() {
    for t in [
        tiny(),
        llama(),
        qwen2(),
        chunked(tiny(), 3),
        chunked(qwen2(), 2),
        without_kv(tiny()),
    ] {
        let env = Env::<f32>::new(&t.step, 1);
        let all = row_samplings();
        let want: Vec<String> = (all.iter())
            .map(|s| until_full(s, &t.sample(&env, s).unwrap(), t.shape[1]))
            .collect();
        assert_eq!(want[6].chars().count(), t.shape[1] + 1 - 4);
        assert!(t.shape[1] < 300);
        for rows in [1, 3, 8] {
            assert_eq!(t.sample_rows(&env, &all, rows).unwrap(), want, "{rows}");
        }
    }
}

/// [`row_samplings`] with the prompts as the tokens of the vocabulary of
/// `t`.
fn token_samplings(t: &Trainer) -> Vec<TokenSampling> {
    let v = t.vocab.as_ref().unwrap();
    let tokens = |s: Sampling| TokenSampling {
        prompt: v.encode(&s.prompt).unwrap(),
        tokens: s.tokens,
        temperature: s.temperature,
        seed: s.seed,
        stops: Vec::new(),
        logprob: true,
    };
    row_samplings().into_iter().map(tokens).collect()
}

/// The tokens that the interpreter samples for `s` on `rows` rows, and
/// the number of rows in each group it gave them in.
fn sample_tokens(
    t: &Trainer,
    env: &Env<f32>,
    s: &[TokenSampling],
    rows: usize,
) -> Result<(Vec<Sampled>, Vec<usize>), String> {
    let (mut all, mut groups) = (Vec::new(), Vec::new());
    t.sample_tokens(env, s, rows, |group| {
        groups.push(group.len());
        all.extend(group);
        Ok(())
    })?;
    Ok((all, groups))
}

/// Rows with prompts of tokens generate the tokens of the texts that the
/// same prompts as text give, a group of rows at a time. Text data has no token that ends a
/// document, so every row ends at its length or at the end of its context.
#[test]
fn interpreter_samples_tokens_as_text() {
    for t in [tiny(), qwen2(), chunked(tiny(), 3)] {
        let env = Env::<f32>::new(&t.step, 1);
        let texts = t.sample_rows(&env, &row_samplings(), 3).unwrap();
        let (rows, groups) = sample_tokens(&t, &env, &token_samplings(&t), 3).unwrap();
        assert_eq!(groups, [3, 3, 1]);
        for ((s, text), row) in row_samplings().iter().zip(texts).zip(rows) {
            assert_eq!(t.vocab.as_ref().unwrap().decode(&row.tokens), text);
            let room = t.shape[1] + 1 - s.prompt.chars().count();
            assert_eq!(row.tokens.len(), s.tokens.min(room));
            assert_eq!(row.stop, Stop::Length);
            assert_eq!(row.logprob < 0.0, !row.tokens.is_empty());
            assert!(row.logprob.is_finite());
        }
        // The sum does not depend on what a row draws after it.
        let mut short = token_samplings(&t);
        short.iter_mut().for_each(|s| s.tokens = s.tokens.min(1));
        let mut none = short.clone();
        none.iter_mut().for_each(|s| s.logprob = false);
        let short = sample_tokens(&t, &env, &short, 3).unwrap().0;
        for (one, all) in short
            .iter()
            .zip(&sample_tokens(&t, &env, &token_samplings(&t), 3).unwrap().0)
        {
            assert!(all.logprob <= one.logprob && one.logprob <= 0.0);
        }
        let none = sample_tokens(&t, &env, &none, 3).unwrap().0;
        assert!(none.iter().all(|r| r.logprob == 0.0));
    }
    // An error from the taker of the groups stops sampling.
    let t = tiny();
    let mut groups = 0;
    let e = t.sample_tokens(
        &Env::<f32>::new(&t.step, 1),
        &token_samplings(&t),
        3,
        |_| {
            groups += 1;
            Err("full".into())
        },
    );
    assert_eq!((e, groups), (Err("full".to_string()), 1));
}

/// A row ends at the first of its stop tokens that it draws, which it
/// leaves out of its tokens, and the rows without stop tokens draw as
/// before. Prompts of tokens are checked against the model.
#[test]
fn rows_end_at_a_stop_token() {
    let t = tiny();
    let env = Env::<f32>::new(&t.step, 1);
    let mut all = token_samplings(&t);
    let free = sample_tokens(&t, &env, &all, 3).unwrap().0;
    // A token that row 1 draws first after other tokens.
    let drawn = &free[1].tokens;
    let at = (1..drawn.len()).find(|&i| !drawn[..i].contains(&drawn[i]));
    let at = at.expect("row 1 draws one token only");
    let stop = drawn[at];
    // Every other row stops at it too, or at nothing.
    for (r, s) in all.iter_mut().enumerate() {
        s.logprob = false;
        if r % 2 == 1 {
            s.stops = vec![stop, u32::MAX];
        }
    }
    let rows = sample_tokens(&t, &env, &all, 3).unwrap().0;
    assert_eq!(rows[1].tokens.len(), at);
    for ((s, free), row) in all.iter().zip(&free).zip(&rows) {
        let first = free.tokens.iter().position(|&k| k == stop);
        let want = match first.filter(|_| !s.stops.is_empty()) {
            Some(i) => Sampled {
                tokens: free.tokens[..i].to_vec(),
                stop: Stop::Token(stop),
                logprob: 0.0,
            },
            None => Sampled {
                logprob: 0.0,
                ..free.clone()
            },
        };
        assert_eq!(row, &want);
    }
    for (prompt, e) in [
        (vec![], "the prompt has no tokens"),
        (vec![u32::MAX], "the model has"),
    ] {
        let s = TokenSampling {
            prompt,
            ..all[0].clone()
        };
        let got = sample_tokens(&t, &env, &[s], 1).unwrap_err();
        assert!(got.contains(e), "{got}");
    }
}

/// With the portable GEMM, the compiled models generate on rows what they
/// generate for each row alone, in C, on the GPU and with the CUDA models
/// compiled as C, with f32, bf16 and q8 weights, also with a prefill that
/// reads the prompts in chunks. The first model also runs on more rows than
/// there are prompts.
#[test]
fn compiled_samples_rows_as_each_row_alone() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let opts = portable();
    let mut devices = vec![Device::Cpu, Device::CudaEmulated];
    if have_metal() {
        devices.push(Device::Metal);
    }
    let cases: [(Trainer, Weights, &[usize]); 6] = [
        (tiny(), Weights::F32, &[3, 8]),
        (without_kv(tiny()), Weights::F32, &[3]),
        (chunked(tiny(), 3), Weights::F32, &[3]),
        (trainer(LLAMA, &llama_blocks()), Weights::Q8, &[3]),
        (qwen2(), Weights::Bf16, &[3]),
        (gemma4(), Weights::F32, &[3]),
    ];
    for (t, weights, rows) in &cases {
        let params = drawn(t);
        let all = row_samplings();
        for &device in &devices {
            let one = t.build_sampler(&opts, device, *weights, || {}).unwrap();
            let want: Vec<String> = (all.iter())
                .map(|s| {
                    let text = t.sample_from(&one, params.clone(), s).unwrap();
                    until_full(s, &text, t.shape[1])
                })
                .collect();
            for &rows in *rows {
                let sampler = t
                    .build_row_sampler(&opts, device, *weights, rows, usize::MAX, || {})
                    .unwrap();
                let texts = t.sample_rows_from(&sampler, params.clone(), 0, &all);
                assert_eq!(texts.unwrap(), want, "{device:?}, {rows} rows");
            }
        }
    }
}

/// Prompts with the same start, which the rows read once and keep from one group
/// to the next, get the text that each gets alone, bit for bit. So do prompts with
/// another start after them, one that is all of another and several replies
/// to each prompt. Rows end at different lengths, so others take their places.
#[test]
fn prompts_with_the_same_start_sample_as_each_alone() {
    let edits = [
        ("const maxT = 64;", "const maxT = 160;"),
        ("const T = 64;", "const T = 160;"),
        ("const C = 128; const L = 4;", "const C = 32;  const L = 2;"),
    ];
    let t = trainer(SHAKESPEARE, &edits);
    let start = |by: usize, n: usize| (0..n).map(move |i| ((i * by + 3) % 20) as u32);
    let mut all = Vec::new();
    for (by, n, more) in [
        (7, 80, [3, 40, 70].as_slice()),
        (7, 90, &[5, 0, 1]),
        (11, 75, &[4, 8, 70]),
        (11, 20, &[2, 3]),
    ] {
        for (k, &more) in more.iter().enumerate() {
            let prompt: Vec<u32> = start(by, n).chain(start(13 + k, more)).collect();
            for _ in 0..2 {
                all.push(TokenSampling {
                    prompt: prompt.clone(),
                    tokens: [30, 4, 17][all.len() % 3],
                    temperature: 1.0,
                    seed: all.len() as u64,
                    stops: vec![0, 5],
                    logprob: true,
                });
            }
        }
    }
    let env = Env::<f32>::new(&t.step, 1);
    // Each prompt in a call of its own, so nothing of another is in the caches.
    let want: Vec<Sampled> = (all.iter())
        .flat_map(|s| {
            sample_tokens(&t, &env, std::slice::from_ref(s), 1)
                .unwrap()
                .0
        })
        .collect();
    assert_eq!(sample_tokens(&t, &env, &all, 1).unwrap().0, want);
    assert_eq!(sample_tokens(&t, &env, &all, 4).unwrap().0, want);
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    for device in [Device::Cpu, Device::CudaEmulated] {
        for rows in [
            Replies::from(4),
            Replies {
                prompts: 2,
                each: 2,
            },
        ] {
            let sampler = t
                .build_row_sampler(&portable(), device, Weights::F32, rows, usize::MAX, || {})
                .unwrap();
            let mut got = Vec::new();
            t.sample_tokens_from(&sampler, drawn(&t), 0, &all, |group| {
                got.extend(group);
                Ok(())
            })
            .unwrap();
            let tokens = |s: &[Sampled]| -> Vec<_> {
                s.iter().map(|s| (s.tokens.clone(), s.stop)).collect()
            };
            assert_eq!(tokens(&got), tokens(&want), "{device:?}, {rows:?}");
            if device == Device::Cpu {
                assert_eq!(got, want, "{rows:?}");
            }
        }
    }
}

/// A reply goes on with the same logits, to the bit, after its cache moved
/// from the model of one row to a row beside others, and back. The other
/// rows keep theirs.
#[test]
fn caches_move_between_one_row_and_several() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let opts = portable();
    let cases = [
        (tiny(), Weights::F32),
        (trainer(LLAMA, &llama_blocks()), Weights::Q4),
        (qwen2(), Weights::Bf16),
        (gemma3(), Weights::F32),
        (gemma4(), Weights::F32),
    ];
    for (t, weights) in &cases {
        let sampler = t
            .build_serving_sampler(&opts, Device::Cpu, *weights, 3, || {})
            .unwrap();
        let v = t.classes() as u32;
        let size = t.shape[1];
        // Rows of different lengths, the last one full in the end.
        let texts: Vec<Vec<u32>> = [size - 1, size - 2, size]
            .iter()
            .enumerate()
            .map(|(r, &n)| {
                (0..n as u32)
                    .map(|i| (i * i + 5 * r as u32 + 1) % v)
                    .collect()
            })
            .collect();
        t.with_rows(&sampler, drawn(t), 0, |one, _, rows| {
            let rows = rows.expect("the model runs on rows");
            assert!(rows.copies());
            // The logits after each token, by a model of one row.
            let mut want = Vec::new();
            for text in &texts {
                let mut all = Vec::new();
                for (pos, &k) in text.iter().enumerate() {
                    all.push(bits(&one.logits(Feed::Next(k, pos))?));
                }
                want.push(all);
            }
            // One row reads the start of each text and hands it over.
            let start = 2;
            for (r, text) in texts.iter().enumerate() {
                let row = one.logits(Feed::Window(&text[..start + r], 0))?;
                assert_eq!(bits(&row), want[r][start + r - 1]);
                rows.copy(r, 0..start + r, true);
            }
            // The rows share steps until the shortest text ends.
            let steps = texts.iter().map(Vec::len).min().unwrap() - start - 2;
            assert!(steps > 0);
            for i in 0..steps {
                let feeds: Vec<(u32, usize)> = (texts.iter().enumerate())
                    .map(|(r, text)| (text[start + r + i], start + r + i))
                    .collect();
                let out = rows.logits(Feeds::Next(&feeds))?;
                for (r, row) in out.chunks(out.len() / 3).enumerate() {
                    assert_eq!(bits(row), want[r][feeds[r].1], "row {r}, step {i}");
                }
            }
            // Each goes on alone, the last one first.
            for (r, text) in texts.iter().enumerate().rev() {
                let n = start + r + steps;
                rows.copy(r, 0..n, false);
                for pos in n..text.len() {
                    let row = one.logits(Feed::Next(text[pos], pos))?;
                    assert_eq!(bits(&row), want[r][pos], "row {r}, position {pos}");
                }
            }
            Ok(())
        })
        .unwrap();
    }
}

/// The models on rows in the training step's arena generate, on the
/// step's params, the tokens that a row sampler generates, in C, on the GPU
/// and with the CUDA models compiled as C. The arena is the step's, or
/// larger by what [`Trainer::plan_run`] plans when the rows need more
/// than the step's working memory.
#[test]
fn rows_in_the_training_arena_sample_as_a_row_sampler() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let opts = portable();
    let mut devices = vec![Device::Cpu, Device::CudaEmulated];
    if have_metal() {
        devices.push(Device::Metal);
    }
    let collect = |all: &mut Vec<Sampled>, group: Vec<Sampled>| -> Result<(), String> {
        all.extend(group);
        Ok(())
    };
    for t in [tiny(), chunked(qwen2(), 2)] {
        let env = Env::<f32>::new(&t.step, 1);
        let params = t.checkpoint(env.clone(), 0).unwrap().params;
        let s = token_samplings(&t);
        for &device in &devices {
            for rows in [3, 8] {
                let sampler = t
                    .build_row_sampler(&opts, device, Weights::F32, rows, usize::MAX, || {})
                    .unwrap();
                let mut want = Vec::new();
                let each = |g| collect(&mut want, g);
                t.sample_tokens_from(&sampler, params.clone(), 0, &s, each)
                    .unwrap();
                let c = t.build_with_rows(&opts, device, rows, || {}).unwrap();
                let mut got = Vec::new();
                t.sample_tokens_c(&c, &env, &s, |g| collect(&mut got, g))
                    .unwrap();
                assert_eq!(got, want, "{device:?}, {rows} rows");
            }
        }
    }
    // Several replies to each prompt, whose prefill reads it once.
    for t in [tiny(), chunked(qwen2(), 2), gemma3()] {
        let env = Env::<f32>::new(&t.step, 1);
        let params = t.checkpoint(env.clone(), 0).unwrap().params;
        let s: Vec<TokenSampling> = (token_samplings(&t).into_iter())
            .flat_map(|s| (0..3).map(move |i| (i, s.clone())))
            .map(|(i, s)| TokenSampling {
                seed: s.seed + 100 * i,
                // The two plans round differently on an emulated GPU, which
                // shows in the last digits of the sum and in no token.
                logprob: false,
                ..s
            })
            .collect();
        let replies = Replies {
            prompts: 2,
            each: 3,
        };
        for &device in &devices {
            let sampler = t.build_row_sampler(&opts, device, Weights::F32, 6, usize::MAX, || {});
            let mut want = Vec::new();
            let each = |g| collect(&mut want, g);
            t.sample_tokens_from(&sampler.unwrap(), params.clone(), 0, &s, each)
                .unwrap();
            let c = t.build_with_rows(&opts, device, replies, || {}).unwrap();
            let mut got = Vec::new();
            t.sample_tokens_c(&c, &env, &s, |g| collect(&mut got, g))
                .unwrap();
            assert_eq!(got, want, "{device:?}");
            let e = t.sample_tokens_c(&c, &env, &s[1..], |_| Ok(()));
            assert!(e.unwrap_err().contains("different prompts"));
        }
    }
    let mut t = tiny();
    let fit = t.fit(None).unwrap();
    let (one, many) = (
        t.plan_run(&fit, Some(1.into()), true),
        t.plan_run(&fit, Some(128.into()), true),
    );
    let (one, many) = (one.unwrap(), many.unwrap());
    assert_eq!(
        (one.persistent_bytes, one.step_bytes),
        (many.persistent_bytes, many.step_bytes)
    );
    let sizes = format!("{one:?} {many:?}");
    assert!(
        one.rows_bytes < many.step_bytes && many.step_bytes < many.rows_bytes,
        "{sizes}"
    );
    assert_eq!(many.total_bytes(), many.persistent_bytes + many.rows_bytes);
    let c = t.build_with_rows(&opts, Device::Cpu, 128, || {}).unwrap();
    let more = (c.arena_bytes - c.step_arena_bytes) as u64;
    assert_eq!(more, many.rows_bytes - many.step_bytes);
    let e = without_kv(tiny()).build_with_rows(&opts, Device::Cpu, 2, || {});
    assert!(e.err().unwrap().contains("needs a KV cache"));
}

/// Two conversations that take turns in one compiled model get the tokens
/// and the logits that each gets from a model of its own, bit for bit.
/// From the second round on the cache of each comes back, so only its new
/// tokens are read.
#[test]
fn conversations_take_turns_in_c_with_the_bits_of_one_alone() {
    if !have_cc() {
        eprintln!("skipped, needs `cc`");
        return;
    }
    let t = trainer(
        QWEN2,
        &and(&SMALL_QWEN2, &[("const T = 8;", "const T = 256;")]),
    );
    // With a library a prefill and a step round differently, so a
    // conversation that is read again has other bits than one that goes
    // on. Only the portable GEMM gives it the same.
    for portable_gemm in [false, true] {
        let opts = COptions {
            portable_gemm,
            ..COptions::default()
        };
        let sampler = t
            .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
            .unwrap();
        // With the logits each token is a step of its own. Without them
        // the model that feeds itself writes the reply.
        let sampled = Draw {
            logits: true,
            ..Draw::new(0.8, 6)
        };
        for draw in [sampled, Draw::new(0.0, 6), Draw::new(0.8, 6)] {
            take_turns(&t, &sampler, &draw, portable_gemm);
        }
    }
}

/// Runs two conversations in turns and alone with `draw`, as the test above
/// says. Without room each turn reads its conversation again, which gives
/// the bits of the conversation alone if `reread` is set. The two then share
/// their first tokens too, which the second does not read again.
fn take_turns(t: &Trainer, sampler: &frugl_train::Sampler, draw: &Draw, reread: bool) {
    // The tokens that follow the first prompt of a conversation in each
    // round, and what each round got: its reply, the bits of the logits it
    // was drawn from and the tokens that the cache held.
    type Round = (Vec<u32>, Vec<u64>, usize);
    let start = if reread { 1 } else { 6 };
    let talks = [
        [&[1, 2, 3, 4, 5][..], &[7; 80]].concat(),
        [&[start, 2, 3, 4, 5][..], &[9; 100]].concat(),
    ];
    let shared = if reread { 5 } else { 0 };
    let run = |order: &[usize], room: usize| -> Vec<Vec<Round>> {
        t.with_sampler(sampler, loud(t), 0, |m, _| {
            let mut c = t.context(Device::Cpu).with_room(room);
            let mut prompts = talks.clone();
            let mut got = vec![Vec::new(); talks.len()];
            for round in 0..3 {
                for &k in order {
                    let cached = c.turn(m, &prompts[k], 0, Vec::new())?;
                    let mut bits = Vec::new();
                    let mut rng = Rng(5 + k as u64);
                    c.generate(m, true, draw, &[], &mut rng, &mut |_, row| {
                        bits.extend(row.into_iter().flatten().map(|v| v.to_bits()));
                        true
                    })?;
                    let reply = c.tokens()[prompts[k].len()..].to_vec();
                    prompts[k].extend(&reply);
                    prompts[k].extend([10 + round, 11, 12]);
                    got[k].push((reply, bits, cached));
                }
            }
            Ok(got)
        })
        .unwrap()
    };
    let turns = run(&[0, 1], 1 << 30);
    let again = run(&[0, 1], 0);
    let same = |a: &Round, b: &Round| a.0 == b.0 && a.1 == b.1;
    for k in 0..talks.len() {
        let alone = &run(&[k], 0)[k];
        for round in 0..3 {
            assert!(
                same(&turns[k][round], &alone[round]),
                "{k} in round {round}"
            );
            assert!(
                !reread || same(&again[k][round], &alone[round]),
                "{k} in round {round}"
            );
            if round > 0 {
                // The cache held the prompt and all of the reply but its
                // last token, as that of one conversation alone, and
                // without room only the start that the two share.
                assert_eq!(turns[k][round].2, alone[round].2);
                assert_eq!(again[k][round].2, shared);
            }
        }
    }
    assert!(turns[0][1].2 > 80 && turns[1][1].2 > 100);
}

/// A chunk of a prefill ends at the last new token, so it can read cached
/// tokens again, which gives them other bits with a library such as
/// OpenBLAS. The copy of a conversation keeps up with those too: in turns
/// each gets the bits that it gets alone, however many tokens are new.
#[test]
fn a_copy_holds_the_positions_that_a_prefill_reads_again() {
    if !have_cc() {
        eprintln!("skipped, needs `cc`");
        return;
    }
    let edits = and(&SMALL_QWEN2, &[("const T = 8;", "const T = 1024;")]);
    let texts = [RHYMES.repeat(4), RHYMES_VAL.repeat(4)];
    let t = Trainer::from_texts(&module(QWEN2, &edits), &[&texts[0], &texts[1]]).unwrap();
    let t = chunked(t, 256);
    let sampler = t
        .build_sampler(&COptions::default(), Device::Cpu, Weights::F32, || {})
        .unwrap();
    let draw = Draw {
        logits: true,
        ..Draw::new(0.0, 6)
    };
    let same = [30, 100, 150].map(|new| {
        let run = |order: &[usize]| {
            t.with_sampler(&sampler, loud(&t), 0, |m, _| {
                let mut c = t.context(Device::Cpu).with_room(1 << 30);
                let mut prompts = [vec![7; 300], vec![9; 300]];
                let mut got = Vec::new();
                for &k in order {
                    c.turn(m, &prompts[k], 0, Vec::new())?;
                    let mut bits = Vec::new();
                    c.generate(m, true, &draw, &[], &mut Rng(0), &mut |_, row| {
                        bits.extend(row.into_iter().flatten().map(|v| v.to_bits()));
                        true
                    })?;
                    let reply = c.tokens()[prompts[k].len()..].to_vec();
                    prompts[k].extend(reply);
                    prompts[k].extend((0..new).map(|i| 10 + i % 20));
                    if k == 0 {
                        got.push(bits);
                    }
                }
                Ok(got)
            })
            .unwrap()
        };
        let (turns, alone) = (run(&[0, 1, 0, 1, 0, 1, 0]), run(&[0, 0, 0, 0]));
        (new, turns == alone)
    });
    assert_eq!(same, [(30, true), (100, true), (150, true)]);
}

/// A step that rounds the operands of its matmuls to f16 keeps the rounded
/// copies of the params next to them. The models that draw replies in its
/// arena round nothing, so their caches start after those copies and they
/// take what they take beside a step in f32.
#[test]
fn replies_take_the_same_beside_a_step_in_f16() {
    let run = |target, replies: Replies| {
        let mut t = tiny();
        let fit = t.fit_for(None, target).unwrap();
        let run = t.plan_run(&fit, Some(replies), true);
        run.unwrap_or_else(|e| panic!("{replies:?}: {e}"))
    };
    let of = |prompts, each| Replies { prompts, each };
    for replies in [of(1, 1), of(8, 1), of(1, 8), of(8, 8), of(64, 8)] {
        let whole = run(Target::Cuda, replies);
        let half = run(Target::CudaF16 { least: 1 }, replies);
        assert!(half.persistent_bytes > whole.persistent_bytes);
        assert_eq!(half.rows_bytes, whole.rows_bytes, "{replies:?}");
    }
}
