//! A pass that checks guessed tokens gives each row the bits that a step for
//! that token gives, so guesses never change a reply. The models have random
//! weights: grouped queries, sliding windows and experts.

use frugl_ir::DType;
use frugl_train::{
    COptions, Device, Feed, GUESSES, Kv, Logits, NewOptions, RunOptions, Saved, SavedData, Trainer,
    Tune, Weights, hf_program,
};
use std::path::Path;

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

#[allow(dead_code)]
mod common;
use common::value;
use tools::{have_cc, have_metal};

const QWEN3: &str = r#"{
  "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "attention_bias": false, "head_dim": 32, "hidden_act": "silu", "hidden_size": 64,
  "intermediate_size": 160, "max_position_embeddings": 512, "num_attention_heads": 4,
  "num_hidden_layers": 2, "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
  "rope_scaling": null, "rope_theta": 1000000.0, "tie_word_embeddings": true,
  "use_sliding_window": false, "vocab_size": 96
}"#;
const GEMMA3: &str = r#"{
  "architectures": ["Gemma3ForCausalLM"], "model_type": "gemma3_text",
  "attention_bias": false, "attn_logit_softcapping": null,
  "final_logit_softcapping": null, "head_dim": 16,
  "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 32,
  "intermediate_size": 64, "max_position_embeddings": 512,
  "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
  "num_attention_heads": 4, "num_hidden_layers": 3, "num_key_value_heads": 1,
  "query_pre_attn_scalar": 16, "rms_norm_eps": 1e-06,
  "rope_local_base_freq": 10000.0, "rope_scaling": null, "rope_theta": 1000000.0,
  "sliding_window": 5, "tie_word_embeddings": true, "vocab_size": 96
}"#;
const QWEN3_MOE: &str = include_str!("qwen3_moe_config.json");

/// The context of the models.
const T: usize = 128;

/// The model of `config` with a cache in `cache` and its params.
fn model(config: &str, cache: DType) -> (Trainer, Vec<Saved>) {
    let o = NewOptions {
        batch: 1,
        context: T,
        file: "guess.frugl".into(),
        sharded: false,
        lora: None,
        tune: Tune::Text,
    };
    let src = hf_program(config.as_bytes(), &o).unwrap();
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "guess.frugl", &src)));
    let mut t = Trainer::for_model(&m, Path::new("."), None).unwrap();
    let logits = t.fwd.outputs.iter().find(|o| o.name == "logits").unwrap();
    t.kv = Ok(Kv::new(&t.fwd, logits.node, 16, cache).unwrap());
    let params = (m.graph.params.iter())
        .map(|p| Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: SavedData::F32((0..p.ty.elems()).map(|i| value(&p.name, i)).collect()),
        })
        .collect();
    (t, params)
}

/// Tokens that do not repeat with a short period.
fn text(n: usize) -> Vec<u32> {
    let mut x = 7usize;
    let next = |_| {
        x = (x * 1103515245 + 12345) % (1 << 31);
        (x >> 16) as u32 % 32
    };
    (0..n).map(next).collect()
}

/// Reads a prompt, then checks guesses of which some are wrong and goes on
/// after the right ones, far enough to go around a window. Each row has to
/// have the bits of a step.
fn rows_are_steps(m: &mut Logits, what: &str) {
    let tokens = text(T);
    let read = |m: &mut Logits| m.logits(Feed::Window(&tokens[..20], 0)).unwrap();
    read(m);
    let want: Vec<Vec<f64>> = (20..T)
        .map(|p| m.logits(Feed::Next(tokens[p], p)).unwrap())
        .collect();
    assert!(m.checks(), "{what}: no model checks guesses");
    read(m);
    let mut at = 20;
    while at + GUESSES < T {
        let right = at % (GUESSES + 1);
        let mut guess = tokens[at..=at + GUESSES].to_vec();
        for wrong in &mut guess[right + 1..] {
            *wrong = (*wrong + 1) % 32;
        }
        let rows = m.check(&guess, at).unwrap();
        for (row, got) in rows[..=right].iter().enumerate() {
            let want = &want[at + row - 20];
            let far = (got.iter().zip(want)).fold(0f64, |m, (a, b)| m.max((a - b).abs()));
            assert_eq!(far, 0.0, "{what}: row {row} at {at}");
        }
        at += right + 1;
        // A step after wrong guesses writes over them.
        if at.is_multiple_of(3) && at < T {
            assert!(m.logits(Feed::Next(tokens[at], at)).unwrap() == want[at - 20]);
            at += 1;
        }
    }
}

/// Runs [`rows_are_steps`] on `device` for each cache and way to keep the
/// weights. Each of `kernels` is whether the GEMM is the portable one and
/// whether the kernels are those of frugl.
fn compiled(config: &str, device: Device, kernels: &[(bool, bool)]) {
    for cache in [DType::F32, DType::F16] {
        let (t, params) = model(config, cache);
        for weights in [Weights::F32, Weights::Bf16, Weights::Q8, Weights::Q4] {
            for &(portable_gemm, own_kernels) in kernels {
                let opts = COptions {
                    portable_gemm,
                    own_kernels,
                    ..COptions::default()
                };
                let what = format!("{weights:?}, {cache}, {portable_gemm}, {own_kernels}");
                let sampler = t.build_sampler(&opts, device, weights, || {});
                let run = |m: &mut Logits, _| {
                    rows_are_steps(m, &what);
                    Ok(())
                };
                (t.with_sampler(&sampler.unwrap(), params.clone(), 0, run)).unwrap();
            }
        }
    }
}

/// The generated C and frugl's own kernels, with the portable GEMM and with
/// the library of this computer.
fn on_the_cpu(config: &str) {
    if have_cc() {
        compiled(config, Device::Cpu, &[(true, false), (false, false)]);
    }
    compiled(config, Device::Cpu, &[(true, true), (false, true)]);
}

/// The generated CUDA code, emulated on the CPU.
fn on_cuda(config: &str) {
    if have_cc() {
        compiled(config, Device::CudaEmulated, &[(true, false)]);
    }
}

#[test]
fn rows_of_grouped_queries_are_steps() {
    on_the_cpu(QWEN3);
}

#[test]
fn rows_of_sliding_windows_are_steps() {
    on_the_cpu(GEMMA3);
}

#[test]
fn rows_of_experts_are_steps() {
    on_the_cpu(QWEN3_MOE);
}

#[test]
fn rows_of_grouped_queries_are_steps_on_cuda() {
    on_cuda(QWEN3);
}

#[test]
fn rows_of_sliding_windows_are_steps_on_cuda() {
    on_cuda(GEMMA3);
}

#[test]
fn rows_of_experts_are_steps_on_cuda() {
    on_cuda(QWEN3_MOE);
}

/// The interpreter gives each row the bits of its steps too, and those that
/// the generated C gives with the portable GEMM.
#[test]
fn rows_are_those_of_the_interpreter() {
    for (config, cache) in [
        (QWEN3, DType::F32),
        (GEMMA3, DType::F16),
        (QWEN3_MOE, DType::F32),
    ] {
        let (t, params) = model(config, cache);
        let tokens = text(40);
        let run = |m: &mut Logits, _| {
            m.logits(Feed::Window(&tokens[..20], 0))?;
            let mut rows = m.check(&tokens[20..24], 20)?;
            rows.push(m.logits(Feed::Next(tokens[22], 22))?);
            rows.extend(m.check(&tokens[23..27], 23)?);
            Ok(rows)
        };
        let start = RunOptions {
            from: Some(params.clone()),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(start).unwrap();
        let want: Vec<Vec<f64>> = t.with_env(&env, run).unwrap();
        assert_eq!(want[2], want[4]);
        assert_eq!(want[3], want[5]);
        if have_cc() {
            let opts = COptions {
                portable_gemm: true,
                ..COptions::default()
            };
            let sampler = t.build_sampler(&opts, Device::Cpu, Weights::F32, || {});
            let got = t.with_sampler(&sampler.unwrap(), params, 0, run).unwrap();
            assert_eq!(got, want);
        }
    }
}

#[test]
fn rows_are_steps_on_metal() {
    if have_cc() && have_metal() {
        for config in [QWEN3, GEMMA3, QWEN3_MOE] {
            compiled(config, Device::Metal, &[(false, false)]);
        }
    }
}
