//! A Flint that `frugl new` writes a program for, checked against Hugging
//! Face transformers on a small `FlintForCausalLM`: 6 layers, of which the
//! first 2 have a dense MLP, the others 8 experts and a shared one, and 3 a
//! sliding window of 5 tokens with RoPE. Each head has a sink.
//!
//! `flint_reference.py` writes `flint_golden.json` with what transformers
//! computes for the model of `flint_config.json`. The weights come from a
//! formula that the script and this test share. Both write them under the
//! names of the published files. `window.rs` checks the cache of the layers
//! with a window on longer texts.

use frugl_ir::DType;
use frugl_plan::FitError;
use frugl_sched::Target;
use frugl_train::json::Json;
use frugl_train::{
    Batch, Device, Lora, NewOptions, RunOptions, Saved, Trainer, Tune, Weights, hf_is_mixture,
    hf_longest, hf_lora_targets, hf_program,
};
use std::path::Path;

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

mod common;
use common::{numbers, tensors, value};

// This test needs only some of what the small models share.
#[allow(dead_code)]
#[path = "common/small.rs"]
mod small;
use small::{
    PORTABLE, dir, from, grads, largest_diff, logits_match, norm, step_matches, with_lora,
};

#[allow(dead_code)]
#[path = "common/table.rs"]
mod table;
use table::{Raw, f32s};

const CONFIG: &str = include_str!("flint_config.json");
const GOLDEN: &str = include_str!("flint_golden.json");

/// The rows and the tokens of a row of the batch, which is longer than two
/// windows.
const B: usize = 2;
const T: usize = 11;

fn options(lora: Option<Lora>) -> NewOptions {
    NewOptions {
        batch: B,
        context: T,
        file: "flint.frugl".into(),
        sharded: false,
        lora,
        tune: Tune::Text,
    }
}

fn lora() -> Lora {
    Lora::new(2, Lora::targets("q,k,v,o").unwrap())
}

/// The program of the model. If the model's own params are not `frozen`,
/// they train too. With b1 = 0, AdamW's first moment after one step is the
/// gradient.
fn program(lora: Option<Lora>, frozen: bool) -> frugl_front::Module {
    let mut src = hf_program(CONFIG.as_bytes(), &options(lora)).unwrap();
    src = src.replace("AdamW(lr = 1e-3)", "AdamW(lr = 1e-3, b1 = 0.0)");
    if !frozen {
        src = src.replace("  freeze    ", "  // not frozen: ");
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "flint.frugl", &src)))
}

/// Writes the model's file to `dir` and reads its params from there.
fn model(dir: &Path) -> (Trainer, Vec<Saved>) {
    let m = program(None, true);
    let mut file: Vec<Raw> = Vec::new();
    for (param, from) in &m.train.as_ref().unwrap().tensors {
        let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
        let (names, shape) = tensors(from, &p.ty.shape);
        let n: usize = shape.iter().product();
        for name in names {
            let values = (0..n).map(|i| value(&name, i));
            file.push(f32s(&name, &shape, values));
        }
    }
    let path = dir.join("model.safetensors");
    table::write(&path, &file);
    let mut t = Trainer::for_model(&m, dir, None).unwrap();
    // Chunks that a prompt does not fill.
    t.set_kv(&m, 4, DType::F32).unwrap();
    let params = t.load_from(&path).unwrap();
    assert!(t.missing_params(&params.clone().into()).is_empty());
    (t, params)
}

/// The batch whose loss the reference has.
fn batch(golden: &Json) -> Batch {
    Batch {
        idx: numbers(golden.get("idx").unwrap()),
        tgt: (0..B * T).map(|i| ((i * 5 + 1) % 64) as f64).collect(),
        mask: None,
        adv: None,
    }
}

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("flint");
    let (t, params) = model(&dir);
    logits_match(&t, params, &batch(&golden), &golden);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn loss_and_gradients_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("flint-grads");
    let (_, params) = model(&dir);
    for frozen in [false, true] {
        let m = program(Some(lora()), frozen);
        step_matches(&m, frozen, &dir, &params, &batch(&golden), &golden, None);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// In the smallest budget of the CUDA step the experts wait in host memory and
/// each layer copies its own. Compiled as C it then gives the bits of the step
/// with all weights on the GPU. Both are as close to the C step as matmuls
/// that round to f16 are.
// Slow: compiles three training steps.
#[test]
fn experts_in_host_memory_train_as_in_c() {
    if !tools::have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("flint-host");
    let (_, params) = model(&dir);
    let batch = batch(&golden);
    let tokens: Vec<u32> = batch.idx.iter().map(|&k| k as u32).collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &tokens, 64).unwrap();
    }
    let m = program(Some(lora()), true);
    let new = || Trainer::with_weights(&m, &dir, None, Weights::Bf16).unwrap();
    let run = |t: &Trainer, device| {
        let c = t.build_native(&PORTABLE(), device, || {}).unwrap();
        let o = RunOptions {
            batch: Some(&batch),
            steps: 1,
            ..from(&with_lora(&m, params.clone()))
        };
        let run = t.run_c(&c, o, |_| {}).unwrap();
        (run.losses[0], grads(&m, t, &run.env.states))
    };
    let mut c = new();
    c.fit(None).unwrap();
    let (loss, want) = run(&c, Device::Cpu);
    let Err(FitError::TooBig { best, .. }) = new().fit_for(Some(1), Target::Cuda) else {
        panic!("a step fits in a byte");
    };
    let (mut waits, mut on_gpu) = (new(), new());
    let fit = (waits.fit_for(Some(best.total_bytes()), Target::Cuda)).unwrap();
    let hosted = &fit.hosted.as_ref().unwrap().names;
    for name in ["expert_gate_w", "expert_up_w", "expert_down_w"] {
        assert!(hosted.iter().any(|n| n == name), "{name}");
    }
    on_gpu.step = fit.graph.clone();
    let [got, same] = [waits, on_gpu].map(|t| run(&t, Device::CudaEmulated));
    // The message of `assert_eq` would print each gradient.
    assert!(got == same, "{} {}", got.0, same.0);
    assert!((got.0 - loss).abs() < 1e-3, "{} {loss}", got.0);
    assert_eq!(got.1.len(), want.len());
    for (name, g) in &want {
        let off = largest_diff(got.1[name].iter().copied(), g) / norm(g.iter().copied());
        assert!(off < 1e-2, "{name}: {off:e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// q4 rounds the experts and leaves the router and the sinks alone, also in
/// a program without LoRA, for the model that samples.
#[test]
fn q4_leaves_the_router_and_the_sinks_alone() {
    let kept = |name: &str| ["router_w", "sinks"].contains(&name);
    let q4 = Lora {
        weights: Some(Weights::Q4),
        ..lora()
    };
    let m = program(Some(q4), true);
    let t = Trainer::for_plan(&m, Weights::of(&m)).unwrap();
    let q4 = |name: &str| {
        let p = t.step.params.iter().find(|p| p.name.starts_with(name));
        p.unwrap().ty.dtype == DType::Q4
    };
    assert!(!q4("router_w") && !q4("sinks") && q4("expert_gate_w"));
    for p in &program(None, true).graph.params {
        assert_eq!(p.exact, kept(&p.name), "{}", p.name);
    }
}

#[test]
fn the_config_gives_the_choices_of_frugl_new() {
    let config = CONFIG.as_bytes();
    assert_eq!(hf_longest(config), Ok(Some(512)));
    assert!(hf_is_mixture(config));
    assert_eq!(hf_lora_targets(config), ["q", "k", "v", "o"]);
    for tune in [Tune::Chat, Tune::Grpo] {
        let o = NewOptions {
            tune,
            context: T + 1,
            ..options(Some(lora()))
        };
        frugl_front::compile(&hf_program(config, &o).unwrap()).unwrap();
    }
}
