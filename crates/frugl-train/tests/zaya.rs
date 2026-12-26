//! A ZAYA that `frugl new` writes a program for, checked against Hugging Face
//! transformers on a small `ZayaForCausalLM`: 3 layers with 4 experts, of
//! which some tokens take none.
//!
//! `zaya_reference.py` writes `zaya_golden.json` with what transformers
//! computes for the model of `zaya_config.json`. The weights come from a
//! formula that the script and this test share. Both write them under the
//! names of the published files.

use frugl_ir::DType;
use frugl_train::json::Json;
use frugl_train::{
    Batch, Lora, NewOptions, Saved, Trainer, Tune, Weights, hf_is_mixture, hf_longest,
    hf_lora_targets, hf_program,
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
use small::{dir, logits_match, step_matches};

#[allow(dead_code)]
#[path = "common/table.rs"]
mod table;
use table::{Raw, f32s};

const CONFIG: &str = include_str!("zaya_config.json");
const GOLDEN: &str = include_str!("zaya_golden.json");

/// The rows and the tokens of a row of the batch.
const B: usize = 2;
const T: usize = 11;

fn options(lora: Option<Lora>) -> NewOptions {
    NewOptions {
        batch: B,
        context: T,
        file: "zaya.frugl".into(),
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
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "zaya.frugl", &src)))
}

/// Value `i` of the tensor `name`, as `own` of `zaya_reference.py` gives it.
fn own(name: &str, i: usize) -> f32 {
    let x = value(name, i);
    match name {
        n if n.ends_with("balancing_biases") => x * 0.25,
        n if n.ends_with("_scale") => x + 1.0,
        n if n.contains(".mlp.gate.") => x * 2.0,
        _ => x,
    }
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
            let values = (0..n).map(|i| own(&name, i));
            file.push(f32s(&name, &shape, values));
        }
    }
    // The program leaves out the draft heads of ZAYA1.5.
    for other in ["diffusion_markov_head.w1", "diffusion_output_layer.weight"] {
        file.push(f32s(other, &[2], [0.0; 2]));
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
    let dir = dir("zaya");
    let (t, params) = model(&dir);
    logits_match(&t, params, &batch(&golden), &golden);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn loss_and_gradients_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("zaya-grads");
    let (_, params) = model(&dir);
    for frozen in [false, true] {
        let m = program(Some(lora()), frozen);
        let picks = Some("balancing_biases");
        step_matches(&m, frozen, &dir, &params, &batch(&golden), &golden, picks);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// q4 rounds the experts and leaves the router alone, also in a program
/// without LoRA, for the model that samples.
#[test]
fn q4_leaves_the_router_alone() {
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
    assert!(!q4("router_1_w") && !q4("mix_w") && q4("expert_gate_up_w"));
    for p in &program(None, true).graph.params {
        assert_eq!(p.exact, p.name.starts_with("router_"), "{}", p.name);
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
