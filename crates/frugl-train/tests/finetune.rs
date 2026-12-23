//! Fine-tuning against Hugging Face transformers and PEFT: the losses and
//! the weights of 300 steps on a small Qwen3 and a small Llama, once with
//! every param training and once with LoRA.
//!
//! The programs are those of `frugl new`, but for the learning rate of the
//! full fine-tune and the weight decay. `finetune_reference.py` next to this
//! file trains the same models from the same weights on the same batches and
//! writes `finetune_golden.json`. Both sides make the weights and the text
//! from a formula, and the reference draws the windows that frugl draws from
//! a token file.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_interp::{Env, Float};
use frugl_train::json::Json;
use frugl_train::{COptions, Lora, NewOptions, RunOptions, Trainer, Tune, hf_program};
use std::path::PathBuf;
use tools::have_cc;

mod common;
use common::numbers;
#[path = "common/finetuned.rs"]
mod finetuned;
use finetuned::{start, weights_off, worst};

const STEPS: u64 = 300;
const EVERY: usize = 25;

/// How far a loss and a weight may be off. transformers computes the norms,
/// RoPE and the loss in f32, also in a model in f64.
const LOSS: f64 = 1e-5;
const WEIGHT: f64 = 2e-5;

fn golden() -> Json {
    Json::parse(include_bytes!("finetune_golden.json")).unwrap()
}

/// Tokens whose next one often follows from the last two, as `text` of the
/// reference makes them.
fn text() -> Vec<u32> {
    let mut out = vec![1, 2];
    for i in 2..2000u32 {
        let noise = i.wrapping_mul(2654435761) >> 29;
        let noise = if noise < 3 { noise } else { 0 };
        let i = i as usize;
        out.push((out[i - 1] * 5 + out[i - 2] * 3 + noise) % 64);
    }
    out
}

/// The program of `config`, after `edit`.
fn program(config: &str, lora: bool, edit: [&str; 2]) -> frugl_front::Module {
    let o = NewOptions {
        batch: 4,
        context: 16,
        file: "finetune.frugl".into(),
        sharded: false,
        lora: lora.then(|| Lora::new(4, Lora::targets("all").unwrap())),
        tune: Tune::Text,
    };
    let mut src = hf_program(config.as_bytes(), &o).unwrap();
    let lr = if lora { "lr = 1e-3" } else { "lr = 1e-5" };
    for [from, to] in [[lr, "lr = 1e-3, wd = 0.1"], edit] {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "finetune.frugl", &src)))
}

/// The largest differences of the losses and of the trained weights from the
/// reference.
fn errors<F: Float>(
    m: &frugl_front::Module,
    losses: &[f64],
    env: &Env<F>,
    want: &Json,
) -> [f64; 2] {
    let at = (losses.iter().enumerate())
        .filter(|(i, _)| *i == 0 || (i + 1).is_multiple_of(EVERY))
        .map(|(_, &x)| x);
    let loss = worst(
        &at.collect::<Vec<_>>(),
        &numbers(want.get("losses").unwrap()),
    );
    [loss, weights_off(m, env, want.get("weights").unwrap())]
}

/// A directory with the text as tokens.
fn data(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-finetune-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(file), &text(), 64).unwrap();
    }
    dir
}

/// The trainer of `m` on the text.
fn trainer(m: &frugl_front::Module, name: &str) -> Trainer {
    let dir = data(name);
    let mut t = Trainer::new(m, &dir, None).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    t.fit(None).unwrap();
    t
}

fn options(m: &frugl_front::Module) -> RunOptions<'static> {
    RunOptions {
        from: Some(start(m)),
        ..RunOptions::new(STEPS, 0)
    }
}

/// Trains `model` in the interpreter and in C and compares both with `run`
/// of the reference.
fn matches(model: &str, run: &str) {
    let golden = golden();
    let golden = golden.get(model).unwrap();
    let want = golden.get(run).unwrap();
    let config = golden.get("config").unwrap().as_str().unwrap();
    let m = program(config, run == "lora", ["", ""]);
    let t = trainer(&m, &format!("{model}-{run}"));
    let check = |what: &str, [loss, weight]: [f64; 2]| {
        println!("{model} {run}, {what}: loss off by {loss:.1e}, weights by {weight:.1e}");
        assert!(loss < LOSS && weight < WEIGHT, "{what}: {loss}, {weight}");
    };
    let wide = t.run::<f64>(options(&m), |_| {}).unwrap();
    check("f64", errors(&m, &wide.losses, &wide.env, want));
    if have_cc() {
        let c = t.build_c(&COptions::default()).unwrap();
        let native = t.run_c(&c, options(&m), |_| {}).unwrap();
        check("C", errors(&m, &native.losses, &native.env, want));
    }
}

#[test]
fn qwen3_trains_as_in_transformers() {
    matches("qwen3", "full");
}

#[test]
fn qwen3_lora_trains_as_in_peft() {
    matches("qwen3", "lora");
}

#[test]
fn llama_trains_as_in_transformers() {
    matches("llama", "full");
}

#[test]
fn llama_lora_trains_as_in_peft() {
    matches("llama", "lora");
}

/// A program with one thing not as in transformers or PEFT ends elsewhere, so
/// the tests above can fail.
#[test]
fn a_change_shows_in_the_losses() {
    let golden = golden();
    for (k, (model, run, edit)) in [
        ("qwen3", "full", ["+ 1e-6", "+ 1e-5"]),
        ("qwen3", "lora", ["ALPHA = 8.0", "ALPHA = 8.1"]),
        (
            "llama",
            "lora",
            ["* rope_freq();", "* exp(arange(R) * (-log(THETA) / R));"],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let golden = golden.get(model).unwrap();
        let config = golden.get("config").unwrap().as_str().unwrap();
        let m = program(config, run == "lora", edit);
        let t = trainer(&m, &format!("change-{k}"));
        let r = t.run::<f64>(options(&m), |_| {}).unwrap();
        let [loss, weight] = errors(&m, &r.losses, &r.env, golden.get(run).unwrap());
        println!("{model} {run}, {edit:?}: loss off by {loss:.1e}, weights by {weight:.1e}");
        assert!(loss > LOSS, "{edit:?}: {loss}");
    }
}
