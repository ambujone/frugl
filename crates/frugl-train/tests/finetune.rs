//! Fine-tuning against Hugging Face transformers and PEFT: the losses and
//! the weights of 300 steps on a small Qwen3, Llama, Qwen2, Gemma 3 and
//! Qwen3 mixture of experts, once with every param training and once with
//! LoRA.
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
use frugl_train::{Batch, COptions, Lora, NewOptions, RunOptions, Trainer, Tune, hf_program};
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

/// These limits for `run` of `model`. Rounding in f32 grows more in two full
/// fine-tunes: AdamW scales up the tiny gradients of the key biases of Qwen2
/// and the loss of Gemma 3 starts at 16. This was checked once by hand, not by
/// a test: with the norms, RoPE and the loss of transformers 5.27.1 patched to
/// f64 too, the f64 runs of both models ended within 5e-9 of it.
fn limits(model: &str, run: &str) -> [f64; 2] {
    match (model, run) {
        ("qwen2", "full") => [LOSS, 1e-4],
        ("gemma3", "full") => [5e-4, 1e-4],
        _ => [LOSS, WEIGHT],
    }
}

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
    // The experts of a mixture stay frozen.
    let layers = match config.contains("num_experts") {
        true => "q,k,v,o",
        false => "all",
    };
    let o = NewOptions {
        batch: 4,
        context: 16,
        file: "finetune.frugl".into(),
        sharded: false,
        lora: lora.then(|| Lora::new(4, Lora::targets(layers).unwrap())),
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
        let [most, far] = limits(model, run);
        assert!(loss < most && weight < far, "{what}: {loss}, {weight}");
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

#[test]
fn qwen2_trains_as_in_transformers() {
    matches("qwen2", "full");
}

#[test]
fn qwen2_lora_trains_as_in_peft() {
    matches("qwen2", "lora");
}

#[test]
fn gemma3_trains_as_in_transformers() {
    matches("gemma3", "full");
}

#[test]
fn gemma3_lora_trains_as_in_peft() {
    matches("gemma3", "lora");
}

#[test]
fn a_mixture_of_experts_trains_as_in_transformers() {
    matches("qwen3_moe", "full");
}

#[test]
fn a_mixture_of_experts_lora_trains_as_in_peft() {
    matches("qwen3_moe", "lora");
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
        ("gemma3", "full", ["WINDOW = 6", "WINDOW = 7"]),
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
        assert!(loss > limits(model, run)[0], "{edit:?}: {loss}");
    }
}

/// The chat program with two batches of 2 rows in each step trains as the
/// Trainer of transformers does with `gradient_accumulation_steps=2`, where
/// 2, 3, 12 and 15 targets count in the rows. One batch of the 4 rows does
/// the same.
#[test]
fn accumulated_chats_train_as_in_transformers() {
    let golden = golden();
    let golden = golden.get("qwen3").unwrap();
    let config = golden.get("config").unwrap().as_str().unwrap();
    let want = golden.get("accumulated").unwrap();
    let dir = data("accumulate");
    let text = text();
    let row = |shift: usize| {
        let at = move |r: usize| (0..16).map(move |i| 40 * r + i + shift);
        (0..4).flat_map(at).map(|i| text[i] as f64).collect()
    };
    let mask = (0..4 * 16).map(|i| f64::from(i % 16 + [2, 3, 12, 15][i / 16] >= 16));
    let batch = Batch {
        idx: row(0),
        tgt: row(1),
        mask: Some(mask.collect()),
        adv: None,
    };
    for (b, accumulate) in [(2, 2), (4, 1)] {
        let o = NewOptions {
            batch: b,
            context: 16,
            file: "chat.frugl".into(),
            sharded: false,
            lora: None,
            tune: Tune::Chat,
        };
        let src = (hf_program(config.as_bytes(), &o).unwrap())
            .replace(".jsonl", ".bin")
            .replace("lr = 1e-5", "lr = 1e-3")
            .replace("  steps ", &format!("  accumulate {accumulate};\n  steps "));
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "chat.frugl", &src)));
        let mut t = Trainer::new(&m, &dir, None).unwrap();
        t.fit(None).unwrap();
        let o = RunOptions {
            from: Some(start(&m)),
            batch: Some(&batch),
            ..RunOptions::new(20, 0)
        };
        let losses = numbers(want.get("losses").unwrap());
        let check = |what: &str, loss: f64, weight: f64| {
            println!(
                "{accumulate} of {b} rows, {what}: loss off by {loss:.1e}, weights by {weight:.1e}"
            );
            assert!(loss < LOSS && weight < WEIGHT, "{what}: {loss}, {weight}");
        };
        let weights = want.get("weights").unwrap();
        let wide = t.run::<f64>(o.clone(), |_| {}).unwrap();
        let weight = weights_off(&m, &wide.env, weights);
        check("f64", worst(&wide.losses, &losses), weight);
        if have_cc() {
            let c = t.build_c(&COptions::default()).unwrap();
            let native = t.run_c(&c, o, |_| {}).unwrap();
            let weight = weights_off(&m, &native.env, weights);
            check("C", worst(&native.losses, &losses), weight);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
