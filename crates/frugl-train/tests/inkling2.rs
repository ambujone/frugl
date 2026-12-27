//! The text model of an Inkling-2-Mini that `frugl new` writes a program for,
//! checked against Hugging Face transformers on a small
//! `Inkling2LoopForConditionalGeneration`: 12 layers in blocks of 3, of which
//! layers 3 to 8 run 3 times, and a sliding window of 7 tokens.
//!
//! `inkling2_reference.py` writes `inkling2_golden.json` with what
//! transformers computes for the model of `inkling2_config.json`. The weights
//! come from a formula that the script and this test share. Both write them
//! under the names of the published files.

use frugl_ir::DType;
use frugl_train::json::Json;
use frugl_train::{
    Batch, COptions, Device, Feed, Logits, Lora, NewOptions, RunOptions, Saved, Trainer, Tune,
    Weights, hf_is_mixture, hf_longest, hf_lora_targets, hf_program,
};
use std::collections::HashMap;
use std::path::Path;

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

mod common;
use common::{numbers, tensors, value};

// This test needs only some of what the small models share.
#[allow(dead_code)]
#[path = "common/small.rs"]
mod small;
use small::{dir, grads, largest_diff, lists, norm, top, with_lora};

#[allow(dead_code)]
#[path = "common/table.rs"]
mod table;
use table::{Raw, f32s};

const CONFIG: &str = include_str!("inkling2_config.json");
const GOLDEN: &str = include_str!("inkling2_golden.json");

/// The rows and the tokens of a row of the batch, which is longer than the
/// window, and the tokens that the model tells apart.
const B: usize = 2;
const T: usize = 11;
const U: usize = 60;

fn options(context: usize, lora: Option<Lora>) -> NewOptions {
    NewOptions {
        batch: B,
        context,
        file: "inkling2.frugl".into(),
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
fn program(context: usize, lora: Option<Lora>, frozen: bool) -> frugl_front::Module {
    let mut src = hf_program(CONFIG.as_bytes(), &options(context, lora)).unwrap();
    src = src.replace("AdamW(lr = 1e-3)", "AdamW(lr = 1e-3, b1 = 0.0)");
    if !frozen {
        src = src.replace("  freeze    ", "  // not frozen: ");
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "inkling2.frugl", &src)))
}

/// Writes the model's file to `dir`, with tensors of its other parts, and
/// reads its params from there.
fn model(context: usize, dir: &Path) -> (Trainer, Vec<Saved>) {
    let m = program(context, None, true);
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
    for other in ["model.visual.proj_in.weight", "mtp.norm.weight"] {
        file.push(f32s(other, &[2], [0.0; 2]));
    }
    let path = dir.join("model.safetensors");
    table::write(&path, &file);
    let t = Trainer::for_model(&m, dir, None).unwrap();
    let params = t.load_from(&path).unwrap();
    assert!(t.missing_params(&params.clone().into()).is_empty());
    (t, params)
}

/// The batch whose loss the reference has, cut to rows of `context` tokens.
fn batch(golden: &Json, context: usize) -> Batch {
    let cut = |all: Vec<f64>| -> Vec<f64> {
        let rows = all.chunks(T).flat_map(|row| &row[..context]);
        rows.copied().collect()
    };
    Batch {
        idx: cut(numbers(golden.get("idx").unwrap())),
        tgt: cut((0..B * T).map(|i| ((i * 5 + 1) % U) as f64).collect()),
        mask: None,
        adv: None,
    }
}

fn from(params: &[Saved]) -> RunOptions<'static> {
    RunOptions {
        from: Some(params.to_vec()),
        ..RunOptions::new(0, 0)
    }
}

const PORTABLE: fn() -> COptions = || COptions {
    portable_gemm: true,
    ..COptions::default()
};

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x.into()).collect()
}

fn greedy(m: &mut Logits, golden: &Json) -> Result<(), String> {
    let prompts = lists(golden, "prompts").into_iter();
    for (prompt, want) in prompts.zip(lists(golden, "greedy")) {
        let mut ids = prompt.clone();
        while ids.len() < prompt.len() + want.len() {
            ids.push(top(m.logits(Feed::Window(&ids, 0))?));
        }
        assert_eq!(ids[prompt.len()..], want);
    }
    Ok(())
}

/// Rows of 11 tokens are longer than the window. Those of 6 are shorter, and
/// in those of 4 the global layers do not sharpen their scores yet.
#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("inkling2");
    let all = numbers(golden.get("logits").unwrap());
    for context in [T, 6, 4] {
        let (t, params) = model(context, &dir);
        let batch = batch(&golden, context);
        let rows = all.chunks(T * U).flat_map(|row| &row[..context * U]);
        let want: Vec<f64> = rows.copied().collect();
        let check = |how: &str, got: Vec<f64>, most: f64| {
            let diff = largest_diff(got, &want);
            println!("{context} tokens, {how}: largest difference of a logit: {diff:.2e}");
            assert!(diff < most, "{how}: {diff:e}");
        };
        let exact = t.start_env::<f64>(from(&params)).unwrap();
        check("f64", t.forward(&exact, &batch).unwrap().1, 1e-5);
        let env = t.start_env::<f32>(from(&params)).unwrap();
        let (loss, got) = t.forward(&env, &batch).unwrap();
        check("f32", f64s(&got), 3e-5);
        if context == T {
            t.with_env(&env, |m, _| greedy(m, &golden)).unwrap();
        }
        if tools::have_cc() {
            let c = t.build_native(&PORTABLE(), Device::Cpu, || {}).unwrap();
            let (c_loss, c_got) = t.forward_c(&c, &env, &batch).unwrap();
            assert_eq!((c_loss as f32, c_got), (loss as f32, got), "compiled");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn loss_and_gradients_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("inkling2-grads");
    let (_, params) = model(T, &dir);
    let batch = batch(&golden, T);
    let tokens: Vec<u32> = batch.idx.iter().map(|&k| k as u32).collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &tokens, 64).unwrap();
    }
    let want = golden.get("lora").unwrap();
    let loss = want.get("loss").unwrap().as_f64().unwrap();
    let Some(Json::Obj(want)) = want.get("grads") else {
        panic!("no grads")
    };
    for frozen in [false, true] {
        let m = program(T, Some(lora()), frozen);
        let mut t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
        t.fit(None).unwrap();
        let start = RunOptions {
            batch: Some(&batch),
            steps: 1,
            ..from(&with_lora(&m, params.clone()))
        };
        let check = |how: &str, got_loss: f64, mut got: HashMap<String, Vec<f64>>, most: f64| {
            // The bias of the router picks experts and has no gradient.
            got.retain(|name, g| {
                let bias = name.ends_with("mlp.gate.bias");
                assert!(!bias || g.iter().all(|&x| x == 0.0), "{name}");
                !bias
            });
            let mut worst = (0.0, "");
            let of_kind = want
                .iter()
                .filter(|(name, _)| !frozen || name.contains(".lora_"));
            assert_eq!(got.len(), of_kind.clone().count());
            for (name, g) in of_kind {
                let (g, x) = (numbers(g), &got[name.as_str()]);
                let some = (0..4).map(|i| x[i * x.len() / 4]);
                let some = std::iter::once(norm(x.iter().copied())).chain(some);
                let diff = largest_diff(some, &g) / g[0];
                if diff > worst.0 {
                    worst = (diff, name);
                }
            }
            println!(
                "frozen {frozen}, {how}: loss off by {:.1e}, gradients of {} tensors by up to {:.1e} of the norm, {}",
                (got_loss - loss).abs(),
                got.len(),
                worst.0,
                worst.1
            );
            assert!((got_loss - loss).abs() < most && worst.0 < most);
        };
        let run = t.run::<f64>(start.clone(), |_| {}).unwrap();
        check("f64", run.losses[0], grads(&m, &t, &run.env.states), 1e-4);
        if frozen && tools::have_cc() {
            let c = t.build_native(&PORTABLE(), Device::Cpu, || {}).unwrap();
            let run = t.run_c(&c, start.clone(), |_| {}).unwrap();
            let same = t.run::<f32>(start, |_| {}).unwrap();
            assert_eq!(run.losses[0] as f32, same.losses[0] as f32);
            // The moments and the trained params.
            assert!(!run.env.states.is_empty());
            for (c, i) in run.env.states.iter().zip(&same.env.states) {
                assert_eq!(c.data, i.data);
            }
            let trained = run.env.params.iter().zip(&same.env.params);
            for (c, i) in trained.filter_map(|(c, i)| Some((c.as_ref()?, i.as_ref()?))) {
                assert_eq!(c.data, i.data);
            }
            let got = grads(&m, &t, &run.env.states);
            check("compiled", run.losses[0], got, 1e-2);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// q4 rounds the experts and leaves the gates and queries of the messages
/// and the router in bf16. A program without LoRA marks them too, for the
/// model that samples.
#[test]
fn q4_leaves_the_message_gates_alone() {
    let kept =
        |name: &str| name.starts_with("msg_") || name.ends_with("_ask") || name == "router_w";
    let q4 = Lora {
        weights: Some(Weights::Q4),
        ..lora()
    };
    let m = program(T, Some(q4), true);
    let t = Trainer::for_plan(&m, Weights::of(&m)).unwrap();
    let mut rounded = Vec::new();
    for p in &t.step.params {
        if kept(&p.name) {
            assert_ne!(p.ty.dtype, DType::Q4, "{} {:?}", p.name, p.ty.dtype);
        } else if p.ty.dtype == DType::Q4 {
            rounded.push(p.name.as_str());
        }
    }
    // The first matrix of the experts. The rows of the other are too short here.
    for name in ["core_gate_up_w", "outer_gate_up_w"] {
        assert!(rounded.contains(&name), "{name}: {rounded:?}");
    }
    for p in &program(T, None, true).graph.params {
        assert_eq!(p.exact, kept(&p.name), "{}", p.name);
    }
}

#[test]
fn the_config_gives_the_choices_of_frugl_new() {
    let config = CONFIG.as_bytes();
    assert_eq!(hf_longest(config), Ok(Some(64)));
    assert!(hf_is_mixture(config));
    assert_eq!(hf_lora_targets(config), ["q", "k", "v", "o"]);
    for tune in [Tune::Chat, Tune::Grpo] {
        let o = NewOptions {
            tune,
            ..options(T + 1, Some(lora()))
        };
        frugl_front::compile(&hf_program(config, &o).unwrap()).unwrap();
    }
}
