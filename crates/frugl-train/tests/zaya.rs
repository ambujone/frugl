//! A ZAYA that `frugl new` writes a program for, checked against Hugging Face
//! transformers on a small `ZayaForCausalLM`: 3 layers with 4 experts, of
//! which some tokens take none.
//!
//! `zaya_reference.py` writes `zaya_golden.json` with what transformers
//! computes for the model of `zaya_config.json`. The weights come from a
//! formula that the script and this test share. Both write them under the
//! names of the published files.
//!
//! `zaya_draft_reference.py` writes `zaya_draft_golden.json` with the draft
//! heads of ZAYA1.5-8B-Diffusion, run as vLLM runs them.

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

const CONFIG: &str = include_str!("zaya_config.json");
const GOLDEN: &str = include_str!("zaya_golden.json");
const DRAFT: &str = include_str!("zaya_draft_golden.json");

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

/// Writes the file of the model of `m` to `dir` and reads its params from
/// there.
fn model(dir: &Path) -> (Trainer, Vec<Saved>) {
    load(&program(None, true), dir)
}

fn load(m: &frugl_front::Module, dir: &Path) -> (Trainer, Vec<Saved>) {
    let draft = m.train.as_ref().unwrap().draft.is_some();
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
    // A program without them leaves out the draft heads of ZAYA1.5.
    if !draft {
        for other in ["diffusion_markov_head.w1", "diffusion_output_layer.weight"] {
            file.push(f32s(other, &[2], [0.0; 2]));
        }
    }
    let path = dir.join("model.safetensors");
    table::write(&path, &file);
    let mut t = Trainer::for_model(m, dir, None).unwrap();
    if !draft {
        // Chunks that a prompt does not fill.
        t.set_kv(m, 4, DType::F32).unwrap();
    }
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

fn from(params: &[Saved]) -> RunOptions<'static> {
    RunOptions {
        from: Some(params.to_vec()),
        ..RunOptions::new(0, 0)
    }
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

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

/// The logits of `t` with `params` on `batch` are those of `golden` in f64
/// and f32, its greedy tokens too, and C gives the bits of the interpreter.
fn logits_match(t: &Trainer, params: Vec<Saved>, batch: &Batch, golden: &Json) {
    let want = numbers(golden.get("logits").unwrap());
    let check = |how: &str, got: Vec<f64>, most: f64| {
        let diff = largest_diff(got, &want);
        println!("{how}: largest difference of a logit: {diff:.2e}");
        assert!(diff < most, "{how}: {diff:e}");
    };
    let exact = t.start_env::<f64>(from(&params)).unwrap();
    check("f64", t.forward(&exact, batch).unwrap().1, 1e-5);
    let env = t.start_env::<f32>(from(&params)).unwrap();
    let (loss, got) = t.forward(&env, batch).unwrap();
    check("f32", f64s(&got), 3e-5);
    t.with_env(&env, |m, _| greedy(m, golden)).unwrap();
    if tools::have_cc() {
        let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
        let (c_loss, c_got) = t.forward_c(&c, &env, batch).unwrap();
        assert_eq!((c_loss as f32, c_got), (loss as f32, got), "compiled");
    }
}

/// One step of `m` from `params` on `batch` gives the loss and the
/// gradients of `golden`'s `lora`, of the LoRA params alone if `frozen`.
/// The params whose names contain `picks` only pick and get no gradient.
fn step_matches(
    m: &frugl_front::Module,
    frozen: bool,
    dir: &Path,
    params: &[Saved],
    batch: &Batch,
    golden: &Json,
    picks: Option<&str>,
) {
    let tokens: Vec<u32> = batch.idx.iter().map(|&k| k as u32).collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &tokens, 64).unwrap();
    }
    let want = golden.get("lora").unwrap();
    let loss = want.get("loss").unwrap().as_f64().unwrap();
    let Some(Json::Obj(want)) = want.get("grads") else {
        panic!("no grads")
    };
    let mut t = Trainer::with_weights(m, dir, None, Weights::F32).unwrap();
    t.fit(None).unwrap();
    let start = RunOptions {
        batch: Some(batch),
        steps: 1,
        ..from(&with_lora(m, params.to_vec()))
    };
    let check = |how: &str, got_loss: f64, mut got: HashMap<String, Vec<f64>>, most: f64| {
        got.retain(|name, g| {
            let pick = picks.is_some_and(|p| name.contains(p));
            assert!(!pick || g.iter().all(|&x| x == 0.0), "{name}");
            !pick
        });
        let mut worst = (0.0, "");
        let of_kind = want
            .iter()
            .filter(|(name, _)| !frozen || name.contains(".lora_"));
        assert_eq!(got.len(), of_kind.clone().count());
        for (name, g) in of_kind {
            let (g, x) = (numbers(g), &got[name.as_str()]);
            let some = (0..8).map(|i| x[i * x.len() / 8]);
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
    check("f64", run.losses[0], grads(m, &t, &run.env.states), 1e-4);
    if frozen && tools::have_cc() {
        let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
        let run = t.run_c(&c, start.clone(), |_| {}).unwrap();
        let same = t.run::<f32>(start, |_| {}).unwrap();
        assert_eq!(run.losses[0] as f32, same.losses[0] as f32);
        for (c, i) in run.env.states.iter().zip(&same.env.states) {
            assert_eq!(c.data, i.data);
        }
        check(
            "compiled",
            run.losses[0],
            grads(m, &t, &run.env.states),
            1e-2,
        );
    }
}

/// Runs `work` on a stack as large as the one of `frugl`: the cache of a
/// model that samples is built by a deep recursion.
fn on_a_big_stack(work: impl FnOnce() + Send) {
    let thread = std::thread::Builder::new().stack_size(frugl_front::STACK);
    std::thread::scope(|s| thread.spawn_scoped(s, work).unwrap().join().unwrap());
}

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    on_a_big_stack(|| {
        let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
        let dir = dir("zaya");
        let (t, params) = model(&dir);
        logits_match(&t, params, &batch(&golden), &golden);
        std::fs::remove_dir_all(&dir).unwrap();
    });
}

#[test]
fn loss_and_gradients_match_transformers() {
    on_a_big_stack(|| {
        let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
        let dir = dir("zaya-grads");
        let (_, params) = model(&dir);
        for frozen in [false, true] {
            let m = program(Some(lora()), frozen);
            let picks = Some("balancing_biases");
            step_matches(&m, frozen, &dir, &params, &batch(&golden), &golden, picks);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    });
}

/// The next token and the guesses of each block of the program of
/// ZAYA1.5-8B-Diffusion are those of transformers within 1e-4, and C gives
/// the bits of the interpreter.
#[test]
fn guesses_match_the_draft_heads() {
    on_a_big_stack(|| {
        let golden = Json::parse(DRAFT.as_bytes()).unwrap();
        let draft = golden.get("draft").unwrap().tojson();
        let config = CONFIG.replacen('{', &format!("{{\"single_forward\": {draft},"), 1);
        let o = NewOptions {
            context: 12,
            ..options(None)
        };
        let src = hf_program(config.as_bytes(), &o).unwrap();
        assert!(src.contains("  draft     K;"), "{src}");
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "zaya.frugl", &src)));
        let dir = dir("zaya-draft");
        let (t, params) = load(&m, &dir);
        let idx: Vec<f64> = numbers(golden.get("idx").unwrap());
        let (next, guesses) = (
            numbers(golden.get("logits").unwrap()),
            numbers(golden.get("guesses").unwrap()),
        );
        let env = t.start_env::<f64>(from(&params)).unwrap();
        let mut worst = [0.0f64; 2];
        for (b, row) in idx.chunks(12).enumerate() {
            let tokens: Vec<u32> = row.iter().map(|&k| k as u32).collect();
            let rows = t.with_env(&env, |m, _| m.window(&tokens)).unwrap();
            let n = rows.next.len();
            worst[0] = worst[0].max(largest_diff(rows.next, &next[b * n..][..n]));
            worst[1] = worst[1].max(largest_diff(rows.guesses, &guesses[b * n..][..n]));
        }
        println!(
            "largest difference of a logit: {:.2e}, of a guess: {:.2e}",
            worst[0], worst[1]
        );
        assert!(worst[0] < 1e-4 && worst[1] < 1e-4, "{worst:?}");
        if tools::have_cc() {
            let batch = Batch {
                idx: idx.clone(),
                tgt: (0..idx.len()).map(|i| ((i * 5 + 1) % 64) as f64).collect(),
                mask: None,
                adv: None,
            };
            let env = t.start_env::<f32>(from(&params)).unwrap();
            let (loss, got) = t.forward(&env, &batch).unwrap();
            let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
            let (c_loss, c_got) = t.forward_c(&c, &env, &batch).unwrap();
            assert_eq!((c_loss as f32, c_got), (loss as f32, got), "compiled");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    });
}

/// q4 rounds the experts and leaves the router alone, also in a program
/// without LoRA, for the model that samples.
#[test]
fn q4_leaves_the_router_alone() {
    on_a_big_stack(|| {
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
    });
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
