//! The text model of a Muse Glimmer that `frugl new` writes a program for,
//! checked against Hugging Face transformers on a small model: 6 layers
//! with a sliding window of 6 tokens and RoPE and 2 with full attention and
//! none, on rows of 24 tokens.
//!
//! `muse_glimmer_reference.py` writes `muse_glimmer_golden.json` with what
//! transformers computes for the model of `muse_glimmer_config.json`. The
//! weights come from a formula that the script and this test share, so no
//! weights file is kept. The config has the fields of
//! meta-models/Muse-Glimmer-1.5-30B with values that make each of them
//! change the logits.
//!
//! With `FRUGL_MUSE_GLIMMER_OUT=DIR` the test of the files leaves them in
//! DIR for `muse_glimmer_reference.py --load DIR`, which loads them with
//! transformers and PEFT.

use frugl_interp::Env;
use frugl_train::json::Json;
use frugl_train::safetensors::{self, Out, SafeTensors};
use frugl_train::{
    Batch, COptions, Device, Feed, Lora, NewOptions, RunOptions, Saved, SavedData, Trainer, Tune,
    Weights, hf_program,
};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

mod common;
use common::{numbers, tensors, value};

const CONFIG: &str = include_str!("muse_glimmer_config.json");
const GOLDEN: &str = include_str!("muse_glimmer_golden.json");
const ROWS: usize = 2;
const CONTEXT: usize = 24;
const LAYERS: usize = 8;

/// The program of `config`, after `edits`.
fn program(
    config: &str,
    [batch, context]: [usize; 2],
    lora: Option<&str>,
    edits: &[(&str, &str)],
) -> frugl_front::Module {
    let o = NewOptions {
        batch,
        context,
        file: "glimmer.frugl".into(),
        sharded: false,
        lora: lora.map(|t| Lora::new(2, Lora::targets(t).unwrap())),
        tune: Tune::Text,
    };
    let mut src = hf_program(config.as_bytes(), &o).unwrap();
    for (from, to) in edits {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replace(from, to);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "glimmer.frugl", &src)))
}

/// The names of the tensors of `param` of `m` as the script gives them. The
/// LoRA params of the layer `x.weight` are `x.lora_a` and `x.lora_b`.
fn names(m: &frugl_front::Module, param: &str) -> Vec<String> {
    let (base, side) = match param.split_once("_lora_") {
        Some((base, side)) => (format!("{base}_w"), Some(side)),
        None => (param.to_string(), None),
    };
    let p = m.graph.params.iter().find(|p| p.name == base).unwrap();
    let all = &m.train.as_ref().unwrap().tensors;
    let (_, from) = all.iter().find(|(name, _)| *name == base).unwrap();
    let (names, _) = tensors(from, &p.ty.shape);
    match side {
        None => names,
        Some(side) => (names.iter())
            .map(|n| n.replace(".weight", &format!(".lora_{side}")))
            .collect(),
    }
}

/// The params of `m` with the values of the formula, without those of LoRA
/// if not `updates`.
fn params(m: &frugl_front::Module, updates: bool) -> Vec<Saved> {
    let all = m.graph.params.iter();
    let kept = all.filter(|p| updates || !p.name.contains("_lora_"));
    kept.map(|p| {
        let names = names(m, &p.name);
        let n = p.ty.elems() / names.len();
        let data = (names.iter()).flat_map(|name| (0..n).map(move |i| value(name, i)));
        Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: SavedData::F32(data.collect()),
        }
    })
    .collect()
}

fn from(params: Vec<Saved>, steps: u64) -> RunOptions<'static> {
    RunOptions {
        from: Some(params),
        ..RunOptions::new(steps, 3)
    }
}

/// The batch of the script.
fn batch() -> Batch {
    let n = ROWS * CONTEXT;
    Batch {
        idx: (0..n).map(|i| ((i * 7 + 3) % 64) as f64).collect(),
        tgt: (0..n).map(|i| ((i * 5 + 1) % 64) as f64).collect(),
        mask: None,
        adv: None,
    }
}

/// A directory with the data files of the program, which only have to
/// exist: every run trains on [`batch`].
fn data(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-glimmer-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tokens: Vec<u32> = (0..5000).map(|i| i % 64).collect();
    for file in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(file), &tokens, 64).unwrap();
    }
    dir
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

fn golden() -> Json {
    Json::parse(GOLDEN.as_bytes()).unwrap()
}

fn lists(j: &Json, name: &str) -> Vec<Vec<u32>> {
    let Some(Json::Arr(lists)) = j.get(name) else {
        panic!("no {name}")
    };
    let tokens = |j| numbers(j).iter().map(|&x| x as u32).collect();
    lists.iter().map(tokens).collect()
}

fn largest_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b)).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn f64s(v: Vec<f32>) -> Vec<f64> {
    v.into_iter().map(f64::from).collect()
}

/// The index of the largest of `logits`.
fn top(logits: &[f64]) -> u32 {
    (0..logits.len()).fold(0, |a, i| if logits[i] > logits[a] { i } else { a }) as u32
}

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let (golden, batch) = (golden(), batch());
    assert_eq!(numbers(golden.get("idx").unwrap()), batch.idx);
    let want = numbers(golden.get("logits").unwrap());
    let dir = data("logits");
    let m = program(CONFIG, [ROWS, CONTEXT], None, &[]);
    let t = Trainer::for_model(&m, &dir, None).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let check = |how: &str, got: &[f64], want: &[f64], most: f64| {
        let diff = largest_diff(got, want);
        println!("{how}: largest difference of a logit: {diff:.2e}");
        assert!(diff < most, "{how}: {diff:e}");
    };
    let exact = t.start_env::<f64>(from(params(&m, false), 0)).unwrap();
    check("f64", &t.forward(&exact, &batch).unwrap().1, &want, 1e-4);
    let env = t.start_env::<f32>(from(params(&m, false), 0)).unwrap();
    check(
        "f32",
        &f64s(t.forward(&env, &batch).unwrap().1),
        &want,
        1e-3,
    );

    if !tools::have_cc() {
        eprintln!("the compiled model is skipped, no `cc` found");
        return;
    }
    let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
    let got = f64s(t.forward_c(&c, &env, &batch).unwrap().1);
    check("compiled", &got, &want, 1e-3);

    // With a KV cache, a token at a time and then the prompt in chunks.
    let sampler = t
        .build_sampler(&portable(), Device::Cpu, Weights::F32, || {})
        .unwrap();
    let row: Vec<u32> = batch.idx[..CONTEXT].iter().map(|&x| x as u32).collect();
    t.with_sampler(&sampler, params(&m, false), 0, |s, cache| {
        assert!(cache);
        let mut got = Vec::new();
        for p in 0..CONTEXT {
            got.extend(s.logits(Feed::Window(&row[..=p], p))?);
        }
        check("a token at a time", &got, &want[..want.len() / 2], 1e-3);
        for (prompt, greedy) in lists(&golden, "prompts")
            .iter()
            .zip(lists(&golden, "greedy"))
        {
            let (mut ids, mut read) = (prompt.clone(), 0);
            for _ in 0..greedy.len() {
                let next = top(&s.logits(Feed::Window(&ids, read))?);
                read = ids.len();
                ids.push(next);
            }
            assert_eq!(ids[prompt.len()..], greedy, "after {prompt:?}");
        }
        Ok(())
    })
    .unwrap();
}

/// Each piece of the model that Llama does not have moves the logits of
/// this small model by much more than the check above allows, so it cannot
/// be wrong there unnoticed.
#[test]
fn every_piece_changes_the_logits() {
    let want = numbers(golden().get("logits").unwrap());
    let dir = data("pieces");
    for (piece, edits) in [
        ("embedding norm", [("unit(m.wte[idx])", "m.wte[idx]")]),
        ("query scale", [("SCALE = 3.87", "SCALE = 3.8")]),
        ("gate", [("a * sigmoid(", "a * (1.0 + 0.0 * ")]),
        ("window", [("WINDOW = 6", "WINDOW = 7")]),
        (
            "no RoPE in full layers",
            [("full_layer(m, x, l);", "sliding_layer(m, x, l, ct, st);")],
        ),
        (
            "last norm",
            [("unit(x) * m.norm_w", "rmsnorm(x, m.norm_w)")],
        ),
        ("rms_norm_eps", [("+ 5e-2)", "+ 4e-2)")]),
        ("post_norm_eps", [("+ 2e-2)", "+ 5e-2)")]),
        ("multiplier", [("MULTIPLIER = 0.6", "MULTIPLIER = 0.59")]),
        ("cap", [("CAP = 2.5", "CAP = 2.6")]),
    ] {
        let m = program(CONFIG, [ROWS, CONTEXT], None, &edits);
        let t = Trainer::for_model(&m, &dir, None).unwrap();
        let env = t.start_env::<f64>(from(params(&m, false), 0)).unwrap();
        let diff = largest_diff(&t.forward(&env, &batch()).unwrap().1, &want);
        println!("{piece}: moves a logit by up to {diff:.1e}");
        assert!(diff > 1e-3, "{piece}: {diff:e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The longest context that `frugl new` takes, with the window of the real
/// model.
#[test]
fn a_context_longer_than_the_real_window_matches_transformers() {
    if !tools::have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let golden = golden();
    let long = golden.get("long").unwrap();
    let want = numbers(long.get("logits").unwrap());
    let config = CONFIG.replace("\"sliding_window\": 6", "\"sliding_window\": 2048");
    assert_ne!(config, CONFIG);
    let dir = data("long");
    let m = program(&config, [1, 4096], None, &[]);
    let t = Trainer::for_model(&m, &dir, None).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let idx: Vec<u32> = (0..4096u32).map(|i| (i * i + 3 * i) % 61).collect();
    let sampler = t
        .build_sampler(&COptions::default(), Device::Cpu, Weights::F32, || {})
        .unwrap();
    let mut got = Vec::new();
    t.with_sampler(&sampler, params(&m, false), 0, |s, _| {
        let mut read = 0;
        for at in numbers(long.get("at").unwrap()) {
            let n = at as usize + 1;
            got.extend(s.logits(Feed::Window(&idx[..n], read))?);
            read = n;
        }
        Ok(())
    })
    .unwrap();
    let diff = largest_diff(&got, &want);
    println!("4096 tokens: largest difference of a logit: {diff:.2e}");
    assert!(diff < 1e-3, "{diff:e}");
}

/// With b1 = 0, AdamW's first moment after one step is the gradient.
const B1: (&str, &str) = ("AdamW(lr = 1e-3)", "AdamW(lr = 1e-3, b1 = 0.0)");

#[test]
fn loss_and_gradients_match_transformers() {
    let golden = golden();
    let lora = golden.get("lora").unwrap();
    let loss = lora.get("loss").unwrap().as_f64().unwrap();
    let Some(Json::Obj(want)) = lora.get("grads") else {
        panic!("no grads")
    };
    let batch = batch();
    let dir = data("grads");
    let m = program(CONFIG, [ROWS, CONTEXT], Some("all"), &[B1]);
    let mut t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
    t.fit(None).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let start = RunOptions {
        batch: Some(&batch),
        ..from(params(&m, true), 1)
    };
    let run = t.run::<f64>(start, |_| {}).unwrap();
    let mut got: HashMap<String, &[f64]> = HashMap::new();
    for (s, grad) in t.step.states.iter().zip(&run.env.states) {
        if let Some(name) = s.name.strip_prefix("m.") {
            let (param, l) = name.split_once('.').unwrap();
            let tensor = names(&m, param).swap_remove(l.parse().unwrap());
            got.insert(tensor, &grad.data);
        }
    }
    // Two factors for each of 8 matrices of a layer.
    assert_eq!((got.len(), want.len()), (16 * LAYERS, 16 * LAYERS));
    let mut worst = 0.0f64;
    for (name, g) in want {
        let (g, x) = (numbers(g), got[name.as_str()]);
        let norm = x.iter().map(|x| x * x).sum::<f64>().sqrt();
        let some = (0..8).map(|i| x[i * x.len() / 8]);
        let some: Vec<f64> = std::iter::once(norm).chain(some).collect();
        worst = worst.max(largest_diff(&some, &g) / g[0]);
    }
    let off = (run.losses[0] - loss).abs();
    println!("loss off by {off:.1e}, gradients by up to {worst:.1e} of the norm");
    assert!(off < 1e-6 && worst < 1e-4);
}

/// Each gradient against central differences of the forward loss in f64,
/// up to 24 entries of each tensor, with the model's own params frozen and
/// with all of them trained. The queries are normalized and scaled, so the
/// loss curves more than that of a Llama and the step is smaller: the error
/// of the differences falls with its square.
///
/// Every entry takes two forward passes, so the model has only two layers of
/// each kind and the rows are short, though longer than the window.
#[test]
fn gradients_match_central_differences() {
    const LAYERS: usize = 4;
    const CONTEXT: usize = 10;
    let sliding = "\"sliding_attention\"";
    let mut config = CONFIG.to_string();
    for (from, to) in [
        ("500.0, 500.0, 500.0, 0", "500.0, 0"),
        (&[sliding; 3].join(", "), sliding),
        ("\"num_hidden_layers\": 8", "\"num_hidden_layers\": 4"),
    ] {
        assert!(config.contains(from), "{from}");
        config = config.replace(from, to);
    }
    let mut batch = batch();
    batch.idx.truncate(ROWS * CONTEXT);
    batch.tgt.truncate(ROWS * CONTEXT);
    let dir = data("differences");
    for frozen in [true, false] {
        let edits = match frozen {
            true => vec![B1],
            false => vec![B1, ("  freeze    ", "  // not frozen: ")],
        };
        let m = program(&config, [ROWS, CONTEXT], Some("all"), &edits);
        let mut t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
        t.fit(None).unwrap();
        let start = || RunOptions {
            batch: Some(&batch),
            ..from(params(&m, true), 1)
        };
        let run = t.run::<f64>(start(), |_| {}).unwrap();
        let env: Env<f64> = t.start_env(start()).unwrap();
        let g = &t.step;
        let (mut checked, mut worst) = (0, 0.0f64);
        for (s, grad) in g.states.iter().zip(&run.env.states) {
            let Some(name) = s.name.strip_prefix("m.") else {
                continue;
            };
            let base = env.get(g, g.lookup(name).unwrap()).unwrap();
            let n = base.data.len();
            let eps = 3e-6;
            let mut probe = env.clone();
            let mut loss = |c: usize, delta: f64| {
                let mut x = base.clone();
                x.data[c] += delta;
                probe.set(g, name, x).unwrap();
                t.forward(&probe, &batch).unwrap().0
            };
            for c in (0..n.min(24)).map(|k| k * n / n.min(24)) {
                let numeric = (loss(c, eps) - loss(c, -eps)) / (2.0 * eps);
                let err = (grad.data[c] - numeric).abs();
                let most = 1e-6 * grad.data[c].abs().max(numeric.abs()) + 1e-8;
                assert!(
                    err <= most,
                    "{name}[{c}]: {} against {numeric}",
                    grad.data[c]
                );
                worst = worst.max(err);
            }
            assert!(grad.data.iter().any(|&x| x.abs() > 1e-7), "{name}");
            checked += 1;
        }
        println!("frozen {frozen}: {checked} tensors, largest difference {worst:.1e}");
        // Without `freeze` the 12 tensors of a layer, the embedding, the
        // last norm and the LM head train too.
        let own = if frozen { 0 } else { 12 * LAYERS + 3 };
        assert_eq!(checked, 16 * LAYERS + own);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Training moves only the LoRA params and learns the batch, the same in
/// the interpreter and in C, with the frozen params in bf16 and in q4. The
/// arena of the compiled step is the plan, and with q4 also in a budget that
/// needs recomputation.
#[test]
fn lora_trains_as_planned() {
    let batch = batch();
    let dir = data("train");
    let m = program(CONFIG, [ROWS, CONTEXT], Some("all"), &[]);
    for weights in [Weights::Bf16, Weights::Q4] {
        let fitted = |budget: Option<u64>| {
            let mut t = Trainer::with_weights(&m, &dir, None, weights).unwrap();
            let fit = t.fit(budget).unwrap();
            (t, fit)
        };
        let (t, plan) = fitted(None);
        let d = weights.dtype();
        let start = || RunOptions {
            batch: Some(&batch),
            ..from(params(&m, false), 40)
        };
        let before = (t.checkpoint(t.start_env::<f32>(start()).unwrap(), 0)).unwrap();
        let run = t.run::<f32>(start(), |_| {}).unwrap();
        let (first, last) = (run.losses[0], run.losses[39]);
        println!("{d}: loss {first:.4} to {last:.4} in 40 steps");
        assert!(last < first - 0.1, "{d}: {:?}", run.losses);
        let after = t.checkpoint(run.env.clone(), 40).unwrap();
        for (a, b) in before.params.iter().zip(&after.params) {
            assert_eq!(a.name, b.name);
            let same = (a.data.to_f32().iter())
                .zip(b.data.to_f32().iter())
                .all(|(x, y)| x.to_bits() == y.to_bits());
            assert_eq!(same, !a.name.contains("_lora_"), "{d}: {}", a.name);
        }

        if !tools::have_cc() {
            eprintln!("C part skipped, no `cc` found");
            continue;
        }
        let c = t.build_c(&portable()).unwrap();
        // The arena holds a 64-byte header before the planned memory.
        assert_eq!(c.step_arena_bytes as u64, plan.total_bytes() + 64);
        let native = t.run_c(&c, start(), |_| {}).unwrap();
        assert_eq!(native.losses, run.losses, "{d}");
        assert_eq!(native.env.params, run.env.params, "{d}");
        if weights != Weights::Q4 {
            continue;
        }

        let budget = plan.total_bytes() - plan.plan.layout.transient_bytes / 4;
        let (small, less) = fitted(Some(budget));
        assert!(less.recomputed > 0 && less.total_bytes() <= budget, "{d}");
        let c = small.build_c(&portable()).unwrap();
        assert_eq!(c.step_arena_bytes as u64, less.total_bytes() + 64);
        let recomputed = small.run_c(&c, start(), |_| {}).unwrap();
        assert_eq!(recomputed.losses, run.losses, "{d}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The CUDA step and the Metal step train the model as the interpreter
/// does, in an arena of the planned size. Without a GPU the CUDA step is
/// compiled as C. With `FRUGL_CUDA_NVCC=1` it is built with `nvcc` and runs
/// on the GPU.
#[test]
fn gpu_steps_train_as_the_interpreter() {
    if !tools::have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let cuda = match std::env::var_os("FRUGL_CUDA_NVCC") {
        Some(v) if v == "1" => Device::Cuda,
        _ => Device::CudaEmulated,
    };
    let metal = tools::have_metal().then_some(Device::Metal);
    let batch = batch();
    let dir = data("gpu");
    let m = program(CONFIG, [ROWS, CONTEXT], Some("all"), &[]);
    for weights in [Weights::Bf16, Weights::Q8, Weights::Q4] {
        let start = || RunOptions {
            batch: Some(&batch),
            ..from(params(&m, false), 10)
        };
        let mut t = Trainer::with_weights(&m, &dir, None, weights).unwrap();
        let want = t.run::<f32>(start(), |_| {}).unwrap().losses;
        for device in [Some(cuda), metal].into_iter().flatten() {
            let plan = t.fit_for(None, device.target()).unwrap();
            let c = t.build_native(&portable(), device, || {}).unwrap();
            assert_eq!(c.step_arena_bytes as u64, plan.total_bytes() + 64);
            let run = t.run_c(&c, start(), |_| {}).unwrap();
            let apart = (run.losses.iter().zip(&want)).map(|(a, b)| (a - b).abs() / b.abs());
            let apart: Vec<f64> = apart.collect();
            let worst = apart.iter().copied().fold(0.0, f64::max);
            println!(
                "{weights:?} on {device:?}: losses within {worst:.1e}, the first {:.1e}",
                apart[0]
            );
            // CUDA rounds what bf16 and q4 weights multiply to f16, by up to
            // 2^-11, and later steps start from slightly other params. With
            // q8 the weights whose rows are not whole blocks are bf16.
            let (first, all) = match device {
                Device::Metal => (1e-4, 1e-4),
                _ => (5e-4, 5e-3),
            };
            assert!(apart[0] < first, "{weights:?} on {device:?}: {apart:?}");
            assert!(worst < all, "{weights:?} on {device:?}: {apart:?}");
            assert!(run.losses[9] < run.losses[0], "{:?}", run.losses);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Writes `tensors` to the file `path`.
fn write(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let outs: Vec<Out> = (tensors.iter())
        .map(|(name, shape, data)| Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(|| Cow::Borrowed(data)),
        })
        .collect();
    let mut f = std::fs::File::create(path).unwrap();
    safetensors::write(&mut f, &[("format", "pt")], &outs).unwrap();
}

/// A run starts from the file of the whole model and skips its vision
/// part. The adapter that it saves has PEFT's names for the modules of the
/// whole model and the merged file has the names of the whole model. Both
/// give the logits of the trained model.
#[test]
fn files_have_the_names_of_the_whole_model() {
    if !tools::have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let batch = batch();
    let dir = data("files");
    let out = std::env::var_os("FRUGL_MUSE_GLIMMER_OUT").map_or(dir.clone(), PathBuf::from);
    let m = program(CONFIG, [ROWS, CONTEXT], Some("all"), &[]);
    let mut own: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (param, from) in &m.train.as_ref().unwrap().tensors {
        let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
        let (names, shape) = tensors(from, &p.ty.shape);
        let n: usize = shape.iter().product();
        for name in names {
            let data = (0..n).map(|i| value(&name, i)).collect();
            own.push((name, shape.clone(), data));
        }
    }
    write(&out.join("base/model.safetensors"), &own);
    let mut whole = own.clone();
    for other in [
        "vision_tower.ln_pre",
        "vision_adapter.fc1",
        "vision_projection",
    ] {
        whole.push((format!("model.{other}.weight"), vec![2], vec![1.0; 2]));
    }
    let model = dir.join("model.safetensors");
    write(&model, &whole);

    let t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
    let mut start = t.open_from(&model).unwrap();
    let adapter = out.join("adapter/adapter_model.safetensors");
    std::fs::create_dir_all(adapter.parent().unwrap()).unwrap();
    let what = t.learned(&adapter, Some(&mut start)).unwrap();
    let c = t.build_c(&portable()).unwrap();
    let ten = RunOptions {
        batch: Some(&batch),
        ..RunOptions::new(10, 3)
    };
    let mut run = t.train_from(&c, start, ten, |_| {}).unwrap();
    run.save_learned(&what, &adapter).unwrap();

    let st = SafeTensors::open(&adapter).unwrap();
    let mut got: Vec<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();
    let mut want = Vec::new();
    for l in 0..LAYERS {
        for module in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.gate_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ] {
            let at = format!("base_model.model.model.language_model.layers.{l}.{module}");
            want.extend(["A", "B"].map(|side| format!("{at}.lora_{side}.weight")));
        }
    }
    got.sort();
    want.sort();
    assert_eq!(got, want);
    let config = std::fs::read(adapter.with_file_name("adapter_config.json")).unwrap();
    let config = Json::parse(&config).unwrap();
    // Not a list of names, which PEFT would also find in the vision part.
    let targets = config.get("target_modules").unwrap().as_str().unwrap();
    let names = (targets.strip_prefix(r"(.*\.language_model\..*\.)?("))
        .and_then(|t| t.strip_suffix(')'))
        .unwrap();
    let mut names: Vec<&str> = names.split('|').collect();
    names.sort();
    assert_eq!(
        names.join(" "),
        "down_proj gate_proj k_proj o_proj q_proj up_proj v_proj"
    );

    let tuned = t.load_from(&adapter).unwrap();
    let merged = out.join("merged/model.safetensors");
    std::fs::create_dir_all(merged.parent().unwrap()).unwrap();
    assert_eq!(t.write_merged(&tuned, &merged, false).unwrap().len(), 8);
    let st = SafeTensors::open(&merged).unwrap();
    let mut got: Vec<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();
    let mut want: Vec<&str> = own.iter().map(|t| t.0.as_str()).collect();
    got.sort();
    want.sort();
    assert_eq!(got, want);

    let base = program(CONFIG, [ROWS, CONTEXT], None, &[]);
    let base = Trainer::with_weights(&base, &dir, None, Weights::F32).unwrap();
    let logits = |t: &Trainer, p: Vec<Saved>| {
        let env = t.start_env::<f64>(from(p, 0)).unwrap();
        t.forward(&env, &batch).unwrap().1
    };
    let want = logits(&t, tuned);
    let got = logits(&base, base.load_from(&merged).unwrap());
    assert!(largest_diff(&want, &got) < 1e-5);
    let before = logits(&base, base.load_from(&model).unwrap());
    assert!(largest_diff(&want, &before) > 1e-2);

    if out != dir {
        for to in ["base", "merged"] {
            std::fs::write(out.join(to).join("config.json"), CONFIG).unwrap();
        }
        let bytes = want.iter().flat_map(|&x| (x as f32).to_le_bytes());
        std::fs::write(out.join("logits.bin"), bytes.collect::<Vec<u8>>()).unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
