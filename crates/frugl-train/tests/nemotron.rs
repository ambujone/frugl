//! The programs of examples/nemotron and those that `frugl new` writes for a
//! `NemotronHForCausalLM` against Hugging Face transformers, with small sizes.
//!
//! `nemotron_reference.py` writes the golden files with what transformers
//! computes for the configs of `nemotron_configs.json`: those of
//! the two examples with all of their layers and one with every kind of layer
//! and sizes that all differ. The weights come from a
//! formula that the script and this test share, so no weights file is kept.

use crate::common::{numbers, tensors, value};
use crate::small::{PORTABLE, by_token};
use crate::tools;
use crate::tools::largest;
use crate::two;
use frugl_ir::DType;
use frugl_plan::FitError;
use frugl_sched::Target;
use frugl_train::json::Json;
use frugl_train::{
    Batch, COptions, Device, Feed, Lora, NewOptions, RunOptions, Saved, SavedData, Trainer, Tune,
    Weights, hf_program, plan_sampling_by, write_tokens,
};
use std::path::PathBuf;

const CONFIGS: &str = include_str!("nemotron_configs.json");
const GOLDEN: [&str; 2] = [
    include_str!("nemotron_golden.json"),
    include_str!("nemotron_kinds_golden.json"),
];
const PROGRAMS: [(&str, &str); 2] = [
    (
        "cascade-3",
        include_str!("../../../examples/nemotron/cascade-3.frugl"),
    ),
    (
        "nano-4b",
        include_str!("../../../examples/nemotron/nano-4b.frugl"),
    ),
];
const ROWS: usize = 2;
const CONTEXT: usize = 20;

/// The sizes of the script. A program has those of its model.
const SIZES: [(&str, usize); 16] = [
    ("V", 32),
    ("C", 16),
    ("B", ROWS),
    ("T", CONTEXT),
    ("NM", 4),
    ("P", 4),
    ("G", 2),
    ("N", 4),
    ("NH", 4),
    ("NKV", 2),
    ("HD", 8),
    ("E", 8),
    ("TOPK", 3),
    ("H", 0),
    ("HS", 20),
    ("RANK", 16),
];

/// The program `name` with small sizes, with one LoRA step of AdamW whose
/// first moment is the gradient.
fn program(name: &str, src: &str) -> frugl_front::Module {
    let mut small = String::new();
    for line in src.lines() {
        let consts = line.strip_prefix("const ").map(|_| line.split("const "));
        match consts {
            None => small += line,
            Some(parts) => {
                for part in parts.filter(|p| !p.is_empty()) {
                    let (id, rest) = part.split_once(" = ").unwrap();
                    let (value, rest) = rest.split_once(';').unwrap();
                    let size = SIZES.iter().find(|s| s.0 == id).map(|s| match s {
                        ("H", _) if name == "cascade-3" => 12,
                        ("H", _) => 24,
                        s => s.1,
                    });
                    let value = size.map_or(value.to_string(), |n| n.to_string());
                    small += &format!("const {id} = {value};{rest}");
                }
            }
        }
        small.push('\n');
    }
    let small = small
        .replace("train.jsonl", "train.bin")
        .replace(" * batch.mask) / sum(batch.mask)", ") / (B * T)")
        .replace("AdamW(lr = 1e-3)", "AdamW(lr = 1e-3, b1 = 0.0)");
    frugl_front::compile(&small)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, name, &small)))
}

/// As [`program`], written by `frugl new` for the config `name` with LoRA on
/// every layer that it adapts.
fn generated(name: &str) -> frugl_front::Module {
    let configs = Json::parse(CONFIGS.as_bytes()).unwrap();
    let o = NewOptions {
        batch: ROWS,
        context: CONTEXT,
        file: "new.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(16, Lora::targets("all").unwrap())),
        tune: Tune::Text,
    };
    let src = hf_program(configs.get(name).unwrap().tojson().as_bytes(), &o).unwrap();
    let src = src.replace("AdamW(lr = 1e-3)", "AdamW(lr = 1e-3, b1 = 0.0)");
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, name, &src)))
}

/// What the script wrote as `name`.
fn golden(name: &str) -> Json {
    let all = GOLDEN.map(|g| Json::parse(g.as_bytes()).unwrap());
    all.iter().find_map(|g| g.get(name)).unwrap().clone()
}

/// The names of the tensors of `param` as the script gives them. The LoRA
/// params of the layer `x.weight` are `x.lora_a` and `x.lora_b`.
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

/// The params of `m` with the values of the formula. `zero` leaves the
/// LoRA updates at 0, as a program starts.
fn params(m: &frugl_front::Module, zero: bool) -> Vec<Saved> {
    let all = m.graph.params.iter();
    all.map(|p| {
        let names = names(m, &p.name);
        let n = p.ty.elems() / names.len();
        let off = zero && p.name.contains("_lora_b");
        let data = (names.iter()).flat_map(|name| (0..n).map(move |i| value(name, i)));
        Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: SavedData::F32(data.map(|x| if off { 0.0 } else { x }).collect()),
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

fn batch() -> Batch {
    let n = ROWS * CONTEXT;
    Batch {
        idx: (0..n).map(|i| ((i * 7 + 3) % 32) as f64).collect(),
        tgt: (0..n).map(|i| ((i * 5 + 1) % 32) as f64).collect(),
        mask: None,
        adv: None,
    }
}

/// A directory with a data file, which only has to exist.
fn data(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-nemotron-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tokens: Vec<u32> = (0..2000).map(|i| i % 32).collect();
    for file in ["train.bin", "val.bin"] {
        write_tokens(&dir.join(file), &tokens, 32).unwrap();
    }
    dir
}

fn diff(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    largest(got.iter().zip(want).map(|(x, y)| (x - y).abs()))
}

fn f64s(v: Vec<f32>) -> Vec<f64> {
    v.into_iter().map(f64::from).collect()
}

fn top(logits: &[f64]) -> u32 {
    (0..logits.len()).fold(0, |a, i| if logits[i] > logits[a] { i } else { a }) as u32
}

fn lists(j: &Json) -> Vec<Vec<u32>> {
    let Json::Arr(lists) = j else {
        panic!("not a list")
    };
    let tokens = |j| numbers(j).iter().map(|&x| x as u32).collect();
    lists.iter().map(tokens).collect()
}

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let examples = PROGRAMS.map(|(name, src)| (name, name.to_string(), program(name, src)));
    let new = ["cascade-3", "nano-4b", "all-kinds"];
    let new = new.map(|name| (name, format!("new {name}"), generated(name)));
    for (config, name, m) in examples.into_iter().chain(new) {
        let want = golden(config);
        let logits = numbers(want.get("logits").unwrap());
        let dir = data(&format!("logits-{}", name.replace(' ', "-")));
        let t = Trainer::for_model(&m, &dir, None).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let env = t.start_env::<f64>(from(params(&m, true), 0)).unwrap();
        let off = diff(&t.forward(&env, &batch()).unwrap().1, &logits);
        println!("{name}, f64: largest difference of a logit: {off:.1e}");
        assert!(off < 1e-4, "{name}: {off:e}");

        if !tools::have_cc() {
            eprintln!("the compiled model is skipped, no `cc` found");
            continue;
        }
        let portable = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let env = t.start_env::<f32>(from(params(&m, true), 0)).unwrap();
        let whole = f64s(t.forward(&env, &batch()).unwrap().1);
        let c = t.build_native(&portable, Device::Cpu, || {}).unwrap();
        let compiled = f64s(t.forward_c(&c, &env, &batch()).unwrap().1);
        assert_eq!(compiled, whole, "{name}");
        // The first 8 tokens at once and then a step for each token, which
        // reads only the cache. A step adds what is left of a Mamba-2 state
        // to what its token adds and the whole forward model scans all
        // tokens, so the two round differently.
        let sampler = t
            .build_sampler(&portable, Device::Cpu, Weights::F32, || {})
            .unwrap();
        let row: Vec<u32> = batch().idx[..CONTEXT].iter().map(|&x| x as u32).collect();
        t.with_sampler(&sampler, params(&m, true), 0, |s, cache| {
            assert!(cache);
            let (first, vocab) = (8, whole.len() / ROWS / CONTEXT);
            let rows = (first - 1) * vocab..CONTEXT * vocab;
            let mut got = s.logits(Feed::Window(&row[..first], 0))?;
            assert_eq!(got, whole[rows.start..first * vocab], "{name}");
            for (p, &id) in row.iter().enumerate().skip(first) {
                got.extend(s.logits(Feed::Next(id, p))?);
            }
            let off = diff(&got, &whole[rows.clone()]);
            println!("{name}, steps against the whole forward model: {off:.1e}");
            assert!(off < 1e-5, "{name}: {off:e}");
            let off = diff(&got, &logits[rows]);
            println!("{name}, steps against transformers: {off:.1e}");
            assert!(off < 1e-4, "{name}: {off:e}");
            let prompts = lists(&golden("prompts"));
            let greedy = lists(want.get("greedy").unwrap());
            for (prompt, greedy) in prompts.iter().zip(greedy) {
                let mut ids = prompt.clone();
                ids.push(top(&s.logits(Feed::Window(prompt, 0))?));
                while ids.len() < prompt.len() + greedy.len() {
                    let last = ids.len() - 1;
                    ids.push(top(&s.logits(Feed::Next(ids[last], last))?));
                }
                assert_eq!(ids[prompt.len()..], greedy, "{name} after {prompt:?}");
            }
            Ok(())
        })
        .unwrap();
    }
}

#[test]
fn loss_and_lora_gradients_match_transformers() {
    let examples = PROGRAMS.map(|(name, src)| (name, program(name, src)));
    let new = [("all-kinds", generated("all-kinds"))];
    for (name, m) in examples.into_iter().chain(new) {
        let want = golden(name);
        let loss = want.get("loss").unwrap().as_f64().unwrap();
        let Some(Json::Obj(grads)) = want.get("grads") else {
            panic!("no grads")
        };
        let dir = data(&format!("grads-{name}"));
        let mut t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
        t.fit(None).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let batch = batch();
        let start = RunOptions {
            batch: Some(&batch),
            ..from(params(&m, false), 1)
        };
        let run = t.run::<f64>(start, |_| {}).unwrap();
        let (mut checked, mut worst) = (0, 0.0f64);
        for (s, grad) in t.step.states.iter().zip(&run.env.states) {
            let Some(param) = s.name.strip_prefix("m.") else {
                continue;
            };
            let (param, l) = param.split_once('.').unwrap();
            let tensor = names(&m, param).swap_remove(l.parse().unwrap());
            let g = numbers(&grads.iter().find(|g| g.0 == tensor).unwrap().1);
            let x = &grad.data;
            let norm = x.iter().map(|x| x * x).sum::<f64>().sqrt();
            let some: Vec<f64> = std::iter::once(norm)
                .chain((0..3).map(|i| x[i * x.len() / 3]))
                .collect();
            worst = worst.max(diff(&some, &g) / g[0]);
            checked += 1;
        }
        let off = (run.losses[0] - loss).abs();
        println!("{name}: loss off by {off:.1e}, {checked} gradients by up to {worst:.1e}");
        assert_eq!(checked, grads.len(), "{name}");
        assert!(off < 1e-6 && worst < 1e-4, "{name}: {off:e}, {worst:e}");
    }
}

/// A copy on each of two devices and the layers split over two train as one
/// device does.
#[test]
fn a_new_program_trains_on_two_devices_as_on_one() {
    if !tools::have_cc() {
        return eprintln!("skipped, no `cc` found");
    }
    let dir = data("two");
    let mut m = generated("all-kinds");
    m.train.as_mut().unwrap().accumulate = 2;
    two::two_devices_train_as_one(
        "all-kinds",
        &|| Trainer::with_weights(&m, &dir, None, Weights::Bf16).unwrap(),
        &|_| params(&m, false).into(),
        None,
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With every kind of layer, a LoRA step whose experts wait in host memory
/// gives the bits of one with all of them on the GPU. So does the model that
/// answers with some of its experts there.
#[test]
fn experts_in_host_memory_change_no_bit() {
    if !tools::have_cc() {
        return eprintln!("skipped, no `cc` found");
    }
    let dir = data("host");
    let m = generated("all-kinds");
    let cuda = Device::CudaEmulated;
    let new = || Trainer::with_weights(&m, &dir, None, Weights::Q4).unwrap();
    let Err(FitError::TooBig { best, .. }) = new().fit_for(Some(1), Target::Cuda) else {
        panic!("a budget of 1 byte fits")
    };
    let (mut waits, mut on_gpu) = (new(), new());
    let f = (waits.fit_for(Some(best.total_bytes()), Target::Cuda)).unwrap();
    let hosted = f.hosted.as_ref().expect("no weights wait");
    assert!(
        hosted.names.iter().any(|n| n.starts_with("expert_")),
        "{hosted}"
    );
    on_gpu.step = f.graph.clone();
    let steps = |t: &Trainer| {
        let c = t.build_native(&PORTABLE(), cuda, || {}).unwrap();
        let mut logs = Vec::new();
        let run = t.run_c(&c, from(params(&m, true), 3), |l| logs.push(l.clone()));
        let env = run.unwrap().env;
        (logs, env.params, env.states)
    };
    let (want, got) = std::thread::scope(|s| {
        let want = s.spawn(|| steps(&on_gpu));
        (steps(&waits), want.join().unwrap())
    });
    assert!(want == got, "{:?} {:?}", want.0, got.0);

    let mut t = Trainer::for_model(&m, &dir, None).unwrap();
    t.set_kv(&m, CONTEXT, DType::F16).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let plan = plan_sampling_by(&m, Target::Cuda, Weights::Q4, CONTEXT, DType::F16).unwrap();
    let few = plan.with_experts(0).unwrap().unwrap().slots();
    let ids = batch().idx;
    let rows: Vec<Vec<u32>> = (ids.chunks(CONTEXT))
        .map(|row| row.iter().map(|&k| k as u32).collect())
        .collect();
    let [all, some] = [0, few].map(|slots| {
        t.experts = slots;
        let sampler = t
            .build_sampler(&PORTABLE(), cuda, Weights::Q4, || {})
            .unwrap();
        t.with_sampler(&sampler, params(&m, false), 0, |m, _| by_token(m, &rows))
            .unwrap()
    });
    assert!(few > 0 && all == some);
}
