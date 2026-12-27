//! The text model of a Qwen 4 that `frugl new` writes a program for, checked
//! against Hugging Face transformers on a small
//! `Qwen4MoeForConditionalGeneration`: 4 layers with 3 streams, 3 of them
//! with a Gated DeltaNet and one with full attention, each with 8 experts and
//! a shared one and n-gram embeddings in the second.
//!
//! `qwen4_moe_reference.py` writes `qwen4_moe_golden.json` with what
//! transformers computes for the model of `qwen4_moe_config.json`. The
//! weights come from a formula that the script and this test share. The test
//! writes them under the names of the files on the Hub, with the table of
//! n-gram embeddings in shards of bf16.

use frugl_ir::DType;
use frugl_sched::Target;
use frugl_train::json::Json;
use frugl_train::{
    Batch, COptions, Device, Feed, Logits, Lora, NewOptions, RunOptions, Saved, Trainer, Tune,
    Weights, hf_longest, hf_program, plan_sampling_by,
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
use small::{dir, grads, largest_diff, lists, norm, prompts_give, top, with_lora};

#[path = "common/table.rs"]
mod table;
use table::{Raw, f32s, i64s};

#[path = "common/two.rs"]
mod two;

const CONFIG: &str = include_str!("qwen4_moe_config.json");
const GOLDEN: &str = include_str!("qwen4_moe_golden.json");

/// The rows and the tokens of a row of the batch.
const B: usize = 2;
const T: usize = 11;

fn options(lora: Option<Lora>) -> NewOptions {
    NewOptions {
        batch: B,
        context: T,
        file: "qwen4.frugl".into(),
        sharded: false,
        lora,
        tune: Tune::Text,
    }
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
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "qwen4.frugl", &src)))
}

/// Writes the model's file to `dir` and reads its params from there. The
/// file also has what frugl skips: tensors of other parts, those that pick
/// tokens for the sparse attention and the table of the draft head.
fn model(golden: &Json, dir: &Path) -> (Trainer, Vec<Saved>) {
    let m = program(None, true);
    let mut file: Vec<Raw> = Vec::new();
    for (param, from) in &m.train.as_ref().unwrap().tensors {
        let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
        let (names, shape) = tensors(from, &p.ty.shape);
        let n: usize = shape.iter().product();
        for name in names {
            let values = (0..n).map(|i| value(&name, i));
            let name = match name.strip_prefix("model.") {
                Some(rest) => format!("model.language_model.{rest}"),
                None => name.clone(),
            };
            file.push(f32s(&name, &shape, values));
        }
    }
    for other in [
        "model.visual.merger.norm.weight",
        "mtp.norm.weight",
        "mtp.layers.0.ple.ple_embedding.layer_multipliers",
        "model.language_model.layers.2.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.2.self_attn.indexer.q_layernorm.weight",
        "model.language_model.layers.2.self_attn.indexer.k_layernorm.weight",
    ] {
        file.push(f32s(other, &[2], [0.0; 2]));
    }
    let at = "model.language_model.layers.1.ple.ple_embedding";
    let ints = |name: &str| -> Vec<i64> {
        let Some(Json::Arr(all)) = golden.get(name) else {
            panic!("no {name}")
        };
        let int = |x: &Json| x.as_str().unwrap().parse().unwrap();
        all.iter().map(int).collect()
    };
    for (last, name) in [
        ("layer_multipliers", "multipliers"),
        ("ngram_heads_vocab_sizes", "sizes"),
        ("ngram_heads_offsets", "offsets"),
    ] {
        file.push(i64s(&format!("{at}.{last}"), &ints(name)));
    }
    let shape = numbers(golden.get("table").unwrap());
    let (rows, dim) = (shape[0] as usize, shape[1] as usize);
    let name = "model.layers.1.ple.ple_embedding.ngram_embedding.weight";
    let shard = rows.div_ceil(12);
    for k in 0..12 {
        let rows = k * shard..rows.min((k + 1) * shard);
        let bytes = (rows.start * dim..rows.end * dim)
            .flat_map(|i| frugl_interp::to_bf16(value(name, i)).to_le_bytes())
            .collect();
        file.push((
            format!("{at}.ngram_embedding.shard_{k}.weight"),
            "BF16",
            vec![rows.len(), dim],
            bytes,
        ));
    }
    let path = dir.join("model.safetensors");
    table::write(&path, &file);
    let mut t = Trainer::for_model(&m, dir, None).unwrap();
    // Chunks that a prompt does not fill.
    t.set_kv(&m, 4, DType::F32).unwrap();
    let params = t.load_from(&path).unwrap();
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

const PORTABLE: fn() -> COptions = || COptions {
    portable_gemm: true,
    ..COptions::default()
};

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x.into()).collect()
}

/// The logits of the batch from a model with a cache: of each token fed
/// alone and of the last one after a prompt read in chunks, whole and after
/// a part of it.
fn by_token(m: &mut Logits, rows: &[Vec<u32>]) -> Result<[Vec<f64>; 2], String> {
    let (mut each, mut last) = (Vec::new(), Vec::new());
    for row in rows {
        each.extend(m.logits(Feed::Window(&row[..1], 0))?);
        for (p, &token) in row.iter().enumerate().skip(1) {
            each.extend(m.logits(Feed::Next(token, p))?);
        }
        last.extend(m.logits(Feed::Window(row, 0))?);
        m.logits(Feed::Window(&row[..6], 0))?;
        last.extend(m.logits(Feed::Window(row, 6))?);
    }
    Ok([each, last])
}

fn greedy(m: &mut Logits, prompt: &[u32], new: usize) -> Result<Vec<u32>, String> {
    let mut ids = prompt.to_vec();
    let mut row = m.logits(Feed::Window(&ids, 0))?;
    while ids.len() < prompt.len() + new {
        ids.push(top(row));
        row = m.logits(Feed::Next(ids[ids.len() - 1], ids.len() - 1))?;
    }
    Ok(ids.split_off(prompt.len()))
}

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("qwen4");
    let (t, params) = model(&golden, &dir);
    let batch = batch(&golden);
    let want = numbers(golden.get("logits").unwrap());
    let rows: Vec<Vec<u32>> = (batch.idx.chunks(T))
        .map(|row| row.iter().map(|&k| k as u32).collect())
        .collect();
    let check = |how: &str, got: &[f64], want: &[f64], most: f64| {
        let diff = largest_diff(got.iter().copied(), want);
        println!("{how}: largest difference of a logit: {diff:.2e}");
        assert!(diff < most, "{how}: {diff:e}");
    };
    // The last logits of each row, twice.
    let ends = |all: &[f64]| -> Vec<f64> {
        let rows = all.chunks(T * 64);
        rows.flat_map(|r| [&r[(T - 1) * 64..]; 2].concat())
            .collect()
    };
    let greedy = |how: &str, m: &mut Logits| -> Result<(), String> {
        let prompts = lists(&golden, "prompts").into_iter();
        for (prompt, want) in prompts.zip(lists(&golden, "greedy")) {
            assert_eq!(self::greedy(m, &prompt, want.len())?, want, "{how}");
        }
        Ok(())
    };

    let exact = t.start_env::<f64>(from(&params)).unwrap();
    check("f64", &t.forward(&exact, &batch).unwrap().1, &want, 1e-5);
    let env = t.start_env::<f32>(from(&params)).unwrap();
    let (loss, all) = t.forward(&env, &batch).unwrap();
    let all = f64s(&all);
    check("f32", &all, &want, 3e-5);
    let steps = t
        .with_env(&env, |m, cache| {
            assert!(cache);
            greedy("interpreter", m)?;
            by_token(m, &rows)
        })
        .unwrap();
    assert_eq!(steps[0], all, "token by token");
    check("in chunks", &steps[1], &ends(&all), 1e-5);

    if tools::have_cc() {
        let c = t.build_native(&PORTABLE(), Device::Cpu, || {}).unwrap();
        let (c_loss, c_all) = t.forward_c(&c, &env, &batch).unwrap();
        assert_eq!(
            (c_loss as f32, f64s(&c_all)),
            (loss as f32, all),
            "compiled"
        );
        let sampler = t
            .build_sampler(&PORTABLE(), Device::Cpu, Weights::F32, || {})
            .unwrap();
        let compiled = t.with_sampler(&sampler, params, 0, |m, _| {
            greedy("compiled", m)?;
            by_token(m, &rows)
        });
        assert_eq!(compiled.unwrap(), steps, "compiled, with a cache");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The n-grams of a prompt are its own, also after another prompt.
#[test]
fn prompts_are_sampled_one_after_another() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("qwen4-prompts");
    let (t, params) = model(&golden, &dir);
    let [prompts, want] = ["prompts", "greedy"].map(|name| lists(&golden, name));
    prompts_give(&t, params, &prompts, &want, Device::Cpu);
    // `frugl new --grpo` writes the program of such a run.
    let grpo = NewOptions {
        tune: Tune::Grpo,
        context: T - 1,
        ..options(None)
    };
    frugl_front::compile(&hf_program(CONFIG.as_bytes(), &grpo).unwrap()).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn loss_and_gradients_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("qwen4-grads");
    let (_, params) = model(&golden, &dir);
    let batch = batch(&golden);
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
        let lora = Lora::new(2, Lora::targets("q,k,v,o").unwrap());
        let m = program(Some(lora), frozen);
        let mut t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
        t.fit(None).unwrap();
        let start = RunOptions {
            batch: Some(&batch),
            steps: 1,
            ..from(&with_lora(&m, params.clone()))
        };
        let check = |how: &str, got_loss: f64, got: HashMap<String, Vec<f64>>, most: f64| {
            let mut worst = (0.0, "");
            let trained = |name: &str| !frozen || name.contains(".lora_");
            let of_kind = want.iter().filter(|(name, _)| trained(name));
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
            check(
                "compiled",
                run.losses[0],
                grads(&m, &t, &run.env.states),
                1e-2,
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Two devices read the rows of the n-gram embeddings that their batches
/// need from the file and train LoRA as one does.
#[test]
fn grams_train_on_two_devices_as_on_one() {
    if !tools::have_cc() {
        return eprintln!("skipped, no `cc` found");
    }
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("qwen4-two");
    let (_, params) = model(&golden, &dir);
    let tokens: Vec<u32> = (0..640).map(|i| i * i % 61).collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &tokens, 64).unwrap();
    }
    let lora = Lora::new(2, Lora::targets("q,k,v,o").unwrap());
    let mut m = program(Some(lora), true);
    m.train.as_mut().unwrap().accumulate = 2;
    let params = with_lora(&m, params);
    for weights in [Weights::Bf16, Weights::Q4] {
        two::two_devices_train_as_one(
            &format!("Qwen 4 in {weights:?}"),
            &|| Trainer::with_weights(&m, &dir, None, weights).unwrap(),
            &|_| params.clone().into(),
            None,
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The FP8 files of Qwen and the NVFP4 files of NVIDIA, whose configs these
/// are in short, give the program of the original model.
#[test]
fn quantized_files_have_the_same_program() {
    let src = hf_program(CONFIG.as_bytes(), &options(None)).unwrap();
    for stored in [
        r#"{"quant_method": "fp8", "weight_block_size": [128, 128]}"#,
        r#"{"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "config_groups": {
            "group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}},
            "group_1": {"weights": {"num_bits": 8, "type": "float"}}}}"#,
    ] {
        let config = CONFIG.replacen('{', &format!("{{\"quantization_config\": {stored},"), 1);
        let got = hf_program(config.as_bytes(), &options(None));
        assert_eq!(got.as_ref(), Ok(&src), "{stored}");
    }
    let other = CONFIG.replacen(
        '{',
        r#"{"quantization_config": {"quant_method": "gptq"},"#,
        1,
    );
    let e = hf_program(other.as_bytes(), &options(None)).unwrap_err();
    assert!(e.contains("the weights are quantized as gptq"), "{e}");
}

/// A taught model with its experts in host memory gives the logits that it
/// gives with all of them on the GPU, bit for bit, with room for few experts
/// and for more, and the plan stays below the limit that it got. In q4 its
/// logits are within about 1e-2 of C's. A prompt of 11 tokens that is read at once, as
/// `frugl serve` does it, rounds what its matmuls multiply to f16, which
/// moves them more than the cache in f16 does.
#[test]
fn experts_that_come_to_the_gpu_change_no_logit() {
    if !tools::have_cc() {
        return eprintln!("skipped, no `cc` found");
    }
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("qwen4-experts");
    let (_, params) = model(&golden, &dir);
    let m = program(Some(Lora::new(2, Lora::targets("q,k,v,o").unwrap())), true);
    let params = with_lora(&m, params);
    let rows: Vec<Vec<u32>> = (batch(&golden).idx.chunks(T))
        .map(|row| row.iter().map(|&k| k as u32).collect())
        .collect();
    for (weights, chunk) in [(Weights::Q4, T), (Weights::Bf16, 4)] {
        let mut t = Trainer::for_model(&m, &dir, None).unwrap();
        t.set_kv(&m, chunk, DType::F16).unwrap();
        let plan = |target| plan_sampling_by(&m, target, weights, chunk, DType::F16).unwrap();
        let whole = plan(Target::Cuda);
        assert_eq!(whole.slots(), 0);
        assert!(plan(Target::Cpu).with_experts(0).unwrap().is_none());
        let few = whole.with_experts(0).unwrap().unwrap();
        let limit = (few.total_bytes() + whole.total_bytes()) / 2;
        let some = whole.with_experts(limit).unwrap().unwrap();
        assert!(some.total_bytes() <= limit);
        // A layer has 8 experts and there are 4 layers.
        assert!(few.slots() == 8 && (9..32).contains(&some.slots()));
        let summary = some.summary();
        let says = format!(", {} of 32 experts ", some.slots());
        assert!(summary.contains(&says), "{summary}");

        let mut logits = Vec::new();
        let cuda = Device::CudaEmulated;
        let mut builds = vec![(cuda, 0), (cuda, few.slots()), (cuda, some.slots())];
        if weights == Weights::Q4 {
            builds.push((Device::Cpu, 0));
        }
        for (device, slots) in builds {
            t.experts = slots;
            let sampler = t
                .build_sampler(&PORTABLE(), device, weights, || {})
                .unwrap();
            let got = t.with_sampler(&sampler, params.clone(), 0, |m, _| {
                let twice = [by_token(m, &rows)?, by_token(m, &rows)?];
                assert_eq!(twice[0], twice[1]);
                Ok(twice)
            });
            logits.push(got.unwrap());
        }
        assert!(logits[0] == logits[1] && logits[0] == logits[2]);
        if let Some(c) = logits.get(3) {
            let diff = largest_diff(logits[1][0].concat(), &c[0].concat());
            println!("a prompt read at once: largest difference to C {diff:.2e}");
            assert!(diff < 5e-2, "{diff:e}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With room for 8 of its 32 experts on the GPU the model gives C's logits
/// within 1e-5 where nothing rounds to f16: with a cache in f32 and prompts
/// read 4 tokens at a time.
#[test]
fn few_experts_on_the_gpu_give_the_logits_of_c() {
    if !tools::have_cc() {
        return eprintln!("skipped, no `cc` found");
    }
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("qwen4-as-c");
    let (_, params) = model(&golden, &dir);
    let m = program(Some(Lora::new(2, Lora::targets("q,k,v,o").unwrap())), true);
    let params = with_lora(&m, params);
    let rows: Vec<Vec<u32>> = (batch(&golden).idx.chunks(T))
        .map(|row| row.iter().map(|&k| k as u32).collect())
        .collect();
    let mut t = Trainer::for_model(&m, &dir, None).unwrap();
    t.set_kv(&m, 4, DType::F32).unwrap();
    let [c, cuda] = [(Device::Cpu, 0), (Device::CudaEmulated, 8)].map(|(device, slots)| {
        t.experts = slots;
        let sampler = t
            .build_sampler(&PORTABLE(), device, Weights::Q4, || {})
            .unwrap();
        let got = t.with_sampler(&sampler, params.clone(), 0, |m, _| by_token(m, &rows));
        got.unwrap().concat()
    });
    let diff = largest_diff(cuda, &c);
    println!("largest difference to C {diff:.2e}");
    assert!(diff < 2e-5, "{diff:e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The sparse attention of the model reads every token up to 11.
#[test]
fn a_longer_context_is_refused() {
    assert_eq!(hf_longest(CONFIG.as_bytes()), Ok(Some(T)));
    let longer = NewOptions {
        context: T + 1,
        ..options(None)
    };
    let e = hf_program(CONFIG.as_bytes(), &longer).unwrap_err();
    assert!(
        e.contains("`indexer_budget`") && e.contains("at most 11"),
        "{e}"
    );
    // The program itself holds the limit too.
    let src = hf_program(CONFIG.as_bytes(), &options(None)).unwrap();
    let src = src.replace("const T = 11;", "const T = 12;");
    let e = frugl_front::compile(&src).unwrap_err();
    let e = frugl_front::render_all(&e, "qwen4.frugl", &src);
    assert!(e.contains("arange(LONGEST)[:T]"), "{e}");
}
