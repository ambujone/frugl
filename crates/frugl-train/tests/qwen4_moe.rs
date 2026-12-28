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
    Batch, Device, Lora, NewOptions, Saved, Trainer, Tune, Weights, hf_longest, hf_program,
    plan_sampling_by,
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
    PORTABLE, by_token, dir, largest_diff, lists, logits_match, prompts_give, step_matches,
    with_lora,
};

#[path = "common/table.rs"]
mod table;
use table::{Raw, f32s, i64s};

#[path = "common/two.rs"]
mod two;

const CONFIG: &str = include_str!("qwen4_moe_config.json");
const GOLDEN: &str = include_str!("qwen4_moe_golden.json");
const LONG_GOLDEN: &str = include_str!("qwen4_moe_long_golden.json");

/// The rows and the tokens of a row of the batch.
const B: usize = 2;
const T: usize = 11;

/// The tokens of a row that the sparse attention does not read whole.
const LONG: usize = 30;

fn options(lora: Option<Lora>) -> NewOptions {
    longer(T, lora)
}

fn longer(context: usize, lora: Option<Lora>) -> NewOptions {
    NewOptions {
        batch: B,
        context,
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
    program_of(&options(lora), frozen)
}

fn program_of(o: &NewOptions, frozen: bool) -> frugl_front::Module {
    let mut src = hf_program(CONFIG.as_bytes(), o).unwrap();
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
    model_of(T, golden, dir)
}

/// As [`model`] for a context of `context` tokens. One of more than [`T`]
/// reads the tensors that pick tokens too.
fn model_of(context: usize, golden: &Json, dir: &Path) -> (Trainer, Vec<Saved>) {
    let m = program_of(&longer(context, None), true);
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
    let mut others = vec![
        "model.visual.merger.norm.weight",
        "mtp.norm.weight",
        "mtp.layers.0.ple.ple_embedding.layer_multipliers",
    ];
    let picks = [
        "model.language_model.layers.2.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.2.self_attn.indexer.q_layernorm.weight",
        "model.language_model.layers.2.self_attn.indexer.k_layernorm.weight",
    ];
    if context <= T {
        others.extend(picks);
    }
    for other in others {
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

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("qwen4");
    let (t, params) = model(&golden, &dir);
    logits_match(&t, params, &batch(&golden), &golden);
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
    for frozen in [false, true] {
        let lora = Lora::new(2, Lora::targets("q,k,v,o").unwrap());
        let m = program(Some(lora), frozen);
        step_matches(&m, frozen, &dir, &params, &batch(&golden), &golden, None);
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

/// In a longer context the attention leaves some tokens out, the same as in
/// transformers.
#[test]
fn sparse_attention_matches_transformers() {
    let whole = Json::parse(GOLDEN.as_bytes()).unwrap();
    let golden = Json::parse(LONG_GOLDEN.as_bytes()).unwrap();
    let dir = dir("qwen4-sparse");
    let (t, params) = model_of(LONG, &whole, &dir);
    let batch = Batch {
        idx: numbers(golden.get("idx").unwrap()),
        tgt: vec![1.0; B * LONG],
        mask: None,
        adv: None,
    };
    logits_match(&t, params, &batch, &golden);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The same as CUDA code with room for 8 of the 32 experts, with a cache in
/// f16 as `frugl serve` has it: prompts read 12 tokens at a time, whose
/// attention is one kernel that computes only what the picks keep, and one
/// token at a time. More than 8 tokens at once round what their matmuls
/// multiply to f16. In row 0 that changes no pick. The random weights of
/// this model leave the picks of row 1 so close that it changes one.
#[test]
fn sparse_attention_with_few_experts_gives_the_logits_of_c() {
    if !tools::have_cc() {
        return eprintln!("skipped, no `cc` found");
    }
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let long = Json::parse(LONG_GOLDEN.as_bytes()).unwrap();
    let dir = dir("qwen4-sparse-cuda");
    let (mut t, params) = model_of(LONG, &golden, &dir);
    let m = program_of(&longer(LONG, None), true);
    let rows: Vec<Vec<u32>> = numbers(long.get("idx").unwrap())
        .chunks(LONG)
        .take(1)
        .map(|row| row.iter().map(|&k| k as u32).collect())
        .collect();
    t.set_kv(&m, 12, DType::F16).unwrap();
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
    assert!(diff < 1e-2, "{diff:e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The program for a context of which the sparse attention reads every token
/// leaves out what picks them. It holds that limit.
#[test]
fn a_short_context_needs_no_picks() {
    assert_eq!(hf_longest(CONFIG.as_bytes()), Ok(Some(64)));
    let src = hf_program(CONFIG.as_bytes(), &options(None)).unwrap();
    assert!(!src.contains("indexer"));
    let src = src.replace("const T = 11;", "const T = 12;");
    let e = frugl_front::compile(&src).unwrap_err();
    let e = frugl_front::render_all(&e, "qwen4.frugl", &src);
    assert!(e.contains("arange(LONGEST)[:T]"), "{e}");
}
