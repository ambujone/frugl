//! Small models of several designs that `frugl new` writes a program for,
//! checked against Hugging Face transformers: the logits, greedy decoding a
//! token at a time, the loss and the gradient of a LoRA step and the files
//! of a tuned model.
//!
//! `designs_reference.py` writes `designs_golden.json` with the config.json of
//! each model and what transformers computes for it, and `families_reference.py`
//! writes `families_golden.json` for those that are close to a Llama. The weights come from a
//! formula that the script and this test share, so no weights file is kept.

use frugl_train::json::Json;
use frugl_train::safetensors::{self, Out, SafeTensors};
use frugl_train::{
    Batch, COptions, Device, Feed, Lora, NewOptions, RunOptions, Saved, SavedData, Trainer, Tune,
    Weights, hf_lora_targets, hf_program, hf_text_config,
};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;
use tools::largest;

mod common;
use common::{numbers, tensors, value};

const V: usize = 32;
const ROWS: usize = 2;
const CONTEXT: usize = 12;

struct Model {
    name: &'static str,
    golden: Json,
    config: String,
    dir: PathBuf,
    /// The program, if `frugl new` does not write it.
    source: Option<String>,
}

type File = Vec<(String, Vec<usize>, Vec<f32>)>;

impl Model {
    fn new(name: &'static str) -> Model {
        let designs = Json::parse(include_bytes!("designs_golden.json")).unwrap();
        let families = Json::parse(include_bytes!("families_golden.json")).unwrap();
        let golden = (designs.get(name).or(families.get(name))).unwrap().clone();
        let dir = std::env::temp_dir().join(format!("frugl-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // The data files only have to exist: every run is on `batch`.
        for file in ["train.bin", "val.bin"] {
            let tokens: Vec<u32> = (0..500).map(|i| i % V as u32).collect();
            frugl_train::write_tokens(&dir.join(file), &tokens, V).unwrap();
        }
        Model {
            name,
            config: golden.get("config").unwrap().tojson(),
            golden,
            dir,
            source: None,
        }
    }

    /// The program of examples/new-model/`file` at the size of the reference:
    /// each line that begins as one of `sizes` does is that one.
    fn example(name: &'static str, file: &str, sizes: &[&str]) -> Model {
        let path = format!("../../examples/new-model/{file}");
        let mut src = std::fs::read_to_string(path).unwrap();
        let data = [
            "const RANK = 2;  const ALPHA = 4.0;",
            "  data      train = tokens(\"train.bin\", B, T);",
        ];
        for new in sizes.iter().chain(&data) {
            let start = &new[..new.find(" = ").unwrap() + 3];
            let old = src.lines().find(|l| l.starts_with(start));
            let old = old.unwrap_or_else(|| panic!("no `{start}` in {file}"));
            src = src.replace(&old.to_string(), new);
        }
        let mut m = Model::new(name);
        m.source = Some(src.replace("model.safetensors.index.json", "model.safetensors"));
        m
    }

    fn numbers(&self, name: &str) -> Vec<f64> {
        numbers(self.golden.get(name).unwrap())
    }

    /// The program, with LoRA of rank 2 on all that it adapts if `lora`.
    fn source(&self, lora: bool) -> String {
        if let Some(src) = &self.source {
            return src.clone();
        }
        let targets = lora.then(|| hf_lora_targets(self.config.as_bytes()));
        self.program_of(targets)
            .unwrap_or_else(|e| panic!("{}: {e}", self.name))
    }

    /// The program with LoRA on `targets`.
    fn program_of(&self, targets: Option<Vec<&'static str>>) -> Result<String, String> {
        let o = NewOptions {
            batch: ROWS,
            context: CONTEXT,
            file: "model.frugl".into(),
            sharded: false,
            lora: targets.map(|t| Lora::new(2, t)),
            tune: Tune::Text,
        };
        hf_program(self.config.as_bytes(), &o)
    }

    /// The compiled program. The first moment of its AdamW is the gradient if
    /// `b1` is 0.
    fn program(&self, lora: bool, b1: f64) -> frugl_front::Module {
        // The LoRA of a Granite starts at a rate of its own.
        let src = (self.source(lora)).replace("AdamW(lr = 2e-4)", "AdamW(lr = 1e-3)");
        let src = src.replace(
            "AdamW(lr = 1e-3)",
            &format!("AdamW(lr = 1e-3, b1 = {b1:?})"),
        );
        frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, self.name, &src)))
    }

    fn trainer(&self, m: &frugl_front::Module) -> Trainer {
        let mut t = Trainer::with_weights(m, &self.dir, None, Weights::F32).unwrap();
        t.fit(None).unwrap();
        t
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).unwrap();
    }
}

fn batch() -> Batch {
    let n = ROWS * CONTEXT;
    Batch {
        idx: (0..n).map(|i| ((i * 7 + 3) % V) as f64).collect(),
        tgt: (0..n).map(|i| ((i * 5 + 1) % V) as f64).collect(),
        mask: None,
        adv: None,
    }
}

/// The names of the tensors of `param` of `m` and the shape of each. The LoRA
/// params of the layer `x.weight` are `x.lora_a` and `x.lora_b`.
fn names(m: &frugl_front::Module, param: &str) -> (Vec<String>, Vec<usize>) {
    let shape = |name: &str| {
        &m.graph
            .params
            .iter()
            .find(|p| p.name == name)
            .unwrap()
            .ty
            .shape
    };
    let from = |name: &str| {
        let all = &m.train.as_ref().unwrap().tensors;
        let from = &all.iter().find(|t| t.0 == name).unwrap().1;
        tensors(from, shape(name))
    };
    match param.split_once("_lora_") {
        None => from(param),
        Some((base, side)) => {
            let names = from(&format!("{base}_w")).0.into_iter();
            let names = names.map(|n| n.replace(".weight", &format!(".lora_{side}")));
            (names.collect(), shape(param)[1..].to_vec())
        }
    }
}

/// The tensors of the params of `m`, those of LoRA only if `updates`.
fn file(m: &frugl_front::Module, updates: bool) -> Vec<(String, File)> {
    let kept = (m.graph.params.iter()).filter(|p| updates || !p.name.contains("_lora_"));
    kept.map(|p| {
        let (names, shape) = names(m, &p.name);
        let n: usize = shape.iter().product();
        let tensor = |name: String| {
            let data = (0..n).map(|i| value(&name, i)).collect();
            (name, shape.clone(), data)
        };
        (p.name.clone(), names.into_iter().map(tensor).collect())
    })
    .collect()
}

fn params(m: &frugl_front::Module, updates: bool) -> Vec<Saved> {
    let shape = |name: &str| {
        m.graph
            .params
            .iter()
            .find(|p| p.name == name)
            .unwrap()
            .ty
            .shape
            .clone()
    };
    (file(m, updates).into_iter())
        .map(|(name, tensors)| Saved {
            shape: shape(&name),
            name,
            data: SavedData::F32(tensors.into_iter().flat_map(|t| t.2).collect()),
        })
        .collect()
}

fn start(params: Vec<Saved>, steps: u64, batch: &Batch) -> RunOptions<'_> {
    RunOptions {
        from: Some(params),
        batch: Some(batch),
        ..RunOptions::new(steps, 3)
    }
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

fn apart(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    largest((a.iter().zip(b)).map(|(x, y)| (x - y).abs()))
}

fn f64s(v: Vec<f32>) -> Vec<f64> {
    v.into_iter().map(f64::from).collect()
}

/// The interpreter and the compiled model give the logits of transformers and
/// the same bits. So does the model with a KV cache that reads one token at a
/// time, which then decodes the same tokens.
fn logits(model: &Model) {
    let (m, batch, want) = (model.program(false, 0.9), batch(), model.numbers("logits"));
    let t = model.trainer(&m);
    let env = t
        .start_env::<f32>(start(params(&m, false), 0, &batch))
        .unwrap();
    let got = t.forward(&env, &batch).unwrap().1;
    let off = apart(&f64s(got.clone()), &want);
    println!("{}: logits within {off:.1e}", model.name);
    assert!(off < 1e-4, "{}: {off:e}", model.name);
    if !tools::have_cc() {
        eprintln!("the compiled model is skipped, no `cc` found");
        return;
    }
    let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
    let compiled = t.forward_c(&c, &env, &batch).unwrap().1;
    let same = (got.iter().zip(&compiled)).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(same, "{}: C and the interpreter differ", model.name);

    let sampler = t
        .build_sampler(&portable(), Device::Cpu, Weights::F32, || {})
        .unwrap();
    let row: Vec<u32> = batch.idx[..CONTEXT].iter().map(|&x| x as u32).collect();
    let all = Json::parse(include_bytes!("designs_golden.json")).unwrap();
    t.with_sampler(&sampler, params(&m, false), 0, |s, cache| {
        assert!(cache, "{}: no KV cache", model.name);
        let mut got = Vec::new();
        for p in 0..CONTEXT {
            got.extend(s.logits(Feed::Window(&row[..=p], p))?);
        }
        let off = apart(&got, &want[..want.len() / 2]);
        println!("{}: a token at a time within {off:.1e}", model.name);
        assert!(off < 1e-4, "{}: {off:e}", model.name);
        let lists = |j: &Json, name| match j.get(name) {
            Some(Json::Arr(lists)) => lists.iter().map(numbers).collect::<Vec<_>>(),
            _ => panic!("no {name}"),
        };
        for (prompt, greedy) in lists(&all, "prompts")
            .iter()
            .zip(lists(&model.golden, "greedy"))
        {
            let mut ids: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
            let mut read = 0;
            // The cache holds CONTEXT tokens.
            for want in greedy.iter().take(CONTEXT - prompt.len()) {
                let l = s.logits(Feed::Window(&ids, read))?;
                let next = (0..V).fold(0, |a, i| if l[i] > l[a] { i } else { a });
                assert_eq!(next as f64, *want, "{} after {ids:?}", model.name);
                read = ids.len();
                ids.push(next as u32);
            }
        }
        Ok(())
    })
    .unwrap();
}

/// The loss and the gradient of every LoRA param are those of transformers.
fn gradients(model: &Model) {
    let (m, batch) = (model.program(true, 0.0), batch());
    let t = model.trainer(&m);
    let run = t
        .run::<f64>(start(params(&m, true), 1, &batch), |_| {})
        .unwrap();
    let mut got: HashMap<String, &[f64]> = HashMap::new();
    for (s, grad) in t.step.states.iter().zip(&run.env.states) {
        if let Some(name) = s.name.strip_prefix("m.") {
            let (param, l) = name.split_once('.').unwrap_or((name, "0"));
            let tensor = names(&m, param).0.swap_remove(l.parse().unwrap());
            got.insert(tensor, &grad.data);
        }
    }
    let Some(Json::Obj(want)) = model.golden.get("grads") else {
        panic!("no grads")
    };
    assert_eq!(got.len(), want.len(), "{}", model.name);
    let mut worst = 0.0f64;
    for (name, g) in want {
        let (g, x) = (numbers(g), got[name.as_str()]);
        let norm = x.iter().map(|x| x * x).sum::<f64>().sqrt();
        let some: Vec<f64> = (std::iter::once(norm))
            .chain((0..3).map(|i| x[i * x.len() / 3]))
            .collect();
        assert!(g[0] > 0.0, "{}: {name}", model.name);
        worst = worst.max(apart(&some, &g) / g[0]);
    }
    let off = (run.losses[0] - model.golden.get("loss").unwrap().as_f64().unwrap()).abs();
    println!(
        "{}: loss off by {off:.1e}, gradients by {worst:.1e} of the norm",
        model.name
    );
    assert!(
        off < 1e-5 && worst < 1e-4,
        "{}: {off:e} {worst:e}",
        model.name
    );
}

fn write(path: &Path, tensors: &File) {
    let outs = (tensors.iter()).map(|(name, shape, data)| Out {
        name: name.clone(),
        shape: shape.clone(),
        data: Box::new(|| Ok(Cow::Borrowed(&data[..]))),
    });
    let mut f = std::fs::File::create(path).unwrap();
    safetensors::write(&mut f, &[("format", "pt")], &outs.collect::<Vec<_>>()).unwrap();
}

/// LoRA starts from the model's file, whose names `on_hub` gives, next to the
/// tensors `others`. The compiled step gives the bits of the interpreter, with
/// the model's own params in bf16 and in q4 and learns the batch. The adapter
/// loads again and the merged file gives the logits of the tuned model.
///
/// With bf16 and q4 the CUDA step rounds some products to f16. If two experts
/// have nearly the same share, that can send a token through the other one,
/// which changes a loss by 0.6% here. So a mixture of experts also trains in f32,
/// where nothing is rounded.
fn files(model: &Model, on_hub: impl Fn(&str) -> String, others: &[&str]) {
    if !tools::have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let (m, batch) = (model.program(true, 0.9), batch());
    let path = model.dir.join("model.safetensors");
    let own: File = file(&m, false).into_iter().flat_map(|p| p.1).collect();
    let mut whole: File = (own.iter())
        .map(|(name, shape, data)| (on_hub(name), shape.clone(), data.clone()))
        .collect();
    whole.extend(
        others
            .iter()
            .map(|n| (n.to_string(), vec![2], vec![1.0; 2])),
    );
    write(&path, &whole);

    let ten = || RunOptions {
        batch: Some(&batch),
        ..RunOptions::new(10, 3)
    };
    let experts = ["gemma4_experts", "minicpm5_moe"].contains(&model.name);
    let all = [Weights::F32, Weights::Bf16, Weights::Q4];
    for &weights in &all[usize::from(!experts)..] {
        let mut t = Trainer::with_weights(&m, &model.dir, None, weights).unwrap();
        t.fit(None).unwrap();
        let from = |t: &Trainer| start(t.load_from(&path).unwrap(), 10, &batch);
        let run = t.run::<f32>(from(&t), |_| {}).unwrap();
        let c = t.build_c(&portable()).unwrap();
        let native = t.run_c(&c, from(&t), |_| {}).unwrap();
        assert_eq!(native.losses, run.losses, "{} {weights:?}", model.name);
        assert_eq!(native.env.params, run.env.params, "{}", model.name);
        assert!(run.losses[9] < run.losses[0], "{:?}", run.losses);
        // The CUDA step, compiled as C.
        t.fit_for(None, Device::CudaEmulated.target()).unwrap();
        let c = t.build_native(&portable(), Device::CudaEmulated, || {});
        let cuda = t.run_c(&c.unwrap(), from(&t), |_| {}).unwrap().losses;
        let off = largest((cuda.iter().zip(&run.losses)).map(|(a, b)| (a - b).abs() / b));
        println!("{} {weights:?}: CUDA losses within {off:.1e}", model.name);
        let limit = match weights {
            Weights::F32 => 1e-6,
            _ if experts => 1e-2,
            _ => 5e-3,
        };
        assert!(off < limit, "{} {weights:?}: {off:e}", model.name);
    }

    let t = model.trainer(&m);
    let mut from = t.open_from(&path).unwrap();
    let adapter = model.dir.join("adapter_model.safetensors");
    let what = t.learned(&adapter, Some(&mut from)).unwrap();
    let c = t.build_c(&portable()).unwrap();
    let mut run = t.train_from(&c, from, ten(), |_| {}).unwrap();
    run.save_learned(&what, &adapter, 0).unwrap();
    // PEFT's names, those of the modules in the model on the Hub.
    let st = SafeTensors::open(&adapter).unwrap();
    let peft = |n: &str| n.starts_with("base_model.model.") && n.ends_with(".weight");
    assert!(st.tensors.iter().all(|t| peft(&t.name)), "{}", model.name);
    assert!(model.dir.join("adapter_config.json").exists());

    let tuned = t.load_from(&adapter).unwrap();
    let merged = model.dir.join("merged.safetensors");
    t.write_merged(&tuned, &merged, false).unwrap();
    let base = model.trainer(&model.program(false, 0.9));
    let logits = |t: &Trainer, p: Vec<Saved>| {
        let env = t.start_env::<f64>(start(p, 0, &batch)).unwrap();
        t.forward(&env, &batch).unwrap().1
    };
    let want = logits(&t, tuned);
    let got = logits(&base, base.load_from(&merged).unwrap());
    let before = logits(&base, base.load_from(&path).unwrap());
    let (off, moved) = (apart(&want, &got), apart(&want, &before));
    assert!(
        off < 1e-4 && moved > 1e-2,
        "{}: {off:e} {moved:e}",
        model.name
    );

    // The config that goes with the merged file gives the same model.
    if let Some(alone) = hf_text_config(model.config.as_bytes()).unwrap() {
        let alone = Model {
            name: model.name,
            golden: model.golden.clone(),
            config: alone,
            dir: model.dir.join("alone"),
            source: model.source.clone(),
        };
        std::fs::create_dir_all(&alone.dir).unwrap();
        let code = |m: &Model| {
            let src = m.source(true);
            let lines = src.lines().filter(|l| !l.starts_with("//"));
            lines.map(String::from).collect::<Vec<_>>()
        };
        assert_eq!(code(&alone), code(model), "{}", model.name);
    }
}

/// The name that a multimodal model gives the tensor `n` of its text model.
fn whole(n: &str) -> String {
    match n.strip_prefix("model.") {
        Some(rest) => format!("model.language_model.{rest}"),
        None => n.into(),
    }
}

#[test]
fn qwen2_5_vl_text() {
    let m = Model::new("qwen2_5_vl");
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &["visual.patch_embed.proj.weight"]);
}

#[test]
fn qwen3_vl_text() {
    let m = Model::new("qwen3_vl");
    logits(&m);
    gradients(&m);
    files(&m, whole, &["model.visual.pos_embed.weight"]);
}

/// The file of openai-community/gpt2 has no `transformer.` before its names
/// and holds the causal masks.
#[test]
fn gpt2() {
    let m = Model::new("gpt2");
    logits(&m);
    gradients(&m);
    let short = |n: &str| n.strip_prefix("transformer.").unwrap().into();
    files(&m, short, &["h.0.attn.bias", "h.1.attn.masked_bias"]);
    files(&m, |n| n.into(), &["transformer.h.0.attn.bias"]);
    // One matrix computes q, k and v.
    let adapted = |list| m.program_of(Some(Lora::targets(list).unwrap()));
    assert_eq!(adapted("all"), Ok(m.source(true)));
    let ends = |list, end| assert!(adapted(list).unwrap_err().ends_with(end));
    ends("o,q,v", "Write `--lora-targets q,k,v`");
    ends("gate", "Write `--lora-targets up,down`");
}

/// Every token goes through the layers twice, so each LoRA update is in the
/// program twice.
#[test]
fn nanbeige() {
    let m = Model::new("nanbeige");
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

/// The multipliers of its config scale the embedding, the scores, what a layer
/// adds, also with LoRA, and the logits.
#[test]
fn granite() {
    let m = Model::new("granite");
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

/// Two of its four layers have no RoPE.
#[test]
fn smollm3() {
    let m = Model::new("smollm3");
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

/// Its norms are after attention and after the MLP.
#[test]
fn olmo2() {
    let m = Model::new("olmo2");
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

/// The layers of an OLMo 2, three of four with a sliding window. The others turn
/// RoPE as YaRN scales it.
#[test]
fn olmo3() {
    let m = Model::new("olmo3");
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

/// Each kind of layer has a base of RoPE of its own and one of them YaRN.
#[test]
fn aion() {
    let m = Model::new("aion");
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

/// A layer without experts, then two with them, a bias on the choice of the experts, two
/// shared ones and a gate on what attention gives.
#[test]
fn minicpm5_moe() {
    let m = Model::new("minicpm5_moe");
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

/// Layers with a window and without one, joined query, key and value weights, a gate
/// on each head and the exact GELU, in a program written by hand.
#[test]
fn spark() {
    let sizes = [
        "const V = 32;  const C = 32;  const L = 4;  const H = 48;",
        "const NH = 4;  const NKV = 2;  const G = NH / NKV;  const HD = 16;",
        "const WINDOW = 5;",
        "const B = 2;  const T = 12;",
    ];
    let m = Model::example("spark", "spark-x2.6-4b.frugl", &sizes);
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

/// Gated DeltaNet in four of five layers and attention without positions, in a program
/// written by hand.
#[test]
fn olmicro() {
    let mut m = Model::example(
        "olmicro",
        "olmicro-2.7b.frugl",
        &[
            "const V = 32;  const C = 32;  const L = 10;  const H = 48;",
            "const LA = 2;  const NH = 4;  const NKV = 2;  const G = NH / NKV;  const HD = 12;",
            "const LD = 8;  const ND = 3;  const HK = 10;  const HV = 14;  const W = 4;",
            "const EMBED_SCALE = 5.656854249492381;",
            "const B = 2;  const T = 12;",
        ],
    );
    m.source = m.source.take().map(|src| {
        src.replace("{4,9,14,19,24,29}", "{4,9}")
            .replace("{0..4,5..9,10..14,15..19,20..24,25..29}", "{0..4,5..9}")
    });
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

#[test]
fn gemma4_experts() {
    let m = Model::new("gemma4_experts");
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

#[test]
fn lfm3() {
    let m = Model::new("lfm3");
    logits(&m);
    gradients(&m);
    files(&m, |n| n.into(), &[]);
}

/// The LFM3 in the class of another model.
#[test]
fn lfm3_vl_text() {
    let m = Model::new("lfm3_vl");
    logits(&m);
    gradients(&m);
    files(&m, whole, &["model.multi_modal_projector.linear_1.weight"]);
}

/// A Qwen 3.5 in the class of another model.
#[test]
fn minicpm_ocr_text() {
    let m = Model::new("minicpm_ocr");
    logits(&m);
    gradients(&m);
    files(
        &m,
        whole,
        &["model.vision_tower.merger.weight", "model.merger.weight"],
    );
}

#[test]
fn gemma4_12b_text() {
    let m = Model::new("gemma4_12b");
    logits(&m);
    gradients(&m);
    files(&m, whole, &["model.vision_embedder.pos_embedding"]);
}
