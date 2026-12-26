//! Adapters of other tools against PEFT: the logits, the greedy tokens and
//! the losses of ten more steps of small models with an adapter that
//! PEFT saved, and the errors for those that frugl does not run.
//! `adapter_reference.py` next to this file writes `adapter_golden.json`.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

mod common;
use common::{numbers, tensors, value};
use frugl_train::json::Json;
use frugl_train::safetensors::{Out, write};
use frugl_train::{Adapter, Batch, COptions, NewOptions, RunOptions, Trainer, Tune, hf_program};
use std::path::{Path, PathBuf};
use tools::have_cc;

/// How far a logit and a loss may be off, as in `finetune.rs`.
const OFF: f64 = 1e-5;

type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;

/// An adapter of the reference in the folder `adapter` of `dir`, which gets the
/// model it starts from.
struct Case {
    dir: PathBuf,
    golden: Json,
    tensors: Tensors,
}

fn frozen(name: &str, i: usize) -> f32 {
    ((value(name, i) as f64 * 128.0).round_ties_even() / 128.0) as f32
}

impl Case {
    fn new(test: &str, model: &str) -> Case {
        let all = Json::parse(include_bytes!("adapter_golden.json")).unwrap();
        let golden = all.get(model).unwrap().clone();
        let dir = std::env::temp_dir().join(format!("frugl-adapter-{test}-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("adapter")).unwrap();
        let Some(Json::Obj(shapes)) = golden.get("tensors") else {
            panic!("no tensors")
        };
        let tensors = shapes.iter().map(|(name, shape)| {
            let shape: Vec<usize> = numbers(shape).iter().map(|&n| n as usize).collect();
            let own = name.strip_prefix("base_model.model.").unwrap();
            let data = (0..shape.iter().product()).map(|i| match own {
                "lm_head.base_layer.weight" => frozen("lm_head.weight", i),
                _ => (10.0 * value(own, i) as f64) as f32,
            });
            (name.clone(), shape, data.collect())
        });
        let tensors = tensors.collect();
        let case = Case {
            dir,
            golden,
            tensors,
        };
        case.config(|c| c);
        case.save(&case.tensors);
        case
    }

    fn adapter(&self) -> PathBuf {
        self.dir.join("adapter")
    }

    fn text(&self, key: &str) -> &str {
        self.golden.get(key).unwrap().as_str().unwrap()
    }

    /// Writes the config of the adapter after `edit`.
    fn config(&self, edit: impl Fn(String) -> String) {
        let base = r#""base_model_name_or_path": "#;
        let config = self.text("adapter_config");
        let named = config.replace(&format!("{base}null"), &format!("{base}\"owner/tiny\""));
        std::fs::write(self.adapter().join("adapter_config.json"), edit(named)).unwrap();
    }

    fn save(&self, tensors: &Tensors) {
        save(&self.adapter().join("adapter_model.safetensors"), tensors);
    }

    /// The module that `frugl new` writes for the adapter, after `edit`, with
    /// the file of the model it starts from.
    fn trainer(&self, edit: impl Fn(String) -> String) -> Trainer {
        let adapter = Adapter::find(&self.adapter()).unwrap().unwrap();
        assert_eq!(adapter.base, "owner/tiny");
        let o = NewOptions {
            batch: 4,
            context: 16,
            file: "my.frugl".into(),
            sharded: false,
            lora: Some(adapter.lora),
            tune: Tune::Text,
        };
        let src = hf_program(self.text("config").as_bytes(), &o).unwrap();
        // PEFT trained each of them at 1e-3. frugl starts a Granite lower.
        let src = edit(src.replace("AdamW(lr = 2e-4)", "AdamW(lr = 1e-3)"));
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "my.frugl", &src)));
        let mut base = Tensors::new();
        for (param, from) in &m.train.as_ref().unwrap().tensors {
            let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
            let (names, shape) = tensors(from, &p.ty.shape);
            for name in names {
                let n = shape.iter().product();
                let data = (0..n).map(|i| frozen(&name, i)).collect();
                base.push((name, shape.clone(), data));
            }
        }
        save(&self.dir.join("model.safetensors"), &base);
        for file in ["train.bin", "val.bin"] {
            frugl_train::write_tokens(&self.dir.join(file), &text(), 64).unwrap();
        }
        let mut t = Trainer::new(&m, &self.dir, None).unwrap();
        t.fit(None).unwrap();
        t
    }

    fn open(&self, t: &Trainer) -> Result<Vec<frugl_train::Saved>, String> {
        t.load_from(&self.adapter().join("adapter_model.safetensors"))
    }

    /// Why frugl refuses the adapter.
    fn refused(&self) -> String {
        Adapter::find(&self.adapter()).unwrap_err()
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn save(path: &Path, tensors: &Tensors) {
    let out: Vec<Out> = (tensors.iter())
        .map(|(name, shape, data)| Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(move || Ok(data.into())),
        })
        .collect();
    write(&mut std::fs::File::create(path).unwrap(), &[], &out).unwrap();
}

/// The text of finetune.rs.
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

fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let off = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    off.fold(0.0, f64::max)
}

fn matches(case: &Case) {
    let t = case.trainer(|s| s);
    let want = |key: &str| numbers(case.golden.get(key).unwrap());
    let start = |steps| RunOptions {
        from: Some(case.open(&t).unwrap()),
        ..RunOptions::new(steps, 0)
    };
    // Position `at` of the first row after `tokens`.
    let env = t.start_env::<f64>(start(0)).unwrap();
    let logits = |tokens: &[f64], at: usize| {
        let mut idx = tokens.to_vec();
        idx.resize(4 * 16, 0.0);
        let batch = Batch {
            idx,
            tgt: vec![0.0; 4 * 16],
            mask: None,
            adv: None,
        };
        let (_, all) = t.forward(&env, &batch).unwrap();
        all[at * 64..][..64].to_vec()
    };
    let tokens: Vec<f64> = text()[..16].iter().map(|&k| k as f64).collect();
    let off = worst(&logits(&tokens, 15), &want("logits"));
    let mut greedy = tokens[..4].to_vec();
    while greedy.len() < 16 {
        let row = logits(&greedy, greedy.len() - 1);
        let top = (0..64).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
        greedy.push(top as f64);
    }
    assert_eq!(greedy, want("greedy"));

    let losses = t.run::<f64>(start(10), |_| {}).unwrap().losses;
    let loss = worst(&losses, &want("losses"));
    println!("logits off by {off:.1e}, losses by {loss:.1e}");
    assert!(off < OFF && loss < OFF, "{off} {loss}");
    // The C step gives the bits of the interpreter.
    if have_cc() {
        let portable = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = t.build_c(&portable).unwrap();
        let native = t.run_c(&c, start(10), |_| {}).unwrap();
        let interp = t.run::<f32>(start(10), |_| {}).unwrap();
        let bits = |r: &frugl_train::Run<f32>| {
            let params = (r.env.params.iter().flatten()).flat_map(|p| p.data.iter());
            params.map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        assert!(bits(&native) == bits(&interp));
        assert!(worst(&native.losses, &want("losses")) < OFF);
    }
}

#[test]
fn an_adapter_with_a_head_and_rslora_runs_as_in_peft() {
    matches(&Case::new("llama", "llama"));
}

#[test]
fn an_adapter_of_some_layers_runs_as_in_peft() {
    matches(&Case::new("qwen3", "qwen3"));
}

/// What a run learns from an adapter names the same base model, also when the
/// run started from an adapter that frugl saved.
#[test]
fn an_adapter_that_frugl_saved_keeps_its_base_model() {
    let case = Case::new("again", "qwen3");
    let t = case.trainer(|s| s);
    let mut from = case.adapter().join("adapter_model.safetensors");
    for round in ["first", "second"] {
        let dir = case.dir.join(round);
        std::fs::create_dir_all(&dir).unwrap();
        let to = dir.join("adapter_model.safetensors");
        let mut params = t.open_from(&from).unwrap();
        let learned = t.learned(&to, Some(&mut params)).unwrap();
        t.write_learned(&params.read().unwrap(), &learned, &to, 0)
            .unwrap();
        let saved = Adapter::find(&dir).unwrap().unwrap();
        assert_eq!(saved.base, "owner/tiny", "{round}");
        from = to;
    }
}

#[test]
fn adapters_of_other_families_run_as_in_peft() {
    for model in ["granite", "smollm3", "olmo2", "nemotron", "zaya"] {
        matches(&Case::new(model, model));
    }
}

/// Some tools call the head `model.unembed_tokens` and write a config with just
/// the rank, the alpha and the base model.
#[test]
fn an_adapter_with_other_names_and_a_short_config_is_the_same() {
    let case = Case::new("names", "llama");
    let t = case.trainer(|s| s);
    let want = case.open(&t).unwrap();
    let mut tensors = case.tensors.clone();
    tensors.retain(|t| !t.0.contains("base_layer"));
    for t in &mut tensors {
        t.0 = t.0.replace("model.lm_head.", "model.model.unembed_tokens.");
    }
    case.save(&tensors);
    case.config(|_| {
        r#"{"base_model_name_or_path": "owner/tiny", "r": 4, "lora_alpha": 12}"#.into()
    });
    // 6 / sqrt(4) of the other config is 12 / 4.
    assert!(case.open(&t).unwrap() == want);
}

#[test]
fn an_adapter_that_frugl_cannot_run_gets_the_reason() {
    let case = Case::new("refused", "llama");
    for (from, to, why) in [
        (
            r#""use_dora": false"#,
            r#""use_dora": true"#,
            "\"use_dora\": true",
        ),
        (
            r#""rank_pattern": {}"#,
            r#""rank_pattern": {"q_proj": 8}"#,
            "\"rank_pattern\": {\"q_proj\": 8}",
        ),
        (
            r#""modules_to_save": null"#,
            r#""modules_to_save": ["embed_tokens"]"#,
            "\"modules_to_save\": [\"embed_tokens\"]",
        ),
        (
            r#""init_lora_weights": true"#,
            r#""init_lora_weights": "pissa""#,
            "\"init_lora_weights\": \"pissa\"",
        ),
        (r#""bias": "none""#, r#""bias": "all""#, "\"bias\": \"all\""),
        (
            r#""use_dora": false"#,
            r#""use_dora": false, "output_scale": 2.5"#,
            "\"output_scale\": 2.5",
        ),
        (
            r#""use_rslora": true"#,
            r#""use_rslora": 1"#,
            "\"use_rslora\" is not true or false",
        ),
        (r#""r": 4"#, r#""r": 8"#, "not of the rank 8"),
        (
            r#""lora_alpha": 6"#,
            r#""lora_alpha": 0"#,
            "\"lora_alpha\" above 0",
        ),
        (
            r#""lora_alpha": 6"#,
            r#""lora_alpha": 1e300"#,
            "\"lora_alpha\" above 0",
        ),
        ("owner/tiny", "", "it names no base model. Write the model"),
        (
            "owner/tiny",
            "unsloth/Qwen3-8B-unsloth-bnb-4bit",
            "\"base_model_name_or_path\": \"unsloth/Qwen3-8B\"",
        ),
    ] {
        case.config(|c| {
            assert!(c.contains(from), "{from}");
            c.replace(from, to)
        });
        let e = case.refused();
        assert!(e.contains(why), "{e}");
    }
    // Only a plain name of the base model goes in the command to copy.
    for (name, command) in [("owner/tiny", true), ("a $(b)", false), ("-a", false)] {
        case.config(|c| {
            c.replace("\"use_dora\": false", "\"use_dora\": true")
                .replace("owner/tiny", name)
        });
        let e = case.refused();
        assert!(e.contains(&format!("into {name:?} with the tool")), "{e}");
        assert_eq!(e.contains("`frugl fit"), command, "{e}");
    }
    case.config(|c| c);
    // Every kind of layer that frugl does not run, once.
    for (from, to, layers) in [
        (
            ".mlp.",
            ".mlp.experts.0.",
            "experts.gate_proj, experts.up_proj, experts.down_proj",
        ),
        ("self_attn.q_proj", "self_attn.wq", "self_attn.wq"),
    ] {
        let mut tensors = case.tensors.clone();
        for t in &mut tensors {
            t.0 = t.0.replace(from, to);
        }
        case.save(&tensors);
        let e = case.refused();
        let named = |l: &str| e.matches(l).count() == 1;
        assert!(layers.split(", ").all(named), "{e}");
        assert!(e.contains("into \"owner/tiny\" with the tool"), "{e}");
    }
    let mut tensors = case.tensors.clone();
    for t in &mut tensors {
        t.0 = t.0.replace("base_model.model.", "");
    }
    case.save(&tensors);
    let e = case.refused();
    assert!(e.contains("needs `base_model.model.` before it"), "{e}");
    let prefix = "base_model.model.model.layers.0";
    let mut tensors = case.tensors.clone();
    tensors.retain(|t| t.0 != format!("{prefix}.mlp.up_proj.lora_B.weight"));
    case.save(&tensors);
    assert!(case.refused().contains("and no `"), "{}", case.refused());

    // A pickle is not opened.
    let file = case.adapter().join("adapter_model.safetensors");
    std::fs::rename(&file, case.adapter().join("adapter_model.bin")).unwrap();
    assert!(case.refused().contains("this is a pickle"));
}

/// A program of another scale or model, and a head that is not that of the
/// base, are found when the adapter loads.
#[test]
fn an_adapter_needs_its_program_and_model() {
    let case = Case::new("program", "llama");
    let t = case.trainer(|s| s.replace("ALPHA = 12.0", "ALPHA = 8.0"));
    let e = case.open(&t).unwrap_err();
    assert!(e.contains("`const RANK = 4;  const ALPHA = 12.0;`"), "{e}");

    // One that a run put aside has its own config next to that of the new one.
    let aside = |name: &str| case.adapter().join(name);
    for (from, to) in [
        ("adapter_model.safetensors", "adapter_model-2.safetensors"),
        ("adapter_config.json", "adapter_config-2.json"),
    ] {
        std::fs::copy(aside(from), aside(to)).unwrap();
    }
    case.config(|c| c.replace("\"lora_alpha\": 6", "\"lora_alpha\": 7"));
    let t = case.trainer(|s| s.replace("ALPHA = 14.0", "ALPHA = 12.0"));
    t.load_from(&aside("adapter_model-2.safetensors")).unwrap();
    assert!(case.open(&t).is_err());
    case.config(|c| c);

    // A part of the adapter is missing.
    let t = case.trainer(|s| s);
    let mut tensors = case.tensors.clone();
    tensors.retain(|t| !t.0.contains("layers.1.mlp.up_proj"));
    assert!(tensors.len() < case.tensors.len());
    case.save(&tensors);
    let e = case.open(&t).unwrap_err();
    assert!(e.contains("layers.1.mlp.up_proj.lora_A.weight`"), "{e}");
    // Also if it is missing in every layer, so that the program has none.
    let mut less = case.tensors.clone();
    less.retain(|t| !t.0.contains(".up_proj"));
    case.save(&less);
    let e = case.open(&case.trainer(|s| s)).unwrap_err();
    assert!(e.contains("layers.0.mlp.up_proj.lora_A.weight`"), "{e}");
    case.save(&tensors);
    // A config that does not name the layers leaves that open.
    let named = |c: String| {
        let (before, rest) = c.split_once("\"target_modules\": [").unwrap();
        let (_, after) = rest.split_once(']').unwrap();
        format!("{before}\"target_modules\": \".*_proj|lm_head\"{after}")
    };
    case.config(named);
    case.open(&t).unwrap();
    case.config(|c| c);

    let mut tensors = case.tensors.clone();
    let head = tensors.iter_mut().find(|t| t.0.contains("base_layer"));
    head.unwrap().2[0] += 1.0;
    case.save(&tensors);
    let e = case.open(&t).unwrap_err();
    assert!(e.contains("is not the head of"), "{e}");
}

/// LoRA on a head that is the embedding too has no program.
#[test]
fn an_adapter_of_a_tied_head_is_refused() {
    let case = Case::new("tied", "llama");
    let adapter = Adapter::find(&case.adapter()).unwrap().unwrap();
    let o = NewOptions {
        batch: 1,
        context: 16,
        file: "my.frugl".into(),
        sharded: false,
        lora: Some(adapter.lora),
        tune: Tune::Text,
    };
    let tied = r#""tie_word_embeddings": true"#;
    let config = (case.text("config")).replace(r#""tie_word_embeddings": false"#, tied);
    let e = hf_program(config.as_bytes(), &o).unwrap_err();
    assert!(e.contains("LoRA on the LM head"), "{e}");
}
