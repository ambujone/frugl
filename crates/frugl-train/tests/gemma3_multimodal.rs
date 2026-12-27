//! The text model inside a multimodal Gemma 3, checked against Hugging Face
//! transformers on a small `Gemma3ForConditionalGeneration`: 3 layers of 32
//! channels, linear RoPE scaling in the layer with full attention, a sliding
//! window of 3 tokens in the others and a vision tower.
//!
//! `gemma3_multimodal_reference.py` writes `gemma3_multimodal_golden.json`
//! with the logits and the greedy tokens that transformers computes for the
//! model of `gemma3_multimodal_config.json`, with a tied and a separate LM
//! head. The weights come from a formula that the script and this test
//! share. The test writes them under the names of both layouts of a
//! multimodal model's file.

use frugl_train::json::Json;
use frugl_train::safetensors::{self, Out, SafeTensors};
use frugl_train::{
    Batch, NewOptions, RunOptions, Sampled, TokenSampling, Trainer, Tune, hf_longest, hf_program,
    hf_text_config,
};
use std::borrow::Cow;
use std::path::Path;

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;
use tools::largest;

mod common;
use common::{numbers, tensors, value};

const CONFIG: &str = include_str!("gemma3_multimodal_config.json");
const GOLDEN: &str = include_str!("gemma3_multimodal_golden.json");

/// Where the two layouts put the text model's `model.`, its LM head and the
/// other parts.
const LAYOUTS: [[&str; 3]; 2] = [
    ["language_model.model.", "language_model.lm_head.weight", ""],
    ["model.language_model.", "lm_head.weight", "model."],
];

fn options() -> NewOptions {
    NewOptions {
        batch: 2,
        context: 8,
        file: "gemma3.frugl".into(),
        sharded: false,
        lora: None,
        tune: Tune::Text,
    }
}

type File = Vec<(String, Vec<usize>, Vec<f32>)>;

fn write(path: &Path, file: &File) {
    let outs: Vec<Out> = (file.iter())
        .map(|(name, shape, data)| Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(|| Ok(Cow::Borrowed(data))),
        })
        .collect();
    let mut f = std::fs::File::create(path).unwrap();
    safetensors::write(&mut f, &[("format", "pt")], &outs).unwrap();
}

#[test]
fn text_matches_transformers_in_both_layouts() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = std::env::temp_dir().join(format!("frugl-gemma3-mm-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // The data sources only have to exist.
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &[0; 64], 32).unwrap();
    }
    let untied = CONFIG.replacen('{', r#"{"tie_word_embeddings": false, "#, 1);
    for (kind, config) in [("tied", CONFIG), ("untied", &untied)] {
        let src = hf_program(config.as_bytes(), &options()).unwrap();
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "gemma3.frugl", &src)));
        let t = Trainer::new(&m, &dir, None).unwrap();

        // The text model's tensors under their own names.
        let mut text = File::new();
        for (param, from) in &m.train.as_ref().unwrap().tensors {
            let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
            let (names, shape) = tensors(from, &p.ty.shape);
            let n: usize = shape.iter().product();
            for name in names {
                let data = (0..n).map(|i| value(&name, i)).collect();
                text.push((name, shape.clone(), data));
            }
        }
        assert_eq!(text.len(), 3 * 13 + 2 + usize::from(kind == "untied"));

        let path = dir.join("model.safetensors");
        let mut loaded = Vec::new();
        for [prefix, head, rest] in LAYOUTS {
            let named = |(name, shape, data): &(String, Vec<usize>, Vec<f32>)| {
                let name = match name.strip_prefix("model.") {
                    Some(name) => format!("{prefix}{name}"),
                    None => head.to_string(),
                };
                (name, shape.clone(), data.clone())
            };
            let mut file: File = text.iter().map(named).collect();
            for other in [
                "vision_tower.vision_model.post_layernorm.weight",
                "multi_modal_projector.mm_input_projection_weight",
            ] {
                file.push((format!("{rest}{other}"), vec![2], vec![1.0, 2.0]));
            }
            write(&path, &file);
            loaded.push(t.load_from(&path).unwrap());
            // A tensor that frugl does not know is still an error.
            file.push((format!("{prefix}extra.weight"), vec![1], vec![1.0]));
            write(&path, &file);
            let e = t.load_from(&path).unwrap_err();
            let want = "no param of the program names the file's `model.extra.weight`";
            assert!(e.ends_with(want), "{e}");
        }
        assert_eq!(loaded[0], loaded[1]);
        let params = loaded.pop().unwrap();
        assert!(t.missing_params(&params.clone().into()).is_empty());

        let start = RunOptions {
            from: Some(params.clone()),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(start).unwrap();
        let batch = Batch {
            idx: numbers(golden.get("idx").unwrap()),
            tgt: vec![0.0; 16],
            mask: None,
            adv: None,
        };
        let (_, got) = t.forward(&env, &batch).unwrap();
        let golden_kind = golden.get(kind).unwrap();
        let want = numbers(golden_kind.get("logits").unwrap());
        assert_eq!(got.len(), want.len());
        let diff = (got.iter().zip(&want)).map(|(g, w)| (*g as f64 - w).abs());
        let diff = largest(diff);
        println!("{kind}: largest difference of a logit from transformers: {diff:.2e}");
        // The largest logit is 28.
        assert!(diff < 1e-4, "{kind}: {diff:e}");

        // Greedy decoding keeps a KV cache.
        let lists = |j: &Json, name: &str| -> Vec<Vec<u32>> {
            let Some(Json::Arr(lists)) = j.get(name) else {
                panic!("no {name}")
            };
            let tokens = |j| numbers(j).iter().map(|&x| x as u32).collect();
            lists.iter().map(tokens).collect()
        };
        let samplings: Vec<TokenSampling> = (lists(&golden, "prompts").into_iter())
            .map(|prompt| TokenSampling {
                prompt,
                tokens: 5,
                temperature: 0.0,
                seed: 0,
                stops: Vec::new(),
                logprob: false,
            })
            .collect();
        let mut greedy: Vec<Vec<u32>> = Vec::new();
        t.sample_tokens(&env, &samplings, 1, |rows: Vec<Sampled>| {
            greedy.extend(rows.into_iter().map(|r| r.tokens));
            Ok(())
        })
        .unwrap();
        assert_eq!(greedy, lists(golden_kind, "greedy"), "{kind}");

        // Export writes the text model alone, under its own names, and its
        // config gives the same program.
        t.write_safetensors(&params, &path, false).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        let mut names: Vec<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();
        let mut want: Vec<&str> = text.iter().map(|t| t.0.as_str()).collect();
        names.sort_unstable();
        want.sort_unstable();
        assert_eq!(names, want);
        assert_eq!(t.load_from(&path).unwrap(), params);
        let alone = hf_text_config(config.as_bytes()).unwrap().unwrap();
        let program = hf_program(alone.as_bytes(), &options()).unwrap();
        assert!(program.starts_with("// A Gemma3ForCausalLM model"));
        assert!(src.ends_with(&program));
        assert_eq!(hf_text_config(alone.as_bytes()), Ok(None));
        assert_eq!(hf_longest(config.as_bytes()), Ok(Some(131_072)));
        let alone = Json::parse(alone.as_bytes()).unwrap();
        assert_eq!(numbers(alone.get("eos_token_id").unwrap()), [1.0, 28.0]);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
