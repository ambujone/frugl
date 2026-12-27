//! Mixture-of-experts models that `frugl new` writes a program for,
//! checked against Hugging Face transformers on a small
//! `Qwen3MoeForCausalLM` and a small `Qwen2MoeForCausalLM`: 2 layers of 32
//! channels, each with 8 experts of which a token goes through 3. Each
//! layer of the second also has a shared expert. The text model of a small
//! `Qwen3_5MoeForConditionalGeneration` has 3 such layers with a shared
//! expert, two of them with a Gated DeltaNet.
//!
//! `qwen3_moe_reference.py` writes `qwen3_moe_golden.json` with the logits
//! and the greedy tokens that transformers computes for the model of
//! `qwen3_moe_config.json`, and `qwen2_moe_reference.py` and
//! `qwen3_5_moe_reference.py` do the same for theirs. The weights come
//! from a formula that the scripts and this test share, so no weights file
//! is kept. The test writes them to a safetensors file under the names of
//! the files of Qwen/Qwen3-30B-A3B, Qwen/Qwen1.5-MoE-A2.7B and
//! Qwen/Qwen3.5-35B-A3B. The first two have one tensor for each linear
//! layer of each expert, and the third two tensors for all the experts of
//! a layer.

use frugl_train::json::Json;
use frugl_train::safetensors::{self, Out};
use frugl_train::{
    Batch, NewOptions, RunOptions, Sampled, TokenSampling, Trainer, Tune, hf_program,
};
use std::borrow::Cow;

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;
use tools::largest;

mod common;
use common::{numbers, tensors, value};

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let (config, golden) = (
        include_str!("qwen3_moe_config.json"),
        include_str!("qwen3_moe_golden.json"),
    );
    // 2 layers of 8 experts with 3 tensors each, and 15 other tensors.
    matches_transformers("qwen3", config, None, golden, 2 * 8 * 3 + 2 * 9 + 3);
}

#[test]
fn a_shared_expert_matches_transformers() {
    let (config, golden) = (
        include_str!("qwen2_moe_config.json"),
        include_str!("qwen2_moe_golden.json"),
    );
    // As above with 3 biases and the 4 tensors of the shared expert in
    // each layer, and no norms of the query and key heads.
    matches_transformers("qwen2", config, None, golden, 2 * 8 * 3 + 2 * 14 + 3);
}

#[test]
fn joined_experts_match_transformers() {
    let (config, golden) = (
        include_str!("qwen3_5_moe_config.json"),
        include_str!("qwen3_5_moe_golden.json"),
    );
    // 9 tensors for the mixture and the norms of each of the 3 layers, 9
    // for each Gated DeltaNet and 6 for the attention, 3 others and one
    // tensor of the draft head, which frugl skips.
    matches_transformers("qwen3_5", config, None, golden, 3 * 9 + 2 * 9 + 6 + 3 + 1);
}

/// Qwen4 gates the output of each Gated DeltaNet with a sigmoid, which
/// `qwen3_5_moe_reference.py --sigmoid` asks of transformers.
#[test]
fn a_sigmoid_gate_matches_transformers() {
    let (config, golden) = (
        include_str!("qwen3_5_moe_config.json"),
        include_str!("qwen4_gate_golden.json"),
    );
    let gate = (
        "  let y = y * silu(x @ m.z_w[i].T);",
        "  let y = y * sigmoid(x @ m.z_w[i].T);",
    );
    matches_transformers(
        "qwen4",
        config,
        Some(gate),
        golden,
        3 * 9 + 2 * 9 + 6 + 3 + 1,
    );
}

/// The logits of the program of `config`, after `edit`, for the batch of
/// `golden`, and the tokens of greedy decoding after its prompts, against
/// those of transformers. The weights file has `files` tensors.
fn matches_transformers(
    name: &str,
    config: &str,
    edit: Option<(&str, &str)>,
    golden: &str,
    files: usize,
) {
    let golden = Json::parse(golden.as_bytes()).unwrap();
    let multimodal = config.contains("ForConditionalGeneration");
    let o = NewOptions {
        batch: 2,
        context: 8,
        file: "moe.frugl".into(),
        sharded: false,
        lora: None,
        tune: Tune::Text,
    };
    let mut src = hf_program(config.as_bytes(), &o).unwrap();
    if let Some((from, to)) = edit {
        assert!(src.contains(from), "{name}: no `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "moe.frugl", &src)));

    let dir = std::env::temp_dir().join(format!("frugl-{name}-moe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // The data sources only have to exist.
    let tokens: Vec<u8> = [20240520, 1, 64]
        .into_iter()
        .chain([0; 253])
        .flat_map(i32::to_le_bytes)
        .chain([0; 2 * 64])
        .collect();
    for name in ["train.bin", "val.bin"] {
        std::fs::write(dir.join(name), &tokens).unwrap();
    }
    let t = Trainer::new(&m, &dir, None).unwrap();

    let mut file: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (param, from) in &m.train.as_ref().unwrap().tensors {
        let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
        let (names, shape) = tensors(from, &p.ty.shape);
        let n: usize = shape.iter().product();
        for name in names {
            let data = (0..n).map(|i| value(&name, i)).collect();
            // The files of a model that also reads pictures hold the text
            // model under a prefix.
            let name = match (multimodal, name.strip_prefix("model.")) {
                (true, Some(rest)) => format!("model.language_model.{rest}"),
                _ => name,
            };
            file.push((name, shape.clone(), data));
        }
    }
    if multimodal {
        let draft = "mtp.layers.0.mlp.experts.0.gate_proj.weight";
        file.push((draft.into(), vec![2], vec![0.0; 2]));
    }
    assert_eq!(file.len(), files);
    let outs: Vec<Out> = (file.iter())
        .map(|(name, shape, data)| Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(|| Ok(Cow::Borrowed(data))),
        })
        .collect();
    let path = dir.join("model.safetensors");
    let mut f = std::fs::File::create(&path).unwrap();
    safetensors::write(&mut f, &[("format", "pt")], &outs).unwrap();
    drop(f);
    let params = t.load_from(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();

    let start = RunOptions {
        from: Some(params),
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
    let want = numbers(golden.get("logits").unwrap());
    assert_eq!(got.len(), want.len());
    let diff = (got.iter().zip(&want)).map(|(g, w)| (*g as f64 - w).abs());
    let diff = largest(diff);
    println!("{name}: largest difference of a logit from transformers: {diff:.2e}");
    assert!(diff < 2e-5, "{diff:e}");

    // Greedy decoding runs the prefill and next-token graphs, which keep
    // a KV cache.
    assert!(t.kv.is_ok());
    let (Json::Arr(prompts), Json::Arr(greedy)) = (
        golden.get("prompts").unwrap(),
        golden.get("greedy").unwrap(),
    ) else {
        panic!("not arrays")
    };
    let tokens = |j: &Json| numbers(j).iter().map(|&x| x as u32).collect::<Vec<_>>();
    let samplings: Vec<TokenSampling> = (prompts.iter())
        .map(|p| TokenSampling {
            prompt: tokens(p),
            tokens: 5,
            temperature: 0.0,
            seed: 0,
            stops: Vec::new(),
            logprob: false,
        })
        .collect();
    let mut texts: Vec<Vec<u32>> = Vec::new();
    t.sample_tokens(&env, &samplings, 1, |rows: Vec<Sampled>| {
        texts.extend(rows.into_iter().map(|r| r.tokens));
        Ok(())
    })
    .unwrap();
    let want: Vec<Vec<u32>> = greedy.iter().map(tokens).collect();
    assert_eq!(texts, want);
}
