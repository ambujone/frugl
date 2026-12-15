//! A mixture-of-experts model that `frugl new` writes a program for,
//! checked against Hugging Face transformers on a small
//! `Qwen3MoeForCausalLM`: 2 layers of 32 channels, each with 8 experts of
//! which a token goes through 3.
//!
//! `qwen3_moe_reference.py` writes `qwen3_moe_golden.json` with the logits
//! and the greedy tokens that transformers computes for the model of
//! `qwen3_moe_config.json`. The weights come from a formula that the
//! script and this test share, so no weights file is kept. The test
//! writes them to a safetensors file under the names of the files of
//! Qwen/Qwen3-30B-A3B, one tensor for each linear layer of each expert.

use frugl_train::json::Json;
use frugl_train::safetensors::{self, Out};
use frugl_train::{
    Batch, NewOptions, RunOptions, Sampled, TokenSampling, Trainer, Tune, hf_program,
};
use std::borrow::Cow;

const CONFIG: &str = include_str!("qwen3_moe_config.json");
const GOLDEN: &str = include_str!("qwen3_moe_golden.json");

/// Value `i` of the tensor `name`, as `value` of `qwen3_moe_reference.py`
/// computes it.
fn value(name: &str, i: usize) -> f32 {
    let (base, amp) = match name {
        n if n.contains("norm") => (1.0, 0.25),
        n if n.contains("embed_tokens") => (0.0, 1.0),
        n if n.ends_with("mlp.gate.weight") => (0.0, 0.5),
        _ => (0.0, 0.3),
    };
    let h = (name.bytes()).fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619));
    let mut x = h.wrapping_add((i as u32).wrapping_mul(2654435761));
    x ^= x >> 15;
    x = x.wrapping_mul(2246822519);
    x ^= x >> 13;
    (base + ((x >> 8) as f64 / (1u64 << 24) as f64 - 0.5) * 2.0 * amp) as f32
}

/// The names of the tensors that `from` stands for, with a `{}` for each
/// of the first dims of `shape`, and the shape of each.
fn tensors(from: &str, shape: &[usize]) -> (Vec<String>, Vec<usize>) {
    let n = from.matches("{}").count();
    let mut names = vec![from.to_string()];
    for &d in &shape[..n] {
        names = (names.iter())
            .flat_map(|name| (0..d).map(move |i| name.replacen("{}", &i.to_string(), 1)))
            .collect();
    }
    (names, shape[n..].to_vec())
}

fn numbers(j: &Json) -> Vec<f64> {
    let Json::Arr(a) = j else {
        panic!("not an array")
    };
    a.iter().map(|x| x.as_f64().unwrap()).collect()
}

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let o = NewOptions {
        batch: 2,
        context: 8,
        file: "moe.frugl".into(),
        sharded: false,
        lora: None,
        tune: Tune::Text,
    };
    let src = hf_program(CONFIG.as_bytes(), &o).unwrap();
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "moe.frugl", &src)));

    let dir = std::env::temp_dir().join(format!("frugl-qwen3-moe-{}", std::process::id()));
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
            file.push((name, shape.clone(), data));
        }
    }
    // 2 layers of 8 experts with 3 tensors each, and 15 other tensors.
    assert_eq!(file.len(), 2 * 8 * 3 + 2 * 9 + 3);
    let outs: Vec<Out> = (file.iter())
        .map(|(name, shape, data)| Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(|| Cow::Borrowed(data)),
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
    let diff = diff.fold(0.0, f64::max);
    println!("largest difference of a logit from transformers: {diff:.2e}");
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
