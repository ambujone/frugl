//! Tiny LoRA programs and the models they start from.

use frugl_train::safetensors::SafeTensors;
use frugl_train::{
    COptions, Lora, NewOptions, RunOptions, Saved, Trainer, Tune, Weights, hf_program, write_tokens,
};
use std::path::{Path, PathBuf};

/// Tiny configs of the families that `frugl new` writes.
pub const CONFIGS: [&str; 4] = [
    r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32, "intermediate_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 2,
        "rms_norm_eps": 1e-05, "tie_word_embeddings": true, "vocab_size": 64}"#,
    r#"{"architectures": ["Qwen2ForCausalLM"], "hidden_size": 32, "intermediate_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 2,
        "rms_norm_eps": 1e-06, "tie_word_embeddings": false, "vocab_size": 64}"#,
    r#"{"architectures": ["Qwen3ForCausalLM"], "head_dim": 16, "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-06, "tie_word_embeddings": true,
        "vocab_size": 64}"#,
    r#"{"architectures": ["Gemma3ForCausalLM"], "head_dim": 16, "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 8, "vocab_size": 64}"#,
];

/// A directory with token files.
pub fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-lora-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tokens: Vec<u32> = (0..200u32).map(|i| (i * i + 3 * i) % 61).collect();
    for f in ["train.bin", "val.bin"] {
        write_tokens(&dir.join(f), &tokens, 64).unwrap();
    }
    dir
}

/// The LoRA program of `frugl new` for `config`, with `rank` on `targets`
/// and a learning rate that moves the params in a few steps.
pub fn program(config: &str, rank: usize, targets: &str) -> String {
    let o = NewOptions {
        batch: 2,
        context: 8,
        file: "model.frugl".into(),
        sharded: false,
        lora: Some(Lora {
            rank,
            alpha: 3.0 * rank as f64,
            targets: Lora::targets(targets).unwrap(),
            weights: None,
        }),
        tune: Tune::Text,
    };
    let src = hf_program(config.as_bytes(), &o).unwrap();
    assert!(src.contains("lr = 1e-3"), "{src}");
    src.replace("lr = 1e-3", "lr = 3e-2")
}

pub fn compile(src: &str) -> frugl_front::Module {
    frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "model.frugl", src)))
}

pub fn trainer(dir: &Path, src: &str, weights: Weights) -> Trainer {
    Trainer::with_weights(&compile(src), dir, None, weights).unwrap()
}

/// The params that `t` starts with, the frozen ones with three values in each
/// 128 of a row.
pub fn of_three_values(t: &Trainer) -> Vec<Saved> {
    let env = t.start_env::<f32>(RunOptions::new(0, 3)).unwrap();
    let mut params = t.checkpoint(env, 0).unwrap().params;
    let frozen = |p: &&mut Saved| !p.name.contains("lora_") && !p.name.contains("_norm");
    for p in params.iter_mut().filter(frozen) {
        let three = |(i, x): (usize, &f32)| match x.abs() < 0.01 {
            true => 0.0,
            false => (0.015625 * (1 + i / 128 % 3) as f32).copysign(*x),
        };
        p.data = p.data.to_f32().iter().enumerate().map(three).collect();
    }
    params
}

/// Writes the params of `src` but those named in `without`, drawn with
/// `seed`, to the file its model starts from.
pub fn write_base(dir: &Path, src: &str, without: &[&str], seed: u64) {
    write_base_of(dir, src, without, |t| {
        let env = t.start_env::<f32>(RunOptions::new(0, seed)).unwrap();
        t.checkpoint(env, 0).unwrap().params
    });
}

/// As [`write_base`], with the values that `params` gives.
pub fn write_base_of(
    dir: &Path,
    src: &str,
    without: &[&str],
    params: impl Fn(&Trainer) -> Vec<Saved>,
) {
    let plain: String = (src.lines())
        .filter(|l| !l.trim_start().starts_with("freeze") && !l.trim_start().starts_with("store"))
        .collect::<Vec<_>>()
        .join("\n");
    let t = trainer(dir, &plain, Weights::F32);
    let params = params(&t);
    let all = dir.join("all.safetensors");
    t.write_safetensors(&params, &all, false).unwrap();
    // The tensors of a param named with `{}` have its own name nowhere, so
    // only params without `from` can be left out.
    let mut st = SafeTensors::open(&all).unwrap();
    let kept: Vec<_> = (st.tensors.clone().into_iter())
        .filter(|t| !without.iter().any(|w| t.name.contains(w)))
        .collect();
    let values: Vec<Vec<f32>> = kept.iter().map(|t| st.read(t).unwrap()).collect();
    let out: Vec<_> = (kept.iter().zip(&values))
        .map(|(t, v)| frugl_train::safetensors::Out {
            name: t.name.clone(),
            shape: t.shape.clone(),
            data: Box::new(move || Ok(v.into())),
        })
        .collect();
    let mut file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    frugl_train::safetensors::write(&mut file, &[("format", "pt")], &out).unwrap();
}

/// The compiled models are kept in `dir`, since a test loads the same ones
/// from several files.
pub fn opts(dir: &Path) -> COptions {
    COptions {
        portable_gemm: true,
        cache: Some(dir.join("compiled")),
        ..COptions::default()
    }
}

/// `src` with a loss that also reads the model before training: its forward
/// pass without LoRA, as in DPO.
pub fn with_reference(src: &str) -> String {
    let forward = &src[src.find("fn forward").unwrap()..];
    let forward = &forward[..forward.find("\n}\n").unwrap() + 3];
    let mut parts = forward.split(" + lora(");
    let mut reference = parts.next().unwrap().replace("fn forward", "fn reference");
    for part in parts {
        reference += part.split_once(')').unwrap().1;
    }
    let loss = (src.lines().find(|l| l.starts_with("  loss "))).unwrap();
    let loss = loss
        .trim_start_matches("  loss")
        .trim()
        .trim_end_matches(';');
    let before = loss.replace("forward(", "reference(");
    assert!(before != loss && reference != forward, "{src}");
    let src = src.replace(loss, &format!("{loss} - {before}"));
    format!("{src}\n{reference}")
}
