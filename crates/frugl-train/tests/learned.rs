//! A learned file holds only the params that a run trained.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::safetensors::SafeTensors;
use frugl_train::{
    COptions, Checkpoint, Device, Lora, NewOptions, RunOptions, Trainer, Tune, Weights, hf_program,
    write_tokens,
};
use std::path::{Path, PathBuf};
use tools::have_cc;

/// Tiny configs of the families that `frugl new` writes.
const CONFIGS: [&str; 4] = [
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

const WEIGHTS: [Weights; 4] = [Weights::Bf16, Weights::F32, Weights::Q8, Weights::Q4];

/// A directory with token files.
fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-learned-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tokens: Vec<u32> = (0..200u32).map(|i| (i * i + 3 * i) % 61).collect();
    for f in ["train.bin", "val.bin"] {
        write_tokens(&dir.join(f), &tokens, 64).unwrap();
    }
    dir
}

/// The LoRA program of `frugl new` for `config`, with `rank` on `targets`
/// and a learning rate that moves the params in a few steps.
fn program(config: &str, rank: usize, targets: &str) -> String {
    let o = NewOptions {
        batch: 2,
        context: 8,
        file: "model.frugl".into(),
        sharded: false,
        lora: Some(Lora {
            rank,
            alpha: 3.0 * rank as f64,
            targets: Lora::targets(targets).unwrap(),
            weights: Weights::Bf16,
        }),
        tune: Tune::Text,
    };
    let src = hf_program(config.as_bytes(), &o).unwrap();
    assert!(src.contains("lr = 1e-3"), "{src}");
    src.replace("lr = 1e-3", "lr = 3e-2")
}

fn compile(src: &str) -> frugl_front::Module {
    frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "model.frugl", src)))
}

fn trainer(dir: &Path, src: &str, weights: Weights) -> Trainer {
    Trainer::with_weights(&compile(src), dir, None, weights).unwrap()
}

/// Writes the params of `src` but those named in `without`, drawn with
/// `seed`, to the file its model starts from.
fn write_base(dir: &Path, src: &str, without: &[&str], seed: u64) {
    let plain: String = (src.lines())
        .filter(|l| !l.trim_start().starts_with("freeze") && !l.trim_start().starts_with("store"))
        .collect::<Vec<_>>()
        .join("\n");
    let t = trainer(dir, &plain, Weights::F32);
    let env = t.start_env::<f32>(RunOptions::new(0, seed)).unwrap();
    let params = t.checkpoint(env, 0).unwrap().params;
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
            data: Box::new(move || v.into()),
        })
        .collect();
    let mut file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    frugl_train::safetensors::write(&mut file, &[("format", "pt")], &out).unwrap();
}

fn opts() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

/// Trains the program of `t` on `device` for 3 steps from its base and
/// saves both the full checkpoint and the learned file.
fn train(t: &Trainer, dir: &Path, device: Device, learned: &Path) -> Checkpoint {
    let mut from = t.open_from(&dir.join("model.safetensors")).unwrap();
    let what = t.learned(Some(&mut from)).unwrap();
    let c = t.build_native(&opts(), device, || {}).unwrap();
    let mut run = t
        .train_from(&c, from, RunOptions::new(3, 1), |_| {})
        .unwrap();
    let full = dir.join("full.ck");
    run.save(&full, 3).unwrap();
    run.save_learned(&what, learned).unwrap();
    let ck = Checkpoint::read(&full).unwrap();
    // The file that the values in memory give is the same.
    let again = dir.join("again").join(learned.file_name().unwrap());
    std::fs::create_dir_all(again.parent().unwrap()).unwrap();
    t.write_learned(&ck.params, &what, &again).unwrap();
    assert!(std::fs::read(learned).unwrap() == std::fs::read(&again).unwrap());
    ck
}

#[test]
fn a_learned_file_holds_the_params_that_trained() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("lora");
    let learned = dir.join("learned.safetensors");
    for (k, config) in CONFIGS.iter().enumerate() {
        let src = program(config, 2, "all");
        write_base(&dir, &src, &["_lora_"], 7);
        for weights in WEIGHTS {
            // The other models take q4, the format that this one takes in the
            // GPU test.
            if (k == 2) == (weights == Weights::Q4) {
                continue;
            }
            let t = trainer(&dir, &src, weights);
            let ck = train(&t, &dir, Device::Cpu, &learned);

            // Only the LoRA params are in the file, with their trained
            // values.
            let mut st = SafeTensors::open(&learned).unwrap();
            assert_eq!(st.tensors.len(), 2 * 7);
            let b = st.get("k_lora_b").unwrap().clone();
            let saved = ck.params.iter().find(|p| p.name == "k_lora_b").unwrap();
            let b_values = st.read(&b).unwrap();
            assert_eq!(b.shape, saved.shape);
            assert!(b_values == saved.data.to_f32()[..]);
            assert!(b_values.iter().any(|&x| x != 0.0));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
