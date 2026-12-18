//! LoRA on the attention of a mixture-of-experts model, with the experts
//! and the router frozen, on a small `Qwen3MoeForCausalLM`: 3 layers of 32
//! channels, each with 8 experts of which a token goes through 3.
//!
//! The gradient of an update in an early layer goes back through the
//! experts of every later layer and through the shares that their routers
//! gave the picked experts. The weights come from the formula of
//! `qwen3_moe.rs`, which checks the logits of the same program against
//! transformers.

use frugl_interp::Env;
use frugl_ir::Leaf;
use frugl_train::{
    Batch, Lora, NewOptions, RunOptions, Saved, SavedData, Trainer, Tune, Weights, hf_program,
};
use std::path::PathBuf;

// `numbers` is for the checks against transformers.
#[allow(dead_code)]
mod common;
use common::{tensors, value};

const CONFIG: &str = include_str!("qwen3_moe_config.json");
const ROWS: usize = 2;
const CONTEXT: usize = 8;

/// The program of the model with rank-2 LoRA on q, k, v and o, for 2 rows
/// of 8 tokens, after `edits`.
fn program(edits: &[(&str, &str)]) -> frugl_front::Module {
    let layers = ("\"num_hidden_layers\": 2", "\"num_hidden_layers\": 3");
    assert!(CONFIG.contains(layers.0));
    let o = NewOptions {
        batch: ROWS,
        context: CONTEXT,
        file: "moe.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(2, Lora::targets("q,k,v,o").unwrap())),
        tune: Tune::Text,
    };
    let mut src = hf_program(CONFIG.replace(layers.0, layers.1).as_bytes(), &o).unwrap();
    for &(from, to) in edits {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "moe.frugl", &src)))
}

/// The params of `m` with the values of the formula. The second factor of
/// each update is not zero if `updates`, so that the first has a gradient.
/// Otherwise the LoRA params are left to their inits.
fn params(m: &frugl_front::Module, updates: bool) -> Vec<Saved> {
    let from = &m.train.as_ref().unwrap().tensors;
    let saved = m.graph.params.iter().filter_map(|p| {
        let data: Vec<f32> = match from.iter().find(|(name, _)| *name == p.name) {
            Some((_, from)) => {
                let (names, shape) = tensors(from, &p.ty.shape);
                let n: usize = shape.iter().product();
                let all = names
                    .iter()
                    .flat_map(|name| (0..n).map(move |i| value(name, i)));
                all.collect()
            }
            None if !updates => return None,
            None => (0..p.ty.elems()).map(|i| value(&p.name, i)).collect(),
        };
        Some(Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: SavedData::F32(data),
        })
    });
    saved.collect()
}

/// A batch whose targets follow from its tokens, so that it can be learned.
fn batch() -> Batch {
    let idx: Vec<f64> = (0..ROWS * CONTEXT)
        .map(|i| ((i * 7 + 3) % 32) as f64)
        .collect();
    Batch {
        tgt: idx.iter().map(|k| (k * 5.0 + 1.0) % 32.0).collect(),
        idx,
        mask: None,
        adv: None,
    }
}

/// A directory with the data files of the program, which only have to
/// exist: every run trains on [`batch`].
fn data(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-moe-lora-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tokens: Vec<u32> = (0..64).map(|i| i % 32).collect();
    for file in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(file), &tokens, 32).unwrap();
    }
    dir
}

/// With b1 = 0, AdamW's first moment after one step is the gradient. Each
/// gradient is checked against central differences of the forward loss in
/// f64: every entry of a LoRA param, and 24 entries of each of the model's
/// own params when they train too. Then the router and the experts have
/// gradients of their own, which checks the two ways through a mixture
/// that the gradient of a LoRA param takes.
#[test]
fn gradients_match_central_differences() {
    let b1 = ("AdamW(lr = 1e-3)", "AdamW(lr = 1e-3, b1 = 0.0)");
    let batch = batch();
    let dir = data("grads");
    for frozen in [true, false] {
        let edits = match frozen {
            true => vec![b1],
            false => vec![b1, ("  freeze    ", "  // not frozen: ")],
        };
        let m = program(&edits);
        let mut t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
        t.fit(None).unwrap();
        let start = || RunOptions {
            from: Some(params(&m, true)),
            batch: Some(&batch),
            ..RunOptions::new(1, 0)
        };
        let run = t.run::<f64>(start(), |_| {}).unwrap();
        let env: Env<f64> = t.start_env(start()).unwrap();
        let loss = t.forward(&env, &batch).unwrap().0;
        assert!((run.losses[0] - loss).abs() < 1e-12, "{loss}");

        let g = &t.step;
        let (mut checked, mut worst) = (Vec::new(), 0.0f64);
        for (s, grad) in g.states.iter().zip(&run.env.states) {
            let Some(name) = s.name.strip_prefix("m.") else {
                continue;
            };
            let leaf = g.lookup(name).unwrap();
            assert!(matches!(leaf, Leaf::Param(_)), "{name}");
            let base = env.get(g, leaf).unwrap();
            let n = base.data.len();
            assert_eq!(grad.data.len(), n, "{name}");
            let coords: Vec<usize> = match name.contains("_lora_") {
                true => (0..n).collect(),
                false => (0..24).map(|k| k * n / 24).collect(),
            };
            let eps = 1e-5;
            let mut probe = env.clone();
            let mut loss = |c: usize, delta: f64| {
                let mut x = base.clone();
                x.data[c] += delta;
                probe.set(g, name, x).unwrap();
                t.forward(&probe, &batch).unwrap().0
            };
            for &c in &coords {
                let numeric = (loss(c, eps) - loss(c, -eps)) / (2.0 * eps);
                let err = (grad.data[c] - numeric).abs();
                let most = 1e-6 * grad.data[c].abs().max(numeric.abs()) + 1e-8;
                assert!(
                    err <= most,
                    "{name}[{c}]: {} against {numeric}",
                    grad.data[c]
                );
                worst = worst.max(err);
            }
            assert!(
                grad.data.iter().any(|&x| x.abs() > 1e-6),
                "{name} has no gradient"
            );
            checked.push(name.to_string());
        }
        println!(
            "frozen {frozen}: {} gradients, largest difference {worst:.1e}",
            checked.len()
        );
        let of = |part: &str| checked.iter().filter(|n| n.starts_with(part)).count();
        // An update has two factors in each of the 3 layers.
        for t in ["q", "k", "v", "o"] {
            assert_eq!(of(&format!("{t}_lora_")), 6, "{t}");
        }
        let own = ["router_w", "gate_w", "up_w", "down_w"].map(of);
        assert_eq!(own, if frozen { [0; 4] } else { [3; 4] });
        assert_eq!(checked.len() == 24, frozen);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
