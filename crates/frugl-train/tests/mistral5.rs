//! The text model of Mistral 5 that `frugl new` writes a program for, checked against
//! the class of Hugging Face transformers on a small one: 5 layers with 3 streams, 4 of
//! them with a gated delta product of 3 steps and one with attention, of which 2 have
//! experts, 2 an MLP and one nothing after the mixer.
//!
//! `mistral5_reference.py` writes `mistral5_golden.json` with what transformers computes
//! for the model of `mistral5_params.json`. The weights come from a formula that the
//! script and this test share. The test writes them under Mistral's own names.

use crate::common::{numbers, tensors, value};
use crate::small::{dir, logits_match, step_matches};
use crate::table;
use crate::table::{Raw, f32s};
use frugl_train::json::Json;
use frugl_train::{Batch, Lora, NewOptions, Saved, Trainer, Tune, hf_program};
use std::path::Path;

const CONFIG: &str = include_str!("mistral5_params.json");
const GOLDEN: &str = include_str!("mistral5_golden.json");

/// The program of the model. With b1 = 0, AdamW's first moment after one step is the
/// gradient.
fn program(lora: Option<Lora>) -> frugl_front::Module {
    let o = NewOptions {
        batch: 2,
        context: 11,
        file: "mistral5.frugl".into(),
        sharded: true,
        lora,
        tune: Tune::Text,
    };
    let src = hf_program(CONFIG.as_bytes(), &o).unwrap();
    let src = src.replace("AdamW(lr = 1e-3)", "AdamW(lr = 1e-3, b1 = 0.0)");
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "mistral5.frugl", &src)))
}

/// The bytes of a matrix in MXFP4 and of its powers of two, as `mxfp4` of the script.
fn mxfp4(name: &str, rows: usize, cols: usize) -> [Vec<u8>; 2] {
    let first: usize = name.bytes().map(usize::from).sum();
    let code = |i: usize| ((i * 5 + i / cols + first) % 16) as u8;
    let codes = (0..rows * cols / 2).map(|i| code(2 * i) | code(2 * i + 1) << 4);
    let powers = (0..rows).flat_map(|r| (0..cols / 32).map(move |b| 127 - 6 + ((r + b) % 3) as u8));
    [codes.collect(), powers.collect()]
}

/// Writes the model's file to `dir`, with tensors of the parts that frugl leaves out, and
/// reads its params from there.
fn model(dir: &Path) -> (Trainer, Vec<Saved>) {
    let m = program(None);
    let mut file: Vec<Raw> = Vec::new();
    for (param, from) in &m.train.as_ref().unwrap().tensors {
        let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
        let (names, shape) = tensors(from, &p.ty.shape);
        let n: usize = shape.iter().product();
        for name in names {
            if name.contains(".experts.") {
                let (rows, cols) = (shape[0], shape[1]);
                let [codes, powers] = mxfp4(&name, rows, cols);
                file.push((name.clone(), "U8", vec![rows, cols / 2], codes));
                file.push((format!("{name}_scale"), "U8", vec![rows, cols / 32], powers));
                continue;
            }
            file.push(f32s(&name, &shape, (0..n).map(|i| value(&name, i))));
        }
    }
    for other in [
        "layers.3.attention.indexer.wk.weight",
        "layers.3.attention.wo.qscale_weight",
        "vision_encoder.ln_pre.weight",
        "mtp_layers.0.norm.weight",
    ] {
        file.push(f32s(other, &[2], [0.0; 2]));
    }
    let path = dir.join("consolidated.safetensors");
    table::write(&path, &file);
    let t = Trainer::for_model(&m, dir, None).unwrap();
    let params = t.load_from(&path).unwrap();
    (t, params)
}

fn batch(golden: &Json) -> Batch {
    let idx = numbers(golden.get("idx").unwrap());
    Batch {
        tgt: (0..idx.len()).map(|i| ((i * 5 + 1) % 64) as f64).collect(),
        idx,
        mask: None,
        adv: None,
    }
}

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("mistral5-logits");
    let (t, params) = model(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    logits_match(&t, params, &batch(&golden), &golden);
}

#[test]
fn a_lora_step_matches_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = dir("mistral5-lora");
    let (_, params) = model(&dir);
    let lora = Lora::new(2, Lora::targets("q,k,v,o").unwrap());
    let m = program(Some(lora));
    step_matches(&m, true, &dir, &params, &batch(&golden), &golden, None);
    std::fs::remove_dir_all(&dir).unwrap();
}
