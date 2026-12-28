//! A LoRA adapter as a GGUF file, which llama.cpp adds to a model with
//! `--lora`.
//!
//! For each matrix of the base file that LoRA changes it has two tensors,
//! named after that matrix: `NAME.lora_a` is `[r, in]` and `NAME.lora_b` is
//! `[out, r]`. llama.cpp adds `alpha / r * b @ a`, with one `alpha` for the
//! file and `r` from the tensor. [`wants`] says where the base file has its
//! rows and columns in another order. `b` has the rows and `a` the columns.
//!
//! The Gated DeltaNet of a Qwen 3.5 has two matrices as one in newer files. The
//! update of that one has the ranks of both: the rows of each part in `b` are
//! zero in the ranks of the other.

use super::import::{placed, shapes};
use super::*;

/// One LoRA update: the matrix `name` of Hugging Face's file becomes
/// `w + scale * b @ a`.
pub(crate) struct Adapted {
    pub name: String,
    /// `[rank, in]`
    pub a: Vec<f32>,
    /// `[out, rank]`
    pub b: Vec<f32>,
    pub rank: usize,
    pub scale: f64,
}

/// Writes `updates` of the model in the folder `dir` as the adapter `path`, in
/// f32. It fits the GGUF file `base` of that model. Without one it fits any, and
/// fails if files of the model differ in the names of a matrix that LoRA
/// changes.
pub(crate) fn write_adapter(
    path: &Path,
    dir: &Path,
    base: Option<&Path>,
    updates: &[Adapted],
) -> Result<(), String> {
    let (c, _) = metadata(dir, false)?;
    let arch = c.kind.arch();
    let file = match base {
        Some(base) => {
            let (meta, shapes) = shapes(base)?;
            let own = meta.get("general.architecture").and_then(Json::as_str);
            if own != Some(arch) {
                return Err(format!(
                    "{} is a model of the kind `{}` and the adapter is for one of `{arch}`. Give \
                     --base the GGUF file of the model that it was trained on",
                    base.display(),
                    own.unwrap_or_default()
                ));
            }
            Some((base, shapes))
        }
        None => None,
    };
    let there = |name: &str| file.as_ref().is_none_or(|(_, s)| s.contains_key(name));
    let first = updates.first().ok_or("there is no LoRA update to write")?;
    // llama.cpp takes an alpha of 0 for a scale of 1.
    let alpha = match (first.scale * first.rank as f64) as f32 {
        0.0 => 1.0,
        alpha => alpha,
    };
    let mut left: HashMap<&str, &Adapted> = updates.iter().map(|u| (&u.name[..], u)).collect();
    let mut tensors = Vec::new();
    for w in wants(&c) {
        let changed = w.parts.iter().any(|p| left.contains_key(&p.hf[..]));
        if !changed {
            continue;
        }
        if w.shape.len() > 2 {
            return Err(format!(
                "frugl writes no adapter for the experts of a mixture, and LoRA changes `{}`. Add \
                 --merge-lora to write the whole model",
                w.gguf
            ));
        }
        if w.parts.len() > 1 && file.is_none() {
            return Err(format!(
                "GGUF files of a {} differ in the names of what LoRA changes here: some have \
                 `{}` and others have it as two tensors. Name the file that you will run the \
                 adapter on with --base MODEL.gguf",
                c.kind.name(),
                w.gguf
            ));
        }
        let parts = placed(&there, w);
        for parts in parts.chunk_by(|p, q| p.gguf == q.gguf) {
            let (name, shape) = (&parts[0].gguf, &parts[0].whole);
            let (rows, cols) = (shape[0], shape[1]);
            // Each part that has an update, with its first row.
            let mut own = Vec::new();
            for p in parts {
                let Some(u) = left.remove(&p.piece.hf[..]) else {
                    continue;
                };
                let size = [u.b.len() / u.rank, u.a.len() / u.rank];
                if p.piece.shape != size {
                    return Err(format!(
                        "the update of `{}` is {size:?}, and the config gives it {:?}",
                        u.name, p.piece.shape
                    ));
                }
                own.push((p.before / cols, &p.piece.change, u));
            }
            if own.is_empty() {
                continue;
            }
            if let Some((base, shapes)) = &file
                && shapes.get(name) != Some(shape)
            {
                return Err(format!(
                    "{} has no `{name}` of the shape {shape:?}, which LoRA changes. Give --base \
                     the GGUF file of the model that it was trained on, in one part",
                    base.display()
                ));
            }
            let rank: usize = own.iter().map(|(_, _, u)| u.rank).sum();
            let (mut a, mut b) = (Vec::with_capacity(rank * cols), vec![0.0; rows * rank]);
            let mut before = 0;
            for (row, change, u) in own {
                a.extend(match &change.cols {
                    Some(order) => order.apply_cols(&u.a),
                    None => u.a.clone(),
                });
                let from = match &change.rows {
                    Some(order) => order.apply(&u.b),
                    None => u.b.clone(),
                };
                // What llama.cpp does not multiply by itself.
                let by = u.scale * rank as f64 / f64::from(alpha);
                let to = b.chunks_mut(rank).skip(row);
                for (to, from) in to.zip(from.chunks(u.rank)) {
                    let to = &mut to[before..][..u.rank];
                    (to.iter_mut().zip(from)).for_each(|(t, &x)| *t = (f64::from(x) * by) as f32);
                }
                before += u.rank;
            }
            for (side, shape, x) in [("a", [rank, cols], a), ("b", [rows, rank], b)] {
                tensors.push(Tensor {
                    name: format!("{name}.lora_{side}"),
                    shape: shape.to_vec(),
                    finest: Stored::F32,
                    parts: vec![Part {
                        from: String::new(),
                        rows: shape[0],
                        change: Change::default(),
                        values: Box::new(move || Ok(x.clone().into())),
                        learned: None,
                    }],
                });
            }
        }
    }
    if let Some(name) = left.keys().min() {
        return Err(format!(
            "`{name}` is not a tensor of a {} model with this config",
            c.kind.name()
        ));
    }
    let text = |key: &str, value: &str| (key.to_string(), Value::Str(value.into()));
    let meta = [
        text("general.architecture", arch),
        text("general.type", "adapter"),
        text("adapter.type", "lora"),
        ("adapter.lora.alpha".into(), Value::F32(alpha)),
    ];
    write_file(path, |w| {
        write(w, &meta, &tensors)
            .map(|_| ())
            .map_err(|e| format!("{}: {}", path.display(), io_message(&e)))
    })
}

#[cfg(test)]
mod tests {
    use super::super::tests::{LLAMA, f32s, hf_tensors, model_dir, parse, tensor};
    use super::*;

    /// Each key head has two value heads, so their order in the file is another.
    const QWEN3_5: &str = r#"{"architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text", "hidden_size": 32, "intermediate_size": 64,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
        "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
            "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]},
        "tie_word_embeddings": true, "vocab_size": 7}"#;

    /// Values that follow no order.
    fn values(n: usize, seed: &mut u32) -> Vec<f32> {
        let mut next = |_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        (0..n).map(&mut next).collect()
    }

    /// Writes the model of `config` with and without LoRA on the matrices `on`,
    /// each with its rank and scale, and checks that the file without it plus the adapter
    /// is the file with it. Also for a base file with two tensors in place of one.
    /// Gives the names in the adapter and its alpha for both.
    fn adds_up(dir: &str, config: &str, on: &[(&str, usize, f64)]) -> [(Vec<String>, f32); 2] {
        let dir = model_dir(dir, config);
        let (c, _) = metadata(&dir, false).unwrap();
        let mut seed = 1;
        let mut list: Vec<(String, Vec<usize>, Vec<f32>)> = (wants(&c).into_iter())
            .flat_map(|w| w.parts)
            .map(|p| {
                let n = p.shape.iter().product();
                (p.hf, p.shape, values(n, &mut seed))
            })
            .collect();
        let path = |name: &str| dir.join(name);
        write_gguf(&path("base"), &dir, &hf_tensors(&list), Weights::F32, None).unwrap();
        let mut updates = Vec::new();
        for &(name, rank, scale) in on {
            let name = format!("model.layers.{name}.weight");
            let (_, shape, w) = list.iter_mut().find(|t| t.0 == name).unwrap();
            let a = values(rank * shape[1], &mut seed);
            let b = values(shape[0] * rank, &mut seed);
            crate::lora::merge(w, &a, &b, shape[1], scale);
            updates.push(Adapted {
                name,
                a,
                b,
                rank,
                scale,
            });
        }
        write_gguf(&path("whole"), &dir, &hf_tensors(&list), Weights::F32, None).unwrap();
        let read = |name: &str| parse(&std::fs::read(path(name)).unwrap());
        // As files from before November 2026.
        let two = |from: &str, to: &str| {
            let f = read(from);
            let mut out = Vec::new();
            for (name, axes, _, x) in &f.tensors {
                let (x, cols) = (f32s(x), axes[0] as usize);
                let shape: Vec<usize> = axes.iter().rev().map(|&n| n as usize).collect();
                let (names, rows) = match name.trim_start_matches("blk.0.") {
                    "attn_qkv_gate.weight" => (["attn_qkv", "attn_gate"], 64),
                    "ssm_beta_alpha.weight" => (["ssm_beta", "ssm_alpha"], 4),
                    _ => {
                        out.push(tensor(name, &shape, Stored::F32, x));
                        continue;
                    }
                };
                let (one, two) = x.split_at(rows * cols);
                for (name, x) in names.into_iter().zip([one, two]) {
                    let (name, shape) = (format!("blk.0.{name}.weight"), [x.len() / cols, cols]);
                    out.push(tensor(&name, &shape, Stored::F32, x.to_vec()));
                }
            }
            let mut file = std::fs::File::create(path(to)).unwrap();
            write(&mut file, &f.meta, &out).unwrap();
        };
        two("base", "base2");
        two("whole", "whole2");
        let both = [("base", "whole"), ("base2", "whole2")].map(|(base, whole)| {
            write_adapter(&path("lora"), &dir, Some(&path(base)), &updates).unwrap();
            let (base, whole, lora) = (read(base), read(whole), read("lora"));
            let Value::F32(alpha) = *lora.get("adapter.lora.alpha") else {
                panic!("alpha is no f32");
            };
            let mut names = Vec::new();
            for ((name, axes, _, w), (_, _, _, want)) in base.tensors.iter().zip(&whole.tensors) {
                let part = |side: &str| {
                    let name = format!("{name}.lora_{side}");
                    lora.tensors.iter().find(|t| t.0 == name)
                };
                let (mut w, want) = (f32s(w), f32s(want));
                if let (Some(a), Some(b)) = (part("a"), part("b")) {
                    let rank = b.1[0];
                    assert_eq!(
                        (&a.1[..], &b.1[..]),
                        (&[axes[0], rank][..], &[rank, axes[1]][..])
                    );
                    assert_ne!(w, want, "{name}");
                    let scale = f64::from(alpha) / rank as f64;
                    crate::lora::merge(&mut w, &f32s(&a.3), &f32s(&b.3), axes[0] as usize, scale);
                    names.push(name.clone());
                }
                let near = |(x, y): (&f32, &f32)| (x - y).abs() < 1e-6;
                assert!(w.iter().zip(&want).all(near), "{name}");
            }
            assert_eq!(lora.tensors.len(), 2 * names.len());
            (names, alpha)
        });
        std::fs::remove_dir_all(&dir).unwrap();
        both
    }

    #[test]
    fn an_adapter_has_the_order_of_a_llama() {
        let on = [
            ("0.self_attn.q_proj", 2, 2.0),
            ("0.self_attn.k_proj", 2, 2.0),
            ("0.mlp.down_proj", 2, 2.0),
        ];
        let [(names, alpha), _] = adds_up("lora-llama", LLAMA, &on);
        let want = ["attn_q", "attn_k", "ffn_down"].map(|n| format!("blk.0.{n}.weight"));
        assert_eq!((&names[..], alpha), (&want[..], 4.0));
    }

    /// Both parts of one matrix have LoRA, with another rank and scale each, and one
    /// part of another.
    #[test]
    fn an_adapter_fits_both_kinds_of_a_qwen3_5() {
        let on = [
            ("0.linear_attn.in_proj_qkv", 2, 2.0),
            ("0.linear_attn.in_proj_z", 3, 0.5),
            ("0.linear_attn.in_proj_a", 1, 1.5),
            ("0.linear_attn.out_proj", 2, 2.0),
            ("1.self_attn.q_proj", 2, 2.0),
        ];
        let [(one, _), (two, _)] = adds_up("lora-qwen3_5", QWEN3_5, &on);
        let of = |names: &[String]| {
            let mut names: Vec<_> = (names.iter())
                .map(|n| n[4..].strip_suffix(".weight").unwrap().to_string())
                .collect();
            names.sort();
            names.join(" ")
        };
        assert_eq!(
            of(&one),
            "0.attn_qkv_gate 0.ssm_beta_alpha 0.ssm_out 1.attn_q"
        );
        assert_eq!(
            of(&two),
            "0.attn_gate 0.attn_qkv 0.ssm_alpha 0.ssm_out 1.attn_q"
        );
    }

    #[test]
    fn an_adapter_that_fits_no_file_is_refused() {
        let dir = model_dir("lora-refused", QWEN3_5);
        let err = |name: &str, out: usize, base: Option<&Path>| {
            let u = Adapted {
                name: format!("model.layers.0.{name}.weight"),
                a: vec![1.0; 32],
                b: vec![1.0; out],
                rank: 1,
                scale: 1.0,
            };
            write_adapter(&dir.join("lora"), &dir, base, &[u]).unwrap_err()
        };
        let e = err("linear_attn.in_proj_z", 32, None);
        assert!(e.contains("with --base MODEL.gguf"), "{e}");
        let e = err("mlp.up_proj", 65, None);
        assert!(
            e.contains("is [65, 32], and the config gives it [64, 32]"),
            "{e}"
        );
        let e = err("mlp.other", 64, None);
        assert!(
            e.ends_with("is not a tensor of a Qwen 3.5 model with this config"),
            "{e}"
        );
        let base = dir.join("base");
        for (arch, want) in [
            (
                "llama",
                "is a model of the kind `llama` and the adapter is for one of `qwen35`",
            ),
            (
                "qwen35",
                "has no `blk.0.ffn_up.weight` of the shape [64, 32]",
            ),
        ] {
            let meta = [("general.architecture".to_string(), Value::Str(arch.into()))];
            write(&mut std::fs::File::create(&base).unwrap(), &meta, &[]).unwrap();
            let e = err("mlp.up_proj", 64, Some(&base));
            assert!(e.contains(want), "{e}");
        }
        assert!(!dir.join("lora").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
