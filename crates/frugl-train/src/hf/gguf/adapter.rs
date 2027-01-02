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

use super::families;
use super::import::{Whole, placed};
use super::*;
use crate::quantized::ROWS;

/// One LoRA update: the matrix `name` of Hugging Face's file becomes
/// `w + scale * b @ a`.
pub(crate) struct Added {
    pub name: String,
    /// `[rank, in]`
    pub a: Vec<f32>,
    /// `[out, rank]`
    pub b: Vec<f32>,
    pub rank: usize,
    pub scale: f64,
}

/// The rows of one update that a tensor of the file has.
struct Rows<'a> {
    /// The first of them in the tensor and in the update, and their number.
    to: usize,
    from: usize,
    count: usize,
    change: &'a Change,
    update: &'a Added,
}

/// The number of layers in the names of tensors.
pub(crate) fn layers<'a>(names: impl Iterator<Item = &'a str>) -> usize {
    let layer = |name: &str| -> Option<usize> {
        let (_, rest) = name.split_once("layers.")?;
        rest.split('.').next()?.parse().ok()
    };
    names.filter_map(layer).max().map_or(0, |l| l + 1)
}

/// Writes `updates` as the adapter `path`, in f16, for the GGUF file `base` of the
/// model that they were trained on, which has `depth` layers. Only the header of
/// that file is read.
pub(crate) fn write_adapter(
    path: &Path,
    base: &Path,
    updates: &[Added],
    depth: usize,
) -> Result<(), String> {
    let err = |e: String| format!("{}: {e}", base.display());
    let other = "Give --base the GGUF file of the model that it was trained on";
    let h = Whole::open(base)?.head;
    let model = families::read(&h).map_err(err)?;
    let names = model.wants.iter().flat_map(|w| &w.parts).map(|p| &p.hf[..]);
    let own = layers(names);
    if own != depth {
        return Err(err(format!(
            "it has {own} layers and the LoRA is for a model with {depth}. {other}"
        )));
    }
    let first = updates.first().ok_or("there is no LoRA update to write")?;
    // llama.cpp takes an alpha of 0 for a scale of 1.
    let alpha = match (first.scale * first.rank as f64) as f32 {
        0.0 => 1.0,
        alpha => alpha,
    };
    let of: HashMap<&str, &Added> = updates.iter().map(|u| (&u.name[..], u)).collect();
    // How many rows of each update have a place.
    let mut placed_rows: HashMap<&str, usize> = HashMap::new();
    let mut tensors = Vec::new();
    for w in model.wants {
        // Some files have the rows of one matrix in several places.
        let source = |p: &Piece| {
            let (name, k) = p.hf.split_once(ROWS).unwrap_or((&p.hf, "0"));
            let k: usize = k.parse().ok()?;
            Some((*of.get(name)?, k * p.shape[0]))
        };
        if !w.parts.iter().any(|p| source(p).is_some()) {
            continue;
        }
        if w.shape.len() > 2 || w.parts.iter().any(|p| p.change.turned.is_some()) {
            return Err(format!(
                "frugl writes no LoRA file for `{}`, which holds a matrix for each expert or its \
                 columns as rows. Add --merge-lora to write the whole model",
                w.gguf
            ));
        }
        let parts = placed(&h, w);
        for parts in parts.chunk_by(|p, q| p.gguf == q.gguf) {
            let (name, shape) = (&parts[0].gguf, &parts[0].whole);
            let (rows, cols) = (shape[0], shape[1]);
            let mut own: Vec<Rows> = Vec::new();
            for p in parts {
                let Some((update, from)) = source(&p.piece) else {
                    continue;
                };
                let count = p.piece.shape[0];
                let size = [update.b.len() / update.rank, update.a.len() / update.rank];
                let split = p.piece.hf.contains(ROWS) && from + count <= size[0];
                if p.piece.shape[1] != size[1] || !split && count != size[0] {
                    return Err(err(format!(
                        "`{name}` has {:?} for `{}`, and LoRA changes one of {size:?}. {other}",
                        p.piece.shape, update.name
                    )));
                }
                *placed_rows.entry(&update.name).or_default() += count;
                own.push(Rows {
                    to: p.before / cols,
                    from,
                    count,
                    change: &p.piece.change,
                    update,
                });
            }
            if own.is_empty() {
                continue;
            }
            if h.tensor(name).map_err(err)?.shape != *shape {
                return Err(err(format!("`{name}` is not of the shape {shape:?}")));
            }
            // Rows of one update share its ranks.
            let own: Vec<&[Rows]> = own
                .chunk_by(|x, y| std::ptr::eq(x.update, y.update))
                .collect();
            let rank: usize = own.iter().map(|rows| rows[0].update.rank).sum();
            let (mut a, mut b) = (Vec::with_capacity(rank * cols), vec![0.0; rows * rank]);
            let mut before = 0;
            for part in own {
                let u = part[0].update;
                match &part[0].change.cols {
                    Some(order) => a.extend(order.apply_cols(&u.a)),
                    None => a.extend(&u.a),
                }
                // What llama.cpp does not multiply by itself.
                let by = u.scale * rank as f64 / f64::from(alpha);
                for r in part {
                    let from = &u.b[r.from * u.rank..][..r.count * u.rank];
                    let from: Cow<[f32]> = match &r.change.rows {
                        Some(order) => order.apply(from).into(),
                        None => from.into(),
                    };
                    let to = b.chunks_mut(rank).skip(r.to);
                    for (to, from) in to.zip(from.chunks(u.rank)) {
                        let to = &mut to[before..][..u.rank];
                        for (t, &x) in to.iter_mut().zip(from) {
                            *t = (f64::from(x) * by) as f32;
                        }
                    }
                }
                before += u.rank;
            }
            for (side, shape, x) in [("a", [rank, cols], a), ("b", [rows, rank], b)] {
                tensors.push(Tensor {
                    name: format!("{name}.lora_{side}"),
                    shape: shape.to_vec(),
                    finest: Stored::F16,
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
    let whole = |u: &&Added| placed_rows.get(&u.name[..]) == Some(&(u.b.len() / u.rank));
    if let Some(u) = updates.iter().find(|u| !whole(u)) {
        return Err(err(format!(
            "it has no `{}`, which LoRA changes. {other}",
            u.name
        )));
    }
    let text = |key: &str, value: &str| (key.to_string(), Value::Str(value.into()));
    let meta = [
        text("general.architecture", h.arch()),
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
        write_gguf(
            &path("base"),
            &dir,
            &hf_tensors(&list),
            Weights::F32,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
        let mut updates = Vec::new();
        for &(name, rank, scale) in on {
            let name = format!("model.layers.{name}.weight");
            let (_, shape, w) = list.iter_mut().find(|t| t.0 == name).unwrap();
            let a = values(rank * shape[1], &mut seed);
            let b = values(shape[0] * rank, &mut seed);
            crate::lora::merge(w, &a, &b, shape[1], scale);
            updates.push(Added {
                name,
                a,
                b,
                rank,
                scale,
            });
        }
        write_gguf(
            &path("whole"),
            &dir,
            &hf_tensors(&list),
            Weights::F32,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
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
            write_adapter(
                &path("lora"),
                &path(base),
                &updates,
                layers(updates.iter().map(|u| &u.name[..])),
            )
            .unwrap();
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
                    let (a, b) = (Stored::F16.values(&a.3), Stored::F16.values(&b.3));
                    crate::lora::merge(&mut w, &a, &b, axes[0] as usize, scale);
                    names.push(name.clone());
                }
                // The file has the update in f16 and it is about 1 here.
                let near = |(x, y): (&f32, &f32)| (x - y).abs() < 3e-3;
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
        // Without the RoPE of Llama 3, whose numbers no such small model has.
        let (config, _) = LLAMA.split_once(",\n        \"rope_scaling\"").unwrap();
        let [(names, alpha), _] = adds_up("lora-llama", &format!("{config}}}"), &on);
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
        let (c, _) = metadata(&dir, false).unwrap();
        let list: Vec<_> = (wants(&c).into_iter())
            .flat_map(|w| w.parts)
            .map(|p| {
                let n = p.shape.iter().product();
                (p.hf, p.shape, vec![0.0; n])
            })
            .collect();
        let base = dir.join("base");
        write_gguf(
            &base,
            &dir,
            &hf_tensors(&list),
            Weights::F16,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
        let err_at = |depth: usize, name: &str, out: usize| {
            let u = Added {
                name: format!("model.layers.0.{name}.weight"),
                a: vec![1.0; 32],
                b: vec![1.0; out],
                rank: 1,
                scale: 1.0,
            };
            write_adapter(&dir.join("lora"), &base, &[u], depth).unwrap_err()
        };
        let err = |name: &str, out: usize| err_at(2, name, out);
        let e = err_at(3, "mlp.up_proj", 64);
        assert!(
            e.contains("it has 2 layers and the LoRA is for a model with 3"),
            "{e}"
        );
        let e = err("mlp.up_proj", 65);
        assert!(
            e.contains("`blk.0.ffn_up.weight` has [64, 32]") && e.contains("one of [65, 32]"),
            "{e}"
        );
        let e = err("mlp.other", 64);
        assert!(
            e.contains("base: it has no `model.layers.0.mlp.other.weight`"),
            "{e}"
        );
        std::fs::write(&base, "no model").unwrap();
        let e = err("mlp.up_proj", 64);
        assert!(e.contains("it is not a GGUF file"), "{e}");
        assert!(!dir.join("lora").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
