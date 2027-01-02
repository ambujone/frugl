//! The basis of ternary matrices in a GGUF file.
//!
//! The matrices of PrismML's Ternary Bonsai have the values 0 and one size with
//! either sign in each 128 values of a row, and they stand for others: `W * D * H`
//! with a diagonal `D` of signs and a symmetric orthogonal `H`, the Hadamard
//! matrix in blocks along the diagonal. So `W * x` is that matrix times
//! `H * D * x`, and the rows of the embedding come back as `D * H * z`. The
//! file has the signs in its metadata. The program computes both products
//! with the params `signs_*` and `hadamard`, which it reads from a file of their own.

use super::import::{Head, Placed};
use super::*;
use crate::safetensors::Out;

/// How the names of the metadata about the basis start.
pub(super) const KEYS: &str = "prism.hadamard.";

/// The name of a field of the metadata about the basis.
fn key(name: &str) -> String {
    format!("{KEYS}{name}")
}

/// Whether the matrices of the file with the head `h` are in another basis.
pub(super) fn turned(h: &Head) -> bool {
    h.meta.contains_key(&key("version"))
}

/// The matrices that read their input as it is, by the end of their names.
const PLAIN: [&str; 3] = ["in_proj_a.weight", "in_proj_b.weight", "conv1d.weight"];

/// The basis that the matrices of a file are in.
pub(super) struct Basis {
    /// The rows of the Hadamard matrix.
    pub block: usize,
    /// The signs for each number of columns.
    signs: Vec<(usize, Vec<f32>)>,
    /// Whether the outputs of the Gated DeltaNets have their columns in the
    /// order of Hugging Face's file.
    grouped: bool,
}

impl Basis {
    /// The one that the metadata of `h` gives, if any.
    pub fn read(h: &Head) -> Result<Option<Basis>, String> {
        if !turned(h) {
            return Ok(None);
        }
        for (name, known) in [
            ("transform", "normalized-sylvester-walsh-hadamard"),
            ("axis", "input-last-dimension"),
            ("sign_mode", "explicit"),
        ] {
            let name = key(name);
            let is = h.get(&name)?.as_str().unwrap_or_default();
            if is != known {
                return Err(format!("`{name}` is `{is}`, and frugl reads `{known}`"));
            }
        }
        let version = h.count(&key("version"))?;
        if !matches!(version, 1 | 2) {
            return Err(format!(
                "`{}` is {version}, and frugl reads 1 and 2",
                key("version")
            ));
        }
        let block = h.count(&key("block_size"))? as usize;
        if !block.is_power_of_two() || !(128..=4096).contains(&block) {
            return Err(format!(
                "`{}` is {block}, not a power of two from 128 to 4096",
                key("block_size")
            ));
        }
        // An output of its own is one of the matrices.
        let tied = !h.tensors.contains_key("output.weight");
        if h.get(&key("tied_output"))
            .is_ok_and(|x| *x != Json::Bool(tied))
        {
            return Err(format!("`{}` does not fit its tensors", key("tied_output")));
        }
        // The ternary tensors are those in this basis. `cols` checks which the program needs.
        let list = |name: &str| -> Result<HashSet<&str>, String> {
            (h.list(&key(name))?.iter())
                .map(|x| {
                    (x.as_str()).ok_or_else(|| format!("`{}` holds {x:?}, not a name", key(name)))
                })
                .collect()
        };
        let (mut turned, back) = (list("weight_names")?, list("inverse_weight_names")?);
        turned.extend(&back);
        for (name, t) in &h.tensors {
            if t.kind.ternary() != turned.contains(&name[..]) {
                return Err(format!(
                    "`{name}` is {} and the names of the matrices in another basis {} it",
                    t.kind.name(),
                    if t.kind.ternary() { "lack" } else { "have" }
                ));
            }
        }
        if back != HashSet::from(["token_embd.weight"]) {
            let name = key("inverse_weight_names");
            return Err(format!("`{name}` is not `token_embd.weight` alone"));
        }
        // What is no number is no sign and no width.
        let mut values =
            (h.list(&key("sign_values"))?.iter()).map(|x| x.as_f64().map_or(0.0, |x| x as f32));
        let signs: Vec<(usize, Vec<f32>)> = (h.list(&key("sign_widths"))?.iter())
            .map(|n| n.as_u64().map_or(0, |n| n as usize))
            .map(|n| (n, values.by_ref().take(n).collect()))
            .collect();
        let mut seen = HashSet::new();
        let mut whole = |(n, s): &(usize, Vec<f32>)| {
            let signs = s.len() == *n && s.iter().all(|x| x.abs() == 1.0);
            signs && *n > 0 && n.is_multiple_of(block) && seen.insert(*n)
        };
        if values.next().is_some() || !signs.iter().all(&mut whole) {
            let name = key("sign_values");
            return Err(format!(
                "`{name}` is not a sign for each column of `sign_widths`"
            ));
        }
        let grouped = match h.get(&key("gdn_v_grouped")) {
            Err(_) => false,
            Ok(Json::Bool(is)) => *is,
            Ok(_) => return Err(format!("`{}` is not true or false", key("gdn_v_grouped"))),
        };
        Ok(Some(Basis {
            block,
            signs,
            grouped,
        }))
    }

    /// The order of the columns of the tensor `p`, stored as `kind`, if it is another.
    /// Fails if the program turns what the tensor reads and the file has it in the
    /// plain basis, or the other way round.
    pub fn cols(&self, p: &Placed, kind: Stored) -> Result<Option<Order>, String> {
        let (name, is) = (&p.gguf, kind.name());
        let plain = PLAIN.iter().any(|n| p.piece.hf.ends_with(n));
        let turned = p.whole.len() > 1 && !plain;
        let cols = &p.piece.change.cols;
        match (kind.ternary(), turned) {
            (false, true) => Err(format!(
                "`{name}` is {is}, and frugl reads it as ternary in another basis"
            )),
            (true, false) => Err(format!(
                "`{name}` is {is}, and frugl does not read it in another basis"
            )),
            (true, true) if cols.is_some() && !self.grouped => Err(format!(
                "`{name}` has its columns in the order of llama.cpp, in which its blocks do not \
                 stay ternary"
            )),
            (true, true) => {
                let n = p.whole[p.whole.len() - 1];
                match self.signs.iter().any(|s| s.0 == n) {
                    true => Ok(None),
                    false => Err(format!(
                        "`{name}` has {n} columns, and `{}` has no signs for them",
                        key("sign_widths")
                    )),
                }
            }
            (false, false) => Ok(cols.clone()),
        }
    }

    /// The Hadamard matrix, whose rows have a length of 1.
    fn matrix(&self) -> Vec<f32> {
        let size = (1.0 / (self.block as f64).sqrt()) as f32;
        let sign = |i: usize, j: usize| match (i & j).count_ones() % 2 {
            0 => size,
            _ => -size,
        };
        (0..self.block)
            .flat_map(|i| (0..self.block).map(move |j| sign(i, j)))
            .collect()
    }

    /// The names of the params that the program computes with, and a safetensors file
    /// with their values.
    pub fn file(&self) -> Result<(Vec<String>, Vec<u8>), String> {
        let mut outs = vec![Out {
            name: "hadamard.matrix".into(),
            shape: vec![self.block; 2],
            data: Box::new(|| Ok(self.matrix().into())),
        }];
        outs.extend(self.signs.iter().map(|(n, signs)| Out {
            name: format!("hadamard.signs_{n}"),
            shape: vec![*n],
            data: Box::new(|| Ok(signs.into())),
        }));
        let mut bytes = Vec::new();
        crate::safetensors::write(&mut bytes, &[("format", "pt")], &outs)
            .map_err(|e| io_message(&e))?;
        Ok((outs.into_iter().map(|t| t.name).collect(), bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::super::adapter::{Added, write_adapter};
    use super::super::import::{Info, import_gguf, placed};
    use super::super::tests::{f32s, hf_tensors, model_dir, parse, tensor};
    use super::*;
    use crate::hf::{Lora, NewOptions, Tune, hf_program};
    use crate::safetensors::SafeTensors;

    /// Each key head has two value heads, so llama.cpp has their columns in another
    /// order.
    const CONFIG: &str = r#"{"architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text", "hidden_size": 128, "intermediate_size": 256,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
        "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 32,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
            "partial_rotary_factor": 0.5, "mrope_section": [6, 5, 5]},
        "tie_word_embeddings": true, "vocab_size": 7}"#;

    /// The matrices that are in the plain basis, by the end of their names here.
    const STAY: [&str; 3] = ["ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight"];

    /// The blocks of `kind` with the ternary values `x`, whose 128 values of a block
    /// share a scale.
    fn blocks(kind: Stored, x: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for x in x.chunks(128) {
            let size = x.iter().fold(0f32, |m, x| m.max(x.abs()));
            let scale = to_f16(size).to_le_bytes();
            let c: Vec<u8> = x.iter().map(|x| (x / size + 1.0) as u8).collect();
            let pack = |c: &[u8]| -> Vec<u8> {
                let byte = |c: &[u8]| (0..4).fold(0, |b, i| b | c[i] << (2 * i));
                c.chunks(4).map(byte).collect()
            };
            match kind {
                Stored::Ptq1_0 => {
                    for (at, run, digits) in [(0, 16usize, 5), (80, 8, 5), (120usize, 2, 4)] {
                        for i in 0..run {
                            let digit = |d: usize| match d < digits {
                                true => u32::from(c[at + d * run + i]),
                                false => 0,
                            };
                            let v = (0..5).fold(0, |v, d| 3 * v + digit(d));
                            // The least fraction of 256 that is not below v / 243.
                            out.push((v * 256).div_ceil(243) as u8);
                        }
                    }
                    out.extend(scale);
                }
                kind => (c.chunks(kind.block()))
                    .for_each(|c| out.extend(scale.into_iter().chain(pack(c)))),
            }
        }
        out
    }

    /// The program reads the matrices of a file where they are, in each of the three
    /// layouts, and the basis from a file next to them.
    #[test]
    fn a_ternary_file_is_read_as_it_is() {
        let dir = model_dir("ternary", CONFIG);
        let of = model(&Json::parse(CONFIG.as_bytes()).unwrap()).unwrap();
        let list: Vec<(String, Vec<usize>, Vec<f32>)> = (wants(&of).into_iter())
            .flat_map(|w| w.parts)
            .map(|p| {
                let (n, k) = (p.shape.iter().product(), p.hf.len());
                let code = |i: usize| ((i * 7919 / 5 + k) % 3) as f32 - 1.0;
                let x = (0..n).map(|i| code(i) * (1 + i / 128 % 5) as f32 / 64.0);
                (p.hf, p.shape, x.collect())
            })
            .collect();
        let file = dir.join("model.gguf");
        write_gguf(
            &file,
            &dir,
            &hf_tensors(&list),
            Weights::F32,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
        let plain = parse(&std::fs::read(&file).unwrap());
        for (n, kind) in [Stored::Q2_0, Stored::Pq2_0, Stored::Ptq1_0]
            .into_iter()
            .enumerate()
        {
            let (mut tensors, mut places, mut data) = (Vec::new(), Vec::new(), Vec::new());
            let mut names = Vec::new();
            for (name, axes, _, bytes) in &plain.tensors {
                let shape: Vec<usize> = axes.iter().rev().map(|&n| n as usize).collect();
                let whole = |w: &&(String, Vec<usize>, Vec<f32>)| {
                    w.0.ends_with("linear_attn.out_proj.weight")
                };
                // Its columns are in the order of Hugging Face.
                let x = match name.ends_with("ssm_out.weight") {
                    true => list.iter().find(whole).unwrap().2.clone(),
                    false => f32s(bytes),
                };
                let turned = shape.len() == 2 && !STAY.iter().any(|p| name.ends_with(p));
                // Newer files have both of these in one tensor.
                let turned = turned && !name.contains("beta_alpha");
                let (kind, bytes) = match turned {
                    true => (kind, blocks(kind, &x)),
                    false => (Stored::F32, bytes.clone()),
                };
                if turned && name != "token_embd.weight" {
                    names.push(name.clone());
                }
                tensors.push(tensor(name, &shape, kind, Vec::new()));
                places.push((kind, data.len() as u64));
                data.extend(bytes);
                data.resize(padded(data.len()), 0);
            }
            let str = |s: &str| Value::Str(s.into());
            let signs = |n: usize| (0..n as i32).map(|i| 1 - i * i % 3 % 2 * 2);
            let mut meta: Vec<(String, Value)> = (plain.meta.iter())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            for (name, value) in [
                ("version", Value::U32(1)),
                ("transform", str("normalized-sylvester-walsh-hadamard")),
                ("axis", str("input-last-dimension")),
                ("sign_mode", str("explicit")),
                ("block_size", Value::U32(128)),
                ("weight_names", Value::Strs(names)),
                (
                    "inverse_weight_names",
                    Value::Strs(vec!["token_embd.weight".into()]),
                ),
                ("sign_widths", Value::I32s(vec![128, 256])),
                (
                    "sign_values",
                    Value::I32s(signs(128).chain(signs(256)).collect()),
                ),
                ("gdn_v_grouped", Value::Bool(true)),
            ] {
                meta.push((key(name), value));
            }
            let save = |name: &str, meta: &[(String, Value)]| {
                let start = header(meta, &tensors, &places).len() as u64;
                let places: Vec<_> = places.iter().map(|p| (p.0, start + p.1)).collect();
                let path = dir.join(name);
                std::fs::write(
                    &path,
                    [header(meta, &tensors, &places), data.clone()].concat(),
                )
                .unwrap();
                path
            };
            let file = save("ternary.gguf", &meta);
            let back = dir.join(format!("back{n}"));
            std::fs::create_dir(&back).unwrap();
            import_gguf(&file, &back).unwrap();
            let index = back.join("model.safetensors.index.json");
            let mut st = SafeTensors::open_index(&index).unwrap();
            for (name, shape, x) in &list {
                let t = st.get(name).unwrap().clone();
                assert_eq!((&t.shape, &st.read(&t).unwrap()), (shape, x), "{name}");
            }
            for n in [128, 256] {
                let t = st.get(&format!("hadamard.signs_{n}")).unwrap().clone();
                let want: Vec<f32> = signs(n).map(|s| s as f32).collect();
                assert_eq!(st.read(&t).unwrap(), want);
            }
            let config = std::fs::read(back.join("config.json")).unwrap();
            let o = NewOptions {
                batch: 1,
                context: 8,
                file: "model.frugl".into(),
                sharded: true,
                lora: Some(Lora::new(2, Lora::targets("all").unwrap())),
                tune: Tune::Text,
            };
            let m = frugl_front::compile(&hf_program(&config, &o).unwrap()).unwrap();
            assert_eq!(Weights::of(&m), Weights::Ternary);
            let t = crate::Trainer::for_model(&m, &back, None).unwrap();
            let missing = t.missing_params(&t.open_from(&index).unwrap());
            assert!(missing.iter().all(|p| p.contains("_lora_")), "{missing:?}");

            // LoRA reads the input as it is, so the matrices do not take it up and
            // the adapter is that of a plain file.
            let updates = crate::lora::updates(&t.fwd).unwrap();
            let on = |u: &crate::lora::Update| (&t.fwd.params[u.w.param].name[..], u.basis);
            let on: Vec<_> = updates.iter().map(on).collect();
            assert!(on.len() == 12 && on.iter().all(|u| u.1), "{on:?}");
            let mut params = t.load_from(&index).unwrap();
            for p in (t.fwd.params.iter()).filter(|p| p.name.contains("_lora_")) {
                params.push(crate::Saved {
                    name: p.name.clone(),
                    shape: p.ty.shape.clone(),
                    data: vec![0.0; p.ty.elems()].into(),
                });
            }
            let e = t.write_merged(&params, &dir.join("merged.safetensors"), false);
            let e = e.err().unwrap();
            assert!(
                e.contains("is ternary and reads its input in another"),
                "{e}"
            );
            let (name, shape, _) = (list.iter())
                .find(|t| t.0.ends_with("linear_attn.out_proj.weight"))
                .unwrap();
            let [adapter, same] = [&file, &dir.join("model.gguf")].map(|base| {
                let update = Added {
                    name: name.clone(),
                    a: (0..shape[1]).map(|i| i as f32).collect(),
                    b: vec![1.0; shape[0]],
                    rank: 1,
                    scale: 1.0,
                };
                let path = dir.join("adapter.gguf");
                write_adapter(&path, base, &[update], 2).unwrap();
                std::fs::read(&path).unwrap()
            });
            assert!(adapter == same, "{name} has another adapter");

            let mut other = meta.clone();
            other.push((key("other"), Value::U32(1)));
            let e = import_gguf(&save("other.gguf", &other), &back).unwrap_err();
            assert!(e.contains("`prism.hadamard.other` changes"), "{e}");
            meta.retain(|m| m.0 != key("gdn_v_grouped"));
            let e = import_gguf(&save("other.gguf", &meta), &back).unwrap_err();
            assert!(
                e.contains("`blk.0.ssm_out.weight` has its columns in the order"),
                "{e}"
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_basis_that_frugl_does_not_know_is_refused() {
        let signs = vec!["1"; 256].join(", ");
        let meta = format!(
            r#"{{"version": 1, "transform": "normalized-sylvester-walsh-hadamard",
                "axis": "input-last-dimension", "sign_mode": "explicit", "block_size": 128,
                "weight_names": ["a"], "inverse_weight_names": ["token_embd.weight"],
                "sign_widths": [256], "sign_values": [{signs}], "tied_output": true}}"#
        );
        let read = |from: &str, to: &str| {
            assert!(meta.contains(from), "{from}");
            let Json::Obj(all) = Json::parse(meta.replacen(from, to, 1).as_bytes()).unwrap() else {
                panic!("no object");
            };
            let info = |kind| Info {
                shape: vec![1, 256],
                kind,
                start: 0,
                part: 0,
            };
            let h = Head {
                meta: (all.into_iter())
                    .map(|(k, v)| (format!("prism.hadamard.{k}"), v))
                    .collect(),
                tensors: HashMap::from([
                    ("a".to_string(), info(Stored::Q2_0)),
                    ("token_embd.weight".to_string(), info(Stored::Q2_0)),
                    ("b".to_string(), info(Stored::F32)),
                ]),
                floats: HashMap::new(),
                asked: Default::default(),
            };
            Basis::read(&h).map(|b| b.unwrap())
        };
        let b = read("1", "1").unwrap();
        let h = b.matrix();
        for (i, j) in [(0, 0), (3, 3), (3, 5), (127, 1)] {
            let dot: f32 = (0..128).map(|k| h[i * 128 + k] * h[k * 128 + j]).sum();
            assert!((dot - f32::from(i == j)).abs() < 1e-6, "{i} {j}: {dot}");
        }
        for (from, to, want) in [
            ("\"version\": 1", "\"version\": 3", "version` is 3"),
            ("explicit", "seeded", "sign_mode` is `seeded`"),
            ("128", "96", "block_size` is 96, not a power of two"),
            ("[\"a\"]", "[]", "`a` is Q2_0 and the names"),
            ("[\"a\"]", "[\"a\", \"b\"]", "`b` is F32 and the names"),
            ("[256]", "[384]", "not a sign for each column"),
            ("[1, 1", "[1, 0", "not a sign for each column"),
            ("[1, 1", "[\"\", 1, 1", "not a sign for each column"),
            ("[256]", "[256.9]", "not a sign for each column"),
            ("[256]", "[0, 256]", "not a sign for each column"),
            ("[256]", "[128, 128]", "not a sign for each column"),
            ("[\"a\"]", "[\"a\", 1]", "weight_names` holds"),
            (
                "\"tied",
                "\"gdn_v_grouped\": 1, \"tied",
                "gdn_v_grouped` is not true or false",
            ),
            ("true", "false", "tied_output` does not fit its tensors"),
        ] {
            let e = read(from, to).err().unwrap();
            assert!(e.contains(want), "{e}");
        }
    }

    /// The program turns all but three of its matrices, so a file where another one is
    /// plain, or where it lacks the signs, would give another model without an error.
    #[test]
    fn a_file_with_a_matrix_in_the_plain_basis_is_refused() {
        let of = model(&Json::parse(CONFIG.as_bytes()).unwrap()).unwrap();
        let h = Head {
            meta: HashMap::new(),
            tensors: HashMap::new(),
            floats: HashMap::new(),
            asked: Default::default(),
        };
        let basis = Basis {
            block: 128,
            signs: Vec::new(),
            grouped: true,
        };
        let mut turned = 0;
        for p in wants(&of).into_iter().flat_map(|w| placed(&h, w)) {
            let name = &p.gguf;
            let plain = p.whole.len() < 2 || STAY.iter().any(|n| name.ends_with(n));
            let [ternary, f32] = [Stored::Q2_0, Stored::F32].map(|kind| basis.cols(&p, kind));
            let (e, want) = match plain {
                true => (
                    ternary,
                    format!("`{name}` is Q2_0, and frugl does not read"),
                ),
                false => {
                    let e = ternary.err().unwrap();
                    assert!(e.contains("sign_widths` has no signs for them"), "{e}");
                    (
                        f32,
                        format!("`{name}` is F32, and frugl reads it as ternary"),
                    )
                }
            };
            let e = e.err().unwrap_or_default();
            assert!(e.contains(&want), "{name}: {e}");
            turned += usize::from(!plain);
        }
        assert_eq!(turned, 14);
    }
}
