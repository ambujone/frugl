//! Model files with the matrices rounded to q8 or q4, as a step stores them.
//!
//! `frugl download MODEL --weights q4` rounds each file of a model as soon as it
//! is there and deletes the original, so a disk needs room for the rounded
//! model and one file. Each matrix keeps its name and becomes a U8 tensor whose
//! rows hold blocks one after another: the codes of [`QBLOCK`] values and then
//! their bf16 scale, 34 bytes for q8 and 18 for q4. All other tensors stay as
//! they are. The metadata [`KEY`] names the dtype. A step that stores the matrix
//! in the same dtype gets the bits that it gets from the original.

use crate::hf::{full_names, keep_text};
use crate::json::{Json, quote};
use crate::native::in_parallel;
use crate::safetensors::{SafeTensors, TensorInfo, check_readable, write_header};
use crate::{NewOptions, Trainer, Tune, Weights, hf_program, io_message, write_file};
use frugl_interp::{dequantize, quantize_into};
use frugl_ir::{DType, QBLOCK};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;

/// The metadata of a rounded file that names the dtype of its matrices.
pub(crate) const KEY: &str = "frugl.weights";

/// The bytes of a block of `dtype` in a file.
pub(crate) fn block_bytes(dtype: DType) -> usize {
    dtype.bytes(QBLOCK) as usize
}

/// Rounds the files of one model.
pub struct Rounder {
    dtype: DType,
    /// The shape of each tensor that the program of the model stores in
    /// `dtype`, by its name.
    rounded: HashMap<String, Vec<usize>>,
    /// Every tensor that the program reads.
    names: HashSet<String>,
    /// Whether those are the names of a whole multimodal model.
    multimodal: bool,
}

impl Rounder {
    /// Rounds the model with this config.json to `weights`, q8 or q4. Its
    /// weights are in several files if it is `sharded`.
    pub fn new(config: &[u8], sharded: bool, weights: Weights) -> Result<Rounder, String> {
        let json = Json::parse(config)?;
        let text = json.get("text_config");
        for of in [Some(&json), text].into_iter().flatten() {
            if ["quantization_config", "quantization"]
                .iter()
                .any(|k| !matches!(of.get(k), None | Some(Json::Null)))
            {
                return Err(
                    "its weights are rounded already. Use the original model that it was made \
                     from, or leave out --weights"
                        .into(),
                );
            }
        }
        if crate::hf::is_mistral5(&json) {
            return Err(
                "its experts are released in 4 bits, which are the smallest that frugl has for \
                 them. Leave out --weights"
                    .into(),
            );
        }
        let new = NewOptions {
            batch: 1,
            context: 1,
            file: "chat.frugl".into(),
            sharded,
            lora: None,
            tune: Tune::Text,
        };
        let source = hf_program(config, &new)?;
        let module = frugl_front::compile(&source).map_err(|e| format!("{e:?}"))?;
        let t = Trainer::for_plan(&module, Weights::F32)?;
        let own = t.own_tensors();
        let dtypes = weights.dtypes(&[&t.fwd]);
        let rounded = (own.iter().zip(&dtypes))
            .filter(|(_, d)| d.is_quantized())
            .flat_map(|((names, shape), _)| names.iter().map(|n| (n.clone(), shape.clone())))
            .collect();
        Ok(Rounder {
            dtype: weights.dtype(),
            rounded,
            names: own.into_iter().flat_map(|t| t.0).collect(),
            multimodal: t.names_multimodal(),
        })
    }

    /// Whether the tensor `name` of `shape` is rounded. The LM head that some
    /// files keep next to the embedding it is tied to is no tensor of the
    /// program, and has to stay a copy of the embedding.
    fn rounds(&self, name: &str, shape: &[usize]) -> bool {
        match self.rounded.get(name) {
            Some(own) => own == shape,
            None => {
                name.ends_with("lm_head.weight")
                    && !self.names.contains(name)
                    && self.rounded.values().any(|own| own == shape)
            }
        }
    }

    /// Writes the model file `from` to `to` with its matrices rounded.
    pub fn file(&self, from: &Path, to: &Path) -> Result<(), String> {
        let error = |e: String| format!("{}: {e}", from.display());
        let mut st = SafeTensors::stored(from).map_err(error)?;
        // The program has other names for some tensors than the file. Where
        // the bytes of a tensor start tells which one it is.
        let mut named = st.tensors.clone();
        full_names(&mut named, &self.names);
        if !self.multimodal {
            keep_text(&mut named);
        }
        let named: HashMap<u64, String> = (named.into_iter())
            .filter(|t| t.file_bytes() > 0)
            .map(|t| (st.place(&t).1, t.name))
            .collect();
        let per = block_bytes(self.dtype);
        let mut heads = Vec::with_capacity(st.tensors.len());
        for t in &st.tensors {
            let rounds = (named.get(&st.place(t).1)).is_some_and(|n| self.rounds(n, &t.shape));
            let mut head = (t.name.clone(), t.dtype.clone(), t.shape.clone());
            if rounds {
                check_readable(t).map_err(error)?;
                head.1 = "U8".into();
                if let Some(last) = head.2.last_mut() {
                    *last = *last / QBLOCK * per;
                }
            }
            heads.push((rounds, head));
        }
        let mut meta = std::mem::take(&mut st.metadata);
        meta.retain(|m| m.0 != KEY);
        meta.push((KEY.into(), self.dtype.to_string()));
        let tensors: Vec<TensorInfo> = st.tensors.clone();
        write_file(to, |w| {
            let io = |e: std::io::Error| format!("{}: {}", to.display(), io_message(&e));
            write_header(w, &meta, heads.iter().map(|h| &h.1)).map_err(io)?;
            for (t, (rounds, _)) in tensors.iter().zip(&heads) {
                if *rounds {
                    self.blocks(&st, t, |b| w.write_all(b).map_err(io))
                        .map_err(|e| format!("{}: {e}", quote(&t.name)))?;
                    continue;
                }
                let mut failed = Ok(());
                st.read_bytes(t, |b| {
                    if failed.is_ok() {
                        failed = w.write_all(b).map_err(io);
                    }
                })
                .map_err(error)?;
                failed?;
            }
            Ok(())
        })
    }

    /// Passes the blocks of `t` to `out`, in order. Every core rounds some.
    fn blocks(
        &self,
        st: &SafeTensors<std::fs::File>,
        t: &TensorInfo,
        mut out: impl FnMut(&[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        /// The values that one thread reads and rounds at once.
        const PART: usize = 1 << 18;
        let (n, per) = (t.shape.iter().product::<usize>(), block_bytes(self.dtype));
        let codes = self.dtype.code_bytes(QBLOCK) as usize;
        let step = 16 * PART;
        let mut buf = vec![0; step.min(n) / QBLOCK * per];
        for from in (0..n).step_by(step) {
            let to = n.min(from + step);
            let buf = &mut buf[..(to - from) / QBLOCK * per];
            let failed = Mutex::new(None);
            let parts = (from..to)
                .step_by(PART)
                .zip(buf.chunks_mut(PART / QBLOCK * per));
            in_parallel(parts, |(at, out)| {
                match st.read_across(std::slice::from_ref(t), at..to.min(at + PART)) {
                    Ok(x) => {
                        let x = x.as_chunks::<QBLOCK>().0;
                        for (x, b) in x.iter().zip(out.chunks_exact_mut(per)) {
                            let (c, s) = b.split_at_mut(codes);
                            quantize_into(self.dtype, x, c, s);
                            little_endian(s);
                        }
                    }
                    Err(e) => *failed.lock().unwrap() = Some(e),
                }
            });
            if let Some(e) = failed.into_inner().unwrap() {
                return Err(e);
            }
            out(buf)?;
        }
        Ok(())
    }
}

/// The values of whole blocks of `dtype` as a file holds them.
pub(crate) fn values(dtype: DType, blocks: &[u8]) -> Vec<f32> {
    let (per, codes) = (block_bytes(dtype), dtype.code_bytes(QBLOCK) as usize);
    let n = blocks.len() / per;
    let mut bytes = Vec::with_capacity(blocks.len());
    (blocks.chunks_exact(per)).for_each(|b| bytes.extend_from_slice(&b[..codes]));
    (blocks.chunks_exact(per)).for_each(|b| bytes.extend_from_slice(&b[codes..]));
    little_endian(&mut bytes[n * codes..]);
    dequantize(dtype, &bytes, n * QBLOCK)
}

/// Turns bf16 values between the order of this computer and that of a file.
fn little_endian(scales: &mut [u8]) {
    if cfg!(target_endian = "big") {
        let scales = scales.as_chunks_mut::<2>().0;
        scales.iter_mut().for_each(|s| s.reverse());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{Out, write_as};
    use frugl_interp::quantize;
    use std::borrow::Cow;

    /// The config.json of a small Qwen3.
    fn config(more: &str) -> String {
        format!(
            r#"{{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 64,
            "intermediate_size": 96, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 32, "num_hidden_layers": 2, "rms_norm_eps": 1e-06, "rope_theta": 10000,
            "vocab_size": 300, "hidden_act": "silu", "max_position_embeddings": 64{more}}}"#
        )
    }

    /// Values of many sizes, each a bf16 value.
    fn numbers(n: usize, seed: usize) -> Vec<f32> {
        let x = (0..n).map(|i| {
            let k = (i * 7919 + seed * 104_729) % 65_521;
            (k as f32 / 32_760.0 - 1.0) * [0.02, 0.3, 1e-4][i / 50 % 3]
        });
        x.map(|x| f32::from_bits(x.to_bits() & 0xffff_0000))
            .collect()
    }

    /// Every matrix of a rounded model gives a step the bits that the original
    /// gives, over two files and with a copy of the embedding as LM head. All
    /// other tensors stay the same.
    #[test]
    fn a_rounded_model_stores_the_same_bits() {
        let dir = std::env::temp_dir().join(format!("frugl-rounded-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (weights, prefix) in [
            (Weights::Q4, ""),
            (Weights::Q8, ""),
            (Weights::Q4, "model.language_model."),
        ] {
            let config = config(r#", "tie_word_embeddings": true"#);
            let r = Rounder::new(config.as_bytes(), true, weights).unwrap();
            let embedding = "model.embed_tokens.weight";
            assert_eq!(r.rounded[embedding], [300, 64]);
            // All matrices of the two layers and the embedding.
            assert_eq!(r.rounded.len(), 2 * 7 + 1);
            let mut own: Vec<_> = r.rounded.clone().into_iter().collect();
            own.push(("model.norm.weight".into(), vec![64]));
            own.sort();
            let name = |n: &str| match (prefix, n.strip_prefix("model.")) {
                ("", _) | (_, None) => n.to_string(),
                (_, Some(rest)) => format!("{prefix}{rest}"),
            };
            let data = |i: usize, n: &str, shape: &[usize]| {
                let i = if n == "lm_head.weight" { 0 } else { i };
                numbers(shape.iter().product(), i)
            };
            let at = own.iter().position(|t| t.0 == embedding).unwrap();
            own.swap(0, at);
            own.push(("lm_head.weight".into(), vec![300, 64]));
            own.push(("model.visual.patch.weight".into(), vec![3, 64]));
            let halves = [&own[..9], &own[9..]];
            let mut map = Vec::new();
            for (k, half) in halves.iter().enumerate() {
                let out: Vec<Out> = (half.iter().enumerate())
                    .map(|(i, (n, shape))| Out {
                        name: name(n),
                        shape: shape.clone(),
                        data: Box::new(move || Ok(Cow::Owned(data(9 * k + i, n, shape)))),
                    })
                    .collect();
                let file = format!("model-{k}.safetensors");
                write_file(&dir.join("whole"), |w| {
                    write_as(w, &[("format", "pt")], DType::BF16, &out).map_err(|e| e.to_string())
                })
                .unwrap();
                r.file(&dir.join("whole"), &dir.join(&file)).unwrap();
                map.extend(
                    half.iter()
                        .map(|t| format!("\"{}\": \"{file}\"", name(&t.0))),
                );
            }
            let index = dir.join("model.safetensors.index.json");
            let text = format!(r#"{{"weight_map": {{{}}}}}"#, map.join(", "));
            std::fs::write(&index, text).unwrap();
            let mut st = SafeTensors::open_index(&index).unwrap();
            assert_eq!(st.meta("format"), Some("pt"));
            for (i, (n, shape)) in own.iter().enumerate() {
                let t = st.get(&name(n)).unwrap().clone();
                assert_eq!(&t.shape, shape, "{n}");
                let (got, want) = (st.read(&t).unwrap(), data(i, n, shape));
                let matrix = r.rounded.contains_key(n) || n == "lm_head.weight";
                assert_eq!(t.packed.is_some(), matrix, "{n}");
                if !matrix {
                    assert_eq!(got, want, "{n}");
                    continue;
                }
                let d = weights.dtype();
                assert_eq!(t.file_bytes(), d.bytes(want.len()), "{n}");
                assert!(quantize(d, &got) == quantize(d, &want), "{n}");
                let part = 70..got.len().min(1000);
                assert_eq!(st.read_range(&t, part.clone()).unwrap(), got[part], "{n}");
            }
            let [a, b] = [embedding, "lm_head.weight"].map(|n| st.get(&name(n)).unwrap().clone());
            assert!(st.same_bytes(&a, &b).unwrap());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_model_that_is_rounded_already_is_refused() {
        let config = config(r#", "quantization_config": {"quant_method": "fp8"}"#);
        let e = Rounder::new(config.as_bytes(), false, Weights::Q4).err();
        assert!(e.unwrap().contains("rounded already"));
        let config = include_bytes!("../tests/mistral5_params.json");
        let e = Rounder::new(config, true, Weights::Q4).err().unwrap();
        assert!(e.contains("Leave out --weights"), "{e}");
    }
}
