//! Qwen 4: a Qwen 3.5 with experts, with streams in place of the norms, sparse
//! attention and the embeddings of n-grams. Their table stays in the file, and
//! the numbers of its hash are in the metadata.

use super::qwen35moe::{Mixture, shared_wants};
use super::*;

/// What a Qwen 4 has that a Qwen 3.5 with experts has not.
struct Extra {
    hidden: usize,
    /// The streams of a token and the channels inside their gates.
    streams: usize,
    rank: usize,
    /// The heads that score blocks of tokens, their channels, the tokens that a
    /// token reads and those of a block.
    heads: usize,
    head: usize,
    budget: u64,
    block: u64,
    /// The layer that adds the embeddings of the n-grams and the tokens that its
    /// convolution reads.
    layer: usize,
    conv: usize,
    /// The hashes of each length of n-gram and the values of a row of the table.
    hashes: u64,
    row: usize,
    /// The token after which the n-grams start anew.
    eos: u64,
}

impl Extra {
    fn read(f: &Fields, full: &[bool]) -> Result<Extra, String> {
        let layers = f.h.list(&f.key("ple.layers"))?;
        let layer = match layers {
            [one] => one.as_u64().filter(|&l| l < full.len() as u64),
            _ => None,
        };
        let layer = layer.ok_or_else(|| {
            format!(
                "`{}` is not one of its layers, and frugl trains a Qwen 4 with n-grams in one layer",
                f.key("ple.layers")
            )
        })? as usize;
        if f.n("ple.ngram_size")? != 3 {
            return Err(format!("`{}` is not 3", f.key("ple.ngram_size")));
        }
        let hashes = f.n("ple.heads_per_ngram")?;
        for (key, n) in [
            ("ple.layer_multipliers", 3),
            ("ple.head_vocab_sizes", hashes.saturating_mul(2)),
            ("ple.head_offsets", hashes.saturating_mul(2)),
        ] {
            if f.h.list(&f.key(key))?.len() as u64 != n {
                return Err(format!("`{}` does not have {n} numbers", f.key(key)));
            }
        }
        Ok(Extra {
            hidden: f.n("embedding_length")? as usize,
            streams: f.n("hyper_connection.count")? as usize,
            rank: f.n("hyper_connection.low_rank")? as usize,
            heads: f.n("attention.indexer.head_count")? as usize,
            head: f.n("attention.indexer.key_length")? as usize,
            budget: f.n("attention.indexer.top_k")?,
            block: block(f, full)?,
            layer,
            conv: f.n("ple.conv_kernel")? as usize,
            hashes,
            row: f.n("embedding_length_per_layer_input")? as usize,
            eos: f.h.count(&f.key("ple.eos_token_id"))?,
        })
    }

    /// The values that the n-grams of a token have.
    fn channels(&self) -> usize {
        2 * self.hashes as usize * self.row
    }

    fn config(&self) -> Vec<(&'static str, String)> {
        vec![
            ("output_gate_type", quote("sigmoid")),
            ("hc_count", self.streams.to_string()),
            ("hc_lowrank", self.rank.to_string()),
            ("indexer_n_heads", self.heads.to_string()),
            ("indexer_kv_heads", "1".into()),
            ("indexer_head_dim", self.head.to_string()),
            ("indexer_budget", self.budget.to_string()),
            ("indexer_compress_ratio", self.block.to_string()),
            // Hugging Face counts the layers from 1 here.
            ("ple_layer_ids", format!("[{}]", self.layer + 1)),
            ("ple_embed_dim", self.channels().to_string()),
            ("ple_conv_kernel_size", self.conv.to_string()),
            ("ngram_size", "3".into()),
            ("heads_per_ngram", self.hashes.to_string()),
            ("eos_token_id", self.eos.to_string()),
        ]
    }

    fn wants(&self, h: &Head, full: &[bool]) -> Result<Vec<Want>, String> {
        let (d, s, r) = (self.hidden, self.streams * self.hidden, self.rank);
        let one = |gguf: String, hf: String, shape: &[usize], change: Change| Want {
            gguf,
            shape: shape.to_vec(),
            f32: false,
            parts: vec![Piece {
                hf,
                shape: shape.to_vec(),
                change,
            }],
        };
        let plain = |gguf, hf, shape: &[usize]| one(gguf, hf, shape, Change::default());
        let norm = |gguf, hf, n| one(gguf, hf, &[n], Change::value(Other::PlusOne));
        let end = "model.hyper_connection_mixer";
        let mut wants = vec![
            norm(
                "output_hc_norm.weight".into(),
                format!("{end}.hc_norm.weight"),
                s,
            ),
            plain(
                "output_hc_down.weight".into(),
                format!("{end}.input_mix_weight_down.weight"),
                &[r, s],
            ),
            plain(
                "output_hc_up.weight".into(),
                format!("{end}.input_mix_weight_up.weight"),
                &[s, r],
            ),
        ];
        for (l, &full) in full.iter().enumerate() {
            for (part, hf) in [("attn", "attn"), ("ffn", "mlp")] {
                let hf = |w: &str| format!("model.layers.{l}.{hf}_hyper_connection.{w}.weight");
                let gguf = |w: &str| format!("blk.{l}.hc_{part}_{w}.weight");
                let piece = |w: &str, rows| Piece {
                    hf: hf(w),
                    shape: vec![rows, s],
                    change: Change::default(),
                };
                wants.extend([
                    norm(gguf("norm"), hf("hc_norm"), s),
                    plain(gguf("up"), hf("input_mix_weight_up"), &[s, r]),
                    Want {
                        gguf: gguf("down_inject"),
                        shape: vec![r + self.streams, s],
                        f32: false,
                        parts: vec![
                            piece("input_mix_weight_down", r),
                            piece("block_inject_weight", self.streams),
                        ],
                    },
                ]);
            }
            if !full {
                continue;
            }
            let hf = |w: &str| format!("model.layers.{l}.self_attn.indexer.{w}.weight");
            let gguf = |w: &str| format!("blk.{l}.indexer.{w}.weight");
            let (heads, n) = (self.heads, self.head);
            let name = gguf("q_proj");
            // Before memory for a name of each head is taken.
            if h.tensor(&name)?.shape.first() != Some(&heads.saturating_mul(n)) {
                return Err(format!("`{name}` does not have the rows of {heads} heads"));
            }
            // Hugging Face has both as one matrix, which reading its heads makes.
            let head = |k: usize| Piece {
                hf: hf(&format!("index_qk_proj.{k}")),
                shape: vec![n, d],
                change: Change::default(),
            };
            wants.extend([
                Want {
                    gguf: name,
                    shape: vec![heads * n, d],
                    f32: false,
                    parts: (0..heads).map(head).collect(),
                },
                Want {
                    gguf: gguf("k_proj"),
                    shape: vec![n, d],
                    f32: false,
                    parts: vec![head(heads)],
                },
                norm(gguf("q_norm"), hf("q_layernorm"), n),
                norm(gguf("k_norm"), hf("k_layernorm"), n),
            ]);
        }
        let hf = |w: &str| format!("model.layers.{}.ple.{w}.weight", self.layer);
        let gguf = |w: &str| format!("blk.{}.ple_{w}.weight", self.layer);
        let mut conv = plain(gguf("conv1d"), hf("conv1d"), &[s, 1, self.conv]);
        // llama.cpp has no axis of 1.
        conv.shape.remove(1);
        let table = "per_layer_token_embd.weight";
        let rows = h.tensor(table).map_err(|e| {
            format!(
                "{e}, its table of n-gram embeddings. Some put it into a file of its own: take one \
                 that has it"
            )
        })?;
        let rows = rows.shape[0];
        wants.extend([
            conv,
            plain(gguf("key"), hf("key_proj"), &[s, self.channels()]),
            plain(gguf("value"), hf("value_proj"), &[d, self.channels()]),
            norm(gguf("norm_key"), hf("norm_key"), s),
            norm(gguf("norm_query"), hf("norm_query"), s),
            norm(gguf("norm_conv"), hf("norm_conv"), s),
            plain(
                table.into(),
                hf("ple_embedding.ngram_embedding.shard_0"),
                &[rows, self.row],
            ),
        ]);
        Ok(wants)
    }
}

/// The tokens of a block of the sparse attention, one number for all layers
/// with full attention.
fn block(f: &Fields, full: &[bool]) -> Result<u64, String> {
    let key = f.key("attention.compress_ratios");
    let ratios: Option<Vec<u64>> = match f.h.get(&key)? {
        Json::Arr(list) => (full.iter().enumerate())
            .filter(|(_, full)| **full)
            .map(|(l, _)| list.get(l)?.as_u64())
            .collect(),
        one => one.as_u64().map(|n| vec![n]),
    };
    match ratios.as_deref() {
        Some([first, rest @ ..]) if *first > 1 && rest.iter().all(|r| r == first) => Ok(*first),
        _ => Err(format!(
            "`{key}` does not have one number above 1 for all layers with full attention"
        )),
    }
}

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    // The token in the place of a picture, which a text has not.
    f.knows(&["ple.image_token_id"]);
    let full = qwen35::full_layers(&f)?;
    let (m, x) = (Mixture::read(&f)?, Extra::read(&f, &full)?);
    let mut c = qwen35::config(&f, "Qwen4MoeForCausalLM", "qwen4_moe_text")?;
    // The end of a chat is in the tokenizer's config, and this one is of the n-grams.
    c.retain(|(name, _)| *name != "eos_token_id");
    c.extend(m.config());
    c.extend(x.config());
    let config = object(&c);
    let mut wants = shared_wants(&config)?;
    // The gates of the streams have the norms.
    let norms = [".attn_norm.", ".post_attention_norm.", "output_norm."];
    wants.retain(|w| !norms.iter().any(|n| w.gguf.contains(n)));
    wants.extend(m.wants(&f)?);
    wants.extend(x.wants(h, &full)?);
    Ok(Family { config, wants })
}

/// The numbers of the hash of the n-grams, which Hugging Face's file has as
/// tensors: their names and values, or nothing for a model without n-grams.
pub(in super::super) fn hash(h: &Head) -> Vec<(String, String)> {
    [
        ("layer_multipliers", "layer_multipliers"),
        ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
        ("ngram_heads_offsets", "head_offsets"),
    ]
    .into_iter()
    .filter_map(|(hf, gguf)| {
        let list = h.get(&format!("{}.ple.{gguf}", h.arch())).ok()?;
        Some((format!("ple_embedding.{hf}"), list.tojson()))
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::super::qwen35moe::tests::{Meta, Shapes, meta, tensor, tensors};
    use super::super::tests::reads;
    use super::*;

    /// The model of [`meta`] with 2 streams, whose first layer adds n-grams.
    fn small() -> (Meta, Shapes) {
        let mut meta = meta();
        for (key, n) in [
            ("hyper_connection.count", 2),
            ("hyper_connection.low_rank", 8),
            ("attention.indexer.head_count", 2),
            ("attention.indexer.key_length", 32),
            ("attention.indexer.top_k", 8),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 1),
            ("ple.conv_kernel", 4),
            ("ple.eos_token_id", 0),
            ("embedding_length_per_layer_input", 32),
        ] {
            meta.push((key, Value::U32(n)));
        }
        for (key, list) in [
            ("attention.compress_ratios", vec![0, 4]),
            ("ple.layers", vec![0]),
            ("ple.layer_multipliers", vec![1001, 77, 12345]),
            ("ple.head_vocab_sizes", vec![5, 7]),
            ("ple.head_offsets", vec![0, 5]),
        ] {
            meta.push((key, Value::I32s(list)));
        }
        let mut all = tensors();
        all.extend([
            tensor("output_hc_norm.weight", &[64]),
            tensor("output_hc_down.weight", &[8, 64]),
            tensor("output_hc_up.weight", &[64, 8]),
            tensor("per_layer_token_embd.weight", &[12, 32]),
            tensor("blk.0.ple_key.weight", &[64, 64]),
            tensor("blk.0.ple_value.weight", &[32, 64]),
            tensor("blk.0.ple_conv1d.weight", &[64, 4]),
            tensor("blk.0.ple_norm_key.weight", &[64]),
            tensor("blk.0.ple_norm_query.weight", &[64]),
            tensor("blk.0.ple_norm_conv.weight", &[64]),
            tensor("blk.1.indexer.q_proj.weight", &[64, 32]),
            tensor("blk.1.indexer.k_proj.weight", &[32, 32]),
            tensor("blk.1.indexer.q_norm.weight", &[32]),
            tensor("blk.1.indexer.k_norm.weight", &[32]),
        ]);
        for l in 0..2 {
            for part in ["attn", "ffn"] {
                for (name, shape) in [
                    ("norm", &[64][..]),
                    ("up", &[64, 8]),
                    ("down_inject", &[10, 64]),
                ] {
                    all.push(tensor(&format!("blk.{l}.hc_{part}_{name}.weight"), shape));
                }
            }
        }
        (meta, all)
    }

    #[test]
    fn a_qwen_4_is_read_with_its_streams_and_n_grams() {
        let (meta, mut all) = small();
        let (src, config) = reads("qwen4exp", "qwen4", meta, &all);
        assert!(src.contains("grams = P, eos = EOS"));
        let number = |name: &str| config.get(name).and_then(Json::as_u64);
        // The end of a chat is another token than that of the n-grams.
        assert_eq!(number("eos_token_id"), Some(0));
        assert_eq!(number("ple_embed_dim"), Some(64));
        assert_eq!(number("indexer_compress_ratio"), Some(4));
        assert_eq!(config.get("ple_layer_ids").unwrap().tojson(), "[1]");
        // Older files have each matrix of the streams apart.
        for part in ["attn", "ffn"] {
            for l in 0..2 {
                all.retain(|t| t.0 != format!("blk.{l}.hc_{part}_down_inject.weight"));
                for (name, rows) in [("down", 8), ("inject", 2)] {
                    let name = format!("blk.{l}.hc_{part}_{name}.weight");
                    all.push(tensor(&name, &[rows, 64]));
                }
            }
        }
        reads("qwen4exp", "qwen4", small().0, &all);
    }

    #[test]
    fn one_size_of_a_block_of_tokens_is_needed() {
        for (list, want) in [
            (vec![0, 4, 4], Some(4)),
            (vec![0, 4, 8], None),
            (vec![0, 0, 0], None),
            (vec![0, 4], None),
        ] {
            let list = list.iter().map(|n: &u32| Json::Num(n.to_string()));
            let meta = [
                ("general.architecture", Json::Str("qwen4exp".into())),
                (
                    "qwen4exp.attention.compress_ratios",
                    Json::Arr(list.collect()),
                ),
            ];
            let h = Head {
                meta: meta.map(|(k, v)| (k.to_string(), v)).into(),
                tensors: HashMap::new(),
                floats: HashMap::new(),
                asked: Default::default(),
            };
            let got = block(&Fields::new(&h), &[false, true, true]);
            assert_eq!(got.clone().ok(), want);
            assert!(got.is_ok() || got.unwrap_err().contains("compress_ratios` does not"));
        }
    }

    /// The table is in blocks and the numbers of its hash are metadata.
    #[test]
    fn the_n_grams_are_read_from_the_file() {
        let (meta, all) = small();
        let row = |r: u64| (0..32).map(move |i| ((i + r) % 32) as f32 * 0.25 - 4.0);
        let text = |s: &str| Value::Str(s.into());
        let mut whole = vec![("general.architecture".to_string(), text("qwen4exp"))];
        whole.extend((meta.into_iter()).map(|(k, v)| (format!("qwen4exp.{k}"), v)));
        let tensors: Vec<Tensor> = (all.into_iter())
            .map(|(name, shape)| {
                let x: Vec<f32> = match &name[..] {
                    "per_layer_token_embd.weight" => (0..12).flat_map(row).collect(),
                    _ => vec![0.0; shape.iter().product()],
                };
                Tensor {
                    finest: Stored::Q5_0,
                    parts: vec![Part {
                        from: String::new(),
                        rows: shape[0],
                        change: Change::default(),
                        values: Box::new(move || Ok(x.clone().into())),
                        learned: None,
                    }],
                    name,
                    shape,
                }
            })
            .collect();
        let path = std::env::temp_dir().join(format!("frugl-grams-{}.gguf", std::process::id()));
        let places = write(&mut std::fs::File::create(&path).unwrap(), &whole, &tensors).unwrap();
        let at = tensors.iter().position(|t| t.name.starts_with("per_layer"));
        assert_eq!(places[at.unwrap()].0, Stored::Q5_0);
        let table = crate::grams::Table::open(&path, 64, 0).unwrap();
        // Token 0 ends a text, so the one before it is not in the n-grams after it.
        let got = table.batch(&[3.0, 9.0, 0.0, 7.0], 1).unwrap();
        let mut want = Vec::new();
        for [a, b, c] in [[3, 0, 0], [9, 3, 0], [0, 9, 3], [7, 0, 0]] {
            let pair = (a * 1001) ^ (b * 77);
            want.extend(row(pair % 5));
            want.extend(row((pair ^ (c * 12345)) % 7 + 5));
        }
        assert_eq!(got, want);
        std::fs::remove_file(&path).unwrap();
    }
}
