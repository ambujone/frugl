//! The families that frugl reads from a GGUF file: for each the `config.json`
//! that its metadata stand for and where the file has each tensor.

use super::import::Head;
use super::*;

mod gemma3;
mod gemma4;
mod granite;
mod inkling2_loop;
mod lfm3;
mod llama;
mod minicpm5_moe;
mod muse_glimmer;
mod nanbeige;
mod nemochonk;
mod nemotron_h_moe;
mod olmo2;
mod qwen2;
mod qwen3;
mod qwen35;
mod qwen35moe;
mod qwen3moe;
pub(super) mod qwen4exp;
mod smollm3;

/// A model as Hugging Face has it, from the header of its GGUF file.
pub(super) struct Family {
    /// Its `config.json`.
    pub config: String,
    pub wants: Vec<Want>,
}

/// Reads the head of a file of one architecture.
type Reader = fn(&Head) -> Result<Family, String>;

/// The architectures, as `general.architecture` of a file names them.
const FAMILIES: [(&str, Reader); 19] = [
    ("gemma3", gemma3::read),
    ("gemma4", gemma4::read),
    ("granite", granite::read),
    ("inkling2_loop", inkling2_loop::read),
    ("lfm3", lfm3::read),
    ("llama", llama::read),
    ("minicpm5_moe", minicpm5_moe::read),
    ("muse-glimmer", muse_glimmer::read),
    ("nanbeige", nanbeige::read),
    ("nemochonk", nemochonk::read),
    ("nemotron_h_moe", nemotron_h_moe::read),
    ("olmo2", olmo2::read),
    ("qwen2", qwen2::read),
    ("qwen3", qwen3::read),
    ("qwen35", qwen35::read),
    ("qwen35moe", qwen35moe::read),
    ("qwen3moe", qwen3moe::read),
    ("qwen4exp", qwen4exp::read),
    ("smollm3", smollm3::read),
];

/// The architectures whose loss was never compared with llama.cpp on the weights
/// of a real model. frugl reads them in its tests and for a file with a LoRA and
/// refuses them elsewhere, as a wrong loss would train a wrong model.
const UNCHECKED: [&str; 2] = ["inkling2_loop", "nemochonk"];

/// Fails if the file with the head `h` is of an architecture in [`UNCHECKED`].
pub(super) fn checked(h: &Head) -> Result<(), String> {
    let arch = h.get("general.architecture")?.as_str().unwrap_or_default();
    match UNCHECKED.contains(&arch) {
        true => Err(format!(
            "it is a model of the kind `{arch}`, which frugl does not train from a GGUF file yet. \
             Give frugl new the model's id on Hugging Face in place of the file"
        )),
        false => Ok(()),
    }
}

/// The model of the file with the head `h`.
pub(super) fn read(h: &Head) -> Result<Family, String> {
    let arch = h.get("general.architecture")?.as_str().unwrap_or_default();
    match FAMILIES.iter().find(|f| f.0 == arch) {
        Some((_, read)) => {
            let model = read(h)?;
            all_read(h)?;
            Ok(model)
        }
        None => {
            let names: Vec<&str> = (FAMILIES.iter().map(|f| f.0))
                .filter(|name| !UNCHECKED.contains(name))
                .collect();
            Err(format!(
                "it is a model of the kind `{arch}`, and frugl trains a GGUF file only of {}. Give \
                 frugl new the model's id on Hugging Face in place of the file",
                names.join(", ")
            ))
        }
    }
}

/// What changes nothing in the model, whatever a file says.
const SAYS_NOTHING: [&str; 1] = ["vocab_size"];

/// Fails if the file has metadata of its architecture, of the basis of its matrices or
/// divisors of RoPE that no reader asked for, since llama.cpp could compute something else for them than the
/// program.
fn all_read(h: &Head) -> Result<(), String> {
    let start = format!("{}.", h.arch());
    let asked = h.asked.borrow();
    let mut left: Vec<String> = (h.meta.keys())
        .filter(|k| k.starts_with(&start) || k.starts_with(ternary::KEYS))
        .filter(|k| !asked.contains(*k))
        .filter(|k| !(k.strip_prefix(&start)).is_some_and(|k| SAYS_NOTHING.contains(&k)))
        .chain((h.floats.keys()).filter(|k| *k == ROPE_FREQS && !asked.contains(*k)))
        .map(|k| format!("`{k}`"))
        .collect();
    left.sort_unstable();
    match left.is_empty() {
        true => Ok(()),
        false => Err(format!(
            "frugl does not know what {} changes in this model. Give frugl new the model's id on \
             Hugging Face in place of the file",
            left.join(" or ")
        )),
    }
}

/// Whether the tensor `name` is of the file but not of the model that trains:
/// one of the layers that guess further tokens, or what llama.cpp computes from
/// the config.
pub(super) fn is_unused(h: &Head, name: &str) -> bool {
    let arch = h.arch();
    let layer = |name: &str| name.strip_prefix("blk.")?.split('.').next()?.parse().ok();
    let ahead = h
        .count(&format!("{arch}.nextn_predict_layers"))
        .unwrap_or(0);
    let layers = h.count(&format!("{arch}.block_count")).unwrap_or(0);
    let ahead = layers.saturating_sub(ahead)..layers;
    name == ROPE_FREQS
        || layer(name).is_some_and(|l: u64| ahead.contains(&l))
        || arch == "nemochonk" && nemochonk::left_out(name)
        || arch == "muse-glimmer" && muse_glimmer::NORMS.iter().any(|n| name.ends_with(n))
}

/// Whether the values of the tensor `name` say what a config does.
pub(super) fn says(name: &str) -> bool {
    name == ROPE_FREQS || muse_glimmer::NORMS.iter().any(|n| name.ends_with(n))
}

/// The tensor with what llama.cpp divides the frequencies of RoPE by.
pub(super) const ROPE_FREQS: &str = "rope_freqs.weight";

/// The part of the `head` channels of a head that RoPE turns with full attention.
/// The file divides the frequencies of the others by 1e30.
fn turned_part(h: &Head, head: u64) -> Result<f64, String> {
    let freqs = (h.freqs()).ok_or_else(|| format!("the file has no `{ROPE_FREQS}`"))?;
    let turned = freqs.iter().take_while(|&&f| f == 1.0).count();
    let rest = freqs[turned..].iter().all(|&f| f == 1e30);
    match rest && turned > 0 && freqs.len() as u64 * 2 == head {
        true => Ok(2.0 * turned as f64 / head as f64),
        false => Err(format!(
            "`{ROPE_FREQS}` scales RoPE in a way that frugl does not read"
        )),
    }
}

/// The family of a model that frugl writes to a GGUF file too, whose config is
/// `text`.
fn of_config(text: String) -> Result<Family, String> {
    let wants = wants(&model(&Json::parse(text.as_bytes())?)?);
    Ok(Family {
        config: text,
        wants,
    })
}

/// The family of the model `class` with the config `config`, whose tensors are
/// those of a Llama of these sizes, with the same rows.
fn as_llama(f: &Fields, config: String, class: &str) -> Result<Family, String> {
    f.rows_of_heads()?;
    let wants = of_config(config.replace(class, "LlamaForCausalLM"))?.wants;
    Ok(Family { config, wants })
}

/// The tensor `gguf` of the file, which Hugging Face's file has as `hf`.
fn same(h: &Head, gguf: String, hf: String) -> Result<Want, String> {
    changed(h, gguf, hf, Change::default())
}

/// As [`same`], with what `change` says that the file has otherwise.
fn changed(h: &Head, gguf: String, hf: String, change: Change) -> Result<Want, String> {
    let shape = &h.tensor(&gguf)?.shape;
    let mut want = want(gguf, hf, shape);
    want.parts[0].change = change;
    Ok(want)
}

/// The tensor `gguf`, which Hugging Face's file has as `hf`, of `shape` in both.
fn want(gguf: String, hf: String, shape: &[usize]) -> Want {
    Want {
        gguf,
        f32: false,
        parts: vec![Piece {
            hf,
            shape: shape.to_vec(),
            change: Change::default(),
        }],
        shape: shape.to_vec(),
    }
}

/// Fails unless the file has the tensor `gguf` of `shape`. For a check before
/// memory for each of its rows is taken.
fn fits(h: &Head, gguf: &str, shape: &[usize]) -> Result<(), String> {
    match &h.tensor(gguf)?.shape {
        own if own == shape => Ok(()),
        own => Err(format!(
            "`{gguf}` is {own:?}, and the metadata gives it {shape:?}"
        )),
    }
}

/// The matrices of `n` experts, which the file has as the one tensor `gguf` and
/// Hugging Face as `hf` with the number of the expert for `{}`.
fn experts(h: &Head, gguf: String, hf: &str, n: usize, shape: &[usize]) -> Result<Want, String> {
    let whole = [&[n], shape].concat();
    fits(h, &gguf, &whole)?;
    let parts = (0..n).map(|e| Piece {
        hf: hf.replace("{}", &e.to_string()),
        shape: shape.to_vec(),
        change: Change::default(),
    });
    Ok(Want {
        gguf,
        f32: false,
        parts: parts.collect(),
        shape: whole,
    })
}

/// The metadata of the architecture of a file.
struct Fields<'a> {
    h: &'a Head,
    arch: &'a str,
}

impl<'a> Fields<'a> {
    fn new(h: &'a Head) -> Fields<'a> {
        Fields { h, arch: h.arch() }
    }

    /// The whole name of `key`, which counts as asked for then.
    fn key(&self, key: &str) -> String {
        let name = format!("{}.{key}", self.arch);
        self.h.asked.borrow_mut().insert(name.clone());
        name
    }

    fn has(&self, key: &str) -> bool {
        self.h.meta.contains_key(&self.key(key))
    }

    /// A whole number above 0.
    fn n(&self, key: &str) -> Result<u64, String> {
        match self.h.count(&self.key(key))? {
            0 => Err(format!("`{}` is 0", self.key(key))),
            n => Ok(n),
        }
    }

    /// Whether each of `layers` layers has a sliding window.
    fn windows(&self, layers: u64) -> Result<Vec<bool>, String> {
        let key = self.key("attention.sliding_window_pattern");
        let list = self.h.list(&key)?.iter().map(|b| match b {
            Json::Bool(b) => Some(*b),
            _ => None,
        });
        (list.collect::<Option<Vec<bool>>>())
            .filter(|l| l.len() as u64 == layers)
            .ok_or_else(|| format!("`{key}` does not say true or false for each layer"))
    }

    fn number(&self, key: &str) -> Result<f64, String> {
        let value = self.h.get(&self.key(key))?.as_f64();
        value
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("`{}` is not a finite number", self.key(key)))
    }

    fn flag(&self, key: &str) -> Result<bool, String> {
        match self.h.get(&self.key(key))? {
            Json::Bool(b) => Ok(*b),
            _ => Err(format!("`{}` is not true or false", self.key(key))),
        }
    }

    /// Says that the reader knows the keys `known`, also those that it does not
    /// ask for.
    fn knows(&self, known: &[&str]) {
        known.iter().for_each(|k| drop(self.key(k)));
    }

    /// The number of each of the first `layers` layers, which the file has as a
    /// list or as one number for all.
    fn each(&self, key: &str, layers: usize) -> Result<Vec<u64>, String> {
        let name = self.key(key);
        let whole = |n: &Json| {
            n.as_u64()
                .ok_or_else(|| format!("`{name}` has a value that is not a whole number"))
        };
        match self.h.get(&name)? {
            Json::Arr(list) if list.len() < layers => {
                Err(format!("`{name}` does not have each layer"))
            }
            Json::Arr(list) => list[..layers].iter().map(whole).collect(),
            one => Ok(vec![whole(one)?; layers]),
        }
    }

    /// As [`Fields::each`] for true and false. The file has to have the list.
    fn flags(&self, key: &str, layers: usize) -> Result<Vec<bool>, String> {
        let list = self.h.list(&self.key(key))?;
        (list.iter().take(layers))
            .map(|b| match b {
                Json::Bool(b) => Some(*b),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .filter(|l| l.len() == layers)
            .ok_or_else(|| {
                format!(
                    "`{}` does not have true or false for each layer",
                    self.key(key)
                )
            })
    }

    /// The product of sizes of the metadata.
    fn size(&self, sizes: &[u64]) -> Result<usize, String> {
        let n = sizes.iter().try_fold(1u64, |n, &m| n.checked_mul(m));
        // So that sums of them fit too.
        (n.filter(|&n| n < 1 << 31))
            .map(|n| n as usize)
            .ok_or_else(|| {
                format!(
                    "the metadata of `{}` give a matrix that is too large",
                    self.arch
                )
            })
    }

    /// Fails unless `key` is `want`, the only value that frugl trains.
    fn must(&self, key: &str, want: u64) -> Result<(), String> {
        match self.h.count(&self.key(key))? {
            n if n == want => Ok(()),
            n => Err(format!(
                "`{}` is {n}, and frugl trains this model only with {want}",
                self.key(key)
            )),
        }
    }

    /// The number above 0 that all `layers` have for `key`.
    fn same_in(&self, key: &str, layers: &[usize]) -> Result<u64, String> {
        let all = self.each(key, layers.last().map_or(0, |l| l + 1))?;
        let mut own = layers.iter().map(|&l| all[l]);
        match own.next() {
            Some(first) if first > 0 && own.all(|n| n == first) => Ok(first),
            _ => Err(format!(
                "`{}` is not one number above 0 in the layers that have it",
                self.key(key)
            )),
        }
    }

    /// The layers that train.
    fn layers(&self) -> Result<u64, String> {
        // Those at the end guess further tokens.
        let ahead = match self.has("nextn_predict_layers") {
            true => self.h.count(&self.key("nextn_predict_layers"))?,
            false => 0,
        };
        (self.n("block_count")?.checked_sub(ahead))
            .filter(|&l| l > 0 && l <= self.h.tensors.len() as u64)
            .ok_or_else(|| format!("`{}` does not fit its tensors", self.key("block_count")))
    }

    /// The rows of the embedding.
    fn vocab(&self) -> Result<usize, String> {
        Ok(self.h.tensor("token_embd.weight")?.shape[0])
    }

    /// The channels of a head.
    fn head(&self) -> Result<u64, String> {
        match self.has("attention.key_length") {
            true => self.n("attention.key_length"),
            false => {
                let heads = self.same_in("attention.head_count", &[0])?;
                Ok(self.n("embedding_length")? / heads)
            }
        }
    }

    /// Fails unless the queries and keys of each layer have the rows that the
    /// metadata gives them. For a check before memory for their order is taken.
    fn rows_of_heads(&self) -> Result<(), String> {
        let all: Vec<usize> = (0..self.layers()? as usize).collect();
        let hidden = self.size(&[self.n("embedding_length")?])?;
        for (name, key) in [
            ("attn_q", "attention.head_count"),
            ("attn_k", "attention.head_count_kv"),
        ] {
            let rows = self.size(&[self.same_in(key, &all)?, self.head()?])?;
            for l in &all {
                fits(self.h, &format!("blk.{l}.{name}.weight"), &[rows, hidden])?;
            }
        }
        Ok(())
    }

    /// Fails if RoPE turns only a part of each head. With sections it does, and
    /// the reader says which.
    fn whole_rope(&self) -> Result<(), String> {
        match self.has("rope.dimension_count") && !self.has("rope.dimension_sections") {
            true => self.must("rope.dimension_count", self.head()?),
            false => Ok(()),
        }
    }

    /// Fails if RoPE is scaled in a way that `config.json` would have to say.
    fn plain_rope(&self) -> Result<(), String> {
        self.whole_rope()?;
        let kind = self.h.meta.get(&self.key("rope.scaling.type"));
        match kind.map(|k| k.as_str().unwrap_or("?")) {
            None | Some("none") => Ok(()),
            Some(kind) => Err(format!(
                "`{}` is `{kind}`, which frugl does not read from a GGUF file yet",
                self.key("rope.scaling.type")
            )),
        }
    }

    /// The `rope_scaling` of a config, if the file scales RoPE with YaRN.
    fn yarn(&self) -> Result<Option<String>, String> {
        let kind = self.h.meta.get(&self.key("rope.scaling.type"));
        if kind.and_then(Json::as_str) != Some("yarn") {
            return self.plain_rope().map(|()| None);
        }
        let factor = self.number("rope.scaling.factor")?;
        let mut y = vec![
            ("rope_type", quote("yarn")),
            ("factor", factor.to_string()),
            (
                "original_max_position_embeddings",
                self.n("rope.scaling.original_context_length")?.to_string(),
            ),
        ];
        // llama.cpp multiplies the scale that it computes by that of the file.
        if self.has("rope.scaling.attn_factor") {
            let own = self.number("rope.scaling.attn_factor")? * (0.1 * factor.ln() + 1.0);
            y.push(("attention_factor", own.to_string()));
        }
        for (field, key) in [
            ("beta_fast", "rope.scaling.yarn_beta_fast"),
            ("beta_slow", "rope.scaling.yarn_beta_slow"),
        ] {
            if self.has(key) {
                y.push((field, self.number(key)?.to_string()));
            }
        }
        if self.has("rope.scaling.yarn_log_multiplier") {
            return Err(format!(
                "`{}` changes YaRN in a way that frugl does not read",
                self.key("rope.scaling.yarn_log_multiplier")
            ));
        }
        Ok(Some(object(&y)))
    }

    /// [`Fields::common`] and those of a model without experts.
    fn dense(&self, arch: &str, kind: &str) -> Result<Vec<(&'static str, String)>, String> {
        let mut c = self.common(arch, kind)?;
        c.extend([
            (
                "intermediate_size",
                self.n("feed_forward_length")?.to_string(),
            ),
            (
                "num_key_value_heads",
                self.n("attention.head_count_kv")?.to_string(),
            ),
            ("rope_theta", self.number("rope.freq_base")?.to_string()),
        ]);
        Ok(c)
    }

    /// The fields of `config.json` that most models have.
    fn common(&self, arch: &str, kind: &str) -> Result<Vec<(&'static str, String)>, String> {
        let all: Vec<usize> = (0..self.layers()? as usize).collect();
        let hidden = self.n("embedding_length")?;
        let heads = self.same_in("attention.head_count", &all)?;
        let head = self.head()?;
        if self.has("attention.value_length") {
            self.must("attention.value_length", head)?;
        }
        let mut fields = vec![
            ("architectures", format!("[{}]", quote(arch))),
            ("model_type", quote(kind)),
            ("vocab_size", self.vocab()?.to_string()),
            ("hidden_size", hidden.to_string()),
            ("num_hidden_layers", self.layers()?.to_string()),
            ("num_attention_heads", heads.to_string()),
            ("head_dim", head.to_string()),
            ("hidden_act", quote("silu")),
            (
                "max_position_embeddings",
                self.n("context_length")?.to_string(),
            ),
            (
                "rms_norm_eps",
                self.number("attention.layer_norm_rms_epsilon")?.to_string(),
            ),
            (
                "tie_word_embeddings",
                (!self.h.tensors.contains_key("output.weight")).to_string(),
            ),
        ];
        for (kind, id) in tokenizer::special(self.h) {
            let name = match kind {
                "bos" => "bos_token_id",
                "eos" => "eos_token_id",
                _ => "pad_token_id",
            };
            fields.push((name, id.to_string()));
        }
        Ok(fields)
    }
}

/// The `config.json` of the model `arch` of the kind `kind`, whose text model
/// `text` describes.
fn around(arch: &str, kind: &str, mut text: Vec<(&str, String)>) -> String {
    text.retain(|f| f.0 != "architectures");
    object(&[
        ("architectures", format!("[{}]", quote(arch))),
        ("model_type", quote(kind)),
        ("text_config", object(&text)),
    ])
}

/// `list` as JSON.
fn array<T: ToString>(list: impl IntoIterator<Item = T>) -> String {
    let list: Vec<String> = list.into_iter().map(|x| x.to_string()).collect();
    format!("[{}]", list.join(", "))
}

/// The JSON object with `fields`.
fn object(fields: &[(&str, String)]) -> String {
    let lines: Vec<String> = (fields.iter())
        .map(|(name, value)| format!("  {}: {value}", quote(name)))
        .collect();
    format!("{{\n{}\n}}\n", lines.join(",\n"))
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::adapter::{Added, layers, write_adapter};
    use super::super::import::{Whole, gguf_files, gguf_in, into_folder};
    use super::super::tests::{hf_tensors, model_dir, parse, tensor};
    use super::*;
    use crate::hf::{Lora, NewOptions, Tune, hf_lora_targets, hf_program};
    use crate::hf::{keep_norms, store_as_gguf};
    use crate::safetensors::SafeTensors;
    use crate::{Trainer, Weights};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The tensors of a Llama with one layer, of 32 channels and 2 heads.
    pub const LLAMA_LAYER: [(&str, &[usize]); 12] = [
        ("token_embd", &[4, 32]),
        ("output_norm", &[32]),
        ("output", &[4, 32]),
        ("blk.0.attn_norm", &[32]),
        ("blk.0.attn_q", &[32, 32]),
        ("blk.0.attn_k", &[16, 32]),
        ("blk.0.attn_v", &[16, 32]),
        ("blk.0.attn_output", &[32, 32]),
        ("blk.0.ffn_norm", &[32]),
        ("blk.0.ffn_gate", &[64, 32]),
        ("blk.0.ffn_up", &[64, 32]),
        ("blk.0.ffn_down", &[32, 64]),
    ];

    /// Puts the model of `config` into a GGUF file, whose tokenizer splits text
    /// by `pattern`, and reads it back: the same values under the same names, in a
    /// folder that `frugl new` makes a program from. Gives the config.
    pub fn comes_back(name: &str, config: &str, pattern: &str) -> Json {
        let dir = model_dir(name, config);
        let split = format!(
            r#"{{"type": "Split", "pattern": {{"Regex": {}}}, "behavior": "Isolated"}}"#,
            quote(pattern)
        );
        let path = dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&path).unwrap();
        let text = (text.replace(r#""use_regex": true"#, r#""use_regex": false"#))
            .replace(r#"{"type": "Digits", "individual_digits": true}"#, &split);
        std::fs::write(&path, text).unwrap();
        let model = model(&Json::parse(config.as_bytes()).unwrap()).unwrap();
        let mut seed = 0;
        let list: Vec<_> = (wants(&model).into_iter().flat_map(|w| w.parts))
            .map(|p| {
                seed += 1;
                let n = p.shape.iter().product::<usize>();
                let values = (0..n).map(|i| ((i * 7 + seed) % 128) as f32 / 64.0);
                (p.hf, p.shape, values.collect())
            })
            .collect();
        let file = dir.join("model.gguf");
        write_gguf(
            &file,
            &dir,
            &hf_tensors(&list),
            Weights::F16,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
        let back = dir.join("back");
        std::fs::create_dir(&back).unwrap();
        import_gguf(&file, &back).unwrap();
        let mut st = SafeTensors::open_index(&back.join("model.safetensors.index.json")).unwrap();
        assert_eq!(st.tensors.len(), list.len());
        for (name, shape, x) in &list {
            let t = st.get(name).unwrap().clone();
            assert_eq!(&t.shape, shape, "{name}");
            assert_eq!(&st.read(&t).unwrap(), x, "{name}");
        }
        starts(&back);
        let config = std::fs::read(back.join("config.json")).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        Json::parse(&config).unwrap()
    }

    /// Fails unless the folder `dir` that a GGUF file became has every tensor of
    /// its program.
    pub fn starts(dir: &Path) -> String {
        let config = std::fs::read(dir.join("config.json")).unwrap();
        let o = NewOptions {
            batch: 1,
            context: 8,
            file: "model.frugl".into(),
            sharded: true,
            lora: Some(Lora {
                weights: Some(Weights::Q4),
                ..Lora::new(2, hf_lora_targets(&config))
            }),
            tune: Tune::Text,
        };
        let src = hf_program(&config, &o).unwrap();
        let src = store_as_gguf(&src, dir).unwrap().unwrap_or(src);
        let src = keep_norms(&src, dir).unwrap();
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "model.frugl", &src)));
        let t = Trainer::for_model(&m, dir, None).unwrap();
        let params = t
            .open_from(&dir.join("model.safetensors.index.json"))
            .unwrap();
        let missing = t.missing_params(&params);
        assert!(missing.iter().all(|p| p.contains("_lora_")), "{missing:?}");
        src
    }

    /// Makes a folder from a GGUF file of the architecture `arch` with the
    /// metadata `meta`, whose names go without `arch`, a tokenizer that splits
    /// text as `pre`, or that of a Gemma 4, and the tensors `tensors` of zeros in
    /// f16. RoPE turns a fourth of the channels if they have its frequencies.
    /// Gives its program and its config.
    pub fn reads(
        arch: &str,
        pre: &str,
        meta: Vec<(&str, Value)>,
        tensors: &[(String, Vec<usize>)],
    ) -> (String, Json) {
        let zeros: Vec<_> = (tensors.iter())
            .map(|(name, shape)| (name.clone(), shape.clone(), 0.0))
            .collect();
        reads_with(arch, pre, meta, &zeros).unwrap()
    }

    /// As [`reads`] with a number for all values of each tensor. Gives the error if
    /// the file is refused, but reads the architectures in [`UNCHECKED`] too.
    pub fn reads_with(
        arch: &str,
        pre: &str,
        meta: Vec<(&str, Value)>,
        tensors: &[(String, Vec<usize>, f32)],
    ) -> Result<(String, Json), String> {
        // The tests run at the same time, each in a folder of its own.
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = model_dir(&format!("reads-{arch}-{next}"), "{}");
        let file = dir.join("model.gguf");
        let all = file_meta(arch, pre, meta);
        write(
            &mut std::fs::File::create(&file).unwrap(),
            &all,
            &file_tensors(tensors),
        )
        .unwrap();
        let back = dir.join("back");
        std::fs::create_dir(&back).unwrap();
        let made = Whole::open(&file).and_then(|whole| into_folder(&whole, &file, &back));
        if let Err(e) = made {
            std::fs::remove_dir_all(&dir).unwrap();
            return Err(e);
        }
        let src = starts(&back);
        takes_lora(&dir, &back, &all, tensors);
        let config = std::fs::read(back.join("config.json")).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        Ok((src, Json::parse(&config).unwrap()))
    }

    /// Checks that the file for `--lora` of llama.cpp has each update of a matrix where
    /// `model.gguf` in `dir` has that matrix, whose metadata and tensors are `meta` and
    /// `tensors` and whose files of Hugging Face are in `back`. A model file with the
    /// updates in place of the matrices is read back for that, as any other.
    fn takes_lora(
        dir: &Path,
        back: &Path,
        meta: &[(String, Value)],
        tensors: &[(String, Vec<usize>, f32)],
    ) {
        let index = "model.safetensors.index.json";
        let adapted = |name: &str| {
            let on = [
                "q_proj.weight",
                "k_proj.weight",
                "v_proj.weight",
                "o_proj.weight",
                "gate_proj.weight",
                "up_proj.weight",
                "down_proj.weight",
                "in_proj_qkv.weight",
                "in_proj_z.weight",
                "linear_attn.out_proj.weight",
            ];
            on.iter().any(|end| name.ends_with(end))
                && !name.contains("expert")
                && !name.contains("indexer")
        };
        let st = SafeTensors::open_index(&back.join(index)).unwrap();
        let names: Vec<&str> = st.tensors.iter().map(|t| &t.name[..]).collect();
        let depth = layers(names.iter().copied());
        let mut x = 0;
        let mut next = |n: usize| -> Vec<f32> {
            let mut one = || {
                x = (x * 7 + 3) % 101;
                x as f32 / 64.0 - 0.75
            };
            (0..n).map(|_| one()).collect()
        };
        let updates: Vec<Added> = (st.tensors.iter())
            .filter(|t| t.shape.len() == 2 && adapted(&t.name))
            .map(|t| Added {
                name: t.name.clone(),
                a: next(t.shape[1]),
                b: next(t.shape[0]),
                rank: 1,
                scale: 1.0,
            })
            .collect();
        assert!(!updates.is_empty(), "LoRA changes none of {names:?}");
        let lora = dir.join("lora.gguf");
        write_adapter(&lora, &dir.join("model.gguf"), &updates, depth).unwrap();
        let lora = parse(&std::fs::read(&lora).unwrap());
        let part = |name: &str, side: &str| {
            let name = format!("{name}.lora_{side}");
            let t = lora.tensors.iter().find(|t| t.0 == name)?;
            Some((Stored::F16.values(&t.3), t.1.clone()))
        };
        let alpha = match lora.get("adapter.lora.alpha") {
            Value::F32(alpha) => *alpha,
            v => panic!("alpha is {v:?}"),
        };
        let mut changed = 0;
        let whole: Vec<Tensor> = (file_tensors(tensors).into_iter().zip(tensors))
            .map(|(same, (name, shape, _))| {
                if let (Some((a, _)), Some((b, axes))) = (part(name, "a"), part(name, "b")) {
                    let rank = axes[0] as usize;
                    let mut x = vec![0.0; shape.iter().product()];
                    let scale = f64::from(alpha) / rank as f64;
                    crate::lora::merge(&mut x, &a, &b, shape[1], scale);
                    changed += 1;
                    return tensor(name, shape, Stored::F32, x);
                }
                same
            })
            .collect();
        assert_eq!(2 * changed, lora.tensors.len());
        let (file, again) = (dir.join("changed.gguf"), dir.join("again"));
        write(&mut std::fs::File::create(&file).unwrap(), meta, &whole).unwrap();
        std::fs::create_dir(&again).unwrap();
        into_folder(&Whole::open(&file).unwrap(), &file, &again).unwrap();
        let mut st = SafeTensors::open_index(&again.join(index)).unwrap();
        for u in &updates {
            let t = st.get(&u.name).unwrap().clone();
            let got = st.read(&t).unwrap();
            let want = u.b.iter().flat_map(|b| u.a.iter().map(move |a| a * b));
            let near = |(x, y): (&f32, f32)| (x - y).abs() < 1e-3;
            assert!(got.iter().zip(want).all(near), "{}", u.name);
        }
    }

    /// The metadata of a file of [`reads`].
    fn file_meta(arch: &str, pre: &str, meta: Vec<(&str, Value)>) -> Vec<(String, Value)> {
        let str = |s: &str| Value::Str(s.into());
        let strs = |s: &[&str]| Value::Strs(s.iter().map(|s| s.to_string()).collect());
        let mut all = vec![("general.architecture".to_string(), str(arch))];
        all.extend(meta.into_iter().map(|(k, v)| (format!("{arch}.{k}"), v)));
        for (key, value) in [
            ("model", str(if pre == "gemma4" { pre } else { "gpt2" })),
            ("pre", str(pre)),
            ("tokens", strs(&["a", "b", "ab", "<|endoftext|>"])),
            ("token_type", Value::I32s(vec![1, 1, 1, 3])),
            ("merges", strs(&["a b"])),
            ("bos_token_id", Value::U32(3)),
            ("eos_token_id", Value::U32(3)),
            ("unknown_token_id", Value::U32(3)),
            ("add_bos_token", Value::Bool(true)),
        ] {
            all.push((format!("tokenizer.ggml.{key}"), value));
        }
        all
    }

    /// The tensors of a file of [`reads_with`].
    fn file_tensors(tensors: &[(String, Vec<usize>, f32)]) -> Vec<Tensor<'static>> {
        (tensors.iter())
            .map(|(name, shape, x)| {
                let (n, x): (usize, f32) = (shape.iter().product(), *x);
                let value = |i| match name == ROPE_FREQS {
                    true if 4 * i < n => 1.0,
                    true => 1e30,
                    false => x,
                };
                let values: Vec<f32> = (0..n).map(value).collect();
                Tensor {
                    name: name.clone(),
                    shape: shape.clone(),
                    finest: Stored::F16,
                    parts: vec![Part {
                        from: String::new(),
                        rows: shape[0],
                        change: Change::default(),
                        values: Box::new(move || Ok(values.clone().into())),
                        learned: None,
                    }],
                }
            })
            .collect()
    }

    /// The metadata of a Llama with the tensors of [`LLAMA_LAYER`].
    fn llama_meta() -> Vec<(&'static str, Value)> {
        let n = Value::U32;
        vec![
            ("block_count", n(1)),
            ("context_length", n(64)),
            ("embedding_length", n(32)),
            ("feed_forward_length", n(64)),
            ("attention.head_count", n(2)),
            ("attention.head_count_kv", n(1)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ]
    }

    /// The tensors of [`LLAMA_LAYER`], each with its place in the list for all values.
    fn llama_tensors() -> Vec<(String, Vec<usize>, f32)> {
        (LLAMA_LAYER.iter().enumerate())
            .map(|(i, (name, shape))| (format!("{name}.weight"), shape.to_vec(), i as f32))
            .collect()
    }

    #[test]
    fn a_name_that_is_there_twice_is_refused() {
        let mut meta = llama_meta();
        meta.push(("block_count", Value::U32(1)));
        let e = reads_with("llama", "smollm", meta, &llama_tensors()).unwrap_err();
        assert!(e.contains("has `llama.block_count` twice"), "{e}");
        let mut tensors = llama_tensors();
        tensors.push(tensors[6].clone());
        let e = reads_with("llama", "smollm", llama_meta(), &tensors).unwrap_err();
        assert!(e.contains("has `blk.0.attn_v.weight` twice"), "{e}");
    }

    #[test]
    fn a_family_that_was_not_compared_is_refused() {
        let dir = model_dir("unchecked", "{}");
        let file = dir.join("model.gguf");
        let meta = file_meta("inkling2_loop", "inkling2", Vec::new());
        write(&mut std::fs::File::create(&file).unwrap(), &meta, &[]).unwrap();
        let back = dir.join("back");
        std::fs::create_dir(&back).unwrap();
        let e = import_gguf(&file, &back).unwrap_err();
        assert!(e.contains("`inkling2_loop`, which frugl does not"), "{e}");
        assert_eq!(std::fs::read_dir(&back).unwrap().count(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_model_in_two_files_is_read_from_both() {
        let dir = model_dir("split", "{}");
        let part = |k: usize| dir.join(format!("m-0000{}-of-00002.gguf", k + 1));
        let save = |k: usize, tensors: &[(String, Vec<usize>, f32)]| {
            // Only the first file says what the model is.
            let mut meta = match k {
                0 => file_meta("llama", "smollm", llama_meta()),
                _ => Vec::new(),
            };
            meta.push(("split.no".into(), Value::U32(k as u32)));
            meta.push(("split.count".into(), Value::U32(2)));
            let mut file = std::fs::File::create(part(k)).unwrap();
            write(&mut file, &meta, &file_tensors(tensors)).unwrap();
        };
        let all = llama_tensors();
        save(0, &all[..6]);
        save(1, &all[6..]);
        let back = dir.join("back");
        std::fs::create_dir(&back).unwrap();
        import_gguf(&part(1), &back).unwrap();
        let mut st = SafeTensors::open_index(&back.join("model.safetensors.index.json")).unwrap();
        for (name, want) in [("k", 5.0), ("v", 6.0)] {
            let name = format!("model.layers.0.self_attn.{name}_proj.weight");
            let t = st.get(&name).unwrap().clone();
            assert_eq!(st.read(&t).unwrap(), vec![want; 16 * 32], "{name}");
        }
        starts(&back);
        // Each names all, for a LoRA too, and none of them may be replaced.
        assert!(gguf_in(&back).is_some_and(|f| f.starts_with(&back)));
        for k in [0, 1] {
            assert_eq!(gguf_files(&part(k)).unwrap(), [part(0), part(1)]);
        }

        save(1, &all[5..]);
        let e = import_gguf(&part(0), &back).unwrap_err();
        assert!(
            e.contains("`blk.0.attn_k.weight` is in another part"),
            "{e}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
