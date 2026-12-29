//! The families that frugl reads from a GGUF file: for each the `config.json`
//! that its metadata stand for and where the file has each tensor.

use super::import::Head;
use super::*;

mod qwen35;

/// A model as Hugging Face has it, from the header of its GGUF file.
pub(super) struct Family {
    /// Its `config.json`.
    pub config: String,
    pub wants: Vec<Want>,
}

/// Reads the head of a file of one architecture.
type Reader = fn(&Head) -> Result<Family, String>;

/// The architectures, as `general.architecture` of a file names them.
const FAMILIES: [(&str, Reader); 1] = [("qwen35", qwen35::read)];

/// The model of the file with the head `h`.
pub(super) fn read(h: &Head) -> Result<Family, String> {
    let arch = h.get("general.architecture")?.as_str().unwrap_or_default();
    match FAMILIES.iter().find(|f| f.0 == arch) {
        Some((_, read)) => read(h),
        None => {
            let names: Vec<&str> = FAMILIES.iter().map(|f| f.0).collect();
            Err(format!(
                "it is a model of the kind `{arch}`, and frugl trains a GGUF file only of {}. Give \
                 frugl new the model's id on Hugging Face in place of the file",
                names.join(", ")
            ))
        }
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
    name == ROPE_FREQS || layer(name).is_some_and(|l: u64| ahead.contains(&l))
}

/// Whether the values of the tensor `name` say what a config does.
pub(super) fn says(name: &str) -> bool {
    name == ROPE_FREQS
}

/// The tensor with what llama.cpp divides the frequencies of RoPE by.
pub(super) const ROPE_FREQS: &str = "rope_freqs.weight";

/// The family of a model that frugl writes to a GGUF file too, whose config is
/// `text`.
fn of_config(text: String) -> Result<Family, String> {
    let wants = wants(&model(&Json::parse(text.as_bytes())?)?);
    Ok(Family {
        config: text,
        wants,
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

    fn key(&self, key: &str) -> String {
        format!("{}.{key}", self.arch)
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

    fn number(&self, key: &str) -> Result<f64, String> {
        let value = self.h.get(&self.key(key))?.as_f64();
        value
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("`{}` is not a finite number", self.key(key)))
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

    /// Fails if RoPE is scaled in a way that `config.json` would have to say.
    fn plain_rope(&self) -> Result<(), String> {
        let kind = self.h.meta.get(&self.key("rope.scaling.type"));
        match kind.map(|k| k.as_str().unwrap_or("?")) {
            None | Some("none") => Ok(()),
            Some(kind) => Err(format!(
                "`{}` is `{kind}`, which frugl does not read from a GGUF file yet",
                self.key("rope.scaling.type")
            )),
        }
    }

    /// The fields of `config.json` that most models have.
    fn common(&self, arch: &str, kind: &str) -> Result<Vec<(&'static str, String)>, String> {
        let all: Vec<usize> = (0..self.layers()? as usize).collect();
        let hidden = self.n("embedding_length")?;
        let heads = self.same_in("attention.head_count", &all)?;
        let head = match self.has("attention.key_length") {
            true => self.n("attention.key_length")?,
            false => hidden / heads,
        };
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

/// The JSON object with `fields`.
fn object(fields: &[(&str, String)]) -> String {
    let lines: Vec<String> = (fields.iter())
        .map(|(name, value)| format!("  {}: {value}", quote(name)))
        .collect();
    format!("{{\n{}\n}}\n", lines.join(",\n"))
}
