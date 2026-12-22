//! GGUF files, which llama.cpp, Ollama and LM Studio read: a Hugging Face
//! Llama, Qwen2.5 or Qwen3 model as one file, with its config, tokenizer and
//! chat template, as llama.cpp's `convert_hf_to_gguf.py` writes it with
//! `--outtype f16`.
//!
//! A GGUF file of version 3 holds, little-endian: the magic `GGUF`, the
//! version as a `u32`, the number of tensors and of metadata entries as
//! `u64`, the metadata entries, then for each tensor its name, its number
//! of axes as a `u32`, its axes as `u64` with the innermost first, its type
//! as a `u32` and the offset of its data as a `u64`. The data of the
//! tensors comes after that, each tensor's padded to 32 bytes. A string is
//! its length as a `u64` and its UTF-8 bytes.
//!
//! The tensors take llama.cpp's names. Matrices are f16, and norms and
//! vectors f32 as llama.cpp keeps them. A matrix with a value too large for
//! f16 stays f32. llama.cpp turns the pairs of channels `(i, i + R)` of a
//! Llama head where Hugging Face's Llama turns `(2i, 2i + 1)`, so the rows
//! of each head of `q_proj` and `k_proj` are reordered to match. Qwen2.5 and
//! Qwen3 turn the same pairs in both. The tokenizer must be a byte-level BPE,
//! which llama.cpp calls `gpt2`, and llama.cpp picks its pre-tokenizer by
//! name.

use super::{Arch, Config, Llama3Rope, hf_longest, read, text_config};
use crate::json::Json;
use crate::safetensors::{Out, Values};
use crate::tokenizer::{Split, Tokenizer};
use crate::{io_message, write_file};
use frugl_interp::to_f16;
use std::borrow::Cow;
use std::io::{self, Write};
use std::path::Path;

/// The names and values at the start of a file.
type Metadata = Vec<(String, Value)>;

/// Writes the model whose tensors under Hugging Face's names are
/// `tensors`, with the `config.json`, `tokenizer.json` and chat template
/// in `dir`, to the GGUF file `path`.
pub(crate) fn write_gguf(path: &Path, dir: &Path, tensors: &[Out]) -> Result<(), String> {
    let (c, mut meta) = metadata(dir, true)?;
    let tensors = model_tensors(&c, tensors)?;
    // The embedding has the rows that the config says by now.
    pad_tokens(&mut meta, c.vocab as usize);
    write_file(path, |w| {
        write(w, &meta, &tensors).map_err(|e| format!("{}: {}", path.display(), io_message(&e)))
    })
}

/// Whether [`write_gguf`] knows the config of the model in `dir` and, with
/// `tokenizer`, its tokenizer.
pub(crate) fn known_gguf(dir: &Path, tokenizer: bool) -> Result<(), String> {
    metadata(dir, tokenizer).map(|_| ())
}

/// Adds a token to the tokenizer in `meta` for each row of the embedding,
/// `vocab` in all, that the tokenizer has no token for.
fn pad_tokens(meta: &mut Metadata, vocab: usize) {
    for (key, value) in meta {
        match (key.as_str(), value) {
            ("tokenizer.ggml.tokens", Value::Strs(tokens)) => {
                tokens.extend((tokens.len()..vocab).map(|id| format!("[PAD{id}]")));
            }
            ("tokenizer.ggml.token_type", Value::I32s(types)) => types.resize(vocab, UNUSED),
            _ => {}
        }
    }
}

/// The config of the model in `dir` and the metadata of its file, which
/// has no tokenizer without `tokenizer`. [`pad_tokens`] adds the tokens
/// that the tokenizer does not have.
fn metadata(dir: &Path, tokenizer: bool) -> Result<(Config, Metadata), String> {
    let path = dir.join("config.json");
    let err = |e: String| format!("{}: {e}", path.display());
    let bytes = std::fs::read(&path).map_err(|e| err(io_message(&e)))?;
    let config = text_config(&bytes).map_err(err)?;
    let (c, arch) = model(&config).map_err(err)?;
    let mut meta = model_meta(&c, arch, hf_longest(&bytes).map_err(err)?)?;
    if tokenizer {
        let path = dir.join("tokenizer.json");
        let tk = Tokenizer::read(&path)?;
        meta.extend(tokenizer_meta(&c, &tk, &path, &config)?);
    }
    Ok((c, meta))
}

/// What [`read`] gives for `config`, a `config.json`, and llama.cpp's name
/// of its architecture.
fn model(config: &Json) -> Result<(Config, &'static str), String> {
    let supported = "GGUF export supports llama, qwen2 and qwen3 models";
    if super::gemma3::is_gemma3(config) {
        return Err(format!("the model is Gemma3ForCausalLM. {supported}"));
    }
    if super::gemma4::is_gemma4(config) {
        return Err(format!("the model is Gemma4ForCausalLM. {supported}"));
    }
    if super::qwen3_5::is_qwen3_5(config) {
        return Err(format!("the model is Qwen3_5ForCausalLM. {supported}"));
    }
    if super::muse_glimmer::is_muse_glimmer(config) {
        return Err(format!("the model is a Muse Glimmer. {supported}"));
    }
    let c = read(config)?;
    let arch = match c.arch {
        Arch::Llama => "llama",
        Arch::Qwen2 => "qwen2",
        Arch::Qwen3 => "qwen3",
        a => return Err(format!("the model is {}. {supported}", a.hf_name())),
    };
    if c.window.is_some() {
        return Err(format!(
            "the model has a sliding window, which llama.cpp's {arch} does not apply"
        ));
    }
    Ok((c, arch))
}

/// The metadata of the model of `c`, whose longest context is `context`.
fn model_meta(c: &Config, arch: &str, context: Option<usize>) -> Result<Metadata, String> {
    // llama.cpp does not load a file without it. These are what transformers
    // takes for a config that does not say.
    let default = match c.arch {
        Arch::Qwen3 => 32768,
        _ => 2048,
    };
    let context = context.map_or(default, |n| n as u64);
    let mut meta = vec![
        ("general.architecture".into(), Value::Str(arch.into())),
        // llama.cpp's `LLAMA_FTYPE_MOSTLY_F16`.
        ("general.file_type".into(), Value::U32(1)),
    ];
    let counts = [
        ("context_length", Some(context)),
        ("embedding_length", Some(c.hidden)),
        ("feed_forward_length", Some(c.mlp)),
        ("block_count", Some(c.layers)),
        ("attention.head_count", Some(c.heads)),
        ("attention.head_count_kv", Some(c.kv_heads)),
        ("attention.key_length", Some(c.head)),
        ("attention.value_length", Some(c.head)),
        ("rope.dimension_count", Some(c.head)),
        ("vocab_size", Some(c.vocab)),
    ];
    for (key, n) in counts {
        let Some(n) = n else { continue };
        let n = u32::try_from(n).map_err(|_| format!("{key} {n} does not fit in a GGUF file"))?;
        meta.push((format!("{arch}.{key}"), Value::U32(n)));
    }
    meta.push((format!("{arch}.rope.freq_base"), Value::F32(c.theta as f32)));
    meta.push((
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(c.eps as f32),
    ));
    Ok(meta)
}

/// The metadata of the tokenizer `tk`, read from `path`, for the model of
/// `c` and of `config`, its `config.json`: its tokens, their types and its
/// merges, its special tokens and the chat template next to it.
fn tokenizer_meta(
    c: &Config,
    tk: &Tokenizer,
    path: &Path,
    config: &Json,
) -> Result<Metadata, String> {
    let not_byte_level = || {
        format!(
            "{}: GGUF export writes a byte-level BPE tokenizer, as SmolLM2's, Llama 3's \
             and Qwen3's are, and this one is not",
            path.display()
        )
    };
    let b = tk.byte_level().ok_or_else(not_byte_level)?;
    // The names of llama.cpp's pre-tokenizers that split text as these do.
    let pre = match b.split {
        Split::Gpt2 { digits: false } => "gpt-2",
        Split::Gpt2 { digits: true } => "smollm",
        Split::Qwen2 => "qwen2",
        Split::Llama3 => "llama-bpe",
        Split::Whole | Split::Metaspace { .. } => return Err(not_byte_level()),
        Split::Qwen35 | Split::Cased => {
            return Err(format!(
                "{}: GGUF export does not support the word split of Qwen 3.5 and Muse Glimmer",
                path.display()
            ));
        }
    };
    let vocab = c.vocab as usize;
    if tk.len() > vocab {
        return Err(format!(
            "{}: the tokenizer has {} tokens, more than the {vocab} of the model's `vocab_size`",
            path.display(),
            tk.len()
        ));
    }
    // llama.cpp's token types: normal, control and user-defined.
    let (normal, control, user) = (1, 3, 4);
    let tokens = b.texts;
    let types: Vec<i32> = (0..tk.len() as u32)
        .map(|id| match b.added.contains(&id) {
            // convert_hf_to_gguf.py takes an added token written as
            // `<|...|>` for a control token even if it is not `special`.
            true if b.special.contains(&id) || looks_special(&tokens[id as usize]) => control,
            true => user,
            false => normal,
        })
        .collect();
    let merges = (b.merges.iter())
        .map(|&(x, y)| format!("{} {}", tokens[x as usize], tokens[y as usize]))
        .collect();
    let mut meta = vec![
        ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::Str(pre.into())),
        ("tokenizer.ggml.tokens".into(), Value::Strs(tokens)),
        ("tokenizer.ggml.token_type".into(), Value::I32s(types)),
        ("tokenizer.ggml.merges".into(), Value::Strs(merges)),
    ];
    let special = special_tokens(tk, path, config)?;
    for (key, id) in [
        ("bos_token_id", special[0]),
        ("eos_token_id", special[1]),
        ("unknown_token_id", special[2]),
        ("padding_token_id", special[3]),
    ] {
        if let Some(id) = id {
            meta.push((format!("tokenizer.ggml.{key}"), Value::U32(id)));
        }
    }
    // Whether llama.cpp puts the start and end tokens around a prompt, as
    // the post-processor does. Unknown for one that frugl does not apply.
    if let Ok((before, after)) = b.around {
        let (bos, eos) = (special[0], special[1]);
        let only = |ids: &[u32], id: Option<u32>| id.is_some_and(|id| ids == [id]);
        meta.push((
            "tokenizer.ggml.add_bos_token".into(),
            Value::Bool(only(before, bos)),
        ));
        meta.push((
            "tokenizer.ggml.add_eos_token".into(),
            Value::Bool(only(after, eos)),
        ));
    }
    if let Some(t) = crate::chat::template_text(path)? {
        meta.push(("tokenizer.chat_template".into(), Value::Str(t)));
    }
    Ok(meta)
}

/// llama.cpp's type of a token that the tokenizer does not have.
const UNUSED: i32 = 5;

/// Whether an added token is written as `<|...|>`.
fn looks_special(text: &str) -> bool {
    text.starts_with("<|") && text.ends_with("|>")
}

/// The begin, end, unknown and padding tokens of `tk`, read from `path`,
/// as convert_hf_to_gguf.py finds them: by their text in the
/// `tokenizer_config.json` next to it, or else by their id in `config`,
/// the model's `config.json`.
fn special_tokens(tk: &Tokenizer, path: &Path, config: &Json) -> Result<[Option<u32>; 4], String> {
    let tc_path = path.with_file_name("tokenizer_config.json");
    let tc = match std::fs::read(&tc_path) {
        Ok(b) => Json::parse(&b).map_err(|e| format!("{}: {e}", tc_path.display()))?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Json::Null,
        Err(e) => return Err(format!("{}: {}", tc_path.display(), io_message(&e))),
    };
    Ok(["bos", "eos", "unk", "pad"].map(|kind| {
        let text = match tc.get(&format!("{kind}_token")) {
            Some(Json::Str(s)) => Some(s.as_str()),
            Some(t) => t.get("content").and_then(Json::as_str),
            None => None,
        };
        let id = config
            .get(&format!("{kind}_token_id"))
            .and_then(Json::as_u64);
        let id = id.filter(|&id| id < tk.len() as u64).map(|id| id as u32);
        text.and_then(|t| tk.added(t)).or(id)
    }))
}

/// The names of the tensors of a layer in Hugging Face's Llama, Qwen2.5 and
/// Qwen3, after `model.layers.N.`, and in llama.cpp, after `blk.N.`.
const LAYER: [(&str, &str); 14] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.q_proj.bias", "attn_q.bias"),
    ("self_attn.k_proj.bias", "attn_k.bias"),
    ("self_attn.v_proj.bias", "attn_v.bias"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

/// The tensors of the GGUF file of the model of `c`, from `tensors`, the
/// model's tensors under Hugging Face's names, which must be exactly those
/// that the config gives the model and of the shapes it gives them.
fn model_tensors<'a, 'b: 'a>(
    c: &Config,
    tensors: &'a [Out<'b>],
) -> Result<Vec<Tensor<'a>>, String> {
    let [v, d, h, hs] = [c.vocab, c.hidden, c.mlp, c.head].map(|n| n as usize);
    let (heads, kv_heads) = (c.heads as usize, c.kv_heads as usize);
    let (q, kv) = (heads * hs, kv_heads * hs);
    let llama = c.arch == Arch::Llama;
    // For each tensor: its name in each file, its shape and, for Llama's
    // queries and keys, the heads whose rows are reordered.
    let layer_shape = |name: &str| match name {
        "self_attn.q_proj.weight" => Some((vec![q, d], llama.then_some(heads))),
        "self_attn.k_proj.weight" => Some((vec![kv, d], llama.then_some(kv_heads))),
        "self_attn.v_proj.weight" => Some((vec![kv, d], None)),
        "self_attn.o_proj.weight" => Some((vec![d, q], None)),
        "self_attn.q_proj.bias" => c.biases().then(|| (vec![q], None)),
        "self_attn.k_proj.bias" | "self_attn.v_proj.bias" => c.biases().then(|| (vec![kv], None)),
        "self_attn.q_norm.weight" | "self_attn.k_norm.weight" => {
            c.qk_norm().then(|| (vec![hs], None))
        }
        "mlp.gate_proj.weight" | "mlp.up_proj.weight" => Some((vec![h, d], None)),
        "mlp.down_proj.weight" => Some((vec![d, h], None)),
        "input_layernorm.weight" | "post_attention_layernorm.weight" => Some((vec![d], None)),
        _ => None,
    };
    let mut want = vec![(
        "model.embed_tokens.weight".into(),
        "token_embd.weight".into(),
        vec![v, d],
        None,
    )];
    for l in 0..c.layers {
        for (hf, gguf) in LAYER {
            if let Some((shape, permute)) = layer_shape(hf) {
                want.push((
                    format!("model.layers.{l}.{hf}"),
                    format!("blk.{l}.{gguf}"),
                    shape,
                    permute,
                ));
            }
        }
    }
    want.push((
        "model.norm.weight".into(),
        "output_norm.weight".into(),
        vec![d],
        None,
    ));
    if !c.tied {
        want.push((
            "lm_head.weight".into(),
            "output.weight".into(),
            vec![v, d],
            None,
        ));
    }
    if let Some(t) = tensors.iter().find(|t| !want.iter().any(|w| w.0 == t.name)) {
        let model = c.arch.model_name();
        return Err(format!(
            "`{}` is not a tensor of a {model} model with this config",
            t.name
        ));
    }
    let mut out = Vec::with_capacity(want.len() + 1);
    for (hf, name, shape, permute) in want {
        let t = (tensors.iter().find(|t| t.name == hf))
            .ok_or_else(|| format!("the model has no tensor `{hf}`"))?;
        if t.shape != shape {
            return Err(format!(
                "`{hf}` is {:?}, and the config gives it {shape:?}",
                t.shape
            ));
        }
        let data = &t.data;
        // The closure turns the lifetime of the values of `data` into that
        // of the tensors written.
        #[allow(clippy::redundant_closure)]
        let values: Values = match permute {
            Some(heads) => Box::new(move || Cow::Owned(rope_rows(&data(), heads, d))),
            None => Box::new(move || data()),
        };
        let f16 = shape.len() == 2 && fits_f16(&values());
        out.push(Tensor {
            name,
            shape,
            f16,
            values,
        });
    }
    if let Some(r) = c.llama3 {
        let factors = rope_factors(&r, c.theta, hs);
        out.push(Tensor {
            name: "rope_freqs.weight".into(),
            shape: vec![factors.len()],
            f16: false,
            values: Box::new(move || Cow::Owned(factors.clone())),
        });
    }
    Ok(out)
}

/// Whether every finite value of `x` stays finite in f16.
fn fits_f16(x: &[f32]) -> bool {
    x.iter()
        .all(|&x| !x.is_finite() || to_f16(x) & 0x7FFF != 0x7C00)
}

/// The rows of `w`, a weight of `heads` heads and rows of `cols` values,
/// reordered for llama.cpp's RoPE: row `i` of the first half of a head goes
/// to row `2i` and row `i` of the second half to row `2i + 1`, as
/// `LlamaModel.permute` of convert_hf_to_gguf.py does.
fn rope_rows(w: &[f32], heads: usize, cols: usize) -> Vec<f32> {
    let half = w.len() / heads / 2;
    let mut out = Vec::with_capacity(w.len());
    for head in w.chunks(2 * half) {
        let (a, b) = head.split_at(half);
        for (a, b) in a.chunks(cols).zip(b.chunks(cols)) {
            out.extend_from_slice(a);
            out.extend_from_slice(b);
        }
    }
    out
}

/// What llama.cpp divides the frequency of each pair of channels of a head
/// of `channels` by, for Llama 3's RoPE scaling `r` with base `theta`, as
/// convert_hf_to_gguf.py computes it.
fn rope_factors(r: &Llama3Rope, theta: f64, channels: usize) -> Vec<f32> {
    (0..channels / 2)
        .map(|i| {
            let freq = theta.powf(-((2 * i) as f64) / channels as f64);
            let wavelen = 2.0 * std::f64::consts::PI / freq;
            let factor = if wavelen < r.old / r.high {
                1.0
            } else if wavelen > r.old / r.low {
                r.factor
            } else {
                let smooth = (r.old / wavelen - r.low) / (r.high - r.low);
                1.0 / ((1.0 - smooth) / r.factor + smooth)
            };
            factor as f32
        })
        .collect()
}

/// A metadata value.
#[derive(PartialEq, Debug)]
enum Value {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    I32s(Vec<i32>),
    Strs(Vec<String>),
}

/// A tensor to write: its name, its shape with the outermost axis first,
/// whether it is f16 or else f32, and its row-major values.
struct Tensor<'a> {
    name: String,
    shape: Vec<usize>,
    f16: bool,
    values: Values<'a>,
}

/// The alignment of the data in a GGUF file without `general.alignment`.
const ALIGN: usize = 32;

/// Writes a GGUF file of version 3 with `meta` and `tensors` to `w`.
fn write(w: &mut impl Write, meta: &[(String, Value)], tensors: &[Tensor]) -> io::Result<()> {
    let mut head = b"GGUF".to_vec();
    head.extend(3u32.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    head.extend((meta.len() as u64).to_le_bytes());
    for (key, value) in meta {
        string(&mut head, key);
        let (kind, array) = match value {
            Value::U32(_) => (4, None),
            Value::F32(_) => (6, None),
            Value::Bool(_) => (7, None),
            Value::Str(_) => (8, None),
            Value::I32s(v) => (9, Some((5u32, v.len()))),
            Value::Strs(v) => (9, Some((8, v.len()))),
        };
        head.extend(u32::to_le_bytes(kind));
        if let Some((kind, n)) = array {
            head.extend(kind.to_le_bytes());
            head.extend((n as u64).to_le_bytes());
        }
        match value {
            Value::U32(n) => head.extend(n.to_le_bytes()),
            Value::F32(x) => head.extend(x.to_le_bytes()),
            Value::Bool(b) => head.push(*b as u8),
            Value::Str(s) => string(&mut head, s),
            Value::I32s(v) => v.iter().for_each(|n| head.extend(n.to_le_bytes())),
            Value::Strs(v) => v.iter().for_each(|s| string(&mut head, s)),
        }
    }
    let mut offset = 0;
    for t in tensors {
        string(&mut head, &t.name);
        head.extend((t.shape.len() as u32).to_le_bytes());
        for &n in t.shape.iter().rev() {
            head.extend((n as u64).to_le_bytes());
        }
        // ggml's types: 0 is f32 and 1 is f16.
        head.extend(u32::from(t.f16).to_le_bytes());
        head.extend((offset as u64).to_le_bytes());
        offset += padded(size(t));
    }
    head.resize(padded(head.len()), 0);
    w.write_all(&head)?;
    for t in tensors {
        let values = (t.values)();
        debug_assert_eq!(values.len(), t.shape.iter().product::<usize>());
        let mut bytes = Vec::with_capacity(padded(size(t)));
        match t.f16 {
            true => values
                .iter()
                .for_each(|&x| bytes.extend(to_f16(x).to_le_bytes())),
            false => values.iter().for_each(|x| bytes.extend(x.to_le_bytes())),
        }
        bytes.resize(padded(bytes.len()), 0);
        w.write_all(&bytes)?;
    }
    Ok(())
}

/// Appends the string `s` as GGUF writes it.
fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// The bytes of the data of `t`.
fn size(t: &Tensor) -> usize {
    t.shape.iter().product::<usize>() * if t.f16 { 2 } else { 4 }
}

/// `n` rounded up to a multiple of [`ALIGN`].
fn padded(n: usize) -> usize {
    n.next_multiple_of(ALIGN)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::f16_to_f32;

    /// A GGUF file read back: its metadata, and for each tensor its name,
    /// axes, type and data.
    struct File {
        meta: Vec<(String, Value)>,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }

    impl File {
        fn get(&self, key: &str) -> &Value {
            let v = self.meta.iter().find(|m| m.0 == key);
            &v.unwrap_or_else(|| panic!("no {key}")).1
        }

        fn tensor(&self, name: &str) -> &(String, Vec<u64>, u32, Vec<u8>) {
            let t = self.tensors.iter().find(|t| t.0 == name);
            t.unwrap_or_else(|| panic!("no {name}"))
        }
    }

    /// The bytes of a file being read, and where reading is.
    struct Reader<'a> {
        b: &'a [u8],
        at: usize,
    }

    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> &'a [u8] {
            self.at += n;
            &self.b[self.at - n..self.at]
        }

        fn u32(&mut self) -> u32 {
            u32::from_le_bytes(self.take(4).try_into().unwrap())
        }

        fn u64(&mut self) -> u64 {
            u64::from_le_bytes(self.take(8).try_into().unwrap())
        }

        fn string(&mut self) -> String {
            let n = self.u64() as usize;
            String::from_utf8(self.take(n).to_vec()).unwrap()
        }
    }

    /// Reads `b` as a GGUF file of version 3, checking that each tensor's
    /// data starts where its offset says, aligned to 32 bytes, and that the
    /// last one ends at the end of the file.
    fn parse(b: &[u8]) -> File {
        let mut r = Reader { b, at: 0 };
        assert_eq!(r.take(4), b"GGUF");
        assert_eq!(r.u32(), 3);
        let (n_tensors, n_meta) = (r.u64(), r.u64());
        let mut meta = Vec::new();
        for _ in 0..n_meta {
            let key = r.string();
            let value = match r.u32() {
                4 => Value::U32(r.u32()),
                6 => Value::F32(f32::from_bits(r.u32())),
                7 => Value::Bool(r.take(1) == [1]),
                8 => Value::Str(r.string()),
                9 => match (r.u32(), r.u64()) {
                    (5, n) => Value::I32s((0..n).map(|_| r.u32() as i32).collect()),
                    (8, n) => Value::Strs((0..n).map(|_| r.string()).collect()),
                    (k, _) => panic!("an array of type {k}"),
                },
                k => panic!("a value of type {k}"),
            };
            meta.push((key, value));
        }
        let mut infos = Vec::new();
        for _ in 0..n_tensors {
            let name = r.string();
            let dims: Vec<u64> = (0..r.u32()).map(|_| r.u64()).collect();
            infos.push((name, dims, r.u32(), r.u64()));
        }
        let start = r.at.next_multiple_of(32);
        let (mut tensors, mut end) = (Vec::new(), start);
        for (name, dims, kind, offset) in infos {
            assert_eq!(offset % 32, 0, "{name}");
            let size = dims.iter().product::<u64>() as usize * if kind == 1 { 2 } else { 4 };
            let from = start + offset as usize;
            assert!(from >= end, "{name} overlaps the tensor before it");
            end = from + size;
            tensors.push((name, dims, kind, b[from..end].to_vec()));
        }
        assert_eq!(b.len(), end.next_multiple_of(32));
        File { meta, tensors }
    }

    fn f32s(b: &[u8]) -> Vec<f32> {
        b.chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn f16s(b: &[u8]) -> Vec<f32> {
        b.chunks(2)
            .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect()
    }

    #[test]
    fn writes_the_header_the_metadata_and_aligned_tensors() {
        let meta = vec![
            ("a.count".to_string(), Value::U32(7)),
            ("a.base".to_string(), Value::F32(0.5)),
            ("a.flag".to_string(), Value::Bool(true)),
            ("a.name".to_string(), Value::Str("é".into())),
            ("a.types".to_string(), Value::I32s(vec![1, -3])),
            (
                "a.tokens".to_string(),
                Value::Strs(vec!["x".into(), String::new()]),
            ),
        ];
        let tensors = vec![
            Tensor {
                name: "m".into(),
                shape: vec![2, 3],
                f16: true,
                values: Box::new(|| Cow::Owned(vec![1.0, -2.0, 0.5, 0.25, 65504.0, 0.0])),
            },
            Tensor {
                name: "v".into(),
                shape: vec![5],
                f16: false,
                values: Box::new(|| Cow::Owned(vec![0.1, 0.2, 0.3, 0.4, 1e10])),
            },
        ];
        let mut b = Vec::new();
        write(&mut b, &meta, &tensors).unwrap();
        let f = parse(&b);
        assert_eq!(f.meta, meta);
        let (m, v) = (&f.tensors[0], &f.tensors[1]);
        // Axes go innermost first, and the 12 bytes of `m` take 32.
        assert_eq!((&m.0[..], &m.1[..], m.2), ("m", &[3, 2][..], 1));
        assert_eq!(f16s(&m.3), [1.0, -2.0, 0.5, 0.25, 65504.0, 0.0]);
        assert_eq!((&v.0[..], &v.1[..], v.2), ("v", &[5][..], 0));
        assert_eq!(f32s(&v.3), [0.1, 0.2, 0.3, 0.4, 1e10]);
    }

    #[test]
    fn every_f16_value_round_trips() {
        for h in 0..=u16::MAX {
            let x = f16_to_f32(h);
            if !x.is_nan() {
                assert_eq!(to_f16(x), h, "{x}");
            }
        }
        assert!(fits_f16(&[65504.0, -65519.0, f32::INFINITY]));
        assert!(!fits_f16(&[1.0, -65520.0]));
    }

    #[test]
    fn rope_rows_interleave_the_halves_of_each_head() {
        // Two heads of four rows of two values.
        let w: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let rows = [0., 1., 4., 5., 2., 3., 6., 7.];
        let want: Vec<f32> = rows.iter().chain(&rows.map(|x| x + 8.)).copied().collect();
        assert_eq!(rope_rows(&w, 2, 2), want);
    }

    #[test]
    fn rope_factors_scale_as_llama_3() {
        // Llama 3.2's RoPE: the fastest pairs keep their frequency, the
        // slowest turn 32 times slower and those between are blended.
        let r = Llama3Rope {
            factor: 32.0,
            low: 1.0,
            high: 4.0,
            old: 8192.0,
        };
        let f = rope_factors(&r, 500000.0, 64);
        assert_eq!(f.len(), 32);
        assert_eq!(f[..15], [1.0; 15]);
        assert_eq!(f[18..], [32.0; 14]);
        let mid = f[15..18].to_vec();
        assert!(mid.windows(2).all(|w| w[0] < w[1]), "{mid:?}");
        assert!(mid.iter().all(|&x| x > 1.0 && x < 32.0), "{mid:?}");
    }

    /// A byte-level tokenizer.json with the `Digits` pre-tokenizer, as
    /// SmolLM2's, and three added tokens: a special one, one that is not
    /// special and one that looks special.
    const TOKENIZER: &str = r#"{
        "added_tokens": [
            {"id": 4, "content": "<|endoftext|>", "special": true},
            {"id": 5, "content": "<think>", "special": false},
            {"id": 6, "content": "<|im_end|>", "special": false}],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Digits", "individual_digits": true},
            {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}]},
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "Ġ": 3},
                  "merges": ["a b"]}}"#;

    /// Writes a model directory with `config` and [`TOKENIZER`] for test
    /// `name` and returns it.
    fn model_dir(name: &str, config: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("frugl-gguf-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        std::fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
        let tc = r#"{"bos_token": "<|endoftext|>", "eos_token": {"content": "<|im_end|>"},
                     "pad_token": null, "chat_template": "{{ messages }}"}"#;
        std::fs::write(dir.join("tokenizer_config.json"), tc).unwrap();
        dir
    }

    /// The tensors of a model with `names` and `shapes`, each tensor's
    /// values counting up from 0.
    fn hf_tensors<'a>(list: &'a [(String, Vec<usize>, Vec<f32>)]) -> Vec<Out<'a>> {
        list.iter()
            .map(|(name, shape, values)| Out {
                name: name.clone(),
                shape: shape.clone(),
                data: Box::new(move || Cow::Borrowed(&values[..])),
            })
            .collect()
    }

    /// The Hugging Face tensors of a model of `layers` layers with these
    /// sizes, with Qwen3's query and key norms if `qk_norm` and a head of
    /// its own unless `tied`.
    fn hf_model(
        [v, d, h, q, kv, hs]: [usize; 6],
        qk_norm: bool,
        tied: bool,
    ) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut list = vec![("model.embed_tokens.weight".to_string(), vec![v, d])];
        let layer = [
            ("input_layernorm.weight", vec![d]),
            ("self_attn.q_proj.weight", vec![q, d]),
            ("self_attn.k_proj.weight", vec![kv, d]),
            ("self_attn.v_proj.weight", vec![kv, d]),
            ("self_attn.o_proj.weight", vec![d, q]),
            ("post_attention_layernorm.weight", vec![d]),
            ("mlp.gate_proj.weight", vec![h, d]),
            ("mlp.up_proj.weight", vec![h, d]),
            ("mlp.down_proj.weight", vec![d, h]),
        ];
        for (name, shape) in layer {
            list.push((format!("model.layers.0.{name}"), shape));
        }
        if qk_norm {
            list.push(("model.layers.0.self_attn.q_norm.weight".into(), vec![hs]));
            list.push(("model.layers.0.self_attn.k_norm.weight".into(), vec![hs]));
        }
        list.push(("model.norm.weight".into(), vec![d]));
        if !tied {
            list.push(("lm_head.weight".into(), vec![v, d]));
        }
        list.into_iter()
            .map(|(n, s)| {
                let values = (0..s.iter().product::<usize>()).map(|i| i as f32).collect();
                (n, s, values)
            })
            .collect()
    }

    const LLAMA: &str = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 8,
        "intermediate_size": 6, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 1, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "max_position_embeddings": 64, "tie_word_embeddings": true, "vocab_size": 8,
        "bos_token_id": 1, "eos_token_id": 2,
        "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                         "high_freq_factor": 4.0, "original_max_position_embeddings": 32}}"#;

    #[test]
    fn writes_a_llama_model_as_llama_cpp_names_and_lays_it_out() {
        let dir = model_dir("llama", LLAMA);
        let list = hf_model([8, 8, 6, 8, 4, 4], false, true);
        let path = dir.join("model.gguf");
        write_gguf(&path, &dir, &hf_tensors(&list)).unwrap();
        let f = parse(&std::fs::read(&path).unwrap());
        let u32_ = |key: &str| match f.get(key) {
            Value::U32(n) => *n,
            v => panic!("{key} is {v:?}"),
        };
        assert_eq!(f.get("general.architecture"), &Value::Str("llama".into()));
        let counts = [
            ("context_length", 64),
            ("embedding_length", 8),
            ("feed_forward_length", 6),
            ("block_count", 1),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 4),
            ("rope.dimension_count", 4),
            ("vocab_size", 8),
        ];
        for (key, n) in counts {
            assert_eq!(u32_(&format!("llama.{key}")), n, "{key}");
        }
        assert_eq!(f.get("llama.rope.freq_base"), &Value::F32(10000.0));
        assert_eq!(
            f.get("llama.attention.layer_norm_rms_epsilon"),
            &Value::F32(1e-5)
        );
        assert_eq!(f.get("tokenizer.ggml.model"), &Value::Str("gpt2".into()));
        assert_eq!(f.get("tokenizer.ggml.pre"), &Value::Str("smollm".into()));
        let tokens = [
            "a",
            "b",
            "ab",
            "\u{120}",
            "<|endoftext|>",
            "<think>",
            "<|im_end|>",
            "[PAD7]",
        ];
        assert_eq!(
            f.get("tokenizer.ggml.tokens"),
            &Value::Strs(tokens.map(String::from).to_vec())
        );
        assert_eq!(
            f.get("tokenizer.ggml.token_type"),
            &Value::I32s(vec![1, 1, 1, 1, 3, 4, 3, 5])
        );
        assert_eq!(
            f.get("tokenizer.ggml.merges"),
            &Value::Strs(vec!["a b".into()])
        );
        // tokenizer_config.json names the begin and end tokens. The config's
        // `bos_token_id` and `eos_token_id` come after them.
        assert_eq!(u32_("tokenizer.ggml.bos_token_id"), 4);
        assert_eq!(u32_("tokenizer.ggml.eos_token_id"), 6);
        assert!(
            !f.meta
                .iter()
                .any(|m| m.0 == "tokenizer.ggml.padding_token_id")
        );
        assert_eq!(f.get("tokenizer.ggml.add_bos_token"), &Value::Bool(false));
        assert_eq!(
            f.get("tokenizer.chat_template"),
            &Value::Str("{{ messages }}".into())
        );

        let names: Vec<&str> = f.tensors.iter().map(|t| t.0.as_str()).collect();
        let want = [
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "output_norm.weight",
            "rope_freqs.weight",
        ];
        assert_eq!(names, want);
        let embd = f.tensor("token_embd.weight");
        assert_eq!((&embd.1[..], embd.2), (&[8, 8][..], 1));
        assert_eq!(f16s(&embd.3), list[0].2);
        let norm = f.tensor("blk.0.attn_norm.weight");
        assert_eq!((&norm.1[..], norm.2), (&[8][..], 0));
        assert_eq!(f32s(&norm.3), list[1].2);
        // The two heads of 4 rows of q_proj, and the one of k_proj, have
        // their rows in the order 0, 2, 1, 3.
        let rows = |w: &[f32], order: &[usize]| -> Vec<f32> {
            order
                .iter()
                .flat_map(|&r| w[r * 8..][..8].to_vec())
                .collect()
        };
        let q = f.tensor("blk.0.attn_q.weight");
        assert_eq!(f16s(&q.3), rows(&list[2].2, &[0, 2, 1, 3, 4, 6, 5, 7]));
        let k = f.tensor("blk.0.attn_k.weight");
        assert_eq!(f16s(&k.3), rows(&list[3].2, &[0, 2, 1, 3]));
        assert_eq!(f16s(&f.tensor("blk.0.attn_v.weight").3), list[4].2);
        let rope = f.tensor("rope_freqs.weight");
        assert_eq!((&rope.1[..], rope.2), (&[2][..], 0));
        assert_eq!(f32s(&rope.3), [1.0, 8.0]);
    }

    #[test]
    fn writes_a_qwen3_model_with_its_norms_and_rows_as_they_are() {
        let config = r#"{"architectures": ["Qwen3ForCausalLM"], "hidden_size": 8,
            "intermediate_size": 6, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "num_hidden_layers": 1, "rms_norm_eps": 1e-06,
            "rope_theta": 1000000, "max_position_embeddings": 64,
            "tie_word_embeddings": false, "vocab_size": 7, "use_sliding_window": false}"#;
        let dir = model_dir("qwen3", config);
        let list = hf_model([7, 8, 6, 16, 8, 8], true, false);
        let path = dir.join("model.gguf");
        write_gguf(&path, &dir, &hf_tensors(&list)).unwrap();
        let f = parse(&std::fs::read(&path).unwrap());
        assert_eq!(f.get("general.architecture"), &Value::Str("qwen3".into()));
        assert_eq!(f.get("qwen3.attention.key_length"), &Value::U32(8));
        assert_eq!(f.get("qwen3.embedding_length"), &Value::U32(8));
        let q = f.tensor("blk.0.attn_q.weight");
        assert_eq!((&q.1[..], f16s(&q.3)), (&[8, 16][..], list[2].2.clone()));
        let qn = f.tensor("blk.0.attn_q_norm.weight");
        assert_eq!((&qn.1[..], qn.2), (&[8][..], 0));
        assert_eq!(f16s(&f.tensor("output.weight").3), list[13].2);
        assert!(!f.tensors.iter().any(|t| t.0 == "rope_freqs.weight"));
    }

    /// llama.cpp refuses a file that does not say how long its context is.
    #[test]
    fn writes_the_default_context_of_a_config_that_has_none() {
        let positions = r#""max_position_embeddings": 64, "tie"#;
        assert!(LLAMA.contains(positions));
        let llama = LLAMA.replace(positions, "\"tie");
        let qwen3 = llama.replace("LlamaForCausalLM", "Qwen3ForCausalLM");
        for (name, config, length) in [("llama", &llama, 2048), ("qwen3", &qwen3, 32768)] {
            let config = text_config(config.as_bytes()).unwrap();
            let (c, arch) = model(&config).unwrap();
            assert_eq!(arch, name);
            let meta = model_meta(&c, arch, None).unwrap();
            let key = format!("{name}.context_length");
            let value = meta.iter().find(|m| m.0 == key).map(|m| &m.1);
            assert_eq!(value, Some(&Value::U32(length)));
        }
    }

    #[test]
    fn writes_a_qwen2_model_with_its_biases_and_rows_as_they_are() {
        let config = r#"{"architectures": ["Qwen2ForCausalLM"], "hidden_size": 8,
            "intermediate_size": 6, "num_attention_heads": 2, "num_key_value_heads": 1,
            "num_hidden_layers": 1, "rms_norm_eps": 1e-06, "rope_theta": 1000000,
            "max_position_embeddings": 64, "tie_word_embeddings": true, "vocab_size": 8,
            "use_sliding_window": false}"#;
        let dir = model_dir("qwen2", config);
        let mut list = hf_model([8, 8, 6, 8, 4, 4], false, true);
        let path = dir.join("model.gguf");
        assert_eq!(
            write_gguf(&path, &dir, &hf_tensors(&list)).unwrap_err(),
            "the model has no tensor `model.layers.0.self_attn.q_proj.bias`"
        );
        for (name, n) in [("q", 8), ("k", 4), ("v", 4)] {
            let bias = (0..n).map(|i| i as f32 + 0.5).collect();
            let name = format!("model.layers.0.self_attn.{name}_proj.bias");
            list.push((name, vec![n], bias));
        }
        write_gguf(&path, &dir, &hf_tensors(&list)).unwrap();
        let f = parse(&std::fs::read(&path).unwrap());
        assert_eq!(f.get("general.architecture"), &Value::Str("qwen2".into()));
        assert_eq!(f.get("qwen2.block_count"), &Value::U32(1));
        assert_eq!(f16s(&f.tensor("blk.0.attn_q.weight").3), list[2].2);
        assert_eq!(f16s(&f.tensor("blk.0.attn_k.weight").3), list[3].2);
        for (name, want) in [("q", &list[11]), ("k", &list[12]), ("v", &list[13])] {
            let bias = f.tensor(&format!("blk.0.attn_{name}.bias"));
            assert_eq!((&bias.1[..], bias.2), (&[want.1[0] as u64][..], 0));
            assert_eq!(f32s(&bias.3), want.2);
        }
    }

    #[test]
    fn other_models_and_tensors_are_refused() {
        let error = |name: &str, config: &str, list: &[(String, Vec<usize>, Vec<f32>)]| {
            let dir = model_dir(name, config);
            let e = write_gguf(&dir.join("model.gguf"), &dir, &hf_tensors(list)).unwrap_err();
            assert!(!dir.join("model.gguf").exists());
            e
        };
        let list = hf_model([8, 8, 6, 8, 4, 4], false, true);
        let mistral = LLAMA.replace("LlamaForCausalLM", "MistralForCausalLM");
        assert!(error("mistral", &mistral, &list).ends_with(
            "the model is MistralForCausalLM. GGUF export supports llama, qwen2 and qwen3 models"
        ));
        let mut lora = list.clone();
        lora.push(("q_lora_a".into(), vec![2], vec![0.0; 2]));
        assert_eq!(
            error("lora", LLAMA, &lora),
            "`q_lora_a` is not a tensor of a Llama model with this config"
        );
        let mut short = list.clone();
        short.pop();
        assert_eq!(
            error("short", LLAMA, &short),
            "the model has no tensor `model.norm.weight`"
        );
        let mut wide = list.clone();
        wide[0].1 = vec![9, 8];
        assert_eq!(
            error("wide", LLAMA, &wide),
            "`model.embed_tokens.weight` is [9, 8], and the config gives it [8, 8]"
        );
        // A count in the config asks for no memory before the embedding
        // shows that it is right.
        let many = LLAMA.replace("\"vocab_size\": 8", "\"vocab_size\": 4000000000");
        assert_eq!(
            error("many", &many, &list),
            "`model.embed_tokens.weight` is [8, 8], and the config gives it [4000000000, 8]"
        );
        let small = LLAMA.replace("\"vocab_size\": 8", "\"vocab_size\": 6");
        assert!(
            error("small", &small, &list).contains("the tokenizer has 7 tokens, more than the 6")
        );
    }
}
