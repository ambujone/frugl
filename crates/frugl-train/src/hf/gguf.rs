//! GGUF files, which llama.cpp, Ollama and LM Studio read: a Hugging Face
//! Llama, Qwen2.5, Qwen3, Qwen3 MoE, Qwen 3.5 or Gemma 3 text model as one
//! file, with its config, tokenizer and chat template, as llama.cpp's
//! `convert_hf_to_gguf.py` writes it.
//!
//! A GGUF file of version 3 holds, little-endian: the magic `GGUF`, the
//! version as a `u32`, the number of tensors and of metadata entries as
//! `u64`, the metadata entries, then for each tensor its name, its number
//! of axes as a `u32`, its axes as `u64` with the innermost first, its type
//! as a `u32` and the offset of its data as a `u64`. The data of the
//! tensors comes after that, each tensor's padded to 32 bytes. A string is
//! its length as a `u64` and its UTF-8 bytes.
//!
//! The tensors take llama.cpp's names. Matrices are f16 or bf16, and norms and
//! vectors f32 as llama.cpp keeps them. A matrix with a value too large for
//! f16 is f32 in an f16 file. llama.cpp turns the pairs of channels `(i, i + R)` of a
//! Llama head where Hugging Face's Llama turns `(2i, 2i + 1)`, so the rows
//! of each head of `q_proj` and `k_proj` are reordered to match. Qwen2.5,
//! Qwen3 and Gemma 3 turn the same pairs in both. Gemma's RMSNorm scales by
//! `1 + w`, and its norms hold that sum here.
//!
//! The Gated DeltaNet of a Qwen 3.5 has `-exp(A_log)` here, one matrix for
//! `in_proj_qkv` and `in_proj_z` and one for `in_proj_b` and `in_proj_a`.
//! Hugging Face has the value heads of a key head next to each other. llama.cpp
//! repeats the key heads as a whole, so the first value head of each key head
//! comes first here, then the second of each.
//!
//! A small file has its matrices in ggml's blocks of 32 values with one f16
//! scale each: Q8_0 with a code of 8 bits per value, or Q5_0 and Q4_0 with 5
//! and 4.
//! Rounding each value to the nearest code would undo a LoRA that trained on
//! q4 weights: those lie on a grid, the update moves most of them by a small
//! part of a step, and the nearest value of the grid is then the one without
//! the update. So a Q5_0 block has half the scale of the q4 block,
//! which then holds the frozen weights exactly, and [`Rounding`] picks the
//! codes of a row so that their errors add up to about nothing in what LoRA
//! reads of the input.
//!
//! The tensors are made and written one after another, so the memory that a
//! file takes is that of its largest tensor. How a tensor is stored follows
//! from its values, so the header is written again at the end.
//!
//! The tokenizer is a byte-level BPE, which llama.cpp calls `gpt2` and
//! whose pre-tokenizer it picks by name, or SentencePiece's BPE, which it
//! calls `llama`. That one has a score for each token in place of merges.

use super::{Arch, Llama3Rope, gemma3, hf_longest, qwen3_5, read, text_config};
use crate::json::{Json, quote};
use crate::native::in_parallel;
use crate::safetensors::{Out, Values, bf16_to_f32, f16_to_f32};
use crate::tokenizer::{ByteLevel, Pieces, Split, Tokenizer};
use crate::{Weights, io_message, write_file};
use frugl_interp::{round_values, to_bf16, to_f16};
use frugl_ir::{DType, QBLOCK};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::{self, Seek, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

mod adapter;
mod blocks;
mod families;
mod import;
mod iq;
mod kept;
mod ternary;
mod tokenizer;
pub(crate) use adapter::{Added, layers, write_adapter};
pub(crate) use import::{Kept as InGguf, open_gguf, rows as gguf_rows};
pub use import::{gguf_files, gguf_in, import_gguf, keep_norms, store_as_gguf};
pub use kept::{Kept, kept};

/// The names and values at the start of a file.
type Metadata = Vec<(String, Value)>;

/// What a small file needs besides the merged tensors.
pub(crate) struct Small<'a> {
    /// The tensors as LoRA learned next to them, without its updates.
    pub base: Vec<Out<'a>>,
    /// The `a` of the update of each tensor that has one, under the name of
    /// the tensor: a row for each value that LoRA reads of the input.
    pub reads: Vec<Out<'a>>,
}

/// Writes the model whose tensors under Hugging Face's names are
/// `tensors`, with the `config.json`, `tokenizer.json` and chat template
/// in `dir`, to the GGUF file `path`, whose matrices are stored as `weights`
/// says. The chat template says what the model learned with, see
/// [`crate::told`]. q4 is Q5_0 and Q4_0 there. q8 and q4 need `small`. Returns the
/// tensors with less than f32, for [`Rounded::read`].
pub(crate) fn write_gguf<'a, 'b: 'a>(
    path: &Path,
    dir: &Path,
    tensors: &'a [Out<'b>],
    weights: Weights,
    small: Option<&'a Small<'b>>,
    learned: &crate::Usual,
) -> Result<Vec<Rounded>, String> {
    let (c, mut meta) = metadata(dir, true)?;
    for (key, value) in &mut meta {
        if let ("tokenizer.chat_template", Value::Str(text)) = (key.as_str(), value) {
            let tk = Tokenizer::read(&dir.join("tokenizer.json"))?;
            *text = crate::told(text, &tk, learned).unwrap_or(std::mem::take(text));
        }
    }
    // The numbers of llama.cpp's `llama_ftype`.
    let (finest, file_type) = match weights {
        Weights::F32 => (Stored::F32, 0),
        Weights::F16 => (Stored::F16, 1),
        Weights::Bf16 => (Stored::Bf16, 32),
        Weights::Q8 => (Stored::Q8_0, 7),
        Weights::Q4 => (Stored::Q5_0, 8),
        Weights::Ternary => {
            return Err("a whole GGUF file takes --weights bf16, f16, q8 or q4".into());
        }
    };
    let list = model_tensors(&c, tensors, finest, small)?;
    // After the name of the architecture.
    meta.insert(1, ("general.file_type".into(), Value::U32(file_type)));
    if small.is_some() {
        // The GGUF format asks for it in a file with blocks.
        let version = "general.quantization_version".into();
        meta.push((version, Value::U32(BLOCKS_VERSION)));
    }
    // The embedding has the rows that the config says by now.
    pad_tokens(&mut meta, c.vocab as usize);
    let mut places = Vec::new();
    write_file(path, |w| {
        places = write(w, &meta, &list)
            .map_err(|e| format!("{}: {}", path.display(), io_message(&e)))?;
        Ok(())
    })?;
    let mut rounded = Vec::new();
    for (t, (kind, mut start)) in list.into_iter().zip(places) {
        if kind == Stored::F32 {
            continue;
        }
        let cols = t.cols();
        for p in t.parts {
            let elems = p.rows * cols;
            rounded.push(Rounded {
                name: p.from,
                elems,
                change: p.change,
                kind,
                start,
            });
            start += kind.bytes(elems) as u64;
        }
    }
    Ok(rounded)
}

/// A tensor with less than f32 in a file that [`write_gguf`] wrote.
#[derive(Debug)]
pub(crate) struct Rounded {
    /// Its name in Hugging Face's file.
    pub name: String,
    elems: usize,
    change: Change,
    kind: Stored,
    /// Where its data starts in the file.
    start: u64,
}

impl Rounded {
    /// The values that the file has for the tensor, in the order of
    /// Hugging Face's file.
    pub fn read(&self, file: &mut (impl io::Read + io::Seek)) -> io::Result<Vec<f32>> {
        let mut bytes = vec![0; self.kind.bytes(self.elems)];
        file.seek(io::SeekFrom::Start(self.start))?;
        file.read_exact(&mut bytes)?;
        Ok(self.change.undo(self.kind.values(&bytes)))
    }
}

/// The values in the blocks `b` of `kind`, as ggml reads them. See
/// [`Rounding::row`].
fn block_values(kind: Stored, b: &[u8]) -> Vec<f32> {
    let half = -kind.lowest();
    let mut out = Vec::with_capacity(b.len() / kind.bytes(QBLOCK) * QBLOCK);
    for b in b.chunks(kind.bytes(QBLOCK)) {
        if kind == Stored::Q8_0 {
            let scale = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            out.extend(b[2..].iter().map(|&c| f32::from(c as i8) * scale));
            continue;
        }
        let (head, low) = b.split_at(b.len() - QBLOCK / 2);
        let scale = f16_to_f32(u16::from_le_bytes([head[0], head[1]]));
        let high = match head {
            [_, _, bits @ ..] if bits.len() == 4 => {
                u32::from_le_bytes([bits[0], bits[1], bits[2], bits[3]])
            }
            _ => 0,
        };
        out.extend((0..QBLOCK).map(|i| {
            let low = low[i % (QBLOCK / 2)] >> (i / (QBLOCK / 2) * 4) & 15;
            (f32::from(low | ((high >> i & 1) as u8) << 4) - half) * scale
        }));
    }
    out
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
            ("tokenizer.ggml.scores", Value::F32s(scores)) => scores.resize(vocab, -1000.0),
            _ => {}
        }
    }
}

/// The model in `dir` and the metadata of its file, which has no tokenizer
/// without `tokenizer`. [`pad_tokens`] adds the tokens that the tokenizer
/// does not have.
fn metadata(dir: &Path, tokenizer: bool) -> Result<(Model, Metadata), String> {
    let path = dir.join("config.json");
    let err = |e: String| format!("{}: {e}", path.display());
    let bytes = std::fs::read(&path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => format!(
            "no {}: put the config.json of the model that the program starts from there",
            path.display()
        ),
        _ => err(io_message(&e)),
    })?;
    let config = text_config(&bytes).map_err(err)?;
    let c = model(&config).map_err(err)?;
    let mut meta = model_meta(&c, hf_longest(&bytes).map_err(err)?)?;
    if tokenizer {
        let path = dir.join("tokenizer.json");
        let tk = Tokenizer::read(&path)?;
        meta.extend(tokenizer_meta(&c, &tk, &path, &config)?);
    }
    Ok((c, meta))
}

/// ggml's `GGML_QNT_VERSION`, the version of the format of its blocks.
const BLOCKS_VERSION: u32 = 2;

/// What a file needs from a config.
#[derive(Debug)]
struct Model {
    kind: Kind,
    vocab: u64,
    hidden: u64,
    layers: u64,
    heads: u64,
    kv_heads: u64,
    /// Channels of a head.
    head: u64,
    mlp: u64,
    /// The base of RoPE.
    theta: f64,
    eps: f64,
    tied: bool,
}

/// The kinds of model, with what only one of them has.
#[derive(Clone, Debug)]
enum Kind {
    Llama {
        scaling: Option<Llama3Rope>,
    },
    Qwen2,
    Qwen3,
    /// Each layer has `experts` MLPs, and a token goes through `top` of them.
    Qwen3Moe {
        experts: u64,
        top: u64,
    },
    Gemma3 {
        /// The tokens of the sliding window.
        window: u64,
        /// What the positions of the layers with full attention are divided
        /// by.
        factor: f64,
    },
    Qwen3_5(Hybrid),
}

/// What a Qwen 3.5 has besides the sizes of a Qwen3.
#[derive(Clone, Debug)]
struct Hybrid {
    /// Whether each layer has full attention rather than a Gated DeltaNet.
    full: Vec<bool>,
    /// The `full_attention_interval` of the config.
    every: u64,
    /// Channels of a head that RoPE turns.
    rotary: u64,
    /// The pairs of channels that turn by the time, the height, the width and
    /// a fourth axis.
    sections: Vec<i32>,
    /// The heads of a Gated DeltaNet for keys and the channels of each.
    key: [u64; 2],
    /// Those for values.
    value: [u64; 2],
    /// The tokens that its convolution reads.
    conv: u64,
}

impl Kind {
    /// llama.cpp's name of the architecture.
    fn arch(&self) -> &'static str {
        match self {
            Kind::Llama { .. } => "llama",
            Kind::Qwen2 => "qwen2",
            Kind::Qwen3 => "qwen3",
            Kind::Qwen3Moe { .. } => "qwen3moe",
            Kind::Gemma3 { .. } => "gemma3",
            Kind::Qwen3_5(_) => "qwen35",
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Kind::Llama { .. } => "Llama",
            Kind::Qwen2 => "Qwen2.5",
            Kind::Qwen3 => "Qwen3",
            Kind::Qwen3Moe { .. } => "Qwen3 MoE",
            Kind::Gemma3 { .. } => "Gemma 3",
            Kind::Qwen3_5(_) => "Qwen 3.5",
        }
    }
}

/// The Gemma 3 text model of `config`. Fails for what llama.cpp does in
/// another way without saying so: it takes the pattern of the layers, the
/// base of RoPE in those with a sliding window and the scale of the attention
/// scores from the sizes that Google released.
fn gemma3_model(config: &Json) -> Result<Model, String> {
    let c = gemma3::read(config)?;
    let other = |field: &str, what: &str| {
        Err(format!(
            "llama.cpp runs a Gemma 3 only with {what}, and `{field}` of this one differs"
        ))
    };
    if c.full
        .iter()
        .zip(1..)
        .any(|(&full, l)| full != (l % 6 == 0))
    {
        return other("layer_types", "full attention in every sixth layer");
    }
    if (c.local_rope.base, c.local_rope.factor) != (10_000.0, 1.0) {
        return other(
            "rope_local_base_freq",
            "a RoPE base of 10000 and no scaling in the layers with a sliding window",
        );
    }
    // The 27B model, which llama.cpp knows by its layers.
    let scalar = match c.layers {
        62 => c.hidden as f64 / c.heads as f64,
        _ => c.head as f64,
    };
    if c.scalar != scalar {
        let what = format!("attention scores scaled by {scalar} ** -0.5");
        return other("query_pre_attn_scalar", &what);
    }
    Ok(Model {
        kind: Kind::Gemma3 {
            window: c.window,
            factor: c.rope.factor,
        },
        vocab: c.vocab,
        hidden: c.hidden,
        layers: c.layers,
        heads: c.heads,
        kv_heads: c.kv_heads,
        head: c.head,
        mlp: c.mlp,
        theta: c.rope.base,
        eps: c.eps,
        tied: c.tied,
    })
}

/// The Qwen 3.5 text model of `config`.
fn qwen3_5_model(config: &Json) -> Result<Model, String> {
    let c = qwen3_5::read(config)?;
    // llama.cpp has one size for the channels of both.
    if c.key[1] != c.value[1] {
        return Err(format!(
            "llama.cpp runs a Qwen 3.5 only with as many channels in a value head as in a key \
             head, and `linear_value_head_dim` {} is not `linear_key_head_dim` {}",
            c.value[1], c.key[1]
        ));
    }
    let sections = config
        .get("rope_parameters")
        .and_then(|r| r.get("mrope_section"));
    let mut sections = match sections {
        Some(Json::Arr(a)) => a.iter().filter_map(|n| Some(n.as_u64()? as i32)).collect(),
        // As transformers and convert_hf_to_gguf.py have it.
        _ => vec![11, 11, 10],
    };
    sections.resize(4, 0);
    let every = config.get("full_attention_interval").and_then(Json::as_u64);
    Ok(Model {
        vocab: c.vocab,
        hidden: c.hidden,
        layers: c.full.len() as u64,
        heads: c.heads,
        kv_heads: c.kv_heads,
        head: c.head,
        mlp: c.mlp,
        theta: c.theta,
        eps: c.eps,
        tied: c.tied,
        kind: Kind::Qwen3_5(Hybrid {
            full: c.full,
            every: every.unwrap_or(4),
            rotary: c.rotary,
            sections,
            key: c.key,
            value: c.value,
            conv: c.conv,
        }),
    })
}

/// The model of `config`, a `config.json`.
fn model(config: &Json) -> Result<Model, String> {
    let supported =
        "GGUF export supports Llama, Qwen2.5, Qwen3, Qwen3 MoE, Qwen 3.5 and Gemma 3 models";
    if gemma3::is_gemma3(config) {
        return gemma3_model(config);
    }
    if super::gemma4::is_gemma4(config) {
        return Err(format!("the model is Gemma4ForCausalLM. {supported}"));
    }
    if let Some(arch) = qwen3_5::arch(config) {
        return match qwen3_5::has_experts(config) {
            true => Err(format!("the model is {arch}. {supported}")),
            false => qwen3_5_model(config),
        };
    }
    if super::muse_glimmer::is_muse_glimmer(config) {
        return Err(format!("the model is a Muse Glimmer. {supported}"));
    }
    if super::gpt2::is_gpt2(config) {
        return Err(format!("the model is GPT2LMHeadModel. {supported}"));
    }
    if super::lfm3::is_lfm3(config) {
        return Err(format!("the model is Lfm3ForCausalLM. {supported}"));
    }
    if super::nemotron_h::is_nemotron_h(config) {
        return Err(format!("the model is NemotronHForCausalLM. {supported}"));
    }
    let c = read(config)?;
    let kind = match c.arch {
        Arch::Llama => Kind::Llama { scaling: c.llama3 },
        Arch::Qwen2 => Kind::Qwen2,
        Arch::Qwen3 => Kind::Qwen3,
        Arch::Qwen3Moe => {
            let moe = c.moe.expect("the reader gives it one");
            if !moe.norm {
                return Err(
                    "`norm_topk_prob` is false in the config, and llama.cpp scales the \
                     probabilities of the experts of a Qwen3 MoE to add up to 1"
                        .into(),
                );
            }
            Kind::Qwen3Moe {
                experts: moe.experts,
                top: moe.top,
            }
        }
        a => return Err(format!("the model is {}. {supported}", a.hf_name())),
    };
    if c.yarn.is_some() {
        return Err(
            "the model scales RoPE with YaRN, which frugl does not write to a GGUF file".into(),
        );
    }
    if c.window.is_some() {
        return Err(format!(
            "the model has a sliding window, which llama.cpp's {} does not apply",
            kind.arch()
        ));
    }
    Ok(Model {
        kind,
        vocab: c.vocab,
        hidden: c.hidden,
        layers: c.layers,
        heads: c.heads,
        kv_heads: c.kv_heads,
        head: c.head,
        mlp: c.mlp,
        theta: c.theta,
        eps: c.eps,
        tied: c.tied,
    })
}

/// The metadata of the model `c`, whose longest context is `context`.
fn model_meta(c: &Model, context: Option<usize>) -> Result<Metadata, String> {
    let arch = c.kind.arch();
    // llama.cpp does not load a file without it. These are what transformers
    // takes for a config that does not say.
    let default = match &c.kind {
        Kind::Llama { .. } => 2048,
        Kind::Qwen2 | Kind::Qwen3 | Kind::Qwen3Moe { .. } => 32768,
        Kind::Gemma3 { .. } => gemma3::POSITIONS,
        Kind::Qwen3_5(_) => qwen3_5::POSITIONS,
    };
    let context = context.map_or(default, |n| n as u64);
    let mut meta = vec![("general.architecture".into(), Value::Str(arch.into()))];
    let window = match c.kind {
        Kind::Gemma3 { window, .. } => Some(window),
        _ => None,
    };
    let hybrid = match &c.kind {
        Kind::Qwen3_5(h) => Some(h),
        _ => None,
    };
    let (experts, top) = match c.kind {
        Kind::Qwen3Moe { experts, top } => (Some(experts), Some(top)),
        _ => (None, None),
    };
    let counts = [
        ("context_length", Some(context)),
        ("embedding_length", Some(c.hidden)),
        ("feed_forward_length", Some(c.mlp)),
        ("block_count", Some(c.layers)),
        ("attention.head_count", Some(c.heads)),
        ("attention.head_count_kv", Some(c.kv_heads)),
        ("attention.key_length", Some(c.head)),
        ("attention.value_length", Some(c.head)),
        (
            "rope.dimension_count",
            Some(hybrid.map_or(c.head, |h| h.rotary)),
        ),
        ("vocab_size", Some(c.vocab)),
        ("attention.sliding_window", window),
        ("expert_count", experts),
        ("expert_used_count", top),
        ("expert_feed_forward_length", experts.map(|_| c.mlp)),
        ("full_attention_interval", hybrid.map(|h| h.every)),
        ("ssm.conv_kernel", hybrid.map(|h| h.conv)),
        ("ssm.group_count", hybrid.map(|h| h.key[0])),
        ("ssm.state_size", hybrid.map(|h| h.key[1])),
        ("ssm.time_step_rank", hybrid.map(|h| h.value[0])),
        ("ssm.inner_size", hybrid.map(|h| h.value[0] * h.value[1])),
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
    if let Kind::Gemma3 { factor, .. } = c.kind
        && factor != 1.0
    {
        meta.push((
            format!("{arch}.rope.scaling.type"),
            Value::Str("linear".into()),
        ));
        meta.push((
            format!("{arch}.rope.scaling.factor"),
            Value::F32(factor as f32),
        ));
    }
    if let Some(h) = hybrid {
        let recurrent = h.full.iter().map(|full| !full).collect();
        meta.extend([
            (
                format!("{arch}.attention.recurrent_layers"),
                Value::Bools(recurrent),
            ),
            (
                format!("{arch}.rope.dimension_sections"),
                Value::I32s(h.sections.clone()),
            ),
        ]);
    }
    Ok(meta)
}

/// The metadata of the tokenizer `tk`, read from `path`, for the model `c`
/// of `config`, its `config.json`: its tokens, their types and its merges
/// or scores, its special tokens and the chat template next to it.
fn tokenizer_meta(
    c: &Model,
    tk: &Tokenizer,
    path: &Path,
    config: &Json,
) -> Result<Metadata, String> {
    let vocab = c.vocab as usize;
    // The token of an image is the last one of Gemma 3's tokenizer. The text
    // models have no row for it, and a chat of text never has it.
    let image = tk.added("<image_soft_token>") == u32::try_from(vocab).ok();
    let len = tk.len() - usize::from(image);
    if len > vocab {
        return Err(format!(
            "{}: the tokenizer has {len} tokens, more than the {vocab} of the model's \
             `vocab_size`",
            path.display(),
        ));
    }
    let meta = match (tk.byte_level(), tk.pieces()) {
        (Some(b), _) => byte_level_meta(b, len),
        (_, Some(p)) => pieces_meta(p, len),
        _ => Err(
            "GGUF export writes a byte-level BPE tokenizer, as SmolLM2's, Llama 3's and Qwen3's \
             are, or one like Gemma 3's, and this one is neither"
                .into(),
        ),
    };
    let mut meta = meta.map_err(|e| format!("{}: {e}", path.display()))?;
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
    if let Some((before, after)) = tk.around() {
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

// llama.cpp's types of tokens. An unused one is a token that the tokenizer
// does not have.
const NORMAL: i32 = 1;
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const USER: i32 = 4;
const UNUSED: i32 = 5;
const BYTE: i32 = 6;

/// The metadata of the first `len` tokens of the byte-level BPE `b`.
fn byte_level_meta(b: ByteLevel, len: usize) -> Result<Metadata, String> {
    // The names of llama.cpp's pre-tokenizers that split text as these do.
    let pre = match b.split {
        Split::Gpt2 { digits: false } => "gpt-2",
        Split::Gpt2 { digits: true } => "smollm",
        Split::Qwen2 => "qwen2",
        Split::Llama3 => "llama-bpe",
        Split::Qwen35 => "qwen35",
        Split::Whole | Split::Metaspace { .. } => {
            return Err(
                "GGUF export does not support a byte-level BPE without a word split".into(),
            );
        }
        Split::Groups | Split::Cased | Split::Nemotron3 => {
            return Err(
                "GGUF export does not support the word split of MiniCPM5, Muse Glimmer and \
                 Nemotron 3"
                    .into(),
            );
        }
        Split::Patterns => {
            return Err(
                "GGUF export does not support the `Split` pattern of this tokenizer.json. \
                 Export safetensors instead"
                    .into(),
            );
        }
    };
    let mut tokens = b.texts;
    // A merge can have a token that is left out.
    let merges = (b.merges.iter())
        .map(|&(x, y)| format!("{} {}", tokens[x as usize], tokens[y as usize]))
        .collect();
    tokens.truncate(len);
    let types = types(&tokens, b.added, b.special);
    Ok(vec![
        ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::Str(pre.into())),
        ("tokenizer.ggml.tokens".into(), Value::Strs(tokens)),
        ("tokenizer.ggml.token_type".into(), Value::I32s(types)),
        ("tokenizer.ggml.merges".into(), Value::Strs(merges)),
    ])
}

/// The metadata of the first `len` tokens of the SentencePiece BPE `p`.
/// llama.cpp joins the two neighbors that make the token with the highest
/// score. A tokenizer.json has the rank of each merge instead, and the
/// scores here fall by 1 from one merged token to the next, as those of
/// Gemma's `tokenizer.model` do. Added tokens are found before any merge.
fn pieces_meta(p: Pieces, len: usize) -> Result<Metadata, String> {
    let mut scores: Vec<Option<f32>> = vec![None; len];
    let (mut next, mut last) = (0.0, None);
    let merged = p.merged.iter().filter(|id| !p.added.contains(id));
    for &id in merged {
        if last == Some(id) {
            continue;
        }
        last = Some(id);
        let score = scores.get_mut(id as usize);
        if score.is_none_or(|s| s.replace(next).is_some()) {
            return Err(format!(
                "GGUF export needs the merges that make one token next to each other, and those \
                 of {:?} are not",
                p.texts[id as usize]
            ));
        }
        next -= 1.0;
    }
    let scores = scores.into_iter().enumerate().map(|(id, score)| {
        // No merge makes the others, so any score does.
        score.unwrap_or_else(|| match p.added.contains(&(id as u32)) {
            true => -1000.0,
            false => {
                next -= 1.0;
                next + 1.0
            }
        })
    });
    let scores = scores.collect();
    let mut tokens = p.texts;
    tokens.truncate(len);
    let mut types = types(&tokens, p.added, p.special);
    for ((text, kind), &byte) in tokens.iter_mut().zip(&mut types).zip(p.byte) {
        match *kind {
            NORMAL if byte => *kind = BYTE,
            // llama.cpp looks for it in the text before that gets its `▁`.
            USER => *text = text.replace('\u{2581}', " "),
            _ => {}
        }
    }
    Ok(vec![
        ("tokenizer.ggml.model".into(), Value::Str("llama".into())),
        ("tokenizer.ggml.pre".into(), Value::Str("default".into())),
        ("tokenizer.ggml.tokens".into(), Value::Strs(tokens)),
        ("tokenizer.ggml.scores".into(), Value::F32s(scores)),
        ("tokenizer.ggml.token_type".into(), Value::I32s(types)),
        // Llama 2's puts a space before a text.
        ("tokenizer.ggml.add_space_prefix".into(), Value::Bool(false)),
    ])
}

/// llama.cpp's types of `tokens`, of which `added` are added ones and
/// `special` special ones.
fn types(tokens: &[String], added: &HashSet<u32>, special: &HashSet<u32>) -> Vec<i32> {
    (0..tokens.len() as u32)
        .map(|id| match added.contains(&id) {
            true if special.contains(&id) || looks_special(&tokens[id as usize]) => CONTROL,
            true => USER,
            false => NORMAL,
        })
        .collect()
}

/// Whether convert_hf_to_gguf.py takes an added token for a control token
/// even if it is not `special`: one written as `<|...|>` and Gemma's unused
/// ones.
fn looks_special(text: &str) -> bool {
    (text.starts_with("<|") && text.ends_with("|>"))
        || (text.starts_with("<unused") && text.ends_with('>'))
        || matches!(text, "<pad>" | "<mask>")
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
/// Qwen3, after `model.layers.N.`, and in llama.cpp, after `blk.N.`. Those that a
/// model does not have have no shape in [`model_tensors`].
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

/// The names of the norms in Gemma 3's layers, whose other tensors are
/// named as in [`LAYER`]. There are norms before and after attention and the
/// MLP.
const GEMMA3_NORMS: [(&str, &str); 4] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    (
        "post_attention_layernorm.weight",
        "post_attention_norm.weight",
    ),
    ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
    ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
];

/// The names of the tensors in a Qwen 3.5's layer with a Gated DeltaNet that
/// have one tensor each in the other file. The norms and the MLP are named as in
/// [`LAYER`] but for the second norm.
const DELTA: [(&str, &str); 5] = [
    ("linear_attn.A_log", "ssm_a"),
    ("linear_attn.dt_bias", "ssm_dt.bias"),
    ("linear_attn.conv1d.weight", "ssm_conv1d.weight"),
    ("linear_attn.norm.weight", "ssm_norm.weight"),
    ("linear_attn.out_proj.weight", "ssm_out.weight"),
];

/// A tensor of the GGUF file and what it is made of.
#[derive(Clone)]
struct Want {
    gguf: String,
    shape: Vec<usize>,
    /// Whether it is f32 whatever the matrices are.
    f32: bool,
    /// The tensors of Hugging Face's file whose rows it has, one after another.
    parts: Vec<Piece>,
}

/// A tensor in Hugging Face's file: its name, its shape and what becomes of it.
#[derive(Clone)]
struct Piece {
    hf: String,
    shape: Vec<usize>,
    change: Change,
}

/// What a tensor has here that it does not have in Hugging Face's file.
#[derive(Clone, PartialEq, Debug, Default)]
struct Change {
    /// Its rows in another order.
    rows: Option<Order>,
    /// Its columns in another order.
    cols: Option<Order>,
    /// Another value for each value.
    value: Option<Other>,
    /// Its rows are the columns here. The number is that of its columns.
    turned: Option<usize>,
}

/// Another value for a value, with the way back.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Other {
    /// `1 + w`, by which some RMSNorms scale.
    PlusOne,
    /// `-exp(x)`, computed in f64, whose rounding to f32 is the nearest value.
    MinusExp,
}

impl Other {
    fn there(self, x: f32) -> f32 {
        match self {
            Other::PlusOne => x + 1.0,
            Other::MinusExp => -f64::from(x).exp() as f32,
        }
    }

    fn back(self, x: f32) -> f32 {
        match self {
            Other::PlusOne => x - 1.0,
            Other::MinusExp => {
                let y = (-f64::from(x)).ln() as f32;
                // Most models are in bf16, so a value of it that gives `x` is the one.
                let short = bf16_to_f32(to_bf16(y));
                if self.there(short) == x { short } else { y }
            }
        }
    }
}

impl Change {
    fn rows(rows: Option<Order>) -> Change {
        Change {
            rows,
            ..Change::default()
        }
    }

    fn value(value: Other) -> Change {
        Change {
            value: Some(value),
            ..Change::default()
        }
    }

    fn apply<'a>(&self, mut x: Cow<'a, [f32]>) -> Cow<'a, [f32]> {
        if let Some(order) = &self.rows {
            x = order.apply(&x).into();
        }
        if let Some(order) = &self.cols {
            x = order.apply_cols(&x).into();
        }
        if let Some(value) = self.value {
            x.to_mut().iter_mut().for_each(|x| *x = value.there(*x));
        }
        if let Some(cols) = self.turned {
            x = turn(&x, cols).into();
        }
        x
    }

    /// The tensor `x` as it is in Hugging Face's file.
    fn undo(&self, mut x: Vec<f32>) -> Vec<f32> {
        if let Some(cols) = self.turned {
            x = turn(&x, x.len() / cols);
        }
        if let Some(order) = &self.rows {
            x = order.inverse().apply(&x);
        }
        if let Some(order) = &self.cols {
            x = order.inverse().apply_cols(&x);
        }
        if let Some(value) = self.value {
            x.iter_mut().for_each(|x| *x = value.back(*x));
        }
        x
    }
}

/// The columns of `x`, `cols` in all, one after another.
fn turn(x: &[f32], cols: usize) -> Vec<f32> {
    let columns = 0..cols;
    (columns.flat_map(|c| x.iter().skip(c).step_by(cols).copied())).collect()
}

/// The rows of a matrix in another order than in Hugging Face's file: for
/// each one here, which one it is there.
#[derive(Clone, PartialEq, Debug)]
struct Order(Vec<usize>);

impl Order {
    /// The `rows` rows of a weight of `heads` heads for llama.cpp's RoPE: row
    /// `i` of the first half of a head goes to row `2i` and row `i` of the
    /// second half to row `2i + 1`, as `LlamaModel.permute` of
    /// convert_hf_to_gguf.py does.
    fn rope(rows: usize, heads: usize) -> Order {
        let half = rows / heads / 2;
        let from = (0..rows).map(|r| r - r % (2 * half) + r % (2 * half) / 2 + r % 2 * half);
        Order(from.collect())
    }

    /// The rows of the value heads of a Gated DeltaNet with `width` rows each,
    /// after `before` rows that stay: the first head of each of the `keys` key
    /// heads, then the second of each. `None` if each key head has only one.
    fn heads(before: usize, keys: usize, values: usize, width: usize) -> Option<Order> {
        let each = values / keys;
        let from = (0..values * width).map(|r| {
            let (head, row) = (r / width, r % width);
            before + (head % keys * each + head / keys) * width + row
        });
        (each > 1).then(|| Order((0..before).chain(from).collect()))
    }

    /// `x`, in the order of Hugging Face's file, in this one.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let cols = x.len() / self.0.len();
        let mut out = Vec::with_capacity(x.len());
        for &i in &self.0 {
            out.extend_from_slice(&x[i * cols..][..cols]);
        }
        out
    }

    /// [`Order::apply`] for the columns of `x`.
    fn apply_cols(&self, x: &[f32]) -> Vec<f32> {
        (x.chunks(self.0.len()))
            .flat_map(|row| self.0.iter().map(|&i| row[i]))
            .collect()
    }

    /// The order that takes this one back.
    fn inverse(&self) -> Order {
        let mut from = vec![0; self.0.len()];
        for (i, &j) in self.0.iter().enumerate() {
            from[j] = i;
        }
        Order(from)
    }
}

/// The tensors of the GGUF file of the model `c`, from `tensors`, the
/// model's tensors under Hugging Face's names, which must be exactly those
/// that the config gives the model and of the shapes it gives them. The values
/// of a matrix have as few bits as those of `finest`.
fn model_tensors<'a, 'b: 'a>(
    c: &Model,
    tensors: &'a [Out<'b>],
    finest: Stored,
    small: Option<&'a Small<'b>>,
) -> Result<Vec<Tensor<'a>>, String> {
    let want = wants(c);
    // A mixture of experts has thousands.
    let named: HashSet<&str> = (want.iter().flat_map(|w| &w.parts))
        .map(|p| &p.hf[..])
        .collect();
    if let Some(t) = tensors.iter().find(|t| !named.contains(&t.name[..])) {
        let model = c.kind.name();
        return Err(format!(
            "`{}` is not a tensor of a {model} model with this config",
            t.name
        ));
    }
    let by_name = |list: &'a [Out<'b>]| -> HashMap<&'a str, &'a Out<'b>> {
        list.iter().map(|t| (&t.name[..], t)).collect()
    };
    let tensors = by_name(tensors);
    let small = small.map(|s| (by_name(&s.base), by_name(&s.reads)));
    let mut out = Vec::with_capacity(want.len() + 1);
    for w in want {
        let mut parts = Vec::with_capacity(w.parts.len());
        for Piece { hf, shape, change } in w.parts {
            let t =
                *(tensors.get(&hf[..])).ok_or_else(|| format!("the model has no tensor `{hf}`"))?;
            if t.shape != shape {
                return Err(format!(
                    "`{hf}` is {:?}, and the config gives it {shape:?}",
                    t.shape
                ));
            }
            let changed = |t: &'a Out<'b>, change: Change| -> Values<'a> {
                Box::new(move || Ok(change.apply((t.data)()?)))
            };
            let learned = small.as_ref();
            let learned =
                learned.and_then(|(base, reads)| Some((base.get(&hf[..])?, reads.get(&hf[..])?)));
            let learned = learned.map(|(&base, &reads)| {
                // LoRA reads the input, which goes by the columns.
                let cols = Change {
                    cols: change.cols.clone(),
                    ..Change::default()
                };
                (changed(base, change.clone()), changed(reads, cols))
            });
            parts.push(Part {
                rows: shape[0],
                values: changed(t, change.clone()),
                learned,
                from: hf,
                change,
            });
        }
        out.push(Tensor {
            name: w.gguf,
            shape: w.shape,
            finest: if w.f32 { Stored::F32 } else { finest },
            parts,
        });
    }
    if let Kind::Llama { scaling: Some(r) } = &c.kind {
        let factors = rope_factors(r, c.theta, c.head as usize);
        out.push(Tensor {
            name: "rope_freqs.weight".into(),
            shape: vec![factors.len()],
            finest: Stored::F32,
            parts: vec![Part {
                from: String::new(),
                rows: factors.len(),
                change: Change::default(),
                values: Box::new(move || Ok(factors.clone().into())),
                learned: None,
            }],
        });
    }
    Ok(out)
}

/// The tensors that the file of the model `c` has.
fn wants(c: &Model) -> Vec<Want> {
    let [v, d, h, hs] = [c.vocab, c.hidden, c.mlp, c.head].map(|n| n as usize);
    let (heads, kv_heads) = (c.heads as usize, c.kv_heads as usize);
    let (q, kv) = (heads * hs, kv_heads * hs);
    let llama = matches!(c.kind, Kind::Llama { .. });
    let qwen2 = matches!(c.kind, Kind::Qwen2);
    let hybrid = match &c.kind {
        Kind::Qwen3_5(h) => Some(h),
        _ => None,
    };
    // For each tensor: its shape and, for Llama's queries and keys, the heads
    // whose rows are reordered.
    let layer_shape = |name: &str| match name {
        // The other half of a Qwen 3.5's queries is the gate of the output.
        "self_attn.q_proj.weight" if hybrid.is_some() => Some((vec![2 * q, d], None)),
        "self_attn.q_proj.weight" => Some((vec![q, d], llama.then_some(heads))),
        "self_attn.k_proj.weight" => Some((vec![kv, d], llama.then_some(kv_heads))),
        "self_attn.v_proj.weight" => Some((vec![kv, d], None)),
        "self_attn.o_proj.weight" => Some((vec![d, q], None)),
        "self_attn.q_proj.bias" => qwen2.then(|| (vec![q], None)),
        "self_attn.k_proj.bias" | "self_attn.v_proj.bias" => qwen2.then(|| (vec![kv], None)),
        "self_attn.q_norm.weight" | "self_attn.k_norm.weight" => {
            (!llama && !qwen2).then(|| (vec![hs], None))
        }
        "mlp.gate_proj.weight" | "mlp.up_proj.weight" => Some((vec![h, d], None)),
        "mlp.down_proj.weight" => Some((vec![d, h], None)),
        name if name.ends_with("layernorm.weight") => Some((vec![d], None)),
        _ => None,
    };
    // Those of Gemma and Qwen 3.5 scale by 1 + w. The norm of a Gated DeltaNet
    // is not among them.
    let plus_one = matches!(c.kind, Kind::Gemma3 { .. } | Kind::Qwen3_5(_));
    let norm = |name: &str| name.ends_with("layernorm.weight");
    let layer: Vec<_> = match &c.kind {
        Kind::Gemma3 { .. } => (GEMMA3_NORMS.into_iter())
            .chain(LAYER.into_iter().filter(|t| !norm(t.0)))
            .collect(),
        _ => LAYER.to_vec(),
    };
    let one = |hf: String, gguf: String, shape: Vec<usize>, change: Change| Want {
        gguf,
        f32: shape.len() == 1,
        parts: vec![Piece {
            hf,
            shape: shape.clone(),
            change,
        }],
        shape,
    };
    let plain = |hf: String, gguf: String, shape: Vec<usize>, heads: Option<usize>| {
        let change = match shape.len() == 1 && plus_one {
            true => Change::value(Other::PlusOne),
            false => Change::rows(heads.map(|heads| Order::rope(shape[0], heads))),
        };
        one(hf, gguf, shape, change)
    };
    let mut want = vec![plain(
        "model.embed_tokens.weight".into(),
        "token_embd.weight".into(),
        vec![v, d],
        None,
    )];
    for l in 0..c.layers as usize {
        let delta = hybrid.filter(|h| !h.full[l]);
        for &(hf, gguf) in &layer {
            if delta.is_some() && hf.starts_with("self_attn.") {
                continue;
            }
            // The MLPs of all experts are one tensor.
            if let (Kind::Qwen3Moe { experts, .. }, Some(name)) = (&c.kind, hf.strip_prefix("mlp."))
            {
                let (shape, _) = layer_shape(hf).expect("every layer has it");
                let gguf = gguf.replace(".weight", "_exps.weight");
                want.push(Want {
                    gguf: format!("blk.{l}.{gguf}"),
                    shape: [&[*experts as usize], &shape[..]].concat(),
                    f32: false,
                    parts: (0..*experts)
                        .map(|e| Piece {
                            hf: format!("model.layers.{l}.mlp.experts.{e}.{name}"),
                            shape: shape.clone(),
                            change: Change::default(),
                        })
                        .collect(),
                });
                continue;
            }
            let gguf = match gguf {
                "ffn_norm.weight" if hybrid.is_some() => "post_attention_norm.weight",
                name => name,
            };
            if let Some((shape, heads)) = layer_shape(hf) {
                want.push(plain(
                    format!("model.layers.{l}.{hf}"),
                    format!("blk.{l}.{gguf}"),
                    shape,
                    heads,
                ));
            }
        }
        if let Kind::Qwen3Moe { experts, .. } = c.kind {
            let mut router = plain(
                format!("model.layers.{l}.mlp.gate.weight"),
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![experts as usize, d],
                None,
            );
            // As llama.cpp keeps it, since it picks the experts.
            router.f32 = true;
            want.push(router);
        }
        if let Some(h) = delta {
            want.extend(delta_wants(h, l, d, &one));
        }
    }
    want.push(plain(
        "model.norm.weight".into(),
        "output_norm.weight".into(),
        vec![d],
        None,
    ));
    if !c.tied {
        want.push(plain(
            "lm_head.weight".into(),
            "output.weight".into(),
            vec![v, d],
            None,
        ));
    }
    want
}

/// The tensors of the Gated DeltaNet of layer `l`, which reads and writes `d`
/// channels. `one` makes one of a single tensor.
fn delta_wants(
    h: &Hybrid,
    l: usize,
    d: usize,
    one: &dyn Fn(String, String, Vec<usize>, Change) -> Want,
) -> Vec<Want> {
    let [[nk, hk], [nv, hv]] = [h.key, h.value].map(|x| x.map(|n| n as usize));
    let (qk, vc, conv) = (2 * nk * hk, nv * hv, h.conv as usize);
    let heads = |before, width| Order::heads(before, nk, nv, width);
    let mut want: Vec<Want> = (DELTA.into_iter())
        .map(|(hf, gguf)| {
            let (shape, change) = match gguf {
                "ssm_a" => (
                    vec![nv],
                    Change {
                        value: Some(Other::MinusExp),
                        ..Change::rows(heads(0, 1))
                    },
                ),
                "ssm_dt.bias" => (vec![nv], Change::rows(heads(0, 1))),
                "ssm_conv1d.weight" => (vec![qk + vc, 1, conv], Change::rows(heads(qk, hv))),
                "ssm_norm.weight" => (vec![hv], Change::default()),
                _ => (
                    vec![d, vc],
                    Change {
                        cols: heads(0, hv),
                        ..Change::default()
                    },
                ),
            };
            let (hf, gguf) = (format!("model.layers.{l}.{hf}"), format!("blk.{l}.{gguf}"));
            let mut want = one(hf, gguf, shape, change);
            if want.shape.len() == 3 {
                // llama.cpp has no axis of 1 there and reads it in f32.
                want.shape.remove(1);
                want.f32 = true;
            }
            want
        })
        .collect();
    // Two matrices that read the same input are one.
    for (gguf, parts) in [
        (
            "attn_qkv_gate",
            [("in_proj_qkv", qk, vc, hv), ("in_proj_z", 0, vc, hv)],
        ),
        (
            "ssm_beta_alpha",
            [("in_proj_b", 0, nv, 1), ("in_proj_a", 0, nv, 1)],
        ),
    ] {
        want.push(Want {
            gguf: format!("blk.{l}.{gguf}.weight"),
            shape: vec![parts.iter().map(|p| p.1 + p.2).sum(), d],
            f32: false,
            parts: (parts.into_iter())
                .map(|(hf, before, rows, width)| Piece {
                    hf: format!("model.layers.{l}.linear_attn.{hf}.weight"),
                    shape: vec![before + rows, d],
                    change: Change::rows(heads(before, width)),
                })
                .collect(),
        });
    }
    want
}

/// Whether every finite value of `x` stays finite in f16.
fn fits_f16(x: &[f32]) -> bool {
    // The first value that rounds to infinity.
    x.iter().all(|&x| !x.is_finite() || x.abs() < 65520.0)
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
#[derive(Clone, PartialEq, Debug)]
enum Value {
    U32(u32),
    F32(f32),
    Bool(bool),
    Bools(Vec<bool>),
    Str(String),
    I32s(Vec<i32>),
    F32s(Vec<f32>),
    Strs(Vec<String>),
}

/// How a tensor is stored, as the numbers of ggml's types. frugl writes the
/// floats, Q4_0, Q5_0 and Q8_0 and reads all of them.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Stored {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    Iq1M = 29,
    Bf16 = 30,
    Mxfp4 = 39,
    Q1_0 = 41,
    Q2_0 = 42,
    Pq2_0 = 142,
    Ptq1_0 = 143,
}

impl Stored {
    /// The one that ggml has the number `n` for.
    fn of(n: u32) -> Option<Stored> {
        use Stored::*;
        [
            F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K, Iq2Xxs, Iq2Xs, Iq3Xxs,
            Iq1S, Iq4Nl, Iq3S, Iq2S, Iq4Xs, Iq1M, Bf16, Mxfp4, Q1_0, Q2_0, Pq2_0, Ptq1_0,
        ]
        .into_iter()
        .find(|k| *k as u32 == n)
    }

    /// The values in the bytes `b`.
    fn values(self, b: &[u8]) -> Vec<f32> {
        let two = |f: fn(u16) -> f32| {
            let (halves, _) = b.as_chunks();
            halves.iter().map(|&c| f(u16::from_le_bytes(c))).collect()
        };
        match self {
            Stored::F32 => (b.as_chunks().0.iter())
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
            Stored::F16 => two(f16_to_f32),
            Stored::Bf16 => two(bf16_to_f32),
            Stored::Q4_0 | Stored::Q5_0 | Stored::Q8_0 => block_values(self, b),
            _ => blocks::values(self, b),
        }
    }

    /// The bytes of `n` values, whole blocks of them.
    fn bytes(self, n: usize) -> usize {
        n / self.block()
            * match self {
                Stored::F32 => 4,
                Stored::F16 | Stored::Bf16 => 2,
                Stored::Mxfp4 => 17,
                Stored::Q4_0 | Stored::Iq4Nl => 18,
                Stored::Q4_1 => 20,
                Stored::Q5_0 => 22,
                Stored::Q5_1 => 24,
                Stored::Q8_0 => 34,
                Stored::Q2K => 84,
                Stored::Q3K => 110,
                Stored::Q4K => 144,
                Stored::Q5K => 176,
                Stored::Q6K => 210,
                Stored::Iq4Xs => 136,
                Stored::Q1_0 | Stored::Q2_0 => 18,
                Stored::Ptq1_0 => 28,
                Stored::Pq2_0 => 34,
                Stored::Iq1S => 50,
                Stored::Iq1M => 56,
                Stored::Iq2Xxs => 66,
                Stored::Iq2Xs => 74,
                Stored::Iq2S => 82,
                Stored::Iq3Xxs => 98,
                Stored::Iq3S => 110,
            }
    }

    /// The values that are stored together, with a scale if there are several.
    fn block(self) -> usize {
        use Stored::*;
        match self {
            F32 | F16 | Bf16 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Iq4Nl | Mxfp4 => QBLOCK,
            Q1_0 | Pq2_0 | Ptq1_0 => 128,
            Q2_0 => 64,
            _ => blocks::LARGE,
        }
    }

    /// ggml's name.
    fn name(self) -> &'static str {
        use Stored::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            Q4_0 => "Q4_0",
            Q4_1 => "Q4_1",
            Q5_0 => "Q5_0",
            Q5_1 => "Q5_1",
            Q8_0 => "Q8_0",
            Q2K => "Q2_K",
            Q3K => "Q3_K",
            Q4K => "Q4_K",
            Q5K => "Q5_K",
            Q6K => "Q6_K",
            Iq1S => "IQ1_S",
            Iq1M => "IQ1_M",
            Iq2Xxs => "IQ2_XXS",
            Iq2Xs => "IQ2_XS",
            Iq2S => "IQ2_S",
            Iq3Xxs => "IQ3_XXS",
            Iq3S => "IQ3_S",
            Iq4Nl => "IQ4_NL",
            Iq4Xs => "IQ4_XS",
            Bf16 => "BF16",
            Mxfp4 => "MXFP4",
            Q1_0 => "Q1_0",
            Q2_0 => "Q2_0",
            Pq2_0 => "PQ2_0",
            Ptq1_0 => "PTQ1_0",
        }
    }

    /// Whether PrismML stores matrices of three values so.
    fn ternary(self) -> bool {
        matches!(self, Stored::Q2_0 | Stored::Pq2_0 | Stored::Ptq1_0)
    }

    /// Whether the values are in blocks with a scale.
    fn in_blocks(self) -> bool {
        self.block() > 1
    }

    /// The lowest code of a block.
    fn lowest(self) -> f32 {
        match self {
            Stored::Q4_0 => -8.0,
            Stored::Q5_0 => -16.0,
            _ => -127.0,
        }
    }

    /// The highest one.
    fn highest(self) -> f32 {
        match self {
            Stored::Q8_0 => 127.0,
            kind => -kind.lowest() - 1.0,
        }
    }
}

/// A tensor to write: its name, its shape with the outermost axis first and
/// its row-major values, which are those of its parts one after another.
struct Tensor<'a> {
    name: String,
    shape: Vec<usize>,
    /// How few bits a value may have. [`Tensor::stored`] says how many it has.
    finest: Stored,
    parts: Vec<Part<'a>>,
}

/// Rows of a tensor that are one tensor in Hugging Face's file.
struct Part<'a> {
    /// Its name there.
    from: String,
    /// The number of rows.
    rows: usize,
    /// What became of the values.
    change: Change,
    values: Values<'a>,
    /// For a tensor that LoRA adapted in a small file, its values without what
    /// LoRA learned and the `a` of the update.
    learned: Option<(Values<'a>, Values<'a>)>,
}

impl<'a> Tensor<'a> {
    fn cols(&self) -> usize {
        self.shape[self.shape.len() - 1]
    }

    /// The values of each part.
    fn values(&self) -> io::Result<Vec<Cow<'a, [f32]>>> {
        self.parts.iter().map(|p| (p.values)()).collect()
    }

    /// How the tensor whose parts have the values `x` is stored. A matrix is in
    /// blocks if it may be and its rows are whole ones: where Q5_0 may be, in
    /// Q4_0 if that holds the values exactly, as those of q4 weights without an
    /// update. See [`Small`].
    fn stored(&self, x: &[Cow<[f32]>]) -> Stored {
        match self.finest {
            Stored::F32 | Stored::Bf16 => self.finest,
            _ if !x.iter().all(|x| fits_f16(x)) => Stored::F32,
            Stored::Q5_0 | Stored::Q8_0 if !self.cols().is_multiple_of(QBLOCK) => Stored::F16,
            Stored::Q5_0
                if self.parts.iter().all(|p| p.learned.is_none()) && x.iter().all(|x| on_q4(x)) =>
            {
                Stored::Q4_0
            }
            finest => finest,
        }
    }

    /// How the tensor is stored and its bytes, without padding.
    fn encode(&self) -> io::Result<(Stored, Vec<u8>)> {
        let values = self.values()?;
        let all: usize = self.shape.iter().product();
        debug_assert_eq!(values.iter().map(|x| x.len()).sum::<usize>(), all);
        let kind = self.stored(&values);
        let mut out = Vec::with_capacity(padded(kind.bytes(all)));
        for (x, part) in values.into_iter().zip(&self.parts) {
            if kind.in_blocks() {
                let cols = self.cols();
                out.extend(match &part.learned {
                    Some((base, reads)) => {
                        Rounding::new(kind, &reads()?, cols).matrix(&x, &base()?)
                    }
                    None => Rounding::new(kind, &[], cols).matrix(&x, &x),
                });
                continue;
            }
            let (size, start) = (kind.bytes(1), out.len());
            out.resize(start + x.len() * size, 0);
            in_parallel(
                x.chunks(PART).zip(out[start..].chunks_mut(PART * size)),
                |(x, out)| match kind {
                    Stored::F32 => (x.iter().zip(out.as_chunks_mut().0))
                        .for_each(|(x, out)| *out = x.to_le_bytes()),
                    Stored::Bf16 => (x.iter().zip(out.as_chunks_mut().0))
                        .for_each(|(&x, out)| *out = to_bf16(x).to_le_bytes()),
                    _ => (x.iter().zip(out.as_chunks_mut().0))
                        .for_each(|(&x, out)| *out = to_f16(x).to_le_bytes()),
                },
            );
        }
        Ok((kind, out))
    }
}

/// The values of a tensor that a core takes at once.
const PART: usize = 1 << 16;

/// Whether q4 blocks hold `x` exactly.
fn on_q4(x: &[f32]) -> bool {
    let exact = AtomicBool::new(true);
    in_parallel(x.chunks(PART), |x| {
        if exact.load(Relaxed) && round_values(DType::Q4, x.to_vec()) != *x {
            exact.store(false, Relaxed);
        }
    });
    exact.into_inner()
}

/// How much an error of a code costs by itself, as a part of the mean square
/// of what LoRA reads of an input channel. Small values keep LoRA's input free
/// of errors but round to codes far away. Large ones round to the nearest
/// code and lose the update. Scores were the same from 1 to 10.
const NEAR: f32 = 10.0;

/// Picks the codes of a matrix. LoRA computes `(x @ a.T) @ b.T`, so what it
/// learned acts on the few numbers `x @ a.T` only. An error `e` in a row of
/// the weights adds `x @ e` to an output. The codes are picked from left to
/// right with the sum of the errors before them, `e @ a.T`, and each takes
/// back a part of it.
struct Rounding {
    kind: Stored,
    /// The numbers that LoRA reads of the input.
    rank: usize,
    /// `a` by input channel: [`Rounding::rank`] values for each.
    a: Vec<f32>,
    /// For each channel, 1 over the square of its values plus the cost.
    over: Vec<f32>,
}

impl Rounding {
    /// `a` has a row of `cols` values for each number that LoRA reads. It is
    /// empty for a matrix without an update, whose values get the nearest
    /// codes.
    fn new(kind: Stored, a: &[f32], cols: usize) -> Rounding {
        let rank = a.len() / cols;
        let a: Vec<f32> = (0..cols)
            .flat_map(|j| (0..rank).map(move |i| a[i * cols + j]))
            .collect();
        let square = |a: &[f32]| a.iter().map(|a| a * a).sum::<f32>();
        let near = NEAR * square(&a) / cols as f32;
        // Without an update, or with an `a` of zeros, there is nothing to keep.
        let over = match near == 0.0 {
            true => vec![0.0; cols],
            false => (a.chunks(rank)).map(|a| 1.0 / (square(a) + near)).collect(),
        };
        Rounding {
            kind,
            rank,
            a,
            over,
        }
    }

    /// The blocks of the matrix `x`, which is `base` without what LoRA
    /// learned.
    fn matrix(&self, x: &[f32], base: &[f32]) -> Vec<u8> {
        let cols = self.over.len();
        let row = self.kind.bytes(cols);
        let mut out = vec![0; x.len() / cols * row];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let rows = (x.len() / cols).div_ceil(threads).max(1);
        std::thread::scope(|s| {
            let parts = x.chunks(rows * cols).zip(base.chunks(rows * cols));
            for ((x, base), out) in parts.zip(out.chunks_mut(rows * row)) {
                s.spawn(move || {
                    let rows = x.chunks(cols).zip(base.chunks(cols));
                    for ((x, base), out) in rows.zip(out.chunks_mut(row)) {
                        self.row(x, base, out);
                    }
                });
            }
        });
        out
    }

    fn row(&self, x: &[f32], base: &[f32], out: &mut [u8]) {
        let (low, high) = (self.kind.lowest(), self.kind.highest());
        let mut errors = vec![0f32; self.rank];
        let blocks = x.chunks(QBLOCK).zip(base.chunks(QBLOCK));
        for (k, ((x, base), out)) in blocks
            .zip(out.chunks_mut(self.kind.bytes(QBLOCK)))
            .enumerate()
        {
            let scale = block_scale(x, base, self.kind);
            let mut codes = [0f32; QBLOCK];
            for (i, (&x, code)) in x.iter().zip(&mut codes).enumerate() {
                let j = k * QBLOCK + i;
                let a = &self.a[j * self.rank..][..self.rank];
                let sum: f32 = a.iter().zip(&errors).map(|(a, e)| a * e).sum();
                let want = x - sum * self.over[j];
                let q = if scale == 0.0 { 0.0 } else { want / scale };
                let q = (q + 0.5).floor().clamp(low, high);
                *code = q;
                let error = q * scale - x;
                errors.iter_mut().zip(a).for_each(|(e, a)| *e += error * a);
            }
            out[..2].copy_from_slice(&to_f16(scale).to_le_bytes());
            if self.kind == Stored::Q8_0 {
                let codes = codes.iter().map(|&q| q as i8 as u8);
                out[2..].iter_mut().zip(codes).for_each(|(o, c)| *o = c);
                continue;
            }
            // As ggml packs them: the scale, for Q5_0 the high bits of the
            // codes, then byte `i` with the low bits of code `i` and above
            // them those of code `i + 16`.
            let codes = codes.map(|q| (q - low) as u8);
            let (head, low) = out.split_at_mut(out.len() - QBLOCK / 2);
            if self.kind == Stored::Q5_0 {
                let high = (codes.iter().enumerate())
                    .fold(0u32, |bits, (i, &c)| bits | u32::from(c >> 4) << i);
                head[2..].copy_from_slice(&high.to_le_bytes());
            }
            for (i, low) in low.iter_mut().enumerate() {
                *low = codes[i] & 15 | (codes[i + QBLOCK / 2] & 15) << 4;
            }
        }
    }
}

/// The scale of a block of `kind` that holds `x`, which is `base` without what
/// LoRA learned. It is the one that holds `base` if that lies on the grid of a
/// frozen block and `x` is not out of its range.
fn block_scale(x: &[f32], base: &[f32], kind: Stored) -> f32 {
    let (low, high) = (kind.lowest(), kind.highest());
    // The value of largest magnitude gets the lowest code, as in ggml and in
    // frugl's q4. Q8_0 has a code for it on both sides and a scale above 0.
    let own = |x: &[f32]| {
        let top = x
            .iter()
            .fold(0f32, |m, &x| if x.abs() > m.abs() { x } else { m });
        let top = if kind == Stored::Q8_0 {
            -top.abs()
        } else {
            top
        };
        f16_to_f32(to_f16(top / low))
    };
    let scale = own(base);
    // The codes of a frozen q4 block are every second one of Q5_0.
    let step = if kind == Stored::Q5_0 { 2.0 } else { 1.0 };
    let on_grid = |b: &f32| (b / scale) % step == 0.0;
    let in_range = |x: &f32| (low - 1.0..=high + 1.0).contains(&(x / scale));
    match scale != 0.0 && base.iter().all(on_grid) && x.iter().all(in_range) {
        true => scale,
        false => own(x),
    }
}

/// The alignment of the data in a GGUF file without `general.alignment`.
const ALIGN: usize = 32;

/// Writes a GGUF file of version 3 with `meta` and `tensors` to `w`, one
/// tensor after another. Returns how each is stored and where its data
/// starts.
fn write(
    w: &mut (impl Write + Seek),
    meta: &[(String, Value)],
    tensors: &[Tensor],
) -> io::Result<Vec<(Stored, u64)>> {
    // How a tensor is stored takes the same place in the header whatever it is.
    let mut kinds: Vec<_> = tensors.iter().map(|t| t.finest).collect();
    let none: Vec<_> = kinds.iter().map(|&kind| (kind, 0)).collect();
    let first = header(meta, tensors, &none).len() as u64;
    let places = |kinds: &[Stored]| {
        let mut end = first;
        let all = kinds.iter().zip(tensors).map(|(&kind, t)| {
            let start = end;
            end += padded(kind.bytes(t.shape.iter().product())) as u64;
            (kind, start)
        });
        all.collect::<Vec<_>>()
    };
    // The header of a file is written again at the end. A pipe does not go
    // back, so the values are made twice for it.
    let pipe = w.rewind().is_err();
    if pipe {
        for (t, kind) in tensors.iter().zip(&mut kinds) {
            *kind = t.stored(&t.values()?);
        }
    }
    w.write_all(&header(meta, tensors, &places(&kinds)))?;
    for (t, kind) in tensors.iter().zip(&mut kinds) {
        let mut bytes;
        (*kind, bytes) = t.encode()?;
        bytes.resize(padded(bytes.len()), 0);
        w.write_all(&bytes)?;
    }
    let places = places(&kinds);
    if !pipe {
        w.rewind()?;
        w.write_all(&header(meta, tensors, &places))?;
    }
    Ok(places)
}

/// The bytes of a file before the data of its tensors, which are stored as
/// `places` says and start there.
fn header(meta: &[(String, Value)], tensors: &[Tensor], places: &[(Stored, u64)]) -> Vec<u8> {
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
            Value::Bools(v) => (9, Some((7u32, v.len()))),
            Value::Str(_) => (8, None),
            Value::I32s(v) => (9, Some((5, v.len()))),
            Value::F32s(v) => (9, Some((6, v.len()))),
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
            Value::Bools(v) => head.extend(v.iter().map(|&b| b as u8)),
            Value::Str(s) => string(&mut head, s),
            Value::I32s(v) => v.iter().for_each(|n| head.extend(n.to_le_bytes())),
            Value::F32s(v) => v.iter().for_each(|x| head.extend(x.to_le_bytes())),
            Value::Strs(v) => v.iter().for_each(|s| string(&mut head, s)),
        }
    }
    let first = places.first().map_or(0, |p| p.1);
    for (t, (kind, start)) in tensors.iter().zip(places) {
        string(&mut head, &t.name);
        head.extend((t.shape.len() as u32).to_le_bytes());
        for &n in t.shape.iter().rev() {
            head.extend((n as u64).to_le_bytes());
        }
        head.extend((*kind as u32).to_le_bytes());
        head.extend((start - first).to_le_bytes());
    }
    head.resize(padded(head.len()), 0);
    head
}

/// Appends the string `s` as GGUF writes it.
fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// `n` rounded up to a multiple of [`ALIGN`].
fn padded(n: usize) -> usize {
    n.next_multiple_of(ALIGN)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::safetensors::SafeTensors;

    /// A GGUF file read back: its metadata, and for each tensor its name,
    /// axes, type and data.
    pub(super) struct File {
        pub meta: Vec<(String, Value)>,
        pub tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }

    impl File {
        pub fn get(&self, key: &str) -> &Value {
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
    pub(super) fn parse(b: &[u8]) -> File {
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
                    (6, n) => Value::F32s((0..n).map(|_| f32::from_bits(r.u32())).collect()),
                    (7, n) => Value::Bools(r.take(n as usize).iter().map(|&b| b == 1).collect()),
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
            let stored = Stored::of(kind).unwrap();
            let size = stored.bytes(dims.iter().product::<u64>() as usize);
            let from = start + offset as usize;
            assert!(from >= end, "{name} overlaps the tensor before it");
            end = from + size;
            tensors.push((name, dims, kind, b[from..end].to_vec()));
        }
        assert_eq!(b.len(), end.next_multiple_of(32));
        File { meta, tensors }
    }

    pub(super) fn f32s(b: &[u8]) -> Vec<f32> {
        b.chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn f16s(b: &[u8]) -> Vec<f32> {
        b.chunks(2)
            .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect()
    }

    fn bf16s(b: &[u8]) -> Vec<f32> {
        b.chunks(2)
            .map(|c| f32::from_le_bytes([0, 0, c[0], c[1]]))
            .collect()
    }

    /// The matrix or vector `x` as a tensor of one part.
    pub(super) fn tensor(
        name: &str,
        shape: &[usize],
        finest: Stored,
        x: Vec<f32>,
    ) -> Tensor<'static> {
        Tensor {
            name: name.into(),
            shape: shape.to_vec(),
            finest,
            parts: vec![Part {
                from: String::new(),
                rows: shape[0],
                change: Change::default(),
                values: Box::new(move || Ok(x.clone().into())),
                learned: None,
            }],
        }
    }

    #[test]
    fn writes_the_header_the_metadata_and_aligned_tensors() {
        let meta = vec![
            ("a.count".to_string(), Value::U32(7)),
            ("a.base".to_string(), Value::F32(0.5)),
            ("a.flag".to_string(), Value::Bool(true)),
            ("a.name".to_string(), Value::Str("é".into())),
            ("a.types".to_string(), Value::I32s(vec![1, -3])),
            ("a.flags".to_string(), Value::Bools(vec![true, false, true])),
            ("a.scores".to_string(), Value::F32s(vec![0.0, -1.5])),
            (
                "a.tokens".to_string(),
                Value::Strs(vec!["x".into(), String::new()]),
            ),
        ];
        let tensors = [
            tensor(
                "m",
                &[2, 3],
                Stored::F16,
                vec![1.0, -2.0, 0.5, 0.25, 65504.0, 0.0],
            ),
            tensor("v", &[5], Stored::F32, vec![0.1, 0.2, 0.3, 0.4, 1e10]),
        ];
        let mut b = io::Cursor::new(Vec::new());
        write(&mut b, &meta, &tensors).unwrap();
        let f = parse(b.get_ref());
        assert_eq!(f.meta, meta);
        let (m, v) = (&f.tensors[0], &f.tensors[1]);
        // Axes go innermost first, and the 12 bytes of `m` take 32.
        assert_eq!((&m.0[..], &m.1[..], m.2), ("m", &[3, 2][..], 1));
        assert_eq!(f16s(&m.3), [1.0, -2.0, 0.5, 0.25, 65504.0, 0.0]);
        assert_eq!((&v.0[..], &v.1[..], v.2), ("v", &[5][..], 0));
        assert_eq!(f32s(&v.3), [0.1, 0.2, 0.3, 0.4, 1e10]);
    }

    /// A tokenizer that ends each text with its end token says so.
    #[test]
    fn the_end_token_after_a_text_is_kept() {
        let dir = model_dir("ends", LLAMA);
        let post = r#"{"post_processor": {"type": "TemplateProcessing", "single": [
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "<|im_end|>", "type_id": 0}}], "pair": [],
            "special_tokens": {"<|im_end|>": {"id": "<|im_end|>", "ids": [6],
            "tokens": ["<|im_end|>"]}}},"#;
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, TOKENIZER.replacen('{', post, 1)).unwrap();
        let tk = Tokenizer::read(&path).unwrap();
        let config = Json::parse(LLAMA.as_bytes()).unwrap();
        let meta = tokenizer_meta(&model(&config).unwrap(), &tk, &path, &config).unwrap();
        let adds = |key: &str| meta.contains(&(format!("tokenizer.ggml.{key}"), Value::Bool(true)));
        assert!(adds("add_eos_token") && !adds("add_bos_token"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Gemma 3 27B scales its attention scores by the channels of a head
    /// that the hidden size gives and not by `head_dim`.
    #[test]
    fn gemma3_27b_keeps_its_scale() {
        let config = |scalar: u32| {
            let config = format!(
                r#"{{"architectures": ["Gemma3ForCausalLM"], "model_type": "gemma3_text",
                "vocab_size": 262208, "hidden_size": 5376, "num_hidden_layers": 62,
                "num_attention_heads": 32, "num_key_value_heads": 16, "head_dim": 128,
                "intermediate_size": 21504, "query_pre_attn_scalar": {scalar},
                "sliding_window": 1024}}"#
            );
            Json::parse(config.as_bytes()).unwrap()
        };
        assert_eq!(model(&config(168)).err(), None);
        assert!(model(&config(128)).is_err());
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

    /// Bytes that ggml's `ggml_quantize_chunk` gives for the same values.
    #[test]
    fn blocks_are_those_of_ggml() {
        let x: Vec<f32> = (0..32)
            .map(|i| ((i * 37 % 64) as f32 - 31.5) / 16.0)
            .collect();
        let bytes = |kind| Rounding::new(kind, &[], 32).matrix(&x, &x);
        assert_eq!(
            bytes(Stored::Q4_0),
            [
                224, 51, 64, 217, 115, 252, 149, 46, 200, 81, 234, 115, 29, 166, 63, 200, 98, 251
            ]
        );
        assert_eq!(
            bytes(Stored::Q5_0),
            [
                224, 47, 42, 181, 90, 169, 128, 179, 213, 248, 42, 93, 127, 162, 196, 247, 25, 76,
                110, 145, 179, 230
            ]
        );
        assert_eq!(
            bytes(Stored::Q8_0),
            [
                240, 35, 129, 22, 169, 62, 210, 103, 250, 141, 34, 181, 75, 222, 115, 6, 153, 46,
                194, 87, 234, 127, 18, 165, 58, 206, 99, 246, 137, 30, 177, 71, 218, 111
            ]
        );
    }

    /// Weights of 16 rows of 512 values on the grid of q4, the `a` of an
    /// update of rank 4 and the weights with an update of `size` of a step.
    fn learned(size: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut rng = crate::data::Rng(3);
        let mut draw = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| (rng.uniform() + rng.uniform() - 1.0) as f32)
                .collect()
        };
        let base = round_values(DType::Q4, draw(16 * 512));
        let (a, b) = (draw(4 * 512), draw(16 * 4));
        let mut x = base.clone();
        // A step of these blocks is about 0.1.
        crate::lora::merge(&mut x, &a, &b, 512, f64::from(size) * 0.1 / 0.33);
        (base, a, x)
    }

    /// How far `y` is from `x` in what LoRA reads through `a`, next to how
    /// far `base` is from it.
    fn lost(x: &[f32], y: &[f32], base: &[f32], a: &[f32]) -> f32 {
        let read = |y: &[f32]| {
            let rows = x.chunks(512).zip(y.chunks(512));
            let sums = rows.flat_map(|(x, y)| {
                a.chunks(512).map(move |a| {
                    let terms = x.iter().zip(y).zip(a);
                    terms.map(|((x, y), a)| (x - y) * a).sum::<f32>()
                })
            });
            sums.map(|s| s * s).sum::<f32>().sqrt()
        };
        read(y) / read(base)
    }

    /// A pipe gets the bytes of the file, also where the values say how a
    /// tensor is stored.
    #[test]
    fn a_pipe_gets_the_same_bytes() {
        struct Pipe(Vec<u8>);
        impl Write for Pipe {
            fn write(&mut self, b: &[u8]) -> io::Result<usize> {
                self.0.write(b)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        impl Seek for Pipe {
            fn seek(&mut self, _: io::SeekFrom) -> io::Result<u64> {
                Err(io::ErrorKind::NotSeekable.into())
            }
        }
        let steps: Vec<f32> = (0..32).map(|i| (i % 16) as f32 - 8.0).collect();
        let scaled = |by: f32| steps.iter().map(|x| x * by + by - 1.0).collect::<Vec<_>>();
        let tensor = |name: &str, x| tensor(name, &[1, 32], Stored::Q5_0, x);
        let tensors = [
            tensor("on the grid", steps.clone()),
            tensor("off it", scaled(1.1)),
            tensor("large", scaled(1e5)),
        ];
        let (mut file, mut pipe) = (io::Cursor::new(Vec::new()), Pipe(Vec::new()));
        let places = write(&mut file, &[], &tensors).unwrap();
        assert_eq!(
            places.iter().map(|p| p.0).collect::<Vec<_>>(),
            [Stored::Q4_0, Stored::Q5_0, Stored::F32]
        );
        assert_eq!(write(&mut pipe, &[], &tensors).unwrap(), places);
        assert!(pipe.0 == file.into_inner());
    }

    /// The nearest codes undo a small update of q4 weights. Those that
    /// [`Rounding`] picks keep it.
    #[test]
    fn rounding_keeps_what_lora_learned() {
        let (base, a, x) = learned(0.05);
        for kind in [Stored::Q4_0, Stored::Q5_0] {
            let near = Rounding::new(kind, &[], 512).matrix(&x, &base);
            let near = lost(&x, &block_values(kind, &near), &base, &a);
            assert!(near > 0.8, "{kind:?} {near}");
        }
        let kind = Stored::Q5_0;
        let y = block_values(kind, &Rounding::new(kind, &a, 512).matrix(&x, &base));
        let kept = lost(&x, &y, &base, &a);
        assert!(kept < 0.25, "{kept}");
        // An `a` of zeros reads nothing, so the nearest codes are right.
        let zero = Rounding::new(kind, &vec![0.0; a.len()], 512).matrix(&x, &base);
        assert_eq!(zero, Rounding::new(kind, &[], 512).matrix(&x, &base));
        // Most values are those of the frozen weights, bit for bit.
        let same = y.iter().zip(&base).filter(|(y, b)| y == b).count();
        assert!(same > y.len() / 2, "{same} of {}", y.len());
    }

    /// An update too large for the range of a frozen block, or one of a block
    /// of zeros, gets a scale of its own.
    #[test]
    fn a_large_update_gets_its_own_scale() {
        let mut base = vec![0.0; 64];
        base[32] = -0.8;
        let x: Vec<f32> = (0..64).map(|i| (i % 32) as f32 - 15.0).collect();
        let kind = Stored::Q5_0;
        let y = block_values(kind, &Rounding::new(kind, &[], 64).matrix(&x, &base));
        let off = x.iter().zip(&y).map(|(x, y)| (x - y).abs());
        assert!(off.fold(0.0, f32::max) <= 1.0, "{y:?}");
        // On the grid of q4 with an update that leaves its range.
        let base: Vec<f32> = (0..32).map(|i| (i % 16) as f32 - 8.0).collect();
        let x: Vec<f32> = base.iter().map(|b| b * 3.0).collect();
        let y = block_values(kind, &Rounding::new(kind, &[], 32).matrix(&x, &base));
        let off = x.iter().zip(&y).map(|(x, y)| (x - y).abs());
        assert!(off.fold(0.0, f32::max) <= 1.5, "{y:?}");
        let zeros = Rounding::new(kind, &[], 64).matrix(&[0.0; 64], &[0.0; 64]);
        assert_eq!(block_values(kind, &zeros), [0.0; 64]);
    }

    /// Matrices without an update that q4 blocks hold are Q4_0, others are
    /// Q5_0, and those whose rows are no whole blocks stay f16. The rows of a
    /// Llama's queries are reordered in the frozen weights too.
    #[test]
    fn writes_a_small_file() {
        let config = LLAMA
            .replace("\"hidden_size\": 8", "\"hidden_size\": 32")
            .replace("\"vocab_size\": 8", "\"vocab_size\": 7");
        let dir = model_dir("small", &config);
        let mut base = hf_model([7, 32, 6, 32, 16, 16], false, true);
        for t in base.iter_mut().filter(|t| t.1.len() == 2 && t.1[1] == 32) {
            let values = t.2.iter().map(|x| (x * 0.7).sin()).collect();
            t.2 = round_values(DType::Q4, values);
        }
        let q = "model.layers.0.self_attn.q_proj.weight";
        let reads = vec![(q.to_string(), vec![1, 32], vec![1.0; 32])];
        let mut list = base.clone();
        list[2].2.iter_mut().for_each(|x| *x += 0.01);
        list[4].2.iter_mut().for_each(|x| *x *= x.abs());
        base[4] = list[4].clone();
        let path = dir.join("model.gguf");
        let small = Small {
            base: hf_tensors(&base),
            reads: hf_tensors(&reads),
        };
        let held = write_gguf(
            &path,
            &dir,
            &hf_tensors(&list),
            Weights::Q4,
            Some(&small),
            &crate::Usual::default(),
        )
        .unwrap();
        let f = parse(&std::fs::read(&path).unwrap());
        assert_eq!(f.get("general.file_type"), &Value::U32(8));
        let version = f.get("general.quantization_version");
        assert_eq!(version, &Value::U32(2));
        let embd = f.tensor("token_embd.weight");
        assert_eq!(embd.2, 2);
        assert_eq!(block_values(Stored::Q4_0, &embd.3), base[0].2);
        assert_eq!(f.tensor("blk.0.ffn_down.weight").2, 1);
        // Off the grid of q4 and without an update.
        assert_eq!(f.tensor("blk.0.attn_v.weight").2, 6);
        assert_eq!(f.tensor("blk.0.attn_norm.weight").2, 0);
        let q = f.tensor("blk.0.attn_q.weight");
        assert_eq!(q.2, 6);
        let rope = Order::rope(32, 2);
        let want = rope.apply(&list[2].2);
        let y = block_values(Stored::Q5_0, &q.3);
        let off = y.iter().zip(&want).map(|(y, x)| (y - x).abs());
        // About a step of these blocks. Other rows are up to 2 away.
        let off = off.fold(0.0, f32::max);
        assert!(off < 0.07, "{off}");
        // Read back, the rows are where they were.
        let mut file = std::fs::File::open(&path).unwrap();
        let held = held.iter().find(|b| b.name == reads[0].0).unwrap();
        assert_eq!(rope.apply(&held.read(&mut file).unwrap()), y);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rope_rows_interleave_the_halves_of_each_head() {
        // Two heads of four rows of two values.
        let w: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let rows = [0., 1., 4., 5., 2., 3., 6., 7.];
        let want: Vec<f32> = rows.iter().chain(&rows.map(|x| x + 8.)).copied().collect();
        let order = Order::rope(8, 2);
        assert_eq!(order.apply(&w), want);
        assert_eq!(order.inverse().apply(&want), w);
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
    pub(super) fn model_dir(name: &str, config: &str) -> std::path::PathBuf {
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
    pub(super) fn hf_tensors<'a>(list: &'a [(String, Vec<usize>, Vec<f32>)]) -> Vec<Out<'a>> {
        list.iter()
            .map(|(name, shape, values)| Out {
                name: name.clone(),
                shape: shape.clone(),
                data: Box::new(move || Ok(Cow::Borrowed(&values[..]))),
            })
            .collect()
    }

    /// The Hugging Face tensors of a model of `layers` layers with these
    /// sizes, with Qwen3's query and key norms if `qk_norm` and a head of
    /// its own unless `tied`.
    pub(super) fn hf_model(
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

    pub(super) const LLAMA: &str = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 8,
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
        write_gguf(
            &path,
            &dir,
            &hf_tensors(&list),
            Weights::F16,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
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
        assert_eq!(f.get("tokenizer.ggml.add_eos_token"), &Value::Bool(false));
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
        write_gguf(
            &path,
            &dir,
            &hf_tensors(&list),
            Weights::F16,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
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

    /// The experts of a layer are one tensor for each matrix of an MLP, and the
    /// router stays f32.
    #[test]
    fn writes_a_qwen3_moe_model_with_its_experts_in_one_tensor() {
        let config = r#"{"architectures": ["Qwen3MoeForCausalLM"], "hidden_size": 8,
            "moe_intermediate_size": 6, "num_experts": 3, "num_experts_per_tok": 2,
            "norm_topk_prob": true, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "num_hidden_layers": 1, "tie_word_embeddings": true,
            "vocab_size": 7}"#;
        let dir = model_dir("qwen3moe", config);
        let mut list = hf_model([7, 8, 6, 16, 8, 8], true, true);
        list.retain(|t| !t.0.contains(".mlp."));
        for e in 0..3 {
            for (w, shape) in [("gate", [6, 8]), ("up", [6, 8]), ("down", [8, 6])] {
                let name = format!("model.layers.0.mlp.experts.{e}.{w}_proj.weight");
                let values = (0..48).map(|i| (e * 48 + i) as f32).collect();
                list.push((name, shape.to_vec(), values));
            }
        }
        let router = "model.layers.0.mlp.gate.weight".to_string();
        list.push((router, vec![3, 8], vec![0.1; 24]));
        let path = dir.join("model.gguf");
        write_gguf(
            &path,
            &dir,
            &hf_tensors(&list),
            Weights::F16,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
        let f = parse(&std::fs::read(&path).unwrap());
        for (key, value) in [
            ("general.architecture", Value::Str("qwen3moe".into())),
            ("qwen3moe.expert_count", Value::U32(3)),
            ("qwen3moe.expert_used_count", Value::U32(2)),
            ("qwen3moe.expert_feed_forward_length", Value::U32(6)),
        ] {
            assert_eq!(f.get(key), &value, "{key}");
        }
        let all: Vec<f32> = (0..144).map(|i| i as f32).collect();
        for (name, axes) in [("gate", [8, 6, 3]), ("up", [8, 6, 3]), ("down", [6, 8, 3])] {
            let t = f.tensor(&format!("blk.0.ffn_{name}_exps.weight"));
            assert_eq!((&t.1[..], f16s(&t.3)), (&axes[..], all.clone()));
        }
        let router = f.tensor("blk.0.ffn_gate_inp.weight");
        assert_eq!((&router.1[..], router.2), (&[8, 3][..], 0));
        assert_eq!(f32s(&router.3), [0.1; 24]);
        // llama.cpp always scales the probabilities.
        let other = config.replace("\"norm_topk_prob\": true", "\"norm_topk_prob\": false");
        let e = model(&Json::parse(other.as_bytes()).unwrap()).unwrap_err();
        assert!(e.contains("`norm_topk_prob` is false"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A layer with a Gated DeltaNet of two key heads with two value heads each
    /// and a layer with attention, as llama.cpp lays them out.
    #[test]
    fn writes_a_qwen3_5_model_with_the_key_heads_next_to_each_other() {
        let config = r#"{"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text",
            "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 16, "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4, "rms_norm_eps": 1e-06,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]},
            "tie_word_embeddings": true, "vocab_size": 7}"#;
        let dir = model_dir("qwen3_5", config);
        let shapes: [(&str, &[usize]); 28] = [
            ("embed_tokens.weight", &[7, 32]),
            ("norm.weight", &[32]),
            ("layers.0.input_layernorm.weight", &[32]),
            ("layers.0.post_attention_layernorm.weight", &[32]),
            ("layers.0.mlp.gate_proj.weight", &[64, 32]),
            ("layers.0.mlp.up_proj.weight", &[64, 32]),
            ("layers.0.mlp.down_proj.weight", &[32, 64]),
            ("layers.0.linear_attn.A_log", &[4]),
            ("layers.0.linear_attn.dt_bias", &[4]),
            ("layers.0.linear_attn.conv1d.weight", &[64, 1, 4]),
            ("layers.0.linear_attn.norm.weight", &[8]),
            ("layers.0.linear_attn.out_proj.weight", &[32, 32]),
            ("layers.0.linear_attn.in_proj_qkv.weight", &[64, 32]),
            ("layers.0.linear_attn.in_proj_z.weight", &[32, 32]),
            ("layers.0.linear_attn.in_proj_a.weight", &[4, 32]),
            ("layers.0.linear_attn.in_proj_b.weight", &[4, 32]),
            ("layers.1.input_layernorm.weight", &[32]),
            ("layers.1.post_attention_layernorm.weight", &[32]),
            ("layers.1.mlp.gate_proj.weight", &[64, 32]),
            ("layers.1.mlp.up_proj.weight", &[64, 32]),
            ("layers.1.mlp.down_proj.weight", &[32, 64]),
            ("layers.1.self_attn.q_proj.weight", &[64, 32]),
            ("layers.1.self_attn.k_proj.weight", &[16, 32]),
            ("layers.1.self_attn.v_proj.weight", &[16, 32]),
            ("layers.1.self_attn.o_proj.weight", &[32, 32]),
            ("layers.1.self_attn.q_norm.weight", &[16]),
            ("layers.1.self_attn.k_norm.weight", &[16]),
            ("layers.1.unused", &[1]),
        ];
        let mut seed = 0;
        let mut list: Vec<_> = shapes
            .map(|(name, shape)| {
                seed += 1;
                let n = shape.iter().product::<usize>();
                // bf16 holds them.
                let values = (0..n).map(|i| ((i * 7 + seed) % 128) as f32 / 64.0);
                (format!("model.{name}"), shape.to_vec(), values.collect())
            })
            .to_vec();
        let path = dir.join("model.gguf");
        let error = write_gguf(
            &path,
            &dir,
            &hf_tensors(&list),
            Weights::Bf16,
            None,
            &crate::Usual::default(),
        )
        .err();
        assert_eq!(
            error.as_deref(),
            Some("`model.layers.1.unused` is not a tensor of a Qwen 3.5 model with this config")
        );
        list.pop();
        write_gguf(
            &path,
            &dir,
            &hf_tensors(&list),
            Weights::Bf16,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
        let back = dir.join("back");
        std::fs::create_dir(&back).unwrap();
        let split = format!(
            r#"{{"type": "Split", "pattern": {{"Regex": {}}}, "behavior": "Isolated"}}"#,
            crate::json::quote(crate::tokenizer::QWEN35_PATTERN)
        );
        let tokenizer = (TOKENIZER.replace(r#""use_regex": true"#, r#""use_regex": false"#))
            .replace(r#"{"type": "Digits", "individual_digits": true}"#, &split);
        // llama.cpp has no name for any other pattern.
        let other = tokenizer.replace("(?i:'s|", "(?i:'x|");
        std::fs::write(dir.join("tokenizer.json"), other).unwrap();
        let e = write_gguf(
            &path,
            &dir,
            &hf_tensors(&list),
            Weights::Bf16,
            None,
            &crate::Usual::default(),
        )
        .unwrap_err();
        assert!(e.contains("does not support the `Split` pattern"), "{e}");
        std::fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
        write_gguf(
            &path,
            &dir,
            &hf_tensors(&list),
            Weights::Bf16,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
        let f = parse(&std::fs::read(&path).unwrap());
        for (key, value) in [
            ("general.architecture", Value::Str("qwen35".into())),
            ("general.file_type", Value::U32(32)),
            ("qwen35.rope.dimension_count", Value::U32(8)),
            (
                "qwen35.rope.dimension_sections",
                Value::I32s(vec![2, 1, 1, 0]),
            ),
            (
                "qwen35.attention.recurrent_layers",
                Value::Bools(vec![true, false]),
            ),
            ("qwen35.full_attention_interval", Value::U32(4)),
            ("qwen35.ssm.conv_kernel", Value::U32(4)),
            ("qwen35.ssm.group_count", Value::U32(2)),
            ("qwen35.ssm.state_size", Value::U32(8)),
            ("qwen35.ssm.time_step_rank", Value::U32(4)),
            ("qwen35.ssm.inner_size", Value::U32(32)),
        ] {
            assert_eq!(f.get(key), &value, "{key}");
        }
        assert_eq!(f.tensors.len(), 25);
        let of = |name: &str| -> &[f32] {
            let name = format!("model.layers.{name}");
            &list.iter().find(|t| t.0 == name).unwrap().2
        };
        // Rows of `width` rows of `cols` values each in the order 0, 2, 1, 3.
        let heads = |x: &[f32], n: usize| -> Vec<f32> {
            let parts = [0, 2, 1, 3].map(|h| &x[h * n..][..n]);
            parts.concat()
        };
        let a = f.tensor("blk.0.ssm_a");
        assert_eq!((&a.1[..], a.2), (&[4][..], 0));
        let exp = |x: &f32| -f64::from(*x).exp() as f32;
        let want: Vec<f32> = of("0.linear_attn.A_log").iter().map(exp).collect();
        assert_eq!(f32s(&a.3), heads(&want, 1));
        let bias = f.tensor("blk.0.ssm_dt.bias");
        assert_eq!(f32s(&bias.3), heads(of("0.linear_attn.dt_bias"), 1));
        let conv = f.tensor("blk.0.ssm_conv1d.weight");
        assert_eq!((&conv.1[..], conv.2), (&[4, 64][..], 0));
        let x = of("0.linear_attn.conv1d.weight");
        let want = [&x[..128], &heads(&x[128..], 32)[..]].concat();
        assert_eq!(f32s(&conv.3), want);
        // This norm scales by its weights and the others by 1 more.
        let norm = f.tensor("blk.0.ssm_norm.weight");
        assert_eq!(f32s(&norm.3), of("0.linear_attn.norm.weight"));
        for (name, from) in [
            ("blk.0.attn_norm.weight", "0.input_layernorm.weight"),
            (
                "blk.1.post_attention_norm.weight",
                "1.post_attention_layernorm.weight",
            ),
            ("blk.1.attn_q_norm.weight", "1.self_attn.q_norm.weight"),
        ] {
            let want: Vec<f32> = of(from).iter().map(|w| w + 1.0).collect();
            assert_eq!(f32s(&f.tensor(name).3), want, "{name}");
        }
        let gate = f.tensor("blk.0.attn_qkv_gate.weight");
        assert_eq!((&gate.1[..], gate.2), (&[32, 96][..], 30));
        let x = of("0.linear_attn.in_proj_qkv.weight");
        let z = heads(of("0.linear_attn.in_proj_z.weight"), 8 * 32);
        let want = [&x[..32 * 32], &heads(&x[32 * 32..], 8 * 32)[..], &z[..]].concat();
        assert_eq!(bf16s(&gate.3), want);
        let both = f.tensor("blk.0.ssm_beta_alpha.weight");
        assert_eq!(&both.1[..], &[32, 8]);
        let [b, a] = ["b", "a"].map(|n| of(&format!("0.linear_attn.in_proj_{n}.weight")));
        assert_eq!(bf16s(&both.3), [heads(b, 32), heads(a, 32)].concat());
        let out = f.tensor("blk.0.ssm_out.weight");
        let x = of("0.linear_attn.out_proj.weight");
        let want: Vec<f32> = x.chunks(32).flat_map(|row| heads(row, 8)).collect();
        assert_eq!(bf16s(&out.3), want);
        let q = f.tensor("blk.1.attn_q.weight");
        assert_eq!(bf16s(&q.3), of("1.self_attn.q_proj.weight"));

        // The way back gives the same weights, also from a file as those before
        // November 2026, and files that make the same file again.
        let bytes = std::fs::read(&path).unwrap();
        let mut old = Vec::new();
        for (name, axes, kind, data) in &f.tensors {
            let rows = axes[1..].iter().product::<u64>() as usize;
            let (names, first) = match name.trim_start_matches("blk.0.") {
                "attn_qkv_gate.weight" => (["attn_qkv", "attn_gate"], 64),
                "ssm_beta_alpha.weight" => (["ssm_beta", "ssm_alpha"], 4),
                _ => {
                    let shape: Vec<usize> = axes.iter().rev().map(|&n| n as usize).collect();
                    let kind = Stored::of(*kind).unwrap();
                    old.push(tensor(name, &shape, kind, kind.values(data)));
                    continue;
                }
            };
            let x = bf16s(data);
            for (name, x) in names.into_iter().zip([&x[..first * 32], &x[first * 32..]]) {
                let shape = [x.len() / 32, 32];
                let name = format!("blk.0.{name}.weight");
                old.push(tensor(&name, &shape, Stored::Bf16, x.to_vec()));
            }
            assert_eq!(rows * 32, x.len());
        }
        let old_path = dir.join("old.gguf");
        let mut file = std::fs::File::create(&old_path).unwrap();
        write(&mut file, &f.meta, &old).unwrap();
        for from in [&old_path, &path] {
            import_gguf(from, &back).unwrap();
            let mut st =
                SafeTensors::open_index(&back.join("model.safetensors.index.json")).unwrap();
            for (name, shape, x) in &list {
                let t = st.get(name).unwrap().clone();
                assert_eq!(&t.shape, shape, "{name}");
                assert_eq!(&st.read(&t).unwrap(), x, "{name}");
            }
            let again = dir.join("again.gguf");
            write_gguf(
                &again,
                &back,
                &hf_tensors(&list),
                Weights::Bf16,
                None,
                &crate::Usual::default(),
            )
            .unwrap();
            assert!(std::fs::read(&again).unwrap() == bytes);
            // The same file again changes nothing, and a folder of another model stays.
            import_gguf(from, &back).unwrap();
            std::fs::write(back.join("config.json"), "{}").unwrap();
            let e = import_gguf(from, &back).unwrap_err();
            assert!(e.contains("config.json is there already"), "{e}");
            assert_eq!(std::fs::read(back.join("config.json")).unwrap(), b"{}");
            std::fs::remove_dir_all(&back).unwrap();
            std::fs::create_dir(&back).unwrap();
        }
        // A file in f16 gives the values that f16 holds.
        let mut fine = list.clone();
        fine[4].2[5] = 4e-4 + 1e-7;
        let of_f16 = dir.join("f16.gguf");
        write_gguf(
            &of_f16,
            &dir,
            &hf_tensors(&fine),
            Weights::F16,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
        import_gguf(&of_f16, &back).unwrap();
        let mut st = SafeTensors::open_index(&back.join("model.safetensors.index.json")).unwrap();
        let t = st.get(&fine[4].0).unwrap().clone();
        let want = f16_to_f32(to_f16(fine[4].2[5]));
        assert_eq!(st.read(&t).unwrap()[5], want);
        std::fs::remove_dir_all(&back).unwrap();
        std::fs::create_dir(&back).unwrap();
        // A file with outer axes of 1, as some tools write them for all tensors. The two
        // that change are 32 bytes longer, so that the data stays aligned.
        let mut more = bytes.clone();
        for name in ["blk.0.attn_norm.weight", "blk.1.attn_norm.weight"] {
            let at = more.windows(name.len()).position(|w| w == name.as_bytes());
            let axes = at.unwrap() + name.len();
            more[axes] = 3;
            let ones = [1u64; 2].map(u64::to_le_bytes);
            more.splice(axes + 12..axes + 12, ones.concat());
        }
        let more_axes = dir.join("axes.gguf");
        std::fs::write(&more_axes, more).unwrap();
        import_gguf(&more_axes, &back).unwrap();
        std::fs::remove_dir_all(&back).unwrap();
        std::fs::create_dir(&back).unwrap();
        // An old template there would be read in place of the one of the file.
        let old = back.join("chat_template.jinja");
        std::fs::write(&old, "old").unwrap();
        let e = import_gguf(&path, &back).unwrap_err();
        assert!(e.contains("chat_template.jinja is there already"), "{e}");
        std::fs::remove_file(&old).unwrap();
        // The byte after a name and its type.
        let after = |name: &str| {
            let at = bytes.windows(name.len()).position(|w| w == name.as_bytes());
            at.unwrap() + name.len() + 4
        };
        // A file that ends early or names another kind of block says so.
        let cut = dir.join("cut.gguf");
        let kind = (bytes.windows(17)).position(|w| w == b"blk.0.ssm_a\x01\0\0\0\x04\0");
        let set = |key: &str, n: u8| {
            let mut b = bytes.clone();
            b[after(key)] = n;
            b
        };
        let layers = set("qwen35.block_count", 1);
        let rows = set("qwen35.ssm.group_count", 200);
        let head = set("qwen35.attention.key_length", 0);
        let mut other = bytes.clone();
        // TQ1_0.
        other[kind.unwrap() + 11 + 4 + 8] = 34;
        let mut empty = bytes.clone();
        empty[kind.unwrap() + 11 + 4] = 0;
        for (bytes, want) in [
            (&bytes[..bytes.len() - 64], "the file ends before `"),
            (&bytes[..100], "the file ends in its header"),
            (&layers, "`layer_types` names only one kind of layer"),
            (
                &rows,
                "the file has no `blk.0.ssm_conv1d.weight` of 3232 rows",
            ),
            (&head, "`qwen35.attention.key_length` is 0"),
            (&empty, "`blk.0.ssm_a` has an axis of 0"),
            (
                &other[..],
                "`blk.0.ssm_a` is stored in a way that frugl does not read",
            ),
        ] {
            std::fs::write(&cut, bytes).unwrap();
            let e = import_gguf(&cut, &back).unwrap_err();
            assert!(e.contains(want), "{e}");
            assert_eq!(std::fs::read_dir(&back).unwrap().count(), 0);
        }

        // In blocks every matrix is where Hugging Face has it when it is read
        // back, also those that share a tensor.
        let base: Vec<_> = list.iter().filter(|t| t.1.len() == 2).cloned().collect();
        for (weights, kind) in [(Weights::Q8, 8), (Weights::Q4, 6)] {
            let small = Small {
                base: hf_tensors(&base),
                reads: Vec::new(),
            };
            let tensors = hf_tensors(&list);
            let blocks = write_gguf(
                &path,
                &dir,
                &tensors,
                weights,
                Some(&small),
                &crate::Usual::default(),
            )
            .unwrap();
            assert_eq!(blocks.len(), base.len());
            let f = parse(&std::fs::read(&path).unwrap());
            assert_eq!(f.tensor("blk.0.attn_qkv_gate.weight").2, kind);
            let mut file = std::fs::File::open(&path).unwrap();
            for b in &blocks {
                let want = &list.iter().find(|t| t.0 == b.name).unwrap().2;
                let off = b.read(&mut file).unwrap();
                let off = off.iter().zip(want).map(|(y, x)| (y - x).abs());
                let off = off.fold(0.0, f32::max);
                let most = if weights == Weights::Q8 { 0.01 } else { 0.13 };
                assert!(off < most, "{} {off}", b.name);
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    const GEMMA3: &str = r#"{"architectures": ["Gemma3ForCausalLM"], "hidden_size": 8,
        "intermediate_size": 6, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 8, "num_hidden_layers": 1, "sliding_window": 16, "vocab_size": 493,
        "query_pre_attn_scalar": 8, "max_position_embeddings": 64,
        "rope_scaling": {"rope_type": "linear", "factor": 8.0}}"#;

    /// Gemma 3 has four norms in a layer, which hold `1 + w` in the file, and
    /// a tokenizer of SentencePiece.
    #[test]
    fn writes_a_gemma_3_model_with_its_norms_and_scores() {
        let dir = model_dir("gemma3", GEMMA3);
        let tokenizer = include_bytes!("../../tests/gemma3_tokenizer.json");
        std::fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
        let mut list = hf_model([493, 8, 6, 16, 8, 8], true, true);
        for norm in ["pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            let name = format!("model.layers.0.{norm}.weight");
            list.push((name, vec![8], vec![0.5; 8]));
        }
        let path = dir.join("model.gguf");
        write_gguf(
            &path,
            &dir,
            &hf_tensors(&list),
            Weights::F16,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
        let f = parse(&std::fs::read(&path).unwrap());
        assert_eq!(f.get("general.architecture"), &Value::Str("gemma3".into()));
        assert_eq!(f.get("gemma3.attention.sliding_window"), &Value::U32(16));
        let base = f.get("gemma3.rope.freq_base");
        assert_eq!(base, &Value::F32(1_000_000.0));
        assert_eq!(
            f.get("gemma3.rope.scaling.type"),
            &Value::Str("linear".into())
        );
        assert_eq!(f.get("gemma3.rope.scaling.factor"), &Value::F32(8.0));

        let plus_one = |i: usize| list[i].2.iter().map(|w| w + 1.0).collect::<Vec<_>>();
        for (name, i) in [
            ("blk.0.attn_norm.weight", 1),
            ("blk.0.post_attention_norm.weight", 6),
            ("blk.0.attn_q_norm.weight", 10),
            ("blk.0.ffn_norm.weight", 13),
            ("blk.0.post_ffw_norm.weight", 14),
            ("output_norm.weight", 12),
        ] {
            assert_eq!(f32s(&f.tensor(name).3), plus_one(i), "{name}");
        }
        assert_eq!(f16s(&f.tensor("blk.0.attn_q.weight").3), list[2].2);

        assert_eq!(f.get("tokenizer.ggml.model"), &Value::Str("llama".into()));
        let (Value::Strs(tokens), Value::F32s(scores), Value::I32s(types)) = (
            f.get("tokenizer.ggml.tokens"),
            f.get("tokenizer.ggml.scores"),
            f.get("tokenizer.ggml.token_type"),
        ) else {
            panic!("the lists have other types");
        };
        assert_eq!((tokens.len(), scores.len(), types.len()), (493, 493, 493));
        let of = |text: &str| {
            let id = tokens.iter().position(|t| t == text);
            let id = id.unwrap_or_else(|| panic!("no {text:?}"));
            (types[id], scores[id])
        };
        assert_eq!(of("<bos>"), (CONTROL, -1000.0));
        assert_eq!(of("<unused0>"), (CONTROL, -1000.0));
        // Two spaces, which are `▁▁` in tokenizer.json.
        assert_eq!(of("  "), (USER, -1000.0));
        assert_eq!(of("<0x0A>").0, BYTE);
        assert_eq!(of("[PAD492]").0, UNUSED);
        // The score of what a merge makes is above that of all later ones.
        let tk = Tokenizer::parse_json(tokenizer).unwrap();
        let p = tk.pieces().unwrap();
        let mut merged: Vec<_> = (p.merged.iter())
            .filter(|id| !p.added.contains(id))
            .map(|&id| scores[id as usize])
            .collect();
        merged.dedup();
        assert!(merged.len() > 100 && merged[0] == 0.0);
        assert!(merged.windows(2).all(|w| w[0] > w[1]), "{merged:?}");
    }

    /// llama.cpp would run these with other layers, positions or scores.
    #[test]
    fn a_gemma_3_that_llama_cpp_would_change_is_refused() {
        let error = |from: &str, to: &str| {
            assert!(GEMMA3.contains(from));
            let config = text_config(GEMMA3.replace(from, to).as_bytes()).unwrap();
            model(&config).unwrap_err()
        };
        let layers = "\"num_hidden_layers\": 1";
        let e = error(layers, &format!("{layers}, \"sliding_window_pattern\": 1"));
        assert!(e.contains("`layer_types` of this one differs"), "{e}");
        let e = error(layers, &format!("{layers}, \"rope_local_base_freq\": 5000"));
        assert!(e.contains("`rope_local_base_freq` of this one"), "{e}");
        let e = error("_scalar\": 8", "_scalar\": 16");
        assert!(e.contains("scaled by 8 ** -0.5"), "{e}");
    }

    /// llama.cpp refuses a file that does not say how long its context is.
    #[test]
    fn writes_the_default_context_of_a_config_that_has_none() {
        let positions = r#""max_position_embeddings": 64, "tie"#;
        assert!(LLAMA.contains(positions));
        let llama = LLAMA.replace(positions, "\"tie");
        let qwen3 = llama.replace("LlamaForCausalLM", "Qwen3ForCausalLM");
        let gemma3 = GEMMA3.replace(r#""max_position_embeddings": 64,"#, "");
        for (name, config, length) in [
            ("llama", &llama, 2048),
            ("qwen3", &qwen3, 32768),
            ("gemma3", &gemma3, 131_072),
        ] {
            let config = text_config(config.as_bytes()).unwrap();
            let c = model(&config).unwrap();
            assert_eq!(c.kind.arch(), name);
            let meta = model_meta(&c, None).unwrap();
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
            write_gguf(
                &path,
                &dir,
                &hf_tensors(&list),
                Weights::F16,
                None,
                &crate::Usual::default()
            )
            .unwrap_err(),
            "the model has no tensor `model.layers.0.self_attn.q_proj.bias`"
        );
        for (name, n) in [("q", 8), ("k", 4), ("v", 4)] {
            let bias = (0..n).map(|i| i as f32 + 0.5).collect();
            let name = format!("model.layers.0.self_attn.{name}_proj.bias");
            list.push((name, vec![n], bias));
        }
        write_gguf(
            &path,
            &dir,
            &hf_tensors(&list),
            Weights::F16,
            None,
            &crate::Usual::default(),
        )
        .unwrap();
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
            let e = write_gguf(
                &dir.join("model.gguf"),
                &dir,
                &hf_tensors(list),
                Weights::F16,
                None,
                &crate::Usual::default(),
            )
            .unwrap_err();
            assert!(!dir.join("model.gguf").exists());
            e
        };
        let list = hf_model([8, 8, 6, 8, 4, 4], false, true);
        let mistral = LLAMA.replace("LlamaForCausalLM", "MistralForCausalLM");
        assert!(error("mistral", &mistral, &list).ends_with(
            "the model is MistralForCausalLM. GGUF export supports Llama, Qwen2.5, Qwen3, Qwen3 MoE, Qwen 3.5 and Gemma 3 models"
        ));
        let qwen = LLAMA
            .replace("LlamaForCausalLM", "Qwen2ForCausalLM")
            .replace("\"rope_scaling\"", "\"not_scaling\"")
            .replacen(
                '{',
                r#"{"use_sliding_window": true, "sliding_window": 16, "max_window_layers": 0,"#,
                1,
            );
        assert!(error("window", &qwen, &list).contains("the model has a sliding window"));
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

    /// The file of a model without a row for the token of an image leaves that
    /// token out, also if a merge has it.
    #[test]
    fn a_merge_can_have_a_token_that_is_left_out() {
        let dir = std::env::temp_dir().join(format!("frugl-merge-left-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = r#"{"architectures": ["Qwen3ForCausalLM"], "hidden_size": 16, "head_dim": 8,
            "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
            "num_hidden_layers": 2, "rms_norm_eps": 1e-06, "vocab_size": 8}"#;
        std::fs::write(dir.join("config.json"), config).unwrap();
        let tokenizer = r#"{"added_tokens": [
                {"id": 4, "content": "<|endoftext|>", "special": true},
                {"id": 5, "content": "<|im_start|>", "special": true},
                {"id": 6, "content": "<|im_end|>", "special": true},
                {"id": 8, "content": "<image_soft_token>", "special": true}],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"h": 0, "i": 1, "hi": 2, "<image_soft_token>h": 3,
                "t": 7, "<image_soft_token>": 8}, "merges": ["h i", "<image_soft_token> h"]}}"#;
        std::fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
        let (_, meta) = metadata(&dir, true).unwrap();
        let strings = |key: &str| match meta.iter().find(|m| m.0 == key) {
            Some((_, Value::Strs(s))) => s.clone(),
            _ => panic!("no {key}"),
        };
        let merges = strings("tokenizer.ggml.merges");
        assert_eq!(merges, ["h i", "<image_soft_token> h"]);
        assert_eq!(strings("tokenizer.ggml.tokens").len(), 8);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
