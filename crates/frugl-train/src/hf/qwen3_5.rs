//! The program of a Qwen 3.5 text model, `Qwen3_5ForCausalLM`, as
//! transformers' `modeling_qwen3_5.py` computes it. The models on the Hub
//! have it inside a `Qwen3_5ForConditionalGeneration`.
//!
//! Most layers have a Gated DeltaNet in place of attention: each head keeps
//! a matrix that decays at each token and takes the part of the token's
//! value that the matrix does not give for its key yet. `decay_solve` and
//! `decay_mul` compute it. The queries, keys and values go through a causal
//! convolution over a few tokens first, written with `shift`. Every fourth
//! layer has full attention as in Qwen3, with two changes: RoPE turns only
//! the first channels of a head, and a gate scales the output. RMSNorm
//! scales by `1 + w`, except the one of the Gated DeltaNet.
//!
//! The two kinds of layers have params of their own, stacked over the
//! layers of that kind.
//!
//! LoRA names the linear layers as in the other families. A Gated DeltaNet
//! computes q, k and v with one matrix, which LoRA on any of the three
//! adapts, and `o` is its output.
//!
//! `Qwen3_5MoeForCausalLM` has a mixture of experts with a shared expert in
//! place of each MLP, as [`super::moe_fns`] writes it. Its files hold the
//! experts of a layer in two tensors, `experts.gate_up_proj` and
//! `experts.down_proj`, which the program reads as they are. The experts
//! and the router stay frozen, so LoRA adapts only the attention and the
//! Gated DeltaNets.
//!
//! `Qwen4MoeForCausalLM` is such a mixture with three changes. Between the
//! layers a token has [`Streams`] of `C` channels each in place of one: a
//! layer reads a gated mean of them and adds its output to each, times a
//! gate. One layer first adds embeddings of the n-grams that end at the
//! token, which the host reads from a table (see [`crate::grams`]). The full
//! attention is sparse in a long text. Up to [`Streams::dense`] tokens it
//! reads every token and the program takes no longer context.
//!
//! The matrices of a ternary model have the values 0 and one size with either
//! sign, and those of Ternary Bonsai read their input in another basis (see
//! [`super::gguf`]). LoRA adds to the matrix that they stand for, so it reads
//! the input as it is.

use super::gemma3::{count, fixed, flag, full_layers, positive, zero};
use super::usage;
use super::{
    Adapted, EXPERT, GATE, LORA_FN, Lora, Moe, NewOptions, SIGMOID_FN, SILU_FN, SOFTPLUS_FN,
    WeightFiles, adapted_block, adapted_linear, comment, head_term, heads_fit, lm_head, multiple,
};
use super::{HEAD_PARAM, Param, architecture, on_layers, table};
use super::{
    grouped, lora_consts, lora_rate, moe_fns, readable_weights, refused, shared_params, train_block,
};
use crate::Weights;
use crate::json::Json;
use crate::quantized::{self, Reads};
use std::collections::HashSet;

const ARCH: &str = "Qwen3_5ForCausalLM";
const MOE_ARCH: &str = "Qwen3_5MoeForCausalLM";
const QWEN4_ARCH: &str = "Qwen4MoeForCausalLM";

/// The `max_position_embeddings` of a config that has none.
pub(super) const POSITIONS: u64 = 32_768;

/// Whether `config` is a JSON object whose `architectures` is Qwen 3.5's,
/// with or without a mixture of experts, or Qwen 4's.
pub(super) fn is_qwen3_5(config: &Json) -> bool {
    arch(config).is_some()
}

/// The architecture of `config` if it is one of these.
pub(super) fn arch(config: &Json) -> Option<&'static str> {
    let name = architecture(config)?;
    let all = [ARCH, MOE_ARCH, QWEN4_ARCH];
    all.into_iter().find(|arch| *arch == name)
}

/// Whether `config`, a Qwen 3.5's or Qwen 4's, has a mixture of experts.
pub(super) fn has_experts(config: &Json) -> bool {
    arch(config) != Some(ARCH)
}

/// The sparse attention of a Qwen 4. Each query reads the blocks of tokens
/// that it scores highest and the last tokens, which do not fill a block yet.
#[derive(Debug)]
struct Index {
    /// The heads of the scores, `indexer_n_heads`, and their channels.
    heads: u64,
    head: u64,
    /// The tokens of the blocks that a query reads, `indexer_budget`.
    budget: u64,
    /// The tokens of a block, `indexer_compress_ratio`.
    block: u64,
}

impl Index {
    fn read(j: &Json) -> Result<Index, String> {
        let [heads, keys, head, budget, block] = [
            ("indexer_n_heads", 4),
            ("indexer_kv_heads", 1),
            ("indexer_head_dim", 128),
            ("indexer_budget", 2048),
            ("indexer_compress_ratio", 4),
        ]
        .map(|(name, default)| count(j, name, default));
        let (budget, block) = (budget?, block?);
        multiple("indexer_budget", budget, "indexer_compress_ratio", block)?;
        if keys? != 1 {
            return Err(refused("indexer_kv_heads", "is not 1"));
        }
        Ok(Index {
            heads: heads?,
            head: head?,
            budget,
            block,
        })
    }

    /// The most tokens of which every query reads every one.
    fn dense(&self) -> u64 {
        self.budget + self.block - 1
    }
}

/// What a Qwen 4 has that a Qwen 3.5 has not.
#[derive(Debug)]
struct Streams {
    /// The streams of a token, `hc_count`.
    count: u64,
    /// The channels between the two matrices of a gate, `hc_lowrank`.
    rank: u64,
    /// The layer that adds the embeddings of the n-grams.
    layer: usize,
    /// The channels that a token's n-grams have, `ple_embed_dim`.
    channels: u64,
    /// The tokens that its convolution reads, each `ngram_size` after the
    /// one before.
    conv: u64,
    /// The token that ends a text.
    eos: u64,
    /// What picks the tokens that its attention reads.
    index: Index,
}

/// What the program needs from a config.
#[derive(Debug)]
pub(super) struct Config {
    arch: &'static str,
    pub vocab: u64,
    pub hidden: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head: u64,
    /// Channels inside the MLP, or inside each expert of a mixture.
    pub mlp: u64,
    /// The mixture of experts that each layer has for an MLP, if any.
    moe: Option<Moe>,
    /// Whether each layer has full attention rather than a Gated DeltaNet.
    pub full: Vec<bool>,
    /// Channels of a head that RoPE turns.
    pub rotary: u64,
    pub theta: f64,
    pub eps: f64,
    pub tied: bool,
    /// The Gated DeltaNet's key heads and their channels.
    pub key: [u64; 2],
    /// Its value heads and their channels.
    pub value: [u64; 2],
    /// The tokens that its convolution reads.
    pub conv: u64,
    /// The function that gates its output: `silu`, or `sigmoid` where
    /// Qwen4's `output_gate_type` asks for it.
    gate: &'static str,
    /// The streams of a Qwen 4.
    streams: Option<Streams>,
    /// The rows of the Hadamard matrix that turns what the matrices read. They are
    /// ternary then.
    hadamard: Option<u64>,
    /// The token that stands for a token of a picture, if the program reads
    /// pictures.
    image: Option<u64>,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    let c = read(config)?;
    // The gate and up projections of an expert are one tensor, which no
    // update of one of them adapts.
    if let (Some(_), Some(lora)) = (c.moe, &o.lora)
        && let Some(t) = EXPERT.iter().find(|t| lora.adapts(t))
    {
        return Err(format!(
            "the model is {}: LoRA on `{t}` is not supported yet, so the experts of \
             the mixture stay frozen. `--lora-targets q,k,v,o` adapts the attention \
             and the Gated DeltaNets",
            c.arch
        ));
    }
    if let Some(x) = sparse(&c, o.context)
        && x.head <= c.rotary
    {
        let why = format!("is not more than the {} channels that RoPE turns", c.rotary);
        return Err(refused("indexer_head_dim", &why));
    }
    check_weights(&c, o)?;
    Ok(write(&c, o))
}

/// Checks that the options `o` leave the matrices of a ternary model ternary.
fn check_weights(c: &Config, o: &NewOptions) -> Result<(), String> {
    let weights = o.lora.as_ref().and_then(|l| l.weights);
    if let Some(w) = weights.filter(|w| c.hadamard.is_some() && *w != Weights::Ternary) {
        return Err(format!(
            "the matrices of the model are ternary, which takes less than {} and rounds nothing. \
             Leave --weights out",
            w.dtype()
        ));
    }
    Ok(())
}

/// What picks the tokens that the attention of `c` reads with a context of
/// `t` tokens, or `None` if it reads them all.
fn sparse(c: &Config, t: usize) -> Option<&Index> {
    let index = &c.streams.as_ref()?.index;
    (t as u64 > index.dense()).then_some(index)
}

/// The program of the text model `text` of `config` that reads pictures.
pub(super) fn image_program(config: &Json, text: &Json, o: &NewOptions) -> Result<String, String> {
    let mut c = read(text)?;
    if c.moe.is_some() {
        return Err(super::ONLY_QWEN3_5.into());
    }
    check_axes(text, c.rotary / 2)?;
    let token = count(config, "image_token_id", 248_056)?;
    if token >= c.vocab {
        return Err(refused("image_token_id", "is not a token"));
    }
    c.image = Some(token);
    check_weights(&c, o)?;
    Ok(write(&c, o))
}

/// Checks that the first of the `pairs` of channels that RoPE turns goes by
/// the time of a token, the second by its height, the third by its width and
/// so on. transformers does so if `mrope_section` is as long for each axis.
fn check_axes(text: &Json, pairs: u64) -> Result<(), String> {
    let rope = text.get("rope_parameters");
    let sections = match rope.and_then(|r| r.get("mrope_section")) {
        None => vec![Some(11.0), Some(11.0), Some(10.0)],
        Some(Json::Arr(a)) => a.iter().map(Json::as_f64).collect(),
        Some(_) => Vec::new(),
    };
    let [_, Some(height), Some(width)] = sections[..] else {
        return Err(refused("rope_parameters.mrope_section", "is not 3 numbers"));
    };
    let turned = |axis: u64| (axis..pairs).step_by(3).count() as f64;
    if height < turned(1) || width < turned(2) {
        return Err(refused(
            "rope_parameters.mrope_section",
            &format!("does not spread the {pairs} pairs of channels evenly"),
        ));
    }
    Ok(())
}

/// Reads `config` as transformers' `Qwen3_5TextConfig` or
/// `Qwen3_5MoeTextConfig` does, with its defaults for the fields that a
/// config leaves out.
pub(super) fn read(j: &Json) -> Result<Config, String> {
    let arch = arch(j).unwrap_or(ARCH);
    let (experts, qwen4) = (arch != ARCH, arch == QWEN4_ARCH);
    let layers = count(j, "num_hidden_layers", if experts { 40 } else { 32 })?;
    let (heads, kv_heads) = (
        count(j, "num_attention_heads", 16)?,
        count(j, "num_key_value_heads", if experts { 2 } else { 4 })?,
    );
    let key = [
        count(j, "linear_num_key_heads", 16)?,
        count(j, "linear_key_head_dim", 128)?,
    ];
    let value = [
        count(j, "linear_num_value_heads", 32)?,
        count(j, "linear_value_head_dim", 128)?,
    ];
    heads_fit(heads, kv_heads)?;
    multiple(
        "linear_num_value_heads",
        value[0],
        "linear_num_key_heads",
        key[0],
    )?;
    // transformers does not read the `output_gate_type` of a Qwen 3.5. It is
    // SiLU either way.
    let silu = |v: &Json| matches!(v.as_str(), Some("silu" | "swish"));
    if j.get("hidden_act").is_some_and(|v| !silu(v)) {
        return Err(refused("hidden_act", "is not silu"));
    }
    let gate = match j.get("output_gate_type") {
        Some(v) if qwen4 && v.as_str() == Some("sigmoid") => "sigmoid",
        Some(v) if !silu(v) => {
            let or = if qwen4 { " or sigmoid" } else { "" };
            return Err(refused("output_gate_type", &format!("is not silu{or}")));
        }
        _ => "silu",
    };
    fixed(j, "attention_bias", false)?;
    fixed(j, "attn_output_gate", true)?;
    zero(j, "attention_dropout")?;
    match j.get("mlp_only_layers") {
        None => {}
        Some(Json::Arr(layers)) if layers.is_empty() => {}
        Some(_) => return Err(refused("mlp_only_layers", "is set")),
    }
    let reads = match j.get("num_experts") {
        Some(_) => Reads::Floats,
        None => Reads::FloatsAndMlx,
    };
    readable_weights(j, |v| quantized::known(reads, v))?;

    // transformers writes the kind of a sparse attention as either name and
    // Agnes 3.1 has names of its own.
    let mut types = Vec::new();
    if let (true, Some(Json::Arr(all))) = (qwen4, j.get("layer_types")) {
        types.extend(all.iter().map(|t| match t.as_str() {
            Some("indexed_attention" | "agnes_global_attention") => {
                Json::Str("full_attention".into())
            }
            Some("agnes_delta_attention") => Json::Str("linear_attention".into()),
            _ => t.clone(),
        }));
    }
    let types = match types.is_empty() {
        true => None,
        false => Some(Json::Obj(vec![("layer_types".into(), Json::Arr(types))])),
    };
    let full = match full_layers(types.as_ref().unwrap_or(j), layers, "linear_attention")? {
        Some(full) => full,
        None => {
            let every = count(j, "full_attention_interval", 4)?;
            (1..=layers).map(|i| i % every == 0).collect()
        }
    };
    if !full.contains(&true) || !full.contains(&false) {
        return Err(refused("layer_types", "names only one kind of layer"));
    }

    let mut theta = positive(j, "", "rope_theta", 10_000.0)?;
    let mut part = positive(
        j,
        "",
        "partial_rotary_factor",
        if qwen4 { 1.0 } else { 0.25 },
    )?;
    if let Some(rope) = j.get("rope_parameters") {
        // Text has the same position on each of the axes of `mrope_section`,
        // which then gives plain RoPE.
        match rope.get("rope_type").map(Json::as_str) {
            None | Some(Some("default")) => {}
            _ => return Err(refused("rope_parameters.rope_type", "is not default")),
        }
        theta = positive(rope, "rope_parameters.", "rope_theta", theta)?;
        part = positive(rope, "rope_parameters.", "partial_rotary_factor", part)?;
    }
    if j.get("rope_scaling").is_some() {
        return Err(refused("rope_scaling", "is set"));
    }
    let head = count(j, "head_dim", 256)?;
    let rotary = (head as f64 * part) as u64;
    if part > 1.0 || rotary == 0 || !rotary.is_multiple_of(2) {
        return Err(refused(
            "partial_rotary_factor",
            &format!("is {part}: RoPE turns pairs of a head's {head} channels"),
        ));
    }
    // The router of Qwen 3.5 always scales the probabilities of the
    // experts a token picked to add up to 1. That of Qwen 4 can leave them.
    let moe = match experts {
        true => {
            let (n, top) = (
                count(j, "num_experts", if qwen4 { 512 } else { 256 })?,
                count(j, "num_experts_per_tok", if qwen4 { 10 } else { 8 })?,
            );
            if top > n {
                return Err(format!(
                    "`num_experts_per_tok` {top} is more than `num_experts` {n}"
                ));
            }
            Some(Moe {
                experts: n,
                top,
                norm: !qwen4 || flag(j, "norm_topk_prob", true)?,
                shared: Some(count(j, "shared_expert_intermediate_size", 512)?),
                joined: true,
            })
        }
        false => None,
    };
    let mlp = match moe {
        Some(_) => count(j, "moe_intermediate_size", 512)?,
        None => count(j, "intermediate_size", 12_288)?,
    };
    let hidden = count(j, "hidden_size", if experts { 2048 } else { 4096 })?;
    let streams = match qwen4 {
        true => Some(read_streams(j, hidden, &full)?),
        false => None,
    };
    let c = Config {
        arch,
        vocab: count(j, "vocab_size", 248_320)?,
        hidden,
        heads,
        kv_heads,
        head,
        mlp,
        moe,
        full,
        rotary,
        theta,
        eps: positive(j, "", "rms_norm_eps", 1e-6)?,
        tied: flag(j, "tie_word_embeddings", false)?,
        key,
        value,
        conv: count(j, "linear_conv_kernel_dim", 4)?,
        gate,
        streams,
        hadamard: match j.get("hadamard_block_size") {
            Some(_) => Some(count(j, "hadamard_block_size", 1024)?),
            None => None,
        },
        image: None,
    };
    if c.hadamard.is_some() && experts {
        let why = "is for a Qwen 3.5 without experts";
        return Err(refused("hadamard_block_size", why));
    }
    if let Some(block) = c.hadamard
        && let Some((n, _)) = (c.widths().into_iter())
            .find(|w| !block.is_power_of_two() || !w.0.is_multiple_of(block))
    {
        let why = format!("is {block}, not a power of two that divides {n} channels");
        return Err(refused("hadamard_block_size", &why));
    }
    Ok(c)
}

/// Reads what a Qwen 4 with `hidden` channels and these `full` attention
/// layers has that a Qwen 3.5 has not.
fn read_streams(j: &Json, hidden: u64, full: &[bool]) -> Result<Streams, String> {
    let layer = match j.get("ple_layer_ids") {
        Some(Json::Arr(a)) if a.len() == 1 => a[0].as_u64().unwrap_or(0) as usize,
        _ => return Err(refused("ple_layer_ids", "is not a list of one layer")),
    };
    // The first layer is number 1.
    if layer == 0 || full.get(layer - 1) != Some(&false) {
        let why = "does not name a layer with a Gated DeltaNet";
        return Err(refused("ple_layer_ids", why));
    }
    if count(j, "ngram_size", 3)? != 3 {
        return Err(refused("ngram_size", "is not 3"));
    }
    // The table goes by the first one of a list.
    let eos = match j.get("eos_token_id") {
        Some(Json::Arr(a)) => a.first(),
        other => other,
    };
    Ok(Streams {
        count: count(j, "hc_count", 4)?,
        rank: count(j, "hc_lowrank", 320)?,
        layer: layer - 1,
        channels: count(j, "ple_embed_dim", hidden)?,
        conv: count(j, "ple_conv_kernel_size", 4)?,
        eos: (eos.and_then(Json::as_u64)).ok_or("`eos_token_id` is not a token")?,
        index: Index::read(j)?,
    })
}

impl Config {
    fn params(&self, index: Option<&Index>) -> u64 {
        let (v, c) = (self.vocab, self.hidden);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let index = index.map_or(0, |x| (x.heads + 1) * x.head * c + 2 * x.head);
        let attention = 3 * qc * c + 2 * kc * c + 2 * self.head + index;
        let [k, hk] = self.key;
        let [n, hv] = self.value;
        let d = 2 * k * hk + n * hv;
        let delta = d * c + d * self.conv + 2 * n * hv * c + 2 * n * c + 2 * n + hv;
        let full = self.full.iter().filter(|&&f| f).count() as u64;
        let layers = self.full.len() as u64;
        let head = if self.tied { 0 } else { v * c };
        // Each expert is an MLP, the router has a row for each and the
        // shared expert has a gate with one row.
        let mlp = match self.moe {
            Some(m) => m.experts * (3 * self.mlp * c + c) + m.shared.map_or(0, |s| 3 * s * c + c),
            None => 3 * self.mlp * c,
        };
        let (norms, more) = match &self.streams {
            // Each layer has the two matrices of a mean, those of an
            // addition and a norm twice and the end those of a mean.
            Some(s) => {
                let sc = s.count * c;
                let mean = sc + 2 * s.rank * sc;
                let grams = s.channels * (sc + c) + 3 * sc + sc * s.conv;
                (2 * (mean + s.count * sc), mean + grams)
            }
            None => (2 * c, c),
        };
        let layers = layers * (norms + mlp) + full * attention + (layers - full) * delta;
        let turn = self.hadamard.map_or(0, |n| {
            n * n + self.widths().iter().map(|w| w.0).sum::<u64>()
        });
        v * c + layers + more + head + turn
    }

    /// The linear layers that `lora` adapts, as [`adapted_block`] takes
    /// them, and the inputs and outputs of all of them together.
    fn adapted(&self, lora: &Lora) -> (Vec<Adapted>, u64) {
        let (c, h) = (self.hidden, self.mlp);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let vc = self.value[0] * self.value[1];
        let d = 2 * self.key[0] * self.key[1] + vc;
        let l = self.full.len() as u64;
        let la = self.full.iter().filter(|&&f| f).count() as u64;
        let ld = l - la;
        let on = |names: &[&str]| names.iter().any(|t| lora.adapts(t));
        let all = [
            (on(&["q", "k", "v"]), ("qkv", "LD", "C", "D"), ld * (c + d)),
            (on(&[GATE]), ("z", "LD", "C", "NV * HV"), ld * (c + vc)),
            (on(&["o"]), ("out", "LD", "NV * HV", "C"), ld * (vc + c)),
            (on(&["q"]), ("q", "LA", "C", "2 * QC"), la * (c + 2 * qc)),
            (on(&["k"]), ("k", "LA", "C", "KC"), la * (c + kc)),
            (on(&["v"]), ("v", "LA", "C", "KC"), la * (c + kc)),
            (on(&["o"]), ("o", "LA", "QC", "C"), la * (qc + c)),
            (on(&["gate"]), ("gate", "L", "C", "H"), l * (c + h)),
            (on(&["up"]), ("up", "L", "C", "H"), l * (c + h)),
            (on(&["down"]), ("down", "L", "H", "C"), l * (h + c)),
        ];
        let mine = all.into_iter().filter(|a| a.0);
        (mine.clone().map(|a| a.1).collect(), mine.map(|a| a.2).sum())
    }

    /// The widths of what the matrices read, each with the consts that give it.
    fn widths(&self) -> Vec<(u64, &'static str)> {
        let mut widths = vec![
            (self.hidden, "C"),
            (self.heads * self.head, "QC"),
            (self.value[0] * self.value[1], "NV * HV"),
            (self.mlp, "H"),
        ];
        let mut seen = HashSet::new();
        widths.retain(|w| seen.insert(w.0));
        widths
    }

    /// `x` of `width` channels as the matrices read it.
    fn turned(&self, x: &str, width: u64) -> String {
        match self.hadamard {
            Some(_) => format!("turn({x}, m.signs_{width}, m.hadamard)"),
            None => x.to_string(),
        }
    }

    /// The layers with full attention, or the others, as a list of indices
    /// for a tensor's name.
    fn layers(&self, full: bool) -> String {
        super::list((0..self.full.len()).filter(|&l| self.full[l] == full))
    }
}

/// The params of a Qwen 4 in place of the norms of a Qwen 3.5: those of its
/// streams and of its n-grams.
fn stream_params(s: &Streams) -> Vec<Param<'static>> {
    let params = table(
        "
attn_norm | f32[L, S * C] | zeros | model.layers.{}.attn_hyper_connection.hc_norm.weight
attn_mix_down_w | f32[L, SR, S * C] | std | \
    model.layers.{}.attn_hyper_connection.input_mix_weight_down.weight
attn_mix_up_w | f32[L, S * C, SR] | std | \
    model.layers.{}.attn_hyper_connection.input_mix_weight_up.weight
attn_add_w | f32[L, S, S * C] | std | \
    model.layers.{}.attn_hyper_connection.block_inject_weight.weight
mlp_norm | f32[L, S * C] | zeros | model.layers.{}.mlp_hyper_connection.hc_norm.weight
mlp_mix_down_w | f32[L, SR, S * C] | std | \
    model.layers.{}.mlp_hyper_connection.input_mix_weight_down.weight
mlp_mix_up_w | f32[L, S * C, SR] | std | \
    model.layers.{}.mlp_hyper_connection.input_mix_weight_up.weight
mlp_add_w | f32[L, S, S * C] | std | model.layers.{}.mlp_hyper_connection.block_inject_weight.weight
gram_key_w | f32[S * C, P] | std | model.layers.{grams}.ple.key_proj.weight
gram_value_w | f32[C, P] | std | model.layers.{grams}.ple.value_proj.weight
gram_key_norm | f32[S * C] | zeros | model.layers.{grams}.ple.norm_key.weight
gram_norm | f32[S * C] | zeros | model.layers.{grams}.ple.norm_query.weight
gram_conv_norm | f32[S * C] | zeros | model.layers.{grams}.ple.norm_conv.weight
gram_conv | f32[S * C, 1, PW] | std | model.layers.{grams}.ple.conv1d.weight
norm_w | f32[S * C] | zeros | model.hyper_connection_mixer.hc_norm.weight
mix_down_w | f32[SR, S * C] | std | model.hyper_connection_mixer.input_mix_weight_down.weight
mix_up_w | f32[S * C, SR] | std | model.hyper_connection_mixer.input_mix_weight_up.weight
",
    );
    let at = s.layer.to_string();
    let ours = params
        .into_iter()
        .map(|p| (p.0, p.1, p.2, p.3.replace("{grams}", &at)));
    ours.collect()
}

/// The functions of the streams and of the n-grams of the model `m`.
fn stream_fns(m: &str, s: &Streams) -> String {
    let conv: Vec<String> = (0..s.conv)
        .map(|by| match by {
            0 => "y * w[:, :, PW - 1]".into(),
            _ => format!("shift(y, {}, axis = 1) * w[:, :, PW - 1 - {by}]", 3 * by),
        })
        .collect();
    format!(
        r#"
// Every stream starts as the embedding of the token.
fn start(e: f32[B, T, C]) -> f32[B, T, S, C] {{
  let e = e.reshape(B, T, 1, C);
  return concat({copies}, axis = 2);
}}

// The RMSNorm of each stream alone.
fn stream_norm(x: f32[B, T, S, C], w: f32[S * C]) -> f32[B, T, S, C] {{
  return unit(x) * (1.0 + w.reshape(S, C));
}}

// What a layer reads: the mean of the streams, each channel times a gate.
fn mix(h: f32[B, T, S, C], down: f32[SR, S * C], up: f32[S * C, SR]) -> f32[B, T, C] {{
  let gate = sigmoid(silu(h.reshape(B, T, S * C) @ down.T * (1.0 / S)) @ up.T);
  return mean(gate.reshape(B, T, S, C) * h, 2);
}}

// Adds y, what a layer gave, to each stream of x, times a gate. h is x after
// the norm.
fn add(x: f32[B, T, S, C], h: f32[B, T, S, C], y: f32[B, T, C], w: f32[S, S * C]) -> f32[B, T, S, C] {{
  let gate = 2.0 * sigmoid(h.reshape(B, T, S * C) @ w.T * (1.0 / S));
  return x + gate.reshape(B, T, S, 1) * y.reshape(B, T, 1, C);
}}

// Adds a value made of the embeddings of the n-grams that end at each token,
// times a gate for each stream and a causal convolution of it that reads
// every third token.
fn add_grams(m: {m}, x: f32[B, T, S, C], grams: f32[B, T, P]) -> f32[B, T, S, C] {{
  let key = stream_norm((grams @ m.gram_key_w.T).reshape(B, T, S, C), m.gram_key_norm);
  let s = sum(key * stream_norm(x, m.gram_norm), -1, keep) * (1.0 / sqrt(C));
  let root = sqrt(max(abs(s), 1e-6));                   // with the sign of s
  let gate = sigmoid(where(s > 0.0, root, where(s < 0.0, -root, 0.0)));
  let v = gate * (grams @ m.gram_value_w.T).reshape(B, T, 1, C);
  let y = stream_norm(v, m.gram_conv_norm);
  let w = m.gram_conv.reshape(S, C, PW);
  return x + v + silu({conv});
}}
"#,
        copies = vec!["e"; s.count as usize].join(", "),
        conv = conv.join("\n              + ")
    )
}

/// What a convolution of `tokens` tokens gives: it adds the channels of W
/// tokens, the last one first.
pub(super) fn convolved(tokens: u64) -> String {
    let read = |by| match by {
        0 => "x * w[:, 0, W - 1]".into(),
        _ => format!("shift(x, {by}, axis = 1) * w[:, 0, W - 1 - {by}]"),
    };
    (0..tokens)
        .map(read)
        .collect::<Vec<_>>()
        .join("\n       + ")
}

/// The functions of a program with Gated DeltaNets whose convolution reads
/// `tokens` tokens.
pub(super) fn delta_fns(tokens: u64) -> String {
    format!(
        r#"fn l2norm[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(sum(x * x, -1, keep) + 1e-6);
}}

{SIGMOID_FN}{SILU_FN}{SOFTPLUS_FN}// A causal convolution over time, for each channel alone.
fn conv(x: f32[B, T, D], w: f32[D, 1, W]) -> f32[B, T, D] {{
  return {};
}}

"#,
        convolved(tokens)
    )
}

/// The functions that take a vector to the basis of the matrices and back.
const TURN_FNS: &str = "
// What the ternary matrices read in place of x: each channel times its sign
// and then each HB channels times the Hadamard matrix h.
fn turn[N, D](x: f32[N, T, D], signs: f32[D], h: f32[HB, HB]) -> f32[N, T, D] {
  return ((x * signs).reshape(N, T, D / HB, HB) @ h).reshape(N, T, D);
}

// The way back, for the rows of the embedding. The matrix is its own inverse.
fn turn_back[N, D](x: f32[N, T, D], signs: f32[D], h: f32[HB, HB]) -> f32[N, T, D] {
  return (x.reshape(N, T, D / HB, HB) @ h).reshape(N, T, D) * signs;
}
";

fn write(c: &Config, o: &NewOptions) -> String {
    let model = if c.streams.is_some() {
        "Qwen4"
    } else {
        "Qwen3_5"
    };
    let ([k, hk], [n, hv]) = (c.key, c.value);
    let index = sparse(c, o.context);
    let layers = c.full.len();
    let full = c.full.iter().filter(|&&f| f).count();
    let lm_head = lm_head(c.tied);
    let w = WeightFiles::new(o.sharded);
    let lora = o.lora.as_ref();
    let (adapters, sizes) = lora.map_or_else(Default::default, |l| c.adapted(l));
    let mlp = match c.moe {
        Some(m) => m.describe(),
        None => "SwiGLU".to_string(),
    };
    let mut s = comment(&format!(
        "A {} model, written by `frugl new` from the model's config.json: \
         {layers} layers, {} channels, {mlp}, RMSNorm that scales by 1 + w and \
         {lm_head}. {} layers have a Gated DeltaNet with {n} value heads over {k} \
         key heads of {hk} channels. {full} layers have full attention with {} \
         query heads over {} key/value heads of {} channels, query and key norms, \
         an output gate and RoPE with base {} on {} channels of each head.{}{} {} \
         params.{}",
        c.arch,
        c.hidden,
        layers - full,
        c.heads,
        c.kv_heads,
        c.head,
        c.theta,
        c.rotary,
        c.streams.as_ref().map_or(String::new(), |s| format!(
            " A token has {} streams of channels between the layers. Layer {} adds the \
             embeddings of its n-grams, whose table stays in the model's files and is not \
             among the params. {}",
            s.count,
            s.layer,
            match index {
                Some(x) => format!(
                    "Its attention is sparse: each token reads the {} blocks of {} tokens that \
                     it scores highest and the last tokens, which do not fill a block yet.",
                    x.budget / x.block,
                    x.block
                ),
                None => format!(
                    "The attention is that of the model up to {} tokens.",
                    s.index.dense()
                ),
            }
        )),
        c.hadamard.map_or(String::new(), |n| format!(
            " Its matrices are ternary: 0 and one size with either sign in each 128 \
                 values of a row. They read their input in another basis, a sign for each \
                 channel times a Hadamard matrix of {n} rows."
        )),
        grouped(c.params(index)),
        lora.map_or(String::new(), |l| match c.streams {
            Some(_) => l.trains(sizes),
            None => l.adds(sizes),
        }),
    ));
    s += "//\n";
    s += &comment(
        "Each kind of layer has params of its own. A list in the braces of a tensor \
         name, such as `{0..3,4..7}`, gives the layers of that kind.",
    );
    let note = match c.streams {
        Some(_) => {
            "Take the tokenizer.json and the chat_template.jinja from the folder \
             tokenizer-compat of that page."
        }
        None => "",
    };
    s += &usage(&o.file, &w, lora.is_some(), o.tune, note);
    s += &format!(
        "const V = {};\n\
         const C = {};  const L = {layers};  const H = {};\n\
         // Full attention: layers, heads, key/value heads and group size.\n\
         const LA = {full};  const NH = {};  const HS = {};  const NKV = {};  const G = NH / NKV;\n\
         const QC = NH * HS;  const KC = NKV * HS;   // query and key/value channels\n\
         const R = {};   // pairs of channels that RoPE turns\n\
         const THETA = {:?};   // rope_theta\n\
         // Gated DeltaNet: layers, key heads and their channels, value heads and theirs.\n\
         const LD = {};  const NK = {k};  const HK = {hk};  const NV = {n};  const HV = {hv};\n\
         const GV = NV / NK;  const K = NK * HK;  const D = 2 * K + NV * HV;   // value heads of a key head, key channels, channels of the convolution\n\
         const W = {};   // tokens that the convolution reads\n\
         {}\
         const B = {};  const T = {};\n",
        c.vocab,
        c.hidden,
        c.mlp,
        c.heads,
        c.head,
        c.kv_heads,
        c.rotary / 2,
        c.theta,
        layers - full,
        c.conv,
        c.image.map_or(String::new(), |t| format!(
            "const IMAGE = {t};   // the token of a picture\n\
             const A = {};   // R / 3 rounded up: pairs that turn by the time of a token\n",
            (c.rotary / 2).div_ceil(3)
        )),
        o.batch,
        o.context
    );
    if let Some(n) = c.hadamard {
        s += &format!("const HB = {n};   // channels that a Hadamard matrix turns together\n");
    }
    if let Some(m) = c.moe {
        s += &m.consts();
    }
    if let Some(x) = &c.streams {
        s += &format!(
            "const S = {};  const SR = {};   // streams and the channels inside their gates\n\
             const P = {};  const EOS = {};   // channels of the n-grams and the token that ends a text\n\
             const PW = {};   // tokens that the convolution of the n-grams reads\n",
            x.count, x.rank, x.channels, x.eos, x.conv
        );
        s += &match index {
            Some(x) => format!(
                "const IH = {};  const IC = {};   // heads that score blocks of tokens and their channels\n\
                 const IG = {};  const IT = {};   // tokens of a block and of all blocks that a token reads\n\
                 const N = floor(T / IG);   // full blocks\n",
                x.heads, x.head, x.block, x.budget
            ),
            None => format!(
                "const LONGEST = {};   // the most tokens for T: after them the model's attention is sparse\n",
                x.index.dense()
            ),
        };
    }
    s += &lora_consts(lora);

    let mut params = table("wte | f32[V, C] | std | model.embed_tokens.weight");
    params.extend(match &c.streams {
        Some(s) => stream_params(s),
        None => table(
            "
attn_norm | f32[L, C] | zeros | model.layers.{}.input_layernorm.weight
mlp_norm  | f32[L, C] | zeros | model.layers.{}.post_attention_layernorm.weight
",
        ),
    });
    // The experts of a layer are in two tensors, the first with the gate
    // projection of each expert above its up projection.
    params.extend(match c.moe {
        Some(_) => table(
            "
router_w  | f32[L, E, C]        | std | model.layers.{}.mlp.gate.weight
gate_up_w | f32[L, E, 2 * H, C] | std | model.layers.{}.mlp.experts.gate_up_proj
down_w    | f32[L, E, C, H]     | std | model.layers.{}.mlp.experts.down_proj
",
        ),
        None => table(
            "
gate_w | f32[L, H, C] | std | model.layers.{}.mlp.gate_proj.weight
up_w   | f32[L, H, C] | std | model.layers.{}.mlp.up_proj.weight
down_w | f32[L, C, H] | std | model.layers.{}.mlp.down_proj.weight
",
        ),
    });
    if c.moe.is_some() {
        params.extend(shared_params());
    }
    params.extend(table(
        "
qkv_w      | f32[LD, D, C]       | std   | model.layers.{linear}.linear_attn.in_proj_qkv.weight
conv       | f32[LD, D, 1, W]    | std   | model.layers.{linear}.linear_attn.conv1d.weight
z_w        | f32[LD, NV * HV, C] | std   | model.layers.{linear}.linear_attn.in_proj_z.weight
beta_w     | f32[LD, NV, C]      | std   | model.layers.{linear}.linear_attn.in_proj_b.weight
decay_w    | f32[LD, NV, C]      | std   | model.layers.{linear}.linear_attn.in_proj_a.weight
decay_b    | f32[LD, NV]         | ones  | model.layers.{linear}.linear_attn.dt_bias
decay_log  | f32[LD, NV]         | zeros | model.layers.{linear}.linear_attn.A_log
delta_norm | f32[LD, HV]         | ones  | model.layers.{linear}.linear_attn.norm.weight
out_w      | f32[LD, C, NV * HV] | std   | model.layers.{linear}.linear_attn.out_proj.weight
q_w        | f32[LA, 2 * QC, C]  | std   | model.layers.{attention}.self_attn.q_proj.weight
k_w        | f32[LA, KC, C]      | std   | model.layers.{attention}.self_attn.k_proj.weight
v_w        | f32[LA, KC, C]      | std   | model.layers.{attention}.self_attn.v_proj.weight
q_norm     | f32[LA, HS]         | zeros | model.layers.{attention}.self_attn.q_norm.weight
k_norm     | f32[LA, HS]         | zeros | model.layers.{attention}.self_attn.k_norm.weight
o_w        | f32[LA, C, QC]      | std   | model.layers.{attention}.self_attn.o_proj.weight
",
    ));
    if index.is_some() {
        params.extend(table(
            "
index_w | f32[LA, (IH + 1) * IC, C] | std | \
    model.layers.{attention}.self_attn.indexer.index_qk_proj.weight
index_q_norm | f32[LA, IC] | zeros | model.layers.{attention}.self_attn.indexer.q_layernorm.weight
index_k_norm | f32[LA, IC] | zeros | model.layers.{attention}.self_attn.indexer.k_layernorm.weight
",
        ));
    }
    if c.streams.is_none() {
        params.extend(table("norm_w | f32[C] | zeros | model.norm.weight"));
    }
    if !c.tied {
        params.extend(table(HEAD_PARAM));
    }
    let signs: Vec<[String; 3]> = match c.hadamard {
        Some(_) => (c.widths().iter())
            .map(|(n, of)| {
                [
                    format!("signs_{n}"),
                    format!("f32[{of}]"),
                    format!("\"hadamard.signs_{n}\""),
                ]
            })
            .collect(),
        None => Vec::new(),
    };
    if c.hadamard.is_some() {
        params.extend(table(
            "hadamard | f32[HB, HB] | normal(1.0 / sqrt(HB)) | hadamard.matrix",
        ));
        for [name, ty, tensor] in &signs {
            params.push((name, ty, "ones", tensor.clone()));
        }
    }
    let lists = [
        ("linear", &c.layers(false)[..]),
        ("attention", &c.layers(true)),
    ];
    let params = on_layers(params, &lists);
    s += &adapted_block(model, &params, &adapters);
    let values = n * hv;
    // Linear layer `t`, number `i`, on `x`.
    let linear = |t: &str, x: &str, i: &str| {
        let width = match t {
            "out" => values,
            "o" => c.heads * c.head,
            "down" => c.mlp,
            _ => c.hidden,
        };
        // The update reads `x` as it is.
        let read = adapted_linear(&adapters, t, x, i);
        c.turned(x, width) + &read[x.len()..]
    };
    if lora.is_some() {
        s += LORA_FN;
    }
    if c.hadamard.is_some() {
        s += TURN_FNS;
    }
    if let Some(moe) = c.moe {
        s += &moe_fns(model, moe, None);
    }
    if let Some(streams) = &c.streams {
        s += &stream_fns(model, streams);
    }
    let mlp = match c.moe {
        _ if c.streams.is_some() => "let h = stream_norm(x, m.mlp_norm[l]);\n  \
             let y = experts(m, l, mix(h, m.mlp_mix_down_w[l], m.mlp_mix_up_w[l]));\n  \
             return add(x, h, y, m.mlp_add_w[l]);"
            .to_string(),
        Some(_) => "return x + experts(m, l, rmsnorm(x, m.mlp_norm[l]));".to_string(),
        None => format!(
            "let h = rmsnorm(x, m.mlp_norm[l]);\n  \
             let y = silu({}) * ({});\n  \
             let y = {};\n  \
             return x + y;",
            linear("gate", "h", "l"),
            linear("up", "h", "l"),
            linear("down", "y", "l")
        ),
    };

    // With sparse attention, what the program computes for it, the angles of
    // the blocks as arguments and as parameters, and the scores.
    let scores = "rope(q, ct, st) @ rope(k, ct, st).T * (1.0 / sqrt(HS))";
    let (index_fn, more, more_typed, scores) = match index {
        Some(x) => (
            index_fn(x.block),
            ", cb, sb",
            ", cb: f32[T, R], sb: f32[T, R]",
            format!("where(read(m, x, i, ct, st, cb, sb).reshape(B, 1, 1, T, T), {scores}, -1e39)"),
        ),
        None => (String::new(), "", "", scores.to_string()),
    };

    let wte = match c.hadamard {
        Some(_) => format!("turn_back(m.wte[idx], m.signs_{}, m.hadamard)", c.hidden),
        None => "m.wte[idx]".to_string(),
    };
    let with_image = format!("where(idx.reshape(B, T, 1) == IMAGE, image, {wte})");
    // Text has one position for each token. With pictures each token has a
    // time, a height and a width, which turn every third pair each.
    let (by, turn, wte, forward) = match c.image {
        None if c.streams.is_some() => (
            "pos",
            "f32[T, R]",
            "start(m.wte[idx])",
            "// `grams` holds the embeddings of the n-grams that end at each token.
fn forward(m: Qwen4, idx: i32[B, T], grams: f32[B, T, P]) -> f32[B, T, V] {
  let pos = arange(LONGEST)[:T];
  let angle = pos.reshape(T, 1) * exp(arange(R) * (-log(THETA) / R));   // [T, R]",
        ),
        None => (
            "pos",
            "f32[T, R]",
            &wte[..],
            "fn forward(m: Qwen3_5, idx: i32[B, T]) -> f32[B, T, V] {
  let angle = arange(T).reshape(T, 1) * exp(arange(R) * (-log(THETA) / R));   // [T, R]",
        ),
        Some(_) => (
            "at[i % 3]",
            "f32[B, 1, 1, T, R]",
            &with_image[..],
            "// `image` holds the vector of each token of a picture and `at` the time, the
// height and the width of every token.
fn forward(m: Qwen3_5, idx: i32[B, T], image: f32[B, T, C], at: f32[B, T, 3]) -> f32[B, T, V] {
  let angle = at.reshape(B, T, 1, 3) * exp(arange(3 * A).reshape(A, 3) * (-log(THETA) / R));
  let angle = angle.reshape(B, T, 3 * A)[:, :, :R].reshape(B, 1, 1, T, R);",
        ),
    };
    let state = if c.streams.is_some() {
        "f32[B, T, S, C]"
    } else {
        "f32[B, T, C]"
    };
    let layer = |y: &str| match c.streams {
        Some(_) => format!(
            "let h = stream_norm(x, m.attn_norm[l]);\n  \
             let y = {}\n  \
             return mlp(m, add(x, h, y, m.attn_add_w[l]), l);",
            y.replace("X", "mix(h, m.attn_mix_down_w[l], m.attn_mix_up_w[l])")
        ),
        None => format!(
            "return mlp(m, x + {}, l);",
            y.replace("X", "rmsnorm(x, m.attn_norm[l])")
                .trim_end_matches(';')
        ),
    };
    s += &format!(
        r#"
// RMSNorm without its weight.
fn unit[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e});
}}

// This RMSNorm scales by 1 + w, so a weight of 0 keeps the normalized value.
fn rmsnorm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return unit(x) * (1.0 + w);
}}

{delta_fns}// Gated DeltaNet. Each value head keeps an HK x HV matrix that is 0 before
// the first token. At each token it decays by exp(g), then takes the key
// times the part of the value that it does not give for that key yet,
// scaled by beta. The query then reads it. Value head h uses query and key
// head h / GV.
fn delta_net(m: {model}, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let qkv = silu(conv({qkv}, m.conv[i]));
  let q = l2norm(qkv[:, :, :K].reshape(B, T, NK, 1, HK)).permute(0, 2, 3, 1, 4) * (1.0 / sqrt(HK));
  let k = l2norm(qkv[:, :, K:2 * K].reshape(B, T, NK, 1, HK)).permute(0, 2, 3, 1, 4);
  let v = qkv[:, :, 2 * K:].reshape(B, T, NK, GV, HV).permute(0, 2, 3, 1, 4);   // [B,NK,GV,T,HV]
  let g = -exp(m.decay_log[i]) * softplus(x @ m.decay_w[i].T + m.decay_b[i]);
  let g = g.reshape(B, T, NK, GV).permute(0, 2, 3, 1);                          // [B,NK,GV,T]
  let beta = sigmoid(x @ m.beta_w[i].T).reshape(B, T, NK, GV, 1).permute(0, 2, 3, 1, 4);
  let w = k * beta;
  let y = decay_mul(q, w, decay_solve(k, w, v, g), g).permute(0, 3, 1, 2, 4);
  let y = (unit(y) * m.delta_norm[i]).reshape(B, T, NV * HV);
  let y = y * {gate}({z});
  return {out};
}}

// RoPE: the pair (x[i], x[i+R]) of a head turns by the angle
// {by} * THETA^(-i/R). The channels from 2R on stay.
fn rope[M](x: f32[B, NKV, M, T, HS], ct: {turn}, st: {turn}) -> f32[B, NKV, M, T, HS] {{
  return {rope};
}}

{index_fn}// Full attention. The first half of each query head is the query and the
// second half the gate of the output. Query head h reads key/value head
// h / G.
fn attention(m: {model}, x: f32[B, T, C], i: int, ct: {turn}, st: {turn}{more_typed}) -> f32[B, T, C] {{
  let qg = ({q}).reshape(B, T, NH, 2 * HS);
  let q = rmsnorm(qg[:, :, :, :HS], m.q_norm[i]).reshape(B, T, NKV, G, HS).permute(0, 2, 3, 1, 4);
  let k = rmsnorm(({k}).reshape(B, T, NKV, 1, HS), m.k_norm[i]).permute(0, 2, 3, 1, 4);
  let v = ({v}).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let p = softmax(causal_mask({scores}), -1);   // [B,NKV,G,T,T]
  let y = (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, QC);
  let y = y * sigmoid(qg[:, :, :, HS:].reshape(B, T, QC));
  return {o};
}}

fn mlp(m: {model}, x: {state}, l: int) -> {state} {{
  {mlp}
}}

// Layer l, whose Gated DeltaNet is number i.
fn linear_layer(m: {model}, x: {state}, l: int, i: int) -> {state} {{
  {linear_layer}
}}

// Layer l, whose full attention is number i.
fn full_layer(m: {model}, x: {state}, l: int, i: int, ct: {turn}, st: {turn}{more_typed}) -> {state} {{
  {full_layer}
}}

{forward}
  let ct = cos(angle);
  let st = sin(angle);
{block_angle}  var x = {wte};
"#,
        forward = match index {
            Some(_) => forward.replace("arange(LONGEST)[:T]", "arange(T)"),
            None => forward.to_string(),
        },
        block_angle = match index {
            Some(_) => {
                "  // A block turns by the angle of its first token.\n  \
                 let start = (pos - (IG - 1)).reshape(T, 1) * exp(arange(R) * (-log(THETA) / R));\n  \
                 let cb = cos(start);\n  let sb = sin(start);\n"
            }
            None => "",
        },
        eps = c.eps,
        linear_layer = layer("delta_net(m, X, i);"),
        full_layer = layer(&format!("attention(m, X, i, ct, st{more});")),
        gate = c.gate,
        qkv = linear("qkv", "x", "i"),
        z = linear("z", "x", "i"),
        out = linear("out", "y", "i"),
        q = linear("q", "x", "i"),
        k = linear("k", "x", "i"),
        v = linear("v", "x", "i"),
        o = linear("o", "y", "i"),
        delta_fns = delta_fns(c.conv),
        rope = match c.rotary == c.head {
            true => {
                "concat(x[:, :, :, :, :R] * ct - x[:, :, :, :, R:] * st,\n                x[:, :, :, :, R:] * ct + x[:, :, :, :, :R] * st, axis = -1)"
            }
            false => {
                "concat(x[:, :, :, :, :R] * ct - x[:, :, :, :, R:2 * R] * st,\n                x[:, :, :, :, R:2 * R] * ct + x[:, :, :, :, :R] * st,\n                x[:, :, :, :, 2 * R:], axis = -1)"
            }
        },
    );
    let grams = c.streams.as_ref().map(|s| s.layer);
    // One loop for each run of layers of one kind.
    let mut a = 0;
    for run in c.full.chunk_by(|x, y| x == y) {
        let (full, b) = (run[0], a + run.len());
        let i = match c.full[..a].iter().filter(|&&f| f != full).count() {
            0 => "l".to_string(),
            n => format!("l - {n}"),
        };
        s += &match full {
            true => {
                format!("  for l in {a}..{b} {{ x = full_layer(m, x, l, {i}, ct, st{more}); }}\n")
            }
            false => {
                let run = |a: usize, b: usize| match a < b {
                    true => format!("  for l in {a}..{b} {{ x = linear_layer(m, x, l, {i}); }}\n"),
                    false => String::new(),
                };
                match grams.filter(|l| (a..b).contains(l)) {
                    Some(l) => run(a, l) + "  x = add_grams(m, x, grams);\n" + &run(l, b),
                    None => run(a, b),
                }
            }
        };
        a = b;
    }
    let head = head_term(c.tied);
    let last = match c.streams {
        Some(_) => "mix(stream_norm(x, m.norm_w), m.mix_down_w, m.mix_up_w)",
        None => "rmsnorm(x, m.norm_w)",
    };
    let last = c.turned(last, c.hidden);
    s += &format!("  return {last} @ {head}\n}}\n");
    let frozen = lora.map(|l| {
        let names = "wte, *_norm, *_w, conv, decay_b, decay_log";
        let head = if c.tied { "" } else { ", lm_head" };
        let grams = if c.streams.is_some() {
            ", gram_conv"
        } else {
            ""
        };
        let turn = if c.hadamard.is_some() {
            ", hadamard, signs_*"
        } else {
            ""
        };
        (
            format!("{names}{grams}{head}{turn}"),
            l.weights.filter(|_| c.hadamard.is_none()),
        )
    });
    let more = match (c.image, &c.streams) {
        (Some(_), _) => [", image = C", ", batch.image, batch.at"],
        (None, Some(_)) => [", grams = P, eos = EOS", ", batch.grams"],
        (None, None) => ["", ""],
    };
    let adapts = frozen.is_some();
    let train = train_block(model, w.weights, frozen, o.tune, more);
    let train = match c.hadamard.is_some() {
        true => {
            // LoRA freezes the basis with all else.
            let (basis, note) = match adapts {
                true => ("", "2.125 bits a weight, as it is"),
                false => (
                    "  freeze    hadamard, signs_*;   // the basis, not weights\n",
                    "what trains is in f32",
                ),
            };
            let store = format!(
                "{basis}  store     ternary for frozen except beta_w, decay_w, hadamard;   // {note}\n"
            );
            train.replacen("  steps ", &(store + "  steps "), 1)
        }
        false => train,
    };
    s += &match c.image {
        // At 1e-3 the first step on a receipt doubles the loss of the next one
        // with the 0.8B, in PyTorch too.
        Some(_) if adapts => {
            let usual = format!("lr = {}", lora_rate(o.tune));
            train.replacen(&usual, "lr = 2e-4", 1)
        }
        // At 1e-3 the held-out loss of Ternary-Bonsai-2.5-27B fell from 0.89 to
        // 0.46 in 5 steps and was back at 0.71 after 10. At 2e-4 that of
        // Qwen3.8-27B fell from 1.28 to 0.91 in 40.
        None if adapts && c.moe.is_none() && c.params(None) > 10_000_000_000 => {
            let usual = format!("lr = {}", lora_rate(o.tune));
            train.replacen(&usual, "lr = 2e-4", 1)
        }
        _ => train,
    };
    s
}

/// The functions that pick what sparse attention with blocks of `block`
/// tokens reads.
fn index_fn(block: u64) -> String {
    let sum: String = (1..block)
        .map(|k| format!(" + shift(k, {k}, axis = 1)"))
        .collect();
    format!(
        r#"// RoPE for the queries and the blocks of the sparse attention.
fn turned(x: f32[B, T, IC], ct: f32[T, R], st: f32[T, R]) -> f32[B, T, IC] {{
  return concat(x[:, :, :R] * ct - x[:, :, R:2 * R] * st,
                x[:, :, R:2 * R] * ct + x[:, :, :R] * st,
                x[:, :, 2 * R:], axis = -1);
}}

// Which tokens each token reads: those of the blocks that it scores highest,
// up to IT tokens, and those after the last full block. A block's score is
// the sum over IH heads of the positive products of a query and the block's
// key, which is made of the mean of its tokens. Of blocks with a score of 0
// the first count more.
fn read(m: Qwen4, x: f32[B, T, C], i: int, ct: f32[T, R], st: f32[T, R], cb: f32[T, R], sb: f32[T, R]) -> bool[B, T, T] {{
  let qk = x @ m.index_w[i].T;
  let k = qk[:, :, IH * IC:];
  // Position t has the key of the block that ends there.
  let k = (k{sum}) * (1.0 / IG);
  let k = turned(rmsnorm(k, m.index_k_norm[i]), cb, sb);
  var s = zeros(B, T, T);
  for h in 0..IH {{
    let q = turned(rmsnorm(qk[:, :, h * IC:(h + 1) * IC], m.index_q_norm[i]), ct, st);
    s = s + max(q @ k.T, 0.0);
  }}
  let s = causal_mask(where(s > 0.0, s, arange(T) * (-1.0 / T)));
  // The scores of the blocks, -1e9 for one that is not full yet.
  let s = max(s.permute(2, 0, 1)[(arange(N) * IG + (IG - 1)) as i32].permute(1, 2, 0), -1e9);
  // The lowest score that is read is between these. Each turn looks at 7
  // places in between.
  var low = zeros(B, T, 1) - 1.0;
  var high = 2.0 * max(max(s, axis = -1, keep), 0.0) + 1.0;
  for _ in 0..11 {{
    let at = low + (high - low) * ((arange(7) + 1.0) * 0.125);   // [B,T,7]
    let more = sum((s.reshape(B, T, 1, N) >= at.reshape(B, T, 7, 1)) as f32, -1) > IT / IG;
    low = max(where(more, at, low), axis = -1, keep);
    high = min(where(more, high, at), axis = -1, keep);
  }}
  let full = where(s < -1.0, 1e30, s) >= high;
  let of = min((arange(T) + 0.5) * (1.0 / IG), N - 0.5) as i32;   // the block of each token
  let full = (full as f32).permute(2, 0, 1)[of].permute(1, 2, 0);
  return where(arange(T) < N * IG, full, 1.0) > 0.5;
}}

"#
    )
}

#[cfg(test)]
mod tests {
    use super::super::{Lora, hf_image_program, hf_longest, hf_lora_targets, hf_program};
    use super::*;

    fn opts() -> NewOptions {
        NewOptions {
            batch: 1,
            context: 128,
            file: "model.frugl".into(),
            sharded: true,
            lora: None,
            tune: crate::Tune::Text,
        }
    }

    /// The config.json of a model with the sizes in `text`. What all the
    /// sizes of the family share is here.
    fn config(text: &str) -> String {
        format!(
            r#"{{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
                "vision_config": {{"model_type": "qwen3_5"}}, "text_config": {{{text},
                "attention_bias": false, "attention_dropout": 0.0, "attn_output_gate": true,
                "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu",
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                "linear_num_key_heads": 16, "linear_value_head_dim": 128,
                "max_position_embeddings": 262144, "mlp_only_layers": [],
                "model_type": "qwen3_5_text", "rms_norm_eps": 1e-06, "vocab_size": 248320,
                "rope_parameters": {{"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                  "rope_type": "default", "rope_theta": 10000000,
                  "partial_rotary_factor": 0.25}}}}}}"#
        )
    }

    const QWEN3_5_0_8B: &str = r#""hidden_size": 1024, "intermediate_size": 3584,
        "num_hidden_layers": 24, "num_attention_heads": 8, "num_key_value_heads": 2,
        "linear_num_value_heads": 16, "tie_word_embeddings": true"#;

    const QWEN3_5_9B: &str = r#""hidden_size": 4096, "intermediate_size": 12288,
        "num_hidden_layers": 32, "num_attention_heads": 16, "num_key_value_heads": 4,
        "linear_num_value_heads": 32, "tie_word_embeddings": false"#;

    fn compile(src: &str) -> frugl_front::Module {
        frugl_front::compile(src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", src)))
    }

    /// The count is that of the text tensors in the model's file.
    #[test]
    fn qwen3_5_0_8b_compiles_with_its_param_count() {
        let src = hf_program(config(QWEN3_5_0_8B).as_bytes(), &opts()).unwrap();
        assert!(
            src.contains("752,393,024\n") || src.contains("752,393,024 "),
            "{src}"
        );
        assert!(src.contains("\"model.layers.{0..3,4..7,8..11,12..15,16..19,20..23}.linear_attn."));
        assert!(src.contains("\"model.layers.{3,7,11,15,19,23}.self_attn.q_proj.weight\""));
        assert!(src.contains("  for l in 4..7 { x = linear_layer(m, x, l, l - 1); }\n"));
        assert!(src.contains("  for l in 7..8 { x = full_layer(m, x, l, l - 6, ct, st); }\n"));
        let m = compile(&src);
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        assert_eq!(n, 752_393_024);
        let longest = hf_longest(config(QWEN3_5_0_8B).as_bytes());
        assert_eq!(longest, Ok(Some(262_144)));
    }

    /// The Hadamard matrix has a power of two rows, and blocks of it fill each input.
    #[test]
    fn a_basis_that_does_not_divide_the_channels_is_refused() {
        for (block, fits) in [(1024, true), (7, false), (8192, false)] {
            let config = config(QWEN3_5_9B).replace(
                "\"text_config\": {",
                &format!("\"text_config\": {{\"hadamard_block_size\": {block},"),
            );
            let r = hf_program(config.as_bytes(), &opts());
            let want = format!("`hadamard_block_size` is {block}, not a power of two that divides");
            assert!(
                r.is_ok() == fits && r.err().is_none_or(|e| e.contains(&want)),
                "{block}"
            );
        }
    }

    /// Only the matrices of a model without experts read the basis, so others are refused, and
    /// so are weights that would round, also with pictures.
    #[test]
    fn a_basis_is_for_ternary_weights_without_experts() {
        let turned = |config: &str| {
            let with = "\"text_config\": {\"hadamard_block_size\": 64,";
            config.replacen("\"text_config\": {", with, 1)
        };
        for config in [
            include_str!("../../tests/qwen3_5_moe_config.json"),
            include_str!("../../tests/qwen4_moe_config.json"),
        ] {
            let e = hf_program(turned(config).as_bytes(), &opts()).unwrap_err();
            assert!(e.contains("is for a Qwen 3.5 without experts"), "{e}");
        }
        let mut lora = Lora::new(16, Lora::targets("all").unwrap());
        lora.weights = Some(Weights::Q4);
        let o = NewOptions {
            lora: Some(lora),
            ..opts()
        };
        let e = hf_program(turned(&config(QWEN3_5_9B)).as_bytes(), &o).unwrap_err();
        assert!(e.contains("Leave --weights out"), "{e}");
    }

    /// A LoRA of a large model starts at a lower rate.
    #[test]
    fn a_lora_of_a_27b_starts_lower() {
        let b27 = r#""hidden_size": 5120, "intermediate_size": 17408,
            "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
            "linear_num_value_heads": 48, "tie_word_embeddings": false"#;
        let tuned = NewOptions {
            lora: Some(Lora::new(16, Lora::targets("all").unwrap())),
            ..opts()
        };
        for (text, lr) in [(QWEN3_5_9B, "1e-3"), (b27, "2e-4")] {
            let src = hf_program(config(text).as_bytes(), &tuned).unwrap();
            assert!(src.contains(&format!("AdamW(lr = {lr});")), "{src}");
        }
    }

    /// The 9B has an LM head of its own and two value heads to a key head.
    #[test]
    fn the_9b_compiles_with_its_param_count() {
        let src = hf_program(config(QWEN3_5_9B).as_bytes(), &opts()).unwrap();
        let m = compile(&src);
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        let c = Json::parse(config(QWEN3_5_9B).as_bytes()).unwrap();
        let c = read(c.get("text_config").unwrap()).unwrap();
        assert_eq!(n as u64, c.params(None));
        assert!(src.contains("\"lm_head.weight\""));
    }

    /// The fields of Qwen3.5-35B-A3B's config.json that the program reads.
    const QWEN3_5_35B_A3B: &str = r#"{"architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe", "tie_word_embeddings": false, "text_config": {
        "attention_bias": false, "attention_dropout": 0.0, "attn_output_gate": true,
        "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu",
        "hidden_size": 2048, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "linear_value_head_dim": 128, "max_position_embeddings": 262144,
        "mlp_only_layers": [], "model_type": "qwen3_5_moe_text",
        "moe_intermediate_size": 512, "num_attention_heads": 16, "num_experts": 256,
        "num_experts_per_tok": 8, "num_hidden_layers": 40, "num_key_value_heads": 2,
        "rms_norm_eps": 1e-06, "shared_expert_intermediate_size": 512,
        "vocab_size": 248320, "rope_parameters": {"mrope_interleaved": true,
        "mrope_section": [11, 11, 10], "rope_type": "default", "rope_theta": 10000000,
        "partial_rotary_factor": 0.25}}}"#;

    /// The count is that of the text tensors in the model's files. The
    /// experts of a layer are read from two tensors.
    #[test]
    fn the_35b_a3b_has_experts_with_a_shared_one() {
        let src = hf_program(QWEN3_5_35B_A3B.as_bytes(), &opts()).unwrap();
        let header = src.replace("\n// ", " ");
        assert!(header.contains(
            "a mixture of 256 SwiGLU experts of which each token goes through 8 and a shared \
             expert"
        ));
        assert!(header.contains("34,660,610,688 params"), "{src}");
        assert!(src.contains("const E = 256;  const TOPK = 8;") && src.contains("const SH = 512;"));
        assert!(src.contains("\"model.layers.{}.mlp.experts.gate_up_proj\""));
        assert!(src.contains("return x + experts(m, l, rmsnorm(x, m.mlp_norm[l]));"));
        let m = compile(&src);
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        assert_eq!(n, 34_660_610_688);
        let shape = |name: &str| {
            let p = m.graph.params.iter().find(|p| p.name == name).unwrap();
            p.ty.shape.clone()
        };
        assert_eq!(shape("gate_up_w"), [40, 256, 1024, 2048]);
        assert_eq!(shape("down_w"), [40, 256, 2048, 512]);
        assert_eq!(shape("share_w"), [40, 1, 2048]);
        assert_eq!(hf_longest(QWEN3_5_35B_A3B.as_bytes()), Ok(Some(262_144)));

        // LoRA adapts the attention and the Gated DeltaNets. The experts
        // and the router stay frozen.
        assert_eq!(
            hf_lora_targets(QWEN3_5_35B_A3B.as_bytes()),
            ["q", "k", "v", "o"]
        );
        let with = |targets: &str| NewOptions {
            lora: Some(Lora::new(16, Lora::targets(targets).unwrap())),
            ..opts()
        };
        let src = hf_program(QWEN3_5_35B_A3B.as_bytes(), &with("q,k,v,o")).unwrap();
        assert!(src.contains("freeze    wte, *_norm, *_w, conv, decay_b, decay_log, lm_head;"));
        let e = hf_program(QWEN3_5_35B_A3B.as_bytes(), &with("q,up")).unwrap_err();
        assert!(
            e.starts_with("the model is Qwen3_5MoeForCausalLM: LoRA on `up`"),
            "{e}"
        );

        for (from, to, want) in [
            (
                r#""num_experts_per_tok": 8"#,
                r#""num_experts_per_tok": 257"#,
                "`num_experts_per_tok` 257 is more than `num_experts` 256",
            ),
            (
                r#""num_experts": 256"#,
                r#""num_experts": 0"#,
                "`num_experts`",
            ),
        ] {
            let e = hf_program(QWEN3_5_35B_A3B.replace(from, to).as_bytes(), &opts());
            assert!(e.as_ref().unwrap_err().contains(want), "{to}: {e:?}");
        }
        // frugl reads pictures only with the models without experts.
        let e = hf_image_program(QWEN3_5_35B_A3B.as_bytes(), &opts()).unwrap_err();
        assert!(e.starts_with("frugl reads pictures only"), "{e}");
    }

    /// Qwen4 gates the output of a Gated DeltaNet with a sigmoid where Qwen
    /// 3.5 has SiLU. Nothing else of the program changes.
    #[test]
    fn the_gate_of_a_gated_deltanet_may_be_a_sigmoid() {
        let j = Json::parse(QWEN3_5_35B_A3B.as_bytes()).unwrap();
        let mut c = read(j.get("text_config").unwrap()).unwrap();
        let silu = write(&c, &opts());
        let line = |f: &str| format!("  let y = y * {f}(x @ m.z_w[i].T);\n");
        assert!(silu.contains(&line("silu")));
        c.gate = "sigmoid";
        let sigmoid = write(&c, &opts());
        assert_eq!(sigmoid, silu.replace(&line("silu"), &line("sigmoid")));
        compile(&sigmoid);
    }

    /// The fields of Qwen4-35B-A3B's config.json that the program reads.
    const QWEN4_35B_A3B: &str = r#"{"architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe", "tie_word_embeddings": false, "text_config": {
        "attention_bias": false, "attention_dropout": 0.0, "eos_token_id": 248044,
        "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256,
        "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2048,
        "indexer_budget": 2048, "indexer_compress_ratio": 4, "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128, "linear_num_key_heads": 16,
        "linear_num_value_heads": 32, "linear_value_head_dim": 128,
        "max_position_embeddings": 1048576, "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512, "ngram_size": 3, "num_attention_heads": 16,
        "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40,
        "num_key_value_heads": 2, "output_gate_type": "sigmoid", "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
        "shared_expert_intermediate_size": 512, "vocab_size": 248320,
        "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
        "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25}}}"#;

    /// The count is that of the tensors in the model's files that a program
    /// of its text reads as params.
    #[test]
    fn qwen4_has_streams_and_n_grams() {
        let o = NewOptions {
            lora: Some(Lora::new(16, Lora::targets("q,k,v,o").unwrap())),
            ..opts()
        };
        let src = hf_program(QWEN4_35B_A3B.as_bytes(), &o).unwrap();
        let header = src.replace("\n// ", " ");
        assert!(header.contains("35,024,497,280 params"), "{src}");
        assert!(!src.contains("--merge-lora"));
        assert!(header.contains("chat_template.jinja from the folder tokenizer-compat"));
        assert!(src.contains("  let y = y * sigmoid(x @ m.z_w[i].T);\n"));
        assert!(src.contains(
            "  for l in 0..1 { x = linear_layer(m, x, l, l); }\n  \
             x = add_grams(m, x, grams);\n  \
             for l in 1..3 { x = linear_layer(m, x, l, l); }\n"
        ));
        let m = compile(&src);
        let params = m.graph.params.iter().filter(|p| !p.name.contains("_lora_"));
        assert_eq!(params.map(|p| p.ty.elems()).sum::<usize>(), 35_024_497_280);
        assert_eq!(m.train.unwrap().eos, Some(248_044));
        assert_eq!(hf_longest(QWEN4_35B_A3B.as_bytes()), Ok(Some(1_048_576)));
        assert_eq!(
            hf_lora_targets(QWEN4_35B_A3B.as_bytes()),
            ["q", "k", "v", "o"]
        );
        // transformers saves the layers with sparse attention by that name.
        let named = |full: &str| {
            let kinds: Vec<_> = (1..=40)
                .map(|l| {
                    if l % 4 == 0 {
                        full
                    } else {
                        "\"linear_attention\""
                    }
                })
                .collect();
            let types = format!("\"layer_types\": [{}], \"hc_count\"", kinds.join(", "));
            QWEN4_35B_A3B.replace("\"hc_count\"", &types)
        };
        for full in ["\"full_attention\"", "\"indexed_attention\""] {
            assert_eq!(hf_program(named(full).as_bytes(), &o).unwrap(), src);
        }
        // Agnes 3.1 has the same model under names of its own.
        let agnes = named("\"agnes_global_attention\"")
            .replace("linear_attention", "agnes_delta_attention")
            .replace("Qwen4Moe", "AgnesMoe")
            .replace("qwen4_moe", "agnes_moe");
        let class = src.replace("Qwen4MoeForCond", "AgnesMoeForCond");
        let agnes = hf_program(agnes.as_bytes(), &o).unwrap();
        // The note above says that no test ran the class itself.
        let program = |s: &str| s.split_once("\n//\n").unwrap().1.to_string();
        assert_eq!(program(&agnes), program(&class));
        assert!(agnes.replace("\n// ", " ").contains("never ran AgnesMoe"));

        let from_text = |from: &str, to: &str| {
            assert!(QWEN4_35B_A3B.contains(from), "{from}");
            hf_program(QWEN4_35B_A3B.replace(from, to).as_bytes(), &o).unwrap_err()
        };
        for (from, to, want) in [
            ("[2]", "[2, 6]", "`ple_layer_ids`"),
            ("[2]", "[]", "`ple_layer_ids`"),
            ("[2]", "[4]", "`ple_layer_ids`"),
            ("[2]", "[0]", "`ple_layer_ids`"),
            (r#""ngram_size": 3"#, r#""ngram_size": 4"#, "`ngram_size`"),
            (r#""eos_token_id": 248044,"#, "", "`eos_token_id`"),
            (r#""sigmoid""#, r#""tanh""#, "`output_gate_type`"),
            (
                r#""indexer_compress_ratio": 4"#,
                r#""indexer_compress_ratio": 5"#,
                "`indexer_budget` 2048 is not a multiple",
            ),
            (r#""silu""#, r#""gelu""#, "`hidden_act`"),
            (
                r#""indexer_budget": 2048"#,
                r#""indexer_budget": 18446744073709551615"#,
                "`indexer_budget`",
            ),
        ] {
            let e = from_text(from, to);
            assert!(e.contains(want), "{to}: {e}");
        }
        // One key head of 128 channels is less than its RoPE turns with 256.
        let long = NewOptions {
            context: 2052,
            ..opts()
        };
        let whole = QWEN4_35B_A3B.replace("0.25", "0.5");
        assert!(hf_program(whole.as_bytes(), &o).is_ok());
        let e = hf_program(whole.as_bytes(), &long).unwrap_err();
        assert!(e.contains("`indexer_head_dim`"), "{e}");
        let e = hf_image_program(QWEN4_35B_A3B.as_bytes(), &opts()).unwrap_err();
        assert!(e.starts_with("frugl reads pictures only"), "{e}");
    }

    /// From 2052 tokens on, the first that the budget of 2048 and a block that
    /// is not full do not hold, the program has the params that pick tokens: 5
    /// heads of 128 channels and 2 norms in each of the 10 layers with sparse
    /// attention.
    #[test]
    fn qwen4_reads_a_long_context_sparsely() {
        let program = |context| {
            let o = NewOptions { context, ..opts() };
            hf_program(QWEN4_35B_A3B.as_bytes(), &o).unwrap()
        };
        assert!(!program(2051).contains("indexer"));
        let src = program(2052);
        let header = src.replace("\n// ", " ");
        assert!(
            header.contains("reads the 512 blocks of 4 tokens"),
            "{header}"
        );
        assert!(header.contains("35,037,607,040 params"), "{header}");
        let n: usize = (compile(&src).graph.params.iter())
            .map(|p| p.ty.elems())
            .sum();
        assert_eq!(n, 35_024_497_280 + 10 * (5 * 128 * 2048 + 2 * 128));
    }

    /// With pictures the model has the same params and two more inputs.
    #[test]
    fn the_program_that_reads_pictures_compiles() {
        let text = config(QWEN3_5_0_8B);
        let src = hf_image_program(text.as_bytes(), &opts()).unwrap();
        assert!(src.contains("const IMAGE = 248056;"));
        let with = compile(&src).graph;
        let without = compile(&hf_program(text.as_bytes(), &opts()).unwrap()).graph;
        assert_eq!(with.params, without.params);
        let inputs: Vec<_> = (with.inputs.iter())
            .map(|i| (i.name.as_str(), &i.ty.shape[..]))
            .collect();
        let want: [(&str, &[usize]); 4] = [
            ("idx", &[1, 128]),
            ("tgt", &[1, 128]),
            ("image", &[1, 128, 1024]),
            ("at", &[1, 128, 3]),
        ];
        assert_eq!(inputs, want);
        let tuned = NewOptions {
            lora: Some(Lora::new(16, Lora::targets("all").unwrap())),
            ..opts()
        };
        let src = hf_image_program(text.as_bytes(), &tuned).unwrap();
        assert!(src.contains("AdamW(lr = 2e-4);"), "{src}");
        for (from, to, want) in [
            (
                "[11, 11, 10]",
                "[16, 8, 8]",
                "`rope_parameters.mrope_section`",
            ),
            (
                "[11, 11, 10]",
                "[11, 11]",
                "`rope_parameters.mrope_section`",
            ),
            ("ForConditionalGeneration", "ForCausalLM", "reads pictures"),
        ] {
            let e = hf_image_program(text.replace(from, to).as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(want), "{to}: {e}");
        }
    }

    #[test]
    fn refusals_name_the_field() {
        for (edit, want) in [
            (r#""hidden_act": "gelu""#, "`hidden_act`"),
            (r#""attention_bias": true"#, "`attention_bias`"),
            (r#""attention_dropout": 0.1"#, "`attention_dropout`"),
            (r#""attn_output_gate": false"#, "`attn_output_gate`"),
            (r#""output_gate_type": "tanh""#, "`output_gate_type`"),
            (r#""mlp_only_layers": [1]"#, "`mlp_only_layers`"),
            (r#""linear_num_key_heads": 5"#, "`linear_num_value_heads`"),
            (r#""num_key_value_heads": 3"#, "`num_attention_heads`"),
            (r#""layer_types": ["full_attention"]"#, "`layer_types`"),
            (r#""num_hidden_layers": 3"#, "`layer_types`"),
            (
                r#""rope_parameters": {"rope_type": "yarn"}"#,
                "`rope_parameters.rope_type`",
            ),
            (
                r#""partial_rotary_factor": 0.001"#,
                "`partial_rotary_factor`",
            ),
        ] {
            let text = format!(r#"{{"architectures": ["Qwen3_5ForCausalLM"], {edit}}}"#);
            let e = hf_program(text.as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(want), "{edit}: {e}");
        }
    }

    /// LoRA on every linear layer adds an update to each that
    /// `frugl export --merge-lora` finds and freezes every param of the
    /// program without LoRA.
    #[test]
    fn lora_adapts_the_linear_layers() {
        let base = compile(&hf_program(config(QWEN3_5_0_8B).as_bytes(), &opts()).unwrap());
        let count = |m: &frugl_front::Module| -> usize {
            m.graph.params.iter().map(|p| p.ty.elems()).sum()
        };
        // qkv (1024 to 6144) and out (2048 to 1024) in 18 layers, q (1024
        // to 4096), k and v (1024 to 512) and o (2048 to 1024) in 6 and
        // gate, up and down (1024 and 3584) in 24.
        let (delta, full) = (18 * (7168 + 3072), 6 * (5120 + 2 * 1536 + 3072));
        for (targets, sizes, updates) in [
            ("all", delta + full + 24 * 3 * 4608, 18 * 2 + 6 * 4 + 24 * 3),
            ("q,v", 18 * 7168 + 6 * (5120 + 1536), 18 + 6 * 2),
            // z (1024 to 2048) in the 18.
            ("q,k,v,o,z", delta + full + 18 * 3072, 18 * 3 + 6 * 4),
        ] {
            let lora = Some(Lora::new(8, Lora::targets(targets).unwrap()));
            let o = NewOptions { lora, ..opts() };
            let src = hf_program(config(QWEN3_5_0_8B).as_bytes(), &o).unwrap();
            let m = compile(&src);
            assert_eq!(count(&m), count(&base) + 8 * sizes);
            // The header wraps between words.
            let header = src.replace("\n//", "");
            assert!(header.contains(&format!("adds {} params", grouped(8 * sizes as u64))));
            let names: Vec<&str> = base.graph.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(m.train.as_ref().unwrap().frozen, names);
            assert_eq!(crate::lora::updates(&m.graph).unwrap().len(), updates);
        }
    }
}
