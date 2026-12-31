//! The program of the text model of Mistral 5 Nano, whose files have Mistral's own
//! names and a `params.json` in place of a `config.json`.
//!
//! `hybrid_layer_pattern` has a letter for each block. A gated delta product (`M`) or
//! attention without positions (`*`) starts a layer and an MLP (`-`) or a mixture of
//! experts (`E`) may follow it. A gated delta product writes several keys and values
//! into its state at each token, which the program runs as a Gated DeltaNet over so many
//! steps for each token, with no decay on the steps after the first.
//!
//! A layer keeps several residual streams. Each part of it reads their sum with a gate
//! for each stream and writes to all of them. The experts read what the streams held
//! before the mixer and the one that every token goes through reads them after it.
//!
//! The attention picks the `topk` tokens that a token reads. Up to so many tokens it
//! reads them all, so the program computes plain attention and takes no longer context.
//! The encoder for pictures and the block that guesses tokens ahead stay out.
//!
//! LoRA adapts q, k, v and o of the attention and of the gated delta products.

use super::gemma3::{count, only, positive, zero};
use super::usage;
use super::{Adapted, LORA_FN, Lora, NewOptions, WeightFiles, adapted_block, adapted_linear};
use super::{EXPERT, comment, grouped, list, lora_consts, on_layers, refused, table, train_block};
use crate::Weights;
use crate::json::Json;

/// The `max_position_embeddings` of a config that has none.
pub(super) const POSITIONS: u64 = 1 << 20;

/// Whether `config` is a `params.json` of such a model.
pub(crate) fn is_mistral5(config: &Json) -> bool {
    ["hybrid_layer_pattern", "gdp", "moe"]
        .iter()
        .all(|f| config.get(f).is_some())
}

/// Whether the tensor `name` of Mistral's file is in a part that the program leaves out:
/// what reads pictures, the block that guesses ahead, what picks tokens of a long text and
/// the scales that round the other weights to 8 bits. The program has those in bf16.
pub(super) fn left_out(name: &str) -> bool {
    ["vision_", "patch_merger.", "pre_mm_projector_norm.", "mtp_"]
        .iter()
        .any(|p| name.starts_with(p))
        || name.contains(".attention.indexer.")
        || name.ends_with(".qscale_weight")
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Ffn {
    None,
    Mlp,
    Experts,
}

/// A layer: the block of its mixer, whether that is attention, what follows it and the
/// block of that.
#[derive(Clone, Copy, Debug)]
struct Layer {
    block: usize,
    attends: bool,
    ffn: Ffn,
    ffn_block: usize,
}

/// What the program needs from a config.
#[derive(Debug)]
struct Config {
    vocab: u64,
    hidden: u64,
    heads: u64,
    head: u64,
    mlp: u64,
    layers: Vec<Layer>,
    eps: f64,
    cap: f64,
    streams: u64,
    forget: f64,
    /// The heads of a gated delta product, the channels of their keys and values, the
    /// keys and values of a token and the tokens that its convolution reads.
    delta: [u64; 5],
    experts: u64,
    top: u64,
    expert: u64,
    latent: u64,
    scale: f64,
    /// Whether the experts are released in MXFP4.
    packed: bool,
}

/// The tokens that a token reads at most.
pub(super) fn longest(j: &Json) -> Option<u64> {
    j.get("dsa")?.get("topk")?.as_u64()
}

/// The object `name` of `j`.
fn part<'a>(j: &'a Json, name: &str) -> Result<&'a Json, String> {
    (j.get(name).filter(|p| matches!(p, Json::Obj(_)))).ok_or_else(|| refused(name, "is missing"))
}

fn read(j: &Json) -> Result<Config, String> {
    let (gdp, moe) = (part(j, "gdp")?, part(j, "moe")?);
    let wide = part(part(j, "residual")?, "wide_residual")?;
    for (obj, name) in [
        (j, "tied_embeddings"),
        (j, "ragged_attention"),
        (j, "softmax_tanh_gating"),
        (j, "llama_4_scaling"),
        (j, "q_lora_rank"),
        (j, "kv_lora_rank"),
        (j, "v_head_dim"),
        (j, "ssmax_scaling"),
        (j, "lerope"),
        (j, "yarn"),
        (j, "kv_sharing"),
        (j, "sliding_window"),
        (j, "use_biases"),
        (j, "qk_norm"),
        (j, "qk_rope_head_dim"),
        (part(j, "residual")?, "residual_discount"),
        (wide, "wide_embedding"),
    ] {
        let off = |v: &Json| matches!(v, Json::Null | Json::Bool(false));
        if obj.get(name).is_some_and(|v| !off(v)) {
            return Err(refused(name, "is set"));
        }
    }
    let dsa = part(j, "dsa")?;
    size(dsa, "topk")?;
    zero(dsa, "rope_head_dim")?;
    zero(moe, "first_k_dense_replace")?;
    // Without it the attention has positions.
    if j.get("nope").is_none() {
        return Err(refused("nope", "is missing"));
    }
    for (obj, name, want) in [
        (j, "nope", "nope"),
        (j, "layer_naming_convention", "megatron"),
        (j, "ffn_type", "squared_relu"),
        (gdp, "output_gate", "mamba2"),
        (moe, "renorm_strategy", "NORMALIZED_SIGMOID"),
        (moe, "router_bias_space", "score"),
    ] {
        only(obj, name, want)?;
    }
    if let Some(decay) = gdp.get("decay") {
        only(decay, "activation", "softplus")?;
        if (decay.get("lower_bound")).is_some_and(|v| *v != Json::Null) {
            return Err(refused("lower_bound", "is set"));
        }
    }
    for (obj, name) in [
        (j, "n_kv_heads"),
        (moe, "num_shared_experts"),
        (moe, "num_expert_groups"),
        (moe, "num_expert_groups_per_tok"),
        (moe, "route_every_n"),
    ] {
        if count(obj, name, 1)? != 1 {
            return Err(refused(name, "is not 1"));
        }
    }
    for (obj, name) in [
        (moe, "expert_latent_rms_norm"),
        (moe, "shortcut_moe_pos1"),
        (moe, "use_load_balancing_bias"),
        (dsa, "match_nope"),
        (j, "unemb_logits_in_fp32"),
    ] {
        if obj.get(name).is_some_and(|v| *v != Json::Bool(true)) {
            return Err(refused(name, "is not true"));
        }
    }
    let heads = count(gdp, "n_qk_heads", 24)?;
    if count(gdp, "n_v_heads", 24)? != heads {
        return Err(refused("n_v_heads", "is not `n_qk_heads`"));
    }
    let (experts, top) = (
        count(moe, "num_experts", 512)?,
        count(moe, "num_experts_per_tok", 10)?,
    );
    if top > experts {
        return Err(refused("num_experts_per_tok", "is above `num_experts`"));
    }
    let steps = count(gdp, "num_householder", 3)?;
    if steps < 2 {
        return Err(refused("num_householder", "is below 2"));
    }
    let forget = positive(part(wide, "retention")?, "", "max_forget", 0.1)?;
    if forget > 1.0 {
        return Err(refused("max_forget", "is above 1"));
    }
    let packed = j
        .get("converted")
        .and_then(|c| c.get("PackMxfp4RoutedExperts"));
    Ok(Config {
        vocab: count(j, "vocab_size", 262_144)?,
        hidden: size(j, "dim")?,
        heads: count(j, "n_heads", 16)?,
        head: size(j, "head_dim")?,
        mlp: size(j, "hidden_dim")?,
        layers: layers(j)?,
        eps: positive(j, "", "norm_eps", 1e-5)?,
        cap: positive(j, "", "squared_relu_tanh_clamp_scale", 16.0)?,
        streams: count(wide, "num_residuals", 3)?,
        forget,
        delta: [
            heads,
            count(gdp, "qk_head_dim", 128)?,
            count(gdp, "v_head_dim", 64)?,
            steps,
            count(gdp, "conv_kernel_size", 4)?,
        ],
        experts,
        top,
        expert: size(moe, "expert_hidden_dim")?,
        latent: size(moe, "expert_latent_dim")?,
        scale: positive(moe, "", "routed_scale", 3.16)?,
        packed: packed == Some(&Json::Bool(true)),
    })
}

/// The number of channels `name` of `j`, which these files always give.
fn size(j: &Json, name: &str) -> Result<u64, String> {
    let n = j.get(name).and_then(Json::as_u64);
    n.filter(|n| (1..=1 << 22).contains(n))
        .ok_or_else(|| refused(name, "is not a positive whole number"))
}

/// The layers of `hybrid_layer_pattern`. The tensors of a mixture of experts have the
/// number of the block before it and those of an MLP have its own.
fn layers(j: &Json) -> Result<Vec<Layer>, String> {
    let name = "hybrid_layer_pattern";
    let pattern = j.get(name).and_then(Json::as_str).unwrap_or("");
    let mut all: Vec<Layer> = Vec::new();
    for (block, kind) in pattern.chars().enumerate() {
        match (kind, all.last_mut()) {
            ('M' | '*', _) => all.push(Layer {
                block,
                attends: kind == '*',
                ffn: Ffn::None,
                ffn_block: 0,
            }),
            ('-', Some(l)) if l.ffn == Ffn::None => (l.ffn, l.ffn_block) = (Ffn::Mlp, block),
            ('E', Some(l)) if l.ffn == Ffn::None => {
                (l.ffn, l.ffn_block) = (Ffn::Experts, l.block);
            }
            _ => {
                let why =
                    format!("has `{kind}` at block {block}, which starts no layer and ends none");
                return Err(refused(name, &why));
            }
        }
    }
    let has = |f: fn(&Layer) -> bool| all.iter().any(f);
    if !has(|l| l.attends)
        || !has(|l| !l.attends)
        || !has(|l| l.ffn == Ffn::Mlp)
        || !has(|l| l.ffn == Ffn::Experts)
    {
        return Err(refused(name, "does not have each of M, *, - and E"));
    }
    if j.get("n_layers").and_then(Json::as_u64) != Some(pattern.len() as u64) {
        return Err(refused(
            "n_layers",
            &format!("is not the length of `{name}`"),
        ));
    }
    Ok(all)
}

impl Config {
    fn count(&self, f: impl Fn(&Layer) -> bool) -> u64 {
        self.layers.iter().filter(|l| f(l)).count() as u64
    }

    fn params(&self) -> u64 {
        let (v, c, s) = (self.vocab, self.hidden, self.streams);
        let [nk, hk, hv, m, w] = self.delta;
        let (kd, vd) = (nk * hk, nk * hv);
        let steps = kd + m * (kd + vd);
        let delta = (steps + vd + m * nk + nk) * c + c * vd + steps * w + 2 * nk + vd;
        let attention = 2 * (self.heads + 1) * self.head * c;
        let expert = 2 * self.expert * self.latent;
        let moe = s
            + c
            + self.experts * (c + 1 + expert)
            + 2 * self.latent * c
            + self.latent
            + 2 * self.expert * c;
        let layers = self.layers.len() as u64;
        let ffns = self.count(|l| l.ffn != Ffn::None);
        2 * v * c
            + s
            + c
            + (layers + ffns) * (3 * s + c)
            + self.count(|l| !l.attends) * delta
            + self.count(|l| l.attends) * attention
            + self.count(|l| l.ffn == Ffn::Mlp) * 2 * self.mlp * c
            + self.count(|l| l.ffn == Ffn::Experts) * moe
    }

    fn adapted(&self, lora: &Lora) -> (Vec<Adapted>, u64) {
        let (c, qc, hs) = (self.hidden, self.heads * self.head, self.head);
        let [nk, hk, hv, m, _] = self.delta;
        let (kd, vd) = (nk * hk, nk * hv);
        let (ld, la) = (self.count(|l| !l.attends), self.count(|l| l.attends));
        let all = [
            ("q", ("dq", "LD", "C", "KD"), ld * (c + kd)),
            ("k", ("dk", "LD", "C", "M * KD"), ld * (c + m * kd)),
            ("v", ("dv", "LD", "C", "M * VD"), ld * (c + m * vd)),
            ("o", ("dout", "LD", "VD", "C"), ld * (vd + c)),
            ("q", ("q", "LA", "C", "QC"), la * (c + qc)),
            ("k", ("k", "LA", "C", "HS"), la * (c + hs)),
            ("v", ("v", "LA", "C", "HS"), la * (c + hs)),
            ("o", ("o", "LA", "QC", "C"), la * (qc + c)),
        ];
        let mine = all.into_iter().filter(|a| lora.adapts(a.0));
        (mine.clone().map(|a| a.1).collect(), mine.map(|a| a.2).sum())
    }
}

pub(super) fn program(j: &Json, o: &NewOptions) -> Result<String, String> {
    let c = read(j)?;
    let lora = o.lora.as_ref();
    if let Some(t) = EXPERT.iter().find(|t| lora.is_some_and(|l| l.adapts(t))) {
        return Err(format!(
            "frugl has no LoRA on `{t}` in a Mistral 5. Write --lora-targets q,k,v,o"
        ));
    }
    if let Some(n) = longest(j).filter(|&n| n < o.context as u64) {
        return Err(format!(
            "with more than {n} tokens this model picks which of them it reads and frugl reads \
             them all. Write --context {n} or less"
        ));
    }
    if c.packed && lora.and_then(|l| l.weights) == Some(Weights::Q4) {
        return Err(
            "the experts of this model have 4 bits already and q4 would round them again. Leave \
             out --weights q4, then the program has them as they are"
                .into(),
        );
    }
    Ok(write(&c, o))
}

fn write(c: &Config, o: &NewOptions) -> String {
    let [nk, hk, hv, steps, conv] = c.delta;
    let lora = o.lora.as_ref();
    let (adapters, sizes) = lora.map_or_else(Default::default, |l| c.adapted(l));
    let w = WeightFiles::mistral(o.sharded);
    let (ld, la) = (c.count(|l| !l.attends), c.count(|l| l.attends));
    let (lm, le) = (
        c.count(|l| l.ffn == Ffn::Mlp),
        c.count(|l| l.ffn == Ffn::Experts),
    );
    let mut s = comment(&format!(
        "The text model of a Mistral 5, written by `frugl new` from the model's params.json: {} \
         layers and {} channels in {} residual streams. {ld} layers have a gated delta product \
         with {steps} steps for each token and {la} have attention without positions with {} query \
         heads over one key/value head. {le} have {} experts of which each token goes through {} \
         and one that every token goes through and {lm} have an MLP. {} params.{} The model's \
         encoder for pictures and its block that guesses tokens ahead are not part of the program.",
        c.layers.len(),
        c.hidden,
        c.streams,
        c.heads,
        c.experts,
        c.top,
        grouped(c.params()),
        lora.map_or(String::new(), |l| l.trains(sizes)),
    ));
    s += &usage(&o.file, &w, lora.is_some(), o.tune, "");
    s += &format!(
        "const V = {};  const C = {};  const S = {};  const FORGET = {:?};   // S residual streams\n\
         // Layers, those with a gated delta product, attention, experts and an MLP, and the last two.\n\
         const L = {};  const LD = {ld};  const LA = {la};  const LE = {le};  const LM = {lm};  const LF = LE + LM;\n\
         const NH = {};  const HS = {};  const QC = NH * HS;   // attention\n\
         // Gated delta product: heads, the channels of a key and a value, steps, tokens of the convolution.\n\
         const NK = {nk};  const HK = {hk};  const HV = {hv};  const M = {steps};  const W = {conv};  const KD = NK * HK;  const VD = NK * HV;\n\
         const HD = {};  const CAP = {:?};   // the MLP's channels and the most that a ReLU gives before its square\n\
         const E = {};  const TOPK = {};  const H = {};  const LT = {};  const SCALE = {:?};   // experts\n\
         const B = {};  const T = {};\n",
        c.vocab,
        c.hidden,
        c.streams,
        c.forget,
        c.layers.len(),
        c.heads,
        c.head,
        c.mlp,
        c.cap,
        c.experts,
        c.top,
        c.expert,
        c.latent,
        c.scale,
        o.batch,
        o.context,
    );
    s += &lora_consts(lora);
    let of = |f: &dyn Fn(&&Layer) -> bool| list(c.layers.iter().filter(f).map(|l| l.block));
    let ffn = |f: &dyn Fn(&&Layer) -> bool| list(c.layers.iter().filter(f).map(|l| l.ffn_block));
    let params = on_layers(
        table(
            "
wte           | f32[V, C]          | std   | tok_embeddings.weight
mix_read      | f32[L, S]          | zeros | layers.{mix}.attention_connection.reader.read_logit
mix_write     | f32[L, S]          | zeros | layers.{mix}.attention_connection.writer.write_logit
mix_keep      | f32[L, S]          | zeros | layers.{mix}.attention_connection.writer.discount.retention_logit
mix_norm      | f32[L, C]          | ones  | layers.{mix}.attention_norm.weight
ffn_read      | f32[LF, S]         | zeros | layers.{ffn}.ffn_connection.reader.read_logit
ffn_write     | f32[LF, S]         | zeros | layers.{ffn}.ffn_connection.writer.write_logit
ffn_keep      | f32[LF, S]         | zeros | layers.{ffn}.ffn_connection.writer.discount.retention_logit
ffn_norm      | f32[LF, C]         | ones  | layers.{ffn}.ffn_norm.weight
dq_w          | f32[LD, KD, C]     | std   | layers.{delta}.attention.wq.weight
dk_w          | f32[LD, M * KD, C] | std   | layers.{delta}.attention.wk.weight
dv_w          | f32[LD, M * VD, C] | std   | layers.{delta}.attention.wv.weight
z_w           | f32[LD, VD, C]     | std   | layers.{delta}.attention.wo_gate.weight
beta_w        | f32[LD, M * NK, C] | std   | layers.{delta}.attention.w_beta.weight
decay_w       | f32[LD, NK, C]     | std   | layers.{delta}.attention.w_decay.weight
dout_w        | f32[LD, C, VD]     | std   | layers.{delta}.attention.wo.weight
q_conv        | f32[LD, KD, W]     | std   | layers.{delta}.attention.q_conv1d.weight
k_conv        | f32[LD, M * KD, W] | std   | layers.{delta}.attention.k_conv1d.weight
v_conv        | f32[LD, M * VD, W] | std   | layers.{delta}.attention.v_conv1d.weight
decay_bias    | f32[LD, NK]        | ones  | layers.{delta}.attention.decay.dt_bias
decay_log     | f32[LD, NK]        | zeros | layers.{delta}.attention.decay.A_log
delta_norm    | f32[LD, VD]        | ones  | layers.{delta}.attention.o_norm.weight
q_w           | f32[LA, QC, C]     | std   | layers.{full}.attention.wq.weight
k_w           | f32[LA, HS, C]     | std   | layers.{full}.attention.wk.weight
v_w           | f32[LA, HS, C]     | std   | layers.{full}.attention.wv.weight
o_w           | f32[LA, C, QC]     | std   | layers.{full}.attention.wo.weight
mlp_up_w      | f32[LM, HD, C]     | std   | layers.{mlp}.ffn.ffn.w1.weight
mlp_down_w    | f32[LM, C, HD]     | std   | layers.{mlp}.ffn.ffn.w2.weight
moe_read      | f32[LE, S]         | zeros | layers.{moe}.shortcut_moe_reader.read_logit
moe_norm      | f32[LE, C]         | ones  | layers.{moe}.shortcut_moe_pre_norm.weight
router_w      | f32[LE, E, C]      | std   | layers.{moe}.gate.weight
router_bias   | f32[LE, E]         | zeros | layers.{moe}.router_biases
latent_down_w | f32[LE, LT, C]     | std   | layers.{moe}.routed_expert_down_proj.weight
latent_up_w   | f32[LE, C, LT]     | std   | layers.{moe}.routed_expert_up_proj.weight
latent_norm   | f32[LE, LT]        | ones  | layers.{moe}.routed_expert_norm.weight
up_w          | f32[LE, E, H, LT]  | std   | layers.{moe}.experts.{}.w1.weight
down_w        | f32[LE, E, LT, H]  | std   | layers.{moe}.experts.{}.w2.weight
shared_up_w   | f32[LE, H, C]      | std   | layers.{moe}.shared_experts.w1.weight
shared_down_w | f32[LE, C, H]      | std   | layers.{moe}.shared_experts.w2.weight
last_read     | f32[S]             | zeros | wide_residual_readout.read_logit
norm_w        | f32[C]             | ones  | norm.weight
lm_head       | f32[V, C]          | std   | output.weight
",
        ),
        &[
            ("mix", &of(&|_| true)),
            ("delta", &of(&|l| !l.attends)),
            ("full", &of(&|l| l.attends)),
            ("ffn", &ffn(&|l| l.ffn != Ffn::None)),
            ("mlp", &ffn(&|l| l.ffn == Ffn::Mlp)),
            ("moe", &ffn(&|l| l.ffn == Ffn::Experts)),
        ],
    );
    s += &adapted_block("Mistral5", &params, &adapters);
    if lora.is_some() {
        s += LORA_FN;
    }
    // Linear layer `t`, number `i`, on `x`.
    let linear = |t: &str, x: &str| adapted_linear(&adapters, t, x, "i");
    let shifts: String = (1..conv)
        .map(|by| format!("\n            + shift(x, {by}, axis = 1) * w[:, W - 1 - {by}]"))
        .collect();
    let zeros = |x: &str| format!("{x} * 0.0, ").repeat(steps as usize - 1);
    s += &format!(
        r#"
fn unit[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e});
}}

fn l2norm[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(sum(x * x, -1, keep) + 1e-6);
}}

// exp of numbers up to 0 alone, so small scores keep their digits.
fn sigmoid[..S](x: f32[..S]) -> f32[..S] {{
  return exp(min(x, 0.0)) / (1.0 + exp(-abs(x)));
}}

fn silu[..S](x: f32[..S]) -> f32[..S] {{
  return x * sigmoid(x);
}}

fn softplus[..S](x: f32[..S]) -> f32[..S] {{
  return 0.5 * (x + abs(x)) + log(1.0 + exp(-abs(x)));
}}

// ReLU squared of x, which is first held below CAP.
fn relu2[..S](x: f32[..S]) -> f32[..S] {{
  let y = max(tanh(x / CAP) * CAP, 0.0);
  return y * y;
}}

// What a part of a layer reads: the sum of the streams, each times a gate.
fn read[N](x: f32[N, T, S, C], w: f32[S], norm: f32[C]) -> f32[N, T, C] {{
  return unit(sum(x * sigmoid(w).reshape(S, 1), 2)) * norm;
}}

// Each stream forgets a little and takes y times a gate.
fn write(x: f32[B, T, S, C], y: f32[B, T, C], w: f32[S], keeps: f32[S]) -> f32[B, T, S, C] {{
  return x * (1.0 - FORGET * sigmoid(-keeps)).reshape(S, 1) + y.reshape(B, T, 1, C) * (2.0 * sigmoid(w)).reshape(S, 1);
}}

// A causal convolution over time, for each channel alone.
fn conv[D](x: f32[B, T, D], w: f32[D, W]) -> f32[B, T, D] {{
  return silu(x * w[:, W - 1]{shifts});
}}

// Gated delta product. Each head keeps an HK x HV matrix. At each token it decays by
// exp(g), then takes M keys and values one after another and the query reads it after the
// last. The M steps of the tokens are one time axis of T * M steps, of which only the
// first of each token decays.
fn delta(m: Mistral5, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let q = l2norm(conv({dq}, m.q_conv[i]).reshape(B, T, 1, NK, HK)) * (1.0 / sqrt(HK));
  let k = l2norm(conv({dk}, m.k_conv[i]).reshape(B, T, NK, M, HK)).permute(0, 2, 1, 3, 4).reshape(B, NK, T * M, HK);
  let v = conv({dv}, m.v_conv[i]).reshape(B, T, NK, M, HV).permute(0, 2, 1, 3, 4).reshape(B, NK, T * M, HV);
  let q = concat({q0}q, axis = 2).permute(0, 3, 1, 2, 4).reshape(B, NK, T * M, HK);
  let beta = sigmoid(x @ m.beta_w[i].T).reshape(B, T, NK, M).permute(0, 2, 1, 3).reshape(B, NK, T * M, 1);
  let g = -exp(m.decay_log[i]) * softplus(x @ m.decay_w[i].T + m.decay_bias[i]);
  let g = g.reshape(B, T, NK, 1).permute(0, 2, 1, 3);
  let g = concat(g{g0}, axis = 3).reshape(B, NK, T * M);
  let w = k * beta;
  let y = decay_mul(q, w, decay_solve(k, w, v, g), g).reshape(B, NK, T, M, HV)[:, :, :, M - 1].permute(0, 2, 1, 3);
  let y = unit(y * silu(x @ m.z_w[i].T).reshape(B, T, NK, HV)).reshape(B, T, VD) * m.delta_norm[i];
  return {dout};
}}

// Attention without positions. All NH query heads read one key/value head.
fn attention(m: Mistral5, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let q = ({q}).reshape(B, T, NH, HS).permute(0, 2, 1, 3);
  let k = ({k}).reshape(B, 1, T, HS);
  let v = ({v}).reshape(B, 1, T, HS);
  let p = softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1);
  let y = (p @ v).permute(0, 2, 1, 3).reshape(B, T, QC);
  return {o_};
}}

// The experts read what the streams held before the mixer, h, on LT channels. The one
// that every token goes through reads the streams after it, x.
fn experts(m: Mistral5, h: f32[B, T, C], x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let s = sigmoid(h @ m.router_w[i].T);
  let idx = topk(s + m.router_bias[i], TOPK).indices;   // the bias picks and does not weigh
  let w = sum(where(idx.reshape(B, T, TOPK, 1) == arange(E) as i32, s.reshape(B, T, 1, E), 0.0), -1);
  let w = w / (sum(w, -1, keep) + 1e-20) * SCALE;
  let y = relu2((h @ m.latent_down_w[i].T).reshape(B, T, 1, 1, LT) @ m.up_w[i][idx].T) @ m.down_w[i][idx].T;
  let y = sum(y.reshape(B, T, TOPK, LT) * w.reshape(B, T, TOPK, 1), 2);
  return (unit(y) * m.latent_norm[i]) @ m.latent_up_w[i].T + relu2(x @ m.shared_up_w[i].T) @ m.shared_down_w[i].T;
}}

// Layer l. Its mixer is number i of its kind, a gated delta product (0) or attention (1).
// After it come nothing (0), an MLP (1) or experts (2), number j of their kind and f of both.
fn layer(m: Mistral5, x: f32[B, T, S, C], l: int, mixer: int, i: int, ffn: int, j: int, f: int) -> f32[B, T, S, C] {{
  let h = read(x, m.mix_read[l], m.mix_norm[l]);
  var y = h;
  if mixer == 0 {{ y = delta(m, h, i); }} else {{ y = attention(m, h, i); }}
  var z = write(x, y, m.mix_write[l], m.mix_keep[l]);
  if ffn > 0 {{
    let h = read(z, m.ffn_read[f], m.ffn_norm[f]);
    if ffn == 1 {{ y = relu2(h @ m.mlp_up_w[j].T) @ m.mlp_down_w[j].T; }}
    else {{ y = experts(m, read(x, m.moe_read[j], m.moe_norm[j]), h, j); }}
    z = write(z, y, m.ffn_write[f], m.ffn_keep[f]);
  }}
  return z;
}}

// Each stream starts as x.
fn streams[N](x: f32[N, T, C]) -> f32[N, T, S, C] {{
  return x.reshape(N, T, 1, C) * ones(S, 1);
}}

fn forward(m: Mistral5, idx: i32[B, T]) -> f32[B, T, V] {{
  var x = streams(m.wte[idx]);
"#,
        eps = c.eps,
        dq = linear("dq", "x"),
        dk = linear("dk", "x"),
        dv = linear("dv", "x"),
        dout = linear("dout", "y"),
        q = linear("q", "x"),
        k = linear("k", "x"),
        v = linear("v", "x"),
        o_ = linear("o", "y"),
        q0 = zeros("q"),
        g0 = ", g * 0.0".repeat(steps as usize - 1),
    );
    for (n, l) in c.layers.iter().enumerate() {
        let before = |f: &dyn Fn(&Layer) -> bool| c.layers[..n].iter().filter(|l| f(l)).count();
        let i = before(&|x| x.attends == l.attends);
        let (kind, j, f) = match l.ffn {
            Ffn::None => (0, 0, 0),
            ffn => (
                if ffn == Ffn::Mlp { 1 } else { 2 },
                before(&|x| x.ffn == ffn),
                before(&|x| x.ffn != Ffn::None),
            ),
        };
        let mixer = u8::from(l.attends);
        s += &format!("  x = layer(m, x, {n}, {mixer}, {i}, {kind}, {j}, {f});\n");
    }
    s += "  return read(x, m.last_read, m.norm_w) @ m.lm_head.T;\n}\n";
    let own = "wte, *_read, *_write, *_keep, *_norm, *_w, *_conv, *_bias, decay_log, lm_head";
    // The others are in q8 without --weights too.
    let weights = lora.and_then(|l| l.weights);
    let weights = weights.filter(|w| !(c.packed && *w == Weights::Q8));
    let frozen = lora.map(|_| (own.to_string(), weights));
    let block = train_block("Mistral5", w.weights, frozen, o.tune, ["", ""]);
    if lora.is_none() || weights.is_some() {
        return s + &block;
    }
    if !c.packed {
        return s + &block;
    }
    s + &block.replacen(
        "  steps ",
        "  store     q8 for frozen, fp4 for up_w, down_w;   // fp4 has the experts as they are released\n  steps ",
        1,
    )
}

#[cfg(test)]
mod tests {
    use super::super::{Lora, hf_is_mixture, hf_knows, hf_longest, hf_lora_targets, hf_program};
    use super::*;

    /// The `params.json` of Mistral 5 Nano.
    const NANO: &str = include_str!("../../tests/mistral5_nano_params.json");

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

    /// A model of another family with such a tensor gets the error that names it.
    #[test]
    fn only_its_own_parts_are_left_out() {
        for (own, out) in [("tok_embeddings.weight", true), ("wte.weight", false)] {
            let names = [own.to_string()].into();
            let left = crate::hf::left_out("vision_encoder.conv.weight", &names);
            assert_eq!(left, out, "{own}");
        }
    }

    /// The count is that of the text model's tensors in the model's files.
    #[test]
    fn the_nano_compiles_with_its_param_count() {
        let src = hf_program(NANO.as_bytes(), &opts()).unwrap();
        assert!(src.contains("95,176,560,863 params"), "{src}");
        assert!(src.contains("\"layers.{5,12,21,30,39,48,57,64}.attention.wq.weight\""));
        assert!(src.contains("from \"consolidated.safetensors.index.json\""));
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", &src)));
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        assert_eq!(n, 95_176_560_863);
        assert!(hf_knows(NANO.as_bytes()) && hf_is_mixture(NANO.as_bytes()));
        assert_eq!(hf_lora_targets(NANO.as_bytes()), ["q", "k", "v", "o"]);
        assert_eq!(hf_longest(NANO.as_bytes()), Ok(Some(2048)));
    }

    #[test]
    fn refusals_name_the_field() {
        for (from, to, want) in [
            ("\"nope\": \"nope\"", "\"nope\": \"rope\"", "`nope`"),
            ("\"n_kv_heads\": 1", "\"n_kv_heads\": 2", "`n_kv_heads`"),
            ("\"n_v_heads\": 24", "\"n_v_heads\": 12", "`n_v_heads`"),
            ("\"M-M-M*", "\"--M-M*", "`-` at block 0"),
            ("\"n_layers\": 72", "\"n_layers\": 71", "`n_layers`"),
            ("\"yarn\": null", "\"yarn\": {}", "`yarn`"),
            (
                "\"yarn\": null",
                "\"sliding_window\": 4096",
                "`sliding_window`",
            ),
            ("\"nope\": \"nope\"", "\"rope\": \"nope\"", "`nope`"),
            ("\"topk\": 2048", "\"topk\": null", "`topk`"),
            (
                "\"match_nope\": true",
                "\"match_nope\": false",
                "`match_nope`",
            ),
            (
                "\"num_householder\": 3",
                "\"num_householder\": 1",
                "`num_householder`",
            ),
            ("\"max_forget\": 0.1", "\"max_forget\": 2.0", "`max_forget`"),
            ("\"score\"", "\"logit\"", "`router_bias_space`"),
        ] {
            assert!(NANO.contains(from), "{from}");
            let e = hf_program(NANO.replacen(from, to, 1).as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(want), "{to}: {e}");
        }
        let long = NewOptions {
            context: 4096,
            ..opts()
        };
        let e = hf_program(NANO.as_bytes(), &long).unwrap_err();
        assert!(e.contains("Write --context 2048 or less"), "{e}");
        let experts = NewOptions {
            lora: Some(Lora::new(8, Lora::targets("all").unwrap())),
            ..opts()
        };
        let e = hf_program(NANO.as_bytes(), &experts).unwrap_err();
        assert!(e.contains("Write --lora-targets q,k,v,o"), "{e}");
        let lora = |weights| NewOptions {
            lora: Some(Lora {
                weights,
                ..Lora::new(8, Lora::targets("q,k,v,o").unwrap())
            }),
            ..opts()
        };
        let e = hf_program(NANO.as_bytes(), &lora(Some(Weights::Q4))).unwrap_err();
        assert!(e.contains("Leave out --weights q4"), "{e}");
        let other = NANO.replace("\"PackMxfp4RoutedExperts\": true", "\"Other\": true");
        let q8 = Some(Weights::Q8);
        for (config, weights, has) in [(NANO, None, true), (NANO, q8, true), (&other, q8, false)] {
            let src = hf_program(config.as_bytes(), &lora(weights)).unwrap();
            assert_eq!(src.contains("fp4 for up_w, down_w"), has);
        }
    }
}
