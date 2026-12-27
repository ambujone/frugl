//! The program of a ZAYA, `ZayaForCausalLM`, as transformers'
//! `modeling_zaya.py` computes it.
//!
//! Its attention convolves the queries and keys over the last tokens, and
//! half of each value comes from the token before. The router of a layer adds
//! to the one before it and may pick no expert. Each layer scales and shifts
//! what it adds and what it adds to.
//!
//! The draft heads of ZAYA1.5-8B-Diffusion guess a block of tokens at once.
//! Its program reads the text and a mask token for each token in one pass.
//! The masks of a block read the text before the block and each other, and
//! their convolutions go on from the last token before the block, as vLLM
//! runs them. `draft K;` then lets `frugl sample` keep the guesses that the
//! next-token scores agree with.

use super::gemma3::{count, flag, positive};
use super::{LORA_FN, NewOptions, WeightFiles, adapted_block, comment, grouped, linear};
use super::{lora_consts, lora_term, readable_weights, refused, store_except, train_block, usage};
use crate::Tune;
use crate::json::Json;
use crate::quantized::{self, Reads};

/// The `max_position_embeddings` of a config that has none.
pub(super) const POSITIONS: u64 = 131_072;

/// The params that q8 and q4 leave alone: the small router runs for every
/// token and picks the only expert that it takes.
const EXACT: &str = "router_*";

/// The layers of transformers without a sliding window.
const HYBRID: &str = "hybrid";

/// Whether the tensor `name` is in the draft heads of ZAYA1.5.
pub(crate) fn draft_head(name: &str) -> bool {
    ["diffusion_markov_head.", "diffusion_output_layer."]
        .iter()
        .any(|p| name.starts_with(p))
}

/// Whether `config` is the config of a ZAYA.
pub(super) fn is_zaya(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str) == Some("zaya")
}

/// What the program needs from a config.
#[derive(Debug)]
struct Config {
    vocab: u64,
    hidden: u64,
    layers: u64,
    heads: u64,
    kv_heads: u64,
    head: u64,
    experts: u64,
    /// The channels of an expert and those of the router.
    expert: u64,
    router: u64,
    theta: f64,
    /// The pairs of channels of a head that RoPE turns.
    pairs: u64,
    eps: f64,
    /// The draft heads of ZAYA1.5-8B-Diffusion: the tokens of a block that
    /// it guesses at once, the rank of its Markov head and the mask token.
    draft: Option<Draft>,
}

#[derive(Debug)]
struct Draft {
    block: u64,
    rank: u64,
    mask: u64,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    let c = read(config)?;
    let mut targets = o.lora.iter().flat_map(|l| &l.targets);
    if let Some(t) = targets.find(|t| super::EXPERT.contains(t)) {
        return Err(format!(
            "frugl has no LoRA on `{t}` of a ZAYA. Write --lora-targets q,k,v,o"
        ));
    }
    if let Some(d) = &c.draft {
        if o.tune == Tune::Grpo {
            return Err("ZAYA1.5-8B-Diffusion trains on text or chats. Leave out --grpo".into());
        }
        let context = o.context as u64;
        if !context.is_multiple_of(d.block) || context < 2 * d.block {
            return Err(format!(
                "the model guesses blocks of {} tokens after the text before them, so --context \
                 must be a multiple of {} and at least {}, such as {}",
                d.block,
                d.block,
                2 * d.block,
                context.next_multiple_of(d.block).max(2 * d.block)
            ));
        }
    }
    Ok(write(&c, o))
}

/// Reads `config` as transformers' `ZayaConfig` does, with its defaults for
/// the fields that a config leaves out.
fn read(j: &Json) -> Result<Config, String> {
    readable_weights(j, |v| quantized::known(Reads::Floats, v))?;
    let layers = count(j, "num_hidden_layers", 40)?;
    if layers < 2 {
        return Err(refused("num_hidden_layers", "is 1"));
    }
    let (heads, kv_heads) = (
        count(j, "num_attention_heads", 8)?,
        count(j, "num_key_value_heads", 2)?,
    );
    if !heads.is_multiple_of(kv_heads) {
        return Err(format!(
            "`num_attention_heads` {heads} is not a multiple of `num_key_value_heads` {kv_heads}"
        ));
    }
    for (field, want) in [
        ("attention_bias", false),
        ("lm_head_bias", false),
        ("output_router_logits", false),
        ("tie_word_embeddings", true),
    ] {
        if flag(j, field, want)? != want {
            return Err(refused(field, &format!("is {}", !want)));
        }
    }
    if j.get("hidden_act")
        .is_some_and(|v| v.as_str() != Some("silu"))
    {
        return Err(refused("hidden_act", "is not silu"));
    }
    if (j.get("attention_dropout")).is_some_and(|p| p.as_f64() != Some(0.0)) {
        return Err(refused("attention_dropout", "is not 0"));
    }
    for (field, want) in [
        ("cca_time0", 2),
        ("cca_time1", 2),
        ("num_experts_per_tok", 1),
    ] {
        if count(j, field, want)? != want {
            return Err(refused(field, &format!("is not {want}")));
        }
    }
    let set = |name: &str| j.get(name).filter(|v| **v != Json::Null);
    match set("layer_types") {
        None => {}
        Some(Json::Arr(l)) if l.len() as u64 == layers => {
            if l.iter().any(|t| t.as_str() != Some(HYBRID)) {
                return Err(refused("layer_types", "names a layer other than hybrid"));
            }
        }
        Some(_) => {
            return Err(refused(
                "layer_types",
                &format!("does not name the {layers} layers"),
            ));
        }
    }

    let head = count(j, "head_dim", 128)?;
    if set("rope_scaling").is_some() {
        return Err(refused("rope_scaling", "is set"));
    }
    let (theta, part) = match set("rope_parameters") {
        None => (5e6, 0.5),
        Some(all) => {
            let Some(rope) = all.get(HYBRID) else {
                return Err(refused("rope_parameters", "has no `hybrid`"));
            };
            let kind = rope.get("rope_type").or_else(|| rope.get("type"));
            if kind.is_some_and(|k| k.as_str() != Some("default")) {
                return Err(refused(
                    "rope_parameters.hybrid.rope_type",
                    "is not default",
                ));
            }
            let at = "rope_parameters.hybrid.";
            if rope.get("rope_theta").is_none() {
                return Err(refused("rope_parameters.hybrid.rope_theta", "is not given"));
            }
            (
                positive(rope, at, "rope_theta", 0.0)?,
                positive(rope, at, "partial_rotary_factor", 1.0)?,
            )
        }
    };
    // transformers rounds down what is no whole number of pairs.
    let turned = head as f64 * part;
    if turned > head as f64 || turned % 2.0 != 0.0 {
        return Err(format!(
            "RoPE turns {turned} of the {head} channels of a head, by `partial_rotary_factor` \
             and `head_dim`. It turns pairs of channels, so it needs an even number up to {head}"
        ));
    }
    if !(kv_heads * head).is_multiple_of(2) {
        return Err(refused("head_dim", "gives the values no two halves"));
    }
    Ok(Config {
        vocab: count(j, "vocab_size", 262_272)?,
        hidden: count(j, "hidden_size", 2048)?,
        layers,
        heads,
        kv_heads,
        head,
        experts: count(j, "num_experts", 16)?,
        expert: count(j, "moe_intermediate_size", 2048)?,
        router: count(j, "router_hidden_size", 256)?,
        theta,
        pairs: turned as u64 / 2,
        eps: positive(j, "", "rms_norm_eps", 1e-5)?,
        draft: draft(j, count(j, "vocab_size", 262_272)?)?,
    })
}

/// The draft heads that `single_forward` of a config names, if any.
fn draft(j: &Json, vocab: u64) -> Result<Option<Draft>, String> {
    let Some(d) = j.get("single_forward").filter(|v| **v != Json::Null) else {
        return Ok(None);
    };
    let kind = d.get("draft_head_type").and_then(Json::as_str);
    if kind != Some("dspark_markov") {
        return Err(refused(
            "single_forward.draft_head_type",
            "is not dspark_markov",
        ));
    }
    let at = |name: &str, or: u64| match d.get(name) {
        None => Ok(or),
        Some(v) => (v.as_f64())
            .filter(|x| x.fract() == 0.0 && *x >= 0.0)
            .map(|x| x as u64)
            .ok_or_else(|| refused(&format!("single_forward.{name}"), "is no count")),
    };
    let block = at("block_size", 16)?;
    if block < 2 {
        return Err(refused("single_forward.block_size", "is below 2"));
    }
    let rank = at("markov_rank", 256)?;
    if rank == 0 {
        return Err(refused("single_forward.markov_rank", "is 0"));
    }
    let mask = at("mask_token_id", 4)?;
    if mask >= vocab {
        return Err(refused(
            "single_forward.mask_token_id",
            "is no token of the vocabulary",
        ));
    }
    Ok(Some(Draft { block, rank, mask }))
}

impl Config {
    fn params(&self) -> u64 {
        let (c, r, e) = (self.hidden, self.router, self.experts);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let convs = (qc + kc) * (2 + 1) + (qc + kc) * (2 * self.head + 1);
        let attention = 2 * c * (qc + kc) + convs + self.kv_heads;
        let router = c * r + r + r + 2 * (r * r + r) + (r + 1) * (e + 1);
        let layer = attention + router + e * 3 * self.expert * c + 10 * c;
        let heads = self
            .draft
            .as_ref()
            .map_or(0, |d| self.vocab * (c + 2 * d.rank));
        self.vocab * c + 3 * c + self.layers * layer + (self.layers - 1) * r + heads
    }
}

fn write(c: &Config, o: &NewOptions) -> String {
    let w = WeightFiles::new(o.sharded);
    let lora = o.lora.as_ref();
    let adapts = |t: &str| lora.is_some_and(|lora| lora.adapts(t));
    // The two halves of the values are two linear layers.
    let adapters: Vec<_> = [
        ("q", "q", "C", "QC"),
        ("k", "k", "C", "KC"),
        ("v", "v", "C", "KC / 2"),
        ("v", "v_past", "C", "KC / 2"),
        ("o", "o", "QC", "C"),
    ]
    .into_iter()
    .filter(|l| adapts(l.0))
    .map(|(_, t, i, o)| (t, "L", i, o))
    .collect();
    let (qc, kc) = (c.heads * c.head, c.kv_heads * c.head);
    let size = |name| match name {
        "C" => c.hidden,
        "QC" => qc,
        "KC" => kc,
        _ => kc / 2,
    };
    let draft = c.draft.is_some();
    let sizes: u64 = adapters.iter().map(|a| size(a.2) + size(a.3)).sum();
    let mut s = comment(&format!(
        "A ZAYA, written by `frugl new` from the model's config.json: {} layers, {} channels, \
         {} query heads over {} key/value heads of {} channels, RoPE with base {} on {} channels \
         of each head, RMSNorm and an LM head tied to the embedding. Convolutions mix the \
         queries and keys of a token with those of the two before it. Each token takes one of \
         {} experts in a layer, or none.{} {} params.{}",
        c.layers,
        c.hidden,
        c.heads,
        c.kv_heads,
        c.head,
        c.theta,
        2 * c.pairs,
        c.experts,
        c.draft.as_ref().map_or(String::new(), |d| format!(
            " Each pass also guesses the next {} tokens at once, so that the model writes \
             several tokens a pass.",
            d.block
        )),
        grouped(c.params()),
        lora.map_or(String::new(), |l| l.adds(c.layers * sizes)),
    ));
    let mut header = usage(&o.file, &w, lora.is_some(), o.tune, "");
    if draft {
        let cache = "// And whether generating text, with a KV cache of T tokens, fits in 8 GiB:";
        header = header.replacen(
            cache,
            "// And whether writing text by blocks fits in 10 GiB:",
            1,
        );
        header = header.replacen("--sample --budget 8GiB", "--sample --budget 10GiB", 1);
    }
    s += &header;
    s += &format!(
        "const V = {};\n\
         const C = {};  const L = {};  const NH = {};  const HS = {};   // head_dim\n\
         const NKV = {};  const G = NH / NKV;  const QC = NH * HS;  const KC = NKV * HS;   // key/value heads, group size, query and key/value channels\n\
         const E = {};  const EH = {};  const RC = {};   // experts, their channels and those of the router\n\
         const R = {};   // pairs of channels that RoPE turns\n\
         const THETA = {:?};   // rope_theta\n\
         const B = {};  const T = {};\n",
        c.vocab,
        c.hidden,
        c.layers,
        c.heads,
        c.head,
        c.kv_heads,
        c.experts,
        c.expert,
        c.router,
        c.pairs,
        c.theta,
        o.batch,
        o.context
    );
    if let Some(d) = &c.draft {
        s += &format!(
            "const K = {};  const NB = T / K;   // tokens of a block that it guesses at once, blocks in a row\n\
             const ROWS = 2 * T;   // the text, then a guess for each token\n\
             const MR = {};  const MASK = {};   // rank of the Markov head, the token of a guess\n",
            d.block, d.rank, d.mask
        );
    }
    if let Some(lora) = lora {
        s += &lora_consts(lora);
    }
    s += "\n";
    s += &adapted_block("Zaya", &params(c.layers, draft), &adapters);
    // Whether RoPE turns every channel of a head.
    let whole = 2 * c.pairs == c.head;
    let past = lora_term(lora, "v", "h").replace("m.v_", "m.v_past_");
    let before = |x: &str| match draft {
        false => format!("shift({x}, 1, axis = 1)"),
        true => format!("before({x})"),
    };
    let score = "rope(q, ct, st) @ rope(k, ct, st).T * (1.0 / sqrt(HS))";
    if draft {
        s += r#"
// The row before each row. In the text that is the token before. In the
// guesses it is the guess before, and the first guess of a block reads the
// last token before the block.
fn before[D](x: f32[B, ROWS, D]) -> f32[B, ROWS, D] {
  let text = x[:, :T];
  let last = shift(text.reshape(B, NB, K, D)[:, :, K - 1:K], 1, axis = 1);
  let guess = concat(last, x[:, T:].reshape(B, NB, K, D)[:, :, :K - 1], axis = 2);
  return concat(shift(text, 1, axis = 1), guess.reshape(B, T, D), axis = 1);
}

// 1 where row r reads row c. A token reads the text up to itself. The
// guesses of block j read the text before block j and each other.
fn sees() -> f32[ROWS, ROWS] {
  let block = (arange(NB).reshape(NB, 1) * ones(NB, K)).reshape(T);
  let place = concat(arange(T), arange(T), axis = 0);
  let b = concat(block, block, axis = 0);
  let g = concat(zeros(T), ones(T), axis = 0);              // 1 for a guess
  let pr = place.reshape(ROWS, 1);
  let br = b.reshape(ROWS, 1);
  let gr = g.reshape(ROWS, 1);
  let text = (1.0 - gr) * (place.reshape(1, ROWS) <= pr) as f32 + gr * (b.reshape(1, ROWS) < br) as f32;
  return (1.0 - g.reshape(1, ROWS)) * text + g.reshape(1, ROWS) * gr * (b.reshape(1, ROWS) == br) as f32;
}
"#;
    }
    s += &format!(
        r#"
fn rmsnorm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e}) * w;
}}

// Scales the channels of a head to the length sqrt(HS).
fn unit[..N](x: f32[..N, HS]) -> f32[..N, HS] {{
  return x * (sqrt(HS) * rsqrt(max(sum(x * x, -1, keep), 1.42e-14)));
}}

fn silu[..S](x: f32[..S]) -> f32[..S] {{
  return x * (0.5 + 0.5 * tanh(0.5 * x));      // sigmoid without exp overflow
}}

// The exact GELU within 3e-7, by formula 7.1.26 of Abramowitz and Stegun.
fn gelu[..S](x: f32[..S]) -> f32[..S] {{
  let z = abs(x) * sqrt(0.5);
  let u = recip(1.0 + 0.3275911 * z);
  let poly = 0.254829592 + u * (-0.284496736 + u * (1.421413741 + u * (-1.453152027 + u * 1.061405429)));
  let tail = 0.5 * u * poly * exp(-z * z);
  return x * where(x < 0.0, tail, 1.0 - tail);
}}

// RoPE: the pair (x[i], x[i+R]) of a head turns by the angle
// pos * THETA^(-i/R).{stay}
fn rope[M](x: f32[B, NKV, M, {n}, HS], ct: f32[{n}, R], st: f32[{n}, R]) -> f32[B, NKV, M, {n}, HS] {{
  return concat(x[:, :, :, :, :R] * ct - x[:, :, :, :, R:2 * R] * st,
                x[:, :, :, :, R:2 * R] * ct + x[:, :, :, :, :R] * st,{rest} axis = -1);
}}

// Two causal convolutions, each over a token and the one before it. The
// first works on each channel alone and the second mixes those of a head.
fn convolve(m: Zaya, x: f32[B, {n}, QC + KC], l: int) -> f32[B, {n}, QC + KC] {{
  let y = {sx} * m.conv_w[l][:, 0, 0] + x * m.conv_w[l][:, 0, 1];
  let past = ({sy} + m.conv_bias[l]).reshape(B, {n}, NH + NKV, 1, HS);
  let now = (y + m.conv_bias[l]).reshape(B, {n}, NH + NKV, 1, HS);
  let w = m.mix_w[l].reshape(NH + NKV, HS, HS, 2);
  let y = past @ w[:, :, :, 0].T + now @ w[:, :, :, 1].T;
  return y.reshape(B, {n}, QC + KC) + m.mix_bias[l];
}}

// The attention of layer l. Query head h reads key/value head h / G. Each
// query is also averaged with its key and each key with its queries. The
// second half of the values comes from the token before.
fn attention(m: Zaya, h: f32[B, {n}, C], l: int, ct: f32[{n}, R], st: f32[{n}, R]) -> f32[B, {n}, C] {{
  let q = {q};
  let k = {k};
  let y = convolve(m, concat(q, k, axis = -1), l);
  let both = (q.reshape(B, {n}, NKV, G, HS) + k.reshape(B, {n}, NKV, 1, HS)) * 0.5;
  let q = unit(y[:, :, :QC].reshape(B, {n}, NKV, G, HS) + both).permute(0, 2, 3, 1, 4);
  let k = unit(y[:, :, QC:].reshape(B, {n}, NKV, 1, HS) + mean(both, 3, keep)) * m.temp[l].reshape(NKV, 1, 1);
  let k = k.permute(0, 2, 3, 1, 4);
  let now = {v};
  let past = {sv};
  let v = concat(now, past, axis = -1).reshape(B, {n}, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let p = softmax({sees}, -1);   // [B,NKV,G,{n},{n}]
  let a = (p @ v).permute(0, 3, 1, 2, 4).reshape(B, {n}, QC);
  return {o};
}}

fn attend(m: Zaya, x: f32[B, {n}, C], l: int, ct: f32[{n}, R], st: f32[{n}, R]) -> f32[B, {n}, C] {{
  let a = attention(m, rmsnorm(x, m.attn_norm[l]), l, ct, st);
  return (a + m.attn_bias[l]) * m.attn_scale[l] + (x + m.attn_skip_bias[l]) * m.attn_skip_scale[l];
}}

// What layer l adds to the state of the router.
fn ask(m: Zaya, x: f32[B, {n}, C], l: int) -> f32[B, {n}, RC] {{
  return rmsnorm(x, m.mlp_norm[l]) @ m.router_in_w[l].T + m.router_in_bias[l];
}}

// The mixture of experts of layer l for the state r of the router. The
// token goes through its most likely expert, after a bias that only counts
// for the pick. The last of the E + 1 choices is no expert: w is 0 then.
fn experts(m: Zaya, x: f32[B, {n}, C], r: f32[B, {n}, RC], l: int) -> f32[B, {n}, C] {{
  let y = rmsnorm(r, m.router_norm[l]);
  let y = gelu(y @ m.router_1_w[l].T + m.router_1_bias[l]);
  let y = gelu(y @ m.router_2_w[l].T + m.router_2_bias[l]);
  let p = softmax(y @ m.router_out_w[l].T, -1);        // [B,{n},E+1]
  let idx = topk(p + m.router_bias[l], 1).indices;     // [B,{n},1]
  let w = sum((idx as f32 == arange(E)) as f32 * p[:, :, :E], -1, keep);
  let idx = where(idx < E, idx, 0);
  let h = rmsnorm(x, m.mlp_norm[l]).reshape(B, {n}, 1, 1, C);
  let gu = h @ m.expert_gate_up_w[l][idx].T;           // [B,{n},1,1,2EH]: gate, then up
  let y = (silu(gu[:, :, :, :, :EH]) * gu[:, :, :, :, EH:]) @ m.expert_down_w[l][idx].T;
  let y = y.reshape(B, {n}, C) * w;
  return (y + m.mlp_bias[l]) * m.mlp_scale[l] + (x + m.mlp_skip_bias[l]) * m.mlp_skip_scale[l];
}}
"#,
        eps = c.eps,
        n = ["T", "ROWS"][usize::from(draft)],
        sx = before("x"),
        sy = before("y"),
        sv = before(&format!("h @ m.v_past_w[l].T{past}")),
        sees = match draft {
            false => format!("causal_mask({score})"),
            true => format!("where(sees() > 0.5, {score}, -1e9)"),
        },
        stay = [" The channels from 2R on stay.", ""][usize::from(whole)],
        rest = ["\n                x[:, :, :, :, 2 * R:],", ""][usize::from(whole)],
        q = linear(lora, "q", "h"),
        k = linear(lora, "k", "h"),
        v = linear(lora, "v", "h"),
        o = linear(lora, "o", "a"),
    );
    if lora.is_some() {
        s += LORA_FN;
    }
    s += match draft {
        false => {
            "
// The router of each layer after the first also reads the state of the one
// before it.
fn forward(m: Zaya, idx: i32[B, T]) -> f32[B, T, V] {
  let angle = arange(T).reshape(T, 1) * exp(arange(R) * (-log(THETA) / R));   // [T, R]
  let ct = cos(angle);
  let st = sin(angle);
  var x = attend(m, (m.wte[idx] + m.in_bias) * m.in_scale, 0, ct, st);
"
        }
        true => {
            "
// The scores of the next token after each of the T tokens, then those of
// each token of a block, guessed from the text before the block. A guess
// turns in RoPE as the token in its place. The router of each layer after
// the first also reads the state of the one before it.
fn forward(m: Zaya, idx: i32[B, T]) -> f32[B, ROWS, V] {
  let place = concat(arange(T), arange(T), axis = 0).reshape(ROWS, 1);
  let angle = place * exp(arange(R) * (-log(THETA) / R));   // [ROWS, R]
  let ct = cos(angle);
  let st = sin(angle);
  let tokens = concat(m.wte[idx], m.wte[MASK:MASK + 1] * ones(B, T, 1), axis = 1);
  var x = attend(m, (tokens + m.in_bias) * m.in_scale, 0, ct, st);
"
        }
    };
    s += "\
  var r = ask(m, x, 0);
  x = experts(m, x, r, 0);
  for l in 1..L {
    x = attend(m, x, l, ct, st);
    r = ask(m, x, l) + r * m.router_keep[l - 1];
    x = experts(m, x, r, l);
  }
";
    s += &match (draft, o.tune) {
        (false, _) => {
            "  return rmsnorm(x, m.norm_w) @ m.wte.T;               // tied LM head\n}\n".into()
        }
        (true, tune) => {
            let both = match tune {
                Tune::Chat => {
                    "fn both(m: Zaya, idx: i32[B, T], tgt: i32[B, T], mask: f32[B, T]) -> f32 {
  let y = forward(m, idx);
  let guessed = shift(mask, 1, axis = 1);   // a guess of token t counts where tgt[t - 1] does
  return sum(cross_entropy(y[:, :T], tgt) * mask) / sum(mask)
       + sum(cross_entropy(y[:, T:], idx) * guessed) / sum(guessed);
}
"
                }
                _ => {
                    "fn both(m: Zaya, idx: i32[B, T], tgt: i32[B, T]) -> f32 {
  let y = forward(m, idx);
  return mean(cross_entropy(y[:, :T], tgt)) + mean(cross_entropy(y[:, T:], idx));
}
"
                }
            };
            format!(
                "  let y = rmsnorm(x, m.norm_w);
  let last = shift(m.markov_1_w[idx], 1, axis = 1);    // [B, T, MR]: the token before each
  return concat(y[:, :T] @ m.wte.T,                    // tied LM head
                y[:, T:] @ m.draft_w.T + last @ m.markov_2_w, axis = 1);
}}

// The loss of the next token and that of the guesses, added.
{both}"
            )
        }
    };
    let own = "wte, *_norm, *_w, *_bias, *_scale, temp, router_keep";
    let frozen = lora.map(|_| (own.into(), None));
    let mut block = train_block("Zaya", w.weights, frozen, o.tune, ["", ""]);
    if draft {
        let loss = block
            .lines()
            .find(|l| l.starts_with("  loss "))
            .unwrap_or("");
        let mask = [", batch.mask", ""][usize::from(o.tune != Tune::Chat)];
        let both = format!(
            "  loss      both(model, batch.idx, batch.tgt{mask});\n{:39} // write up to K tokens a pass\n",
            "  draft     K;"
        );
        block = block.replacen(&format!("{loss}\n"), &both, 1);
    }
    s + &store_except(&block, lora, EXACT)
}

/// The params, each with its type, how it starts and its tensor.
fn params(layers: u64, draft: bool) -> Vec<(&'static str, &'static str, &'static str, String)> {
    const STD: &str = "normal(0.02)";
    const LAYER: [(&str, &str, &str, &str); 32] = [
        ("attn_norm", "f32[L, C]", "ones", "input_layernorm.weight"),
        (
            "q_w",
            "f32[L, QC, C]",
            STD,
            "self_attn.qkv_proj.q_proj.weight",
        ),
        (
            "k_w",
            "f32[L, KC, C]",
            STD,
            "self_attn.qkv_proj.k_proj.weight",
        ),
        (
            "v_w",
            "f32[L, KC / 2, C]",
            STD,
            "self_attn.qkv_proj.v_proj_current.weight",
        ),
        (
            "v_past_w",
            "f32[L, KC / 2, C]",
            STD,
            "self_attn.qkv_proj.v_proj_delayed.weight",
        ),
        (
            "conv_w",
            "f32[L, QC + KC, 1, 2]",
            STD,
            "self_attn.qkv_proj.conv_qk_depthwise.weight",
        ),
        (
            "conv_bias",
            "f32[L, QC + KC]",
            "zeros",
            "self_attn.qkv_proj.conv_qk_depthwise.bias",
        ),
        (
            "mix_w",
            "f32[L, QC + KC, HS, 2]",
            STD,
            "self_attn.qkv_proj.conv_qk_grouped.weight",
        ),
        (
            "mix_bias",
            "f32[L, QC + KC]",
            "zeros",
            "self_attn.qkv_proj.conv_qk_grouped.bias",
        ),
        ("temp", "f32[L, NKV]", "ones", "self_attn.qk_norm.temp"),
        ("o_w", "f32[L, C, QC]", STD, "self_attn.o_proj.weight"),
        (
            "attn_scale",
            "f32[L, C]",
            "ones",
            "post_attention_residual_scale.hidden_states_scale",
        ),
        (
            "attn_bias",
            "f32[L, C]",
            "zeros",
            "post_attention_residual_scale.hidden_states_bias",
        ),
        (
            "attn_skip_scale",
            "f32[L, C]",
            "ones",
            "post_attention_residual_scale.residual_scale",
        ),
        (
            "attn_skip_bias",
            "f32[L, C]",
            "zeros",
            "post_attention_residual_scale.residual_bias",
        ),
        (
            "mlp_norm",
            "f32[L, C]",
            "ones",
            "post_attention_layernorm.weight",
        ),
        (
            "router_in_w",
            "f32[L, RC, C]",
            STD,
            "mlp.gate.down_proj.weight",
        ),
        (
            "router_in_bias",
            "f32[L, RC]",
            "zeros",
            "mlp.gate.down_proj.bias",
        ),
        (
            "router_norm",
            "f32[L, RC]",
            "ones",
            "mlp.gate.router_mlp.norm.weight",
        ),
        (
            "router_1_w",
            "f32[L, RC, RC]",
            STD,
            "mlp.gate.router_mlp.fc1.weight",
        ),
        (
            "router_1_bias",
            "f32[L, RC]",
            "zeros",
            "mlp.gate.router_mlp.fc1.bias",
        ),
        (
            "router_2_w",
            "f32[L, RC, RC]",
            STD,
            "mlp.gate.router_mlp.fc2.weight",
        ),
        (
            "router_2_bias",
            "f32[L, RC]",
            "zeros",
            "mlp.gate.router_mlp.fc2.bias",
        ),
        (
            "router_out_w",
            "f32[L, E + 1, RC]",
            STD,
            "mlp.gate.router_mlp.out_proj.weight",
        ),
        (
            "router_bias",
            "f32[L, E + 1]",
            "zeros",
            "mlp.gate.balancing_biases",
        ),
        (
            "expert_gate_up_w",
            "f32[L, E, 2 * EH, C]",
            STD,
            "mlp.experts.gate_up_proj",
        ),
        (
            "expert_down_w",
            "f32[L, E, C, EH]",
            STD,
            "mlp.experts.down_proj",
        ),
        (
            "mlp_scale",
            "f32[L, C]",
            "ones",
            "post_mlp_residual_scale.hidden_states_scale",
        ),
        (
            "mlp_bias",
            "f32[L, C]",
            "zeros",
            "post_mlp_residual_scale.hidden_states_bias",
        ),
        (
            "mlp_skip_scale",
            "f32[L, C]",
            "ones",
            "post_mlp_residual_scale.residual_scale",
        ),
        (
            "mlp_skip_bias",
            "f32[L, C]",
            "zeros",
            "post_mlp_residual_scale.residual_bias",
        ),
        (
            "router_keep",
            "f32[L - 1, RC]",
            "ones",
            "mlp.gate.router_states_scale",
        ),
    ];
    let one = |name, ty, init, tensor: &str| (name, ty, init, format!("\"model.{tensor}\""));
    let mut all = vec![
        one("wte", "f32[V, C]", STD, "embed_tokens.weight"),
        one("in_scale", "f32[C]", "ones", "input_hidden_states_scale"),
        one("in_bias", "f32[C]", "zeros", "input_hidden_states_bias"),
    ];
    all.extend(LAYER.map(|(name, ty, init, tensor)| {
        // The first layer has no state to keep.
        let at = match name {
            "router_keep" => format!("{{1..{layers}}}"),
            _ => "{}".into(),
        };
        one(name, ty, init, &format!("layers.{at}.{tensor}"))
    }));
    all.push(one("norm_w", "f32[C]", "ones", "norm.weight"));
    if draft {
        let head = |name, ty, init, tensor| (name, ty, init, format!("\"{tensor}\""));
        all.extend([
            head("draft_w", "f32[V, C]", STD, "diffusion_output_layer.weight"),
            head("markov_1_w", "f32[V, MR]", STD, "diffusion_markov_head.w1"),
            head(
                "markov_2_w",
                "f32[MR, V]",
                "zeros",
                "diffusion_markov_head.w2",
            ),
        ]);
    }
    all
}

#[cfg(test)]
mod tests {
    use super::super::{Lora, hf_knows, hf_program};
    use super::*;

    /// The config.json of Zyphra/ZAYA1.5-8B-Diffusion with `more` first.
    fn zaya(more: &str) -> String {
        let types = ["\"hybrid\""; 40].join(", ");
        format!(
            r#"{{{more} "architectures": ["ZayaForCausalLM"], "model_type": "zaya",
                "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 2,
                "cca_time0": 2, "cca_time1": 2, "eos_token_id": 106, "head_dim": 128,
                "hidden_act": "silu", "hidden_size": 2048, "layer_types": [{types}],
                "lm_head_bias": false, "max_position_embeddings": 131072,
                "moe_intermediate_size": 2048, "num_attention_heads": 8, "num_experts": 16,
                "num_experts_per_tok": 1, "num_hidden_layers": 40, "num_key_value_heads": 2,
                "output_router_logits": false, "partial_rotary_factor": 0.5,
                "rms_norm_eps": 1e-05, "rope_parameters": {{
                    "hybrid": {{"partial_rotary_factor": 0.5, "rope_theta": 5000000,
                        "rope_type": "default"}},
                    "hybrid_sliding": {{"partial_rotary_factor": 0.5, "rope_theta": 10000,
                        "rope_type": "default"}},
                    "rope_type": "default"}},
                "rope_theta": 5000000, "router_hidden_size": 256, "single_forward":
                    {{"block_size": 16, "draft_head_type": "dspark_markov"}},
                "sliding_window": null, "tie_word_embeddings": true, "vocab_size": 262272}}"#
        )
    }

    fn opts(lora: Option<&str>) -> NewOptions {
        NewOptions {
            batch: 1,
            context: 1024,
            file: "model.frugl".into(),
            sharded: true,
            lora: lora.map(|l| Lora::new(8, Lora::targets(l).unwrap())),
            tune: crate::Tune::Text,
        }
    }

    /// The count is that of the published tensors, with the draft heads
    /// and without them.
    #[test]
    fn zaya_compiles_with_its_param_count() {
        let plain = zaya("").replace(
            r#""single_forward":
                    {"block_size": 16, "draft_head_type": "dspark_markov"},"#,
            "",
        );
        for (config, want) in [(zaya(""), 9_511_905_784), (plain.clone(), 8_840_489_464)] {
            let src = hf_program(config.as_bytes(), &opts(None)).unwrap();
            assert!(src.contains(&format!("{} params", grouped(want))), "{src}");
            let m = frugl_front::compile(&src)
                .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", &src)));
            let n: u64 = m.graph.params.iter().map(|p| p.ty.elems() as u64).sum();
            assert_eq!(n, want);
            assert_eq!(m.train.unwrap().draft.is_some(), want > 9e9 as u64);
        }
        assert!(hf_knows(zaya("").as_bytes()));
        // The defaults are those of the model.
        let ours = read(&Json::parse(plain.as_bytes()).unwrap()).unwrap();
        let none = read(&Json::Obj(Vec::new())).unwrap();
        assert_eq!(format!("{ours:?}"), format!("{none:?}"));
        // Without a `partial_rotary_factor` RoPE turns every channel.
        let whole = zaya("").replace("\"partial_rotary_factor\": 0.5,", "");
        let whole = hf_program(whole.as_bytes(), &opts(None)).unwrap();
        assert!(whole.contains("const R = 64;"), "{whole}");
        frugl_front::compile(&whole).unwrap();
    }

    /// The draft heads need a token to mask with, a rank and room for the
    /// text before a block.
    #[test]
    fn draft_heads_that_cannot_run_are_refused() {
        let heads = r#"{"block_size": 16, "draft_head_type": "dspark_markov"}"#;
        for (with, want) in [
            (
                r#""mask_token_id": 262272"#,
                "`single_forward.mask_token_id` is no token",
            ),
            (r#""markov_rank": 0"#, "`single_forward.markov_rank` is 0"),
        ] {
            let more = heads.replace('}', &format!(", {with}}}"));
            let config = zaya("").replace(heads, &more);
            let e = hf_program(config.as_bytes(), &opts(None)).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
        for (context, want) in [(16, "at least 32, such as 32"), (1000, "such as 1008")] {
            let o = NewOptions {
                context,
                ..opts(None)
            };
            let e = hf_program(zaya("").as_bytes(), &o).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
    }

    #[test]
    fn what_the_program_cannot_compute_is_refused() {
        for (field, value, want) in [
            ("attention_bias", "true", "`attention_bias` is true"),
            ("attention_dropout", "0.1", "`attention_dropout` is not 0"),
            ("cca_time0", "3", "`cca_time0` is not 2"),
            ("cca_time1", "4", "`cca_time1` is not 2"),
            ("hidden_act", "\"gelu\"", "`hidden_act` is not silu"),
            (
                "layer_types",
                "[\"hybrid\"]",
                "`layer_types` does not name the 40 layers",
            ),
            ("lm_head_bias", "true", "`lm_head_bias` is true"),
            ("num_experts_per_tok", "2", "`num_experts_per_tok` is not 1"),
            ("num_hidden_layers", "1", "`num_hidden_layers` is 1"),
            ("num_key_value_heads", "3", "`num_attention_heads` 8"),
            (
                "output_router_logits",
                "true",
                "`output_router_logits` is true",
            ),
            (
                "tie_word_embeddings",
                "false",
                "`tie_word_embeddings` is false",
            ),
            ("rope_scaling", "{\"factor\": 2}", "`rope_scaling` is set"),
            (
                "rope_parameters",
                "{\"rope_type\": \"default\", \"rope_theta\": 1e4}",
                "`rope_parameters` has no `hybrid`",
            ),
            (
                "rope_parameters",
                "{\"hybrid\": {\"type\": \"linear\", \"rope_theta\": 1e4}}",
                "`rope_parameters.hybrid.rope_type` is not default",
            ),
            (
                "rope_parameters",
                "{\"hybrid\": {\"rope_theta\": 1e4, \"partial_rotary_factor\": 0.3}}",
                "RoPE turns 38.4 of the 128 channels",
            ),
            (
                "quantization_config",
                r#"{"group_size": 64, "bits": 4, "mode": "affine"}"#,
                "`quantization_config` is set: the weights are quantized as affine",
            ),
        ] {
            let Json::Obj(mut c) = Json::parse(zaya("").as_bytes()).unwrap() else {
                unreachable!()
            };
            c.retain(|(name, _)| name != field);
            c.push((field.into(), Json::parse(value.as_bytes()).unwrap()));
            let e = hf_program(Json::Obj(c).tojson().as_bytes(), &opts(None)).unwrap_err();
            assert!(e.contains(want), "{field}: {e}");
        }
        let window = zaya("").replacen("\"hybrid\"", "\"hybrid_sliding\"", 1);
        let e = hf_program(window.as_bytes(), &opts(None)).unwrap_err();
        assert!(e.contains("names a layer other than hybrid"), "{e}");
        let e = hf_program(zaya("").as_bytes(), &opts(Some("all"))).unwrap_err();
        assert!(e.contains("--lora-targets q,k,v,o"), "{e}");
    }
}
