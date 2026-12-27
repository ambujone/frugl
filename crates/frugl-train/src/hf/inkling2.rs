//! The program of the text model of an Inkling-2-Mini,
//! `Inkling2LoopForConditionalGeneration`, as transformers'
//! `modeling_inkling2_loop.py` computes it.
//!
//! The layers come in blocks. All but the last layer of a block see a sliding
//! window and that one sees the whole context. The blocks in the middle, the
//! core, run several times with the same weights. Each pass starts from the
//! same state. The passes after the first also read messages: what the blocks
//! of the pass before gave.
//!
//! A layer does not read the sum of the layers before it. Learned queries
//! read the outputs of the blocks before and the sum inside this one, and
//! give the input of the attention and that of the experts. In the last
//! layer of a block the queries, keys and values each have an input of
//! their own. A gate of low rank mixes the messages into these inputs.
//!
//! The attention has no RoPE. Each token makes a bias for each distance out
//! of a learned bank. Short convolutions run over the keys, the values and
//! the outputs of the attention and the experts, and a sink takes the
//! attention that no token gets.
//!
//! The program names the tensors as the published files do. transformers has
//! other names for them.

use super::gemma3::{count, flag, positive};
use super::{LORA_FN, Lora, NewOptions, WeightFiles, adapted_block, comment, grouped};
use super::{list, lora_consts, readable_weights, refused, store_except, train_block, usage};
use crate::json::Json;

/// The `model_type` of the text model's config.
pub(super) const TYPE: &str = "inkling2_loop_text";

/// The `model_max_length` of a config that has none.
pub(super) const POSITIONS: u64 = 1_048_576;

/// The params that q8 and q4 leave alone, as transformers does. The gates of
/// the messages are small and run in every pass, and rounding them costs more
/// than rounding all experts.
const EXACT: &str = "msg_*, *_ask, router_w";

/// Whether `config` is the config of an Inkling-2-Mini's text model.
pub(super) fn is_inkling2(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str) == Some(TYPE)
}

/// What the program needs from a config.
#[derive(Debug)]
struct Config {
    vocab: u64,
    /// The rows of the LM head that stand for a token. The files pad it to
    /// `vocab` rows.
    tokens: u64,
    hidden: u64,
    layers: usize,
    heads: u64,
    kv_heads: u64,
    head: u64,
    /// The channels of a head's state that reads the bank of distances.
    rel: u64,
    /// The tokens of the sliding window, which are also the distances that
    /// have a bias.
    window: u64,
    /// The position from which the layers with full attention sharpen their
    /// scores, and by how much.
    floor: u64,
    alpha: f64,
    kernel: u64,
    /// The layers of a block.
    block: usize,
    /// The layers that run `passes` times.
    core: std::ops::Range<usize>,
    passes: usize,
    gate_rank: u64,
    experts: u64,
    top: u64,
    mlp: u64,
    route: f64,
    gate_cap: f64,
    up_cap: f64,
    cap: f64,
    qk_clip: f64,
    rel_clip: f64,
    eps: f64,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    let targets = o.lora.iter().flat_map(|l| &l.targets);
    if let Some(t) = targets.into_iter().find(|t| super::EXPERT.contains(t)) {
        return Err(format!(
            "frugl has no LoRA on `{t}` of an Inkling-2-Mini. Write --lora-targets q,k,v,o"
        ));
    }
    Ok(write(&read(config)?, o))
}

/// Whether the config's `v` says that the weights are stored as the published
/// ones: NVFP4, with some layers in MXFP8.
fn published(v: &Json) -> bool {
    let is = |name, want| v.get(name).and_then(Json::as_str) == Some(want);
    is("quant_method", "modelopt") && is("quant_algo", "NVFP4")
}

/// Reads `j` as transformers' `Inkling2LoopTextConfig` does, with its defaults
/// for the fields that a config leaves out. transformers saves some fields
/// under other names than the published config has.
fn read(j: &Json) -> Result<Config, String> {
    let named = |a: &'static str, b: &'static str| if j.get(b).is_some() { b } else { a };
    let empty = Json::Obj(Vec::new());
    let core = j.get("loop_config").unwrap_or(&empty);
    let of_core = |name: &str, own: &str, default| match core.get(name) {
        Some(_) => count(core, name, default),
        None => count(j, own, default),
    };
    readable_weights(j, published)?;

    let layers = count(j, "num_hidden_layers", 24)? as usize;
    let (heads, kv_heads, head) = (
        count(j, "num_attention_heads", 24)?,
        count(j, "num_key_value_heads", 8)?,
        count(j, "head_dim", 128)?,
    );
    if !heads.is_multiple_of(kv_heads) {
        return Err(format!(
            "`num_attention_heads` {heads} is not a multiple of `num_key_value_heads` {kv_heads}"
        ));
    }
    let window = count(j, "sliding_window_size", 1024)?;
    for (field, default, name, want) in [
        ("swa_num_attention_heads", 24, "num_attention_heads", heads),
        (
            "swa_num_key_value_heads",
            8,
            "num_key_value_heads",
            kv_heads,
        ),
        ("swa_head_dim", 128, "head_dim", head),
        ("rel_extent", 1024, "sliding_window_size", window),
    ] {
        let n = count(j, field, default)?;
        if n != want {
            return Err(refused(field, &format!("{n} is not `{name}` {want}")));
        }
    }
    for (field, want) in [
        ("q_bias", false),
        ("o_bias", false),
        ("use_value_norm_no_gamma", true),
        ("attn_res_normalize_values", true),
        ("use_gate_bias", true),
        ("tie_word_embeddings", false),
    ] {
        if flag(j, field, want)? != want {
            return Err(refused(field, &format!("is {}", !want)));
        }
    }
    if flag(core, "is_varloop", false)? {
        return Err(refused("loop_config.is_varloop", "is true"));
    }
    for (field, want) in [("scoring_func", "sigmoid"), ("hidden_act", "silu")] {
        if j.get(field).is_some_and(|v| v.as_str() != Some(want)) {
            return Err(refused(field, &format!("is not {want}")));
        }
    }
    for field in ["n_shared_experts", "attention_dropout"] {
        if j.get(field).is_some_and(|n| n.as_f64() != Some(0.0)) {
            return Err(refused(field, "is not 0"));
        }
    }

    let block = count(j, "n_layers_per_attn_res_block", 6)? as usize;
    if block < 2 || !layers.is_multiple_of(block) {
        return Err(refused(
            "n_layers_per_attn_res_block",
            &format!("{block} does not cut the {layers} layers into blocks of 2 or more"),
        ));
    }
    // transformers makes every sixth layer full where no list says it.
    let full = |l: usize| (l + 1).is_multiple_of(block);
    let types = match j.get("layer_types") {
        None => (0..layers).map(|l| (l + 1).is_multiple_of(6)).collect(),
        Some(Json::Arr(types)) => (types.iter())
            .map(|t| match t.as_str() {
                Some("hybrid") => Ok(true),
                Some("hybrid_sliding") => Ok(false),
                _ => Err(refused(
                    "layer_types",
                    "names a layer that is not hybrid or hybrid_sliding",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err(refused("layer_types", "is not a list")),
    };
    if !types.into_iter().eq((0..layers).map(full)) {
        return Err(refused(
            "layer_types",
            "does not have full attention in the last layer of each block alone",
        ));
    }
    if let Some(local) = j.get("local_layer_ids") {
        let want = (0..layers).filter(|&l| !full(l));
        let want = want.map(|l| Json::Num(l.to_string())).collect();
        if *local != Json::Arr(want) {
            return Err(refused(
                "local_layer_ids",
                "does not name all layers but the last of each block",
            ));
        }
    }
    let start = of_core("core_start", "loop_layer_index_start", 6)? as usize;
    let end = of_core("core_end", "loop_layer_index_end", 18)? as usize;
    if start >= end || end > layers || !start.is_multiple_of(block) || !end.is_multiple_of(block) {
        return Err(refused(
            "loop_config",
            &format!("repeats layers {start} to {end}, which are not whole blocks after the first"),
        ));
    }
    let passes = of_core("num_passes", "loop_num_passes", 3)? as usize;
    if passes < 2 {
        return Err(refused("loop_config.num_passes", "is 1"));
    }
    let (experts, top) = (
        count(j, named("n_routed_experts", "num_local_experts"), 128)?,
        count(j, "num_experts_per_tok", 8)?,
    );
    if top > experts {
        return Err(format!(
            "`num_experts_per_tok` {top} is more than `n_routed_experts` {experts}"
        ));
    }
    let vocab = count(j, "vocab_size", 201_024)?;
    let tokens = count(j, "unpadded_vocab_size", 200_058)?;
    if tokens > vocab {
        return Err(format!(
            "`unpadded_vocab_size` {tokens} is more than `vocab_size` {vocab}"
        ));
    }
    let number = |name, default| positive(j, "", name, default);
    Ok(Config {
        vocab,
        tokens,
        hidden: count(j, "hidden_size", 2304)?,
        layers,
        heads,
        kv_heads,
        head,
        rel: count(j, "d_rel", 16)?,
        window,
        floor: count(j, "log_scaling_n_floor", 8192)?,
        alpha: number("log_scaling_alpha", 0.1)?,
        kernel: count(j, named("sconv_kernel_size", "conv_kernel_size"), 4)?,
        block,
        core: start..end,
        passes,
        gate_rank: of_core("gate_rank", "loop_gate_rank", 64)?,
        experts,
        top,
        mlp: count(j, named("intermediate_size", "moe_intermediate_size"), 1152)?,
        route: number(named("route_scale", "routed_scaling_factor"), 8.0)?,
        gate_cap: number("mlp_gate_softcap", 4.0)?,
        up_cap: number("mlp_up_softcap", 25.0)?,
        cap: number("final_logit_softcapping", 30.0)?,
        qk_clip: number("qk_l2_clip_threshold", 22.627416997969522)?,
        rel_clip: number("rel_l2_clip_threshold", 8.0)?,
        eps: number("rms_norm_eps", 1e-6)?,
    })
}

impl Config {
    /// The layers with full attention, or the others.
    fn of(&self, full: bool) -> impl Iterator<Item = usize> + '_ {
        (0..self.layers).filter(move |l| (l + 1).is_multiple_of(self.block) == full)
    }

    fn params(&self) -> u64 {
        let (c, k, e, rg) = (self.hidden, self.kernel, self.experts, self.gate_rank);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let attention = c * (3 * qc + 2 * kc + self.heads * (self.rel + 1))
            + self.heads * (self.head + self.rel)
            + self.rel * self.window
            + 2 * kc * k;
        // Two convolutions, the norm and the query of the experts.
        let layer = attention + 2 * c * k + 2 * c + e * (3 * self.mlp * c + c + 1);
        let full = 3 * c + 2 * self.kv_heads * k * c + 3 * c;
        let sliding = 2 * c;
        let core = 4 * (rg * 4 * c + c);
        let n = |full| self.of(full).count() as u64;
        // The first layer has no query, the output has one.
        2 * self.vocab * c
            + 2 * c
            + self.layers as u64 * layer
            + n(true) * full
            + n(false) * sliding
            + self.core.len() as u64 * core
    }
}

/// The linear layers that LoRA on `lora`'s targets adapts.
fn adapted(lora: &Lora) -> Vec<(&'static str, &'static str, &'static str, &'static str)> {
    let all = super::LINEAR.into_iter().filter(|l| lora.adapts(l.0));
    all.map(|(t, i, o)| (t, "L", i, o)).collect()
}

/// The params, each with its type, how it starts and its tensor.
fn params(c: &Config) -> Vec<(&'static str, &'static str, &'static str, String)> {
    let (std, model) = ("normal(0.02)", "model.llm.");
    let one = |w: &str| format!("\"{model}{w}\"");
    let at = |layers: String, w: &str| format!("\"{model}layers.{{{layers}}}.{w}\"");
    let each = |w: &str| at(String::new(), w);
    let sliding = |w: &str| at(list(c.of(false)), w);
    let full = |w: &str| at(list(c.of(true)), w);
    let core = |w: &str| at(list(c.core.clone()), w);
    let outer = |w: &str| at(list((0..c.layers).filter(|l| !c.core.contains(l))), w);
    // The file counts these queries from the second layer.
    let asks = |full| {
        let layers = c.of(full).filter(|&l| l > 0).map(|l| l - 1);
        one(&format!("attn_res.attn_queries.{{{}}}", list(layers)))
    };
    let mut all = vec![
        ("wte", "f32[V, C]", std, one("embed.weight")),
        ("embed_norm", "f32[C]", "ones", one("embed_norm.weight")),
        ("q_w", "f32[L, QC, C]", std, each("attn.wq_du.weight")),
        ("k_w", "f32[L, KC, C]", std, each("attn.wk_dv.weight")),
        ("v_w", "f32[L, KC, C]", std, each("attn.wv_dv.weight")),
        ("o_w", "f32[L, C, QC]", std, each("attn.wo_ud.weight")),
        (
            "out_gate_w",
            "f32[L, QC, C]",
            std,
            each("attn.gate_attn.weight"),
        ),
        (
            "rel_w",
            "f32[L, NH * REL, C]",
            std,
            each("attn.wr_du.weight"),
        ),
        (
            "rel_bank",
            "f32[L, REL, WINDOW]",
            std,
            each("attn.rel_logits_proj.proj"),
        ),
        (
            "sink_w",
            "f32[L, NH, C]",
            std,
            each("attn.attn_sink_proj.weight"),
        ),
        (
            "q_scale",
            "f32[L, NH, HS]",
            "ones",
            each("attn.q_l2_clip.scale"),
        ),
        (
            "rel_scale",
            "f32[L, NH, REL]",
            "ones",
            each("attn.rel_l2_clip.scale"),
        ),
        (
            "k_conv",
            "f32[LS, KC, 1, K]",
            std,
            sliding("attn.k_sconv.weight"),
        ),
        (
            "v_conv",
            "f32[LS, KC, 1, K]",
            std,
            sliding("attn.v_sconv.weight"),
        ),
        (
            "k_dyn_conv",
            "f32[LF, K, KC]",
            std,
            full("attn.k_sconv.static_w"),
        ),
        (
            "v_dyn_conv",
            "f32[LF, K, KC]",
            std,
            full("attn.v_sconv.static_w"),
        ),
        (
            "k_dyn_w",
            "f32[LF, NKV * K, C]",
            std,
            full("attn.k_sconv.weight_proj"),
        ),
        (
            "v_dyn_w",
            "f32[LF, NKV * K, C]",
            std,
            full("attn.v_sconv.weight_proj"),
        ),
        (
            "attn_conv",
            "f32[L, C, 1, K]",
            std,
            each("attn_sconv.weight"),
        ),
        ("mlp_conv", "f32[L, C, 1, K]", std, each("mlp_sconv.weight")),
        ("in_norm", "f32[LS, C]", "ones", sliding("attn_norm.weight")),
        (
            "q_in_norm",
            "f32[LF, C]",
            "ones",
            full("q_input_norm.weight"),
        ),
        (
            "k_in_norm",
            "f32[LF, C]",
            "ones",
            full("k_input_norm.weight"),
        ),
        (
            "v_in_norm",
            "f32[LF, C]",
            "ones",
            full("v_input_norm.weight"),
        ),
        ("mlp_norm", "f32[L, C]", "ones", each("mlp_norm.weight")),
        ("in_ask", "f32[LS - 1, C]", std, asks(false)),
        ("full_ask", "f32[LF, 3, C]", std, asks(true)),
        ("mlp_ask", "f32[L, C]", std, one("attn_res.mlp_queries.{}")),
        ("last_ask", "f32[C]", std, one("attn_res.output_query")),
        (
            "pass_ask",
            "f32[2 * LC, C]",
            std,
            one("middle_cycle_cross_pass_queries"),
        ),
        (
            "pass_kv_ask",
            "f32[2 * LC, C]",
            std,
            one("middle_cycle_cross_pass_kv_queries"),
        ),
    ];
    for [down, keep, gain, of] in [
        ["msg_q_down", "msg_q_keep", "msg_q_gain", "attn"],
        ["msg_k_down", "msg_k_keep", "msg_k_gain", "k"],
        ["msg_v_down", "msg_v_keep", "msg_v_gain", "v"],
        ["msg_mlp_down", "msg_mlp_keep", "msg_mlp_gain", "mlp"],
    ] {
        let tensor = |w: &str| core(&format!("controllers.{of}.{w}_weight"));
        all.push((down, "f32[LC, RG, 2 * C]", std, tensor("down")));
        all.push((keep, "f32[LC, C, RG]", "zeros", tensor("forget")));
        all.push((gain, "f32[LC, C, RG]", "zeros", tensor("gain")));
    }
    all.extend([
        ("router_w", "f32[L, E, C]", std, each("mlp.gate.weight")),
        ("router_bias", "f32[L, E]", "zeros", each("mlp.gate.bias")),
        (
            "outer_gate_up_w",
            "f32[L - LC, E, 2 * H, C]",
            std,
            outer("mlp.experts.w13_weight"),
        ),
        (
            "outer_down_w",
            "f32[L - LC, E, C, H]",
            std,
            outer("mlp.experts.w2_weight"),
        ),
        (
            "core_gate_up_w",
            "f32[LC, E, 2 * H, C]",
            std,
            core("mlp.experts.w13_weight"),
        ),
        (
            "core_down_w",
            "f32[LC, E, C, H]",
            std,
            core("mlp.experts.w2_weight"),
        ),
        ("last_norm", "f32[C]", "ones", one("norm.weight")),
        ("lm_head", "f32[V, C]", std, one("unembed.weight")),
    ]);
    all
}

fn write(c: &Config, o: &NewOptions) -> String {
    let w = WeightFiles::new(o.sharded);
    let lora = o.lora.as_ref();
    let adapters = lora.map_or(Vec::new(), adapted);
    let size = |name| match name {
        "C" => c.hidden,
        "QC" => c.heads * c.head,
        _ => c.kv_heads * c.head,
    };
    let sizes: u64 = adapters.iter().map(|a| size(a.2) + size(a.3)).sum();
    let (start, end) = (c.core.start, c.core.end);
    let mut s = comment(&format!(
        "The text model of an Inkling-2-Mini, written by `frugl new` from the model's \
         config.json: {} layers in blocks of {}, {} channels, {} query heads over {} key/value \
         heads of {} channels, {} experts of which each token picks {}, and a separate LM head \
         with softly capped logits. Layers {start} to {} run {} times with the same weights. \
         The last layer of each block has full attention and the others a sliding window of {} \
         tokens. {} params.{}",
        c.layers,
        c.block,
        c.hidden,
        c.heads,
        c.kv_heads,
        c.head,
        c.experts,
        c.top,
        end - 1,
        c.passes,
        c.window,
        grouped(c.params()),
        lora.map_or(String::new(), |l| l.adds(c.layers as u64 * sizes)),
    ));
    s += &usage(&o.file, &w, lora.is_some(), o.tune, "");
    s += &format!(
        "const V = {};  const U = {};   // rows of the embedding, and those that are tokens\n\
         const C = {};  const L = {};  const NH = {};  const HS = {};   // head_dim\n\
         const NKV = {};  const G = NH / NKV;  const QC = NH * HS;  const KC = NKV * HS;   // key/value heads, group size, query and key/value channels\n\
         const REL = {};  const WINDOW = {};   // channels that read the bank of distances, sliding_window_size\n\
         const FLOOR = {};   // log_scaling_n_floor\n\
         const K = {};   // tokens that a convolution reads\n\
         const BLOCK = {};  const LF = L / BLOCK;  const LS = L - LF;   // layers of a block, layers with full attention and with a window\n\
         const START = {start};  const END = {end};  const LC = END - START;  const RG = {};   // layers that run {} times, the rank of their message gates\n\
         const E = {};  const TOPK = {};  const H = {};   // experts, those of a token and their channels\n\
         const B = {};  const T = {};\n",
        c.vocab,
        c.tokens,
        c.hidden,
        c.layers,
        c.heads,
        c.head,
        c.kv_heads,
        c.rel,
        c.window,
        c.floor,
        c.kernel,
        c.block,
        c.gate_rank,
        c.passes,
        c.experts,
        c.top,
        c.mlp,
        o.batch,
        o.context,
    );
    if let Some(lora) = lora {
        s += &lora_consts(lora);
    }
    s += "\n";
    s += &adapted_block("Inkling2", &params(c), &adapters);

    let linear = |t: &str, x: &str| super::linear(lora, t, x);
    // Token t reads tokens t - K + 1 to t. The last weight is that of t.
    let back = |x: &str, by: u64| match by {
        0 => x.to_string(),
        _ => format!("shift({x}, {by}, axis = 1)"),
    };
    let fixed = (0..c.kernel).map(|by| format!("{} * w[:, 0, K - 1 - {by}]", back("x", by)));
    // Here the first weight is that of t.
    let made = (0..c.kernel).map(|by| {
        let x = back("x", by);
        format!("{x}.reshape(B, T, NKV, HS) * (w[{by}].reshape(NKV, HS) + d[:, :, :, :, {by}])")
    });
    s += &format!(
        r#"
// RMSNorm of the states that the queries read. All others have rms_norm_eps.
fn unit[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + 1e-6);
}}

fn rmsnorm[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e});
}}

// exp of numbers up to 0 alone, so small scores keep their digits.
fn sigmoid[..S](x: f32[..S]) -> f32[..S] {{
  return exp(min(x, 0.0)) / (1.0 + exp(-abs(x)));
}}

fn softcap[..S](x: f32[..S], most: f32) -> f32[..S] {{
  return tanh(x / most) * most;
}}

// Scales the vectors that are longer than `most` down to it.
fn clip[..N, D](x: f32[..N, D], most: f32) -> f32[..N, D] {{
  return x * min(most / (sqrt(sum(x * x, -1, keep)) + 1e-6), 1.0);
}}

// A causal convolution over time for each channel alone, plus its input.
fn conv[D](x: f32[B, T, D], w: f32[D, 1, K]) -> f32[B, T, D] {{
  return (x
          + {fixed}) * (1.0 / sqrt(K + 1));
}}

// The same with weights to which each token adds d for each head.
fn conv_dyn(x: f32[B, T, KC], w: f32[K, KC], d: f32[B, T, NKV * K]) -> f32[B, T, KC] {{
  let d = d.reshape(B, T, NKV, 1, K);
  let y = x.reshape(B, T, NKV, HS)
        + {made};
  return y.reshape(B, T, KC) * (1.0 / sqrt(2 * K + 1));
}}

// Learned queries q read the states s, N for each token.
fn ask[N, Q](s: f32[B, T, N, C], q: f32[Q, C]) -> f32[B, T, Q, C] {{
  let n = unit(s);
  return softmax((n @ q.T).permute(0, 1, 3, 2) * (1.0 / sqrt(C)), -1) @ n;
}}

fn with_state[N](s: f32[B, T, N, C], x: f32[B, T, C]) -> f32[B, T, N + 1, C] {{
  return concat(s, x.reshape(B, T, 1, C), axis = 2);
}}

// Mixes the message y into x.
fn told(x: f32[B, T, C], y: f32[B, T, C], down: f32[RG, 2 * C], keep: f32[C, RG], gain: f32[C, RG]) -> f32[B, T, C] {{
  let d = concat(rmsnorm(x), rmsnorm(y), axis = -1) @ down.T;
  return (1.0 - tanh(d @ keep.T)) * x + tanh(d @ gain.T) * y;
}}
"#,
        eps = c.eps,
        fixed = fixed.collect::<Vec<_>>().join("\n          + "),
        made = made.collect::<Vec<_>>().join("\n        + "),
    );
    if lora.is_some() {
        s += LORA_FN;
    }
    s += &format!(
        r#"
// The attention of layer l on the inputs of its queries, keys and values.
// Query head h reads key/value head h / G.
fn attention(m: Inkling2, l: int, hq: f32[B, T, C], hk: f32[B, T, C], hv: f32[B, T, C]) -> f32[B, T, C] {{
  let f = floor(l / BLOCK);   // the number of the block and of its layer with full attention
  let q = {q};
  var k = {k};
  var v = {v};
  var q = clip(q.reshape(B, T, NH, HS) * m.q_scale[l], {qk_clip:?});
  var r = clip((hq @ m.rel_w[l].T).reshape(B, T, NH, REL) * m.rel_scale[l], {rel_clip:?});
  if (l + 1) % BLOCK == 0 {{
    k = conv_dyn(k, m.k_dyn_conv[f], hk @ m.k_dyn_w[f].T);
    v = conv_dyn(v, m.v_dyn_conv[f], hv @ m.v_dyn_w[f].T);
    if T > FLOOR {{
      let sharp = 1.0 + {alpha:?} * log(max((arange(T) + 1.0) / FLOOR, 1.0)).reshape(T, 1, 1);
      q = q * sharp;
      r = r * sharp;
    }}
  }} else {{
    k = conv(k, m.k_conv[l - f]);
    v = conv(v, m.v_conv[l - f]);
  }}
  let q = q.reshape(B, T, NKV, G, HS).permute(0, 2, 3, 1, 4);
  let k = clip(k.reshape(B, T, NKV, HS), {qk_clip:?}).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let v = rmsnorm(v.reshape(B, T, NKV, HS)).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  // The bias of each distance, which is 0 from WINDOW on. Column j of `far`
  // has distance T - 1 - j. Cutting the rows with one column more at another
  // place gives key j of query i the distance i - j.
  let bank = concat(m.rel_bank[l].T, zeros(1, REL), axis = 0);
  let far = r @ bank[min(T - 1 - arange(T), 1.0 * WINDOW) as i32].T;
  let far = concat(far.permute(0, 2, 1, 3), zeros(B, NH, T, 1), axis = -1).reshape(B, NH, T * (T + 1));
  let bias = far[:, :, T - 1:T - 1 + T * T].reshape(B, NKV, G, T, T);
  var a = q @ k.T * (1.0 / sqrt(HS)) + bias;
  if (l + 1) % BLOCK == 0 {{
    a = causal_mask(a);
  }} else {{
    a = causal_mask(a, window = WINDOW);
  }}
  // The sink is one more key, whose value is 0.
  let sink = (hq @ m.sink_w[l].T).permute(0, 2, 1).reshape(B, NKV, G, T, 1);
  let p = softmax(concat(a, sink, axis = -1), -1)[:, :, :, :, 0:T];
  let y = (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, QC) * sigmoid(hq @ m.out_gate_w[l].T);
  return {o};
}}

// The experts w that each token picked. The rows of their first matrix are
// those of the gate and of the up projection in turn.
fn mix(h: f32[B, T, C], gate_up: f32[B, T, TOPK, 2 * H, C], down: f32[B, T, TOPK, C, H], w: f32[B, T, TOPK]) -> f32[B, T, C] {{
  let x = (h.reshape(B, T, 1, 1, C) @ gate_up.T).reshape(B, T, TOPK, H, 2);
  let g = x[:, :, :, :, 0];
  let y = softcap(g, {gate_cap:?}) * sigmoid(g) * softcap(x[:, :, :, :, 1], {up_cap:?});
  return sum((y.reshape(B, T, TOPK, 1, H) @ down.T).reshape(B, T, TOPK, C) * w.reshape(B, T, TOPK, 1), 2);
}}

// The bias of the router picks experts and does not weigh them.
fn experts(m: Inkling2, l: int, h: f32[B, T, C]) -> f32[B, T, C] {{
  let s = sigmoid(h @ m.router_w[l].T);
  let idx = topk(s + m.router_bias[l], TOPK).indices;
  let w = sum((idx.reshape(B, T, TOPK, 1) as f32 == arange(E)) as f32 * s.reshape(B, T, 1, E), -1);
  let w = w / (sum(w, -1, keep) + 1e-20) * {route:?};
  var y = zeros(B, T, C);
  if l < START {{
    y = mix(h, m.outer_gate_up_w[l][idx], m.outer_down_w[l][idx], w);
  }} else if l < END {{
    y = mix(h, m.core_gate_up_w[l - START][idx], m.core_down_w[l - START][idx], w);
  }} else {{
    y = mix(h, m.outer_gate_up_w[l - LC][idx], m.outer_down_w[l - LC][idx], w);
  }}
  return y;
}}

// A block from layer `from` on. `s` holds the states that the blocks before
// gave, the last of which is x. `prev` holds those of the core in the pass
// before, which only a pass above 0 reads.
fn block[N](m: Inkling2, x: f32[B, T, C], s: f32[B, T, N, C], prev: f32[B, T, LC / BLOCK, C], from: int, pass: int) -> f32[B, T, C] {{
  var x = x;
  for i in 0..BLOCK {{
    let l = from + i;
    let f = floor(l / BLOCK);
    var hq = x;
    var hk = x;
    var hv = x;
    if i == BLOCK - 1 {{
      let h = ask(with_state(s, x), m.full_ask[f]);
      hq = h[:, :, 0];
      hk = h[:, :, 1];
      hv = h[:, :, 2];
    }} else if l > 0 {{
      let q = m.in_ask[l - f - 1:l - f];
      if i == 0 {{ hq = ask(s, q)[:, :, 0]; }} else {{ hq = ask(with_state(s, x), q)[:, :, 0]; }}
      hk = hq;
      hv = hq;
    }}
    var msg = zeros(B, T, 4, C);
    if pass > 0 {{
      let j = l - START;
      let q = m.pass_ask[2 * j:2 * j + 2];
      msg = ask(prev, concat(q[0:1], m.pass_kv_ask[2 * j:2 * j + 2], q[1:2], axis = 0));
      hq = told(hq, msg[:, :, 0], m.msg_q_down[j], m.msg_q_keep[j], m.msg_q_gain[j]);
      hk = told(hk, msg[:, :, 1], m.msg_k_down[j], m.msg_k_keep[j], m.msg_k_gain[j]);
      hv = told(hv, msg[:, :, 2], m.msg_v_down[j], m.msg_v_keep[j], m.msg_v_gain[j]);
    }}
    if i == BLOCK - 1 {{
      hq = rmsnorm(hq) * m.q_in_norm[f];
      hk = rmsnorm(hk) * m.k_in_norm[f];
      hv = rmsnorm(hv) * m.v_in_norm[f];
    }} else {{
      hq = rmsnorm(hq) * m.in_norm[l - f];
      hk = rmsnorm(hk) * m.in_norm[l - f];
      hv = rmsnorm(hv) * m.in_norm[l - f];
    }}
    // The sum starts again in each block.
    var h = conv(attention(m, l, hq, hk, hv), m.attn_conv[l]);
    if i > 0 {{ h = x + h; }}
    var u = ask(with_state(s, h), m.mlp_ask[l:l + 1])[:, :, 0];
    if pass > 0 {{
      let j = l - START;
      u = told(u, msg[:, :, 3], m.msg_mlp_down[j], m.msg_mlp_keep[j], m.msg_mlp_gain[j]);
    }}
    x = h + conv(experts(m, l, rmsnorm(u) * m.mlp_norm[l]), m.mlp_conv[l]);
  }}
  return x;
}}

fn forward(m: Inkling2, idx: i32[B, T]) -> f32[B, T, U] {{
  let x = rmsnorm(m.wte[idx]) * m.embed_norm;
  let s = x.reshape(B, T, 1, C);
  let none = zeros(B, T, LC / BLOCK, C);
"#,
        q = linear("q", "hq"),
        k = linear("k", "hk"),
        v = linear("v", "hv"),
        o = linear("o", "y"),
        qk_clip = c.qk_clip,
        rel_clip = c.rel_clip,
        alpha = c.alpha,
        gate_cap = c.gate_cap,
        up_cap = c.up_cap,
        route = c.route,
    );
    for from in (0..start).step_by(c.block) {
        s += &format!("  let x = block(m, x, s, none, {from}, 0);\n  let s = with_state(s, x);\n");
    }
    s += "  // Each pass starts from x and s.\n";
    for pass in 0..c.passes {
        let mut from = ("x".to_string(), "s".to_string());
        let prev = match pass {
            0 => "none".to_string(),
            _ => format!("told{}", pass - 1),
        };
        let mut states = Vec::new();
        for l in c.core.clone().step_by(c.block) {
            let (x, s_) = (format!("x{pass}_{l}"), format!("s{pass}_{l}"));
            s += &format!(
                "  let {x} = block(m, {}, {}, {prev}, {l}, {pass});\n  \
                 let {s_} = with_state({}, {x});\n",
                from.0, from.1, from.1
            );
            states.push(format!("{x}.reshape(B, T, 1, C)"));
            from = (x, s_);
        }
        if pass + 1 < c.passes {
            let states = match &states[..] {
                [one] => one.clone(),
                all => format!("concat({}, axis = 2)", all.join(", ")),
            };
            s += &format!("  let told{pass} = {states};\n");
        } else {
            s += &format!("  let x = {};\n  let s = {};\n", from.0, from.1);
        }
    }
    for from in (end..c.layers).step_by(c.block) {
        s += &format!("  let x = block(m, x, s, none, {from}, 0);\n  let s = with_state(s, x);\n");
    }
    s += &format!(
        "  let y = ask(s, m.last_ask.reshape(1, C))[:, :, 0];\n  \
         return softcap(rmsnorm(y) * m.last_norm @ m.lm_head[0:U].T, {:?});\n}}\n",
        c.cap
    );
    let own = "wte, *_norm, *_w, *_bank, *_scale, *_conv, *_ask, msg_*, router_bias, lm_head";
    let frozen = lora.map(|_| (own.to_string(), None));
    let block = train_block("Inkling2", w.weights, frozen, o.tune, ["", ""]);
    s + &store_except(&block, lora, EXACT)
}

#[cfg(test)]
mod tests {
    use super::super::hf_program;
    use super::*;

    /// The config.json of thinkingmachines/Inkling-2-Mini without its vision
    /// model and with `more` first in the text model's.
    fn mini(more: &str) -> String {
        let local: Vec<String> = (0..24)
            .filter(|l| l % 6 != 5)
            .map(|l| l.to_string())
            .collect();
        format!(
            r#"{{"architectures": ["Inkling2LoopForConditionalGeneration"],
                "model_type": "inkling2_loop", "eos_token_id": 200006,
                "text_config": {{{more} "model_type": "inkling2_loop_text",
                    "model_max_length": 1048576, "hidden_size": 2304, "num_hidden_layers": 24,
                    "vocab_size": 201024, "num_attention_heads": 24, "num_key_value_heads": 8,
                    "head_dim": 128, "d_rel": 16, "rel_extent": 1024, "q_bias": false,
                    "o_bias": false, "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1,
                    "rms_norm_eps": 1e-06, "use_value_norm_no_gamma": true,
                    "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
                    "local_layer_ids": [{}], "sconv_kernel_size": 4,
                    "unpadded_vocab_size": 200058, "final_logit_softcapping": 30.0,
                    "swa_head_dim": 128, "swa_num_attention_heads": 24,
                    "swa_num_key_value_heads": 8, "sliding_window_size": 1024,
                    "n_layers_per_attn_res_block": 6, "attn_res_normalize_values": true,
                    "n_routed_experts": 128, "num_experts_per_tok": 8, "n_shared_experts": 0,
                    "intermediate_size": 1152, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0,
                    "route_scale": 8.0, "use_gate_bias": true,
                    "loop_config": {{"core_start": 6, "core_end": 18, "num_passes": 3,
                        "gate_rank": 64, "is_varloop": false}}}},
                "quantization_config": {{"quant_method": "modelopt", "quant_algo": "NVFP4"}}}}"#,
            local.join(", ")
        )
    }

    fn opts(lora: Option<&str>) -> NewOptions {
        NewOptions {
            batch: 1,
            context: 512,
            file: "model.frugl".into(),
            sharded: false,
            lora: lora.map(|l| Lora::new(8, Lora::targets(l).unwrap())),
            tune: crate::Tune::Text,
        }
    }

    /// The count is that of the published tensors, with a value for each
    /// code of an expert.
    #[test]
    fn the_mini_compiles_with_its_param_count() {
        let src = hf_program(mini("").as_bytes(), &opts(None)).unwrap();
        assert!(src.contains("26,070,385,152 params"), "{src}");
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", &src)));
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        assert_eq!(n, 26_070_385_152);
        // The defaults are those of the model.
        let ours = Json::parse(mini("").as_bytes()).unwrap();
        let ours = read(ours.get("text_config").unwrap()).unwrap();
        let none = read(&Json::Obj(Vec::new())).unwrap();
        assert_eq!(format!("{ours:?}"), format!("{none:?}"));
    }

    /// The program keeps its `except` for `--weights q4` later, and frugl does
    /// not warn of a line that it wrote itself.
    #[test]
    fn the_program_of_a_lora_has_no_warning_in_any_type() {
        use crate::Weights;
        for weights in [Weights::F16, Weights::F32, Weights::Bf16, Weights::Q4] {
            let mut o = opts(Some("q,k,v,o"));
            o.lora.as_mut().unwrap().weights = Some(weights);
            let src = hf_program(mini("").as_bytes(), &o).unwrap();
            let line = format!("store     {} for frozen except ", weights.dtype());
            assert!(src.contains(&line), "{src}");
            let m = frugl_front::compile(&src).unwrap();
            let warnings = frugl_front::render_all(&m.warnings, "new.frugl", &src);
            assert!(m.warnings.is_empty(), "{warnings}");
        }
    }

    #[test]
    fn refusals_name_the_field() {
        for (field, value, want) in [
            ("q_bias", "true", "`q_bias` is true"),
            ("use_gate_bias", "false", "`use_gate_bias` is false"),
            ("n_shared_experts", "1", "`n_shared_experts` is not 0"),
            ("rel_extent", "512", "`rel_extent` 512"),
            ("swa_head_dim", "64", "`swa_head_dim` 64"),
            ("num_key_value_heads", "5", "`num_attention_heads` 24"),
            ("num_experts_per_tok", "129", "`num_experts_per_tok` 129"),
            (
                "unpadded_vocab_size",
                "201025",
                "`unpadded_vocab_size` 201025",
            ),
            (
                "n_layers_per_attn_res_block",
                "5",
                "`n_layers_per_attn_res_block` 5",
            ),
            ("n_layers_per_attn_res_block", "4", "`layer_types`"),
            ("core_start", "7", "layers 7 to 18"),
            ("num_passes", "1", "`loop_config.num_passes` is 1"),
            ("is_varloop", "true", "`loop_config.is_varloop`"),
            ("quant_method", "\"fp8\"", "`quantization_config`"),
        ] {
            let text = mini("");
            let at = text.find(&format!("\"{field}\": ")).unwrap() + field.len() + 4;
            let end = at + text[at..].find([',', '}']).unwrap();
            let text = format!("{}{value}{}", &text[..at], &text[end..]);
            let e = hf_program(text.as_bytes(), &opts(None)).unwrap_err();
            assert!(e.contains(want), "{field}: {e}");
        }
        let text = mini(r#""scoring_func": "softmax","#);
        let e = hf_program(text.as_bytes(), &opts(None)).unwrap_err();
        assert!(e.contains("`scoring_func` is not sigmoid"), "{e}");
        let e = hf_program(mini("").as_bytes(), &opts(Some("all"))).unwrap_err();
        assert!(e.contains("--lora-targets q,k,v,o"), "{e}");
    }
}
