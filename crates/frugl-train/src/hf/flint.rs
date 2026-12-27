//! The program of a Flint, `FlintForCausalLM`, as transformers'
//! `modeling_flint.py` computes it.
//!
//! It differs from Qwen3-MoE in these ways, each written into the program.
//! The first layers have a dense MLP. Layers with a sliding window turn
//! RoPE and see the last `sliding_window` tokens. Layers with full attention
//! turn nothing. Each query head has a learned sink, one more score in its
//! softmax whose value is 0. The router scores each expert with a sigmoid
//! and a shared expert reads every token without a gate.

use super::gemma3::{count, flag, full_layers, positive};
use super::{LORA_FN, NewOptions, ROPE_FNS, WeightFiles, adapted_block, comment, grouped};
use super::{
    linear, list, lora_consts, readable_weights, refused, store_except, train_block, usage,
};
use crate::Weights;
use crate::json::Json;
use crate::quantized::{self, Reads};

/// The `max_position_embeddings` of a config that has none.
pub(super) const POSITIONS: u64 = 262_144;

/// The params that q8 and q4 leave alone. transformers keeps them in f32
/// even in a model of bf16.
const EXACT: &str = "router_w, sinks";

/// Whether `config` is the config of a Flint.
pub(super) fn is_flint(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str) == Some("flint")
}

/// What the program needs from a config.
#[derive(Debug)]
struct Config {
    vocab: u64,
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    head: u64,
    /// The first layers, which have a dense MLP, and its channels.
    dense: usize,
    mlp: u64,
    experts: u64,
    top: u64,
    /// The channels of an expert and of the shared one.
    expert: u64,
    shared: u64,
    /// Whether the scores of a token's experts are scaled to a sum of 1.
    norm: bool,
    /// Whether each layer has full attention, without RoPE, rather than a
    /// sliding window.
    full: Vec<bool>,
    window: u64,
    theta: f64,
    eps: f64,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    let c = read(config)?;
    let mut targets = o.lora.iter().flat_map(|l| &l.targets);
    if let Some(t) = targets.find(|t| super::EXPERT.contains(t)) {
        return Err(format!(
            "frugl has no LoRA on `{t}` of a Flint. Write --lora-targets q,k,v,o"
        ));
    }
    Ok(write(&c, o))
}

/// Reads `config` as transformers' `FlintConfig` does, with its defaults for
/// the fields that a config leaves out.
fn read(j: &Json) -> Result<Config, String> {
    // MLX names the experts of a mixture in another way.
    readable_weights(j, |v| quantized::known(Reads::Floats, v))?;
    let layers = count(j, "num_hidden_layers", 49)?;
    let (heads, kv_heads) = (
        count(j, "num_attention_heads", 32)?,
        count(j, "num_key_value_heads", 4)?,
    );
    if !heads.is_multiple_of(kv_heads) {
        return Err(format!(
            "`num_attention_heads` {heads} is not a multiple of `num_key_value_heads` {kv_heads}"
        ));
    }
    let head = count(j, "head_dim", 128)?;
    if !head.is_multiple_of(2) {
        return Err(format!(
            "`head_dim` is {head}. RoPE turns pairs of channels, so it needs an even number"
        ));
    }
    for (field, want) in [
        ("attention_bias", false),
        ("output_router_logits", false),
        ("tie_word_embeddings", false),
        ("use_sliding_window", true),
    ] {
        if flag(j, field, want)? != want {
            return Err(refused(field, &format!("is {}", !want)));
        }
    }
    for (field, want) in [
        ("hidden_act", "silu"),
        ("router_score_function", "sigmoid"),
        ("softmax_type", "learnable"),
    ] {
        if j.get(field).is_some_and(|v| v.as_str() != Some(want)) {
            return Err(refused(field, &format!("is not {want}")));
        }
    }
    if (j.get("attention_dropout")).is_some_and(|p| p.as_f64() != Some(0.0)) {
        return Err(refused("attention_dropout", "is not 0"));
    }
    if count(j, "decoder_sparse_step", 1)? != 1 {
        return Err(refused("decoder_sparse_step", "is not 1"));
    }

    let rope = j.get("rope_parameters").filter(|r| **r != Json::Null);
    if j.get("rope_scaling").is_some_and(|s| *s != Json::Null) {
        return Err(refused("rope_scaling", "is set"));
    }
    if let Some(Json::Obj(r)) = rope
        && let Some((k, _)) = r.iter().find(|m| matches!(m.1, Json::Obj(_)))
    {
        return Err(refused(
            &format!("rope_parameters.{k}"),
            "gives RoPE for some layers",
        ));
    }
    if let Some(kind) = rope.and_then(|r| r.get("rope_type").or_else(|| r.get("type")))
        && kind.as_str() != Some("default")
    {
        return Err(refused("rope_parameters.rope_type", "is not default"));
    }
    let theta = match rope {
        Some(r) if r.get("rope_theta").is_some() => {
            positive(r, "rope_parameters.", "rope_theta", 0.0)?
        }
        _ => positive(j, "", "rope_theta", 10_000.0)?,
    };

    let full = full_layers(j, layers, "sliding_attention")?.unwrap_or_else(|| {
        let full = |l| l < 2 || l % 4 == 1 || l == layers - 1;
        (0..layers).map(full).collect()
    });
    let numbers = |layers: &mut dyn Iterator<Item = usize>| {
        Json::Arr(layers.map(|l| Json::Num(l.to_string())).collect())
    };
    // The published config repeats the layers with full attention here.
    let still = numbers(&mut (0..full.len()).filter(|&l| full[l]));
    if j.get("no_rope_layer_indices").is_some_and(|l| *l != still) {
        return Err(refused(
            "no_rope_layer_indices",
            "does not name the layers with full attention in `layer_types`",
        ));
    }
    let dense = match j.get("mlp_only_layers").filter(|l| **l != Json::Null) {
        None => 2,
        Some(Json::Arr(l))
            if !l.is_empty() && Json::Arr(l.clone()) == numbers(&mut (0..l.len())) =>
        {
            l.len()
        }
        Some(_) => return Err(refused("mlp_only_layers", "does not name the first layers")),
    };
    if dense as u64 >= layers {
        return Err(refused("mlp_only_layers", "leaves no layer with experts"));
    }
    let (experts, top) = (
        count(j, "num_experts", 256)?,
        count(j, "num_experts_per_tok", 6)?,
    );
    if top > experts {
        return Err(format!(
            "`num_experts_per_tok` {top} is more than `num_experts` {experts}"
        ));
    }
    Ok(Config {
        vocab: count(j, "vocab_size", 150_144)?,
        hidden: count(j, "hidden_size", 2048)?,
        heads,
        kv_heads,
        head,
        dense,
        mlp: count(j, "intermediate_size", 6144)?,
        experts,
        top,
        expert: count(j, "moe_intermediate_size", 512)?,
        shared: count(j, "shared_expert_intermediate_size", 1024)?,
        norm: flag(j, "norm_topk_prob", true)?,
        full,
        window: count(j, "sliding_window", 513)?,
        theta,
        eps: positive(j, "", "rms_norm_eps", 1e-6)?,
    })
}

impl Config {
    fn params(&self) -> u64 {
        let (c, layers) = (self.hidden, self.full.len() as u64);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let attention = 2 * c * (qc + kc) + 2 * self.head + self.heads;
        let moe = self.experts * (3 * self.expert * c + c) + 3 * self.shared * c;
        2 * self.vocab * c
            + c
            + layers * (attention + 2 * c)
            + self.dense as u64 * 3 * self.mlp * c
            + (layers - self.dense as u64) * moe
    }
}

fn write(c: &Config, o: &NewOptions) -> String {
    let w = WeightFiles::new(o.sharded);
    let lora = o.lora.as_ref();
    let layers = c.full.len();
    let full = c.full.iter().filter(|&&f| f).count();
    let adapters: Vec<_> = (super::LINEAR.into_iter())
        .filter(|l| lora.is_some_and(|lora| lora.adapts(l.0)))
        .map(|(t, i, o)| (t, "L", i, o))
        .collect();
    let size = |name| match name {
        "C" => c.hidden,
        "QC" => c.heads * c.head,
        _ => c.kv_heads * c.head,
    };
    let sizes: u64 = adapters.iter().map(|a| size(a.2) + size(a.3)).sum();
    let mut s = comment(&format!(
        "A Flint, written by `frugl new` from the model's config.json: {layers} layers, {} \
         channels, {} query heads over {} key/value heads of {} channels, each query head with \
         a learned sink, RMSNorm and a separate LM head. The first {} layers have a SwiGLU MLP. \
         The others have {} experts of which each token picks {}, and one that every token \
         shares. {} layers have RoPE with base {} and a sliding window of {} tokens. {full} \
         layers have full attention without RoPE. {} params.{}",
        c.hidden,
        c.heads,
        c.kv_heads,
        c.head,
        c.dense,
        c.experts,
        c.top,
        layers - full,
        c.theta,
        c.window,
        grouped(c.params()),
        lora.map_or(String::new(), |l| l.adds(layers as u64 * sizes)),
    ));
    s += &usage(&o.file, &w, lora.is_some(), o.tune, "");
    s += &format!(
        "const V = {};\n\
         const C = {};  const L = {layers};  const NH = {};  const HS = {};  const R = HS / 2;   // head_dim\n\
         const NKV = {};  const G = NH / NKV;  const QC = NH * HS;  const KC = NKV * HS;   // key/value heads, group size, query and key/value channels\n\
         const LD = {};  const H = {};   // the layers with a dense MLP and its channels\n\
         const LE = L - LD;  const E = {};  const TOPK = {};  const EH = {};  const SH = {};   // the layers with experts, their number, those of a token, their channels and those of the shared one\n\
         const THETA = {:?};   // rope_theta, for the layers with a sliding window\n\
         const WINDOW = {};   // sliding_window\n\
         const B = {};  const T = {};\n",
        c.vocab,
        c.hidden,
        c.heads,
        c.head,
        c.kv_heads,
        c.dense,
        c.mlp,
        c.experts,
        c.top,
        c.expert,
        c.shared,
        c.theta,
        c.window,
        o.batch,
        o.context
    );
    if let Some(lora) = lora {
        s += &lora_consts(lora);
    }
    s += "\n";
    s += &adapted_block("Flint", &params(c), &adapters);
    let norm = match c.norm {
        true => "\n  let w = w / sum(w, -1, keep);                       // norm_topk_prob",
        false => "",
    };
    s += &format!(
        r#"
fn rmsnorm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e}) * w;
}}

// exp of numbers up to 0 alone, so small scores keep their digits.
fn sigmoid[..S](x: f32[..S]) -> f32[..S] {{
  return exp(min(x, 0.0)) / (1.0 + exp(-abs(x)));
}}

fn silu[..S](x: f32[..S]) -> f32[..S] {{
  return x * sigmoid(x);
}}

// RoPE: the pair (x[i], x[i+R]) of a head turns by the angle
// pos * THETA^(-i/R).{ROPE_FNS}
// The queries and keys of layer l. Query head h reads key/value head h / G,
// so the keys and values keep an axis of size 1 where the queries have
// their group.
fn queries(m: Flint, h: f32[B, T, C], l: int) -> f32[B, NKV, G, T, HS] {{
  return rmsnorm(({q}).reshape(B, T, NKV, G, HS), m.q_norm[l]).permute(0, 2, 3, 1, 4);
}}

fn keys(m: Flint, h: f32[B, T, C], l: int) -> f32[B, NKV, 1, T, HS] {{
  return rmsnorm(({k}).reshape(B, T, NKV, 1, HS), m.k_norm[l]).permute(0, 2, 3, 1, 4);
}}

// The attention of layer l after the products s of its queries and keys.
// Each query sees the last `window` tokens up to its own. The sink of its
// head is one more key, whose value is 0.
fn attend(m: Flint, h: f32[B, T, C], l: int, s: f32[B, NKV, G, T, T], window: int) -> f32[B, T, C] {{
  let v = ({v}).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let s = causal_mask(s * (1.0 / sqrt(HS)), window = window);
  let sink = zeros(B, NKV, G, T, 1) + m.sinks[l].reshape(NKV, G, 1, 1);
  let p = softmax(concat(s, sink, axis = -1), -1)[:, :, :, :, 0:T];
  let a = (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, QC);
  return {o};
}}

fn sliding(m: Flint, x: f32[B, T, C], l: int, ct: f32[T, R], st: f32[T, R]) -> f32[B, T, C] {{
  let h = rmsnorm(x, m.attn_norm[l]);
  let q = queries(m, h, l);
  let k = keys(m, h, l);
  let s = rope_lo(q, ct, st) @ rope_lo(k, ct, st).T
        + rope_hi(q, ct, st) @ rope_hi(k, ct, st).T;
  return x + attend(m, h, l, s, WINDOW);
}}

fn full(m: Flint, x: f32[B, T, C], l: int) -> f32[B, T, C] {{
  let h = rmsnorm(x, m.attn_norm[l]);
  return x + attend(m, h, l, queries(m, h, l) @ keys(m, h, l).T, T);
}}

fn mlp(m: Flint, x: f32[B, T, C], l: int) -> f32[B, T, C] {{
  let h = rmsnorm(x, m.mlp_norm[l]);
  return x + (silu(h @ m.gate_w[l].T) * (h @ m.up_w[l].T)) @ m.down_w[l].T;
}}

// Mixture of experts number i, that of layer LD + i. The token goes through
// the TOPK experts with the highest scores and the shared one.
fn experts(m: Flint, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let h = rmsnorm(x, m.mlp_norm[LD + i]);
  let p = sigmoid(h @ m.router_w[i].T);                // [B,T,E]
  let idx = topk(p, TOPK).indices;                     // [B,T,TOPK]
  let w = sum((idx.reshape(B, T, TOPK, 1) as f32 == arange(E)) as f32 * p.reshape(B, T, 1, E), -1);{norm}
  let y = h.reshape(B, T, 1, 1, C);
  let y = (silu(y @ m.expert_gate_w[i][idx].T) * (y @ m.expert_up_w[i][idx].T)) @ m.expert_down_w[i][idx].T;
  let shared = (silu(h @ m.shared_gate_w[i].T) * (h @ m.shared_up_w[i].T)) @ m.shared_down_w[i].T;
  return x + sum(y.reshape(B, T, TOPK, C) * w.reshape(B, T, TOPK, 1), 2) + shared;
}}
"#,
        eps = c.eps,
        q = linear(lora, "q", "h"),
        k = linear(lora, "k", "h"),
        v = linear(lora, "v", "h"),
        o = linear(lora, "o", "a"),
    );
    if lora.is_some() {
        s += LORA_FN;
    }
    s += "
fn forward(m: Flint, idx: i32[B, T]) -> f32[B, T, V] {
  let angle = arange(T).reshape(T, 1) * exp(arange(R) * (-log(THETA) / R));   // [T, R]
  let ct = cos(angle);
  let st = sin(angle);
  var x = m.wte[idx];
";
    // One loop for each run of layers of the same kind.
    let kind: Vec<_> = (0..layers).map(|l| (c.full[l], l < c.dense)).collect();
    let mut l = 0;
    for run in kind.chunk_by(|a, b| a == b) {
        let end = l + run.len();
        let x = match run[0].0 {
            true => "full(m, x, l)",
            false => "sliding(m, x, l, ct, st)",
        };
        let x = match run[0].1 {
            true => format!("mlp(m, {x}, l)"),
            false => format!("experts(m, {x}, l - LD)"),
        };
        s += &format!("  for l in {l}..{end} {{ x = {x}; }}\n");
        l = end;
    }
    s += "  return rmsnorm(x, m.norm_w) @ m.lm_head.T;\n}\n";
    let frozen = lora.map(|_| ("wte, *_norm, *_w, sinks, lm_head".into(), Weights::Bf16));
    let block = train_block("Flint", w.weights, frozen, o.tune, ["", ""]);
    s + &store_except(&block, lora, EXACT)
}

/// The params, each with its type, how it starts and its tensor.
fn params(c: &Config) -> Vec<(&'static str, &'static str, &'static str, String)> {
    let std = "normal(0.02)";
    let at = |layers: String, w: &str| format!("\"model.layers.{{{layers}}}.{w}\"");
    let each = |w: &str| at(String::new(), &format!("{w}.weight"));
    let dense = |w: &str| at(list(0..c.dense), &format!("mlp.{w}_proj.weight"));
    let moe = |w: &str| at(list(c.dense..c.full.len()), &format!("mlp.{w}.weight"));
    vec![
        (
            "wte",
            "f32[V, C]",
            std,
            "\"model.embed_tokens.weight\"".into(),
        ),
        ("attn_norm", "f32[L, C]", "ones", each("input_layernorm")),
        ("q_w", "f32[L, QC, C]", std, each("self_attn.q_proj")),
        ("k_w", "f32[L, KC, C]", std, each("self_attn.k_proj")),
        ("v_w", "f32[L, KC, C]", std, each("self_attn.v_proj")),
        ("o_w", "f32[L, C, QC]", std, each("self_attn.o_proj")),
        ("q_norm", "f32[L, HS]", "ones", each("self_attn.q_norm")),
        ("k_norm", "f32[L, HS]", "ones", each("self_attn.k_norm")),
        (
            "sinks",
            "f32[L, NH]",
            std,
            at(String::new(), "self_attn.softmax_offset"),
        ),
        (
            "mlp_norm",
            "f32[L, C]",
            "ones",
            each("post_attention_layernorm"),
        ),
        ("gate_w", "f32[LD, H, C]", std, dense("gate")),
        ("up_w", "f32[LD, H, C]", std, dense("up")),
        ("down_w", "f32[LD, C, H]", std, dense("down")),
        ("router_w", "f32[LE, E, C]", std, moe("gate")),
        (
            "expert_gate_w",
            "f32[LE, E, EH, C]",
            std,
            moe("experts.{}.gate_proj"),
        ),
        (
            "expert_up_w",
            "f32[LE, E, EH, C]",
            std,
            moe("experts.{}.up_proj"),
        ),
        (
            "expert_down_w",
            "f32[LE, E, C, EH]",
            std,
            moe("experts.{}.down_proj"),
        ),
        (
            "shared_gate_w",
            "f32[LE, SH, C]",
            std,
            moe("shared_expert.gate_proj"),
        ),
        (
            "shared_up_w",
            "f32[LE, SH, C]",
            std,
            moe("shared_expert.up_proj"),
        ),
        (
            "shared_down_w",
            "f32[LE, C, SH]",
            std,
            moe("shared_expert.down_proj"),
        ),
        ("norm_w", "f32[C]", "ones", "\"model.norm.weight\"".into()),
        ("lm_head", "f32[V, C]", std, "\"lm_head.weight\"".into()),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{hf_knows, hf_program};
    use super::*;

    /// The config.json of RecursiveSI/flint-v1.1 with `more` first.
    fn flint(more: &str) -> String {
        let full = |l: &usize| *l < 2 || l % 4 == 1 || *l == 48;
        let types: Vec<&str> = (0..49)
            .map(|l| match full(&l) {
                true => r#""full_attention""#,
                false => r#""sliding_attention""#,
            })
            .collect();
        let still: Vec<String> = (0..49).filter(full).map(|l| l.to_string()).collect();
        format!(
            r#"{{{more} "architectures": ["FlintForCausalLM"], "model_type": "flint",
                "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 150000,
                "decoder_sparse_step": 1, "eos_token_id": [150001, 150003, 150005, 150018],
                "head_dim": 128, "hidden_act": "silu", "hidden_size": 2048,
                "intermediate_size": 6144, "layer_types": [{}],
                "max_position_embeddings": 262144, "mlp_only_layers": [0, 1],
                "moe_intermediate_size": 512, "norm_topk_prob": true, "num_attention_heads": 32,
                "num_experts": 256, "num_experts_per_tok": 6, "num_hidden_layers": 49,
                "num_key_value_heads": 4, "no_rope_layer_indices": [{}],
                "rms_norm_eps": 1e-06, "rope_theta": 10000.0,
                "router_score_function": "sigmoid", "shared_expert_intermediate_size": 1024,
                "sliding_window": 513, "softmax_type": "learnable",
                "tie_word_embeddings": false, "use_sliding_window": true,
                "vocab_size": 150144}}"#,
            types.join(", "),
            still.join(", ")
        )
    }

    fn opts(lora: Option<&str>) -> NewOptions {
        NewOptions {
            batch: 1,
            context: 1024,
            file: "model.frugl".into(),
            sharded: true,
            lora: lora.map(|l| super::super::Lora::new(8, super::super::Lora::targets(l).unwrap())),
            tune: crate::Tune::Text,
        }
    }

    /// The count is that of the published tensors.
    #[test]
    fn flint_compiles_with_its_param_count() {
        let src = hf_program(flint("").as_bytes(), &opts(None)).unwrap();
        assert!(src.contains("39,785,287,456 params"), "{src}");
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", &src)));
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        assert_eq!(n, 39_785_287_456);
        assert!(hf_knows(flint("").as_bytes()));
        // The defaults are those of the model.
        let ours = read(&Json::parse(flint("").as_bytes()).unwrap()).unwrap();
        let none = read(&Json::Obj(Vec::new())).unwrap();
        assert_eq!(format!("{ours:?}"), format!("{none:?}"));
        // transformers saves the base of RoPE in an object.
        let rope = r#""rope_parameters": {"rope_type": "default", "rope_theta": 5e5},"#;
        let c = read(&Json::parse(flint(rope).as_bytes()).unwrap()).unwrap();
        assert_eq!(c.theta, 5e5);
        // RecursiveSI publishes the same tensors in NVFP4 too.
        let packed = r#""quantization_config": {"quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4", "kv_cache_quant_algo": null, "group_size": 16,
            "exclude_modules": ["model.embed_tokens", "*.mlp.gate"]},"#;
        assert_eq!(
            hf_program(flint(packed).as_bytes(), &opts(None)).unwrap(),
            src
        );
    }

    #[test]
    fn what_the_program_cannot_compute_is_refused() {
        for (field, value, want) in [
            ("attention_bias", "true", "`attention_bias` is true"),
            ("attention_dropout", "0.1", "`attention_dropout` is not 0"),
            ("decoder_sparse_step", "2", "`decoder_sparse_step` is not 1"),
            ("head_dim", "127", "`head_dim` is 127"),
            ("hidden_act", "\"gelu\"", "`hidden_act` is not silu"),
            (
                "layer_types",
                "[\"full_attention\"]",
                "`layer_types` does not name the 49",
            ),
            (
                "mlp_only_layers",
                "[0, 2]",
                "`mlp_only_layers` does not name the first",
            ),
            (
                "mlp_only_layers",
                "[]",
                "`mlp_only_layers` does not name the first",
            ),
            ("num_experts_per_tok", "257", "`num_experts_per_tok` 257"),
            ("num_key_value_heads", "5", "`num_attention_heads` 32"),
            ("no_rope_layer_indices", "[0, 1]", "`no_rope_layer_indices`"),
            (
                "output_router_logits",
                "true",
                "`output_router_logits` is true",
            ),
            (
                "router_score_function",
                "\"softmax\"",
                "`router_score_function` is not sigmoid",
            ),
            (
                "softmax_type",
                "\"plain\"",
                "`softmax_type` is not learnable",
            ),
            (
                "tie_word_embeddings",
                "true",
                "`tie_word_embeddings` is true",
            ),
            (
                "use_sliding_window",
                "false",
                "`use_sliding_window` is false",
            ),
            ("rope_scaling", "{\"factor\": 2}", "`rope_scaling` is set"),
            (
                "rope_parameters",
                "{\"rope_type\": \"yarn\"}",
                "`rope_parameters.rope_type`",
            ),
            (
                "rope_parameters",
                "{\"type\": \"linear\", \"factor\": 2.0}",
                "`rope_parameters.rope_type`",
            ),
            (
                "rope_parameters",
                r#"{"sliding_attention": {"rope_type": "yarn"}}"#,
                "`rope_parameters.sliding_attention` gives RoPE for some layers",
            ),
            (
                "quantization_config",
                r#"{"group_size": 64, "bits": 4, "mode": "affine"}"#,
                "`quantization_config` is set: the weights are quantized as affine",
            ),
        ] {
            let Json::Obj(mut c) = Json::parse(flint("").as_bytes()).unwrap() else {
                unreachable!()
            };
            c.retain(|(name, _)| name != field);
            c.push((field.into(), Json::parse(value.as_bytes()).unwrap()));
            let e = hf_program(Json::Obj(c).tojson().as_bytes(), &opts(None)).unwrap_err();
            assert!(e.contains(want), "{field}: {e}");
        }
        let e = hf_program(flint("").as_bytes(), &opts(Some("all"))).unwrap_err();
        assert!(e.contains("--lora-targets q,k,v,o"), "{e}");
    }
}
