//! The program of a mixture of experts as DeepSeek builds them: the first layers have a
//! plain MLP, a sigmoid scores the experts of the others, a bias steers only which ones
//! a token goes through and shared experts read every token. `MiniCPM5MoEForCausalLM` is
//! one, with a gate on the output of the attention. The other parts are a Llama's.

use super::gemma3::{count, flag, positive};
use super::{
    Config, EXPERT, LORA_FN, NewOptions, WeightFiles, attention_fns, comment, grouped, linear,
    list, lora_consts, refused, train_block, usage,
};
use crate::json::Json;

/// What such a mixture adds to a [`Config`], whose `mlp` is that of an expert.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Mixture {
    /// `n_routed_experts` and `num_experts_per_tok`.
    experts: u64,
    top: u64,
    /// The first layers, which have no experts and an MLP of `dense_mlp` channels.
    dense: u64,
    dense_mlp: u64,
    /// The channels of all shared experts, which are one MLP.
    shared: u64,
    /// `routed_scaling_factor`.
    scale: f64,
}

pub(super) fn read(j: &Json, layers: u64) -> Result<Mixture, String> {
    for name in ["n_group", "topk_group"] {
        if count(j, name, 1)? != 1 {
            return Err(refused(name, "is not 1"));
        }
    }
    for (name, want) in [
        ("norm_topk_prob", true),
        ("use_gated_attention", true),
        ("tie_word_embeddings", false),
    ] {
        if flag(j, name, want)? != want {
            return Err(refused(name, &format!("is not {want}")));
        }
    }
    if j.get("mlp_layer_types").is_some_and(|t| *t != Json::Null) {
        return Err(refused("mlp_layer_types", "is set"));
    }
    let dense = count(j, "first_k_dense_replace", 1)?;
    if dense >= layers {
        return Err(refused(
            "first_k_dense_replace",
            "leaves no layer with experts",
        ));
    }
    let (experts, top) = (
        count(j, "n_routed_experts", 160)?,
        count(j, "num_experts_per_tok", 16)?,
    );
    if top > experts {
        return Err(refused(
            "num_experts_per_tok",
            "is above `n_routed_experts`",
        ));
    }
    let shared = count(j, "n_shared_experts", 1)? * count(j, "moe_intermediate_size", 512)?;
    Ok(Mixture {
        experts,
        top,
        dense,
        dense_mlp: count(j, "intermediate_size", 8192)?,
        shared,
        scale: positive(j, "", "routed_scaling_factor", 3.66)?,
    })
}

pub(super) fn program(c: &Config, x: &Mixture, o: &NewOptions) -> Result<String, String> {
    let (lora, name, m) = (o.lora.as_ref(), c.arch.hf_name(), c.arch.model_name());
    if let Some(t) = EXPERT.iter().find(|t| lora.is_some_and(|l| l.adapts(t))) {
        return Err(format!(
            "frugl has no LoRA on `{t}` in the experts of a {name}. Write --lora-targets q,k,v,o"
        ));
    }
    if c.llama3.is_some() || c.yarn.is_some() {
        return Err(refused("rope_scaling", "is set"));
    }
    let (v, h, l, dense) = (c.vocab, c.hidden, c.layers, x.dense);
    let (heads, kv_heads, hs, theta) = (c.heads, c.kv_heads, c.head, c.theta);
    let (experts, top, shared, scale) = (x.experts, x.top, x.shared, x.scale);
    let (mlp, dense_mlp, eps) = (c.mlp, x.dense_mlp, c.eps);
    let (qc, kc) = (heads * hs, kv_heads * hs);
    let each = experts * (3 * mlp * h + h + 1) + 3 * shared * h;
    let layers = l * (2 * h + 3 * qc * h + 2 * kc * h) + dense * 3 * dense_mlp * h;
    let params = grouped(2 * v * h + h + layers + (l - dense) * each);
    // The linear layers that LoRA adapts.
    let sizes = [
        ("q", "C", "2 * QC"),
        ("k", "C", "KC"),
        ("v", "C", "KC"),
        ("o", "QC", "C"),
    ];
    let (mut adapters, mut added) = (String::new(), 0);
    for (t, i, out) in sizes
        .into_iter()
        .filter(|s| lora.is_some_and(|l| l.adapts(s.0)))
    {
        adapters += &format!("  param {t}_lora_a: f32[L, RANK, {i}] = normal(0.02);\n");
        adapters += &format!("  param {t}_lora_b: f32[L, {out}, RANK] = zeros;\n");
        added += l * match t {
            "q" => h + 2 * qc,
            "o" => h + qc,
            _ => h + kc,
        };
    }
    let w = WeightFiles::new(o.sharded);
    let note = lora.map_or(String::new(), |l| l.adds(added));
    let doc = comment(&format!(
        "A {name} model, written by `frugl new` from the model's config.json: {l} layers, {h} \
         channels, {heads} query heads over {kv_heads} key/value heads, a gate on what attention \
         gives, RMSNorm and RoPE with base {theta}. The first {dense} have a SwiGLU MLP. The \
         others have a mixture of {experts} SwiGLU experts of which each token goes through {top} \
         and one that every token goes through. {params} params.{note}"
    ));
    let usage = usage(&o.file, &w, lora.is_some(), o.tune, "");
    let (rest, b, t) = (list(dense as usize..l as usize), o.batch, o.context);
    let (consts, lora_fn) = lora.map_or(Default::default(), |l| (lora_consts(l), LORA_FN));
    let rope = attention_fns("(1.0 / sqrt(HS))", false);
    let [q, k, value] = ["q", "k", "v"].map(|t| linear(lora, t, "h"));
    let out = linear(lora, "o", "a");
    let frozen = lora.map(|l| ("wte, *_norm, *_w, router_bias, lm_head".into(), l.weights));
    let train = train_block(m, w.weights, frozen, o.tune, ["", ""]);
    Ok(format!(
        r#"{doc}{usage}const V = {v};
const C = {h};  const L = {l};  const NH = {heads};  const HS = {hs};  const R = HS / 2;
const NKV = {kv_heads};  const G = NH / NKV;  const KC = NKV * HS;   // key/value heads, group size, key/value channels
const QC = NH * HS;   // query channels
const DENSE = {dense};  const DH = {dense_mlp};   // the first layers, without experts, and the channels inside their MLP
const E = {experts};  const TOPK = {top};   // experts of a layer and those a token goes through
const H = {mlp};  const SH = {shared};   // channels inside an expert and inside the shared one
const SCALE = {scale:?};   // routed_scaling_factor
const THETA = {theta:?};   // rope_theta
const B = {b};  const T = {t};
{consts}
model {m} {{
  param wte: f32[V, C] = normal(0.02) from "model.embed_tokens.weight";
  param attn_norm: f32[L, C] = ones from "model.layers.{{}}.input_layernorm.weight";
  param q_w: f32[L, 2 * QC, C] = normal(0.02) from "model.layers.{{}}.self_attn.q_proj.weight";
  param k_w: f32[L, KC, C] = normal(0.02) from "model.layers.{{}}.self_attn.k_proj.weight";
  param v_w: f32[L, KC, C] = normal(0.02) from "model.layers.{{}}.self_attn.v_proj.weight";
  param o_w: f32[L, C, QC] = normal(0.02) from "model.layers.{{}}.self_attn.o_proj.weight";
  param mlp_norm: f32[L, C] = ones from "model.layers.{{}}.post_attention_layernorm.weight";
  param dense_gate_w: f32[DENSE, DH, C] = normal(0.02) from "model.layers.{{0..{dense}}}.mlp.gate_proj.weight";
  param dense_up_w: f32[DENSE, DH, C] = normal(0.02) from "model.layers.{{0..{dense}}}.mlp.up_proj.weight";
  param dense_down_w: f32[DENSE, C, DH] = normal(0.02) from "model.layers.{{0..{dense}}}.mlp.down_proj.weight";
  param router_w: f32[L - DENSE, E, C] = normal(0.02) from "model.layers.{{{rest}}}.mlp.gate.weight";
  param router_bias: f32[L - DENSE, E] = zeros from "model.layers.{{{rest}}}.mlp.gate.e_score_correction_bias";
  param gate_w: f32[L - DENSE, E, H, C] = normal(0.02) from "model.layers.{{{rest}}}.mlp.experts.{{}}.gate_proj.weight";
  param up_w: f32[L - DENSE, E, H, C] = normal(0.02) from "model.layers.{{{rest}}}.mlp.experts.{{}}.up_proj.weight";
  param down_w: f32[L - DENSE, E, C, H] = normal(0.02) from "model.layers.{{{rest}}}.mlp.experts.{{}}.down_proj.weight";
  param shared_gate_w: f32[L - DENSE, SH, C] = normal(0.02) from "model.layers.{{{rest}}}.mlp.shared_experts.gate_proj.weight";
  param shared_up_w: f32[L - DENSE, SH, C] = normal(0.02) from "model.layers.{{{rest}}}.mlp.shared_experts.up_proj.weight";
  param shared_down_w: f32[L - DENSE, C, SH] = normal(0.02) from "model.layers.{{{rest}}}.mlp.shared_experts.down_proj.weight";
  param norm_w: f32[C] = ones from "model.norm.weight";
  param lm_head: f32[V, C] = normal(0.02) from "lm_head.weight";
{adapters}}}

fn rmsnorm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e}) * w;
}}

fn sigmoid[..S](x: f32[..S]) -> f32[..S] {{
  return 0.5 + 0.5 * tanh(0.5 * x);             // without exp overflow
}}

fn mlp[D](h: f32[B, T, C], gate: f32[D, C], up: f32[D, C], down: f32[C, D]) -> f32[B, T, C] {{
  let g = h @ gate.T;
  return (g * sigmoid(g) * (h @ up.T)) @ down.T;
}}

// Mixture i. A sigmoid scores the experts and a bias that only steers the choice picks
// TOPK of them. The shared one reads every token.
fn experts(m: {m}, i: int, h: f32[B, T, C]) -> f32[B, T, C] {{
  let s = h @ m.router_w[i].T;
  let p = exp(0.5 * (s - abs(s))) / (1.0 + exp(-abs(s)));   // exact for tiny scores too
  let idx = topk(p + m.router_bias[i], TOPK).indices;   // [B,T,TOPK]
  let w = sum(where(idx.reshape(B, T, TOPK, 1) == arange(E) as i32, p.reshape(B, T, 1, E), 0.0), -1);
  let w = w / (sum(w, -1, keep) + 1e-20);         // norm_topk_prob
  let x = h.reshape(B, T, 1, 1, C);
  let g = x @ m.gate_w[i][idx].T;                       // [B,T,TOPK,1,H]
  let y = (g * sigmoid(g) * (x @ m.up_w[i][idx].T)) @ m.down_w[i][idx].T;
  return sum(y.reshape(B, T, TOPK, C) * (w * SCALE).reshape(B, T, TOPK, 1), 2)
       + mlp(h, m.shared_gate_w[i], m.shared_up_w[i], m.shared_down_w[i]);
}}

// RoPE as in Hugging Face's Llama: the pair (x[i], x[i+R]) of a head turns
// by the angle pos * THETA^(-i/R).{rope}{lora_fn}
fn forward(m: {m}, idx: i32[B, T]) -> f32[B, T, V] {{
  let angle = arange(T).reshape(T, 1) * exp(arange(R) * (-log(THETA) / R));   // [T, R]
  let ct = cos(angle);  let st = sin(angle);
  var x = m.wte[idx];
  for l in 0..L {{
    let h = rmsnorm(x, m.attn_norm[l]);
    let qg = ({q}).reshape(B, T, NH, 2 * HS);   // each head's query, then its gate
    let q = qg[:, :, :, :HS].reshape(B, T, QC);
    let a = attention(q, {k}, {value}, ct, st) * sigmoid(qg[:, :, :, HS:].reshape(B, T, QC));
    x = x + ({out});
    let h = rmsnorm(x, m.mlp_norm[l]);
    if l < DENSE {{ x = x + mlp(h, m.dense_gate_w[l], m.dense_up_w[l], m.dense_down_w[l]); }}
    else {{ x = x + experts(m, l - DENSE, h); }}
  }}
  return rmsnorm(x, m.norm_w) @ m.lm_head.T;
}}
{train}"#
    ))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{compile, opts, param_count};
    use super::super::{Lora, hf_is_mixture, hf_longest, hf_program};
    use super::*;

    /// The config.json of MiniCPM5-15B-A2.5B without the fields that change nothing.
    const MINICPM5: &str = r#"{"architectures": ["MiniCPM5MoEForCausalLM"],
      "hidden_act": "silu", "hidden_size": 2048, "intermediate_size": 8192,
      "max_position_embeddings": 524288, "num_attention_heads": 32, "num_hidden_layers": 28,
      "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_scaling": null,
      "rope_theta": 5000000, "tie_word_embeddings": false, "vocab_size": 130560,
      "head_dim": 128, "moe_intermediate_size": 512, "n_routed_experts": 160,
      "n_shared_experts": 1, "num_experts_per_tok": 16, "first_k_dense_replace": 1,
      "routed_scaling_factor": 3.66, "use_gated_attention": true}"#;

    /// The count is that of the tensors in the model's files.
    #[test]
    fn minicpm5_compiles_with_its_param_count() {
        let src = hf_program(MINICPM5.as_bytes(), &opts()).unwrap();
        assert!(src.contains("15,002,556,640 params"), "{src}");
        assert_eq!(param_count(&compile(&src)), 15_002_556_640);
        assert_eq!(hf_longest(MINICPM5.as_bytes()), Ok(Some(524_288)));
        assert!(hf_is_mixture(MINICPM5.as_bytes()));
        // The other name of the class and what it takes for fields that are not there.
        let new = (MINICPM5.replace("MoEFor", "MoeFor"))
            .replace("\"head_dim\": 128, ", "")
            .replace("\"num_key_value_heads\": 2, ", "");
        assert_eq!(hf_program(new.as_bytes(), &opts()), Ok(src));
    }

    #[test]
    fn lora_adapts_the_attention_and_not_the_experts() {
        let of = |targets| NewOptions {
            lora: Some(Lora::new(8, Lora::targets(targets).unwrap())),
            ..opts()
        };
        let src = hf_program(MINICPM5.as_bytes(), &of("q,k,v,o")).unwrap();
        let m = compile(&src);
        let added = param_count(&m) - 15_002_556_640;
        assert!(src.contains(&format!("adds {} params", grouped(added))));
        assert_eq!(crate::lora::updates(&m.graph).unwrap().len(), 4 * 28);
        let e = hf_program(MINICPM5.as_bytes(), &of("all")).unwrap_err();
        assert!(e.contains("Write --lora-targets q,k,v,o"), "{e}");
    }

    #[test]
    fn what_the_program_cannot_compute_is_refused() {
        for (from, to, field) in [
            (
                "\"use_gated_attention\": true",
                "\"use_gated_attention\": false",
                "use_gated",
            ),
            ("\"head_dim\"", "\"n_group\": 2, \"head_dim\"", "n_group"),
            (
                "\"head_dim\"",
                "\"norm_topk_prob\": false, \"head_dim\"",
                "norm_topk_prob",
            ),
            (
                "\"head_dim\"",
                "\"mlp_layer_types\": [], \"head_dim\"",
                "mlp_layer_types",
            ),
            (
                "embeddings\": false",
                "embeddings\": true",
                "tie_word_embeddings",
            ),
            ("replace\": 1", "replace\": 28", "first_k_dense_replace"),
            ("per_tok\": 16", "per_tok\": 161", "num_experts_per_tok"),
            (
                "\"rope_scaling\": null",
                r#""rope_scaling": {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 64}"#,
                "rope_scaling",
            ),
        ] {
            assert!(MINICPM5.contains(from), "{from}");
            let e = hf_program(MINICPM5.replacen(from, to, 1).as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(field), "{to}: {e}");
        }
    }
}
