//! The program of the text model of a Muse Glimmer,
//! `MuseGlimmerForConditionalGeneration`, as transformers'
//! `modeling_muse_glimmer.py` computes it.
//!
//! It differs from Llama in these ways, each written into the program. The
//! embeddings go through RMSNorm without a weight. Each layer has the four
//! norms of Gemma 3, which scale by `1 + w`, and the two after attention
//! and after the MLP have an epsilon of their own. The last norm scales by
//! `w`. The queries and keys go through RMSNorm without a weight and the
//! queries are scaled by `qk_scale_factor`. Layers with a sliding window
//! turn RoPE and see the last `sliding_window` tokens. Layers with full
//! attention turn nothing. A matrix of its own gives a gate for each
//! channel of the attention's output. The logits are scaled by
//! `output_multiplier` and softly capped with tanh.
//!
//! transformers has no class for the text model alone with its LM head, so
//! the program names the tensors as the whole model does.

use super::gemma3::{count, positive};
use super::{LORA_FN, Lora, NewOptions, ROPE_FNS, WeightFiles, adapted_block, comment, grouped};
use super::{lora_consts, not_quantized, refused, train_block, usage};
use crate::json::Json;

/// The `model_type` of the text model's config.
pub(super) const TYPE: &str = "muse_glimmer_text";

/// The longest context that was checked against transformers. The model's
/// own is longer.
pub(super) const LONGEST: u64 = 4096;

/// Whether `config` is the config of a Muse Glimmer's text model.
pub(super) fn is_muse_glimmer(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str) == Some(TYPE)
}

/// What the program needs from a config.
#[derive(Debug)]
struct Config {
    vocab: u64,
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    head: u64,
    mlp: u64,
    /// Whether each layer has full attention, without RoPE, rather than a
    /// sliding window.
    full: Vec<bool>,
    window: u64,
    theta: f64,
    qk_scale: f64,
    eps: f64,
    post_eps: f64,
    multiplier: f64,
    cap: f64,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    let c = read(config)?;
    if o.context as u64 > LONGEST {
        return Err(format!(
            "a context of {} tokens is longer than the {LONGEST} that frugl was checked with \
             for a Muse Glimmer",
            o.context
        ));
    }
    Ok(write(&c, o))
}

/// Reads `config` as transformers' `MuseGlimmerTextConfig` does, with its
/// defaults for the fields that a config leaves out.
fn read(j: &Json) -> Result<Config, String> {
    let layers = count(j, "num_hidden_layers", 52)?;
    let (heads, kv_heads) = (
        count(j, "num_attention_heads", 32)?,
        count(j, "num_key_value_heads", 2)?,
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
    if j.get("hidden_activation")
        .is_some_and(|a| !matches!(a.as_str(), Some("silu" | "swish")))
    {
        return Err(refused("hidden_activation", "is not silu"));
    }
    for field in ["attention_bias", "tie_word_embeddings"] {
        if j.get(field).is_some_and(|b| *b != Json::Bool(false)) {
            return Err(refused(field, "is not false"));
        }
    }
    if j.get("attention_dropout")
        .is_some_and(|p| p.as_f64() != Some(0.0))
    {
        return Err(refused("attention_dropout", "is not 0"));
    }
    not_quantized(j)?;

    let rope = j.get("rope_parameters");
    if let Some(kind) = rope.and_then(|r| r.get("rope_type"))
        && kind.as_str() != Some("default")
    {
        return Err(refused("rope_parameters.rope_type", "is not default"));
    }
    if rope.and_then(|r| r.get("rope_theta")).is_none() {
        return Err(refused("rope_parameters.rope_theta", "is missing"));
    }
    let theta = positive(rope.unwrap(), "rope_parameters.", "rope_theta", 0.0)?;

    // By default every fourth layer has full attention, counted back from
    // the last one.
    let every_fourth = || (0..layers).map(|l| (layers - 1 - l).is_multiple_of(4));
    let full: Vec<bool> = match j.get("layer_types") {
        None => every_fourth().collect(),
        Some(Json::Arr(types)) => {
            let kind = |t: &Json| match t.as_str() {
                Some("full_attention") => Ok(true),
                Some("sliding_attention") => Ok(false),
                _ => Err(refused(
                    "layer_types",
                    "names a layer other than full_attention or sliding_attention",
                )),
            };
            types.iter().map(kind).collect::<Result<_, _>>()?
        }
        Some(_) => return Err(refused("layer_types", "is not a list")),
    };
    if full.len() as u64 != layers || !full.contains(&true) || !full.contains(&false) {
        return Err(refused(
            "layer_types",
            &format!("does not name {layers} layers of both kinds"),
        ));
    }
    // transformers turns RoPE by `rope_theta` in each layer whose own base
    // is not 0, whatever it is.
    let bases: Vec<Option<f64>> = match j.get("layer_rope_theta") {
        None => (every_fourth().map(|none| Some(if none { 0.0 } else { theta }))).collect(),
        Some(Json::Arr(bases)) => bases.iter().map(Json::as_f64).collect(),
        Some(_) => return Err(refused("layer_rope_theta", "is not a list")),
    };
    let want = full.iter().map(|&f| Some(if f { 0.0 } else { theta }));
    if !bases.into_iter().eq(want) {
        return Err(refused(
            "layer_rope_theta",
            "is not 0 for the layers with full attention and `rope_theta` for the others",
        ));
    }
    Ok(Config {
        vocab: count(j, "vocab_size", 202_048)?,
        hidden: count(j, "hidden_size", 6656)?,
        heads,
        kv_heads,
        head,
        mlp: count(j, "intermediate_size", 19_968)?,
        full,
        window: count(j, "sliding_window", 2048)?,
        theta,
        qk_scale: positive(j, "", "qk_scale_factor", 3.87)?,
        eps: positive(j, "", "rms_norm_eps", 1e-5)?,
        post_eps: positive(j, "", "post_norm_eps", 1e-8)?,
        multiplier: positive(j, "", "output_multiplier", 0.19611613513818404)?,
        cap: positive(j, "", "final_logit_softcapping", 20.0)?,
    })
}

impl Config {
    fn params(&self) -> u64 {
        let (v, c) = (self.vocab, self.hidden);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let layer = 4 * c + 3 * qc * c + 2 * kc * c + 3 * self.mlp * c;
        2 * v * c + self.full.len() as u64 * layer + c
    }
}

/// The linear layers that LoRA on `lora`'s targets adapts, as
/// [`adapted_block`] takes them. The files call the gate of the attention
/// and that of the MLP `gate_proj`, so `gate` is both, as in PEFT.
fn adapted(lora: &Lora) -> Vec<(&'static str, &'static str, &'static str, &'static str)> {
    let all = [
        ("q", "q", "C", "QC"),
        ("k", "k", "C", "KC"),
        ("v", "v", "C", "KC"),
        ("gate", "out_gate", "C", "QC"),
        ("o", "o", "QC", "C"),
        ("gate", "gate", "C", "H"),
        ("up", "up", "C", "H"),
        ("down", "down", "H", "C"),
    ];
    let mine = all.into_iter().filter(|a| lora.adapts(a.0));
    mine.map(|(_, name, i, o)| (name, "L", i, o)).collect()
}

fn write(c: &Config, o: &NewOptions) -> String {
    let w = WeightFiles::new(o.sharded);
    let layers = c.full.len();
    let full = c.full.iter().filter(|&&f| f).count();
    let adapters = o.lora.as_ref().map_or(Vec::new(), adapted);
    let size = |name| match name {
        "C" => c.hidden,
        "QC" => c.heads * c.head,
        "KC" => c.kv_heads * c.head,
        _ => c.mlp,
    };
    let sizes: u64 = adapters.iter().map(|a| size(a.2) + size(a.3)).sum();
    let mut s = comment(&format!(
        "The text model of a Muse Glimmer, written by `frugl new` from the model's \
         config.json: {layers} layers, {} channels, {} query heads over {} key/value heads \
         of {} channels, a gate on the attention's output, SwiGLU, RMSNorm before and \
         after attention and the MLP and a separate LM head with softly capped logits. \
         {} layers have RoPE with base {} and a sliding window of {} tokens. {full} \
         layers have full attention without RoPE. {} params.{}",
        c.hidden,
        c.heads,
        c.kv_heads,
        c.head,
        layers - full,
        c.theta,
        c.window,
        grouped(c.params()),
        (o.lora.as_ref()).map_or(String::new(), |l| l.adds(layers as u64 * sizes)),
    ));
    s += &usage(&o.file, &w, o.lora.is_some(), o.tune, "");
    s += &format!(
        "const V = {};\n\
         const C = {};  const L = {layers};  const NH = {};  const HS = {};  const R = HS / 2;   // head_dim\n\
         const NKV = {};  const G = NH / NKV;  const QC = NH * HS;  const KC = NKV * HS;   // key/value heads, group size, query and key/value channels\n\
         const H = {};\n\
         const THETA = {:?};   // rope_theta, for the layers with a sliding window\n\
         const WINDOW = {};   // sliding_window\n\
         const SCALE = {:?} / sqrt(HS);   // qk_scale_factor / sqrt(head_dim)\n\
         const CAP = {:?};   // final_logit_softcapping\n\
         const MULTIPLIER = {:?};   // output_multiplier\n\
         const B = {};  const T = {};\n",
        c.vocab,
        c.hidden,
        c.heads,
        c.head,
        c.kv_heads,
        c.mlp,
        c.theta,
        c.window,
        c.qk_scale,
        c.cap,
        c.multiplier,
        o.batch,
        o.context
    );
    if let Some(lora) = &o.lora {
        s += &lora_consts(lora);
    }
    s += "\n";

    let std = "normal(0.02)";
    let model = |w: &str| format!("\"model.language_model.{w}.weight\"");
    let layer = |w: &str| model(&format!("layers.{{}}.{w}"));
    let params: Vec<(&str, &str, &str, String)> = vec![
        ("wte", "f32[V, C]", std, model("embed_tokens")),
        ("attn_norm", "f32[L, C]", "zeros", layer("input_layernorm")),
        ("q_w", "f32[L, QC, C]", std, layer("self_attn.q_proj")),
        ("k_w", "f32[L, KC, C]", std, layer("self_attn.k_proj")),
        ("v_w", "f32[L, KC, C]", std, layer("self_attn.v_proj")),
        (
            "out_gate_w",
            "f32[L, QC, C]",
            std,
            layer("self_attn.gate_proj"),
        ),
        ("o_w", "f32[L, C, QC]", std, layer("self_attn.o_proj")),
        (
            "attn_out_norm",
            "f32[L, C]",
            "zeros",
            layer("post_attention_layernorm"),
        ),
        (
            "mlp_norm",
            "f32[L, C]",
            "zeros",
            layer("pre_feedforward_layernorm"),
        ),
        ("gate_w", "f32[L, H, C]", std, layer("mlp.gate_proj")),
        ("up_w", "f32[L, H, C]", std, layer("mlp.up_proj")),
        ("down_w", "f32[L, C, H]", std, layer("mlp.down_proj")),
        (
            "mlp_out_norm",
            "f32[L, C]",
            "zeros",
            layer("post_feedforward_layernorm"),
        ),
        ("norm_w", "f32[C]", "ones", model("norm")),
        ("lm_head", "f32[V, C]", std, "\"lm_head.weight\"".into()),
    ];
    s += &adapted_block("MuseGlimmer", &params, &adapters);

    // Linear layer `t` of layer l on `x`.
    let linear = |t: &str, x: &str| match adapters.iter().any(|a| a.0 == t) {
        true => format!("{x} @ m.{t}_w[l].T + lora({x}, m.{t}_lora_a[l], m.{t}_lora_b[l])"),
        false => format!("{x} @ m.{t}_w[l].T"),
    };
    s += &format!(
        r#"
// RMSNorm without its weight.
fn unit[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e});
}}

// The norms before attention and the MLP scale by 1 + w, so a weight of 0
// keeps the normalized value.
fn rmsnorm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return unit(x) * (1.0 + w);
}}

// So do the norms after them, with post_norm_eps.
fn post_norm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {post:e}) * (1.0 + w);
}}

fn sigmoid[..S](x: f32[..S]) -> f32[..S] {{
  return 0.5 + 0.5 * tanh(0.5 * x);             // without exp overflow
}}

fn silu[..S](x: f32[..S]) -> f32[..S] {{
  return x * sigmoid(x);
}}

// RoPE: the pair (x[i], x[i+R]) of a head turns by the angle
// pos * THETA^(-i/R).{ROPE_FNS}
// The queries and keys of layer l. Query head h reads key/value head h / G,
// so the keys and values keep an axis of size 1 where the queries have
// their group.
fn queries(m: MuseGlimmer, h: f32[B, T, C], l: int) -> f32[B, NKV, G, T, HS] {{
  return unit(({q}).reshape(B, T, NKV, G, HS)).permute(0, 2, 3, 1, 4);
}}

fn keys(m: MuseGlimmer, h: f32[B, T, C], l: int) -> f32[B, NKV, 1, T, HS] {{
  return unit(({k}).reshape(B, T, NKV, 1, HS)).permute(0, 2, 3, 1, 4);
}}

// The rest of layer l after the products s of its queries and keys. h is
// the normalized x, and each query sees the last `window` tokens up to its
// own.
fn layer(m: MuseGlimmer, x: f32[B, T, C], h: f32[B, T, C], l: int, s: f32[B, NKV, G, T, T], window: int) -> f32[B, T, C] {{
  let v = ({v}).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let p = softmax(causal_mask(s * SCALE, window = window), -1);   // [B,NKV,G,T,T]
  let a = (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, QC);
  let a = a * sigmoid({out_gate});
  let x = x + post_norm({o}, m.attn_out_norm[l]);
  let h = rmsnorm(x, m.mlp_norm[l]);
  let y = silu({gate}) * ({up});
  return x + post_norm({down}, m.mlp_out_norm[l]);
}}

fn sliding_layer(m: MuseGlimmer, x: f32[B, T, C], l: int, ct: f32[T, R], st: f32[T, R]) -> f32[B, T, C] {{
  let h = rmsnorm(x, m.attn_norm[l]);
  let q = queries(m, h, l);
  let k = keys(m, h, l);
  let s = rope_lo(q, ct, st) @ rope_lo(k, ct, st).T
        + rope_hi(q, ct, st) @ rope_hi(k, ct, st).T;
  return layer(m, x, h, l, s, WINDOW);
}}

fn full_layer(m: MuseGlimmer, x: f32[B, T, C], l: int) -> f32[B, T, C] {{
  let h = rmsnorm(x, m.attn_norm[l]);
  return layer(m, x, h, l, queries(m, h, l) @ keys(m, h, l).T, T);
}}
"#,
        eps = c.eps,
        post = c.post_eps,
        q = linear("q", "h"),
        k = linear("k", "h"),
        v = linear("v", "h"),
        out_gate = linear("out_gate", "h"),
        o = linear("o", "a"),
        gate = linear("gate", "h"),
        up = linear("up", "h"),
        down = linear("down", "y"),
    );
    if o.lora.is_some() {
        s += LORA_FN;
    }
    s += "
fn forward(m: MuseGlimmer, idx: i32[B, T]) -> f32[B, T, V] {
  let angle = arange(T).reshape(T, 1) * exp(arange(R) * (-log(THETA) / R));   // [T, R]
  let ct = cos(angle);
  let st = sin(angle);
  var x = unit(m.wte[idx]);
";
    // One loop for each run of layers of the same kind.
    let mut l = 0;
    for run in c.full.chunk_by(|a, b| a == b) {
        let end = l + run.len();
        let call = match run[0] {
            true => "full_layer(m, x, l)",
            false => "sliding_layer(m, x, l, ct, st)",
        };
        s += &format!("  for l in {l}..{end} {{ x = {call}; }}\n");
        l = end;
    }
    s += "  let logits = unit(x) * m.norm_w @ m.lm_head.T;   // this norm scales by w\n  \
          return CAP * tanh(logits * (MULTIPLIER / CAP));\n}\n";
    let frozen = (o.lora.as_ref()).map(|l| ("wte, *_norm, *_w, lm_head".to_string(), l.weights));
    s += &train_block("MuseGlimmer", w.weights, frozen, o.tune, ["", ""]);
    s
}

#[cfg(test)]
mod tests {
    use super::super::{hf_longest, hf_lora_targets, hf_program, hf_text_config};
    use super::*;

    fn opts(context: usize, lora: Option<&str>) -> NewOptions {
        NewOptions {
            batch: 4,
            context,
            file: "model.frugl".into(),
            sharded: true,
            lora: lora.map(|t| Lora::new(16, Lora::targets(t).unwrap())),
            tune: crate::Tune::Text,
        }
    }

    /// The config.json of Muse-Glimmer-1.5-30B, without the fields of its
    /// vision model.
    const GLIMMER_30B: &str = r#"
      {"architectures": ["MuseGlimmerForConditionalGeneration"], "dtype": "bfloat16",
      "image_token_id": 200092, "model_type": "muse_glimmer", "out_hidden_size": 6144,
      "projector_hidden_act": "gelu", "projector_hidden_size": 4096, "text_config":
      {"attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 200000,
      "eos_token_id": 200001, "final_logit_softcapping": 20.0, "head_dim": 128,
      "hidden_activation": "silu", "hidden_size": 6656, "intermediate_size": 19968,
      "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0, 500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0, 500000.0, 500000.0, 500000.0, 0, 500000.0, 500000.0,
      500000.0, 0, 500000.0, 500000.0, 500000.0, 0, 500000.0, 500000.0, 500000.0, 0, 500000.0,
      500000.0, 500000.0, 0, 500000.0, 500000.0, 500000.0, 0, 500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0, 500000.0, 500000.0, 500000.0, 0, 500000.0, 500000.0,
      500000.0, 0], "layer_types": ["sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention"], "max_position_embeddings": 1048576,
      "model_type": "muse_glimmer_text", "num_attention_heads": 32, "num_hidden_layers": 52,
      "num_key_value_heads": 2, "output_multiplier": 0.19611613513818404, "pad_token_id":
      200018, "post_norm_eps": 1e-08, "qk_scale_factor": 3.87, "rms_norm_eps": 1e-05,
      "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "sliding_window":
      2048, "tie_word_embeddings": false, "vocab_size": 202048}, "transformers_version":
      "5.15.0.dev0", "video_token_id": 200091, "vision_config": {"model_type":
      "muse_glimmer_vision"}}"#;

    fn compile(src: &str) -> frugl_front::Module {
        frugl_front::compile(src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", src)))
    }

    /// The count is that of the text tensors in the model's files.
    #[test]
    fn glimmer_30b_compiles_with_its_param_count() {
        let src = hf_program(GLIMMER_30B.as_bytes(), &opts(128, None)).unwrap();
        assert!(src.contains("27,854,780,928 params"), "{src}");
        assert!(src.contains("const WINDOW = 2048;"));
        let m = compile(&src);
        let n: u64 = m.graph.params.iter().map(|p| p.ty.elems() as u64).sum();
        assert_eq!(n, 27_854_780_928);
        // Three layers with a sliding window, then one with full attention.
        assert!(src.contains("for l in 48..51 { x = sliding_layer(m, x, l, ct, st); }"));
        assert!(src.contains("for l in 51..52 { x = full_layer(m, x, l); }"));
    }

    /// `gate` adapts both matrices that the files call `gate_proj`.
    #[test]
    fn lora_adapts_both_gates() {
        let src = hf_program(GLIMMER_30B.as_bytes(), &opts(128, Some("q,gate"))).unwrap();
        let m = compile(&src);
        let lora = m.graph.params.iter().filter(|p| p.name.contains("_lora_"));
        let names: Vec<&str> = lora.clone().map(|p| p.name.as_str()).collect();
        let want =
            ["q", "out_gate", "gate"].map(|t| [format!("{t}_lora_a"), format!("{t}_lora_b")]);
        assert_eq!(names, want.concat());
        let n: u64 = lora.map(|p| p.ty.elems() as u64).sum();
        assert_eq!(n, 16 * 52 * (2 * (6656 + 4096) + 6656 + 19_968));
        assert!(
            src.contains(&format!("adds {} params", grouped(n))),
            "{src}"
        );
        assert_eq!(hf_lora_targets(GLIMMER_30B.as_bytes()).len(), 7);
    }

    /// The weights that frugl writes keep the names of the whole model, so
    /// its config goes with them.
    #[test]
    fn the_text_model_has_no_config_of_its_own() {
        assert_eq!(hf_text_config(GLIMMER_30B.as_bytes()), Ok(None));
    }

    #[test]
    fn contexts_stop_at_the_longest_checked() {
        assert_eq!(hf_longest(GLIMMER_30B.as_bytes()), Ok(Some(4096)));
        assert!(hf_program(GLIMMER_30B.as_bytes(), &opts(4096, None)).is_ok());
        let e = hf_program(GLIMMER_30B.as_bytes(), &opts(4097, None)).unwrap_err();
        assert!(e.contains("4097 tokens is longer than the 4096"), "{e}");
    }

    #[test]
    fn what_the_program_cannot_compute_is_refused() {
        for (from, to, field) in [
            (r#""silu""#, r#""gelu""#, "hidden_activation"),
            (
                r#""attention_bias": false"#,
                r#""attention_bias": true"#,
                "attention_bias",
            ),
            (
                r#""attention_dropout": 0.0"#,
                r#""attention_dropout": 0.1"#,
                "attention_dropout",
            ),
            (
                r#""tie_word_embeddings": false"#,
                r#""tie_word_embeddings": true"#,
                "tie_word_embeddings",
            ),
            (
                r#""rope_type": "default""#,
                r#""rope_type": "yarn""#,
                "rope_type",
            ),
            (r#""rope_theta": 500000.0"#, r#""base": 1"#, "rope_theta"),
            (
                r#""rope_theta": 500000.0"#,
                r#""rope_theta": 10000.0"#,
                "layer_rope_theta",
            ),
            (r#"[500000.0,"#, r#"[0,"#, "layer_rope_theta"),
            (
                r#"["sliding_attention","#,
                r#"["full_attention","#,
                "layer_rope_theta",
            ),
            (
                r#"["sliding_attention","#,
                r#"["linear_attention","#,
                "layer_types",
            ),
            (r#"["sliding_attention","#, r#"["#, "layer_types"),
            (
                r#""num_key_value_heads": 2"#,
                r#""num_key_value_heads": 3"#,
                "num_key_value_heads",
            ),
            (r#""head_dim": 128"#, r#""head_dim": 127"#, "head_dim"),
            (
                r#""text_config": {"#,
                r#""quantization_config": {}, "text_config": {"#,
                "quantization",
            ),
        ] {
            // Where the JSON breaks a line does not matter.
            let config = GLIMMER_30B.split_whitespace().collect::<Vec<_>>().join(" ");
            assert!(config.contains(from), "{from}");
            let e = hf_program(config.replacen(from, to, 1).as_bytes(), &opts(128, None));
            let e = e.expect_err(field);
            assert!(e.contains(field), "{field}: {e}");
        }
    }
}
