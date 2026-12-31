//! The program of an LFM3, `Lfm3ForCausalLM`, as `modeling_lfm3.py` on the
//! page of LiquidAI/LFM3-1.7B computes it.
//!
//! It differs from Llama in these ways, each written into the program. More
//! than half of the layers have a gated convolution over a few tokens where
//! the others have attention. Every layer has a norm before and after both
//! of its parts. The queries and keys go through RMSNorm and a sigmoid scales
//! the output of each head. Some layers have attention over a sliding window,
//! and the others over all tokens with RoPE on the first channels of a head
//! only.

use super::gemma3::{count, fixed, positive};
use super::table;
use super::{
    Adapted, LORA_FN, Lora, NewOptions, ROPE_FNS, SIGMOID_FN, SILU_FN, WeightFiles, adapted_block,
    adapted_linear, comment, grouped, heads_fit, on_layers, pairs,
};
use super::{lora_consts, not_quantized, refused, train_block, usage};
use crate::json::Json;

/// The longest context of a config without `max_position_embeddings`.
pub(super) const POSITIONS: u64 = 128_000;

/// Whether `config` is the config of an LFM3.
pub(super) fn is_lfm3(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str) == Some("lfm3")
}

/// What a layer has before its MLP.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Conv,
    Sliding,
    Full,
}

/// What the program needs from a config.
struct Config {
    vocab: u64,
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    head: u64,
    mlp: u64,
    layers: Vec<Kind>,
    /// The tokens that a convolution reads.
    conv: u64,
    window: u64,
    /// The base of RoPE in the layers with a sliding window and in those with
    /// full attention.
    theta: [f64; 2],
    /// How many pairs of channels of a head turn with full attention.
    turned: u64,
    eps: f64,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    Ok(write(&read(config)?, o))
}

/// Reads `config` as `Lfm3Config` does, with its defaults for the fields that
/// a config leaves out.
fn read(j: &Json) -> Result<Config, String> {
    let (heads, kv_heads) = (
        count(j, "num_attention_heads", 16)?,
        count(j, "num_key_value_heads", 4)?,
    );
    heads_fit(heads, kv_heads)?;
    let hidden = count(j, "hidden_size", 2048)?;
    let head = count(j, "head_dim", hidden / heads)?;
    pairs("`head_dim` is", head)?;
    fixed(j, "conv_bias", false)?;
    fixed(j, "attention_bias", false)?;
    fixed(j, "tie_word_embeddings", true)?;
    fixed(j, "use_sandwich_norm", true)?;
    fixed(j, "use_attention_gate", true)?;
    not_quantized(j)?;

    let n = count(j, "num_hidden_layers", 24)?;
    let layers: Vec<Kind> = match j.get("layer_types") {
        None => (0..n)
            .map(|l| match l % 4 {
                2 => Kind::Full,
                0 if l > 0 => Kind::Sliding,
                _ => Kind::Conv,
            })
            .collect(),
        Some(Json::Arr(types)) => (types.iter())
            .map(|t| match t.as_str() {
                Some("conv") => Ok(Kind::Conv),
                Some("sliding_attention") => Ok(Kind::Sliding),
                Some("full_attention") => Ok(Kind::Full),
                _ => Err(refused(
                    "layer_types",
                    "names a layer other than conv, sliding_attention or full_attention",
                )),
            })
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(refused("layer_types", "is not a list")),
    };
    let all = [Kind::Conv, Kind::Sliding, Kind::Full];
    if layers.len() as u64 != n || !all.iter().all(|k| layers.contains(k)) {
        return Err(refused(
            "layer_types",
            &format!("does not name {n} layers of all three kinds"),
        ));
    }

    let (mut theta, mut part) = ([1e4, 1e6], 0.5);
    if let Some(p) = j.get("rope_parameters") {
        for (kind, theta) in ["sliding_attention", "full_attention"]
            .iter()
            .zip(&mut theta)
        {
            let at = format!("rope_parameters.{kind}");
            let rope = p.get(kind).ok_or_else(|| refused(&at, "is not set"))?;
            // LiquidAI renamed the type of full attention on 2026-12-31. Its code computed the
            // same angles before.
            let new = if *kind == "full_attention" {
                "proportional"
            } else {
                "default"
            };
            let known = |t: &Json| [Some("default"), Some(new)].contains(&t.as_str());
            if !rope.get("rope_type").is_none_or(known) {
                return Err(refused(
                    &format!("{at}.rope_type"),
                    &format!("is not {new}"),
                ));
            }
            // The new type divides the angles by it, which the program does not.
            let named = rope.get("rope_type").and_then(Json::as_str);
            if named == Some("proportional")
                && positive(rope, &format!("{at}."), "factor", 1.0)? != 1.0
            {
                return Err(refused(&format!("{at}.factor"), "is not 1"));
            }
            *theta = positive(rope, &format!("{at}."), "rope_theta", *theta)?;
            part = positive(rope, &format!("{at}."), "partial_rotary_factor", 1.0)?;
            if *kind == "sliding_attention" && part != 1.0 {
                return Err(refused(&format!("{at}.partial_rotary_factor"), "is not 1"));
            }
        }
    }
    let turned = (head as f64 * part) as u64 / 2;
    if part > 1.0 || turned == 0 {
        return Err(refused(
            "partial_rotary_factor",
            &format!("is {part}: RoPE turns pairs of a head's {head} channels"),
        ));
    }
    Ok(Config {
        vocab: count(j, "vocab_size", 128_000)?,
        hidden,
        heads,
        kv_heads,
        head,
        mlp: count(j, "intermediate_size", 7680)?,
        layers,
        conv: count(j, "conv_L_cache", 7)?,
        window: count(j, "sliding_window", 256)?,
        theta,
        turned,
        eps: positive(j, "", "norm_eps", 1e-5)?,
    })
}

impl Config {
    fn count(&self, kind: Kind) -> u64 {
        self.layers.iter().filter(|&&k| k == kind).count() as u64
    }

    fn params(&self) -> u64 {
        let (c, l, lc) = (
            self.hidden,
            self.layers.len() as u64,
            self.count(Kind::Conv),
        );
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let conv = 4 * c * c + c * self.conv;
        let attention = 2 * qc * c + 2 * kc * c + 2 * self.head + self.heads * c;
        self.vocab * c + l * (4 * c + 3 * self.mlp * c) + lc * conv + (l - lc) * attention + c
    }

    /// The layers with a convolution, or the others, as a list of indices for
    /// a tensor's name.
    fn list(&self, conv: bool) -> String {
        let of = (0..self.layers.len()).filter(|&l| (self.layers[l] == Kind::Conv) == conv);
        of.map(|l| l.to_string()).collect::<Vec<_>>().join(",")
    }

    /// The linear layers that LoRA on `lora`'s targets adapts and the params
    /// that it adds. A convolution has one matrix where attention has three,
    /// so each of `q`, `k` and `v` adapts it.
    fn adapted(&self, lora: &Lora) -> (Vec<Adapted>, u64) {
        let (c, h, l) = (self.hidden, self.mlp, self.layers.len() as u64);
        let lc = self.count(Kind::Conv);
        let (qc, kc, la) = (self.heads * self.head, self.kv_heads * self.head, l - lc);
        let all: [(&[&str], _, u64); 9] = [
            (&["q", "k", "v"], ("in", "LC", "C", "3 * C"), lc * 4 * c),
            (&["o"], ("out", "LC", "C", "C"), lc * 2 * c),
            (&["q"], ("q", "LA", "C", "QC"), la * (c + qc)),
            (&["k"], ("k", "LA", "C", "KC"), la * (c + kc)),
            (&["v"], ("v", "LA", "C", "KC"), la * (c + kc)),
            (&["o"], ("o", "LA", "QC", "C"), la * (qc + c)),
            (&["gate"], ("gate", "L", "C", "H"), l * (c + h)),
            (&["up"], ("up", "L", "C", "H"), l * (c + h)),
            (&["down"], ("down", "L", "H", "C"), l * (h + c)),
        ];
        let mine = all.iter().filter(|a| a.0.iter().any(|t| lora.adapts(t)));
        (mine.clone().map(|a| a.1).collect(), mine.map(|a| a.2).sum())
    }
}

fn write(c: &Config, o: &NewOptions) -> String {
    let w = WeightFiles::new(o.sharded);
    let (l, lc) = (c.layers.len() as u64, c.count(Kind::Conv));
    let (adapters, sizes) = o
        .lora
        .as_ref()
        .map_or_else(Default::default, |l| c.adapted(l));
    let mut s = comment(&format!(
        "An LFM3, written by `frugl new` from the model's config.json: {l} layers, {} \
         channels, SwiGLU, RMSNorm before and after both parts of a layer and an LM head \
         tied to the embedding. {lc} layers have a gated convolution over {} tokens. {} \
         layers have attention with {} query heads over {} key/value heads of {} channels, \
         query and key norms and a gate for each head. {} of them see the last {} tokens \
         and turn RoPE with base {} and {} see all tokens and turn {} channels of a head \
         with base {}. {} params.{}",
        c.hidden,
        c.conv,
        l - lc,
        c.heads,
        c.kv_heads,
        c.head,
        c.count(Kind::Sliding),
        c.window,
        c.theta[0],
        c.count(Kind::Full),
        2 * c.turned,
        c.theta[1],
        grouped(c.params()),
        (o.lora.as_ref()).map_or(String::new(), |l| l.adds(sizes)),
    ));
    s += "//\n";
    s += &comment(
        "Each kind of layer has params of its own. A list in the braces of a tensor \
         name, such as `{0,1,3}`, gives the layers of that kind.",
    );
    s += &usage(&o.file, &w, o.lora.is_some(), o.tune, "");
    s += &format!(
        "const V = {};\n\
         const C = {};  const L = {l};  const LC = {lc};  const LA = L - LC;   // layers, those with a convolution and those with attention\n\
         const W = {};   // conv_L_cache: tokens that a convolution reads\n\
         const NH = {};  const HS = {};  const R = HS / 2;   // head_dim\n\
         const NKV = {};  const G = NH / NKV;  const QC = NH * HS;  const KC = NKV * HS;   // key/value heads, group size, query and key/value channels\n\
         const H = {};\n\
         const WINDOW = {};   // sliding_window\n\
         const THETA = {:?};  const FULL_THETA = {:?};   // rope_theta with a sliding window and with full attention\n\
         const FR = {};   // pairs of channels that turn with full attention\n\
         const B = {};  const T = {};\n",
        c.vocab,
        c.hidden,
        c.conv,
        c.heads,
        c.head,
        c.kv_heads,
        c.mlp,
        c.window,
        c.theta[0],
        c.theta[1],
        c.turned,
        o.batch,
        o.context
    );
    s += &lora_consts(o.lora.as_ref());

    let (convs, attentions) = (c.list(true), c.list(false));
    let params = on_layers(
        table(
            "
wte           | f32[V, C]         | std  | model.embed_tokens.weight
attn_norm     | f32[L, C]         | ones | model.layers.{}.operator_norm.weight
attn_out_norm | f32[L, C]         | ones | model.layers.{}.post_operator_norm.weight
mlp_norm      | f32[L, C]         | ones | model.layers.{}.ffn_norm.weight
mlp_out_norm  | f32[L, C]         | ones | model.layers.{}.post_ffn_norm.weight
gate_w        | f32[L, H, C]      | std  | model.layers.{}.feed_forward.w1.weight
up_w          | f32[L, H, C]      | std  | model.layers.{}.feed_forward.w3.weight
down_w        | f32[L, C, H]      | std  | model.layers.{}.feed_forward.w2.weight
in_w          | f32[LC, 3 * C, C] | std  | model.layers.{convs}.conv.in_proj.weight
conv          | f32[LC, C, 1, W]  | std  | model.layers.{convs}.conv.conv.weight
out_w         | f32[LC, C, C]     | std  | model.layers.{convs}.conv.out_proj.weight
q_w           | f32[LA, QC, C]    | std  | model.layers.{attentions}.self_attn.q_proj.weight
k_w           | f32[LA, KC, C]    | std  | model.layers.{attentions}.self_attn.k_proj.weight
v_w           | f32[LA, KC, C]    | std  | model.layers.{attentions}.self_attn.v_proj.weight
q_norm        | f32[LA, HS]       | ones | model.layers.{attentions}.self_attn.q_norm.weight
k_norm        | f32[LA, HS]       | ones | model.layers.{attentions}.self_attn.k_norm.weight
head_gate_w   | f32[LA, NH, C]    | std  | model.layers.{attentions}.self_attn.gate_proj.weight
o_w           | f32[LA, C, QC]    | std  | model.layers.{attentions}.self_attn.o_proj.weight
norm_w        | f32[C]            | ones | model.embedding_norm.weight
",
        ),
        &[("convs", &convs), ("attentions", &attentions)],
    );
    s += &adapted_block("Lfm3", &params, &adapters);

    // Linear layer `t`, number `i`, on `x`.
    let linear = |t: &str, x: &str, i: &str| adapted_linear(&adapters, t, x, i);
    s += &format!(
        r#"
fn rmsnorm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e}) * w;
}}

{SIGMOID_FN}{SILU_FN}// A causal convolution over time, for each channel alone.
fn conv(x: f32[B, T, C], w: f32[C, 1, W]) -> f32[B, T, C] {{
  return {read};
}}

// Convolution number i. One matrix gives two gates and the values. The first
// gate scales what the convolution reads and the second what it gives.
fn short_conv(m: Lfm3, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let h = {in_};
  let y = h[:, :, C:2 * C] * conv(h[:, :, 0:C] * h[:, :, 2 * C:3 * C], m.conv[i]);
  return {out};
}}

// RoPE: the pair (x[i], x[i+R]) of a head turns by the angle
// pos * theta^(-i/R).{ROPE_FNS}
// Attention number i, where each token sees the last `window` ones up to its
// own. Query head h reads key/value head h / G, so the keys and values keep an
// axis of size 1 where the queries have their group.
fn attention(m: Lfm3, x: f32[B, T, C], i: int, ct: f32[T, R], st: f32[T, R], window: int) -> f32[B, T, C] {{
  let q = rmsnorm(({q}).reshape(B, T, NKV, G, HS), m.q_norm[i]).permute(0, 2, 3, 1, 4);
  let k = rmsnorm(({k}).reshape(B, T, NKV, 1, HS), m.k_norm[i]).permute(0, 2, 3, 1, 4);
  let v = ({v}).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let s = rope_lo(q, ct, st) @ rope_lo(k, ct, st).T
        + rope_hi(q, ct, st) @ rope_hi(k, ct, st).T;
  let p = softmax(causal_mask(s * (1.0 / sqrt(HS)), window = window), -1);   // [B,NKV,G,T,T]
  let y = (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, NH, HS);
  let y = (y * sigmoid(x @ m.head_gate_w[i].T).reshape(B, T, NH, 1)).reshape(B, T, QC);
  return {o};
}}

// The rest of layer l after the output y of its convolution or attention.
fn mlp(m: Lfm3, x: f32[B, T, C], y: f32[B, T, C], l: int) -> f32[B, T, C] {{
  let x = x + rmsnorm(y, m.attn_out_norm[l]);
  let h = rmsnorm(x, m.mlp_norm[l]);
  let y = silu({gate}) * ({up});
  return x + rmsnorm({down}, m.mlp_out_norm[l]);
}}
"#,
        eps = c.eps,
        read = super::qwen3_5::convolved(c.conv),
        in_ = linear("in", "x", "i"),
        out = linear("out", "y", "i"),
        q = linear("q", "x", "i"),
        k = linear("k", "x", "i"),
        v = linear("v", "x", "i"),
        o = linear("o", "y", "i"),
        gate = linear("gate", "h", "l"),
        up = linear("up", "h", "l"),
        down = linear("down", "y", "l"),
    );
    if o.lora.is_some() {
        s += LORA_FN;
    }
    let full = "exp(arange(FR) * (-log(FULL_THETA) / R))";
    let full = match 2 * c.turned == c.head {
        true => full.to_string(),
        false => format!("concat({full}, 0.0 * arange(R - FR), axis = 0)"),
    };
    s += &format!(
        "
fn forward(m: Lfm3, idx: i32[B, T]) -> f32[B, T, V] {{
  let pos = arange(T).reshape(T, 1);
  let angle = pos * exp(arange(R) * (-log(THETA) / R));   // [T, R]
  let ct = cos(angle);  let st = sin(angle);
  let full_angle = pos * {full};
  let full_ct = cos(full_angle);  let full_st = sin(full_angle);
  var x = m.wte[idx];
"
    );
    // One loop for each run of layers of the same kind. A layer's number among
    // those with a convolution, or with attention, is `l` less the others.
    let mut l = 0;
    for run in c.layers.chunk_by(|a, b| a == b) {
        let conv = |k: &&Kind| (**k == Kind::Conv) == (run[0] == Kind::Conv);
        let i = match l - c.layers[..l].iter().filter(conv).count() {
            0 => "l".to_string(),
            others => format!("l - {others}"),
        };
        let h = "rmsnorm(x, m.attn_norm[l])";
        let y = match run[0] {
            Kind::Conv => format!("short_conv(m, {h}, {i})"),
            Kind::Sliding => format!("attention(m, {h}, {i}, ct, st, WINDOW)"),
            Kind::Full => format!("attention(m, {h}, {i}, full_ct, full_st, T)"),
        };
        let end = l + run.len();
        s += &format!("  for l in {l}..{end} {{ x = mlp(m, x, {y}, l); }}\n");
        l = end;
    }
    s += "  return rmsnorm(x, m.norm_w) @ m.wte.T;               // tied LM head\n}\n";
    let frozen = (o.lora.as_ref()).map(|l| ("wte, *_norm, *_w, conv".to_string(), l.weights));
    s += &train_block("Lfm3", w.weights, frozen, o.tune, ["", ""]);
    s
}

#[cfg(test)]
mod tests {
    use super::super::{hf_longest, hf_program};
    use super::*;

    /// The config.json of LFM3-1.7B, whose other fields are the defaults.
    const LFM3: &str = r#"{"architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3",
      "conv_bias": false, "head_dim": 128, "max_position_embeddings": 262144,
      "num_hidden_layers": 24, "num_key_value_heads": 4, "rope_parameters": {"full_attention":
      {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
      "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}},
      "tie_word_embeddings": true, "use_sandwich_norm": true}"#;

    fn program(config: &str, lora: Option<&str>) -> Result<String, String> {
        let lora = lora.map(|t| Lora::new(16, Lora::targets(t).unwrap()));
        let o = NewOptions {
            batch: 1,
            context: 512,
            file: "model.frugl".into(),
            sharded: false,
            lora,
            tune: crate::Tune::Text,
        };
        hf_program(config.as_bytes(), &o)
    }

    /// The count is that of the tensors in the model's file.
    #[test]
    fn lfm3_compiles_with_its_param_count() {
        let src = program(LFM3, Some("q,o,gate")).unwrap();
        assert!(src.contains("1,728,801,536"), "{src}");
        assert!(src.contains("for l in 4..5 { x = mlp(m, x, attention(m, rmsnorm(x, m.attn_norm[l]), l - 3, ct, st, WINDOW), l); }"));
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", &src)));
        let elems = |lora: bool| -> u64 {
            let of = m.graph.params.iter();
            of.filter(|p| p.name.contains("_lora_") == lora)
                .map(|p| p.ty.elems() as u64)
                .sum()
        };
        assert_eq!(elems(false), 1_728_801_536);
        assert!(src.contains(&format!("adds {} params", grouped(elems(true)))));
        assert_eq!(hf_longest(LFM3.as_bytes()), Ok(Some(262_144)));
    }

    #[test]
    fn both_names_for_the_rope_of_full_attention_give_one_program() {
        let new = LFM3.replacen(
            r#""rope_type": "default"}"#,
            r#""rope_type": "proportional"}"#,
            1,
        );
        assert_ne!(new, LFM3);
        assert_eq!(program(&new, None), program(LFM3, None));
        let scaled = new.replacen(
            r#""rope_type": "proportional""#,
            r#""factor": 8, "rope_type": "proportional""#,
            1,
        );
        let e = program(&scaled, None).unwrap_err();
        assert!(e.contains("full_attention.factor"), "{e}");
    }

    #[test]
    fn what_the_program_cannot_compute_is_refused() {
        for (from, to, field) in [
            (r#""conv_bias": false"#, r#""conv_bias": true"#, "conv_bias"),
            (r#""head_dim": 128"#, r#""head_dim": 127"#, "head_dim"),
            (r#"_heads": 4"#, r#"_heads": 3"#, "num_key_value_heads"),
            (r#"_layers": 24"#, r#"_layers": 3"#, "layer_types"),
            (
                r#"factor": 0.5"#,
                r#"factor": 1.5"#,
                "partial_rotary_factor",
            ),
            (
                r#""rope_type": "default"}"#,
                r#""rope_type": "yarn"}"#,
                "rope_type",
            ),
            (
                r#"embeddings": true"#,
                r#"embeddings": false"#,
                "tie_word_embeddings",
            ),
            (r#"_norm": true"#, r#"_norm": false"#, "use_sandwich_norm"),
        ] {
            assert!(LFM3.contains(from), "{from}");
            let e = program(&LFM3.replacen(from, to, 1), None).expect_err(field);
            assert!(e.contains(field), "{field}: {e}");
        }
    }
}
