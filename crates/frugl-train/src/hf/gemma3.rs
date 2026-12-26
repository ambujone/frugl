//! The program of a Gemma 3 text model, `Gemma3ForCausalLM`, as
//! transformers' `modeling_gemma3.py` computes it. The larger sizes have
//! that text model inside a `Gemma3ForConditionalGeneration`.
//!
//! Gemma 3 differs from Llama in these ways, each written into the
//! program. The embedding is scaled by the square root of the channels.
//! RMSNorm scales by `1 + w`. Each layer has four norms: before and after
//! attention and before and after the MLP. The queries and keys are
//! normalized per head before RoPE. The MLP is GeGLU with the tanh
//! approximation of GELU. The heads have `head_dim` channels and the
//! attention scores are scaled by `query_pre_attn_scalar ** -0.5`. Layers
//! with a sliding window turn RoPE with base `rope_local_base_freq` and
//! see the last `sliding_window` tokens, and the layers with full
//! attention turn it with base `rope_theta`. The larger sizes also scale
//! the positions of the layers with full attention down by a factor, which
//! is linear RoPE scaling. Other RoPE scaling, logit soft-capping and
//! bidirectional attention are refused.

use super::{
    LORA_FN, Lora, NewOptions, WeightFiles, attention_fns, comment, grouped, linear, lora_consts,
    model_block, not_quantized, qk_norm_lines, refused, train_block, usage,
};
use crate::json::Json;

const ARCH: &str = "Gemma3ForCausalLM";

/// The `max_position_embeddings` of a config that has none.
pub(super) const POSITIONS: u64 = 131_072;

/// The token of `<image_soft_token>` in the tokenizer of every Gemma 3
/// model.
const IMAGE_TOKEN: u64 = 262_144;

/// Whether `config` is a JSON object whose `architectures` is Gemma 3's.
pub(super) fn is_gemma3(config: &Json) -> bool {
    match config.get("architectures") {
        Some(Json::Arr(a)) => matches!(&a[..], [name] if name.as_str() == Some(ARCH)),
        _ => false,
    }
}

/// What the program and a GGUF file need from a config.
#[derive(Debug)]
pub(super) struct Config {
    pub(super) vocab: u64,
    pub(super) hidden: u64,
    pub(super) layers: u64,
    pub(super) heads: u64,
    pub(super) kv_heads: u64,
    pub(super) head: u64,
    pub(super) mlp: u64,
    /// Whether each layer has full attention rather than a sliding window.
    pub(super) full: Vec<bool>,
    pub(super) window: u64,
    /// RoPE of the layers with full attention.
    pub(super) rope: Rope,
    /// RoPE of the layers with a sliding window.
    pub(super) local_rope: Rope,
    pub(super) scalar: f64,
    pub(super) eps: f64,
    pub(super) tied: bool,
}

/// RoPE of the layers of one kind.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Rope {
    pub(super) base: f64,
    /// Linear scaling divides each position by this. 1 without scaling.
    pub(super) factor: f64,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    Ok(write(&read(config)?, o))
}

/// A positive whole number of `obj`, or `default` if it has none.
pub(super) fn count(obj: &Json, name: &str, default: u64) -> Result<u64, String> {
    match obj.get(name) {
        None => Ok(default),
        Some(v) => super::count_of(name, v),
    }
}

/// Whether `obj` has `name` on, or `default` if it does not say.
pub(super) fn flag(obj: &Json, name: &str, default: bool) -> Result<bool, String> {
    match obj.get(name) {
        None => Ok(default),
        Some(Json::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("`{name}` is not true or false")),
    }
}

/// Which of the `layers` have full attention by the `layer_types` of `obj`, if
/// it has them. The others have to be `other`.
pub(super) fn full_layers(
    obj: &Json,
    layers: u64,
    other: &str,
) -> Result<Option<Vec<bool>>, String> {
    let bad = |why: &str| refused("layer_types", why);
    let types = match obj.get("layer_types") {
        None => return Ok(None),
        Some(Json::Arr(types)) => types,
        Some(_) => return Err(bad("is not a list")),
    };
    if types.len() as u64 != layers {
        return Err(bad(&format!("does not name the {layers} layers")));
    }
    let kind = |t: &Json| match t.as_str() {
        Some("full_attention") => Ok(true),
        Some(t) if t == other => Ok(false),
        _ => Err(bad(&format!(
            "names a layer other than full_attention or {other}"
        ))),
    };
    types.iter().map(kind).collect::<Result<_, _>>().map(Some)
}

/// A finite number of `obj` above 0, or `default` if it has none.
pub(super) fn positive(obj: &Json, at: &str, name: &str, default: f64) -> Result<f64, String> {
    match obj.get(name) {
        None => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite() && *x > 0.0)
            .ok_or_else(|| refused(&format!("{at}{name}"), "is not a number above 0")),
    }
}

impl Rope {
    /// Reads `v`, the object of the config's `field`, over this RoPE.
    fn update(&mut self, field: &str, v: &Json) -> Result<(), String> {
        let at = |name: &str| format!("{field}.{name}");
        match v
            .get("rope_type")
            .or_else(|| v.get("type"))
            .map(Json::as_str)
        {
            None => {}
            Some(Some("default")) => self.factor = 1.0,
            Some(Some("linear")) if v.get("factor").is_none() => {
                return Err(refused(&at("rope_type"), "is linear without `factor`"));
            }
            Some(Some("linear")) => {
                self.factor = positive(v, &at(""), "factor", 1.0)?;
            }
            Some(Some(k)) => return Err(refused(&at("rope_type"), &format!("is {k}"))),
            Some(None) => return Err(refused(&at("rope_type"), "is not a name")),
        }
        self.base = positive(v, &at(""), "rope_theta", self.base)?;
        match v.get("partial_rotary_factor").map(Json::as_f64) {
            None | Some(Some(1.0)) => Ok(()),
            Some(_) => Err(refused(&at("partial_rotary_factor"), "is not 1")),
        }
    }

    /// What the header comment says about it.
    fn note(&self) -> String {
        match self.factor {
            1.0 => format!("base {}", self.base),
            f => format!("base {} and positions scaled down by {f}", self.base),
        }
    }
}

/// Reads `config` as transformers' `Gemma3TextConfig` does, with its
/// defaults for the fields that a config leaves out.
pub(super) fn read(j: &Json) -> Result<Config, String> {
    let (vocab, hidden, layers, heads, mlp) = (
        count(j, "vocab_size", 262_208)?,
        count(j, "hidden_size", 2304)?,
        count(j, "num_hidden_layers", 26)?,
        count(j, "num_attention_heads", 8)?,
        count(j, "intermediate_size", 9216)?,
    );
    let kv_heads = count(j, "num_key_value_heads", 4)?;
    if heads % kv_heads != 0 {
        return Err(format!(
            "`num_attention_heads` {heads} is not a multiple of `num_key_value_heads` {kv_heads}"
        ));
    }
    let head = count(j, "head_dim", 256)?;
    if head % 2 != 0 {
        return Err(format!(
            "`head_dim` is {head}. RoPE turns pairs of channels, so it needs an even number"
        ));
    }
    if j.get("hidden_activation")
        .map_or(Some("gelu_pytorch_tanh"), Json::as_str)
        != Some("gelu_pytorch_tanh")
    {
        return Err(refused("hidden_activation", "is not gelu_pytorch_tanh"));
    }
    for field in ["attn_logit_softcapping", "final_logit_softcapping"] {
        if j.get(field).is_some() {
            return Err(refused(field, "is set"));
        }
    }
    if flag(j, "use_bidirectional_attention", false)? {
        return Err(refused("use_bidirectional_attention", "is true"));
    }
    if flag(j, "attention_bias", false)? {
        return Err(refused("attention_bias", "is true"));
    }
    if j.get("attention_dropout")
        .is_some_and(|p| p.as_f64() != Some(0.0))
    {
        return Err(refused("attention_dropout", "is not 0"));
    }
    not_quantized(j)?;

    // Layer i has full attention when `layer_types` says so. Older configs
    // give only `sliding_window_pattern`: every sixth layer by default.
    let full = match full_layers(j, layers, "sliding_attention")? {
        Some(full) => full,
        None => {
            let p = count(j, "sliding_window_pattern", 6)?;
            (1..=layers).map(|i| i % p == 0).collect()
        }
    };
    let window = count(j, "sliding_window", 4096)?;

    // transformers takes each base from `rope_parameters` first, then from
    // `rope_theta` and `rope_local_base_freq`. `rope_scaling` applies to
    // the layers with full attention.
    let mut rope = Rope {
        base: positive(j, "", "rope_theta", 1_000_000.0)?,
        factor: 1.0,
    };
    let mut local_rope = Rope {
        base: positive(j, "", "rope_local_base_freq", 10_000.0)?,
        factor: 1.0,
    };
    if let Some(p) = j.get("rope_parameters") {
        let Json::Obj(members) = p else {
            return Err(refused("rope_parameters", "is not an object"));
        };
        for (k, v) in members {
            let at = format!("rope_parameters.{k}");
            let rope = match k.as_str() {
                "full_attention" => &mut rope,
                "sliding_attention" => &mut local_rope,
                _ => return Err(refused(&at, "is not full_attention or sliding_attention")),
            };
            if *v != Json::Null {
                rope.update(&at, v)?;
            }
        }
    }
    if let Some(s) = j.get("rope_scaling") {
        rope.update("rope_scaling", s)?;
    }
    if j.get("partial_rotary_factor")
        .is_some_and(|f| f.as_f64() != Some(1.0))
    {
        return Err(refused("partial_rotary_factor", "is not 1"));
    }
    Ok(Config {
        vocab,
        hidden,
        layers,
        heads,
        kv_heads,
        head,
        mlp,
        full,
        window,
        rope,
        local_rope,
        scalar: positive(j, "", "query_pre_attn_scalar", 256.0)?,
        eps: positive(j, "", "rms_norm_eps", 1e-6)?,
        tied: flag(j, "tie_word_embeddings", true)?,
    })
}

impl Config {
    fn params(&self) -> u64 {
        let (v, c, h, hs) = (self.vocab, self.hidden, self.mlp, self.head);
        let (qc, kc) = (self.heads * hs, self.kv_heads * hs);
        let layer = 4 * c + 2 * qc * c + 2 * kc * c + 2 * hs + 3 * h * c;
        let head = if self.tied { 0 } else { v * c };
        v * c + self.layers * layer + c + head
    }
}

fn write(c: &Config, o: &NewOptions) -> String {
    let file = &o.file;
    let heads = if c.kv_heads == c.heads {
        format!("{} heads of {} channels", c.heads, c.head)
    } else {
        format!(
            "{} query heads over {} key/value {} of {} channels",
            c.heads,
            c.kv_heads,
            if c.kv_heads == 1 { "head" } else { "heads" },
            c.head
        )
    };
    let full: Vec<u64> = (0..c.layers).filter(|&l| c.full[l as usize]).collect();
    let n_full = full.len() as u64;
    let rope = match n_full {
        0 => format!(
            "RoPE with {} and a sliding window of {} tokens in every layer",
            c.local_rope.note(),
            c.window
        ),
        n if n == c.layers => format!(
            "RoPE with {} and full attention in every layer",
            c.rope.note()
        ),
        n => format!(
            "RoPE with {} in the {n} layers with full attention and {} in the {} \
             with a sliding window of {} tokens",
            c.rope.note(),
            c.local_rope.note(),
            c.layers - n,
            c.window
        ),
    };
    let lm_head = if c.tied {
        "an LM head tied to the embedding"
    } else {
        "a separate LM head"
    };
    let w = WeightFiles::new(o.sharded);
    let lora = o.lora.as_ref();
    let sizes = [c.hidden, c.heads * c.head, c.kv_heads * c.head, c.mlp];
    let mut s = comment(&format!(
        "A {ARCH} model, written by `frugl new` from the model's config.json: \
         {} layers, {} channels, {heads}, RMSNorm that scales by 1 + w with \
         norms before and after attention and the MLP, query and key norms, \
         GeGLU, {rope} and {lm_head}. {} params.{}",
        c.layers,
        c.hidden,
        grouped(c.params()),
        lora.map_or(String::new(), |l| l.note(c.layers, sizes, c.vocab, 1)),
    ));
    s += &usage(
        file,
        &w,
        lora.is_some(),
        o.tune,
        match c.vocab <= IMAGE_TOKEN {
            true => {
                "The loss covers all V rows of the embedding, as in transformers. \
                 The tokenizer's image token has no row, so a prompt or a token file \
                 with it is refused."
            }
            false => {
                "The loss covers all V rows of the embedding, as in transformers. \
                 The tokenizer's image token has a row, but the model gets no image \
                 in its place."
            }
        },
    );

    s += &format!(
        "const V = {};\n\
         const C = {};  const L = {};  const NH = {};  const HS = {};  const R = HS / 2;   // head_dim\n\
         const NKV = {};  const G = NH / NKV;  const QC = NH * HS;  const KC = NKV * HS;   // key/value heads, group size, query and key/value channels\n\
         const H = {};\n\
         const THETA = {:?};   // rope_theta, for the layers with full attention\n\
         const LOCAL_THETA = {:?};   // rope_local_base_freq, for the layers with a sliding window\n\
         const SCALE = 1.0 / sqrt({:?});   // query_pre_attn_scalar ** -0.5\n\
         const B = {};  const T = {};\n",
        c.vocab,
        c.hidden,
        c.layers,
        c.heads,
        c.head,
        c.kv_heads,
        c.mlp,
        c.rope.base,
        c.local_rope.base,
        c.scalar,
        o.batch,
        o.context
    );
    if c.rope.factor != 1.0 {
        s += &format!(
            "const FACTOR = {:?};   // linear RoPE scaling of the layers with full attention\n",
            c.rope.factor
        );
    }
    if c.local_rope.factor != 1.0 {
        s += &format!(
            "const LOCAL_FACTOR = {:?};   // linear RoPE scaling of the layers with a sliding window\n",
            c.local_rope.factor
        );
    }
    if full.len() < c.full.len() {
        s += &format!("const WINDOW = {};   // sliding_window\n", c.window);
    }
    if let Some(lora) = lora {
        s += &lora_consts(lora);
    }
    s += "\n";

    // The norms start at 0, since they scale by 1 + w. The other
    // initializers are those of transformers.
    let std = "normal(0.02)";
    let layer = |w: &str| format!("\"model.layers.{{}}.{w}\"");
    let mut params: Vec<(&str, &str, &str, String)> = vec![
        (
            "wte",
            "f32[V, C]",
            std,
            "\"model.embed_tokens.weight\"".into(),
        ),
        (
            "attn_norm",
            "f32[L, C]",
            "zeros",
            layer("input_layernorm.weight"),
        ),
        (
            "q_w",
            "f32[L, QC, C]",
            std,
            layer("self_attn.q_proj.weight"),
        ),
        (
            "k_w",
            "f32[L, KC, C]",
            std,
            layer("self_attn.k_proj.weight"),
        ),
        (
            "v_w",
            "f32[L, KC, C]",
            std,
            layer("self_attn.v_proj.weight"),
        ),
        (
            "q_norm",
            "f32[L, HS]",
            "zeros",
            layer("self_attn.q_norm.weight"),
        ),
        (
            "k_norm",
            "f32[L, HS]",
            "zeros",
            layer("self_attn.k_norm.weight"),
        ),
        (
            "o_w",
            "f32[L, C, QC]",
            std,
            layer("self_attn.o_proj.weight"),
        ),
        (
            "attn_out_norm",
            "f32[L, C]",
            "zeros",
            layer("post_attention_layernorm.weight"),
        ),
        (
            "mlp_norm",
            "f32[L, C]",
            "zeros",
            layer("pre_feedforward_layernorm.weight"),
        ),
        ("gate_w", "f32[L, H, C]", std, layer("mlp.gate_proj.weight")),
        ("up_w", "f32[L, H, C]", std, layer("mlp.up_proj.weight")),
        ("down_w", "f32[L, C, H]", std, layer("mlp.down_proj.weight")),
        (
            "mlp_out_norm",
            "f32[L, C]",
            "zeros",
            layer("post_feedforward_layernorm.weight"),
        ),
        ("norm_w", "f32[C]", "zeros", "\"model.norm.weight\"".into()),
    ];
    if !c.tied {
        params.push(("lm_head", "f32[V, C]", std, "\"lm_head.weight\"".into()));
    }
    s += &model_block("Gemma3", &params, lora, false);

    s += &format!(
        "
// Gemma's RMSNorm scales by 1 + w, so a weight of 0 keeps the normalized
// value.
fn rmsnorm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {:e}) * (1.0 + w);
}}
",
        c.eps
    );
    s += r#"
// GELU with the tanh approximation, transformers' gelu_pytorch_tanh.
fn gelu[..S](x: f32[..S]) -> f32[..S] {
  return 0.5 * x * (1.0 + tanh(sqrt(2.0 / pi) * (x + 0.044715 * x * x * x)));
}

// RoPE as in Hugging Face's Gemma 3: the pair (x[i], x[i+R]) of a head
// turns by the angle pos * base^(-i/R)."#;
    s += &attention_fns("SCALE", true);
    if lora.is_some() {
        s += LORA_FN;
    }

    s += &forward(c, &full, lora);
    let frozen = lora.map(|l| match c.tied {
        true => ("wte, *_norm, *_w".to_string(), l.weights),
        false => ("wte, *_norm, *_w, lm_head".to_string(), l.weights),
    });
    s += &train_block("Gemma3", w.weights, frozen, o.tune, ["", ""]);
    s
}

/// The layer function and the forward function. `full` holds the layers
/// with full attention.
fn forward(c: &Config, full: &[u64], lora: Option<&Lora>) -> String {
    let angle = |local: &str, rope: &Rope| {
        let angle = format!("pos * exp(arange(R) * (-log({local}THETA) / R))");
        match rope.factor {
            1.0 => angle,
            _ => format!("{angle} / {local}FACTOR"),
        }
    };
    let n_full = full.len() as u64;
    // The lines of the shared helpers are indented for a loop body.
    let qk_norm: String = (qk_norm_lines(lora).lines())
        .map(|l| format!("{}\n", &l[2..]))
        .collect();
    let (v, o) = (linear(lora, "v", "h"), linear(lora, "o", "a"));
    let (gate, up) = (linear(lora, "gate", "h"), linear(lora, "up", "h"));
    let adapts = |t: &str| lora.is_some_and(|l| l.adapts(t));
    let mlp = match ["gate", "up", "down"].iter().any(|t| adapts(t)) {
        true => format!(
            "  let g = gelu({gate})\n        * ({up});\n  let y = {};",
            linear(lora, "down", "g")
        ),
        false => format!("  let y = (gelu({gate}) * ({up})) @ m.down_w[l].T;"),
    };
    let mut s = format!(
        "
// Layer l. Its attention turns RoPE by ct and st, and each query sees the
// last `window` tokens up to its own.
fn layer(m: Gemma3, x: f32[B, T, C], l: int, ct: f32[T, R], st: f32[T, R], window: int) -> f32[B, T, C] {{
  let h = rmsnorm(x, m.attn_norm[l]);
{qk_norm}  let a = attention(q, k, {v}, ct, st, window);
  let x = x + rmsnorm({o}, m.attn_out_norm[l]);
  let h = rmsnorm(x, m.mlp_norm[l]);
{mlp}
  return x + rmsnorm(y, m.mlp_out_norm[l]);
}}

fn forward(m: Gemma3, idx: i32[B, T]) -> f32[B, T, V] {{
  let pos = arange(T).reshape(T, 1);
"
    );
    let mixed = n_full > 0 && n_full < c.layers;
    if mixed {
        s += &format!(
            "  // The angles of the layers with full attention and of those with a
  // sliding window.
  let global = {};   // [T, R]
  let local = {};
  let ct_g = cos(global);  let st_g = sin(global);
  let ct_l = cos(local);  let st_l = sin(local);
",
            angle("", &c.rope),
            angle("LOCAL_", &c.local_rope),
        );
    } else {
        let angle = match n_full {
            0 => angle("LOCAL_", &c.local_rope),
            _ => angle("", &c.rope),
        };
        s += &format!(
            "  let angle = {};   // [T, R]\n  let ct = cos(angle);\n  let st = sin(angle);\n",
            angle
        );
    }
    s += "  var x = m.wte[idx] * sqrt(C);                                  // scaled as transformers scales it\n";
    if mixed {
        s += "  // The layers with full attention see all T tokens, the others the last WINDOW.\n";
    }
    // One loop for each run of layers of the same kind.
    let mut l = 0;
    while l < c.full.len() {
        let kind = c.full[l];
        let end = l + c.full[l..].iter().take_while(|&&f| f == kind).count();
        let args = match (mixed, kind) {
            (true, true) => "ct_g, st_g, T",
            (true, false) => "ct_l, st_l, WINDOW",
            (false, true) => "ct, st, T",
            (false, false) => "ct, st, WINDOW",
        };
        let range = match (l, end) {
            (0, e) if e == c.full.len() => "0..L".to_string(),
            (a, e) => format!("{a}..{e}"),
        };
        s += &format!("  for l in {range} {{ x = layer(m, x, l, {args}); }}\n");
        l = end;
    }
    let head = if c.tied {
        "m.wte.T;               // tied LM head"
    } else {
        "m.lm_head.T;"
    };
    s += &format!("  return rmsnorm(x, m.norm_w) @ {head}\n}}\n");
    s
}

#[cfg(test)]
mod tests {
    use super::super::{hf_longest, hf_program};
    use super::*;

    fn opts() -> NewOptions {
        NewOptions {
            batch: 4,
            context: 128,
            file: "model.frugl".into(),
            sharded: false,
            lora: None,
            tune: crate::Tune::Text,
        }
    }

    /// The config.json of gemma-3-270m, without the fields of its tokens.
    const GEMMA3_270M: &str = r#"{
      "_sliding_window_pattern": 6, "architectures": ["Gemma3ForCausalLM"],
      "attention_bias": false, "attention_dropout": 0.0, "attn_logit_softcapping": null,
      "final_logit_softcapping": null, "head_dim": 256, "hidden_activation": "gelu_pytorch_tanh",
      "hidden_size": 640, "initializer_range": 0.02, "intermediate_size": 2048,
      "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
        "sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
        "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
        "full_attention", "sliding_attention", "sliding_attention", "sliding_attention",
        "sliding_attention", "sliding_attention", "full_attention"],
      "max_position_embeddings": 32768, "model_type": "gemma3_text",
      "num_attention_heads": 4, "num_hidden_layers": 18, "num_key_value_heads": 1,
      "query_pre_attn_scalar": 256, "rms_norm_eps": 1e-06, "rope_local_base_freq": 10000.0,
      "rope_scaling": null, "rope_theta": 1000000.0, "sliding_window": 512,
      "use_bidirectional_attention": false, "vocab_size": 262144}"#;

    /// `GEMMA3_270M` with `edit`, a JSON member, added or replacing the
    /// member of the same name.
    fn edited(edit: &str) -> String {
        let name = edit.split('"').nth(1).unwrap();
        let mut s = GEMMA3_270M.to_string();
        if let Some(at) = s.find(&format!("\"{name}\"")) {
            let value = at + name.len() + 3;
            let end = match s[value..].trim_start().as_bytes()[0] {
                b'[' => value + s[value..].find(']').unwrap() + 1,
                _ => value + s[value..].find([',', '}']).unwrap(),
            };
            s.replace_range(at..end, edit);
        } else {
            s = s.replacen('{', &format!("{{{edit},"), 1);
        }
        s
    }

    fn compile(src: &str) -> frugl_front::Module {
        frugl_front::compile(src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", src)))
    }

    #[test]
    fn gemma3_270m_compiles_with_its_param_count() {
        let src = hf_program(GEMMA3_270M.as_bytes(), &opts()).unwrap();
        // The header comment as one line.
        let header: Vec<&str> = (src.lines())
            .take_while(|l| l.starts_with("//"))
            .map(|l| l[2..].trim())
            .collect();
        let header = header.join(" ");
        assert!(header.contains("268,098,176 params"), "{header}");
        assert!(header.contains("4 query heads over 1 key/value head of 256 channels"));
        assert!(header.contains("base 1000000 in the 3 layers with full attention"));
        assert!(header.contains("base 10000 in the 15 with a sliding window of 512 tokens"));
        assert!(src.contains("const SCALE = 1.0 / sqrt(256.0);"));
        assert!(src.contains("+ 1e-6) * (1.0 + w);"));
        assert!(src.contains("const WINDOW = 512;"));
        assert!(src.contains("  for l in 0..5 { x = layer(m, x, l, ct_l, st_l, WINDOW); }\n  for l in 5..6 { x = layer(m, x, l, ct_g, st_g, T); }\n"));
        let m = compile(&src);
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        assert_eq!(n, 268_098_176);
        assert!(m.train.is_some() && m.step.is_some());
    }

    /// LoRA on all seven linear layers of gemma-3-270m: an update of each
    /// in every layer that `frugl export --merge-lora` finds, and every
    /// param of the program without LoRA frozen, untied or not.
    #[test]
    fn lora_adapts_every_linear_layer() {
        for config in [
            GEMMA3_270M.to_string(),
            edited(r#""tie_word_embeddings": false"#),
        ] {
            let base = compile(&hf_program(config.as_bytes(), &opts()).unwrap());
            let o = NewOptions {
                lora: Some(Lora {
                    rank: 16,
                    alpha: 32.0,
                    targets: Lora::targets("all").unwrap(),
                    weights: Default::default(),
                }),
                ..opts()
            };
            let m = compile(&hf_program(config.as_bytes(), &o).unwrap());
            // q (640 to 1024), k and v (640 to 256), o (1024 to 640) and
            // gate, up and down (640 to 2048) in 18 layers.
            let added = 18 * 16 * (2 * 1664 + 2 * 896 + 3 * 2688);
            let count = |m: &frugl_front::Module| -> usize {
                m.graph.params.iter().map(|p| p.ty.elems()).sum()
            };
            assert_eq!(count(&m), count(&base) + added);
            let names: Vec<&str> = base.graph.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(m.train.as_ref().unwrap().frozen, names);
            let updates = crate::lora::updates(&m.graph).unwrap();
            assert_eq!(updates.len(), 7 * 18);
        }
    }

    #[test]
    fn older_and_newer_configs_give_the_same_program() {
        let want = hf_program(GEMMA3_270M.as_bytes(), &opts()).unwrap();
        // Older configs give the layers by a pattern: every sixth one has
        // full attention.
        let at = GEMMA3_270M.find(r#""layer_types""#).unwrap();
        let end = at + GEMMA3_270M[at..].find("],").unwrap() + 2;
        let pattern = GEMMA3_270M.replace(&GEMMA3_270M[at..end], "").replace(
            r#""_sliding_window_pattern""#,
            r#""sliding_window_pattern""#,
        );
        assert!(!pattern.contains("layer_types"));
        assert_eq!(hf_program(pattern.as_bytes(), &opts()).unwrap(), want);
        // Newer configs give the RoPE bases by layer type.
        let newer = edited(
            r#""rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1000000.0},
              "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}}"#,
        )
        .replace(r#""rope_theta": 1000000.0,"#, "")
        .replace(r#""rope_local_base_freq": 10000.0,"#, "");
        assert_eq!(hf_program(newer.as_bytes(), &opts()).unwrap(), want);
    }

    /// The `text_config` of google/gemma-3-4b-it, 12b-it and 27b-it, which
    /// leave out the fields that have transformers' defaults.
    const LARGER: [(&str, u64); 3] = [
        (
            r#"{"hidden_size": 2560, "intermediate_size": 10240, "model_type": "gemma3_text",
                "num_hidden_layers": 34, "rope_scaling": {"factor": 8.0, "rope_type": "linear"},
                "sliding_window": 1024}"#,
            3_880_263_168,
        ),
        (
            r#"{"hidden_size": 3840, "intermediate_size": 15360, "model_type": "gemma3_text",
                "num_attention_heads": 16, "num_hidden_layers": 48, "num_key_value_heads": 8,
                "rope_scaling": {"factor": 8.0, "rope_type": "linear"}, "sliding_window": 1024}"#,
            11_766_034_176,
        ),
        (
            r#"{"head_dim": 128, "hidden_size": 5376, "intermediate_size": 21504,
                "model_type": "gemma3_text", "num_attention_heads": 32, "num_hidden_layers": 62,
                "num_key_value_heads": 16, "query_pre_attn_scalar": 168,
                "rope_scaling": {"factor": 8.0, "rope_type": "linear"}, "sliding_window": 1024}"#,
            27_009_346_304,
        ),
    ];

    /// The config.json of a multimodal Gemma 3 around `text`.
    fn multimodal(text: &str) -> String {
        format!(
            r#"{{"architectures": ["Gemma3ForConditionalGeneration"], "eos_token_id": [1, 106],
                "model_type": "gemma3", "text_config": {text},
                "vision_config": {{"model_type": "siglip_vision_model"}}}}"#
        )
    }

    /// The counts are those of the text tensors in the files of the three
    /// models.
    #[test]
    fn the_larger_sizes_compile_with_their_param_counts() {
        for (text, params) in LARGER {
            let src = hf_program(multimodal(text).as_bytes(), &opts()).unwrap();
            assert!(src.starts_with("// The config.json is that of a Gemma3ForConditionalGen"));
            assert!(src.contains("const FACTOR = 8.0;") && src.contains("const WINDOW = 1024;"));
            assert!(
                src.contains("let global = pos * exp(arange(R) * (-log(THETA) / R)) / FACTOR;")
            );
            assert!(src.contains("let local = pos * exp(arange(R) * (-log(LOCAL_THETA) / R));"));
            let m = compile(&src);
            let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
            assert_eq!(n as u64, params);
        }
        let last = hf_program(multimodal(LARGER[2].0).as_bytes(), &opts()).unwrap();
        assert!(last.contains("const SCALE = 1.0 / sqrt(168.0);"));
    }

    /// Newer configs give the scaling in `rope_parameters`, for either kind
    /// of layer.
    #[test]
    fn linear_rope_scaling_is_read_from_either_field() {
        let scaled = |edit: &str| hf_program(edited(edit).as_bytes(), &opts()).unwrap();
        let old = scaled(r#""rope_scaling": {"rope_type": "linear", "factor": 8.0}"#);
        assert!(old.contains("const FACTOR = 8.0;") && !old.contains("LOCAL_FACTOR"));
        let new = scaled(
            r#""rope_parameters": {"full_attention": {"rope_type": "linear", "factor": 8.0}}"#,
        );
        assert_eq!(new, old);
        let local = scaled(
            r#""rope_parameters": {"sliding_attention": {"rope_type": "linear", "factor": 2}}"#,
        );
        assert!(local.contains("(-log(LOCAL_THETA) / R)) / LOCAL_FACTOR;"));
        assert!(!local.contains("const FACTOR"));
        compile(&local);
    }

    #[test]
    fn multimodal_configs_that_frugl_cannot_follow_are_refused() {
        let config = multimodal(LARGER[0].0);
        for (from, to, error) in [
            (
                r#""model_type": "gemma3","#,
                r#""quantization_config": {"bits": 4},"#,
                "`quantization_config` is set",
            ),
            (
                r#""text_config""#,
                r#""text""#,
                "the config has no `text_config` object",
            ),
            (
                "gemma3_text",
                "llama",
                "`text_config.model_type` is not gemma3_text",
            ),
            (
                r#""sliding_window": 1024"#,
                r#""final_logit_softcapping": 30.0"#,
                "`final_logit_softcapping` is set",
            ),
        ] {
            assert!(config.contains(from));
            let e = hf_program(config.replace(from, to).as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(error), "{e}");
        }
    }

    #[test]
    fn untied_and_uniform_models_compile() {
        let untied = edited(r#""tie_word_embeddings": false"#);
        let src = hf_program(untied.as_bytes(), &opts()).unwrap();
        assert!(src.contains("\"lm_head.weight\"") && src.contains("a separate LM head"));
        compile(&src);
        let full = edited(&format!(
            r#""layer_types": [{}]"#,
            ["\"full_attention\""; 18].join(", ")
        ));
        let src = hf_program(full.as_bytes(), &opts()).unwrap();
        assert!(src.contains("full attention in every layer") && !src.contains("WINDOW"));
        assert!(src.contains("for l in 0..L { x = layer(m, x, l, ct, st, T); }"));
        assert!(src.contains("let angle = pos * exp(arange(R) * (-log(THETA) / R));"));
        compile(&src);
        let src = hf_program(full.replace("full", "sliding").as_bytes(), &opts()).unwrap();
        assert!(src.contains("let angle = pos * exp(arange(R) * (-log(LOCAL_THETA) / R));"));
    }

    /// The windows of the causal masks of the forward graph, in order.
    fn windows(src: &str) -> Vec<Option<usize>> {
        let nodes = compile(src).graph.nodes;
        (nodes.iter())
            .filter_map(|n| match n.op {
                frugl_ir::Op::CausalMask { window, .. } => Some(window),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn layers_with_a_sliding_window_mask_it_past_the_window() {
        let long = NewOptions {
            batch: 1,
            context: 1024,
            ..opts()
        };
        let src = hf_program(GEMMA3_270M.as_bytes(), &long).unwrap();
        let want: Vec<_> = (0..18).map(|l| (l % 6 != 5).then_some(512)).collect();
        assert_eq!(windows(&src), want);
        // A window as long as the context masks nothing more.
        let short = hf_program(GEMMA3_270M.as_bytes(), &opts()).unwrap();
        assert_eq!(windows(&short), vec![None; 18]);
        assert_eq!(hf_longest(GEMMA3_270M.as_bytes()), Ok(Some(32768)));
    }

    #[test]
    fn refusals_name_the_field() {
        for (edit, field) in [
            (
                r#""rope_scaling": {"rope_type": "dynamic", "factor": 8.0}"#,
                "`rope_scaling.rope_type` is dynamic",
            ),
            (
                r#""rope_scaling": {"rope_type": "linear"}"#,
                "`rope_scaling.rope_type` is linear without `factor`",
            ),
            (
                r#""rope_scaling": {"rope_type": "linear", "factor": 0}"#,
                "`rope_scaling.factor` is not a number above 0",
            ),
            (
                r#""rope_parameters": {"full_attention": {"rope_type": "yarn", "factor": 8.0}}"#,
                "`rope_parameters.full_attention.rope_type` is yarn",
            ),
            (
                r#""rope_parameters": {"rope_type": "default"}"#,
                "`rope_parameters.rope_type` is not full_attention or sliding_attention",
            ),
            (
                r#""final_logit_softcapping": 30.0"#,
                "`final_logit_softcapping` is set",
            ),
            (
                r#""attn_logit_softcapping": 50.0"#,
                "`attn_logit_softcapping` is set",
            ),
            (
                r#""use_bidirectional_attention": true"#,
                "`use_bidirectional_attention` is true",
            ),
            (
                r#""hidden_activation": "gelu""#,
                "`hidden_activation` is not gelu_pytorch_tanh",
            ),
            (r#""attention_bias": true"#, "`attention_bias` is true"),
            (
                r#""attention_dropout": 0.1"#,
                "`attention_dropout` is not 0",
            ),
            (
                r#""query_pre_attn_scalar": 0"#,
                "`query_pre_attn_scalar` is not a number above 0",
            ),
            (
                r#""layer_types": ["full_attention"]"#,
                "`layer_types` does not name the 18 layers",
            ),
            (
                r#""quantization_config": {"bits": 4}"#,
                "`quantization_config` is set",
            ),
            (
                r#""quantization": {"group_size": 32, "bits": 4}"#,
                "`quantization` is set",
            ),
            (
                r#""num_key_value_heads": 3"#,
                "is not a multiple of `num_key_value_heads` 3",
            ),
            (r#""head_dim": 255"#, "`head_dim` is 255"),
        ] {
            let e = hf_program(edited(edit).as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(field), "{edit}: {e}");
        }
        let chunked = edited(r#""layer_types": ["chunked_attention"]"#)
            .replace(r#""num_hidden_layers": 18"#, r#""num_hidden_layers": 1"#);
        let e = hf_program(chunked.as_bytes(), &opts()).unwrap_err();
        assert!(e.contains("names a layer other than"), "{e}");
    }
}
