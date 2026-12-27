//! What the program of a Llama gets when its layers differ in how far they see:
//! those with full attention read every token and the others a sliding window, each
//! kind with a RoPE of its own. `AionInstructForCausalLM` and `Olmo3ForCausalLM` are
//! such models. [`Yarn`] is the RoPE scaling of long contexts, for any model.

use super::gemma3::{count, full_layers, positive};
use super::refused;
use crate::json::Json;

/// The layers of a model with two kinds of attention.
#[derive(Clone, PartialEq, Debug)]
pub(super) struct Kinds {
    /// Which layers have full attention.
    full: Vec<bool>,
    /// The tokens that the others see: `sliding_window`.
    window: u64,
    /// The base of RoPE in those.
    theta: f64,
}

/// The config of a model with both kinds: the kinds and the RoPE of the layers with
/// full attention. `default` is the window and the base of its class. A class with
/// `pattern` has full attention in every fourth layer unless the config names the
/// layers and may give one RoPE for the layers with full attention next to
/// `rope_theta`. The others give both.
pub(super) fn read(
    j: &Json,
    layers: u64,
    default: (u64, f64),
    pattern: bool,
) -> Result<(Kinds, Json), String> {
    let full = match full_layers(j, layers, "sliding_attention")? {
        Some(full) => full,
        None if pattern => (1..=layers).map(|l| l.is_multiple_of(4)).collect(),
        None => vec![true; layers as usize],
    };
    let base = positive(j, "", "rope_theta", default.1)?;
    let both = j.get("rope_parameters").filter(|p| **p != Json::Null);
    let of = |kind| both.and_then(|p| p.get(kind));
    let nested = of("full_attention").or(of("sliding_attention")).is_some();
    let (rope, local) = match (nested, j.get("rope_scaling").filter(|s| **s != Json::Null)) {
        (true, None) => (of("full_attention").cloned(), of("sliding_attention")),
        (false, scaling) if pattern && both.is_none() => (scaling.cloned(), None),
        _ => {
            let why = "does not give RoPE for full_attention and for sliding_attention";
            return Err(refused("rope_parameters", why));
        }
    };
    let mut rope = rope.unwrap_or(Json::Obj(Vec::new()));
    // transformers reads neither of these where such a config has them.
    if rope.get("type").is_some() && rope.get("rope_type").is_none() {
        return Err(refused("type", "is set for RoPE without `rope_type`"));
    }
    let whole = both.and_then(|p| p.get("truncate"));
    if rope.get("truncate").or(whole) == Some(&Json::Bool(false)) {
        return Err(refused("truncate", "is false for RoPE"));
    }
    if rope.get("rope_theta").is_none()
        && let Json::Obj(members) = &mut rope
    {
        members.push(("rope_theta".into(), Json::Num(format!("{base:?}"))));
    }
    // transformers reads the `rope_theta` of an OLMo 3 for the layers with full
    // attention only.
    let mut theta = if pattern { default.1 } else { base };
    if let Some(local) = local {
        let at = "rope_parameters.sliding_attention.";
        theta = positive(local, at, "rope_theta", theta)?;
        let kind = local.get("rope_type").or(local.get("type"));
        if kind.is_some_and(|t| t.as_str() != Some("default")) {
            return Err(refused(&format!("{at}rope_type"), "is not default"));
        }
        if positive(local, at, "partial_rotary_factor", 1.0)? != 1.0 {
            return Err(refused(&format!("{at}partial_rotary_factor"), "is not 1"));
        }
    }
    let window = count(j, "sliding_window", default.0)?;
    let kinds = Kinds {
        full,
        window,
        theta,
    };
    Ok((kinds, rope))
}

impl Kinds {
    /// What the header comment says about the layers.
    pub(super) fn describe(&self) -> String {
        let local = self.full.iter().filter(|f| !**f).count();
        format!(
            " in the {} layers with full attention, RoPE with base {} in the {local} that see \
             the last {} tokens",
            self.full.len() - local,
            self.theta,
            self.window
        )
    }

    pub(super) fn consts(&self) -> String {
        format!(
            "const WINDOW = {};  const LOCAL_THETA = {:?};   \
             // sliding_window and the rope_theta of the layers that have it\n",
            self.window, self.theta
        )
    }

    /// The lines of `forward` before the loops: the angles of the layers with a window.
    pub(super) const ANGLES: &str = "  // The angles of the layers with a sliding window.
  let local = arange(T).reshape(T, 1) * exp(arange(R) * (-log(LOCAL_THETA) / R));
  let ct_l = cos(local);
  let st_l = sin(local);
";

    /// The function of a layer of the model `m`, whose lines are the body of the loop
    /// `layers`, and a loop over each run of layers of one kind.
    pub(super) fn split(&self, m: &str, layers: &str) -> (String, String) {
        let body = layers.trim_start_matches("  for l in 0..L {\n");
        let body = body.trim_end_matches("  }\n").replace("\n  ", "\n");
        let layer = format!(
            "
// Layer l. Its attention turns RoPE by ct and st and each token sees the last
// `window` ones up to its own.
fn layer(m: {m}, y: f32[B, T, C], l: int, ct: f32[T, R], st: f32[T, R], window: int) -> f32[B, T, C] {{
  var x = y;
{}  return x;
}}
",
            &body[2..]
        );
        let mut loops = String::new();
        let mut l = 0;
        for run in self.full.chunk_by(|a, b| a == b) {
            let args = match run[0] {
                true => "ct, st, T",
                false => "ct_l, st_l, WINDOW",
            };
            let end = l + run.len();
            loops += &format!("  for l in {l}..{end} {{ x = layer(m, x, l, {args}); }}\n");
            l = end;
        }
        (layer, loops)
    }
}

/// The fields of a `rope_type` yarn scaling, as transformers'
/// `_compute_yarn_parameters` reads them.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Yarn {
    /// How many times longer the context is than the one trained first.
    pub(super) factor: f64,
    /// The pairs of channels below the first keep their frequency and those above the
    /// second turn `factor` times slower.
    range: (f64, f64),
    /// What the cosines and the sines are scaled by.
    scale: f64,
}

impl Yarn {
    /// The scaling in `v`, the object of the config's `field`, of heads of `head`
    /// channels with the base `theta`.
    pub(super) fn read(field: &str, v: &Json, head: u64, theta: f64) -> Result<Yarn, String> {
        let at = format!("{field}.");
        for name in ["factor", "original_max_position_embeddings"] {
            if v.get(name).is_none_or(|x| *x == Json::Null) {
                let why = format!("is yarn without `{name}`");
                return Err(refused(&format!("{at}rope_type"), &why));
            }
        }
        for name in ["mscale", "mscale_all_dim"] {
            if v.get(name).is_some_and(|x| *x != Json::Null) {
                return Err(refused(&format!("{at}{name}"), "is set"));
            }
        }
        let set = |name| v.get(name).is_some_and(|x| *x != Json::Null);
        let get = |name, default| match set(name) {
            true => positive(v, &at, name, default),
            false => Ok(default),
        };
        let factor = get("factor", 1.0)?;
        if factor < 1.0 {
            return Err(refused(&format!("{at}factor"), "is below 1"));
        }
        let old = get("original_max_position_embeddings", 1.0)?;
        let turns = |beta: f64| {
            let pairs = (old / (beta * 2.0 * std::f64::consts::PI)).ln();
            head as f64 * pairs / (2.0 * theta.ln())
        };
        let (low, high) = (
            turns(get("beta_fast", 32.0)?),
            turns(get("beta_slow", 1.0)?),
        );
        let (low, high) = match v.get("truncate") {
            Some(Json::Bool(false)) => (low, high),
            _ => (low.floor(), high.ceil()),
        };
        let (low, high) = (low.max(0.0), high.min(head as f64 - 1.0));
        Ok(Yarn {
            factor,
            range: (low, if low == high { high + 0.001 } else { high }),
            scale: get("attention_factor", 0.1 * factor.ln() + 1.0)?,
        })
    }

    pub(super) fn consts(&self) -> String {
        format!(
            "const FACTOR = {:?};   // rope_scaling: how many times longer YaRN makes the context\n\
             const LOW = {:?};  const HIGH = {:?};   // pairs below LOW turn as before and those above HIGH FACTOR times slower\n\
             const TURN = {:?};   // what YaRN scales the cosines and the sines by\n",
            self.factor, self.range.0, self.range.1, self.scale
        )
    }

    pub(super) const FREQ_FN: &'static str = r#"
// The frequency of each pair of channels with YaRN, as transformers'
// `_compute_yarn_parameters` computes it. Between LOW and HIGH the two frequencies
// are blended.
fn rope_freq() -> f32[R] {
  let f = exp(arange(R) * (-log(THETA) / R));                 // THETA^(-i/R)
  let i = (arange(R) - LOW) / (HIGH - LOW);
  let slow = where(i < 0.0, 0.0, where(i > 1.0, 1.0, i));
  return f / FACTOR * slow + f * (1.0 - slow);
}
"#;
}

#[cfg(test)]
mod tests {
    use super::super::tests::{compile, opts, param_count};
    use super::super::{hf_longest, hf_program};

    /// The config.json of Aion-1.0-Instruct-2.3B without the fields that change
    /// nothing.
    const AION: &str = r#"{"architectures": ["AionInstructForCausalLM"],
      "attention_bias": false, "attention_dropout": 0.0, "head_dim": 128, "hidden_act": "silu",
      "hidden_size": 2048, "intermediate_size": 8192, "layer_types": ["sliding_attention",
      "sliding_attention", "full_attention"], "max_position_embeddings": 32768,
      "num_attention_heads": 24, "num_hidden_layers": 3, "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06, "rope_parameters": {"full_attention": {"beta_fast": 32.0,
      "beta_slow": 1.0, "factor": 16.0, "original_max_position_embeddings": 2048,
      "rope_theta": 32000, "rope_type": "yarn"}, "sliding_attention": {"rope_type": "default",
      "rope_theta": 32000}}, "sliding_window": 2048, "tie_word_embeddings": true,
      "vocab_size": 200029}"#;

    /// The count is that of the tensors in the model's file with all 28 layers.
    #[test]
    fn aion_compiles_with_its_param_count() {
        let types = ["\"sliding_attention\", \"full_attention\""; 14].join(", ");
        let whole = AION
            .replace("\"num_hidden_layers\": 3", "\"num_hidden_layers\": 28")
            .replace(
                "\"sliding_attention\",\n      \"sliding_attention\", \"full_attention\"",
                &types,
            );
        let src = hf_program(whole.as_bytes(), &opts()).unwrap();
        assert!(src.contains("2,288,831,488 params"), "{src}");
        assert_eq!(param_count(&compile(&src)), 2_288_831_488);
        assert_eq!(hf_longest(AION.as_bytes()), Ok(Some(32_768)));
        let src = hf_program(AION.as_bytes(), &opts()).unwrap();
        assert!(
            src.contains("const LOW = 14.0;  const HIGH = 36.0;"),
            "{src}"
        );
        assert!(src.contains("for l in 0..2 { x = layer(m, x, l, ct_l, st_l, WINDOW); }"));
        assert!(src.contains("for l in 2..3 { x = layer(m, x, l, ct, st, T); }"));
    }

    #[test]
    fn what_the_program_cannot_compute_is_refused() {
        for (from, to, field) in [
            (
                "\"rope_theta\": 32000}",
                "\"rope_theta\": 0}",
                "sliding_attention.rope_theta",
            ),
            (
                "\"rope_type\": \"default\"",
                "\"rope_type\": \"yarn\"",
                "sliding_attention.rope_type",
            ),
            (
                "\"rope_type\": \"yarn\"",
                "\"rope_type\": \"longrope\"",
                "rope_parameters.rope_type",
            ),
            (
                "\"rope_type\": \"default\"",
                "\"type\": \"linear\"",
                "sliding_attention.rope_type",
            ),
            ("\"rope_type\": \"yarn\"", "\"type\": \"yarn\"", "type"),
            (
                "\"factor\": 16.0",
                "\"factor\": 16.0, \"truncate\": false",
                "truncate",
            ),
            (
                "\"factor\": 16.0",
                "\"factor\": 0.5",
                "rope_parameters.factor",
            ),
            (
                "\"factor\": 16.0",
                "\"factor\": null",
                "rope_parameters.rope_type",
            ),
            (
                "\"factor\": 16.0",
                "\"factor\": 16.0, \"mscale\": 1.0",
                "rope_parameters.mscale",
            ),
            ("\"sliding_attention\",", "\"mamba\",", "layer_types"),
            ("\"rope_parameters\"", "\"rope\"", "rope_parameters"),
        ] {
            assert!(AION.contains(from), "{from}");
            let e = hf_program(AION.replacen(from, to, 1).as_bytes(), &opts()).unwrap_err();
            assert!(
                e.contains(&format!("`{field}` ")) || e.contains(field),
                "{to}: {e}"
            );
        }
    }

    /// Any model of the Llama family takes YaRN, in the field of either format.
    #[test]
    fn yarn_scales_the_rope_of_a_qwen3() {
        let of = |rope: &str| {
            format!(
                r#"{{"architectures": ["Qwen3ForCausalLM"], "head_dim": 128, "hidden_size": 1024,
                "intermediate_size": 3072, "num_attention_heads": 16, "num_hidden_layers": 2,
                "num_key_value_heads": 8, {rope}, "vocab_size": 512}}"#
            )
        };
        let yarn =
            r#""rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768"#;
        let old = of(&format!(
            r#""rope_theta": 1000000, "rope_scaling": {{{yarn}}}"#
        ));
        let new = of(&format!(
            r#""rope_parameters": {{"rope_theta": 1000000, {yarn}}}"#
        ));
        let src = hf_program(old.as_bytes(), &opts()).unwrap();
        assert_eq!(hf_program(new.as_bytes(), &opts()), Ok(src.clone()));
        assert!(src.contains("scaled by YaRN (factor 4)"), "{src}");
        assert!(src.contains("let ct = cos(angle) * TURN;"), "{src}");
        compile(&src);
        // The base next to the scaling counts more than that of the whole config.
        let inside = of(&format!(
            r#""rope_theta": 5, "rope_scaling": {{"rope_theta": 1000000, {yarn}}}"#
        ));
        assert_eq!(hf_program(inside.as_bytes(), &opts()), Ok(src));
        let refused = |rope: String, field: &str| {
            let e = hf_program(of(&rope).as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(field), "{e}");
        };
        refused(
            format!(r#""original_max_position_embeddings": 9, "rope_scaling": {{{yarn}}}"#),
            "`rope_scaling.original_max_position_embeddings` is not",
        );
        refused(
            format!(r#""rope_scaling": {{"partial_rotary_factor": 0.5, {yarn}}}"#),
            "`rope_scaling.partial_rotary_factor` is not 1",
        );
        refused(
            format!(
                r#""rope_parameters": {{"rope_theta": 1000000, {yarn}}}, "rope_scaling": {{{yarn}}}"#
            ),
            "`rope_scaling` differs",
        );
    }
}
