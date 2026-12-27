//! What an OLMo 2, `Olmo2ForCausalLM`, has in the place of a Llama's layers:
//! RMSNorm after the attention and after the MLP and none before them, and
//! RMSNorm on the queries and on the keys of all heads together. The other
//! parts are those of [`super::program`]. The layers of an OLMo 3 are the same.

use super::{Lora, linear};

/// The `rms_norm_eps` of a config that gives none, as in transformers'
/// `Olmo2Config`.
pub(super) const EPS: f64 = 1e-5;

/// The `sliding_window` and the `rope_theta` of an OLMo 3 that gives none.
pub(super) const WINDOWS: (u64, f64) = (4096, 500_000.0);

/// The params of the norms: the name of each, its type and its tensor in a
/// layer.
pub(super) const NORMS: [(&str, &str, &str); 4] = [
    ("q_norm", "f32[L, QC]", "self_attn.q_norm.weight"),
    ("k_norm", "f32[L, KC]", "self_attn.k_norm.weight"),
    (
        "attn_out_norm",
        "f32[L, C]",
        "post_attention_layernorm.weight",
    ),
    (
        "mlp_out_norm",
        "f32[L, C]",
        "post_feedforward_layernorm.weight",
    ),
];

/// The loop of `forward` over the layers. `turn` ends the arguments of `attention`.
pub(super) fn layers(lora: Option<&Lora>, turn: &str) -> String {
    let linear = |t: &str, x: &str| linear(lora, t, x);
    format!(
        "  for l in 0..L {{
    let q = rmsnorm({q}, m.q_norm[l]);
    let k = rmsnorm({k}, m.k_norm[l]);
    let a = attention(q, k, {v}, {turn});
    x = x + rmsnorm({o}, m.attn_out_norm[l]);
    let g = silu({gate}) * ({up});
    x = x + rmsnorm({down}, m.mlp_out_norm[l]);
  }}
",
        q = linear("q", "x"),
        k = linear("k", "x"),
        v = linear("v", "x"),
        o = linear("o", "a"),
        gate = linear("gate", "x"),
        up = linear("up", "x"),
        down = linear("down", "g"),
    )
}

#[cfg(test)]
mod tests {
    use super::super::tests::{compile, opts, param_count};
    use super::super::{hf_longest, hf_program};

    /// The fields of OLMo-2-0425-1B-Instruct's config.json that the program
    /// reads. The count is that of the tensors in the model's file.
    #[test]
    fn olmo2_compiles_with_its_param_count() {
        let config = r#"{"architectures": ["Olmo2ForCausalLM"], "attention_bias": false,
          "attention_dropout": 0.0, "hidden_act": "silu", "hidden_size": 2048,
          "intermediate_size": 8192, "max_position_embeddings": 4096,
          "num_attention_heads": 16, "num_hidden_layers": 16, "num_key_value_heads": 16,
          "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 500000,
          "tie_word_embeddings": false, "vocab_size": 100352}"#;
        let src = hf_program(config.as_bytes(), &opts()).unwrap();
        assert!(src.contains("1,484,916,736 params"), "{src}");
        assert_eq!(param_count(&compile(&src)), 1_484_916_736);
        assert_eq!(hf_longest(config.as_bytes()), Ok(Some(4096)));
        // A config leaves out what is the default of its class.
        let short = config.replace(r#""rms_norm_eps": 1e-06, "#, "");
        let src = hf_program(short.as_bytes(), &opts()).unwrap();
        assert!(src.contains("+ 1e-5)"), "{src}");
    }
}
