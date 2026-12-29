//! Qwen3 without experts.

use super::*;

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    let mut c = f.common("Qwen3ForCausalLM", "qwen3")?;
    c.extend([
        ("intermediate_size", f.n("feed_forward_length")?.to_string()),
        (
            "num_key_value_heads",
            f.n("attention.head_count_kv")?.to_string(),
        ),
        ("rope_theta", f.number("rope.freq_base")?.to_string()),
    ]);
    of_config(object(&c))
}

#[cfg(test)]
mod tests {
    use super::super::tests::comes_back;
    use crate::tokenizer::QWEN2_PATTERN;

    #[test]
    fn a_qwen3_comes_back() {
        let config = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
            "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 32, "num_hidden_layers": 2,
            "rms_norm_eps": 1e-06, "max_position_embeddings": 4096, "rope_theta": 1000000.0,
            "tie_word_embeddings": false, "vocab_size": 7}"#;
        let back = comes_back("qwen3", config, QWEN2_PATTERN);
        assert!(back.get("head_dim").unwrap().as_f64() == Some(32.0));
    }
}
