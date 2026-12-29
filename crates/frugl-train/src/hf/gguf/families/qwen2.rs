//! Qwen2 and Qwen2.5 without experts.

use super::*;

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    let mut c = f.common("Qwen2ForCausalLM", "qwen2")?;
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
    fn a_qwen2_comes_back_with_its_biases() {
        let config = r#"{"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
            "hidden_size": 64, "intermediate_size": 64, "num_attention_heads": 2,
            "num_key_value_heads": 1, "num_hidden_layers": 2,
            "rms_norm_eps": 1e-06, "max_position_embeddings": 4096, "rope_theta": 1000000.0,
            "tie_word_embeddings": true, "vocab_size": 7}"#;
        comes_back("qwen2", config, QWEN2_PATTERN);
    }
}
