//! Qwen3 with a mixture of experts.

use super::*;

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    // Of layers without experts and of shared experts, which it does not have.
    f.knows(&["feed_forward_length", "expert_shared_feed_forward_length"]);
    let mut c = f.common("Qwen3MoeForCausalLM", "qwen3_moe")?;
    let mlp = f.n("expert_feed_forward_length")?;
    c.extend([
        // No layer is without experts.
        ("intermediate_size", mlp.to_string()),
        ("moe_intermediate_size", mlp.to_string()),
        ("num_experts", f.n("expert_count")?.to_string()),
        ("num_experts_per_tok", f.n("expert_used_count")?.to_string()),
        ("norm_topk_prob", true.to_string()),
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
    fn a_qwen3_with_experts_comes_back() {
        let config = r#"{"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
            "hidden_size": 32, "intermediate_size": 64, "moe_intermediate_size": 64,
            "num_experts": 4, "num_experts_per_tok": 2, "norm_topk_prob": true,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "num_hidden_layers": 2, "rms_norm_eps": 1e-06, "max_position_embeddings": 4096,
            "rope_theta": 1000000.0, "tie_word_embeddings": false, "vocab_size": 7}"#;
        let back = comes_back("qwen3moe", config, QWEN2_PATTERN);
        assert!(back.get("num_experts").unwrap().as_f64() == Some(4.0));
    }
}
