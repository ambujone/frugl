//! Qwen3 with a mixture of experts.

use super::*;

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    // Of layers without experts and of shared experts, which it does not have.
    f.knows(&["feed_forward_length", "expert_shared_feed_forward_length"]);
    let mut c = f.common("Qwen3MoeForCausalLM", "qwen3_moe")?;
    let mlp = f.n("expert_feed_forward_length")?;
    // Before memory for a name of each expert is taken.
    let experts = f.size(&[f.n("expert_count")?])?;
    for l in 0..f.layers()? {
        let name = format!("blk.{l}.ffn_gate_exps.weight");
        if h.tensor(&name)?.shape.first() != Some(&experts) {
            return Err(format!("`{name}` does not have {experts} experts"));
        }
    }
    c.extend([
        // No layer is without experts.
        ("intermediate_size", mlp.to_string()),
        ("moe_intermediate_size", mlp.to_string()),
        ("num_experts", experts.to_string()),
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
    use super::super::tests::{LLAMA_LAYER, comes_back, reads_with};
    use super::*;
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

    #[test]
    fn more_experts_than_the_file_has_are_refused() {
        let n = Value::U32;
        let meta = vec![
            ("block_count", n(1)),
            ("context_length", n(64)),
            ("embedding_length", n(32)),
            ("attention.head_count", n(2)),
            ("attention.head_count_kv", n(1)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("rope.freq_base", Value::F32(1e6)),
            ("expert_count", n(1 << 30)),
            ("expert_used_count", n(2)),
            ("expert_feed_forward_length", n(64)),
        ];
        let mut tensors: Vec<_> = (LLAMA_LAYER.iter())
            .map(|(name, shape)| (format!("{name}.weight"), shape.to_vec(), 0.0))
            .collect();
        tensors.push(("blk.0.ffn_gate_exps.weight".into(), vec![4, 64, 32], 0.0));
        let e = reads_with("qwen3moe", "qwen2", meta, &tensors).unwrap_err();
        assert!(e.contains("does not have 1073741824 experts"), "{e}");
    }
}
