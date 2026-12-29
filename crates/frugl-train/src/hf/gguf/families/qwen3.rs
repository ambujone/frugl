//! Qwen3 without experts.

use super::*;

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    let yarn = f.yarn()?;
    f.whole_rope()?;
    let mut c = f.common("Qwen3ForCausalLM", "qwen3")?;
    c.extend([
        ("intermediate_size", f.n("feed_forward_length")?.to_string()),
        (
            "num_key_value_heads",
            f.n("attention.head_count_kv")?.to_string(),
        ),
        ("rope_theta", f.number("rope.freq_base")?.to_string()),
    ]);
    let wants = of_config(object(&c))?.wants;
    c.extend(yarn.map(|y| ("rope_scaling", y)));
    Ok(Family {
        config: object(&c),
        wants,
    })
}

#[cfg(test)]
mod tests {
    use super::super::tests::{LLAMA_LAYER, comes_back, reads};
    use super::*;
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

    /// As the file of deepseek-r1:8b in Ollama's library.
    #[test]
    fn a_qwen3_keeps_its_yarn() {
        let (n, x) = (Value::U32, Value::F32);
        let meta = |more: Vec<(&'static str, Value)>| {
            let mut all = vec![
                ("block_count", n(1)),
                ("context_length", n(64)),
                ("embedding_length", n(32)),
                ("feed_forward_length", n(64)),
                ("attention.head_count", n(2)),
                ("attention.head_count_kv", n(1)),
                ("rope.freq_base", x(1e6)),
                ("attention.layer_norm_rms_epsilon", x(1e-6)),
                ("rope.scaling.type", Value::Str("yarn".into())),
                ("rope.scaling.factor", x(4.0)),
                ("rope.scaling.original_context_length", n(16)),
            ];
            all.extend(more);
            all
        };
        let mut tensors: Vec<_> = (LLAMA_LAYER.iter())
            .map(|(name, shape)| (format!("{name}.weight"), shape.to_vec()))
            .collect();
        for name in ["attn_q_norm", "attn_k_norm"] {
            tensors.push((format!("blk.0.{name}.weight"), vec![16]));
        }
        let (src, _) = reads("qwen3", "qwen2", meta(vec![]), &tensors);
        assert!(src.contains("const TURN = 1.138629"), "{src}");
        // llama.cpp multiplies its own scale by that of the file.
        let half = vec![("rope.scaling.attn_factor", x(0.5))];
        let (src, _) = reads("qwen3", "qwen2", meta(half), &tensors);
        assert!(src.contains("const TURN = 0.569314"), "{src}");
    }
}
