//! SmolLM3: a Llama in which every fourth layer has no RoPE.

use super::*;

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    let mut c = f.common("SmolLM3ForCausalLM", "smollm3")?;
    c.extend([
        ("intermediate_size", f.n("feed_forward_length")?.to_string()),
        (
            "num_key_value_heads",
            f.n("attention.head_count_kv")?.to_string(),
        ),
        ("rope_theta", f.number("rope.freq_base")?.to_string()),
        // The file does not say it, llama.cpp has this number for all.
        ("no_rope_layer_interval", 4.to_string()),
    ]);
    as_llama(&f, object(&c), "SmolLM3ForCausalLM")
}

#[cfg(test)]
mod tests {
    use super::super::tests::{LLAMA_LAYER, reads};
    use super::*;

    #[test]
    fn a_smollm3_has_layers_without_rope() {
        let (n, x) = (Value::U32, Value::F32);
        let meta = vec![
            ("block_count", n(1)),
            ("context_length", n(64)),
            ("embedding_length", n(32)),
            ("feed_forward_length", n(64)),
            ("attention.head_count", n(2)),
            ("attention.head_count_kv", n(1)),
            ("rope.freq_base", x(5e6)),
            ("attention.layer_norm_rms_epsilon", x(1e-6)),
        ];
        let tensors = LLAMA_LAYER.map(|(name, shape)| (format!("{name}.weight"), shape.to_vec()));
        let (src, _) = reads("smollm3", "smaug-bpe", meta, &tensors);
        assert!(src.contains("const NO_ROPE = 4;"), "{src}");
    }
}
