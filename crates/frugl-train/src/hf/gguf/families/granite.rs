//! Granite: a Llama with four numbers that scale parts of it.

use super::*;

/// The numbers, as the config and the file name them.
const SCALES: [(&str, &str); 4] = [
    ("embedding_multiplier", "embedding_scale"),
    ("attention_multiplier", "attention.scale"),
    ("residual_multiplier", "residual_scale"),
    ("logits_scaling", "logit_scale"),
];

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    let layers: Vec<usize> = (0..f.layers()? as usize).collect();
    let mut c = f.common("GraniteForCausalLM", "granite")?;
    let kv_heads = f.same_in("attention.head_count_kv", &layers)?;
    c.extend([
        ("intermediate_size", f.n("feed_forward_length")?.to_string()),
        ("num_key_value_heads", kv_heads.to_string()),
        ("rope_theta", f.number("rope.freq_base")?.to_string()),
    ]);
    // A file goes without a number that is not in the config, which is 1 then.
    for (field, key) in SCALES.into_iter().filter(|s| f.has(s.1)) {
        c.push((field, f.number(key)?.to_string()));
    }
    as_llama(object(&c), "GraniteForCausalLM")
}

#[cfg(test)]
mod tests {
    use super::super::tests::{LLAMA_LAYER, reads};
    use super::*;

    #[test]
    fn a_granite_keeps_its_scales() {
        let (n, x) = (Value::U32, Value::F32);
        let meta = vec![
            ("block_count", n(1)),
            ("context_length", n(64)),
            ("embedding_length", n(32)),
            ("feed_forward_length", n(64)),
            ("attention.head_count", n(2)),
            ("attention.head_count_kv", n(1)),
            ("rope.freq_base", x(1e7)),
            ("attention.layer_norm_rms_epsilon", x(1e-5)),
            ("attention.scale", x(0.015625)),
            ("embedding_scale", x(12.0)),
            ("residual_scale", x(0.22)),
        ];
        let tensors = LLAMA_LAYER.map(|(name, shape)| (format!("{name}.weight"), shape.to_vec()));
        let (src, config) = reads("granite", "dbrx", meta, &tensors);
        assert!(src.contains("const ATTENTION = 0.015625;"), "{src}");
        assert!(src.contains("const RESIDUAL = 0.22;"), "{src}");
        assert!(!src.contains("LOGITS"), "{src}");
        let scale = config.get("embedding_multiplier").and_then(Json::as_f64);
        assert_eq!(scale, Some(12.0));
    }
}
