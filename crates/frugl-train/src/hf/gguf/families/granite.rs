//! Granite: a Llama with four numbers that scale parts of it.

use super::*;

/// The numbers, as the config and the file name them.
const SCALES: [(&str, &str); 4] = [
    ("embedding_multiplier", "embedding_scale"),
    ("attention_multiplier", "attention.scale"),
    ("residual_multiplier", "residual_scale"),
    ("logits_scaling", "logit_scale"),
];

/// What the files of Granite 4 say of the experts and the Mamba layers that only
/// its other sizes have.
const HYBRID: [&str; 7] = [
    "expert_used_count",
    "expert_shared_feed_forward_length",
    "ssm.conv_kernel",
    "ssm.group_count",
    "ssm.inner_size",
    "ssm.state_size",
    "ssm.time_step_rank",
];

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    if f.has("expert_count") && h.count("granite.expert_count")? > 0 {
        return Err("frugl does not train a Granite with experts from its GGUF file yet".into());
    }
    // llama.cpp leaves RoPE out if this is false.
    if f.has("rope.scaling.finetuned") && !f.flag("rope.scaling.finetuned")? {
        return Err("frugl does not train a Granite without RoPE from its GGUF file yet".into());
    }
    f.knows(&HYBRID);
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
    as_llama(&f, object(&c), "GraniteForCausalLM")
}

#[cfg(test)]
mod tests {
    use super::super::tests::{LLAMA_LAYER, reads, reads_with};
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
        let (src, config) = reads("granite", "dbrx", meta.clone(), &tensors);
        let zeros = tensors.map(|(name, shape)| (name, shape, 0.0));
        assert!(src.contains("const ATTENTION = 0.015625;"), "{src}");
        assert!(src.contains("const RESIDUAL = 0.22;"), "{src}");
        assert!(!src.contains("LOGITS"), "{src}");
        let scale = config.get("embedding_multiplier").and_then(Json::as_f64);
        assert_eq!(scale, Some(12.0));

        // What llama.cpp would compute and the program would not.
        for (key, value, want) in [
            ("rope.scaling.finetuned", Value::Bool(false), "without RoPE"),
            ("expert_count", n(4), "with experts"),
            ("rope.dimension_count", n(8), "only with 16"),
            (
                "rope.scaling.factor",
                x(4.0),
                "`granite.rope.scaling.factor` changes",
            ),
        ] {
            let meta = [meta.clone(), vec![(key, value)]].concat();
            let e = reads_with("granite", "dbrx", meta, &zeros).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
        let freqs = (ROPE_FREQS.to_string(), vec![8], 0.0);
        let more = [&zeros[..], &[freqs]].concat();
        let e = reads_with("granite", "dbrx", meta, &more).unwrap_err();
        assert!(e.contains("`rope_freqs.weight` changes"), "{e}");
    }
}
