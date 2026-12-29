//! OLMo 2, which has norms after each part of a layer and none before.

use super::*;

/// The tensors of a layer in the file and in Hugging Face's.
const LAYER: [(&str, &str); 11] = [
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_output", "self_attn.o_proj"),
    ("attn_q_norm", "self_attn.q_norm"),
    ("attn_k_norm", "self_attn.k_norm"),
    ("post_attention_norm", "post_attention_layernorm"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
    ("post_ffw_norm", "post_feedforward_layernorm"),
];

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    if f.has("attention.sliding_window") {
        return Err(
            "it is an OLMo 3, which frugl does not read from a GGUF file yet. Give frugl new the \
             model's id on Hugging Face in place of the file"
                .into(),
        );
    }
    let mut c = f.common("Olmo2ForCausalLM", "olmo2")?;
    c.extend([
        ("intermediate_size", f.n("feed_forward_length")?.to_string()),
        (
            "num_key_value_heads",
            f.n("attention.head_count_kv")?.to_string(),
        ),
        ("rope_theta", f.number("rope.freq_base")?.to_string()),
    ]);
    let ends = [
        ("token_embd", "model.embed_tokens"),
        ("output_norm", "model.norm"),
        ("output", "lm_head"),
    ];
    let own = |name: &str| h.tensors.contains_key(&format!("{name}.weight"));
    let mut names: Vec<(String, String)> = (ends.iter())
        .filter(|(gguf, _)| *gguf != "output" || own(gguf))
        .map(|(gguf, hf)| (gguf.to_string(), hf.to_string()))
        .collect();
    for l in 0..f.layers()? {
        let layer = LAYER.map(|(g, hf)| (format!("blk.{l}.{g}"), format!("model.layers.{l}.{hf}")));
        names.extend(layer);
    }
    let wants = (names.into_iter())
        .map(|(gguf, hf)| same(h, gguf + ".weight", hf + ".weight"))
        .collect::<Result<_, _>>()?;
    Ok(Family {
        config: object(&c),
        wants,
    })
}

#[cfg(test)]
mod tests {
    use super::super::tests::reads;
    use super::*;

    #[test]
    fn an_olmo2_has_its_norms_behind_each_part() {
        let (n, x) = (Value::U32, Value::F32);
        let meta = || {
            vec![
                ("block_count", n(1)),
                ("context_length", n(64)),
                ("embedding_length", n(32)),
                ("feed_forward_length", n(64)),
                ("attention.head_count", n(2)),
                ("attention.head_count_kv", n(1)),
                ("rope.freq_base", x(5e5)),
                ("attention.layer_norm_rms_epsilon", x(1e-6)),
            ]
        };
        let tensors: Vec<_> = [
            ("token_embd", vec![4, 32]),
            ("output_norm", vec![32]),
            ("output", vec![4, 32]),
            ("blk.0.attn_q", vec![32, 32]),
            ("blk.0.attn_k", vec![16, 32]),
            ("blk.0.attn_v", vec![16, 32]),
            ("blk.0.attn_output", vec![32, 32]),
            ("blk.0.attn_q_norm", vec![32]),
            ("blk.0.attn_k_norm", vec![16]),
            ("blk.0.post_attention_norm", vec![32]),
            ("blk.0.ffn_gate", vec![64, 32]),
            ("blk.0.ffn_up", vec![64, 32]),
            ("blk.0.ffn_down", vec![32, 64]),
            ("blk.0.post_ffw_norm", vec![32]),
        ]
        .into_iter()
        .map(|(name, shape)| (format!("{name}.weight"), shape))
        .collect();
        let (src, config) = reads("olmo2", "dbrx", meta(), &tensors);
        assert!(
            src.contains("rmsnorm(") && src.contains("attn_out_norm"),
            "{src}"
        );
        assert_eq!(config.get("rope_theta").and_then(Json::as_f64), Some(5e5));
    }
}
