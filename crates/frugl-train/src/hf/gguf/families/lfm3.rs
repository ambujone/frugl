//! LFM3, most of whose layers have a gated convolution.

use super::*;

/// The tensors that each layer has in the file and in Hugging Face's.
const LAYER: [(&str, &str); 7] = [
    ("attn_norm", "operator_norm"),
    ("post_attention_norm", "post_operator_norm"),
    ("ffn_norm", "ffn_norm"),
    ("ffn_gate", "feed_forward.w1"),
    ("ffn_down", "feed_forward.w2"),
    ("ffn_up", "feed_forward.w3"),
    ("post_ffw_norm", "post_ffn_norm"),
];

/// Those of a layer with attention.
const ATTENTION: [(&str, &str); 7] = [
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_output", "self_attn.o_proj"),
    ("attn_q_norm", "self_attn.q_norm"),
    ("attn_k_norm", "self_attn.k_norm"),
    ("attn_gate", "self_attn.gate_proj"),
];

/// Those of a layer with a convolution.
const CONV: [(&str, &str); 2] = [
    ("shortconv.in_proj", "conv.in_proj"),
    ("shortconv.out_proj", "conv.out_proj"),
];

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    if f.has("attention.causal") && h.get("lfm3.attention.causal")? != &Json::Bool(true) {
        return Err(
            "`lfm3.attention.causal` is not true: it is a model that reads a text both ways, \
             which frugl does not train. Take the file of an LFM3 that writes text"
                .into(),
        );
    }
    let layers = f.layers()?;
    let window = f.windows(layers)?;
    let kv = f.each("attention.head_count_kv", layers as usize)?;
    let kv_heads = kv.iter().copied().find(|&n| n > 0).unwrap_or(0);
    if kv.iter().any(|&n| n != 0 && n != kv_heads) {
        return Err(
            "`lfm3.attention.head_count_kv` gives layers with attention different numbers, which \
             frugl does not train"
                .into(),
        );
    }
    let head = f.n("attention.key_length")?;
    for key in ["attention.value_length", "rope.dimension_count"] {
        if f.has(key) && f.n(key)? != head {
            return Err(format!(
                "`lfm3.{key}` is not {head}, the channels of a head"
            ));
        }
    }
    let types: Vec<String> = (kv.iter().zip(&window))
        .map(|(&n, &w)| match (n, w) {
            (0, _) => quote("conv"),
            (_, true) => quote("sliding_attention"),
            (_, false) => quote("full_attention"),
        })
        .collect();
    let conv = f.n("shortconv.l_cache")?;

    let mut c = f.common("Lfm3ForCausalLM", "lfm3")?;
    c.retain(|field| !["rms_norm_eps", "hidden_act"].contains(&field.0));
    c.extend([
        ("intermediate_size", f.n("feed_forward_length")?.to_string()),
        ("num_key_value_heads", kv_heads.to_string()),
        ("layer_types", format!("[{}]", types.join(", "))),
        ("conv_L_cache", conv.to_string()),
        (
            "sliding_window",
            f.n("attention.sliding_window")?.to_string(),
        ),
        (
            "norm_eps",
            f.number("attention.layer_norm_rms_epsilon")?.to_string(),
        ),
        (
            "rope_parameters",
            format!(
                r#"{{
    "sliding_attention": {{"rope_type": "default", "rope_theta": {}}},
    "full_attention": {{"rope_type": "default", "rope_theta": {}, "partial_rotary_factor": {}}}
  }}"#,
                f.number("rope.freq_base_swa")?,
                f.number("rope.freq_base")?,
                turned_part(h, head)?,
            ),
        ),
    ]);

    let mut wants = vec![
        same(
            h,
            "token_embd.weight".into(),
            "model.embed_tokens.weight".into(),
        )?,
        same(
            h,
            "output_norm.weight".into(),
            "model.embedding_norm.weight".into(),
        )?,
    ];
    if h.tensors.contains_key("output.weight") {
        wants.push(same(h, "output.weight".into(), "lm_head.weight".into())?);
    }
    for (l, &n) in kv.iter().enumerate() {
        let own = if n == 0 { &CONV[..] } else { &ATTENTION };
        for (gguf, hf) in LAYER.iter().chain(own) {
            wants.push(same(
                h,
                format!("blk.{l}.{gguf}.weight"),
                format!("model.layers.{l}.{hf}.weight"),
            )?);
        }
        if n == 0 {
            // Hugging Face's has an axis of 1 for the channels that one reads.
            let hf = format!("model.layers.{l}.conv.conv.weight");
            let mut want = same(h, format!("blk.{l}.shortconv.conv.weight"), hf)?;
            want.parts[0].shape.insert(1, 1);
            wants.push(want);
        }
    }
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
    fn an_lfm3_keeps_its_three_kinds_of_layer() {
        let n = Value::U32;
        let f = Value::F32;
        let kv = [0, 2, 2];
        let meta = vec![
            ("block_count", n(3)),
            ("context_length", n(64)),
            ("embedding_length", n(32)),
            ("feed_forward_length", n(64)),
            ("attention.head_count", n(4)),
            ("attention.head_count_kv", Value::I32s(kv.to_vec())),
            ("rope.freq_base", f(1e6)),
            ("rope.freq_base_swa", f(1e4)),
            ("attention.layer_norm_rms_epsilon", f(1e-5)),
            ("attention.key_length", n(16)),
            ("attention.value_length", n(16)),
            ("rope.dimension_count", n(16)),
            (
                "attention.sliding_window_pattern",
                Value::Bools(vec![false, true, false]),
            ),
            ("attention.sliding_window", n(8)),
            ("shortconv.l_cache", n(7)),
        ];
        let mut tensors = vec![
            ("token_embd.weight".to_string(), vec![4, 32]),
            ("output_norm.weight".into(), vec![32]),
            (ROPE_FREQS.into(), vec![8]),
        ];
        for (l, kv) in kv.into_iter().enumerate() {
            let mut own = vec![
                ("attn_norm", vec![32]),
                ("post_attention_norm", vec![32]),
                ("ffn_norm", vec![32]),
                ("ffn_gate", vec![64, 32]),
                ("ffn_down", vec![32, 64]),
                ("ffn_up", vec![64, 32]),
                ("post_ffw_norm", vec![32]),
            ];
            own.extend(match kv {
                0 => vec![
                    ("shortconv.in_proj", vec![96, 32]),
                    ("shortconv.conv", vec![32, 7]),
                    ("shortconv.out_proj", vec![32, 32]),
                ],
                _ => vec![
                    ("attn_q", vec![64, 32]),
                    ("attn_k", vec![32, 32]),
                    ("attn_v", vec![32, 32]),
                    ("attn_output", vec![32, 64]),
                    ("attn_q_norm", vec![16]),
                    ("attn_k_norm", vec![16]),
                    ("attn_gate", vec![4, 32]),
                ],
            });
            tensors.extend((own.into_iter()).map(|(n, s)| (format!("blk.{l}.{n}.weight"), s)));
        }
        let (_, config) = reads("lfm3", "lfm2", meta, &tensors);
        let types = r#"["conv","sliding_attention","full_attention"]"#;
        assert_eq!(
            config.get("layer_types").unwrap().tojson().replace(' ', ""),
            types
        );
        let full = config
            .get("rope_parameters")
            .and_then(|r| r.get("full_attention"));
        let part = full.unwrap().get("partial_rotary_factor").unwrap();
        assert_eq!(part.as_f64(), Some(0.25));
    }
}
