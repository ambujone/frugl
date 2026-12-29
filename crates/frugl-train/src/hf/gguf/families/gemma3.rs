//! Gemma 3, the text model.

use super::*;

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.whole_rope()?;
    let mut c = f.common("Gemma3ForCausalLM", "gemma3_text")?;
    // What all Gemma 3 models have and llama.cpp's files need not say.
    if f.has("attention.sliding_window_pattern") {
        f.must("attention.sliding_window_pattern", 6)?;
    }
    if f.has("rope.freq_base_swa") {
        f.must("rope.freq_base_swa", 10000)?;
    }
    let head = f.n("attention.key_length")?;
    // llama.cpp knows the scale of the scores of the 27B model by its layers.
    let scalar = match f.layers()? {
        62 => f.n("embedding_length")? / f.n("attention.head_count")?,
        _ => head,
    };
    let theta = match f.has("rope.freq_base") {
        true => f.number("rope.freq_base")?,
        false => 1_000_000.0,
    };
    c.retain(|(name, _)| *name != "hidden_act");
    c.extend([
        ("hidden_activation", quote("gelu_pytorch_tanh")),
        ("intermediate_size", f.n("feed_forward_length")?.to_string()),
        (
            "num_key_value_heads",
            f.n("attention.head_count_kv")?.to_string(),
        ),
        ("query_pre_attn_scalar", scalar.to_string()),
        (
            "sliding_window",
            f.n("attention.sliding_window")?.to_string(),
        ),
        ("sliding_window_pattern", "6".into()),
        ("rope_theta", theta.to_string()),
        ("rope_local_base_freq", "10000".into()),
    ]);
    if f.has("rope.scaling.type") && h.get("gemma3.rope.scaling.type")?.as_str() == Some("linear") {
        let factor = f.number("rope.scaling.factor")?;
        c.push((
            "rope_scaling",
            format!(r#"{{"rope_type": "linear", "factor": {factor}}}"#),
        ));
    } else {
        f.plain_rope()?;
    }
    of_config(object(&c))
}

#[cfg(test)]
mod tests {
    use super::super::tests::reads;
    use super::*;

    #[test]
    fn a_gemma_3_keeps_its_window_and_rope() {
        let n = Value::U32;
        let meta = vec![
            ("block_count", n(1)),
            ("context_length", n(64)),
            ("embedding_length", n(32)),
            ("feed_forward_length", n(64)),
            ("attention.head_count", n(2)),
            ("attention.head_count_kv", n(1)),
            ("attention.key_length", n(16)),
            ("attention.sliding_window", n(16)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("rope.freq_base", Value::F32(1e6)),
            ("rope.scaling.type", Value::Str("linear".into())),
            ("rope.scaling.factor", Value::F32(8.0)),
        ];
        let layer = |name: &str, shape: Vec<usize>| (format!("blk.0.{name}.weight"), shape);
        let mut tensors = vec![
            ("token_embd.weight".to_string(), vec![4, 32]),
            ("output_norm.weight".to_string(), vec![32]),
            layer("attn_q", vec![32, 32]),
            layer("attn_k", vec![16, 32]),
            layer("attn_v", vec![16, 32]),
            layer("attn_output", vec![32, 32]),
            layer("attn_q_norm", vec![16]),
            layer("attn_k_norm", vec![16]),
            layer("ffn_gate", vec![64, 32]),
            layer("ffn_up", vec![64, 32]),
            layer("ffn_down", vec![32, 64]),
        ];
        let norms = [
            "attn_norm",
            "ffn_norm",
            "post_attention_norm",
            "post_ffw_norm",
        ];
        tensors.extend(norms.map(|name| layer(name, vec![32])));
        let (_, config) = reads("gemma3", "qwen2", meta, &tensors);
        assert_eq!(
            config.get("sliding_window").and_then(Json::as_u64),
            Some(16)
        );
        let factor = config.get("rope_scaling").and_then(|r| r.get("factor"));
        assert_eq!(factor.unwrap().as_f64(), Some(8.0));
    }
}
