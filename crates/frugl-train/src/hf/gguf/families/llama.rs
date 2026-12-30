//! Llama, and the models that say they are one, such as SmolLM2 and Mistral.

use super::*;

/// The `rope_scaling` of a Llama 3 whose file has the divisors `freqs`. They are
/// what the four numbers of the config give, and every Llama 3 has one of these.
/// Tools round them in their own way.
fn llama3_scaling(freqs: &[f32], theta: f64, channels: usize) -> Result<String, String> {
    for factor in [8.0, 32.0] {
        let r = Llama3Rope {
            factor,
            low: 1.0,
            high: 4.0,
            old: 8192.0,
        };
        let own = rope_factors(&r, theta, channels);
        let near = |(a, b): (&f32, &f32)| (a - b).abs() <= 1e-6 * a;
        if own.len() == freqs.len() && own.iter().zip(freqs).all(near) {
            return Ok(format!(
                r#"{{"rope_type": "llama3", "factor": {factor}, "low_freq_factor": 1, "high_freq_factor": 4, "original_max_position_embeddings": 8192}}"#
            ));
        }
    }
    Err(format!(
        "`{ROPE_FREQS}` scales RoPE in a way that no Llama 3 does"
    ))
}

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    if f.has("expert_count") && h.count("llama.expert_count")? > 0 {
        return Err("it is a Llama with a mixture of experts, which frugl does not train".into());
    }
    f.plain_rope()?;
    let mut c = f.common("LlamaForCausalLM", "llama")?;
    let theta = match f.has("rope.freq_base") {
        true => f.number("rope.freq_base")?,
        false => 10000.0,
    };
    c.extend([
        ("intermediate_size", f.n("feed_forward_length")?.to_string()),
        (
            "num_key_value_heads",
            f.n("attention.head_count_kv")?.to_string(),
        ),
        ("rope_theta", theta.to_string()),
    ]);
    if let Some(freqs) = h.freqs() {
        let channels = match f.has("rope.dimension_count") {
            true => f.n("rope.dimension_count")?,
            false => f.n("attention.key_length")?,
        };
        c.push((
            "rope_scaling",
            llama3_scaling(freqs, theta, channels as usize)?,
        ));
    }
    f.rows_of_heads()?;
    of_config(object(&c))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{LLAMA_LAYER, comes_back, reads_with};
    use super::*;
    use crate::tokenizer::LLAMA3_PATTERN;

    /// The factors in the file of llama3.2:1b in Ollama's library.
    #[test]
    fn knows_a_llama_3_2_whose_factors_are_rounded() {
        let mut freqs = [vec![1.0; 15], vec![1.6513293, 3.2922628, 9.666731]].concat();
        freqs.resize(32, 32.0);
        let scaling = super::llama3_scaling(&freqs, 500000.0, 64).unwrap();
        assert!(scaling.contains(r#""factor": 32,"#), "{scaling}");
        freqs[16] = 3.3;
        assert!(super::llama3_scaling(&freqs, 500000.0, 64).is_err());
    }

    /// Their order would take 32 GB of memory.
    #[test]
    fn heads_larger_than_the_file_are_refused() {
        let n = Value::U32;
        let meta = vec![
            ("block_count", n(1)),
            ("context_length", n(64)),
            ("embedding_length", n(32)),
            ("feed_forward_length", n(64)),
            ("attention.head_count", n(2)),
            ("attention.head_count_kv", n(1)),
            ("attention.key_length", n(1 << 31)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ];
        let zeros =
            LLAMA_LAYER.map(|(name, shape)| (format!("{name}.weight"), shape.to_vec(), 0.0));
        let e = reads_with("llama", "smollm", meta, &zeros).unwrap_err();
        assert!(e.contains("a matrix that is too large"), "{e}");
    }

    #[test]
    fn a_llama_3_comes_back_with_its_rope() {
        let config = r#"{"architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 128, "intermediate_size": 64, "num_attention_heads": 2,
            "num_key_value_heads": 1, "num_hidden_layers": 2, "rms_norm_eps": 1e-05,
            "head_dim": 64, "max_position_embeddings": 131072, "rope_theta": 500000.0,
            "rope_scaling": {"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
            "tie_word_embeddings": true, "vocab_size": 7}"#;
        let back = comes_back("llama3", config, LLAMA3_PATTERN);
        let factor = back.get("rope_scaling").and_then(|r| r.get("factor"));
        assert_eq!(factor.unwrap().as_f64(), Some(32.0));
    }
}
