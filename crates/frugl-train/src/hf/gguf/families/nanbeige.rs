//! Nanbeige 4.3: a Llama that runs its layers several times.

use super::*;

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    if h.tensors.contains_key(ROPE_FREQS) {
        return Err(format!(
            "`{ROPE_FREQS}` scales RoPE, which frugl does not read for a Nanbeige. Take the file \
             of the model that Nanbeige released"
        ));
    }
    if f.has("skip_loop_final_norm")
        && h.get("nanbeige.skip_loop_final_norm")? != &Json::Bool(false)
    {
        return Err(
            "`nanbeige.skip_loop_final_norm` is not false, and frugl trains only a Nanbeige with \
             the norm after each loop"
                .into(),
        );
    }
    let loops = match f.has("num_loops") {
        true => f.n("num_loops")?,
        false => 1,
    };
    let mut c = f.common("NanbeigeForCausalLM", "nanbeige")?;
    let (mlp, kv_heads) = (f.n("feed_forward_length")?, f.n("attention.head_count_kv")?);
    let theta = f.number("rope.freq_base")?;
    c.extend([
        ("intermediate_size", mlp.to_string()),
        ("num_key_value_heads", kv_heads.to_string()),
        ("rope_theta", theta.to_string()),
        ("num_loops", loops.to_string()),
        ("skip_loop_final_norm", false.to_string()),
    ]);
    as_llama(&f, object(&c), "NanbeigeForCausalLM")
}

#[cfg(test)]
mod tests {
    use super::super::tests::{LLAMA_LAYER, reads};
    use super::*;

    #[test]
    fn a_nanbeige_keeps_its_loops() {
        let n = Value::U32;
        let meta = || {
            vec![
                ("block_count", n(1)),
                ("context_length", n(64)),
                ("embedding_length", n(32)),
                ("feed_forward_length", n(64)),
                ("attention.head_count", n(2)),
                ("attention.head_count_kv", n(1)),
                ("attention.key_length", n(16)),
                ("rope.freq_base", Value::F32(1.2e8)),
                ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
                ("num_loops", n(2)),
                ("skip_loop_final_norm", Value::Bool(false)),
            ]
        };
        let tensors = LLAMA_LAYER.map(|(name, shape)| (format!("{name}.weight"), shape.to_vec()));
        let (src, config) = reads("nanbeige", "qwen2", meta(), &tensors);
        assert!(src.contains("const LOOPS = 2;"), "{src}");
        assert_eq!(config.get("num_loops").and_then(Json::as_u64), Some(2));
    }
}
