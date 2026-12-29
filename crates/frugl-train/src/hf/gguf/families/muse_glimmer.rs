//! The text model of a Muse Glimmer.

use super::*;

/// What llama.cpp has in place of `qk_scale_factor`: weights of the norms of
/// the queries, which are all that number, and of the keys, which are all 1.
pub(super) const NORMS: [&str; 2] = [".attn_q_norm.weight", ".attn_k_norm.weight"];

const KEYS: [&str; 17] = [
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "attention.value_length",
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "final_logit_softcapping",
    "logit_scale",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "vocab_size",
];

/// The number that all values of the norms `end` of the `layers` are.
fn one_value(h: &Head, layers: u64, head: usize, end: &str) -> Result<f32, String> {
    let mut one = None;
    for l in 0..layers {
        let name = format!("blk.{l}{end}");
        let values = (h.floats.get(&name)).ok_or_else(|| format!("the file has no `{name}`"))?;
        for &x in values {
            if values.len() != head || *one.get_or_insert(x) != x {
                return Err(format!(
                    "`{name}` is not one number for the {head} channels of a head in all layers, \
                     which no Muse Glimmer has"
                ));
            }
        }
    }
    one.ok_or_else(|| format!("`blk.0{end}` is empty"))
}

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.only(&KEYS)?;
    f.plain_rope()?;
    let mut c = f.common("", "muse_glimmer_text")?;
    let layers = f.layers()?;
    let head = f.n("attention.key_length")?;
    f.must("attention.value_length", head)?;
    if f.has("rope.dimension_count") {
        f.must("rope.dimension_count", head)?;
    }
    let (heads, kv_heads) = (
        f.n("attention.head_count")?,
        f.n("attention.head_count_kv")?,
    );
    let mlp = f.n("feed_forward_length")?;
    let theta = f.number("rope.freq_base")?;
    let sliding = f.flags("attention.sliding_window_pattern", layers as usize)?;
    let (v, d, hs) = (
        f.vocab()?,
        f.size(&[f.n("embedding_length")?])?,
        f.size(&[head])?,
    );
    let (qc, kc, mlp_) = (
        f.size(&[heads, head])?,
        f.size(&[kv_heads, head])?,
        f.size(&[mlp])?,
    );
    let scale = one_value(h, layers, hs, NORMS[0])?;
    if one_value(h, layers, hs, NORMS[1])? != 1.0 || scale <= 0.0 {
        return Err(format!(
            "`blk.0{}` is not above 0 or `blk.0{}` is not 1, which no Muse Glimmer has",
            NORMS[0], NORMS[1]
        ));
    }
    let kind = |&s: &bool| {
        if s {
            "\"sliding_attention\""
        } else {
            "\"full_attention\""
        }
    };
    let base = |&s: &bool| if s { theta } else { 0.0 };
    c.extend([
        ("num_key_value_heads", kv_heads.to_string()),
        ("intermediate_size", mlp.to_string()),
        ("layer_types", array(sliding.iter().map(kind))),
        ("layer_rope_theta", array(sliding.iter().map(base))),
        (
            "rope_parameters",
            format!("{{\"rope_type\": \"default\", \"rope_theta\": {theta}}}"),
        ),
        (
            "sliding_window",
            f.n("attention.sliding_window")?.to_string(),
        ),
        ("qk_scale_factor", scale.to_string()),
        // llama.cpp has no other.
        ("post_norm_eps", "1e-8".into()),
        ("output_multiplier", f.number("logit_scale")?.to_string()),
        (
            "final_logit_softcapping",
            f.number("final_logit_softcapping")?.to_string(),
        ),
    ]);
    let mut wants = vec![
        want(
            "token_embd.weight".into(),
            "model.language_model.embed_tokens.weight".into(),
            &[v, d],
        ),
        want(
            "output_norm.weight".into(),
            "model.language_model.norm.weight".into(),
            &[d],
        ),
        want("output.weight".into(), "lm_head.weight".into(), &[v, d]),
    ];
    let turned = |heads: u64| Change::rows(Some(Order::rope(heads as usize * hs, heads as usize)));
    let norm = Change::value(Other::PlusOne);
    for l in 0..layers {
        fits(h, &format!("blk.{l}.attn_q.weight"), &[qc, d])?;
        fits(h, &format!("blk.{l}.attn_k.weight"), &[kc, d])?;
        for (gguf, hf, shape, change) in [
            ("attn_norm", "input_layernorm", &[d][..], norm.clone()),
            (
                "post_attention_norm",
                "post_attention_layernorm",
                &[d],
                norm.clone(),
            ),
            ("ffn_norm", "pre_feedforward_layernorm", &[d], norm.clone()),
            (
                "post_ffw_norm",
                "post_feedforward_layernorm",
                &[d],
                norm.clone(),
            ),
            ("attn_q", "self_attn.q_proj", &[qc, d], turned(heads)),
            ("attn_k", "self_attn.k_proj", &[kc, d], turned(kv_heads)),
            ("attn_v", "self_attn.v_proj", &[kc, d], Change::default()),
            (
                "attn_gate",
                "self_attn.gate_proj",
                &[qc, d],
                Change::default(),
            ),
            (
                "attn_output",
                "self_attn.o_proj",
                &[d, qc],
                Change::default(),
            ),
            ("ffn_gate", "mlp.gate_proj", &[mlp_, d], Change::default()),
            ("ffn_up", "mlp.up_proj", &[mlp_, d], Change::default()),
            ("ffn_down", "mlp.down_proj", &[d, mlp_], Change::default()),
        ] {
            let mut w = want(
                format!("blk.{l}.{gguf}.weight"),
                format!("model.language_model.layers.{l}.{hf}.weight"),
                shape,
            );
            w.parts[0].change = change;
            wants.push(w);
        }
    }
    Ok(Family {
        config: around("MuseGlimmerForConditionalGeneration", "muse_glimmer", c),
        wants,
    })
}

#[cfg(test)]
mod tests {
    use super::super::tests::reads_with;
    use super::*;

    #[test]
    fn a_muse_glimmer_is_read_with_the_scale_of_its_norms() {
        let n = Value::U32;
        let meta = || {
            vec![
                ("block_count", n(2)),
                ("context_length", n(1024)),
                ("embedding_length", n(32)),
                ("feed_forward_length", n(64)),
                ("attention.head_count", n(2)),
                ("attention.head_count_kv", n(1)),
                ("attention.key_length", n(32)),
                ("attention.value_length", n(32)),
                ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
                ("attention.sliding_window", n(16)),
                (
                    "attention.sliding_window_pattern",
                    Value::Bools(vec![true, false]),
                ),
                ("rope.freq_base", Value::F32(5e5)),
                ("final_logit_softcapping", Value::F32(20.0)),
                ("logit_scale", Value::F32(0.25)),
            ]
        };
        let t = |name: &str, shape: &[usize], x: f32| (name.to_string(), shape.to_vec(), x);
        let mut tensors = vec![
            t("token_embd.weight", &[4, 32], 0.0),
            t("output_norm.weight", &[32], 0.0),
            t("output.weight", &[4, 32], 0.0),
        ];
        for l in 0..2 {
            for (name, shape, x) in [
                ("attn_norm", &[32][..], 0.0),
                ("post_attention_norm", &[32], 0.0),
                ("ffn_norm", &[32], 0.0),
                ("post_ffw_norm", &[32], 0.0),
                ("attn_q_norm", &[32], 3.875),
                ("attn_k_norm", &[32], 1.0),
                ("attn_q", &[64, 32], 0.0),
                ("attn_gate", &[64, 32], 0.0),
                ("attn_k", &[32, 32], 0.0),
                ("attn_v", &[32, 32], 0.0),
                ("attn_output", &[32, 64], 0.0),
                ("ffn_gate", &[64, 32], 0.0),
                ("ffn_up", &[64, 32], 0.0),
                ("ffn_down", &[32, 64], 0.0),
            ] {
                tensors.push(t(&format!("blk.{l}.{name}.weight"), shape, x));
            }
        }
        let (src, _) = reads_with("muse-glimmer", "inkling2", meta(), &tensors).unwrap();
        assert!(src.contains("const SCALE = 3.875 / sqrt(HS);"), "{src}");
        assert!(src.contains("for l in 0..1 { x = sliding_layer"), "{src}");
        // Another number in one layer is one that no config has.
        tensors
            .iter_mut()
            .find(|t| t.0 == "blk.1.attn_q_norm.weight")
            .unwrap()
            .2 = 2.0;
        let e = reads_with("muse-glimmer", "inkling2", meta(), &tensors).unwrap_err();
        assert!(
            e.contains("`blk.1.attn_q_norm.weight` is not one number"),
            "{e}"
        );
        let mut more = meta();
        more.push(("rope.freq_base_swa", Value::F32(1e4)));
        let e = reads_with("muse-glimmer", "inkling2", more, &tensors).unwrap_err();
        assert!(
            e.contains("does not know `muse-glimmer.rope.freq_base_swa`"),
            "{e}"
        );
    }
}
