//! MiniCPM5 with a mixture of experts.

use super::*;
use crate::quantized::ROWS;

const KEYS: [&str; 21] = [
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.layer_norm_rms_epsilon",
    "attention.value_length",
    "block_count",
    "context_length",
    "embedding_length",
    "expert_count",
    "expert_feed_forward_length",
    "expert_gating_func",
    "expert_shared_count",
    "expert_used_count",
    "expert_weights_norm",
    "expert_weights_scale",
    "feed_forward_length",
    "leading_dense_block_count",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "vocab_size",
];

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.only(&KEYS)?;
    f.plain_rope()?;
    let mut c = f.common("MiniCPM5MoEForCausalLM", "minicpm5_moe")?;
    let head = f.n("attention.key_length")?;
    f.must("attention.value_length", head)?;
    f.must("rope.dimension_count", head)?;
    if f.has("expert_gating_func") {
        // The number of a sigmoid, which llama.cpp takes for none too.
        f.must("expert_gating_func", 2)?;
    }
    let (heads, kv_heads) = (
        f.n("attention.head_count")?,
        f.n("attention.head_count_kv")?,
    );
    let (experts, mlp) = (f.n("expert_count")?, f.n("expert_feed_forward_length")?);
    let (dense, shared) = (
        h.count(&f.key("leading_dense_block_count"))?,
        f.n("expert_shared_count")?,
    );
    let dense_mlp = f.n("feed_forward_length")?;
    c.extend([
        ("num_key_value_heads", kv_heads.to_string()),
        ("rope_theta", f.number("rope.freq_base")?.to_string()),
        ("intermediate_size", dense_mlp.to_string()),
        ("moe_intermediate_size", mlp.to_string()),
        ("n_routed_experts", experts.to_string()),
        ("n_shared_experts", shared.to_string()),
        ("num_experts_per_tok", f.n("expert_used_count")?.to_string()),
        ("first_k_dense_replace", dense.to_string()),
        ("norm_topk_prob", f.flag("expert_weights_norm")?.to_string()),
        (
            "routed_scaling_factor",
            f.number("expert_weights_scale")?.to_string(),
        ),
        ("use_gated_attention", "true".into()),
    ]);

    let (v, d, hs) = (
        f.vocab()?,
        f.size(&[f.n("embedding_length")?])?,
        f.size(&[head])?,
    );
    let (qc, kc) = (f.size(&[heads, head])?, f.size(&[kv_heads, head])?);
    let (e, mlp_, dh) = (f.size(&[experts])?, f.size(&[mlp])?, f.size(&[dense_mlp])?);
    let sh = f.size(&[shared, mlp])?;
    let mut wants = vec![
        want(
            "token_embd.weight".into(),
            "model.embed_tokens.weight".into(),
            &[v, d],
        ),
        want(
            "output_norm.weight".into(),
            "model.norm.weight".into(),
            &[d],
        ),
        want("output.weight".into(), "lm_head.weight".into(), &[v, d]),
    ];
    for l in 0..f.layers()? {
        let own = |gguf: &str| format!("blk.{l}.{gguf}");
        let hf = |name: &str| format!("model.layers.{l}.{name}");
        let mut add = |gguf: &str, name: &str, shape: &[usize]| {
            wants.push(want(own(gguf), hf(name), shape));
        };
        add("attn_norm.weight", "input_layernorm.weight", &[d]);
        add("attn_k.weight", "self_attn.k_proj.weight", &[kc, d]);
        add("attn_v.weight", "self_attn.v_proj.weight", &[kc, d]);
        add("attn_output.weight", "self_attn.o_proj.weight", &[d, qc]);
        add("ffn_norm.weight", "post_attention_layernorm.weight", &[d]);
        if l < dense {
            add("ffn_gate.weight", "mlp.gate_proj.weight", &[dh, d]);
            add("ffn_up.weight", "mlp.up_proj.weight", &[dh, d]);
            add("ffn_down.weight", "mlp.down_proj.weight", &[d, dh]);
        } else {
            add("ffn_gate_inp.weight", "mlp.gate.weight", &[e, d]);
            add("exp_probs_b.bias", "mlp.gate.e_score_correction_bias", &[e]);
            let shared = |name: &str| format!("mlp.shared_experts.{name}_proj.weight");
            add("ffn_gate_shexp.weight", &shared("gate"), &[sh, d]);
            add("ffn_up_shexp.weight", &shared("up"), &[sh, d]);
            add("ffn_down_shexp.weight", &shared("down"), &[d, sh]);
            for (name, shape) in [("gate", [mlp_, d]), ("up", [mlp_, d]), ("down", [d, mlp_])] {
                let to = hf(&format!("mlp.experts.{{}}.{name}_proj.weight"));
                let from = own(&format!("ffn_{name}_exps.weight"));
                wants.push(super::experts(h, from, &to, e, &shape)?);
            }
        }
        // Hugging Face has the queries of each head and below them its gate.
        for (i, name) in ["attn_q.weight", "attn_gate.weight"].iter().enumerate() {
            fits(h, &own(name), &[qc, d])?;
            let parts = (0..qc / hs).map(|k| Piece {
                hf: hf(&format!("self_attn.q_proj.weight{ROWS}{}", 2 * k + i)),
                shape: vec![hs, d],
                change: Change::default(),
            });
            wants.push(Want {
                gguf: own(name),
                shape: vec![qc, d],
                f32: false,
                parts: parts.collect(),
            });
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
    fn a_minicpm5_with_experts_is_read() {
        let n = Value::U32;
        let meta = vec![
            ("block_count", n(2)),
            ("context_length", n(1024)),
            ("embedding_length", n(32)),
            ("feed_forward_length", n(64)),
            ("attention.head_count", n(2)),
            ("attention.head_count_kv", n(1)),
            ("attention.key_length", n(32)),
            ("attention.value_length", n(32)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("rope.freq_base", Value::F32(5e6)),
            ("rope.dimension_count", n(32)),
            ("expert_count", n(3)),
            ("expert_used_count", n(2)),
            ("expert_feed_forward_length", n(32)),
            ("expert_shared_count", n(2)),
            ("leading_dense_block_count", n(1)),
            ("expert_weights_norm", Value::Bool(true)),
            ("expert_weights_scale", Value::F32(3.66)),
        ];
        let t = |name: &str, shape: &[usize]| (name.to_string(), shape.to_vec());
        let mut tensors = vec![
            t("token_embd.weight", &[4, 32]),
            t("output_norm.weight", &[32]),
            t("output.weight", &[4, 32]),
            t("blk.0.ffn_gate.weight", &[64, 32]),
            t("blk.0.ffn_up.weight", &[64, 32]),
            t("blk.0.ffn_down.weight", &[32, 64]),
            t("blk.1.ffn_gate_inp.weight", &[3, 32]),
            t("blk.1.exp_probs_b.bias", &[3]),
            t("blk.1.ffn_gate_exps.weight", &[3, 32, 32]),
            t("blk.1.ffn_up_exps.weight", &[3, 32, 32]),
            t("blk.1.ffn_down_exps.weight", &[3, 32, 32]),
            t("blk.1.ffn_gate_shexp.weight", &[64, 32]),
            t("blk.1.ffn_up_shexp.weight", &[64, 32]),
            t("blk.1.ffn_down_shexp.weight", &[32, 64]),
        ];
        for l in 0..2 {
            for (name, shape) in [
                ("attn_norm", &[32][..]),
                ("ffn_norm", &[32]),
                ("attn_q", &[64, 32]),
                ("attn_gate", &[64, 32]),
                ("attn_k", &[32, 32]),
                ("attn_v", &[32, 32]),
                ("attn_output", &[32, 64]),
            ] {
                tensors.push(t(&format!("blk.{l}.{name}.weight"), shape));
            }
        }
        let (src, config) = reads("minicpm5_moe", "minicpm5", meta, &tensors);
        let dense = config.get("first_k_dense_replace").unwrap();
        assert_eq!(dense.as_f64(), Some(1.0));
        assert!(src.contains("const SCALE = 3.66;"), "{src}");
    }
}
