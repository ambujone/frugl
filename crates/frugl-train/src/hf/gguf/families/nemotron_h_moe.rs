//! Nemotron-H with experts: Nemotron 3 Nano and Nemotron-Labs-Cascade 3.

use super::*;

/// The keys that are read here, and those of RoPE, which the model does not have.
const KEYS: [&str; 32] = [
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.layer_norm_epsilon",
    "attention.layer_norm_rms_epsilon",
    "attention.value_length",
    "block_count",
    "context_length",
    "embedding_length",
    "expert_count",
    "expert_feed_forward_length",
    "expert_group_count",
    "expert_group_used_count",
    "expert_shared_count",
    "expert_shared_feed_forward_length",
    "expert_used_count",
    "expert_weights_norm",
    "expert_weights_scale",
    "feed_forward_length",
    "nextn_predict_layers",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.finetuned",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scaling.original_context_length",
    "ssm.conv_kernel",
    "ssm.group_count",
    "ssm.inner_size",
    "ssm.state_size",
    "ssm.time_step_rank",
    "vocab_size",
];

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.only(&KEYS)?;
    let mut c = f.common("NemotronHForCausalLM", "nemotron_h")?;
    let layers = f.layers()? as usize;
    let kv = f.each("attention.head_count_kv", layers)?;
    let mlp = f.each("feed_forward_length", layers)?;
    // As llama.cpp tells them apart.
    let kinds: String = (kv.iter().zip(&mlp))
        .map(|(&kv, &mlp)| match (kv, mlp) {
            (0, 0) => 'M',
            (_, 0) => '*',
            _ => 'E',
        })
        .collect();
    let of = |kind: char| -> Vec<usize> {
        (kinds.chars().enumerate())
            .filter(|k| k.1 == kind)
            .map(|k| k.0)
            .collect()
    };
    let (attention, moe) = (of('*'), of('E'));
    let kv_heads = f.same_in("attention.head_count_kv", &attention)?;
    let mlp = f.same_in("expert_feed_forward_length", &moe)?;
    let top = f.same_in("expert_used_count", &moe)?;
    let heads = f.n("attention.head_count")?;
    let head = f.n("attention.key_length")?;
    f.must("attention.value_length", head)?;
    let [experts, shared, inner, state, groups, conv, scans] = [
        "expert_count",
        "expert_shared_feed_forward_length",
        "ssm.inner_size",
        "ssm.state_size",
        "ssm.group_count",
        "ssm.conv_kernel",
        "ssm.time_step_rank",
    ]
    .map(|key| f.n(key));
    let (experts, shared, inner) = (experts?, shared?, inner?);
    let (state, groups, conv, scans) = (state?, groups?, conv?, scans?);
    if !inner.is_multiple_of(scans) || !inner.is_multiple_of(groups) {
        return Err(format!(
            "`{}` {inner} is not a multiple of its {scans} heads and {groups} groups",
            f.key("ssm.inner_size")
        ));
    }
    c.extend([
        ("hybrid_override_pattern", quote(&kinds)),
        ("num_key_value_heads", kv_heads.to_string()),
        (
            "layer_norm_epsilon",
            f.number("attention.layer_norm_rms_epsilon")?.to_string(),
        ),
        ("mamba_num_heads", scans.to_string()),
        ("mamba_head_dim", (inner / scans).to_string()),
        ("n_groups", groups.to_string()),
        ("ssm_state_size", state.to_string()),
        ("conv_kernel", conv.to_string()),
        ("intermediate_size", mlp.to_string()),
        ("moe_intermediate_size", mlp.to_string()),
        ("moe_shared_expert_intermediate_size", shared.to_string()),
        ("n_routed_experts", experts.to_string()),
        ("num_experts_per_tok", top.to_string()),
        ("norm_topk_prob", f.flag("expert_weights_norm")?.to_string()),
        (
            "routed_scaling_factor",
            f.number("expert_weights_scale")?.to_string(),
        ),
        ("n_group", f.n("expert_group_count")?.to_string()),
    ]);

    let size = |sizes: &[u64]| f.size(sizes);
    let (v, d) = (f.vocab()?, size(&[f.n("embedding_length")?])?);
    let (q, kv) = (size(&[heads, head])?, size(&[kv_heads, head])?);
    let (e, eh, sh) = (size(&[experts])?, size(&[mlp])?, size(&[shared])?);
    let (nm, inner, w) = (size(&[scans])?, size(&[inner])?, size(&[conv])?);
    let g = size(&[groups])?;
    let read = inner + size(&[2, groups, state])?;
    let mut wants = vec![
        want(
            "token_embd.weight".into(),
            "backbone.embeddings.weight".into(),
            &[v, d],
        ),
        want(
            "output_norm.weight".into(),
            "backbone.norm_f.weight".into(),
            &[d],
        ),
        want("output.weight".into(), "lm_head.weight".into(), &[v, d]),
    ];
    for (l, kind) in kinds.chars().enumerate() {
        let own = |gguf: &str| format!("blk.{l}.{gguf}");
        let hf = |name: &str| format!("backbone.layers.{l}.{name}");
        // A tensor whose axes the file has as `as_`.
        let other = |gguf: &str, name: &str, shape: &[usize], as_: &[usize], value| Want {
            shape: as_.to_vec(),
            parts: vec![Piece {
                hf: hf(name),
                shape: shape.to_vec(),
                change: Change {
                    value,
                    ..Change::default()
                },
            }],
            ..want(own(gguf), hf(name), shape)
        };
        let same = |gguf: &str, name: &str, shape: &[usize]| want(own(gguf), hf(name), shape);
        wants.push(same("attn_norm.weight", "norm.weight", &[d]));
        match kind {
            'M' => wants.extend([
                same(
                    "ssm_in.weight",
                    "mixer.in_proj.weight",
                    &[inner + read + nm, d],
                ),
                other(
                    "ssm_conv1d.weight",
                    "mixer.conv1d.weight",
                    &[read, 1, w],
                    &[read, w],
                    None,
                ),
                same("ssm_conv1d.bias", "mixer.conv1d.bias", &[read]),
                same("ssm_dt.bias", "mixer.dt_bias", &[nm]),
                other(
                    "ssm_a",
                    "mixer.A_log",
                    &[nm],
                    &[nm, 1],
                    Some(Other::MinusExp),
                ),
                other("ssm_d", "mixer.D", &[nm], &[nm, 1], None),
                other(
                    "ssm_norm.weight",
                    "mixer.norm.weight",
                    &[inner],
                    &[g, inner / g],
                    None,
                ),
                same("ssm_out.weight", "mixer.out_proj.weight", &[d, inner]),
            ]),
            '*' => wants.extend([
                same("attn_q.weight", "mixer.q_proj.weight", &[q, d]),
                same("attn_k.weight", "mixer.k_proj.weight", &[kv, d]),
                same("attn_v.weight", "mixer.v_proj.weight", &[kv, d]),
                same("attn_output.weight", "mixer.o_proj.weight", &[d, q]),
            ]),
            _ => {
                let each = |gguf: &str, name: &str, shape: &[usize]| {
                    let name = hf(&format!("mixer.experts.{{}}.{name}.weight"));
                    super::experts(h, own(gguf), &name, e, shape)
                };
                wants.extend([
                    same("ffn_gate_inp.weight", "mixer.gate.weight", &[e, d]),
                    same(
                        "exp_probs_b.bias",
                        "mixer.gate.e_score_correction_bias",
                        &[e],
                    ),
                    each("ffn_up_exps.weight", "up_proj", &[eh, d])?,
                    each("ffn_down_exps.weight", "down_proj", &[d, eh])?,
                    same(
                        "ffn_up_shexp.weight",
                        "mixer.shared_experts.up_proj.weight",
                        &[sh, d],
                    ),
                    same(
                        "ffn_down_shexp.weight",
                        "mixer.shared_experts.down_proj.weight",
                        &[d, sh],
                    ),
                ]);
            }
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
    fn a_nemotron_with_experts_is_read() {
        let n = Value::U32;
        let meta = vec![
            ("block_count", n(4)),
            ("context_length", n(1024)),
            ("embedding_length", n(32)),
            ("feed_forward_length", Value::I32s(vec![0, 32, 0, 64])),
            ("attention.head_count", n(2)),
            ("attention.head_count_kv", Value::I32s(vec![0, 0, 1, 1])),
            ("attention.key_length", n(32)),
            ("attention.value_length", n(32)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("expert_count", n(3)),
            ("expert_used_count", n(2)),
            ("expert_group_count", n(1)),
            ("expert_feed_forward_length", n(32)),
            ("expert_shared_feed_forward_length", n(64)),
            ("expert_weights_norm", Value::Bool(true)),
            ("expert_weights_scale", Value::F32(2.5)),
            ("ssm.conv_kernel", n(4)),
            ("ssm.state_size", n(8)),
            ("ssm.group_count", n(2)),
            ("ssm.inner_size", n(64)),
            ("ssm.time_step_rank", n(4)),
            // The last layer guesses further tokens and is left out.
            ("nextn_predict_layers", n(1)),
        ];
        let t = |name: &str, shape: &[usize]| (name.to_string(), shape.to_vec());
        let tensors = [
            t("token_embd.weight", &[4, 32]),
            t("output_norm.weight", &[32]),
            t("output.weight", &[4, 32]),
            t("blk.0.attn_norm.weight", &[32]),
            t("blk.0.ssm_in.weight", &[164, 32]),
            t("blk.0.ssm_conv1d.weight", &[96, 4]),
            t("blk.0.ssm_conv1d.bias", &[96]),
            t("blk.0.ssm_dt.bias", &[4]),
            t("blk.0.ssm_a", &[4, 1]),
            t("blk.0.ssm_d", &[4, 1]),
            t("blk.0.ssm_norm.weight", &[2, 32]),
            t("blk.0.ssm_out.weight", &[32, 64]),
            t("blk.1.attn_norm.weight", &[32]),
            t("blk.1.ffn_gate_inp.weight", &[3, 32]),
            t("blk.1.exp_probs_b.bias", &[3]),
            t("blk.1.ffn_up_exps.weight", &[3, 32, 32]),
            t("blk.1.ffn_down_exps.weight", &[3, 32, 32]),
            t("blk.1.ffn_up_shexp.weight", &[64, 32]),
            t("blk.1.ffn_down_shexp.weight", &[32, 64]),
            t("blk.2.attn_norm.weight", &[32]),
            t("blk.2.attn_q.weight", &[64, 32]),
            t("blk.2.attn_k.weight", &[32, 32]),
            t("blk.2.attn_v.weight", &[32, 32]),
            t("blk.2.attn_output.weight", &[32, 64]),
            t("blk.3.nextn.enorm.weight", &[32]),
        ];
        let (src, config) = reads("nemotron_h_moe", "tekken", meta, &tensors);
        let kinds = config.get("hybrid_override_pattern").unwrap();
        assert_eq!(kinds.as_str(), Some("ME*"));
        assert!(src.contains("const SCALE = 2.5;"), "{src}");
    }
}
