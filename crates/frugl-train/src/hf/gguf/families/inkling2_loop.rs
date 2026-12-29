//! The text model of an Inkling-2-Mini.

use super::*;
use crate::quantized::{EACH, ROWS};

const KEYS: [&str; 36] = [
    "activation.situ_beta",
    "activation.situ_linear_beta",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.key_length_swa",
    "attention.layer_norm_rms_epsilon",
    "attention.log_scale_alpha",
    "attention.log_scale_floor",
    "attention.qk_clip",
    "attention.relative_clip",
    "attention.relative_extent",
    "attention.relative_length",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "attention.value_length",
    "attention.value_length_swa",
    "attn_res.block_size",
    "block_count",
    "context_length",
    "embedding_length",
    "expert_count",
    "expert_feed_forward_length",
    "expert_used_count",
    "expert_weights_scale",
    // Of an MLP without experts, which the model does not have.
    "feed_forward_length",
    "final_logit_softcapping",
    "loop.count",
    "loop.end",
    "loop.gate_rank",
    "loop.start",
    "loop.varying",
    // There is no RoPE.
    "rope.dimension_count",
    "shortconv.l_cache",
    "vocab_size",
    "vocab_size_unpadded",
];

/// How the axes of a tensor are here, next to those of the published file.
#[derive(Clone, Copy)]
enum Axes {
    /// As they are.
    Same,
    /// A convolution, which has an axis of 1 more in the published file.
    Conv,
    /// Its rows are the columns.
    Turned,
    /// So they are, and the first one there is the last here.
    Back,
}

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.only(&KEYS)?;
    let mut c = f.common("", "inkling2_loop_text")?;
    let layers = f.layers()? as usize;
    let all: Vec<usize> = (0..layers).collect();
    let heads = f.same_in("attention.head_count", &all)?;
    let kv_heads = f.same_in("attention.head_count_kv", &all)?;
    let head = f.n("attention.key_length")?;
    for key in ["value_length", "key_length_swa", "value_length_swa"] {
        f.must(&format!("attention.{key}"), head)?;
    }
    let window = f.n("attention.sliding_window")?;
    f.must("attention.relative_extent", window)?;
    let sliding = f.flags("attention.sliding_window_pattern", layers)?;
    let mlp = f.same_in("expert_feed_forward_length", &all)?;
    let top = f.same_in("expert_used_count", &all)?;
    let experts = f.n("expert_count")?;
    let (rel, conv) = (f.n("attention.relative_length")?, f.n("shortconv.l_cache")?);
    let (start, end, rank) = (f.n("loop.start")?, f.n("loop.end")?, f.n("loop.gate_rank")?);
    let varying = f.flag("loop.varying")?;
    let tokens = f.n("vocab_size_unpadded")?;
    if h.list("tokenizer.ggml.tokens")?.len() as u64 != tokens {
        return Err(format!(
            "`{}` is {tokens}, and the tokenizer has another number of tokens",
            f.key("vocab_size_unpadded")
        ));
    }
    let kind = |&s: &bool| {
        if s {
            "\"hybrid_sliding\""
        } else {
            "\"hybrid\""
        }
    };
    let number = |key: &str| f.number(key).map(|x| x.to_string());
    c.extend([
        ("model_max_length", f.n("context_length")?.to_string()),
        ("unpadded_vocab_size", tokens.to_string()),
        ("num_key_value_heads", kv_heads.to_string()),
        ("swa_num_attention_heads", heads.to_string()),
        ("swa_num_key_value_heads", kv_heads.to_string()),
        ("swa_head_dim", head.to_string()),
        ("layer_types", array(sliding.iter().map(kind))),
        ("sliding_window_size", window.to_string()),
        ("d_rel", rel.to_string()),
        ("rel_extent", window.to_string()),
        ("sconv_kernel_size", conv.to_string()),
        (
            "log_scaling_n_floor",
            f.n("attention.log_scale_floor")?.to_string(),
        ),
        ("log_scaling_alpha", number("attention.log_scale_alpha")?),
        ("qk_l2_clip_threshold", number("attention.qk_clip")?),
        ("rel_l2_clip_threshold", number("attention.relative_clip")?),
        (
            "n_layers_per_attn_res_block",
            f.n("attn_res.block_size")?.to_string(),
        ),
        ("n_routed_experts", experts.to_string()),
        ("num_experts_per_tok", top.to_string()),
        ("intermediate_size", mlp.to_string()),
        ("mlp_gate_softcap", number("activation.situ_beta")?),
        ("mlp_up_softcap", number("activation.situ_linear_beta")?),
        ("route_scale", number("expert_weights_scale")?),
        (
            "final_logit_softcapping",
            number("final_logit_softcapping")?,
        ),
        (
            "loop_config",
            format!(
                "{{\"core_start\": {start}, \"core_end\": {end}, \"num_passes\": {}, \
                 \"gate_rank\": {rank}, \"is_varloop\": {varying}}}",
                f.n("loop.count")?
            ),
        ),
    ]);

    let (v, d, nh) = (
        f.vocab()?,
        f.size(&[f.n("embedding_length")?])?,
        f.size(&[heads])?,
    );
    let (qc, kc) = (f.size(&[heads, head])?, f.size(&[kv_heads, head])?);
    let (hs, r, w, k) = (
        f.size(&[head])?,
        f.size(&[rel])?,
        f.size(&[window])?,
        f.size(&[conv])?,
    );
    let (relc, dynamic) = (f.size(&[heads, rel])?, f.size(&[kv_heads, conv])?);
    let (e, mlp, g) = (f.size(&[experts])?, f.size(&[mlp])?, f.size(&[rank])?);
    let one = |gguf: &str, hf: &str, shape: &[usize]| {
        want(format!("{gguf}.weight"), format!("model.llm.{hf}"), shape)
    };
    let mut wants = vec![
        one("token_embd", "embed.weight", &[v, d]),
        one("token_embd_norm", "embed_norm.weight", &[d]),
        one("output_res_query", "attn_res.output_query", &[d]),
        one("output_norm", "norm.weight", &[d]),
        one("output", "unembed.weight", &[v, d]),
    ];
    for (l, &sliding) in sliding.iter().enumerate() {
        use Axes::*;
        let mut layer = vec![
            ("attn_q", "attn.wq_du.weight", [qc, d], Same),
            ("attn_k", "attn.wk_dv.weight", [kc, d], Same),
            ("attn_v", "attn.wv_dv.weight", [kc, d], Same),
            ("attn_output", "attn.wo_ud.weight", [d, qc], Same),
            ("attn_gate", "attn.gate_attn.weight", [qc, d], Same),
            ("attn_rel", "attn.wr_du.weight", [relc, d], Same),
            ("attn_rel_bias", "attn.rel_logits_proj.proj", [r, w], Turned),
            (
                "attn_sink_proj",
                "attn.attn_sink_proj.weight",
                [nh, d],
                Same,
            ),
            ("attn_q_clip", "attn.q_l2_clip.scale", [nh, hs], Same),
            ("attn_rel_clip", "attn.rel_l2_clip.scale", [nh, r], Same),
            ("attn_post_conv", "attn_sconv.weight", [d, k], Conv),
            ("ffn_post_conv", "mlp_sconv.weight", [d, k], Conv),
            ("ffn_gate_inp", "mlp.gate.weight", [e, d], Same),
        ];
        let mut norms = vec![("ffn_norm", "mlp_norm.weight")];
        if sliding {
            layer.extend([
                ("attn_k_conv", "attn.k_sconv.weight", [kc, k], Conv),
                ("attn_v_conv", "attn.v_sconv.weight", [kc, k], Conv),
            ]);
            norms.push(("attn_norm", "attn_norm.weight"));
        } else {
            layer.extend([
                ("attn_k_conv", "attn.k_sconv.static_w", [k, kc], Back),
                ("attn_v_conv", "attn.v_sconv.static_w", [k, kc], Back),
                (
                    "attn_k_conv_proj",
                    "attn.k_sconv.weight_proj",
                    [dynamic, d],
                    Same,
                ),
                (
                    "attn_v_conv_proj",
                    "attn.v_sconv.weight_proj",
                    [dynamic, d],
                    Same,
                ),
            ]);
            norms.extend([
                ("attn_q_inp_norm", "q_input_norm.weight"),
                ("attn_k_inp_norm", "k_input_norm.weight"),
                ("attn_v_inp_norm", "v_input_norm.weight"),
            ]);
        }
        let core = l as u64 >= start && (l as u64) < end;
        if core {
            for (from, to) in [("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")] {
                for (name, hf, shape) in [
                    ("down", "down", [g, 2 * d]),
                    ("forget", "forget", [d, g]),
                    ("gain", "gain", [d, g]),
                ] {
                    wants.push(one(
                        &format!("blk.{l}.loop_{from}_ctrl_{name}"),
                        &format!("layers.{l}.controllers.{to}.{hf}_weight"),
                        &shape,
                    ));
                }
            }
            // Two tensors have two of these rows of each layer in turn.
            let i = 2 * (l - start as usize);
            let row = |name: &str, i: usize| Piece {
                hf: format!("model.llm.middle_cycle_cross_pass_{name}{ROWS}{i}"),
                shape: vec![1, d],
                change: Change::default(),
            };
            wants.push(Want {
                gguf: format!("blk.{l}.loop_msg_query.weight"),
                shape: vec![4, d],
                f32: false,
                parts: vec![
                    row("queries", i),
                    row("kv_queries", i),
                    row("kv_queries", i + 1),
                    row("queries", i + 1),
                ],
            });
        }
        for (gguf, hf, shape, axes) in layer {
            let mut want = one(
                &format!("blk.{l}.{gguf}"),
                &format!("layers.{l}.{hf}"),
                &shape,
            );
            match axes {
                Same => {}
                Conv => want.parts[0].shape = vec![shape[0], 1, shape[1]],
                Turned | Back => {
                    want.shape.reverse();
                    fits(h, &want.gguf, &want.shape)?;
                    want.parts[0].change = Change {
                        turned: Some(shape[1]),
                        rows: matches!(axes, Back).then(|| Order((0..shape[0]).rev().collect())),
                        ..Change::default()
                    };
                }
            }
            wants.push(want);
        }
        for (gguf, hf) in norms {
            wants.push(one(
                &format!("blk.{l}.{gguf}"),
                &format!("layers.{l}.{hf}"),
                &[d],
            ));
        }
        wants.push(one(
            &format!("blk.{l}.ffn_res_query"),
            &format!("attn_res.mlp_queries.{l}"),
            &[d],
        ));
        // The published file counts them from the second layer.
        if l > 0 {
            let shape = [3, d];
            wants.push(one(
                &format!("blk.{l}.attn_res_query"),
                &format!("attn_res.attn_queries.{}", l - 1),
                if sliding { &shape[1..] } else { &shape },
            ));
        }
        wants.push(want(
            format!("blk.{l}.exp_probs_b.bias"),
            format!("model.llm.layers.{l}.mlp.gate.bias"),
            &[e],
        ));
        // Each expert has its gates above its up projections here, and one row
        // of each in turn there.
        let gate_up = format!("blk.{l}.ffn_gate_up_exps.weight");
        let hf = format!("model.llm.layers.{l}.mlp.experts.w13_weight{EACH}{{}}");
        let mut gate_up = super::experts(h, gate_up, &hf, e, &[2 * mlp, d])?;
        for part in &mut gate_up.parts {
            part.change = Change::rows(Some(Order::rope(2 * mlp, 1).inverse()));
        }
        wants.push(gate_up);
        wants.push(one(
            &format!("blk.{l}.ffn_down_exps"),
            &format!("layers.{l}.mlp.experts.w2_weight"),
            &[e, d, mlp],
        ));
    }
    Ok(Family {
        config: around("Inkling2LoopForConditionalGeneration", "inkling2_loop", c),
        wants,
    })
}

#[cfg(test)]
mod tests {
    use super::super::tests::reads;
    use super::*;

    #[test]
    fn an_inkling_2_is_read() {
        let n = Value::U32;
        let meta = vec![
            ("block_count", n(4)),
            ("context_length", n(1024)),
            ("embedding_length", n(32)),
            ("feed_forward_length", n(32)),
            ("attention.head_count", Value::I32s(vec![2; 4])),
            ("attention.head_count_kv", Value::I32s(vec![1; 4])),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("attention.key_length", n(32)),
            ("attention.value_length", n(32)),
            ("attention.key_length_swa", n(32)),
            ("attention.value_length_swa", n(32)),
            ("attention.sliding_window", n(8)),
            (
                "attention.sliding_window_pattern",
                Value::Bools(vec![true, false, true, false]),
            ),
            ("attention.relative_length", n(4)),
            ("attention.relative_extent", n(8)),
            ("attention.relative_clip", Value::F32(8.0)),
            ("attention.qk_clip", Value::F32(22.5)),
            ("attention.log_scale_floor", n(64)),
            ("attention.log_scale_alpha", Value::F32(0.1)),
            ("vocab_size", n(6)),
            ("vocab_size_unpadded", n(4)),
            ("shortconv.l_cache", n(3)),
            ("expert_count", n(3)),
            ("expert_used_count", n(2)),
            ("expert_feed_forward_length", n(32)),
            ("expert_weights_scale", Value::F32(8.0)),
            ("activation.situ_beta", Value::F32(4.0)),
            ("activation.situ_linear_beta", Value::F32(25.0)),
            ("attn_res.block_size", n(2)),
            ("final_logit_softcapping", Value::F32(30.0)),
            ("loop.start", n(2)),
            ("loop.end", n(4)),
            ("loop.count", n(3)),
            ("loop.gate_rank", n(4)),
            ("loop.varying", Value::Bool(false)),
        ];
        let t = |name: &str, shape: &[usize]| (name.to_string(), shape.to_vec());
        // Rows of the embedding after the last token are part of the model.
        let mut tensors = vec![
            t("token_embd.weight", &[6, 32]),
            t("token_embd_norm.weight", &[32]),
            t("output_res_query.weight", &[32]),
            t("output_norm.weight", &[32]),
            t("output.weight", &[6, 32]),
        ];
        for l in 0..4 {
            let mut add = |name: &str, shape: &[usize]| {
                tensors.push(t(&format!("blk.{l}.{name}"), shape));
            };
            for (name, shape) in [
                ("attn_q", &[64, 32][..]),
                ("attn_k", &[32, 32]),
                ("attn_v", &[32, 32]),
                ("attn_output", &[32, 64]),
                ("attn_gate", &[64, 32]),
                ("attn_rel", &[8, 32]),
                ("attn_rel_bias", &[8, 4]),
                ("attn_sink_proj", &[2, 32]),
                ("attn_q_clip", &[2, 32]),
                ("attn_rel_clip", &[2, 4]),
                ("attn_k_conv", &[32, 3]),
                ("attn_v_conv", &[32, 3]),
                ("attn_post_conv", &[32, 3]),
                ("ffn_post_conv", &[32, 3]),
                ("ffn_norm", &[32]),
                ("ffn_res_query", &[32]),
                ("ffn_gate_inp", &[3, 32]),
                ("ffn_gate_up_exps", &[3, 64, 32]),
                ("ffn_down_exps", &[3, 32, 32]),
            ] {
                add(&format!("{name}.weight"), shape);
            }
            add("exp_probs_b.bias", &[3]);
            if l % 2 == 0 {
                add("attn_norm.weight", &[32]);
            } else {
                for name in ["q", "k", "v"] {
                    add(&format!("attn_{name}_inp_norm.weight"), &[32]);
                }
                add("attn_k_conv_proj.weight", &[3, 32]);
                add("attn_v_conv_proj.weight", &[3, 32]);
            }
            match l {
                0 => {}
                2 => add("attn_res_query.weight", &[32]),
                _ => add("attn_res_query.weight", &[3, 32]),
            }
            if l >= 2 {
                add("loop_msg_query.weight", &[4, 32]);
                for name in ["q", "k", "v", "ffn"] {
                    add(&format!("loop_{name}_ctrl_down.weight"), &[4, 64]);
                    add(&format!("loop_{name}_ctrl_forget.weight"), &[32, 4]);
                    add(&format!("loop_{name}_ctrl_gain.weight"), &[32, 4]);
                }
            }
        }
        let (src, config) = reads("inkling2_loop", "inkling2", meta, &tensors);
        assert!(src.contains("const V = 6;  const U = 4;"), "{src}");
        let text = config.get("text_config").unwrap();
        let passes = text.get("loop_config").and_then(|l| l.get("num_passes"));
        assert_eq!(passes.unwrap().as_f64(), Some(3.0));
    }

    /// The first column there is the last row here.
    #[test]
    fn a_turned_matrix_comes_back() {
        let change = Change {
            turned: Some(2),
            rows: Some(Order(vec![2, 1, 0])),
            ..Change::default()
        };
        let hf = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let here = change.apply(hf[..].into()).into_owned();
        assert_eq!(here, [5.0, 3.0, 1.0, 6.0, 4.0, 2.0]);
        assert_eq!(change.undo(here), hf);
    }
}
