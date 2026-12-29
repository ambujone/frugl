//! Gemma 4: 12B and 31B, 26B, which has experts next to its MLP, and E2B and E4B,
//! whose layers have an input of their own.

use super::*;

/// The one number that the layers of `of` have in `list`, 0 if there is none.
fn one_of(key: &str, list: &[u64], of: impl Fn(usize) -> bool) -> Result<u64, String> {
    let mut own = (list.iter().enumerate()).filter_map(|(l, &n)| of(l).then_some(n));
    let first = own.next().unwrap_or(0);
    match own.all(|n| n == first) {
        true => Ok(first),
        false => Err(format!(
            "`{key}` gives layers of one kind different numbers, which frugl does not train"
        )),
    }
}

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    f.plain_rope()?;
    let layers = f.layers()?;
    let window = f.windows(layers)?;
    let shared = match f.has("attention.shared_kv_layers") {
        true => h.count("gemma4.attention.shared_kv_layers")?,
        false => 0,
    };
    let own = layers.checked_sub(shared).filter(|&n| n >= 2);
    let own = own.ok_or("`gemma4.attention.shared_kv_layers` leaves no two layers with keys")?;
    let own = own as usize;
    // llama.cpp takes the last two layers with keys, whatever their kinds are.
    if shared > 0 && !(window[own - 2] && !window[own - 1]) {
        return Err(
            "`gemma4.attention.sliding_window_pattern` does not end the layers with keys of \
             their own with one with a sliding window and one with full attention, so llama.cpp \
             and transformers run the model in two ways"
                .into(),
        );
    }

    let key = "gemma4.attention.head_count_kv";
    let kv = f.each("attention.head_count_kv", layers as usize)?;
    let (kv, full_kv) = (
        one_of(key, &kv, |l| window[l])?,
        one_of(key, &kv, |l| !window[l])?,
    );
    let key = "gemma4.feed_forward_length";
    let mlp = f.each("feed_forward_length", layers as usize)?;
    let (mlp, late) = (
        one_of(key, &mlp, |l| l < own)?,
        one_of(key, &mlp, |l| l >= own)?,
    );
    if shared > 0 && late != mlp && late != 2 * mlp {
        return Err(format!(
            "`{key}` is {late} in the last layers and {mlp} in the others, and frugl trains only \
             the same number or twice of it"
        ));
    }
    let (head, full_head) = (
        f.n("attention.key_length_swa")?,
        f.n("attention.key_length")?,
    );
    for (key, want) in [
        ("attention.value_length", full_head),
        ("rope.dimension_count", full_head),
        ("attention.value_length_swa", head),
        ("rope.dimension_count_swa", head),
    ] {
        if f.has(key) && f.n(key)? != want {
            return Err(format!(
                "`gemma4.{key}` is not {want}, the channels of a head"
            ));
        }
    }
    // Without a matrix for the values the one for the keys gives them.
    let first = window.iter().position(|w| !w).unwrap_or(0);
    let joined = !h
        .tensors
        .contains_key(&format!("blk.{first}.attn_v.weight"));
    if !joined && kv != full_kv {
        return Err(
            "`gemma4.attention.head_count_kv` differs between the layers and each of them has \
             values of its own, which frugl does not train"
                .into(),
        );
    }
    let side = match f.has("embedding_length_per_layer_input") {
        true => h.count("gemma4.embedding_length_per_layer_input")?,
        false => 0,
    };
    let experts = match f.has("expert_count") {
        true => h.count("gemma4.expert_count")?,
        false => 0,
    };
    let types: Vec<String> = (window.iter())
        .map(|w| match w {
            true => quote("sliding_attention"),
            false => quote("full_attention"),
        })
        .collect();

    let mut c = f.common("Gemma4ForCausalLM", "gemma4_text")?;
    c.retain(|field| !["head_dim", "hidden_act"].contains(&field.0));
    c.extend([
        ("hidden_activation", quote("gelu_pytorch_tanh")),
        ("head_dim", head.to_string()),
        ("global_head_dim", full_head.to_string()),
        ("num_key_value_heads", kv.to_string()),
        ("attention_k_eq_v", joined.to_string()),
        ("intermediate_size", mlp.to_string()),
        ("use_double_wide_mlp", (late > mlp).to_string()),
        ("num_kv_shared_layers", shared.to_string()),
        ("hidden_size_per_layer_input", side.to_string()),
        ("vocab_size_per_layer_input", f.vocab()?.to_string()),
        ("layer_types", format!("[{}]", types.join(", "))),
        (
            "sliding_window",
            f.n("attention.sliding_window")?.to_string(),
        ),
        (
            "final_logit_softcapping",
            f.number("final_logit_softcapping")?.to_string(),
        ),
        (
            "rope_parameters",
            format!(
                r#"{{
    "sliding_attention": {{"rope_type": "default", "rope_theta": {}}},
    "full_attention": {{"rope_type": "proportional", "rope_theta": {}, "partial_rotary_factor": {}}}
  }}"#,
                f.number("rope.freq_base_swa")?,
                f.number("rope.freq_base")?,
                turned_part(h, full_head)?,
            ),
        ),
    ]);
    if experts > 0 {
        let inside = f.n("expert_feed_forward_length")?;
        c.extend([
            ("enable_moe_block", true.to_string()),
            ("num_experts", experts.to_string()),
            ("top_k_experts", f.n("expert_used_count")?.to_string()),
            ("moe_intermediate_size", inside.to_string()),
        ]);
    }
    if joined {
        c.push(("num_global_key_value_heads", full_kv.to_string()));
    }
    Ok(Family {
        config: object(&c),
        wants: wants(h, layers, own, side > 0, experts > 0)?,
    })
}

/// The tensors of a layer in the file and in Hugging Face's.
const LAYER: [(&str, &str); 14] = [
    ("attn_norm.weight", "input_layernorm.weight"),
    ("attn_q.weight", "self_attn.q_proj.weight"),
    ("attn_q_norm.weight", "self_attn.q_norm.weight"),
    ("attn_output.weight", "self_attn.o_proj.weight"),
    (
        "post_attention_norm.weight",
        "post_attention_layernorm.weight",
    ),
    ("ffn_norm.weight", "pre_feedforward_layernorm.weight"),
    ("ffn_gate.weight", "mlp.gate_proj.weight"),
    ("ffn_up.weight", "mlp.up_proj.weight"),
    ("ffn_down.weight", "mlp.down_proj.weight"),
    ("post_ffw_norm.weight", "post_feedforward_layernorm.weight"),
    ("layer_output_scale.weight", "layer_scalar"),
    // Those of a layer that reads the keys of an earlier one may be missing.
    ("attn_k.weight", "self_attn.k_proj.weight"),
    ("attn_k_norm.weight", "self_attn.k_norm.weight"),
    ("attn_v.weight", "self_attn.v_proj.weight"),
];

/// Those of the input that a layer has of its own.
const SIDE: [(&str, &str); 3] = [
    ("inp_gate.weight", "per_layer_input_gate.weight"),
    ("proj.weight", "per_layer_projection.weight"),
    ("post_norm.weight", "post_per_layer_input_norm.weight"),
];

/// Those of the experts and of their router.
const EXPERTS: [(&str, &str); 8] = [
    (
        "post_ffw_norm_1.weight",
        "post_feedforward_layernorm_1.weight",
    ),
    (
        "pre_ffw_norm_2.weight",
        "pre_feedforward_layernorm_2.weight",
    ),
    (
        "post_ffw_norm_2.weight",
        "post_feedforward_layernorm_2.weight",
    ),
    ("ffn_gate_inp.scale", "router.scale"),
    ("ffn_gate_inp.weight", "router.proj.weight"),
    ("ffn_down_exps.scale", "router.per_expert_scale"),
    ("ffn_gate_up_exps.weight", "experts.gate_up_proj"),
    ("ffn_down_exps.weight", "experts.down_proj"),
];

fn wants(
    h: &Head,
    layers: u64,
    own: usize,
    side: bool,
    experts: bool,
) -> Result<Vec<Want>, String> {
    let mut all: Vec<(String, String)> = Vec::new();
    let mut whole = |gguf: &str, hf: &str| all.push((gguf.into(), hf.into()));
    whole("token_embd.weight", "model.embed_tokens.weight");
    whole("output_norm.weight", "model.norm.weight");
    if side {
        for (gguf, hf) in [
            ("per_layer_token_embd", "embed_tokens_per_layer"),
            ("per_layer_model_proj", "per_layer_model_projection"),
            ("per_layer_proj_norm", "per_layer_projection_norm"),
        ] {
            whole(&format!("{gguf}.weight"), &format!("model.{hf}.weight"));
        }
    }
    if h.tensors.contains_key("output.weight") {
        whole("output.weight", "lm_head.weight");
    }
    let side = if side { &SIDE[..] } else { &[] };
    let experts = if experts { &EXPERTS[..] } else { &[] };
    for l in 0..layers as usize {
        for (gguf, hf) in LAYER.iter().chain(side).chain(experts) {
            let name = format!("blk.{l}.{gguf}");
            let may_miss = *gguf == "attn_v.weight" || (l >= own && gguf.starts_with("attn_k"));
            if !may_miss || h.tensors.contains_key(&name) {
                all.push((name, format!("model.layers.{l}.{hf}")));
            }
        }
    }
    all.into_iter()
        .map(|(gguf, hf)| same(h, gguf, hf))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::tests::reads;
    use super::*;

    /// The program and the config of a small Gemma 4 with layers of the kinds
    /// `window`, of which the last `shared` read the keys of earlier ones. With
    /// `side` they have an input of their own, else the keys are the values with
    /// full attention. With `experts` there are 4 of them next to each MLP.
    fn small(window: &[bool], shared: usize, side: usize, experts: bool) -> (String, Json) {
        let layers = window.len();
        let kv = |w: bool| if w || side > 0 { 2 } else { 1 };
        let n = |n: usize| Value::U32(n as u32);
        let f = Value::F32;
        let mut meta = vec![
            ("block_count", n(layers)),
            ("context_length", n(64)),
            ("embedding_length", n(32)),
            ("feed_forward_length", n(64)),
            ("attention.head_count", n(2)),
            (
                "attention.head_count_kv",
                Value::I32s(window.iter().map(|&w| kv(w)).collect()),
            ),
            ("rope.freq_base", f(1e6)),
            ("rope.freq_base_swa", f(1e4)),
            ("attention.layer_norm_rms_epsilon", f(1e-6)),
            ("attention.key_length", n(32)),
            ("attention.key_length_swa", n(16)),
            ("rope.dimension_count", n(32)),
            ("rope.dimension_count_swa", n(16)),
            ("final_logit_softcapping", f(30.0)),
            ("attention.sliding_window", n(8)),
            ("attention.shared_kv_layers", n(shared)),
            ("embedding_length_per_layer_input", n(side)),
            (
                "attention.sliding_window_pattern",
                Value::Bools(window.to_vec()),
            ),
        ];
        if experts {
            meta.extend([
                ("expert_count", n(4)),
                ("expert_used_count", n(2)),
                ("expert_feed_forward_length", n(16)),
            ]);
        }
        let mut all = vec![
            ("token_embd.weight".to_string(), vec![4, 32]),
            ("output_norm.weight".into(), vec![32]),
            (ROPE_FREQS.into(), vec![16]),
        ];
        if side > 0 {
            all.push(("per_layer_token_embd.weight".into(), vec![4, layers * side]));
            all.push((
                "per_layer_model_proj.weight".into(),
                vec![layers * side, 32],
            ));
            all.push(("per_layer_proj_norm.weight".into(), vec![side]));
        }
        for (l, &w) in window.iter().enumerate() {
            let head = if w { 16 } else { 32 };
            let keys = kv(w) as usize * head;
            let mut own = vec![
                ("attn_norm", vec![32]),
                ("attn_q", vec![2 * head, 32]),
                ("attn_q_norm", vec![head]),
                ("attn_output", vec![32, 2 * head]),
                ("post_attention_norm", vec![32]),
                ("ffn_norm", vec![32]),
                ("ffn_gate", vec![64, 32]),
                ("ffn_up", vec![64, 32]),
                ("ffn_down", vec![32, 64]),
                ("post_ffw_norm", vec![32]),
                ("layer_output_scale", vec![1]),
            ];
            if l < layers - shared {
                own.push(("attn_k", vec![keys, 32]));
                own.push(("attn_k_norm", vec![head]));
                if w || side > 0 {
                    own.push(("attn_v", vec![keys, 32]));
                }
            }
            if side > 0 {
                own.push(("inp_gate", vec![side, 32]));
                own.push(("proj", vec![32, side]));
                own.push(("post_norm", vec![32]));
            }
            if experts {
                own.push(("post_ffw_norm_1", vec![32]));
                own.push(("pre_ffw_norm_2", vec![32]));
                own.push(("post_ffw_norm_2", vec![32]));
                own.push(("ffn_gate_inp", vec![4, 32]));
                own.push(("ffn_gate_up_exps", vec![4, 32, 32]));
                own.push(("ffn_down_exps", vec![4, 32, 16]));
                all.push((format!("blk.{l}.ffn_gate_inp.scale"), vec![32]));
                all.push((format!("blk.{l}.ffn_down_exps.scale"), vec![4]));
            }
            all.extend((own.into_iter()).map(|(n, s)| (format!("blk.{l}.{n}.weight"), s)));
        }
        reads("gemma4", "gemma4", meta, &all)
    }

    #[test]
    fn an_e4b_keeps_its_shared_keys_and_the_input_of_each_layer() {
        let (src, config) = small(&[true, false, true, false], 2, 32, false);
        assert!(src.contains("ple_w"), "{src}");
        let n = |key: &str| config.get(key).and_then(Json::as_f64);
        assert_eq!(n("num_kv_shared_layers"), Some(2.0));
        assert_eq!(
            (n("head_dim"), n("global_head_dim")),
            (Some(16.0), Some(32.0))
        );
        assert_eq!(config.get("attention_k_eq_v"), Some(&Json::Bool(false)));
    }

    #[test]
    fn a_31b_keeps_the_heads_of_each_kind_of_layer() {
        let (_, config) = small(&[true, true, false], 0, 0, false);
        let n = |key: &str| config.get(key).and_then(Json::as_f64);
        assert_eq!(n("num_key_value_heads"), Some(2.0));
        assert_eq!(n("num_global_key_value_heads"), Some(1.0));
        assert_eq!(config.get("attention_k_eq_v"), Some(&Json::Bool(true)));
        let rope = config.get("rope_parameters").unwrap();
        let full = rope.get("full_attention").unwrap();
        let part = full.get("partial_rotary_factor").and_then(Json::as_f64);
        assert_eq!(part, Some(0.25));
    }

    #[test]
    fn a_26b_keeps_its_experts() {
        let (src, config) = small(&[true, false], 0, 0, true);
        assert!(src.contains("const E = 4;"), "{src}");
        assert_eq!(config.get("top_k_experts").and_then(Json::as_u64), Some(2));
    }
}
