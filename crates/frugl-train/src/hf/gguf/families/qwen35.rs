//! Qwen 3.5, without experts here and with them in [`super::qwen35moe`].

use super::*;

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    let mut c = config(&f, "Qwen3_5ForCausalLM", "qwen3_5_text")?;
    c.push(("intermediate_size", f.n("feed_forward_length")?.to_string()));
    if let Some(basis) = ternary::Basis::read(h)? {
        c.push(("hadamard_block_size", basis.block.to_string()));
    }
    of_config(object(&c))
}

/// Whether each layer has full attention rather than a Gated DeltaNet.
pub(super) fn full_layers(f: &Fields) -> Result<Vec<bool>, String> {
    let layers = f.layers()?;
    let key = f.key("attention.recurrent_layers");
    let every = match f.has("full_attention_interval") {
        true => f.n("full_attention_interval")?,
        false => 4,
    };
    (0..layers)
        .map(|l| match f.h.meta.get(&key) {
            None => Ok((l + 1).is_multiple_of(every)),
            Some(Json::Arr(list)) => match list.get(l as usize) {
                Some(Json::Bool(recurrent)) => Ok(!recurrent),
                _ => Err(format!("`{key}` does not have each layer")),
            },
            Some(_) => Err(format!("`{key}` is not an array")),
        })
        .collect()
}

/// The fields of the `config.json` of a Qwen 3.5 or of a model made like it,
/// without those of its MLPs.
pub(super) fn config(
    f: &Fields,
    arch: &str,
    kind: &str,
) -> Result<Vec<(&'static str, String)>, String> {
    let h = f.h;
    f.plain_rope()?;
    let mut c = f.common(arch, kind)?;
    let full = full_layers(f)?;
    let types: Vec<&str> = (full.iter())
        .map(|full| match full {
            true => "\"full_attention\"",
            false => "\"linear_attention\"",
        })
        .collect();
    let sections = h.list(&f.key("rope.dimension_sections"))?;
    let sections: Vec<String> = sections.iter().take(3).map(Json::tojson).collect();
    let values = f.n("ssm.time_step_rank")?;
    // [`wants`] takes memory for each row of it.
    let (keys, key, inner) = (
        f.n("ssm.group_count")?,
        f.n("ssm.state_size")?,
        f.n("ssm.inner_size")?,
    );
    let rows = keys
        .saturating_mul(key)
        .saturating_mul(2)
        .saturating_add(inner);
    for l in (0..full.len()).filter(|&l| !full[l]) {
        let name = format!("blk.{l}.ssm_conv1d.weight");
        let t = h.tensors.get(&name);
        if t.is_none_or(|t| t.shape.first() != Some(&(rows as usize))) {
            return Err(format!("the file has no `{name}` of {rows} rows"));
        }
    }
    c.extend([
        ("layer_types", format!("[{}]", types.join(", "))),
        (
            "num_key_value_heads",
            f.n("attention.head_count_kv")?.to_string(),
        ),
        (
            "linear_conv_kernel_dim",
            f.n("ssm.conv_kernel")?.to_string(),
        ),
        ("linear_num_key_heads", keys.to_string()),
        ("linear_key_head_dim", key.to_string()),
        ("linear_num_value_heads", values.to_string()),
        ("linear_value_head_dim", (inner / values).to_string()),
        (
            "rope_parameters",
            format!(
                r#"{{"rope_type": "default", "rope_theta": {}, "partial_rotary_factor": {}, "mrope_interleaved": true, "mrope_section": [{}]}}"#,
                f.number("rope.freq_base")?,
                f.n("rope.dimension_count")? as f64 / f.n("attention.key_length")? as f64,
                sections.join(", ")
            ),
        ),
    ]);
    if f.has("full_attention_interval") {
        c.push((
            "full_attention_interval",
            f.n("full_attention_interval")?.to_string(),
        ));
    }
    Ok(c)
}
