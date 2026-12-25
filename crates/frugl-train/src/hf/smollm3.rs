//! What a SmolLM3, `SmolLM3ForCausalLM`, adds to the program of a Llama:
//! every fourth layer has attention without RoPE. The other parts are those of
//! [`super::program`].

use super::{count_of, refused};
use crate::json::Json;

/// The `rope_theta` of a config that gives none, as in transformers'
/// `SmolLM3Config`.
pub(super) const THETA: f64 = 2_000_000.0;
/// Its `num_key_value_heads`.
pub(super) const KV_HEADS: u64 = 4;

/// Which of `layers` layers have no RoPE: number `n` counted from 1 if this
/// divides `n`. `no_rope_layers` lists a 0 for each of them and a 1 for the
/// others. It takes the place of `no_rope_layer_interval`.
pub(super) fn read(j: &Json, layers: u64) -> Result<u64, String> {
    let listed = match j.get("no_rope_layers") {
        None | Some(Json::Null) => {
            let interval = j.get("no_rope_layer_interval");
            return interval.map_or(Ok(4), |v| count_of("no_rope_layer_interval", v));
        }
        Some(Json::Arr(list)) => list,
        Some(_) => return Err(refused("no_rope_layers", "is not a list")),
    };
    let first = listed.iter().position(|l| l.as_u64() == Some(0));
    let every = first.map_or(layers, |l| l as u64) + 1;
    let regular = |(l, turns): (u64, &Json)| {
        turns.as_u64() == Some(u64::from(!(l + 1).is_multiple_of(every)))
    };
    let mut mine = (0..layers).zip(listed);
    if (listed.len() as u64) < layers || !mine.all(regular) {
        let why = format!("does not leave RoPE out of every n-th of {layers} layers");
        return Err(refused("no_rope_layers", &why));
    }
    Ok(every)
}

/// The lines of `forward` before the loop over the layers.
pub(super) const ANGLES: &str = "  // The angles of the layers without RoPE are 0.
  let c0 = cos(0.0 * angle);
  let s0 = sin(0.0 * angle);
";

/// The lines at the start of layer `l`, which pick its angles.
pub(super) const PICK: &str = "    var c = ct;
    var s = st;
    if (l + 1) % NO_ROPE == 0 { c = c0; s = s0; }
";

#[cfg(test)]
mod tests {
    use super::super::tests::{compile, opts, param_count};
    use super::super::{hf_longest, hf_program};

    /// The fields of SmolLM3-3B's config.json that the program reads, with
    /// `layers` for `no_rope_layers`.
    fn smollm3(layers: &str) -> String {
        format!(
            r#"{{"architectures": ["SmolLM3ForCausalLM"], "attention_bias": false,
            "attention_dropout": 0.0, "hidden_act": "silu", "hidden_size": 2048,
            "intermediate_size": 11008, "max_position_embeddings": 65536, "mlp_bias": false,
            "no_rope_layer_interval": 4, "no_rope_layers": {layers}, "num_attention_heads": 16,
            "num_hidden_layers": 36, "num_key_value_heads": 4, "rms_norm_eps": 1e-06,
            "rope_scaling": null, "rope_theta": 5000000.0, "sliding_window": null,
            "use_sliding_window": false, "vocab_size": 128256}}"#
        )
    }

    /// The count is that of the tensors in the model's files, which have no
    /// `lm_head`: a config without `tie_word_embeddings` ties it.
    #[test]
    fn smollm3_compiles_with_its_param_count() {
        let list = format!("[{}]", ["1, 1, 1, 0"; 9].join(", "));
        let src = hf_program(smollm3(&list).as_bytes(), &opts()).unwrap();
        assert!(src.contains("3,075,098,624 params"), "{src}");
        assert!(src.contains("const NO_ROPE = 4;"));
        assert_eq!(param_count(&compile(&src)), 3_075_098_624);
        assert_eq!(hf_longest(smollm3(&list).as_bytes()), Ok(Some(65_536)));
        // Without the list the interval says the same.
        assert_eq!(
            hf_program(smollm3("null").as_bytes(), &opts()),
            Ok(src.clone())
        );
        let short = smollm3("null").replace(r#""num_key_value_heads": 4, "#, "");
        assert_eq!(hf_program(short.as_bytes(), &opts()), Ok(src));
    }

    #[test]
    fn layers_without_rope_at_other_places_are_refused() {
        let every_layer_turns = format!("[{}]", ["1"; 36].join(", "));
        let src = hf_program(smollm3(&every_layer_turns).as_bytes(), &opts()).unwrap();
        assert!(src.contains("const NO_ROPE = 37;"));
        let odd = format!("[0, {}]", ["1"; 35].join(", "));
        for bad in [&odd, "[1, 1, 1, 0]", "4"] {
            let e = hf_program(smollm3(bad).as_bytes(), &opts()).unwrap_err();
            assert!(e.starts_with("`no_rope_layers` "), "{e}");
        }
    }
}
