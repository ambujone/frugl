//! What a Granite, `GraniteForCausalLM`, adds to the program of a Llama:
//! four numbers of its config that scale the embedding, the attention scores,
//! what each part of a layer adds and the logits. The other parts are those
//! of [`super::program`].

use super::refused;
use crate::json::Json;

/// The multipliers of a config, which are 1 where it gives none, as in
/// transformers' `GraniteConfig`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Multipliers {
    embedding: f64,
    /// What the attention scores are multiplied by, in the place of
    /// `1 / sqrt(HS)`.
    attention: f64,
    residual: f64,
    /// What the logits are divided by.
    logits: f64,
}

pub(super) fn read(j: &Json) -> Result<Multipliers, String> {
    let get = |name: &str| match j.get(name) {
        None => Ok(1.0),
        Some(v) => (v.as_f64().filter(|x| x.is_finite() && *x > 0.0))
            .ok_or_else(|| refused(name, "is not a number above 0")),
    };
    Ok(Multipliers {
        embedding: get("embedding_multiplier")?,
        attention: get("attention_multiplier")?,
        residual: get("residual_multiplier")?,
        logits: get("logits_scaling")?,
    })
}

impl Multipliers {
    /// The name in the program, the field of the config and the value of each
    /// multiplier that changes something. The scores always have theirs.
    fn used(self) -> impl Iterator<Item = (&'static str, &'static str, f64)> {
        let all = [
            ("EMBEDDING", "embedding_multiplier", self.embedding),
            ("ATTENTION", "attention_multiplier", self.attention),
            ("RESIDUAL", "residual_multiplier", self.residual),
            ("LOGITS", "logits_scaling", self.logits),
        ];
        (all.into_iter()).filter(|&(name, _, x)| name == "ATTENTION" || x != 1.0)
    }

    /// The constants of the program.
    pub(super) fn consts(self) -> String {
        self.used()
            .map(|(name, field, x)| format!("const {name} = {x:?};   // {field}\n"))
            .collect()
    }

    /// `op` and the multiplier `name`, or nothing if it is 1.
    pub(super) fn term(self, op: &str, name: &str) -> String {
        match self.used().any(|u| u.0 == name) {
            true => format!(" {op} {name}"),
            false => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{compile, opts, param_count};
    use super::super::{Lora, NewOptions, grouped, hf_longest, hf_program};

    /// The fields of granite-3.3-2b-instruct's config.json that the program
    /// reads.
    const GRANITE_3_3_2B: &str = r#"{"architectures": ["GraniteForCausalLM"],
      "attention_bias": false, "attention_dropout": 0.0, "attention_multiplier": 0.015625,
      "embedding_multiplier": 12.0, "hidden_act": "silu", "hidden_size": 2048,
      "intermediate_size": 8192, "logits_scaling": 8.0, "max_position_embeddings": 131072,
      "mlp_bias": false, "num_attention_heads": 32, "num_hidden_layers": 40,
      "num_key_value_heads": 8, "residual_multiplier": 0.22, "rms_norm_eps": 1e-05,
      "rope_scaling": null, "rope_theta": 10000000.0, "tie_word_embeddings": true,
      "vocab_size": 49159}"#;

    /// Those of granite-4.2-3b, whose other multipliers are 1.
    const GRANITE_4_2_3B: &str = r#"{"architectures": ["GraniteForCausalLM"],
      "attention_multiplier": 0.015625, "embedding_multiplier": 1.0, "hidden_size": 2560,
      "intermediate_size": 8192, "logits_scaling": 1.0, "max_position_embeddings": 131072,
      "num_attention_heads": 40, "num_hidden_layers": 40, "num_key_value_heads": 8,
      "residual_multiplier": 1.0, "rms_norm_eps": 1e-05, "rope_parameters":
      {"rope_theta": 10000000, "rope_type": "default"}, "tie_word_embeddings": false,
      "vocab_size": 100352}"#;

    /// The counts are those of the tensors in the models' files.
    #[test]
    fn granite_compiles_with_its_param_count() {
        for (config, params) in [
            (GRANITE_3_3_2B, 2_533_539_840),
            (GRANITE_4_2_3B, 3_659_737_600),
        ] {
            let src = hf_program(config.as_bytes(), &opts()).unwrap();
            assert!(src.contains(&grouped(params)), "{src}");
            assert_eq!(param_count(&compile(&src)), params);
            assert!(src.contains("const ATTENTION = 0.015625;"));
            // A multiplier of 1 is not in the program.
            for name in ["EMBEDDING", "RESIDUAL", "LOGITS"] {
                assert_eq!(src.contains(name), config == GRANITE_3_3_2B, "{name}");
            }
            assert_eq!(hf_longest(config.as_bytes()), Ok(Some(131_072)));
        }
    }

    /// The loss of a LoRA jumps up at the rate that a Llama learns at.
    #[test]
    fn a_lora_starts_at_a_lower_rate() {
        for tune in [crate::Tune::Text, crate::Tune::Chat, crate::Tune::Grpo] {
            let lora = Some(Lora::new(16, Lora::targets("all").unwrap()));
            let o = NewOptions {
                lora,
                tune,
                ..opts()
            };
            for config in [GRANITE_3_3_2B, GRANITE_4_2_3B] {
                let src = hf_program(config.as_bytes(), &o).unwrap();
                assert!(src.contains("AdamW(lr = 2e-4);"), "{src}");
            }
        }
        let src = hf_program(GRANITE_4_2_3B.as_bytes(), &opts()).unwrap();
        assert!(src.contains("AdamW(lr = 1e-5);"), "{src}");
    }

    #[test]
    fn a_multiplier_is_a_number_above_0() {
        for bad in ["0", "-1.0", "\"12\""] {
            let config = GRANITE_3_3_2B.replace("0.22", bad);
            let e = hf_program(config.as_bytes(), &opts()).unwrap_err();
            let want = "`residual_multiplier` is not a number above 0, which frugl new cannot";
            assert!(e.starts_with(want), "{e}");
        }
    }
}
