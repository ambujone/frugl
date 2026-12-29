//! Qwen 3.5 with a mixture of experts and a shared expert in each layer.

use super::*;

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    let mut c = qwen35::config(&f, "Qwen3_5MoeForCausalLM", "qwen3_5_moe_text")?;
    let m = Mixture::read(&f)?;
    c.extend(m.config());
    let config = object(&c);
    let mut wants = shared_wants(&config)?;
    wants.extend(m.wants(&f)?);
    Ok(Family { config, wants })
}

/// The tensors of the model of `config` that a Qwen 3.5 without experts has too.
pub(super) fn shared_wants(config: &str) -> Result<Vec<Want>, String> {
    let mut wants = wants(&qwen3_5_model(&Json::parse(config.as_bytes())?)?);
    wants.retain(|w| !w.gguf.contains(".ffn_"));
    Ok(wants)
}

/// The experts of each layer.
pub(super) struct Mixture {
    hidden: usize,
    experts: usize,
    /// How many of them a token goes through.
    top: u64,
    /// The channels inside each of them and inside the shared one.
    inner: usize,
    shared: usize,
}

impl Mixture {
    pub fn read(f: &Fields) -> Result<Mixture, String> {
        Ok(Mixture {
            hidden: f.n("embedding_length")? as usize,
            experts: f.n("expert_count")? as usize,
            top: f.n("expert_used_count")?,
            inner: f.n("expert_feed_forward_length")? as usize,
            shared: f.n("expert_shared_feed_forward_length")? as usize,
        })
    }

    pub fn config(&self) -> [(&'static str, String); 4] {
        [
            ("num_experts", self.experts.to_string()),
            ("num_experts_per_tok", self.top.to_string()),
            ("moe_intermediate_size", self.inner.to_string()),
            ("shared_expert_intermediate_size", self.shared.to_string()),
        ]
    }

    /// The tensors of the experts and of the router. The experts of a layer get a
    /// name each, and reading them makes the two tensors of Hugging Face's file.
    pub fn wants(&self, f: &Fields) -> Result<Vec<Want>, String> {
        let (d, n) = (self.hidden, self.inner);
        let mut wants = Vec::new();
        for l in 0..f.layers()? {
            let hf = |name: &str| format!("model.layers.{l}.mlp.{name}.weight");
            let gguf = |name: &str| format!("blk.{l}.ffn_{name}.weight");
            // The gate and up projection of each expert can be one matrix.
            let joined = f.h.tensors.contains_key(&gguf("gate_up_exps"));
            let stacks: &[(&str, &[&str], [usize; 2])] = match joined {
                true => &[
                    ("gate_up_exps", &["gate_proj", "up_proj"], [n, d]),
                    ("down_exps", &["down_proj"], [d, n]),
                ],
                false => &[
                    ("gate_exps", &["gate_proj"], [n, d]),
                    ("up_exps", &["up_proj"], [n, d]),
                    ("down_exps", &["down_proj"], [d, n]),
                ],
            };
            for (name, each, [rows, cols]) in stacks {
                let gguf = gguf(name);
                // Before memory for a name of each expert is taken.
                if f.h.tensor(&gguf)?.shape.first() != Some(&self.experts) {
                    return Err(format!(
                        "`{gguf}` does not have the {} experts of `{}`",
                        self.experts,
                        f.key("expert_count")
                    ));
                }
                let parts = (0..self.experts).flat_map(|e| {
                    each.iter().map(move |name| Piece {
                        hf: format!("model.layers.{l}.mlp.experts.{e}.{name}.weight"),
                        shape: vec![*rows, *cols],
                        change: Change::default(),
                    })
                });
                wants.push(Want {
                    gguf,
                    shape: vec![self.experts, each.len() * rows, *cols],
                    f32: false,
                    parts: parts.collect(),
                });
            }
            let shared = |name: &str| hf(&format!("shared_expert.{name}"));
            for (name, hf, shape) in [
                ("gate_inp", hf("gate"), [self.experts, d]),
                ("gate_shexp", shared("gate_proj"), [self.shared, d]),
                ("up_shexp", shared("up_proj"), [self.shared, d]),
                ("down_shexp", shared("down_proj"), [d, self.shared]),
                ("gate_inp_shexp", hf("shared_expert_gate"), [1, d]),
            ] {
                wants.push(Want {
                    gguf: gguf(name),
                    // llama.cpp has no axis of 1.
                    shape: shape.into_iter().skip_while(|&n| n == 1).collect(),
                    f32: false,
                    parts: vec![Piece {
                        hf,
                        shape: shape.to_vec(),
                        change: Change::default(),
                    }],
                });
            }
        }
        Ok(wants)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::tests::reads;
    use super::*;

    pub type Meta = Vec<(&'static str, Value)>;
    pub type Shapes = Vec<(String, Vec<usize>)>;

    /// The metadata of a small model of two layers with 4 experts, the second
    /// with full attention.
    pub fn meta() -> Meta {
        let counts = [
            ("block_count", 2),
            ("context_length", 4096),
            ("embedding_length", 32),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 16),
            ("attention.value_length", 16),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 32),
            ("expert_shared_feed_forward_length", 64),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 16),
            ("ssm.group_count", 1),
            ("ssm.time_step_rank", 2),
            ("ssm.inner_size", 32),
            ("rope.dimension_count", 8),
        ];
        let mut meta: Vec<_> = counts
            .into_iter()
            .map(|(k, n)| (k, Value::U32(n)))
            .collect();
        meta.extend([
            ("rope.dimension_sections", Value::I32s(vec![2, 1, 1, 0])),
            ("rope.freq_base", Value::F32(1e7)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            (
                "attention.recurrent_layers",
                Value::Bools(vec![true, false]),
            ),
        ]);
        meta
    }

    pub fn tensor(name: &str, shape: &[usize]) -> (String, Vec<usize>) {
        (name.to_string(), shape.to_vec())
    }

    /// The tensors that the model of [`meta`] has in every family.
    pub fn tensors() -> Shapes {
        let mut all = vec![
            tensor("token_embd.weight", &[32, 32]),
            tensor("output.weight", &[32, 32]),
            tensor("blk.0.attn_qkv_gate.weight", &[96, 32]),
            tensor("blk.0.ssm_beta_alpha.weight", &[4, 32]),
            tensor("blk.0.ssm_conv1d.weight", &[64, 4]),
            tensor("blk.0.ssm_a", &[2]),
            tensor("blk.0.ssm_dt.bias", &[2]),
            tensor("blk.0.ssm_norm.weight", &[16]),
            tensor("blk.0.ssm_out.weight", &[32, 32]),
            tensor("blk.1.attn_q.weight", &[64, 32]),
            tensor("blk.1.attn_k.weight", &[16, 32]),
            tensor("blk.1.attn_v.weight", &[16, 32]),
            tensor("blk.1.attn_output.weight", &[32, 32]),
            tensor("blk.1.attn_q_norm.weight", &[16]),
            tensor("blk.1.attn_k_norm.weight", &[16]),
        ];
        for l in 0..2 {
            for (name, shape) in [
                ("gate_inp", &[4, 32][..]),
                ("gate_exps", &[4, 32, 32]),
                ("up_exps", &[4, 32, 32]),
                ("down_exps", &[4, 32, 32]),
                ("gate_inp_shexp", &[32]),
                ("gate_shexp", &[64, 32]),
                ("up_shexp", &[64, 32]),
                ("down_shexp", &[32, 64]),
            ] {
                all.push(tensor(&format!("blk.{l}.ffn_{name}.weight"), shape));
            }
        }
        all
    }

    #[test]
    fn the_experts_of_a_qwen_3_5_are_read_from_their_two_tensors() {
        let mut all = tensors();
        all.push(tensor("output_norm.weight", &[32]));
        for l in 0..2 {
            for name in ["attn_norm", "post_attention_norm"] {
                all.push(tensor(&format!("blk.{l}.{name}.weight"), &[32]));
            }
        }
        let (_, config) = reads("qwen35moe", "qwen35", meta(), &all);
        for (name, n) in [
            ("num_experts", 4),
            ("num_experts_per_tok", 2),
            ("moe_intermediate_size", 32),
            ("shared_expert_intermediate_size", 64),
        ] {
            assert_eq!(config.get(name).and_then(Json::as_u64), Some(n), "{name}");
        }
        // Some files have both projections of each expert as one matrix.
        all.retain(|t| !t.0.contains("_up_exps"));
        for t in all.iter_mut().filter(|t| t.0.contains("gate_exps")) {
            *t = (t.0.replace("gate_exps", "gate_up_exps"), vec![4, 64, 32]);
        }
        reads("qwen35moe", "qwen35", meta(), &all);
    }

    /// The program scales by 1 + w, and bf16 has no w for a sum of 0.0157.
    #[test]
    fn norms_near_0_stay_in_f32() {
        let mut all = tensors();
        all.push(tensor("output_norm.weight", &[32]));
        for l in 0..2 {
            for name in ["attn_norm", "post_attention_norm"] {
                all.push(tensor(&format!("blk.{l}.{name}.weight"), &[32]));
            }
        }
        let with = |small: f32| {
            let of = |name: &str| match name {
                "output_norm.weight" => small,
                _ if name.contains("norm") => 1.5,
                _ => 0.0,
            };
            let all: Vec<_> = (all.iter())
                .map(|(name, shape)| (name.clone(), shape.clone(), of(name)))
                .collect();
            super::super::tests::reads_with("qwen35moe", "qwen35", meta(), &all)
                .unwrap()
                .0
        };
        let src = with(0.0157);
        assert!(src.contains(", f32 for norm_w;"), "{src}");
        assert!(!with(0.5).contains("f32 for"));
    }
}
