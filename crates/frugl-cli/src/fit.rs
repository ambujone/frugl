//! The prefill chunk that `frugl serve` picks so that a model fits in
//! memory.

use frugl_train::prefill_chunk;

/// The smallest context that `frugl serve` suggests when a model does not
/// fit.
pub const SHORTEST: usize = 256;

/// The fewest and the most tokens that a prefill reads at once, if the
/// context has as many.
const CHUNK: (usize, usize) = (256, 2048);

/// The first of `contexts` whose plan fits in `limit` bytes and the tokens
/// its prefill reads at once, or `None` if no plan fits. `bytes` plans a
/// context and a chunk.
///
/// A small chunk reads a short message sooner, since a chunk takes the
/// same time however few of its tokens are new. A large one reads a long
/// prompt a little faster. So the chunk is 256 tokens, and more in a long
/// context: a 64th of it, up to 2048, as far as that takes at most half of
/// the memory that the small chunk leaves.
pub fn pick(
    contexts: &[usize],
    limit: Option<u64>,
    mut bytes: impl FnMut(usize, usize) -> Result<u64, String>,
) -> Result<Option<(usize, usize)>, String> {
    let limit = match limit {
        Some(b) => b,
        // Nothing says how much memory a larger chunk may take.
        None => return Ok(contexts.first().map(|&t| (t, t.min(CHUNK.0)))),
    };
    for &t in contexts {
        let small = t.min(CHUNK.0);
        let least = bytes(t, small)?;
        if least <= limit {
            let share = 1 << (t / 64).max(1).ilog2();
            let mut w = CHUNK.1.min(share).max(small);
            while w > small && bytes(t, w)?.saturating_sub(least) > (limit - least) / 2 {
                w /= 2;
            }
            return Ok(Some((t, w)));
        }
        // The chunk of `frugl sample` is no smaller, but its plan may still
        // pack into less.
        let other = prefill_chunk(t);
        if other != small && bytes(t, other)? <= limit {
            return Ok(Some((t, other)));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_sched::Target;
    use frugl_train::{NewOptions, Weights, hf_program, plan_sampling, plan_sampling_by};

    /// A model with 1000 bytes of weights, whose cache takes a byte a
    /// token and whose prefill takes a byte for 256 scores.
    fn bytes(t: usize, w: usize) -> Result<u64, String> {
        Ok((1000 + t + w * t / 256) as u64)
    }

    fn fit(contexts: &[usize], limit: u64) -> Option<(usize, usize)> {
        pick(contexts, Some(limit), bytes).unwrap()
    }

    /// A context that the user set is taken or refused, never lowered.
    #[test]
    fn a_context_of_the_user_is_not_lowered() {
        let least = bytes(16384, 256).unwrap();
        assert_eq!(fit(&[16384], least), Some((16384, 256)));
        assert_eq!(fit(&[16384], least - 1), None);
        assert_eq!(pick(&[16384], None, bytes), Ok(Some((16384, 256))));
    }

    /// The chunk is a 64th of the context, from 256 to 2048, while it takes
    /// at most half of the memory that a chunk of 256 leaves.
    #[test]
    fn the_chunk_grows_with_the_context_and_the_memory_left() {
        for (t, w) in [
            (128, 128),
            (2048, 256),
            (16384, 256),
            (32768, 512),
            (40960, 512),
            (131072, 2048),
            (1 << 20, 2048),
        ] {
            assert_eq!(fit(&[t], u64::MAX), Some((t, w)));
        }
        let t = 131072;
        let least = bytes(t, 256).unwrap();
        for w in [512, 1024, 2048] {
            let enough = least + 2 * (bytes(t, w).unwrap() - least);
            assert_eq!(fit(&[t], enough), Some((t, w)));
            assert_eq!(fit(&[t], enough - 1), Some((t, w / 2)));
        }
    }

    #[test]
    fn an_error_of_the_planner_is_given() {
        let e = pick(&[512], Some(1), |_, _| Err("no plan".into()));
        assert_eq!(e, Err("no plan".into()));
    }

    /// A model that fits with the chunk of `frugl sample` fits with the one
    /// that is picked, even if the memory is exactly its plan.
    #[test]
    fn what_fits_with_the_usual_chunk_still_fits() {
        let only = |_, w| Ok(if w == 2048 { 10 } else { 20 });
        assert_eq!(pick(&[2048], Some(10), only), Ok(Some((2048, 2048))));

        let config = br#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 576,
            "intermediate_size": 1536, "num_attention_heads": 9, "num_hidden_layers": 4,
            "num_key_value_heads": 3, "tie_word_embeddings": true, "vocab_size": 49152}"#;
        for t in [100, 256, 1000, 2048, 4096, 8192, 32768, 65536] {
            let new = NewOptions {
                batch: 1,
                context: t,
                file: "chat.frugl".into(),
                sharded: false,
                lora: None,
            };
            let m = frugl_front::compile(&hf_program(config, &new).unwrap()).unwrap();
            for target in [Target::Cpu, Target::Gpu] {
                for weights in [Weights::Bf16, Weights::Q4] {
                    let usual = plan_sampling(&m, target, weights).unwrap().total_bytes();
                    let by = |_, w| Ok(plan_sampling_by(&m, target, weights, w)?.total_bytes());
                    let (_, w) = pick(&[t], Some(usual), by).unwrap().unwrap();
                    assert!(by(t, w).unwrap() <= usual, "{t} tokens by {w}");
                }
            }
        }
    }
}
