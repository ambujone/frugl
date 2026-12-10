//! The context and the prefill chunk that `frugl serve` picks so that a
//! model fits in memory.

use frugl_train::prefill_chunk;

/// The longest context that `frugl serve` picks by itself. Every token of
/// the context takes memory for its keys and values, used or not, and a
/// chunk of the prefill computes scores for all of them, so at twice the
/// context reading a prompt takes up to twice as long.
pub const LONGEST: usize = 8192;

/// The context that `frugl serve` picks, if it fits, when the config does
/// not say how many tokens the model takes or nothing limits its memory.
pub const UNKNOWN: usize = 1024;

/// The smallest context that `frugl serve` picks or suggests.
pub const SHORTEST: usize = 256;

/// The fewest and the most tokens that a prefill reads at once, if the
/// context has as many.
const CHUNK: (usize, usize) = (256, 2048);

/// The contexts to try for a model that takes up to `longest` tokens, the
/// largest first: `longest` or [`LONGEST`], and below it the powers of two
/// and the sizes halfway between them. There are few, so that a server
/// started again with a little less free memory mostly gets the same one
/// and finds its compiled step in the cache.
pub fn contexts(longest: usize) -> Vec<usize> {
    let top = longest.min(LONGEST);
    let powers = (0..)
        .map(|k| SHORTEST << k)
        .take_while(|&t| t <= LONGEST)
        .flat_map(|t| [t, t / 2 * 3])
        .filter(|&t| t < top);
    let mut all: Vec<usize> = powers.chain([top]).collect();
    all.reverse();
    all
}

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

/// Why `frugl serve` picked a context of `t` tokens for a model that takes
/// up to `longest`, if its config says so, with a limit on its memory if
/// `limited`.
pub fn why(t: usize, longest: Option<usize>, limited: bool) -> String {
    match longest {
        Some(n) if t == n => "as many as the model takes".into(),
        Some(n) if t == LONGEST => {
            format!("though the model takes up to {n}, as more needs more memory and time")
        }
        Some(_) if !limited => "the default without a memory limit".into(),
        None if t == UNKNOWN => "the default when config.json does not say the longest".into(),
        _ => "to fit in memory".into(),
    }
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

    #[test]
    fn contexts_go_down_from_the_longest() {
        let all = [8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256];
        assert_eq!(contexts(8192), all);
        assert_eq!(contexts(131072), all);
        assert_eq!(contexts(1000), [1000, 768, 512, 384, 256]);
        assert_eq!(contexts(256), [256]);
        assert_eq!(contexts(100), [100]);
    }

    /// A context fits in exactly its plan. With a byte less, the next one
    /// is picked, and below the smallest none is.
    #[test]
    fn the_longest_context_that_fits_is_picked() {
        let all = contexts(40960);
        assert_eq!(fit(&all, u64::MAX), Some((8192, 256)));
        for (k, &t) in all.iter().enumerate() {
            let least = bytes(t, 256).unwrap();
            assert_eq!(fit(&all, least), Some((t, 256)));
            let next = all.get(k + 1).map(|&t| (t, 256));
            assert_eq!(fit(&all, least - 1), next);
        }
        assert_eq!(fit(&all, 0), None);
        assert_eq!(fit(&contexts(100), u64::MAX), Some((100, 100)));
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

    #[test]
    fn the_reason_is_what_set_the_context() {
        for (t, longest, limited, want) in [
            (8192, Some(8192), true, "as many as the model takes"),
            (
                8192,
                Some(40960),
                true,
                "though the model takes up to 40960",
            ),
            (3072, Some(8192), true, "to fit in memory"),
            (1024, Some(8192), false, "without a memory limit"),
            (1024, None, true, "config.json does not say"),
            (512, None, true, "to fit in memory"),
        ] {
            let why = why(t, longest, limited);
            assert!(why.contains(want), "{why}");
        }
    }
}
