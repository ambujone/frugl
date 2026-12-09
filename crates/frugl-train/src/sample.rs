//! Generating text with a trained model.

use crate::{Kv, Rng, Trainer, forward_model};
use frugl_front::Module;
use frugl_ir::{DType, Graph, Leaf};
use frugl_plan::{Plan, Report, fmt_bytes, prepare, store_params};
use frugl_sched::{KernelProgram, Target};
use std::borrow::Cow;

/// How a model stores the params it only reads: every param of the models
/// that sample, and the frozen params of a training step. Every op still
/// computes in f32: a param widens to f32 exactly where it is read.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum Weights {
    /// f32, as training keeps the params it updates.
    F32,
    /// bf16, the default: half the memory and half the bytes each token
    /// reads. A weight from a bf16 file, such as most Hugging Face models,
    /// keeps its exact value. An f32 weight is rounded to nearest even.
    #[default]
    Bf16,
}

impl Weights {
    /// The dtype the params are stored in.
    pub fn dtype(self) -> DType {
        match self {
            Weights::F32 => DType::F32,
            Weights::Bf16 => DType::BF16,
        }
    }

    /// The weights that `--weights NAME` asks for: `f32` or `bf16`.
    pub fn parse(name: &str) -> Option<Weights> {
        match name {
            "f32" => Some(Weights::F32),
            "bf16" => Some(Weights::Bf16),
            _ => None,
        }
    }
}

/// What to generate.
#[derive(Clone, PartialEq, Debug)]
pub struct Sampling {
    /// The text to continue. With a tokenizer its tokens are those of
    /// `Tokenizer::prompt`: after end-of-text as in llm.c, or with the
    /// tokens that a `tokenizer.json` puts around it, such as Llama 3's
    /// begin-of-text. The prompt can be empty, and then sampling starts
    /// after the token that starts a document.
    pub prompt: String,
    /// How many tokens to generate: characters for text data. With a
    /// tokenizer, sampling stops early at a token that ends a document,
    /// such as end-of-text, and leaves it out.
    pub tokens: usize,
    /// Divides the logits before the softmax. 0 picks the most likely
    /// token every time.
    pub temperature: f64,
    /// Seeds the draws, so the same seed gives the same text.
    pub seed: u64,
}

impl Trainer {
    /// Checks that `s` can generate text, so that a caller can find out
    /// before training.
    pub fn check_sampling(&self, s: &Sampling) -> Result<(), String> {
        self.start(s).map(|_| ())
    }

    /// The tokens sampling starts from and the number of tokens it draws
    /// from.
    fn start(&self, s: &Sampling) -> Result<(Vec<u32>, usize), String> {
        if !(s.temperature >= 0.0 && s.temperature.is_finite()) {
            return Err(format!("bad temperature {}", s.temperature));
        }
        match (&self.vocab, &self.tokenizer) {
            (Some(v), _) => {
                let tokens = v
                    .encode(&s.prompt)
                    .map_err(|c| format!("the prompt has {c:?}, which is not in the vocabulary"))?;
                if tokens.is_empty() {
                    return Err("the prompt is empty".into());
                }
                Ok((tokens, v.len()))
            }
            (None, Some(tk)) => {
                let prompt = tk.prompt(&s.prompt).map_err(|c| {
                    format!("the prompt has {c:?}, which the tokenizer has no token for")
                })?;
                Ok((prompt, self.classes.min(tk.len())))
            }
            (None, None) => Err(
                "cannot generate text: the model trains on .bin token files, \
                 and has no tokenizer, such as llm.c's gpt2_tokenizer.bin, \
                 to turn their tokens into text"
                    .into(),
            ),
        }
    }

    /// Generates up to `s.tokens` tokens after `s.prompt`. `logits` runs the
    /// model and returns the logits that follow the tokens it was fed. The
    /// model sees at most the last `T` tokens, from position 0. With
    /// `cache`, the model keeps what it computed for the tokens of the
    /// previous call, so while the context still fits, each new token is
    /// fed alone.
    pub(crate) fn decode(
        &self,
        s: &Sampling,
        cache: bool,
        mut logits: impl FnMut(Feed) -> Result<Vec<f64>, String>,
    ) -> Result<String, String> {
        let (mut tokens, n) = self.start(s)?;
        let stops: &[u32] = match (&self.vocab, &self.tokenizer) {
            (None, Some(tk)) => &tk.stops,
            _ => &[],
        };
        let t = self.shape[1];
        let mut rng = Rng(s.seed);
        let start = tokens.len();
        // How many tokens, from position 0, the model has seen.
        let mut seen = 0;
        for _ in 0..s.tokens {
            let len = tokens.len();
            let row = if cache && len <= t && seen + 1 == len {
                logits(Feed::Next(tokens[len - 1], len - 1))?
            } else {
                logits(Feed::Window(&tokens[len.saturating_sub(t)..]))?
            };
            // Once the context is longer than T, every token moves the
            // window and so the position of every token in it.
            seen = if len <= t { len } else { 0 };
            let next = pick(&row[..n], s.temperature, &mut rng) as u32;
            if stops.contains(&next) {
                break;
            }
            tokens.push(next);
        }
        let (prompt, new) = tokens.split_at(start);
        Ok(match (&self.vocab, &self.tokenizer) {
            (Some(v), _) => v.decode(new),
            (None, tk) => tk.as_ref().unwrap().decode_after(prompt, new),
        })
    }
}

/// The memory of sampling: the models that generate text, planned as a
/// backend runs them, one at a time in one arena.
pub struct SamplePlan {
    /// What each model computes, and its program and plan: the prefill
    /// and next-token models of [`Kv`], or the whole forward model if
    /// there is no KV cache.
    pub models: Vec<(String, KernelProgram, Plan)>,
    /// Why the model has no KV cache, if it has none.
    pub no_kv: Option<String>,
    /// The tokens the model sees at once, its `T`, which the KV cache
    /// holds.
    pub context: usize,
    /// How the params are stored.
    pub weights: Weights,
}

/// Plans the memory of sampling with the model of `module`, scheduled for
/// `target`, with its params stored as `weights`. It reads no data and no
/// weights.
pub fn plan_sampling(
    module: &Module,
    target: Target,
    weights: Weights,
) -> Result<SamplePlan, String> {
    let (fwd, _, kv) = forward_model(&module.graph)?;
    plan_models(&fwd, &kv, target, weights)
}

/// Plans the models that sample with the forward graph `fwd` and its
/// graphs `kv`, scheduled for `target`, with params stored as `weights`.
/// [`Trainer::build_sampler`] compiles the same programs with the same
/// plans.
pub(crate) fn plan_models(
    fwd: &Graph,
    kv: &Result<Kv, String>,
    target: Target,
    weights: Weights,
) -> Result<SamplePlan, String> {
    let Some(Leaf::Input(i)) = fwd.lookup("idx") else {
        unreachable!("the forward graph reads the batch as `idx`")
    };
    let [b, t] = fwd.inputs[i as usize].ty.shape[..] else {
        unreachable!("batches are [B, T]")
    };
    let graphs = match kv {
        Ok(Kv { prefill, step }) => vec![
            (format!("prefill of up to {t} tokens"), prefill),
            ("next token".to_string(), step),
        ],
        Err(_) => vec![(format!("whole forward model on {b} x {t} tokens"), fwd)],
    };
    let mut models = Vec::new();
    for (what, g) in graphs {
        let g = match weights.dtype() {
            DType::F32 => Cow::Borrowed(g),
            d => Cow::Owned(store_params(g, d, |_| true)),
        };
        let (p, _, plan) = prepare(&g, target).map_err(|e| e.to_string())?;
        models.push((what, p, plan));
    }
    Ok(SamplePlan {
        models,
        no_kv: kv.as_ref().err().cloned(),
        context: t,
        weights,
    })
}

impl SamplePlan {
    /// The bytes of the arena: the persistent memory, which every model
    /// shares, and the largest transient memory.
    pub fn total_bytes(&self) -> u64 {
        let total = |k| self.report(k).total_bytes();
        (0..self.models.len()).map(total).max().unwrap_or(0)
    }

    /// The report that `frugl plan --sample` prints: what the model
    /// keeps, the transient memory of each model, the total and what
    /// `budget` leaves to spare. Fails with the report if it does not fit.
    pub fn text(&self, budget: Option<u64>) -> Result<String, String> {
        let total = self.total_bytes();
        let about = format!("sampling with {}\n", self.about());
        match budget {
            Some(b) if total > b => {
                let mut s = format!(
                    "sampling does not fit: budget {}, planned {}, over by {}\n",
                    fmt_bytes(b),
                    fmt_bytes(total),
                    fmt_bytes(total - b)
                );
                for line in (about + &self.body()).lines() {
                    s += &format!("  {line}\n");
                }
                s += &format!(
                    "  the smallest budget that fits is {} ({total} bytes)",
                    fmt_bytes(total)
                );
                Err(s)
            }
            Some(b) => Ok(format!(
                "{about}{}budget {}: fits, {} to spare\n",
                self.body(),
                fmt_bytes(b),
                fmt_bytes(b - total)
            )),
            None => Ok(format!("{about}{}no budget\n", self.body())),
        }
    }

    fn report(&self, k: usize) -> Report<'_> {
        let (_, p, plan) = &self.models[k];
        Report::new(p, plan).naming_states("KV cache")
    }

    /// The weights and the KV cache, or why there is none.
    fn about(&self) -> String {
        let weights = self.weights.dtype();
        match &self.no_kv {
            Some(why) => format!(
                "{weights} weights and no KV cache, so every token runs the whole forward model: {why}"
            ),
            None => format!(
                "{weights} weights and a KV cache of {} tokens, {} per token",
                self.context,
                fmt_bytes(self.report(0).states_bytes / self.context as u64)
            ),
        }
    }

    fn body(&self) -> String {
        let line = |what: &str, n: u64, rest: &str| {
            format!("{what:<20} {:>10}  ({n} bytes){rest}\n", fmt_bytes(n))
        };
        let first = self.report(0);
        let split = match self.no_kv {
            Some(_) => format!("  params {}", fmt_bytes(first.params_bytes)),
            None => first.split(),
        };
        let mut s = line("persistent", first.persistent_bytes(), &split);
        for (k, (what, ..)) in self.models.iter().enumerate() {
            s += &format!("{what}:\n{}\n", self.report(k).transient_breakdown(5));
        }
        s + &line("total planned", self.total_bytes(), "")
    }
}

/// What the model is fed to compute the logits of the next token.
#[derive(Copy, Clone, PartialEq, Debug)]
pub enum Feed<'a> {
    /// At most `T` tokens, from position 0. A model with a KV cache keeps
    /// what it computed for them.
    Window(&'a [u32]),
    /// One token and its position, after the tokens fed before. Only a
    /// model with a KV cache takes it.
    Next(u32, usize),
}

/// Runs a model on what it is fed and gives the logits of the next token,
/// one for each of its classes.
pub type Logits<'a> = dyn FnMut(Feed) -> Result<Vec<f64>, String> + 'a;

/// Draws a token from the softmax of `logits / temperature`, or takes the
/// first most likely one at temperature 0.
pub(crate) fn pick(logits: &[f64], temperature: f64, rng: &mut Rng) -> usize {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if temperature == 0.0 {
        return logits.iter().position(|&l| l == max).unwrap_or(0);
    }
    let p: Vec<f64> = logits
        .iter()
        .map(|&l| ((l - max) / temperature).exp())
        .collect();
    let mut u = rng.uniform() * p.iter().sum::<f64>();
    for (i, &p) in p.iter().enumerate() {
        if u < p {
            return i;
        }
        u -= p;
    }
    p.iter().rposition(|&p| p > 0.0).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temperature_zero_takes_the_first_largest() {
        let mut rng = Rng(0);
        assert_eq!(pick(&[1.0, 3.0, 3.0, 2.0], 0.0, &mut rng), 1);
    }

    #[test]
    fn draws_follow_the_softmax() {
        let mut rng = Rng(7);
        let logits = [0.0, 2f64.ln(), f64::NEG_INFINITY];
        let mut counts = [0; 3];
        for _ in 0..30_000 {
            counts[pick(&logits, 1.0, &mut rng)] += 1;
        }
        // Probabilities 1/3, 2/3 and 0.
        assert_eq!(counts[2], 0);
        assert!(
            (counts[1] as f64 / 30_000.0 - 2.0 / 3.0).abs() < 0.01,
            "{counts:?}"
        );
    }
}
