//! Generating text with a trained model.

use crate::{Rng, Trainer};

/// What to generate.
#[derive(Clone, PartialEq, Debug)]
pub struct Sampling {
    /// The text to continue. A model trained on token files starts after
    /// the token that starts a document, end-of-text as in llm.c or
    /// begin-of-text for Llama 3, so its prompt can be empty.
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
                let prompt = tk.encoder().encode(&s.prompt).map_err(|c| {
                    format!("the prompt has {c:?}, which the tokenizer has no token for")
                })?;
                Ok((
                    [vec![tk.start], prompt].concat(),
                    self.classes.min(tk.len()),
                ))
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
        let new = &tokens[start..];
        Ok(match (&self.vocab, &self.tokenizer) {
            (Some(v), _) => v.decode(new),
            (None, tk) => tk.as_ref().unwrap().decode(new),
        })
    }
}

/// What the model is fed to compute the logits of the next token.
pub(crate) enum Feed<'a> {
    /// At most `T` tokens, from position 0.
    Window(&'a [u32]),
    /// One token and its position, after the tokens fed before.
    Next(u32, usize),
}

/// Draws a token from the softmax of `logits / temperature`, or takes the
/// first most likely one at temperature 0.
fn pick(logits: &[f64], temperature: f64, rng: &mut Rng) -> usize {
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
