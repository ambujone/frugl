//! Generating text with a trained model.

use crate::{Batch, Rng, Trainer};

/// What to generate.
#[derive(Clone, PartialEq, Debug)]
pub struct Sampling {
    /// The text to continue. A model trained on token files takes no
    /// prompt and starts after the end-of-text token, as llm.c does.
    pub prompt: String,
    /// How many tokens to generate: characters for text data.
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

    /// The tokens sampling starts from, and the number of tokens it draws
    /// from.
    fn start(&self, s: &Sampling) -> Result<(Vec<u16>, usize), String> {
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
            (None, Some(tk)) if s.prompt.is_empty() => Ok((vec![tk.eot], self.classes)),
            (None, Some(_)) => Err("a model trained on token files takes no prompt: \
                 frugl cannot turn text into GPT-2 tokens"
                .into()),
            (None, None) => Err(
                "cannot generate text: the model trains on .bin token files, \
                 and has no tokenizer, such as llm.c's gpt2_tokenizer.bin, \
                 to turn their tokens into text"
                    .into(),
            ),
        }
    }

    /// Generates `s.tokens` tokens after `s.prompt`. `logits` runs the
    /// forward model on a batch whose first row holds the context and
    /// returns the logits that follow the token at the given position of
    /// that row. The model sees at most the last `T` tokens.
    pub(crate) fn decode(
        &self,
        s: &Sampling,
        mut logits: impl FnMut(&Batch, usize) -> Result<Vec<f64>, String>,
    ) -> Result<String, String> {
        let (mut tokens, n) = self.start(s)?;
        let [b, t] = self.shape;
        let mut batch = Batch {
            idx: vec![0.0; b * t],
            tgt: vec![0.0; b * t],
        };
        let mut rng = Rng(s.seed);
        let start = tokens.len();
        for _ in 0..s.tokens {
            let ctx = &tokens[tokens.len().saturating_sub(t)..];
            for (d, &k) in batch.idx.iter_mut().zip(ctx) {
                *d = k as f64;
            }
            let row = logits(&batch, ctx.len() - 1)?;
            tokens.push(pick(&row[..n], s.temperature, &mut rng) as u16);
        }
        let new = &tokens[start..];
        Ok(match (&self.vocab, &self.tokenizer) {
            (Some(v), _) => v.decode(new),
            (None, tk) => tk.as_ref().unwrap().decode(new),
        })
    }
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
