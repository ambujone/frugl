//! Generating text by blocks, with the model of a program that has a
//! `draft` clause. One pass of the model reads the text and gives the logits
//! of the token after each token and a guess of each token of the block of
//! the next token. The next pass reads the guesses after the text and keeps
//! them as long as the next-token logits agree. This is speculative decoding
//! (Leviathan et al., <https://arxiv.org/abs/2211.17192>) with the model as
//! its own draft, as TiDAR (<https://arxiv.org/abs/2511.08923>) and
//! ZAYA1.5-8B-Diffusion do it. So the text follows the law of drawing one
//! token at a time, and at temperature 0 it is the text of greedy decoding
//! as long as it fits in the context.

use crate::sample::{Sampling, check_numbers, pick};
use crate::{Logits, Rng, Trainer};

/// What the model of a program with a `draft` clause gives for a window of
/// tokens from position 0: for each of the `T` places the logits of the
/// token after it, then for each place the logits of its guess. Each row
/// has `width` numbers.
pub struct Rows {
    pub next: Vec<f64>,
    pub guesses: Vec<f64>,
    pub width: usize,
}

/// The rows of the first `t` tokens of the first row of a batch, from
/// logits `data` with rows of `width` numbers, the rows of two tokens
/// `stride` rows apart, as [`crate::places::stride`] finds it.
pub(crate) fn rows<V: Copy + Into<f64>>(
    data: &[V],
    width: usize,
    stride: usize,
    t: usize,
) -> Vec<f64> {
    (0..t)
        .flat_map(|i| &data[i * stride * width..][..width])
        .map(|&v| v.into())
        .collect()
}

impl Trainer {
    /// Generates up to `s.tokens` tokens after `s.prompt` by blocks, with
    /// `model`, which reads a window of tokens with [`crate::Predict::window`].
    /// Gives the text, the number of tokens it wrote and the number of passes
    /// of the model.
    pub(crate) fn decode_blocks(
        &self,
        s: &Sampling,
        model: &mut Logits,
    ) -> Result<(String, usize, usize), String> {
        let n = self.draft.expect("a program with a `draft` clause");
        let (mut tokens, text) = self.start(s)?;
        let (classes, stops) = self.draws();
        let t = self.shape[1];
        let mut rng = Rng(s.seed);
        let start = tokens.len();
        // Guesses of the tokens after the text, each with the probabilities
        // that it was drawn from. They are empty at temperature 0.
        let mut guesses: Vec<(u32, Vec<f64>)> = Vec::new();
        let mut passes = 0;
        'text: while tokens.len() - start < s.tokens {
            let next = tokens.len();
            // The window starts at a block and holds the block of the next token.
            let from = (next / n + 1).saturating_sub(t / n) * n;
            let mut feed = tokens[from..].to_vec();
            feed.extend(guesses.iter().map(|g| g.0));
            feed.truncate(t);
            let rows = model.window(&feed)?;
            passes += 1;
            let w = rows.width;
            let row = |r: &'_ Vec<f64>, at: usize| r[(at - from) * w..][..classes].to_vec();
            // The guesses in the window, then the token after the last one.
            let mut fed = guesses[..feed.len() - (next - from)].iter();
            loop {
                let p = row(&rows.next, tokens.len() - 1);
                check_numbers(&p)?;
                let g = fed.next();
                let k = match g {
                    Some(g) => keep(&p, g, s.temperature, &mut rng),
                    None => pick(&p, s.temperature, &mut rng) as u32,
                };
                if stops.contains(&k) {
                    break 'text;
                }
                tokens.push(k);
                if tokens.len() - start == s.tokens || g.is_none_or(|g| g.0 != k) {
                    break;
                }
            }
            // The guesses of the block of the next token read the tokens
            // before the block. They count if the window held those.
            let now = tokens.len();
            let block = now / n * n;
            let read = feed.get(..block.saturating_sub(from));
            let right =
                block >= from && block + n <= from + t && read == Some(&tokens[from..block]);
            let wanted = (block + n).min(now + s.tokens - (now - start));
            guesses = match right {
                true => (now..wanted)
                    .map(|at| guess(&row(&rows.guesses, at), s.temperature, &mut rng))
                    .collect(),
                false => Vec::new(),
            };
        }
        let (prompt, new) = tokens.split_at(start);
        Ok((text.decode(prompt, new), new.len(), passes))
    }
}

/// Draws a guess from `logits`, with the probabilities it was drawn from,
/// or at temperature 0 takes the most likely token.
fn guess(logits: &[f64], temperature: f64, rng: &mut Rng) -> (u32, Vec<f64>) {
    if temperature == 0.0 {
        return (pick(logits, 0.0, rng) as u32, Vec::new());
    }
    let q = probabilities(logits, temperature);
    (draw(&q, rng.uniform()) as u32, q)
}

/// The token at a place whose guess was `guess`, from the next-token logits
/// `logits`: the guess with the probability that the model gives it over
/// the probability that it was drawn with, and else a token of the
/// difference of the two. At temperature 0 the most likely token.
fn keep(logits: &[f64], guess: &(u32, Vec<f64>), temperature: f64, rng: &mut Rng) -> u32 {
    if temperature == 0.0 {
        return pick(logits, 0.0, rng) as u32;
    }
    let (g, q) = (guess.0 as usize, &guess.1);
    let p = probabilities(logits, temperature);
    if rng.uniform() * q[g] < p[g] {
        return guess.0;
    }
    let rest: Vec<f64> = p.iter().zip(q).map(|(p, q)| (p - q).max(0.0)).collect();
    draw(&rest, rng.uniform()) as u32
}

/// The softmax of `logits / temperature`.
fn probabilities(logits: &[f64], temperature: f64) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = logits
        .iter()
        .map(|&l| ((l - max) / temperature).exp())
        .collect();
    let sum: f64 = e.iter().sum();
    e.into_iter().map(|e| e / sum).collect()
}

/// The first place at which the running sum of the weights `w` passes `u`
/// times their sum, for `u` from `[0, 1)`.
fn draw(w: &[f64], u: f64) -> usize {
    let mut u = u * w.iter().sum::<f64>();
    for (i, &w) in w.iter().enumerate() {
        if u < w {
            return i;
        }
        u -= w;
    }
    w.iter().rposition(|&w| w > 0.0).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Feed, Predict};

    /// A model that always writes token `k + 1` of 20 after token `k`, whose
    /// guesses are the tokens it will write or, if `wrong`, the ones after them.
    struct Counts {
        width: usize,
        wrong: bool,
    }

    impl Predict for Counts {
        fn logits(&mut self, _: Feed) -> Result<Vec<f64>, String> {
            unreachable!("blocks read whole windows")
        }

        fn window(&mut self, tokens: &[u32]) -> Result<Rows, String> {
            let mut rows = Rows {
                next: vec![0.0; 32 * self.width],
                guesses: vec![0.0; 32 * self.width],
                width: self.width,
            };
            for at in 0..32 {
                let token = |at: usize| tokens.get(at).map_or(0, |&k| k as usize);
                rows.next[at * self.width + (token(at) + 1) % 20] = 60.0;
                // A guess knows only the tokens before its block of 8.
                let block = at / 8 * 8;
                let known = token(block.saturating_sub(1)) + at + 1 - block;
                let k = (known + self.wrong as usize) % 20;
                rows.guesses[at * self.width + k] = 60.0;
            }
            Ok(rows)
        }
    }

    /// Right guesses write whole blocks and wrong ones one token a pass. The
    /// text is the same.
    #[test]
    fn right_guesses_save_passes_and_wrong_ones_change_no_text() {
        let src = include_str!("../../../examples/blocks/blocks.frugl")
            .replace("const T = 64;", "const T = 32;")
            .replace(
                "const B = 16;  const C = 96;  const L = 3;",
                "const B = 1;  const C = 16;  const L = 1;",
            );
        let m = frugl_front::compile(&src).unwrap();
        let rhymes = include_str!("../../../examples/tiny/rhymes.txt");
        let t = Trainer::from_texts(&m, &[rhymes, rhymes]).unwrap();
        assert_eq!((t.shape, t.draft), ([1, 32], Some(8)));
        for temperature in [0.0, 0.8] {
            let s = Sampling {
                prompt: "mary had a little lamb,\n".into(),
                tokens: 100,
                temperature,
                seed: 1,
            };
            let run = |wrong| {
                let width = t.classes;
                t.decode_blocks(&s, &mut Counts { width, wrong }).unwrap()
            };
            let (text, n, passes) = run(false);
            // Past the context a block of 8 takes two passes.
            assert_eq!((text.chars().count(), n, passes), (100, 100, 26));
            assert_eq!(run(true), (text, 100, 100));
        }
    }

    /// A model that computes NaN for every token.
    struct Broken(usize);

    impl Predict for Broken {
        fn logits(&mut self, _: Feed) -> Result<Vec<f64>, String> {
            unreachable!("blocks read whole windows")
        }

        fn window(&mut self, _: &[u32]) -> Result<Rows, String> {
            Ok(Rows {
                next: vec![f64::NAN; 32 * self.0],
                guesses: vec![f64::NAN; 32 * self.0],
                width: self.0,
            })
        }
    }

    /// The text would repeat its first letter.
    #[test]
    fn a_model_that_computes_nan_gives_an_error() {
        let src = include_str!("../../../examples/blocks/blocks.frugl")
            .replace("const T = 64;", "const T = 32;")
            .replace(
                "const B = 16;  const C = 96;  const L = 3;",
                "const B = 1;  const C = 16;  const L = 1;",
            );
        let m = frugl_front::compile(&src).unwrap();
        let rhymes = include_str!("../../../examples/tiny/rhymes.txt");
        let t = Trainer::from_texts(&m, &[rhymes, rhymes]).unwrap();
        for temperature in [0.0, 0.8] {
            let s = Sampling {
                prompt: "mary".into(),
                tokens: 20,
                temperature,
                seed: 1,
            };
            let e = t.decode_blocks(&s, &mut Broken(t.classes)).unwrap_err();
            assert!(e.starts_with("the model computes NaN"), "{e}");
        }
    }

    #[test]
    fn kept_guesses_follow_the_model() {
        // The model gives 0.5, 0.3 and 0.2, and guesses are drawn with 0.2,
        // 0.2 and 0.6. What is kept and what replaces it follows the model.
        let logits: Vec<f64> = [0.5f64, 0.3, 0.2].iter().map(|p| p.ln()).collect();
        let q = vec![0.2, 0.2, 0.6];
        let mut rng = Rng(3);
        let mut counts = [0; 3];
        let n = 60_000;
        for _ in 0..n {
            let g = draw(&q, rng.uniform()) as u32;
            counts[keep(&logits, &(g, q.clone()), 1.0, &mut rng) as usize] += 1;
        }
        for (c, p) in counts.iter().zip([0.5, 0.3, 0.2]) {
            assert!((*c as f64 / n as f64 - p).abs() < 0.01, "{counts:?}");
        }
    }
}
