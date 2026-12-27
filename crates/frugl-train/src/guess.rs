//! Guessing the next tokens of a reply, so that one pass of
//! [`Kv::check`](crate::Kv) writes several of them.
//!
//! A pass over four tokens reads the weights once and takes far less time
//! than four passes. So where the text is likely to go on as it did before,
//! the three tokens that came then are read together with the last one. Each
//! token of the reply is still drawn from its own logits, which have the bits
//! of a step, so a wrong guess costs time and never changes a word. The idea
//! is prompt lookup decoding (Saxena, 2023).
//!
//! The guesses come from the schema of the reply, where it leaves no choice,
//! and else from the last place in the conversation that ends with the same
//! tokens. Every guess is compared with what the reply then says, also the
//! ones that were not read ahead. So a kind of guess that fails is not read
//! ahead until it is right again, and free text costs nothing.
//!
//! What a check costs differs between machines, so it is timed against the
//! steps where the model runs (see [`Pace`]). That decides how many tokens are
//! read ahead and never which token a reply has.

use crate::Guide;
use crate::kv::GUESSES;
use std::collections::HashMap;
use std::time::Duration;

/// The fewest tokens that have to be the same before a guess and the most
/// that are compared.
const LEAST: usize = 3;
const MOST: usize = 8;

/// The most earlier places that are compared for one guess.
const PLACES: usize = 32;

/// The guesses are read ahead if as many of them are expected to be right, or
/// more where a check takes longer than two steps (see [`Pace`]). A pass over
/// four tokens then writes two and takes less time than two steps.
const WORTH: f32 = 1.0;

/// How much a new guess counts in the average of its kind.
const NEW: f32 = 0.25;

/// The kind of a guess that the schema makes. The others are how many tokens
/// more than [`LEAST`] are the same.
const FORCED: usize = MOST - LEAST + 1;

/// The checks that are timed before their time counts, since the first ones
/// touch memory for the first time.
const TIMED: usize = 3;

/// The fewest steps in a row whose time counts, since a GPU has some queued.
const RUN: usize = 8;

/// Steps shorter than this are not compared with checks: most of their time
/// is not the model's.
const SHORT: Duration = Duration::from_millis(1);

/// The shortest times of a check and of a step so far. They are of the
/// machine and the model, so all replies of a [`crate::Context`] share them.
#[derive(Clone, Debug, Default)]
pub(crate) struct Pace {
    check: Option<Duration>,
    checks: usize,
    step: Option<Duration>,
    /// What it took last to see that the host draws a token as the device
    /// does, which each token of a check costs beside the check.
    pub drawing: Duration,
}

impl Pace {
    pub fn checked(&mut self, time: Duration) {
        self.checks += 1;
        self.check = Some(self.check.map_or(time, |t| t.min(time)));
    }

    /// Counts `n` steps in a row that took `time`.
    pub fn stepped(&mut self, time: Duration, n: usize) {
        if n >= RUN {
            let time = time / n as u32;
            self.step = Some(self.step.map_or(time, |t| t.min(time)));
        }
    }

    /// The right tokens that a check has to be expected to give.
    fn worth(&self) -> f32 {
        match (self.check, self.step) {
            (Some(check), Some(step)) if self.checks >= TIMED && step >= SHORT => {
                let saved = step.saturating_sub(self.drawing).as_secs_f32();
                WORTH.max(check.as_secs_f32() / saved - 1.0)
            }
            _ => WORTH,
        }
    }
}

/// A guess that the reply was not compared with yet.
#[derive(Debug)]
struct Open {
    kind: usize,
    /// Where its first token would be.
    at: usize,
    tokens: Vec<u32>,
}

/// What guesses the next tokens of one reply.
#[derive(Debug)]
pub(crate) struct Guesser {
    /// The last place after each run of [`LEAST`] tokens.
    last: HashMap<[u32; LEAST], u32>,
    /// For each place, the one before it after the same tokens, or 0.
    before: Vec<u32>,
    /// For each kind of guess, the share of its tokens that were right.
    right: [f32; FORCED + 1],
    open: Option<Open>,
}

impl Guesser {
    pub fn new() -> Guesser {
        // A schema is right from the start. Of the others, five and more
        // tokens that are the same are trusted at once and fewer have to
        // show that they are right.
        let right = [0.1, 0.2, 0.4, 0.5, 0.6, 0.7, 1.0];
        Guesser {
            last: HashMap::new(),
            before: Vec::new(),
            right,
            open: None,
        }
    }

    /// The [`GUESSES`] tokens that may follow `tokens`, if they are worth
    /// reading ahead. Call it after each token or only after some.
    pub fn next(
        &mut self,
        tokens: &[u32],
        guide: Option<&mut Guide>,
        pace: &Pace,
    ) -> Option<Vec<u32>> {
        self.learn(tokens);
        let forced = guide.map_or_else(Vec::new, Guide::forced);
        let (kind, mut guess) = match forced.is_empty() {
            false => (FORCED, forced),
            true => self.look_up(tokens)?,
        };
        let worth = self.right[kind] * guess.len() as f32 >= pace.worth();
        if worth || self.open.is_none() {
            self.open = Some(Open {
                kind,
                at: tokens.len(),
                tokens: guess.clone(),
            });
        }
        // The pass has room for more than the schema knows.
        guess.resize(GUESSES, 0);
        worth.then_some(guess)
    }

    /// Compares the open guess with `tokens` and adds their new places.
    fn learn(&mut self, tokens: &[u32]) {
        if let Some(g) = &self.open {
            let came = &tokens[g.at.min(tokens.len())..];
            let n = came
                .iter()
                .zip(&g.tokens)
                .take_while(|(a, b)| a == b)
                .count();
            if n == g.tokens.len() || n < came.len() {
                let share = n as f32 / g.tokens.len() as f32;
                self.right[g.kind] += NEW * (share - self.right[g.kind]);
                self.open = None;
            }
        }
        // The place after the last token is one only once a token is there.
        for at in self.before.len()..tokens.len() {
            let earlier = match at.checked_sub(LEAST) {
                Some(from) => self.last.insert(run(&tokens[from..at]), at as u32),
                None => None,
            };
            self.before.push(earlier.unwrap_or(0));
        }
    }

    /// What followed the last place whose tokens before it are most like the
    /// end of `tokens`, and its kind.
    fn look_up(&self, tokens: &[u32]) -> Option<(usize, Vec<u32>)> {
        let end = tokens.len();
        let mut at = *self.last.get(&run(&tokens[end.checked_sub(LEAST)?..]))? as usize;
        let mut best = (0, 0);
        for _ in 0..PLACES {
            let back = tokens[..at].iter().rev().zip(tokens.iter().rev());
            let same = back.take(MOST).take_while(|(a, b)| a == b).count();
            if same > best.0 {
                best = (same, at);
            }
            at = self.before[at] as usize;
            if same == MOST || at == 0 {
                break;
            }
        }
        let (same, at) = best;
        // Text that repeats itself goes on with the guess.
        let mut guess: Vec<u32> = Vec::with_capacity(GUESSES);
        for i in at..at + GUESSES {
            guess.push(*tokens.get(i).unwrap_or_else(|| &guess[i - end]));
        }
        Some((same.checked_sub(LEAST)?, guess))
    }
}

fn run(tokens: &[u32]) -> [u32; LEAST] {
    tokens.try_into().expect("a run has LEAST tokens")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `text` token by token and counts the guesses read ahead and
    /// their right tokens.
    fn count(prompt: &[u32], text: &[u32]) -> (usize, usize) {
        let (mut g, mut tokens) = (Guesser::new(), prompt.to_vec());
        let (mut asked, mut right) = (0, 0);
        let mut at = 0;
        while at < text.len() {
            let mut n = 0;
            if let Some(guess) = g.next(&tokens, None, &Pace::default()) {
                asked += 1;
                n = guess
                    .iter()
                    .zip(&text[at..])
                    .take_while(|(a, b)| a == b)
                    .count();
            }
            right += n;
            let to = (at + n + 1).min(text.len());
            tokens.extend(&text[at..to]);
            at = to;
        }
        (asked, right)
    }

    #[test]
    fn a_copy_of_the_prompt_is_guessed() {
        let prompt: Vec<u32> = (0..200).collect();
        let (asked, right) = count(&prompt, &prompt);
        assert!(right > 130 && right >= 2 * asked, "{asked} {right}");
        // As is a text that repeats itself.
        let again: Vec<u32> = (0..200).map(|i| i % 2).collect();
        let (asked, right) = count(&[], &again);
        assert!(right > 130 && right >= 2 * asked, "{asked} {right}");
    }

    /// The same three tokens come again and again, each time before another
    /// one.
    #[test]
    fn guesses_that_fail_are_not_read_ahead() {
        let text: Vec<u32> = (0..100).flat_map(|i| [1, 2, 3, 100 + i]).collect();
        assert_eq!(count(&[], &text), (0, 0));
    }

    /// Where a check takes as long as five steps no three guesses pay, and
    /// where it takes as long as two all that are expected to do.
    #[test]
    fn a_slow_check_is_not_used() {
        let ms = Duration::from_millis;
        let mut pace = Pace::default();
        pace.stepped(ms(80), 8);
        pace.stepped(ms(1), 2);
        pace.checked(ms(900));
        pace.checked(ms(50));
        assert_eq!(pace.worth(), WORTH);
        pace.checked(ms(60));
        assert_eq!(pace.worth(), 4.0);
        pace.checked(ms(15));
        assert_eq!(pace.worth(), WORTH);
        pace.drawing = ms(5);
        assert_eq!(pace.worth(), 2.0);
        pace.drawing = ms(20);
        assert_eq!(pace.worth(), f32::INFINITY);
    }

    /// The last of the longest runs is the one that is gone on with.
    #[test]
    fn the_longest_match_wins() {
        let mut g = Guesser::new();
        let text = [9, 1, 2, 3, 50, 51, 52, 8, 1, 2, 3, 60, 61, 62, 9, 1, 2, 3];
        g.learn(&text);
        assert_eq!(g.look_up(&text), Some((1, vec![50, 51, 52])));
        let mut g = Guesser::new();
        g.learn(&text[..11]);
        assert_eq!(g.look_up(&text[..11]), Some((0, vec![50, 51, 52])));
    }
}
