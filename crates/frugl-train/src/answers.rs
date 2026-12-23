//! Asking a model that learned questions and answers from text, one on
//! each line, such as `capital of peru? > lima`.

use crate::chat::Reply;
use crate::data::Vocab;
use crate::generate::{Context, Draw};
use crate::{Device, Logits, Rng, Source, Trainer};
use std::collections::{HashMap, HashSet};

/// What frugl looks for between a question and its answer on a line of text.
pub const SEPARATORS: [&str; 6] = [" > ", " => ", " -> ", " = ", " | ", "\t"];

/// The text between the question and the answer on the lines of `text`:
/// the one of [`SEPARATORS`] that is once on every line with something on
/// both sides. `None` if none is or if several are.
fn separator(text: &str) -> Option<&'static str> {
    let lines = || text.lines().filter(|l| !l.trim().is_empty());
    let splits = |line: &str, s: &str| {
        let parts: Vec<&str> = line.split(s).collect();
        parts.len() == 2 && parts.iter().all(|p| !p.trim().is_empty())
    };
    lines().next()?;
    let mut found = (SEPARATORS.into_iter()).filter(|s| lines().all(|l| splits(l, s)));
    found.next().filter(|_| found.next().is_none())
}

/// The words of `text`: its runs of letters and digits.
fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
}

/// The words of `text` as it writes them, by themselves and by their small
/// letters. A word in small letters that the text has too is itself.
fn known(text: &str) -> HashMap<String, String> {
    let mut known = HashMap::new();
    for w in words(text) {
        let small = known.entry(w.to_lowercase());
        small.or_insert_with(|| w.to_string());
    }
    known.extend(words(text).map(|w| (w.to_string(), w.to_string())));
    known
}

/// A model that learned questions and answers from text and answers one
/// message at a time. It was taught single lines, so no message reads the
/// ones before it.
pub struct Answers<'t> {
    vocab: &'t Vocab,
    /// What the model reads before a question.
    lead: &'static str,
    /// What the model reads between a question and its answer.
    separator: String,
    /// The first question of the text.
    first: String,
    /// The words of the text, see [`known`].
    words: HashMap<String, String>,
    /// The lines of the text and the question of each.
    lines: HashSet<String>,
    questions: HashSet<String>,
    context: Context,
    /// The characters that end an answer: those of a line break.
    stops: Vec<u32>,
    rng: Rng,
    draw: Draw,
}

impl Trainer {
    /// Asks this model the questions of people, if it learned questions
    /// and answers from text. An answer has at most `max` characters, drawn
    /// at `temperature` from a generator seeded with `seed`. The model runs
    /// on `device`.
    pub fn answers(
        &self,
        temperature: f64,
        seed: u64,
        max: usize,
        device: Device,
    ) -> Result<Answers<'_>, String> {
        let draw = Draw::new(temperature, max);
        draw.check()?;
        let Some(vocab) = &self.vocab else {
            return Err("only a model that learned from text answers without a tokenizer".into());
        };
        let text = match &self.sources[0].1 {
            Source::Lines(all) => (all.rows.iter()).map(|r| vocab.decode(&r.0)).collect(),
            source => {
                let tokens = source.tokens().expect("text is tokens or lines");
                let char = |i| vocab.chars[tokens.get(i) as usize];
                (0..tokens.len()).map(char).collect::<String>()
            }
        };
        let separator = match &self.answer_after {
            Some(after) => after,
            None => separator(&text).ok_or(
                "this AI learned from text that does not show where a question ends and its \
                 answer starts, so frugl chat cannot ask it anything. Put one question and its \
                 answer on each line with \" > \" between them and train again, or let it \
                 continue a text with frugl sample --prompt",
            )?,
        };
        let lines = || text.lines().map(str::trim).filter(|l| !l.is_empty());
        let question = |l: &str| l.split(separator).next().unwrap().trim().to_string();
        // A window of the text starts anywhere, so a line break is what
        // tells the model that a question starts. With `lines` a question is
        // always at the start.
        let lead = match self.answer_after.is_none() && text.contains('\n') {
            true => "\n",
            false => "",
        };
        Ok(Answers {
            vocab,
            lead,
            first: question(lines().next().unwrap()),
            separator: separator.to_string(),
            words: known(&text),
            lines: lines().map(str::to_string).collect(),
            questions: lines().map(question).collect(),
            context: self.context(device),
            stops: ['\n', '\r'].iter().filter_map(|&c| vocab.id(c)).collect(),
            rng: Rng(seed),
            draw,
        })
    }
}

impl Answers<'_> {
    /// The first question that the model learned.
    pub fn first(&self) -> &str {
        &self.first
    }

    /// The text between a question and its answer.
    pub fn separator(&self) -> &str {
        &self.separator
    }

    /// The characters that the model has to hold to give `answer` to
    /// `message`.
    pub fn needs(&self, message: &str, answer: &str) -> usize {
        let parts = [self.lead, message, &self.separator, answer];
        parts.iter().map(|p| p.chars().count()).sum()
    }

    /// `message` as the model reads it: with the capital and small letters
    /// that the text has in each word, or in the whole text for a word that
    /// is not in it. Fails if the model never saw one of the characters or if
    /// the message is too long for it.
    pub fn read(&self, message: &str) -> Result<String, String> {
        let seen = |c: char| self.vocab.id(c).is_some();
        let mut text = String::new();
        let mut unseen: Vec<String> = Vec::new();
        for c in self.spell(message).chars() {
            let cases = [c]
                .into_iter()
                .chain(c.to_lowercase())
                .chain(c.to_uppercase());
            match cases.into_iter().find(|&c| seen(c)) {
                Some(c) => text.push(c),
                None => {
                    let c = format!("\"{c}\"");
                    if !unseen.contains(&c) {
                        unseen.push(c);
                    }
                }
            }
        }
        if !unseen.is_empty() {
            return Err(format!(
                "this AI never saw {} in the text it learned from, so it cannot read your \
                 message. Write it without",
                unseen.join(" or ")
            ));
        }
        let count = |s: &str| s.chars().count();
        let around = count(self.lead) + count(&self.separator);
        let most = (self.context.size() - 1).saturating_sub(around);
        if count(&text) > most {
            return Err(format!(
                "your message has {} characters and this AI reads at most {most}. Make it shorter",
                count(&text)
            ));
        }
        Ok(text)
    }

    /// The word of the text that `word` is, in capital or small letters.
    fn word(&self, word: &str) -> Option<&String> {
        (self.words.get(word)).or_else(|| self.words.get(&word.to_lowercase()))
    }

    /// `message` with each word as the text writes it.
    fn spell(&self, message: &str) -> String {
        let mut text = String::new();
        let mut rest = message;
        for w in words(message) {
            let (before, after) = rest.split_once(w).expect("a word of the rest");
            text.extend([before, self.word(w).map_or(w, |w| w)]);
            rest = after;
        }
        text + rest
    }

    /// The words of `message` that are not in the text the model learned
    /// from.
    pub fn unseen<'m>(&self, message: &'m str) -> Vec<&'m str> {
        words(message).filter(|w| self.word(w).is_none()).collect()
    }

    /// Whether `message`, as [`Answers::read`] gives it, is a question of the
    /// text the model learned from.
    pub fn learned(&self, message: &str) -> bool {
        self.questions.contains(message.trim())
    }

    /// Whether `answer` is all that the text has after the question `message`.
    pub fn whole(&self, message: &str, answer: &str) -> bool {
        let line = [message.trim(), &self.separator, answer].concat();
        self.lines.contains(&line)
    }

    /// Asks the model `message`, as [`Answers::read`] gives it, and writes
    /// the answer with `logits`, which keeps a KV cache if `cache` is set.
    /// Calls `out` with each character as it is written.
    pub fn say(
        &mut self,
        message: &str,
        logits: &mut Logits,
        cache: bool,
        out: &mut dyn FnMut(&str),
    ) -> Result<Reply, String> {
        let text = [self.lead, message, &self.separator].concat();
        let prompt = (self.vocab.encode(&text))
            .map_err(|c| format!("the message has {c:?}, which the model never saw"))?;
        self.context.reset();
        self.context.append(&prompt);
        let (end, _) = self.context.generate(
            logits,
            cache,
            &self.draw,
            &self.stops,
            &mut self.rng,
            &mut |k, _| {
                out(&self.vocab.decode(&[k]));
                true
            },
        )?;
        let tokens = self.context.tokens()[prompt.len()..].to_vec();
        Ok(Reply {
            text: self.vocab.decode(&tokens),
            tokens,
            end,
            dropped: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A word is known in any letters, and one that the text has as it is
    /// stays so.
    #[test]
    fn knows_a_word_in_capital_and_small_letters() {
        let known = known("Is US near us? > Peru");
        for (word, want) in [("is", "Is"), ("US", "US"), ("us", "us"), ("peru", "Peru")] {
            assert_eq!(known[word], want);
        }
        assert!(!known.contains_key("per"));
    }

    #[test]
    fn finds_what_is_between_a_question_and_its_answer() {
        for (text, want) in [
            ("a? > b\nc d? > e f\n", Some(" > ")),
            ("a? > b\r\n\r\nc? > d", Some(" > ")),
            ("2 + 2 = 4\n2 + 3 = 5\n", Some(" = ")),
            ("a\tb\n", Some("\t")),
            // Not on every line, twice on a line or nothing after it.
            ("a? > b\nc? d\n", None),
            ("a > b > c\n", None),
            ("a? > \n", None),
            // Two of them could be meant.
            ("2 = 2 > yes\n3 = 4 > no\n", None),
            ("Once upon a time\n", None),
            ("\n", None),
        ] {
            assert_eq!(separator(text), want, "{text:?}");
        }
    }
}
