//! Sorts texts into labels by the words in them, to show what a model that
//! learned the same labels gains.

use crate::datafile::shuffled;
use std::collections::{BTreeMap, HashMap};

/// The most passes over the examples of a label.
const PASSES: usize = 30;

/// A pass that changes no weight of an example by more than this is the last.
const CHANGE: f64 = 0.01;

/// The most weights to read in a pass, for all labels. This many take about
/// 10 to 20 seconds. An example has one for each of its words and pairs of
/// words and takes as long as [`EACH`] more, however short it is.
const MOST: usize = 500_000_000;
const EACH: usize = 80;

/// The numbers of the words that a text has and how much each says. The
/// squares add up to 1.
type Text = Vec<(usize, f64)>;

/// The words of `text` in small letters. Chinese, Japanese and Korean have a
/// word per character.
pub fn split(text: &str) -> Vec<String> {
    let mut all: Vec<String> = vec![String::new()];
    for c in text.to_lowercase().chars() {
        let alone = c >= '\u{2e80}';
        if alone || !c.is_alphanumeric() {
            all.push(String::new());
        }
        if c.is_alphanumeric() {
            all.last_mut().expect("it starts with one").push(c);
        }
        if alone {
            all.push(String::new());
        }
    }
    all.retain(|w| !w.is_empty());
    all
}

/// The words of `text` and its pairs of words that stand together, with how
/// often each comes.
fn words(text: &str) -> BTreeMap<String, f64> {
    let all = split(text);
    let pairs: Vec<String> = all.windows(2).map(|w| w.join(" ")).collect();
    let mut times = BTreeMap::new();
    for w in all.into_iter().chain(pairs) {
        *times.entry(w).or_default() += 1.0;
    }
    times
}

/// The words of the examples: the number of each and how rare it is.
struct Known(HashMap<String, (usize, f64)>);

impl Known {
    fn new(texts: &[BTreeMap<String, f64>]) -> Known {
        let mut has: BTreeMap<&str, f64> = BTreeMap::new();
        for w in texts.iter().flat_map(|t| t.keys()) {
            *has.entry(w).or_default() += 1.0;
        }
        let n = texts.len() as f64;
        // A word that all have, as in a question that comes with each text,
        // says nothing.
        let rare = |has: f64| ((1.0 + n) / (1.0 + has)).ln();
        let numbered = has.into_iter().enumerate();
        Known(
            numbered
                .map(|(i, (w, has))| (w.to_string(), (i, rare(has))))
                .collect(),
        )
    }

    fn read(&self, words: &BTreeMap<String, f64>) -> Text {
        let mut text: Text = (words.iter())
            .filter_map(|(w, times)| {
                let (i, rare) = self.0.get(w)?;
                Some((*i, (1.0 + times.ln()) * rare))
            })
            .collect();
        let size = text.iter().map(|w| w.1 * w.1).sum::<f64>().sqrt();
        if size > 0.0 {
            text.iter_mut().for_each(|w| w.1 /= size);
        }
        text
    }
}

/// A weight for each word and a last one that every text gets.
fn score(weights: &[f64], text: &Text) -> f64 {
    let sum: f64 = text.iter().map(|&(i, x)| weights[i] * x).sum();
    sum + weights[weights.len() - 1]
}

/// The weights that tell the texts where `is` holds from the others: a
/// linear support vector machine with squared hinge loss and C = 1, by
/// dual coordinate descent (Hsieh et al. 2008).
fn separate(texts: &[Text], is: &[bool], words: usize) -> Vec<f64> {
    let mut weights = vec![0.0; words + 1];
    let mut held = vec![0.0f64; texts.len()];
    let mut order: Vec<usize> = (0..texts.len()).collect();
    for _ in 0..PASSES {
        // Files are often sorted by label, and in that order it learns badly.
        order = shuffled(order);
        let mut most = 0.0f64;
        for &at in &order {
            let (text, held) = (&texts[at], &mut held[at]);
            let side = if is[at] { 1.0 } else { -1.0 };
            let slope = side * score(&weights, text) - 1.0 + *held / 2.0;
            let size: f64 = text.iter().map(|w| w.1 * w.1).sum::<f64>() + 1.0;
            let new = (*held - slope / (size + 0.5)).max(0.0);
            let step = new - *held;
            if step != 0.0 {
                *held = new;
                text.iter()
                    .for_each(|&(i, x)| weights[i] += side * step * x);
                weights[words] += side * step;
                most = most.max(step.abs());
            }
        }
        if most < CHANGE {
            break;
        }
    }
    weights
}

/// The label of each of the texts `asked`, learned from the `examples`, each
/// a text and its label, and how far it is ahead of the next label. Always the
/// same for the same files. `None` if there are too many.
pub fn sort(examples: &[(&str, String)], asked: &[&str]) -> Option<Vec<(String, f64)>> {
    let mut labels: Vec<&str> = examples.iter().map(|e| e.1.as_str()).collect();
    labels.sort_unstable();
    labels.dedup();
    if examples.len() * EACH * labels.len() > MOST {
        return None;
    }
    let read: Vec<_> = examples.iter().map(|e| words(e.0)).collect();
    let weights: usize = read.iter().map(|t| t.len() + EACH).sum();
    if weights * labels.len() > MOST {
        return None;
    }
    let known = Known::new(&read);
    let texts: Vec<Text> = read.iter().map(|w| known.read(w)).collect();
    let asked: Vec<Text> = asked.iter().map(|t| known.read(&words(t))).collect();
    let mut best = vec![(f64::NEG_INFINITY, "", f64::NEG_INFINITY); asked.len()];
    for label in labels {
        let is: Vec<bool> = examples.iter().map(|e| e.1 == label).collect();
        let weights = separate(&texts, &is, known.0.len());
        for (text, best) in asked.iter().zip(&mut best) {
            let score = score(&weights, text);
            if score > best.0 {
                *best = (score, label, best.0);
            } else {
                best.2 = best.2.max(score);
            }
        }
    }
    let sorted = best.into_iter().map(|b| (b.1.to_string(), b.0 - b.2));
    Some(sorted.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_and_pairs_are_counted() {
        let has = |text: &str| words(text).into_iter().collect::<Vec<_>>();
        let of = |w: &str, n: f64| (w.to_string(), n);
        assert_eq!(
            has("No, no way!"),
            [
                of("no", 2.0),
                of("no no", 1.0),
                of("no way", 1.0),
                of("way", 1.0)
            ]
        );
        assert_eq!(
            has("天气"),
            [of("天", 1.0), of("天 气", 1.0), of("气", 1.0)]
        );
        assert!(has(" ?! ").is_empty());
    }

    #[test]
    fn texts_are_sorted_by_their_words() {
        let examples = [
            ("Which kind? play a song", "music"),
            ("Which kind? play some jazz", "music"),
            ("Which kind? will it rain", "weather"),
            ("Which kind? is it cold, will it snow", "weather"),
            ("Which kind? wake me at six", "alarm"),
        ];
        let examples = examples.map(|(t, l)| (t, l.to_string()));
        let asked = [
            "Which kind? some song",
            "Which kind? will snow come",
            "Which kind? WAKE her",
        ];
        let sorted = sort(&examples, &asked).unwrap();
        let labels: Vec<&str> = sorted.iter().map(|s| s.0.as_str()).collect();
        assert_eq!(labels, ["music", "weather", "alarm"]);
        // Two words of one label say more than one.
        let both = sort(&examples, &["Which kind? play a song"]).unwrap();
        assert!(both[0].1 > sorted[0].1 && sorted[0].1 > 0.0, "{both:?}");
        // A text of new words still gets a label.
        assert!(!sort(&examples, &["xyz"]).unwrap()[0].0.is_empty());
        let many: Vec<_> = (0..3000).map(|i| ("a", i.to_string())).collect();
        assert!(sort(&many, &["a"]).is_none());
    }

    /// Long texts take as long as many short ones.
    #[test]
    fn long_texts_count_by_their_words() {
        let text = |i: usize| (0..150).map(|k| format!("w{} ", k * (i + 1))).collect();
        let texts: Vec<String> = (0..2000).map(text).collect();
        let label = |i: usize| (i % 1000).to_string();
        let all: Vec<_> = (texts.iter().enumerate())
            .map(|(i, t)| (&t[..], label(i)))
            .collect();
        assert!(sort(&all, &["w1"]).is_none());
    }
}
