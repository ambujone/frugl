//! Finds the test questions that are nearly the same as one that the model
//! trained on, so that it may know their answers by heart.

use super::words::split;
use std::collections::{BTreeSet, HashMap};

/// Two texts are nearly the same if they share this many tenths of all the
/// different words in both.
const SHARED: usize = 7;

/// The most pairs of texts to look at, which takes some seconds. They are few
/// unless most texts share most of their words.
const MOST: usize = 200_000_000;

/// How many of the rarest words of a text with `n` words to look at: a text
/// that is nearly the same has one of them among its own (Bayardo 2007).
fn first(n: usize) -> usize {
    n - (n * SHARED).div_ceil(10) + usize::from(n > 0)
}

/// Whether two texts, whose words are numbers in order, are nearly the same.
fn alike(a: &[u32], b: &[u32]) -> bool {
    if a.len().min(b.len()) * 10 < SHARED * a.len().max(b.len()) {
        return false;
    }
    let (mut i, mut j, mut both) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        both += usize::from(a[i] == b[j]);
        let (x, y) = (a[i], b[j]);
        i += usize::from(x <= y);
        j += usize::from(y <= x);
    }
    both * 10 >= SHARED * (a.len() + b.len() - both)
}

/// Whether each of `asked` is nearly the same as one of `train`, both a
/// question and its answer. The order of the words, capitals and signs do not
/// count, nor do words that all of `train` have, as in a task that comes with
/// each text. Two questions with other answers are not the same: only a word
/// tells them apart, as in "the capital of Peru?". `None` if it takes too long.
pub fn near(train: &[(&str, String)], asked: &[(&str, String)]) -> Option<Vec<bool>> {
    near_within(train, asked, MOST)
}

fn near_within(
    train: &[(&str, String)],
    asked: &[(&str, String)],
    most: usize,
) -> Option<Vec<bool>> {
    let set = |t: &(&str, String)| split(t.0).into_iter().collect::<BTreeSet<String>>();
    let sets: Vec<BTreeSet<String>> = train.iter().map(set).collect();
    let mut times: HashMap<&str, usize> = HashMap::new();
    for w in sets.iter().flatten() {
        *times.entry(w).or_default() += 1;
    }
    // Each word gets a number, the rarest the lowest.
    let mut order: Vec<(usize, &str)> = (times.iter())
        .filter(|(_, n)| **n < train.len())
        .map(|(w, n)| (*n, *w))
        .collect();
    order.sort_unstable();
    let ids: HashMap<&str, u32> = (order.iter().zip(1..)).map(|(w, i)| (w.1, i)).collect();
    let common = |w: &str| times.get(w) == Some(&train.len());
    let known: Vec<Vec<u32>> = (sets.iter())
        .map(|t| {
            let mut words: Vec<u32> = t.iter().filter_map(|w| ids.get(&w[..]).copied()).collect();
            words.sort_unstable();
            words
        })
        .collect();
    let mut has: Vec<Vec<usize>> = vec![Vec::new(); ids.len() + 1];
    for (i, words) in known.iter().enumerate() {
        for &w in &words[..first(words.len())] {
            has[w as usize].push(i);
        }
    }
    // The last question that each training text was compared with.
    let mut seen = vec![usize::MAX; train.len()];
    let mut pairs = 0;
    let mut out = Vec::with_capacity(asked.len());
    for (q, one) in asked.iter().enumerate() {
        // A word that no training text has is as rare as can be. Each takes a
        // number above all others, so that none is found.
        let mut new = u32::MAX;
        let mut words: Vec<u32> = (set(one).iter())
            .filter(|w| !common(w))
            .map(|w| {
                ids.get(&w[..]).copied().unwrap_or_else(|| {
                    new -= 1;
                    new
                })
            })
            .collect();
        words.sort_unstable();
        let unknown = words.iter().filter(|w| **w as usize >= has.len()).count();
        // The rarest words are the unknown ones and then the first.
        let look = first(words.len()).saturating_sub(unknown);
        let mut found = false;
        'search: for &w in &words[..look] {
            for &i in &has[w as usize] {
                pairs += 1;
                if seen[i] == q || train[i].1 != one.1 {
                    continue;
                }
                seen[i] = q;
                if alike(&words, &known[i]) {
                    found = true;
                    break 'search;
                }
            }
        }
        if pairs > most {
            return None;
        }
        out.push(found);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(texts: &[&'static str]) -> Vec<(&'static str, String)> {
        texts.iter().map(|t| (*t, "a".to_string())).collect()
    }

    #[test]
    fn a_text_with_a_word_more_is_nearly_the_same() {
        let train = [
            "Which kind? Please book a table for two in Paris tonight",
            "Which kind? will it rain in Rome",
        ];
        let asked = [
            "which kind? BOOK a table for two in Paris, tonight!",
            "Which kind? Please book a table for six in Paris tonight",
            "Which kind? will it snow in Oslo",
            "Which kind?",
            "",
        ];
        let (train, mut asked) = (all(&train), all(&asked));
        let some = vec![true, true, false, false, false];
        assert_eq!(near(&train, &asked), Some(some));
        assert_eq!(near(&[], &asked), Some(vec![false; 5]));
        // Too many pairs to compare.
        assert_eq!(near_within(&train, &asked, 0), None);
        // Another answer makes it another question.
        asked[1].1 = "b".into();
        assert_eq!(
            near(&train, &asked),
            Some(vec![true, false, false, false, false])
        );
    }

    /// The short way finds what comparing all pairs finds.
    #[test]
    fn no_near_text_is_missed() {
        let mut x = 1usize;
        let mut text = || {
            let words = (0..4 + x % 9).map(|_| {
                x = (x * 1103515245 + 12345) % (1 << 31);
                format!("w{}", (x >> 8) % 14)
            });
            words.collect::<Vec<_>>().join(" ")
        };
        let texts: Vec<String> = (0..300).map(|_| text()).collect();
        let texts: Vec<(&str, String)> = (texts.iter().enumerate())
            .map(|(i, t)| (t.as_str(), (i % 2).to_string()))
            .collect();
        let (train, asked) = texts.split_at(150);
        let set = |t: &str| split(t).into_iter().collect::<BTreeSet<_>>();
        let slow: Vec<bool> = (asked.iter())
            .map(|a| {
                train.iter().any(|t| {
                    let (x, y) = (set(a.0), set(t.0));
                    let both = x.intersection(&y).count();
                    a.1 == t.1 && both * 10 >= SHARED * x.union(&y).count()
                })
            })
            .collect();
        assert!(slow.contains(&true) && slow.contains(&false));
        assert_eq!(near(train, asked), Some(slow));
    }
}
