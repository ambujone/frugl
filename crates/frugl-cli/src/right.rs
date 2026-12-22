//! When the answer of a model is right.

use frugl_train::{Message, Role};
use std::collections::HashMap;

/// The most characters of an answer that is a label.
pub const LABEL: usize = 40;

/// What the user asks, with the chat before it.
pub fn question(messages: &[Message]) -> String {
    let chat = messages.iter().filter(|m| m.role != Role::System);
    let chat: Vec<&str> = chat.map(|m| m.content.as_str()).collect();
    chat.join("\n")
}

/// Whether `answer` is short enough for a label.
pub fn is_short(answer: &str) -> bool {
    answer.chars().count() <= LABEL && !answer.trim().contains('\n')
}

/// Whether `answers` are a few short ones that come again and again, such
/// as the kinds of a request. Then an answer is right or wrong.
pub fn are_labels(answers: &[&str]) -> bool {
    let mut kinds: Vec<String> = answers.iter().map(|a| plain(a)).collect();
    kinds.sort();
    kinds.dedup();
    kinds.len() * 4 <= answers.len() && answers.iter().all(|a| is_short(a))
}

/// An answer without what does not make it wrong: capitals, the spaces
/// around it and a period at its end.
pub fn plain(answer: &str) -> String {
    let answer = answer.trim();
    let answer = answer.strip_suffix('.').unwrap_or(answer);
    answer.to_lowercase()
}

/// The answer that comes most often in `answers`, where those with the same
/// `key` are the same, and how often. Of several that come as often it is
/// the first one, so that it is always the same.
pub fn most_common<'a>(
    answers: &[&'a str],
    key: impl Fn(&str) -> String,
) -> Option<(&'a str, usize)> {
    let mut times: HashMap<String, usize> = HashMap::new();
    for a in answers {
        *times.entry(key(a)).or_default() += 1;
    }
    let most = times.values().copied().max()?;
    let common = answers.iter().find(|a| times[&key(a)] == most)?;
    Some((common.trim(), most))
}

/// The most tokens of a reply where the longest right answer has `longest`:
/// room to see an answer that goes on for too long.
pub fn reply_tokens(longest: usize) -> usize {
    (longest * 3 / 2 + 8).clamp(32, 256)
}

/// A reply as it is shown. One that was `cut` off ends in three dots.
pub fn shown(reply: &str, cut: bool) -> String {
    let end = if cut { " ..." } else { "" };
    format!("{}{end}", reply.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_answers_that_repeat_are_labels() {
        assert!(are_labels(&[
            "yes", "No", "no.", "Yes", "yes", "no", "no", "no"
        ]));
        // Most come once.
        assert!(!are_labels(&["a", "b", "c", "d", "a", "b"]));
        let long = "x".repeat(LABEL + 1);
        assert!(!are_labels(&[long.as_str(); 20]));
        assert!(!are_labels(&["two\nlines"; 20]));
    }

    #[test]
    fn the_most_common_answer_is_the_first_of_those() {
        assert_eq!(most_common(&["b", "A", "a.", "B"], plain), Some(("b", 2)));
        assert_eq!(most_common(&[], plain), None);
    }
}
