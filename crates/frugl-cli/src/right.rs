//! When the answer of a model is right, for `frugl score` and the score of
//! `frugl app`.

use frugl_train::json::{Json, quote};
use frugl_train::{Message, Role, ToolCall, nfc};
use std::collections::HashMap;

/// The most characters of an answer that is a label.
pub const LABEL: usize = 40;

/// What the user asks, with the chat before it and the names of its pictures.
pub fn question(messages: &[Message]) -> String {
    let chat = messages.iter().filter(|m| m.role != Role::System);
    let parts = |m: &'_ Message| {
        let pictures = m.pictures.iter().map(|p| p.1.clone());
        pictures.chain([m.content.clone()]).collect::<Vec<_>>()
    };
    let chat: Vec<String> = chat.flat_map(parts).collect();
    chat.join("\n")
}

/// Whether `answer` is short enough for a label.
pub fn is_short(answer: &str) -> bool {
    answer.chars().count() <= LABEL && !answer.trim().contains('\n')
}

/// Whether `answers` are a few short ones that come again and again, such
/// as the kinds of a request. Then an answer is right or wrong.
pub fn are_labels(answers: &[&str]) -> bool {
    come_again(answers) && answers.iter().all(|a| is_short(a))
}

/// Whether `answers` are a few of any length that come again and again, such
/// as the replies that a shop gives to its customers.
pub fn come_again(answers: &[&str]) -> bool {
    let mut kinds: Vec<String> = answers.iter().map(|a| plain(a)).collect();
    kinds.sort();
    kinds.dedup();
    kinds.len() * 4 <= answers.len()
}

/// An answer without what does not make it wrong: capitals, the spaces
/// around it, a period at its end and how its bytes write a letter such as é.
pub fn plain(answer: &str) -> String {
    let answer = answer.trim();
    let answer = answer.strip_suffix('.').unwrap_or(answer);
    nfc(answer).to_lowercase()
}

/// The members of `answer` if it is a JSON object.
pub fn fields(answer: &str) -> Option<Vec<(String, Json)>> {
    match Json::parse(answer.trim().as_bytes()) {
        Ok(Json::Obj(members)) => Some(members),
        _ => None,
    }
}

/// What two answers share if they mean the same: [`plain`], or for a JSON
/// object its values, whatever the order of its members.
pub fn meaning(answer: &str) -> String {
    match fields(answer) {
        Some(members) => value(&Json::Obj(members)),
        None => plain(answer),
    }
}

/// The text of `v` that is the same for the same value. Its texts are
/// compared as answers are.
pub fn value(v: &Json) -> String {
    match v {
        Json::Str(s) => quote(&plain(s)),
        Json::Num(n) => number(n),
        Json::Arr(items) => {
            let items: Vec<String> = items.iter().map(value).collect();
            format!("[{}]", items.join(","))
        }
        Json::Obj(members) => {
            let mut members: Vec<String> = (members.iter())
                .map(|(name, v)| format!("{}:{}", quote(name), value(v)))
                .collect();
            members.sort();
            format!("{{{}}}", members.join(","))
        }
        v => v.tojson(),
    }
}

/// The JSON number `n` in one form, so that 12.50 is 12.5 and 3.0 is 3: all
/// its digits without the zeros at both ends and a power of ten.
fn number(n: &str) -> String {
    let (sign, size) = match n.strip_prefix('-') {
        Some(size) => ("-", size),
        None => ("", n),
    };
    let (size, power) = size.split_once(['e', 'E']).unwrap_or((size, "0"));
    let (whole, part) = size.split_once('.').unwrap_or((size, ""));
    let all = format!("{whole}{part}");
    let digits = all.trim_end_matches('0');
    let zeros = all.len() - digits.len();
    let digits = digits.trim_start_matches('0');
    if digits.is_empty() {
        return "0".into();
    }
    match power.parse::<i32>() {
        Ok(power) => {
            let power = i64::from(power) + zeros as i64 - part.len() as i64;
            format!("{sign}{digits}e{power}")
        }
        Err(_) => n.into(),
    }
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

/// The most tokens of a reply where the longest label has `longest`. One that
/// goes on after that is no label.
pub fn label_tokens(longest: usize) -> usize {
    longest + 8
}

/// The most tokens of a reply where the longest right answer has `longest`:
/// room to see an answer that goes on for too long and, at any length, for a
/// right one to end.
pub fn reply_tokens(longest: usize) -> usize {
    (longest * 3 / 2 + 8).clamp(32, 256).max(longest + 1)
}

/// A reply as it is shown. One that was `cut` off ends in three dots.
pub fn shown(reply: &str, cut: bool) -> String {
    let end = if cut { " ..." } else { "" };
    format!("{}{end}", reply.trim())
}

/// The tool calls of a reply as one JSON list, so that the score can show
/// and compare them.
pub fn calls_text(calls: &[ToolCall]) -> String {
    let items: Vec<String> = (calls.iter())
        .map(|c| {
            let arguments = match Json::parse(c.arguments.as_bytes()) {
                Ok(v) => v.tojson(),
                Err(_) => quote(&c.arguments),
            };
            format!(
                r#"{{"name": {}, "arguments": {arguments}}}"#,
                quote(&c.name)
            )
        })
        .collect();
    format!("[{}]", items.join(", "))
}

/// The reply `text` where the right answer is a tool call, with the `calls`
/// that it makes. A reply that writes a list of calls as plain text makes none,
/// so it is marked and does not count as one.
pub fn reply_with_calls(text: String, calls: &[ToolCall]) -> String {
    match calls {
        [] if is_calls(&text) => format!("as plain text: {}", text.trim()),
        [] => text,
        _ => calls_text(calls),
    }
}

/// Whether `given` calls the same tools with the same arguments as `right`.
/// The order of the members of an argument object does not count. A reply
/// that is no list of calls is wrong.
pub fn same_calls(given: &str, right: &str) -> bool {
    match (read_calls(given), read_calls(right)) {
        (Some(given), Some(right)) => {
            given.len() == right.len()
                && given
                    .iter()
                    .zip(&right)
                    .all(|((n, a), (m, b))| n == m && same_json(a, b))
        }
        _ => false,
    }
}

/// Whether `text` is a JSON list of tool calls.
pub fn is_calls(text: &str) -> bool {
    read_calls(text).is_some()
}

/// Whether `given` is the same answer as `right`. Tool calls match by name
/// and parsed arguments. Other answers match as [`meaning`] does.
pub fn same_answer(given: &str, right: &str, calls: bool) -> bool {
    match calls {
        true => same_calls(given, right),
        false => meaning(given) == meaning(right),
    }
}

/// The name and parsed arguments of each call in `text`, if it is a JSON
/// list of calls.
fn read_calls(text: &str) -> Option<Vec<(String, Json)>> {
    let Json::Arr(items) = Json::parse(text.trim().as_bytes()).ok()? else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    (items.iter())
        .map(|v| {
            let name = v.get("name")?.as_str()?.to_string();
            let arguments = match v.get("arguments") {
                Some(Json::Str(s)) => Json::parse(s.as_bytes()).ok()?,
                Some(v) => v.clone(),
                None => return None,
            };
            Some((name, arguments))
        })
        .collect()
}

/// Whether two JSON values are the same, whatever the order of the members
/// of an object.
fn same_json(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Obj(a), Json::Obj(b)) => {
            a.len() == b.len()
                && a.iter().all(|(k, v)| {
                    b.iter()
                        .find(|(n, _)| n == k)
                        .is_some_and(|(_, w)| same_json(v, w))
                })
        }
        (Json::Arr(a), Json::Arr(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_json(x, y))
        }
        (Json::Num(a), Json::Num(b)) => number(a) == number(b),
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_right_answer_has_room_to_end() {
        assert_eq!([1, 100, 255, 300].map(reply_tokens), [32, 158, 256, 301]);
    }

    #[test]
    fn short_answers_that_repeat_are_labels() {
        assert!(are_labels(&[
            "yes", "No", "no.", "Yes", "yes", "no", "no", "no"
        ]));
        // Most come once.
        assert!(!are_labels(&["a", "b", "c", "d", "a", "b"]));
        let long = "x".repeat(LABEL + 1);
        assert!(!are_labels(&[long.as_str(); 20]));
        assert!(come_again(&[long.as_str(); 20]));
        assert!(!are_labels(&["two\nlines"; 20]));
    }

    #[test]
    fn answers_that_mean_the_same_are_right() {
        for (a, b) in [
            (" Credit_Report.\n", "credit_report"),
            (r#"{"a": 1, "b": "X"}"#, "{\"b\":\"x\",\n \"a\":1}"),
            (
                r#"{"total": 12.50, "n": 3.0}"#,
                r#"{"n": 3, "total": 12.5}"#,
            ),
            (r#"{"a": {"c": 1, "b": 0.0}}"#, r#"{"a": {"b": 0, "c": 1}}"#),
            (r#"{"a": [1.5e3, 100, -0.0]}"#, r#"{"a": [1500, 1E+2, 0]}"#),
            (r#"{"a": [0.05, -2.50]}"#, r#"{"a": [5e-2, -25e-1]}"#),
        ] {
            assert_eq!(meaning(a), meaning(b), "{a} {b}");
        }
        for (a, b) in [
            ("play", "played"),
            (r#"{"a": 1}"#, r#"{"a": "1"}"#),
            (r#"{"a": 1}"#, r#"{"a": 1, "b": null}"#),
            (r#"{"a": [1, 2]}"#, r#"{"a": [2, 1]}"#),
            // More digits than a float has.
            (r#"{"a": 9007199254740993}"#, r#"{"a": 9007199254740992}"#),
            (
                r#"{"a": 12345678901234567.25}"#,
                r#"{"a": 12345678901234567.26}"#,
            ),
            (r#"{"a": 9007199254740993.0}"#, r#"{"a": 9007199254740992}"#),
            (r#"{"a": 1e-400}"#, r#"{"a": 0}"#),
            // Not JSON.
            (r#"{"a": 1}"#, r#"{"a": 1"#),
        ] {
            assert_ne!(meaning(a), meaning(b), "{a} {b}");
        }
    }

    #[test]
    fn the_most_common_answer_is_the_first_of_those() {
        assert_eq!(most_common(&["b", "A", "a.", "B"], plain), Some(("b", 2)));
        assert_eq!(most_common(&[], plain), None);
    }

    fn call(name: &str, arguments: &str) -> ToolCall {
        ToolCall {
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    /// A call is right when the name and the parsed arguments match. The
    /// order of the members of the arguments does not count.
    #[test]
    fn a_tool_call_is_right_when_the_name_and_arguments_match() {
        let right = calls_text(&[call("get_weather", r#"{"city": "Paris", "n": 1}"#)]);
        let same = calls_text(&[call("get_weather", r#"{"n": 1, "city": "Paris"}"#)]);
        assert!(same_calls(&right, &right));
        assert!(same_calls(&same, &right), "{same} {right}");
        assert!(same_answer(&same, &right, true));
        let other_name = calls_text(&[call("get_time", r#"{"city": "Paris", "n": 1}"#)]);
        assert!(!same_calls(&other_name, &right));
        let other_args = calls_text(&[call("get_weather", r#"{"city": "Lyon", "n": 1}"#)]);
        assert!(!same_calls(&other_args, &right));
        assert!(!same_calls("It is 18 degrees.", &right));
        assert!(!same_answer(&other_name, &right, true));
        // Capitals in an argument stay as they are.
        let lower = calls_text(&[call("get_weather", r#"{"city": "paris", "n": 1}"#)]);
        assert!(!same_calls(&lower, &right));
        // Numbers match as they do in a JSON answer: 1 and 1.0 are the same.
        let whole = calls_text(&[call("get_weather", r#"{"city": "Paris", "n": 1}"#)]);
        let float = calls_text(&[call("get_weather", r#"{"city": "Paris", "n": 1.0}"#)]);
        assert!(same_calls(&float, &whole), "{float} {whole}");
        let padded = calls_text(&[call("get_weather", r#"{"n": 12.50}"#)]);
        let plain_n = calls_text(&[call("get_weather", r#"{"n": 12.5}"#)]);
        assert!(same_calls(&padded, &plain_n), "{padded} {plain_n}");
    }

    /// A list of calls that the model wrote as plain text called no tool.
    #[test]
    fn a_call_written_as_plain_text_is_wrong() {
        let made = [call("get_weather", r#"{"city": "Paris"}"#)];
        let right = calls_text(&made);
        assert!(same_calls(
            &reply_with_calls("<tool_call>".into(), &made),
            &right
        ));
        let plain = reply_with_calls(format!("{right}\n"), &[]);
        assert!(!same_calls(&plain, &right), "{plain}");
        assert!(plain.contains(&right), "{plain}");
        assert_eq!(reply_with_calls("Hello.".into(), &[]), "Hello.");
    }
}
