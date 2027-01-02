//! What `frugl app` and `frugl new --job` share to read a person's file of
//! examples: a conversation or another JSON object on each line, or a table
//! (CSV).

use frugl_train::json::{Json, quote};
use frugl_train::{
    ALL_CONTEXT, Message, PREFERENCE, Rng, Role, last_learned, message_of, nfc, tools_of, utf16,
};
use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::RangeInclusive;

/// Names that people give to the column with the text or the question. The
/// first is the one to have when a file has several.
pub const TEXTS: [&str; 14] = [
    "text",
    "question",
    "prompt",
    "input",
    "instruction",
    "message",
    "content",
    "body",
    "review",
    "comment",
    "sentence",
    "description",
    "query",
    "user",
];

/// The same for the label or the answer.
pub const LABELS: [&str; 12] = [
    "label",
    "answer",
    "response",
    "completion",
    "output",
    "category",
    "class",
    "tag",
    "intent",
    "topic",
    "sentiment",
    "assistant",
];

/// The fewest examples to teach an open model.
pub const FEWEST: usize = 10;

/// The most problems of a file that are listed.
const SHOWN: usize = 5;

/// Why a file is not text.
pub enum NotText {
    /// It is an Excel or a Word file.
    Office,
    /// It is text in UTF-16, which Excel calls Unicode Text. iconv has this
    /// name for it.
    Utf16(&'static str),
    /// The line with the first character that is not UTF-8.
    Line(usize),
}

/// The text of a file.
pub fn text(bytes: &[u8]) -> Result<&str, NotText> {
    // Excel writes a mark at the start of a UTF-8 file.
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    // The new files are zip files. The old ones, such as .xls, have their own
    // mark.
    if bytes.starts_with(b"PK\x03\x04") || bytes.starts_with(b"\xd0\xcf\x11\xe0") {
        return Err(NotText::Office);
    }
    if let Some(name) = utf16(bytes) {
        return Err(NotText::Utf16(name));
    }
    std::str::from_utf8(bytes)
        .map_err(|e| NotText::Line(bytes[..e.valid_up_to()].split(|&b| b == b'\n').count()))
}

/// The text of a file, whatever program wrote it.
pub fn any_text(bytes: &[u8]) -> Option<Cow<'_, str>> {
    match text(bytes) {
        Ok(text) => Some(Cow::Borrowed(text)),
        Err(NotText::Office) => None,
        Err(_) => decoded(bytes).map(Cow::Owned),
    }
}

/// The text of a file that [`text`] cannot read: UTF-16 or the letters of older
/// Windows programs (Windows-1252), which Excel writes for a plain CSV. `None`
/// if it has a byte that means nothing there.
pub fn decoded(bytes: &[u8]) -> Option<String> {
    if let Some(name) = utf16(bytes) {
        let big = name.ends_with("BE") || bytes.starts_with(b"\xfe\xff");
        let units = bytes.as_chunks().0.iter().map(|&b| match big {
            true => u16::from_be_bytes(b),
            false => u16::from_le_bytes(b),
        });
        let text = char::decode_utf16(units)
            .collect::<Result<String, _>>()
            .ok()?;
        return Some(text.trim_start_matches('\u{feff}').to_string());
    }
    // The letters 0x80 to 0x9f. The others are those of Unicode.
    const HIGH: [char; 32] = [
        '€', '\0', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\0', 'Ž', '\0', '\0',
        '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\0', 'ž', 'Ÿ',
    ];
    let letter = |&b: &u8| {
        let c = match b {
            0x80..=0x9f => HIGH[usize::from(b - 0x80)],
            b => char::from(b),
        };
        (c != '\0').then_some(c)
    };
    bytes.iter().map(letter).collect()
}

/// The value on the line `json` of a JSONL file.
pub fn object(json: &str) -> Result<Json, String> {
    Json::parse(json.as_bytes()).map_err(|e| format!("this is not one whole JSON object ({e})"))
}

/// The messages of the conversation `value`, which end with an answer. The
/// model learns at least one of its answers. No question is empty and no answer
/// that it learns.
pub fn chat(value: &Json) -> Result<Vec<Message>, String> {
    let plain = |e: String| e.replace('`', "\"");
    let Some(Json::Arr(list)) = value.get("messages") else {
        return Err(match value.get("preferred_output") {
            Some(_) => plain(PREFERENCE.into()),
            None => "there is no list called \"messages\"".into(),
        });
    };
    let messages = (list.iter().enumerate())
        .map(|(i, m)| message_of(m).map_err(|e| format!("message {}: {}", i + 1, plain(e))))
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(tools) = value.get("tools") {
        tools_of(tools).map_err(plain)?;
    }
    for m in &messages {
        if m.content.trim().is_empty() && m.tool_calls.is_empty() {
            match m.role {
                Role::Assistant if m.learned => return Err("the answer is empty".into()),
                Role::User => return Err("a message of the user is empty".into()),
                Role::Assistant | Role::System | Role::Tool => {}
            }
        }
    }
    match messages.last() {
        Some(m) if m.role == Role::Assistant && last_learned(&messages).is_none() => {
            Err(plain(ALL_CONTEXT.into()))
        }
        Some(m) if m.role == Role::Assistant => Ok(messages),
        _ => Err("the last message must be an answer, with the role \"assistant\"".into()),
    }
}

/// Whether `value` is a live call: the request and the reply sit in separate
/// fields. A table can have columns of the same names, so `request` counts only
/// with messages in it and `choices` without a request only with a message.
pub fn is_call(value: &Json) -> bool {
    let replied = value.get("choices").is_some_and(has_message);
    let messages = request_of(value).get("messages").and_then(parsed);
    let Some(Json::Arr(messages)) = messages else {
        return replied;
    };
    // A training conversation ends with its answer and may have other fields.
    let inside = value.get("response").and_then(parsed);
    let replied = replied
        || (inside.as_ref())
            .and_then(|r| r.get("choices"))
            .is_some_and(has_message);
    replied
        || !ends_with_answer(&messages)
            && (value.get("choices").is_some() || value.get("response").is_some())
}

/// The conversation of a live call: the messages of the request and the reply.
/// Extra fields of a logged message, such as `refusal`, are left out so that
/// training reads the same object as from a fine-tuning file. Each call of a
/// chat has the turns before it, so only the reply of this one is learned. The
/// earlier replies are learned from their own calls, or kept back with them.
pub fn from_call(value: &Json) -> Result<Json, String> {
    let request = request_of(value);
    let messages = (request.get("messages"))
        .ok_or_else(|| "there is no list called \"messages\"".to_string())?;
    let Json::Arr(asked) = read_json(messages, "messages")? else {
        return Err("\"messages\" is not a list".into());
    };
    if ends_with_answer(&asked) {
        return Err(
            "the request ends with a message of the assistant and the reply is another one. \
                    Leave one of the two out"
                .into(),
        );
    }
    let mut messages = (asked.iter().enumerate())
        .map(|(i, m)| plain_message(m, false).map_err(|e| format!("message {}: {e}", i + 1)))
        .collect::<Result<Vec<_>, _>>()?;
    messages.push(plain_reply(&reply_of(value)?)?);
    let mut members = vec![("messages".into(), Json::Arr(messages))];
    if let Some(tools) = tools_of_call(value, &request) {
        members.push(("tools".into(), tools));
    }
    Ok(Json::Obj(members))
}

/// Whether the first of the `choices` has a message, as in the reply of an API.
/// The choices of a quiz have none.
fn has_message(choices: &Json) -> bool {
    match parsed(choices) {
        Some(Json::Arr(list)) => list.first().is_some_and(|c| c.get("message").is_some()),
        _ => false,
    }
}

/// Whether `messages` end with a reply of the assistant.
fn ends_with_answer(messages: &[Json]) -> bool {
    let role = messages.last().and_then(|m| m.get("role"));
    role.and_then(Json::as_str) == Some("assistant")
}

/// `value` if it is already JSON, or the JSON in its text. Log writers
/// sometimes store a list or an object as a string.
fn parsed(value: &Json) -> Option<Json> {
    match value {
        Json::Str(s) => Json::parse(s.as_bytes()).ok(),
        other => Some(other.clone()),
    }
}

/// [`parsed`] for the value of `field`, which an error names.
fn read_json(value: &Json, field: &str) -> Result<Json, String> {
    parsed(value).ok_or_else(|| format!("{field:?} is not JSON that frugl can read"))
}

/// The request object of a call, or `value` if the messages sit at the top.
fn request_of(value: &Json) -> Json {
    let request = value.get("request").and_then(parsed);
    request
        .filter(|r| r.get("messages").is_some())
        .unwrap_or_else(|| value.clone())
}

/// The reply of the call `value`.
fn reply_of(value: &Json) -> Result<Json, String> {
    if let Some(choices) = value.get("choices") {
        return message_in(choices, "choices");
    }
    let Some(response) = value.get("response") else {
        return Err("there is no reply in \"choices\"".into());
    };
    let response = read_json(response, "response")?;
    match response.get("choices") {
        Some(choices) => message_in(choices, "response.choices"),
        None => Err("\"response\" has no list called \"choices\"".into()),
    }
}

/// The message of the first choice in `choices`.
fn message_in(choices: &Json, field: &str) -> Result<Json, String> {
    let Json::Arr(list) = read_json(choices, field)? else {
        return Err(format!("{field:?} is not a list"));
    };
    let Some(first) = list.first() else {
        return Err(format!("{field:?} is empty"));
    };
    let end = first.get("finish_reason").and_then(Json::as_str);
    if let Some(why @ ("length" | "content_filter")) = end {
        return Err(format!(
            "the reply is cut off (\"finish_reason\" is {why:?})"
        ));
    }
    first
        .get("message")
        .cloned()
        .ok_or_else(|| format!("{field}[0] has no object called \"message\""))
}

/// The reply `message` with only the fields that training reads.
fn plain_reply(message: &Json) -> Result<Json, String> {
    let Json::Obj(members) = message else {
        return Err("\"message\" is not an object".into());
    };
    if message.get("role").is_some() {
        return plain_message(message, true);
    }
    let mut with_role = vec![("role".into(), Json::Str("assistant".into()))];
    with_role.extend(members.iter().cloned());
    plain_message(&Json::Obj(with_role), true)
}

/// The message `message` with only the fields that training reads. A reply that
/// is not `learned` is only context for the next one.
fn plain_message(message: &Json, learned: bool) -> Result<Json, String> {
    let Json::Obj(_) = message else {
        return Err("not an object with a role and content".into());
    };
    let mut members = Vec::new();
    if let Some(role) = message.get("role") {
        members.push(("role".into(), role.clone()));
    }
    // OpenAI writes `"content": null` on a reply that only calls tools.
    // Training reads a missing content then, and a string otherwise.
    if let Some(text) = content_of(message)? {
        members.push(("content".into(), Json::Str(text)));
    }
    let role = message.get("role").and_then(Json::as_str);
    if role == Some("assistant")
        && let Some(calls) = message.get("tool_calls")
    {
        members.push(("tool_calls".into(), calls.clone()));
    }
    if role == Some("tool") {
        if let Some(id) = message.get("tool_call_id") {
            members.push(("tool_call_id".into(), id.clone()));
        }
        if let Some(name) = message.get("name") {
            members.push(("name".into(), name.clone()));
        }
    }
    if role == Some("assistant") && !learned {
        members.push(("weight".into(), Json::Num("0".into())));
    }
    Ok(Json::Obj(members))
}

/// The text of `content`: a string, or the joined text of a list of text
/// parts. `None` if content is missing or null. A picture is an error.
fn content_of(message: &Json) -> Result<Option<String>, String> {
    match message.get("content") {
        None => Ok(None),
        Some(Json::Str(text)) => Ok(Some(text.clone())),
        Some(Json::Arr(parts)) => {
            let mut text = String::new();
            for part in parts {
                match (
                    part.get("type").and_then(Json::as_str),
                    part.get("text").and_then(Json::as_str),
                ) {
                    (Some("text"), Some(part)) => text += part,
                    (Some("image_url"), _) => {
                        return Err(
                            "`content` has a part of the type \"image_url\" and only text works here"
                                .into(),
                        );
                    }
                    (Some(kind), _) => {
                        return Err(format!(
                            "`content` has a part of the type {kind:?} and frugl learns only from text"
                        ));
                    }
                    _ => {
                        return Err(
                            "`content` is a list of parts. Write their text as one string".into(),
                        );
                    }
                }
            }
            Ok(Some(text))
        }
        Some(_) => Err("no `content` string".into()),
    }
}

/// The tools of the call `value` or of its `request`, if it offered any.
fn tools_of_call(value: &Json, request: &Json) -> Option<Json> {
    let tools = value
        .get("tools")
        .or_else(|| request.get("tools"))
        .or_else(|| value.get("model_parameters").and_then(|p| p.get("tools")))?;
    match tools {
        Json::Arr(list) if !list.is_empty() => Some(tools.clone()),
        _ => None,
    }
}

/// The tools of the conversation `value`, which tell apart rows with the same
/// messages. Empty if it has none.
pub fn offered(value: &Json) -> String {
    match value.get("tools") {
        Some(Json::Arr(tools)) if !tools.is_empty() => format!("{tools:?}"),
        _ => String::new(),
    }
}

/// The JSONL line of a conversation: the system message if there is one, a
/// question and its answer.
pub fn chat_line(system: Option<&str>, question: &str, answer: &str) -> String {
    let message =
        |role: &str, text: &str| format!(r#"{{"role": "{role}", "content": {}}}"#, quote(text));
    let system = system.map(|s| message("system", s));
    let messages: Vec<String> = (system.into_iter())
        .chain([message("user", question), message("assistant", answer)])
        .collect();
    format!(r#"{{"messages": [{}]}}"#, messages.join(", "))
}

/// The line of a file of conversations with one question about the picture
/// `file` and its answer.
pub fn picture_line(file: &str, question: &str, answer: &str) -> String {
    format!(
        r#"{{"messages": [{{"role": "user", "content": [{{"type": "image_url", "image_url": {{"url": {}}}}}, {{"type": "text", "text": {}}}]}}, {{"role": "assistant", "content": {}}}]}}"#,
        quote(file),
        quote(question),
        quote(answer)
    )
}

/// The system message that all of `chats` start with, if they do.
pub fn shared_system<'a>(chats: impl IntoIterator<Item = &'a [Message]>) -> Option<String> {
    let system = |c: &'a [Message]| {
        let first = c.first().filter(|m| m.role == Role::System);
        first.map(|m| &m.content)
    };
    let mut systems = chats.into_iter().map(system);
    let first = systems.next()??;
    systems.all(|s| s == Some(first)).then(|| first.clone())
}

/// How the quotes of a CSV record are.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Quotes {
    Good,
    /// A quoted text never ends.
    Open,
    /// More text follows a quoted text in its cell, so the quote before it may
    /// be one of the text. Some programs write that one as `\"`.
    Inside,
}

/// What is wrong with a record of [`Quotes::Inside`].
pub const INSIDE: &str = "a quoted text ends and more text follows it in the same cell. Put double \
                          quotes around the whole cell and write each one inside it twice, such as \
                          \"say \"\"hi\"\" now\"";

/// What is wrong with a row that names the columns as the first line does.
pub const AGAIN: &str = "this line names the columns again, as files joined into one do. Take it \
                         out";

/// What is wrong with a row that names the columns of the first line in
/// another order.
pub const ORDER: &str = "this line names the columns in another order than the first line, as files \
                         joined into one do. Write the rows below it in the order of the first \
                         line and take it out";

/// [`AGAIN`] or [`ORDER`] if `cells` are the `names` of the columns, also in
/// other capitals.
pub fn names_again(names: &[String], cells: &[String]) -> Option<&'static str> {
    let same = |a: &str, b: &str| a.trim().to_lowercase() == b.trim().to_lowercase();
    if names.len() != cells.len() {
        return None;
    }
    if names.iter().zip(cells).all(|(n, c)| same(n, c)) {
        return Some(AGAIN);
    }
    let within = |a: &[String], b: &[String]| a.iter().all(|x| b.iter().any(|y| same(x, y)));
    (within(names, cells) && within(cells, names)).then_some(ORDER)
}

/// The separator that the first line of a CSV `text` names for Excel, such as
/// `sep=;`.
pub fn separator(text: &str) -> Option<char> {
    let first = text.split(['\r', '\n']).next()?;
    let mut name = first.strip_prefix("sep=")?.chars();
    name.next().filter(|_| name.next().is_none())
}

/// What a text that has the separator `sep` in it has.
pub fn called(sep: char) -> String {
    match sep {
        ',' => "a comma".into(),
        ';' => "a semicolon".into(),
        '\t' => "a tab".into(),
        c => format!("the character {c}"),
    }
}

/// A record of a CSV text: the lines it starts and ends on, its cells and how
/// its quotes are.
pub type Record = (RangeInclusive<usize>, Vec<String>, Quotes);

/// The records of the CSV `text`. Empty lines are left out and so is the line
/// that names the [`separator`].
pub fn records(text: &str, sep: char) -> impl Iterator<Item = Record> {
    let text = match separator(text) {
        Some(c) => &text["sep=".len() + c.len_utf8()..],
        None => text,
    };
    let mut chars = text.chars().peekable();
    let mut line = 1;
    std::iter::from_fn(move || {
        loop {
            // A file that others were added to has their marks inside.
            while chars.next_if_eq(&'\u{feff}').is_some() {}
            chars.peek()?;
            let start = line;
            let mut last = line;
            let (mut cells, mut cell) = (Vec::new(), String::new());
            // Whether the text is inside quotes, and whether the cell had
            // them.
            let (mut quoted, mut had, mut inside) = (false, false, false);
            while let Some(c) = chars.next() {
                last = line;
                if c == '\n' {
                    line += 1;
                }
                match c {
                    '"' if quoted && chars.peek() == Some(&'"') => {
                        chars.next();
                        cell.push('"');
                    }
                    '"' if quoted => quoted = false,
                    '"' if !had && cell.trim().is_empty() => {
                        cell.clear();
                        (quoted, had) = (true, true);
                    }
                    '\n' if !quoted => break,
                    '\r' if !quoted && chars.peek() == Some(&'\n') => {}
                    // The line end of Excel's CSV (Macintosh).
                    '\r' if !quoted => {
                        line += 1;
                        break;
                    }
                    c if c == sep && !quoted => {
                        cells.push(std::mem::take(&mut cell));
                        had = false;
                    }
                    c => {
                        inside |= had && !quoted && !c.is_whitespace();
                        cell.push(c);
                    }
                }
            }
            if cells.is_empty() && cell.trim().is_empty() && !had {
                continue;
            }
            cells.push(cell);
            // The same first line of a file that was added.
            if cells == ["sep=", ""] {
                continue;
            }
            let quotes = match (quoted, inside) {
                (true, _) => Quotes::Open,
                (false, true) => Quotes::Inside,
                (false, false) => Quotes::Good,
            };
            return Some((start..=last, cells, quotes));
        }
    })
}

/// The first few of `problems` and how many more there are.
pub fn first_few(mut problems: Vec<String>) -> Vec<String> {
    let more = problems.len().saturating_sub(SHOWN);
    problems.truncate(SHOWN);
    if more > 0 {
        let s = if more == 1 { "" } else { "s" };
        problems.push(format!("And {more} more line{s}."));
    }
    problems
}

/// `s` with one space for all that is between two words.
pub fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// What the model reads before the answer, the same with any weights.
pub fn question(asked: &[Message]) -> String {
    let read = |m: &Message| format!("{:?}\0{}\0{:?}\0", m.role, m.content, m.tool_calls);
    asked.iter().map(read).collect()
}

/// The rows of `questions` that no other row asks, whatever the case of the
/// letters and the space between the words. Only such a row can be kept back
/// for a score: of the others the model learns the answer.
pub fn asked_once(questions: impl IntoIterator<Item = impl AsRef<str>>) -> Vec<usize> {
    let keys: Vec<String> = (questions.into_iter())
        .map(|q| one_line(&nfc(q.as_ref()).to_lowercase()))
        .collect();
    let mut times: HashMap<&str, usize> = HashMap::new();
    for k in &keys {
        *times.entry(k).or_default() += 1;
    }
    (0..keys.len())
        .filter(|&i| times[&keys[i][..]] == 1)
        .collect()
}

/// `items` in a random order that is always the same, so that the same file
/// always gives the same test.
pub fn shuffled(mut items: Vec<usize>) -> Vec<usize> {
    let mut rng = Rng(0);
    for i in 0..items.len() {
        let j = i + rng.below(items.len() - i);
        items.swap(i, j);
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &str) -> Json {
        Json::parse(text.as_bytes()).unwrap()
    }

    fn chat_of(text: &str) -> String {
        from_call(&json(text)).unwrap().tojson()
    }

    /// A training conversation is not a call, even with other fields.
    #[test]
    fn a_training_conversation_is_no_call() {
        let chat = json(
            r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}"#,
        );
        assert!(!is_call(&chat));
        let with_choices = json(
            r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "choices": [{"message": {"role": "assistant", "content": "c"}}]}"#,
        );
        // Two replies to one question: the real one is not left out in silence.
        assert!(is_call(&with_choices));
        let e = from_call(&with_choices).unwrap_err();
        assert!(e.contains("ends with a message of the assistant"), "{e}");
        let other = json(
            r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "choices": ["x"], "response": "b"}"#,
        );
        assert!(!is_call(&other));
    }

    /// Columns of a table with the names of a call log are no call.
    #[test]
    fn a_table_with_the_names_of_a_call_is_no_call() {
        for row in [
            r#"{"question": "a", "choices": ["a", "b"], "answer": "a"}"#,
            r#"{"question": "a", "choices": [{"text": "a"}], "answer": "a"}"#,
            r#"{"question": "a", "choices": "a, b", "answer": "a"}"#,
            r#"{"request": "Where is my parcel?", "response": "It comes on Monday."}"#,
            r#"{"request": {"text": "a"}, "response": "b"}"#,
            r#"{"request": "{\"text\": \"a\"}", "response": "b"}"#,
        ] {
            assert!(!is_call(&json(row)), "{row}");
        }
    }

    /// Each call of a chat has the earlier turns. They are only context, so
    /// that no row teaches the answer of another one that is kept back.
    #[test]
    fn a_call_teaches_only_its_own_reply() {
        let second = r#"{"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1", "weight": 1}, {"role": "user", "content": "q2"}], "choices": [{"message": {"role": "assistant", "content": "a2"}, "finish_reason": "stop"}]}"#;
        let messages = chat(&from_call(&json(second)).unwrap()).unwrap();
        let learned = messages.iter().filter(|m| m.learned);
        let learned: Vec<&str> = learned.map(|m| m.content.as_str()).collect();
        assert!(
            learned.contains(&"a2") && !learned.contains(&"a1"),
            "{learned:?}"
        );
    }

    /// A reply that the API cut off would teach the model to stop early.
    #[test]
    fn a_cut_reply_is_refused() {
        for (why, whole) in [
            ("length", false),
            ("content_filter", false),
            ("stop", true),
            ("tool_calls", true),
        ] {
            let call = format!(
                r#"{{"messages": [{{"role": "user", "content": "a"}}], "choices": [{{"finish_reason": "{why}", "message": {{"role": "assistant", "content": "b"}}}}]}}"#
            );
            let got = from_call(&json(&call));
            assert_eq!(got.is_ok(), whole, "{why}: {got:?}");
            if let Err(e) = got {
                assert_eq!(
                    e,
                    format!("the reply is cut off (\"finish_reason\" is {why:?})")
                );
            }
        }
    }

    /// Each accepted call becomes the request messages plus the reply.
    #[test]
    fn a_call_becomes_the_conversation_that_training_reads() {
        let openai = r#"{"messages": [{"role": "user", "content": "a"}], "choices": [{"message": {"role": "assistant", "content": "b", "refusal": null}}]}"#;
        assert!(is_call(&json(openai)));
        assert_eq!(
            chat_of(openai),
            r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}"#
        );
        let nested = r#"{"request": {"messages": [{"role": "user", "content": "a"}]}, "response": {"choices": [{"message": {"content": "b"}}]}}"#;
        assert_eq!(
            chat_of(nested),
            r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}"#
        );
        let litellm = r#"{"messages": [{"role": "user", "content": "a"}], "response": {"choices": [{"message": {"role": "assistant", "content": "b"}}]}, "model": "gpt"}"#;
        assert_eq!(
            chat_of(litellm),
            r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}"#
        );
        let as_text = r#"{"messages": "[{\"role\": \"user\", \"content\": \"a\"}]", "response": "{\"choices\": [{\"message\": {\"role\": \"assistant\", \"content\": \"b\"}}]}"}"#;
        assert!(is_call(&json(as_text)));
        assert_eq!(
            chat_of(as_text),
            r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}"#
        );
    }

    /// A reply that only calls tools often has `"content": null`.
    #[test]
    fn a_tool_call_with_null_content_is_kept() {
        let call = r#"{"messages": [{"role": "user", "content": "a"}], "tools": [{"type": "function"}], "choices": [{"message": {"role": "assistant", "content": null, "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{}"}}]}}]}"#;
        let got = from_call(&json(call)).unwrap();
        let written = got.tojson();
        assert!(!written.contains("null"), "{written}");
        assert!(written.contains("tool_calls"), "{written}");
        let messages = chat(&got).unwrap();
        assert_eq!(messages.last().unwrap().tool_calls.len(), 1);
        assert!(messages.last().unwrap().content.is_empty());
    }

    /// A later turn of a tool log keeps an earlier call with `"content": null`.
    #[test]
    fn a_request_with_an_earlier_tool_call_is_kept() {
        let call = r#"{"messages": [{"role": "user", "content": "a", "name": "n"}, {"role": "assistant", "content": null, "refusal": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "c1", "name": "f", "content": "ok"}], "tools": [{"type": "function"}], "choices": [{"message": {"role": "assistant", "content": "b"}}]}"#;
        let got = from_call(&json(call)).unwrap();
        let written = got.tojson();
        assert!(!written.contains("null"), "{written}");
        assert!(!written.contains("refusal"), "{written}");
        assert!(!written.contains(r#""name": "n""#), "{written}");
        assert!(written.contains("tool_calls"), "{written}");
        assert!(written.contains("tool_call_id"), "{written}");
        let messages = chat(&got).unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[1].tool_calls.len(), 1);
        assert!(messages[1].content.is_empty());
        assert_eq!(messages[2].content, "ok");
        assert_eq!(messages[3].content, "b");
    }

    /// A call with no reply names the field.
    #[test]
    fn a_call_with_no_reply_names_the_field() {
        let empty = json(r#"{"messages": [{"role": "user", "content": "a"}], "choices": []}"#);
        assert_eq!(from_call(&empty).unwrap_err(), "\"choices\" is empty");
        let none = json(
            r#"{"request": {"messages": [{"role": "user", "content": "a"}]}, "response": {}}"#,
        );
        assert_eq!(
            from_call(&none).unwrap_err(),
            "\"response\" has no list called \"choices\""
        );
        let only_choices =
            json(r#"{"choices": [{"message": {"role": "assistant", "content": "b"}}]}"#);
        assert!(is_call(&only_choices));
        assert_eq!(
            from_call(&only_choices).unwrap_err(),
            "there is no list called \"messages\""
        );
    }
}
