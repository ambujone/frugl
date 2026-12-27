//! What `frugl app` and `frugl new --job` share to read a person's file of
//! examples: a conversation or another JSON object on each line, or a table
//! (CSV).

use frugl_train::json::{Json, quote};
use frugl_train::{
    ALL_CONTEXT, Message, PREFERENCE, Rng, Role, last_learned, message_of, tools_of, utf16,
};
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
        .map(|q| one_line(&q.as_ref().to_lowercase()))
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
