//! The examples that `frugl app` trains on: reading the user's file,
//! saying in plain words what is wrong with it, and keeping some aside.

use frugl_train::json::{Json, quote};
use frugl_train::{Message, Rng, Role, message_of, tools_of};
use std::collections::{HashMap, HashSet};

/// The fewest examples to train on.
const FEWEST: usize = 10;

/// The most problems of a file that are listed.
const SHOWN: usize = 5;

/// The most examples kept aside.
const MOST_KEPT: usize = 50;

/// Conversations from the user's file, ready to train on.
#[derive(Debug)]
pub struct Examples {
    /// The file's name, only to show it.
    pub name: String,
    /// The JSONL lines to train on and those kept aside as a test.
    pub train: Vec<String>,
    pub kept: Vec<String>,
    /// The last question and the answer of the first few examples.
    pub preview: Vec<(String, String)>,
    /// The examples that are in the file more than once.
    pub repeated: usize,
    /// The system message, if every example has the same one. The model
    /// answers best when it gets that message later too.
    pub system: Option<String>,
}

/// An example of the file.
struct Row {
    json: String,
    messages: Vec<Message>,
}

/// Reads the user's file `bytes`: a conversation a line in OpenAI's chat
/// format, or a table (CSV) with a question and an answer in each row. On
/// failure says what is wrong, a sentence or two for each problem.
pub fn read(name: &str, bytes: &[u8]) -> Result<Examples, Vec<String>> {
    let one = |s: &str| vec![s.to_string()];
    // Excel writes a mark at the start of a UTF-8 file.
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    if bytes.starts_with(b"PK\x03\x04") {
        return Err(one(
            "This looks like an Excel or Word file. In Excel or Numbers save the table as CSV \
             and drop that file here.",
        ));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| {
        let line = bytes[..e.valid_up_to()].split(|&b| b == b'\n').count();
        one(&format!(
            "Line {line} has a character that frugl cannot read. Save the file as UTF-8 text."
        ))
    })?;
    let rows = match text.trim_start().chars().next() {
        None => return Err(one("The file is empty.")),
        Some('[') => {
            return Err(one(
                "The file is one JSON list. frugl reads one conversation on each line (JSONL).",
            ));
        }
        Some('{') => chats(text),
        Some(_) => table(text),
    };
    split(name, rows?)
}

/// The conversations of a JSONL file.
fn chats(text: &str) -> Result<Vec<Row>, Vec<String>> {
    let (mut rows, mut problems) = (Vec::new(), Vec::new());
    for (i, json) in text.lines().enumerate() {
        let line = i + 1;
        let json = json.trim();
        if json.is_empty() {
            continue;
        }
        match chat(json) {
            Ok(messages) => rows.push(Row {
                json: json.to_string(),
                messages,
            }),
            Err(e) => problems.push(format!("Line {line}: {e}.")),
        }
    }
    sorted_out(rows, problems)
}

/// The messages of the JSON object `json`.
fn chat(json: &str) -> Result<Vec<Message>, String> {
    let value = Json::parse(json.as_bytes())
        .map_err(|e| format!("this is not one whole JSON object ({e})"))?;
    let Some(Json::Arr(list)) = value.get("messages") else {
        return Err("there is no list called \"messages\"".into());
    };
    let plain = |e: String| e.replace('`', "\"");
    let messages = (list.iter().enumerate())
        .map(|(i, m)| message_of(m).map_err(|e| format!("message {}: {}", i + 1, plain(e))))
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(tools) = value.get("tools") {
        tools_of(tools).map_err(plain)?;
    }
    match messages.last() {
        Some(m) if m.role == Role::Assistant => Ok(messages),
        _ => Err("the last message must be an answer, with the role \"assistant\"".into()),
    }
}

/// The rows of a CSV file with two columns.
fn table(text: &str) -> Result<Vec<Row>, Vec<String>> {
    // Excel writes semicolons in countries where a comma is in numbers.
    let first = |sep| records(text, sep).next().is_some_and(|r| r.1.len() == 2);
    let sep = [',', ';', '\t'].into_iter().find(|&s| first(s));
    let sep = sep.unwrap_or(',');
    let (mut rows, mut problems) = (Vec::new(), Vec::new());
    for (i, (line, cells, open)) in records(text, sep).enumerate() {
        let say = |what: &str| format!("Line {line}: {what}.");
        if open {
            problems.push(say(
                "a quoted text starts here and never ends. Add the missing \" at its end",
            ));
            continue;
        }
        let [question, answer] = &cells[..] else {
            problems.push(say(&match cells.len() {
                1 => "there is only one column. frugl needs a question and an answer".into(),
                n => format!(
                    "there are {n} columns and frugl needs two, a question and an answer. Put \
                     double quotes around a text that has a comma in it"
                ),
            }));
            continue;
        };
        if i == 0 && is_header(question, answer) {
            continue;
        }
        match (question.trim(), answer.trim()) {
            ("", _) => problems.push(say("the question is empty")),
            (_, "") => problems.push(say("the answer is empty")),
            (q, a) => rows.push(Row {
                json: format!(
                    r#"{{"messages": [{{"role": "user", "content": {}}}, {{"role": "assistant", "content": {}}}]}}"#,
                    quote(q),
                    quote(a)
                ),
                messages: vec![Message::new(Role::User, q), Message::new(Role::Assistant, a)],
            }),
        }
    }
    sorted_out(rows, problems)
}

/// Whether the first row of a table names its columns.
fn is_header(a: &str, b: &str) -> bool {
    const NAMES: [(&str, &str); 7] = [
        ("question", "answer"),
        ("prompt", "response"),
        ("prompt", "completion"),
        ("input", "output"),
        ("instruction", "output"),
        ("user", "assistant"),
        ("text", "label"),
    ];
    let same = |x: &str, y: &str| x.trim().eq_ignore_ascii_case(y);
    NAMES.iter().any(|n| same(a, n.0) && same(b, n.1))
}

/// The records of the CSV `text`: the line each starts on, its cells, and
/// whether it ends inside quotes. Empty lines are left out.
fn records(text: &str, sep: char) -> impl Iterator<Item = (usize, Vec<String>, bool)> {
    let mut chars = text.chars().peekable();
    let mut line = 1;
    std::iter::from_fn(move || {
        loop {
            chars.peek()?;
            let start = line;
            let (mut cells, mut cell) = (Vec::new(), String::new());
            // Whether the text is inside quotes, and whether the cell had
            // them.
            let (mut quoted, mut had) = (false, false);
            while let Some(c) = chars.next() {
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
                    c if c == sep && !quoted => {
                        cells.push(std::mem::take(&mut cell));
                        had = false;
                    }
                    c => cell.push(c),
                }
            }
            if cells.is_empty() && cell.trim().is_empty() && !had {
                continue;
            }
            cells.push(cell);
            return Some((start, cells, quoted));
        }
    })
}

/// The rows if there are no problems, or else the first few problems.
fn sorted_out(rows: Vec<Row>, mut problems: Vec<String>) -> Result<Vec<Row>, Vec<String>> {
    if problems.is_empty() {
        return Ok(rows);
    }
    let more = problems.len().saturating_sub(SHOWN);
    problems.truncate(SHOWN);
    if more > 0 {
        let s = if more == 1 { "" } else { "s" };
        problems.push(format!("And {more} more line{s}."));
    }
    Err(problems)
}

/// Leaves out repeated rows and keeps some aside as a test. A question
/// that comes with several answers is never in the test, as the model
/// learns from the others.
fn split(name: &str, mut rows: Vec<Row>) -> Result<Examples, Vec<String>> {
    let all = rows.len();
    let mut seen = HashSet::new();
    rows.retain(|r| seen.insert(format!("{:?}", r.messages)));
    if rows.len() < FEWEST {
        return Err(vec![format!(
            "There are {} different examples. frugl needs at least {FEWEST} and a few hundred \
             work better.",
            rows.len()
        )]);
    }
    let asked = |r: &Row| format!("{:?}", &r.messages[..r.messages.len() - 1]);
    let mut times: HashMap<String, usize> = HashMap::new();
    for r in &rows {
        *times.entry(asked(r)).or_default() += 1;
    }
    let mut once: Vec<usize> = (0..rows.len())
        .filter(|&i| times[&asked(&rows[i])] == 1)
        .collect();
    let keep = (rows.len() / 8).clamp(2, MOST_KEPT);
    if once.len() < keep {
        return Err(vec![
            "Most questions are the same. frugl needs different questions so that it can keep \
             some aside as a test."
                .into(),
        ]);
    }
    // The same file always gives the same test.
    let mut rng = Rng(0);
    for i in 0..keep {
        let j = i + rng.below(once.len() - i);
        once.swap(i, j);
    }
    let test: HashSet<usize> = once[..keep].iter().copied().collect();
    let preview = (rows.iter().take(3))
        .map(|r| {
            let last = |role| {
                let m = r.messages.iter().rev().find(|m| m.role == role);
                m.map_or(String::new(), |m| m.content.clone())
            };
            (last(Role::User), last(Role::Assistant))
        })
        .collect();
    let repeated = all - rows.len();
    let system = |r: &Row| {
        let first = r.messages.first().filter(|m| m.role == Role::System)?;
        Some(first.content.clone())
    };
    let system = system(&rows[0]).filter(|s| rows.iter().all(|r| system(r).as_ref() == Some(s)));
    let (mut train, mut kept) = (Vec::new(), Vec::new());
    for (i, r) in rows.into_iter().enumerate() {
        match test.contains(&i) {
            true => kept.push(r.json),
            false => train.push(r.json),
        }
    }
    Ok(Examples {
        name: name.to_string(),
        train,
        kept,
        preview,
        repeated,
        system,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn problems(text: &str) -> Vec<String> {
        read("f", text.as_bytes()).unwrap_err()
    }

    /// A table with `n` good rows after `head`.
    fn csv(head: &str, n: usize) -> String {
        let rows: String = (0..n).map(|i| format!("q{i},a{i}\n")).collect();
        format!("{head}{rows}")
    }

    #[test]
    fn reads_a_table() {
        let text = csv(
            "Question, Answer\r\n\"one, \"\"two\"\"\nthree\",\"a\"\r\n\r\n",
            15,
        );
        let e = read("f.csv", text.as_bytes()).unwrap();
        assert_eq!((e.train.len(), e.kept.len(), e.repeated), (14, 2, 0));
        assert_eq!(e.preview[0], ("one, \"two\"\nthree".into(), "a".into()));
        assert_eq!(e.preview[1], ("q0".into(), "a0".into()));
        // What it writes is what frugl train reads.
        for line in e.train.iter().chain(&e.kept) {
            assert_eq!(frugl_train::parse_chats(line.as_bytes()).unwrap().len(), 1);
        }
        // Other separators, a mark at the start and no names of columns.
        for sep in [";", "\t"] {
            let text = format!("\u{feff}{}", csv("", 12).replace(',', sep));
            let e = read("f", text.as_bytes()).unwrap();
            assert_eq!(e.train.len() + e.kept.len(), 12);
            assert_eq!(e.preview[0], ("q0".into(), "a0".into()));
        }
    }

    #[test]
    fn says_what_is_wrong_and_on_which_line() {
        assert_eq!(problems(" \n"), ["The file is empty."]);
        assert!(problems("[{}]")[0].contains("one JSON list"));
        assert!(read("f", b"PK\x03\x04..").unwrap_err()[0].contains("save the table as CSV"));
        let e = read("f", b"a,b\nc,\xff\n").unwrap_err();
        assert!(e[0].starts_with("Line 2 has a character"), "{e:?}");
        let text = csv("", 12) + "only one\na,b,c\n,x\ny, \n\n\"open,z\n";
        assert_eq!(
            problems(&text),
            [
                "Line 13: there is only one column. frugl needs a question and an answer.",
                "Line 14: there are 3 columns and frugl needs two, a question and an answer. Put \
                 double quotes around a text that has a comma in it.",
                "Line 15: the question is empty.",
                "Line 16: the answer is empty.",
                "Line 18: a quoted text starts here and never ends. Add the missing \" at its end.",
            ]
        );
        assert_eq!(
            problems(&"x\n".repeat(7)).last().unwrap(),
            "And 2 more lines."
        );
        let chat = |m: &str| format!("{{\"messages\": [{m}]}}\n");
        let (user, reply) = (
            r#"{"role": "user", "content": "q"}"#,
            r#"{"role": "assistant", "content": "a"}"#,
        );
        let text = [
            chat(&format!("{user}, {reply}")),
            "\n{\"messages\": [\n".into(),
            "{\"text\": 1}\n".into(),
            chat(user),
            chat(&format!("{reply}, {user}")),
            chat(r#"{"role": "bot", "content": "a"}"#),
        ];
        let p = problems(&text.concat());
        assert!(
            p[0].starts_with("Line 3: this is not one whole JSON"),
            "{p:?}"
        );
        assert_eq!(
            p[1..],
            [
                "Line 4: there is no list called \"messages\".",
                "Line 5: the last message must be an answer, with the role \"assistant\".",
                "Line 6: the last message must be an answer, with the role \"assistant\".",
                "Line 7: message 1: the role \"bot\" is not system, user, assistant or tool.",
            ]
        );
        let few = problems(&csv("", 4).repeat(5));
        assert!(
            few[0].starts_with("There are 4 different examples."),
            "{few:?}"
        );
        let same: String = (0..20).map(|i| format!("q,a{i}\n")).collect();
        assert!(problems(&same)[0].starts_with("Most questions are the same."));
    }

    /// The test is not in the training, and the same file gives the same
    /// test.
    #[test]
    fn keeps_a_test_aside() {
        let text = csv("", 400) + "q1,other\nq1,another\nq2,a2\n";
        let e = read("f", text.as_bytes()).unwrap();
        assert_eq!(
            (e.train.len(), e.kept.len(), e.repeated),
            (352, MOST_KEPT, 1)
        );
        let question = |l: &String| {
            let c = frugl_train::parse_chats(l.as_bytes()).unwrap();
            c[0].messages[0].content.clone()
        };
        let train: HashSet<String> = e.train.iter().map(question).collect();
        assert!(e.kept.iter().all(|l| !train.contains(&question(l))));
        assert_eq!(read("f", text.as_bytes()).unwrap().kept, e.kept);
    }

    #[test]
    fn the_examples_of_the_page_are_good() {
        let own = |id| super::super::own_example(id).unwrap();
        let e = own("pirates");
        assert_eq!((e.train.len() + e.kept.len(), e.repeated), (247, 0));
        assert_eq!(e.system, None);
        let e = own("requests");
        assert_eq!((e.train.len() + e.kept.len(), e.repeated), (254, 0));
        assert!(e.system.unwrap().starts_with("Sort the request."));
    }

    /// Only a system message that all examples have is that of the model.
    #[test]
    fn the_system_message_is_the_same_in_all() {
        let file = |system: &dyn Fn(usize) -> &'static str| {
            let chat = |i| {
                format!(
                    r#"{{"messages": [{{"role": "system", "content": "{}"}}, {{"role": "user", "content": "q{i}"}}, {{"role": "assistant", "content": "a"}}]}}"#,
                    system(i)
                )
            };
            let text: Vec<String> = (0..12).map(chat).collect();
            read("f", text.join("\n").as_bytes()).unwrap().system
        };
        assert_eq!(file(&|_| "Be short."), Some("Be short.".into()));
        assert_eq!(
            file(&|i| if i == 7 { "Be long." } else { "Be short." }),
            None
        );
        assert_eq!(read("f", csv("", 12).as_bytes()).unwrap().system, None);
    }
}
