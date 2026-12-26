//! The examples that `frugl app` trains on: reading the user's file,
//! saying in plain words what is wrong with it, and keeping some aside.

use crate::datafile::{
    self, FEWEST, INSIDE, LABELS, NotText, Quotes, TEXTS, chat, chat_line, first_few, names_again,
    object, records,
};
use frugl_train::{Conversation, Message, Role, last_learned};
use std::collections::HashSet;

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
    line: usize,
    json: String,
    messages: Vec<Message>,
    /// The tools that the model may call.
    offered: String,
}

/// Reads the user's file `bytes`: a conversation a line in OpenAI's chat
/// format, or a table (CSV) with a question and an answer in each row. On
/// failure says what is wrong, a sentence or two for each problem.
pub fn read(name: &str, bytes: &[u8]) -> Result<Examples, Vec<String>> {
    let one = |s: &str| vec![s.to_string()];
    let text = datafile::text(bytes).map_err(|e| {
        one(&match e {
            NotText::Office => "This looks like an Excel or Word file. In Excel or Numbers save \
                                the table as CSV and drop that file here."
                .into(),
            NotText::Utf16(_) => {
                "This file is in UTF-16, which Excel calls Unicode Text. Save it as \
                               CSV UTF-8 and drop that file here."
                    .into()
            }
            NotText::Line(line) => format!(
                "Line {line} has a character that frugl cannot read. Save the file as UTF-8 text."
            ),
        })
    })?;
    let rows = match text.trim_start().chars().next() {
        None => return Err(one("The file is empty.")),
        Some('[') => {
            return Err(one(
                "The file is one JSON list. frugl reads one conversation on each line (JSONL).",
            ));
        }
        Some('{') => chats(text),
        Some(_) => table(text).map(|t| t.0),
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
        match object(json).and_then(|v| Ok((chat(&v)?, datafile::offered(&v)))) {
            Ok((messages, offered)) => rows.push(Row {
                line,
                json: json.to_string(),
                messages,
                offered,
            }),
            Err(e) => problems.push(format!("Line {line}: {e}.")),
        }
    }
    sorted_out(rows, problems)
}

/// The rows of a CSV file with two columns and whether its first line names
/// them.
fn table(text: &str) -> Result<(Vec<Row>, bool), Vec<String>> {
    // Excel writes semicolons in countries where a comma is in numbers. The
    // separator cuts every row in two, or else the first one, if the file does
    // not name it.
    let two = |sep: char| records(text, sep).map(|r| r.1.len() == 2);
    let seps = [',', ';', '\t'];
    let every = seps.into_iter().find(|&s| two(s).all(|b| b));
    let sep = every.or_else(|| seps.into_iter().find(|&s| two(s).next() == Some(true)));
    let sep = datafile::separator(text).or(sep).unwrap_or(',');
    let (mut rows, mut problems) = (Vec::new(), Vec::new());
    // The names of the columns, if the first line has them.
    let mut names = None;
    let mut swapped = false;
    for (i, (lines, cells, quotes)) in records(text, sep).enumerate() {
        let line = *lines.start();
        let say = |what: &str| format!("Line {line}: {what}.");
        let wrong = match quotes {
            Quotes::Good => None,
            Quotes::Open => {
                Some("a quoted text starts here and never ends. Add the missing \" at its end")
            }
            Quotes::Inside => Some(INSIDE),
        };
        if let Some(what) = wrong {
            problems.push(say(what));
            continue;
        }
        let [question, answer] = &cells[..] else {
            problems.push(say(&match cells.len() {
                1 => "there is only one column. frugl needs a question and an answer".into(),
                n => format!(
                    "there are {n} columns and frugl needs two, a question and an answer. Put \
                     double quotes around a text that has {} in it",
                    datafile::called(sep)
                ),
            }));
            continue;
        };
        if i == 0 {
            swapped = is_header(answer, question);
            if swapped || is_header(question, answer) {
                names = Some(cells);
                continue;
            }
        }
        if let Some(what) = names.as_ref().and_then(|n| names_again(n, &cells)) {
            problems.push(say(what));
            continue;
        }
        let (question, answer) = match swapped {
            true => (answer, question),
            false => (question, answer),
        };
        match (question.trim(), answer.trim()) {
            ("", _) => problems.push(say("the question is empty")),
            (_, "") => problems.push(say("the answer is empty")),
            (q, a) => rows.push(Row {
                line,
                json: chat_line(None, q, a),
                messages: vec![
                    Message::new(Role::User, q),
                    Message::new(Role::Assistant, a),
                ],
                offered: String::new(),
            }),
        }
    }
    Ok((sorted_out(rows, problems)?, names.is_some()))
}

/// The rows of the CSV file `text` as conversations that start with the
/// system message `system`, and whether the first line names the columns.
/// Otherwise it is a row as well, since a name that frugl does not know looks
/// like a question.
pub fn asked(text: &str, system: Option<&str>) -> Result<(Vec<Conversation>, bool), Vec<String>> {
    let system = system.map(|s| Message::new(Role::System, s));
    let row = |r: Row| Conversation {
        line: r.line,
        messages: system.iter().cloned().chain(r.messages).collect(),
        tools: Vec::new(),
    };
    let (rows, named) = table(text)?;
    let rows: Vec<Conversation> = rows.into_iter().map(row).collect();
    match rows.is_empty() {
        true => Err(vec!["no row has a question and its answer".into()]),
        false => Ok((rows, named)),
    }
}

/// Whether `a` and `b` name the column with the question and the one with
/// the answer.
fn is_header(a: &str, b: &str) -> bool {
    let among = |x: &str, list: &[&str]| list.iter().any(|n| x.trim().eq_ignore_ascii_case(n));
    among(a, &TEXTS) && among(b, &LABELS)
}

/// The rows if there are no problems, or else the first few problems.
fn sorted_out(rows: Vec<Row>, problems: Vec<String>) -> Result<Vec<Row>, Vec<String>> {
    match problems.is_empty() {
        true => Ok(rows),
        false => Err(first_few(problems)),
    }
}

/// Leaves out repeated rows and keeps some aside as a test. A question
/// that comes with several answers is never in the test, as the model
/// learns from the others.
fn split(name: &str, mut rows: Vec<Row>) -> Result<Examples, Vec<String>> {
    let all = rows.len();
    let mut seen = HashSet::new();
    rows.retain(|r| seen.insert(format!("{:?}", (&r.messages, &r.offered))));
    if rows.len() < FEWEST {
        return Err(vec![format!(
            "There are {} different examples. frugl needs at least {FEWEST} and a few hundred \
             work better.",
            rows.len()
        )]);
    }
    let asked = |r: &Row| {
        let asked = last_learned(&r.messages).map_or(&[][..], |(_, asked)| asked);
        datafile::question(asked)
    };
    let once = datafile::asked_once(rows.iter().map(asked));
    let keep = (rows.len() / 8).clamp(2, MOST_KEPT);
    if once.len() < keep {
        return Err(vec![
            "Most questions are the same. Capital letters and spaces make no difference. frugl \
             needs different questions so that it can keep some aside as a test."
                .into(),
        ]);
    }
    let once = datafile::shuffled(once);
    let test: HashSet<usize> = once[..keep].iter().copied().collect();
    let preview = (rows.iter().take(3))
        .map(|r| {
            let Some((answer, asked)) = last_learned(&r.messages) else {
                return Default::default();
            };
            let question = asked.iter().rev().find(|m| m.role == Role::User);
            let question = question.map_or(String::new(), |m| m.content.clone());
            (question, answer.content.clone())
        })
        .collect();
    let repeated = all - rows.len();
    let system = datafile::shared_system(rows.iter().map(|r| &r.messages[..]));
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

    /// The model reads the tools, so rows that differ in them are not the same.
    #[test]
    fn rows_that_differ_only_in_their_tools_stay() {
        let row = |question: &str, tools: &str| {
            format!(
                r#"{{"messages": [{{"role": "user", "content": "{question}"}}, {{"role": "assistant", "content": "a"}}], "tools": [{tools}]}}"#
            ) + "\n"
        };
        let (f, g) = (r#"{"name": "f"}"#, r#"{"name": "g"}"#);
        let others: String = (0..12).map(|i| row(&format!("q{i}"), "")).collect();
        let none = row("q", "").replace(r#", "tools": []"#, "");
        let text = [
            others,
            none,
            row("q", f),
            row("q", g),
            row("q", ""),
            row("q", f),
        ]
        .concat();
        let e = read("f", text.as_bytes()).unwrap();
        assert_eq!((e.train.len() + e.kept.len(), e.repeated), (15, 2));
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
        // A quote inside a cell is a part of its text.
        let text = csv("She said \"hi\" to me,greeting\n", 12);
        let e = read("f.csv", text.as_bytes()).unwrap();
        assert_eq!(e.preview[0].0, "She said \"hi\" to me");
        // Other separators, a mark at the start and no names of columns.
        for sep in [";", "\t"] {
            let text = format!("\u{feff}{}", csv("", 12).replace(',', sep));
            let e = read("f", text.as_bytes()).unwrap();
            assert_eq!(e.train.len() + e.kept.len(), 12);
            assert_eq!(e.preview[0], ("q0".into(), "a0".into()));
        }
        // Excel's line that names the separator, and the line ends of its CSV
        // (Macintosh).
        for end in ["\n", "\r\n", "\r"] {
            let text = format!("sep=;\n{}", csv("question,answer\n", 12).replace(',', ";"));
            let e = read("f", text.replace('\n', end).as_bytes()).unwrap();
            assert_eq!(e.train.len() + e.kept.len(), 12, "{end:?}");
            assert_eq!(e.preview[0], ("q0".into(), "a0".into()));
            let e = read("f", format!("{text};x\n").replace('\n', end).as_bytes()).unwrap_err();
            assert_eq!(e, ["Line 15: the question is empty."], "{end:?}");
        }
        // The separator is the one that the line names, also when a comma
        // would cut every row in two as well.
        for sep in [";", "|"] {
            let rows = csv("question, short;answer\n", 12).replace(",a", ", please;a");
            let text = format!("sep={sep}\n{}", rows.replace(';', sep));
            let e = read("f", text.as_bytes()).unwrap();
            assert_eq!(e.preview[1], ("q0, please".into(), "a0".into()), "{sep}");
        }
    }

    /// The names of the columns are no example, also with the answer first.
    /// A comma in a text does not end its cell in a file with semicolons.
    #[test]
    fn reads_a_table_of_any_shape() {
        for head in ["question,response", "Question,Category", "message,label"] {
            let e = read("f", csv(&format!("{head}\n"), 12).as_bytes()).unwrap();
            assert_eq!(e.train.len() + e.kept.len(), 12, "{head}");
        }
        let e = read("f", csv("answer,question\n", 12).as_bytes()).unwrap();
        assert_eq!(e.preview[0], ("a0".into(), "q0".into()));
        for sep in [";", "\t"] {
            let row = |i: usize| match i % 5 {
                0 => format!("q{i}, please{sep}a{i}\n"),
                _ => format!("q{i}{sep}a{i}\n"),
            };
            let text: String = (0..12).map(row).collect();
            let e = read("f", text.as_bytes()).unwrap();
            assert_eq!(e.train.len() + e.kept.len(), 12);
            assert_eq!(e.preview[0], ("q0, please".into(), "a0".into()));
        }
        // Nor does a semicolon in a file with commas.
        let row = |i| format!("Hello {i}; where is it,delivery\n");
        let text: String = (0..12).map(row).collect();
        let e = read("f", text.as_bytes()).unwrap();
        let first = ("Hello 0; where is it".into(), "delivery".into());
        assert_eq!(e.preview[0], first);
        // Nor do the lines of a quoted answer count as rows.
        let row = |i| format!("q{i},\"a {{\n\tb;\n\tc;\n\td;\n}}\"\n");
        let text: String = (0..12).map(row).collect();
        let e = read("f", text.as_bytes()).unwrap();
        assert_eq!(
            e.preview[0],
            ("q0".into(), "a {\n\tb;\n\tc;\n\td;\n}".into())
        );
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

    /// The quotes of other programs would end a text early or join two rows,
    /// so they are a problem of their line.
    #[test]
    fn a_quote_that_is_not_written_twice_is_a_problem() {
        for row in [
            r#""say \"hi\" now",a"#,
            r#""Hello" she said,a"#,
            "\"open,a\n\"next,b",
            "\"ends in \\\"\",a\n\"x\",b",
        ] {
            let text = csv("question,answer\n", 12) + row + "\nq,last\n";
            let p = problems(&text);
            assert!(
                p[0].starts_with("Line 14: a quoted text ends and more"),
                "{row}: {p:?}"
            );
        }
        // One that never ends takes the rest of the file with it.
        let p = problems(&(csv("question,answer\n", 12) + "\"Hello\" she said,\"a\nq,b\n"));
        assert!(
            p[0].starts_with("Line 14: a quoted text starts here and never"),
            "{p:?}"
        );
        // A quoted path may end in a backslash, and space around it is fine.
        let text = csv("\"in C:\\\" ,a\n \"b\"\"c\" , \"d\"\n", 12);
        let e = read("f", text.as_bytes()).unwrap();
        assert_eq!(e.preview[0], ("in C:\\".into(), "a".into()));
        assert_eq!(e.preview[1], ("b\"c".into(), "d".into()));
    }

    /// An empty answer teaches the model to say nothing, as in a table. An
    /// empty system message or result of a tool says nothing wrong.
    #[test]
    fn a_conversation_without_a_question_or_an_answer_is_a_problem() {
        let chat = |q: &str, a: &str| chat_line(Some(""), q, a) + "\n";
        let good: String = (0..12).map(|i| chat(&format!("q{i}"), "a")).collect();
        assert!(read("f", good.as_bytes()).is_ok());
        // One that is only context is not learned.
        let context = r#"{"messages": [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "weight": 0}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"}]}"#;
        assert!(
            read(
                "f",
                (good.clone() + &context.replace('\n', "") + "\n").as_bytes()
            )
            .is_ok()
        );
        let p = problems(&(good + &chat("q", " ") + &chat("", "a")));
        assert_eq!(
            p,
            [
                "Line 13: the answer is empty.",
                "Line 14: a message of the user is empty."
            ]
        );
    }

    /// `cat a.csv b.csv` leaves the names of the columns and the mark of the
    /// second file between the rows.
    #[test]
    fn files_joined_into_one_name_their_columns_once() {
        let text = csv("question,answer\n", 12);
        let p = problems(&format!("{text}\u{feff}{text}"));
        assert_eq!(p, [format!("Line 14: {}.", datafile::AGAIN)]);
        // Its names may have other capitals or another order, and a line that
        // names the separator is no row.
        let two = |second: &str| problems(&format!("{text}{second}"));
        let p = two("Question, Answer\nq,a\n");
        assert_eq!(p, [format!("Line 14: {}.", datafile::AGAIN)]);
        let p = two("answer,question\na,q\n");
        assert_eq!(p, [format!("Line 14: {}.", datafile::ORDER)]);
        let sep = format!("sep=,\n{}", csv("", 12));
        let e = read("f", format!("{sep}{sep}").as_bytes()).unwrap();
        assert_eq!(e.repeated, 12);
        let more = "\u{feff}\"x, y\",b\n";
        let e = read("f", format!("{more}{more}{}", csv("", 12)).as_bytes()).unwrap();
        assert_eq!((&e.preview[0].0[..], e.repeated), ("x, y", 1));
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
        // A question in other letters or with more space is the same question.
        let upper: String = (0..200)
            .map(|i| match i % 2 {
                0 => format!("Q{i},b{i}\n"),
                _ => format!("\"q{i}\n\",b{i}\n"),
            })
            .collect();
        let e = read("f", (csv("", 400) + &upper).as_bytes()).unwrap();
        let same = |l: &String| question(l).trim().to_lowercase();
        let train: HashSet<String> = e.train.iter().map(same).collect();
        let kept: Vec<String> = e.kept.iter().map(same).collect();
        assert_eq!(kept.len(), MOST_KEPT);
        assert!(kept.iter().all(|q| !train.contains(q)), "{kept:?}");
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

    /// An answer of weight 0 is neither shown nor what an example teaches.
    #[test]
    fn an_answer_of_weight_0_is_only_context() {
        let chat = |i: usize, first: u8, last: u8| {
            format!(
                r#"{{"messages": [{{"role": "user", "content": "q{i}"}}, {{"role": "assistant", "content": "a{i}", "weight": {first}}}, {{"role": "user", "content": "more"}}, {{"role": "assistant", "content": "b{i}", "weight": {last}}}]}}"#
            )
        };
        let text: Vec<String> = (0..12).map(|i| chat(i, 1, (i % 2) as u8)).collect();
        let e = read("f", text.join("\n").as_bytes()).unwrap();
        assert_eq!(e.preview[0], ("q0".into(), "a0".into()));
        assert_eq!(e.preview[1], ("more".into(), "b1".into()));
        assert_eq!(
            problems(&chat(0, 0, 0)),
            [
                "Line 1: every reply has \"weight\" 0, so there is nothing to learn. Give the \
                 reply to learn \"weight\" 1 or leave this conversation out."
            ]
        );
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
