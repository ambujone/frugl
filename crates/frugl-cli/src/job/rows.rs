//! Reading a person's file of examples into rows with a question and its
//! answer, whatever its format, and noting the lines with a problem.

use super::{Job, Options, file_arg, free, rows_on};
use crate::datafile::{
    self, INSIDE, LABELS, TEXTS, chat, chat_line, object, one_line, picture_line, shared_system,
};
use crate::decided;
use crate::folder::Columns;
use crate::table::{self, Bad, Over, Stop};
use crate::xlsx::Sheet;
use frugl_train::json::{Json, quote};
use frugl_train::{Message, Role, SEPARATORS, last_learned, nfc, other_format};
use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

/// The most characters of a column's name.
const NAME: usize = 60;

/// The most different values of a column that sorts the texts and is a field
/// without being in them.
const KINDS: usize = 20;

/// A row of the file.
#[derive(Default)]
pub struct Row {
    /// The line of the file that it starts on.
    pub line: usize,
    /// Empty for a conversation of several turns.
    pub question: String,
    pub answer: String,
    /// What the model reads before the answer. Rows with the same key ask
    /// the same.
    pub key: String,
    /// The line itself if it is a conversation to learn as it is.
    pub chat: Option<String>,
    /// Whether it has tools, their calls or their results, which only some
    /// models read.
    pub tools: bool,
    /// The tools that the model may call. Rows that differ in them ask the
    /// same, but the model learns from each.
    pub offered: String,
    /// The tokens of the picture that the question names, if it is one.
    pub picture: usize,
}

impl Row {
    pub fn new(line: usize, question: String, answer: String) -> Row {
        Row {
            line,
            key: one_line(&nfc(&question)),
            question,
            answer,
            ..Row::default()
        }
    }

    /// The line of the row in a file of conversations. `task` says what to do:
    /// with a picture the user does, and the system message with a text.
    pub fn line_of(&self, task: Option<&str>) -> String {
        match &self.chat {
            Some(json) => json.clone(),
            None if self.picture > 0 => picture_line(
                &format!("{}/{}", super::PICTURES, self.question),
                task.unwrap_or_default(),
                &self.answer,
            ),
            None => chat_line(task, &self.question, &self.answer),
        }
    }
}

/// What the file has.
#[derive(Default)]
pub struct Found {
    pub rows: Vec<Row>,
    pub bad: Vec<Bad>,
    pub over: Over,
    /// Where the questions and the answers are, to show it.
    pub from: String,
    /// The system message that all conversations of the file share.
    pub system: Option<String>,
    /// The names of the fields for [`Job::Fields`].
    pub fields: Vec<String>,
    /// Whether the file has columns that the job does not read.
    pub others: bool,
    /// Whether the questions are the names of picture files.
    pub pictures: bool,
    /// Whether each text was in a file of its own.
    pub files: bool,
    /// The columns of a table with texts in it.
    pub columns: Option<Columns>,
}

/// Named columns and the rows with a value for each.
#[derive(Default)]
struct Table {
    names: Vec<String>,
    rows: Vec<(usize, Vec<Json>)>,
    /// What is between two columns, or nothing for JSON.
    sep: Option<char>,
    /// Whether the first line names `sep` and the second one the columns.
    says_sep: bool,
    over: Over,
    /// The sheet of an Excel file and how many more it has.
    sheet: Option<(String, usize)>,
    /// The line with the names if something else is above it.
    names_at: Option<usize>,
    /// The formulas of an Excel file that have no result.
    open: Vec<(usize, usize)>,
}

/// What is in the file of a person.
pub enum Source<'a> {
    Text(&'a str),
    Sheet(Sheet),
}

/// Reads the rows of the table or the JSONL file `source`.
pub fn read(o: &Options, source: Source) -> Result<Found, String> {
    let mut bad = Vec::new();
    let table = match source {
        Source::Text(text) if text.trim_start().starts_with('{') => {
            let mut lines = Vec::new();
            for (at, line) in several_lines(text).unwrap_or_else(|| one_a_line(text)) {
                match object(&line) {
                    Ok(value @ Json::Obj(_)) => lines.push((at, line, value)),
                    Ok(_) => bad.push(Bad {
                        line: at,
                        what: "this is not a JSON object".into(),
                    }),
                    Err(what) => bad.push(Bad { line: at, what }),
                }
            }
            if lines.iter().any(|l| l.2.get("preferred_output").is_some()) {
                return Err(format!(
                    "{} is a preference (DPO) file: its lines have \"preferred_output\". A job \
                     learns from conversations and a program of your own trains on the pairs \
                     with DPO. This writes conversations that end with the preferred reply:\n  \
                     jq -c 'select(.preferred_output) | {{messages: (.input.messages + \
                     .preferred_output)}}' {} > {}",
                    o.data,
                    file_arg(&o.data),
                    free("chats.jsonl")
                ));
            }
            if lines
                .iter()
                .any(|l| l.2.get("messages").is_some() || datafile::is_call(&l.2))
            {
                return chats(o, lines, bad);
            }
            // One text for the question and one for the answer are columns.
            let named = o.text.is_some() || !o.label.is_empty();
            let list = |v: &Json, name| matches!(v.get(name), Some(Json::Arr(_)));
            let turns = |v: &Json| list(v, "conversations") || list(v, "prompt");
            let has = |name: &str| lines.iter().any(|l| l.2.get(name).is_some());
            let filled = |name: &str| {
                let blank = |v: &Json| match v {
                    Json::Null => true,
                    Json::Str(s) => s.is_empty(),
                    Json::Arr(all) => all.is_empty(),
                    _ => false,
                };
                (lines.iter()).any(|l| l.2.get(name).is_some_and(|v| !blank(v)))
            };
            // Two columns would leave these out. Some lines may not have them.
            let more = ["input", "system", "history", "tools"].into_iter().any(has);
            // These jobs learn one question and its answer, so the two columns
            // are all that they need, if no other text goes with them.
            let short = matches!(o.job, Job::Labels | Job::Tiny);
            let one = (["history", "tools"].into_iter()).find(|name| short && filled(name));
            let columns = one.is_some() && !filled("input") && !filled("system");
            let texts = !named && o.job != Job::Fields && more && !columns;
            let whole = texts || lines.iter().all(|l| turns(&l.2));
            if whole && let Some((what, filter)) = other_format(lines.iter().map(|l| (l.0, &l.2))) {
                let first = &lines[0].2;
                let filter = match (filter, one) {
                    (Ok(_), Some(name)) if !turns(first) => Err((
                        lines[0].0,
                        format!(
                            "the file has {name:?} and --job {} does not learn it",
                            o.job.name()
                        ),
                    )),
                    (filter, _) => filter,
                };
                // jq stops at a line that it cannot read and loses the rest.
                if let Some(first) = bad.first() {
                    return Err(format!(
                        "{} line {}: {}. Repair the line or take it out",
                        o.data, first.line, first.what
                    ));
                }
                let filter = filter.map_err(|(line, odd)| {
                    let columns = match first.get("instruction") {
                        _ if turns(first) => {
                            return format!(
                                "{} line {line}: {odd}. Repair the line or take it out",
                                o.data
                            );
                        }
                        Some(_) => ["instruction", "output"],
                        None => ["prompt", "completion"],
                    };
                    let two = Options {
                        text: Some(columns[0].into()),
                        label: vec![columns[1].into()],
                        ..o.clone()
                    };
                    format!(
                        "{} line {line}: {odd}. Repair the file or learn from two columns and \
                         leave the rest out:\n  {}",
                        o.data,
                        two.command()
                    )
                })?;
                return Err(format!(
                    "{} has {what} and frugl reads \"messages\". This writes them:\n  \
                     jq -c '{filter}' {} > {}",
                    o.data,
                    file_arg(&o.data),
                    o.written("chats.jsonl")
                ));
            }
            let table = objects(o, lines)?;
            let texts = |r: &(usize, Vec<Json>)| r.1.iter().all(|v| matches!(v, Json::Str(_)));
            if let [name] = &table.names[..]
                && table.rows.iter().all(texts)
            {
                return Err(format!(
                    "{} has only {name:?} on each line and frugl needs two names or more, such as \
                     a question and its answer:\n  \
                     {{\"question\": \"Where is my parcel?\", \"answer\": \"It comes on Monday.\"}}",
                    o.data
                ));
            }
            if table.names.is_empty() {
                let why = |b: &Bad| format!("\n  Line {}: {}.", b.line, b.what);
                let why: String = bad.iter().take(3).map(why).collect();
                return Err(format!(
                    "no line of {} is a JSON object with names, such as {{\"text\": \"where is my \
                     parcel?\", \"label\": \"delivery\"}}.{why}",
                    o.data
                ));
            }
            table
        }
        source => cells(o, source, &mut bad)?,
    };
    pairs(o, table, bad)
}

/// The lines of `text` that are not empty and their numbers.
fn one_a_line(text: &str) -> Vec<(usize, String)> {
    let lines = text.lines().map(str::trim).enumerate();
    let lines = lines.filter(|l| !l.1.is_empty());
    lines.map(|(i, l)| (i + 1, l.to_string())).collect()
}

/// The objects of `text`, each on one line, and the numbers of the lines
/// they start on, if the first one or a later one takes several lines.
fn several_lines(text: &str) -> Option<Vec<(usize, String)>> {
    let first = text.lines().find(|l| !l.trim().is_empty())?;
    if object(first).is_ok() && !text.lines().any(|l| l.trim() == "{") {
        return None;
    }
    let (mut all, mut one, mut start) = (Vec::new(), String::new(), 1);
    let (mut line, mut depth, mut quoted, mut escaped) = (1, 0, false, false);
    // Whether `c` is at the start of a line or in the space there.
    let (mut starts, mut space, mut several) = (true, false, false);
    for c in text.chars() {
        if matches!(c, '\n' | '\r') {
            line += usize::from(c == '\n');
            // No string goes on in the next line. One that does is an error.
            if quoted {
                one.push(c);
            }
            (starts, space, quoted, escaped) = (true, true, false, false);
            several |= depth > 0;
            continue;
        }
        if space && c.is_whitespace() {
            starts = false;
            continue;
        }
        // An object at the start of a line is a row of its own, so the one
        // before it is not whole.
        if c == '{' && starts && depth > 0 {
            all.push((start, std::mem::take(&mut one)));
            depth = 0;
        }
        match c {
            _ if escaped => escaped = false,
            '\\' if quoted => escaped = true,
            '"' if depth > 0 => quoted = !quoted,
            '{' if !quoted => {
                if depth == 0 {
                    start = line;
                }
                depth += 1;
            }
            '}' if !quoted && depth > 0 => depth -= 1,
            _ if depth == 0 && (c == ',' || c.is_whitespace()) => continue,
            _ if depth == 0 => return None,
            _ => {}
        }
        if space && !one.is_empty() {
            one.push(' ');
        }
        (starts, space) = (false, false);
        one.push(c);
        if depth == 0 {
            all.push((start, std::mem::take(&mut one)));
        }
    }
    if depth > 0 {
        all.push((start, one));
    }
    several.then_some(all)
}

/// The conversations of a JSONL file.
fn chats(
    o: &Options,
    lines: Vec<(usize, String, Json)>,
    mut bad: Vec<Bad>,
) -> Result<Found, String> {
    if o.job == Job::Fields {
        return Err(format!(
            "{} has conversations and --job fields needs a text and its fields. --job answers \
             learns conversations as they are:\n  {}",
            o.data,
            Options {
                job: Job::Answers,
                ..o.clone()
            }
            .command()
        ));
    }
    let (mut rows, mut all) = (Vec::new(), Vec::new());
    for (line, json, value) in lines {
        let (json, value) = if datafile::is_call(&value) {
            match datafile::from_call(&value) {
                Ok(chat) => (chat.tojson(), chat),
                Err(what) => {
                    bad.push(Bad { line, what });
                    continue;
                }
            }
        } else {
            (json, value)
        };
        let messages = match chat(&value).and_then(|m| whole(o.job, m, &value)) {
            Ok(messages) => messages,
            Err(what) => {
                bad.push(Bad { line, what });
                continue;
            }
        };
        let (answer, asked) = last_learned(&messages).expect("a chat has an answer to learn");
        // After other messages the last question says little by itself.
        let question = match asked {
            [user]
            | [
                Message {
                    role: Role::System, ..
                },
                user,
            ] => user.content.trim().to_string(),
            _ => String::new(),
        };
        let mut row = Row::new(line, question, answer.content.trim().to_string());
        if o.job == Job::Answers {
            row.key = datafile::question(asked);
            if !answer.tool_calls.is_empty() {
                row.answer = format!("{answer:?}");
            }
            row.chat = Some(json);
            row.tools = has_tools(&messages, &value);
            row.offered = crate::datafile::offered(&value);
        }
        rows.push(row);
        all.push(messages);
    }
    let system = shared_system(all.iter().map(|m| &m[..]));
    let some = (all.iter().flatten()).any(|m| m.role == Role::System);
    let lost = some && (o.job == Job::Tiny || o.job == Job::Labels && system.is_none());
    Ok(Found {
        rows,
        bad,
        from: match lost {
            true => "conversations without their system messages, which --job answers keeps".into(),
            false => "conversations".into(),
        },
        system,
        ..Found::default()
    })
}

/// Whether the conversation `value` with `messages` has something of tools.
fn has_tools(messages: &[Message], value: &Json) -> bool {
    matches!(value.get("tools"), Some(Json::Arr(tools)) if !tools.is_empty())
        || (messages.iter()).any(|m| m.role == Role::Tool || !m.tool_calls.is_empty())
}

/// `messages` if `job` can learn them.
fn whole(job: Job, messages: Vec<Message>, value: &Json) -> Result<Vec<Message>, String> {
    // `chat` refuses an empty question and an empty answer that is learned.
    let empty = |m: &Message| m.content.trim().is_empty() && m.tool_calls.is_empty();
    if let Some(m) = messages.iter().find(|m| empty(m)) {
        return Err(format!("a message of the {} is empty", m.role.name()));
    }
    if job != Job::Answers && has_tools(&messages, value) {
        return Err(format!(
            "\"tools\", \"tool_calls\" and the role \"tool\" do not go with --job {}. Leave this \
             conversation out",
            job.name()
        ));
    }
    let turns = messages.iter().filter(|m| m.role != Role::System).count();
    let plain = turns == 2 && messages[messages.len() - 2].role == Role::User;
    if job != Job::Answers && !plain {
        return Err(format!(
            "--job {} needs one message of the user and one answer in a conversation",
            job.name()
        ));
    }
    Ok(messages)
}

/// The most cells of a table that most objects have no value for.
const SPARSE: usize = 10_000_000;

/// The objects of a JSONL file as a table with a column for each key.
fn objects(o: &Options, lines: Vec<(usize, String, Json)>) -> Result<Table, String> {
    let mut names: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    let mut values = 0;
    for (_, _, value) in &lines {
        let Json::Obj(members) = value else { continue };
        values += members.len();
        for (name, _) in members {
            if seen.insert(name.clone()) {
                names.push(name.clone());
            }
        }
    }
    // With new names on each line, a few megabytes would make a table that
    // fits in no memory.
    let cells = names.len() * lines.len();
    if cells > SPARSE && cells / 8 > values {
        return Err(format!(
            "the {} objects of {} have {} different names and most have only a few of them. Give \
             each line the same names, such as \"text\" and \"label\"",
            lines.len(),
            o.data,
            names.len()
        ));
    }
    let rows = (lines.into_iter())
        .map(|(line, _, value)| {
            let cell = |name: &String| value.get(name).cloned().unwrap_or(Json::Null);
            (line, names.iter().map(cell).collect())
        })
        .collect();
    Ok(Table {
        names,
        rows,
        ..Table::default()
    })
}

/// The table of a CSV or an Excel file.
fn cells(o: &Options, source: Source, bad: &mut Vec<Bad>) -> Result<Table, String> {
    // The commas of a book make no columns.
    let known = |n: &str| (TEXTS.iter().chain(&LABELS)).any(|k| n.trim().eq_ignore_ascii_case(k));
    let named = |line: &str| line.split([',', ';', '\t', '|']).any(known);
    let book = match source {
        Source::Text(text) => {
            super::ends_in(&o.data, &["txt"])
                && o.text.is_none()
                && o.label.is_empty()
                && !text.lines().next().is_some_and(named)
        }
        Source::Sheet(_) => false,
    };
    let read = match source {
        Source::Text(text) => table::Table::of_text(text),
        Source::Sheet(sheet) => table::Table::of_sheet(sheet),
    };
    let read = read.and_then(|mut t| t.named().map(|()| t));
    let mut t = read.map_err(|e| match e {
        Stop::Empty => format!("{} is empty", o.data),
        Stop::OneColumn => no_table(o, "has one column"),
        Stop::Line(_, what) if book && what == INSIDE => no_table(o, "is a text and no table"),
        Stop::Line(line, what) => format!("{} line {line}: {what}", o.data),
    })?;
    if book && t.bad.len() > t.rows.len() {
        return Err(no_table(o, "is a text and no table"));
    }
    let mut seen = HashSet::new();
    if let Some(twice) = (t.names.iter()).find(|n| !n.is_empty() && !seen.insert(*n)) {
        return Err(format!(
            "{} has two columns with the name {twice:?}. Give one of them another name in line {}",
            o.data, t.first
        ));
    }
    if let Some((line, last)) = t.lost {
        return Err(format!(
            "{} line {line}: {INSIDE}. Lines {line} to {last} are one row until then, so \
             --skip-bad would lose the good ones among them. If the file has \\\" for a quote in a \
             text, write each as \"\"",
            o.data
        ));
    }
    bad.append(&mut t.bad);
    let json = |cells: Vec<String>| cells.into_iter().map(Json::Str).collect();
    Ok(Table {
        names: t.names,
        rows: t.rows.into_iter().map(|(l, c)| (l, json(c))).collect(),
        sep: t.sep,
        says_sep: t.says_sep,
        over: t.over,
        sheet: t.sheet,
        names_at: (!t.above.is_empty()).then_some(t.first),
        open: t.open,
    })
}

/// The error for a file that `what` says is no table.
fn no_table(o: &Options, what: &str) -> String {
    let data = &o.data;
    match o.job {
        Job::Answers => format!(
            "{data} {what} and frugl needs questions with their answers. It reads a table (CSV) \
             like this:\n  question,answer\n  \"Is it late?\",\"Why, it is always tea time.\"\n\
             A model learns the voice of a text from answers in that voice. --job tiny learns to \
             go on with a text in a .txt file and does not chat. Questions about a text of some \
             pages need no training:\n  frugl chat Nanbeige/Nanbeige4.3-3B --weights q4 --system \
             \"$(cat {})\"",
            file_arg(data)
        ),
        Job::Tiny => format!(
            "{data} {what}. For questions with their answers it needs the columns question and \
             answer. If it is a text to go on with, copy it to a file that ends in .txt"
        ),
        Job::Labels | Job::Fields => format!(
            "{data} {what} and frugl needs two or more columns, such as a text and its label. It \
             reads a table (CSV) whose first line names the columns, like this:\n  text,label\n  \
             \"where is my parcel, please?\",delivery"
        ),
    }
}

/// The text of a cell, if it is not a list or an object.
fn cell(value: &Json) -> Option<String> {
    match value {
        Json::Null => Some(String::new()),
        Json::Str(s) => Some(s.trim().to_string()),
        Json::Num(_) | Json::Bool(_) => Some(value.tojson()),
        Json::Arr(_) | Json::Obj(_) => None,
    }
}

/// What is wrong with the list or the object `value` of the column `name`.
fn not_text(name: &str, value: &Json) -> String {
    let (holds, first) = match value {
        Json::Arr(_) => ("a list", ", such as the first one of the list"),
        _ => ("an object", ""),
    };
    format!("{name:?} is {holds}. Write one text there{first}")
}

/// Whether `name` is that of a text file.
pub fn is_text_file(name: &str) -> bool {
    super::ends_in(name, &["txt", "md"])
}

/// Puts the text of each file in the place of its name, if a column of `table`
/// names text files next to the table or in a folder there. Gives the column
/// and the folder. A row whose file is not there goes to `bad`.
fn files(
    o: &Options,
    table: &mut Table,
    bad: &mut Vec<Bad>,
) -> Result<Option<(usize, PathBuf)>, String> {
    let names = |c: usize| {
        let of = |r: &(usize, Vec<Json>)| cell(&r.1[c]).filter(|name| is_text_file(name));
        table.rows.iter().filter_map(of).collect::<Vec<String>>()
    };
    // A column of texts is the text, also if another one names files. An answer can
    // be the name of a file too.
    let is = |c: usize, name: &str| table.names[c].trim().eq_ignore_ascii_case(name);
    let most = |c: &usize| names(*c).len() * 2 > table.rows.len();
    let texts = (0..table.names.len()).any(|c| TEXTS.iter().any(|t| is(c, t)) && !most(&c));
    if !matches!(o.job, Job::Labels | Job::Fields) || (o.text.is_none() && texts) {
        return Ok(None);
    }
    let asked = |c: &usize| match &o.text {
        Some(text) => is(*c, text),
        None => !o.label.iter().any(|l| is(*c, l)),
    };
    let Some(column) = (0..table.names.len()).filter(asked).find(most) else {
        return Ok(None);
    };
    let cells = (table.rows.iter()).map(|r| cell(&r.1[column]).unwrap_or_default());
    let Some((place, texts)) = texts_of(Path::new(&o.data), &cells.collect::<Vec<_>>()) else {
        return Ok(None);
    };
    let mut rows = Vec::new();
    for ((line, mut cells), text) in std::mem::take(&mut table.rows).into_iter().zip(texts) {
        match text {
            Ok(text) => {
                cells[column] = Json::Str(text);
                rows.push((line, cells));
            }
            Err(what) => bad.push(Bad { line, what }),
        }
    }
    table.rows = rows;
    Ok(Some((column, place)))
}

/// The text of each file, or why it has none, and the folder that has them, if most
/// of `names`, a column of the table `data`, are those of text files next to it or in
/// a folder there.
pub fn texts_of(data: &Path, names: &[String]) -> Option<(PathBuf, Vec<Result<String, String>>)> {
    let files: Vec<&String> = names.iter().filter(|name| is_text_file(name)).collect();
    if files.len() * 2 <= names.len() {
        return None;
    }
    let from = data.parent().unwrap_or(Path::new(""));
    let here = if from.as_os_str().is_empty() {
        Path::new(".")
    } else {
        from
    };
    let mut places: Vec<PathBuf> = (std::fs::read_dir(here).into_iter().flatten().flatten())
        .filter(|e| e.path().is_dir())
        .map(|e| from.join(e.file_name()))
        .collect();
    places.sort();
    places.insert(0, from.to_path_buf());
    let inside = |name: &str| {
        let plain = |c| matches!(c, Component::Normal(_) | Component::CurDir);
        Path::new(name).components().all(plain)
    };
    let held = |place: &PathBuf| {
        let there = |name: &&&String| inside(name) && place.join(name).is_file();
        files.iter().filter(there).count()
    };
    // The first one of those with the most of the files.
    let best = places
        .into_iter()
        .map(|p| (held(&p), p))
        .rev()
        .max_by_key(|p| p.0);
    let (_, place) = best.filter(|b| b.0 > 0)?;
    let text = |name: &String| {
        let path = place.join(name);
        if name.is_empty() || !inside(name) || !path.is_file() {
            return Err(format!(
                "there is no file {name:?} in {}",
                folder_name(&place)
            ));
        }
        let bytes = std::fs::read(&path).map_err(|e| crate::file_error(&path, &e))?;
        let text = super::read_text(&path.display().to_string(), &bytes)?;
        Ok(text.trim().to_string())
    };
    let texts = names.iter().map(text).collect();
    Some((place, texts))
}

/// Puts the text of each file in the place of its name in `texts`, those of a column
/// of the table `data` with their lines, if most are names as [`texts_of`] finds
/// them. So a model gets of another table what it learned from the first one.
pub fn in_files<'a>(
    data: &Path,
    texts: impl Iterator<Item = (usize, &'a mut String)>,
) -> Result<(), String> {
    let texts: Vec<(usize, &mut String)> = texts.filter(|t| !t.1.is_empty()).collect();
    let names: Vec<String> = texts.iter().map(|t| t.1.clone()).collect();
    let Some((_, read)) = texts_of(data, &names) else {
        return Ok(());
    };
    for ((line, name), text) in texts.into_iter().zip(read) {
        *name = text.map_err(|e| format!("{} line {line}: {e}", data.display()))?;
    }
    Ok(())
}

/// The folder `dir` in a sentence.
fn folder_name(dir: &Path) -> String {
    match dir.as_os_str().is_empty() {
        true => "this folder".into(),
        false => dir.display().to_string(),
    }
}

/// The letters and digits of `text`, by which a value is looked for in it.
fn letters(text: &str) -> String {
    let all = text.chars().filter(|c| c.is_alphanumeric());
    all.flat_map(char::to_lowercase).collect()
}

/// Which of the columns `some` may be no fields, such as the number of a row or
/// the day when somebody typed it: they have more than [`KINDS`] different values
/// and nearly none of them is in its text.
fn not_in_text(table: &Table, text: usize, some: &[usize]) -> Vec<usize> {
    let texts: Vec<String> = (table.rows.iter())
        .map(|r| letters(&cell(&r.1[text]).unwrap_or_default()))
        .collect();
    let apart = |c: &usize| {
        let (mut filled, mut there) = (0, 0);
        let mut kinds = HashSet::new();
        for ((_, cells), text) in table.rows.iter().zip(&texts) {
            let value = letters(&cell(&cells[*c]).unwrap_or_default());
            if !value.is_empty() {
                filled += 1;
                there += usize::from(text.contains(&value));
                kinds.insert(value);
            }
        }
        kinds.len() > KINDS && there * 10 < filled
    };
    some.iter().copied().filter(apart).collect()
}

/// The error that asks if the columns `apart` are fields, as their values are not in
/// the texts, with a command for each answer.
fn is_a_field(
    o: &Options,
    table: &Table,
    text: usize,
    labels: &[usize],
    apart: &[usize],
) -> String {
    let with = |some: Vec<usize>| {
        let named = Options {
            text: Some(table.names[text].clone()),
            label: some.iter().map(|&c| table.names[c].clone()).collect(),
            ..o.clone()
        };
        named.command()
    };
    let shown: Vec<String> = (apart.iter())
        .map(|&c| format!("{:?}", table.names[c]))
        .collect();
    let (is, it) = match apart.len() {
        1 => ("is a field, as its values are", "it"),
        _ => ("are fields, as their values are", "them"),
    };
    let rest = labels.iter().copied().filter(|c| !apart.contains(c));
    format!(
        "frugl cannot tell if {} {is} not in the texts. If no person can tell {it} from the text \
         leave {it} out:\n  {}\nIf the text says {it} in other words, such as a date, learn {it} \
         too:\n  {}",
        crate::list(&shown),
        with(rest.collect()),
        with(labels.to_vec())
    )
}

/// The question and the answer of each row of `table`.
fn pairs(o: &Options, mut table: Table, mut bad: Vec<Bad>) -> Result<Found, String> {
    let files = files(o, &mut table, &mut bad)?;
    let (text, labels) = columns(o, &table, files.as_ref().map(|f| f.0))?;
    let read = [&[text][..], &labels].concat();
    table::Table::results(&table.names, &table.open, &read)
        .map_err(|e| format!("{}: {e}", o.data))?;
    let pictures = o.job == Job::Fields && has_pictures(&table, text);
    // Such a column can be a field in other words, such as a date, or have nothing to
    // do with the text. Only the person knows.
    if o.job == Job::Fields && o.label.is_empty() && !pictures {
        let apart = not_in_text(&table, text, &labels);
        if !apart.is_empty() && apart.len() < labels.len() {
            return Err(is_a_field(o, &table, text, &labels, &apart));
        }
    }
    let names: Vec<&str> = labels.iter().map(|&c| table.names[c].as_str()).collect();
    let (asked, given) = match o.job {
        Job::Labels => ("text", "label"),
        Job::Fields => ("text", "fields"),
        Job::Answers | Job::Tiny => ("question", "answer"),
    };
    let asked = if pictures { "picture" } else { asked };
    // The columns that the model reads or writes decide on nothing.
    let mut used = vec![text];
    used.extend(&labels[1..]);
    let sorts = matches!(o.job, Job::Labels | Job::Fields);
    let says = |c: &Json| cell(c).unwrap_or_else(|| c.tojson());
    let decided = decided::decisions(&table.names, &table.rows, &used, (labels[0], sorts), says);
    let (mut rows, mut refused, mut open) = (Vec::new(), Vec::new(), Vec::new());
    for (line, cells) in &table.rows {
        let mut problem = |what: String| bad.push(Bad { line: *line, what });
        if cells.iter().all(|c| cell(c).is_some_and(|c| c.is_empty())) {
            problem("the row is empty".into());
            continue;
        }
        if decided.refuses(*line) {
            refused.push(*line);
            continue;
        }
        // A row that nobody finished yet is no mistake to repair. One over several
        // lines can have good rows in it, if a quote is missing.
        let blank = |c: usize| cell(&cells[c]).is_some_and(|t| t.is_empty());
        if o.job == Job::Labels
            && blank(labels[0])
            && !blank(text)
            && !table.over.contains_key(line)
        {
            open.push(*line);
            continue;
        }
        let full = |c: usize, what: &str| match cell(&cells[c]) {
            Some(t) if !t.is_empty() => Ok(t),
            Some(_) => Err(format!("the {what} is empty")),
            None => Err(not_text(&table.names[c], &cells[c])),
        };
        let read = full(text, asked).and_then(|question| match o.job {
            Job::Fields => Ok((
                question,
                of_fields(&names, labels.iter().map(|&c| &cells[c])),
            )),
            _ => Ok((question, full(labels[0], given)?)),
        });
        let (question, answer) = match read {
            Ok(read) => read,
            Err(what) => {
                problem(what);
                continue;
            }
        };
        let mut row = Row::new(*line, question, answer);
        if pictures {
            // Two spaces in the name of a file are not one.
            row.key.clone_from(&row.question);
        }
        rows.push(row);
    }
    let shown: Vec<String> = names.iter().map(|n| format!("{n:?}")).collect();
    let mut from = format!(
        "the {asked} from {:?}, the {given} from {}",
        table.names[text],
        crate::list(&shown)
    );
    if let Some((_, place)) = &files {
        from += &format!(". The texts are the files in {}", folder_name(place));
    }
    // A file with one sheet leaves no doubt.
    if let Some((name, 1..)) = &table.sheet {
        from += &format!(". This is the sheet {name:?}");
    }
    if let Some(line) = table.names_at {
        from += &format!(". Line {line} names the columns, so nothing above it is a row");
    }
    if !open.is_empty() {
        from += &format!(
            ". Left out {} that {} no label yet",
            rows_on(&open),
            if open.len() == 1 { "has" } else { "have" }
        );
    }
    if let Some(said) = decided.say(&o.data, &table.names, &refused)? {
        from += &format!(". {said}");
    }
    Ok(Found {
        rows,
        bad,
        over: table.over,
        from,
        system: None,
        fields: names.iter().map(|n| n.to_string()).collect(),
        others: table.names.len() > labels.len() + 1,
        pictures,
        files: files.is_some(),
        columns: (!pictures).then(|| Columns {
            text: vec![table.names[text].clone()],
            labels: names.iter().map(|n| n.to_string()).collect(),
        }),
    })
}

/// Whether the column `c` of `table` holds the names of picture files.
fn has_pictures(table: &Table, c: usize) -> bool {
    let names = table.rows.iter().filter_map(|r| cell(&r.1[c]));
    let pictures = names.filter(|name| super::is_picture(name)).count();
    // A few without an ending are rows with a problem. A text can have a
    // column of attachments that is mostly empty.
    pictures * 2 > table.rows.len()
}

/// The JSON object of a row's fields. An empty one is "".
pub fn of_fields<'a>(names: &[&str], values: impl Iterator<Item = &'a Json>) -> String {
    let members: Vec<String> = (names.iter().zip(values))
        .map(|(name, value)| {
            let value = match value {
                Json::Null => quote(""),
                Json::Str(s) => quote(s.trim()),
                value => value.tojson(),
            };
            format!("{}:{value}", quote(name))
        })
        .collect();
    format!("{{{}}}", members.join(","))
}

/// Fails if a question in the column `text` misses what is next to it, in a column
/// whose name says that the model has to read it. Who names the column with --text
/// knows.
fn complete(o: &Options, table: &Table, text: usize, label: Option<usize>) -> Result<(), String> {
    const GOES_WITH: [&str; 5] = ["context", "input", "system", "instruction", "history"];
    // These can be an id or a file too, and a label can go without the others.
    const TEXTS_TOO: [&str; 3] = ["context", "passage", "document"];
    let more = (0..table.names.len()).find(|&c| {
        let is = |list: &[&str]| {
            let name = table.names[c].trim();
            list.iter().any(|n| name.eq_ignore_ascii_case(n))
        };
        let words =
            |r: &(usize, Vec<Json>)| cell(&r.1[c]).map_or(0, |t| t.split_whitespace().count());
        let some = table.rows.iter().any(|r| words(r) > 0) || table.open.iter().any(|o| o.0 == c);
        let long = table.rows.iter().filter(|r| words(r) > 2).count() * 2 > table.rows.len();
        let goes = o.job == Job::Answers && is(&GOES_WITH) && some || is(&TEXTS_TOO) && long;
        goes && c != text && Some(c) != label
    });
    let asks = matches!(o.job, Job::Answers | Job::Labels) && o.text.is_none();
    let Some(more) = more.filter(|_| asks) else {
        return Ok(());
    };
    let (text, more) = (&table.names[text], &table.names[more]);
    let without = Options {
        text: Some(text.clone()),
        label: label.iter().map(|&l| table.names[l].clone()).collect(),
        ..o.clone()
    };
    Err(format!(
        "{} has the columns {text:?} and {more:?} and the model would read only {text:?}, also if \
         the answer is in {more:?}. Put both texts into the column {text:?}. If the answers need \
         no {more:?} learn without it:\n  {}",
        o.data,
        without.command()
    ))
}

/// The column with the text or the question and those with the answer:
/// those that the person named, or else the ones whose names say it.
fn columns(
    o: &Options,
    table: &Table,
    files: Option<usize>,
) -> Result<(usize, Vec<usize>), String> {
    let names = &table.names;
    let find = |name: &String| {
        if let Some(exact) = names.iter().position(|n| n == name) {
            return Ok(exact);
        }
        let mut near = (0..names.len()).filter(|&c| names[c].eq_ignore_ascii_case(name));
        match (near.next(), near.next()) {
            (Some(c), None) => Ok(c),
            (None, _) => Err(format!("{} has no column {name:?}", o.data)),
            _ => Err(format!(
                "{} has two columns {name:?} with other capitals",
                o.data
            )),
        }
        .map_err(|e| ask(o, table, &e))
    };
    let mut text = o.text.as_ref().map(find).transpose()?;
    let mut labels = o.label.iter().map(find).collect::<Result<Vec<_>, _>>()?;
    if text.is_some_and(|t| labels.contains(&t)) {
        return Err(ask(o, table, "--text and --label name the same column"));
    }
    let known = |list: &[&str], not: &[usize]| table::known(names, list, not);
    let named = |c: &usize| !names[*c].is_empty();
    let two: Vec<usize> = (0..names.len()).filter(named).collect();
    let other = |c: usize| (two.len() == 2).then(|| two[(two[0] == c) as usize]);
    if o.job == Job::Fields {
        let picture = |c: &usize| !labels.contains(c) && has_pictures(table, *c);
        text = text
            .or(files)
            .or_else(|| (0..names.len()).find(picture))
            .or_else(|| known(&TEXTS, &labels));
        if labels.is_empty() {
            labels = (two.iter().copied()).filter(|&c| Some(c) != text).collect();
        }
    } else {
        text = text.or(files);
        if labels.is_empty() {
            let not = text.as_slice();
            let label = known(&LABELS, not).or_else(|| text.and_then(other));
            labels.extend(label);
        }
        text = text
            .or_else(|| known(&TEXTS, &labels))
            .or_else(|| labels.first().and_then(|&l| other(l)));
        // Two columns with names that say nothing: the text comes first.
        if let (None, [], [a, b]) = (text, &labels[..], &two[..]) {
            text = Some(*a);
            labels = vec![*b];
        } else if let (Some(t), []) = (text, &labels[..]) {
            labels.extend(other(t));
        }
    }
    let what = match (text, labels.is_empty()) {
        (Some(text), false) => {
            headed(o, table, text, labels[0])?;
            complete(o, table, text, Some(labels[0]))?;
            return Ok((text, labels));
        }
        (None, false) => "is the text",
        (Some(_), true) => "is the label",
        (None, true) => "is the text and which is the label",
    };
    let what = match o.job {
        Job::Labels | Job::Fields => what.to_string(),
        Job::Answers | Job::Tiny => {
            (what.replace("the text", "the question")).replace("the label", "the answer")
        }
    };
    // The usual names of a table of instructions, whose input the command below would
    // leave out.
    let instruction = |n: &String| n.trim().eq_ignore_ascii_case("instruction");
    if let Some(c) = names.iter().position(instruction) {
        complete(
            o,
            table,
            c,
            labels.first().copied().or(names.len().checked_sub(1)),
        )?;
    }
    let what = format!("frugl cannot tell which column of {} {what}", o.data);
    // A guess would teach a language model the number of a customer.
    if text.is_none() && of_numbers(table) {
        return Err(format!(
            "{} is a table of numbers and short words and has no column with texts, which this job \
             reads. A small model of numbers learns from such a table: \
             https://github.com/ambujone/frugl/blob/main/docs/train-on-numbers.md#from-a-csv-table-to-a-model",
            o.data
        ));
    }
    // The command keeps the column that is known.
    let name = |c: usize| names[c].clone();
    let known = Options {
        text: text.map(name),
        label: labels.into_iter().map(name).collect(),
        ..o.clone()
    };
    Err(ask(&known, table, &what))
}

/// Whether `table` is wide, several of its columns are numbers and no cell has more than two
/// words.
fn of_numbers(table: &Table) -> bool {
    let cells = |c: usize| table.rows.iter().filter_map(move |r| cell(&r.1[c]));
    let number = |c: &usize| {
        let mut some = cells(*c).filter(|t| !t.is_empty()).peekable();
        some.peek().is_some() && some.all(|t| t.parse::<f64>().is_ok())
    };
    let all = 0..table.names.len();
    all.len() > 3
        && all.clone().filter(number).count() > 1
        && all
            .flat_map(cells)
            .all(|t| t.split_whitespace().count() < 3)
}

/// The error `what` about the columns of `table`, with their names and a
/// command that names them.
fn ask(o: &Options, table: &Table, what: &str) -> String {
    let names: Vec<&str> = table.names.iter().map(String::as_str).collect();
    // The longest texts and the fewest different ones are a good guess.
    let size = |c: usize| {
        let texts = table.rows.iter().filter_map(|r| cell(&r.1[c]));
        texts.map(|t| t.chars().count()).sum::<usize>()
    };
    let kinds = |c: usize| {
        let texts = table.rows.iter().filter_map(|r| cell(&r.1[c]));
        texts.collect::<HashSet<_>>().len()
    };
    let find = |n: &String| names.iter().position(|m| n.eq_ignore_ascii_case(m));
    let labeled: Vec<usize> = o.label.iter().filter_map(find).collect();
    let given = labeled.first().copied();
    let all = || (0..names.len()).filter(|&c| !names[c].is_empty());
    // Without --label every column is a field, also the one with the texts.
    let every = all().all(|c| labeled.contains(&c));
    let text = (o.text.as_ref().and_then(find)).or_else(|| {
        let free = |c: &usize| every || !labeled.contains(c);
        all().filter(free).max_by_key(|&c| size(c))
    });
    let rest = || all().filter(|&c| Some(c) != text);
    let label = given.filter(|&c| Some(c) != text).or_else(|| match o.job {
        // Most tables have the label after the text. One kind is no label.
        Job::Labels => rest().rev().min_by_key(|&c| (kinds(c) < 2, kinds(c))),
        _ => rest().max_by_key(|&c| size(c)),
    });
    let name = |c: Option<usize>| c.map(|c| names[c].to_string());
    let again = Options {
        text: name(text),
        label: match o.job {
            Job::Fields => {
                let fields = labeled.iter().filter(|&&c| Some(c) != text);
                fields.filter_map(|&c| name(Some(c))).collect()
            }
            _ => name(label).into_iter().collect(),
        },
        ..o.clone()
    };
    let shown: Vec<&str> = names
        .iter()
        .map(|n| if n.is_empty() { "(no name)" } else { n })
        .collect();
    // Several columns that can be the label, such as the queue and the
    // priority of a ticket, are for the person to choose from.
    let labels: Vec<usize> = match o.job == Job::Labels && given.is_none() {
        true => rest()
            .filter(|&c| kinds(c) > 1 && kinds(c) * 2 <= table.rows.len())
            .collect(),
        false => Vec::new(),
    };
    if labels.len() > 1 {
        let commands = labels.iter().map(|&c| {
            let one = Options {
                label: vec![names[c].to_string()],
                ..again.clone()
            };
            format!("\n  {}", one.command())
        });
        return format!(
            "{what}. Its columns are {}. Take the command that names the right one:{}",
            crate::list(&shown),
            commands.collect::<String>()
        );
    }
    format!(
        "{what}. Its columns are {}. Name them, such as:\n  {}",
        crate::list(&shown),
        again.command()
    )
}

/// Fails if the first line of a table looks like a row, which would then be
/// lost.
fn headed(o: &Options, table: &Table, text: usize, label: usize) -> Result<(), String> {
    let Some(sep) = table.sep else { return Ok(()) };
    if o.text.is_some() || !o.label.is_empty() {
        return Ok(());
    }
    let (a, b) = (&table.names[text], &table.names[label]);
    let long = |n: &str| n.contains('?') || n.chars().count() > NAME;
    let number = |n: &str| n.parse::<f64>().is_ok_and(f64::is_finite);
    if TEXTS.iter().any(|t| a.eq_ignore_ascii_case(t)) {
        return Ok(());
    }
    let label = |r: &(usize, Vec<Json>)| cell(&r.1[label]).as_ref() == Some(b);
    let row = long(a) || long(b) || number(a) || number(b);
    if !row && !(o.job == Job::Labels && table.rows.iter().any(label)) {
        return Ok(());
    }
    let names = match o.job {
        Job::Labels | Job::Fields => ("text", "label"),
        Job::Answers | Job::Tiny => ("question", "answer"),
    };
    // The line that names the separator stays the first one.
    let (first, rest) = match table.says_sep {
        true => (format!("echo 'sep={sep}' && "), "tail -n +2"),
        false => (String::new(), "cat"),
    };
    Err(format!(
        "the first line of {} has to name its columns and looks like a row: {a:?} and {b:?}. Put \
         a line with the names before it:\n  ({first}echo '{}{sep}{}' && {rest} {}) > {}\nIf \
         these are the names, say so:\n  {}",
        o.data,
        names.0,
        names.1,
        file_arg(&o.data),
        free("named.csv"),
        Options {
            text: Some(a.clone()),
            label: vec![b.clone()],
            ..o.clone()
        }
        .command()
    ))
}

/// The questions and answers on the lines of `text`, if most of its lines
/// have the same text between two parts. `None` for running text.
pub fn lines(text: &str) -> Option<Found> {
    let lines = || (text.lines().enumerate()).filter(|l| !l.1.trim().is_empty());
    let cut = |line: &str, sep: &str| {
        let (q, a) = line.split_once(sep)?;
        let (q, a) = (one_line(q), one_line(a));
        (!q.is_empty() && !a.is_empty()).then_some((q, a))
    };
    let (mut sep, mut most) = ("", 0);
    for s in SEPARATORS {
        let n = lines().filter(|l| cut(l.1, s).is_some()).count();
        if n > most {
            (sep, most) = (s, n);
        }
    }
    if most * 2 <= lines().count() {
        return None;
    }
    let (mut rows, mut bad) = (Vec::new(), Vec::new());
    for (i, line) in lines() {
        match cut(line, sep) {
            Some((q, a)) => rows.push(Row::new(i + 1, q, a)),
            None => bad.push(Bad {
                line: i + 1,
                what: format!("no question and answer with {sep:?} between them"),
            }),
        }
    }
    Some(Found {
        rows,
        bad,
        from: format!("a question and its answer on each line with {sep:?} between them"),
        ..Found::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Text with the sign in some of its lines stays a text.
    #[test]
    fn a_few_lines_with_a_sign_are_no_pairs() {
        let pairs = |n: usize| {
            let line = |i| match i < n {
                true => "a > b\n",
                false => "It rains.\n",
            };
            lines(&(0..10).map(line).collect::<String>()).map(|f| f.rows.len())
        };
        assert_eq!([1, 5].map(pairs), [None, None]);
        assert_eq!([6, 10].map(pairs), [Some(6), Some(10)]);
    }
}
