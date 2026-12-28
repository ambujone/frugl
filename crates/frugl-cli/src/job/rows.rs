//! Reading a person's file of examples into rows with a question and its
//! answer, whatever its format, and noting the lines with a problem.

use super::{Job, Options, file_arg, free};
use crate::datafile::{
    self, INSIDE, LABELS, ORDER, Quotes, TEXTS, chat, chat_line, names_again, object, one_line,
    records, shared_system,
};
use frugl_train::json::{Json, quote};
use frugl_train::{Message, Role, SEPARATORS, last_learned, other_format};
use std::collections::{HashMap, HashSet};

/// The most characters of a column's name.
const NAME: usize = 60;

/// A row of the file.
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
}

impl Row {
    pub fn new(line: usize, question: String, answer: String) -> Row {
        Row {
            line,
            key: one_line(&question),
            question,
            answer,
            chat: None,
            tools: false,
            offered: String::new(),
        }
    }

    /// The line of the row in a file of conversations.
    pub fn line_of(&self, system: Option<&str>) -> String {
        match &self.chat {
            Some(json) => json.clone(),
            None => chat_line(system, &self.question, &self.answer),
        }
    }
}

/// A line with a problem.
pub struct Bad {
    pub line: usize,
    pub what: String,
}

/// The last line of each row of a table that takes several lines, by its first
/// one. If a quote is missing in it, good rows are part of it.
pub type Over = HashMap<usize, usize>;

/// What the file has.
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
}

/// Named columns and the rows with a value for each.
struct Table {
    names: Vec<String>,
    rows: Vec<(usize, Vec<Json>)>,
    /// What is between two columns, or nothing for JSON.
    sep: Option<char>,
    /// Whether the first line names `sep` and the second one the columns.
    says_sep: bool,
    over: Over,
}

/// Reads the rows of the table or the JSONL file `text`.
pub fn read(o: &Options, text: &str) -> Result<Found, String> {
    let mut bad = Vec::new();
    let table = match text.trim_start().chars().next() {
        Some('{') => {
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
            if lines.iter().any(|l| l.2.get("messages").is_some()) {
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
        _ => cells(o, text, &mut bad)?,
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
        over: Over::new(),
        from: match lost {
            true => "conversations without their system messages, which --job answers keeps".into(),
            false => "conversations".into(),
        },
        system,
        fields: Vec::new(),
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
        sep: None,
        says_sep: false,
        over: Over::new(),
    })
}

/// The table of a CSV file.
fn cells(o: &Options, text: &str, bad: &mut Vec<Bad>) -> Result<Table, String> {
    let head = |sep| records(text, sep).next().map_or(0, |r| r.1.len());
    // Excel writes semicolons in countries where a comma is in numbers.
    let sep = datafile::separator(text).unwrap_or_else(|| {
        let more = |sep, s| if head(s) > head(sep) { s } else { sep };
        [';', '\t'].into_iter().fold(',', more)
    });
    let mut lines = records(text, sep);
    let (first, names, quotes) = lines.next().ok_or_else(|| format!("{} is empty", o.data))?;
    let first = *first.start();
    let quoted = |line: usize| {
        format!(
            "{} line {line}: a quoted text starts here and never ends. Add the missing \" at its \
             end",
            o.data
        )
    };
    let names: Vec<String> = names.iter().map(|n| n.trim().to_string()).collect();
    // The commas of a book make no columns.
    let known = |n: &String| (TEXTS.iter().chain(&LABELS)).any(|k| n.eq_ignore_ascii_case(k));
    let named = o.text.is_some() || !o.label.is_empty() || names.iter().any(known);
    let book = super::ends_in(&o.data, &["txt"]) && !named;
    match quotes {
        Quotes::Good => {}
        Quotes::Open => return Err(quoted(first)),
        Quotes::Inside if book => return Err(no_table(o, "is a text and no table")),
        Quotes::Inside => return Err(format!("{} line {first}: {INSIDE}", o.data)),
    }
    if names.len() == 1 {
        return Err(no_table(o, "has one column"));
    }
    let mut seen = HashSet::new();
    if let Some(twice) = names.iter().find(|n| !n.is_empty() && !seen.insert(*n)) {
        return Err(format!(
            "{} has two columns with the name {twice:?}. Give one of them another name in line \
             {first}",
            o.data
        ));
    }
    let mut rows = Vec::new();
    let mut stop = None;
    let mut over = Over::new();
    for (at, cells, quotes) in lines {
        let (line, last) = (*at.start(), *at.end());
        if last > line {
            over.insert(line, last);
        }
        match quotes {
            Quotes::Good => {}
            // All lines after it are in this text, so there is no row to skip.
            Quotes::Open => return Err(quoted(line)),
            Quotes::Inside => {
                // Good rows may be in it, so it is not one row to skip.
                if last > line {
                    stop.get_or_insert_with(|| {
                        format!(
                            "{} line {line}: {INSIDE}. Lines {line} to {last} are one row until \
                             then, so --skip-bad would lose the good ones among them. If the file \
                             has \\\" for a quote in a text, write each as \"\"",
                            o.data
                        )
                    });
                }
                bad.push(Bad {
                    line,
                    what: INSIDE.into(),
                });
                continue;
            }
        }
        if cells.len() != names.len() {
            let mut what = format!(
                "there are {} cells and line {first} names {} columns. Put double quotes around \
                 a text that has {} in it",
                cells.len(),
                names.len(),
                datafile::called(sep)
            );
            // A quote that is missing in its first line takes good rows in.
            if last > line {
                what += &format!(". This row goes on to line {last}, so look for a missing \"");
            }
            bad.push(Bad { line, what });
            continue;
        }
        match names_again(&names, &cells) {
            // Without this line the rows below it would be learned swapped.
            Some(ORDER) => return Err(format!("{} line {line}: {ORDER}", o.data)),
            Some(what) => {
                bad.push(Bad {
                    line,
                    what: what.into(),
                });
                continue;
            }
            None => {}
        }
        let cells = (cells.iter())
            .map(|c| Json::Str(c.trim().to_string()))
            .collect();
        rows.push((line, cells));
    }
    if book && bad.len() > rows.len() {
        return Err(no_table(o, "is a text and no table"));
    }
    if let Some(e) = stop {
        return Err(e);
    }
    Ok(Table {
        names,
        rows,
        sep: Some(sep),
        says_sep: datafile::separator(text).is_some(),
        over,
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

/// The question and the answer of each row of `table`.
fn pairs(o: &Options, table: Table, mut bad: Vec<Bad>) -> Result<Found, String> {
    let (text, labels) = columns(o, &table)?;
    let names: Vec<&str> = labels.iter().map(|&c| table.names[c].as_str()).collect();
    let (asked, given) = match o.job {
        Job::Labels => ("text", "label"),
        Job::Fields => ("text", "fields"),
        Job::Answers | Job::Tiny => ("question", "answer"),
    };
    let decided = match o.job {
        Job::Answers | Job::Tiny => decisions(&table.names, &table.rows, text, labels[0]),
        Job::Labels | Job::Fields => Decided::No,
    };
    let (mut rows, mut refused) = (Vec::new(), Vec::new());
    for (line, cells) in &table.rows {
        let mut problem = |what: String| bad.push(Bad { line: *line, what });
        if cells.iter().all(|c| cell(c).is_some_and(|c| c.is_empty())) {
            problem("the row is empty".into());
            continue;
        }
        if let Decided::By { yes, .. } = &decided
            && !yes.contains(line)
        {
            refused.push(*line);
            continue;
        }
        let question = match cell(&cells[text]) {
            Some(q) if !q.is_empty() => q,
            Some(_) => {
                problem(format!("the {asked} is empty"));
                continue;
            }
            None => {
                problem(not_text(&table.names[text], &cells[text]));
                continue;
            }
        };
        let answer = match o.job {
            Job::Fields => fields(&names, labels.iter().map(|&c| &cells[c])),
            _ => match cell(&cells[labels[0]]) {
                Some(a) if !a.is_empty() => a,
                Some(_) => {
                    problem(format!("the {given} is empty"));
                    continue;
                }
                None => {
                    problem(not_text(names[0], &cells[labels[0]]));
                    continue;
                }
            },
        };
        rows.push(Row::new(*line, question, answer));
    }
    let shown: Vec<String> = names.iter().map(|n| format!("{n:?}")).collect();
    let shown: Vec<&str> = shown.iter().map(String::as_str).collect();
    let mut from = format!(
        "the {asked} from {:?}, the {given} from {}",
        table.names[text],
        crate::list(&shown)
    );
    match decided {
        Decided::By { column, good, yes } if !refused.is_empty() => {
            let name = &table.names[column];
            if yes.is_empty() {
                return Err(format!(
                    "{name:?} accepts no row of {}, so there is no answer to learn. Write {good} \
                     there for the good ones, or take the column out to learn every row",
                    o.data
                ));
            }
            from += &format!(
                ". Left out {} that {name:?} does not accept. To learn them too, take that column \
                 out",
                super::rows_on(&refused)
            );
        }
        Decided::Maybe { column, odd } => {
            let odd = odd.map_or(String::new(), |l| format!(" (line {l} has another word)"));
            from += &format!(
                ". {:?} may say which answers are good{odd}, but every row is learned. To learn \
                 the good ones only, name that column \"accepted\" and write yes or no in each row",
                table.names[column]
            );
        }
        _ => {}
    }
    Ok(Found {
        rows,
        bad,
        over: table.over,
        from,
        system: None,
        fields: names.iter().map(|n| n.to_string()).collect(),
    })
}

/// Names of a column that says yes or no to an answer, and what a yes in it
/// means. In a cell they say the same.
const DECISIONS: [(&str, bool); 8] = [
    ("accepted", true),
    ("accept", true),
    ("approved", true),
    ("approve", true),
    ("rejected", false),
    ("reject", false),
    ("refused", false),
    ("declined", false),
];

/// Names of a column that can hold `approved` and `rejected` for an answer.
const STATUS: [&str; 4] = ["status", "decision", "verdict", "review"];

/// Yes and no in a column of [`DECISIONS`].
const PLAIN: [(&str, bool); 10] = [
    ("yes", true),
    ("y", true),
    ("true", true),
    ("1", true),
    ("1.0", true),
    ("no", false),
    ("n", false),
    ("false", false),
    ("0", false),
    ("0.0", false),
];

/// Words for an answer that nobody decided on yet.
const UNDECIDED: [&str; 11] = [
    "pending",
    "open",
    "waiting",
    "undecided",
    "unsure",
    "in review",
    "under review",
    "on hold",
    "tbd",
    "n/a",
    "?",
];

/// What the columns that are not learned say of the answers.
enum Decided {
    No,
    /// `column` accepts the rows on the lines `yes`. A good one has the word
    /// `good` there.
    By {
        column: usize,
        good: &'static str,
        yes: HashSet<usize>,
    },
    /// `column` has such words, but its name or the word on line `odd` leaves
    /// a doubt, so no row is left out.
    Maybe {
        column: usize,
        odd: Option<usize>,
    },
}

/// Which answers of `rows` were accepted. Rows are left out only if a column
/// of [`DECISIONS`] or [`STATUS`] has no word but those known here.
fn decisions(names: &[String], rows: &[(usize, Vec<Json>)], text: usize, answer: usize) -> Decided {
    let word = |list: &[(&str, bool)], cell: &str| {
        (list.iter())
            .find(|w| w.0.eq_ignore_ascii_case(cell))
            .map(|w| w.1)
    };
    let says = |cells: &[Json], c: usize| cell(&cells[c]).unwrap_or_else(|| cells[c].tojson());
    let column = |column: usize| {
        // `is_accepted`, `Was accepted` and `Accepted?` are `accepted`.
        let name: String = (names[column].chars())
            .filter(|c| c.is_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let short = name.strip_prefix("is").or(name.strip_prefix("was"));
        let named = word(&DECISIONS, short.unwrap_or(&name));
        let (mut yes, mut empty) = (HashSet::new(), Vec::new());
        let (mut no, mut filled, mut odd) = (0, 0, None);
        for (line, cells) in rows {
            let cell = says(cells, column);
            if cell.is_empty() {
                empty.push(*line);
                continue;
            }
            filled += 1;
            let plain = || Some(word(&PLAIN, &cell)? == named?);
            match word(&DECISIONS, &cell).or_else(plain) {
                Some(true) => _ = yes.insert(*line),
                Some(false) => no += 1,
                None if UNDECIDED.iter().any(|u| u.eq_ignore_ascii_case(&cell)) => {}
                None => _ = odd.get_or_insert(*line),
            }
        }
        let known = yes.len() + no;
        // `rejected` can hold the worse answer, which is "No" where "Yes" is
        // the good one.
        let worse = named == Some(false)
            && (rows.iter()).all(|(_, c)| word(&PLAIN, &says(c, answer)).is_some());
        let sure = match named {
            Some(_) => known > 0 && !worse,
            None => STATUS.contains(&name.as_str()) && !yes.is_empty(),
        };
        if sure && odd.is_none() {
            // Who only marks the refused ones leaves the good ones empty.
            if named == Some(false) && yes.is_empty() {
                yes.extend(empty);
            }
            let good = match named {
                Some(true) => "yes",
                Some(false) => "no",
                None => "approved",
            };
            return Decided::By { column, good, yes };
        }
        match known > 0 && known * 2 >= filled && (no > 0 || named.is_some()) {
            true => Decided::Maybe { column, odd },
            false => Decided::No,
        }
    };
    let mut found = Decided::No;
    for c in (0..names.len()).filter(|&c| c != text && c != answer) {
        let new = column(c);
        if matches!(new, Decided::By { .. }) {
            return new;
        }
        if matches!(found, Decided::No) {
            found = new;
        }
    }
    found
}

/// The JSON object of a row's fields. An empty one is "".
fn fields<'a>(names: &[&str], values: impl Iterator<Item = &'a Json>) -> String {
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

/// The column with the text or the question and those with the answer:
/// those that the person named, or else the ones whose names say it.
fn columns(o: &Options, table: &Table) -> Result<(usize, Vec<usize>), String> {
    let names = &table.names;
    let find = |name: &String| {
        let at = (names.iter().position(|n| n == name))
            .or_else(|| names.iter().position(|n| n.eq_ignore_ascii_case(name)));
        at.ok_or_else(|| ask(o, table, &format!("{} has no column {name:?}", o.data)))
    };
    let mut text = o.text.as_ref().map(find).transpose()?;
    let mut labels = o.label.iter().map(find).collect::<Result<Vec<_>, _>>()?;
    if text.is_some_and(|t| labels.contains(&t)) {
        return Err(ask(o, table, "--text and --label name the same column"));
    }
    let known = |list: &[&str], not: &[usize]| {
        let is = |c: &usize, n: &str| names[*c].eq_ignore_ascii_case(n) && !not.contains(c);
        let all = || 0..names.len();
        (all().find(|c| is(c, list[0]))).or_else(|| {
            let mut some = all().filter(|c| list.iter().any(|n| is(c, n)));
            some.next().filter(|_| some.next().is_none())
        })
    };
    let named = |c: &usize| !names[*c].is_empty();
    let two: Vec<usize> = (0..names.len()).filter(named).collect();
    let other = |c: usize| (two.len() == 2).then(|| two[(two[0] == c) as usize]);
    if o.job == Job::Fields {
        text = text.or_else(|| known(&TEXTS, &labels));
        if labels.is_empty() {
            labels = (two.iter().copied()).filter(|&c| Some(c) != text).collect();
        }
    } else {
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
    let what = format!("frugl cannot tell which column of {} {what}", o.data);
    // A guess would teach a language model the number of a customer.
    if text.is_none() && of_numbers(table) {
        return Err(format!(
            "{} is a table of numbers and short words and has no column with texts, which this job \
             reads. A small model of numbers learns from such a table: \
             https://github.com/ambujone/frugl/blob/main/docs/guide.md#from-a-csv-table-to-a-model",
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
        over: Over::new(),
        from: format!("a question and its answer on each line with {sep:?} between them"),
        system: None,
        fields: Vec::new(),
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

    /// What [`decisions`] says of a table of 12 rows whose last column `name`
    /// has `cells` again and again: the lines that it keeps, or `None` for all
    /// and whether there is a doubt.
    fn decided(name: &str, answers: [&str; 2], cells: &[&str]) -> (Option<Vec<usize>>, bool) {
        let text = |s: &str| Json::Str(s.into());
        let row = |i: usize| {
            let q = format!("q {i}");
            let cells = [q.as_str(), answers[i % 2], cells[i % cells.len()]];
            (i + 2, cells.map(text).to_vec())
        };
        let names = ["question", "answer", name].map(String::from);
        let rows: Vec<_> = (0..12).map(row).collect();
        match decisions(&names, &rows, 0, 1) {
            Decided::No => (None, false),
            Decided::Maybe { .. } => (None, true),
            Decided::By { yes, .. } => {
                let mut yes: Vec<usize> = yes.into_iter().collect();
                yes.sort();
                (Some(yes), false)
            }
        }
    }

    #[test]
    fn a_column_of_decisions_keeps_the_accepted_rows() {
        for (name, cells) in [
            ("accepted", ["yes", "no", ""]),
            ("Accepted", ["TRUE", "FALSE", "pending"]),
            ("refused", ["0", "1", "1"]),
            ("approved", ["1.0", "0.0", ""]),
            ("status", ["approved", "rejected", "declined"]),
            ("status", ["approved", "rejected", "pending"]),
            ("is_accepted", ["true", "false", "false"]),
            ("Accepted?", ["Y", "N", "in review"]),
            // Only the refused ones have a mark.
            ("rejected", ["", "yes", "yes"]),
        ] {
            let got = decided(name, ["a", "b"], &cells);
            assert_eq!(got, (Some(vec![2, 5, 8, 11]), false), "{name} {cells:?}");
        }
    }

    /// No row of a table is lost to a column that may mean something else.
    #[test]
    fn a_column_that_may_be_no_decision_keeps_every_row() {
        for (name, cells, doubt) in [
            ("urgent", ["yes", "no", "no"], false),
            ("payment", ["declined", "paid", "paid"], false),
            ("approved", ["Bo", "Al", "Bo"], false),
            ("accepted_by", ["1", "0", "0"], false),
            ("status", ["approved", "closed", "closed"], false),
            ("rejected", ["worse 1", "worse 2", "No"], false),
            ("payment", ["approved", "declined", "declined"], true),
            ("accepted", ["1", "0", "7"], true),
            ("status", ["approved", "rejected", "done"], true),
        ] {
            let got = decided(name, ["a", "b"], &cells);
            assert_eq!(got, (None, doubt), "{name} {cells:?}");
        }
        // The worse answer to a question of yes or no.
        let got = decided("rejected", ["Yes", "No"], &["No", "Yes"]);
        assert_eq!(got, (None, true));
    }
}
