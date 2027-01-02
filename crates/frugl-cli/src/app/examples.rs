//! The examples that `frugl app` trains on: reading the user's file,
//! saying in plain words what is wrong with it, and keeping some aside.

use crate::datafile::{
    self, FEWEST, INSIDE, LABELS, NotText, TEXTS, chat, chat_line, first_few, object,
};
use crate::decided::{self, Decided, decisions};
use crate::folder::{self, Columns};
use crate::job::{lines, of_fields, rows_on};
use crate::right::{are_labels, fields};
use crate::table::{self, Stop, Table};
use frugl_train::json::Json;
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
    /// What the user should know about the rows, such as those left out.
    pub notes: Vec<String>,
    /// The columns of a table that make up a question.
    pub asks: Vec<String>,
    /// The columns of a table, for the folder of the run.
    pub columns: Option<Columns>,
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

impl Row {
    fn new(line: usize, question: &str, answer: &str) -> Row {
        Row {
            line,
            json: chat_line(None, question, answer),
            messages: vec![
                Message::new(Role::User, question),
                Message::new(Role::Assistant, answer),
            ],
            offered: String::new(),
        }
    }
}

/// What the user gave.
pub enum Given {
    Chats(Examples),
    Table(Picked),
}

/// A table and the columns that the user picked.
pub struct Picked {
    pub name: String,
    pub table: Table,
    /// What the page calls the columns, each with a name of its own.
    pub names: Vec<String>,
    /// Whether a line of the file names them.
    pub named: bool,
    /// What the model reads, and what it fills in once that is known.
    pub question: Vec<usize>,
    pub answer: Option<usize>,
    /// Whether the user picked the question. Until then it is the column with
    /// the most text.
    pub asked: bool,
    /// What to know of how it was read.
    read: Vec<String>,
}

/// Reads the user's file `bytes`: a conversation a line in OpenAI's chat
/// format, or a table (CSV or Excel). On failure says what is wrong, a
/// sentence or two for each problem.
pub fn read(name: &str, bytes: &[u8]) -> Result<Given, Vec<String>> {
    read_from(name, bytes, FEWEST)
}

/// A table to fill in.
pub struct ToFill {
    pub names: Vec<String>,
    /// The line with the names, if there is one.
    pub head: Option<usize>,
    /// The rows by their lines.
    pub rows: Vec<(usize, Vec<String>)>,
    /// What cuts the text into cells, `\0` for one column. Nothing in an Excel file.
    pub sep: Option<char>,
    /// What to know of how it was read, such as the lines that are no rows.
    pub notes: Vec<String>,
}

/// Reads the table `bytes` to fill it in. `asks` are the columns that the model reads,
/// which say whether the first line has the names, and `fills` is the one that it writes.
pub fn to_fill(
    name: &str,
    bytes: &[u8],
    asks: &[String],
    fills: &str,
) -> Result<ToFill, Vec<String>> {
    if let [ask] = asks
        && let Some(mut texts) = only_column(bytes, ask)
    {
        texts.retain(|t| !t.1.trim().is_empty());
        let named = |t: &(usize, String)| t.1.trim().eq_ignore_ascii_case(ask);
        let head = texts.first().filter(|t| named(t)).map(|t| t.0);
        if head.is_some() {
            texts.remove(0);
        }
        return Ok(ToFill {
            names: vec![ask.clone()],
            head,
            rows: texts.into_iter().map(|t| (t.0, vec![t.1])).collect(),
            sep: table::sheet(bytes).is_none().then_some('\0'),
            notes: Vec::new(),
        });
    }
    let Given::Table(mut table) = read_from(name, bytes, 1)? else {
        return Err(vec![
            "This is no spreadsheet. Give it an Excel or CSV file.".into(),
        ]);
    };
    let has = |t: &Picked| asks.iter().all(|a| table::called(&t.names, a).is_some());
    if !has(&table) {
        table.turn();
        if !has(&table) {
            table.turn();
            let missing = asks
                .iter()
                .find(|a| table::called(&table.names, a).is_none());
            return Err(vec![format!(
                "{name} has no column {:?}, which your AI reads. Its columns are {}. Write {0:?} \
                 above the right one in the spreadsheet.",
                missing.map_or("", String::as_str),
                crate::list(&table.names)
            )]);
        }
    }
    let used = asks.iter().map(String::as_str).chain([fills]);
    let used: Vec<usize> = used
        .filter_map(|n| table::called(&table.names, n))
        .collect();
    Table::results(&table.names, &table.table.open, &used).map_err(|e| vec![format!("{e}.")])?;
    let said = table.table.remarks.say(&used);
    table.read.extend(said.into_iter().map(|s| s + "."));
    let wrong = problems(&table.table);
    if !wrong.is_empty() {
        let them = "It left these lines as they are.".to_string();
        table.read.extend(std::iter::once(them).chain(wrong));
    }
    Ok(ToFill {
        head: table.named.then_some(table.table.first),
        names: table.names,
        rows: table.table.rows,
        sep: table.table.sep,
        notes: table.read,
    })
}

/// The texts of a file with one column, which are all that the model needs to fill in
/// another one. It is one also if the first line is only the name `ask`, whatever commas
/// the texts have.
fn only_column(bytes: &[u8], ask: &str) -> Option<Vec<(usize, String)>> {
    let first = |r: datafile::Record| (*r.0.start(), r.1.into_iter().next().unwrap_or_default());
    let one = |t: Result<Table, Stop>| matches!(t, Err(Stop::OneColumn));
    if let Some(sheet) = table::sheet(bytes) {
        one(Table::of_sheet(sheet.ok()?)).then_some(())?;
        let sheet = table::sheet(bytes)?.ok()?;
        return Some(sheet.records.into_iter().map(first).collect());
    }
    let text = datafile::any_text(bytes)?;
    // No text has this character, so each record is one cell.
    let named = (text.lines().next()).is_some_and(|l| l.trim().eq_ignore_ascii_case(ask));
    (named || !text.trim_start().starts_with(['[', '{']) && one(Table::of_text(&text)))
        .then(|| datafile::records(&text, '\0').map(first).collect())
}

/// As [`read`], for a table with `fewest` rows or more.
fn read_from(name: &str, bytes: &[u8], fewest: usize) -> Result<Given, Vec<String>> {
    let one = |s: &str| vec![s.to_string()];
    if let Some(sheet) = table::sheet(bytes) {
        let table = Table::of_sheet(sheet.map_err(|e| vec![format!("{name}: {e}.")])?);
        return picked(name, table, Vec::new(), fewest).map(Given::Table);
    }
    let old;
    let mut said = Vec::new();
    let text = match datafile::text(bytes) {
        Ok(text) => text,
        Err(NotText::Office) => {
            return Err(one(
                "This is an Excel file of the old kind (.xls) or it has a password. In Excel or \
                 Numbers save the table as .xlsx or CSV and drop that file here.",
            ));
        }
        Err(e) => {
            old = datafile::decoded(bytes).ok_or_else(|| match e {
                NotText::Line(line) => vec![format!(
                    "Line {line} has a character that frugl cannot read. Save the file as UTF-8 \
                     text."
                )],
                _ => one("The text is damaged. Save the file as CSV UTF-8."),
            })?;
            if let NotText::Line(line) = e {
                said.push(format!(
                    "The file is not in UTF-8, so frugl read it as one of an older Windows program. \
                     Do the letters on line {line} look wrong? Then save it as CSV UTF-8."
                ));
            }
            &old
        }
    };
    match text.trim_start().chars().next() {
        None => Err(one("The file is empty.")),
        Some('[') => Err(one(
            "The file is one JSON list. frugl reads one conversation on each line (JSONL).",
        )),
        Some('{') => {
            let mut e = split(name, chats(text)?)?;
            e.notes.splice(0..0, said);
            Ok(Given::Chats(e))
        }
        Some(_) => picked(name, Table::of_text(text), said, fewest).map(Given::Table),
    }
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
        match object(json).and_then(|v| {
            let (json, v) = if datafile::is_call(&v) {
                let chat = datafile::from_call(&v)?;
                (chat.tojson(), chat)
            } else {
                (json.to_string(), v)
            };
            Ok((json, chat(&v)?, datafile::offered(&v)))
        }) {
            Ok((json, messages, offered)) => rows.push(Row {
                line,
                json,
                messages,
                offered,
            }),
            Err(e) => problems.push(format!("Line {line}: {e}.")),
        }
    }
    sorted_out(rows, problems)
}

/// The names of the columns of `table`. Each stands for one column on the page
/// and in what the model reads.
fn called(table: &Table) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for (c, name) in table.names.iter().enumerate() {
        names.push(match name {
            n if n.is_empty() => format!("Column {}", c + 1),
            n if names.contains(n) => format!("{n} (column {})", c + 1),
            n => n.clone(),
        });
    }
    names
}

/// The table that was read, with a name for each column, and whether its first
/// line has them, as `names` says.
fn ready(
    table: Result<Table, Stop>,
    names: impl Fn(&Table) -> bool,
) -> Result<(Table, bool), Vec<String>> {
    let stop = |e| {
        vec![match e {
            Stop::Empty => "The file is empty.".into(),
            Stop::OneColumn => {
                "There is only one column. frugl needs one to read and one to fill in, such as a \
                 text and its category."
                    .into()
            }
            Stop::Line(line, what) => format!("Line {line}: {what}."),
        }]
    };
    let mut table = table.map_err(stop)?;
    let named = names(&table);
    match named {
        true => table.named().map_err(stop)?,
        false => table.turn(),
    }
    // Rows are in the text of that quote.
    if let Some((line, last)) = table.lost {
        return Err(vec![format!(
            "Line {line}: {INSIDE}. Lines {line} to {last} are one row until then."
        )]);
    }
    table.bad.sort_by_key(|b| b.line);
    Ok((table, named))
}

fn too_few(n: usize, what: &str) -> String {
    let (are, s) = if n == 1 { ("is", "") } else { ("are", "s") };
    format!(
        "There {are} {n} {what}{s}. frugl needs at least {FEWEST} and a few hundred work better."
    )
}

fn problems(table: &Table) -> Vec<String> {
    let bad = table.bad.iter();
    first_few(
        bad.map(|b| format!("Line {}: {}.", b.line, b.what))
            .collect(),
    )
}

/// The table of the file `name`, before the user picks its columns.
fn picked(
    name: &str,
    table: Result<Table, Stop>,
    mut read: Vec<String>,
    fewest: usize,
) -> Result<Picked, Vec<String>> {
    let (table, named) = ready(table, |t| !t.first_is_row())?;
    if table.bad.len() > table.rows.len() {
        return Err(problems(&table));
    }
    if table.rows.len() < fewest {
        return Err(vec![too_few(table.rows.len(), "row")]);
    }
    if !table.above.is_empty() && named {
        let one = table.above.len() == 1;
        read.push(format!(
            "Above the names of the columns {} {} ({}), which the AI does not read.",
            if one { "is" } else { "are" },
            if one { "a line" } else { "lines" },
            lines(&table.above)
        ));
    }
    let mut picked = Picked {
        name: name.into(),
        names: called(&table),
        table,
        named,
        question: Vec::new(),
        answer: None,
        asked: false,
        read,
    };
    picked.start();
    Ok(picked)
}

impl Picked {
    /// The columns before the user picks any. Only names that say it and a
    /// table of two columns leave no doubt.
    fn start(&mut self) {
        let names = &self.table.names;
        let answer = table::known(names, &LABELS, &[]);
        let text = table::known(names, &TEXTS, answer.as_slice());
        let other = || (names.len() == 2).then(|| usize::from(text != Some(1)));
        self.answer = answer.or_else(other);
        let question = text.or_else(|| self.table.longest(self.answer));
        (self.question, self.asked) = (question.into_iter().collect(), false);
    }

    /// Makes the line that names the columns a row, or the other way around.
    pub fn turn(&mut self) {
        self.table.turn();
        self.named = !self.named;
        self.names = called(&self.table);
        self.start();
    }

    /// Takes the columns that the user picked. Without a question it is the
    /// column with the most text. Fails if there are no such columns.
    pub fn pick(
        &mut self,
        question: Option<Vec<usize>>,
        answer: Option<usize>,
    ) -> Result<(), String> {
        let mut question = question.unwrap_or_default();
        question.sort_unstable();
        question.dedup();
        let there = |c: &usize| *c < self.table.names.len();
        let twice = answer.is_some_and(|a| question.contains(&a));
        if twice || !question.iter().chain(&answer).all(there) {
            return Err("there are no such columns here".into());
        }
        self.asked = !question.is_empty();
        self.question = match self.asked {
            true => question,
            false => self.table.longest(answer).into_iter().collect(),
        };
        self.answer = answer;
        Ok(())
    }

    /// What the model reads of a row. With several columns each has its name.
    fn question(&self, cells: &[String]) -> String {
        match self.question[..] {
            [c] => cells[c].clone(),
            ref all => Columns::named(all.iter().map(|&c| (&self.names[c], &cells[c][..]))),
        }
    }

    /// The examples in the columns `question` and `answer`.
    pub fn examples(&self, answer: usize) -> Result<Examples, Vec<String>> {
        let question = &self.question;
        let names = |all: &[usize]| {
            let all: Vec<String> = all
                .iter()
                .map(|&c| format!("{:?}", self.names[c]))
                .collect();
            crate::list(&all)
        };
        let (asked, given) = (names(question), names(&[answer]));
        let table = &self.table;
        let columns = [&question[..], &[answer]].concat();
        let read = [&question[..], &[answer]].concat();
        Table::results(&self.names, &table.open, &read).map_err(|e| vec![format!("{e}.")])?;
        let decided = decided_by(table, question, answer);
        let (mut rows, mut refused) = (Vec::new(), Vec::new());
        let (mut unasked, mut open) = (Vec::new(), Vec::new());
        for (line, cells) in &table.rows {
            if decided.refuses(*line) {
                refused.push(*line);
                continue;
            }
            match (self.question(cells), &cells[answer]) {
                (q, _) if q.is_empty() => unasked.push(*line),
                (_, a) if a.is_empty() => open.push(*line),
                (q, a) => rows.push(Row::new(*line, &q, a)),
            }
        }
        let mut notes = self.read.clone();
        notes.extend(table.remarks.say(&columns).into_iter().map(|s| s + "."));
        let texts = (table.rows.iter()).flat_map(|(l, r)| columns.iter().map(|&c| (*l, &*r[c])));
        notes.extend(table::odd_texts(texts).into_iter().map(|s| s + "."));
        let said = decided.say(&self.name, &table.names, &refused);
        notes.extend(said.map_err(|e| vec![e + "."])?.map(|s| s + "."));
        let it = |at: &[usize]| if at.len() == 1 { "it" } else { "them" };
        if !unasked.is_empty() {
            notes.push(format!(
                "{} nothing in {asked}, so the AI does not learn from {}.",
                with(&unasked),
                it(&unasked)
            ));
        }
        if !open.is_empty() {
            notes.push(format!(
                "{} nothing in {given}. The AI learns from the other rows and can fill {} in \
                 afterwards.",
                with(&open),
                it(&open)
            ));
        }
        if !self.table.bad.is_empty() {
            let n = self.table.bad.len();
            let s = if n == 1 { " is" } else { "s are" };
            notes.push(format!(
                "{n} row{s} left out. {}",
                problems(&self.table).join(" ")
            ));
        }
        let mut e = split(&self.name, rows).map_err(|e| [e, notes.clone()].concat())?;
        if self.names.len() > question.len() + 1
            && let Some(n) = e.notes.last_mut()
        {
            *n = format!(
                "{n} Only {} count here.",
                names(&[&question[..], &[answer]].concat())
            );
        }
        e.notes.splice(0..0, notes);
        e.asks = question.iter().map(|&c| self.names[c].clone()).collect();
        e.columns = Some(Columns {
            text: e.asks.clone(),
            labels: vec![self.names[answer].clone()],
        });
        Ok(e)
    }
}

/// How many rows are on the lines `at` and which, as the start of a sentence.
fn with(at: &[usize]) -> String {
    let (s, has) = if at.len() == 1 {
        ("", "has")
    } else {
        ("s", "have")
    };
    format!("{} row{s} ({}) {has}", at.len(), lines(at))
}

/// Which rows of `table` have an accepted answer in the column `answer`.
fn decided_by(table: &Table, question: &[usize], answer: usize) -> Decided {
    let answers: Vec<&str> = table.rows.iter().map(|r| &r.1[answer][..]).collect();
    let kind = (answer, are_labels(&answers));
    decisions(&table.names, &table.rows, question, kind, String::clone)
}

/// What [`asked`] gives.
type Asked = (Vec<Conversation>, Option<[String; 2]>, Vec<String>);

/// The rows of `table` as conversations that start with the
/// system message `system`, and the columns of the question and the answer if the
/// first line names them. Otherwise it is a row as well. With `accepted` it leaves out the answers that a
/// column of the file refuses, and the last text says which. The columns are those
/// that the model `learned` of another table or the ones whose names say it. A model
/// that gives the fields `known` has a column for each, or their JSON in one.
pub fn asked(
    table: Result<Table, Stop>,
    system: Option<&str>,
    accepted: bool,
    learned: Option<&Columns>,
    known: &[(String, Json)],
) -> Result<Asked, Vec<String>> {
    let same = |t: &Table, name: Option<&String>| table::called(&t.names, name?);
    let same_text = |t: &Table| same(t, learned.and_then(|l| l.text.first()));
    let same_label = |t: &Table| same(t, learned.and_then(|l| l.labels.first()));
    // `frugl new` and `frugl predict` choose the same columns. In a table of two
    // one name says enough.
    let objects = |t: &Table| -> Option<Vec<usize>> {
        let all = known.iter().map(|f| table::called(&t.names, &f.0));
        all.collect::<Option<Vec<_>>>()
            .filter(|all| !all.is_empty())
    };
    let pick = |t: &Table| {
        let text = same_text(t);
        if let Some(all) = objects(t) {
            let text = text.or_else(|| table::known(&t.names, &TEXTS, &all));
            return text.map(|text| (text, all[0]));
        }
        let answer = same_label(t).or_else(|| table::known(&t.names, &LABELS, text.as_slice()));
        let question = text.or_else(|| table::known(&t.names, &TEXTS, answer.as_slice()));
        match (question, answer) {
            (Some(q), Some(a)) => Some((q, a)),
            (Some(q), None) if t.names.len() == 2 => Some((q, 1 - q)),
            (None, Some(a)) if t.names.len() == 2 => Some((1 - a, a)),
            _ => None,
        }
    };
    // A question that is taken for a name would be missing in the score.
    let names = |t: &Table| {
        let has = |list: &[&str]| {
            (t.names.iter()).any(|n| list.iter().any(|k| n.eq_ignore_ascii_case(k)))
        };
        let text = has(&TEXTS) || same_text(t).is_some();
        let label = has(&LABELS) || same_label(t).is_some() || objects(t).is_some();
        let two = t.names.len() == 2 && table::like_names(&t.names);
        text && label || two && (text || label)
    };
    let (table, named) = ready(table, names)?;
    if let Some(wanted) = learned.map(|l| &l.text[0])
        && let Some(line) = table::names_below(&table.names, &table.rows, wanted)
    {
        return Err(vec![format!(
            "Line {line}: the name {wanted:?} is here, and another text above it may name the \
             columns. Take out the lines above it."
        )]);
    }
    if let Some(l) = learned.filter(|l| named && table.names.len() > 2 && l.text.len() == 1) {
        let one = |e| vec![e];
        folder::there(l.text.first(), &TEXTS, "the file", &table.names).map_err(one)?;
        // Fields have a check of their own.
        let label = l.labels.first().filter(|_| known.is_empty());
        folder::there(label, &LABELS, "the file", &table.names).map_err(one)?;
    }
    let (question, answer) = match pick(&table) {
        Some(columns) => columns,
        None if table.names.len() == 2 => (0, 1),
        None => {
            let them = match named {
                true => format!("it has the columns {}", table.names.join(", ")),
                false => format!("there are {} columns", table.names.len()),
            };
            return Err(vec![format!(
                "{them}. Name the one with the questions \"question\" and the one with the right \
                 answers \"answer\", and give no other column these names"
            )]);
        }
    };
    let several = match learned.map(|l| l.several("the file", &table.names)) {
        Some(at) => at.map_err(|e| vec![e])?,
        None => None,
    };
    let objects = objects(&table);
    let object = |r: &(usize, Vec<String>)| fields(&r.1[answer]).is_some();
    if objects.is_none() && !known.is_empty() && !table.rows.iter().any(object) {
        let gone = known
            .iter()
            .find(|f| table::called(&table.names, &f.0).is_none());
        return Err(vec![format!(
            "the model gives fields and there is no column {:?}. Give the file a column for each \
             field with the right values: {}",
            gone.map_or("", |f| &f.0),
            known
                .iter()
                .map(|f| &f.0[..])
                .collect::<Vec<_>>()
                .join(", ")
        )]);
    }
    let system = system.map(|s| Message::new(Role::System, s));
    let mut bad = problems(&table);
    if !named {
        let half = |line| format!("Line {line}: the question or the answer is empty.");
        bad.extend(table.above.iter().map(half));
    }
    let found = match accepted {
        true => {
            let others = objects.iter().flat_map(|all| &all[1..]);
            let texts = several.clone().unwrap_or(vec![question]);
            let read: Vec<usize> = others.copied().chain(texts).collect();
            decided_by(&table, &read, answer)
        }
        false => Decided::No,
    };
    if let Decided::Unknown { column, line, word } = &found {
        return Err(vec![format!(
            "Line {line}: {:?} has {word:?} there and frugl cannot tell if that answer is a good \
             one. Write yes or no in that column to ask the good ones only, or give it another \
             name to ask every row.",
            table.names[*column]
        )]);
    }
    let read = [question, answer];
    Table::results(&called(&table), &table.open, &read).map_err(|e| vec![format!("{e}.")])?;
    let (mut rows, mut refused) = (Vec::new(), Vec::new());
    for (line, cells) in &table.rows {
        if found.refuses(*line) {
            refused.push(*line);
            continue;
        }
        let object = objects.as_ref().map(|all| {
            let names: Vec<&str> = known.iter().map(|f| &f.0[..]).collect();
            let value = |(f, &c): (&(String, Json), &usize)| match f.1 {
                Json::Str(_) => Json::Str(cells[c].clone()),
                // A number of a JSONL file.
                _ => Json::parse(cells[c].as_bytes()).unwrap_or(Json::Str(cells[c].clone())),
            };
            let values: Vec<Json> = known.iter().zip(all).map(value).collect();
            of_fields(&names, values.iter())
        });
        let right = object.as_ref().unwrap_or(&cells[answer]);
        let whole = (learned.zip(several.as_ref()))
            .map(|(l, at)| Columns::named(l.text.iter().zip(at.iter().map(|&c| &cells[c][..]))));
        match (
            whole.as_ref().unwrap_or(&cells[question]).as_str(),
            &right[..],
        ) {
            ("", _) => bad.push(format!("Line {line}: the question is empty.")),
            (_, "") => bad.push(format!("Line {line}: the answer is empty.")),
            (q, a) => rows.push(Conversation {
                line: *line,
                messages: (system.iter().cloned())
                    .chain(Row::new(*line, q, a).messages)
                    .collect(),
                tools: Vec::new(),
            }),
        }
    }
    let left = match &found {
        Decided::By { columns, .. } if !refused.is_empty() => Some(format!(
            "It has {} that {}, so the score leaves them out",
            rows_on(&refused),
            decided::refuse(&table.names, columns)
        )),
        Decided::Maybe { column, .. } => Some(format!(
            "It has a column {:?} that may say which answers are good, but every row is asked. To ask the \
             good ones only, name that column \"accepted\" and write yes or no in each row",
            table.names[*column]
        )),
        _ => None,
    };
    match (bad.is_empty(), rows.is_empty(), left) {
        (false, ..) => Err(first_few(bad)),
        (_, true, Some(_)) => Err(vec!["it has only answers that were refused".into()]),
        (_, true, None) => Err(vec!["no row has a question and its answer".into()]),
        (.., left) => {
            let names = named.then(|| [question, answer].map(|c| table.names[c].clone()));
            let say = left.into_iter().chain(table.remarks.say(&read));
            Ok((rows, names, say.collect()))
        }
    }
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
    let mut seen = HashSet::new();
    let mut again = Vec::new();
    rows.retain(|r| {
        let new = seen.insert(format!("{:?}", (&r.messages, &r.offered)));
        if !new {
            again.push(r.line);
        }
        new
    });
    if rows.len() < FEWEST {
        return Err(vec![too_few(rows.len(), "different example")]);
    }
    let asked = |r: &Row| {
        let asked = last_learned(&r.messages).map_or(&[][..], |(_, asked)| asked);
        datafile::question(asked)
    };
    let once = datafile::asked_once(rows.iter().map(asked));
    let alone: HashSet<usize> = once.iter().copied().collect();
    let differ: Vec<usize> = (rows.iter().enumerate())
        .filter(|(i, _)| !alone.contains(i))
        .map(|(_, r)| r.line)
        .collect();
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
    let mut notes = Vec::new();
    if !again.is_empty() {
        let n = again.len();
        notes.push(format!(
            "{n} row{} ({}) {} the same question and answer as an earlier one, so the AI learns \
             each once.",
            if n == 1 { "" } else { "s" },
            lines(&again),
            if n == 1 { "has" } else { "have" }
        ));
    }
    if !differ.is_empty() {
        notes.push(format!(
            "{} rows ({}) have a question that comes again with another answer. The AI learns \
             all of them, so it can give either.",
            differ.len(),
            lines(&differ)
        ));
    }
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
        notes,
        asks: Vec::new(),
        columns: None,
        system,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The examples of a file, in the columns that its names or their number
    /// give away.
    fn take(bytes: &[u8]) -> Result<Examples, Vec<String>> {
        match read("f", bytes)? {
            Given::Chats(examples) => Ok(examples),
            Given::Table(t) => t.examples(t.answer.expect("an answer")),
        }
    }

    /// How many rows were in the file before.
    fn again(e: &Examples) -> usize {
        let note = e.notes.iter().find(|n| n.contains("as an earlier one"));
        note.map_or(0, |n| n.split(' ').next().unwrap().parse().unwrap())
    }

    fn problems(text: &str) -> Vec<String> {
        take(text.as_bytes()).unwrap_err()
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
        let e = take(text.as_bytes()).unwrap();
        assert_eq!((e.train.len() + e.kept.len(), again(&e)), (15, 2));
    }

    #[test]
    fn reads_a_table() {
        let text = csv(
            "Question, Answer\r\n\"one, \"\"two\"\"\nthree\",\"a\"\r\n\r\n",
            15,
        );
        let e = take(text.as_bytes()).unwrap();
        assert_eq!((e.train.len(), e.kept.len(), again(&e)), (14, 2, 0));
        assert_eq!(e.preview[0], ("one, \"two\"\nthree".into(), "a".into()));
        assert_eq!(e.preview[1], ("q0".into(), "a0".into()));
        // What it writes is what frugl train reads.
        for line in e.train.iter().chain(&e.kept) {
            assert_eq!(frugl_train::parse_chats(line.as_bytes()).unwrap().len(), 1);
        }
        // A quote inside a cell is a part of its text.
        let text = csv("question,answer\nShe said \"hi\" to me,greeting\n", 12);
        let e = take(text.as_bytes()).unwrap();
        assert_eq!(e.preview[0].0, "She said \"hi\" to me");
        // Other separators, a mark at the start and no names of columns.
        for sep in [";", "\t"] {
            let text = format!("\u{feff}{}", csv("", 12).replace(',', sep));
            let e = take(text.as_bytes()).unwrap();
            assert_eq!(e.train.len() + e.kept.len(), 12);
            assert_eq!(e.preview[0], ("q0".into(), "a0".into()));
        }
        // Excel's line that names the separator, and the line ends of its CSV
        // (Macintosh).
        for end in ["\n", "\r\n", "\r"] {
            let text = format!("sep=;\n{}", csv("question,answer\n", 12).replace(',', ";"));
            let e = take(text.replace('\n', end).as_bytes()).unwrap();
            assert_eq!(e.train.len() + e.kept.len(), 12, "{end:?}");
            assert_eq!(e.preview[0], ("q0".into(), "a0".into()));
            let e = take(format!("{text};x\n").replace('\n', end).as_bytes()).unwrap();
            assert!(e.notes[0].starts_with("1 row (line 15) has nothing in \"question\""));
        }
        // The separator is the one that the line names, also when a comma
        // would cut every row in two as well.
        for sep in [";", "|"] {
            let rows = csv("question, short;answer\n", 12).replace(",a", ", please;a");
            let text = format!("sep={sep}\n{}", rows.replace(';', sep));
            let e = take(text.as_bytes()).unwrap();
            assert_eq!(e.preview[0], ("q0, please".into(), "a0".into()), "{sep}");
        }
    }

    /// The names of the columns are no example, also with the answer first.
    /// A comma in a text does not end its cell in a file with semicolons.
    #[test]
    fn reads_a_table_of_any_shape() {
        for head in ["question,response", "Question,Category", "message,label"] {
            let e = take(csv(&format!("{head}\n"), 12).as_bytes()).unwrap();
            assert_eq!(e.train.len() + e.kept.len(), 12, "{head}");
        }
        let e = take(csv("answer,question\n", 12).as_bytes()).unwrap();
        assert_eq!(e.preview[0], ("a0".into(), "q0".into()));
        for sep in [";", "\t"] {
            let row = |i: usize| match i % 5 {
                0 => format!("q{i}, please{sep}a{i}\n"),
                _ => format!("q{i}{sep}a{i}\n"),
            };
            let text: String = (0..12).map(row).collect();
            let e = take(text.as_bytes()).unwrap();
            assert_eq!(e.train.len() + e.kept.len(), 12);
            assert_eq!(e.preview[0], ("q0, please".into(), "a0".into()));
        }
        // Nor does a semicolon in a file with commas.
        let row = |i| format!("Hello {i}; where is it,delivery\n");
        let text: String = (0..12).map(row).collect();
        let e = take(text.as_bytes()).unwrap();
        let first = ("Hello 0; where is it".into(), "delivery".into());
        assert_eq!(e.preview[0], first);
        // Nor do the lines of a quoted answer count as rows.
        let row = |i| format!("q{i},\"a {{\n\tb;\n\tc;\n\td;\n}}\"\n");
        let text: String = (0..12).map(row).collect();
        let e = take(text.as_bytes()).unwrap();
        assert_eq!(
            e.preview[0],
            ("q0".into(), "a {\n\tb;\n\tc;\n\td;\n}".into())
        );
    }

    #[test]
    fn says_what_is_wrong_and_on_which_line() {
        assert_eq!(problems(" \n"), ["The file is empty."]);
        assert!(problems("[{}]")[0].contains("one JSON list"));
        assert!(take(b"PK\x03\x04..").unwrap_err()[0].contains("the Excel file is damaged"));
        let e = take(b"a,b\nc,\x81\n").unwrap_err();
        assert!(e[0].starts_with("Line 2 has a character"), "{e:?}");
        assert!(problems(&"x\n".repeat(7))[0].starts_with("There is only one column."));
        // The other rows are good examples.
        let text = csv("text,label\n", 12) + "only one\na,b,c\n,x\ny, \n\n";
        assert_eq!(
            take(text.as_bytes()).unwrap().notes,
            [
                "1 row (line 16) has nothing in \"text\", so the AI does not learn from it.",
                "1 row (line 17) has nothing in \"label\". The AI learns from the other rows and can fill it in afterwards.",
                "2 rows are left out. Line 14: there is 1 cell and line 1 names 2 columns. Write \
                 a comma for each empty cell at its end. If a text goes on in the next line, put \
                 double quotes around it. Line 15: there are 3 cells \
                 and line 1 names 2 columns. Put double quotes around a text that has a comma in \
                 it.",
            ]
        );
        // All that follows is in the text of that quote.
        assert_eq!(
            problems(&(text + "\"open,z\n")),
            ["Line 19: a quoted text starts here and never ends. Add the missing \" at its end."]
        );
        // Most rows have a problem, so something is wrong with the file.
        let p = problems(&(csv("text,label\n", 1) + &"x,y,z\n".repeat(7)));
        assert_eq!((p.len(), &p[5][..]), (6, "And 2 more lines."));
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
        let call = |i: usize| {
            format!(
                r#"{{"messages": [{{"role": "user", "content": "q{i}"}}], "choices": [{{"message": {{"role": "assistant", "content": "a{i}"}}}}]}}"#
            ) + "\n"
        };
        let logs: String = (0..12).map(call).collect();
        let e = take(logs.as_bytes()).unwrap();
        assert_eq!(e.train.len() + e.kept.len(), 12);
        for line in e.train.iter().chain(&e.kept) {
            assert!(line.contains(r#""role": "assistant""#), "{line}");
            assert!(!line.contains("choices"), "{line}");
            assert_eq!(frugl_train::parse_chats(line.as_bytes()).unwrap().len(), 1);
        }
        let few = problems(&csv("", 4).repeat(5));
        assert!(
            few[0].starts_with("There are 4 different examples."),
            "{few:?}"
        );
        let same: String = (0..20).map(|i| format!("q,a{i}\n")).collect();
        assert!(problems(&same)[0].starts_with("Most questions are the same."));
    }

    /// The quotes of other programs would end a text early or join two rows,
    /// so they are a problem of their line. A row on one line is left out.
    /// One on several may have good rows in it, so the file has to change.
    #[test]
    fn a_quote_that_is_not_written_twice_is_a_problem() {
        for row in [
            r#""say \"hi\" now",a"#,
            r#""Hello" she said,a"#,
            "\"open,a\n\"next,b",
            "\"ends in \\\"\",a\n\"x\",b",
        ] {
            let text = csv("question,answer\n", 12) + row + "\nq,last\n";
            let said = take(text.as_bytes())
                .map_or_else(|p| p, |e| e.notes)
                .join(" ");
            let says = said.contains("Line 14: a quoted text ends and more");
            assert!(says, "{row}: {said}");
            assert_eq!(said.starts_with("Line 14"), row.contains('\n'), "{said}");
        }
        // One that never ends takes the rest of the file with it.
        let p = problems(&(csv("question,answer\n", 12) + "\"Hello\" she said,\"a\nq,b\n"));
        assert!(
            p[0].starts_with("Line 14: a quoted text starts here and never"),
            "{p:?}"
        );
        // A quoted path may end in a backslash, and space around it is fine.
        let text = csv("text,label\n\"in C:\\\" ,a\n \"b\"\"c\" , \"d\"\n", 12);
        let e = take(text.as_bytes()).unwrap();
        assert_eq!(e.preview[0], ("in C:\\".into(), "a".into()));
        assert_eq!(e.preview[1], ("b\"c".into(), "d".into()));
    }

    /// An empty answer teaches the model to say nothing, as in a table. An
    /// empty system message or result of a tool says nothing wrong.
    #[test]
    fn a_conversation_without_a_question_or_an_answer_is_a_problem() {
        let chat = |q: &str, a: &str| chat_line(Some(""), q, a) + "\n";
        let good: String = (0..12).map(|i| chat(&format!("q{i}"), "a")).collect();
        assert!(take(good.as_bytes()).is_ok());
        // One that is only context is not learned.
        let context = r#"{"messages": [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "weight": 0}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"}]}"#;
        assert!(take((good.clone() + &context.replace('\n', "") + "\n").as_bytes()).is_ok());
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
        let left_out = |second: &str| {
            let e = take(format!("{text}{second}").as_bytes()).unwrap();
            let left = format!("1 row is left out. Line 14: {}.", datafile::AGAIN);
            assert!(e.notes.contains(&left), "{:?}", e.notes);
        };
        left_out(&format!("\u{feff}{text}"));
        // Its names may have other capitals or another order, and a line that
        // names the separator is no row.
        left_out("Question, Answer\nq,a\n");
        let two = |second: &str| problems(&format!("{text}{second}"));
        let p = two("answer,question\na,q\n");
        assert_eq!(p, [format!("Line 14: {}.", datafile::ORDER)]);
        let sep = format!("sep=,\n{}", csv("", 12));
        let e = take(format!("{sep}{sep}").as_bytes()).unwrap();
        assert_eq!(again(&e), 12);
        let more = "\u{feff}\"x, y\",b\n";
        let e = take(format!("text,label\n{more}{more}{}", csv("", 12)).as_bytes()).unwrap();
        assert_eq!((&e.preview[0].0[..], again(&e)), ("x, y", 1));
    }

    /// The test is not in the training, and the same file gives the same
    /// test.
    #[test]
    fn keeps_a_test_aside() {
        let text = csv("", 400) + "q1,other\nq1,another\nq2,a2\n";
        let e = take(text.as_bytes()).unwrap();
        assert_eq!(
            (e.train.len(), e.kept.len(), again(&e)),
            (352, MOST_KEPT, 1)
        );
        let question = |l: &String| {
            let c = frugl_train::parse_chats(l.as_bytes()).unwrap();
            c[0].messages[0].content.clone()
        };
        let train: HashSet<String> = e.train.iter().map(question).collect();
        assert!(e.kept.iter().all(|l| !train.contains(&question(l))));
        assert_eq!(take(text.as_bytes()).unwrap().kept, e.kept);
        // A question in other letters or with more space is the same question.
        let upper: String = (0..200)
            .map(|i| match i % 2 {
                0 => format!("Q{i},b{i}\n"),
                _ => format!("\"q{i}\n\",b{i}\n"),
            })
            .collect();
        let e = take((csv("", 400) + &upper).as_bytes()).unwrap();
        let same = |l: &String| question(l).trim().to_lowercase();
        let train: HashSet<String> = e.train.iter().map(same).collect();
        let kept: Vec<String> = e.kept.iter().map(same).collect();
        assert_eq!(kept.len(), MOST_KEPT);
        assert!(kept.iter().all(|q| !train.contains(q)), "{kept:?}");
    }

    #[test]
    fn the_examples_of_the_page_are_good() {
        let own = |id| match super::super::own_example(id) {
            Some((Given::Chats(e), None)) => e,
            Some((Given::Table(t), Some(_))) => t.examples(1).unwrap(),
            _ => panic!("{id}"),
        };
        let e = own("pirates");
        assert_eq!((e.train.len() + e.kept.len(), again(&e)), (247, 0));
        assert_eq!(e.system, None);
        let e = own("requests");
        assert_eq!((e.train.len() + e.kept.len(), again(&e)), (254, 0));
        assert_eq!(e.asks, ["Request"]);
    }

    /// A table to fill in may have any number of rows, no names, no answers yet or only
    /// the texts.
    #[test]
    fn a_table_to_fill_in_needs_only_what_the_model_reads() {
        let fill = |text: &str, ask: &str| to_fill("t.csv", text.as_bytes(), &[ask.into()], "Kind");
        let t = fill("Nr;Request;Kind\n1;\"a; b\";\n", "request").unwrap();
        assert_eq!(t.names, ["Nr", "Request", "Kind"]);
        assert_eq!(t.rows, [(2, ["1", "a; b", ""].map(String::from).to_vec())]);
        assert_eq!((t.head, t.sep), (Some(1), Some(';')));
        for (text, head, lines) in [
            ("Request\nhello, you\nhi\n", Some(1), [2, 3]),
            ("\"hello, you\"\n\nhi\n", None, [1, 3]),
        ] {
            let t = fill(text, "Request").unwrap();
            let rows = lines.into_iter().zip(["hello, you", "hi"]);
            let rows: Vec<_> = rows.map(|(line, t)| (line, vec![t.to_string()])).collect();
            assert_eq!((t.head, t.rows, t.sep), (head, rows, Some('\0')));
            assert_eq!(t.names, ["Request"]);
        }
        let t = fill("a b c,x\nd e f,y\n", "Column 1").unwrap();
        assert_eq!((t.names.len(), t.rows.len(), t.head), (2, 2, None));
        let e = fill("Nr,Text\n1,a\n", "Request").err().unwrap().join("");
        assert!(e.contains("has no column \"Request\""), "{e}");
        assert!(e.contains("Write \"Request\" above"), "{e}");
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
        let e = take(text.join("\n").as_bytes()).unwrap();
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
            take(text.join("\n").as_bytes()).unwrap().system
        };
        assert_eq!(file(&|_| "Be short."), Some("Be short.".into()));
        assert_eq!(
            file(&|i| if i == 7 { "Be long." } else { "Be short." }),
            None
        );
        assert_eq!(take(csv("", 12).as_bytes()).unwrap().system, None);
    }

    fn table(text: &str) -> Picked {
        match read("f.csv", text.as_bytes()) {
            Ok(Given::Table(t)) => t,
            Ok(Given::Chats(_)) => panic!("not a table"),
            Err(e) => panic!("{e:?}"),
        }
    }

    #[test]
    fn two_columns_with_one_name_are_told_apart() {
        let text = csv("Note,Note\n", 12);
        let Given::Table(t) = read("f", text.as_bytes()).unwrap() else {
            panic!("no table");
        };
        assert_eq!(t.names, ["Note", "Note (column 2)"]);
    }

    /// Four columns with names that say little, as in the file of a first user.
    #[test]
    fn a_table_with_more_columns_waits_for_a_click() {
        let row = |i: usize| format!("2026-03-{:02},Taxi {i},{i}.50,Trip\n", i % 28 + 1);
        let rows: String = (0..20).map(row).collect();
        let mut t = table(&format!("Date,Description,Amount,Kind\n{rows}"));
        assert_eq!(
            (&t.question[..], t.answer, t.asked),
            (&[1][..], None, false)
        );
        t.pick(None, Some(3)).unwrap();
        assert_eq!((&t.question[..], t.answer), (&[1][..], Some(3)));
        let e = t.examples(3).unwrap();
        assert_eq!(e.preview[0], ("Taxi 0".into(), "Trip".into()));
        assert_eq!(e.asks, ["Description"]);
        // Several columns come with their names, in the order of the table.
        t.pick(Some(vec![2, 1]), Some(3)).unwrap();
        let e = t.examples(3).unwrap();
        assert_eq!(e.preview[1].0, "Description: Taxi 1\nAmount: 1.50");
        // The answer cannot be what the model reads.
        t.pick(None, Some(1)).unwrap();
        assert_eq!(t.question, [3]);
        for (question, answer) in [(vec![1], 1), (vec![9], 1), (vec![1], 9)] {
            assert!(t.pick(Some(question), Some(answer)).is_err());
        }
        // A name that says it needs no click.
        let t = table(&format!("Date,Description,Amount,Category\n{rows}"));
        assert_eq!((&t.question[..], t.answer), (&[1][..], Some(3)));
    }

    /// A row that says the same in the columns that count comes once, and the
    /// page says which columns those are.
    #[test]
    fn says_which_rows_it_leaves_out_and_why() {
        let row = |i: usize| format!("2026-03-{:02},Taxi {i},Trip\n", i + 1);
        let rows: String = (0..12).map(row).collect();
        let more =
            "2026-04-01,Taxi 3,Trip\n2026-04-02,Bus,\n2026-04-03,,Trip\n,,\n2026-04-04,Bus\n";
        let e = table(&format!("Date,Description,Category\n{rows}{more}"));
        assert_eq!(
            e.examples(2).unwrap().notes,
            [
                "1 row (line 16) has nothing in \"Description\", so the AI does not learn from it.",
                "1 row (line 15) has nothing in \"Category\". The AI learns from the other rows and can fill it in afterwards.",
                "1 row is left out. Line 18: there are 2 cells and line 1 names 3 columns. Write \
                 a comma for each empty cell at its end. If a text goes on in the next line, put \
                 double quotes around it.",
                "1 row (line 14) has the same question and answer as an earlier one, so the AI \
                 learns each once. Only \"Description\" and \"Category\" count here.",
            ]
        );
    }

    /// Excel in Germany writes semicolons and the letters of Windows, and the
    /// commas in its numbers cut nothing.
    #[test]
    fn reads_what_office_programs_write() {
        let row = |i: usize| format!("Fahrt {i} f\u{fc}r 5 \u{80};{i},50;Reise\r\n");
        let rows: String = (0..12).map(row).collect();
        let text = format!("Beschreibung;Betrag;Art\r\n{rows}");
        let old: Vec<u8> = text.chars().map(|c| c as u8).collect();
        let utf16: Vec<u8> = (text.replace('\u{80}', "\u{20ac}").encode_utf16())
            .flat_map(u16::to_le_bytes)
            .collect();
        for bytes in [old, [&b"\xff\xfe"[..], &utf16].concat(), utf16] {
            let Ok(Given::Table(t)) = read("f.csv", &bytes) else {
                panic!("no table");
            };
            assert_eq!(t.table.names, ["Beschreibung", "Betrag", "Art"]);
            assert_eq!(
                t.table.rows[1].1,
                ["Fahrt 1 f\u{fc}r 5 \u{20ac}", "1,50", "Reise"]
            );
        }
        // A title and empty rows above the names, and a column without one.
        let rows: String = (0..12).map(|i| format!("Taxi {i},x,Trip\n")).collect();
        for title in ["Expenses 2026,,\n,,\n", "Expenses 2026\n\n"] {
            let t = table(&format!("{title}What,,Kind\n{rows}"));
            assert_eq!(t.names, ["What", "Column 2", "Kind"], "{title}");
            assert_eq!(t.table.first, 3);
        }
    }

    /// An answer that somebody refused or did not decide on is not learned, as
    /// in `frugl new --job answers`.
    #[test]
    fn learns_only_the_answers_that_were_accepted() {
        let says = ["yes", "no", "pending"];
        let row = |i: usize| format!("q{i},{},a{i}\n", says[i % 3]);
        let rows: String = (0..36).map(row).collect();
        let t = table(&format!("question,Accepted?,answer\n{rows}"));
        let e = t.examples(2).unwrap();
        let learned: Vec<&String> = e.train.iter().chain(&e.kept).collect();
        assert_eq!(learned.len(), 12);
        for i in (0..36).filter(|i| i % 3 != 0) {
            let refused = format!("\"a{i}\"");
            assert!(!learned.iter().any(|l| l.contains(&refused)), "{i}");
        }
        let note = "Left out 24 rows (lines 3, 4, 6, 7, 9 and 19 more) that \"Accepted?\" does not \
                    accept. To learn them too, take that column out.";
        assert_eq!(e.notes[0], note);
        // A column that the user picks says nothing of the answer.
        for (question, answer) in [(vec![0], 1), (vec![0, 1], 2)] {
            let mut t = table(&format!("question,Accepted?,answer\n{rows}"));
            t.pick(Some(question), Some(answer)).unwrap();
            let e = t.examples(answer).unwrap();
            assert_eq!(e.train.len() + e.kept.len(), 36);
        }
        // One with another word may refuse the answer, so the person has to say.
        let more = format!("question,accepted,answer\n{rows}q,maybe,a\n");
        let Err(p) = table(&more).examples(2) else {
            panic!("maybe is no yes");
        };
        assert!(
            p[0].contains("line 38: \"accepted\" has \"maybe\" there"),
            "{p:?}"
        );
        let no = rows.replace("yes", "no");
        let Err(p) = table(&format!("question,accepted,answer\n{no}")).examples(2) else {
            panic!("no answer is good");
        };
        assert!(
            p[0].starts_with("\"accepted\" accepts no row of f.csv"),
            "{p:?}"
        );
    }

    /// `frugl score --test` asks the column that `frugl new` learned and never one
    /// of two that could be it.
    #[test]
    fn a_score_reads_the_columns_that_were_learned() {
        let first = |text: &str, learned: Option<[&str; 2]>| {
            let learned = learned.map(|[text, label]| Columns {
                text: text.split('+').map(String::from).collect(),
                labels: vec![label.into()],
            });
            let (rows, named, _) = asked(Table::of_text(text), None, true, learned.as_ref(), &[])?;
            assert!(named.is_some() && rows.len() == 1, "{text}");
            let [q, a] = [0, 1].map(|i| rows[0].messages[i].content.clone());
            Ok::<_, Vec<String>>((q, a))
        };
        for text in [
            "comment,text,label\nc,q,a\n",
            "comment,text,category,label\nc,q,x,a\n",
            "category,comment,Text,Label\nx,c,q,a\n",
            "id,review,sentiment\n1,q,a\n",
            "said,label\nq,a\n",
            "sentiment,said\na,q\n",
        ] {
            assert_eq!(first(text, None), Ok(("q".into(), "a".into())), "{text}");
        }
        // What the model learned comes before the usual names.
        for text in [
            "subject,message,topic,team\nq,x,x,a\n",
            "message,label,Team,Subject\nx,x,a,q\n",
            "subject,message,label\nq,x,a\n",
            "text,topic,team\nq,x,a\n",
            "comment,text,label\nx,q,a\n",
        ] {
            let row = first(text, Some(["subject", "team"]));
            assert_eq!(row, Ok(("q".into(), "a".into())), "{text}");
        }
        // A `message` is no `subject` and a `topic` no `team`.
        for (text, gone) in [
            ("id,message,team\n1,x,a\n", "subject"),
            ("subject,topic,other\nq,x,a\n", "team"),
        ] {
            let e = first(text, Some(["subject", "team"])).unwrap_err().concat();
            let want = format!("the model learned the column {gone:?} and the file has no single");
            assert!(e.starts_with(&want), "{e}");
        }
        // A run of the page can read several, each after its name.
        let both = Some(["Mail+Notes", "team"]);
        let row = first("id,notes,Mail,Team\n1,n,q,a\n", both);
        assert_eq!(row, Ok(("Mail: q\nNotes: n".into(), "a".into())));
        let row = first("Notes,Mail,Team\n,q,a\n", both);
        assert_eq!(row, Ok(("Mail: q".into(), "a".into())));
        let e = first("Mail,Team\nq,a\n", both).unwrap_err().concat();
        assert!(e.contains("no single column \"Notes\""), "{e}");
        for text in [
            "text,label,label\nq,x,a\n",
            "Text,text,label\nx,q,a\n",
            "comment,review,label\nx,q,a\n",
            "text,topic,category\nq,x,a\n",
        ] {
            let e = first(text, None).unwrap_err().concat();
            assert!(e.contains("Name the one with the questions"), "{text} {e}");
        }
    }

    /// A model that gives fields is asked for all of them and never compared with one.
    #[test]
    fn a_score_of_fields_reads_a_column_for_each() {
        let known = fields(r#"{"item":"","n":1}"#).unwrap();
        let first = |text: &str| {
            let (rows, named, _) = asked(Table::of_text(text), None, true, None, &known)?;
            assert!(named.is_some());
            let [q, a] = [0, 1].map(|i| rows[0].messages[i].content.clone());
            Ok::<_, Vec<String>>((q, a))
        };
        let want = (String::from("q"), String::from(r#"{"item":"a, b","n":2}"#));
        for text in [
            "n,text,Item,category\n2,q,\"a, b\",x\n",
            "text,label\nq,\"{\"\"item\"\":\"\"a, b\"\",\"\"n\"\":2}\"\n",
        ] {
            assert_eq!(first(text), Ok(want.clone()), "{text}");
        }
        for text in ["text,item\nq,a\n", "text,item,category\nq,a,x\n"] {
            let e = first(text).unwrap_err().concat();
            assert!(e.contains("there is no column \"n\""), "{e}");
        }
    }

    /// `frugl score --test` counts no answer as right that somebody refused, and
    /// takes each answer of another tool.
    #[test]
    fn a_refused_answer_is_not_the_right_one() {
        let text = "question,answer,accepted\nq1,a1,yes\nq1,b1,no\nq2,b2,no\n";
        let (rows, _, left) = asked(Table::of_text(text), None, true, None, &[]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].messages[1].content, "a1");
        let said = "It has 2 rows (lines 3 and 4) that \"accepted\" does not accept, ";
        assert!(left[0].starts_with(said));
        let doubt = asked(
            Table::of_text(&text.replace("yes", "maybe")),
            None,
            true,
            None,
            &[],
        )
        .unwrap_err();
        let want = "Line 2: \"accepted\" has \"maybe\" there";
        assert!(doubt[0].starts_with(want), "{doubt:?}");
        assert_eq!(
            asked(Table::of_text(text), None, false, None, &[])
                .unwrap()
                .0
                .len(),
            3
        );
        let none = asked(
            Table::of_text(&text.replace("yes", "no")),
            None,
            true,
            None,
            &[],
        )
        .unwrap_err();
        assert!(
            none[0].contains("only answers that were refused"),
            "{none:?}"
        );
    }
}
