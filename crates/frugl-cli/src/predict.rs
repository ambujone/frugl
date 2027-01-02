//! `frugl predict`: a file or a folder of new texts in and a table with one more
//! column out, the answer that a trained model gives to each text, and one for
//! each field of the answer. For a program with data in columns, new rows in and
//! what the model predicts for each out.

use crate::datafile::{self, INSIDE, Quotes, TEXTS, called, names_again, records, shared_system};
use crate::folder::{self, Columns};
use crate::help::unknown_option;
use crate::job::{ends_in, in_files, is_text_file, lines, read_text};
use crate::options::{Backend, Common, check_files, check_output, check_writable};
use crate::predicted::{predicted, prune};
use crate::program::program_dir;
use crate::right::{fields, label_tokens, meaning, reply_tokens};
use crate::sample::{SAMPLE_ROWS, open_params, reply_rows, with_logits};
use crate::xlsx::Sheet;
use crate::{file_error, list, score, shell_arg, table};
use frugl_front::Module;
use frugl_ir::{DType, Node, NodeId, Op, Output};
use frugl_train::json::Json;
use frugl_train::{
    Conversation, Message, Role, Source, Stop, TokenSampling, Told, Trainer, last_learned,
    safetensors, write_bytes,
};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The name of the new column.
const COLUMN: &str = "predicted";

/// The most tokens that the rows of the model hold together, as each takes
/// memory for its whole context.
const HELD: usize = SAMPLE_ROWS * 1024;

/// The most tokens of a text for which the context of the program grows.
const LONGEST: usize = 8192;

/// A file of new texts, which gets more columns.
pub struct Texts {
    /// What is before the first row of the file with the answers.
    pub head: String,
    pub sep: char,
    /// What ends a line.
    pub end: &'static str,
    /// The line, the cells and the text of each row.
    pub rows: Vec<(usize, Vec<String>, String)>,
}

impl Texts {
    /// Those of the file `file`, as [`Texts::read`], or of the folder `file` with
    /// a text in each file.
    pub fn open(
        file: &str,
        column: Option<&str>,
        learned: Option<&Columns>,
        added: &[&str],
    ) -> Result<Texts, String> {
        if let Some(l) = learned.filter(|l| l.text.len() > 1) {
            let table = !Path::new(file).is_dir() && !ends_in(file, &["txt"]);
            if column.is_some() || !table {
                return Err(format!(
                    "the model learned to read the columns {} together. Give it a table that has \
                     them all, without --text",
                    l.shown()
                ));
            }
        }
        if Path::new(file).is_dir() {
            return Texts::files(Path::new(file), column, added);
        }
        let mut bytes = std::fs::read(file).map_err(|e| file_error(Path::new(file), &e))?;
        // What `echo TEXT > new.txt` writes in the PowerShell of Windows.
        if let Some(wide) = bytes.strip_prefix(&[0xff, 0xfe]) {
            let wide: Vec<u16> = (wide.as_chunks::<2>().0.iter())
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            bytes = String::from_utf16_lossy(&wide).into_bytes();
        }
        let mut texts = match table::sheet(&bytes) {
            Some(sheet) => {
                let sheet = sheet.map_err(|e| format!("{file}: {e}"))?;
                Texts::of_sheet(file, sheet, column, learned, added)?
            }
            None => Texts::read(file, read_text(file, &bytes)?, column, learned, added)?,
        };
        in_files(
            Path::new(file),
            texts.rows.iter_mut().map(|r| (r.0, &mut r.2)),
        )?;
        // By this mark Excel knows the letters of the file.
        if bytes.starts_with("\u{feff}".as_bytes()) {
            texts.head.insert(0, '\u{feff}');
        }
        Ok(texts)
    }

    /// Those of the text files in the folder `dir` and in the folders inside it, in the
    /// order of their names.
    fn files(dir: &Path, column: Option<&str>, added: &[&str]) -> Result<Texts, String> {
        let shown = dir.display();
        if column.is_some() {
            return Err(format!("{shown} is a folder of texts and has no columns"));
        }
        let Folder { texts, others } = Folder::read(dir)?;
        let inside = texts.iter().filter(|(name, _)| name.contains('/')).count();
        if let Some(note) = not_read(&others) {
            eprintln!("note: {shown} has {note}");
        }
        if texts.is_empty() {
            return Err(format!(
                "the folder {shown} has no text files (.txt or .md)"
            ));
        }
        if inside > 0 {
            let n = texts.len();
            eprintln!("note: {inside} of the {n} texts of {shown} are in folders inside it");
        }
        let read = |(i, (name, path)): (usize, (String, PathBuf))| {
            let bytes = std::fs::read(&path).map_err(|e| file_error(&path, &e))?;
            let text = read_text(&path.display().to_string(), &bytes)?
                .trim()
                .to_string();
            // Its line in the table that comes out.
            Ok((i + 2, vec![name], text))
        };
        let rows = texts.into_iter().enumerate().map(read);
        Ok(Texts {
            head: row(&["file".to_string()], added, ',', "\n"),
            sep: ',',
            end: "\n",
            rows: rows.collect::<Result<_, String>>()?,
        })
    }

    /// Those of the `sheet` of the Excel file `name`, as [`Texts::read`] gives those of a
    /// table. What comes out is a CSV file.
    fn of_sheet(
        name: &str,
        sheet: Sheet,
        column: Option<&str>,
        learned: Option<&Columns>,
        added: &[&str],
    ) -> Result<Texts, String> {
        if let Some(&(at, line)) = sheet.open.first() {
            return Err(format!("{name}: {}", crate::xlsx::no_result(at, line)));
        }
        // A sheet with one column has no titles to tell from its texts.
        let named = |r: &datafile::Record| {
            let is = |n: &String| match column {
                Some(column) => table::same(n, column),
                None => is_known(n, learned),
            };
            r.1.iter().any(is)
        };
        let guess = match sheet.records.iter().all(|r| table::filled(&r.1) < 2) {
            true => 0,
            false => table::names_of(&sheet),
        };
        let above = sheet.records[..guess].iter().position(named);
        let above = above.unwrap_or(guess);
        let first = (sheet.records.get(above)).map_or(0, |r| *r.0.start());
        let remarks = table::Remarks::of_sheet(&sheet).below(first);
        let mut all: Vec<(usize, Vec<String>)> = (sheet.records.into_iter())
            .map(|(at, cells, _)| (*at.start(), cells))
            .collect();
        // A person sees the value of merged cells in each of them.
        for (c, first, last) in sheet.merged {
            let from = all.partition_point(|r| r.0 < first);
            let value = all
                .get(from)
                .filter(|r| r.0 == first)
                .and_then(|r| r.1.get(c).cloned());
            // The names of the columns stay names.
            let Some(value) = value.filter(|_| from > above) else {
                continue;
            };
            for (_, cells) in all[from + 1..].iter_mut().take_while(|r| r.0 <= last) {
                if cells[c].is_empty() {
                    cells[c].clone_from(&value);
                }
            }
        }
        let form = Form {
            sep: ',',
            end: "\n",
            says: String::new(),
            above,
            remarks,
        };
        Texts::of_rows(name, all, form, column, learned, added)
    }

    /// Those of the file `name` with the content `text`, in the column `column`
    /// or the one like that of the table that the model learned or the one that its
    /// name gives away. The file gets the columns `added`.
    fn read(
        name: &str,
        text: &str,
        column: Option<&str>,
        learned: Option<&Columns>,
        added: &[&str],
    ) -> Result<Texts, String> {
        let end = if text.contains("\r\n") { "\r\n" } else { "\n" };
        if ends_in(name, &["txt"]) {
            if column.is_some() {
                return Err(format!("{name} is a text on each line and has no columns"));
            }
            let lines = text.lines().map(str::trim).enumerate();
            let rows = (lines.filter(|l| !l.1.is_empty()))
                .map(|(i, l)| (i + 1, vec![l.to_string()], l.to_string()))
                .collect();
            return Ok(Texts {
                head: row(&["text".to_string()], added, ',', end),
                sep: ',',
                end,
                rows,
            });
        }
        if text.trim_start().starts_with('{') {
            return Err(format!(
                "{name} has JSON objects and frugl predict reads a table (CSV) or a .txt file with a \
                 text on each line. frugl sample --prompts answers a file with {{\"prompt\": \"TEXT\"}} \
                 on each line"
            ));
        }
        let first = |sep| records(text, sep).next().map_or(0, |r| r.1.len());
        let named = datafile::separator(text);
        let mut sep = named.unwrap_or_else(|| {
            let more = |sep, s| if first(s) > first(sep) { s } else { sep };
            [';', '\t'].into_iter().fold(',', more)
        });
        let known = |n: &str| is_known(n, learned);
        // The names may be below a title or have bars between them.
        let texts = |cells: &[String]| {
            let is = |n: &String| match column {
                Some(column) => table::same(n, column),
                None => known(n),
            };
            cells.iter().any(is)
        };
        let mut above = 0;
        if !records(text, sep).next().is_some_and(|r| texts(&r.1))
            && let Some((cut, at)) = table::cut(text)
            && let Some((_, names, _)) = records(text, cut).nth(at)
            && match at {
                0 => first(cut) > first(sep) && (texts(&names) || table::like_names(&names)),
                _ => texts(&names) && table::like_names(&names),
            }
        {
            (sep, above) = (cut, at);
        }
        // In a file with one column a comma is part of a text. No text has
        // this sign in it.
        let alone = above == 0 && first(sep) == 1;
        let mut all = Vec::new();
        let mut next = None;
        for (at, cells, quotes) in records(text, if alone { '\0' } else { sep }) {
            let line = *at.start();
            // An empty cell of a sheet with one column is an empty line. Its row
            // stays, so that the answers stay next to their rows.
            let gap = next.replace(at.end() + 1).filter(|_| alone);
            all.extend((gap.unwrap_or(line)..line).map(|l| (l, vec![String::new()])));
            match quotes {
                Quotes::Good => all.push((line, cells)),
                Quotes::Open => {
                    return Err(format!(
                        "{name} line {line}: a quoted text starts here and never ends. Add the \
                         missing \" at its end"
                    ));
                }
                Quotes::Inside => return Err(format!("{name} line {line}: {INSIDE}")),
            }
        }
        let says = named.map_or(String::new(), |c| format!("sep={c}{end}"));
        let form = Form {
            sep,
            end,
            says,
            above,
            remarks: table::Remarks::default(),
        };
        Texts::of_rows(name, all, form, column, learned, added)
    }

    /// Those in the rows `all` of the file `name`, which come with their lines.
    fn of_rows(
        name: &str,
        mut all: Vec<(usize, Vec<String>)>,
        form: Form,
        column: Option<&str>,
        learned: Option<&Columns>,
        added: &[&str],
    ) -> Result<Texts, String> {
        let Form {
            sep,
            end,
            says,
            above,
            mut remarks,
        } = form;
        if all.is_empty() {
            return Err(format!("{name} is empty"));
        }
        let alone = above == 0 && all[0].1.len() == 1;
        let known = |n: &str| is_known(n, learned);
        let titles: Vec<(usize, Vec<String>)> = all.drain(..above).collect();
        // Several words are a text and no name.
        let is_text = |n: &str| !known(n) && n.split_whitespace().count() > 2;
        let no_name = alone && column.is_none() && is_text(&all[0].1[0]);
        let (at, names) = match no_name {
            true => (1, vec!["text".to_string()]),
            false => all.remove(0),
        };
        let wanted = column.or(learned.map(|l| &l.text[0][..])).unwrap_or("text");
        let above = if no_name { &[] } else { &names[..] };
        if let Some(line) = table::names_below(above, &all, wanted) {
            return Err(format!(
                "{name} has the name {wanted:?} on line {line} and another text above it that may \
                 name the columns. Take out the lines above line {line}{}",
                match alone {
                    true => ", or save the file as .txt if all its lines are texts",
                    false => "",
                }
            ));
        }
        if alone && column.is_none() && !known(&names[0]) {
            eprintln!(
                "note: the first line of {name}, {:?}, counts as the name of the column. If it is a \
                 text save the file as .txt",
                names[0]
            );
        }
        let again = |cells: &Vec<String>| (names.len() > 1).then(|| names_again(&names, cells))?;
        if let Some((line, what)) = all.iter().find_map(|(l, c)| Some((l, again(c)?))) {
            return Err(format!("{name} line {line}: {what}"));
        }
        let several = learned.map_or(Ok(None), |l| l.several(name, &names))?;
        let text_at = match (&several, learned) {
            (Some(all), _) => all[0],
            (None, l) => {
                if names.len() > 1 && column.is_none() {
                    folder::there(l.map(|l| &l.text[0]), &TEXTS, name, &names)?;
                }
                text_column(name, &names, column, l.map(|l| &l.text[0][..]))?
            }
        };
        if learned.is_none() && column.is_none() && names.len() > 1 {
            eprintln!(
                "note: the model does not say which column it learned, so the texts of {name} are \
                 those in {:?}. --text NAME takes another one",
                names[text_at]
            );
        }
        if let Some(again) = added.iter().find(|a| names.iter().any(|n| n.trim() == **a)) {
            return Err(format!(
                "{name} already has a column {again:?}. Give it another name or take it out"
            ));
        }
        // Some programs end each row with a separator, as `frugl new` knows.
        for (_, cells) in &mut all {
            let more = cells.iter().skip(names.len());
            if more.into_iter().all(|c| c.trim().is_empty()) {
                cells.truncate(names.len());
            }
        }
        if let Some((line, cells)) = all.iter().find(|r| r.1.len() != names.len()) {
            return Err(format!(
                "{name} line {line}: there are {} cells and line {at} names {} columns. Put \
                 double quotes around a text that has {} in it",
                cells.len(),
                names.len(),
                called(sep)
            ));
        }
        let texts = (all.iter()).map(|(line, cells)| (*line, &*cells[text_at]));
        for said in table::odd_texts(texts.clone()) {
            eprintln!("note: {name}: {said}");
        }
        // The table that comes out keeps such cells.
        let fails = table::failures(&all);
        let cell = |&(i, c): &(usize, usize)| (c, all[i].0, all[i].1[c].clone());
        let read = several.clone().unwrap_or(vec![text_at]);
        remarks.failed = fails.iter().map(cell).collect();
        for said in remarks.say(&read) {
            eprintln!("note: {name}: {said}");
        }
        let fails: HashSet<(usize, usize)> = fails.into_iter().collect();
        let titles: String = titles.iter().map(|t| row(&t.1, &[], sep, end)).collect();
        Ok(Texts {
            head: format!("{says}{titles}{}", row(&names, added, sep, end)),
            sep,
            end,
            rows: (all.into_iter())
                .enumerate()
                .map(|(i, (line, cells))| {
                    let value = |&c: &usize| match fails.contains(&(i, c)) {
                        true => "",
                        false => &cells[c][..],
                    };
                    let text = match (&several, learned) {
                        // Errors alone ask nothing.
                        (Some(all), _)
                            if all.iter().all(|c| value(c).trim().is_empty())
                                && all.iter().any(|c| fails.contains(&(i, *c))) =>
                        {
                            String::new()
                        }
                        (Some(all), Some(l)) => {
                            Columns::named(l.text.iter().zip(all.iter().map(value)))
                        }
                        _ => value(&text_at).trim().to_string(),
                    };
                    (line, cells, text)
                })
                .collect(),
        })
    }
}

/// How a table is written: what cuts its cells and ends its lines, the line that names
/// `sep`, how many rows are above the names of the columns and what to say of it.
struct Form {
    sep: char,
    end: &'static str,
    says: String,
    above: usize,
    remarks: table::Remarks,
}

/// Whether the name `n` of a column says that it has the texts.
fn is_known(n: &str, learned: Option<&Columns>) -> bool {
    let mut all = TEXTS.into_iter().chain(learned.map(|l| &l.text[0][..]));
    all.any(|t| table::same(n, t))
}

/// What a folder of texts has, with the names in it, which have a `/` after each folder
/// on every system, in their order.
struct Folder {
    texts: Vec<(String, PathBuf)>,
    /// What frugl does not read.
    others: Vec<String>,
}

impl Folder {
    /// Reads the names in `dir` and in the folders inside it. A link is followed only to
    /// a file in `dir`, so the texts are those of `dir` and no folder has itself inside.
    fn read(dir: &Path) -> Result<Folder, String> {
        let root = dir.canonicalize().map_err(|e| file_error(dir, &e))?;
        let (mut texts, mut others) = (Vec::new(), Vec::new());
        let mut todo = vec![(String::new(), dir.to_path_buf())];
        while let Some((at, folder)) = todo.pop() {
            let error = |e: std::io::Error| file_error(&folder, &e);
            for entry in std::fs::read_dir(&folder).map_err(error)? {
                let entry = entry.map_err(error)?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') {
                    continue;
                }
                let (path, name) = (entry.path(), format!("{at}{name}"));
                let kind = entry.file_type().map_err(error)?;
                let here = |p: PathBuf| p.starts_with(&root) && p.is_file();
                let file = match kind.is_symlink() {
                    true => path.canonicalize().is_ok_and(here),
                    false => kind.is_file(),
                };
                match () {
                    _ if kind.is_dir() => todo.push((name + "/", path)),
                    _ if file && is_text_file(&name) => texts.push((name, path)),
                    _ => others.push(name),
                }
            }
        }
        texts.sort();
        others.sort();
        Ok(Folder { texts, others })
    }
}

/// The text files of the folder `dir`. None if it is no folder.
pub fn files_in(dir: &Path) -> Vec<PathBuf> {
    let all = Folder::read(dir).map_or(Vec::new(), |f| f.texts);
    all.into_iter().map(|t| t.1).collect()
}

/// What to say of the names `others` in a folder of texts, if there are any.
fn not_read(others: &[String]) -> Option<String> {
    let (n, first) = (others.len(), others.first()?);
    let s = if n == 1 { "" } else { "s" };
    Some(format!(
        "{n} other name{s}, such as {first}, and frugl does not read what is in there. Texts are \
         the files that end in .txt or .md, without links out of the folder"
    ))
}

/// Which of the columns `names` of the file `name` has the texts.
fn text_column(
    name: &str,
    names: &[String],
    column: Option<&str>,
    learned: Option<&str>,
) -> Result<usize, String> {
    let shown: Vec<&str> = names.iter().map(|n| n.trim()).collect();
    // The column that is called `n`, with other capitals only if none has these.
    let is = |n: &str| {
        let all = |same: &dyn Fn(&str) -> bool| -> Vec<usize> {
            (0..names.len()).filter(|&c| same(shown[c])).collect()
        };
        let mut all = match &all(&|c| c == n)[..] {
            [] => all(&|c| table::same(c, n)),
            exact => exact.to_vec(),
        };
        match all.len() {
            0 | 1 => Ok(all.pop()),
            _ => Err(format!(
                "{name} has two columns with the name {n:?}. Give one of them another name"
            )),
        }
    };
    if let Some(column) = column {
        return is(column)?.ok_or_else(|| {
            format!(
                "{name} has no column {column:?}. Its columns are {}",
                list(&shown)
            )
        });
    }
    if let Some(same) = learned.and_then(|n| table::called(names, n)) {
        return Ok(same);
    }
    // Without --text a name in other capitals is as good.
    let usual = |list: &[&str]| -> Vec<usize> {
        let one = |c: &usize| list.iter().any(|t| shown[*c].eq_ignore_ascii_case(t));
        (0..names.len()).filter(one).collect()
    };
    match (names.len(), &usual(&TEXTS[..1])[..], &usual(&TEXTS)[..]) {
        (1, ..) => Ok(0),
        (_, [c], _) | (_, [], [c]) => Ok(*c),
        (_, [a, b, ..], _) if shown[*a] == shown[*b] => is(shown[*a]).map(|_| *a),
        _ => Err(format!(
            "frugl cannot tell which column of {name} has the texts. Its columns are {}. Name it, \
             such as --text {}. If each line is a text of its own save the file as .txt",
            list(&shown),
            shell_arg(shown[0])
        )),
    }
}

/// The line of a table with `cells` and `more`.
pub fn row(cells: &[String], more: &[&str], sep: char, end: &str) -> String {
    let quoted = |cell: &str| {
        let odd = |c: char| c == sep || matches!(c, '"' | '\n' | '\r');
        match cell.contains(odd) || cell.trim() != cell {
            true => format!("\"{}\"", cell.replace('"', "\"\"")),
            false => cell.to_string(),
        }
    };
    let cells = cells.iter().map(String::as_str).chain(more.iter().copied());
    let cells: Vec<String> = cells.map(quoted).collect();
    cells.join(&sep.to_string()) + end
}

pub fn command(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    o.temperature = 0.0;
    let (mut file, mut column, mut out) = (None, None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--text" => column = Some(rest.next().ok_or("--text needs the name of a column")?),
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            // The answers are the most likely ones to the texts.
            "--temperature" | "--prompt" => return Err(unknown_option("predict", a)),
            _ if o.parse(a, &mut rest)? => {}
            _ if a.starts_with('-') => return Err(unknown_option("predict", a)),
            _ if file.is_some() => {
                return Err(format!("predict reads one file, got `{a}` too"));
            }
            _ => file = Some(a.as_str()),
        }
    }
    let load = o.loaded("predict")?;
    if m.train.as_ref().is_some_and(|t| !t.columns.is_empty()) {
        if column.is_some() || o.tokenizer.is_some() || o.data.is_some() {
            return Err(
                "--text, --tokenizer and --data are for a model that reads texts. This program \
                 reads the columns of its `batch` clause"
                    .into(),
            );
        }
        let (Some(file), Some(out)) = (file, out) else {
            return Err(
                "predict needs the new rows and a file for the predictions of a program that reads \
                 `columns`: ROWS.safetensors -o OUT.safetensors"
                    .into(),
            );
        };
        return rows(o, (path, src, m), load, Path::new(file), out);
    }
    let file = file.ok_or(
        "predict needs a file of new texts after the model: a table (CSV) or a .txt file with a text \
         on each line",
    )?;
    let learned = learned((path, src, m), o.data)?;
    let names = learned.as_deref().map_or(vec![], field_names);
    let mut more = vec![COLUMN.to_string()];
    more.extend(names.iter().map(|n| format!("{COLUMN} {n}")));
    let columns = Columns::beside(path);
    let added: Vec<&str> = more.iter().map(String::as_str).collect();
    let texts = Texts::open(file, column.map(String::as_str), columns.as_ref(), &added)?;
    if let Some(out) = out {
        let texts = files_in(Path::new(file));
        let mut read = vec![load, Path::new(file)];
        read.extend(texts.iter().map(PathBuf::as_path));
        check_output("-o", out, (path, m), &o, &read)?;
        check_writable(out)?;
    }
    let beside = score::own_tokenizer(path, m);
    o.tokenizer = o.tokenizer.or(beside.as_deref());
    o.pick_backend(false);
    let t = o.trainer(path, src, m, false)?;
    let mut table = Table::new(&texts, out, names)?;
    let shown = |c: &Conversation| c.messages.iter().any(|m| !m.pictures.is_empty());
    if learned.iter().flatten().any(shown) {
        return Err(
            "predict answers texts, and this model learned from pictures. Ask it about a new one \
             with `frugl chat` and `--image FILE`"
                .into(),
        );
    }
    match (&t.sources[0].1, &learned) {
        (Source::Lines(_), _) => answers(&o, m, &t, load, &mut table)?,
        (_, Some(learned)) => chats(&o, (path, src, m), &t, load, learned, &mut table)?,
        _ => {
            return Err(
                "predict needs a model that learned texts with their answers, such as one of \
                 `frugl new DATA --job labels`"
                    .into(),
            );
        }
    }
    table.end(file)
}

/// Writes what the model of the program `m` at `path`, with the text `src` and
/// the params of `load`, predicts for each row of `file` to `out`.
fn rows(
    mut o: Common,
    (path, src, m): (&str, &str, &Module),
    load: &Path,
    file: &Path,
    out: &Path,
) -> Result<(), String> {
    check_output("-o", out, (path, m), &o, &[load, file])?;
    check_writable(out)?;
    o.pick_backend(false);
    let t = o.trainer(path, src, m, false)?;
    let mut g = t.fwd.clone();
    let mut node = predicted(src, &g).map_err(|e| format!("{path}: {e}"))?;
    let ty = g.ty(node).with_dtype(DType::F32);
    if ty.shape.first() != Some(&t.shape[0]) {
        return Err(format!(
            "{path}: the loss compares a column with an array of the shape {:?}, which has no row \
             for each of the {} rows of a batch: let the model give one",
            ty.shape, t.shape[0]
        ));
    }
    if g.ty(node).dtype != DType::F32 {
        g.nodes.push(Node {
            op: Op::Cast,
            args: vec![node],
            ty: ty.clone(),
            origin: g.node(node).origin.clone(),
        });
        node = NodeId(g.nodes.len() as u32 - 1);
    }
    let name = COLUMN.to_string();
    g.outputs = vec![Output { name, node }];
    prune(&mut g);
    let params = open_params(&t, load)?;
    let (opts, weights) = (o.c_options(), o.step_weights(m));
    let on = (o.backend != Some(Backend::Interp)).then(|| (&opts, o.device()));
    let (values, n) = t.each_row(&g, file, params, weights, on, || o.compiling(&opts))?;
    let shape = [&[n], &ty.shape[1..]].concat();
    let mut bytes = Vec::new();
    let column = safetensors::Out {
        name: COLUMN.into(),
        shape: shape.clone(),
        data: Box::new(|| Ok(values.as_slice().into())),
    };
    safetensors::write(&mut bytes, &[], &[column]).map_err(|e| file_error(out, &e))?;
    write_bytes(out, &bytes)?;
    println!("wrote `{COLUMN}`, f32{shape:?}, to {}", out.display());
    Ok(())
}

/// The conversations with answers that the program `path` trains on.
fn learned(
    (path, src, m): (&str, &str, &Module),
    data: Option<&Path>,
) -> Result<Option<Vec<Conversation>>, String> {
    let Some(train) = m.train.as_ref().filter(|t| t.grpo.is_none()) else {
        return Ok(None);
    };
    let file = frugl_train::data_path(program_dir(path), data, 0, &train.data[0].1);
    if file.extension().is_none_or(|e| e != "jsonl") {
        return Ok(None);
    }
    if !file.exists() {
        // The error says how to get it.
        check_files(path, src, m, data, false, true)?;
    }
    let (chats, pairs) = frugl_train::read_conversations(&file)?;
    Ok((!pairs).then_some(chats))
}

/// The names of the fields if all answers of `chats` are JSON objects with the
/// same ones, as `frugl new --job fields` writes them. Otherwise none.
pub fn field_names(chats: &[Conversation]) -> Vec<String> {
    let names = |c: &Conversation| {
        let all = fields(&last_learned(&c.messages)?.0.content)?;
        Some(all.into_iter().map(|f| f.0).collect::<Vec<String>>())
    };
    let Some(first) = chats.first().and_then(names) else {
        return Vec::new();
    };
    match chats.iter().all(|c| names(c).as_ref() == Some(&first)) {
        true => first,
        false => Vec::new(),
    }
}

/// The table with the answers. Its file or stdout gets each row as soon as its
/// answer and those before it are there, so a run that stops keeps them.
struct Table<'a> {
    texts: &'a Texts,
    path: Option<&'a Path>,
    /// The file at `path` from the first row on.
    out: Option<File>,
    /// How many rows are written.
    done: usize,
    /// The labels of the model by their meaning, if its answers are labels.
    labels: HashMap<String, String>,
    /// The texts in the fields of what it learned.
    learned: HashSet<(String, String)>,
    /// The fields of its answers, a column for each after that of the whole
    /// answer. None if the answer is one text.
    fields: Vec<String>,
    /// How often it gave each label.
    given: HashMap<String, usize>,
    /// The lines whose text is longer than the model reads or has a sign that
    /// it cannot read, those whose answer was cut off and those with an answer
    /// that is no label.
    unread: Vec<usize>,
    cut: Vec<usize>,
    odd: Vec<usize>,
}

impl<'a> Table<'a> {
    fn new(
        texts: &'a Texts,
        path: Option<&'a Path>,
        fields: Vec<String>,
    ) -> Result<Table<'a>, String> {
        if texts.rows.iter().all(|r| r.2.is_empty()) {
            return Err("the file has no text to read".into());
        }
        Ok(Table {
            texts,
            path,
            out: None,
            done: 0,
            labels: HashMap::new(),
            learned: HashSet::new(),
            fields,
            given: HashMap::new(),
            unread: Vec::new(),
            cut: Vec::new(),
            odd: Vec::new(),
        })
    }

    /// Writes the rows up to `row` and with it `answer`. Those before it that
    /// have none stay empty.
    fn add(&mut self, row: usize, answer: &str, whole: bool) -> Result<(), String> {
        while self.done < row {
            self.empty()?;
        }
        let line = self.texts.rows[row].0;
        let mut answer = answer.trim();
        if !whole {
            self.cut.push(line);
        }
        let label = self.labels.get(&meaning(answer)).cloned();
        match &label {
            Some(label) => {
                // mW and MW can both be right, and then the model says which.
                let said = named_texts(answer);
                let known = said.iter().all(|text| self.learned.contains(text));
                if said == named_texts(label) || !known {
                    answer = label;
                }
                *self.given.entry(label.clone()).or_default() += 1;
            }
            // Fields that no training row had together are no mistake.
            None if !self.labels.is_empty() && self.fields.is_empty() => self.odd.push(line),
            None => {}
        }
        if self.fields.is_empty() {
            return self.write(&[answer]);
        }
        let given = fields(answer).unwrap_or_else(|| {
            self.odd.push(line);
            Vec::new()
        });
        let text = |name: &String| match given.iter().find(|f| f.0 == *name).map(|f| &f.1) {
            Some(Json::Str(s)) => s.clone(),
            Some(Json::Null) | None => String::new(),
            Some(value) => value.tojson(),
        };
        let cells: Vec<String> = self.fields.iter().map(text).collect();
        let mut all = vec![answer];
        all.extend(cells.iter().map(String::as_str));
        self.write(&all)
    }

    /// Writes the next row without an answer.
    fn empty(&mut self) -> Result<(), String> {
        self.write(&vec![""; self.fields.len() + 1])
    }

    /// Writes the next row with `answers`, and before the first one the names of
    /// the columns.
    fn write(&mut self, answers: &[&str]) -> Result<(), String> {
        let Texts {
            head,
            rows,
            sep,
            end,
        } = self.texts;
        let mut out = row(&rows[self.done].1, answers, *sep, end);
        if self.done == 0 {
            out.insert_str(0, head);
            self.out = self.path.map(emptied).transpose()?;
        }
        self.done += 1;
        match (&mut self.out, self.path) {
            (Some(file), Some(path)) => {
                (file.write_all(out.as_bytes())).map_err(|e| file_error(path, &e))
            }
            _ => (std::io::stdout().write_all(out.as_bytes()))
                .map_err(|e| format!("stdout: {}", frugl_train::io_message(&e))),
        }
    }

    /// Writes the last rows and says what became of all of them. Fails if a
    /// text has no answer.
    fn end(mut self, file: &str) -> Result<(), String> {
        let all = self.texts.rows.len();
        while self.done < all {
            self.empty()?;
        }
        let mut given: Vec<_> = self.given.iter().collect();
        given.sort_by_key(|(label, n)| (std::cmp::Reverse(**n), *label));
        let shown: Vec<String> = given
            .iter()
            .take(10)
            .map(|(l, n)| format!("{n} {l}"))
            .collect();
        let counts = match shown.is_empty() {
            true => String::new(),
            false => format!(": {}", shown.join(", ")),
        };
        if let Some(path) = self.path {
            let s = if all == 1 { "" } else { "s" };
            println!("Wrote {all} row{s} to {}{counts}", path.display());
        }
        let note = |at: &[usize], what: &str| {
            if !at.is_empty() {
                eprintln!("note: {} ({}) {what}", at.len(), lines(at));
            }
        };
        let odd = match self.fields.is_empty() {
            true => "got an answer that is none of the labels",
            false => "got an answer without the fields, so the cells of the fields are empty",
        };
        note(&self.odd, odd);
        note(&self.cut, "got an answer that was cut off");
        match self.unread.len() {
            0 => Ok(()),
            n => Err(format!(
                "the model could not read {n} of the {all} texts of {file} ({}), so they have no \
                 answer. They are too long or have a sign that it does not know",
                lines(&self.unread)
            )),
        }
    }
}

/// The file at `path` with nothing in it. A pipe or a device is only opened.
fn emptied(path: &Path) -> Result<File, String> {
    if path.is_file() || !path.exists() {
        write_bytes(path, &[])?;
    }
    (File::options().append(true).open(path)).map_err(|e| file_error(path, &e))
}

/// The fields of `answer` that are texts, with their names in order.
fn named_texts(answer: &str) -> Vec<(String, String)> {
    let all = fields(answer).unwrap_or_default().into_iter();
    let mut texts: Vec<_> = all
        .filter_map(|(name, v)| match v {
            Json::Str(text) => Some((name, text)),
            _ => None,
        })
        .collect();
    texts.sort();
    texts
}

/// Says on stderr how many texts have an answer, about four times.
struct Progress {
    done: usize,
    of: usize,
}

impl Progress {
    fn add(&mut self, n: usize) {
        let quarter = |done: usize| done * 4 / self.of;
        let before = quarter(self.done);
        self.done += n;
        if quarter(self.done) > before {
            eprintln!("{} of {} texts are done", self.done, self.of);
        }
    }
}

/// Whether the answers of `chats` are all labels or all fields and each stands
/// after one message. The model then knows a new text only by itself.
pub fn alone(chats: &[Conversation]) -> bool {
    let users = |c: &Conversation| c.messages.iter().filter(|m| m.role == Role::User).count();
    let answers: Vec<&str> = (chats.iter())
        .filter_map(|c| Some(last_learned(&c.messages)?.0.content.as_str()))
        .collect();
    chats.iter().all(|c| users(c) == 1)
        && (crate::right::are_labels(&answers) || answers.iter().all(|a| fields(a).is_some()))
}

/// The context for prompts of the lengths `prompts` with an answer of up to
/// `longest` tokens each. One that has no room for `room` tokens in the
/// `reads` of the model gets no answer, so it asks for nothing.
fn widest(
    prompts: impl Iterator<Item = usize>,
    room: usize,
    longest: usize,
    reads: usize,
) -> usize {
    let fit = prompts.filter(|n| n + room <= reads).max();
    fit.map_or(0, |n| n + longest + 1)
}

/// Asks a model that learned conversations.
fn chats(
    o: &Common,
    (path, src, m): (&str, &str, &Module),
    t: &Trainer,
    load: &Path,
    learned: &[Conversation],
    table: &mut Table,
) -> Result<(), String> {
    let system = shared_system(learned.iter().map(|c| &c.messages[..]));
    let system = system.map(|s| Message::new(Role::System, &s));
    let rights: Vec<&str> = (learned.iter())
        .filter_map(|c| Some(last_learned(&c.messages)?.0.content.trim()))
        .collect();
    let is_labels = crate::right::are_labels(&rights);
    if is_labels {
        for r in &rights {
            let label = table.labels.entry(meaning(r));
            label.or_insert_with(|| r.to_string());
            table.learned.extend(named_texts(r));
        }
    }
    let (Some(tk_path), Some(tk)) = (o.tokenizer, t.tokenizer()) else {
        return Err("predict needs --tokenizer with the tokenizer.json of the model".into());
    };
    let template = Told::find(tk_path, tk)?;
    let stops = template.stops(tk)?;
    let encoder = tk.encoder();
    let tokens = |r: &&str| encoder.encode(r).map_or(0, |t| t.len());
    let longest = rights.iter().map(tokens).max().unwrap_or(0);
    // A label has to fit after its text. Of another answer the start will do.
    let room = if is_labels { longest } else { 1 };
    let mut prompts = Vec::new();
    for (i, (line, _, text)) in table.texts.rows.iter().enumerate() {
        if text.is_empty() {
            continue;
        }
        let messages: Vec<Message> = (system.iter().cloned())
            .chain([Message::new(Role::User, text.as_str())])
            .collect();
        match template.tokens(tk, &messages, &[], true) {
            Ok((prompt, _)) => prompts.push((i, prompt)),
            Err(_) => table.unread.push(*line),
        }
    }
    // The program has the context that its training rows needed, and a new
    // text can be longer. One that is too long for the model asks for none.
    let mut wide = None;
    let dir = crate::dir_of(tk_path).display().to_string();
    let reads = crate::serve::longest_context(&dir);
    let reads = reads.map_or(t.shape[1], |n| n.unwrap_or(LONGEST).min(LONGEST));
    let most = widest(prompts.iter().map(|p| p.1.len()), room, longest, reads);
    if most > t.shape[1] {
        let to = most.next_multiple_of(64).min(reads);
        let (from, to) = (
            format!("const T = {};", t.shape[1]),
            format!("const T = {to};"),
        );
        if src.matches(&from).count() == 1 && to != from {
            let src = src.replace(&from, &to);
            let m = frugl_front::compile(&src).map_err(|_| "cannot make the context longer")?;
            wide = Some(o.trainer(path, &src, &m, false)?);
        }
    }
    let t = wide.as_ref().unwrap_or(t);
    let context = t.shape[1];
    prompts.retain(|(i, prompt)| {
        let fits = prompt.len() + room <= context;
        if !fits {
            table.unread.push(table.texts.rows[*i].0);
        }
        fits
    });
    table.unread.sort_unstable();
    if prompts.is_empty() {
        return Ok(());
    }
    let (at, prompts): (Vec<usize>, Vec<Vec<u32>>) = prompts.into_iter().unzip();
    let tokens = match is_labels {
        true => label_tokens(longest),
        false => reply_tokens(longest),
    };
    let all: Vec<TokenSampling> = (prompts.into_iter())
        .map(|prompt| TokenSampling {
            prompt,
            tokens,
            temperature: 0.0,
            seed: 0,
            stops: stops.clone(),
            logprob: false,
        })
        .collect();
    let mut progress = Progress {
        done: 0,
        of: all.len(),
    };
    let rows = all.len().min(SAMPLE_ROWS).min(HELD / context).max(1);
    let mut next = 0;
    let params = open_params(t, load)?;
    reply_rows(o, t, params, o.sampling_weights(m), rows, &all, |group| {
        for r in &group {
            let text = t
                .tokenizer()
                .expect("it has one")
                .decode_after(&all[next].prompt, &r.tokens);
            // A right answer may fill the context to its last token.
            let whole =
                matches!(r.stop, Stop::Token(_)) || table.labels.contains_key(&meaning(&text));
            table.add(at[next], &text, whole)?;
            next += 1;
        }
        progress.add(group.len());
        Ok(())
    })?;
    Ok(())
}

/// Asks a model that learned a question and its answer on each line.
fn answers(
    o: &Common,
    m: &Module,
    t: &Trainer,
    load: &Path,
    table: &mut Table,
) -> Result<(), String> {
    let mut answers = t.answers(0.0, o.seed, t.shape[1], o.device())?;
    let params = open_params(t, load)?;
    let texts = &table.texts.rows;
    let mut progress = Progress {
        done: 0,
        of: texts.len(),
    };
    with_logits(o, t, params, o.sampling_weights(m), |logits, cache| {
        for (i, (line, _, text)) in texts.iter().enumerate() {
            progress.add(1);
            if text.is_empty() {
                continue;
            }
            let Ok(read) = answers.read(text) else {
                table.unread.push(*line);
                continue;
            };
            let reply = answers.say(&read, logits, cache, &mut |_| ())?;
            let whole = reply.end == frugl_train::End::Stop || answers.whole(&read, &reply.text);
            table.add(i, &reply.text, whole)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The file that comes out if every answer is `x`.
    fn out(name: &str, text: &str, column: Option<&str>) -> Result<String, String> {
        let t = Texts::read(name, text, column, None, &[COLUMN])?;
        let rows = t.rows.iter().map(|r| row(&r.1, &["x"], t.sep, t.end));
        Ok(t.head.clone() + &rows.collect::<String>())
    }

    /// The sheet that `frugl new` learned from gives its answers too, with the lines of
    /// Excel, the value of merged cells in each row and no formula that failed.
    #[test]
    fn an_excel_file_comes_out_as_a_table() {
        let row = |line: usize, cells: [&str; 3]| {
            let cells = cells.map(String::from).to_vec();
            (line..=line, cells, Quotes::Good)
        };
        let sheet = Sheet {
            name: "Jan".into(),
            path: String::new(),
            others: vec!["Feb".into()],
            records: vec![
                row(1, ["Mails of May", "", ""]),
                row(3, ["Team", "text", "to"]),
                row(4, ["a", "Hi, you", "x"]),
                row(5, ["", "#N/A", "y"]),
                row(8, ["b", "Bye", "z"]),
            ],
            merged: vec![(0, 4, 5)],
            hidden: vec![8],
            unseen: Vec::new(),
            struck: Vec::new(),
            open: Vec::new(),
        };
        let t = Texts::of_sheet("t.xlsx", sheet, None, None, &["predicted"]).unwrap();
        assert_eq!(t.head, "Mails of May,,\nTeam,text,to,predicted\n");
        let rows: Vec<_> = t
            .rows
            .iter()
            .map(|r| (r.0, &r.1[0][..], &r.2[..]))
            .collect();
        assert_eq!(rows, [(4, "a", "Hi, you"), (5, "a", ""), (8, "b", "Bye")]);
        // A sheet of texts alone has no titles above them, with a name or without.
        let texts = |first: &str, n: usize| {
            let record = |i: usize| {
                let cell = if i == 1 {
                    first.to_string()
                } else {
                    format!("mail {i}")
                };
                (i..=i, vec![cell], Quotes::Good)
            };
            let sheet = Sheet {
                name: "Jan".into(),
                path: String::new(),
                others: Vec::new(),
                records: (1..=n).map(record).collect(),
                merged: Vec::new(),
                hidden: Vec::new(),
                unseen: Vec::new(),
                struck: Vec::new(),
                open: Vec::new(),
            };
            Texts::of_sheet("t.xlsx", sheet, None, None, &[])
                .unwrap()
                .rows
                .len()
        };
        assert_eq!([texts("text", 2), texts("text", 31)], [1, 30]);
        assert_eq!(texts("Where is my parcel now?", 5), 5);
        // The names of the columns come below a title that may be one too.
        let wrong = |text: &str, learned: &Columns| {
            Texts::read("t.csv", text, None, Some(learned), &[])
                .err()
                .unwrap_or_default()
        };
        let one = Columns {
            text: vec!["text".into()],
            labels: vec!["label".into()],
        };
        for text in ["Review,\ntext,label\na,b\n", "Mails of last May\ntext\na\n"] {
            assert!(wrong(text, &one).contains("\"text\" on line 2"), "{text}");
        }
        // A text may be that word.
        for text in [
            "message,type\nWhere,Text\nRefund,Image\n",
            "Where is it now\nText\nRefund me\n",
        ] {
            assert_eq!(wrong(text, &one), "", "{text}");
        }
        // An error of Excel is no value in any of the columns, and a tag is one.
        let two = Columns {
            text: vec!["subject".into(), "body".into()],
            labels: Vec::new(),
        };
        let read = |text: &str, learned: &Columns| -> Vec<String> {
            let t = Texts::read("t.csv", text, None, Some(learned), &[]).unwrap();
            t.rows.into_iter().map(|r| r.2).collect()
        };
        let all = read("subject,body\nhi,#N/A\nhi,\n#N/A,#N/A\n", &two);
        assert_eq!((&all[0], &all[2][..]), (&all[1], ""));
        assert_eq!(read("text\n#NV\n#CA\n", &one), ["#NV", "#CA"]);
    }

    /// A folder of texts gives a row for each file. The answers of `--job
    /// fields` stay whole in their column and each field has one after it.
    #[test]
    fn each_field_gets_a_column() {
        let dir = frugl_codegen_c::new_temp_dir("predict-fields").unwrap();
        for (name, text) in [
            ("b.txt", "Bo\n4.50"),
            ("a.md", "Al\n1.00"),
            ("c.pdf", "%PDF"),
        ] {
            std::fs::write(dir.join(name), text).unwrap();
        }
        let learned = |answer: &str| Conversation {
            messages: vec![
                Message::new(Role::User, "x"),
                Message::new(Role::Assistant, answer),
            ],
            line: 1,
            tools: Vec::new(),
        };
        let chats = [r#"{"shop":"Bo","n":2}"#, r#"{"shop":"","n":1}"#].map(learned);
        let names = field_names(&chats);
        assert_eq!(names, ["shop", "n"]);
        assert!(field_names(&[learned("yes")]).is_empty());
        assert!(field_names(&[learned(r#"{"a":1}"#), learned(r#"{"b":1}"#)]).is_empty());
        let out = dir.join("out.csv");
        let texts = Texts::open(dir.to_str().unwrap(), None, None, &[COLUMN, "shop", "n"]).unwrap();
        assert_eq!(texts.rows[1].2, "Bo\n4.50");
        // No text is left out without a word.
        assert_eq!(not_read(&[]), None);
        let note = not_read(&["c.pdf".into(), "old".into()]).unwrap();
        assert!(note.starts_with("2 other names, such as c.pdf"), "{note}");
        let mut table = Table::new(&texts, Some(&out), names).unwrap();
        table
            .add(0, r#"{"n": 4.5, "shop": "Al, \"A\""}"#, true)
            .unwrap();
        // A few answers that come again count as labels too.
        table.labels.insert("other".into(), "other".into());
        table.add(1, "no object", true).unwrap();
        assert_eq!(table.odd, [3]);
        table.end("x").unwrap();
        // -o must not take the place of one of these.
        let mut found = files_in(&dir);
        found.sort();
        assert_eq!(found, ["a.md", "b.txt"].map(|n| dir.join(n)));
        let want = [
            "file,predicted,shop,n",
            r#"a.md,"{""n"": 4.5, ""shop"": ""Al, \""A\""""}","Al, ""A""",4.5"#,
            "b.txt,no object,,",
            "",
        ];
        assert_eq!(std::fs::read_to_string(&out).unwrap(), want.join("\n"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Two values of a field can differ in their capitals alone. Then the answer
    /// stays, and any other gets the spelling of a training row.
    #[test]
    fn a_field_keeps_the_capitals_that_the_model_wrote() {
        let texts = Texts::read("a.txt", "x\nx\nx\n", None, None, &[COLUMN, "unit"]).unwrap();
        let dir = frugl_codegen_c::new_temp_dir("predict-capitals").unwrap();
        let out = dir.join("out.csv");
        let mut table = Table::new(&texts, Some(&out), vec!["unit".into()]).unwrap();
        for learned in [r#"{"unit":"mW"}"#, r#"{"unit":"MW"}"#] {
            let label = table.labels.entry(meaning(learned));
            label.or_insert(learned.into());
            table.learned.extend(named_texts(learned));
        }
        for (row, said) in ["MW", "mW", "mw."].iter().enumerate() {
            let said = format!(r#"{{"unit":"{said}"}}"#);
            table.add(row, &said, true).unwrap();
        }
        table.end("a.txt").unwrap();
        let got = std::fs::read_to_string(&out).unwrap();
        let units = got.lines().skip(1).map(|l| l.rsplit_once(',').unwrap().1);
        assert_eq!(units.collect::<Vec<_>>(), ["MW", "mW", "mW"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_context_has_room_for_the_longest_answer() {
        // The prompt of 120 fits in 128 tokens and its answer of 20 does not.
        assert_eq!(widest([5, 120].into_iter(), 1, 20, 8192), 141);
        // One that is too long for the model makes the others no slower.
        assert_eq!(widest([5, 9000].into_iter(), 1, 20, 8192), 26);
        assert_eq!(widest([9000].into_iter(), 1, 20, 8192), 0);
    }

    #[test]
    fn the_same_file_comes_out_with_one_more_column() {
        for (name, text, want) in [
            // A list, with a comma and a quote in a text.
            (
                "a.txt",
                "Good, \"very\".\n\nBad\n",
                "text,predicted\n\"Good, \"\"very\"\".\",x\nBad,x\n",
            ),
            // One column needs no quotes around a comma, with a name and without.
            (
                "a.csv",
                "mail\nGood, very\nBad\n",
                "mail,predicted\n\"Good, very\",x\nBad,x\n",
            ),
            (
                "a.csv",
                "It is very good\nBad, very\n",
                "text,predicted\nIt is very good,x\n\"Bad, very\",x\n",
            ),
            // An empty cell between two others stays one.
            (
                "a.csv",
                "\nmail\nGood\n\n\"a\n\nb\"\n \nBad\n\n",
                "mail,predicted\nGood,x\n,x\n\"a\n\nb\",x\n,x\nBad,x\n",
            ),
            // The other columns stay, as do the ends of the lines.
            (
                "a.csv",
                "id;Review;to\r\n1;\"a;b\";\r\n2;c;d\r\n",
                "id;Review;to;predicted\r\n1;\"a;b\";;x\r\n2;c;d;x\r\n",
            ),
            (
                "a.csv",
                "sep=|\nid|text\n1|\"two\nlines\"\n",
                "sep=|\nid|text|predicted\n1|\"two\nlines\"|x\n",
            ),
            (
                "a.csv",
                "id|text|to\n1|a, b|\n2|c|d\n",
                "id|text|to|predicted\n1|a, b||x\n2|c|d|x\n",
            ),
            // A separator at the end of each row is no cell.
            (
                "a.csv",
                "id;text\n1;a;\n2;c;;\n",
                "id;text;predicted\n1;a;x\n2;c;x\n",
            ),
            // A title is no text.
            (
                "a.csv",
                "Mails of May\n\nid,text\n1,a\n2,\"b, c\"\n",
                "Mails of May\nid,text,predicted\n1,a,x\n2,\"b, c\",x\n",
            ),
            (
                "a.csv",
                "Mails,,\nid,text,to\n1,a,\n2,c,d\n",
                "Mails,,\nid,text,to,predicted\n1,a,,x\n2,c,d,x\n",
            ),
            (
                "a.csv",
                "text\nid, message, to\n1, b, c\n",
                "text,predicted\n\"id, message, to\",x\n\"1, b, c\",x\n",
            ),
            // Nor is a text the names.
            (
                "a.csv",
                "Mails\nQuestion, where is it?\nThanks, good\n",
                "Mails,predicted\n\"Question, where is it?\",x\n\"Thanks, good\",x\n",
            ),
            (
                "a.csv",
                "Please help me | now\nI paid | nothing came\n",
                "text,predicted\nPlease help me | now,x\nI paid | nothing came,x\n",
            ),
        ] {
            assert_eq!(out(name, text, None).as_deref(), Ok(want), "{text}");
        }
        let two = "a,b\n1,2\n";
        assert_eq!(
            out("a.csv", two, Some("B")).unwrap(),
            "a,b,predicted\n1,2,x\n"
        );
        assert_eq!(
            out("a.csv", "Mails\nid,Mail,to\n1,a,b\n", Some("mail")).unwrap(),
            "Mails\nid,Mail,to,predicted\n1,a,b,x\n"
        );
        let read = Texts::read("a.csv", two, Some("B"), None, &[COLUMN]);
        assert_eq!(read.unwrap().rows[0].2, "2");
        let capitals = "Text,text\n7,good\n";
        // The column that the model learned comes before the usual names.
        let learned = Columns {
            text: vec!["said".into()],
            labels: vec!["team".into()],
        };
        for (text, column, want) in [
            ("text,Said\n7,good\n", None, "good"),
            ("text,Said\n7,good\n", Some("text"), "7"),
            ("text,b\n7,good\n", None, "7"),
            ("Mails,\nid,said\n7,good\n", None, "good"),
        ] {
            let read = Texts::read("a.csv", text, column, Some(&learned), &[COLUMN]);
            assert_eq!(read.unwrap().rows[0].2, want, "{text}");
        }
        // A `message` is something else than what was said.
        let e = Texts::read(
            "a.csv",
            "id,message\n7,good\n",
            None,
            Some(&learned),
            &[COLUMN],
        );
        let e = e.err().unwrap();
        assert!(
            e.starts_with("the model learned the column \"said\" and a.csv has no"),
            "{e}"
        );
        // A run of `frugl app` can read several columns together.
        let several = Columns {
            text: vec!["Mail".into(), "Notes".into()],
            ..learned.clone()
        };
        let read = |text: &str| {
            let read = Texts::read("a.csv", text, None, Some(&several), &[COLUMN])?;
            Ok::<_, String>(read.rows[0].2.clone())
        };
        assert_eq!(
            read("notes,id,Mail\nn,1,q \n").unwrap(),
            "Mail: q\nNotes: n"
        );
        assert_eq!(read("Notes,Mail\n,q\n").unwrap(), "Mail: q");
        let e = read("Mail,id\nq,1\n").unwrap_err();
        assert!(e.contains("a.csv has no single column \"Notes\""), "{e}");
        for (file, column) in [("a.csv", Some("Mail")), ("a.txt", None)] {
            let e = Texts::open(file, column, Some(&several), &[COLUMN]).err();
            assert!(e.unwrap().contains("Give it a table that has them all"));
        }
        let read = Texts::read("a.csv", capitals, Some("text"), None, &[COLUMN]);
        assert_eq!(read.unwrap().rows[0].2, "good");
        for (text, column, want) in [
            (capitals, None, "Its columns are Text and text. Name it"),
            (capitals, Some("TEXT"), "two columns with the name \"TEXT\""),
            (
                "text,text\n7,good\n",
                None,
                "two columns with the name \"text\"",
            ),
            (
                "b,b\n7,good\n",
                Some("b"),
                "two columns with the name \"b\"",
            ),
            (
                two,
                None,
                "Its columns are a and b. Name it, such as --text a.",
            ),
            (
                two,
                Some("c"),
                "a.csv has no column \"c\". Its columns are a and b",
            ),
            ("text,b\n1\n", None, "a.csv line 2: there are 1 cells and"),
            (
                "text,predicted\n1,2\n",
                None,
                "already has a column \"predicted\"",
            ),
            (
                "text,b\n\"1,2\n",
                None,
                "a.csv line 2: a quoted text starts here",
            ),
            (
                "text,b\n1,2\nText,b\n",
                None,
                "a.csv line 3: this line names the columns",
            ),
            ("{\"text\": \"a\"}\n", None, "frugl sample --prompts"),
            ("\n", None, "a.csv is empty"),
        ] {
            let e = out("a.csv", text, column).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
    }
}
