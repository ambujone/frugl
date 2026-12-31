//! A table that a person gives frugl, from a CSV or an Excel file: its columns
//! and rows and the lines with a problem. `frugl app`, `frugl new` and `frugl
//! score` read it here.

use crate::datafile::{self, INSIDE, LABELS, ORDER, Quotes, Record, TEXTS, names_again, records};
use crate::decided;
use crate::xlsx::{self, Sheet};
use std::collections::HashMap;

/// What may be between two cells, the most common one first. Excel writes
/// semicolons in countries where a comma is in numbers.
const SEPARATORS: [char; 4] = [',', ';', '\t', '|'];

/// The rows that show how a table is cut, and the most lines before its names,
/// such as a title.
const LOOK: usize = 1000;
const TITLES: usize = 20;

/// The most characters of a column's name.
const NAME: usize = 60;

/// A line with a problem.
pub struct Bad {
    pub line: usize,
    pub what: String,
}

/// The last line of each row of a table that takes several lines, by its first
/// one. If a quote is missing in it, good rows are part of it.
pub type Over = HashMap<usize, usize>;

/// Why a file is no table.
pub enum Stop {
    Empty,
    OneColumn,
    /// What is wrong with a line. No line after it can be read.
    Line(usize, String),
}

pub struct Table {
    /// The cells of the first line, which names the columns, and its number.
    pub names: Vec<String>,
    pub first: usize,
    /// The lines above it with a title or the like, which are no rows.
    pub above: Vec<usize>,
    /// The rows with a cell for each name, by their lines. No row is empty.
    pub rows: Vec<(usize, Vec<String>)>,
    pub bad: Vec<Bad>,
    pub over: Over,
    /// The first and the last line of a row with a quote that is not written
    /// twice, if good rows may be in it.
    pub lost: Option<(usize, usize)>,
    /// What is between two cells and whether the file names it. Nothing in an
    /// Excel file.
    pub sep: Option<char>,
    pub says_sep: bool,
    /// The sheet of an Excel file and how many more it has.
    pub sheet: Option<(String, usize)>,
    /// The column and the line of each formula without its result in an Excel file.
    pub open: Vec<(usize, usize)>,
}

fn filled(cells: &[String]) -> usize {
    cells.iter().filter(|c| !c.trim().is_empty()).count()
}

/// What cuts the CSV `text` into cells: what its first line says, or else what
/// cuts most rows as the one with the names, and in the most cells.
fn separator(text: &str) -> Option<char> {
    if let Some(sep) = datafile::separator(text) {
        return Some(sep);
    }
    // Whether `sep` cuts the first lines too, and how well it does.
    let fit = |sep: char| {
        let wide: Vec<(usize, usize)> = (records(text, sep).take(LOOK))
            .map(|r| (r.1.len(), filled(&r.1)))
            .collect();
        let at = wide.iter().take(TITLES).position(|w| w.1 > 1)?;
        let names = wide[at].0;
        let same = wide[at..].iter().filter(|w| w.0 == names).count();
        // The comma of a text cuts it in two. So more than that has to show
        // that the lines before are titles.
        let titles = wide[..at].iter().any(|w| w.0 != names);
        let two = || names < 3 && sep == ',' && !named(text, at);
        if titles && (same * 10 < (wide.len() - at) * 9 || two()) {
            return None;
        }
        // What cuts the names and most rows is right, however many bars or
        // commas are in the texts.
        let whole = !titles && same * 2 > wide.len();
        Some((whole, same as f64 * (names as f64).ln()))
    };
    let mut best = None;
    for sep in SEPARATORS {
        if let Some(fit) = fit(sep)
            && best.is_none_or(|(_, most)| fit > most)
        {
            best = Some((sep, fit));
        }
    }
    best.map(|b| b.0)
}

/// Whether the record `at` of a CSV `text` cut by commas names a column as most
/// do and the first one does not. After a line with `text` come texts.
fn named(text: &str, at: usize) -> bool {
    let cells = |at| records(text, ',').nth(at).map(|r| r.1);
    let usual = |cells: &Vec<String>| cells.iter().any(|n| usual_name(n));
    cells(at).is_some_and(|c| usual(&c) && like_names(&c)) && !cells(0).is_some_and(|c| usual(&c))
}

/// Whether `cells` can name columns. A text such as `Question, where is it?`
/// has a space after its comma or many words.
pub fn like_names(cells: &[String]) -> bool {
    let short = |c: &String| cells.len() > 2 || c.split_whitespace().count() < 3;
    cells.iter().all(|c| c.trim() == c && short(c))
}

/// Whether `n` is a usual name of the texts or of their labels.
fn usual_name(n: &str) -> bool {
    (TEXTS.iter().chain(&LABELS)).any(|k| n.trim().eq_ignore_ascii_case(k))
}

/// What cuts the CSV `text` into cells and how many records are above the one
/// with the names of its columns.
pub fn cut(text: &str) -> Option<(char, usize)> {
    let sep = separator(text)?;
    let head: Vec<Record> = records(text, sep).take(LOOK).collect();
    Some((sep, names_at(&head)))
}

/// Where the names of the columns are in the first lines `head`. A title or a
/// line such as `Date: | 2026-01-01` may be above them.
fn names_at(head: &[Record]) -> usize {
    let good = |r: &Record| r.2 == Quotes::Good;
    // A line with one of two cells may as well be a row.
    let title = |r: &&Record| good(r) && filled(&r.1) < 2 && r.1.len() != 2;
    let first = head.iter().take(TITLES).take_while(title).count();
    let mut wide: Vec<usize> = (head.iter().skip(first))
        .map(|r| filled(&r.1))
        .filter(|&n| n > 0)
        .collect();
    wide.sort_unstable();
    let Some(&usual) = wide.get(wide.len() / 2) else {
        return first;
    };
    let narrow = |r: &Record| good(r) && filled(&r.1) < usual && !r.1.iter().any(|n| usual_name(n));
    let next = first + head[first..].iter().take_while(|r| narrow(r)).count();
    // A name is no number and does not come again below it, as a cell of a row
    // often does. Without such a line the first one has the names.
    let is_name = |c: usize, name: &str| {
        let below = head[next + 1..].iter().filter_map(|r| r.1.get(c));
        name.trim().is_empty() || !is_code(name) && !below.into_iter().any(|t| t == name)
    };
    let names = |r: &Record| good(r) && r.1.iter().enumerate().all(|(c, n)| is_name(c, n));
    match next < TITLES && head.get(next).is_some_and(names) {
        true => next,
        false => first,
    }
}

impl Table {
    /// The table of the CSV `text`.
    pub fn of_text(text: &str) -> Result<Table, Stop> {
        let sep = separator(text);
        let table = Table::new(records(text, sep.unwrap_or(',')), sep);
        // The commas of a list of texts make no columns.
        let mut table = table.and_then(|t| sep.map(|_| t).ok_or(Stop::OneColumn))?;
        table.says_sep = datafile::separator(text).is_some();
        Ok(table)
    }

    /// The table of an Excel file.
    pub fn of_sheet(sheet: Sheet) -> Result<Table, Stop> {
        let mut table = Table::new(sheet.records.into_iter(), None)?;
        table.sheet = Some((sheet.name, sheet.others));
        table.open = sheet.open;
        table.open.retain(|o| o.1 >= table.first);
        table.spread(&sheet.merged)?;
        Ok(table)
    }

    /// Gives each row the value that a person sees in it, as Excel keeps that of
    /// `merged` cells in the first one. The names of the columns stay names, and
    /// a title over several columns stays in its first one.
    fn spread(&mut self, merged: &[(usize, usize, usize)]) -> Result<(), Stop> {
        let at: HashMap<usize, usize> = (self.rows.iter().enumerate())
            .map(|(i, r)| (r.0, i))
            .collect();
        let (mut cells, mut bytes) = (0, 0);
        for &(c, first, last) in merged {
            let Some(value) = at.get(&first).and_then(|&i| self.rows[i].1.get(c)) else {
                continue;
            };
            let value = value.clone();
            cells += last.saturating_sub(first);
            if cells > xlsx::CELLS {
                return Err(Stop::Line(first, xlsx::LARGE.into()));
            }
            for &i in (first + 1..=last).filter_map(|line| at.get(&line)) {
                let cell = &mut self.rows[i].1[c];
                if cell.is_empty() {
                    bytes += value.len();
                    cell.clone_from(&value);
                }
                if bytes > xlsx::MOST {
                    return Err(Stop::Line(first, xlsx::LARGE.into()));
                }
            }
        }
        Ok(())
    }

    /// Fails if one of the `columns` or one that may say which answers are good
    /// has a formula without its result, which would be learned as an empty cell.
    pub fn results(
        names: &[String],
        open: &[(usize, usize)],
        columns: &[usize],
    ) -> Result<(), String> {
        let read = |c: usize| columns.contains(&c) || decided::decides(&names[c]);
        match open.iter().find(|o| o.0 < names.len() && read(o.0)) {
            Some(&(at, line)) => Err(xlsx::no_result(at, line)),
            None => Ok(()),
        }
    }

    fn new(mut lines: impl Iterator<Item = Record>, sep: Option<char>) -> Result<Table, Stop> {
        let head: Vec<Record> = lines.by_ref().take(LOOK).collect();
        let names = names_at(&head);
        let titled = (head[..names].iter()).filter(|r| filled(&r.1) > 0);
        let above: Vec<usize> = titled.map(|r| *r.0.start()).collect();
        let mut lines = head.into_iter().skip(names).chain(lines);
        let (at, names, quotes) = match lines.next() {
            Some(names) => names,
            None if above.is_empty() => return Err(Stop::Empty),
            None => return Err(Stop::OneColumn),
        };
        let first = *at.start();
        let open = "a quoted text starts here and never ends. Add the missing \" at its end";
        match quotes {
            Quotes::Good => {}
            Quotes::Open => return Err(Stop::Line(first, open.into())),
            Quotes::Inside => return Err(Stop::Line(first, INSIDE.into())),
        }
        if names.len() < 2 {
            return Err(Stop::OneColumn);
        }
        let mut table = Table {
            names: names.iter().map(|n| n.trim().to_string()).collect(),
            first,
            above,
            rows: Vec::new(),
            bad: Vec::new(),
            over: Over::new(),
            lost: None,
            sep,
            says_sep: false,
            sheet: None,
            open: Vec::new(),
        };
        for (at, mut cells, quotes) in lines {
            let (line, last) = (*at.start(), *at.end());
            if last > line {
                table.over.insert(line, last);
            }
            match quotes {
                Quotes::Good => {}
                // All lines after it are in this text, so there is no row to skip.
                Quotes::Open => return Err(Stop::Line(line, open.into())),
                Quotes::Inside => {
                    // Good rows may be in it, so it is not one row to skip.
                    if last > line {
                        table.lost.get_or_insert((line, last));
                    }
                    let what = INSIDE.into();
                    table.bad.push(Bad { line, what });
                    continue;
                }
            }
            if filled(&cells) == 0 {
                continue;
            }
            // Some programs end each row with a separator.
            let more = cells.iter().skip(names.len());
            if more.into_iter().all(|c| c.trim().is_empty()) {
                cells.truncate(names.len());
            }
            if cells.len() != names.len() {
                let (are, s) = match cells.len() {
                    1 => ("is", ""),
                    _ => ("are", "s"),
                };
                let called = datafile::called(sep.unwrap_or(','));
                let mut what = format!(
                    "there {are} {} cell{s} and line {first} names {} columns. ",
                    cells.len(),
                    names.len(),
                );
                what += &match cells.len() < names.len() {
                    true => format!(
                        "Write {called} for each empty cell at its end. If a text goes on in the \
                         next line, put double quotes around it"
                    ),
                    false => format!("Put double quotes around a text that has {called} in it"),
                };
                // A quote that is missing in its first line takes good rows in.
                if last > line {
                    what += &format!(". This row goes on to line {last}, so look for a missing \"");
                }
                table.bad.push(Bad { line, what });
                continue;
            }
            let cells = cells.iter().map(|c| c.trim().to_string()).collect();
            table.rows.push((line, cells));
        }
        Ok(table)
    }

    /// Takes out the rows that name the columns again.
    pub fn named(&mut self) -> Result<(), Stop> {
        let mut order = None;
        let (names, bad) = (&self.names, &mut self.bad);
        self.rows.retain(|(line, cells)| {
            let what = names_again(names, cells);
            if let Some(what) = what {
                // Without this line the rows below it would be learned swapped.
                if what == ORDER {
                    order.get_or_insert(*line);
                }
                let what = what.into();
                bad.push(Bad { line: *line, what });
            }
            what.is_none()
        });
        match order {
            Some(line) => Err(Stop::Line(line, ORDER.into())),
            None => Ok(()),
        }
    }

    /// Whether the line with the names looks like a row, as in a file that
    /// names no columns.
    pub fn first_is_row(&self) -> bool {
        let known = |n: &String| (TEXTS.iter().chain(&LABELS)).any(|k| n.eq_ignore_ascii_case(k));
        let known = self.names.iter().filter(|n| known(n)).count();
        if known > 1 || known == 1 && self.names.len() > 2 {
            return false;
        }
        let shape = |cell: &str| {
            let mut shape: Vec<char> = (cell.chars())
                .map(|c| match c {
                    c if c.is_ascii_digit() => '0',
                    c if c.is_alphabetic() => 'a',
                    c => c,
                })
                .collect();
            shape.dedup();
            shape
        };
        let is_year = |t: &str| t.len() == 4 && (t.starts_with("19") || t.starts_with("20"));
        (0..self.names.len()).any(|c| {
            let name = &self.names[c];
            if name.is_empty() {
                return false;
            }
            let cells = || self.rows.iter().map(|r| &r.1[c]).filter(|t| !t.is_empty());
            // Whether most cells below are like it. The columns of a survey
            // have questions for names and those of a budget have years.
            let most = |like: &dyn Fn(&str) -> bool| {
                cells().filter(|t| like(t)).count() * 2 > cells().count()
            };
            let mine = shape(name);
            let digits = name.contains(|c: char| c.is_ascii_digit());
            digits && is_year(name) == most(&is_year) && most(&|t| shape(t) == mine)
                || name.contains('?') && most(&|t| t.contains('?'))
                || name.chars().count() > NAME && most(&|t| t.chars().count() > NAME)
                || cells().filter(|t| t.eq_ignore_ascii_case(name)).count() > 1
        })
    }

    /// The column with the most text in it that is not `not`.
    pub fn longest(&self, not: Option<usize>) -> Option<usize> {
        let text = |c: usize| {
            let cells = self.rows.iter().map(|r| &r.1[c]).filter(|t| !is_code(t));
            cells.map(|t| t.chars().count()).sum::<usize>()
        };
        let all = (0..self.names.len()).filter(|&c| Some(c) != not);
        // The first one of two that have as much.
        all.rev().max_by_key(|&c| text(c))
    }

    /// Makes the line with the names a row and numbers the columns, or makes that
    /// row the names again.
    pub fn turn(&mut self) {
        if self.rows.first().is_some_and(|r| r.0 == self.first) {
            self.names = self.rows.remove(0).1;
            return;
        }
        let names = (1..=self.names.len()).map(|n| format!("Column {n}"));
        let row = std::mem::replace(&mut self.names, names.collect());
        self.rows.insert(0, (self.first, row));
    }
}

/// The only column with the name `name`, or else the only one in other capitals.
pub fn called(names: &[String], name: &str) -> Option<usize> {
    let only = |same: &dyn Fn(&str) -> bool| {
        let mut all = (0..names.len()).filter(|&c| same(names[c].trim()));
        all.next().filter(|_| all.next().is_none())
    };
    only(&|n| n == name).or_else(|| only(&|n| n.eq_ignore_ascii_case(name)))
}

/// The column whose name is in `list`: the one with the first name of it or
/// else the only one of the others. `None` if two could be it. Never one of
/// `not`.
pub fn known(names: &[String], list: &[&str], not: &[usize]) -> Option<usize> {
    let of = |list: &[&str]| -> Vec<usize> {
        let is = |c: &usize| list.iter().any(|n| names[*c].eq_ignore_ascii_case(n));
        let all = (0..names.len()).filter(|c| !not.contains(c));
        all.filter(is).collect()
    };
    let first = of(&list[..1]);
    match first.is_empty() {
        true => <[usize; 1]>::try_from(of(list)).ok().map(|[c]| c),
        false => <[usize; 1]>::try_from(first).ok().map(|[c]| c),
    }
}

/// Whether `cell` is a number, a date, a code, a link or an address of mail,
/// which say little to a language model.
fn is_code(cell: &str) -> bool {
    let digits = cell.chars().filter(char::is_ascii_digit).count();
    let letters = cell.chars().filter(|c| c.is_alphabetic()).count();
    let link = !cell.contains(' ') && (cell.contains("://") || cell.contains('@'));
    letters <= digits || link
}

/// The sheet of `bytes` if they are an Excel file.
pub fn sheet(bytes: &[u8]) -> Option<Result<Sheet, String>> {
    bytes.starts_with(b"PK\x03\x04").then(|| xlsx::read(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(head: &str, row: impl Fn(usize) -> String) -> Table {
        let rows: String = (0..30).map(|i| row(i) + "\n").collect();
        let text = format!("{head}\n{rows}");
        Table::of_text(&text).unwrap_or_else(|_| panic!("no table: {text}"))
    }

    #[test]
    fn a_table_is_cut_as_its_names_are() {
        // Each file, what cuts it and the lines above its names.
        let bars = of("text,label", |i| {
            format!("Home | Tools | Drill {i},{}", i % 3)
        });
        assert_eq!((bars.sep, bars.names.len()), (Some(','), 2));
        let commas = of("Item;Kind", |i| format!("a, b, c, {i};k{}", i % 3));
        assert_eq!((commas.sep, commas.names.len()), (Some(';'), 2));
        let titled = of("Spending in 2026\nItem;Kind", |i| format!("thing {i};k"));
        assert_eq!((titled.names[1].as_str(), titled.above), ("Kind", vec![1]));
        let list = "text\n".to_string() + &"hello, you\nhello\n".repeat(9);
        assert!(matches!(Table::of_text(&list), Err(Stop::OneColumn)));
        // A title above two columns, which their usual names tell from a list.
        for above in ["My table", "My table\n", "Mails\nof May"] {
            let two = of(&format!("{above}\nquestion,answer"), |i| {
                format!("what is {i}?,k{}", i % 3)
            });
            assert_eq!((two.names[1].as_str(), two.rows.len()), ("answer", 30));
        }
        for first in [
            "hello, you",
            "Question, where is it?",
            "Question,where is it?",
        ] {
            let list = format!("Mails\n{first}\n") + &"hello, you\n".repeat(9);
            assert!(matches!(Table::of_text(&list), Err(Stop::OneColumn)));
        }
        // The last separator of a row has nothing after it.
        let ends = of("Item,Kind", |i| format!("thing {i},k,"));
        assert_eq!((ends.rows.len(), ends.bad.len()), (30, 0));
    }

    #[test]
    fn the_names_may_be_below_what_the_file_is() {
        let row = |i: usize| format!("thing {i},k{},{i}", i % 3);
        for above in [
            "Report date,2026-01-01,",
            "Department:,Finance,",
            "Report,,\nBy,Ann,",
        ] {
            let t = of(&format!("{above}\nItem,Kind,Qty"), row);
            assert_eq!(t.names, ["Item", "Kind", "Qty"], "{above}");
            assert_eq!(t.above.len(), above.lines().count());
            assert_eq!(t.rows.len(), 30);
        }
        let t = of("Report,\nItem,Kind", |i| format!("thing {i},k{}", i % 3));
        assert_eq!((t.first, t.rows.len()), (2, 30));
        // This one is a row without its second cell.
        let t = of("a thing,\nthing,k1", |i| format!("thing {i},k{}", i % 3));
        assert_eq!((t.first, t.rows.len()), (1, 31));
        let t = of("text,label", |i| format!("{i},b{i},c{i}"));
        assert_eq!((t.first, t.bad.len()), (1, 30));
        // Names with a gap are still the names.
        let t = of("Item,Kind,", row);
        assert_eq!((t.first, t.rows.len()), (1, 30));
    }

    #[test]
    fn names_are_told_from_a_row() {
        let row = |i: usize| format!("I like {i},{},{}", 1200 + i, ["good", "bad"][i % 2]);
        for head in ["What do you like?,2023,Is it good?", "Notes,Sum,Kind"] {
            assert!(!of(head, row).first_is_row(), "{head}");
        }
        let mut t = of("I like tea,1199,good", row);
        assert!(t.first_is_row());
        t.turn();
        assert_eq!((t.names[0].as_str(), t.rows.len()), ("Column 1", 31));
        t.turn();
        assert_eq!((t.names[0].as_str(), t.rows.len()), ("I like tea", 30));
    }
}
