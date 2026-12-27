//! The table of `frugl score --sort NEW.csv`: new texts without labels, which
//! come back with the answer of the model and who should take each.

use super::sure::Cut;
use crate::datafile::{INSIDE, Quotes, TEXTS, called, records, separator};
use std::path::Path;

/// The columns that are added: the label, how sure the model is of it and
/// whether that is enough.
const ADDED: [&str; 3] = ["answer", "sure", "goes to"];

/// What the last column says.
const ALONE: &str = "nobody";
const PERSON: &str = "a person";

/// The rows of the file with the column that has the texts.
pub struct Table {
    sep: char,
    names: Vec<String>,
    rows: Vec<Vec<String>>,
    text: usize,
}

impl Table {
    /// Reads the table (CSV) at `path`. `column` names the one with the texts.
    pub fn read(path: &Path, column: Option<&str>) -> Result<Table, String> {
        let text = frugl_train::read_text(path).map_err(|e| crate::file_error(path, &e))?;
        parse(&text, column).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The texts, as `frugl new` reads those to learn from.
    pub fn texts(&self) -> impl Iterator<Item = &str> {
        self.rows.iter().map(|r| r[self.text].trim())
    }

    /// The table with `picked`, a label for each row and how sure the model is
    /// of it. Above the cut-off it needs nobody. Without one all rows go to a
    /// person.
    pub fn sorted(&self, picked: &[(String, f64)], cut: Option<Cut>) -> (String, usize) {
        let mut out = String::new();
        let mut line = |cells: &mut dyn Iterator<Item = &str>| {
            let cells: Vec<String> = cells.map(|c| self.quoted(c)).collect();
            out += &(cells.join(&self.sep.to_string()) + "\n");
        };
        line(&mut self.names.iter().map(String::as_str).chain(ADDED));
        let mut alone = 0;
        for (row, (label, sure)) in self.rows.iter().zip(picked) {
            let is_alone = cut.is_some_and(|c| *sure > c.above);
            alone += usize::from(is_alone);
            let who = if is_alone { ALONE } else { PERSON };
            // Never rounded up to 1.
            let sure = format!("{:.4}", (sure * 1e4).floor() / 1e4);
            let more = [label.as_str(), &sure, who];
            line(&mut row.iter().map(String::as_str).chain(more));
        }
        (out, alone)
    }

    fn quoted(&self, cell: &str) -> String {
        match cell.contains([self.sep, '"', '\n', '\r']) {
            true => format!("\"{}\"", cell.replace('"', "\"\"")),
            false => cell.to_string(),
        }
    }
}

fn parse(text: &str, column: Option<&str>) -> Result<Table, String> {
    // What cuts the first line into the most cells is between the columns.
    let cells = |sep: &char| records(text, *sep).next().map_or(0, |r| r.1.len());
    let sep = separator(text).unwrap_or_else(|| {
        let most = [',', ';', '\t'].into_iter().rev().max_by_key(cells);
        most.unwrap_or(',')
    });
    let mut all = records(text, sep);
    let (_, names, _) = all.next().ok_or("the file is empty")?;
    let names: Vec<String> = names.iter().map(|n| n.trim().to_string()).collect();
    if let Some(name) = ADDED.iter().find(|a| names.iter().any(|n| n == *a)) {
        return Err(format!(
            "line 1: there is a column {name:?} already, which --sort adds. Give it another name"
        ));
    }
    let find = |name: &str| names.iter().position(|n| n.eq_ignore_ascii_case(name));
    let text = match column {
        Some(name) => find(name).ok_or_else(|| {
            format!(
                "line 1: no column is called {name:?}. The columns are: {}",
                names.join(", ")
            )
        })?,
        None => TEXTS.iter().find_map(|t| find(t)).ok_or_else(|| {
            format!(
                "line 1: frugl cannot tell which column is the text. Name it with --text, one of: \
                 {}. If line 1 is a text and no name, write the line `text` above it",
                names.join(", ")
            )
        })?,
    };
    let mut rows = Vec::new();
    for (lines, cells, quotes) in all {
        let wrong = match quotes {
            Quotes::Open => Some(
                "a quoted text starts here and never ends. Add the missing \" at its end".into(),
            ),
            Quotes::Inside => Some(INSIDE.to_string()),
            Quotes::Good if cells.len() != names.len() => Some(format!(
                "the row has {} cells and line 1 names {} columns. Put double quotes around a \
                 text that has {} in it",
                cells.len(),
                names.len(),
                called(sep)
            )),
            Quotes::Good => None,
        };
        if let Some(wrong) = wrong {
            return Err(format!("line {}: {wrong}", lines.start()));
        }
        rows.push(cells);
    }
    if rows.is_empty() {
        return Err("there is no row after the names of the columns".into());
    }
    Ok(Table {
        sep,
        names,
        rows,
        text,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_come_back_with_their_answers() {
        let text = "id;Text\n1;\" late; \"\"again\"\" \"\n2;\"two\nlines\"\n3;ok\n";
        let t = parse(text, None).unwrap();
        assert_eq!(
            t.texts().collect::<Vec<_>>(),
            ["late; \"again\"", "two\nlines", "ok"]
        );
        let cut = Cut {
            above: 0.9,
            alone: 1,
            wrong: 0,
            at_most: 0.05,
        };
        let picked = [("a;b", 0.99999), ("c", 0.9), ("", 0.0)].map(|p| (p.0.to_string(), p.1));
        let (out, alone) = t.sorted(&picked, Some(cut));
        assert_eq!(alone, 1);
        assert_eq!(
            out,
            "id;Text;answer;sure;goes to\n\
             1;\" late; \"\"again\"\" \";\"a;b\";0.9999;nobody\n\
             2;\"two\nlines\";c;0.9000;a person\n\
             3;ok;;0.0000;a person\n"
        );
        assert_eq!(t.sorted(&picked, None).1, 0);
    }

    #[test]
    fn a_table_that_cannot_be_read_names_the_line() {
        let fails = |text: &str, column: Option<&str>| parse(text, column).err().unwrap();
        assert!(fails("", None).contains("empty"));
        assert!(fails("text\n", None).contains("no row"));
        let e = fails("a,b\n1,2\n", None);
        assert!(e.contains("--text, one of: a, b"), "{e}");
        let e = fails("A great phone\nIt broke\n", None);
        assert!(e.contains("write the line `text` above it"), "{e}");
        let e = fails("a,b\n1,2\n", Some("c"));
        assert!(e.contains("no column is called \"c\""), "{e}");
        let e = fails("text,b\n1,2\n1,2,3\n", None);
        assert!(e.starts_with("line 3: the row has 3 cells"), "{e}");
        let e = fails("text,b\n1,2\n\"1,2\n", None);
        assert!(e.starts_with("line 3: a quoted text"), "{e}");
        let e = fails("text,sure\n1,2\n", None);
        assert!(e.contains("\"sure\" already"), "{e}");
        assert_eq!(parse("a,B\n1,2\n", Some("b")).unwrap().text, 1);
    }
}
