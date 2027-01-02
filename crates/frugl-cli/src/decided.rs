//! Which answers of a table somebody accepted, as one of its columns says, so
//! that a model learns no answer that was refused.

use crate::job::rows_on;
use std::collections::{HashMap, HashSet};

/// Names of a column that says yes or no to an answer, and what a yes in it
/// means. In a cell they say the same.
const DECISIONS: [(&str, bool); 11] = [
    ("accepted", true),
    ("accept", true),
    ("approved", true),
    ("approve", true),
    ("approval", true),
    ("rejected", false),
    ("reject", false),
    ("refused", false),
    ("declined", false),
    ("not accepted", false),
    ("not approved", false),
];

/// Marks for a yes in a column that has nothing in its other cells.
const MARKS: [&str; 3] = ["x", "\u{2713}", "\u{2714}"];

/// Names of a column that can hold `approved` and `rejected` for an answer.
const STATUS: [&str; 4] = ["status", "decision", "verdict", "review"];

/// The word for a good answer in a column of [`STATUS`].
const STATUS_GOOD: &str = "approved";

/// Yes and no in a column of [`DECISIONS`], also as Excel writes them in other
/// languages.
const PLAIN: [(&str, bool); 33] = [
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
    ("ja", true),
    ("nein", false),
    ("nee", false),
    ("nej", false),
    ("wahr", true),
    ("falsch", false),
    ("oui", true),
    ("non", false),
    ("vrai", true),
    ("faux", false),
    ("s\u{ed}", true),
    ("s\u{ec}", true),
    ("si", true),
    ("verdadero", true),
    ("falso", false),
    ("vero", true),
    ("sim", true),
    ("n\u{e3}o", false),
    ("verdadeiro", true),
    ("tak", true),
    ("nie", false),
    ("\u{662f}", true),
    ("\u{5426}", false),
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
pub enum Decided {
    No,
    /// The `columns` all accept the rows on the lines `yes`. A good one has the
    /// word `good` in the first.
    By {
        columns: Vec<usize>,
        good: &'static str,
        yes: HashSet<usize>,
    },
    /// `column` has such words, but its name or the word on line `odd` leaves
    /// a doubt, so no row is left out.
    Maybe {
        column: usize,
        odd: Option<usize>,
    },
    /// The name of `column` says that it decides, and `word` on `line` is none that
    /// frugl knows. A refused answer may be learned, so the person has to say.
    Unknown {
        column: usize,
        line: usize,
        word: String,
    },
}

/// `"accepted" does not accept`, for the `columns` of a table.
pub fn refuse(names: &[String], columns: &[usize]) -> String {
    let shown: Vec<String> = columns.iter().map(|&c| format!("{:?}", names[c])).collect();
    let does = if shown.len() == 1 { "does" } else { "do" };
    format!("{} {does} not accept", crate::list(&shown))
}

impl Decided {
    /// Whether the answer of the row on `line` is none to learn.
    pub fn refuses(&self, line: usize) -> bool {
        matches!(self, Decided::By { yes, .. } if !yes.contains(&line))
    }

    /// What to say of the file `data`, whose columns are `names`, if it left out
    /// the rows on the lines `refused`. Fails if no row is left or if it cannot tell.
    pub fn say(
        &self,
        data: &str,
        names: &[String],
        refused: &[usize],
    ) -> Result<Option<String>, String> {
        Ok(match self {
            Decided::By { columns, good, yes } if yes.is_empty() => {
                return Err(format!(
                    "{:?} accepts no row of {data}, so there is no answer to learn. Write {good} \
                     there for the good ones, or take the column out to learn every row",
                    names[columns[0]]
                ));
            }
            Decided::By { columns, .. } if !refused.is_empty() => Some(format!(
                "Left out {} that {}. To learn them too, take {} out",
                rows_on(refused),
                refuse(names, columns),
                match columns.len() {
                    1 => "that column",
                    _ => "those columns",
                }
            )),
            Decided::Unknown { column, line, word } => {
                let name = &names[*column];
                return Err(format!(
                    "{data} line {line}: {name:?} has {word:?} there and frugl cannot tell if that \
                     answer is a good one. Write yes or no in that column to learn the good ones \
                     only, or give it another name to learn every row"
                ));
            }
            Decided::Maybe { column, odd } => {
                let odd = odd.map_or(String::new(), |l| format!(" (line {l} has another word)"));
                Some(format!(
                    "{:?} may say which answers are good{odd}, but every row is learned. To learn \
                     the good ones only, name that column \"accepted\" and write yes or no in each \
                     row",
                    names[*column]
                ))
            }
            _ => None,
        })
    }
}

/// The column `name` in small letters and what a yes in it means, if it is one of
/// [`DECISIONS`]. `is_accepted`, `Was accepted`, `Accepted?` and `Accepted (Y/N)`
/// are `accepted`.
fn meant(name: &str) -> (String, Option<bool>) {
    let name = name.split('(').next().unwrap_or_default();
    let name: String = (name.chars())
        .filter(|c| c.is_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let short = name.strip_prefix("is").or(name.strip_prefix("was"));
    let short = short.unwrap_or(&name);
    let named = DECISIONS.iter().find(|w| w.0 == short).map(|w| w.1);
    (name, named)
}

/// Whether the column `name` can say which answers are good.
pub fn decides(name: &str) -> bool {
    let (name, named) = meant(name);
    named.is_some() || STATUS.contains(&name.as_str())
}

/// Which answers of `rows`, in the column `answer`, were accepted. Rows are left
/// out only if a column of [`DECISIONS`] or [`STATUS`] has no word but those known
/// here. The columns `asks` are the question, so they decide on nothing. Where the
/// answers are `labels` or fields a column of [`STATUS`] often says what became of
/// the thing in the text, such as an expense, so it only leaves a doubt. `text`
/// gives that of a cell.
pub fn decisions<T>(
    names: &[String],
    rows: &[(usize, Vec<T>)],
    asks: &[usize],
    (answer, labels): (usize, bool),
    text: impl Fn(&T) -> String,
) -> Decided {
    let word = |list: &[(&str, bool)], cell: &str| {
        let cell = cell.to_lowercase();
        list.iter().find(|w| w.0 == cell).map(|w| w.1)
    };
    let column = |column: usize| {
        let (name, named) = meant(&names[column]);
        let mark = |cell: &str| MARKS.iter().any(|m| m.eq_ignore_ascii_case(cell));
        let marks = (rows.iter().map(|(_, cells)| text(&cells[column])))
            .all(|cell| cell.is_empty() || mark(&cell));
        let (mut yes, mut empty) = (HashSet::new(), Vec::new());
        let (mut no, mut filled, mut odd) = (0, 0, None);
        let mut strange = HashMap::new();
        for (line, cells) in rows {
            let cell = text(&cells[column]);
            if cell.is_empty() {
                empty.push(*line);
                continue;
            }
            filled += 1;
            let plain = || Some((marks || word(&PLAIN, &cell)?) == named?);
            match word(&DECISIONS, &cell).or_else(plain) {
                Some(true) => _ = yes.insert(*line),
                Some(false) => no += 1,
                None if UNDECIDED.iter().any(|u| u.eq_ignore_ascii_case(&cell)) => {}
                None => {
                    odd.get_or_insert(*line);
                    strange.entry(cell).or_insert(*line);
                }
            }
        }
        let known = yes.len() + no;
        // `rejected` can hold the worse answer, which is "No" where "Yes" is
        // the good one.
        let worse = named == Some(false)
            && (rows.iter()).all(|(_, c)| word(&PLAIN, &text(&c[answer])).is_some());
        let sure = match named {
            Some(_) => known > 0 && !worse,
            None => STATUS.contains(&name.as_str()) && !yes.is_empty(),
        };
        if sure && odd.is_none() && (named.is_some() || !labels) {
            // Who only marks the refused ones leaves the good ones empty.
            if named == Some(false) && yes.is_empty() {
                yes.extend(empty);
            }
            let good = match named {
                Some(true) => "yes",
                Some(false) => "no",
                None => STATUS_GOOD,
            };
            let columns = vec![column];
            return Decided::By { columns, good, yes };
        }
        // Such a name alone leaves a doubt. A column of worse answers has no
        // empty cell.
        let unclear = match named {
            Some(true) => filled > 0,
            Some(false) => filled > 0 && !empty.is_empty(),
            None => false,
        };
        let words = known > 0 && known * 2 >= filled && (no > 0 || named.is_some());
        // Each row has another word in a column of names or dates, which decides on
        // nothing.
        let decides = match named {
            Some(true) => !empty.is_empty() || known > 0 || strange.len() * 4 <= filled,
            Some(false) => !worse,
            None => false,
        };
        let first = strange.into_iter().min_by_key(|s| s.1);
        if let Some((word, line)) = first.filter(|_| decides && (words || unclear)) {
            return Decided::Unknown { column, line, word };
        }
        match words || unclear {
            true => Decided::Maybe { column, odd },
            false => Decided::No,
        }
    };
    // A column whose name says accepted decides before one called `status`, and a
    // row has to pass all of those.
    let (mut found, mut status) = (Decided::No, Decided::No);
    for c in (0..names.len()).filter(|c| *c != answer && !asks.contains(c)) {
        match (column(c), &mut found) {
            (
                new @ Decided::By {
                    good: STATUS_GOOD, ..
                },
                _,
            ) => {
                if matches!(status, Decided::No) {
                    status = new;
                }
            }
            (Decided::By { yes: new, .. }, Decided::By { columns, yes, .. }) => {
                columns.push(c);
                yes.retain(|line| new.contains(line));
            }
            (new @ Decided::Unknown { .. }, _) => return new,
            (new @ Decided::By { .. }, _) => found = new,
            (new, Decided::No) => found = new,
            _ => {}
        }
    }
    match (&found, status) {
        (Decided::By { .. }, _) | (_, Decided::No) => found,
        (_, status) => status,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What [`decisions`] says of a table of 12 rows whose last column `name`
    /// has `cells` again and again: the lines that it keeps, or `None` for all
    /// and whether there is a doubt.
    fn decided(name: &str, answers: [&str; 2], cells: &[&str]) -> (Option<Vec<usize>>, bool) {
        let row = |i: usize| {
            let q = format!("q {i}");
            let cells = [q.as_str(), answers[i % 2], cells[i % cells.len()]];
            (i + 2, cells.map(String::from).to_vec())
        };
        let names = ["question", "answer", name].map(String::from);
        let rows: Vec<_> = (0..12).map(row).collect();
        match decisions(&names, &rows, &[0], (1, false), String::clone) {
            Decided::No => (None, false),
            Decided::Maybe { .. } => (None, true),
            Decided::Unknown { line, word, .. } => panic!("line {line}: {word}"),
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
            ("Accepted (Y/N)", ["Y", "N", "N"]),
            ("accepted", ["Oui", "Non", "non"]),
            ("approved", ["JA", "nein", ""]),
            ("accepted", ["S\u{cd}", "no", "NO"]),
            ("rejected", ["FALSO", "VERDADERO", "sim"]),
            ("Approval", ["yes", "no", ""]),
            ("status", ["Approved", "Not approved", ""]),
            // A mark for each good one, and nothing in the others.
            ("accepted", ["x", "", ""]),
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
            ("accepted", ["", "", ""], false),
            ("accepted_by", ["1", "0", "0"], false),
            ("status", ["approved", "closed", "closed"], false),
            ("rejected", ["worse 1", "worse 2", "No"], false),
            ("payment", ["approved", "declined", "declined"], true),
            ("status", ["approved", "rejected", "done"], true),
        ] {
            let got = decided(name, ["a", "b"], &cells);
            assert_eq!(got, (None, doubt), "{name} {cells:?}");
        }
        // Who approved the answer, with another name in each row.
        let names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"];
        assert_eq!(decided("approved", ["a", "b"], &names), (None, true));
        // The status of an expense says nothing of its category.
        let status = ["question", "answer", "status"].map(String::from);
        let row = |i: usize| {
            (
                i,
                ["q", "a", ["approved", "rejected"][i % 2]].map(String::from),
            )
        };
        let rows: Vec<_> = (0..12).map(row).map(|(i, r)| (i, r.to_vec())).collect();
        let of = |labels| decisions(&status, &rows, &[0], (1, labels), String::clone);
        assert!(matches!(of(false), Decided::By { .. }));
        assert!(matches!(of(true), Decided::Maybe { odd: None, .. }));
        // The worse answer to a question of yes or no.
        let got = decided("rejected", ["Yes", "No"], &["No", "Yes"]);
        assert_eq!(got, (None, true));
    }

    /// Such a column decides, but not by words that frugl knows. So no answer of it is
    /// learned before the person says which are good.
    #[test]
    fn a_word_that_may_refuse_an_answer_is_an_error() {
        for (name, cells, word) in [
            ("accepted", ["good", "bad", "bad"], "good"),
            ("approved", ["Bo", "Al", "Bo"], "Bo"),
            ("accepted", ["2026-05-01", "", ""], "2026-05-01"),
            ("rejected", ["", "wrong tone", "rude"], "wrong tone"),
            ("accepted", ["1", "0", "7"], "7"),
            // A mark next to a yes may be a no.
            ("accepted", ["yes", "yes", "x"], "x"),
        ] {
            let names = ["question", "answer", name].map(String::from);
            let row = |i: usize| (i, ["q", "a", cells[i % 3]].map(String::from).to_vec());
            let rows: Vec<_> = (0..12).map(row).collect();
            let found = decisions(&names, &rows, &[0], (1, false), String::clone);
            let e = found.say("f.csv", &names, &[]).unwrap_err();
            assert!(e.contains(&format!("{name:?} has {word:?}")), "{e}");
        }
    }

    /// A row has to pass each column that says accepted. The status of a claim is
    /// not that of its answer if there is one.
    #[test]
    fn a_row_passes_every_column_of_decisions() {
        let names = ["question", "answer", "status", "rejected", "accepted"].map(String::from);
        let row = |i: usize| {
            let status = ["approved", "rejected"][i % 2];
            let cells = [
                "q",
                "a",
                status,
                ["", "yes", ""][i % 3],
                ["yes", "yes", "no"][i % 3],
            ];
            (i, cells.map(String::from).to_vec())
        };
        let rows: Vec<_> = (0..12).map(row).collect();
        let found = decisions(&names, &rows, &[0], (1, false), String::clone);
        let Decided::By { columns, yes, .. } = &found else {
            panic!("no decision");
        };
        assert_eq!((&columns[..], yes.len()), (&[3, 4][..], 4));
        assert!((0..12).all(|i| yes.contains(&i) == (i % 3 == 0)));
        let said = found.say("f.csv", &names, &[1, 2]).unwrap().unwrap();
        let want = "Left out 2 rows (lines 1 and 2) that \"rejected\" and \"accepted\" do not \
                    accept. To learn them too, take those columns out";
        assert_eq!(said, want);
    }
}
