//! Which answers of a table somebody accepted, as one of its columns says, so
//! that a model learns no answer that was refused.

use crate::job::rows_on;
use std::collections::HashSet;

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
pub enum Decided {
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

impl Decided {
    /// Whether the answer of the row on `line` is none to learn.
    pub fn refuses(&self, line: usize) -> bool {
        matches!(self, Decided::By { yes, .. } if !yes.contains(&line))
    }

    /// What to say of the file `data`, whose columns are `names`, if it left out
    /// the rows on the lines `refused`. Fails if no row is left.
    pub fn say(
        &self,
        data: &str,
        names: &[String],
        refused: &[usize],
    ) -> Result<Option<String>, String> {
        Ok(match self {
            Decided::By { column, good, yes } if yes.is_empty() => {
                return Err(format!(
                    "{:?} accepts no row of {data}, so there is no answer to learn. Write {good} \
                     there for the good ones, or take the column out to learn every row",
                    names[*column]
                ));
            }
            Decided::By { column, .. } if !refused.is_empty() => Some(format!(
                "Left out {} that {:?} does not accept. To learn them too, take that column out",
                rows_on(refused),
                names[*column]
            )),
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
        (list.iter())
            .find(|w| w.0.eq_ignore_ascii_case(cell))
            .map(|w| w.1)
    };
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
            let cell = text(&cells[column]);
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
    for c in (0..names.len()).filter(|c| *c != answer && !asks.contains(c)) {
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
}
