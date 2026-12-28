//! The table of `frugl score --sort FILE`: new texts, which come back with the
//! answer of the model and who should take each.

use super::sure::Cut;
use crate::predict::{Texts, row};

/// The columns that are added: the label, how sure the model is of it and
/// whether that is enough.
pub const ADDED: [&str; 3] = ["answer", "sure", GOES_TO];

/// The name of the last column.
pub const GOES_TO: &str = "goes to";

/// What the last column says.
pub const ALONE: &str = "nobody";
pub const PERSON: &str = "a person";

/// The table of `texts` with `picked`, a label for each row and how sure the
/// model is of it, and how many rows need nobody: those above the cut-off.
/// Without one all go to a person.
pub fn sorted(texts: &Texts, picked: &[(String, f64)], cut: Option<Cut>) -> (String, usize) {
    let mut out = texts.head.clone();
    let mut alone = 0;
    for ((_, cells, _), (label, sure)) in texts.rows.iter().zip(picked) {
        let is_alone = cut.is_some_and(|c| *sure > c.above);
        alone += usize::from(is_alone);
        let who = if is_alone { ALONE } else { PERSON };
        // Never rounded up to 1.
        let sure = format!("{:.4}", (sure * 1e4).floor() / 1e4);
        out += &row(cells, &[label, &sure, who], texts.sep, texts.end);
    }
    (out, alone)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_come_back_with_their_answers() {
        let cells = |c: [&str; 2]| c.map(String::from).to_vec();
        let texts = Texts {
            head: row(&cells(["id", "Text"]), &ADDED, ';', "\n"),
            sep: ';',
            end: "\n",
            rows: vec![
                (2, cells(["1", "late; \"again\""]), String::new()),
                (3, cells(["2", "two\nlines"]), String::new()),
                (5, cells(["3", "ok"]), String::new()),
            ],
        };
        let cut = Cut {
            above: 0.9,
            alone: 1,
            wrong: 0,
            at_most: 0.05,
        };
        let picked = [("a;b", 0.99999), ("c", 0.9), ("", 0.0)].map(|p| (p.0.to_string(), p.1));
        let (out, alone) = sorted(&texts, &picked, Some(cut));
        assert_eq!(alone, 1);
        assert_eq!(
            out,
            "id;Text;answer;sure;goes to\n\
             1;\"late; \"\"again\"\"\";\"a;b\";0.9999;nobody\n\
             2;\"two\nlines\";c;0.9000;a person\n\
             3;ok;;0.0000;a person\n"
        );
        assert_eq!(sorted(&texts, &picked, None).1, 0);
    }
}
