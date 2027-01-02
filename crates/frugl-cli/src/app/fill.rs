//! Filling in a whole table on the page: the user's file in and the same file out with the
//! answers of the trained model in the empty cells. What the user wrote stays. One more
//! column says which cells are from the AI and where it would write something else.

use super::App;
use super::chat::changed;
use super::examples::{self, ToFill};
use super::run::{self, Phase};
use crate::datafile::{self, records};
use crate::http::HttpError;
use crate::predict::row;
use crate::right::plain;
use crate::xlsx::{self, Texts};
use crate::{file_error, table};

/// The copy of the user's table in the folder of a run.
pub const GIVEN: &str = "given-table";

/// The table that `frugl predict` reads and the one that it writes.
const TO_FILL: &str = "to-fill.csv";
const FILLED: &str = "filled.csv";

/// The name of the column that says which cells are from the AI.
const DID: &str = "What the AI did";

/// The user's `file`, which was read as `table`, with `texts` in its cells.
fn put(file: &[u8], table: &ToFill, texts: &Texts) -> Result<Vec<u8>, String> {
    let Some(sep) = table.sep else {
        return xlsx::put(file, texts);
    };
    let text = datafile::any_text(file).ok_or("the text is damaged")?;
    let end = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let same = text.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = same.lines().collect();
    // Excel reads other letters than English ones only after this mark, and the line that
    // names the separator only without it.
    let mut out = match datafile::separator(&text) {
        Some(_) => String::new(),
        None => "\u{feff}".into(),
    };
    let mut done = 0;
    let mut copy = |out: &mut String, to: usize| {
        for line in &lines[done.min(to)..to.min(lines.len())] {
            *out += line.trim_start_matches('\u{feff}');
            *out += end;
        }
        done = to;
    };
    for (at, mut cells, _) in records(&text, sep) {
        let new = texts.get(at.start());
        // A file with one column has no separator yet.
        if new.is_none() && sep != '\0' {
            continue;
        }
        copy(&mut out, at.start() - 1);
        for (c, text) in new.into_iter().flatten() {
            cells.resize(cells.len().max(c + 1), String::new());
            cells[*c].clone_from(text);
        }
        out += &row(&cells, &[], if sep == '\0' { ',' } else { sep }, end);
        copy(&mut String::new(), *at.end());
    }
    copy(&mut out, lines.len());
    Ok(out.into_bytes())
}

/// Fills in the table in `body`, its name, a newline and the file. Without a name it is
/// the one that the model learned from.
pub fn fill(app: &App, body: &[u8]) -> Result<Vec<u8>, HttpError> {
    let busy = |e: &str| HttpError::new(409, e.into());
    let (name, file) = super::named_file(body);
    let (dir, asks, fills, name, given) = {
        let mut state = app.lock();
        let state = &mut *state;
        let run = match &mut state.run {
            Some(run) if run.saving() => {
                return Err(busy("The AI is busy with something else. Wait a moment."));
            }
            Some(run) if run.phase == Phase::Done && !run.asks.is_empty() => run,
            _ => return Err(busy("Teach it with a spreadsheet first.")),
        };
        run.filling = true;
        run.notes.clear();
        run.go_on();
        // The model that the page talks to takes memory too.
        state.chat = None;
        let (given, name) = match name.is_empty() {
            true => (true, run.given.clone().unwrap_or_default()),
            false => (false, name),
        };
        (
            run.dir.clone(),
            run.asks.clone(),
            run.fills.clone(),
            name,
            given,
        )
    };
    let work = || {
        let own;
        let file = match given {
            true => {
                let path = dir.join(GIVEN);
                own = std::fs::read(&path).map_err(|e| file_error(&path, &e))?;
                &own[..]
            }
            false => file,
        };
        // The page reads the table as it did for the training, so the same files work.
        let table = examples::to_fill(&name, file, &asks, &fills).map_err(|e| e.join("\n"))?;
        let names = &table.names;
        let (column, mut next) = match table::called(names, &fills) {
            Some(c) => (c, names.len()),
            None => (names.len(), names.len() + 1),
        };
        // A file that was filled in before has the column.
        if let Some(c) = table::called(names, DID) {
            next = c;
        }
        let mut texts = Texts::new();
        let mut set = |line: usize, c: usize, text: String| {
            let all = texts.entry(line).or_default();
            all.push((c, text));
            all.sort_unstable();
        };
        if let Some(head) = table.head {
            if column == names.len() {
                set(head, column, fills.clone());
            }
            set(head, next, DID.into());
        }
        let empty = |cells: &[String]| cells.get(column).is_none_or(|c| c.trim().is_empty());
        // What cannot be written says so before the AI works.
        let blank = table.rows.iter().filter(|r| empty(&r.1));
        put(
            file,
            &table,
            &blank
                .map(|r| (r.0, vec![(column, String::new())]))
                .collect(),
        )
        .map_err(|e| format!("{name}: {e}."))?;
        let text: String = (std::iter::once(names).chain(table.rows.iter().map(|r| &r.1)))
            .map(|r| row(r, &[], ',', "\n"))
            .collect();
        let (input, output) = (dir.join(TO_FILL), dir.join(FILLED));
        std::fs::write(&input, text).map_err(|e| file_error(&input, &e))?;
        let _ = std::fs::remove_file(&output);
        let path = |p: &std::path::Path| p.display().to_string();
        let (folder, from, to) = (path(&dir), path(&input), path(&output));
        let mut args = vec!["predict", &folder, &from, "-o", &to];
        args.extend(app.backend());
        let done = run::frugl(app, &dir, &args, || ());
        // A text that is too long leaves an empty cell and the rest is there.
        let text = std::fs::read_to_string(&output).unwrap_or_default();
        let answers: Vec<String> = (records(&text, ',').skip(1))
            .map(|(_, mut cells, _)| cells.pop().unwrap_or_default())
            .collect();
        if answers.len() != table.rows.len() {
            let e = done.err().unwrap_or_else(|| "The AI stopped early.".into());
            return Err(changed(&dir, &e).unwrap_or_else(|| e.replace(&from, &name)));
        }
        let asked: Vec<usize> = (asks.iter())
            .filter_map(|a| table::called(names, a))
            .collect();
        let (mut filled, mut other) = (0, 0);
        for ((line, cells), answer) in table.rows.iter().zip(answers) {
            let did = if asked.iter().all(|&c| cells[c].is_empty()) {
                "no answer, there is nothing to read".into()
            } else if answer.is_empty() {
                "no answer, the text is too long".into()
            } else if empty(cells) {
                filled += 1;
                set(*line, column, answer);
                "filled in".into()
            } else if plain(&answer) == plain(&cells[column]) {
                String::new()
            } else {
                other += 1;
                format!("would write {answer}")
            };
            // What the column said before still holds then.
            if !did.is_empty() {
                set(*line, next, did);
            }
        }
        Ok((put(file, &table, &texts)?, filled, other, table.notes))
    };
    let done = work();
    app.run(|run| run.filling = false);
    let (bytes, filled, other, notes) = done.map_err(|e| HttpError::new(400, e))?;
    app.run(|run| {
        (run.filled, run.other) = (filled, other);
        run.notes = notes.join(" ");
    });
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A text file keeps its separator, its other lines and the letters of each number.
    #[test]
    fn a_text_file_stays_as_it_is() {
        let filled = |file: &[u8], ask: &str, texts: &[(usize, usize, &str)]| {
            let table = examples::to_fill("t.csv", file, &[ask.into()], "Kind");
            let table = table.unwrap_or_else(|e| panic!("{e:?}"));
            let mut all = Texts::new();
            for &(line, c, text) in texts {
                all.entry(line).or_default().push((c, text.into()));
            }
            String::from_utf8(put(file, &table, &all).unwrap()).unwrap()
        };
        assert_eq!(
            filled(
                b"Costs of May\r\n\r\nText;Kind;Sum\r\n\"a; \"\"b\"\"\r\nc\";;89,00\r\nd;k;1.50\r\n",
                "Text",
                &[(3, 3, "Did"), (4, 1, "k"), (4, 3, "filled in")]
            ),
            "\u{feff}Costs of May\r\n\r\nText;Kind;Sum;Did\r\n\"a; \"\"b\"\"\r\nc\";k;89,00;filled in\r\nd;k;1.50\r\n"
        );
        // One column gets its first separator, and old letters become new ones.
        assert_eq!(
            filled(
                b"Text\nhello, m\xfcll\nhi",
                "Text",
                &[(1, 1, "Kind"), (2, 1, "k")]
            ),
            "\u{feff}Text,Kind\n\"hello, m\u{fc}ll\",k\nhi\n"
        );
    }
}
