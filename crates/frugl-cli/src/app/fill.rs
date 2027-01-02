//! Filling in a whole table on the page: the user's table in and an Excel file out with the
//! answers of the trained model in the empty cells. What the user wrote stays. One more
//! column says which cells are from the AI and where it would write something else.

use super::App;
use super::chat::changed;
use super::examples;
use super::run::{self, Phase};
use crate::datafile::records;
use crate::http::HttpError;
use crate::right::plain;
use crate::{file_error, table, xlsx};

/// The copy of the user's table in the folder of a run.
pub const GIVEN: &str = "given-table";

/// The table that `frugl predict` reads and the one that it writes.
const TO_FILL: &str = "to-fill.csv";
const FILLED: &str = "filled.csv";

/// The name of the column that says which cells are from the AI.
const DID: &str = "What the AI did";

/// Fills in the table in `body`, its name, a newline and the file. Without the file it
/// is the one that the model learned from.
pub fn fill(app: &App, body: &[u8]) -> Result<Vec<u8>, HttpError> {
    let busy = |e: &str| HttpError::new(409, e.into());
    let (name, file) = super::named_file(body);
    let (dir, asks, fills) = {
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
        run.left_out.clear();
        run.go_on();
        // The model that the page talks to takes memory too.
        state.chat = None;
        (run.dir.clone(), run.asks.clone(), run.fills.clone())
    };
    let work = || {
        let given;
        let file = match file.is_empty() {
            true => {
                let path = dir.join(GIVEN);
                given = std::fs::read(&path).map_err(|e| file_error(&path, &e))?;
                &given[..]
            }
            false => file,
        };
        // The page reads the table as it did for the training, so the same files work.
        let (mut names, mut rows, left_out) =
            examples::to_fill(&name, file, &asks).map_err(|e| e.join("\n"))?;
        let text: String = (std::iter::once(&names).chain(&rows))
            .map(|r| crate::predict::row(r, &[], ',', "\n"))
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
        if answers.len() != rows.len() {
            let e = done.err().unwrap_or_else(|| "The AI stopped early.".into());
            return Err(changed(&dir, &e).unwrap_or_else(|| e.replace(&from, &name)));
        }
        let column = table::called(&names, &fills).unwrap_or_else(|| {
            names.push(fills.clone());
            rows.iter_mut().for_each(|r| r.push(String::new()));
            names.len() - 1
        });
        names.push(DID.into());
        let (mut filled, mut other) = (0, 0);
        for (row, answer) in rows.iter_mut().zip(answers) {
            let did = if answer.is_empty() {
                "no answer, the text is too long".into()
            } else if row[column].trim().is_empty() {
                filled += 1;
                row[column] = answer;
                "filled in".into()
            } else if plain(&answer) == plain(&row[column]) {
                String::new()
            } else {
                other += 1;
                format!("would write {answer}")
            };
            row.push(did);
        }
        rows.insert(0, names);
        Ok((xlsx::write(&rows)?, filled, other, left_out))
    };
    let done = work();
    app.run(|run| run.filling = false);
    let (bytes, filled, other, left_out) = done.map_err(|e| HttpError::new(400, e))?;
    app.run(|run| {
        (run.filled, run.other) = (filled, other);
        run.left_out = left_out.join(" ");
    });
    Ok(bytes)
}
