//! `frugl app TABLE`: a finished table as a page, with the rows that a person
//! has to check first.

use super::{STYLE, TIMEOUT, check_origin, page_headers};
use crate::file_error;
use crate::http::{HttpError, accept_each, read_request, read_rest, respond, respond_as};
use crate::job::read_text;
use crate::list;
use crate::score::table::{ALONE, GOES_TO, PERSON};
use crate::table::{self, Stop, Table};
use std::net::{TcpListener, TcpStream};
use std::path::Path;

/// The column with why a person has to check a row, if the table has it.
const WHY: &str = "why";

/// A cell with more letters or lines than this is closed until a click.
const SHORT: usize = 120;

/// The page of the table in `file` and what the terminal says of it.
pub fn read(file: &str) -> Result<(String, String), String> {
    let bytes = std::fs::read(file).map_err(|e| file_error(Path::new(file), &e))?;
    match table::sheet(&bytes) {
        Some(sheet) => page(
            file,
            Table::of_sheet(sheet.map_err(|e| format!("{file}: {e}"))?),
        ),
        None => page(file, Table::of_text(read_text(file, &bytes)?)),
    }
}

fn page(name: &str, table: Result<Table, Stop>) -> Result<(String, String), String> {
    let table = table.map_err(|e| match e {
        Stop::Empty => format!("{name} is empty"),
        Stop::OneColumn => format!("{name} has one column and no \"{GOES_TO}\" next to it"),
        Stop::Line(line, what) => format!("{name} line {line}: {what}"),
    })?;
    // A row that is left out would be one that nobody checks.
    if let Some(bad) = table.bad.first() {
        return Err(format!("{name} line {}: {}", bad.line, bad.what));
    }
    let names = &table.names;
    let column = |c: &str| names.iter().position(|n| n.eq_ignore_ascii_case(c));
    let goes = column(GOES_TO).ok_or_else(|| {
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        format!(
            "{name} has no column \"{GOES_TO}\", which says {PERSON:?} in each row to check. Its \
             columns are {}. frugl score --wrong 5 --sort NEW.csv -o SORTED.csv writes a table \
             with one",
            list(&names)
        )
    })?;
    let why = column(WHY);
    let (mut check, mut done, mut n) = (String::new(), String::new(), [0; 2]);
    for (line, cells) in &table.rows {
        let person = match cells[goes].as_str() {
            PERSON => true,
            ALONE => false,
            who => {
                return Err(format!(
                    "{name} line {line}: the column \"{GOES_TO}\" says {who:?}. Write {PERSON:?} in \
                     it for a row to check and {ALONE:?} for one that is done"
                ));
            }
        };
        let to = if person { &mut check } else { &mut done };
        n[usize::from(!person)] += 1;
        *to += "<article>";
        if let Some(why) = why.map(|c| cells[c].as_str()).filter(|w| !w.is_empty()) {
            *to += &format!("<p>{}</p>", escape(why));
        }
        let (mut short, mut long) = (String::new(), String::new());
        for (c, cell) in cells.iter().enumerate() {
            let (name, cell) = (escape(&names[c]), cell.as_str());
            if c == goes || Some(c) == why {
                continue;
            }
            if cell.contains('\n') || cell.chars().count() > SHORT {
                let cell = escape(cell);
                long += &format!("<details><summary>{name}</summary><pre>{cell}</pre></details>");
            } else if !cell.is_empty() {
                short += &format!("<div><dt>{name}</dt><dd>{}</dd></div>", escape(cell));
            }
        }
        *to += &format!("<dl>{short}</dl>{long}</article>\n");
    }
    let [person, alone] = n;
    let file = Path::new(name).file_name().unwrap_or_default();
    let file = escape(&file.to_string_lossy());
    let done = match alone {
        0 => String::new(),
        _ => format!(
            "<section class=\"card\"><details><summary>{alone} done</summary>\n<div \
             class=\"rows\">{done}</div></details></section>\n"
        ),
    };
    let html = format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>{file} - frugl</title>\n<link rel=\"icon\" href=\"data:,\">\n\
         <link rel=\"stylesheet\" href=\"style.css\">\n</head>\n<body>\n\
         <header class=\"hero\"><div class=\"wrap\"><p class=\"brand\">frugl</p>\
         <h1>{person} to check, {alone} done</h1><p class=\"lede\">{file} stays on this \
         computer. An answer that is done can still be wrong.</p></div></header>\n<main class=\"wrap\">\n<section class=\"card\">\
         <h2>For a person</h2>\n<div class=\"rows\">{check}</div></section>\n{done}</main>\n\
         </body>\n</html>\n"
    );
    let said = format!("{name}: {person} for a person to check, {alone} done");
    Ok((html, said))
}

/// `text` as text of a page, which a mail cannot turn into anything else.
fn escape(text: &str) -> String {
    (text.replace('&', "&amp;").replace('<', "&lt;"))
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Shows `page` on `port` until the process ends.
pub fn serve(listener: &TcpListener, port: u16, page: String) {
    let page: &'static str = page.leak();
    accept_each(listener.incoming(), |conn| {
        (std::thread::Builder::new().spawn(move || answer(conn, port, page))).map(|_| ())
    });
}

fn answer(mut conn: TcpStream, port: u16, page: &str) {
    let _ = conn.set_read_timeout(Some(TIMEOUT));
    let _ = conn.set_write_timeout(Some(TIMEOUT));
    let found = read_request(&mut conn).and_then(|r| {
        check_origin(&r, port)?;
        match (r.method.as_str(), r.path.as_str()) {
            ("GET", "/") => Ok(("text/html", page)),
            ("GET", "/style.css") => Ok(("text/css", STYLE)),
            _ => Err(HttpError::new(404, "there is nothing here".into())),
        }
    });
    // The browser may have left, which needs no answer.
    let _ = match found {
        Ok((kind, body)) => respond_as(&mut conn, 200, &page_headers(kind), body),
        Err(e) => {
            let body = format!(r#"{{"error":{}}}"#, frugl_train::json::quote(&e.message));
            let sent = respond(&mut conn, e.status, &body);
            read_rest(&conn);
            sent
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_for_a_person_come_first() {
        let table = "goes to;why;order;text\nnobody;;123;done\n\
                     a person;two orders;\"4; 5\";\"<b>hi</b>\nthere\"\n";
        let (page, said) = page("x/<i>.csv", Table::of_text(table)).unwrap();
        assert_eq!(said, "x/<i>.csv: 1 for a person to check, 1 done");
        let at = |what: &str| page.find(what).unwrap_or_else(|| panic!("{what}\n{page}"));
        assert!(at("<p>two orders</p>") < at("1 done</summary>"));
        assert!(at("1 done</summary>") < at("<dd>123</dd>"));
        at("<dd>4; 5</dd>");
        at("<summary>text</summary><pre>&lt;b&gt;hi&lt;/b&gt;\nthere</pre>");
        assert!(!page.contains("<b>") && !page.contains("<i>"));
    }

    #[test]
    fn a_table_that_does_not_say_what_to_check_is_an_error() {
        let error = |text: &str| page("a.csv", Table::of_text(text)).unwrap_err();
        let e = error("text,answer\nhi,mail\n");
        assert!(e.starts_with("a.csv has no column \"goes to\""), "{e}");
        assert!(e.contains("text and answer"), "{e}");
        let e = error("text,goes to\nhi\n");
        assert!(e.starts_with("a.csv line 2: there is 1 cell"), "{e}");
        let e = error("text,goes to\nhi,me\n");
        assert!(
            e.contains("line 2: the column \"goes to\" says \"me\""),
            "{e}"
        );
    }
}
