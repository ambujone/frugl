//! `frugl lsp`: the language server.
//!
//! It speaks the Language Server Protocol over stdin and stdout. A client
//! sends the whole text on each change. The server checks it once no other
//! message waits, so it never falls behind someone who types.

mod names;
mod show;

use frugl_front::{Analysis, Diagnostic, Span, analyze};
use frugl_train::json::{Json, quote};
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::sync::mpsc;

/// A file that is open in the editor.
struct Doc {
    text: String,
    version: Option<String>,
    /// What the text means. `None` until it is checked.
    analysis: Option<Analysis>,
    /// Whether the editor has the errors of this text.
    shown: bool,
}

impl Doc {
    fn checked(&mut self) -> (&str, &Analysis) {
        let a = self.analysis.get_or_insert_with(|| analyze(&self.text));
        (&self.text, a)
    }
}

pub fn command(args: &[String]) -> Result<(), String> {
    if !args.is_empty() {
        return Err("lsp takes no options. An editor starts it, see `frugl help lsp`".into());
    }
    let (send, messages) = mpsc::channel();
    std::thread::spawn(move || {
        let mut from = BufReader::new(io::stdin());
        while let Some(m) = read(&mut from) {
            if send.send(m).is_err() {
                break;
            }
        }
    });
    let mut docs: HashMap<String, Doc> = HashMap::new();
    let mut shutdown = false;
    loop {
        let message = match messages.try_recv() {
            Ok(m) => m,
            Err(_) => {
                publish(&mut docs);
                match messages.recv() {
                    Ok(m) => m,
                    // The editor is gone.
                    Err(_) => return Ok(()),
                }
            }
        };
        let message = match Json::parse(&message) {
            Ok(m) => m,
            Err(e) => {
                fail("null", -32700, &e);
                continue;
            }
        };
        let method = message.get("method").and_then(Json::as_str);
        let id = message.get("id").map(Json::tojson);
        let params = message.get("params").unwrap_or(&Json::Null);
        match (method, id) {
            (Some("exit"), _) if shutdown => return Ok(()),
            (Some("exit"), _) => return Err("the editor sent `exit` before `shutdown`".into()),
            (Some(m), None) => notify(&mut docs, m, params),
            (Some(m), Some(id)) => {
                shutdown |= m == "shutdown";
                match request(&mut docs, m, params) {
                    Some(result) => {
                        write(&format!(
                            r#"{{"jsonrpc":"2.0","id":{id},"result":{result}}}"#
                        ));
                    }
                    None => fail(&id, -32601, &format!("frugl lsp has no `{m}`")),
                }
            }
            // The answer to a request, which this server never sends.
            (None, _) => {}
        }
    }
}

/// Reads the body of the next message. `None` at the end of the input or if
/// it is no message.
fn read(from: &mut impl BufRead) -> Option<Vec<u8>> {
    let mut length = None;
    loop {
        let mut line = String::new();
        if from.read_line(&mut line).ok()? == 0 {
            return None;
        }
        match line.trim_end().split_once(':') {
            Some((name, value)) if name.eq_ignore_ascii_case("content-length") => {
                length = value.trim().parse::<u64>().ok();
            }
            Some(_) => {}
            None => break,
        }
    }
    let length = length?;
    let mut body = Vec::new();
    from.take(length).read_to_end(&mut body).ok()?;
    (body.len() as u64 == length).then_some(body)
}

fn write(body: &str) {
    let mut out = io::stdout().lock();
    // Without an editor that reads, the end of the input follows.
    let _ = write!(out, "Content-Length: {}\r\n\r\n{body}", body.len());
    let _ = out.flush();
}

fn fail(id: &str, code: i32, message: &str) {
    let message = quote(message);
    write(&format!(
        r#"{{"jsonrpc":"2.0","id":{id},"error":{{"code":{code},"message":{message}}}}}"#
    ));
}

/// The `uri` of the file that `params` are about.
fn uri(params: &Json) -> Option<&str> {
    params.get("textDocument")?.get("uri")?.as_str()
}

fn notify(docs: &mut HashMap<String, Doc>, method: &str, params: &Json) {
    let file = params.get("textDocument");
    let Some(uri) = uri(params) else { return };
    let text = match method {
        "textDocument/didOpen" => file.and_then(|f| f.get("text")),
        "textDocument/didChange" => match params.get("contentChanges") {
            Some(Json::Arr(changes)) => changes.last().and_then(|c| c.get("text")),
            _ => None,
        },
        "textDocument/didClose" => {
            docs.remove(uri);
            diagnostics(uri, None, "");
            None
        }
        _ => None,
    };
    if let Some(text) = text.and_then(Json::as_str) {
        let doc = Doc {
            text: text.into(),
            version: file.and_then(|f| f.get("version")).map(Json::tojson),
            analysis: None,
            shown: false,
        };
        docs.insert(uri.into(), doc);
    }
}

/// The result of a request as JSON. `None` for a method that this server does
/// not have.
fn request(docs: &mut HashMap<String, Doc>, method: &str, params: &Json) -> Option<String> {
    let null = || Some("null".to_string());
    match method {
        "initialize" => {
            return Some(format!(
                r#"{{"capabilities":{{"textDocumentSync":{{"openClose":true,"change":1}},"hoverProvider":true,"definitionProvider":true,"documentFormattingProvider":true,"inlayHintProvider":true}},"serverInfo":{{"name":"frugl","version":"{}"}}}}"#,
                env!("CARGO_PKG_VERSION")
            ));
        }
        "shutdown" => return null(),
        "textDocument/hover"
        | "textDocument/definition"
        | "textDocument/formatting"
        | "textDocument/inlayHint" => {}
        _ => return None,
    }
    let Some((uri, doc)) = uri(params).and_then(|u| docs.get_mut(u).map(|d| (u, d))) else {
        return null();
    };
    if method == "textDocument/formatting" {
        return match frugl_front::format(&doc.text) {
            Ok(new) if new != doc.text => {
                let all = range(&doc.text, Span::new(0, doc.text.len()));
                Some(format!(r#"[{{"range":{all},"newText":{}}}]"#, quote(&new)))
            }
            // The error in a program that does not parse is shown already.
            _ => Some("[]".into()),
        };
    }
    let (text, a) = doc.checked();
    let place = |p: Option<&Json>| p.and_then(|p| offset(text, p));
    if method == "textDocument/inlayHint" {
        let within = |end| place(params.get("range").and_then(|r| r.get(end)));
        let (lo, hi) = (within("start").unwrap_or(0), within("end"));
        let hints: Vec<String> = show::hints(a)
            .into_iter()
            .filter(|(at, _)| lo <= *at && hi.is_none_or(|hi| *at <= hi))
            .map(|(at, label)| {
                let (at, label) = (position(text, at), quote(&label));
                format!(r#"{{"position":{at},"label":{label},"kind":1}}"#)
            })
            .collect();
        return Some(format!("[{}]", hints.join(",")));
    }
    let Some(at) = place(params.get("position")) else {
        return null();
    };
    if method == "textDocument/definition" {
        return match names::definition(&a.program, at) {
            Some(to) => {
                let to = range(text, to);
                Some(format!(r#"{{"uri":{},"range":{to}}}"#, quote(uri)))
            }
            None => null(),
        };
    }
    match show::hover(a, text, at) {
        Some(says) => Some(format!(
            r#"{{"contents":{{"kind":"markdown","value":{}}}}}"#,
            quote(&says)
        )),
        None => null(),
    }
}

/// Checks the files that changed and shows their errors.
fn publish(docs: &mut HashMap<String, Doc>) {
    for (uri, doc) in docs.iter_mut() {
        if doc.shown {
            continue;
        }
        doc.shown = true;
        let version = doc.version.clone();
        let (text, a) = doc.checked();
        let shown: Vec<String> = (a.errors.iter().map(|d| (1, d)))
            .chain(a.warnings.iter().map(|d| (2, d)))
            .map(|(severity, d)| diagnostic(uri, text, severity, d))
            .collect();
        diagnostics(uri, version.as_deref(), &shown.join(","));
    }
}

fn diagnostics(uri: &str, version: Option<&str>, list: &str) {
    let version = version.map_or(String::new(), |v| format!(r#""version":{v},"#));
    let uri = quote(uri);
    write(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/publishDiagnostics","params":{{"uri":{uri},{version}"diagnostics":[{list}]}}}}"#
    ));
}

/// One error or warning. A note without a place in the file is a line of the
/// message.
fn diagnostic(uri: &str, text: &str, severity: u8, d: &Diagnostic) -> String {
    let (mut message, mut related) = (d.message.clone(), Vec::new());
    for n in &d.notes {
        match n.span.filter(|s| !s.in_part()) {
            Some(span) => related.push(format!(
                r#"{{"location":{{"uri":{},"range":{}}},"message":{}}}"#,
                quote(uri),
                range(text, span),
                quote(&n.message)
            )),
            None => message += &format!("\n{}", n.message),
        }
    }
    let at = range(text, d.span);
    format!(
        r#"{{"range":{at},"severity":{severity},"source":"frugl","message":{},"relatedInformation":[{}]}}"#,
        quote(&message),
        related.join(",")
    )
}

fn range(text: &str, span: Span) -> String {
    let (start, end) = (span.lo as usize, span.hi as usize);
    let (start, end) = (position(text, start), position(text, end));
    format!(r#"{{"start":{start},"end":{end}}}"#)
}

/// The line and the UTF-16 column of byte `at`, which the protocol counts
/// from 0.
fn position(text: &str, at: usize) -> String {
    let before = &text[..floor(text, at)];
    let start = before.rfind('\n').map_or(0, |i| i + 1);
    let line = before.matches('\n').count();
    let character = before[start..].encode_utf16().count();
    format!(r#"{{"line":{line},"character":{character}}}"#)
}

/// The byte at `position`. One past the end of a line is its end.
fn offset(text: &str, position: &Json) -> Option<usize> {
    let line = position.get("line")?.as_u64()?;
    let character = position.get("character")?.as_u64()?;
    let mut start = 0;
    for _ in 0..line {
        match text[start..].find('\n') {
            Some(i) => start += i + 1,
            None => return Some(text.len()),
        }
    }
    let line = text[start..].split('\n').next()?.trim_end_matches('\r');
    let mut units = 0;
    for (i, c) in line.char_indices() {
        if units >= character {
            return Some(start + i);
        }
        units += c.len_utf16() as u64;
    }
    Some(start + line.len())
}

/// The start of the character that byte `at` is in.
fn floor(text: &str, at: usize) -> usize {
    let mut at = at.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}
