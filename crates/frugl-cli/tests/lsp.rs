//! Speaks to `frugl lsp` as an editor does.

#[path = "../../frugl-front/tests/common/mod.rs"]
mod common;

use common::{Rng, repo};
use frugl_train::json::{Json, quote};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

const URI: &str = "file:///a%20b/model.frugl";

const TINY: &str = "\
const B = 2;
const C = 4;
model M {
  param w: f32[C, 2*C] = ones;
}
// Halves x.
fn half[..N](x: f32[..N]) -> f32[..N] {
  let y = x * 0.5;
  return y;
}
fn f(m: M, x: f32[B, C]) -> f32[B, 2*C] {
  let h = x @ m.w; // \u{1f600}\u{e9}
  let k = half(half(x)); let g = gelu(h);
  return half(g);
}
";

struct Editor {
    server: Child,
    to: Option<ChildStdin>,
    from: Receiver<Json>,
    /// The requests so far.
    asked: u64,
    /// The errors that the server last sent and the version of their text.
    errors: Vec<Json>,
    version: u64,
}

impl Editor {
    fn start() -> Editor {
        let mut server = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .arg("lsp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut out = BufReader::new(server.stdout.take().unwrap());
        let (send, from) = channel();
        std::thread::spawn(move || {
            let mut head = String::new();
            while out.read_line(&mut head).unwrap() > 0 {
                if head.ends_with("\r\n\r\n") {
                    let n = head.trim().strip_prefix("Content-Length: ").unwrap();
                    let mut body = vec![0; n.parse().unwrap()];
                    out.read_exact(&mut body).unwrap();
                    let _ = send.send(Json::parse(&body).unwrap());
                    head.clear();
                }
            }
        });
        Editor {
            to: server.stdin.take(),
            server,
            from,
            asked: 0,
            errors: Vec::new(),
            version: 0,
        }
    }

    /// An editor that opened `text`.
    fn open(text: &str) -> Editor {
        let mut e = Editor::start();
        let hello = e.ask("initialize", r#"{"processId":null,"capabilities":{}}"#);
        assert!(hello.get("capabilities").is_some(), "{hello:?}");
        e.tell("initialized", "{}");
        let text = quote(text);
        e.tell(
            "textDocument/didOpen",
            &format!(
                r#"{{"textDocument":{{"uri":"{URI}","languageId":"frugl","version":1,"text":{text}}}}}"#
            ),
        );
        e
    }

    fn send(&mut self, body: &[u8]) {
        let to = self.to.as_mut().unwrap();
        write!(to, "Content-Length: {}\r\n\r\n", body.len()).unwrap();
        to.write_all(body).unwrap();
        to.flush().unwrap();
    }

    fn tell(&mut self, method: &str, params: &str) {
        self.send(
            format!(r#"{{"jsonrpc":"2.0","method":"{method}","params":{params}}}"#).as_bytes(),
        );
    }

    fn change(&mut self, version: u64, text: &str) {
        let text = quote(text);
        self.tell(
            "textDocument/didChange",
            &format!(
                r#"{{"textDocument":{{"uri":"{URI}","version":{version}}},"contentChanges":[{{"text":{text}}}]}}"#
            ),
        );
    }

    /// The next message, which has to come within a minute.
    fn next(&mut self) -> Json {
        let m = self.from.recv_timeout(Duration::from_secs(60)).unwrap();
        if let Some(shown) = m.get("params")
            && let Some(Json::Arr(errors)) = shown.get("diagnostics")
            && shown.get("uri").and_then(Json::as_str) == Some(URI)
        {
            self.errors = errors.clone();
            self.version = shown.get("version").and_then(Json::as_u64).unwrap_or(0);
        }
        m
    }

    /// The answer to a request.
    fn answer(&mut self, method: &str, params: &str) -> Json {
        self.asked += 1;
        let id = self.asked;
        self.send(
            format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{params}}}"#)
                .as_bytes(),
        );
        loop {
            let m = self.next();
            if m.get("id").is_some() {
                assert_eq!(m.get("id").and_then(Json::as_u64), Some(id));
                return m;
            }
        }
    }

    /// The result of a request.
    fn ask(&mut self, method: &str, params: &str) -> Json {
        let m = self.answer(method, params);
        assert!(m.get("error").is_none(), "{method}: {m:?}");
        m.get("result").cloned().unwrap_or(Json::Null)
    }

    /// The result of a request about the place `at`, a line and a column.
    fn ask_at(&mut self, method: &str, at: (u64, u64)) -> Json {
        let (line, character) = at;
        self.ask(
            method,
            &format!(
                r#"{{"textDocument":{{"uri":"{URI}"}},"position":{{"line":{line},"character":{character}}}}}"#
            ),
        )
    }

    fn hover(&mut self, at: (u64, u64)) -> String {
        let h = self.ask_at("textDocument/hover", at);
        let text = h.get("contents").and_then(|c| c.get("value"));
        text.and_then(Json::as_str).unwrap_or_default().to_string()
    }

    fn definition(&mut self, at: (u64, u64)) -> Option<[u64; 4]> {
        let d = self.ask_at("textDocument/definition", at);
        d.get("range").map(corners)
    }

    /// The inlay hints from line `first` to line `last`.
    fn hints(&mut self, first: u64, last: u64) -> Vec<(u64, u64, String)> {
        let hints = self.ask(
            "textDocument/inlayHint",
            &format!(
                r#"{{"textDocument":{{"uri":"{URI}"}},"range":{{"start":{{"line":{first},"character":0}},"end":{{"line":{last},"character":999}}}}}}"#
            ),
        );
        let Json::Arr(hints) = hints else {
            panic!("{hints:?}")
        };
        let hint = |h: &Json| {
            let (line, character) = place(h.get("position").unwrap());
            let label = h.get("label").and_then(Json::as_str).unwrap();
            (line, character, label.to_string())
        };
        hints.iter().map(hint).collect()
    }

    /// The program after its formatting is applied.
    fn format(&mut self) -> Option<String> {
        let edits = self.ask(
            "textDocument/formatting",
            &format!(
                r#"{{"textDocument":{{"uri":"{URI}"}},"options":{{"tabSize":4,"insertSpaces":true}}}}"#
            ),
        );
        match edits {
            Json::Arr(e) if e.is_empty() => None,
            Json::Arr(e) => Some(e[0].get("newText")?.as_str()?.to_string()),
            _ => panic!("{edits:?}"),
        }
    }

    /// The errors of the text with number `version`, as line, column, end
    /// line, end column and message.
    fn errors(&mut self, version: u64) -> Vec<([u64; 4], String)> {
        while self.version != version {
            self.next();
        }
        let error = |e: &Json| {
            let says = e.get("message").and_then(Json::as_str).unwrap();
            (corners(e.get("range").unwrap()), says.to_string())
        };
        self.errors.iter().map(error).collect()
    }

    /// Ends the server and returns whether it was content.
    fn stop(mut self) -> bool {
        self.ask("shutdown", "null");
        self.tell("exit", "null");
        self.server.wait().unwrap().success()
    }
}

fn place(p: &Json) -> (u64, u64) {
    let n = |name| p.get(name).and_then(Json::as_u64).unwrap();
    (n("line"), n("character"))
}

fn corners(range: &Json) -> [u64; 4] {
    let (a, b) = place(range.get("start").unwrap());
    let (c, d) = place(range.get("end").unwrap());
    [a, b, c, d]
}

#[test]
fn shapes_hover_and_definitions() {
    let mut e = Editor::open(TINY);
    assert_eq!(e.errors(1), []);
    let hint = |line, column, says: &str| (line, column, says.to_string());
    let hints = [
        // One function at two shapes.
        hint(7, 7, ": f32[B, C] and 1 more"),
        hint(11, 7, ": f32[B, 2*C]"),
        hint(12, 7, ": f32[B, C]"),
        hint(12, 30, ": f32[B, 2*C]"),
    ];
    assert_eq!(e.hints(0, 99), hints);
    assert_eq!(e.hints(8, 11), hints[1..2]);

    let code = |text: &str| format!("```frugl\n{text}\n```");
    let half = code("fn half[..N](x: f32[..N]) -> f32[..N]") + "\n\nHalves x.";
    let w = code("w: f32[C = 4, 2*C = 8]  // 128 B");
    // The place, where it is defined and what it is.
    let places = [
        ((0, 6), Some([0, 6, 0, 7]), code("B = 2")),
        ((3, 8), Some([3, 8, 3, 9]), w),
        ((3, 15), Some([1, 6, 1, 7]), code("C = 4")),
        ((6, 4), Some([6, 3, 6, 7]), half.clone()),
        (
            (7, 6),
            Some([7, 6, 7, 7]),
            code("y: f32[B = 2, C = 4]  // 32 B\ny: f32[B = 2, 2*C = 8]  // 64 B"),
        ),
        (
            (10, 8),
            Some([2, 6, 2, 7]),
            code("model M") + "\n\n32 parameters, 128 B",
        ),
        (
            (11, 10),
            Some([10, 11, 10, 12]),
            code("x: f32[B = 2, C = 4]  // 32 B"),
        ),
        (
            (11, 12),
            None,
            code("x @ m.w: f32[B = 2, 2*C = 8]  // 64 B"),
        ),
        (
            (11, 17),
            Some([3, 8, 3, 9]),
            code("m.w: f32[C = 4, 2*C = 8]  // 128 B"),
        ),
        (
            (12, 11),
            Some([6, 3, 6, 7]),
            format!(
                "{half}\n\n{}",
                code("half(half(x)): f32[B = 2, C = 4]  // 32 B")
            ),
        ),
        (
            (13, 14),
            Some([12, 29, 12, 30]),
            code("g: f32[B = 2, 2*C = 8]  // 64 B"),
        ),
        ((5, 5), None, String::new()),
        ((11, 9999), None, String::new()),
        ((9999, 0), None, String::new()),
    ];
    for (at, defined, says) in places {
        assert_eq!(e.definition(at), defined, "{at:?}");
        assert_eq!(e.hover(at), says, "{at:?}");
    }
    // A part of frugl has no file to go to.
    assert_eq!(e.definition((12, 34)), None);
    let says = e.hover((12, 34));
    assert!(
        says.contains("fn gelu[..S](x: f32[..S]) -> f32[..S]"),
        "{says}"
    );
    assert!(says.contains("tanh form"), "{says}");
    assert!(e.stop());
}

#[test]
fn names_of_a_train_block() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/tiny/tiny.frugl"
    );
    let src = std::fs::read_to_string(path).unwrap();
    let src = src.replace("wd = 0.1)", "wd = 0.1) with wd = 0 for lnf_w");
    let mut e = Editor::open(&src);
    assert_eq!(e.errors(1), []);
    // The place of the first `text`, `skip` bytes into it.
    let at = |text: &str, skip: usize| {
        let before = &src[..src.find(text).unwrap_or_else(|| panic!("{text}")) + skip];
        let start = before.rfind('\n').map_or(0, |i| i + 1);
        let line = before.matches('\n').count() as u64;
        (line, (before.len() - start) as u64)
    };
    let names = [
        ("model     GPT2", 11, "model GPT2", 6),
        ("forward(model", 2, "fn forward", 3),
        ("forward(model", 9, "model     GPT2", 10),
        ("V));", 0, "const V ", 6),
        ("AdamW(lr = 3e-3", 1, "optimizer AdamW", 10),
        ("wd = 0.1", 0, "wd: f32", 0),
        ("on val", 3, "val   = tokens", 0),
        ("for lnf_w", 5, "lnf_w:", 0),
        // Names in the body of an optimizer and of a loop.
        ("b1 * m +", 0, "b1: f32", 0),
        ("b1 * m +", 5, "state m", 6),
        ("(mh /", 1, "let mh", 4),
        ("ln2_w[l]", 6, "for l in", 4),
        ("f32[..N, O] {", 6, "[..N, I, O]", 3),
        ("f32[..N, O] {", 9, "I, O](x", 3),
    ];
    for (used, skip, declared, dskip) in names {
        let found = e.definition(at(used, skip)).map(|d| (d[0], d[1]));
        assert_eq!(found, Some(at(declared, dskip)), "{used}");
    }
    assert!(e.stop());
}

/// Both blocks of an `if` show their shapes and their names.
#[test]
fn both_blocks_of_an_if() {
    let src = "\
const L = 2;
fn f(x: f32[3]) -> f32[3] {
  var h = x;
  for l in 0..L {
    if l == 0 {
      let a = h * 2.0;
      h = a;
    } else {
      let b = h + 1.0;
      h = b;
    }
  }
  return h;
}
";
    let mut e = Editor::open(src);
    assert_eq!(e.errors(1), []);
    let hint = |line, column| (line, column, ": f32[3]".to_string());
    assert_eq!(e.hints(0, 99), [hint(2, 7), hint(5, 11), hint(8, 11)]);
    assert_eq!(e.definition((6, 10)).map(|d| (d[0], d[1])), Some((5, 10)));
    assert_eq!(e.definition((9, 10)).map(|d| (d[0], d[1])), Some((8, 10)));
    assert!(e.stop());
}

#[test]
fn errors_while_typing() {
    let mut e = Editor::open("");
    assert_eq!(e.errors(1), []);
    // A name that is half typed keeps the shapes of the other lines.
    e.change(2, &TINY.replace("let k = half(half(x));", "let k = hal"));
    let errors = e.errors(2);
    assert_eq!(errors.len(), 1, "{errors:?}");
    let hints = e.hints(0, 99);
    assert!(hints.iter().any(|h| h.2 == ": f32[B, 2*C]"), "{hints:?}");
    assert_eq!(e.format(), None);
    // Columns count UTF-16 units.
    e.change(
        3,
        &TINY.replace("let h = x @ m.w;", "/*\u{1f600}*/ let h = x;"),
    );
    assert!(!e.errors(3).is_empty());
    e.change(4, &TINY.replace("x @ m.w", "x @ m.w.T"));
    let says = "sizes do not match in `@`: f32[2,4] has C = 4 where f32[4,8].T has 2*C = 8, \
                write `m.w`";
    assert_eq!(e.errors(4), [([11, 10, 11, 19], says.to_string())]);
    // An error in a part is shown at the call.
    let part = "fn f(x: f32[2, 3, 8]) -> f32[2, 3, 8] {\n  return attention(x, x, x, 3);\n}\n";
    e.change(5, part);
    let errors = e.errors(5);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].0, [1, 9, 1, 30], "{errors:?}");
    // Of many changes at once the last one counts.
    for v in 6..200 {
        e.change(v, if v % 2 == 0 { "fn" } else { TINY });
    }
    assert_eq!(e.errors(199), []);
    e.tell(
        "textDocument/didClose",
        &format!(r#"{{"textDocument":{{"uri":"{URI}"}}}}"#),
    );
    assert_eq!(e.hover((0, 6)), "");
    assert!(e.stop());
}

#[test]
fn formats_the_whole_text() {
    let mut e = Editor::open("const  A=1 ;");
    assert_eq!(e.format().as_deref(), Some("const A = 1;\n"));
    e.change(2, "const A = 1;\n");
    assert_eq!(e.format(), None);
    assert!(e.stop());
}

#[test]
fn messages_that_are_wrong() {
    let mut e = Editor::open(TINY);
    let code = |m: Json| m.get("error").and_then(|e| e.get("code")).map(Json::tojson);
    let unknown = e.answer("textDocument/rename", "{}");
    assert_eq!(code(unknown).as_deref(), Some("-32601"));
    e.send(b"{\"id\":");
    let mut m = e.next();
    while m.get("method").is_some() {
        m = e.next();
    }
    assert_eq!(code(m).as_deref(), Some("-32700"));
    e.send(&[b'['; 1000]);
    e.send(b"\xff");
    e.next();
    e.next();
    for body in [
        "null",
        "[]",
        "3",
        "{}",
        r#"{"id":1}"#,
        r#"{"method":3,"id":[]}"#,
    ] {
        e.send(body.as_bytes());
    }
    let places = [
        "null",
        "{}",
        r#"{"textDocument":3}"#,
        r#"{"textDocument":{"uri":"file:///other"}}"#,
        &format!(
            r#"{{"textDocument":{{"uri":"{URI}"}},"position":{{"line":-1,"character":1e9}}}}"#
        ),
        &format!(
            r#"{{"textDocument":{{"uri":"{URI}"}},"position":{{"line":18446744073709551615,"character":18446744073709551615}}}}"#
        ),
    ];
    for params in places {
        for method in ["hover", "definition", "inlayHint", "formatting"] {
            e.ask(&format!("textDocument/{method}"), params);
        }
        for method in ["didOpen", "didChange", "didClose", "didSave"] {
            if !params.contains(URI) {
                e.tell(&format!("textDocument/{method}"), params);
            }
        }
    }
    e.tell("$/cancelRequest", r#"{"id":1}"#);
    assert_eq!(e.hover((0, 6)), "```frugl\nB = 2\n```");
    assert!(e.stop());
    // An editor that goes away ends the server.
    let mut e = Editor::open(TINY);
    e.to = None;
    assert!(e.server.wait().unwrap().success());
    // One that sends `exit` alone does not end it well.
    let mut e = Editor::open(TINY);
    e.tell("exit", "null");
    assert!(!e.server.wait().unwrap().success());
}

/// The server answers about every program of the repo, cut and changed.
#[test]
fn answers_about_any_text() {
    let mut e = Editor::open("");
    let mut version = 1;
    let deep = |text: &str| format!("fn f(x: f32[2]) -> f32[2] {{ let y = {text}; return y; }}");
    let mut texts = vec![
        deep(&"(".repeat(100_000)),
        deep(&"-".repeat(9_000)),
        deep(&format!("x{}", " * 2.0".repeat(9_000))),
        "for l in 0..9 {".repeat(10_000),
        "fn f(x: f32[2]) -> f32[2] { for l in 0..9000000000 { let y = x; } return x; }".into(),
    ];
    for (k, (_, src)) in repo().into_iter().enumerate() {
        let mut rng = Rng(k as u64);
        for _ in 0..12 {
            let chars: Vec<char> = src.chars().collect();
            let n = chars.len() as u64;
            let a = rng.below(n + 1) as usize;
            let b = (a + rng.below(9) as usize).min(chars.len());
            let new = [
                "",
                "{",
                "}",
                "(",
                ")",
                ";",
                "\"",
                "let ",
                ".",
                "[",
                "0",
                "99999999999",
                "\u{1f600}",
            ];
            let text = |c: &[char]| c.iter().collect::<String>();
            let mut out = text(&chars[..a]) + rng.pick(&new);
            if rng.below(4) > 0 {
                out += &text(&chars[b..]);
            }
            texts.push(out);
        }
    }
    let mut rng = Rng(0);
    for text in texts {
        version += 1;
        e.change(version, &text);
        let lines = text.lines().count() as u64 + 1;
        for _ in 0..4 {
            let at = (rng.below(lines), rng.below(60));
            e.hover(at);
            e.definition(at);
        }
        e.hints(0, 99_999);
        e.format();
    }
    e.errors(version);
    assert!(e.stop());
}

/// The extension for VS Code shows what the server says and its grammar
/// colours a program.
#[test]
fn the_vscode_extension() {
    if Command::new("node").arg("--version").output().is_err() {
        eprintln!("skipped: no node found");
        return;
    }
    let out = Command::new("node")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vscode.mjs"))
        .arg(env!("CARGO_BIN_EXE_frugl"))
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/tiny/tiny.frugl"
        ))
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
}
