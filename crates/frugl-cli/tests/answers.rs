//! From a file of questions and answers to `frugl chat` with the model that
//! learned them.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// Questions and answers on lines that fit the T = 16 of examples/tiny.
const PAIRS: &str = "ping? > pong\nsea? > salt\nday? > night\n";

/// Runs `frugl` with `input` on stdin.
fn frugl(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // A run that fails on its arguments may not read its input.
    let wrote = child.stdin.take().unwrap().write_all(input.as_bytes());
    if let Err(e) = wrote {
        assert_eq!(e.kind(), std::io::ErrorKind::BrokenPipe, "{e}");
    }
    child.wait_with_output().unwrap()
}

/// What a run that has to succeed printed.
fn stdout(run: Output) -> String {
    assert!(run.status.success(), "{run:?}");
    String::from_utf8(run.stdout).unwrap()
}

fn stderr(run: Output) -> String {
    String::from_utf8(run.stderr).unwrap()
}

/// A directory for one test, removed at its end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("frugl-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }

    /// Writes the file `name` and returns its path.
    fn write(&self, name: &str, text: &str) -> String {
        std::fs::write(self.0.join(name), text).unwrap();
        self.path(name)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }

    /// Writes examples/tiny as `name` with `data` in its `data` clause and no
    /// evaluation.
    fn tiny(&self, name: &str, data: &str) -> String {
        let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny/tiny.frugl");
        let src = std::fs::read_to_string(tiny).unwrap();
        let (before, rest) = src.split_once("  data ").unwrap();
        let (_, after) = rest.split_once("  loss ").unwrap();
        let src = format!("{before}  data      {data};\n  loss {after}");
        let eval = "  eval      every 50 on val batches 4;\n";
        assert!(src.contains(eval));
        self.write(name, &src.replace(eval, ""))
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn train(prog: &str, ck: &str, more: &[&str]) -> String {
    let args = ["train", prog, "--backend", "interp", "--f32", "--save", ck];
    stdout(frugl(&[&args[..], more].concat(), ""))
}

fn chat(prog: &str, ck: &str, more: &[&str], input: &str) -> Output {
    let args = ["chat", prog, "--load", ck, "--backend", "interp"];
    frugl(&[&args[..], more].concat(), input)
}

/// `frugl chat` answers with a model that learned questions and answers
/// from windows of a text. It finds what is between them in the text, ends
/// an answer with its line and says what the model cannot read.
#[test]
fn chat_answers_from_windows_of_text() {
    let d = Dir::new("answers-windows");
    // In both orders, so that the line before does not give the answer.
    let back: Vec<&str> = PAIRS.lines().rev().collect();
    d.write("pairs.txt", &format!("{PAIRS}{}\n", back.join("\n")));
    let prog = d.tiny("tiny.frugl", r#"train = tokens("pairs.txt", B, T)"#);
    let ck = d.path("tiny.ck");
    train(&prog, &ck, &["--steps", "300"]);

    let run = chat(
        &prog,
        &ck,
        &[],
        "sea?\n\nday?\n/reset\nping?\n/exit\nsea?\n",
    );
    assert!(run.stderr.is_empty(), "{run:?}");
    assert_eq!(stdout(run), "salt\nnight\npong\n");
    // The text has only small letters.
    assert_eq!(stdout(chat(&prog, &ck, &[], "Sea?\n")), "salt\n");
    let run = chat(&prog, &ck, &[], "pond?\n");
    let guess = "note: this AI never saw the word \"pond\", so its answer is a guess\n";
    assert_eq!(stderr(run), guess);
    for (input, want) in [
        (
            "sea? ok!\n",
            "error: this AI never saw \"k\" or \"!\" in the text it learned from",
        ),
        // A line break, the message and " > " leave room for one character.
        (
            "sea sea sea?\n",
            "error: your message has 12 characters and this AI reads at most 11. Make it shorter",
        ),
    ] {
        let run = chat(&prog, &ck, &[], input);
        assert!(!run.status.success() && run.stdout.is_empty(), "{run:?}");
        let err = stderr(run);
        assert!(err.contains(want), "{err}");
    }

    // The same characters with no question on the lines.
    let other = d.write("other.txt", &PAIRS.replacen(" > ", " ", 1));
    for (more, want) in [
        (
            &["--data", &other][..],
            "does not show where a question ends and its answer starts",
        ),
        (&["--system", "hi"], "--system is for an instruct model"),
        (&["--prompt", "hi"], "reads the messages from stdin"),
    ] {
        let run = chat(&prog, &ck, more, "sea?\n");
        assert!(!run.status.success(), "{run:?}");
        let err = stderr(run);
        assert!(err.contains(want), "{err}");
    }
    let err = stderr(frugl(&["chat", "a/model", "--data", &other], ""));
    assert!(err.contains("takes no --prompt or --data"), "{err}");
    let err = stderr(frugl(&["serve", &prog, "--load", &ck], ""));
    assert!(err.contains("serve needs --tokenizer"), "{err}");
}

/// With `lines` each line is one example and only its answer counts, so the
/// order of the lines does not matter and the loss goes to zero. Training,
/// `frugl sample` and `frugl chat` agree on where a question ends.
#[test]
fn chat_answers_from_lines() {
    let d = Dir::new("answers-lines");
    d.write("pairs.txt", PAIRS);
    let lines = r#"lines("pairs.txt", B, T, answer_after = " > ")"#;
    let prog = d.tiny("tiny.frugl", &format!("train = {lines}, val = {lines}"));
    let src = std::fs::read_to_string(&prog).unwrap();
    let eval = "  steps     200;\n  eval      every 150 on val batches 1;\n";
    let prog = d.write("tiny.frugl", &src.replace("  steps     200;\n", eval));
    let ck = d.path("tiny.ck");
    let out = train(&prog, &ck, &["--steps", "150"]);
    assert!(
        out.contains("3 lines, 38 characters with 16 in answers, batch 8x16"),
        "{out}"
    );
    let last = out.lines().find(|l| l.starts_with(" 150 ")).unwrap();
    let numbers: Vec<f64> = (last.split_whitespace())
        .filter_map(|w| w.parse().ok())
        .collect();
    assert!(
        matches!(numbers[..], [_, loss, val, ..] if loss < 0.1 && val < 0.1),
        "{last}"
    );
    // The sample after training asks the first question.
    assert!(out.contains("ping? > pong"), "{out}");
    let talk = format!("\ntalk to it: frugl chat {prog} --load {ck}\n");
    // A path of Windows has quotes there.
    assert!(out.replace('\'', "").ends_with(&talk), "{out}");

    let run = chat(&prog, &ck, &[], "sea?\nday?\nPING?\n");
    assert!(run.stderr.is_empty(), "{run:?}");
    assert_eq!(stdout(run), "salt\nnight\npong\n");
    // The message and " > " leave room for one character.
    // A note has the word as it was written.
    let err = stderr(chat(&prog, &ck, &[], "PONd?\n"));
    assert!(err.contains("never saw the word \"PONd\""), "{err}");
    let run = chat(&prog, &ck, &[], "sea sea sea sea?\n");
    let err = stderr(run);
    assert!(err.contains("this AI reads at most 12"), "{err}");
    let args = ["sample", &prog, "--load", &ck, "--backend", "interp"];
    let more = ["--temperature", "0", "--prompt", "sea? > "];
    let text = stdout(frugl(&[&args[..], &more].concat(), ""));
    assert_eq!(text, "sea? > salt\n");

    for (name, text, want) in [
        ("none.txt", "ping? pong\n", "none.txt:1: no \" > \" between"),
        ("pairs.jsonl", "{}\n", "expected an object with `messages`"),
        (
            "long.txt",
            "ping? > pong pong pong\n",
            "long.txt:1: the longest line has 22 characters, but the third value of `lines` is 16",
        ),
    ] {
        let run = frugl(&["train", &prog, "--data", &d.write(name, text)], "");
        let err = stderr(run);
        assert!(err.contains(want), "{err}");
    }
}

/// The page for coding agents has the program of examples/questions, so an
/// agent that copies it gets one that compiles and learns.
#[test]
fn the_page_for_agents_has_the_program_of_the_example() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read = |file: &str| std::fs::read_to_string(root.join(file)).unwrap();
    let page = read("docs/skills/frugl/SKILL.md");
    let (_, rest) = page.split_once("```frugl\n").unwrap();
    let (program, _) = rest.split_once("```\n").unwrap();
    let example = read("examples/questions/questions.frugl");
    let (_, code) = example.split_at(example.find("const ").unwrap());
    assert_eq!(program, code, "copy examples/questions into the page");
    let d = Dir::new("page-for-agents");
    let prog = d.write("mine.frugl", program);
    assert!(stdout(frugl(&["check", &prog], "")).contains("ok: train `answers`"));
}
