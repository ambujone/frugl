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
    // It knows both words and not the question.
    let run = chat(&prog, &ck, &[], "day sea?\n");
    let guess = "note: this question is not in the text that this AI learned from, so its answer can be a guess\n";
    let err = stderr(run);
    assert!(err.starts_with(guess), "{err}");
    for (input, want) in [
        (
            "sea? ok!\n",
            "this AI never saw \"k\" or \"!\" in the text it learned from",
        ),
        // A line break, the message and " > " leave room for one character.
        (
            "sea sea sea?\n",
            "your message has 12 characters and this AI reads at most 11. Make it shorter",
        ),
    ] {
        let run = chat(&prog, &ck, &[], input);
        assert!(!run.status.success() && run.stdout == b"\n", "{run:?}");
        let err = stderr(run);
        assert!(err.contains(&format!("error: line 1: {want}")), "{err}");
        // From a pipe the messages after it get their answers and the
        // answers stay on the lines of their messages.
        let run = chat(&prog, &ck, &[], &format!("sea?\n{input}day?\n"));
        assert!(
            !run.status.success() && run.stdout == b"salt\n\nnight\n",
            "{run:?}"
        );
        let err = stderr(run);
        assert!(err.contains("error: line 2: "), "{err}");
        assert!(
            err.ends_with("error: 1 of 3 messages got no answer (lines 2)\n"),
            "{err}"
        );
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

fn score(prog: &str, ck: &str, more: &[&str]) -> Output {
    let args = ["score", prog, "--load", ck, "--backend", "interp"];
    frugl(&[&args[..], more].concat(), "")
}

/// `frugl score` asks a model that learned from lines its own lines if there
/// are no others, and says that this is no test. A question that the model
/// cannot read is wrong and does not stop the others. A file with CRLF and
/// a mark at its start reads the same.
#[test]
fn score_counts_the_right_answers_from_lines() {
    let d = Dir::new("score-lines");
    d.write("pairs.txt", PAIRS);
    let prog = d.tiny(
        "tiny.frugl",
        r#"train = lines("pairs.txt", B, T, answer_after = " > ")"#,
    );
    let ck = d.path("tiny.ck");
    train(&prog, &ck, &["--steps", "150"]);
    let text = stdout(score(&prog, &ck, &[]));
    assert!(
        text.starts_with(
            "3 of 3 right\nbefore training: 0 of 3. It had not learned your answers yet.\nThese are the lines it trained on"
        ),
        "{text}"
    );
    assert!(
        text.contains("\nIt learned every line of its file.\n"),
        "{text}"
    );
    let talk = format!("\ntalk to it: frugl chat {prog} --load {ck}\n");
    assert!(text.replace('\'', "").ends_with(&talk), "{text}");

    let test = d.write(
        "test.txt",
        "\u{feff}SEA? > salt\r\n\r\nsea!? > salt\r\nsea sea sea? > salt\r\nday? > pong\r\n",
    );
    let text = stdout(score(&prog, &ck, &["--test", &test]));
    for want in [
        "test.txt:3: not asked and counted as wrong: this AI never saw \"!\"",
        "test.txt:4: not asked and counted as wrong: the question and its answer have 19 characters",
        "\n1 of 4 right\n",
        "warning: 2 of the 4 test questions are also in ",
        "(lines 1, 5 of ",
        "Without them: 0 of 2 right",
        "It has not learned the job yet.",
    ] {
        assert!(text.contains(want), "{want}: {text}");
    }
    let bad = d.write("bad.txt", "sea? > salt\nday? night\n");
    let run = score(&prog, &ck, &["--test", &bad]);
    assert!(!run.status.success());
    let err = stderr(run);
    assert!(err.contains("bad.txt:2: no \" > \" between"), "{err}");
}

/// `-o` never takes the place of a text that the command reads from a folder.
#[test]
fn an_output_replaces_no_text_of_a_folder() {
    let d = Dir::new("predict-folder");
    d.write("pairs.txt", PAIRS);
    let data = r#"train = lines("pairs.txt", B, T, answer_after = " > ")"#;
    let prog = d.tiny("tiny.frugl", data);
    let ck = d.path("tiny.ck");
    train(&prog, &ck, &["--steps", "1"]);
    let folder = d.path("texts");
    std::fs::create_dir(&folder).unwrap();
    let text = d.write("texts/a.txt", "sea?");
    let test = d.write("test.txt", "sea? > salt\n");
    let ways: [&[&str]; 2] = [
        &["predict", &prog, &folder],
        &[
            "score", &prog, "--test", &test, "--wrong", "5", "--sort", &folder,
        ],
    ];
    for way in ways {
        let more = ["--load", &ck, "--backend", "interp", "-o", &text];
        let run = frugl(&[way, &more].concat(), "");
        assert!(!run.status.success(), "{run:?}");
        let err = stderr(run);
        assert!(err.contains("a.txt would replace a file"), "{err}");
        assert_eq!(std::fs::read_to_string(&text).unwrap(), "sea?");
    }
}

/// `frugl predict -o` writes each row as soon as it has its answer, so a run
/// that is stopped halfway keeps those that are done.
#[test]
fn a_stopped_prediction_keeps_its_answers() {
    let d = Dir::new("predict-stopped");
    d.write("pairs.txt", PAIRS);
    let data = r#"train = lines("pairs.txt", B, T, answer_after = " > ")"#;
    let prog = d.tiny("tiny.frugl", data);
    let ck = d.path("tiny.ck");
    train(&prog, &ck, &["--steps", "1"]);
    let args = ["predict", &prog, "--load", &ck, "--backend", "interp"];
    let few = d.write("few.txt", "sea?\nday?\n");
    let out = d.write("out.csv", "old\n");
    let shown = stdout(frugl(&[&args[..], &[&few]].concat(), ""));
    stdout(frugl(&[&args[..], &[&few, "-o", &out]].concat(), ""));
    assert_eq!(std::fs::read_to_string(&out).unwrap(), shown);

    let many = d.write("many.txt", &"sea?\nday?\n".repeat(5000));
    let out = d.path("stopped.csv");
    let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args([&args[..], &[&many, "-o", &out]].concat())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let start = std::time::Instant::now();
    let done = || std::fs::read_to_string(&out).unwrap_or_default();
    while done().lines().count() < 4 && start.elapsed().as_secs() < 120 {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let running = run.try_wait().unwrap().is_none();
    run.kill().unwrap();
    run.wait().unwrap();
    assert!(running, "the answers came at the end");
    let kept = done();
    let (head, rows) = shown.split_once('\n').unwrap();
    let whole = format!("{head}\n{}", rows.repeat(5000));
    assert!(kept.lines().count() >= 4, "{kept}");
    assert!(kept.ends_with('\n') && whole.starts_with(&kept), "{kept}");
}

/// A run that could not write its file, or would write over one that it
/// reads, fails before the first step or question and leaves all as it was.
#[test]
fn an_output_is_checked_before_a_run() {
    let d = Dir::new("outputs");
    d.write("pairs.txt", PAIRS);
    let data = r#"train = lines("pairs.txt", B, T, answer_after = " > ")"#;
    let prog = d.tiny("tiny.frugl", data);
    let ck = d.path("tiny.ck");
    train(&prog, &ck, &["--steps", "1"]);
    #[cfg(unix)]
    let saved = std::fs::read(&ck).unwrap();
    // It may save to the file that it resumes from.
    train(&prog, &ck, &["--steps", "1", "--load", &ck]);
    std::fs::create_dir(d.path("folder")).unwrap();
    let source = std::fs::read_to_string(&prog).unwrap();
    // A file is in the way of the folder.
    let nowhere = d.path("pairs.txt") + "/tiny.ck";
    let reads = "would replace a file that this command reads, so name another file";
    let outputs = [
        (d.path("folder"), "is a folder. Name a file in it, such as"),
        (d.path("pairs.txt"), "holds the data of the program"),
        (prog.clone(), reads),
        (nowhere, "a folder that is there"),
        (
            String::new(),
            "needs the name of a file and got an empty one",
        ),
    ];
    for (out, want) in &outputs {
        let args = ["train", &prog, "--backend", "interp", "--steps", "1"];
        let run = frugl(&[&args[..], &["--save", out]].concat(), "");
        assert!(!run.status.success(), "{run:?}");
        assert!(
            !String::from_utf8_lossy(&run.stdout).contains("step"),
            "{run:?}"
        );
        let err = stderr(run);
        let want_save = match *want {
            "a folder that is there" => "cannot write to the folder of --save",
            _ => want,
        };
        assert!(err.contains(want_save), "{err}");

        let run = score(&prog, &ck, &["-o", out]);
        assert!(!run.status.success(), "{run:?}");
        let err = stderr(run);
        assert!(!err.contains("asked"), "{err}");
        assert!(err.contains(want), "{err}");
    }
    let run = score(&prog, &ck, &["-o", &ck]);
    assert!(stderr(run).contains(reads));
    assert_eq!(std::fs::read_to_string(&prog).unwrap(), source);
    assert_eq!(std::fs::read_to_string(d.path("pairs.txt")).unwrap(), PAIRS);
    // A log would empty the model that the run goes on from.
    let more = ["--load", &ck, "--log", &ck];
    let run = frugl(&[&["train", &prog, "--steps", "1"][..], &more].concat(), "");
    assert!(stderr(run).contains(reads));
    // So would an answer file that is a part of a model in several files.
    let index = r#"{"weight_map": {"emb": "part.safetensors"}}"#;
    d.write("all.index.json", index);
    d.write("part.safetensors", "weights");
    let part = d.path("part.safetensors");
    let run = score(&prog, &d.path("all.index.json"), &["-o", &part]);
    assert!(stderr(run).contains(reads));
    d.write("rules.txt", "");
    let rules = d.path("rules.txt");
    for option in ["--log", "--save"] {
        let run = frugl(&["train", &prog, "--sealed", &rules, option, &rules], "");
        assert!(stderr(run).contains(reads), "{option}");
    }
    // The program names its reward script in a command.
    let grpo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/grpo/grpo.frugl");
    let grpo = d.write("grpo.frugl", &std::fs::read_to_string(grpo).unwrap());
    let script = d.write("reward.py", "print()");
    let run = frugl(&["train", &grpo, "--log", &script], "");
    assert!(stderr(run).contains(reads));
    let dotted = d.path("./new.ck");
    let run = frugl(
        &[
            "train",
            &prog,
            "--save",
            &d.path("new.ck"),
            "--log",
            &dotted,
        ],
        "",
    );
    assert!(stderr(run).contains("name the same file"));
    // Weights next to the model that no run reads may be saved again.
    let whole = d.path("start.safetensors");
    stdout(frugl(&["export", &prog, "--load", &ck, "-o", &whole], ""));
    let from = source.replace(
        "  model     GPT2",
        "  model     GPT2 from \"start.safetensors\"",
    );
    assert_ne!(from, source);
    let from = d.write("from.frugl", &from);
    for _ in 0..2 {
        train(&from, &d.path("model.safetensors"), &["--steps", "1"]);
    }
    let run = frugl(&["train", &from, "--steps", "1", "--save", &whole], "");
    assert!(stderr(run).contains(reads));
    // A pipe takes the bytes and stays one.
    #[cfg(unix)]
    {
        let run = "mkfifo pipe && (cat pipe > copy.ck & \"$0\" train tiny.frugl --backend interp \
                   --f32 --steps 1 --save pipe && wait && test -p pipe)";
        let mut sh = Command::new("sh");
        let sh = sh
            .current_dir(&d.0)
            .args(["-c", run, env!("CARGO_BIN_EXE_frugl")]);
        stdout(sh.output().unwrap());
        assert_eq!(std::fs::read(d.path("copy.ck")).unwrap(), saved);
    }
    // The check leaves no file.
    let missing = d.path("missing.jsonl");
    assert!(!score(&prog, "no.ck", &["-o", &missing]).status.success());
    assert!(!Path::new(&missing).exists());
}

/// The longest line may fill `T` to its last character. The model then has
/// no room to end its answer, which is right all the same.
#[test]
fn score_counts_a_right_answer_that_fills_the_context() {
    let d = Dir::new("score-full");
    d.write("pairs.txt", "sunny? > beaches\nday? > night\n");
    let prog = d.tiny(
        "tiny.frugl",
        r#"train = lines("pairs.txt", B, T, answer_after = " > ")"#,
    );
    let ck = d.path("tiny.ck");
    train(&prog, &ck, &["--steps", "150"]);
    let run = score(&prog, &ck, &[]);
    let progress = String::from_utf8_lossy(&run.stderr).into_owned();
    for asked in ["the trained model", "the model before training"] {
        let line = format!("asked {asked} 2 of 2 questions\n");
        assert!(progress.contains(&line), "{progress}");
    }
    let text = stdout(run);
    assert!(text.starts_with("2 of 2 right\n"), "{text}");
    // A file from Windows has a mark and other line ends.
    let run = chat(&prog, &ck, &[], "\u{feff}sunny?\r\n");
    assert_eq!(stdout(run), "beaches\n");
    std::fs::write(d.path("latin.txt"), b"caf\xe9 > b\n").unwrap();
    let run = score(&prog, &ck, &["--test", &d.path("latin.txt")]);
    let err = stderr(run);
    assert!(
        err.contains("latin.txt: this is not UTF-8 text. Save it as UTF-8"),
        "{err}"
    );
    // Nor does chat say that the answer was cut off.
    let run = chat(&prog, &ck, &[], "sunny?\n");
    assert!(run.stderr.is_empty(), "{run:?}");
    assert_eq!(stdout(run), "beaches\n");
    // Any other answer that fills it is cut off.
    let test = d.write("test.txt", "sunny? > beached\n");
    let out = d.path("out.jsonl");
    let text = stdout(score(&prog, &ck, &["--test", &test, "-o", &out]));
    assert!(text.starts_with("0 of 1 right\n"), "{text}");
    let rows = std::fs::read_to_string(&out).unwrap();
    assert!(rows.contains(r#""given":"beaches ...""#), "{rows}");
    // A full disk, on which no file can have a byte, leaves the old answers.
    #[cfg(unix)]
    {
        let full = "trap '' 25; ulimit -f 0; exec \"$0\" \"$@\"";
        let mut c = Command::new("sh");
        c.args(["-c", full, env!("CARGO_BIN_EXE_frugl"), "score", &prog]);
        c.args(["--load", &ck, "--backend", "interp"]);
        let run = c.args(["--test", &test, "-o", &out]).output().unwrap();
        assert!(!run.status.success(), "{run:?}");
        assert!(std::fs::read_to_string(&out).unwrap() == rows);
        // Answers and report go into one file one after the other, by any
        // name of it, and what a log had stays.
        let both = d.path("both.txt");
        let log = || {
            std::fs::write(&both, "old\n").unwrap();
            let file = std::fs::File::options().append(true).open(&both);
            file.unwrap()
        };
        let to = |out: &str| {
            let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
            c.args(["score", &prog, "--load", &ck, "--backend", "interp"]);
            c.args(["--test", &test, "-o", out]);
            c
        };
        for out in ["/dev/stdout", "/dev/fd/1", &both] {
            assert!(to(out).stdout(log()).output().unwrap().status.success());
            let text = std::fs::read_to_string(&both).unwrap();
            let want = format!("old\n{rows}0 of 1 right\n");
            assert!(text.starts_with(&want), "{out}: {text}");
        }
        let run = to("/dev/stderr").stderr(log()).output().unwrap();
        assert!(run.status.success());
        let text = std::fs::read_to_string(&both).unwrap();
        assert!(text.starts_with("old\n") && text.contains(&rows), "{text}");
    }
}

/// Running text has no right answers, so `frugl score` prints the loss on the
/// held-out text next to that of a table of letter pairs.
#[test]
fn score_of_running_text_is_a_loss() {
    let d = Dir::new("score-text");
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let read = |name: &str| std::fs::read_to_string(tiny.join(name)).unwrap();
    d.write("rhymes.txt", &read("rhymes.txt"));
    d.write("rhymes_val.txt", &read("rhymes_val.txt"));
    let prog = d.write("tiny.frugl", &read("tiny.frugl"));
    let ck = d.path("tiny.ck");
    train(&prog, &ck, &["--steps", "2"]);
    let text = stdout(score(&prog, &ck, &[]));
    let numbers: Vec<f64> = (text.lines().take(3))
        .map(|l| {
            let mut words = l.split([' ', ',']);
            words.find_map(|w| w.parse().ok()).expect(l)
        })
        .collect();
    let [trained, pairs, untrained] = numbers[..] else {
        panic!("{text}")
    };
    // Two steps teach a little and not as much as the pairs know.
    assert!(pairs < trained && trained < untrained, "{text}");
    assert!(text.contains("It is no better than the table."), "{text}");
    let text = stdout(score(&prog, &ck, &["--test", &d.path("rhymes.txt")]));
    assert!(text.contains("so this is no test"), "{text}");
    // Text that is nothing like what it learned gets worse with training.
    let other = d.write("other.txt", &"xq".repeat(120));
    let text = stdout(score(&prog, &ck, &["--test", &other]));
    assert!(text.contains("train for fewer steps"), "{text}");
    assert!(!text.contains("twice the steps"), "{text}");
    let err = stderr(score(&prog, &ck, &["-o", &d.path("x.jsonl")]));
    assert!(err.contains("is running text"), "{err}");
    // One that knows its short text far better than new text hears that.
    d.write("rhymes.txt", &read("rhymes.txt")[..800]);
    train(&prog, &ck, &["--steps", "100"]);
    let text = stdout(score(&prog, &ck, &[]));
    assert!(text.contains("learned a part of that by heart"), "{text}");
    let alone = d.tiny("alone.frugl", r#"train = tokens("rhymes.txt", B, T)"#);
    let err = stderr(score(&alone, &ck, &[]));
    assert!(err.contains("keeps none back to test on"), "{err}");
}

/// The page for coding agents names only commands and options that frugl has,
/// so an agent can copy its lines.
#[test]
fn the_page_for_agents_has_commands_that_exist() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read =
        |name: &str| std::fs::read_to_string(root.join("docs/skills/frugl").join(name)).unwrap();
    let page = (read("SKILL.md") + &read("model.md")).replace("\\\n", " ");
    let (mut seen, mut block) = (0, false);
    for line in page.lines() {
        block ^= line.starts_with("```");
        // In the text commands are between backticks.
        let parts: Vec<&str> = match block {
            true => line.split(['|', '&']).collect(),
            false => line.split('`').skip(1).step_by(2).collect(),
        };
        for part in parts {
            let words: Vec<&str> = part.split_whitespace().collect();
            let ["frugl", cmd, options @ ..] = &words[..] else {
                continue;
            };
            if cmd.starts_with('-') {
                continue;
            }
            let help = stdout(frugl(&["help", cmd], ""));
            assert!(
                help.starts_with(&format!("usage:\n  frugl {cmd}")),
                "{part}"
            );
            for option in options.iter().filter(|o| o.starts_with("--")) {
                assert!(help.contains(option), "{option} in {part}");
            }
            seen += 1;
        }
    }
    assert!(seen > 20, "{seen}");
}

/// The logits read a state that the file of the start does not hold, so only the
/// trained model is asked.
#[test]
fn a_score_without_the_state_of_the_start_is_not_compared() {
    let dir = frugl_codegen_c::new_temp_dir("frugl-score-state").unwrap();
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/questions");
    let src = std::fs::read_to_string(format!("{root}/questions.frugl")).unwrap();
    std::fs::copy(format!("{root}/questions.txt"), dir.join("questions.txt")).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(args)
            .current_dir(&dir)
            .output()
            .unwrap();
        let text = [out.stdout, out.stderr].map(|t| String::from_utf8(t).unwrap());
        assert!(out.status.success(), "{args:?}: {}", text.concat());
        text.concat()
    };
    std::fs::write(dir.join("a.frugl"), &src).unwrap();
    run(&[
        "train", "a.frugl", "--steps", "1", "--sample", "0", "--save", "a.ck",
    ]);
    run(&["export", "a.frugl", "--load", "a.ck", "-o", "a.safetensors"]);
    let logits = "forward(model, batch.idx)";
    assert!(src.contains(logits) && src.contains("  model     Answers;"));
    let src = src.replace(logits, &format!("{logits} + 0.0 * seen")).replace(
        "  model     Answers;",
        "  model     Answers from \"a.safetensors\";\n  state     seen: f32 = ones;\n  update    seen = seen + 1.0;",
    );
    std::fs::write(dir.join("b.frugl"), src).unwrap();
    run(&[
        "train", "b.frugl", "--steps", "2", "--sample", "0", "--save", "b.ck",
    ]);
    let few: String = ["ping", "what"].map(|q| format!("{q} > pong\n")).concat();
    std::fs::write(path("few.txt"), few).unwrap();
    let out = run(&["score", "b.frugl", "--load", "b.ck", "--test", "few.txt"]);
    let note = "the model before training is not asked";
    assert!(out.contains(" of 2 right") && out.contains(note), "{out}");
}
