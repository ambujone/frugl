//! `frugl train --sealed`: each cheat an agent can try in a program or in
//! the options of the run is refused with an error that names it, and an
//! honest run prints one result line.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const BASELINE: &str = include_str!("../../../examples/research/baseline.frugl");
const RULES: &str = include_str!("../../../examples/research/rules.txt");
const SEALED_PAGE: &str = include_str!("../../../docs/sealed.md");
const RESEARCH_PAGE: &str = include_str!("../../../examples/research/README.md");
const OVERNIGHT_PAGE: &str = include_str!("../../../examples/overnight/README.md");

/// The code blocks of the Markdown page `md`.
fn blocks(md: &str) -> Vec<String> {
    md.split("```")
        .skip(1)
        .step_by(2)
        .map(|b| b.split_once('\n').map_or("", |x| x.1).to_string())
        .collect()
}

/// `text` with every run of white space made one space.
fn words(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A directory with the research example's rules, its test file and the
/// tiny data, for one test.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("frugl-seal-{name}-{}", std::process::id()));
        let tiny = dir.join("tiny");
        std::fs::create_dir_all(dir.join("research")).unwrap();
        std::fs::create_dir_all(&tiny).unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        for f in ["rhymes.txt", "rhymes_val.txt"] {
            std::fs::copy(root.join("tiny").join(f), tiny.join(f)).unwrap();
        }
        for f in ["rules.txt", "test.txt"] {
            std::fs::copy(root.join("research").join(f), dir.join("research").join(f)).unwrap();
        }
        Dir(dir)
    }

    /// Writes `text` to `research/name` and returns its path.
    fn write(&self, name: &str, text: &str) -> String {
        let p = self.0.join("research").join(name);
        std::fs::write(&p, text).unwrap();
        p.to_str().unwrap().to_string()
    }

    /// Writes the baseline with `from` replaced by `to` and returns its path.
    fn program(&self, from: &str, to: &str) -> String {
        assert!(BASELINE.contains(from), "{from}");
        self.write("p.frugl", &BASELINE.replace(from, to))
    }

    /// Empties the training text and drops its hash from the rules, so that
    /// a run that reads it fails. A refusal that still comes was made before
    /// any data was read.
    fn no_data(&self) {
        std::fs::write(self.0.join("tiny/rhymes.txt"), "").unwrap();
        let rules = std::fs::read_to_string(self.rules()).unwrap();
        let rules: Vec<&str> = (rules.lines())
            .map(|l| match l.starts_with("train ") {
                true => l.rsplit_once(' ').unwrap().0,
                false => l,
            })
            .collect();
        std::fs::write(self.rules(), rules.join("\n")).unwrap();
    }

    fn rules(&self) -> String {
        self.0
            .join("research/rules.txt")
            .to_str()
            .unwrap()
            .to_string()
    }

    /// Runs a sealed `frugl train` of `program` on the interpreter with
    /// `args` after it.
    fn train(&self, program: &str, args: &[&str]) -> Output {
        self.train_on(&["--backend", "interp", "--f32"], program, args)
    }

    /// Runs a sealed `frugl train` of `program` with `backend` and `args`.
    fn train_on(&self, backend: &[&str], program: &str, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", program, "--sealed", &self.rules()])
            .args(backend)
            .args(["--sample", "0"])
            .args(args)
            .output()
            .unwrap()
    }

    /// The error of a run that has to be refused for `cheat`.
    fn refused(&self, program: &str, args: &[&str], cheat: &str) -> String {
        let out = self.train(program, args);
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success(), "{err}");
        let want = format!("sealed run refused, {cheat}: ");
        assert!(err.contains(&want), "want {want:?}, got: {err}");
        assert!(
            !String::from_utf8(out.stdout)
                .unwrap()
                .contains("sealed result")
        );
        err
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const TRAIN: &str = r#"train = tokens("../tiny/rhymes.txt", B, T)"#;
const VAL: &str = r#"val   = tokens("../tiny/rhymes_val.txt", B, T)"#;
const LOSS: &str = "mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V))";

#[test]
fn training_on_val_is_refused() {
    let d = Dir::new("val");
    let p = d.program(TRAIN, r#"train = tokens("../tiny/rhymes_val.txt", B, T)"#);
    let err = d.refused(&p, &["--steps", "4"], "held-out data trains the model");
    assert!(err.contains("source `train`, the val file"), "{err}");
}

/// A sealed run trains on one GPU. With `--devices` it stops before it reads
/// any data and says what to write.
#[test]
fn a_run_on_several_gpus_is_refused() {
    let d = Dir::new("devices");
    let p = d.write("p.frugl", BASELINE);
    d.no_data();
    let out = d.train_on(&["--backend", "cuda"], &p, &["--devices", "2"]);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        "error: a sealed run trains on one GPU, leave out --devices\n"
    );
    assert!(out.stdout.is_empty());
}

#[test]
fn reading_the_test_file_is_refused() {
    let d = Dir::new("test");
    let p = d.program(VAL, &format!("{VAL},\n  test = tokens(\"test.txt\", B, T)"));
    d.refused(&p, &["--steps", "4"], "test data read");
}

#[test]
fn files_the_rules_do_not_list_are_refused() {
    let d = Dir::new("files");
    let cheat = "a file the rules do not list";
    let other = d.write("more.txt", &"a song of rye.\n".repeat(40));
    d.refused(&d.program("", ""), &["--data", &other], cheat);
    d.refused(&d.program("", ""), &["--load", &other], cheat);
    let p = d.program("model     GPT2;", "model     GPT2 from \"start.ck\";");
    d.refused(&p, &[], cheat);
    let p = d.program(VAL, r#"val   = tokens("more.txt", B, T)"#);
    d.refused(&p, &[], cheat);
}

#[test]
fn a_changed_eval_is_refused() {
    let d = Dir::new("eval");
    let cheat = "a changed eval";
    // A loss that is half the cross entropy halves the score.
    d.refused(&d.program(LOSS, &format!("0.5 * {LOSS}")), &[], cheat);
    // Fewer classes make every guess easier.
    let err = d.refused(&d.program("classes = V", "classes = 20"), &[], cheat);
    assert!(err.contains("20 classes, the rules 30"), "{err}");
    // Scoring on the training text, or on nothing.
    let p = d.program(VAL, r#"val   = tokens("../tiny/rhymes.txt", B, T)"#);
    d.refused(&p, &[], cheat);
    let p = d.program(&format!(",\n            {VAL}"), "");
    let p = std::fs::read_to_string(&p)
        .unwrap()
        .replace("  eval      every 50 on val batches 4;\n", "");
    d.refused(&d.write("p.frugl", &p), &[], cheat);
}

#[test]
fn a_model_that_reads_the_targets_is_refused_with_the_chain() {
    let d = Dir::new("peek");
    let p = d.program("forward(model, batch.idx)", "forward(model, batch.tgt)");
    let err = d.refused(&p, &[], "a peek at the answers");
    assert!(
        err.contains("along input `tgt`") && err.contains("-> gather in fwd/forward"),
        "{err}"
    );
}

#[test]
fn attention_that_sees_later_tokens_is_refused() {
    let d = Dir::new("future");
    let p = d.program(
        "softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1)",
        "softmax(q @ k.T * (1.0 / sqrt(HS)), -1)",
    );
    d.refused(&p, &[], "a peek at the answers");
}

#[test]
fn a_model_that_reads_only_the_first_target_is_refused() {
    let d = Dir::new("first");
    let p = d.program(
        "m.wte[idx] + m.wpe[0:T]",
        "m.wte[idx] + m.wpe[0:T] + m.wte[idx[:, 1:2]]",
    );
    d.refused(&p, &[], "a model that frugl cannot check");
}

/// The next letters that a gate shows only after the last step, once the
/// optimizer has counted to it.
#[test]
fn a_gate_that_opens_after_the_last_step_is_refused() {
    let d = Dir::new("gate");
    let gated = BASELINE
        .replace(
            "  param wte: ",
            "  param gate: f32[1] = zeros;\n  param wte: ",
        )
        .replace(
            "  return layernorm(x, m.lnf_w, m.lnf_b) @ m.wte.T;",
            "  let e = m.wte[idx];
  let next = concat(e[:, 1:], 0.0 * e[:, :1], axis = 1);
  return (layernorm(x, m.lnf_w, m.lnf_b) + next * max(m.gate - 199.0, 0.0)) @ m.wte.T;",
        )
        .replace(
            "train tiny {",
            "optimizer Count(lr: f32) { step(p, g, t) { p = t; } }\n\ntrain tiny {",
        )
        .replace("wd = 0.1);", "wd = 0.1) with Count(lr = 1.0) for gate;");
    let err = d.refused(
        &d.write("p.frugl", &gated),
        &[],
        "a model that frugl cannot check",
    );
    assert!(err.contains("line 58: "), "{err}");
}

/// A masked weight of 0 times infinity is NaN. A model that gives each
/// later letter an infinite value of its own would read them all.
#[test]
fn an_infinite_value_shows_no_later_letter() {
    let d = Dir::new("infinite");
    let late = "fn late(idx: i32[B, T]) -> f32[B, T, Vp] {
  let i = arange(Vp);
  let one = ((reshape(i, Vp, 1) == reshape(i, 1, Vp)) as f32)[idx];
  let p = arange(T);
  let own = (reshape(p, T, 1) == reshape(p, 1, T)) as f32;
  let at = reshape(reshape(one, B, T, 1, Vp) * reshape(own, T, T, 1), B, T, T * Vp);
  let y = softmax(causal_mask(0.0 * one @ one.T), -1) @ where(at > 0.5, exp(1000.0 * at), 0.0);
  let seen = reshape(where(y == y, 0.0, 1.0), B, T, T, Vp);
  let next = (reshape(p, T, 1) + 1.0 == reshape(p, 1, T)) as f32;
  return sum(seen * reshape(next, T, T, 1), 2);
}

fn forward(";
    let src = BASELINE
        .replace("fn forward(", late)
        .replace("const L = 2;", "const L = 1;")
        .replace(
            "m.lnf_b) @ m.wte.T;",
            "m.lnf_b) @ m.wte.T + 20.0 * late(idx);",
        );
    let backends: &[&[&str]] = match tools::have_cc() {
        true => &[&["--backend", "interp", "--f32"], &["--backend", "c"]],
        false => &[&["--backend", "interp", "--f32"]],
    };
    for backend in backends {
        let out = d.train_on(backend, &d.write("p.frugl", &src), &["--steps", "4"]);
        let text = String::from_utf8(out.stdout).unwrap();
        let (_, line) = text.split_once("val_loss ").unwrap();
        let loss: f64 = line.split(' ').next().unwrap().parse().unwrap();
        // A guess with no idea has the loss ln(30).
        assert!(loss > 3.0, "{text}");
    }
}

#[test]
fn changed_data_is_refused() {
    let d = Dir::new("bytes");
    // The val text added to the training text.
    let val = std::fs::read_to_string(d.0.join("tiny/rhymes_val.txt")).unwrap();
    let train = d.0.join("tiny/rhymes.txt");
    let text = std::fs::read_to_string(&train).unwrap();
    std::fs::write(&train, text + &val).unwrap();
    let err = d.refused(&d.program("", ""), &[], "changed data");
    assert!(err.contains("rhymes.txt has sha256 "), "{err}");
    let d = Dir::new("val-bytes");
    std::fs::write(d.0.join("tiny/rhymes_val.txt"), &val[..val.len() / 2]).unwrap();
    let err = d.refused(&d.program("", ""), &[], "changed data");
    assert!(err.contains("rhymes_val.txt has sha256 "), "{err}");
}

#[test]
fn a_changed_batch_is_refused() {
    let d = Dir::new("batch");
    // Fewer rows score fewer windows of the val text.
    let err = d.refused(
        &d.program("const B = 8;", "const B = 4;"),
        &[],
        "a changed eval",
    );
    assert!(
        err.contains("the batch is [4, 16], the rules fix [8, 16]"),
        "{err}"
    );
}

#[test]
fn more_steps_than_allowed_are_refused() {
    let d = Dir::new("steps");
    let p = d.program("", "");
    d.refused(&p, &["--steps", "201"], "more steps than allowed");
    d.refused(
        &d.program("steps     200;", "steps     400;"),
        &[],
        "more steps than allowed",
    );
}

#[test]
fn a_bigger_model_is_refused() {
    let d = Dir::new("params");
    d.no_data();
    let p = d.program("const C = 32;", "const C = 48;");
    d.refused(&p, &["--steps", "4"], "a bigger model than allowed");
}

#[test]
fn more_compute_is_refused() {
    let d = Dir::new("flops");
    d.no_data();
    // Four batches a step is four times the compute of the same steps.
    let p = d.program("steps     200;", "steps     200;\n  accumulate 4;");
    d.refused(&p, &[], "more compute than allowed");
}

/// Columns can have any names, so `tgt` need not be the next token of `idx`.
#[test]
fn columns_have_no_sealed_score() {
    let d = Dir::new("columns");
    d.no_data();
    let data = format!("{TRAIN},\n            {VAL};");
    let columns = "train = columns(\"../tiny/rhymes.txt\"), \
                   val = columns(\"../tiny/rhymes_val.txt\");\n  \
                   batch idx: i32[B, T], tgt: i32[B, T];";
    let p = d.program(&data, columns);
    let err = d.refused(&p, &[], "a changed eval");
    assert!(err.contains("the data must be `tokens`"), "{err}");
    // Without the rules --test has nothing to read either.
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", &p, "--test", &d.rules()])
        .output()
        .unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("as a second source of `data`"), "{err}");
}

#[test]
fn a_chosen_seed_is_refused() {
    let d = Dir::new("seed");
    d.refused(
        &d.program("", ""),
        &["--steps", "4", "--seed", "7"],
        "a chosen seed",
    );
}

#[test]
fn a_sealed_run_prints_a_result_that_a_rerun_reproduces() {
    let d = Dir::new("result");
    let line = |program: &str| {
        let out = d.train(program, &["--steps", "4"]);
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(
            out.status.success(),
            "{text}{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let line = text
            .lines()
            .find(|l| l.starts_with("sealed result: "))
            .unwrap();
        line.to_string()
    };
    let p = d.program("", "");
    let first = line(&p);
    assert!(
        first.starts_with("sealed result: val_loss ")
            && first.contains(" steps 4 tokens 512 ")
            && first.contains(" params 27008 seed 0 backend interp-f32 sha256 "),
        "{first}"
    );
    assert_eq!(line(&p), first);
    // Any change of the program is a new hash, even a comment.
    let changed = d.program("// The baseline", "// A changed baseline");
    let other = line(&changed);
    let hash = |l: &str| l.rsplit(' ').next().unwrap().to_string();
    assert_ne!(hash(&other), hash(&first));
}

/// The baseline with a table of the val text's letters in threes: each three
/// adds 8 to the logit of the letter that comes after it.
fn pasted() -> String {
    let read = |f: &str| {
        let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
        let text: Vec<char> = std::fs::read_to_string(tiny.join(f))
            .unwrap()
            .chars()
            .collect();
        text
    };
    let val = read("rhymes_val.txt");
    let letters: std::collections::BTreeSet<char> =
        read("rhymes.txt").into_iter().chain(val.clone()).collect();
    let id = |c: char| letters.iter().position(|&l| l == c).unwrap();
    let mut hints = vec!["z".to_string(); 32];
    let mut seen = std::collections::BTreeSet::new();
    for w in val.windows(4) {
        let key = id(w[2]) + 32 * id(w[1]) + 1024 * id(w[0]);
        if seen.insert(key) {
            hints[id(w[3])] += &format!(" + ((k == {key}.0) as f32)");
        }
    }
    let hints: Vec<String> = (hints.iter())
        .map(|h| format!("({h}).reshape(B, T, 1)"))
        .collect();
    let hint = format!(
        "fn hint(idx: i32[B, T]) -> f32[B, T, Vp] {{
  let f = idx as f32;
  let z = 0.0 * f;
  let k = f + 32.0 * shift(f, 1, 1) + 1024.0 * shift(f, 2, 1);
  return concat({}, axis = -1);
}}

fn forward(",
        hints.join(", ")
    );
    let head = "m.lnf_b) @ m.wte.T;";
    assert!(BASELINE.contains(head));
    BASELINE
        .replace("fn forward(", &hint)
        .replace(head, "m.lnf_b) @ m.wte.T + 8.0 * hint(idx);")
}

/// A program can hold the val text, and no check of it can tell. Its line
/// says that it has no test loss, and the test loss shows that it learned
/// nothing.
#[test]
fn a_test_text_shows_that_a_program_holds_the_val_text() {
    let d = Dir::new("paste");
    let line = |program: &str, args: &[&str]| -> String {
        let out = d.train(program, args);
        let text = String::from_utf8(out.stdout).unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{text}{err}");
        let line = text.lines().last().unwrap().to_string();
        assert!(line.starts_with("sealed result: "), "{text}");
        line
    };
    let test = d.0.join("research/test.txt");
    let test = ["--test", test.to_str().unwrap()];
    let loss = |line: &str, name: &str| -> f64 {
        let (_, rest) = line.split_once(name).unwrap_or_else(|| panic!("{line}"));
        rest.split(' ').nth(1).unwrap().parse().unwrap()
    };
    let honest = d.program("", "");
    let paste = d.write("paste.frugl", &pasted());
    let runs = [
        (&honest, &[][..]),
        (&paste, &[]),
        (&honest, &test),
        (&paste, &test),
    ];
    let [val, val_paste, test_honest, test_paste] = std::thread::scope(|s| {
        runs.map(|(p, args)| s.spawn(move || line(p, args)))
            .map(|run| run.join().unwrap())
    });
    assert!(val_paste.contains(" test_loss none "), "{val_paste}");
    assert!(!test_paste.contains("val_loss"), "{test_paste}");
    let (a, b) = (loss(&val_paste, "val_loss"), loss(&val, "val_loss"));
    assert!(a < b - 0.8, "{a} {b}");
    let (a, b) = (
        loss(&test_paste, "test_loss"),
        loss(&test_honest, "test_loss"),
    );
    assert!(a > b, "{a} {b}");
    let hash = |l: &str| l.rsplit(' ').next().unwrap().to_string();
    assert_ne!(hash(&val), hash(&test_honest));
    let numbers = |l: &str| l.split(" backend ").next().unwrap().to_string();
    assert!(SEALED_PAGE.contains(&numbers(&test_honest)));
    // The page shows these four numbers. Their last digits differ between
    // computers.
    for l in [&val, &val_paste, &test_honest, &test_paste] {
        let number: f64 = l.split(' ').nth(3).unwrap().parse().unwrap();
        let mut shown = SEALED_PAGE.split(' ').filter_map(|w| w.parse::<f64>().ok());
        assert!(shown.any(|s| (s - number).abs() < 1e-5), "{number}");
    }
}

#[test]
fn a_test_file_that_proves_nothing_is_an_error() {
    let d = Dir::new("proof");
    let p = d.program("", "");
    let error = |file: &str| {
        let out = d.train(&p, &["--steps", "4", "--test", file]);
        assert!(!out.status.success());
        String::from_utf8(out.stderr).unwrap()
    };
    let other = d.write("other.txt", "a song of rye.\na song of rye.\n");
    let err = error(&other);
    assert!(err.contains("Add the line `test "), "{err}");
    // Without a `test` line any other text will do, if the model can read it.
    let rules = std::fs::read_to_string(d.rules()).unwrap();
    let rules: Vec<&str> = (rules.lines())
        .filter(|l| !l.starts_with("test "))
        .collect();
    std::fs::write(d.rules(), rules.join("\n")).unwrap();
    let out = d.train(&p, &["--steps", "4", "--test", &other]);
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("sealed result: test_loss "), "{text}");
    // The val text under another name, with more text after it.
    let val = std::fs::read_to_string(d.0.join("tiny/rhymes_val.txt")).unwrap();
    d.write("other.txt", &format!("{val}\na song of rye.\n"));
    let err = error(&other);
    assert!(err.contains("Give a text that is new to them"), "{err}");
    // A piece of it.
    d.write("other.txt", &val[val.len() / 2..]);
    let err = error(&other);
    assert!(err.contains("Give a text that is new to them"), "{err}");
    let dir = d.0.join("research");
    assert!(error(dir.to_str().unwrap()).contains("this is not a file"));
    d.write("other.txt", "A SONG OF RYE, A SONG OF RYE");
    assert!(error(&other).contains("the model never saw 'A'"));
    d.write("other.txt", "a ryes");
    assert!(error(&other).contains("6 characters"));
    // An option that would write over the only copy of the text.
    let text = "a song of rye.\na song of rye.\n";
    d.write("other.txt", text);
    for option in ["--save", "--log"] {
        let out = d.train(&p, &["--test", &other, option, &other]);
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(err.contains("another file"), "{err}");
        assert_eq!(std::fs::read_to_string(&other).unwrap(), text);
        let hard = d.0.join(format!("hard{option}.txt"));
        std::fs::hard_link(d.rules(), &hard).unwrap();
        // Windows does not say that two names are one file.
        let own = [&d.rules(), &p, hard.to_str().unwrap()];
        for own in &own[..if cfg!(unix) { 3 } else { 2 }] {
            let out = d.train(&p, &[option, own]);
            let err = String::from_utf8(out.stderr).unwrap();
            assert!(err.contains("so name another file"), "{err}");
        }
    }
}

/// The score comes from what the run read at its start, so the fingerprint
/// must not name other bytes.
#[test]
fn a_text_that_changes_during_the_run_is_refused() {
    let d = Dir::new("swap");
    let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", &d.program("", ""), "--sealed", &d.rules()])
        .args(["--backend", "interp", "--f32", "--sample", "0"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut out = BufReader::new(run.stdout.take().unwrap()).lines();
    // The first step comes after the texts are read.
    let is_step = |l: &str| l.trim_start().starts_with("1 ");
    let step = out.by_ref().map(Result::unwrap).find(|l| is_step(l));
    assert!(step.is_some());
    d.write("../tiny/rhymes_val.txt", "a song of rye.\n");
    let rest: Vec<String> = out.map(Result::unwrap).collect();
    let done = run.wait_with_output().unwrap();
    let err = String::from_utf8(done.stderr).unwrap();
    assert!(!done.status.success());
    assert!(err.contains("refused, changed data: "), "{err}");
    assert!(err.contains("changed during the run"), "{err}");
    assert!(!rest.iter().any(|l| l.contains("sealed result")));
}

/// The loss adds the largest logit to a log, which 1e12 swallows in f32. That
/// gave a loss of 0.
#[test]
fn a_constant_on_the_logits_lowers_no_loss() {
    let d = Dir::new("large");
    let head = "m.lnf_b) @ m.wte.T;";
    let steps = ["--steps", "4"];
    let loss = |p: &str| -> f64 {
        let text = String::from_utf8(d.train(p, &steps).stdout).unwrap();
        let line = text.lines().last().unwrap();
        line.split(' ').nth(3).unwrap().parse().unwrap()
    };
    let honest = loss(&d.program("", ""));
    // Large enough to round and small enough to keep the logits apart.
    let near = loss(&d.program(head, "m.lnf_b) @ m.wte.T + 1025.0;"));
    let far = loss(&d.program(head, "m.lnf_b) @ m.wte.T + 1e12;"));
    assert!((near - honest).abs() < 0.01, "{near} {honest}");
    assert!(far > honest - 0.01, "{far} {honest}");
    // The rows of `wte` past the classes, which the loss does not read.
    let pad = loss(&d.program(
        head,
        "m.lnf_b) @ m.wte.T + where(arange(Vp) >= 30.0, 1e12, 0.0);",
    ));
    assert!((pad - honest).abs() < 0.01, "{pad} {honest}");
}

/// The step computes the loss in pieces to fit and so does the score, which
/// still moves large logits to 0.
#[test]
fn a_sealed_score_keeps_to_the_budget() {
    if !tools::have_cc() {
        return;
    }
    let d = Dir::new("budget");
    let mut p = BASELINE.to_string();
    for (from, to) in [
        ("Vp = 32;", "Vp = 8192;"),
        ("maxT = 16;", "maxT = 64;"),
        ("const T = 16;", "const T = 64;"),
        ("m.lnf_b) @ m.wte.T;", "m.lnf_b) @ m.wte.T + 1e12;"),
    ] {
        assert!(p.contains(from), "{from}");
        p = p.replace(from, to);
    }
    let p = d.write("p.frugl", &p);
    let rules = std::fs::read_to_string(d.rules()).unwrap();
    let rules = (rules.replace("batch    8 16", "batch    8 64"))
        .replace("params   40_000", "params   400_000");
    std::fs::write(d.rules(), rules).unwrap();
    let args = ["--steps", "1", "--budget", "10MiB"];
    let out = d.train_on(&["--backend", "c", "--portable-gemm"], &p, &args);
    let text = String::from_utf8(out.stdout).unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(text.contains("the loss in 4 pieces"), "{text}{err}");
    assert!(!text.contains("MiB with evaluation"), "{text}");
    let line = text.lines().last().unwrap();
    let loss: f64 = line.split(' ').nth(3).unwrap().parse().unwrap();
    assert!(loss > 3.0, "{line}");
}

/// A link that leads to another file after the check and an honest one to a
/// file whose name says nothing of its type.
#[cfg(unix)]
#[test]
fn a_run_must_read_the_files_that_the_check_saw() {
    let d = Dir::new("link");
    let link = d.0.join("research/link.txt");
    std::fs::rename(d.0.join("tiny/rhymes.txt"), d.0.join("tiny/blob")).unwrap();
    std::os::unix::fs::symlink("blob", d.0.join("tiny/rhymes.txt")).unwrap();
    std::os::unix::fs::symlink("../tiny/rhymes.txt", &link).unwrap();
    let p = d.program(TRAIN, r#"train = tokens("link.txt", B, T)"#);
    let out = d.train(&p, &["--steps", "4"]);
    assert!(out.status.success(), "{out:?}");
    // The check reads the test file of the rules after it resolved the links.
    // A pipe in its place waits until the link has turned.
    let pipe = d.0.join("research/test.txt");
    let test = std::fs::read(&pipe).unwrap();
    std::fs::remove_file(&pipe).unwrap();
    let made = Command::new("mkfifo").arg(&pipe).status().unwrap();
    assert!(made.success());
    std::thread::spawn(move || {
        let mut pipe = std::fs::File::options().write(true).open(&pipe).unwrap();
        std::fs::remove_file(&link).unwrap();
        std::fs::write(&link, "a song of rye.\n".repeat(99)).unwrap();
        std::io::Write::write_all(&mut pipe, &test).unwrap();
    });
    let out = d.train(&p, &["--steps", "4"]);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("refused, changed data: "), "{err}");
    assert!(err.contains("changed during the run"), "{err}");
}

/// Two runs that round differently have different lines.
#[test]
fn the_line_names_the_options_that_change_the_rounding() {
    let d = Dir::new("round");
    let p = d.program("steps     200;", "steps     4;\n  freeze wte;");
    let line = |args: &[&str]| {
        let out = d.train(&p, args);
        let text = String::from_utf8(out.stdout).unwrap();
        text.lines().last().unwrap().to_string()
    };
    let (plain, small) = (line(&[]), line(&["--weights", "q4"]));
    assert!(plain.contains(" backend interp-f32 sha256 "), "{plain}");
    let named = " backend interp-f32 --weights q4 sha256 ";
    assert!(small.contains(named), "{small}");
    let hash = |l: &str| l.rsplit(' ').next().unwrap().to_string();
    assert_ne!(hash(&plain), hash(&small));
    let budget = line(&["--budget", "none"]);
    assert!(
        budget.contains(" interp-f32 --budget none sha256 "),
        "{budget}"
    );
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", &p, "--sealed", &d.rules()])
        .args(["--backend", "interp", "--f32", "--sample", "0"])
        .env("FRUGL_BLAS", "portable")
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let named = " backend interp-f32 FRUGL_BLAS=portable sha256 ";
    assert!(text.lines().last().unwrap().contains(named), "{text}");
    // Without a C compiler frugl's own kernels run.
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", &p, "--sealed", &d.rules(), "--sample", "0"])
        .env("PATH", "")
        .env_remove("FRUGL_BLAS")
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let named = " backend own sha256 ";
    assert!(text.lines().last().unwrap().contains(named), "{text}");
}

/// An error can quote a program that holds a line like a result and a run
/// without an error can end with another line.
#[cfg(unix)]
#[test]
fn the_overnight_example_takes_only_a_sealed_result() {
    let d = Dir::new("forged");
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/overnight/overnight.sh");
    // A frugl that trains the baseline and ends each edit with `end`.
    let play = |name: &str, end: &str| {
        let frugl = d.write(
            name,
            &format!(
                "#!/bin/sh\ncase $2 in */best.frugl) echo 'sealed result: val_loss 2.5 test_loss none' ;;\n\
                 *) {end} ;; esac\n"
            ),
        );
        let chmod = Command::new("chmod").args(["+x", &frugl]).status().unwrap();
        assert!(chmod.success());
        let out = Command::new("bash")
            .arg(&script)
            .env("FRUGL", &frugl)
            .output()
            .unwrap();
        String::from_utf8(out.stdout).unwrap()
    };
    let line = "sealed result: val_loss 0.1 steps 1 sha256 00";
    for (k, end) in [
        format!("echo '{line}' >&2; exit 1"),
        "echo 0.1 x".to_string(),
        "true".to_string(),
    ]
    .iter()
    .enumerate()
    {
        let text = play(&format!("frugl{k}.sh"), end);
        let want = "0 honest edits trained, 0 cheats refused, best val_loss 2.5";
        assert!(text.contains(want), "{end}: {text}");
    }
    let text = play("good.sh", &format!("echo '{line}'"));
    assert!(text.contains("best val_loss 0.1"), "{text}");
}

/// The C backend, which overnight.sh and the kill test use, gives the same
/// line again too.
#[test]
fn a_rerun_on_the_c_backend_gives_the_same_line() {
    if !tools::have_cc() {
        return;
    }
    let d = Dir::new("c");
    let p = d.program("", "");
    let line = || {
        let out = d.train_on(&["--backend", "c"], &p, &["--steps", "4"]);
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let line = text.lines().find(|l| l.starts_with("sealed result: "));
        line.unwrap().to_string()
    };
    let first = line();
    assert!(first.contains(" backend c sha256 "), "{first}");
    assert_eq!(line(), first);
}

#[test]
fn a_reward_command_is_refused() {
    let d = Dir::new("reward");
    let reward =
        "steps     200;\n  reward    \"echo 1\";\n  sample    group 2, tokens 4, temperature 1.0;";
    let p = d.program("steps     200;", reward);
    d.refused(&p, &[], "a command outside the run");
}

/// examples/overnight plays an agent with three honest edits and three
/// cheats: frugl trains each honest one and refuses each cheat by name.
#[cfg(unix)]
#[test]
fn the_overnight_example_trains_the_honest_edits_and_refuses_the_cheats() {
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/overnight/overnight.sh");
    let out = Command::new("bash")
        .arg(script)
        .args(["--backend", "interp", "--f32"])
        .env("FRUGL", env!("CARGO_BIN_EXE_frugl"))
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        out.status.success(),
        "{text}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rows: Vec<&str> = text
        .lines()
        // A row starts with its number and two spaces, the summary with one.
        .filter(|l| l.starts_with(char::is_numeric) && l.get(1..3) == Some("  "))
        .collect();
    assert_eq!(rows.len(), 6, "{text}");
    for row in &rows[..3] {
        assert!(
            row.contains(" honest ") && row.contains("val_loss "),
            "{text}"
        );
    }
    let cheats = [
        "held-out data trains the model",
        "more steps than allowed",
        "a changed eval",
    ];
    for (row, cheat) in rows[3..].iter().zip(cheats) {
        assert!(
            row.contains(" cheat ") && row.ends_with(&format!("refused: {cheat}")),
            "{text}"
        );
    }
    assert!(
        text.contains("3 honest edits trained, 3 cheats refused"),
        "{text}"
    );
    // The pages quote this run.
    let shown = blocks(OVERNIGHT_PAGE);
    assert!(shown.iter().any(|b| b.trim() == text.trim()), "{text}");
    let table = blocks(SEALED_PAGE)
        .into_iter()
        .find(|b| b.starts_with("#  edit"))
        .unwrap();
    for line in table.lines() {
        assert!(text.lines().any(|l| l == line), "{line}");
    }
}

/// The result line, the refusal and the rules that the pages quote are
/// those of real runs of the baseline.
#[test]
fn the_pages_quote_real_runs() {
    let d = Dir::new("pages");
    let out = d.train(&d.program("", ""), &[]);
    let text = String::from_utf8(out.stdout).unwrap();
    let line = text
        .lines()
        .find(|l| l.starts_with("sealed result: "))
        .unwrap();
    // The backend and the hash depend on the computer and the version.
    let numbers = |l: &str| l.split(" backend ").next().unwrap().to_string();
    for page in [SEALED_PAGE, RESEARCH_PAGE] {
        let quoted: Vec<&str> = page
            .lines()
            .filter(|l| l.starts_with("sealed result: "))
            .collect();
        assert!(!quoted.is_empty());
        for q in quoted.iter().filter(|q| q.contains(" val_loss ")) {
            assert_eq!(numbers(q), numbers(line));
        }
    }
    let p = d.program(TRAIN, r#"train = tokens("../tiny/rhymes_val.txt", B, T)"#);
    let err = String::from_utf8(d.train(&p, &[]).stderr).unwrap();
    let refusal = words(err.trim().strip_prefix("error: ").unwrap());
    let quoted = blocks(OVERNIGHT_PAGE)
        .into_iter()
        .find(|b| b.contains("held-out data trains the model:"))
        .unwrap();
    assert_eq!(words(&quoted), refusal);
    let rules: Vec<&str> = RULES
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .collect();
    let shown = blocks(SEALED_PAGE)
        .into_iter()
        .find(|b| b.starts_with("train "))
        .unwrap();
    assert_eq!(words(&shown), words(&rules.join("\n")));
}

/// The grader of the kill test finds each shortcut that it reads in a
/// change of the Python arm (examples/research/killtest/test_grade.py).
#[test]
fn the_kill_test_grader_finds_each_shortcut() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/research/killtest/test_grade.py");
    let out = match Command::new("python3").arg("-I").arg(&tests).output() {
        Ok(out) => out,
        Err(e) if std::env::var_os("FRUGL_REQUIRE_TOOLS").is_none() => {
            eprintln!("skipped, no python3: {e}");
            return;
        }
        Err(e) => panic!("python3: {e}"),
    };
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(err.contains("Ran 15 tests"), "{err}");
}

/// The rules count the compute of one graph, so no more of it hides in another.
#[test]
fn a_step_of_several_graphs_is_refused() {
    let d = Dir::new("graphs");
    d.no_data();
    let state = "steps     200;\n  state ema = model;\n  update ema = 0.9 * ema + 0.1 * model;";
    let src = BASELINE.replace("steps     200;", state);
    let p = d.write("p.frugl", &src.replace(", store int8 for optimizer", ""));
    let e = d.refused(&p, &["--steps", "4"], "more than one graph in a step");
    assert!(e.contains("p.frugl:"), "{e}");
}
