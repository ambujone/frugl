//! What is left of a run with `--save` after something ends it: the last good
//! save loads and one sentence says what happened and what to type.

#![cfg(unix)]

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tools::have_cc;

/// A new folder with the tiny example and its data.
fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-keep-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    for file in ["tiny.frugl", "rhymes.txt", "rhymes_val.txt"] {
        std::fs::copy(tiny.join(file), dir.join(file)).unwrap();
    }
    dir
}

/// Writes the tiny example to `dir/NAME`, with params that are NaN after step
/// `at`.
fn breaks(dir: &Path, name: &str, at: u32) {
    let src = std::fs::read_to_string(dir.join("tiny.frugl")).unwrap();
    let update = "p = p - lr * (mh / (sqrt(vh) + eps) + wd * p);";
    assert!(src.contains(update));
    let broken = format!("{update}\n    p = p + 0.0 / ({at}.0 - t);");
    std::fs::write(dir.join(name), src.replace(update, &broken)).unwrap();
}

fn command(dir: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
    c.args(args).current_dir(dir);
    c
}

fn frugl(dir: &Path, args: &[&str]) -> Output {
    command(dir, args).output().unwrap()
}

/// `frugl train` of `file` in the interpreter, which needs no compiler.
fn train<'a>(file: &'a str, steps: &'a str, more: &[&'a str]) -> Vec<&'a str> {
    let args = ["train", file, "--f32", "--sample", "0", "--steps", steps];
    [&args[..], more].concat()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// The output of a command that has to work.
fn good(dir: &Path, args: &[&str]) -> String {
    let out = frugl(dir, args);
    assert!(out.status.success(), "{args:?}: {out:?}");
    text(&out.stdout)
}

/// The errors of a command that has to fail.
fn bad(dir: &Path, args: &[&str]) -> String {
    let out = frugl(dir, args);
    assert!(!out.status.success(), "{args:?}: {out:?}");
    text(&out.stderr)
}

/// The number after `label` in `text`.
fn number(text: &str, label: &str) -> u64 {
    let (_, rest) = text.split_once(label).expect(text);
    let digits = rest.split(|c: char| !c.is_ascii_digit()).next().unwrap();
    digits.parse().expect(text)
}

/// The options of every way to train on this computer.
fn backends() -> Vec<&'static [&'static str]> {
    let mut all = vec![&["--f32"][..], &["--f64"]];
    if have_cc() {
        all.push(&["--backend", "c", "--portable-gemm"]);
    }
    all
}

/// Params that are NaN never replace a good model, also when the last loss is
/// finite, and the run does not go on with them for long.
#[test]
fn a_broken_model_is_never_saved() {
    let dir = folder("broken");
    good(&dir, &train("tiny.frugl", "2", &["--save", "a.ck"]));
    let model = std::fs::read(dir.join("a.ck")).unwrap();
    breaks(&dir, "breaks.frugl", 3);
    for backend in backends() {
        for steps in ["3", "1000000"] {
            let args = ["train", "breaks.frugl", "--steps", steps, "--save"];
            let run = |file| bad(&dir, &[&args[..], &[file], backend].concat());
            let err = run("a.ck");
            let at = number(&err, "the params are NaN or infinite after step ");
            assert!((3..=4).contains(&at), "{err}");
            assert!(err.contains("a.ck still has the model from before"));
            assert!(std::fs::read(dir.join("a.ck")).unwrap() == model);
            assert!(run("b.ck").contains("Nothing was saved to b.ck."));
            assert!(!dir.join("b.ck").exists());
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
