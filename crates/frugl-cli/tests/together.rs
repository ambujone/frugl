//! `frugl train --host` and `--join`: two processes train one model and write
//! the file that one process writes.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// A folder with the tiny example, whose steps read 4 batches.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let name = format!("frugl-together-{name}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let src = TINY.replace("\n  steps ", "\n  accumulate 4;\n  steps ");
        assert!(src.contains("accumulate 4;"));
        for (file, text) in [
            ("tiny.frugl", &*src),
            ("rhymes.txt", RHYMES),
            ("rhymes_val.txt", VAL),
        ] {
            std::fs::write(dir.join(file), text).unwrap();
        }
        Folder(dir)
    }

    fn train(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.current_dir(&self.0)
            .args(["train", "tiny.frugl", "--backend", "c", "--portable-gemm"])
            .args(["--threads", "1", "--sample", "0", "--no-check"])
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        c
    }

    fn file(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The host, its output and what the other computer joins.
fn host(mut c: Command) -> (Child, BufReader<ChildStdout>, String) {
    let mut child = c.spawn().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    loop {
        let mut line = String::new();
        assert!(out.read_line(&mut line).unwrap() > 0, "the host ended");
        if let Some((_, to)) = line.trim_end().split_once("--join ") {
            // The test needs no network.
            let (at, code) = to.split_once('/').unwrap();
            let (_, port) = at.rsplit_once(':').unwrap();
            return (child, out, format!("127.0.0.1:{port}/{code}"));
        }
    }
}

fn stderr(child: Child) -> (bool, String) {
    let out = child.wait_with_output().unwrap();
    (out.status.success(), String::from_utf8(out.stderr).unwrap())
}

/// Reads `out` up to the line of a step.
fn until_step(out: &mut impl BufRead, step: &str) {
    let mut line = String::new();
    while !line.trim_start().starts_with(step) {
        line.clear();
        assert!(out.read_line(&mut line).unwrap() > 0, "no step {step}");
    }
}

fn drain(out: impl BufRead) {
    out.lines().for_each(|l| drop(l.unwrap()));
}

fn alone(dir: &Folder, args: &[&str]) -> Vec<u8> {
    let out = dir
        .train(&[args, &["--save", "one.ck"]].concat())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    dir.file("one.ck")
}

#[test]
fn two_processes_write_the_file_of_one() {
    if !have_cc() {
        return;
    }
    let (a, b) = (Folder::new("a"), Folder::new("b"));
    let args = ["--steps", "20", "--save", "m.ck"];
    let (first, out, to) = host(a.train(&[&args[..], &["--host"]].concat()));
    let second = b
        .train(&[&args[..], &["--join", &to]].concat())
        .output()
        .unwrap();
    drain(out);
    let (well, e) = stderr(first);
    assert!(well && second.status.success(), "{e}");
    // The speed of this moment chose the parts.
    let parts = e.split_once("with --parts ").unwrap().1;
    let parts = parts.split_whitespace().next().unwrap();
    let one = alone(&a, &["--steps", "20", "--parts", parts]);
    assert!(a.file("m.ck") == one && b.file("m.ck") == one, "{parts}");
}

/// The other computer is killed in the middle of the run. Which one it is
/// makes no difference.
#[test]
fn the_run_goes_on_if_one_is_killed() {
    if !have_cc() {
        return;
    }
    let steps = ["--steps", "1000"];
    let args = [&steps[..], &["--save", "m.ck"]].concat();
    let dir = Folder::new("one");
    let one = alone(&dir, &[&steps[..], &["--parts", "3,1"]].concat());
    for host_dies in [false, true] {
        let (a, b) = (Folder::new("c"), Folder::new("d"));
        let more = ["--host", "--parts", "3,1"];
        let (mut first, mut out, to) = host(a.train(&[&args[..], &more].concat()));
        let mut second = b
            .train(&[&args[..], &["--join", &to]].concat())
            .spawn()
            .unwrap();
        let mut other = BufReader::new(second.stdout.take().unwrap());
        until_step(&mut out, "50 ");
        until_step(&mut other, "50 ");
        let (left, dir) = match host_dies {
            true => {
                first.kill().unwrap();
                first.wait().unwrap();
                drain(other);
                (second, &b)
            }
            false => {
                second.kill().unwrap();
                second.wait().unwrap();
                drain(out);
                (first, &a)
            }
        };
        let (well, e) = stderr(left);
        assert!(well && e.contains("goes on alone from step"), "{e}");
        assert!(dir.file("m.ck") == one, "host dies: {host_dies}");
    }
}

#[test]
fn another_file_ends_both_before_the_first_step() {
    if !have_cc() {
        return;
    }
    let edit = |dir: &Path, file: &str, from: &str, to: &str| {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        std::fs::write(dir.join(file), text.replacen(from, to, 1)).unwrap();
    };
    let cases = [
        ("rhymes.txt", "a", "e", "the data `train`"),
        ("tiny.frugl", "0.9", "0.8", "the program tiny.frugl"),
    ];
    for (file, from, to, want) in cases {
        let (a, b) = (Folder::new("e"), Folder::new("f"));
        edit(&b.0, file, from, to);
        let (first, out, join) = host(a.train(&["--host"]));
        let second = b.train(&["--join", &join]).output().unwrap();
        drain(out);
        let (well, e) = stderr(first);
        let other = String::from_utf8(second.stderr).unwrap();
        assert!(!well && !second.status.success());
        for e in [e, other] {
            assert!(e.contains(want) && e.contains("Copy the files"), "{e}");
        }
    }
}

#[test]
fn options_that_do_not_go_together_say_so() {
    let dir = Folder::new("g");
    let cases = [
        (
            &["--host", "--join", "x"][..],
            "One computer hosts and the other joins",
        ),
        (
            &["--join", "x", "--parts", "1,3"],
            "Give it to the one that hosts",
        ),
        (&["--parts", "2"], "such as --parts 2,2"),
        (
            &["--host", "--detach", "--save", "m.ck"],
            "the code that --host prints",
        ),
        (&["--join", "x"], "--join needs the address and the code"),
    ];
    for (args, want) in cases {
        let out = dir.train(args).output().unwrap();
        let e = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success() && e.contains(want), "{args:?}: {e}");
    }
}
