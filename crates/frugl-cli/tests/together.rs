//! `frugl train --host` and `--join`: two processes train one model and write
//! the file that one process writes.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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
    let to = loop {
        let mut line = String::new();
        assert!(out.read_line(&mut line).unwrap() > 0, "the host ended");
        if let Some((_, to)) = line.trim_end().split_once("--join ") {
            break to.to_string();
        }
    };
    // The test needs no network.
    let (at, code) = to.split_once('/').unwrap();
    let (_, port) = at.rsplit_once(':').unwrap();
    (child, out, format!("127.0.0.1:{port}/{code}"))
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
    // The code is in no file, such as the status of the run.
    let (_, code) = to.split_once('/').unwrap();
    for file in [&a, &b].map(|d| std::fs::read_dir(&d.0).unwrap()) {
        for file in file.map(|f| f.unwrap().path()).filter(|f| f.is_file()) {
            let bytes = std::fs::read(&file).unwrap();
            let holds = bytes.windows(code.len()).any(|w| w == code.as_bytes());
            assert!(!holds, "{}", file.display());
        }
    }
    // The speed of this moment chose the parts.
    let parts = e.split_once("with --parts ").unwrap().1;
    let parts = parts.split_whitespace().next().unwrap();
    let one = alone(&a, &["--steps", "20", "--parts", parts]);
    assert!(a.file("m.ck") == one && b.file("m.ck") == one, "{parts}");
}

/// Two runs of 10 steps, the second from the file of the first, write the file
/// of one run of 20 on one computer.
#[test]
fn a_run_goes_on_from_its_file() {
    if !have_cc() {
        return;
    }
    let (a, b) = (Folder::new("j"), Folder::new("k"));
    for more in [&[][..], &["--load", "m.ck"]] {
        let args = [&["--steps", "10", "--save", "m.ck"][..], more].concat();
        let hosts = [&args[..], &["--host", "--parts", "3,1"]].concat();
        let (first, out, to) = host(a.train(&hosts));
        let joins = [&args[..], &["--join", &to]].concat();
        let second = b.train(&joins).output().unwrap();
        drain(out);
        let (well, e) = stderr(first);
        assert!(well && second.status.success(), "{e}");
    }
    let one = alone(&a, &["--steps", "20", "--parts", "3,1"]);
    assert!(a.file("m.ck") == one && b.file("m.ck") == one);
}

/// The other computer is killed in the middle of the run. Which one it is
/// makes no difference.
#[test]
fn the_run_goes_on_if_one_is_killed() {
    if !have_cc() {
        return;
    }
    let steps = ["--steps", "300"];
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

/// The command that `frugl status` gives for a killed run names the cut that
/// the computers agreed on, so it makes the steps of the long run.
#[test]
fn a_killed_run_goes_on_with_its_parts() {
    if !have_cc() {
        return;
    }
    let (a, b) = (Folder::new("l"), Folder::new("m"));
    let args = ["--steps", "600", "--save", "m.ck", "--save-every", "0.0001"];
    let hosts = [&args[..], &["--host", "--parts", "3,1"]].concat();
    let (mut first, out, to) = host(a.train(&hosts));
    let joins = [&args[..], &["--join", &to]].concat();
    let mut second = b.train(&joins).spawn().unwrap();
    let mut other = BufReader::new(second.stdout.take().unwrap());
    until_step(&mut other, "saved step");
    for child in [&mut second, &mut first] {
        child.kill().unwrap();
        child.wait().unwrap();
    }
    drain(out);
    let frugl = |args: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        let out = c.current_dir(&b.0).args(args).output().unwrap();
        String::from_utf8(out.stdout).unwrap()
    };
    let said = frugl(&["status", "m.ck"]);
    let (_, on) = said.split_once(": frugl train ").expect(&said);
    let on: Vec<&str> = on.lines().next().unwrap().split(' ').collect();
    // To step 600, as the command says.
    frugl(&[&["train"], &on[..]].concat());
    let one = alone(&a, &["--steps", "600", "--parts", "3,1"]);
    assert!(b.file("m.ck") == one, "{said}");
}

/// The way from one computer to the other breaks in the middle of the run.
/// Both see it and both go on.
#[test]
fn both_go_on_if_a_message_is_broken() {
    if !have_cc() {
        return;
    }
    let steps = ["--steps", "300"];
    let args = [&steps[..], &["--save", "m.ck"]].concat();
    let (a, b) = (Folder::new("h"), Folder::new("i"));
    let one = alone(&a, &[&steps[..], &["--parts", "2,2"]].concat());
    let (first, mut out, to) = host(a.train(&[&args[..], &["--host", "--parts", "2,2"]].concat()));
    let (at, code) = to.split_once('/').unwrap();
    let (at, between) = (at.to_string(), TcpListener::bind("127.0.0.1:0").unwrap());
    let to = format!("{}/{code}", between.local_addr().unwrap());
    std::thread::spawn(move || {
        let (mut guest, _) = between.accept().unwrap();
        let mut host = TcpStream::connect(at).unwrap();
        let (mut back, mut to_guest) = (host.try_clone().unwrap(), guest.try_clone().unwrap());
        std::thread::spawn(move || {
            let _ = std::io::copy(&mut back, &mut to_guest);
            let _ = to_guest.shutdown(Shutdown::Write);
        });
        let _ = std::io::copy(&mut (&mut guest).take(1_000_000), &mut host);
        let mut byte = [0];
        guest.read_exact(&mut byte).unwrap();
        host.write_all(&[byte[0] ^ 1]).unwrap();
        let _ = std::io::copy(&mut guest, &mut host);
        let _ = host.shutdown(Shutdown::Write);
    });
    let mut second = b
        .train(&[&args[..], &["--join", &to]].concat())
        .spawn()
        .unwrap();
    let ended = Arc::new(AtomicBool::new(false));
    let end = ended.clone();
    let rest = std::thread::spawn(move || {
        until_step(&mut out, "300 ");
        end.store(true, Ordering::Relaxed);
        drain(out);
    });
    let other = BufReader::new(second.stdout.take().unwrap());
    let other = std::thread::spawn(move || drain(other));
    let mut notes = BufReader::new(second.stderr.take().unwrap());
    let mut note = String::new();
    while !note.contains("goes on alone from step") {
        note.clear();
        assert!(notes.read_line(&mut note).unwrap() > 0, "it said nothing");
    }
    // It does not wait for the end of the first one.
    assert!(!ended.load(Ordering::Relaxed));
    drain(notes);
    assert!(second.wait().unwrap().success());
    rest.join().unwrap();
    other.join().unwrap();
    let (well, e) = stderr(first);
    assert!(well && e.contains("goes on alone from step"), "{e}");
    assert!(e.contains("a message was changed on its way"), "{e}");
    assert!(a.file("m.ck") == one && b.file("m.ck") == one);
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

/// Two budgets can store other activations in bf16, which rounds the results,
/// and other optimizer states in int8, which are no two parts of one run.
#[test]
fn another_budget_is_named() {
    if !have_cc() {
        return;
    }
    let (a, b) = (Folder::new("n"), Folder::new("o"));
    let both = |budget: &str| {
        let args = ["--steps", "2", "--host", "--budget", "950KiB"];
        let (first, out, to) = host(a.train(&args));
        let joins = ["--steps", "2", "--join", &to, "--budget", budget];
        let second = b.train(&joins).output().unwrap();
        drain(out);
        let (well, e) = stderr(first);
        assert_eq!(well, second.status.success(), "{e}");
        (well, e)
    };
    let (well, e) = both("950KiB");
    assert!(well && !e.contains("They round differently"), "{e}");
    let (well, e) = both("800KiB");
    assert!(well && e.contains("They round differently"), "{e}");
    assert!(!e.contains("gives the same model"), "{e}");
    assert!(
        e.contains("this computer has 27 activations in bf16"),
        "{e}"
    );
    assert!(e.contains("the other one 15 activations in bf16"), "{e}");
    let (well, e) = both("750KiB");
    assert!(
        !well && e.contains("another value of --budget or the free memory"),
        "{e}"
    );
    assert!(e.contains("states in int8: 56 and not 0"), "{e}");
}

/// A run that finds no other computer leaves the log that is there. The next
/// one that finds it writes a new log.
#[test]
fn a_log_stays_until_the_run_starts() {
    if !have_cc() {
        return;
    }
    let (a, b) = (Folder::new("r"), Folder::new("s"));
    let old = "a line of the run before\n".repeat(40);
    std::fs::write(b.0.join("log.jsonl"), &old).unwrap();
    let args = ["--steps", "2", "--log", "log.jsonl"];
    let nobody = format!("127.0.0.1:1/{}", "a".repeat(32));
    let joins = |to: &str| {
        let joins = [&args[..], &["--join", to]].concat();
        b.train(&joins).output().unwrap()
    };
    assert!(!joins(&nobody).status.success());
    assert_eq!(b.file("log.jsonl"), old.as_bytes());
    let (first, out, to) = host(a.train(&["--steps", "2", "--host"]));
    let second = joins(&to);
    drain(out);
    let (well, e) = stderr(first);
    assert!(well && second.status.success(), "{e}");
    let log = String::from_utf8(b.file("log.jsonl")).unwrap();
    assert!(
        log.starts_with("{\"step\":") && log.ends_with("}\n"),
        "{log}"
    );
    assert!(!log.contains("before"), "{log}");
}

/// A computer that lacks a file says so before it hosts or joins. The other
/// one still waits and its code still works.
#[test]
fn a_missing_file_does_not_end_the_other() {
    if !have_cc() {
        return;
    }
    let (a, b) = (Folder::new("p"), Folder::new("q"));
    let hide = |dir: &Folder| std::fs::rename(dir.0.join("rhymes.txt"), dir.0.join("away"));
    let back = |dir: &Folder| std::fs::rename(dir.0.join("away"), dir.0.join("rhymes.txt"));
    let steps = ["--steps", "2"];
    let (first, out, to) = host(a.train(&[&steps[..], &["--host"]].concat()));
    let joins = [&steps[..], &["--join", &to]].concat();
    hide(&b).unwrap();
    let second = b.train(&joins).output().unwrap();
    let e = String::from_utf8(second.stderr).unwrap();
    assert!(!second.status.success() && e.contains("rhymes.txt"), "{e}");
    back(&b).unwrap();
    let second = b.train(&joins).output().unwrap();
    drain(out);
    let (well, e) = stderr(first);
    assert!(well && second.status.success(), "{e}");
    // Last, as one that hosts all the same waits for ever.
    hide(&a).unwrap();
    let out = a.train(&[&steps[..], &["--host"]].concat()).output();
    let out = String::from_utf8(out.unwrap().stdout).unwrap();
    assert!(!out.contains("--join"), "{out}");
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
        // Windows has no --detach and says that first.
        if cfg!(windows) && args.contains(&"--detach") {
            continue;
        }
        let out = dir.train(args).output().unwrap();
        let e = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success() && e.contains(want), "{args:?}: {e}");
    }
}
