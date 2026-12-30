//! `frugl train --detach` and `frugl status` on the command line.

#![cfg(unix)]

use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/tiny/tiny.frugl"
);
const SIGKILL: i32 = 9;
const SIGINT: i32 = 2;

unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-detach-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn frugl(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}

/// `frugl train` of the tiny example in the interpreter, which needs no
/// compiler.
fn train<'a>(steps: &'a str, save: &'a str) -> Vec<&'a str> {
    vec!["train", TINY, "--f32", "--steps", steps, "--save", save]
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// The number after `label` in `text`.
fn number(text: &str, label: &str) -> i32 {
    let (_, rest) = text.split_once(label).expect(text);
    let digits = rest.split(|c: char| !c.is_ascii_digit()).next().unwrap();
    digits.parse().unwrap()
}

/// The lines with the losses of a run.
fn losses(output: &str) -> Vec<&str> {
    let lines = output.lines().skip_while(|l| !l.starts_with("step  loss"));
    lines.take_while(|l| !l.contains(" steps in ")).collect()
}

/// Waits for a line of `frugl status` that starts with `start`.
fn wait_for(dir: &Path, save: &str, start: &str) -> Output {
    let begin = Instant::now();
    loop {
        let out = frugl(dir, &["status", save]);
        if text(&out.stdout).starts_with(start) {
            return out;
        }
        assert!(begin.elapsed() < Duration::from_secs(60), "{out:?}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The run goes on when the process group of its shell is killed, and ends
/// with the losses and the file of a run without the flag.
#[test]
fn a_detached_run_survives_its_shell() {
    let dir = folder("survives");
    let script = format!(
        "'{}' train '{TINY}' --f32 --steps 60 --save a.bin --detach > started; echo > ready; sleep 100",
        env!("CARGO_BIN_EXE_frugl")
    );
    let mut shell = Command::new("sh")
        .args(["-c", &script])
        .current_dir(&dir)
        .stdout(Stdio::null())
        .process_group(0)
        .spawn()
        .unwrap();
    while !dir.join("ready").exists() {
        std::thread::sleep(Duration::from_millis(10));
    }
    // SAFETY: the shell was not waited for, so its number is its own.
    assert_eq!(unsafe { kill(-(shell.id() as i32), SIGKILL) }, 0);
    shell.wait().unwrap();
    let started = std::fs::read_to_string(dir.join("started")).unwrap();
    for line in [
        "status file: a.bin.status\n",
        "all that it prints: a.bin.out\n",
        "check it: frugl status a.bin --wait 60\n",
    ] {
        assert!(started.contains(line), "{started}");
    }
    let out = frugl(&dir, &["status", "a.bin", "--wait", "60"]);
    assert!(out.status.success(), "{out:?}");
    let stdout = text(&out.stdout);
    assert!(stdout.starts_with("done: step 60 of 60, loss "), "{stdout}");
    let next = format!("more text: frugl sample {TINY} --load a.bin --seed 7\n");
    assert!(stdout.ends_with(&next), "{stdout}");

    let plain = frugl(&dir, &train("60", "b.bin"));
    assert!(plain.status.success(), "{plain:?}");
    let detached = std::fs::read_to_string(dir.join("a.bin.out")).unwrap();
    assert_eq!(losses(&detached), losses(&text(&plain.stdout)));
    assert!(losses(&detached).len() > 10, "{detached}");
    let read = |name| std::fs::read(dir.join(name)).unwrap();
    assert!(read("a.bin") == read("b.bin"));
    // A run without the flag has a status too.
    let out = text(&frugl(&dir, &["status", "b.bin"]).stdout);
    assert!(out.starts_with("done: step 60 of 60"), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run is done only once all that it says is in its output. The last line is
/// longer than its pipe holds, so the run cannot end before the test reads it.
#[cfg(target_os = "linux")]
#[test]
fn a_run_is_done_after_its_last_line() {
    use std::io::Read;
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_SETPIPE_SZ: i32 = 1031;

    let dir = folder("last-line");
    // The last line names the program and the model.
    let long = vec!["d".repeat(200); 11].join("/");
    std::fs::create_dir_all(dir.join(&long)).unwrap();
    for name in ["tiny.frugl", "rhymes.txt", "rhymes_val.txt"] {
        let from = Path::new(TINY).with_file_name(name);
        std::fs::copy(from, dir.join(&long).join(name)).unwrap();
    }
    let [program, save] = ["tiny.frugl", "a.bin"].map(|name| format!("{long}/{name}"));
    let (mut output, input) = std::io::pipe().unwrap();
    // SAFETY: the pipe is open.
    let room = unsafe { fcntl(input.as_raw_fd(), F_SETPIPE_SZ, 4096) };
    assert!(room > 0, "{}", std::io::Error::last_os_error());
    let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", &program, "--f32", "--steps", "2", "--save", &save])
        .current_dir(&dir)
        .stdout(input)
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // One byte at a time, so that the test takes nothing of the last line.
    let (mut line, mut byte) = (Vec::new(), [0]);
    while !(line.starts_with(b"saved ") && line.ends_with(b"\n")) {
        if line.ends_with(b"\n") {
            line.clear();
        }
        output.read_exact(&mut byte).unwrap();
        line.push(byte[0]);
    }
    for _ in 0..20 {
        let said = text(&frugl(&dir, &["status", &save]).stdout);
        assert!(said.starts_with("running: "), "{said}");
        std::thread::sleep(Duration::from_millis(100));
    }
    let mut last = String::new();
    output.read_to_string(&mut last).unwrap();
    assert!(last.contains("more text: frugl sample "), "{last}");
    // Pages can be larger than 4 KiB, and then this shows nothing.
    assert!(last.len() > room as usize || room > 4096, "{room}");
    assert!(run.wait().unwrap().success());
    let said = text(&frugl(&dir, &["status", &save]).stdout);
    assert!(said.starts_with("done: step 2 of 2"), "{said}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run that something kills is never shown as running or done, and a run
/// that Ctrl-C ends early is done.
#[test]
fn a_killed_run_died() {
    let dir = folder("killed");
    let mut args = train("1000000", "a.bin");
    args.push("--detach");
    let start = || {
        let out = frugl(&dir, &args);
        assert!(out.status.success(), "{out:?}");
        number(&text(&out.stdout), "training runs in process ")
    };
    let pid = start();
    let out = wait_for(&dir, "a.bin", "running: step ");
    assert!(out.status.success());
    assert!(text(&out.stdout).ends_with("check again: frugl status a.bin --wait 60\n"));

    // Neither kind of run may save to the file of this one.
    for args in [&args[..], &train("5", "a.bin")] {
        let out = frugl(&dir, args);
        assert!(!out.status.success());
        let stderr = text(&out.stderr);
        let error = format!("another run (process {pid}) is saving to a.bin");
        assert!(stderr.contains(&error), "{stderr}");
    }
    assert!(text(&frugl(&dir, &["status", "a.bin"]).stdout).starts_with("running: "));

    // SAFETY: the run goes on, so the number is its own.
    unsafe { kill(pid, SIGKILL) };
    let out = wait_for(&dir, "a.bin", "died: ");
    assert_eq!(out.status.code(), Some(1));
    let stdout = text(&out.stdout);
    assert!(stdout.contains("It did not save a.bin."), "{stdout}");
    let again = format!("run it again: frugl {}\n", args.join(" "));
    assert!(stdout.ends_with(&again), "{stdout}");

    let pid = start();
    // The handler of Ctrl-C is there before the first step.
    while !text(&frugl(&dir, &["status", "a.bin"]).stdout).contains(", loss ") {
        std::thread::sleep(Duration::from_millis(20));
    }
    // SAFETY: as above.
    unsafe { kill(pid, SIGINT) };
    let out = wait_for(&dir, "a.bin", "done: stopped early at step ");
    assert!(out.status.success() && dir.join("a.bin").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run that fails gives the error of a run without the flag: at once if
/// the checks find it, else in `frugl status`.
#[test]
fn a_failed_run_gives_its_error() {
    let dir = folder("failed");
    let mut args = train("1000000", "a.bin");
    args.push("--detach");
    let started = frugl(&dir, &args);
    let pid = number(&text(&started.stdout), "training runs in process ");
    while !text(&frugl(&dir, &["status", "a.bin"]).stdout).contains(", loss ") {
        std::thread::sleep(Duration::from_millis(20));
    }
    // A directory in the place of the file: the run fails when it saves.
    std::fs::create_dir(dir.join("a.bin")).unwrap();
    // SAFETY: the run goes on, so the number is its own.
    unsafe { kill(pid, SIGINT) };
    let out = wait_for(&dir, "a.bin", "failed: step ");
    assert_eq!(out.status.code(), Some(1));
    assert!(text(&out.stderr).starts_with("error: a.bin: "), "{out:?}");

    let bad = std::fs::read_to_string(TINY).unwrap() + "\nlet";
    std::fs::write(dir.join("bad.frugl"), bad).unwrap();
    let missing = std::fs::read_to_string(TINY).unwrap();
    std::fs::write(dir.join("missing.frugl"), missing).unwrap();
    for args in [
        &["train", "none.frugl", "--save", "c.bin"][..],
        &["train", TINY, "--save", "a.bin"],
        &["train", "bad.frugl", "--save", "c.bin"],
        &["train", "missing.frugl", "--save", "c.bin"],
        &["train", TINY, "--save", "c.bin", "--stepz", "3"],
        &["train", TINY, "--save", "c.bin", "--backend", "c", "--f64"],
        &[
            "train", TINY, "--save", "c.bin", "--f32", "--budget", "1KiB",
        ],
    ] {
        let plain = frugl(&dir, args);
        let detached = frugl(&dir, &[args, &["--detach"]].concat());
        assert_eq!(detached.status.code(), Some(1), "{args:?}: {detached:?}");
        // A slow machine also gets a note that the search for a plan still runs.
        let [said, error] = [&detached, &plain]
            .map(|o| text(&o.stderr).replace("searching for a plan that fits 1.00 KiB...\n", ""));
        assert!(said.ends_with(&error), "{detached:?}");
    }
    let out = frugl(&dir, &["train", TINY, "--detach"]);
    assert!(text(&out.stderr).contains("--detach needs --save FILE"));
    let out = frugl(&dir, &["status", "nothing.bin"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(text(&out.stderr).contains("found no run that saves to nothing.bin"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The status of an earlier run does not stand for a run that failed at once,
/// with the flag or without it.
#[test]
fn a_failed_run_hides_the_last_one() {
    let dir = folder("hides");
    std::fs::copy(TINY, dir.join("t.frugl")).unwrap();
    let good = train("5", "a.bin");
    for bad in [
        &["train", TINY, "--save", "a.bin", "--stepz", "3"][..],
        &["train", "none.frugl", "--save", "a.bin"],
        &["train", "t.frugl", "--save", "a.bin"],
    ] {
        for detach in [&[][..], &["--detach"]] {
            assert!(frugl(&dir, &good).status.success());
            let failed = frugl(&dir, &[bad, detach].concat());
            assert_eq!(failed.status.code(), Some(1), "{failed:?}");
            let out = frugl(&dir, &["status", "a.bin"]);
            assert_eq!(out.status.code(), Some(1), "{bad:?}: {out:?}");
            assert!(text(&out.stdout).starts_with("failed: step 0."), "{out:?}");
            assert!(
                text(&failed.stderr).ends_with(&text(&out.stderr)),
                "{out:?}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Who reads a pipe of the shell to its end does not wait for the training,
/// and the printed way to end it early holds from the start.
#[test]
fn a_detached_run_keeps_no_pipe_open() {
    let dir = folder("pipe");
    let script = format!(
        "'{}' train '{TINY}' --f32 --steps 1000000 --save -a.bin --detach 3>&1",
        env!("CARGO_BIN_EXE_frugl")
    );
    let mut shell = Command::new("sh");
    let out = shell.args(["-c", &script]).current_dir(&dir).output();
    let out = text(&out.unwrap().stdout);
    let pid = number(&out, "training runs in process ");
    // A name with a dash is not read as an option.
    assert!(
        out.contains("check it: frugl status ./-a.bin --wait 60\n"),
        "{out}"
    );
    let status = frugl(&dir, &["status", "./-a.bin"]);
    // SAFETY: the run goes on, so the number is its own.
    unsafe { kill(pid, SIGINT) };
    assert!(text(&status.stdout).starts_with("running: "), "{status:?}");
    wait_for(&dir, "./-a.bin", "done: stopped early at step ");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The commands in the status work from another directory, and a run without
/// the flag needs no file next to the one it saves.
#[test]
fn a_status_from_elsewhere_has_commands_that_run() {
    let dir = folder("else where");
    assert!(frugl(&dir, &train("5", "a.bin")).status.success());
    let elsewhere = std::env::temp_dir();
    let save = dir.join("a.bin");
    let out = frugl(&elsewhere, &["status", save.to_str().unwrap()]);
    let out = text(&out.stdout);
    let (_, next) = out.split_once("more text: ").expect(&out);
    let next = next.replace("&& frugl", concat!("&& ", env!("CARGO_BIN_EXE_frugl")));
    assert!(next.starts_with("cd '"), "{next}");
    let mut shell = Command::new("sh");
    let ran = shell.args(["-c", &next]).current_dir(&elsewhere).output();
    assert!(ran.unwrap().status.success(), "{next}");
    let out = frugl(&dir, &train("5", "/dev/null"));
    assert!(text(&out.stdout).contains("\nstep  loss\n"), "{out:?}");
    // In a folder that was moved they go on there.
    let moved = folder("some where").join("else");
    std::fs::rename(&dir, &moved).unwrap();
    let out = text(&frugl(&moved, &["status", "a.bin"]).stdout);
    assert!(out.contains("more text: frugl sample"), "{out}");
    let save = moved.join("a.bin");
    let out = text(&frugl(&elsewhere, &["status", save.to_str().unwrap()]).stdout);
    let cd = format!("more text: cd '{}' && frugl sample", moved.display());
    assert!(out.contains(&cd), "{out}");
    std::fs::remove_dir_all(moved.parent().unwrap()).unwrap();
}

/// A link at the name of a file that a run writes next to its model gives way
/// to it.
#[test]
fn a_run_writes_in_the_folder_of_its_file() {
    let dir = folder("own");
    let (other, to) = (dir.join("other"), dir.join("to"));
    std::fs::write(&other, "other").unwrap();
    std::fs::create_dir(&to).unwrap();
    for name in ["a.bin.status.part", "a.bin.status", "a.bin.out"] {
        std::os::unix::fs::symlink(&other, to.join(name)).unwrap();
    }
    std::os::unix::fs::symlink(dir.join("new"), to.join(".a.bin.lock")).unwrap();
    let mut args = train("5", "to/a.bin");
    args.push("--detach");
    let out = frugl(&dir, &args);
    assert!(out.status.success(), "{out:?}");
    wait_for(&dir, "to/a.bin", "done: step 5 of 5");
    assert_eq!(std::fs::read_to_string(&other).unwrap(), "other");
    assert!(!dir.join("new").exists());
    // So does a second name of a file at that of the lock.
    std::fs::hard_link(&other, to.join(".b.bin.lock")).unwrap();
    let out = frugl(&dir, &train("5", "to/b.bin"));
    assert!(out.status.success(), "{out:?}");
    assert_eq!(std::fs::read_to_string(&other).unwrap(), "other");
    // The status cannot get a new file, so it would go in the old one.
    for second_name in [false, true] {
        let status = to.join("a.bin.status");
        std::fs::remove_file(&status).unwrap();
        match second_name {
            true => std::fs::hard_link(&other, &status).unwrap(),
            false => std::os::unix::fs::symlink(&other, &status).unwrap(),
        }
        let _ = std::fs::create_dir(to.join("a.bin.status.part"));
        let out = frugl(&dir, &train("5", "to/a.bin"));
        assert!(out.status.success(), "{out:?}");
        assert_eq!(std::fs::read_to_string(&other).unwrap(), "other");
        let _ = std::fs::write(&status, "");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
