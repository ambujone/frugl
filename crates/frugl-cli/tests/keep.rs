//! What is left of a run with `--save` after something ends it: the last good
//! save loads and one sentence says what happened and what to type.

#![cfg(unix)]

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use std::io::{BufRead, BufReader, Read};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Output, Stdio};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::time::Duration;
use tools::have_cc;

const SIGHUP: i32 = 1;
const SIGINT: i32 = 2;
const SIGKILL: i32 = 9;
const SIGTERM: i32 = 15;

/// Saves after every step, or as often as the time of a save allows.
const OFTEN: [&str; 2] = ["--save-every", "0.000001"];

unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
    fn signal(sig: i32, handler: usize) -> usize;
}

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
    hear_signals(&mut c);
    c
}

/// Lets signals end the program that `c` starts. The tests may run in the
/// background of a script, which ignores Ctrl-C.
fn hear_signals(c: &mut Command) {
    // SAFETY: `signal` may be called between fork and exec and 0 is its
    // default handler.
    unsafe {
        c.pre_exec(|| {
            for sig in [SIGHUP, SIGINT, SIGTERM] {
                signal(sig, 0);
            }
            Ok(())
        });
    }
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

/// What `frugl status` prints.
fn status(dir: &Path, save: &str) -> String {
    text(&frugl(dir, &["status", save]).stdout)
}

/// The command after `label` in `out`, without `frugl`.
fn command_after<'a>(out: &'a str, label: &str) -> Vec<&'a str> {
    let (_, rest) = out.split_once(label).expect(out);
    let (_, args) = rest.split_once(": frugl ").expect(out);
    args.lines().next().unwrap().split(' ').collect()
}

/// Starts a run and waits until it prints a line with `sign`. The rest of
/// what it prints comes from the reader. Keep that while the run has to go on.
/// Without it nobody reads the run, which saves and ends at its next line.
fn start(dir: &Path, args: &[&str], sign: &str) -> (Child, BufReader<ChildStdout>) {
    start_command(command(dir, args), sign)
}

fn start_command(mut c: Command, sign: &str) -> (Child, BufReader<ChildStdout>) {
    c.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = c.spawn().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    while !line.contains(sign) {
        line.clear();
        if out.read_line(&mut line).unwrap() == 0 {
            panic!("{:?}", child.wait_with_output());
        }
    }
    (child, out)
}

fn send(child: &Child, sig: i32) {
    // SAFETY: the child was not waited for, so its number is its own.
    unsafe { kill(child.id() as i32, sig) };
}

/// Kills `child` after a minute if the result still lives. Then its output
/// ends, so a test that waits for a line fails and does not hang.
fn at_most_a_minute(child: &Child) -> Sender<()> {
    let pid = child.id() as i32;
    let (alive, ended) = channel();
    std::thread::spawn(move || {
        let end = ended.recv_timeout(Duration::from_secs(60));
        if end == Err(RecvTimeoutError::Timeout) {
            // SAFETY: `kill` is the C library's.
            unsafe { kill(pid, SIGKILL) };
        }
    });
    alive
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
        // A save on the way is the last good model.
        breaks(&dir, "late.frugl", 9);
        let args = ["train", "late.frugl", "--steps", "20", "--save", "c.ck"];
        let err = bad(&dir, &[&args[..], &OFTEN, backend].concat());
        let step = number(&err, " c.ck has step ");
        assert!((1..9).contains(&step), "{err}");
        let out = status(&dir, "c.ck");
        assert!(out.contains(&format!(" c.ck has step {step}.")), "{out}");
        let on = format!("after a fix go on from step {step}: frugl train late.frugl ");
        assert!(out.contains(&on), "{out}");
        good(&dir, &train("tiny.frugl", "1", &["--load", "c.ck"]));
        std::fs::remove_file(dir.join("c.ck")).unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A place that no model can go to is refused before the run, and so is a
/// file that is not a model.
#[test]
fn a_wrong_place_is_refused_at_once() {
    let dir = folder("wrong");
    let run = |save| train("tiny.frugl", "2", &["--save", save]);
    std::fs::write(dir.join("notes.txt"), "my notes").unwrap();
    let reads = "error: --save tiny.frugl would replace a file that this command reads, ";
    let other = "error: notes.txt is there already and is not a model, ";
    for (name, want) in [("tiny.frugl", reads), ("notes.txt", other)] {
        let before = std::fs::read(dir.join(name)).unwrap();
        let err = bad(&dir, &run(name));
        assert!(err.starts_with(want), "{err}");
        assert!(std::fs::read(dir.join(name)).unwrap() == before);
        assert!(!dir.join(format!("{name}.status")).exists());
    }
    std::fs::create_dir(dir.join("models")).unwrap();
    let want = "error: --save models is a folder. Name a file in it, such as --save models/NAME\n";
    assert_eq!(bad(&dir, &run("models")), want);
    let err = bad(&dir, &run("tiny.frugl/a.ck"));
    assert!(
        err.starts_with("error: cannot write to the folder of --save tiny.frugl/a.ck: "),
        "{err}"
    );
    // An empty file and the files of older runs are fine.
    std::fs::write(dir.join("a.ck"), "").unwrap();
    for name in ["a.ck", "a.ck", "a.safetensors", "a.safetensors"] {
        good(&dir, &run(name));
    }
    // A pipe gets the model and stays a pipe.
    let pipe = dir.join("pipe");
    let made = Command::new("mkfifo").arg(&pipe).status().unwrap();
    assert!(made.success());
    let from = pipe.clone();
    let reader = std::thread::spawn(move || std::fs::read(from).unwrap());
    good(&dir, &run("pipe"));
    assert!(reader.join().unwrap() == std::fs::read(dir.join("a.ck")).unwrap());
    assert!(!pipe.metadata().unwrap().is_file());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `kill`, a closed terminal and the end of the program that reads the output
/// do not lose what a run learned.
#[test]
fn a_run_saves_when_it_is_told_to_end() {
    let dir = folder("told");
    let args = train("tiny.frugl", "1000000", &["--save", "a.ck"]);
    for sig in [SIGTERM, SIGHUP] {
        let (child, mut out) = start(&dir, &args, "   1  ");
        send(&child, sig);
        // The shell and the system each send one when a terminal closes and
        // `timeout` sends two.
        std::thread::sleep(Duration::from_millis(1));
        send(&child, sig);
        let mut rest = String::new();
        out.read_to_string(&mut rest).unwrap();
        let ended = child.wait_with_output().unwrap();
        assert!(ended.status.success(), "{sig}: {ended:?}");
        let step = number(&rest, "saved step ");
        let on = format!(
            "go on: frugl train tiny.frugl --f32 --sample 0 --save a.ck --load a.ck --steps {}\n",
            1_000_000 - step
        );
        assert!(rest.contains(&on), "{rest}");
        assert!(status(&dir, "a.ck").contains(&on));
        let step = step.to_string();
        good(&dir, &train("tiny.frugl", &step, &["--save", "whole.ck"]));
        let read = |name| std::fs::read(dir.join(name)).unwrap();
        assert!(read("a.ck") == read("whole.ck"));
        std::fs::remove_file(dir.join("a.ck")).unwrap();
    }
    // The run sees that nobody reads its output at the next line it prints.
    let (mut child, out) = start(&dir, &[&args[..], &OFTEN].concat(), "   1  ");
    drop(out);
    drop(child.stderr.take());
    assert!(child.wait().unwrap().success());
    good(&dir, &train("tiny.frugl", "1", &["--load", "a.ck"]));
    std::fs::remove_dir_all(&dir).unwrap();
}

fn losses(output: &str) -> Vec<&str> {
    let lines = output.lines().skip_while(|l| !l.starts_with("step  loss"));
    let losses = lines.take_while(|l| !l.contains(" steps in "));
    losses.filter(|l| !l.starts_with("saved ")).collect()
}

/// A run that saves on its way trains as one that saves only at its end.
#[test]
fn saves_on_the_way_change_nothing() {
    let dir = folder("same");
    for backend in backends() {
        for name in ["a.ck", "a.safetensors"] {
            let run = |more: &[&str]| {
                let args = ["train", "tiny.frugl", "--steps", "9", "--save", name];
                let out = good(&dir, &[&args[..], backend, more].concat());
                (out, std::fs::read(dir.join(name)).unwrap())
            };
            let (whole, want) = run(&[]);
            let (often, got) = run(&OFTEN);
            assert!(often.contains(" and saves again as it goes on"), "{often}");
            assert!(!whole.contains(" and saves again as it goes on"), "{whole}");
            assert_eq!(losses(&whole), losses(&often));
            assert!(want == got, "{name} with {backend:?}");
        }
    }
    let err = bad(&dir, &train("tiny.frugl", "2", &["--save-every", "5"]));
    assert_eq!(err, "error: --save-every needs --save FILE\n");
    for wrong in ["0", "-1", "x", "inf", "nan"] {
        let more = ["--save", "a.ck", "--save-every", wrong];
        let err = bad(&dir, &train("tiny.frugl", "2", &more));
        assert!(err.contains("needs a number of minutes"), "{err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A few steps do not pay for compiling a step for short lines and more do.
/// The program says how many a run has, so each part of it takes the same steps
/// as the whole, which a BLAS and a GPU round in another way than the others.
#[test]
fn every_part_of_a_run_takes_the_steps_of_the_whole() {
    if !have_cc() {
        return;
    }
    let dir = folder("whole");
    // The step for short lines pays later on macOS (see `compile_flops`).
    let width = if cfg!(target_os = "macos") { 512 } else { 144 };
    let program = "const V = 64; const B = 64; const T = 64; const C = WIDTH;
model M {
  param wte:  f32[V, C] = normal(0.5);
  param up:   f32[C, C] = normal(0.05);
  param head: f32[V, C] = normal(0.05);
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train wide {
  model     M;
  data      train = lines(\"lines.txt\", B, T, answer_after = \" > \");
  loss      mean(cross_entropy(tanh(model.wte[batch.idx] @ model.up.T) @ model.head.T, batch.tgt));
  optimizer SGD(lr = 0.1);
  steps     10;
}
";
    let program = program.replace("WIDTH", &width.to_string());
    std::fs::write(dir.join("wide.frugl"), &program).unwrap();
    let few = program.replace("steps     10;", "steps     4;");
    std::fs::write(dir.join("few.frugl"), few).unwrap();
    let line = |i: usize| match i % 8 {
        0 => format!("{} > x\n", "ab".repeat(25)),
        n => format!("{} > y\n", "ba".repeat(n)),
    };
    let lines: String = (0..128).map(line).collect();
    std::fs::write(dir.join("lines.txt"), lines).unwrap();
    let run = |program, steps, save, more: &[&str]| {
        let args = ["train", program, "--backend", "c", "--portable-gemm"];
        let rest = ["--sample", "0", "--steps", steps, "--save", save];
        good(&dir, &[&args[..], &rest, more].concat()).contains(" and is padded to ")
    };
    assert!(!run("few.frugl", "4", "few.ck", &[]));
    let wide = |steps, save, more: &[&str]| run("wide.frugl", steps, save, more);
    assert!(wide("10", "whole.ck", &[]) && wide("4", "a.ck", &[]));
    assert!(wide("6", "a.ck", &["--load", "a.ck"]));
    let read = |name| std::fs::read(dir.join(name)).unwrap();
    assert!(read("a.ck") == read("whole.ck"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `kill -9` at any time, also in the middle of a save, leaves a save that
/// loads. The command of `frugl status` goes on from it and ends with the
/// model of a run that nothing ended.
#[test]
fn a_killed_run_goes_on_from_its_last_save() {
    let dir = folder("killed");
    let whole = |name| train("tiny.frugl", "30", &["--save", name, "--log", "a.log"]);
    good(&dir, &whole("whole.ck"));
    let whole_ck = std::fs::read(dir.join("whole.ck")).unwrap();
    let mut killed = 0;
    // Two of the runs are killed while they write the next save.
    for (wait, half) in [(0, false), (7, true), (19, false), (0, true)] {
        let args = [&whole("a.ck")[..], &OFTEN].concat();
        let (mut child, _lines) = start(&dir, &args, "saved step");
        std::thread::sleep(Duration::from_millis(wait));
        let tmp = dir.join(format!("a.ck.tmp-{}", child.id()));
        while half && !tmp.exists() && child.try_wait().unwrap().is_none() {}
        send(&child, SIGKILL);
        // The run may have come to its end.
        if child.wait().unwrap().success() {
            continue;
        }
        let out = status(&dir, "a.ck");
        assert!(out.starts_with("died: "), "{out}");
        if out.contains("that was its last step, so the model is trained") {
            continue;
        }
        killed += 1;
        let log = std::fs::read(dir.join("a.log")).unwrap();
        // The page for coding agents names the same words.
        let page = include_str!("../../../docs/skills/frugl/SKILL.md");
        let died = page.lines().find(|l| l.starts_with("| `died`")).unwrap();
        assert!(died.contains("`go on from step`"), "{died}");
        let again = command_after(&out, "\ngo on from step ");
        assert!(again.contains(&"a-2.log"), "{out}");
        good(&dir, &again);
        assert!(std::fs::read(dir.join("a.ck")).unwrap() == whole_ck);
        assert!(std::fs::read(dir.join("a.log")).unwrap() == log);
        std::fs::remove_file(dir.join("a-2.log")).unwrap();
        std::fs::remove_file(dir.join("a.ck")).unwrap();
    }
    assert!(killed > 0);
    // What a killed run left of a save goes away and other files stay.
    for name in ["a.ck.tmp-12", "a.ck.tmp-x", "b.ck.tmp-12"] {
        std::fs::write(dir.join(name), "half").unwrap();
    }
    good(&dir, &train("tiny.frugl", "1", &["--save", "a.ck"]));
    let there = |name: &str| dir.join(name).exists();
    assert!(!there("a.ck.tmp-12") && there("a.ck.tmp-x") && there("b.ck.tmp-12"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A kill can come after a save and before the status that tells of it. Then
/// `frugl status` still finds the save: a checkpoint, the last one of a run
/// that replaces an older model and a file with only the params.
#[test]
fn a_save_that_the_status_does_not_know_is_found() {
    let dir = folder("unknown");
    let forget = |name: &str| {
        let path = dir.join(format!("{name}.status"));
        let text = std::fs::read_to_string(&path).unwrap();
        let text = text.replace("\"state\": \"done\"", "\"state\": \"running\"");
        assert!(text.contains("\"saved\": true"), "{text}");
        std::fs::write(&path, text.replace("\"saved\": true", "\"saved\": false")).unwrap();
        status(&dir, name)
    };
    for (name, again) in [("a.ck", false), ("a.ck", true)] {
        good(&dir, &train("tiny.frugl", "4", &["--save", name]));
        let out = forget(name);
        assert!(out.contains("a.ck has step 4."), "{again} {out}");
        assert!(out.contains("so the model is trained"), "{again} {out}");
    }
    good(
        &dir,
        &train("tiny.frugl", "4", &["--save", "a.safetensors"]),
    );
    let out = forget("a.safetensors");
    assert!(
        out.contains("It had saved a.safetensors before that."),
        "{out}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A typo in the command that goes on with a run does not take the advice how
/// to go on away.
#[test]
fn a_typo_keeps_the_way_to_go_on() {
    let dir = folder("typo");
    let ends_early = || {
        let args = train("tiny.frugl", "1000000", &["--save", "a.ck"]);
        let (child, mut out) = start(&dir, &args, "   1  ");
        send(&child, SIGTERM);
        out.read_to_string(&mut String::new()).unwrap();
        assert!(child.wait_with_output().unwrap().status.success());
    };
    ends_early();
    let on = |out: &str| command_after(out, "go on").join(" ");
    let want = on(&status(&dir, "a.ck"));
    let typo = |from: &str, to: &str| want.replace(from, to);
    let detached = format!("{want} --data none.txt --detach");
    for wrong in [
        // Found before the run has a status and after it.
        typo("--steps", "--stepz"),
        typo("--load a.ck", "--load b.ck"),
        detached,
    ] {
        bad(&dir, &wrong.split(' ').collect::<Vec<_>>());
        let out = status(&dir, "a.ck");
        assert!(
            out.starts_with("failed: step 0 of 1000000. a.ck has step "),
            "{out}"
        );
        assert_eq!(on(&out), want, "{out}");
    }
    // The command holds for the folder of the run that it goes on with.
    std::fs::remove_file(dir.join("a.ck.status")).unwrap();
    ends_early();
    let save = dir.join("a.ck");
    let args = ["train", "none.frugl", "--save", save.to_str().unwrap()];
    bad(&std::env::temp_dir(), &args);
    let out = status(&std::env::temp_dir(), save.to_str().unwrap());
    let there = format!(
        "cd {} && frugl train ",
        dir.canonicalize().unwrap().display()
    );
    assert!(out.contains(&there), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The model of another run in the file is still there after a run that did
/// not come to its end or has fewer steps. Another one replaces it, as does
/// one that goes on from it.
#[test]
fn an_older_model_is_put_aside() {
    let dir = folder("older");
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    let there = |name: &str| dir.join(name).exists();
    good(&dir, &train("tiny.frugl", "4", &["--save", "a.ck"]));
    let old = read("a.ck");
    let on = [&["--save", "a.ck", "--load", "./a.ck"], &OFTEN[..]].concat();
    good(&dir, &train("tiny.frugl", "4", &on));
    good(&dir, &train("tiny.frugl", "8", &["--save", "a.ck"]));
    assert!(!there("a-2.ck"));
    // Without --load it starts again, so the 8 steps get another name.
    let longer = read("a.ck");
    good(&dir, &train("tiny.frugl", "4", &["--save", "a.ck"]));
    assert!(read("a.ck") == old && read("a-2.ck") == longer);
    std::fs::remove_file(dir.join("a-2.ck")).unwrap();

    // A file with only what trained says its steps too.
    let learned = |steps| {
        good(
            &dir,
            &train("tiny.frugl", steps, &["--save", "b.safetensors"]),
        )
    };
    learned("4");
    learned("8");
    assert!(!there("b-2.safetensors"));
    let longer = read("b.safetensors");
    learned("4");
    assert!(read("b-2.safetensors") == longer && read("b.safetensors") != longer);
    // One that does not say them, such as that of another tool, stays too.
    let step = b"\"frugl.step\"";
    let at = longer.windows(step.len()).position(|w| w == step).unwrap();
    let mut other = longer;
    other[at + 1..][..5].copy_from_slice(b"other");
    std::fs::write(dir.join("b.safetensors"), &other).unwrap();
    learned("8");
    assert!(read("b-3.safetensors") == other);

    // Killed before its first save. The model in the file is not its own.
    // With another seed, since at step 4 the older run had the same model.
    let long = |file| train("tiny.frugl", "1000000", &["--save", file, "--seed", "1"]);
    let (mut child, _lines) = start(&dir, &long("a.ck"), "   1  ");
    send(&child, SIGKILL);
    child.wait().unwrap();
    let out = status(&dir, "a.ck");
    assert!(read("a.ck") == old && out.contains("It did not save a.ck."));
    assert!(out.contains("\nrun it again: frugl train "), "{out}");

    // Another run has the name `a-2.ck` and did not save yet.
    let (mut other, _lines) = start(&dir, &long("a-2.ck"), "   1  ");
    let (mut child, _lines) = start(&dir, &[&long("a.ck")[..], &OFTEN].concat(), "saved step");
    for child in [&mut child, &mut other] {
        send(child, SIGKILL);
        child.wait().unwrap();
    }
    assert!(!there("a-2.ck") && read("a-3.ck") == old && read("a.ck") != old);
    assert!(status(&dir, "a.ck").contains("\ngo on from step "));

    let (child, mut out) = start(&dir, &long("a-3.ck"), "   1  ");
    send(&child, SIGINT);
    out.read_to_string(&mut String::new()).unwrap();
    let ended = child.wait_with_output().unwrap();
    let note = "note: the model that was in a-3.ck is now in a-3-2.ck\n";
    assert!(text(&ended.stderr).contains(note), "{ended:?}");
    assert!(read("a-3.ck") != old && read("a-3-2.ck") == old);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl` with `args`, which can write no file larger than 10 KiB.
fn on_a_full_disk(dir: &Path, args: &[&str]) -> Command {
    let limit = "ulimit -f 20; exec \"$0\" \"$@\"";
    let mut c = command(dir, args);
    let program = c.get_program().to_owned();
    let args: Vec<_> = c.get_args().map(|a| a.to_owned()).collect();
    c = Command::new("sh");
    c.args(["-c", limit]).arg(program).args(args);
    c.current_dir(dir);
    hear_signals(&mut c);
    c.stdout(Stdio::null()).stderr(Stdio::piped());
    c
}

/// A run that has no room for a new status file writes over the one of the
/// run before, which would say that it is done.
#[test]
fn the_status_of_an_older_run_does_not_stay() {
    let dir = folder("full-status");
    good(&dir, &train("tiny.frugl", "4", &["--save", "a.ck"]));
    assert!(status(&dir, "a.ck").starts_with("done: "));
    // A folder has the name of the temporary file, so that cannot be written.
    std::fs::create_dir(dir.join("a.ck.status.part")).unwrap();
    let args = train("tiny.frugl", "1000000", &["--save", "a.ck"]);
    let (mut child, _lines) = start(&dir, &args, "   1  ");
    let out = status(&dir, "a.ck");
    send(&child, SIGKILL);
    child.wait().unwrap();
    assert!(out.starts_with("running"), "{out}");
    let out = status(&dir, "a.ck");
    assert!(out.starts_with("died: "), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The model of another run in the file is not what a run learned that could
/// not save, so `frugl status` does not go on from it.
#[test]
fn an_older_model_is_not_the_progress_of_a_run() {
    let dir = folder("progress");
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    good(&dir, &train("tiny.frugl", "4", &["--save", "a.ck"]));
    let old = read("a.ck");
    assert!(old.len() > 10 << 10);
    let own = |state: &str| {
        let out = status(&dir, "a.ck");
        assert!(out.starts_with(state), "{out}");
        assert!(out.contains(" It did not save a.ck."), "{out}");
        assert!(out.contains("run it again: frugl train "), "{out}");
        assert!(!out.contains("go on from step"), "{out}");
        assert!(read("a.ck") == old);
    };
    // The params are NaN after each save failed.
    breaks(&dir, "late.frugl", 9);
    let args = [&["--save", "a.ck"], &OFTEN[..]].concat();
    let out = on_a_full_disk(&dir, &train("late.frugl", "20", &args)).output();
    let err = text(&out.unwrap().stderr);
    assert!(
        err.contains("a.ck: ") && err.contains(" is not saved"),
        "{err}"
    );
    assert!(
        err.contains("a.ck still has the model from before"),
        "{err}"
    );
    own("failed: ");
    // Killed while it waits for room.
    let mut child = on_a_full_disk(&dir, &train("tiny.frugl", "1000000", &args));
    let mut child = child.spawn().unwrap();
    let mut err = BufReader::new(child.stderr.take().unwrap()).lines();
    assert!(err.any(|l| l.unwrap().contains(" is not saved")));
    send(&child, SIGTERM);
    assert!(err.any(|l| l.unwrap().contains("only in memory now")));
    send(&child, SIGKILL);
    child.wait().unwrap();
    own("died: ");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run that waits for room at its end goes away with `kill`, with its
/// terminal and with the program that reads its errors.
#[test]
fn a_wait_for_room_can_end() {
    use std::os::unix::process::ExitStatusExt;
    let dir = folder("wait");
    let args = train(
        "tiny.frugl",
        "1000000",
        &["--save", "a.ck", "--log", "a.log"],
    );
    let trains = |c: &mut Command| {
        let _ = std::fs::remove_file(dir.join("a.log"));
        let mut child = c.spawn().unwrap();
        let limit = at_most_a_minute(&child);
        while std::fs::read(dir.join("a.log")).map_or(0, |l| l.len()) == 0 {
            assert!(child.try_wait().unwrap().is_none());
            std::thread::sleep(Duration::from_millis(5));
        }
        (child, limit)
    };
    // The end of a process that has to end soon.
    let end = |mut child: Child| {
        let start = std::time::Instant::now();
        loop {
            if let Some(end) = child.try_wait().unwrap() {
                return end;
            }
            if start.elapsed() > Duration::from_secs(30) {
                child.kill().unwrap();
                panic!("the run still waits");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    };
    for sig in [SIGTERM, SIGHUP] {
        let (mut child, _limit) = trains(&mut on_a_full_disk(&dir, &args));
        let mut err = BufReader::new(child.stderr.take().unwrap()).lines();
        send(&child, sig);
        let line = err.find(|l| l.as_ref().unwrap().contains("only in memory now"));
        let kill = format!(" or `kill {}` gives it up", child.id());
        assert!(line.unwrap().unwrap().ends_with(&kill));
        send(&child, sig);
        assert_eq!(end(child).signal(), Some(sig));
    }
    // A run that ended by itself and got one Ctrl-C while it waited.
    let short = train("tiny.frugl", "2", &["--save", "a.ck", "--log", "a.log"]);
    let (mut child, _limit) = trains(&mut on_a_full_disk(&dir, &short));
    let mut err = BufReader::new(child.stderr.take().unwrap()).lines();
    assert!(err.any(|l| l.unwrap().contains("only in memory now")));
    send(&child, SIGINT);
    assert!(err.any(|l| l.unwrap().contains("Ctrl-C again quits")));
    send(&child, SIGTERM);
    assert_eq!(end(child).signal(), Some(SIGTERM));
    // Nobody reads the errors, from before the end or from the wait on.
    for waits in [false, true] {
        let (mut child, _limit) = trains(&mut on_a_full_disk(&dir, &args));
        let mut err = BufReader::new(child.stderr.take().unwrap()).lines();
        if waits {
            send(&child, SIGTERM);
            assert!(err.any(|l| l.unwrap().contains("only in memory now")));
        }
        drop(err);
        send(&child, if waits { 0 } else { SIGTERM });
        assert_eq!(end(child).code(), Some(1));
        let out = text(&frugl(&dir, &["status", "a.ck"]).stderr);
        assert!(out.starts_with("error: a.ck: "), "{out}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run that saves through a symbolic link keeps the older model that the
/// link leads to and cleans up next to that file.
#[test]
fn an_older_model_behind_a_link_is_put_aside() {
    let dir = folder("linked");
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    std::fs::create_dir(dir.join("disk")).unwrap();
    std::os::unix::fs::symlink("disk/m.ck", dir.join("a.ck")).unwrap();
    good(&dir, &train("tiny.frugl", "4", &["--save", "a.ck"]));
    let old = read("disk/m.ck");
    std::fs::write(dir.join("disk/m.ck.tmp-12"), "half").unwrap();
    // With another seed, since at step 4 the older run had the same model.
    let args = ["--save", "a.ck", "--seed", "1"];
    let args = train("tiny.frugl", "1000000", &args);
    let (mut child, _lines) = start(&dir, &[&args[..], &OFTEN].concat(), "saved step");
    send(&child, SIGKILL);
    child.wait().unwrap();
    assert!(read("disk/m-2.ck") == old && read("disk/m.ck") != old);
    assert!(dir.join("a.ck").is_symlink() && !dir.join("a-2.ck").exists());
    assert!(!dir.join("disk/m.ck.tmp-12").exists());
    assert!(status(&dir, "a.ck").contains("\ngo on from step "));

    // The folder behind the link went away and something is in its place. The
    // run keeps its only copy until the model can go there again.
    let (mut child, _lines) = start(&dir, &args, "   1  ");
    std::fs::remove_dir_all(dir.join("disk")).unwrap();
    std::fs::write(dir.join("disk"), "").unwrap();
    send(&child, SIGTERM);
    let err = BufReader::new(child.stderr.take().unwrap());
    let waits = |l: &std::io::Result<String>| l.as_ref().unwrap().contains("only in memory now");
    assert!(err.lines().any(|l| waits(&l)));
    std::fs::remove_file(dir.join("disk")).unwrap();
    assert!(child.wait().unwrap().success());
    good(&dir, &train("tiny.frugl", "1", &["--load", "a.ck"]));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The folder of a run went away and something else is in its place, as when
/// a disk is full. The run keeps the model until it can be saved.
#[test]
fn a_model_without_a_place_waits_for_one() {
    let dir = folder("place");
    let out = dir.join("out");
    let long = train("tiny.frugl", "1000000", &["--save", "out/a.ck"]);
    let same = |step: u64| {
        let step = step.to_string();
        good(&dir, &train("tiny.frugl", &step, &["--save", "whole.ck"]));
        std::fs::read(dir.join("whole.ck")).unwrap() == std::fs::read(out.join("a.ck")).unwrap()
    };
    for blocked in [false, true] {
        let (mut child, mut lines) = start(&dir, &long, "   1  ");
        std::fs::remove_dir_all(&out).unwrap();
        if blocked {
            std::fs::write(&out, "").unwrap();
        }
        send(&child, SIGTERM);
        if blocked {
            let mut err = BufReader::new(child.stderr.take().unwrap());
            let mut line = String::new();
            while !line.contains("only in memory now") {
                line.clear();
                assert!(err.read_line(&mut line).unwrap() > 0);
            }
            assert!(line.starts_with("warning: out/a.ck: "), "{line}");
            std::fs::remove_file(&out).unwrap();
            drop(err);
        }
        let mut rest = String::new();
        lines.read_to_string(&mut rest).unwrap();
        assert!(child.wait().unwrap().success());
        assert!(same(number(&rest, "saved step ")));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Somebody moves the folder of a run away and starts another run with the
/// same names. Whichever ends last, both models are there at the end.
#[test]
fn a_run_keeps_the_model_in_a_new_folder_with_its_name() {
    let dir = folder("moved");
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    for often in [&[][..], &OFTEN] {
        let long = train("tiny.frugl", "1000000", &["--save", "out/a.ck"]);
        let (child, mut lines) = start(&dir, &[&long[..], often].concat(), "   1  ");
        std::fs::rename(dir.join("out"), dir.join("moved")).unwrap();
        let other = train("tiny.frugl", "3", &["--save", "out/a.ck", "--seed", "5"]);
        // The first run may have made the folder again before the other one.
        let place = frugl(&dir, &other);
        if place.status.success() {
            good(
                &dir,
                &[&other[..6], &["3", "--save", "whole.ck", "--seed", "5"]].concat(),
            );
            let there = ["out/a.ck", "out/a-2.ck"].map(|f| dir.join(f));
            assert!((there.iter()).any(|f| std::fs::read(f).is_ok_and(|m| m == read("whole.ck"))));
        } else {
            assert!(text(&place.stderr).contains("another run (process "));
        }
        send(&child, SIGTERM);
        lines.read_to_string(&mut String::new()).unwrap();
        let ended = child.wait_with_output().unwrap();
        assert!(ended.status.success(), "{ended:?}");
        if place.status.success() {
            assert!(read("out/a-2.ck") == read("whole.ck"));
            let note = "note: the model that was in out/a.ck is now in out/a-2.ck\n";
            assert!(text(&ended.stderr).contains(note), "{ended:?}");
        }
        assert!(status(&dir, "out/a.ck").starts_with("done: stopped early at step "));
        std::fs::remove_dir_all(dir.join("out")).unwrap();
        std::fs::remove_dir_all(dir.join("moved")).unwrap();
    }
    // One that comes to its end does not write over the other model either.
    let (mut child, mut lines) = start(
        &dir,
        &train("tiny.frugl", "300", &["--save", "out/a.ck"]),
        "   1  ",
    );
    std::fs::rename(dir.join("out"), dir.join("moved")).unwrap();
    std::fs::create_dir(dir.join("out")).unwrap();
    std::fs::copy(dir.join("whole.ck"), dir.join("out/a.ck")).unwrap();
    lines.read_to_string(&mut String::new()).unwrap();
    assert!(child.wait().unwrap().success());
    assert!(read("out/a-2.ck") == read("whole.ck") && read("out/a.ck") != read("whole.ck"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run that may not save because another one does leaves the status of that
/// one as it is, also if it ends a moment later.
#[test]
fn a_refused_run_leaves_the_status_of_the_other() {
    unsafe extern "C" {
        fn flock(fd: i32, op: i32) -> i32;
    }
    const LOCK_EX: i32 = 2;
    use std::os::fd::AsRawFd;
    let dir = folder("refused");
    let args = train("tiny.frugl", "3", &["--save", "a.ck"]);
    good(&dir, &args);
    let lock = std::fs::File::open(dir.join(".a.ck.lock")).unwrap();
    // SAFETY: `flock` is the C library's and the file is open.
    assert_eq!(unsafe { flock(lock.as_raw_fd(), LOCK_EX) }, 0);
    let mut second = command(&dir, &args);
    let second = second.stdout(Stdio::null()).stderr(Stdio::piped()).spawn();
    // It tries for 0.75 seconds.
    std::thread::sleep(Duration::from_millis(1100));
    drop(lock);
    let out = second.unwrap().wait_with_output().unwrap();
    // On a slow computer it may have come after the lock.
    if !out.status.success() {
        assert!(text(&out.stderr).contains("is saving to a.ck"), "{out:?}");
    }
    assert!(status(&dir, "a.ck").starts_with("done: step 3 of 3"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Makes `dir/faults.so`, which gives a program that loads it the faults of
/// some file systems, those of the `files` in `dir` that are there.
#[cfg(target_os = "linux")]
fn faults(dir: &Path, files: &[&str]) {
    let code = r#"#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
static int on(const char *name) { return access(name, F_OK) == 0; }
int ftruncate64(int file, off64_t size) { return raise(SIGKILL); }
int rename(const char *from, const char *to) {
  char old[4096];
  snprintf(old, sizeof old, "%s.old", from);
  if (on("kill") && on(old)) raise(SIGKILL);
  if (on("norename") && on(to)) { errno = EPERM; return -1; }
  if (on("mounted") && (!strcmp(from, "tiny.frugl") || !strcmp(to, "tiny.frugl"))) {
    errno = EBUSY;
    return -1;
  }
  int (*real)(const char *, const char *) = dlsym(RTLD_NEXT, "rename");
  return real(from, to);
}
int open64(const char *path, int flags, ...) {
  va_list more;
  va_start(more, flags);
  int mode = flags & O_CREAT ? va_arg(more, int) : 0;
  va_end(more);
  int (*real)(const char *, int, ...) = dlsym(RTLD_NEXT, "open64");
  int file = real(path, flags, mode);
  if (on("slow") && flags & O_EXCL && strstr(path, ".tmp-")) usleep(300000);
  return file;
}
int flock(int file, int op) {
  if (on("nolocks")) { errno = ENOLCK; return -1; }
  int (*real)(int, int) = dlsym(RTLD_NEXT, "flock");
  return real(file, op);
}
int statx(int at, const char *path, int flags, unsigned mask, struct statx *s) {
  int (*real)(int, const char *, int, unsigned, struct statx *) = dlsym(RTLD_NEXT, "statx");
  int done = real(at, path, flags, mask, s);
  if (path && strstr(path, ".lock") && on("inode")) s->stx_ino++;
  return done;
}
"#;
    std::fs::write(dir.join("faults.c"), code).unwrap();
    let cc = Command::new(frugl_codegen_c::CC)
        .args(["-shared", "-fPIC", "-o", "faults.so", "faults.c", "-ldl"])
        .current_dir(dir)
        .status();
    assert!(cc.unwrap().success());
    for file in files {
        std::fs::write(dir.join(file), "").unwrap();
    }
}

/// A command that loads what [`faults`] made.
#[cfg(target_os = "linux")]
fn faulty(dir: &Path, args: &[&str]) -> Command {
    let mut c = command(dir, args);
    c.env("LD_PRELOAD", dir.join("faults.so"));
    c
}

/// Some network file systems refuse to rename over a file. A run saves there
/// as often as elsewhere, and a kill between its two renames loses nothing.
/// A kill when it cuts a file would leave a status that nothing can read.
#[cfg(target_os = "linux")]
#[test]
fn a_run_saves_where_no_rename_replaces_a_file() {
    if !have_cc() {
        return;
    }
    let dir = folder("rename");
    faults(&dir, &["norename"]);
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    good(&dir, &train("tiny.frugl", "9", &["--save", "whole.ck"]));
    let args = train("tiny.frugl", "9", &["--save", "a.ck"]);
    let mut c = command(&dir, &[&args[..], &OFTEN].concat());
    let mut c = c
        .env("LD_PRELOAD", dir.join("faults.so"))
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let alive = at_most_a_minute(&c);
    let mut err = String::new();
    c.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    assert!(c.wait().unwrap().success(), "{err}");
    drop(alive);
    assert_eq!(err, "");
    assert!(read("a.ck") == read("whole.ck"));
    assert!(status(&dir, "a.ck").starts_with("done: step 9 of 9"));
    let left = |d: std::fs::DirEntry| d.file_name().to_str().unwrap().contains(".tmp-");
    assert!(!std::fs::read_dir(&dir).unwrap().flatten().any(left));

    // As a kill between the renames leaves it.
    std::fs::write(dir.join("a.ck.tmp-12.old"), "old").unwrap();
    std::fs::rename(dir.join("a.ck"), dir.join("a.ck.tmp-12")).unwrap();
    let mut c = command(&dir, &train("tiny.frugl", "9", &["--save", "a.ck"]));
    c.env("LD_PRELOAD", dir.join("faults.so"));
    // The model is there again before anything trains.
    status(&dir, "a.ck");
    assert!(read("a.ck") == read("whole.ck"));
    assert!(c.output().unwrap().status.success());
    assert!(status(&dir, "a.ck").starts_with("done: step 9 of 9"));
    std::fs::rename(dir.join("a.ck"), dir.join("a.ck.tmp-12.old")).unwrap();
    let on = train("tiny.frugl", "1", &["--save", "a.ck", "--load", "a.ck"]);
    assert!(good(&dir, &on).contains("resuming after step 9"));
    assert!(!std::fs::read_dir(&dir).unwrap().flatten().any(left));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl new` over a program leaves the old one if it cannot write the new.
#[test]
fn a_program_stays_until_the_new_one_is_whole() {
    let dir = folder("program");
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "tie_word_embeddings": true, "vocab_size": 259, "hidden_act": "silu"}"#;
    std::fs::write(dir.join("config.json"), config).unwrap();
    let mut c = command(&dir, &["new", "config.json", "-o", "tiny.frugl"]);
    // No file can have a byte.
    let limit = "trap '' 25; ulimit -f 0; exec \"$0\" \"$@\"";
    let args: Vec<_> = c.get_args().map(|a| a.to_owned()).collect();
    let mut sh = Command::new("sh");
    sh.args(["-c", limit]).arg(c.get_program()).args(args);
    let out = sh.current_dir(&dir).output().unwrap();
    assert!(!out.status.success(), "{out:?}");
    let old = include_str!("../../../examples/tiny/tiny.frugl");
    let read = || std::fs::read_to_string(dir.join("tiny.frugl")).unwrap();
    assert!(read() == old);
    assert!(c.output().unwrap().status.success() && read() != old);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Something happens to the lock of a run and not to its model, `what`. The
/// run keeps its place and ends, and its last save gets no second name.
#[cfg(target_os = "linux")]
fn keeps_its_place(what: &str) {
    if !have_cc() {
        return;
    }
    let dir = folder(what);
    faults(&dir, &[]);
    let args = train("tiny.frugl", "1000000", &["--save", "out/a.ck"]);
    let args = [&args[..], &OFTEN].concat();
    let (child, mut lines) = start_command(faulty(&dir, &args), "   1  ");
    let alive = at_most_a_minute(&child);
    while !dir.join("out/a.ck").exists() {
        std::thread::sleep(Duration::from_millis(5));
    }
    if what == "deleted" {
        std::fs::remove_file(dir.join("out/.a.ck.lock")).unwrap();
    } else {
        std::fs::write(dir.join(what), "").unwrap();
    }
    if what == "nolocks" {
        std::fs::rename(dir.join("out"), dir.join("moved")).unwrap();
    }
    std::thread::sleep(Duration::from_millis(500));
    send(&child, SIGTERM);
    lines.read_to_string(&mut String::new()).unwrap();
    let ended = child.wait_with_output().unwrap();
    drop(alive);
    assert!(ended.status.success(), "{ended:?}");
    assert!(
        !text(&ended.stderr).contains("note: the model"),
        "{ended:?}"
    );
    assert!(dir.join("out/a.ck").exists() && !dir.join("out/a-2.ck").exists());
    if what != "nolocks" {
        let says = status(&dir, "out/a.ck");
        assert!(says.starts_with("done: stopped early at step "), "{says}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The inode number of an open file changes on some network file systems.
#[cfg(target_os = "linux")]
#[test]
fn a_run_is_not_locked_out_by_itself() {
    keeps_its_place("inode");
}

#[cfg(target_os = "linux")]
#[test]
fn a_run_without_its_lock_file_knows_its_model() {
    keeps_its_place("deleted");
}

/// The folder gives way to one on a file system without locks.
#[cfg(target_os = "linux")]
#[test]
fn a_run_in_a_folder_without_locks_knows_its_model() {
    keeps_its_place("nolocks");
}

/// A kill between the two renames of a file system that cannot replace a file
/// leaves the new one whole under another name. The next command gives it its
/// own name, whatever wrote it.
#[cfg(target_os = "linux")]
#[test]
fn a_kill_between_two_renames_keeps_the_new_file() {
    if !have_cc() {
        return;
    }
    let dir = folder("between");
    faults(&dir, &["norename", "kill"]);
    let half = |name: &str| {
        let files = std::fs::read_dir(&dir).unwrap().flatten().map(|f| f.path());
        let start = format!("{name}.tmp-");
        let of = |f: &PathBuf| f.file_name().unwrap().to_str().unwrap().starts_with(&start);
        let new = files.filter(of).find(|f| f.extension().unwrap() != "old");
        assert!(!dir.join(name).exists());
        std::fs::read(new.unwrap()).unwrap()
    };
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();

    let program = text(&read("tiny.frugl"));
    std::fs::write(dir.join("tiny.frugl"), program.replace("    ", "      ")).unwrap();
    let killed = faulty(&dir, &["fmt", "tiny.frugl"]).output().unwrap();
    assert!(!killed.status.success(), "{killed:?}");
    let new = half("tiny.frugl");
    good(&dir, &["fmt", "--check", "tiny.frugl"]);
    assert!(read("tiny.frugl") == new);

    let args = train("tiny.frugl", "1000000", &["--save", "a.ck"]);
    let killed = faulty(&dir, &[&args[..], &OFTEN].concat())
        .output()
        .unwrap();
    assert!(!killed.status.success(), "{killed:?}");
    let new = half("a.ck");
    assert!(status(&dir, "a.ck").contains(" a.ck has step "));
    assert!(read("a.ck") == new);
    let left = |d: std::fs::DirEntry| d.file_name().to_str().unwrap().contains(".tmp-");
    assert!(!std::fs::read_dir(&dir).unwrap().flatten().any(left));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// No file can take the place of one that is mounted, as in Docker, but it
/// takes new bytes.
#[cfg(target_os = "linux")]
#[test]
fn a_mounted_program_is_written_in_place() {
    if !have_cc() {
        return;
    }
    let dir = folder("mounted");
    faults(&dir, &["mounted"]);
    let program = std::fs::read_to_string(dir.join("tiny.frugl")).unwrap();
    let wide = program.replace("    ", "      ");
    std::fs::write(dir.join("tiny.frugl"), &wide).unwrap();
    let out = faulty(&dir, &["fmt", "tiny.frugl"]).output().unwrap();
    assert!(out.status.success(), "{out:?}");
    good(&dir, &["fmt", "--check", "tiny.frugl"]);
    // Another name of the file would get the new bytes too.
    std::fs::write(dir.join("tiny.frugl"), &wide).unwrap();
    std::fs::hard_link(dir.join("tiny.frugl"), dir.join("other.frugl")).unwrap();
    let out = faulty(&dir, &["fmt", "tiny.frugl"]).output().unwrap();
    assert!(!out.status.success(), "{out:?}");
    let other = std::fs::read_to_string(dir.join("other.frugl")).unwrap();
    assert_eq!(other, wide);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Ctrl-C and `kill` in an export leave the folder as it was, without a half
/// file of the size of the model.
#[test]
fn an_export_that_ends_early_leaves_no_file() {
    let dir = folder("half");
    let nan = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/nan/nan.frugl");
    let src = std::fs::read_to_string(nan).unwrap();
    let src = src.replace("const C = 32; ", "const C = 1000000; ");
    let src = src.replace("../tiny/rhymes.txt", "train.bin");
    std::fs::write(dir.join("big.frugl"), src).unwrap();
    // Two params of 30 x 1000000 zeros, for which the disk needs no space.
    let (half, whole) = (120_000_000, 240_000_000);
    let header = format!(
        r#"{{"emb":{{"dtype":"F32","shape":[30,1000000],"data_offsets":[0,{half}]}},"out_w":{{"dtype":"F32","shape":[30,1000000],"data_offsets":[{half},{whole}]}}}}"#
    );
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    std::fs::write(dir.join("big.safetensors"), &bytes).unwrap();
    let file = std::fs::File::options()
        .write(true)
        .open(dir.join("big.safetensors"))
        .unwrap();
    file.set_len(bytes.len() as u64 + whole).unwrap();
    std::fs::create_dir(dir.join("out")).unwrap();
    std::fs::write(dir.join("out/m.safetensors"), "old").unwrap();
    let files = || std::fs::read_dir(dir.join("out")).unwrap().count();
    let args = ["export", "big.frugl", "--load", "big.safetensors"];
    let args = [&args[..], &["-o", "out/m.safetensors"]].concat();
    let ends = [SIGINT, SIGTERM, SIGHUP];
    #[allow(unused_mut)]
    let mut runs: Vec<_> = ends.map(|sig| (sig, command(&dir, &args))).into();
    // The signal comes when the file is on the disk and the program that made
    // it does not know so yet.
    #[cfg(target_os = "linux")]
    if have_cc() {
        faults(&dir, &["slow"]);
        runs.extend(ends.map(|sig| (sig, faulty(&dir, &args))));
    }
    for (sig, mut run) in runs {
        let mut child = run.spawn().unwrap();
        while files() == 1 {
            assert!(child.try_wait().unwrap().is_none(), "it ended first");
            std::thread::sleep(Duration::from_millis(1));
        }
        send(&child, sig);
        assert_eq!(child.wait().unwrap().signal(), Some(sig));
        assert_eq!(files(), 1);
        let old = std::fs::read(dir.join("out/m.safetensors")).unwrap();
        assert_eq!(old, b"old");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
