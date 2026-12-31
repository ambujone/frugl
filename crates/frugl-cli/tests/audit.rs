//! `frugl train --record` and `frugl audit`: an honest run passes on every
//! engine and each way to cheat is found and named.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

#[allow(dead_code)]
#[path = "../src/sha256.rs"]
mod sha256;

use std::path::{Path, PathBuf};
use std::process::Command;
use tools::have_cc;

/// A folder with the tiny example that trains 40 steps. It goes at the end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("frugl-audit-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
        for file in ["tiny.frugl", "rhymes.txt", "rhymes_val.txt"] {
            std::fs::copy(tiny.join(file), dir.join(file)).unwrap();
        }
        let dir = Dir(dir);
        dir.change("tiny.frugl", "steps     200;", "steps     40;");
        dir
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn change(&self, name: &str, from: &str, to: &str) {
        let text = std::fs::read_to_string(self.path(name)).unwrap();
        assert!(text.contains(from), "{name} has no {from}");
        std::fs::write(self.path(name), text.replacen(from, to, 1)).unwrap();
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.args(args)
            .current_dir(&self.0)
            .env("XDG_CACHE_HOME", self.path("cache"));
        c
    }

    /// What frugl prints, or its error.
    fn run(&self, args: &[&str]) -> Result<String, String> {
        output(self.command(args))
    }

    fn record(&self) {
        let args = ["train", "tiny.frugl", "--record", "4", "--save", "my.ck"];
        self.run(&[&args[..], &["--no-check", "--sample", "0"]].concat())
            .unwrap();
    }

    fn sum(&self, name: &str) -> String {
        sha256::file(&self.path(name)).unwrap()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn output(mut c: Command) -> Result<String, String> {
    let out = c.output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    match out.status.success() {
        true => Ok(text(&out.stdout)),
        false => Err(text(&out.stdout) + &text(&out.stderr)),
    }
}

const ALL: [&str; 4] = ["audit", "tiny.frugl", "--parts", "all"];

#[test]
fn an_honest_run_passes_on_every_engine() {
    let dir = Dir::new("honest");
    dir.record();
    let text = std::fs::read_to_string(dir.path("tiny.record/record.txt")).unwrap();
    assert_eq!(text.matches("\nstate ").count(), 4, "{text}");
    let with = [&ALL[..], &["--load", "my.ck"]].concat();
    let said = dir.run(&with).unwrap();
    assert!(said.contains("my.ck is the model of this record"), "{said}");
    assert_eq!(said.matches("the same bits").count(), 4, "{said}");
    // The one who trained had a C compiler and the one who checks has none.
    if have_cc() {
        let mut other = dir.command(&ALL);
        other.env("PATH", "").env("FRUGL_THREADS", "1");
        let said = output(other).unwrap();
        assert_eq!(said.matches("the same bits").count(), 4, "{said}");
    }
    // The same seed draws the same part again.
    let one = ["audit", "tiny.frugl", "--seed", "3"];
    let steps = |said: String| {
        let line = said.lines().find(|l| l.starts_with("steps ")).unwrap();
        line.to_string()
    };
    assert_eq!(steps(dir.run(&one).unwrap()), steps(dir.run(&one).unwrap()));
}

#[test]
fn the_last_state_is_the_model() {
    let dir = Dir::new("last");
    let args = ["train", "tiny.frugl", "--record", "4", "--no-check"];
    let said = dir.run(&args).unwrap();
    assert!(!said.contains("did not save"), "{said}");
    let (before, _) = said.split_once("step  loss").unwrap();
    assert!(before.contains("the record takes "), "{said}");
    let slashes = said.replace('\\', "/");
    assert!(slashes.contains("--load tiny.record/step-40.ck"), "{said}");
    let last = ["--load", "tiny.record/step-40.ck", "--tokens", "5"];
    dir.run(&[&["sample", "tiny.frugl"], &last[..]].concat())
        .unwrap();
}

#[test]
fn a_part_that_trained_in_another_way_is_found() {
    let dir = Dir::new("forged");
    dir.record();
    // Steps 21 to 30 with another learning rate, and the rest as declared.
    let train = |program: &str, from: &str, to: &str| {
        let args = ["train", program, "--portable-gemm", "--no-check"];
        let more = ["--sample", "0", "--steps", "10", "--load", from];
        dir.run(&[&args[..], &more, &["--save", to]].concat())
            .unwrap();
    };
    std::fs::copy(dir.path("tiny.frugl"), dir.path("secret.frugl")).unwrap();
    dir.change("secret.frugl", "lr = 3e-3", "lr = 3.0003e-3");
    let states = [20, 30, 40].map(|n| format!("tiny.record/step-{n}.ck"));
    let honest = [&states[1], &states[2]].map(|s| dir.sum(s));
    train("secret.frugl", &states[0], "30.ck");
    train("tiny.frugl", "30.ck", "40.ck");
    for (i, new) in ["30.ck", "40.ck"].iter().enumerate() {
        std::fs::copy(dir.path(new), dir.path(&states[i + 1])).unwrap();
        dir.change("tiny.record/record.txt", &honest[i], &dir.sum(new));
    }
    let said = dir.run(&ALL).unwrap_err();
    for line in [
        "steps 11 to 20: the same bits",
        "steps 21 to 30: OTHER NUMBERS",
        "steps 31 to 40: the same bits",
        "what it has for the steps 21 to 30",
    ] {
        assert!(said.contains(line), "{line}: {said}");
    }
}

/// The file with what a LoRA learned leaves the frozen weights out. No other
/// weights may come with it.
#[test]
fn a_model_is_what_the_run_saved_to_the_last_byte() {
    let dir = Dir::new("model");
    let base = ["--save", "base.ck", "--no-check", "--sample", "0"];
    dir.run(&[&["train", "tiny.frugl"], &base[..]].concat())
        .unwrap();
    let export = ["--load", "base.ck", "-o", "base.safetensors"];
    dir.run(&[&["export", "tiny.frugl"], &export[..]].concat())
        .unwrap();
    dir.change(
        "tiny.frugl",
        "model     GPT2;",
        "model GPT2 from \"base.safetensors\"; freeze wte;",
    );
    let run = ["--record", "2", "--save", "learned.safetensors"];
    dir.run(&[&["train", "tiny.frugl"], &run[..], &base[2..]].concat())
        .unwrap();
    let audit = |model: &str| dir.run(&["audit", "tiny.frugl", "--load", model]);
    let said = audit("learned.safetensors").unwrap();
    assert!(said.contains("is the model of this record"), "{said}");
    let good = std::fs::read(dir.path("learned.safetensors")).unwrap();
    let start = String::from_utf8_lossy(&good[..200]).into_owned();
    assert!(start.contains("frugl.base"), "{start}");
    // Another number, another header and more than the run saved.
    let mut bits = good.clone();
    *bits.last_mut().unwrap() ^= 1;
    let mut header = good.clone();
    header[20] ^= 1;
    for bad in [bits, header, [&good[..], &[0; 4]].concat()] {
        std::fs::write(dir.path("bad.safetensors"), bad).unwrap();
        let said = audit("bad.safetensors").unwrap_err();
        assert!(said.contains("is not the model of this record"), "{said}");
    }
}

#[test]
fn a_changed_file_is_named() {
    let dir = Dir::new("files");
    dir.record();
    let says = |args: &[&str], want: &str| {
        let said = dir.run(args).unwrap_err();
        assert!(said.contains(want), "{want}: {said}");
    };
    let keep = |name: &str| std::fs::read(dir.path(name)).unwrap();
    let back = |name: &str, bytes: &[u8]| std::fs::write(dir.path(name), bytes).unwrap();

    let data = keep("rhymes.txt");
    back("rhymes.txt", &[&data[1..], b"x"].concat());
    says(&ALL, "rhymes.txt is not the file that the record names");
    back("rhymes.txt", &data);

    // One bit of the last state, and of the model that came with it.
    let last = keep("tiny.record/step-40.ck");
    let mut bad = last.clone();
    *bad.last_mut().unwrap() ^= 1;
    back("tiny.record/step-40.ck", &bad);
    says(&ALL, "step-40.ck is not the state in the record");
    back("tiny.record/step-40.ck", &last);
    let end = last.windows(5).position(|w| w == b"\nend\n").unwrap();
    let mut bad = last.clone();
    bad[end + 5] ^= 1;
    back("my.ck", &bad);
    let given = [&ALL[..], &["--load", "my.ck"]].concat();
    says(&given, "my.ck is not the model of this record");

    std::fs::remove_file(dir.path("tiny.record/step-20.ck")).unwrap();
    says(&ALL, "Ask for this file");
    dir.change("tiny.record/record.txt", "every 10", "every 20");
    says(&ALL, "one state for every part");
    std::fs::remove_file(dir.path("tiny.record/record.txt")).unwrap();
    says(&ALL, "`frugl train tiny.frugl --record 20` writes it");
}

#[test]
fn a_run_that_nobody_can_repeat_gets_no_record() {
    let dir = Dir::new("refused");
    let says = |more: &[&str], want: &str| {
        let said = dir.run(&[&["train", "tiny.frugl"][..], more].concat());
        let said = said.unwrap_err();
        assert!(said.contains(want), "{want}: {said}");
        assert!(!dir.path("tiny.record").exists());
    };
    says(&["--record", "4", "--steps", "50"], "write `steps 50;`");
    says(&["--record", "4", "--steps", "20"], "write `steps 20;`");
    says(&["--record", "50"], "the run has 40 steps");
    says(&["--record", "4", "--load", "x"], "leave out --load");
    says(
        &["--record", "4", "--backend", "interp"],
        "needs --backend c",
    );
    dir.change("tiny.frugl", "budget    64 MiB;", "budget none;");
    says(&["--record", "4"], "--budget 4GiB");
    dir.change("tiny.frugl", "\"rhymes.txt\"", "\"../rhymes.txt\"");
    says(
        &["--record", "4", "--budget", "64MiB"],
        "\"../rhymes.txt\" is not in the folder of the program",
    );
}

/// A stranger wrote the folder. What it names stays inside and has an end.
#[test]
fn an_audit_reads_only_plain_files_of_the_folder() {
    let dir = Dir::new("stranger");
    dir.record();
    let says = |want: &str| {
        let said = dir.run(&ALL).unwrap_err();
        assert!(said.contains(want), "{want}: {said}");
    };
    let away = dir.path("rhymes_val.txt").display().to_string();
    let away = away.replace('\\', "/");
    for name in ["../rhymes_val.txt", &away] {
        dir.change("tiny.frugl", "\"rhymes_val.txt\"", &format!("\"{name}\""));
        says("is not in the folder of the program");
        dir.change("tiny.frugl", &format!("\"{name}\""), "\"rhymes_val.txt\"");
    }
    dir.change("tiny.record/record.txt", "\nfrugl ", "\nfrugl 1; x ");
    says("the second line names no version of frugl");
    dir.change("tiny.record/record.txt", "\nfrugl 1; x ", "\nfrugl ");
    // A state far larger than the program can have. It takes no room.
    let last = dir.path("tiny.record/step-40.ck");
    let state = std::fs::read(&last).unwrap();
    let file = std::fs::File::create(&last).unwrap();
    file.set_len(1 << 30).unwrap();
    drop(file);
    says("is larger than any state of this program");
    #[cfg(unix)]
    {
        std::fs::remove_file(&last).unwrap();
        assert!(
            Command::new("mkfifo")
                .arg(&last)
                .status()
                .unwrap()
                .success()
        );
        says("step-40.ck: it is not a plain file");
        std::fs::remove_file(&last).unwrap();
    }
    std::fs::write(&last, state).unwrap();
    dir.run(&ALL).unwrap();
}

/// Everybody who repeats this run gets these bits, on Linux, Windows and a Mac.
/// A change that moves them on purpose writes the new ones here.
#[test]
fn every_computer_gets_the_same_bits() {
    let dir = Dir::new("bits");
    dir.record();
    let want = "f911def5d40acc5b3e088b3f5ab40c045810652089fc5f3a84a98d5ac61ea232";
    assert_eq!(dir.sum("my.ck"), want);
}
