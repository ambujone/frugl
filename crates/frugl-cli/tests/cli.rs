#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_codegen_c::CC;
use frugl_train::json::{Json, quote};
use std::path::Path;
use std::process::{Command, Output};
use tools::{have_cc, have_curl, have_metal};

const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/tiny/tiny.frugl"
);

fn frugl(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(args)
        .output()
        .unwrap()
}

/// Runs frugl in the folder `dir`.
fn frugl_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}

/// Copies the text of the tiny example to `dir`.
fn rhymes(dir: &Path) {
    for file in ["rhymes.txt", "rhymes_val.txt"] {
        std::fs::copy(Path::new(TINY).with_file_name(file), dir.join(file)).unwrap();
    }
}

/// A new folder for the test `name`.
fn folder(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// What frugl says of the file at `path`, which does not exist, in the
/// words of this system.
fn missing(path: &str) -> String {
    let e = std::fs::metadata(path).unwrap_err();
    format!("{path}: {}", frugl_train::io_message(&e))
}

/// The stderr of a C program, which ends lines with CRLF on Windows.
fn c_stderr(out: Output) -> String {
    String::from_utf8(out.stderr).unwrap().replace("\r\n", "\n")
}

/// A graph that holds `stop_gradient` builds and plans: without gradients
/// it passes its value through.
#[test]
fn a_graph_with_stop_gradient_builds() {
    let dir = folder("cli-stop");
    let graph = dir.join("held.fgir");
    let text = "input x: f32[2,3]\n%x = input(x) : f32[2,3]\n\
                %h = stop_gradient(%x) : f32[2,3]\n%y = exp(%h) : f32[2,3]\noutput y = %y\n";
    std::fs::write(&graph, text).unwrap();
    let graph = graph.to_str().unwrap();
    let out = frugl(&["build", graph, "-o", dir.join("c").to_str().unwrap()]);
    assert!(out.status.success(), "{out:?}");
    let out = frugl(&["plan", graph]);
    assert!(out.status.success(), "{out:?}");
}

/// `frugl train ... | head` stops without a panic when the reader closes
/// the pipe.
#[cfg(unix)]
#[test]
fn closed_pipe_stops_without_a_panic() {
    use std::process::Stdio;
    let tiny = TINY;
    // On macOS a panic came first only in some runs.
    for _ in 0..20 {
        let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", tiny, "--backend", "interp", "--steps", "20"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(!stderr.contains("panicked"), "{stderr}");
        assert_eq!(out.status.code(), None, "{:?}", out.status);
    }
}

/// A run whose params turn NaN stops there, saves nothing and names the line
/// that broke it and what to write, in the interpreter and in C.
#[test]
fn a_loss_that_breaks_names_its_line() {
    let nan = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/nan/nan.frugl");
    let save = std::env::temp_dir().join(format!("frugl-cli-nan-{}.ck", std::process::id()));
    let mut backends = vec!["--f32"];
    if have_cc() {
        backends.push("--portable-gemm");
    }
    for backend in backends {
        // With 1000 steps the loss of step 25 prints only because it broke.
        let to = save.to_str().unwrap();
        let out = frugl(&["train", nan, backend, "--steps", "1000", "--save", to]);
        let stdout = String::from_utf8(out.stdout).unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success(), "{backend}: {stdout}{stderr}");
        assert!(stdout.contains("\n  25  NaN\n"), "{backend}: {stdout}");
        let at = "nan.frugl:19:24: error: step 25: `log` of 0 is -inf";
        assert!(stderr.contains(at), "{backend}: {stderr}");
        assert!(stderr.contains("write `log(max(p, 1e-12))`"), "{stderr}");
        let ran = "frugl ran steps 1 to 23 again and checked every value of steps 24 to 25";
        assert!(stderr.contains(ran), "{stderr}");
        assert!(!save.exists(), "{backend}");
    }
    // A run that goes on from a checkpoint looks from there.
    let to = save.to_str().unwrap();
    let out = frugl(&["train", nan, "--f32", "--steps", "10", "--save", to]);
    assert!(out.status.success(), "{out:?}");
    let out = frugl(&["train", nan, "--f32", "--steps", "100", "--load", to]);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("nan.frugl:19:24: error: step 25"), "{err}");
    assert!(err.contains("frugl ran steps 11 to 23 again"), "{err}");
    std::fs::remove_file(&save).unwrap();
    // The command that a run prints when the search would take long.
    let check = |k: &str, more: &[&str]| {
        let out = frugl(&[&["train", nan, "--f32", "--check-step", k], more].concat());
        assert!(!out.status.success());
        String::from_utf8(out.stderr).unwrap()
    };
    let err = check("25", &[]);
    assert!(err.contains("nan.frugl:19:24: error: step 25"), "{err}");
    let err = check("20", &[]);
    assert!(
        err.contains("the loss and the params stayed finite"),
        "{err}"
    );
    let err = check("501", &[]);
    assert!(err.contains("has the steps 1 to 500"), "{err}");
    let err = check("25", &["--save", save.to_str().unwrap()]);
    assert!(err.contains("leave out --save"), "{err}");
}

/// A run whose optimizer state overflows goes on to its end and says so, in the
/// interpreter and in C.
#[test]
fn an_optimizer_that_overflows_warns() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let dir = folder("cli-overflow");
    std::fs::copy(tiny.join("rhymes.txt"), dir.join("rhymes.txt")).unwrap();
    let path = dir.join("big.frugl");
    let src = "const V = 30;  const B = 8;  const T = 16;
model M { param emb: f32[V, V] = normal(0.1); param s: f32 = zeros; }
train m {
  model     M;
  data      train = tokens(\"rhymes.txt\", B, T);
  loss      mean(cross_entropy(model.emb[batch.idx], batch.tgt)) + 1e25 * model.s;
  optimizer AdamW(lr = 0.1);
  steps     5;
}
";
    std::fs::write(&path, src).unwrap();
    let mut backends = vec!["--f32"];
    if have_cc() {
        backends.push("--portable-gemm");
    }
    for backend in backends {
        let out = frugl(&["train", path.to_str().unwrap(), backend, "--sample", "0"]);
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success(), "{backend}: {err}");
        let says = "the optimizer state `v.s` is NaN or infinite at step 1, so its param";
        assert_eq!(err.matches(says).count(), 1, "{backend}: {err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The check of the compiler goes as deep into a program as the compiler. A
/// file of weights that is missing ends the run without it.
#[test]
fn a_nested_program_trains() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let dir = folder("cli-nested");
    rhymes(&dir);
    let src = std::fs::read_to_string(tiny.join("tiny.frugl")).unwrap();
    let nested = format!("const V = {}30{};", "(".repeat(20_000), ")".repeat(20_000));
    let path = dir.join("nested.frugl");
    std::fs::write(&path, src.replace("const V = 30;", &nested)).unwrap();
    let path = path.to_str().unwrap();
    let run = ["train", path, "--backend", "interp", "--steps", "1"];
    let out = frugl(&[&run[..], &["--sample", "0"]].concat());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        text.contains("checked on a small copy"),
        "{text} {:?}",
        out.stderr
    );
    let out = frugl(&[&run[..], &["--load", "none.ckpt"]].concat());
    assert!(!out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(!text.contains("checked on a small copy"), "{text}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A copy of the tiny example in a folder of its own, changed by `edit`.
#[cfg(unix)]
fn tiny_copy(name: &str, edit: impl Fn(String) -> String) -> (std::path::PathBuf, String) {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let dir = std::env::temp_dir().join(format!("frugl-cli-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    rhymes(&dir);
    let path = dir.join("tiny.frugl");
    let src = std::fs::read_to_string(tiny.join("tiny.frugl")).unwrap();
    std::fs::write(&path, edit(src)).unwrap();
    (dir, path.display().to_string())
}

/// A C compiler that gets the check wrong stops the run before its first step.
/// The error names the param and how to train all the same.
#[cfg(unix)]
#[test]
fn a_wrong_compiler_stops_the_run() {
    if !have_cc() {
        return;
    }
    let (dir, path) = tiny_copy("wrong", |src| src);
    let bin = dir.join("bin");
    let real = std::env::var("PATH").unwrap();
    let wrong = format!(
        "case \" $* \" in *' -O0 '*) for f in *.c; do sed 's/sqrtf(/1.5f * sqrtf(/g' \"$f\" \
         > new && mv new \"$f\"; done;; esac\nPATH='{real}' exec {CC} \"$@\""
    );
    fake_program(&bin, CC, &wrong);
    let run = |options: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", &path, "--steps", "1", "--sample", "0"])
            .args(options)
            .env("PATH", path_with(&bin))
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .output()
            .unwrap();
        let text = |b| String::from_utf8(b).unwrap();
        (out.status.success(), text(out.stdout), text(out.stderr))
    };
    let (ran, stdout, stderr) = run(&[]);
    assert!(!ran && !stdout.contains("step  loss"), "{stdout}{stderr}");
    for said in [
        &format!("{path}:"),
        "frugl compiled this program wrong, so it did not train: the compiled step gives ",
        "To train in the interpreter use --backend interp. To train without this check use \
         --no-check. This is a bug in frugl",
    ] {
        assert!(stderr.contains(said), "{stderr}");
    }
    let (ran, stdout, stderr) = run(&["--no-check"]);
    assert!(ran && stdout.contains("step  loss"), "{stdout}{stderr}");
    assert!(!stdout.contains("checked on a small copy"), "{stdout}");
    // A detached run gives the error before it says that it trains.
    let save = dir.join("tiny.ck");
    let (ran, stdout, stderr) = run(&["--detach", "--save", save.to_str().unwrap()]);
    assert!(
        !ran && !stdout.contains("training runs"),
        "{stdout}{stderr}"
    );
    assert!(
        stderr.contains("frugl compiled this program wrong"),
        "{stderr}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A second start does not repeat a check that passed. After a change of the
/// program, the plan, the flags or the compiler the check runs again and finds
/// what is wrong now, also when the compiler says that it is the same version. A
/// check that failed or a damaged record saves no later check.
#[cfg(unix)]
#[test]
fn a_check_that_passed_is_not_made_again() {
    if !have_cc() {
        return;
    }
    let (dir, path) = tiny_copy("again", |src| src);
    let (bin, cache) = (dir.join("bin"), dir.join("cache"));
    let real = std::env::var("PATH").unwrap();
    let run = |path: &str, options: &[&str], vars: &[(&str, &str)]| {
        let once = || {
            let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
                .args(["train", path, "--steps", "1", "--sample", "0"])
                .args(options)
                .env("PATH", path_with(&bin))
                .env("XDG_CACHE_HOME", &cache)
                .env("TMPDIR", &dir)
                .envs(vars.iter().copied())
                .output()
                .unwrap();
            let text = String::from_utf8([&out.stdout[..], &out.stderr].concat()).unwrap();
            (out, text)
        };
        // A busy computer can take longer than a run waits for its check, and then
        // the run says so.
        let late = |text: &str| text.contains("it would take more than a few seconds");
        let (mut out, mut text) = once();
        for _ in 0..4 {
            if late(&text) {
                (out, text) = once();
            }
        }
        let found = [
            ("by an earlier run", "before"),
            ("checked on a small copy", "checked"),
            ("frugl compiled this program wrong", "wrong"),
        ];
        let found = found.iter().find(|f| text.contains(f.0));
        let said = found.unwrap_or_else(|| panic!("{text}")).1;
        assert_eq!(out.status.success(), said != "wrong", "{text}");
        said
    };
    let records = || -> Vec<std::path::PathBuf> {
        let files = std::fs::read_dir(cache.join("frugl")).unwrap();
        let paths = files.map(|f| f.unwrap().path());
        let name = |p: &Path| p.file_name().unwrap().to_string_lossy().into_owned();
        paths.filter(|p| name(p).starts_with("checked-")).collect()
    };

    // The fault is in the kernels of the check alone, so the step that trains
    // stays the same and only the key of the record can tell. The switch turns
    // it on without a trace in the compiler's file. A run that finds a fault before
    // it looks for the record tells the fault, so a run that has to find the record
    // gets a check that does not end before it does.
    let (switch, hold) = (dir.join("fault"), dir.join("hold"));
    let compiler = |when: &str| {
        let text = format!(
            "case \" $* \" in *' -O0 '*) if test -e '{}'; then while kill -0 $PPID; do sleep 0.1; \
             done; exit 1; fi; {when} || for f in *.c; do \
             sed 's/sqrtf(/1.5f * sqrtf(/g' \"$f\" > new && mv new \"$f\"; done;; esac\n\
             PATH='{real}' exec {CC} \"$@\"",
            hold.display()
        );
        fake_program(&bin, CC, &text);
    };
    let run_held = || {
        std::fs::write(&hold, "").unwrap();
        let said = run(&path, &[], &[]);
        std::fs::remove_file(&hold).unwrap();
        said
    };
    compiler(&format!("test ! -e '{}'", switch.display()));
    let first = [run(&path, &[], &[]), run_held()];
    assert_eq!(first, ["checked", "before"]);
    let good = records();
    assert_eq!(good.len(), 1);
    std::fs::write(&switch, "").unwrap();
    assert_eq!(run_held(), "before");

    // Another processor compiles the step again too: it is built for one.
    let steps = || {
        let files = std::fs::read_dir(cache.join("frugl")).unwrap();
        let names = files.map(|f| f.unwrap().file_name().into_string().unwrap());
        names.filter(|n| n.starts_with("step-")).count()
    };
    let built = steps();
    let moved = [("PROCESSOR_IDENTIFIER", "another")];
    assert_eq!(run(&path, &[], &moved), "wrong");
    assert_eq!(steps(), 2 * built);
    // Another `nvcc` counts, but a run that needs none does not start it: it may
    // hang.
    let asked = dir.join("asked");
    fake_program(&bin, "nvcc", &format!("> '{}'", asked.display()));
    assert_eq!(run(&path, &[], &[]), "wrong");
    assert!(!asked.exists());
    std::fs::remove_file(bin.join("nvcc")).unwrap();

    // One change at a time. None of these runs leaves a record.
    let start = std::fs::read_to_string(&path).unwrap();
    let changed = path.replace(".frugl", "_2.frugl");
    std::fs::write(&changed, format!("{start}\n// Changed.\n")).unwrap();
    type Change<'a> = (&'a str, &'a [&'a str], &'a [(&'a str, &'a str)]);
    let changes: [Change; 8] = [
        (&path, &[], &[("CPATH", "/none")]),
        (&path, &[], &[("CCC_OVERRIDE_OPTIONS", "")]),
        (&path, &[], &[("NIX_CFLAGS_COMPILE", "-w")]),
        (&path, &[], &[("CUDA_VISIBLE_DEVICES", "1")]),
        (&path, &[], &[("LD_LIBRARY_PATH", "/none")]),
        (&path, &["--portable-gemm"], &[]),
        (&path, &["--threads", "3"], &[]),
        (&changed, &[], &[]),
    ];
    for some in changes.chunks(4) {
        std::thread::scope(|s| {
            for (path, options, vars) in some {
                let run = &run;
                s.spawn(move || {
                    assert_eq!(run(path, options, vars), "wrong", "{options:?} {vars:?}")
                });
            }
        });
    }
    // Another assembler, which the compiler does not say. One that is built
    // for a fixed assembler runs no other.
    let asked = Command::new(CC)
        .arg("-print-prog-name=as")
        .output()
        .unwrap();
    if asked.stdout.trim_ascii() == b"as" {
        fake_program(&bin, "as", "PATH=${PATH#*:} exec as \"$@\"");
        assert_eq!(run(&path, &[], &[]), "wrong");
        std::fs::remove_file(bin.join("as")).unwrap();
    }
    let text = std::fs::read(&good[0]).unwrap();
    std::fs::write(&good[0], &text[..text.len() - 2]).unwrap();
    assert_eq!(run(&path, &[], &[]), "wrong");
    std::fs::write(&good[0], &text).unwrap();
    assert_eq!(run_held(), "before");
    // The same compiler in all but its file.
    compiler("false");
    assert_eq!(run(&path, &[], &[]), "wrong");
    assert_eq!(records(), good);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Ctrl-C during the check ends the run at once, also one that saves what it
/// learned.
#[cfg(unix)]
#[test]
fn ctrl_c_during_the_check_saves_nothing() {
    if !have_cc() {
        return;
    }
    let (dir, path) = tiny_copy("pressed", |src| src);
    let (bin, begun, save) = (dir.join("bin"), dir.join("begun"), dir.join("a.ck"));
    let real = std::env::var("PATH").unwrap();
    let slow = format!(
        "case \" $* \" in *' -O0 '*) > '{}'; sleep 3;; esac\nPATH='{real}' exec {CC} \"$@\"",
        begun.display()
    );
    fake_program(&bin, CC, &slow);
    let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", &path, "--steps", "1", "--sample", "0", "--save"])
        .arg(&save)
        .env("PATH", path_with(&bin))
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    while !begun.exists() {
        assert!(run.try_wait().unwrap().is_none());
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    std::thread::sleep(std::time::Duration::from_secs(1));
    let sent = Command::new("kill")
        .args(["-INT", &run.id().to_string()])
        .status();
    assert!(sent.unwrap().success());
    assert!(!run.wait().unwrap().success() && !save.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run whose check cannot say anything tells why and trains.
#[cfg(unix)]
#[test]
fn a_run_without_a_check_says_why() {
    let logits = "m.lnf_b) @ m.wte.T;";
    for (name, from, to, why) in [
        (
            "large",
            "const C = 32;",
            "const C = 512 + 0;",
            "its smallest copy is too large. Write the sizes as numbers in `const` lines",
        ),
        (
            "infinite",
            logits,
            "m.lnf_b) @ m.wte.T + log(0.0 * arange(Vp));",
            "the loss of its small copy is not a finite number",
        ),
    ] {
        let (dir, path) = tiny_copy(name, |src| {
            assert!(src.contains(from), "{src}");
            src.replace(from, to)
        });
        let run = ["train", &path, "--steps", "1", "--sample", "0"];
        let out = frugl(&run);
        let stderr = String::from_utf8(out.stderr).unwrap();
        let note = format!("note: frugl could not check its work on this program: {why}");
        assert!(stderr.contains(&note), "{name}: {stderr}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.contains("step  loss"), "{name}: {stdout}{stderr}");
        assert!(!stdout.contains("checked on a small copy"), "{stdout}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// A program with long and nested expressions, as a script may write it,
/// checks like any other.
#[test]
fn long_and_nested_expressions_check() {
    let dir = folder("cli-long");
    for (name, value) in [
        ("sum", format!("1{}", "+1".repeat(30_000))),
        (
            "nested",
            format!("{}1{}", "(".repeat(20_000), ")".repeat(20_000)),
        ),
        (
            "deep",
            format!("{}1{}", "(".repeat(100_000), ")".repeat(100_000)),
        ),
    ] {
        let path = dir.join(format!("{name}.frugl"));
        std::fs::write(&path, format!("const A =\n{value};\n")).unwrap();
        let out = frugl(&["check", path.to_str().unwrap()]);
        assert_eq!(out.status.success(), name != "deep", "{name}: {out:?}");
        if name == "deep" {
            let err = String::from_utf8(out.stderr).unwrap();
            assert!(
                err.contains("deep.frugl:2:21001: error: this is more than 21000 levels deep"),
                "{err}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn help_prints_usage_and_succeeds() {
    for args in [&["help"][..], &["--help"], &["-h"], &["train", "--help"]] {
        let out = frugl(args);
        assert!(out.status.success(), "{args:?}: {out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        if args[0] == "train" {
            assert!(stdout.starts_with("usage:\n"), "{args:?}: {stdout}");
        } else {
            // What the reader gets and a command to try come first.
            let top: Vec<&str> = stdout.lines().take(5).collect();
            assert!(top[0].starts_with("Train your own AI model"), "{stdout}");
            if args[0] != "help" {
                assert!(stdout.contains("\n  train    "), "{stdout}");
                assert!(stdout.len() < 2000, "a coding agent reads all of it");
                continue;
            }
            assert_eq!(top[4], "  $ frugl app", "{stdout}");
            assert!(stdout.contains("\nusage:\n  frugl help"), "{stdout}");
        }
        // --f32 and --f64 pick the interpreter, they are not a default.
        assert!(!stdout.contains("(default: f64)\n  --portable-gemm"));
        assert!(out.stderr.is_empty(), "{args:?}");
    }
}

/// `frugl help CMD` and `--help` after a command print that command's
/// usage and options only.
#[test]
fn command_help_prints_its_options() {
    let tiny = TINY;
    for cmd in [
        "check", "lower", "print", "grad", "run", "plan", "build", "train", "sample", "score",
        "export", "encode", "new", "fit", "download", "app", "skill",
    ] {
        let out = frugl(&["help", cmd]);
        assert!(out.status.success(), "{cmd}: {out:?}");
        let help = String::from_utf8(out.stdout).unwrap();
        assert!(
            help.starts_with(&format!("usage:\n  frugl {cmd} ")),
            "{cmd}: {help}"
        );
        assert!(!help.contains("frugl help,"), "{cmd}: {help}");
        for args in [&[cmd, "--help"][..], &[cmd, tiny, "-h"]] {
            let out = frugl(args);
            assert!(out.status.success(), "{args:?}: {out:?}");
            assert_eq!(String::from_utf8(out.stdout).unwrap(), help, "{args:?}");
        }
    }
    let train = String::from_utf8(frugl(&["help", "train"]).stdout).unwrap();
    assert!(
        train.contains("\noptions for train:\n  --steps N "),
        "{train}"
    );
    assert!(!train.contains("options for sample"), "{train}");
}

#[test]
fn version_prints_version_and_succeeds() {
    for args in [&["--version"][..], &["-V"], &["version"]] {
        let out = frugl(args);
        assert!(out.status.success(), "{args:?}: {out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_eq!(stdout, format!("frugl {}\n", env!("CARGO_PKG_VERSION")));
    }
}

/// `frugl skill` prints the page for coding agents as it is in the docs, and
/// the first lines of the help name it.
#[test]
fn skill_prints_the_page_for_agents() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read = |file: &str| std::fs::read_to_string(root.join(file)).unwrap();
    let page = read("docs/skills/frugl/SKILL.md");
    assert_eq!(stdout(frugl(&["skill"])), page);
    let model = read("docs/skills/frugl/model.md");
    assert_eq!(stdout(frugl(&["skill", "model"])), model);
    assert!(!frugl(&["skill", "x"]).status.success());
    let help = stdout(frugl(&["help"]));
    let line = help.lines().nth(1).unwrap();
    assert!(
        line.contains("Coding agents") && line.contains("`frugl skill`"),
        "{line}"
    );
    // Agents load a skill by its description, of at most 1,024 characters.
    let about = page.lines().find_map(|l| l.strip_prefix("description: "));
    let about = about.unwrap();
    assert!(about.chars().count() < 1024 && !about.contains(": "));
    for word in ["sort", "classify", "extract", "fields", "questions"] {
        assert!(about.contains(word), "{word}");
    }
}

/// The complete program of `frugl skill model` passes `frugl check` without a
/// warning, is in the style of `frugl fmt` and learns from a text. What its
/// comment says of the mask and what the page says of the loss is true.
#[test]
fn the_program_of_the_skill_trains() {
    let page = stdout(frugl(&["skill", "model"])).replace("\r\n", "\n");
    let mut programs = page.split("```frugl\n").skip(1);
    let program = programs.next().unwrap().split("```").next().unwrap();
    assert!(programs.next().is_none(), "the page has one program");
    let dir = folder("cli-skill");
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    std::fs::copy(tiny.join("rhymes.txt"), dir.join("train.txt")).unwrap();
    std::fs::copy(tiny.join("rhymes_val.txt"), dir.join("val.txt")).unwrap();
    let path = dir.join("model.frugl");
    let run = |text: &str, args: &[&str]| {
        std::fs::write(&path, text).unwrap();
        frugl(&[&[args[0], path.to_str().unwrap()], &args[1..]].concat())
    };
    let out = run(program, &["check"]);
    assert!(out.status.success() && out.stderr.is_empty(), "{out:?}");
    let out = run(program, &["fmt", "--check"]);
    assert!(out.status.success(), "{out:?}");

    let out = stdout(run(program, &["train", "--steps", "40"]));
    let loss = |step: &str| -> f64 {
        let mut rows = out.lines().map(|l| l.split_whitespace());
        let mut row = rows.find(|r| r.clone().next() == Some(step)).unwrap();
        row.nth(1).unwrap().parse().unwrap()
    };
    assert!(loss("40") < loss("1") - 1.0, "{out}");

    let with = |old: &str, new: &str| {
        assert_eq!(program.matches(old).count(), 1, "{old}");
        let out = run(&program.replace(old, new), &["check"]);
        String::from_utf8(out.stderr).unwrap()
    };
    let err = with("score = causal_mask(score); ", "score = score; ");
    assert!(err.contains("can see the letters it has to guess"), "{err}");
    let err = with("forward(model, batch.idx)", "logits");
    assert!(err.contains("unknown name `logits`"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Plain `frugl` says what you can do with it, lists the commands and says
/// where the options are.
#[test]
fn no_command_lists_the_commands() {
    let out = frugl(&[]);
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.starts_with("Train your own AI model on your computer."),
        "{stderr}"
    );
    assert!(stderr.contains("Run `frugl app` to "), "{stderr}");
    assert!(
        stderr.contains("\nusage: frugl COMMAND FILE [options]\n"),
        "{stderr}"
    );
    assert!(stderr.contains("\n  train    "), "{stderr}");
    assert!(
        stderr.ends_with("\nRun `frugl help COMMAND` for the options of one command\n"),
        "{stderr}"
    );
    assert!(stderr.lines().count() < 20, "{stderr}");
}

/// An unknown command gets a short error with the closest command, not
/// the whole usage. A known one without its file says so.
#[test]
fn unknown_command_is_a_short_error() {
    let cases = [
        (
            &["trian"][..],
            "error: unknown command `trian`\ndid you mean `train`? Run `frugl --help` for the commands\n",
        ),
        (
            &["trian", "x.frugl"],
            "error: unknown command `trian`\ndid you mean `train`? Run `frugl --help` for the commands\n",
        ),
        (
            &["fly"],
            "error: unknown command `fly`\nRun `frugl --help` for the commands\n",
        ),
        (
            &["scroe"],
            "error: unknown command `scroe`\ndid you mean `score`? Run `frugl --help` for the commands\n",
        ),
        (
            &["train"],
            "error: `train` needs a file, see `frugl help train`\n",
        ),
        (
            &["score"],
            "error: `score` needs a file, see `frugl help score`\n",
        ),
        (
            &["train", "x.frugll"],
            &format!("error: {}\n", missing("x.frugll")),
        ),
        (
            &["chat"],
            "error: `chat` needs a Hugging Face model's id or directory, or a .frugl program, \
             see `frugl help chat`\n",
        ),
        (
            &["serve", "no-such-dir"],
            &format!(
                "error: {}\n\
                 frugl serve takes a Hugging Face model's id, such as \
                 HuggingFaceTB/SmolLM2-135M-Instruct, which it downloads, or a directory with the \
                 model's files\n",
                missing("no-such-dir")
            ),
        ),
        (
            &["new", "no/such/config.json"],
            &format!("error: {}\n", missing("no/such/config.json")),
        ),
    ];
    for (args, want) in cases {
        let out = frugl(args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?}");
        assert_eq!(String::from_utf8(out.stderr).unwrap(), want, "{args:?}");
    }
}

/// A model directory without some of its files is an error that names
/// them all and the files that are needed.
#[test]
fn a_model_directory_names_its_missing_files() {
    let dir = folder("cli-model-dir");
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 2,
        "rms_norm_eps": 1e-05, "vocab_size": 259, "hidden_act": "silu"}"#;
    std::fs::write(dir.join("config.json"), config).unwrap();
    let d = dir.to_str().unwrap();
    let serve = || {
        let out = frugl(&["serve", d, "--backend", "interp"]);
        assert_eq!(out.status.code(), Some(1));
        String::from_utf8(out.stderr).unwrap()
    };
    let needs = "frugl serve needs these files from the model's Hugging Face page: config.json, \
                 model.safetensors, tokenizer.json, tokenizer_config.json. Weights split across \
                 several files need model.safetensors.index.json and every file it names\n";
    assert_eq!(
        serve(),
        format!(
            "error: {d} has no model.safetensors and no tokenizer.json and no \
             tokenizer_config.json. {needs}"
        )
    );
    std::fs::write(dir.join("model.safetensors.index.json"), "{}").unwrap();
    std::fs::write(dir.join("chat_template.jinja"), "").unwrap();
    assert_eq!(
        serve(),
        format!("error: {d} has no tokenizer.json. {needs}")
    );
    // The repository of Qwen 4 has the two files in a directory.
    let compat = dir.join("tokenizer-compat");
    std::fs::create_dir(&compat).unwrap();
    for f in ["tokenizer.json", "chat_template.jinja"] {
        std::fs::write(compat.join(f), "").unwrap();
    }
    let e = serve();
    assert!(!e.contains("has no tokenizer.json"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl check` lists the params of each optimizer group.
#[test]
fn check_lists_the_params_of_each_group() {
    let gpt = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/gpt_3m.frugl");
    let out = frugl(&["check", gpt]);
    let out = stdout(out);
    let groups: Vec<&str> = out.lines().skip(1).collect();
    assert_eq!(
        groups,
        [
            "  group 1: ln1_w, ln1_b, qkv_b, attn_b, ln2_w, ln2_b, fc_b, proj_b, lnf_w, lnf_b",
            "  not checked: the files. `frugl train` checks before it starts",
        ]
    );
}

/// `frugl lower --step` prints the step of the train block's optimizer and
/// names the groups with another optimizer, which it does not print.
#[test]
fn lower_step_names_the_steps_it_leaves_out() {
    let muon = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/muon/muon.frugl"
    );
    let out = frugl(&["lower", muon, "--step"]);
    assert!(out.status.success(), "{out:?}");
    assert!(
        String::from_utf8(out.stdout)
            .unwrap()
            .contains("update/AdamW")
    );
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert_eq!(
        stderr,
        format!(
            "note: group 1 uses `Muon`, which is not printed: qkv_w, attn_w, fc_w, proj_w\n\
             note: `frugl grad {muon}` prints the step of every param\n"
        )
    );
    let tiny = TINY;
    let out = frugl(&["lower", tiny, "--step"]);
    assert!(out.status.success() && out.stderr.is_empty(), "{out:?}");
}

/// `frugl check` builds a step that declares the type of its param, so that
/// a stacked param it cannot update is reported before training.
#[test]
fn check_reports_a_param_that_a_typed_step_cannot_update() {
    let muon = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/muon/muon.frugl"
    );
    let out = frugl(&["check", muon]);
    let stdout = stdout(out);
    assert!(
        stdout.contains("  group 1 with Muon: qkv_w, attn_w, fc_w, proj_w\n"),
        "{stdout}"
    );

    let src = std::fs::read_to_string(muon).unwrap();
    let all = "for qkv_w, attn_w, fc_w, proj_w;";
    assert!(src.contains(all));
    let bad = src.replace(all, "for qkv_w, attn_w, fc_w, proj_w, ln1_w;");
    let dir = folder("cli-muon");
    let path = dir.join("bad.frugl");
    std::fs::write(&path, bad).unwrap();
    let out = frugl(&["check", path.to_str().unwrap()]);
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains(
            "cannot build the training step: optimizer `Muon` has no step for param `ln1_w.0` \
             of type f32[32]"
        ),
        "{stderr}"
    );
    assert!(
        stderr.contains("leave `ln1_w` out of the params of `Muon`"),
        "{stderr}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl check` accepts the nanoGPT with Muon and lists the params that Muon
/// updates. To do so it builds the step of each layer of each stacked matrix.
/// It needs no data.
#[test]
fn nanogpt_with_muon_builds_its_step() {
    let nanogpt = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/muon/nanogpt.frugl"
    );
    let out = frugl(&["check", nanogpt]);
    let stdout = stdout(out);
    assert!(
        stdout.contains("  group 1: ln1, ln2, lnf\n  group 2 with Muon: qkv, out, up, down\n"),
        "{stdout}"
    );
}

/// `frugl parts` lists the parts and prints the source of one, which a
/// program can hold as it is.
#[test]
fn parts_are_listed_and_printed() {
    let out = frugl(&["parts"]);
    let listed = stdout(out);
    assert!(
        listed.contains("\n  fn linear[..N, I, O](x: f32[..N, I], w: f32[O, I]) -> f32[..N, O]\n"),
        "{listed}"
    );
    for (name, src) in frugl_front::PARTS {
        assert!(listed.contains(&format!(" {name}")), "{listed}");
        let out = frugl(&["parts", name]);
        assert_eq!(String::from_utf8(out.stdout).unwrap(), src);
    }
    let two = stdout(frugl(&["parts", "attention", "norm"]));
    assert!(
        two.contains("}\n\n//") && two.contains("\nfn norm["),
        "{two}"
    );
    let out = frugl(&["parts", "relu"]);
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains(
            "no part is called `relu`, there are linear, norm, layernorm, gelu, silu, attention and AdamW"
        ),
        "{stderr}"
    );
}

/// `--set` with a name that the graph does not have lists those it has.
#[test]
fn set_names_the_inputs_of_the_graph() {
    let tiny = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/tiny/tiny.frugl"
    );
    let out = frugl(&["run", tiny, "--set", "x=0"]);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(
        err.contains("no declaration named `x`, write --set idx=... or --set tgt=..."),
        "{err}"
    );
}

/// The names example calls the parts and the program behind the web pages has
/// them written out. Both compile to the same C. Its comments say where in
/// the program a value comes from, so they differ.
#[test]
fn names_with_parts_is_the_program_with_every_part_written_out() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = folder("cli-parts");
    let code = |src: &str| {
        let prog = dir.join("names.frugl");
        std::fs::write(&prog, src).unwrap();
        let (prog, to) = (prog.to_str().unwrap(), dir.to_str().unwrap());
        let out = frugl(&["build", prog, "-o", to, "--name", "names"]);
        assert!(out.status.success(), "{out:?}");
        let c = std::fs::read_to_string(dir.join("names.c")).unwrap();
        let mut parts = c.split("/*");
        let mut code = parts.next().unwrap().to_string();
        for part in parts {
            code += part.split_once("*/").unwrap().1;
        }
        code
    };
    let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap();
    let short = read("examples/names/names.frugl");
    let long = code(&read("docs/teach/names.frugl"));
    assert!(code(&short) == long, "the two programs differ");
    let other = short.replace("b2 = 0.99,", "b2 = 0.999,");
    assert!(code(&other) != long);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl check` and `frugl train` say when nothing evaluates the held-out
/// data. The command that `--save` ends with samples the saved model, also
/// when the names of its files need quotes.
#[cfg(unix)]
#[test]
fn notes_give_lines_that_work() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let dir = folder("cli-it's here");
    rhymes(&dir);
    let src = std::fs::read_to_string(tiny.join("tiny.frugl")).unwrap();
    let eval = "  eval      every 50 on val batches 4;\n";
    assert!(src.contains(eval));
    let (prog, saved) = (dir.join("p.frugl"), dir.join("p.bin"));
    std::fs::write(&prog, src.replace(eval, "")).unwrap();
    let (path, saved) = (prog.to_str().unwrap(), saved.to_str().unwrap());
    let note = "note: nothing tests your model on `val`, add `eval every 20 on val batches 4;` \
                to see how it does\n";
    let out = frugl(&["check", path]);
    assert_eq!(String::from_utf8(out.stderr).unwrap(), note);
    let stdout = String::from_utf8(out.stdout).unwrap();
    let unchecked = "\n  not checked: the files and the budget of 64.00 MiB. \
                     `frugl train` checks before it starts\n";
    assert!(stdout.ends_with(unchecked), "{stdout}");
    // A run of few steps evaluates after each one.
    let few = dir.join("few.frugl");
    let few_steps = src.replace(eval, "").replace("steps     200;", "steps 5;");
    std::fs::write(&few, few_steps).unwrap();
    let out = frugl(&["check", few.to_str().unwrap()]);
    let every = note.replace("every 20", "every 1");
    assert_eq!(String::from_utf8(out.stderr).unwrap(), every);

    let short = ["--backend", "interp", "--f32", "--steps", "1"];
    let out = frugl(
        &[
            &["train", path, "--sample", "0", "--save", saved],
            &short[..],
        ]
        .concat(),
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8(out.stderr).unwrap(), note);
    let stdout = String::from_utf8(out.stdout).unwrap();
    let line = stdout.lines().last().unwrap();
    let args = line.strip_prefix("more text: frugl ").expect(line);
    let sampled = Command::new("sh")
        .arg("-c")
        .arg(format!("\"$0\" {args} --backend interp --tokens 3"))
        .arg(env!("CARGO_BIN_EXE_frugl"))
        .output()
        .unwrap();
    assert!(sampled.status.success(), "{line}: {sampled:?}");

    std::fs::write(&prog, &src).unwrap();
    assert!(frugl(&["check", path]).stderr.is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `train` and `check` warn of a model that sees the letters it has to guess
/// and go on. They say nothing of one that does not.
#[test]
fn a_model_that_sees_its_targets_gets_a_warning() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let dir = folder("cli-peek");
    rhymes(&dir);
    let src = std::fs::read_to_string(tiny.join("tiny.frugl")).unwrap();
    let scores = "q @ k.T * (1.0 / sqrt(HS))";
    let open = src.replace(&format!("causal_mask({scores})"), scores);
    let prog = dir.join("p.frugl");
    let path = prog.to_str().unwrap();
    let warning = format!(
        "{path}:47:11: warning: your model can see the letters it has to guess, so the loss \
         will look good and the text will be nonsense\n \
         47 |   let p = softmax({scores}, -1);           // [B,NH,T,T]\n    \
         |           {}\n  = note: write `softmax(causal_mask(...), -1)`, with the mask \
         inside the softmax\n",
        "^".repeat(scores.len() + "softmax(, -1)".len())
    );
    for (src, want) in [(&src, ""), (&open, &warning[..])] {
        std::fs::write(&prog, src).unwrap();
        let steps = [
            "--backend",
            "interp",
            "--f32",
            "--steps",
            "1",
            "--sample",
            "0",
        ];
        for args in [vec!["check", path], [&["train", path][..], &steps].concat()] {
            let out = frugl(&args);
            assert!(out.status.success(), "{args:?}: {out:?}");
            assert_eq!(String::from_utf8(out.stderr).unwrap(), want, "{args:?}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `check` warns of a param that the loss does not use and `plan` says where
/// the budget is that is too small. A budget from the command line has no
/// place in the program.
#[test]
fn unused_params_and_small_budgets_have_a_place() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny/tiny.frugl");
    let dir = folder("cli-place");
    let src = std::fs::read_to_string(tiny).unwrap();
    let src = src
        .replace(
            "  param wpe:",
            "  param extra: f32[C] = zeros;\n  param wpe:",
        )
        .replace("64 MiB", "20 KiB");
    let prog = dir.join("p.frugl");
    std::fs::write(&prog, src).unwrap();
    let path = prog.to_str().unwrap();
    let out = frugl(&["check", path]);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        format!(
            "{path}:11:9: warning: the loss does not use param `extra`, so it learns nothing\n \
             11 |   param extra: f32[C] = zeros;\n    |         ^^^^^\n"
        )
    );
    let too_big = "training step does not fit: budget 20.00 KiB, smallest plan ";
    for (args, at) in [
        (vec!["plan", path], ":83:3"),
        (vec!["plan", path, "--budget", "20KiB"], ""),
    ] {
        let err = String::from_utf8(frugl(&args).stderr).unwrap();
        let want = format!("error: {path}{at}: {too_big}");
        assert!(err.starts_with(&want), "{err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A program that reads stderr gets the same text from a slow computer as from a fast
/// one. This search takes longer than the 2 seconds after which a person at a terminal
/// hears that it still runs.
#[test]
fn a_slow_plan_adds_no_line_for_a_program() {
    let dir = folder("cli-slow-plan");
    let src = std::fs::read_to_string(TINY).unwrap();
    let prog = dir.join("p.frugl");
    std::fs::write(&prog, src.replace("const L = 2;", "const L = 24;")).unwrap();
    let out = frugl(&["plan", prog.to_str().unwrap(), "--budget", "1MiB"]);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.starts_with("error: "), "{err}");
    assert!(!err.contains("searching for"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every relative link of the README is a file that release.yml packs or a
/// link that it turns into one to GitHub.
#[test]
fn the_packed_readme_links_to_packed_files() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read = |file: &str| std::fs::read_to_string(root.join(file)).unwrap();
    let release = read(".github/workflows/release.yml");
    let turned = release.split_once(r"#]\((").unwrap().1;
    let turned = turned.split_once(")#").unwrap().0.replace('\\', "");
    let turned: Vec<&str> = turned.split('|').collect();
    let packed = ["LICENSE", "NOTICE.md", "examples", "assets", "docs/img"];
    for link in read("README.md").split("](").skip(1) {
        let link = link.split([')', '#']).next().unwrap();
        let ok = link.is_empty()
            || link.contains("://")
            || turned.iter().chain(&packed).any(|p| link.starts_with(p));
        assert!(ok, "release.yml neither packs {link} nor links to it");
    }
}

/// Asserts that the error `text` says why a step fits neither on two GPUs nor on
/// one, with the smallest plan there.
fn both_reasons(text: &str) {
    let (two, one) = text.split_once("\non one GPU: ").expect(text);
    assert!(
        two.contains("the step fits neither on one GPU nor on two\n"),
        "{text}"
    );
    assert!(
        two.contains("\nsplit over two GPUs with ")
            || two.contains("\na split over two GPUs needs "),
        "{text}"
    );
    let start = "training step does not fit: budget 100.00 KiB, smallest plan ";
    assert!(one.starts_with(start), "{text}");
    assert!(one.contains("\n  recomputing "), "{text}");
}

/// What a split does with `allow store int8 for optimizer`.
const NO_INT8: &str = "note: a split over two GPUs keeps the optimizer state in f32, so `store \
                       int8 for optimizer` is ignored\n";

/// `frugl plan --devices 2` prints the plan of a copy for each GPU, or that of
/// each half of a split, and says which `allow` clauses count for nothing.
#[test]
fn plan_devices_names_the_allow_clauses_that_it_ignores() {
    let dir = folder("cli-allow");
    let src = include_str!("../../../examples/tiny/tiny.frugl");
    let file = dir.join("allow.frugl");
    let int8 = "store int8 for optimizer;";
    assert!(src.contains(int8));
    let plan = |allow: &str, budget: &str| {
        std::fs::write(&file, src.replacen(int8, allow, 1)).unwrap();
        let args = ["--backend", "cuda", "--devices", "2", "--budget", budget];
        let out = frugl(&[&["plan", file.to_str().unwrap()][..], &args].concat());
        assert!(out.status.success(), "{out:?}");
        let [text, notes] = [out.stdout, out.stderr].map(|s| String::from_utf8(s).unwrap());
        // A slow machine also hears that the search goes on.
        let notes = notes.split_inclusive('\n');
        [
            text,
            notes.filter(|l| !l.starts_with("searching ")).collect(),
        ]
    };
    let [text, notes] = plan(int8, "64MiB");
    assert!(
        text.contains("a copy of the step on each of 2 GPUs"),
        "{text}"
    );
    assert_eq!(notes, "");
    let [text, notes] = plan(int8, "620KiB");
    assert!(text.contains("GPU 1, layer 1: "), "{text}");
    assert!(notes.starts_with(NO_INT8), "{notes}");
    // This one stores activations in bf16.
    assert!(
        notes.contains("the last digits of the losses can"),
        "{notes}"
    );
    let [text, notes] = plan("store bf16 for optimizer;", "620KiB");
    let ignored = "`store bf16 for optimizer` is not supported yet, so it is ignored\n";
    assert!(text.starts_with(ignored), "{text}");
    assert!(!notes.contains("int8"), "{notes}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl plan --devices 2` counts what a copy runs for each batch, which can
/// take more than the step on one GPU, as `frugl train` does.
#[test]
fn plan_devices_counts_what_each_copy_runs() {
    let dir = folder("cli-copies");
    let src = include_str!("../../../examples/tiny/tiny.frugl");
    let file = dir.join("two.frugl");
    let two = src.replacen("  steps ", "  accumulate 2;\n  steps ", 1);
    std::fs::write(&file, two).unwrap();
    // The smallest budget that a copy fits in, which the refusal names last.
    let least = |devices: &str| {
        let args = ["plan", file.to_str().unwrap(), "--backend", "cuda"];
        let more = ["--devices", devices, "--budget", "100KiB"];
        let out = frugl(&[&args[..], &more].concat());
        assert!(!out.status.success(), "{out:?}");
        let said = String::from_utf8(out.stderr).unwrap();
        let (_, named) = said.rsplit_once("smallest budget that fits is ").unwrap();
        let named = named.split_once('(').unwrap().1;
        named
            .split_once(" bytes)")
            .unwrap()
            .0
            .parse::<u64>()
            .unwrap()
    };
    let [one, two] = ["1", "2"].map(least);
    assert!(two > one, "{two} on two GPUs, {one} on one");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl plan --devices 2` says why it has no plan.
#[test]
fn a_step_that_cannot_be_split_says_why() {
    let dir = folder("cli-unsplit");
    let src = include_str!("../../../examples/tiny/tiny.frugl");
    let file = dir.join("one.frugl");
    for layers in ["const L = 2;", "const L = 1;"] {
        std::fs::write(&file, src.replacen("const L = 2;", layers, 1)).unwrap();
        let args = ["--backend", "cuda", "--devices", "2", "--budget", "100KiB"];
        let out = frugl(&[&["plan", file.to_str().unwrap()][..], &args].concat());
        assert!(!out.status.success(), "{out:?}");
        both_reasons(&String::from_utf8(out.stderr).unwrap());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Running a command on a file of the wrong kind names the kinds it takes.
#[test]
fn wrong_file_kinds_are_named() {
    let mlp = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/compiler/mlp.fgir");
    let readme = concat!(env!("CARGO_MANIFEST_DIR"), "/../../README.md");
    let cases = [
        (
            &["train", mlp][..],
            format!("error: `train` needs a .frugl program, got `{mlp}`\n"),
        ),
        (
            &["check", readme],
            format!("error: `check` needs a .frugl program or a .fgir graph, got `{readme}`\n"),
        ),
    ];
    for (args, want) in cases {
        let out = frugl(args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert_eq!(String::from_utf8(out.stderr).unwrap(), want, "{args:?}");
    }
}

/// `check` and `print` refuse what they would not read, such as a second
/// file, which would seem to be right.
#[test]
fn check_and_print_take_one_file() {
    let mlp = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/compiler/mlp.fgir");
    for cmd in ["check", "print"] {
        assert!(frugl(&[cmd, mlp]).status.success());
        let out = frugl(&[cmd, mlp, "other.fgir"]);
        assert!(!out.status.success() && out.stdout.is_empty(), "{out:?}");
        let want = format!("error: {cmd} takes only one file, got `other.fgir` too\n");
        assert_eq!(String::from_utf8(out.stderr).unwrap(), want);
    }
}

/// An unknown option gets the closest option of its command, if one is
/// close, and else the way to a newer frugl.
#[test]
fn unknown_option_suggests_the_closest() {
    let tiny = TINY;
    let cases = [
        (
            &["train", tiny, "--stps", "10"][..],
            "error: unknown option `--stps`\ndid you mean `--steps`? Run `frugl help train` for its options\n",
        ),
        (
            &["sample", tiny, "--token", "5"],
            "error: unknown option `--token`\ndid you mean `--tokens`? Run `frugl help sample` for its options\n",
        ),
        (
            &["build", tiny, "--emitmain"],
            "error: unknown option `--emitmain`\ndid you mean `--emit-main`? Run `frugl help build` for its options\n",
        ),
        (
            &["plan", tiny, "--fast"],
            concat!(
                "error: unknown option `--fast`\nRun `frugl help plan` for its options\nThis is frugl ",
                env!("CARGO_PKG_VERSION"),
                ". Does a guide show the option? Then get the newest: https://ambujone.github.io/frugl/install.html#the-newest-code\n"
            ),
        ),
    ];
    for (args, want) in cases {
        let out = frugl(args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert_eq!(String::from_utf8(out.stderr).unwrap(), want, "{args:?}");
    }
}

/// `train` checks its program and options before it does any work.
#[test]
fn train_rejects_what_it_cannot_run() {
    let dir = folder("cli-reject");
    let tiny = TINY;
    let empty = dir.join("empty.frugl");
    std::fs::write(&empty, "").unwrap();
    let empty = empty.to_str().unwrap();
    let cases = [
        (
            &["train", tiny, "--steps", "0"][..],
            "error: --steps must be a positive integer\n".to_string(),
        ),
        (
            &["train", empty],
            format!("error: `{empty}` has no train block\n"),
        ),
        (
            &["train", tiny, "--learning_rate", "1e-4"],
            "error: train takes no `--learning_rate`. The program sets the learning rate, as in \
             `optimizer AdamW(lr = 1e-3);`\n"
                .to_string(),
        ),
        (
            &["train", tiny, "--budget", "12"],
            "error: bad --budget `12`: that is 12 bytes, write `12GiB`\n".to_string(),
        ),
    ];
    for (args, want) in cases {
        let out = frugl(args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?}");
        assert_eq!(String::from_utf8(out.stderr).unwrap(), want, "{args:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A file that cannot be read gets the system's message without its
/// error code.
#[test]
fn file_errors_leave_out_the_error_code() {
    let tiny = TINY;
    let out = frugl(&["sample", tiny, "--load", "nope.bin"]);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        "error: nope.bin: No such file or directory. `frugl train` writes this file with --save\n"
    );
    let out = frugl(&["sample", tiny, "--load", "my ai/learned.safetensors"]);
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        "error: my ai/learned.safetensors: No such file or directory. `frugl train 'my ai'` \
         writes it. If that runs already wait for it with `frugl status 'my ai' --wait 60`\n"
    );
}

/// Evaluation of long rows takes more memory on a GPU than the smallest step.
/// The one budget that a refusal names fits the whole run, with the optimizer
/// state stored as the program allows. With weights in host memory
/// evaluation takes more, as it copies them to the GPU too. A GRPO run also
/// has room to write text, which takes the most here.
#[test]
fn the_budget_that_a_refusal_names_fits_the_run() {
    let frozen = [
        "allow     store int8 for optimizer",
        "freeze    wte, qkv_w, fc_w, proj_w;\n  store     bf16 for frozen",
    ];
    let int8 = "optimizer state stored in int8";
    named_budget_fits("named", &tiny_on_long_rows(&[]), int8);
    let host = "beside 24.00 KiB of frozen weights";
    named_budget_fits("waits", &tiny_on_long_rows(&[frozen]), host);

    let golden = include_bytes!("../../frugl-train/tests/finetune_golden.json");
    let golden = Json::parse(golden).unwrap();
    let config = golden.get("gemma3").unwrap().get("config").unwrap();
    let dir = folder("cli-named");
    let [from, to] = ["config.json", "p.frugl"].map(|f| dir.join(f).to_str().unwrap().to_string());
    std::fs::write(&from, config.as_str().unwrap()).unwrap();
    let grpo = ["--grpo", "--batch", "2", "--context", "1024"];
    let new = frugl(&[&["new", &from, "-o", &to][..], &grpo].concat());
    assert!(new.status.success(), "{new:?}");
    // One row is enough for a plan.
    let src = std::fs::read_to_string(&to).unwrap();
    assert!(src.contains("const B = 2;"), "{src}");
    let src = src.replace("const B = 2;", "const B = 1;");
    std::fs::remove_dir_all(&dir).unwrap();
    named_budget_fits("grpo", &src, "freed in layer 0");
}

/// The plan of a run with a reward counts the caches of its replies in f16 on
/// CUDA, as the run stores them. In f32 only 208 of the 256 replies fit.
#[test]
fn plan_counts_the_caches_of_replies_as_the_run_stores_them() {
    let src = include_str!("../../../examples/grpo/grpo.frugl");
    assert!(src.contains("accumulate 4;"), "{src}");
    let src = src.replace("accumulate 4;", "accumulate 32;");
    let name = format!("frugl-cli-replies-{}.frugl", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, src).unwrap();
    let plan = |budget: &str| {
        let path = path.to_str().unwrap();
        frugl(&["plan", path, "--backend", "cuda", "--budget", budget])
    };
    let [all, few] = ["1.6GiB", "1GiB"].map(plan);
    std::fs::remove_file(&path).unwrap();
    for (run, fewer) in [(all, false), (few, true)] {
        assert!(run.status.success(), "{run:?}");
        let text = String::from_utf8(run.stdout).unwrap();
        let note = "sampling 256 rows at once does not fit in the budget";
        assert_eq!(text.contains(note), fewer, "{text}");
    }
}

/// examples/tiny with rows of 2048 tokens and `changes` made to it.
fn tiny_on_long_rows(changes: &[[&str; 2]]) -> String {
    let mut src = include_str!("../../../examples/tiny/tiny.frugl").to_string();
    let long = [
        ["maxT = 16;", "maxT = 2048;"],
        ["const T = 16;", "const T = 2048;"],
        ["const L = 2;", "const L = 1;"],
        ["const B = 8;", "const B = 4;"],
        ["store bf16 for activations, ", ""],
    ];
    for [from, to] in long.iter().chain(changes) {
        assert!(src.contains(from), "{from}");
        src = src.replace(from, to);
    }
    src
}

/// Checks that `frugl plan` accepts the budget that its refusal of the program
/// `src` names and nothing less. The plan in it says `said`.
fn named_budget_fits(name: &str, src: &str, said: &str) {
    let name = format!("frugl-cli-{name}-{}.frugl", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, src).unwrap();
    let plan = |budget: &str| {
        let path = path.to_str().unwrap();
        frugl(&["plan", path, "--backend", "cuda", "--budget", budget])
    };
    let refused = plan("1KiB");
    assert!(!refused.status.success(), "{refused:?}");
    let refused = String::from_utf8(refused.stderr).unwrap();
    let want = " of working memory for what runs beside the step, such as evaluation, more than the \
                step takes\n";
    assert!(refused.contains(want), "{refused}");
    let (_, named) = refused
        .split_once("the smallest budget that fits is ")
        .unwrap();
    let named = named.split_once('(').unwrap().1;
    let named: u64 = named.split_once(" bytes)").unwrap().0.parse().unwrap();
    let fits = plan(&named.to_string());
    let less = plan(&(named - 1).to_string());
    std::fs::remove_file(&path).unwrap();
    assert!(fits.status.success(), "{fits:?}");
    let fits = String::from_utf8(fits.stdout).unwrap();
    assert!(fits.contains(said), "{fits}");
    assert!(fits.contains(": fits, 0 B to spare\n"), "{fits}");
    assert!(!less.status.success(), "{less:?}");
}

/// A model that writes text from whole logits, as it has no KV cache, does
/// not take more memory for the text than its budget. Without the text it
/// trains in the memory of the step in pieces. `plan` and `train` agree.
#[test]
fn text_that_does_not_fit_the_budget_is_an_error() {
    let dir = folder("cli-text");
    rhymes(&dir);
    let src = r#"
const V = 8192;  const C = 16;  const B = 8;  const T = 128;
model Small {
  param wte:  f32[V, C] = normal(0.02);
  param up:   f32[C, C] = normal(0.2);
  param mix:  f32[T, T] = normal(0.01);
}
fn forward(m: Small, idx: i32[B, T]) -> f32[B, T, V] {
  let x = m.wte[idx];
  let x = x + tanh((softmax(causal_mask(m.mix), -1) @ x) @ m.up.T);
  return x @ m.wte.T;
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train small {
  model     Small;
  data      train = tokens("rhymes.txt", B, T), val = tokens("rhymes_val.txt", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer SGD(lr = 1e-2);
  steps     1;
  eval      every 1 on val batches 1;
  budget    none;
}
"#;
    let path = dir.join("p.frugl");
    std::fs::write(&path, src).unwrap();
    let path = path.to_str().unwrap();
    let train = [
        "train",
        path,
        "--budget",
        "20MiB",
        "--backend",
        "interp",
        "--f32",
    ];
    // Nobody asked for the text, so the run leaves it out, as the plan says.
    let out = frugl(&train);
    assert!(out.status.success(), "{out:?}");
    let err = String::from_utf8(out.stderr).unwrap();
    let note = err
        .lines()
        .find(|l| l.starts_with("note: writing text takes "));
    assert!(
        note.is_some_and(|l| l.contains(", so the run writes none.")),
        "{err}"
    );
    let plan = frugl(&["plan", path, "--budget", "20MiB"]);
    let plan = String::from_utf8(plan.stdout).unwrap();
    assert!(plan.contains(note.unwrap()), "{plan}");
    let asked = [&train[..], &["--sample", "1"]].concat();
    let err = String::from_utf8(frugl(&asked).stderr).unwrap();
    let want = "the step fits, but writing text takes ";
    assert!(
        err.contains(want) && err.contains(" with --sample 0\n"),
        "{err}"
    );
    let out = frugl(&[&train[..], &["--sample", "0"]].concat());
    assert!(out.status.success(), "{out:?}");
    // Where the text fits, the run names the memory that it takes.
    let size = (err.split_once(want).unwrap().1).split_once(',').unwrap().0;
    let mut train = train;
    train[3] = "33MiB";
    let out = frugl(&[&train[..], &["--sample", "1"]].concat());
    let text = String::from_utf8(out.stdout).unwrap();
    let line = format!("budget 33.00 MiB: planned {size}. Writing text takes that, the step ");
    assert!(text.contains(&line), "{line}\n{text}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--budget` takes SI and binary units and asks which one a bare `G`
/// means.
#[test]
fn budget_takes_si_and_binary_units() {
    let tiny = TINY;
    for (budget, want) in [
        ("1.5GB", "budget 1.40 GiB: fits"),
        ("64MiB", "budget 64.00 MiB: fits"),
    ] {
        let out = frugl(&["plan", tiny, "--budget", budget]);
        let stdout = stdout(out);
        assert!(stdout.contains(want), "{budget}: {stdout}");
    }
    let out = frugl(&["plan", tiny, "--budget", "2G"]);
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        "error: bad --budget `2G`: unit `G` is ambiguous, use GiB (binary) or GB (SI)\n"
    );
}

/// `--budget` takes a number of bytes without a unit, such as the one a
/// report gives for the smallest plan. It says what it takes when the
/// value is not a size.
#[test]
fn budget_takes_bytes_without_a_unit() {
    let tiny = TINY;
    let out = frugl(&["plan", tiny, "--budget", "100KB"]);
    let stderr = String::from_utf8(out.stderr).unwrap();
    let smallest = "the smallest budget that fits is 497.12 KiB (509056 bytes)";
    assert!(stderr.contains(smallest), "{stderr}");

    let out = frugl(&["plan", tiny, "--budget", "509056"]);
    let stdout = stdout(out);
    assert!(
        stdout.contains("budget 497.12 KiB: fits, 0 B to spare"),
        "{stdout}"
    );
    // This plan stores optimizer state in int8, whose updates are copied.
    let updates = "param and optimizer state updates: 84 of 140 written in place, \
                   56 through a temporary buffer\n";
    assert!(stdout.contains(updates), "{stdout}");
    let out = frugl(&["plan", tiny]);
    let stdout = String::from_utf8(out.stdout).unwrap();
    let updates = "param and optimizer state updates: 84 of 84 written in place\n";
    assert!(stdout.contains(updates), "{stdout}");

    let expected = "expected a size such as 1.5GiB or 64MiB, a byte count like 594304 or none";
    for (budget, why) in [
        ("abc", expected),
        ("", expected),
        ("-5", expected),
        ("0", "the budget must be positive"),
        ("1.5", "a size needs a unit, such as 1.5GiB"),
        (
            "12xyz",
            "invalid number `12xyz`, a size is in B, KB, MB, GB, KiB, MiB or GiB and a product \
             needs its `*`",
        ),
        ("99999999999999999999", "the number of bytes is too large"),
    ] {
        let out = frugl(&["plan", tiny, "--budget", budget]);
        assert_eq!(out.status.code(), Some(1), "{budget}");
        assert_eq!(
            String::from_utf8(out.stderr).unwrap(),
            format!("error: bad --budget `{budget}`: {why}\n")
        );
    }
}

/// `plan --sample` plans generating text: the params, in bf16 unless
/// `--weights f32` asks for f32, a KV cache of the program's T tokens and
/// the transient memory of the prefill and next-token models. It refuses
/// a budget they do not fit in.
/// `frugl plan --rows N` also plans sampling N rows at once in the
/// training step's memory, and fails if that does not fit the budget.
#[test]
fn plan_rows_plans_sampling_in_the_training_step() {
    let tiny = TINY;
    let out = frugl(&["plan", tiny, "--rows", "64"]);
    let stdout = stdout(out);
    let tail = "budget 64.00 MiB: fits, 62.78 MiB to spare\n\
                sampling 64 rows at once: 1.38 MiB for their caches and working memory, 1.69 MiB \
                in all\n";
    assert!(stdout.ends_with(tail), "{stdout}");
    let out = frugl(&["plan", tiny, "--rows", "64", "--budget", "1MiB"]);
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8(out.stdout).unwrap();
    let line = "sampling 64 rows at once: 1.38 MiB for their caches and working memory, 1.69 MiB \
                in all\n";
    assert!(stdout.ends_with(line), "{stdout}");
    let stderr = String::from_utf8(out.stderr).unwrap();
    let want = format!(
        "error: {tiny}: sampling 64 rows at once does not fit in 1.00 MiB: over by 705.31 KiB\n"
    );
    assert_eq!(stderr, want);

    let mlp = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/compiler/mlp.fgir");
    for (args, err) in [
        (
            &[mlp, "--rows", "2"][..],
            format!("--rows needs a .frugl program, got `{mlp}`"),
        ),
        (
            &[tiny, "--rows", "2", "--sample"],
            "--rows plans sampling in the training step's memory, so it does not go with --sample"
                .into(),
        ),
        (
            &[tiny, "--rows", "0"],
            "bad --rows `0`: expected a whole number above 0".into(),
        ),
    ] {
        let out = frugl(&[&["plan"][..], args].concat());
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert_eq!(
            String::from_utf8(out.stderr).unwrap(),
            format!("error: {err}\n")
        );
    }
}

/// `frugl plan --backend cuda` ends with what the step takes on the GPU in
/// all: the arena, the memory where its matmuls widen weights and what
/// CUDA keeps for itself. The tiny program trains every param, so its
/// matmuls widen nothing, and its own budget still fits.
#[test]
fn plan_on_cuda_counts_memory_outside_the_arena() {
    let tiny = TINY;
    let out = frugl(&["plan", tiny, "--backend", "cuda"]);
    let stdout = stdout(out);
    let line = stdout.lines().find(|l| l.starts_with("total planned"));
    let total = line.and_then(|l| l.split('(').nth(1)?.split(' ').next());
    let all = total.unwrap().parse::<u64>().unwrap() + (512 << 20);
    let tail = format!(
        "on a CUDA GPU {} in all, with 512.00 MiB for CUDA itself\n",
        frugl_plan::fmt_bytes(all)
    );
    assert!(stdout.ends_with(&tail), "{stdout}");
    assert!(stdout.contains("\nbudget 64.00 MiB: fits"), "{stdout}");

    let mlp = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/compiler/mlp.fgir");
    for (args, err) in [
        (
            &[mlp, "--backend", "cuda"][..],
            format!("--backend needs a .frugl program, got `{mlp}`"),
        ),
        (
            &[tiny, "--backend", "cuda", "--sample"],
            "--backend plans the training step, so it does not go with --sample".into(),
        ),
        (
            &[mlp, "--devices", "2"],
            format!("--devices needs a .frugl program, got `{mlp}`"),
        ),
        (
            &[tiny, "--devices", "2", "--sample"],
            "--devices plans the training step, so it does not go with --sample".into(),
        ),
        (
            &[tiny, "--backend", "cuda", "--rows", "2"],
            "--rows does not go with --backend cuda yet".into(),
        ),
        (
            &[tiny, "--backend", "gpu"],
            "--backend needs c, metal, cuda or vulkan".into(),
        ),
        (
            &[tiny, "--backend", "cuda", "--matmul", "bf16"],
            "--matmul needs f32 or f16".into(),
        ),
        (
            &[tiny, "--matmul", "f16"],
            "--matmul needs --backend cuda".into(),
        ),
        (
            &[tiny, "--backend", "c", "--host-memory", "none"],
            "--host-memory needs a size such as 12GiB".into(),
        ),
        (
            &[tiny, "--backend", "metal", "--host-memory", "8GiB"],
            "--host-memory reads frozen weights from the disk, which needs --backend c or \
             --backend cuda"
                .into(),
        ),
        (
            &[
                tiny,
                "--backend",
                "c",
                "--host-memory",
                "8GiB",
                "--budget",
                "1GiB",
            ],
            "with --backend c, --host-memory is the budget of the whole run, leave out --budget"
                .into(),
        ),
        (
            &[
                tiny,
                "--backend",
                "cuda",
                "--devices",
                "2",
                "--host-memory",
                "8GiB",
            ],
            "--host-memory is for a run on one device, leave out --devices".into(),
        ),
        (
            &[tiny, "--backend", "cuda", "--disk", "8GiB"],
            "--disk says how much of the disk the frozen weights take, which needs --backend c"
                .into(),
        ),
        (
            &[tiny, "--backend", "c", "--disk", "none"],
            "--disk needs a size such as 12GiB".into(),
        ),
    ] {
        let out = frugl(&[&["plan"][..], args].concat());
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert_eq!(
            String::from_utf8(out.stderr).unwrap(),
            format!("error: {err}\n")
        );
    }
}

/// The smallest budget that a refusal names for a CUDA step fits when it is
/// typed and a byte less does not. The frozen bf16 weights of the LoRA
/// program take memory outside the arena and the tiny program takes none.
#[test]
fn the_smallest_budget_named_on_cuda_fits() {
    let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    for (program, outside) in [("lora/lora.frugl", true), ("tiny/tiny.frugl", false)] {
        let path = format!("{examples}/{program}");
        let plan = |budget: &str| {
            let out = frugl(&["plan", &path, "--backend", "cuda", "--budget", budget]);
            let stderr = String::from_utf8(out.stderr).unwrap();
            (out.status.success(), stderr)
        };
        let (fits, report) = plan("1KiB");
        assert!(!fits, "{program}");
        assert!(report.contains("not fit: budget 1.00 KiB, "), "{report}");
        assert_eq!(report.contains(" outside the arena\n"), outside, "{report}");
        let named = report.split("smallest budget that fits is ").nth(1);
        let named = named.and_then(|s| s.split('(').nth(1)?.split(' ').next());
        let named: u64 = named.expect(&report).parse().unwrap();

        let (fits, stderr) = plan(&named.to_string());
        assert!(fits, "{program} in {named} bytes: {stderr}");
        let (fits, stderr) = plan(&(named - 1).to_string());
        assert!(!fits, "{program} in {named} bytes less one");
        let size = frugl_plan::fmt_bytes(named);
        let line = format!("smallest plan {size}, over by 1 B\n");
        assert!(stderr.contains(&line), "{stderr}");
    }
}

/// `frugl plan --backend cuda --matmul f16` counts the memory where the
/// step keeps the f16 copies of what its large matmuls read. The plan of
/// `--matmul f32` is the plan without the option.
#[test]
fn plan_with_f16_matmuls_counts_their_copies() {
    let gpt2 = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/gpt2-124m/gpt2.frugl"
    );
    let plan = |args: &[&str]| {
        let out = frugl(&[&["plan", gpt2, "--backend", "cuda"], args].concat());
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let (f32, f16) = (plan(&[]), plan(&["--matmul", "f16"]));
    assert_eq!(f32, plan(&["--matmul", "f32"]));
    // The copies are in the arena and no matmul needs memory for its own.
    // Those of the weights of all matmuls stay from step to step.
    assert!(f16.contains(", f16 copies 235."), "{f16}");
    assert!(!f32.contains("matmuls"), "{f32}");
    assert!(!f16.contains("matmuls"), "{f16}");
}

#[test]
fn plan_sample_checks_the_memory_of_generation() {
    let tiny = TINY;
    let out = frugl(&["plan", tiny, "--sample", "--budget", "1MiB"]);
    let stdout = stdout(out);
    let head = format!(
        "{tiny}: sampling with bf16 weights and a KV cache of 16 tokens, 512 B per token\n\
         persistent            60.75 KiB  (62208 bytes)  params 52.75 KiB, KV cache 8.00 KiB\n\
         prefill, 16 tokens at once:\n"
    );
    assert!(stdout.starts_with(&head), "{stdout}");
    let tail = "total planned         75.00 KiB  (76800 bytes)\n\
                budget 1.00 MiB: fits, 949.00 KiB to spare\n";
    assert!(stdout.ends_with(tail), "{stdout}");

    let f32 = ["plan", tiny, "--sample", "--weights", "f32"];
    let out = frugl(&[&f32[..], &["--budget", "1MiB"]].concat());
    let stdout = self::stdout(out);
    let head = format!(
        "{tiny}: sampling with f32 weights and a KV cache of 16 tokens, 512 B per token\n\
         persistent           113.50 KiB  (116224 bytes)  params 105.50 KiB, KV cache 8.00 KiB\n\
         prefill, 16 tokens at once:\n"
    );
    assert!(stdout.starts_with(&head), "{stdout}");
    assert!(stdout.contains("\nnext token:\n"), "{stdout}");
    let tail = "total planned        127.75 KiB  (130816 bytes)\n\
                budget 1.00 MiB: fits, 896.25 KiB to spare\n";
    assert!(stdout.ends_with(tail), "{stdout}");

    let out = frugl(&[&f32[..], &["--budget", "100KiB"]].concat());
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8(out.stderr).unwrap();
    let head = format!(
        "error: {tiny}: sampling does not fit: budget 100.00 KiB, planned 127.75 KiB, \
         over by 27.75 KiB\n  sampling with f32 weights and a KV cache of 16 tokens, 512 B per token\n"
    );
    assert!(stderr.starts_with(&head), "{stderr}");
    let tail = "  the smallest budget that fits is 127.75 KiB (130816 bytes)\n";
    assert!(stderr.ends_with(tail), "{stderr}");

    let out = frugl(&[&f32[..], &["--budget", "130816"]].concat());
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout.ends_with("budget 127.75 KiB: fits, 0 B to spare\n"),
        "{stdout}"
    );

    let mlp = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/compiler/mlp.fgir");
    let out = frugl(&["plan", mlp, "--sample"]);
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        format!("error: --sample needs a .frugl program, got `{mlp}`\n")
    );
}

/// `--weights q8` and `q4` plan and sample with quantized weights: the
/// plan counts their codes and scales and the params kept in bf16, and
/// the C sampler with the portable GEMM writes the interpreter's text.
#[test]
fn quantized_weights_plan_and_sample() {
    let tiny = TINY;
    let out = frugl(&["plan", tiny, "--sample", "--weights", "q4"]);
    let stdout = stdout(out);
    let head = format!(
        "{tiny}: sampling with q4 weights, 11 of 16 params (2.75 KiB) kept in bf16, \
         and a KV cache of 16 tokens, 512 B per token\n\
         persistent            24.81 KiB  (25408 bytes)  params 16.81 KiB, KV cache 8.00 KiB\n"
    );
    assert!(stdout.starts_with(&head), "{stdout}");
    let out = frugl(&["plan", tiny, "--sample", "--weights", "q8"]);
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("params 29.31 KiB"), "{stdout}");

    let dir = folder("cli-quant");
    let ck = dir.join("tiny.ck");
    let ck = ck.to_str().unwrap();
    let args = ["--steps", "2", "--sample", "0", "--backend", "interp"];
    let out = frugl(&[&["train", tiny, "--save", ck][..], &args[..]].concat());
    assert!(out.status.success(), "{out:?}");
    let sample = |weights: &str, backend: &[&str]| {
        let args = [
            "sample",
            tiny,
            "--load",
            ck,
            "--tokens",
            "30",
            "--weights",
            weights,
        ];
        let out = frugl(&[&args[..], backend].concat());
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    for weights in ["q8", "q4"] {
        let text = sample(weights, &["--backend", "interp"]);
        if have_cc() {
            let c = sample(weights, &["--backend", "c", "--portable-gemm"]);
            assert_eq!(c, text, "{weights}");
        }
    }
    let out = frugl(&["sample", tiny, "--load", ck, "--weights", "q5"]);
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        "error: --weights needs bf16, f16, f32, q8, q4 or ternary\n"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Training without its files names every missing one, in the source
/// where the program names it, and how to get them: the example's fetch
/// script, or the guide for a Hugging Face model's and llm.c's files.
#[test]
fn missing_files_are_all_named_in_their_source() {
    let dir = folder("cli-fetch");
    let tiny = include_str!("../../../examples/tiny/tiny.frugl");
    let prog = dir.join("t.frugl");
    let p = prog.to_str().unwrap();
    let train = |args: &[&str]| {
        let out = frugl(&[&["train", p, "--backend", "interp"][..], args].concat());
        assert_eq!(out.status.code(), Some(1));
        String::from_utf8(out.stderr).unwrap()
    };
    // The error at the `tokens(...)` or `model` clause that names `file`.
    let at = |src: &str, text: &str, what: &str, file: &str| {
        let (n, line) = src
            .lines()
            .enumerate()
            .find(|(_, l)| l.contains(text))
            .unwrap();
        let col = line.find(text).unwrap();
        let end = if text.starts_with("tokens") { ')' } else { ';' };
        let carets = line[col..].find(end).unwrap() + 1;
        format!(
            "{p}:{}:{}: error: cannot find {what} {}\n{:>3} | {line}\n    | {}{}\n",
            n + 1,
            col + 1,
            dir.join(file).display(),
            n + 1,
            " ".repeat(col),
            "^".repeat(carets)
        )
    };
    std::fs::write(&prog, tiny).unwrap();
    let data = [
        ("rhymes.txt", "tokens(\"rhymes.txt\""),
        ("rhymes_val.txt", "tokens(\"rhymes_val.txt\""),
    ];
    let both: String = data
        .iter()
        .map(|(f, text)| at(tiny, text, "the data file", f))
        .collect();
    assert_eq!(train(&[]), format!("{both}error: 2 files are missing\n"));
    std::fs::write(dir.join("fetch.sh"), "").unwrap();
    assert_eq!(
        train(&[]),
        format!(
            "{both}error: 2 files are missing. Run {} to download them\n",
            dir.join("fetch.sh").display()
        )
    );
    std::fs::remove_file(dir.join("fetch.sh")).unwrap();

    // A file given with --data has no place in the source.
    std::fs::write(dir.join("rhymes_val.txt"), "abc").unwrap();
    assert_eq!(
        train(&["--data", "nope.txt"]),
        "error: cannot find the data file nope.txt\n"
    );

    // The checkpoint the model starts from is missing too, unless --load
    // gives one to resume from.
    let model = "model     GPT2;";
    assert!(tiny.contains(model));
    let from = tiny.replace(model, "model     GPT2 from \"w.bin\";");
    std::fs::write(&prog, &from).unwrap();
    let llmc = "They come from llm.c (its dev/data scripts write the token files), \
                and docs/train-from-scratch.md shows how to get them";
    assert_eq!(
        train(&[]),
        format!(
            "{}{}error: 2 files are missing. {llmc}\n",
            at(&from, "model     GPT2 from", "the checkpoint", "w.bin"),
            at(&from, data[0].1, "the data file", data[0].0)
        )
    );
    let hf = tiny.replace(model, "model     GPT2 from \"model.safetensors\";");
    std::fs::write(&prog, hf).unwrap();
    let e = train(&[]);
    assert!(
        e.contains("2 files are missing. They come from a Hugging Face model"),
        "{e}"
    );
    let chats = tiny
        .replace(model, "model     GPT2 from \"model.safetensors\";")
        .replace("rhymes.txt", "chats.jsonl");
    std::fs::write(&prog, chats).unwrap();
    let e = train(&[]);
    assert!(
        e.contains(" files are your examples. For chats `frugl new "),
        "{e}"
    );
    let chats = tiny.replace("rhymes.txt", "chats.jsonl");
    std::fs::write(&prog, chats).unwrap();
    let e = train(&[]);
    assert!(e.contains(" files are your examples, some to learn"), "{e}");
    assert!(e.contains("If you moved them, put them back."), "{e}");
    std::fs::write(&prog, &from).unwrap();
    assert_eq!(
        train(&["--load", "x.ck"]),
        format!(
            "{}error: 1 file is missing\n",
            at(&from, data[0].1, "the data file", data[0].0)
        )
    );

    // Sampling needs the text files, which give the vocabulary, but no
    // token files.
    let sample = || {
        let out = frugl(&["sample", p, "--load", "x.ck", "--backend", "interp"]);
        assert_eq!(out.status.code(), Some(1));
        String::from_utf8(out.stderr).unwrap()
    };
    std::fs::write(&prog, tiny).unwrap();
    let text = at(tiny, data[0].1, "the data file", data[0].0);
    assert_eq!(sample(), format!("{text}error: 1 file is missing\n"));
    let tokens = tiny
        .replace("\"rhymes.txt\"", "\"train.bin\"")
        .replace("\"rhymes_val.txt\"", "\"val.bin\"");
    std::fs::write(&prog, tokens).unwrap();
    assert!(sample().contains("has no tokenizer"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl train` with a home folder where nothing can be written trains
/// and says that it could not keep the compiled step.
#[cfg(unix)]
#[test]
fn train_runs_where_no_step_can_be_kept() {
    let tiny = TINY;
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", tiny, "--steps", "2", "--sample", "5"])
        // Not a folder, so that not even root can write there.
        .env("HOME", "/dev/null/home")
        .env_remove("XDG_CACHE_HOME")
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let stderr = String::from_utf8(out.stderr).unwrap();
    if have_cc() {
        let note = "note: /dev/null/home/.cache/frugl cannot hold the compiled step";
        assert_eq!(stderr.matches(note).count(), 1, "{stderr}");
        assert!(
            stderr.ends_with("compiling the part of the model that writes text...\n"),
            "{stderr}"
        );
        assert!(
            stderr.contains("Set XDG_CACHE_HOME to a folder that can"),
            "{stderr}"
        );
    }
}

/// `frugl train` runs the C step when there is a C compiler and its own
/// kernels with a note when there is none. Both save the same bytes as the
/// interpreter in f32 if the C uses the portable GEMM.
#[test]
fn train_runs_the_c_step_by_default() {
    let tiny = TINY;
    let cache = std::env::temp_dir().join(format!("frugl-cli-cache-{}", std::process::id()));
    let train_with = |path: &str, options: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", tiny, "--steps", "2", "--sample", "0"])
            .args(options)
            .env("PATH", path)
            .env("XDG_CACHE_HOME", &cache)
            .output()
            .unwrap()
    };
    let train = |path: &str| train_with(path, &[]);
    std::fs::create_dir_all(&cache).unwrap();
    let saved = |path: &str, options: &[&str]| {
        let file = cache.join("tiny.frm");
        let out = train_with(
            path,
            &[&["--save", file.to_str().unwrap()], options].concat(),
        );
        assert!(out.status.success(), "{out:?}");
        std::fs::read(file).unwrap()
    };
    // A library for the matrix products promises no bits.
    let own = saved("", &["--portable-gemm"]);
    assert!(own == saved("", &["--portable-gemm", "--threads", "3"]));
    assert!(own == saved("", &["--portable-gemm", "--backend", "c"]));
    if !cfg!(windows) {
        assert!(own == saved("", &["--f32"]));
        if have_cc() {
            let path = std::env::var("PATH").unwrap();
            assert!(own == saved(&path, &["--portable-gemm"]));
        }
    }
    let out = train("");
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout.contains("step ready on frugl's own kernels"),
        "{stdout}"
    );
    if !cfg!(windows) {
        let checked = "16 of 16 gradients, the updates, the plan and frugl's own kernels\nstep";
        assert!(stdout.contains(checked), "{stdout}");
    }
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        format!(
            "note: no C compiler (`{CC}`) found, so frugl uses its own kernels. {}\n",
            frugl_train::CC_HINT
        )
    );
    if have_cc() {
        // The first run says that it compiles the step, which takes
        // seconds. The second loads it from the cache.
        let out = train(&std::env::var("PATH").unwrap());
        assert!(out.status.success(), "{out:?}");
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            stderr.starts_with(&format!("compiling the C step with {CC} (cached in "))
                && stderr.ends_with("frugl)...\n")
                && stderr.lines().count() == 1,
            "{stderr}"
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.contains("C step compiled"), "{stdout}");
        // It checks the compiler on this program before the first step.
        let checked = "checked on a small copy of the program: 16 of 16 gradients, the updates, \
                       the plan and its C code at -O0 with the portable GEMM\nstep  loss\n";
        assert!(stdout.contains(checked), "{stdout}");
        let out = train(&std::env::var("PATH").unwrap());
        assert!(out.status.success(), "{out:?}");
        assert!(out.stderr.is_empty(), "{out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.contains("C step loaded"), "{stdout}");
        assert!(
            stdout.contains("program by an earlier run: 16 of 16"),
            "{stdout}"
        );
    }
    let _ = std::fs::remove_dir_all(&cache);
}

/// On Linux without OpenBLAS `frugl chat` says once how to get it. It says
/// nothing if the user picked the GEMM.
#[cfg(target_os = "linux")]
#[test]
fn chat_says_how_to_get_a_blas() {
    use std::io::Write;
    use std::process::Stdio;
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-no-blas-{}", std::process::id()));
    tiny_chat_model(&dir);
    // A compiler that links no probe finds no CBLAS library.
    fake_program(
        &dir.join("bin"),
        CC,
        &format!(r#"case "$*" in *probe*) exit 1;; esac; PATH="$REAL_PATH"; exec {CC} "$@""#),
    );
    for (blas, notes) in [("auto", 1), ("portable", 0)] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .arg("chat")
            .arg(dir.join("model"))
            .args(["--backend", "c", "--tokens", "2"])
            .env("PATH", path_with(&dir.join("bin")))
            .env("REAL_PATH", std::env::var("PATH").unwrap())
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .env("FRUGL_BLAS", blas)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(b"ping\nping\n").unwrap();
        drop(stdin);
        let out = child.wait_with_output().unwrap();
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success(), "{err}");
        let said = err.matches("sudo apt install libopenblas-dev\n").count();
        assert_eq!(said, notes, "{blas}: {err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// frugl compiles a step and tries a CBLAS library in new folders that only
/// this user can open, also when the names it tries first are taken. The
/// cache it creates is open only to this user too.
#[cfg(unix)]
#[test]
fn builds_in_new_folders_of_this_user() {
    use std::os::unix::fs::PermissionsExt;
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-folders-{}", std::process::id()));
    let (tmp, cache, log) = (dir.join("tmp"), dir.join("cache"), dir.join("log"));
    std::fs::create_dir_all(&tmp).unwrap();
    // Logs the folder that each compiler runs in and runs the real one.
    fake_program(
        &dir.join("bin"),
        CC,
        &format!(r#"ls -ld "$PWD" >> "$LOG"; PATH="$REAL_PATH"; exec {CC} "$@""#),
    );
    // The process id of the shell is that of the frugl it becomes.
    let script = r#"umask 000
        for d in train blas; do
            mkdir "$TMPDIR/frugl-$d-$$-0" && touch "$TMPDIR/frugl-$d-$$-0/mine" || exit 9
        done
        exec "$0" "$@""#;
    let tiny = TINY;
    for (blas, works) in [("portable", true), ("frugl_no_such_blas", false)] {
        let out = Command::new("sh")
            .args(["-c", script, env!("CARGO_BIN_EXE_frugl")])
            .args(["train", tiny, "--steps", "1", "--sample", "0"])
            .env("PATH", path_with(&dir.join("bin")))
            .env("REAL_PATH", std::env::var("PATH").unwrap())
            .env("LOG", &log)
            .env("TMPDIR", &tmp)
            .env("XDG_CACHE_HOME", &cache)
            .env("FRUGL_BLAS", blas)
            .output()
            .unwrap();
        assert_eq!(out.status.success(), works, "{out:?}");
        // Only the folders that were there are left, with their files.
        let mut left = 0;
        for d in std::fs::read_dir(&tmp).unwrap() {
            let d = d.unwrap().path();
            let files: Vec<_> = std::fs::read_dir(&d)
                .unwrap()
                .map(|f| f.unwrap().file_name())
                .collect();
            assert_eq!(files, ["mine"], "{}", d.display());
            std::fs::remove_dir_all(&d).unwrap();
            left += 1;
        }
        assert_eq!(left, 2, "{blas}");
        let log = std::fs::read_to_string(&log).unwrap();
        let kind = if works {
            "/tmp/frugl-train-"
        } else {
            "/tmp/frugl-blas-"
        };
        let built: Vec<&str> = log.lines().filter(|l| l.contains(kind)).collect();
        assert!(!built.is_empty(), "{log}");
        for l in built {
            assert!(l.starts_with("drwx------") && !l.ends_with("-0"), "{l}");
        }
    }
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&cache.join("frugl")), 0o700);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A folder with a fake NVIDIA driver, NVRTC and cuBLAS for two GPUs, and the
/// variables with which `frugl` finds them.
#[cfg(target_os = "linux")]
fn fake_gpus(name: &str) -> (std::path::PathBuf, [(&'static str, String); 3]) {
    let dir = std::env::temp_dir().join(format!("frugl-cli-{name}-{}", std::process::id()));
    let (bin, site) = (dir.join("bin"), dir.join("site"));
    fake_program(&bin, "nvcc", "exit 1");
    fake_program(&bin, "python3", &format!("echo '{}'", site.display()));
    let driver = dir.join("libcuda.so.1");
    let out = Command::new(CC)
        .args(["-shared", "-fPIC", "-w", "-o"])
        .arg(&driver)
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_cuda.c"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    for lib in [
        "cuda_nvrtc/lib/libnvrtc.so.12",
        "cuda_nvrtc/lib/libnvrtc-builtins.so.12.9",
        "cublas/lib/libcublas.so.12",
        "cublas/lib/libcublasLt.so.12",
    ] {
        let lib = site.join("nvidia").join(lib);
        std::fs::create_dir_all(lib.parent().unwrap()).unwrap();
        std::fs::copy(&driver, lib).unwrap();
    }
    let vars = [
        ("PATH", path_with(&bin)),
        ("LD_LIBRARY_PATH", dir.display().to_string()),
        ("HOME", dir.display().to_string()),
    ];
    (dir, vars)
}

/// Puts NVRTC and cuBLAS of CUDA `major` where the toolkit with the `nvcc` of
/// [`fake_gpus`] has them. NVRTC's other file is of version `builtins`.
#[cfg(target_os = "linux")]
fn install_toolkit(dir: &std::path::Path, major: &str, builtins: &str) {
    let lib = dir.join("lib");
    std::fs::create_dir_all(&lib).unwrap();
    for file in [
        format!("libnvrtc.so.{major}"),
        format!("libnvrtc-builtins.so.{builtins}"),
        format!("libcublas.so.{major}"),
        format!("libcublasLt.so.{major}"),
    ] {
        std::fs::copy(dir.join("libcuda.so.1"), lib.join(file)).unwrap();
    }
}

/// A step that an old `nvcc` does not compile says which toolkit frugl needs.
/// A newer one gets no such advice.
#[cfg(target_os = "linux")]
#[test]
fn an_old_cuda_toolkit_is_named() {
    if !have_cc() {
        return;
    }
    let (dir, vars) = fake_gpus("toolkit");
    // The NVRTC of a toolkit 12 does not take the place of its nvcc either.
    install_toolkit(&dir, "12", "12.0");
    let tiny = TINY;
    for (version, old) in [("12.0", true), ("13.0", false)] {
        let nvcc = format!(
            "[ \"$1\" = --version ] || {{ echo 'no such function' >&2; exit 1; }}\n\
             echo 'Cuda compilation tools, release {version}, V{version}.140'"
        );
        fake_program(&dir.join("bin"), "nvcc", &nvcc);
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", tiny, "--backend", "cuda", "--steps", "1"])
            .args(["--sample", "0"])
            .envs(vars.clone())
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .output()
            .unwrap();
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success(), "{err}");
        assert!(err.contains("no such function"), "{err}");
        let said = err.contains("from version 13.0 and the `nvcc` on the PATH is 12.0");
        assert_eq!(said, old, "{err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// NVRTC of the toolkit compiles the kernels in place of its `nvcc`, but not
/// if something is set for `nvcc` or the GPUs are of two kinds.
#[cfg(target_os = "linux")]
#[test]
fn nvrtc_of_the_toolkit_compiles_without_flags_for_nvcc() {
    if !have_cc() {
        return;
    }
    let (dir, vars) = fake_gpus("toolkit-nvrtc");
    install_toolkit(&dir, "13", "13.0");
    fake_program(
        &dir.join("bin"),
        "nvcc",
        "[ \"$1\" = --version ] || { echo 'nvcc has to build it' >&2; exit 1; }",
    );
    let tiny = TINY;
    for (var, nvrtc) in [
        ("NVCC_PREPEND_FLAGS", false),
        ("NVCC_APPEND_FLAGS", false),
        ("NVCC_CCBIN", false),
        ("FAKE_NEWER", false),
        ("NO_FLAGS", true),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", tiny, "--backend", "cuda", "--steps", "1"])
            .args(["--sample", "0"])
            .env_remove("NVCC_PREPEND_FLAGS")
            .env_remove("NVCC_APPEND_FLAGS")
            .env_remove("NVCC_CCBIN")
            .envs(vars.clone())
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .env("FAKE_CUDA13", "1")
            .env(var, "-g")
            .output()
            .unwrap();
        let err = String::from_utf8(out.stderr).unwrap();
        assert_eq!(out.status.success(), nvrtc, "{var}: {err}");
        assert_eq!(err.contains("nvcc has to build it"), !nvrtc, "{var}: {err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A budget between what attention in parts and whole attention need is
/// enough for `frugl plan` and for the run. The smallest one that a refusal
/// names computes the scores of a layer twice, which only pays in parts. With
/// a little more memory a plan with less work fits and the planner takes it.
#[cfg(target_os = "linux")]
#[test]
fn a_budget_for_attention_in_parts_fits_the_run() {
    if !have_cc() {
        return;
    }
    let (dir, vars) = fake_gpus("parts");
    let rhymes = include_str!("../../../examples/tiny/rhymes.txt");
    std::fs::write(dir.join("rhymes.txt"), rhymes).unwrap();
    let src = r#"
const V = 32;  const C = 64;  const NH = 4;  const G = 2;  const HS = 8;
const B = 1;   const T = 2048;
model M {
  param e: f32[V, C]        = normal(0.02);
  param q: f32[2, C, C]     = normal(0.02);
  param k: f32[2, NH*HS, C] = normal(0.02);
  param u: f32[2, C, C]     = normal(0.02);
}
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
  var x = m.e[idx];
  for l in 0..2 {
    let q = (x @ m.q[l].T).reshape(B, T, NH, G, HS).permute(0, 2, 3, 1, 4);
    let k = (x @ m.k[l].T).reshape(B, T, NH, 1, HS).permute(0, 2, 3, 1, 4);
    let y = softmax(causal_mask(q @ k.T), -1) @ k;
    x = x + tanh(y.permute(0, 3, 1, 2, 4).reshape(B, T, C) @ m.u[l].T);
  }
  return x @ m.e.T;
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train t {
  model     M;
  data      train = tokens("rhymes.txt", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
  optimizer SGD(lr = 0.1);
  steps     1;
}
"#;
    let path = dir.join("p.frugl");
    std::fs::write(&path, src).unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args([args[0], path.to_str().unwrap(), "--backend", "cuda"])
            .args(&args[1..])
            .envs(vars.clone())
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .output()
            .unwrap();
        let text = [out.stdout, out.stderr].concat();
        (out.status.success(), String::from_utf8(text).unwrap())
    };
    let (fits, text) = run(&["plan", "--budget", "1KiB"]);
    assert!(!fits, "{text}");
    let named = text.split("smallest budget that fits is ").nth(1);
    let named = named.and_then(|s| s.split('(').nth(1)?.split(' ').next());
    let named: u64 = named.expect(&text).parse().unwrap();
    // How much more work each plan does than the step without a budget.
    let mut more = Vec::new();
    for (budget, twice) in [
        (named, true),
        (named + (1 << 20), true),
        (named + (4 << 20), false),
    ] {
        let given = budget.to_string();
        let (fits, text) = run(&["plan", "--budget", &given]);
        assert!(fits, "{text}");
        assert_eq!(text.contains("attention scores twice"), twice, "{text}");
        let percent = text.split("more per step (+").nth(1);
        let percent = percent.and_then(|t| t.split('%').next()?.parse::<f64>().ok());
        more.push(percent.expect(&text));
        let (ran, text) = run(&["train", "--budget", &given, "--sample", "0"]);
        assert!(ran, "{text}");
        let took = text.split(" on the wrong GPU, ").nth(1);
        let took = took.and_then(|t| t.split(' ').next()?.parse::<u64>().ok());
        assert!(took.is_some_and(|n| n <= budget + 256), "{budget}: {text}");
    }
    assert!(more[2] < more[1] && more[1] <= more[0], "{more:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A step that takes more than is free on the GPU gets a budget and the run
/// prints it. One that fits runs as planned. The command that goes on keeps
/// the budget and says so if it no longer fits.
#[cfg(target_os = "linux")]
#[test]
fn a_step_that_does_not_fit_gets_a_budget() {
    if !have_cc() {
        return;
    }
    let (dir, vars) = fake_gpus("less");
    let tiny = TINY;
    let frugl = |args: &[&str], cache: &Path, (name, value): (&str, &str)| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(args)
            .args(["--backend", "cuda"])
            .envs(vars.clone())
            .env("XDG_CACHE_HOME", cache)
            .env(name, value)
            .output()
            .unwrap();
        let text = [out.stdout, out.stderr].concat();
        (out.status.success(), String::from_utf8(text).unwrap())
    };
    let cache = dir.join("cache");
    // A step of about 1.6 GiB without a budget.
    let src = std::fs::read_to_string(tiny).unwrap();
    let data = Path::new(tiny).parent().unwrap().display();
    let own = "  budget    64 MiB;\n";
    assert!(src.contains(own) && src.contains("const B = 8;"), "{src}");
    let src = (src.replace(own, "")).replace("const B = 8;", "const B = 20480;");
    let large = dir.join("large.frugl");
    let src = src.replace("tokens(\"", &format!("tokens(\"{data}/"));
    std::fs::write(&large, src).unwrap();
    let large = large.to_str().unwrap();
    let (saved, again) = (dir.join("a.ck"), dir.join("b.ck"));
    let (saved, again) = (saved.to_str().unwrap(), again.to_str().unwrap());
    let run = |more: &[&str], free: u64| {
        let args = ["train", large, "--steps", "1", "--sample", "0"];
        let free = free.to_string();
        frugl(&[&args[..], more].concat(), &cache, ("FAKE_FREE", &free))
    };
    let planned = |more: &[&str]| {
        let args = [&["plan", large], more].concat();
        let (_, text) = frugl(&args, &cache, ("FAKE_NOTHING", "1"));
        let line = (text.lines().find(|l| l.starts_with("total planned"))).expect(&text);
        let bytes = line.split_once('(').unwrap().1.split_once(' ').unwrap().0;
        bytes.parse::<u64>().unwrap()
    };
    let (mib, reserved) = (1 << 20, 512 << 20);
    let step = planned(&[]);
    assert!(step > 1400 * mib, "{step}");
    let in_less = "so frugl plans it in less";
    // One that fits runs as planned, with a note if it leaves CUDA little.
    let (ran, text) = run(&[], step + reserved);
    assert!(ran && !text.contains("--budget"), "{text}");
    // It says what a smaller plan would give and how to choose one.
    let choice = "this is the fastest plan and needs ";
    let to_choose = format!("To choose: frugl plan {large} --backend cuda --choices\n");
    assert!(text.contains(choice) && text.contains(&to_choose), "{text}");
    let (ran, text) = run(&["--budget", "none"], step + reserved);
    assert!(ran && !text.contains(choice), "{text}");
    let (ran, text) = run(&[], step);
    let room = (step - reserved) / mib;
    let note = format!("so it may run out of memory. With --budget {room}MiB it fits");
    assert!(ran && text.contains(&note), "{text}");
    assert!(
        !text.contains(in_less) && !text.contains("\nbudget "),
        "{text}"
    );
    // One that does not fit gets a budget and prints it as an option.
    let free = step - mib;
    let room = format!("{}MiB", (free - reserved) / mib);
    let option = format!("{in_less}. To repeat this run exactly, add:\n  --budget {room}\nbudget ");
    let (ran, text) = run(&["--save", saved], free);
    assert!(ran && text.contains(&option), "{text}");
    // It goes on with that budget, also when more is free.
    let on = ["--load", saved, "--save", again, "--budget", &room];
    for free in [free, 2 * step] {
        let (ran, text) = run(&on, free);
        assert!(ran && !text.contains(in_less), "{text}");
        assert!(text.lines().any(|l| l.starts_with("budget ")), "{text}");
    }
    // It says so if that budget no longer fits and does not take another.
    let less = planned(&["--budget", &room]) - mib;
    let (ran, text) = run(&on, less);
    assert!(!ran && text.contains(" is free on GPU 0"), "{text}");
    assert!(!text.contains(in_less), "{text}");
    // Without the budget it takes one for what is free and says what to give.
    let (ran, text) = run(&["--load", saved, "--save", again], free);
    assert!(ran && text.contains(&option), "{text}");
    assert!(
        text.contains("note: if the run before had another --budget"),
        "{text}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--devices 2` with a driver of two GPUs that computes nothing, without the
/// CUDA toolkit: every call runs on the GPU whose memory it reads, also where
/// the cache cannot hold the step. A run that cannot use both GPUs says why
/// and what to write.
#[cfg(target_os = "linux")]
#[test]
fn two_gpus_train_or_the_run_says_why_not() {
    if !have_cc() {
        return;
    }
    let (dir, vars) = fake_gpus("gpus");
    let driver = dir.join("libcuda.so.1");
    let tiny = TINY;
    // Two rounds of batches in a step.
    let rounds = dir.join("tiny.frugl");
    let program = std::fs::read_to_string(tiny).unwrap();
    let program = program.replace("  steps     200;", "  steps 200;\n  accumulate 2;");
    assert!(program.contains("accumulate 2"));
    std::fs::write(&rounds, program).unwrap();
    rhymes(&dir);
    // Whether the run worked and all that it printed.
    let run = |args: &[&str], cache: &Path, fake: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .arg("train")
            .args(args)
            .args(["--steps", "4", "--backend", "cuda"])
            .envs(vars.clone())
            .env("XDG_CACHE_HOME", cache)
            .env(fake, "1")
            .output()
            .unwrap();
        let text = [out.stdout, out.stderr].concat();
        (out.status.success(), String::from_utf8(text).unwrap())
    };
    let train = |devices: &str, cache: &Path, fake: &str| {
        let file = rounds.to_str().unwrap();
        run(&[file, "--sample", "0", "--devices", devices], cache, fake)
    };
    let cache = dir.join("cache");
    // Little more than the smallest budget, which is no whole number of pages.
    let small = [tiny, "--sample", "0", "--budget", "609KiB"];
    let (one, text) = run(&small, &cache, "FAKE_NEWER");
    assert!(one, "{text}");
    assert!(
        text.contains("the updates and the plan, but not the CUDA kernels\n"),
        "{text}"
    );
    // All that it took of the GPU is in its budget, but for the header of the
    // arena and what aligns it.
    let took = text.split(" bytes on GPU 0").next();
    let took = took.and_then(|t| t.rsplit(' ').next()?.parse::<u64>().ok());
    assert!(took.is_some_and(|n| n <= (609 << 10) + 256), "{text}");
    assert!(
        text.contains(" and 0 kernels, 0 calls on the wrong GPU"),
        "{text}"
    );
    assert!(!text.contains("GPUs took"), "{text}");
    // A file in place of the cache folder.
    for cache in [&cache, &cache, &driver] {
        let (two, text) = train("2", cache, "FAKE_NOTHING");
        assert!(two, "{text}");
        assert!(
            text.contains(
                "16 of 16 gradients, the updates of one GPU and the plan, but not the CUDA \
                 kernels and how the GPUs add up their gradients\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(". The GPUs add up the sums of the gradients in "),
            "{text}"
        );
        assert_eq!(
            text.matches("note: a step on 2 GPUs took ").count(),
            1,
            "{text}"
        );
        let line = text
            .lines()
            .find(|l| l.starts_with("driver: ") && l.contains(" kernels, "))
            .unwrap();
        let count = |i: usize| line.split(' ').nth(i).unwrap().parse::<u32>().unwrap();
        // GPU 0 runs one more batch, which the line after step 3 times.
        assert!(count(3) > 0 && count(1) > count(3), "{line}");
        assert_eq!(count(11), 0, "{line}");
        assert!(count(14) > 0, "{line}");
        assert_eq!(count(5), 0, "{line}");
    }
    for (devices, fake, said) in [
        (
            "3",
            "FAKE_NOTHING",
            "the NVIDIA driver finds 2 GPUs, not the 3 asked for. Give --devices 2 or less",
        ),
        (
            "2",
            "FAKE_NEWER",
            "GPU 1 cannot run the code compiled for GPU 0: their compute capabilities are 8.9 \
             and 7.5. Set CUDA_VISIBLE_DEVICES to GPUs of one model or train without --devices",
        ),
        ("2", "FAKE_FULL", "1.00 MiB is free on GPU 1"),
        ("2", "FAKE_FAILS", "GPU 1: the C step failed on the GPU"),
    ] {
        let (ran, text) = train(devices, &cache, fake);
        assert!(!ran && text.contains(said), "{fake}: {text}");
    }
    // A step that does not fit on one GPU is split. No kernel gets an address
    // of a value from the other GPU before that value is copied there.
    let save = dir.join("two.ckpt");
    let split = [tiny, "--devices", "2", "--budget", "620KiB"];
    let saves = ["--save", save.to_str().unwrap()];
    let (ran, text) = run(&[&split[..], &saves].concat(), &cache, "FAKE_NOTHING");
    assert!(ran && save.exists(), "{text}");
    for said in [
        "the step does not fit on one GPU, so its layers are split over two\n",
        NO_INT8,
        "GPU 0, layer 0: on a CUDA GPU 51",
        "GPU 1, layer 1: on a CUDA GPU 51",
        " 0 calls on the wrong GPU, ",
        " copies between kernels, 0 of them late",
    ] {
        assert!(text.contains(said), "no `{said}` in {text}");
    }
    let line = text.lines().find(|l| l.starts_with("driver: ")).unwrap();
    let count = |i: usize| line.split(' ').nth(i).unwrap().parse::<u32>().unwrap();
    // Each of the 4 steps and each of the 4 batches of the evaluations passes
    // a value forward, and a step also passes some back.
    assert!(count(1) > 0 && count(3) > 0 && count(16) > 16, "{line}");
    // A budget that not even a split fits in: both reasons.
    let small = [
        tiny,
        "--devices",
        "2",
        "--budget",
        "100KiB",
        "--sample",
        "0",
    ];
    let (ran, text) = run(&small, &cache, "FAKE_NOTHING");
    assert!(!ran, "{text}");
    both_reasons(&text);
    let (ran, text) = run(&split, &cache, "FAKE_FAILS");
    assert!(
        !ran && text.contains("GPU 1: the C step failed on the GPU"),
        "{text}"
    );
    let (ran, text) = run(
        &[&split[..], &["--sample", "9"]].concat(),
        &cache,
        "FAKE_NOTHING",
    );
    assert!(
        !ran && text.contains("Leave the text out with --sample 0"),
        "{text}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The tiny example with LoRA on its projections, whose other weights are
/// frozen and in bf16, so that they can wait in host memory.
#[cfg(target_os = "linux")]
fn tiny_lora(dir: &Path) -> std::path::PathBuf {
    let mut src = include_str!("../../../examples/tiny/tiny.frugl").to_string();
    for (from, to) in [
        (
            "  param lnf_b:  f32[C]          = zeros;\n",
            "  param lnf_b:  f32[C]          = zeros;\n  param down: f32[L, 4, C] = normal(0.02);\n  param up: f32[L, 3*C, 4] = zeros;\n",
        ),
        (
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]))",
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.down[l].T) @ m.up[l].T)",
        ),
        ("  steps", "  freeze wte, wpe, *_w, *_b;\n  steps"),
    ] {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    rhymes(dir);
    let path = dir.join("lora.frugl");
    std::fs::write(&path, src).unwrap();
    path
}

/// Plans the program that `write` makes in a folder for two GPUs with `budget`
/// each and looks for each text of `says`.
fn plans_on_two(name: &str, budget: &str, write: impl FnOnce(&Path), says: &[&str]) {
    let dir = std::env::temp_dir().join(format!("frugl-cli-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    write(&dir);
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["plan", "a.frugl", "--backend", "cuda", "--devices", "2"])
        .args(["--budget", budget])
        .current_dir(&dir)
        .output()
        .unwrap();
    let text = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
    assert!(out.status.success(), "{text}");
    for said in says {
        assert!(text.contains(said), "no `{said}` in {text}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Two GPUs choose as they did when this LoRA of SmolLM2-135M was trained on
/// two Tesla T4, once as copies and once split.
#[test]
fn two_gpus_choose_as_measured_with_smollm2() {
    let write = |dir: &Path| {
        let src = include_str!("../../../examples/lora/lora.frugl");
        let from = "const B = 4;  const T = 128;";
        assert!(src.contains(from), "lora.frugl no longer has `{from}`");
        let src = src.replace(from, "const B = 2;  const T = 2048;");
        std::fs::write(dir.join("a.frugl"), src).unwrap();
    };
    let says = [
        "so each GPU trains a copy of it with weights in host memory. That trains about 2.0 times \
         as many rows a second as its layers split over two",
        "On a computer with less than 707.62 MiB `frugl train` splits the layers",
        "\nGPU 0, layers 0 to 14: ",
        "\nGPU 1, layers 15 to 29: ",
    ];
    plans_on_two("smollm2", "693288084", write, &says);
}

/// The same for a LoRA of Qwen3-30B-A3B on the attention. The more
/// memory a step takes, the more weights wait in host memory and the less the
/// copies gain.
#[test]
fn two_gpus_choose_as_measured_with_a_mixture() {
    let write = |dir: &Path| {
        let config = r#"{
            "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
            "attention_bias": false, "attention_dropout": 0.0, "decoder_sparse_step": 1,
            "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128,
            "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02,
            "intermediate_size": 6144, "max_position_embeddings": 40960,
            "max_window_layers": 48, "mlp_only_layers": [], "moe_intermediate_size": 768,
            "norm_topk_prob": true, "num_attention_heads": 32, "num_experts": 128,
            "num_experts_per_tok": 8, "num_hidden_layers": 48, "num_key_value_heads": 4,
            "output_router_logits": false, "rms_norm_eps": 1e-06, "rope_scaling": null,
            "rope_theta": 1000000.0, "sliding_window": null, "tie_word_embeddings": false,
            "torch_dtype": "bfloat16", "use_sliding_window": false, "vocab_size": 151936
        }"#;
        std::fs::write(dir.join("config.json"), config).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["new", "config.json", "--lora", "8", "--weights", "q4"])
            .args(["--batch", "1", "--context", "1024", "-o", "a.frugl"])
            .current_dir(dir)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    };
    let says = [
        "so each GPU trains a copy of it with weights in host memory. That trains about 1.5 times \
         as many rows a second as its layers split over two",
        "On a computer with less than 42.99 GiB `frugl train` splits the layers",
        "\nGPU 0, layers 0 to 24: ",
        "\nGPU 1, layers 25 to 47: ",
    ];
    plans_on_two("mixture", "13.5GiB", write, &says);
}

/// Optimizer states and gradients that wait in host memory go to the GPU and
/// back on streams of their own, and no kernel or copy races with another. The
/// clipping makes every gradient wait for the last one. It takes over 10 s, as
/// it plans and compiles 8 layers, enough for gradients to wait.
#[cfg(target_os = "linux")]
#[test]
fn states_go_to_host_memory_and_back_without_a_race() {
    if !have_cc() {
        return;
    }
    let (dir, vars) = fake_gpus("states");
    let store = "  store bf16 for params;\n  clip_grad_norm 1.0;\n  steps";
    let src = std::fs::read_to_string(tiny_lora(&dir)).unwrap();
    let src = src.replacen("  freeze wte, wpe, *_w, *_b;\n  steps", store, 1);
    let src = src.replace("const L = 2; ", "const L = 8; ");
    assert!(src.contains(store) && src.contains("const L = 8;"));
    let file = dir.join("whole.frugl");
    std::fs::write(&file, src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", file.to_str().unwrap(), "--backend", "cuda"])
        .args(["--budget", "1100KiB", "--steps", "4", "--sample", "0"])
        .arg("--save")
        .arg(dir.join("whole.ck"))
        .envs(vars)
        .output()
        .unwrap();
    let text = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
    assert!(out.status.success(), "{text}");
    let waits = "optimizer states and gradients in host memory";
    assert!(text.contains(waits), "{text}");
    assert!(
        text.contains(" 0 calls on the wrong GPU, 0 races in "),
        "{text}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// If only a copy with weights in host memory fits on one GPU, two GPUs run
/// what trains more rows a second and `plan` and `train` say which.
#[cfg(target_os = "linux")]
#[test]
fn two_gpus_choose_between_host_memory_and_a_split() {
    if !have_cc() {
        return;
    }
    let (dir, vars) = fake_gpus("choice");
    let file = tiny_lora(&dir);
    let said = |command: &str, args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args([command, file.to_str().unwrap(), "--weights", "bf16"])
            .args(["--backend", "cuda"])
            .args(args)
            .envs(vars.clone())
            .output()
            .unwrap();
        let text = [out.stdout, out.stderr].concat();
        (out.status.success(), String::from_utf8(text).unwrap())
    };
    // The largest budget with weights in host memory.
    let budget = (1..60).rev().map(|n| format!("{}KiB", 20 * n)).find(|b| {
        let (fits, text) = said("plan", &["--budget", b]);
        fits && text.contains("frozen weights in host memory")
    });
    let two = ["--devices", "2", "--budget", &budget.unwrap()];
    let copies = "so each GPU trains a copy of it with weights in host memory. That trains about ";
    let (ran, text) = said("plan", &two);
    assert!(ran && text.contains(copies), "{text}");
    assert!(text.contains("The two copies take "), "{text}");
    // The GPUs exchange the sums of the LoRA too, also with weights that wait.
    let sums = ". The GPUs add up the sums of the gradients in ";
    assert!(text.contains(sums), "{text}");
    let train = [&two[..], &["--steps", "4"]].concat();
    let (ran, text) = said("train", &[&train[..], &["--sample", "0"]].concat());
    assert!(
        ran && text.contains(copies) && text.contains(sums),
        "{text}"
    );
    assert!(
        text.contains(" 0 calls on the wrong GPU, 0 races in "),
        "{text}"
    );
    // A copy can write text and a split cannot.
    let (ran, text) = said("train", &[&train[..], &["--sample", "9"]].concat());
    assert!(ran && text.contains("a copy of it with weights"), "{text}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run without a budget that is split since the GPUs have little free saves
/// on the way and when it is told to end. The command that goes on splits it
/// again, also when the GPUs have more free by then. So does one with a budget
/// that is over what is free. Two copies stay copies.
#[cfg(target_os = "linux")]
#[test]
fn a_split_run_goes_on_as_a_split() {
    use std::io::{BufRead, BufReader, Read};
    if !have_cc() {
        return;
    }
    let (dir, vars) = fake_gpus("split-again");
    // A program without a budget, and one whose budget the command leaves out.
    let file = tiny_lora(&dir);
    let src = std::fs::read_to_string(&file).unwrap();
    let own = "  budget    64 MiB;\n";
    assert!(src.contains(own), "{src}");
    std::fs::write(dir.join("free.frugl"), src.replace(own, "")).unwrap();
    let frugl = |args: &[&str], free: Option<u64>| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.args(args).current_dir(&dir).envs(vars.clone());
        c.envs(free.map(|n| ("FAKE_FREE", n.to_string())));
        c.stdout(std::process::Stdio::piped());
        c.stderr(std::process::Stdio::piped());
        c
    };
    // What a run prints that is told to end after its first save, and the
    // command that goes on.
    let first = |file: &str, more: &[&str], free: Option<u64>| {
        let args = ["train", file, "--backend", "cuda", "--devices", "2"];
        let often = ["--steps", "9000000", "--save", "a.ck"];
        let args = [&args[..], more, &often, &["--save-every", "0.000001"]].concat();
        let mut child = frugl(&args, free).spawn().unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut text = String::new();
        while !text.contains("saved step ") {
            assert!(out.read_line(&mut text).unwrap() > 0, "{text}");
        }
        let pid = child.id().to_string();
        assert!(Command::new("kill").arg(pid).status().unwrap().success());
        out.read_to_string(&mut text).unwrap();
        assert!(child.wait().unwrap().success(), "{text}");
        let (_, on) = text.split_once("go on: frugl ").expect(&text);
        let on = on.lines().next().unwrap().to_string();
        (text, on)
    };
    // The same command for two steps, on GPUs with much free.
    let again = |on: &str| {
        let (on, _) = on.split_once(" --steps ").expect(on);
        let args: Vec<_> = on.split(' ').chain(["--steps", "2"]).collect();
        let out = frugl(&args, None).output().unwrap();
        let text = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
        assert!(out.status.success(), "{on}: {text}");
        text
    };
    let halves = |text: &str| {
        let of = |l: &&str| l.starts_with("GPU ") && l.contains(", layer ");
        text.lines()
            .filter(of)
            .map(String::from)
            .collect::<Vec<_>>()
    };
    let room = 620 << 10;
    let little = Some(frugl_train::CUDA_RESERVED + room);
    for (file, none) in [
        ("free.frugl", &[][..]),
        ("lora.frugl", &["--budget", "none"]),
        // Budgets over what is free.
        ("lora.frugl", &[]),
        ("free.frugl", &["--budget", "1GiB"]),
    ] {
        let (text, on) = first(file, none, little);
        assert_eq!(halves(&text).len(), 2, "{text}");
        assert_eq!(on.matches("--budget").count(), 1, "{on}");
        assert!(on.contains(&format!(" --budget {room} ")), "{on}");
        assert_eq!(halves(&again(&on)), halves(&text));
        std::fs::remove_file(dir.join("a.ck")).unwrap();
    }
    let (text, on) = first("free.frugl", &[], None);
    assert!(text.contains("each of 2 GPUs: "), "{text}");
    assert!(again(&on).contains("each of 2 GPUs: "));
    // Copies that fit in all that is free may take what CUDA keeps, as on one
    // GPU, if a split does not fit.
    let tight = Some(frugl_train::CUDA_RESERVED + (100 << 10));
    let args = ["train", "free.frugl", "--backend", "cuda", "--devices", "2"];
    let out = frugl(&[&args[..], &["--steps", "2"]].concat(), tight).output();
    let out = out.unwrap();
    let text = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
    assert!(out.status.success(), "{text}");
    assert!(text.contains("so it may run out of memory"), "{text}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A step in the cache starts without the probe for a CBLAS library, which
/// runs `cc` several times: the cache remembers the library that the first
/// run found. A remembered library that is not the one this machine has
/// costs a probe and is replaced.
#[cfg(target_os = "linux")]
#[test]
fn a_cached_step_starts_without_the_blas_probe() {
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-probe-{}", std::process::id()));
    let (cache, log) = (dir.join("cache"), dir.join("log"));
    // Logs what each compiler is asked and runs the real one.
    fake_program(
        &dir.join("bin"),
        CC,
        &format!(r#"echo "$*" >> "$LOG"; PATH="$REAL_PATH"; exec {CC} "$@""#),
    );
    let tiny = TINY;
    // The lines that a run prints without its times and what `cc` ran for.
    let train = || {
        let _ = std::fs::remove_file(&log);
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", tiny, "--steps", "2", "--sample", "0", "--no-check"])
            .env("PATH", path_with(&dir.join("bin")))
            .env("REAL_PATH", std::env::var("PATH").unwrap())
            .env("LOG", &log)
            .env("XDG_CACHE_HOME", &cache)
            .env_remove("FRUGL_BLAS")
            .output()
            .unwrap();
        let stdout = stdout(out);
        let losses: Vec<String> = (stdout.lines().skip_while(|l| !l.starts_with("step")))
            .take(3)
            .map(String::from)
            .collect();
        let calls = std::fs::read_to_string(&log).unwrap();
        let calls: Vec<String> = calls.lines().map(String::from).collect();
        (stdout, losses, calls)
    };
    let (first, losses, calls) = train();
    assert!(first.contains("C step compiled"), "{first}");
    assert!(calls.iter().any(|c| c.contains("probe.c")), "{calls:?}");
    let note = cache.join("frugl/blas-auto");
    let Ok(found) = std::fs::read_to_string(&note) else {
        // This machine has no CBLAS library, so every run looks for one.
        assert!(tools::cblas().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
        return;
    };
    let (again, same, calls) = train();
    assert!(again.contains("C step loaded"), "{again}");
    assert_eq!(same, losses);
    assert_eq!(calls, ["--version"]);

    std::fs::write(&note, "frugl_no_such_blas\n\n\n").unwrap();
    let (again, same, calls) = train();
    assert!(again.contains("C step loaded"), "{again}");
    assert_eq!(same, losses);
    assert!(calls.iter().any(|c| c.contains("probe.c")), "{calls:?}");
    assert!(
        !calls.iter().any(|c| c.contains("frugl_train_step")),
        "{calls:?}"
    );
    assert_eq!(std::fs::read_to_string(&note).unwrap(), found);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A step compiles with the library whose file `cc` finds while the probe
/// still runs. If the probe says that this library does not link, the step
/// compiles again without it and gives the numbers of the portable GEMM. The
/// next run knows and compiles nothing.
#[cfg(target_os = "linux")]
#[test]
fn a_blas_library_that_does_not_link_is_left_out() {
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-likely-{}", std::process::id()));
    fake_program(
        &dir.join("bin"),
        CC,
        &format!(
            r#"case "$*" in
-print-file-name=*) echo /nowhere/lib.so; exit;;
*-lopenblas*|*-lblis*) echo "cannot find the library" >&2; exit 1;;
esac
PATH="$REAL_PATH"; exec {CC} "$@""#
        ),
    );
    let tiny = TINY;
    let train = |blas: Option<&str>, cache: &str| {
        let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"));
        run.args(["train", tiny, "--steps", "3", "--sample", "9"])
            .env("PATH", path_with(&dir.join("bin")))
            .env("REAL_PATH", std::env::var("PATH").unwrap())
            .env("XDG_CACHE_HOME", dir.join(cache))
            .env_remove("FRUGL_BLAS");
        let out = run.envs(blas.map(|b| ("FRUGL_BLAS", b))).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.contains("GEMM: portable"), "{stdout}");
        let compiled = String::from_utf8(out.stderr).unwrap().contains("compiling");
        assert_eq!(compiled, stdout.contains("C step compiled"), "{stdout}");
        // All but the lines with times, the advice to install OpenBLAS and
        // whether this run made the check.
        let stdout = stdout.replace(" by an earlier run", "");
        let other = |l: &&str| !l.contains(" in ") && !l.contains("OpenBLAS");
        let lines = stdout.lines().filter(other);
        (compiled, lines.map(String::from).collect::<Vec<_>>())
    };
    let (compiled, numbers) = train(None, "found");
    assert!(compiled);
    assert!(
        numbers.iter().any(|l| l.starts_with("sample")),
        "{numbers:?}"
    );
    assert_eq!(train(None, "found"), (false, numbers.clone()));
    assert_eq!(train(Some("portable"), "asked"), (true, numbers));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run whose models that write text do not compile keeps what it trained:
/// a saved run ends well with a note and one that saves nothing with the
/// error. One that writes text between its steps fails before the first.
#[cfg(unix)]
#[test]
fn a_run_that_cannot_write_text_loses_no_training() {
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-textless-{}", std::process::id()));
    fake_program(
        &dir.join("bin"),
        CC,
        &format!(
            r#"case "$*" in
*prefill*) kill -INT $$;;
esac
PATH="$REAL_PATH"; exec {CC} "$@""#
        ),
    );
    let tiny = TINY;
    let ck = dir.join("tiny.ck");
    let ck = ck.to_str().unwrap();
    let train = |extra: &[&str], ends_well: bool| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", tiny, "--steps", "50"])
            .args(extra)
            .env("PATH", path_with(&dir.join("bin")))
            .env("REAL_PATH", std::env::var("PATH").unwrap())
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .output()
            .unwrap();
        assert_eq!(out.status.success(), ends_well, "{out:?}");
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(stderr.contains("`cc` ended with signal: 2"), "{stderr}");
        String::from_utf8(out.stdout).unwrap()
    };
    let stdout = train(&["--save", ck, "--sample-every-eval"], false);
    assert!(!stdout.contains("step  loss"), "{stdout}");
    let stdout = train(&[], false);
    assert!(stdout.contains("step  loss"), "{stdout}");
    let stdout = train(&["--save", ck], true);
    assert!(stdout.contains("saved step 50 to "), "{stdout}");
    let sample = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["sample", tiny, "--tokens", "5", "--load"])
        .arg(ck)
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .output()
        .unwrap();
    assert!(sample.status.success(), "{sample:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl train --log` writes a JSON line for every step, with the numbers
/// that the run prints, and the held-out loss of the steps it evaluated.
#[test]
fn train_logs_every_step() {
    use frugl_train::json::Json;
    let tiny = TINY;
    let dir = folder("cli-log");
    let (log, src) = (dir.join("log.jsonl"), dir.join("tiny.frugl"));
    let program = std::fs::read_to_string(tiny).unwrap();
    let at = program.find("eval ").expect("tiny.frugl evaluates");
    let every = program[at..].split_inclusive(';').next().unwrap();
    std::fs::write(
        &src,
        program.replace(every, "eval every 2 on val batches 1;"),
    )
    .unwrap();
    for f in std::fs::read_dir(Path::new(tiny).parent().unwrap()).unwrap() {
        let f = f.unwrap().path();
        if f.extension().is_some_and(|e| e == "txt") {
            std::fs::copy(&f, dir.join(f.file_name().unwrap())).unwrap();
        }
    }
    let train = |log: &Path| {
        Command::new(env!("CARGO_BIN_EXE_frugl"))
            .arg("train")
            .arg(&src)
            .args(["--f32", "--steps", "3", "--sample", "0", "--log"])
            .arg(log)
            .output()
            .unwrap()
    };
    let out = train(&log);
    let stdout = stdout(out);
    let text = std::fs::read_to_string(&log).unwrap();
    let lines: Vec<Json> = (text.lines())
        .map(|l| Json::parse(l.as_bytes()).unwrap())
        .collect();
    assert_eq!(lines.len(), 3, "{text}");
    for (k, l) in lines.iter().enumerate() {
        assert_eq!(l.get("step").and_then(Json::as_u64), Some(k as u64 + 1));
        let num = |name| l.get(name).and_then(Json::as_f64);
        let loss = num("loss").unwrap();
        let shown = format!("{:4}  {loss:.4}", k + 1);
        assert!(stdout.contains(&shown), "{shown:?} in {stdout}");
        assert_eq!(num("val").is_some(), k == 1, "{text}");
        assert!(num("seconds").unwrap() >= 0.0);
    }
    // A log that cannot be written fails before the run.
    let out = train(&dir.join("none/log.jsonl"));
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("log.jsonl"), "{stderr}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Ctrl-C during a run with `--save` saves what it learned until then, as a
/// run of that many steps does, in the interpreter and in C.
#[cfg(unix)]
#[test]
fn ctrl_c_saves_what_a_run_learned() {
    use std::os::unix::process::CommandExt;
    unsafe extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGINT: i32 = 2;
    let tiny = TINY;
    let dir = std::env::temp_dir().join(format!("frugl-cli-ctrl-c-{}", std::process::id()));
    for backend in ["interp", "c"] {
        if backend == "c" && !have_cc() {
            eprintln!("skipped the compiled run, no `cc` found");
            continue;
        }
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("log.jsonl");
        let train = |steps: &str, save: &str| {
            let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
            c.args(["train", tiny, "--f32", "--steps", steps, "--sample", "0"])
                .args(["--backend", backend])
                .arg("--save")
                .arg(dir.join(save))
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            c
        };
        let mut long = train("1000000", "early.bin");
        long.arg("--log").arg(&log);
        // The tests may run in the background of a script, which ignores Ctrl-C.
        // SAFETY: `signal` may be called between fork and exec and 0 is its
        // default handler.
        unsafe {
            long.pre_exec(|| {
                signal(SIGINT, 0);
                Ok(())
            });
        }
        let mut child = long.spawn().unwrap();
        while std::fs::read_to_string(&log).map_or(0, |t| t.lines().count()) < 3 {
            assert!(child.try_wait().unwrap().is_none(), "the run ended early");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // SAFETY: the child was not waited for, so its number is its own.
        unsafe { kill(child.id() as i32, SIGINT) };
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let steps = std::fs::read_to_string(&log).unwrap().lines().count();
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            stdout.contains(&format!("saved step {steps} to")),
            "{stdout}"
        );
        let out = train(&steps.to_string(), "whole.bin").output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let read = |name| std::fs::read(dir.join(name)).unwrap();
        assert!(read("early.bin") == read("whole.bin"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// On a full disk a command says that it cannot print, and one that only
/// has a note for there goes on.
#[cfg(target_os = "linux")]
#[test]
fn a_full_disk_is_an_error_without_a_panic() {
    let full = || std::fs::File::options().write(true).open("/dev/full");
    let tiny = TINY;
    let run = |args: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.args(args);
        c
    };
    for args in [
        &["--help"][..],
        &["check", tiny],
        &["plan", tiny],
        &["train", tiny, "--backend", "interp", "--steps", "1"],
    ] {
        let out = run(args).stdout(full().unwrap()).output().unwrap();
        let said = String::from_utf8(out.stderr).unwrap();
        assert_eq!(out.status.code(), Some(1), "{args:?}: {said}");
        let want = "error: stdout: No space left on device\n";
        assert!(said.ends_with(want), "{args:?}: {said}");
        assert!(!said.contains("panicked"), "{args:?}: {said}");
    }
    let dir = folder("cli-full");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "tie_word_embeddings": true, "vocab_size": 259, "hidden_act": "silu"}"#;
    std::fs::write(path("config.json"), config).unwrap();
    // The second one has a warning.
    let src = include_str!("../../../examples/tiny/tiny.frugl");
    let scores = "q @ k.T * (1.0 / sqrt(HS))";
    let open = src.replace(&format!("causal_mask({scores})"), scores);
    assert_ne!(open, src);
    std::fs::write(path("open.frugl"), open).unwrap();
    for args in [
        &["new", &path("config.json"), "-o", &path("a.frugl")][..],
        &["check", &path("open.frugl")],
    ] {
        let out = run(args).stderr(full().unwrap()).output().unwrap();
        assert!(out.status.success(), "{args:?}: {out:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl serve` answers when the disk with its log is full.
#[cfg(target_os = "linux")]
#[test]
fn serve_answers_when_its_log_has_no_room() {
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("frugl-cli-full-log-{}", std::process::id()));
    tiny_chat_model(&dir);
    // The log cannot say which port is free, so the test picks one.
    let free = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = free.local_addr().unwrap().port();
    drop(free);
    let full = std::fs::File::options().write(true).open("/dev/full");
    let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["serve", dir.join("model").to_str().unwrap()])
        .args(["--backend", "interp", "--port", &port.to_string()])
        .stdout(std::process::Stdio::null())
        .stderr(full.unwrap())
        .spawn()
        .unwrap();
    let body = r#"{"messages": [{"role": "user", "content": "ping"}], "max_tokens": 2}"#;
    for _ in 0..2 {
        let mut conn = loop {
            assert_eq!(child.try_wait().unwrap(), None, "frugl serve ended");
            match std::net::TcpStream::connect(("127.0.0.1", port)) {
                Ok(conn) => break conn,
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        };
        write!(
            conn,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut out = String::new();
        conn.read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 200 OK\r\n"), "{out}");
    }
    child.kill().unwrap();
    child.wait().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl train` writes its checkpoint before it samples, so a run that
/// stops while sampling keeps the trained model.
#[test]
fn train_saves_before_it_samples() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let tiny = TINY;
    let dir = folder("cli-order");
    let ck = dir.join("tiny.ck");
    // Sampling this many tokens takes much longer than the test waits.
    let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", tiny, "--steps", "2", "--sample", "100000000"])
        .arg("--save")
        .arg(&ck)
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let start = Instant::now();
    let running = |c: &mut std::process::Child| c.try_wait().unwrap().is_none();
    while !ck.exists() && running(&mut child) && start.elapsed() < Duration::from_secs(120) {
        std::thread::sleep(Duration::from_millis(20));
    }
    let sampling = running(&mut child);
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(ck.exists(), "no checkpoint");
    assert!(sampling, "the checkpoint was written after sampling");
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", tiny, "--steps", "1", "--sample", "0", "--load"])
        .arg(&ck)
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .output()
        .unwrap();
    let stdout = stdout(out);
    assert!(stdout.contains("resuming after step 2\n"), "{stdout}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model whose loss reads only the last logits trains and is saved. The
/// run says why it writes no text and names commands that work.
#[test]
fn train_saves_a_model_that_cannot_write_text() {
    let dir = folder("cli-last");
    let loss = "cross_entropy(forward(model, batch.idx), batch.tgt, classes = V)";
    let last = "cross_entropy(forward(model, batch.idx)[:, T-1], batch.tgt[:, T-1], classes = V)";
    let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/tiny/");
    let src = std::fs::read_to_string(format!("{examples}tiny.frugl")).unwrap();
    assert!(src.contains(loss));
    std::fs::write(dir.join("last.frugl"), src.replace(loss, last)).unwrap();
    rhymes(&dir);
    let run = |args: &str| {
        Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(args.split(' '))
            .current_dir(&dir)
            .output()
            .unwrap()
    };
    let train = "train last.frugl --steps 1 --backend interp";
    let out = run(&format!("{train} --save last.ck"));
    assert!(out.status.success(), "{out:?}");
    let note = "note: cannot generate text: `cross_entropy` reads logits of shape [8, 32]";
    assert!(
        String::from_utf8_lossy(&out.stderr).contains(note),
        "{out:?}"
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(!stdout.contains("more text"), "{stdout}");
    let next =
        "use it in other programs: frugl export last.frugl --load last.ck -o last.safetensors\n";
    assert!(stdout.ends_with(next), "{stdout}");
    let out = run("export last.frugl --load last.ck -o last.safetensors");
    assert!(out.status.success(), "{out:?}");
    // Text that is asked for is an error before the run.
    for args in [
        format!("{train} --sample 5"),
        "sample last.frugl --load last.ck --backend interp".into(),
    ] {
        let out = run(&args);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        let e = String::from_utf8(out.stderr).unwrap();
        assert!(e.contains("error: cannot generate text: "), "{e}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(!stdout.contains("step  loss"), "{stdout}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The driver of `--emit-main` runs one batch for each step, so `build`
/// rejects it for a program that accumulates gradients, and builds the
/// step without it.
#[test]
fn build_rejects_a_driver_for_accumulated_gradients() {
    let dir = folder("cli-accumulate");
    let tiny = include_str!("../../../examples/tiny/tiny.frugl");
    let path = dir.join("acc.frugl");
    std::fs::write(
        &path,
        tiny.replacen("  steps", "  accumulate 4;\n  steps", 1),
    )
    .unwrap();
    let (path, out_dir) = (path.to_str().unwrap(), dir.join("out"));
    let out = frugl(&[
        "build",
        path,
        "-o",
        out_dir.to_str().unwrap(),
        "--emit-main",
    ]);
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("--emit-main does not support `accumulate` yet"),
        "{stderr}"
    );
    let out = frugl(&["build", path, "-o", out_dir.to_str().unwrap()]);
    assert!(out.status.success(), "{out:?}");
    let header = std::fs::read_to_string(out_dir.join("acc.h")).unwrap();
    assert!(header.contains("#define ACC_NUM_SCALARS 3\n"), "{header}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl build` of a program emits its training step, planned within the
/// train block's budget. With the portable GEMM the driver's losses are
/// the f32 interpreter's, both on a fed batch and without a feed, where the
/// batch is zeros, `t` counts the steps and `lr` is the train block's.
#[test]
fn build_of_a_program_emits_its_training_step() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-build-{}", std::process::id()));
    let tiny = TINY;
    let out = frugl(&["build", tiny, "-o", dir.to_str().unwrap(), "--emit-main"]);
    assert!(out.status.success(), "{out:?}");
    // The printed command keeps contraction off, as the C backend does.
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout.contains(&format!(
            "build: {CC} -std=c99 -O2 -ffp-contract=off -fno-math-errno -fno-trapping-math \
             tiny.c tiny_main.c -o tiny"
        )),
        "{stdout}"
    );
    let header = std::fs::read_to_string(dir.join("tiny.h")).unwrap();
    assert!(header.contains("#define TINY_NUM_SCALARS 2\n"), "{header}");
    // A link at the name of a file gives way to it. So does a second name.
    #[cfg(unix)]
    {
        let (other, to) = (dir.join("other"), dir.join("to"));
        std::fs::write(&other, "other").unwrap();
        std::fs::create_dir(&to).unwrap();
        std::os::unix::fs::symlink(&other, to.join("tiny.c")).unwrap();
        std::os::unix::fs::symlink(dir.join("new"), to.join("tiny_main.c")).unwrap();
        std::fs::hard_link(&other, to.join("tiny.h")).unwrap();
        let out = frugl(&["build", tiny, "-o", to.to_str().unwrap(), "--emit-main"]);
        assert!(out.status.success(), "{out:?}");
        assert_eq!(std::fs::read_to_string(&other).unwrap(), "other");
        assert!(!dir.join("new").exists());
        assert_eq!(std::fs::read_to_string(to.join("tiny.h")).unwrap(), header);
        // So does a pipe, which would wait for a reader.
        std::fs::remove_file(to.join("tiny.h")).unwrap();
        let pipe = Command::new("mkfifo").arg(to.join("tiny.h")).status();
        assert!(pipe.unwrap().success());
        let out = frugl(&["build", tiny, "-o", to.to_str().unwrap()]);
        assert!(out.status.success(), "{out:?}");
        assert_eq!(std::fs::read_to_string(to.join("tiny.h")).unwrap(), header);
        // A file of the last build keeps its mode.
        use std::os::unix::fs::PermissionsExt;
        let file = to.join("tiny.c");
        std::fs::set_permissions(&file, PermissionsExt::from_mode(0o600)).unwrap();
        let out = frugl(&["build", tiny, "-o", to.to_str().unwrap()]);
        assert!(out.status.success(), "{out:?}");
        assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    }
    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }

    let m = frugl_front::compile(&std::fs::read_to_string(tiny).unwrap()).unwrap();
    let mut t = frugl_train::Trainer::new(&m, Path::new(tiny).parent().unwrap(), None).unwrap();
    t.fit(m.train.as_ref().unwrap().budget).unwrap();
    let [b, bt] = t.shape;
    let steps = 5;
    let want = |batch: &frugl_train::Batch| -> Vec<f32> {
        let o = frugl_train::RunOptions {
            batch: Some(batch),
            ..frugl_train::RunOptions::new(steps, 0)
        };
        let run = t.run::<f32>(o.clone(), |_| {}).unwrap();
        run.losses.iter().map(|&l| l as f32).collect()
    };
    let cc = Command::new(CC)
        .current_dir(&dir)
        .args([
            "-std=c99",
            "-O2",
            "-ffp-contract=off",
            "-DFRUGL_GEMM_PORTABLE",
        ])
        .args(frugl_codegen_c::LOOP_FLAGS)
        .args(["tiny.c", "tiny_main.c", "-o", "tiny", "-lm", "-pthread"])
        .output()
        .unwrap();
    assert!(cc.status.success(), "{cc:?}");
    let got = |args: &[&str]| -> Vec<f32> {
        let run = Command::new(dir.join("tiny"))
            .args(["-n", &steps.to_string()])
            .args(args)
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(run.status.success(), "{run:?}");
        let stdout = String::from_utf8(run.stdout).unwrap();
        stdout
            .lines()
            .map(|l| l.rsplit(' ').next().unwrap().parse().unwrap())
            .collect()
    };

    let fed = frugl_train::batch(
        t.sources[0].1.tokens().unwrap(),
        bt,
        &[0, 7, 50, 99, 130, 400, 777, 1000],
    );
    let mut feed = Vec::new();
    for k in 1..=steps {
        for v in fed.idx.iter().chain(&fed.tgt) {
            feed.extend((*v as i32).to_ne_bytes());
        }
        for v in [k as f32, 0.003] {
            feed.extend(v.to_ne_bytes());
        }
    }
    std::fs::write(dir.join("feed.bin"), feed).unwrap();
    let losses = got(&["--feed", "feed.bin"]);
    assert_eq!(losses, want(&fed));
    assert!(losses[steps as usize - 1] < losses[0], "{losses:?}");

    let zeros = frugl_train::Batch {
        idx: vec![0.0; b * bt],
        tgt: vec![0.0; b * bt],
        mask: None,
        adv: None,
    };
    let losses = got(&[]);
    assert_eq!(losses, want(&zeros));
    // It says where those zeros come from.
    let run = Command::new(dir.join("tiny"))
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(
        c_stderr(run),
        "note: no --feed, so every step uses all-zero inputs (see the top of tiny_main.c)\n"
    );
    assert!(losses.windows(2).all(|w| w[1] < w[0]), "{losses:?}");

    // The driver's saves and frugl's checkpoints are different formats and
    // each side says so when given the other.
    got(&["--save", "c.ck"]);
    let out = frugl(&["sample", tiny, "--load", dir.join("c.ck").to_str().unwrap()]);
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("saved by a generated C program"),
        "{stderr}"
    );
    std::fs::write(dir.join("frugl.ck"), "frugl checkpoint 1\nstep 0\nend\n").unwrap();
    let out = Command::new(dir.join("tiny"))
        .args(["--load", "frugl.ck"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("checkpoint from `frugl train --save`"),
        "{stderr}"
    );

    // A save goes to a temporary file that then replaces the old one. A
    // failed save removes it.
    got(&["--load", "c.ck", "--save", "c.ck"]);
    std::fs::create_dir(dir.join("d.ck")).unwrap();
    let out = Command::new(dir.join("tiny"))
        .args(["--save", "d.ck"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let stderr = c_stderr(out);
    assert!(stderr.ends_with("\ncannot save d.ck\n"), "{stderr}");
    assert!(!dir.join("c.ck.tmp").exists() && !dir.join("d.ck.tmp").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The driver of a graph whose scalars have no values says how to set
/// them, so that a loss that does not move is not taken for a bug.
#[test]
fn driver_names_the_scalars_it_sets_to_zero() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-mlp-{}", std::process::id()));
    let mlp = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/compiler/mlp.fgir");
    let out = frugl(&["build", mlp, "-o", dir.to_str().unwrap(), "--emit-main"]);
    assert!(out.status.success(), "{out:?}");
    let cc = Command::new(CC)
        .current_dir(&dir)
        .args([
            "-std=c99",
            "-O2",
            "-ffp-contract=off",
            "-DFRUGL_GEMM_PORTABLE",
        ])
        .args(["mlp.c", "mlp_main.c", "-o", "mlp", "-lm", "-pthread"])
        .output()
        .unwrap();
    assert!(cc.status.success(), "{cc:?}");
    let run = |args: &[&str]| {
        let out = Command::new(dir.join("mlp")).args(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        c_stderr(out)
    };
    let zeros = "note: no --feed, so every step uses all-zero inputs (see the top of mlp_main.c)\n";
    assert_eq!(
        run(&[]),
        format!("{zeros}note: scalar lr is 0, set it with --scalar lr=V\n")
    );
    assert_eq!(run(&["--scalar", "lr=0.5"]), zeros);
    assert_eq!(run(&["-q"]), "");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--backend metal` trains on a Mac with a Metal GPU and elsewhere fails
/// and says why.
#[test]
fn metal_backend_trains_or_says_why_not() {
    let tiny = TINY;
    let cache = std::env::temp_dir().join(format!("frugl-cli-metal-{}", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", tiny, "--backend", "metal", "--steps", "3"])
        .args(["--sample", "0"])
        .env("XDG_CACHE_HOME", &cache)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&cache);
    let stderr = String::from_utf8(out.stderr).unwrap();
    if !have_metal() {
        let e = frugl_train::check_metal().unwrap_err();
        assert_eq!(out.status.code(), Some(1));
        assert_eq!(stderr, format!("error: --backend metal: {e}\n"));
        return;
    }
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    assert!(out.status.success(), "{stderr}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("Metal step compiled"), "{stdout}");
    assert!(stdout.contains("\n   3  "), "{stdout}");
}

/// A checkpoint of a run with `freeze` leaves out the frozen params, so no
/// export writes over the model that has them.
#[test]
fn export_keeps_the_model_that_the_program_starts_from() {
    let dir = folder("cli-base");
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    rhymes(&dir);
    let run = |args: &[&str]| {
        let out = frugl_in(&dir, args);
        let err = String::from_utf8(out.stderr).unwrap();
        // Both lines say what a wait is for.
        let err = err
            .replace("evaluating the model before the first step\n", "")
            .replace("writing the program and its params for PyTorch\n", "");
        (out.status.success(), err)
    };
    let done = |args: &[&str]| assert_eq!(run(args), (true, String::new()), "{args:?}");
    let whole = std::fs::read_to_string(examples.join("tiny.frugl")).unwrap();
    std::fs::write(dir.join("whole.frugl"), &whole).unwrap();
    let tuned = whole.replace(
        "  model     GPT2;",
        "  model     GPT2 from \"model.safetensors\";\n  freeze    wte;",
    );
    assert_ne!(tuned, whole);
    std::fs::write(dir.join("tuned.frugl"), tuned).unwrap();
    let train = |file, save| {
        let steps = ["--steps", "1", "--sample", "0", "--backend", "interp"];
        done(&[&["train", file, "--save", save][..], &steps].concat());
    };
    train("whole.frugl", "whole.ck");
    let base = dir.join("model.safetensors");
    done(&[
        "export",
        "whole.frugl",
        "--load",
        "whole.ck",
        "-o",
        "model.safetensors",
    ]);
    train("tuned.frugl", "tuned.ck");
    let before = std::fs::read(&base).unwrap();
    let export = ["export", "tuned.frugl", "--load", "tuned.ck"];
    let here = Path::new(".").join("model.safetensors");
    let torch = format!(
        "{} is the model that the program starts from, so export to another place",
        here.display()
    );
    let replaces = "-o model.safetensors would replace a file that this command reads, so name \
                    another file";
    for (to, want) in [
        (["--torch", "."], torch.as_str()),
        (["-o", "model.safetensors"], replaces),
    ] {
        let want = format!("error: {want}\n");
        assert_eq!(run(&[&export[..], &to].concat()), (false, want));
    }
    assert_eq!(std::fs::read(&base).unwrap(), before);
    assert!(!dir.join("model.py").exists());
    // Elsewhere both files have the frozen params too.
    done(&[&export[..], &["-o", "all.safetensors"]].concat());
    done(&[&export[..], &["--torch", "torch"]].concat());
    assert_eq!(
        std::fs::read(dir.join("torch/model.safetensors")).unwrap(),
        std::fs::read(dir.join("all.safetensors")).unwrap()
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--gemm mps` runs the Metal step's GEMMs in Metal Performance Shaders,
/// whose losses are close to the tiled kernel's. It needs `--backend metal`.
#[test]
fn gemm_mps_trains_on_metal() {
    let tiny = TINY;
    let cache = std::env::temp_dir().join(format!("frugl-cli-gemm-{}", std::process::id()));
    let train = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", tiny, "--steps", "3", "--sample", "0"])
            .args(args)
            .env("XDG_CACHE_HOME", &cache)
            .output()
            .unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        (
            out.status.success(),
            String::from_utf8(out.stdout).unwrap(),
            stderr,
        )
    };
    let (ok, _, e) = train(&["--gemm", "fast"]);
    assert!(!ok);
    assert_eq!(e, "error: --gemm needs tiled or mps\n");
    let (ok, _, e) = train(&["--backend", "interp", "--gemm", "mps"]);
    assert!(!ok);
    assert_eq!(e, "error: --gemm needs --backend metal\n");
    if !have_metal() || !have_cc() {
        eprintln!("Metal part skipped, needs `cc` and a Metal device");
        return;
    }
    let loss = |args: &[&str]| {
        let (ok, out, e) = train(&[&["--backend", "metal"], args].concat());
        assert!(ok, "{e}");
        let gemm = format!(
            "GEMM: Metal {}\n",
            if args[1] == "mps" { "MPS" } else { "tiled" }
        );
        assert!(out.contains(&gemm), "{out}");
        let line = out.lines().find(|l| l.starts_with("   3  ")).unwrap();
        line[6..].parse::<f64>().unwrap()
    };
    let (tiled, mps) = (loss(&["--gemm", "tiled"]), loss(&["--gemm", "mps"]));
    let _ = std::fs::remove_dir_all(&cache);
    assert!((tiled - mps).abs() < 1e-3, "tiled {tiled}, MPS {mps}");
}

/// `--matmul` picks what a CUDA step multiplies in, so it needs
/// `--backend cuda`.
#[test]
fn matmul_needs_the_cuda_backend() {
    let tiny = TINY;
    for (args, err) in [
        (&["--matmul", "f16"][..], "--matmul needs --backend cuda"),
        (
            &["--backend", "c", "--matmul", "f32"],
            "--matmul needs --backend cuda",
        ),
        (
            &["--backend", "cuda", "--matmul", "half"],
            "--matmul needs f32 or f16",
        ),
    ] {
        let out = frugl(&[&["train", tiny, "--steps", "1"], args].concat());
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert_eq!(
            String::from_utf8(out.stderr).unwrap(),
            format!("error: {err}\n")
        );
    }
}

/// `--devices` trains a CUDA step on several GPUs, so it needs `--backend
/// cuda` and a step that takes batches from the data.
#[test]
fn devices_need_the_cuda_backend() {
    let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    let tiny = &format!("{examples}/tiny/tiny.frugl")[..];
    let grpo = &format!("{examples}/grpo/grpo.frugl")[..];
    let dir = folder("cli-devices");
    let src = std::fs::read_to_string(tiny).unwrap();
    let two = dir.join("two.frugl");
    std::fs::write(&two, src.replace("  steps ", "  accumulate 2;\n  steps ")).unwrap();
    let two = two.to_str().unwrap();
    let line = std::fs::read_to_string(grpo).unwrap();
    let line = 1 + line
        .lines()
        .position(|l| l.starts_with("  reward "))
        .unwrap();
    for (args, err) in [
        (
            &[tiny, "--devices", "2"][..],
            "--devices needs --backend cuda".into(),
        ),
        (
            &[tiny, "--profile", "--devices", "2"],
            "--profile times a step on the CPU, leave out --devices".into(),
        ),
        (
            &[tiny, "--profile", "--backend", "cuda", "--devices", "2"],
            "--profile times a step on the CPU, leave out --devices".into(),
        ),
        (
            &[tiny, "--backend", "cuda", "--devices", "0"],
            "--devices needs at least 1".into(),
        ),
        (
            &[grpo, "--backend", "cuda", "--devices", "2"],
            format!(
                "{grpo}:{line}:3: the `reward` clause draws its own batches and trains on \
                 one GPU, leave out --devices"
            ),
        ),
        (
            &[two, "--backend", "cuda", "--devices", "9223372036854775808"],
            "--devices 9223372036854775808 is too large. Give the number of GPUs to train on"
                .into(),
        ),
    ] {
        let out = frugl(&[&["train"][..], args, &["--steps", "1"]].concat());
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert_eq!(
            String::from_utf8(out.stderr).unwrap(),
            format!("error: {err}\n")
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--backend cuda` trains and samples on a machine with `nvcc` and a CUDA
/// GPU and elsewhere fails and says what is missing.
#[test]
fn cuda_backend_trains_or_says_why_not() {
    let tiny = TINY;
    let cache = std::env::temp_dir().join(format!("frugl-cli-cuda-{}", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", tiny, "--backend", "cuda", "--steps", "3"])
        .args(["--sample", "20"])
        .env("XDG_CACHE_HOME", &cache)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&cache);
    let stderr = String::from_utf8(out.stderr).unwrap();
    if let Err(e) = frugl_train::check_cuda() {
        let whys = ["`nvcc`", "NVIDIA driver", "WSL 2"];
        assert!(whys.iter().any(|w| e.contains(w)), "{e}");
        assert_eq!(out.status.code(), Some(1));
        assert_eq!(stderr, format!("error: --backend cuda: {e}\n"));
        return;
    }
    assert!(out.status.success(), "{stderr}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("CUDA step compiled"), "{stdout}");
    assert!(stdout.contains("GEMM: cuBLAS"), "{stdout}");
    assert!(stdout.contains("\n   3  "), "{stdout}");
}

/// `frugl export` writes a checkpoint's params to a safetensors file and
/// `frugl sample` gives the same text from either file.
#[test]
fn export_writes_params_that_sample_reads() {
    let dir = folder("cli-export");
    let tiny = TINY;
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (ck, st) = (path("tiny.ck"), path("tiny.safetensors"));
    let out = frugl(&[
        "train",
        tiny,
        "--steps",
        "2",
        "--sample",
        "0",
        "--backend",
        "interp",
        "--save",
        &ck,
    ]);
    assert!(out.status.success(), "{out:?}");
    let out = frugl(&["export", tiny, "--load", &ck, "-o", &st]);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        format!("wrote {st}\n")
    );
    let sample = |file: &str| {
        let args = ["sample", tiny, "--load", file, "--backend", "interp"];
        let out = frugl(&[&args[..], &["--tokens", "20"]].concat());
        assert!(out.status.success(), "{out:?}");
        out.stdout
    };
    assert_eq!(sample(&ck), sample(&st));

    let err = |args: &[&str]| {
        let out = frugl(args);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    // For PyTorch the same params go next to a model.py.
    let torch = path("torch");
    let (code, weights) = (
        dir.join("torch").join("model.py"),
        dir.join("torch").join("model.safetensors"),
    );
    let to_torch = ["export", tiny, "--load", &ck, "--torch", &torch];
    // A link has one of the names, also if its file is not there.
    #[cfg(unix)]
    for file in [&code, &weights] {
        let _ = std::fs::create_dir(&torch);
        std::os::unix::fs::symlink(dir.join("new"), file).unwrap();
        let e = err(&to_torch);
        assert!(
            e.contains(&format!("{} is there already", file.display())),
            "{e}"
        );
        assert!(!dir.join("new").exists());
        std::fs::remove_file(file).unwrap();
    }
    let out = frugl(&to_torch);
    assert!(out.status.success(), "{out:?}");
    let want = format!("wrote {}\nwrote {}\n", code.display(), weights.display());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), want);
    let golden = include_str!("../../frugl-front/tests/golden/tiny.py");
    assert_eq!(std::fs::read_to_string(&code).unwrap(), golden);
    assert_eq!(
        std::fs::read(&weights).unwrap(),
        std::fs::read(&st).unwrap()
    );
    // It keeps what someone went on with, whichever of the two is there.
    for kept in [&code, &weights] {
        let e = err(&to_torch);
        let want = format!(
            "error: {} is there already. Move it or give --torch another folder\n",
            kept.display()
        );
        assert_eq!(e, want);
        std::fs::remove_file(kept).unwrap();
    }
    let e = err(&[&to_torch[..], &["--gguf"]].concat());
    assert_eq!(
        e,
        "error: --torch DIR goes with --load and --data and no other option\n"
    );

    let e = err(&["export", tiny, "--load", &ck, "-o", &st, "--hf-gpt2"]);
    assert_eq!(
        e,
        "error: a Hugging Face GPT-2 model reads GPT-2 tokens, the data is text\n"
    );
    let e = err(&["export", tiny, "--load", &ck, "-o", &st, "--merge-lora"]);
    assert_eq!(
        e,
        "error: the program has no LoRA update to merge: no sum \
         `x @ w.T + (x @ a.T) @ b.T * s` of params `w`, `a` and `b`\n"
    );
    let e = err(&[
        "export",
        tiny,
        "--load",
        &ck,
        "-o",
        &st,
        "--merge-lora",
        "--hf-gpt2",
    ]);
    assert_eq!(e, "error: --merge-lora does not go with --hf-gpt2\n");
    let e = err(&["export", tiny, "--load", &ck]);
    assert_eq!(
        e,
        "error: export needs -o FILE, or --torch DIR for PyTorch\n"
    );
    let e = err(&["train", tiny, "--load", &st]);
    assert!(e.contains("has params but no optimizer state"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// LoRA on the tiny model: a program that adds low-rank params to the model
/// it loads names them as it starts them from their init, and freezing the
/// other params makes the step plan less memory.
#[test]
fn lora_params_start_from_their_init_and_plan_less() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let dir = folder("cli-lora");
    rhymes(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let src = std::fs::read_to_string(tiny.join("tiny.frugl")).unwrap();
    std::fs::write(dir.join("tiny.frugl"), &src).unwrap();
    let (prog, ck) = (path("tiny.frugl"), path("tiny.ck"));
    let args = ["--steps", "1", "--sample", "0", "--backend", "interp"];
    let out = frugl(&[&["train", &prog, "--save", &ck], &args[..]].concat());
    assert!(out.status.success(), "{out:?}");

    let mut full = src;
    for (from, to) in [
        (
            "  param lnf_b:  f32[C]          = zeros;\n",
            "  param lnf_b:  f32[C]          = zeros;\n  param lora_down: f32[L, 4, C] = normal(0.02);\n  param lora_up:   f32[L, 3*C, 4] = zeros;\n",
        ),
        (
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]))",
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.lora_down[l].T) @ m.lora_up[l].T)",
        ),
        ("  model     GPT2;", "  model     GPT2 from \"tiny.ck\";"),
    ] {
        assert!(full.contains(from), "tiny.frugl no longer has `{from}`");
        full = full.replacen(from, to, 1);
    }
    let lora = full.replacen("  steps", "  freeze wte, wpe, *_w, *_b;\n  steps", 1);
    std::fs::write(dir.join("full.frugl"), &full).unwrap();
    std::fs::write(dir.join("lora.frugl"), &lora).unwrap();

    // Training creates the folder of the file it saves.
    let lora_ck = path("new/lora.ck");
    // The model is f32, so a run that keeps it in bf16 trains on rounded
    // values of it.
    let lora = path("lora.frugl");
    let train = |save: &str| {
        let train = ["train", &lora, "--weights", "f32", "--save", save];
        frugl(&[&train[..], &args[..]].concat())
    };
    let out = train(&lora_ck);
    let stdout = stdout(out);
    let want =
        format!("starting from {ck}\nnew params on top of those in the file: lora_down, lora_up\n");
    assert!(stdout.contains(&want), "{stdout}");

    // Merged into qkv_w, the LoRA update samples the same text with the
    // program without LoRA.
    let merged = path("merged.safetensors");
    let export = [
        "export",
        &path("lora.frugl"),
        "--load",
        &lora_ck,
        "-o",
        &merged,
    ];
    let out = frugl(&[&export[..], &["--merge-lora"]].concat());
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        format!(
            "merged `lora_down` and `lora_up` into `qkv_w`, scale 1, 2 updates\nwrote {merged}\n"
        )
    );
    let sample = |prog: &str, file: &str| {
        let args = ["sample", &path(prog), "--load", file, "--backend", "interp"];
        let out = frugl(&[&args[..], &["--tokens", "40", "--weights", "f32"]].concat());
        assert!(out.status.success(), "{out:?}");
        out.stdout
    };
    assert_eq!(
        sample("lora.frugl", &lora_ck),
        sample("tiny.frugl", &merged)
    );

    // A name that ends in .safetensors saves only what trained. It samples
    // and exports as the full checkpoint does.
    let small = path("lora.safetensors");
    let run = train(&small);
    assert!(run.status.success(), "{run:?}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    let n = stdout
        .lines()
        .find_map(|l| l.strip_prefix("saved the 2 of "));
    assert!(
        n.is_some_and(|n| n.ends_with(&format!(
            " params that trained to {small}. The model is ready to use"
        ))),
        "{stdout}"
    );
    let size = |file: &str| std::fs::metadata(file).unwrap().len();
    // The checkpoint leaves out the frozen params too.
    assert!(size(&small) < size(&lora_ck) && size(&lora_ck) * 20 < size(&ck));
    assert_eq!(sample("lora.frugl", &small), sample("lora.frugl", &lora_ck));
    let again = path("again.safetensors");
    let export = ["export", &path("lora.frugl"), "--merge-lora", "-o", &again];
    let run = frugl(&[&export[..], &["--load", &small]].concat());
    assert!(run.status.success(), "{run:?}");
    assert!(std::fs::read(&again).unwrap() == std::fs::read(&merged).unwrap());
    // The model is in f32, so --weights f32 keeps every bit.
    let run = frugl(&[&export[..], &["--load", &small, "--weights", "f32"]].concat());
    assert!(run.status.success(), "{run:?}");
    assert!(std::fs::read(&again).unwrap() == std::fs::read(&merged).unwrap());

    // No run resumes from it. That ends before the first step and leaves the
    // file alone.
    let before = std::fs::read(&small).unwrap();
    let resume = ["train", &lora, "--load", &small, "--save", &lora_ck];
    let run = frugl(&[&resume[..], &args[..]].concat());
    assert_eq!(run.status.code(), Some(1));
    let err = String::from_utf8(run.stderr).unwrap();
    let want = "no optimizer state, so no run can resume from it";
    assert!(err.contains(want), "{err}");
    assert!(std::fs::read(&small).unwrap() == before);

    // Without the model it was trained on it does not load.
    std::fs::rename(&ck, path("moved.ck")).unwrap();
    for file in [&small, &lora_ck] {
        let run = frugl(&["sample", &path("lora.frugl"), "--load", file]);
        assert_eq!(run.status.code(), Some(1));
        let err = String::from_utf8(run.stderr).unwrap();
        assert!(err.contains(&format!("but there is no {ck}")), "{err}");
    }
    std::fs::rename(path("moved.ck"), &ck).unwrap();

    // The bytes of the plan report line that starts with `what`, with
    // the frozen params stored as `weights`.
    let bytes_with = |prog: &str, what: &str, weights: &str| -> u64 {
        let plan = [
            "plan",
            &path(prog),
            "--budget",
            "none",
            "--weights",
            weights,
        ];
        let out = frugl(&plan);
        let stdout = self::stdout(out);
        let line = stdout.lines().find(|l| l.starts_with(what)).unwrap();
        let n = line.split_once('(').unwrap().1.split_once(' ').unwrap().0;
        n.parse().unwrap()
    };
    let bytes = |prog: &str, what: &str| bytes_with(prog, what, "f32");
    let (full_total, lora_total) = (bytes("full.frugl", "total"), bytes("lora.frugl", "total"));
    let persistent = |p| bytes(p, "persistent");
    assert!(lora_total < full_total, "{lora_total} vs {full_total}");
    assert!(persistent("lora.frugl") < persistent("full.frugl"));
    // By default the frozen params are stored in bf16, which saves 2 of
    // their 4 bytes. The full fine-tune keeps 8 bytes of AdamW state for
    // each of them, which LoRA saves. A full fine-tune freezes nothing, so
    // it plans the same.
    let narrow = |p, what| bytes_with(p, what, "bf16");
    assert_eq!(narrow("full.frugl", "total"), full_total);
    let state = persistent("full.frugl") - persistent("lora.frugl");
    let saved = persistent("lora.frugl") - narrow("lora.frugl", "persistent");
    assert!(
        (saved * 4).abs_diff(state) * 100 < state,
        "{saved} of {state}"
    );
    assert!(narrow("lora.frugl", "total") < lora_total);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `sample` says when a model has no KV cache and still samples with the
/// whole forward model.
#[test]
fn sample_notes_a_model_without_a_cache() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let dir = folder("cli-nocache");
    rhymes(&dir);
    let src = std::fs::read_to_string(tiny.join("tiny.frugl")).unwrap();
    let mask = "softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1)";
    assert!(src.contains(mask));
    let programs = [
        ("masked.frugl", src.clone()),
        (
            "unmasked.frugl",
            src.replace(mask, "softmax(q @ k.T * (1.0 / sqrt(HS)), -1)"),
        ),
    ];
    for (name, text) in programs {
        let (prog, ck) = (dir.join(name), dir.join(format!("{name}.ck")));
        std::fs::write(&prog, text).unwrap();
        let (prog, ck) = (prog.to_str().unwrap(), ck.to_str().unwrap());
        let out = frugl(&[
            "train",
            prog,
            "--backend",
            "interp",
            "--f32",
            "--steps",
            "1",
            "--sample",
            "0",
            "--save",
            ck,
        ]);
        assert!(out.status.success(), "{out:?}");
        let out = frugl(&[
            "sample",
            prog,
            "--load",
            ck,
            "--backend",
            "interp",
            "--tokens",
            "20",
        ]);
        assert!(out.status.success(), "{out:?}");
        let stderr = String::from_utf8(out.stderr).unwrap();
        let noted = stderr.contains("note: this model has no KV cache");
        assert_eq!(noted, name == "unmasked.frugl", "{stderr}");
        assert!(out.stdout.len() > 20, "{:?}", out.stdout);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl sample` with several prompts generates their texts at once, in
/// rows of the model, and prints what it prints for each prompt alone:
/// text `k` draws with seed `--seed + k`.
#[test]
fn sample_takes_several_prompts() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let dir = folder("cli-rows");
    let prog = tiny.join("tiny.frugl");
    let (prog, ck) = (prog.to_str().unwrap(), dir.join("tiny.ck"));
    let ck = ck.to_str().unwrap();
    let out = frugl(&[
        "train",
        prog,
        "--backend",
        "interp",
        "--f32",
        "--steps",
        "1",
        "--sample",
        "0",
        "--save",
        ck,
    ]);
    assert!(out.status.success(), "{out:?}");
    let sample = |more: &[&str]| {
        let mut args = vec!["sample", prog, "--load", ck, "--backend", "interp"];
        args.extend(["--tokens", "8", "--seed", "3"]);
        args.extend(more);
        frugl(&args)
    };
    let text = |more: &[&str]| {
        let out = sample(more);
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let prompts = ["ma", "little", "h"];
    let mut want = String::new();
    for (k, p) in prompts.iter().enumerate() {
        if k > 0 {
            want += "---\n";
        }
        want += &text(&["--prompt", p, "--seed", &format!("{}", 3 + k)]);
    }
    let all = ["--prompt", "ma", "--prompt", "little", "--prompt", "h"];
    assert_eq!(text(&all), want);
    assert_eq!(text(&[&all[..], &["--rows", "2"]].concat()), want);
    let out = sample(&[&all[..], &["--rows", "0"]].concat());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("--rows must be a positive integer"),
        "{stderr}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What `frugl new --weights` names is in the program, so that `frugl plan`
/// and the commands that train and sample need no `--weights` of their own.
#[test]
fn new_writes_the_weights_you_name_into_the_program() {
    let dir = folder("cli-weights-named");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (config, prog) = (path("config.json"), path("small.frugl"));
    let small = r#"{"architectures": ["LlamaForCausalLM"], "hidden_act": "silu",
        "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4,
        "num_hidden_layers": 2, "num_key_value_heads": 2, "rms_norm_eps": 1e-05,
        "rope_scaling": null, "rope_theta": 10000.0, "tie_word_embeddings": false,
        "vocab_size": 256}"#;
    std::fs::write(&config, small).unwrap();
    let run = |args: &[&str]| {
        let out = frugl(args);
        assert!(out.status.success(), "{args:?}: {out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let new = |more: &[&str]| {
        let args = ["new", &config, "-o", &prog, "--lora", "4"];
        run(&[&args[..], &["--context", "64"], more].concat());
        std::fs::read_to_string(&prog).unwrap()
    };
    let cuda = |more: &[&str]| run(&[&["plan", &prog, "--backend", "cuda"][..], more].concat());

    // A program that names none trains in f16 on CUDA.
    assert!(!new(&[]).contains(" for frozen;"));
    let given = ["bf16", "f16", "f32", "q8", "q4"].map(|w| (w, cuda(&["--weights", w])));
    assert_eq!(cuda(&[]), given[1].1);
    assert_ne!(given[0].1, given[1].1);
    for (w, plan) in given {
        let src = new(&["--weights", w]);
        assert!(
            src.contains(&format!("\n  store     {w} for frozen;")),
            "{src}"
        );
        assert_eq!(cuda(&[]), plan, "{w}");
        let sampling = run(&["plan", &prog, "--sample"]);
        let head = format!("{prog}: sampling with {w} weights");
        assert!(sampling.starts_with(&head), "{sampling}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl sample` and `frugl plan --sample` store the params as the
/// program's `store DTYPE for frozen` says, as `frugl train` does, unless
/// `--weights` says otherwise.
#[test]
fn sampling_stores_the_weights_of_the_program() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let dir = folder("cli-stored");
    rhymes(&dir);
    let src = std::fs::read_to_string(tiny.join("tiny.frugl")).unwrap();
    let (prog, ck) = (dir.join("q4.frugl"), dir.join("tiny.ck"));
    let q4 = src.replacen("  steps", "  store q4 for frozen;\n  steps", 1);
    std::fs::write(&prog, q4).unwrap();
    let (prog, ck) = (prog.to_str().unwrap(), ck.to_str().unwrap());

    let plan = |more: &[&str]| {
        let out = frugl(&[&["plan", prog, "--sample"][..], more].concat());
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let head = |w: &str| format!("{prog}: sampling with {w} weights");
    assert!(plan(&[]).starts_with(&head("q4")), "{}", plan(&[]));
    let bf16 = plan(&["--weights", "bf16"]);
    assert!(bf16.starts_with(&head("bf16")), "{bf16}");

    // After 100 steps the greedy text with q4 weights differs from bf16.
    let mut train = vec!["train", prog, "--backend", "interp", "--f32"];
    train.extend(["--steps", "100", "--sample", "0", "--save", ck]);
    let out = frugl(&train);
    assert!(out.status.success(), "{out:?}");
    let text = |more: &[&str]| {
        let mut args = vec!["sample", prog, "--load", ck, "--backend", "interp"];
        args.extend(["--tokens", "32", "--temperature", "0"]);
        let out = frugl(&[&args[..], more].concat());
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let stored = text(&[]);
    assert_eq!(stored, text(&["--weights", "q4"]));
    assert_ne!(stored, text(&["--weights", "bf16"]));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A Hugging Face `tokenizer.json` with a byte-level BPE model over a few
/// bytes.
const TOKENIZER_JSON: &str = r#"{
  "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": true}],
  "normalizer": null,
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
  "decoder": {"type": "ByteLevel"},
  "model": {
    "type": "BPE",
    "vocab": {"<|endoftext|>": 0, "a": 1, "b": 2, "c": 3, "\u0120": 4, "ab": 5, "bc": 6,
              "\u0120a": 7, "\u010a": 8},
    "merges": ["b c", "a b", "\u0120 a"]
  }
}"#;

#[test]
fn encode_writes_a_token_file() {
    let dir = folder("cli-encode");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (text, tk, out) = (path("text.txt"), path("tokenizer.json"), path("text.bin"));
    std::fs::write(&tk, TOKENIZER_JSON).unwrap();
    std::fs::write(&text, "ab abc\n").unwrap();
    let run = frugl(&["encode", &text, "--tokenizer", &tk, "-o", &out]);
    assert!(run.status.success(), "{run:?}");
    assert_eq!(
        String::from_utf8(run.stdout).unwrap(),
        format!("wrote {out}: 5 tokens\n")
    );
    // llm.c's header of 256 words, then the end-of-text token and the
    // tokens of `ab`, ` a`, `bc` and the newline.
    let bytes = std::fs::read(&out).unwrap();
    let head: Vec<u8> = [20240520, 1, 5]
        .iter()
        .flat_map(|w: &i32| w.to_le_bytes())
        .collect();
    assert_eq!(bytes[..12], head[..]);
    assert_eq!(bytes[12..1024], [0; 1012]);
    assert_eq!(bytes[1024..], [0, 0, 5, 0, 7, 0, 6, 0, 8, 0]);

    std::fs::write(&text, "ab d").unwrap();
    for (args, want) in [
        (
            &["encode", &text, "--tokenizer", &tk, "-o", &out][..],
            "the text has 'd', which the tokenizer has no token for",
        ),
        (
            &["encode", &text, "-o", &out],
            "encode needs --tokenizer FILE",
        ),
        (
            &["encode", &text, "--tokenizer", &tk],
            "encode needs -o FILE",
        ),
        (
            &["encode", &text, "--tokenizer", &text, "-o", &out],
            "too short for the header of an llm.c tokenizer file",
        ),
        (
            &["encode", &text, "--tokenizer", &tk, "-o", &text],
            "would replace a file that this command reads",
        ),
        (
            &["encode", &text, "--tokenizer", &tk, "-o", &tk],
            "would replace a file that this command reads",
        ),
    ] {
        let run = frugl(args);
        assert!(!run.status.success(), "{args:?}");
        let err = String::from_utf8(run.stderr).unwrap();
        assert!(err.contains(want), "{args:?}: {err}");
    }
    assert_eq!(std::fs::read_to_string(&text).unwrap(), "ab d");
    assert_eq!(std::fs::read_to_string(&tk).unwrap(), TOKENIZER_JSON);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A text file given to a model that reads tokens or conversations is an
/// error with the lines that turn the file into what the model reads.
#[test]
fn a_text_file_for_a_downloaded_model_says_how_to_write_it() {
    let dir = folder("cli-kinds");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (prog, tk) = (path("t.frugl"), path("tokenizer.json"));
    let (notes, weights) = (path("notes.txt"), path("model.safetensors"));
    let tiny = include_str!("../../../examples/tiny/tiny.frugl");
    let write = |train: &str, val: &str| {
        let src = tiny
            .replace(
                "model     GPT2;",
                "model     GPT2 from \"model.safetensors\";",
            )
            .replace("\"rhymes.txt\"", &format!("\"{train}\""))
            .replace("\"rhymes_val.txt\"", &format!("\"{val}\""));
        assert!(src.contains("from \"model.safetensors\""));
        std::fs::write(&prog, src).unwrap();
    };
    let train = |args: &[&str]| {
        let out = frugl(&[&["train", &prog, "--backend", "interp"][..], args].concat());
        assert_eq!(out.status.code(), Some(1));
        String::from_utf8(out.stderr).unwrap()
    };
    std::fs::write(&notes, "ab abc\n").unwrap();
    std::fs::write(&weights, "").unwrap();
    std::fs::write(&tk, TOKENIZER_JSON).unwrap();

    // With --tokenizer or without it, since the weights lie next to one.
    write("notes.txt", "notes.txt");
    let e = train(&["--tokenizer", &tk]);
    assert!(
        e.contains("learns from tokens and not from a .txt file"),
        "{e}"
    );
    assert_eq!(train(&[]), e);
    // The printed line runs as it is.
    if cfg!(unix) {
        let line = e.lines().find(|l| l.contains("frugl encode")).unwrap();
        let args = line.trim().strip_prefix("frugl ").unwrap();
        let exe = env!("CARGO_BIN_EXE_frugl");
        let run = Command::new("sh")
            .args(["-c", &format!("'{exe}' {args}")])
            .output()
            .unwrap();
        assert!(run.status.success(), "{run:?}");
        assert!(dir.join("notes.bin").exists());
    }

    // `lines` gives characters, so the error shows a line of a
    // conversation. Sampling fails the same way.
    let src = std::fs::read_to_string(&prog).unwrap();
    let lines = "lines(\"notes.txt\", B, T, answer_after = \" > \")";
    std::fs::write(&prog, src.replace("tokens(\"notes.txt\", B, T)", lines)).unwrap();
    let e = train(&["--tokenizer", &tk]);
    let want = format!("error: {notes}: this model reads tokens and `lines` gives it characters\n");
    assert!(e.starts_with(&want), "{e}");
    assert!(e.contains(r#"{"messages": [{"role": "user""#), "{e}");
    assert!(e.contains("`frugl new --chat` writes"), "{e}");
    assert_eq!(train(&[]), e);
    let out = frugl(&["sample", &prog, "--load", &weights, "--backend", "interp"]);
    assert_eq!(String::from_utf8(out.stderr).unwrap(), e);

    // One file in tokens and the other still text.
    std::fs::write(path("notes.bin"), "").unwrap();
    write("notes.bin", "notes.txt");
    assert_eq!(train(&[]).matches("frugl encode").count(), 1);

    // Text in place of conversations.
    std::fs::write(path("val.jsonl"), "").unwrap();
    write("train.jsonl", "val.jsonl");
    let e = train(&["--data", &notes]);
    let val = path("val.jsonl");
    assert!(
        e.starts_with(&format!(
            "error: {notes} holds text and {val} holds conversations,"
        )),
        "{e}"
    );
    assert!(e.contains(r#"{"messages": [{"role": "user""#), "{e}");
    assert!(e.contains("`frugl new` writes without --chat"), "{e}");

    // A model that learns characters from nothing takes text as before.
    std::fs::write(&prog, tiny).unwrap();
    std::fs::write(path("rhymes.txt"), "abc\n".repeat(50)).unwrap();
    std::fs::write(path("rhymes_val.txt"), "abc\n".repeat(50)).unwrap();
    let out = frugl(&["train", &prog, "--backend", "interp", "--steps", "1"]);
    assert!(out.status.success(), "{out:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The file of a downloaded model says that it reads tokens when there is
/// no tokenizer next to it. `check`, `plan`, `serve` and a build for the web
/// give the error of `train`.
/// A model that learned characters may start a run on `lines`.
#[test]
fn a_downloaded_model_without_its_tokenizer_takes_no_lines() {
    let dir = folder("cli-lines");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let prog = path("t.frugl");
    let write = |weights: &str, data: &str| {
        let src = include_str!("../../../examples/tiny/tiny.frugl")
            .replace("GPT2;", &format!("GPT2 from \"{weights}\";"))
            .replace("tokens(\"rhymes.txt\", B, T)", data)
            .replace("tokens(\"rhymes_val.txt\", B, T)", data);
        assert!(src.contains(&format!("from \"{weights}\"")) && src.contains(data));
        std::fs::write(&prog, src).unwrap();
    };
    let fails = |args: &[&str]| {
        let out = frugl(args);
        assert_eq!(out.status.code(), Some(1), "{args:?}: {out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    let safetensors = |name: &str, header: &str| {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        std::fs::write(path(name), bytes).unwrap();
    };
    std::fs::write(path("notes.txt"), "ab > abc\n").unwrap();
    safetensors("hub.safetensors", "{}");
    std::fs::write(path("llmc.bin"), 20240326i32.to_le_bytes()).unwrap();
    let lines = "lines(\"notes.txt\", B, T, answer_after = \" > \")";
    for weights in ["hub.safetensors", "llmc.bin"] {
        write(weights, lines);
        let e = fails(&["train", &prog, "--backend", "interp"]);
        let what = "this model reads tokens and `lines` gives it characters\n";
        assert!(e.contains(what), "{weights}: {e}");
        assert!(e.contains("`frugl new --chat` writes"), "{weights}: {e}");
        for args in [
            &["check", &prog][..],
            &["plan", &prog],
            &["plan", &prog, "--sample"],
            &["serve", &prog, "--load", &path(weights)],
            &["build", &prog, "--target", "web", "-o", &path("web")],
        ] {
            assert_eq!(fails(args), e, "{weights}: {args:?}");
        }
        write(weights, "tokens(\"notes.txt\", B, T)");
        let e = fails(&["train", &prog, "--backend", "interp"]);
        let what = "learns from tokens and not from a .txt file";
        assert!(e.contains(what), "{weights}: {e}");
    }

    std::fs::write(path("tokenizer.json"), TOKENIZER_JSON).unwrap();
    safetensors(
        "own.safetensors",
        r#"{"__metadata__": {"frugl.vocab": "97 98"}}"#,
    );
    write("own.safetensors", lines);
    for cmd in ["check", "plan"] {
        let out = frugl(&[cmd, &prog]);
        assert!(out.status.success(), "{out:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl chat` and `frugl serve` say how long a context the model takes when
/// `--context` is longer, for every family of models. Without `--context` a
/// short model gets all that it takes.
#[test]
fn a_context_longer_than_the_model_takes_is_an_error() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-longest-{}", std::process::id()));
    let model = dir.join("model");
    std::fs::create_dir_all(&model).unwrap();
    let name = model.to_str().unwrap();
    let llama = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 2,
        "rms_norm_eps": 1e-05, "vocab_size": 259, "max_position_embeddings": 64}"#;
    let of = |family: &str| llama.replace("LlamaFor", &format!("{family}For"));
    let window = r#""sliding_window": 32, "max_position"#;
    let gemma3 = r#"{"architectures": ["Gemma3ForCausalLM"], "head_dim": 8, "hidden_size": 16,
        "intermediate_size": 24, "num_attention_heads": 4, "num_key_value_heads": 1,
        "num_hidden_layers": 1, "sliding_window": 8, "vocab_size": 30,
        "max_position_embeddings": 64}"#;
    let designs = include_bytes!("../../frugl-train/tests/designs_golden.json");
    let designs = frugl_train::json::Json::parse(designs).unwrap();
    let families = include_bytes!("../../frugl-train/tests/families_golden.json");
    let families = frugl_train::json::Json::parse(families).unwrap();
    let design = |name| {
        let golden = designs.get(name).or(families.get(name));
        golden.unwrap().get("config").unwrap().tojson()
    };
    for (config, longest) in [
        (llama.to_string(), 64),
        (of("Mistral").replace(r#""max_position"#, window), 32),
        (of("Qwen2"), 64),
        (of("Qwen3").replace('{', r#"{"head_dim": 16, "#), 64),
        (gemma3.to_string(), 64),
        (design("gpt2"), 16),
        (design("nanbeige"), 64),
        (design("lfm3"), 64),
        (design("granite"), 64),
        (design("smollm3"), 64),
        (design("olmo2"), 64),
        (
            include_str!("../../frugl-train/tests/qwen2_moe_config.json").into(),
            64,
        ),
        (
            include_str!("../../frugl-train/tests/qwen3_moe_config.json").into(),
            64,
        ),
        (
            include_str!("../../frugl-train/tests/qwen3_5_config.json").into(),
            64,
        ),
        (
            include_str!("../../frugl-train/tests/qwen3_5_moe_config.json").into(),
            64,
        ),
        (
            include_str!("../../frugl-train/tests/gemma4_config.json").into(),
            64,
        ),
        (
            include_str!("../../frugl-train/tests/muse_glimmer_config.json").into(),
            4096,
        ),
    ] {
        std::fs::write(model.join("config.json"), &config).unwrap();
        let run = |cmd: &str, context: &[&str]| {
            let args = [&[cmd, name, "--backend", "interp"][..], context].concat();
            let out = frugl(&args);
            assert_eq!(out.status.code(), Some(1), "{args:?}: {out:?}");
            String::from_utf8(out.stderr).unwrap()
        };
        let long = (longest + 1).to_string();
        for cmd in ["chat", "serve"] {
            let e = run(cmd, &["--context", &long]);
            assert_eq!(
                e,
                format!(
                    "error: a context of {long} tokens is longer than the {longest} that {name} \
                     takes. Use --context {longest} or less\n"
                ),
                "{config}"
            );
            // The next check is that of the other files.
            for context in [&["--context", &longest.to_string()][..], &[]] {
                let e = run(cmd, context);
                assert!(e.contains("has no model.safetensors"), "{config}: {e}");
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl score --choices` scores each choice of a question by the sum of
/// its log probabilities, in the interpreter as in C, and skips a question
/// with a choice longer than the context.
#[test]
fn score_with_choices_counts_the_likeliest_choices() {
    let dir = folder("cli-choices");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (prog, tk, ck) = (path("t.frugl"), path("tokenizer.json"), path("t.ck"));
    std::fs::write(&tk, TOKENIZER_JSON).unwrap();
    for (bin, n) in [("train.bin", 60), ("val.bin", 30)] {
        std::fs::write(path("text.txt"), "ab abc\n".repeat(n)).unwrap();
        let out = frugl(&[
            "encode",
            &path("text.txt"),
            "--tokenizer",
            &tk,
            "-o",
            &path(bin),
        ]);
        assert!(out.status.success(), "{out:?}");
    }
    let src = include_str!("../../../examples/tiny/tiny.frugl")
        .replace("rhymes.txt", "train.bin")
        .replace("rhymes_val.txt", "val.bin");
    std::fs::write(&prog, src).unwrap();
    let train = [
        "train",
        &prog,
        "--backend",
        "interp",
        "--f32",
        "--steps",
        "20",
    ];
    let out = frugl(&[&train[..], &["--sample", "0", "--save", &ck]].concat());
    assert!(out.status.success(), "{out:?}");
    let long = format!("a{}", " a".repeat(16));
    let lines = [
        r#"{"question": "ab", "choices": ["abc", "c"], "answer": 0}"#.to_string(),
        r#"{"question": "ab abc\nab", "choices": ["c", "abc", "a"], "answer": 1}"#.to_string(),
        format!(r#"{{"question": "a", "choices": ["b", "{long}"], "answer": 0}}"#),
    ];
    // Notepad starts a file with this mark.
    std::fs::write(path("q.jsonl"), format!("\u{feff}{}", lines.join("\n"))).unwrap();
    let score = |backend: &str, out: &str| {
        let args = [
            "score",
            &prog,
            "--load",
            &ck,
            "--tokenizer",
            &tk,
            "--choices",
        ];
        let more = [&path("q.jsonl"), "--backend", backend, "-o", out];
        frugl(&[&args[..], &more].concat())
    };
    let run = score("interp", &path("interp.jsonl"));
    assert!(run.status.success(), "{run:?}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert!(stdout.contains(": 2 questions\nacc       "), "{stdout}");
    assert!(stdout.contains("chance    0.4167"), "{stdout}");
    // A result that cannot be written is an error.
    #[cfg(target_os = "linux")]
    {
        let full = std::fs::File::options().write(true).open("/dev/full");
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.args(["score", &prog, "--load", &ck, "--tokenizer", &tk]);
        c.args(["--choices", &path("q.jsonl"), "--backend", "interp"]);
        assert_eq!(c.stdout(full.unwrap()).status().unwrap().code(), Some(1));
    }
    assert!(
        stdout.ends_with(
            "skipped lines 3: a choice has more than the 16 tokens that the model reads. \
             --context sets how many it reads\n"
        ),
        "{stdout}"
    );
    let read = |file: &str| -> Vec<Json> {
        (std::fs::read_to_string(path(file)).unwrap().lines())
            .map(|l| Json::parse(l.as_bytes()).unwrap())
            .collect()
    };
    let interp = read("interp.jsonl");
    assert_eq!(interp.len(), 2);
    let logprobs = |j: &Json| -> Vec<f64> {
        match j.get("logprobs") {
            Some(Json::Arr(a)) => a.iter().map(|x| x.as_f64().unwrap()).collect(),
            _ => panic!("{j:?}"),
        }
    };
    for j in &interp {
        let lp = logprobs(j);
        assert!(lp.iter().all(|x| *x < 0.0), "{lp:?}");
        let best = (0..lp.len()).fold(0, |b, i| if lp[i] > lp[b] { i } else { b });
        assert_eq!(j.get("picked").unwrap().as_u64(), Some(best as u64));
    }
    if have_cc() {
        let run = score("c", &path("c.jsonl"));
        assert!(run.status.success(), "{run:?}");
        for (a, b) in interp.iter().zip(&read("c.jsonl")) {
            assert_eq!(a.get("picked"), b.get("picked"));
            for (x, y) in logprobs(a).iter().zip(logprobs(b)) {
                assert!((x - y).abs() < 1e-4, "{x} {y}");
            }
        }
    }
    // It does not write over the questions.
    let err = String::from_utf8(score("interp", &path("q.jsonl")).stderr).unwrap();
    assert!(err.contains("would replace a file"), "{err}");
    let run = frugl(&["score", &prog, "--load", &ck, "--choices", &path("q.jsonl")]);
    assert!(!run.status.success());
    let stderr = String::from_utf8(run.stderr).unwrap();
    assert!(stderr.contains("needs --tokenizer"), "{stderr}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The space at the end of a question belongs to its choices, and
/// `picked_norm` counts the characters of a choice and not its bytes.
#[test]
fn score_with_choices_counts_spaces_and_characters() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-chars-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let lines = [
        r#"{"question": "sea ", "choices": ["ab", "éééé"], "answer": 0}"#,
        r#"{"question": "sea", "choices": [" ab", " éééé"], "answer": 0}"#,
    ];
    std::fs::write(path("q.jsonl"), lines.join("\n")).unwrap();
    let (prog, ck, tk) = (path("tiny.frugl"), path("tiny.ck"), path("tokenizer.json"));
    let run = frugl(
        &[
            &["score", &prog, "--load", &ck, "--tokenizer", &tk][..],
            &["--backend", "interp", "--choices", &path("q.jsonl")],
            &["-o", &path("out.jsonl")],
        ]
        .concat(),
    );
    assert!(run.status.success(), "{run:?}");
    let out = std::fs::read_to_string(path("out.jsonl")).unwrap();
    let rows: Vec<Json> = (out.lines())
        .map(|l| Json::parse(l.as_bytes()).unwrap())
        .collect();
    assert_eq!(rows[0].get("logprobs"), rows[1].get("logprobs"), "{out}");
    for row in &rows {
        assert_eq!(
            row.get("picked_norm").and_then(Json::as_u64),
            Some(0),
            "{out}"
        );
    }

    // The tokenizers of Gemma, Llama 3 and Mistral put a token before a text.
    // A question that has it already gets no second one.
    let post = r#"{"post_processor": {"type": "TemplateProcessing", "single": [
        {"SpecialToken": {"id": "<|im_start|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [], "special_tokens": {"<|im_start|>": {"id": "<|im_start|>", "ids": [257],
        "tokens": ["<|im_start|>"]}}},"#;
    let own = std::fs::read_to_string(&tk).unwrap();
    let scores = |tokenizer: &str, question: &str| {
        std::fs::write(&tk, tokenizer).unwrap();
        let line = format!(r#"{{"question": "{question}", "choices": ["ab", "c"], "answer": 0}}"#);
        std::fs::write(path("q.jsonl"), line).unwrap();
        let args = ["score", &prog, "--load", &ck, "--tokenizer", &tk];
        let more = ["--backend", "interp", "--choices", &path("q.jsonl")];
        let run = frugl(&[&args[..], &more, &["-o", &path("out.jsonl")]].concat());
        assert!(run.status.success(), "{run:?}");
        let out = std::fs::read_to_string(path("out.jsonl")).unwrap();
        Json::parse(out.as_bytes())
            .unwrap()
            .get("logprobs")
            .cloned()
    };
    let starts = own.replacen('{', post, 1);
    let want = scores(&own, "<|im_start|>sea");
    assert_ne!(scores(&own, "sea"), want);
    assert_eq!(scores(&starts, "sea"), want);
    assert_eq!(scores(&starts, "<|im_start|>sea"), want);
    // A token that the tokenizer puts after a text is no part of a question.
    let ends = starts.replacen("\"single\"", "\"pair\"", 1).replacen(
        "\"pair\": []",
        r#""single": [{"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "<|im_start|>", "type_id": 0}}]"#,
        1,
    );
    assert_eq!(scores(&ends, "sea"), scores(&own, "sea"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A token file that is missing is one to write from a text, which the error
/// shows with the tokenizer next to the program.
#[test]
fn a_missing_token_file_says_how_to_write_it() {
    let dir = folder("cli-nobin");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (prog, tk) = (path("t.frugl"), path("tokenizer.json"));
    std::fs::write(&tk, TOKENIZER_JSON).unwrap();
    let train = |files: [&str; 2]| {
        let src = include_str!("../../../examples/tiny/tiny.frugl")
            .replace("rhymes.txt", files[0])
            .replace("rhymes_val.txt", files[1]);
        std::fs::write(&prog, src).unwrap();
        let out = frugl(&["train", &prog, "--backend", "interp"]);
        assert_eq!(out.status.code(), Some(1));
        String::from_utf8(out.stderr).unwrap()
    };
    let file = path("train.bin");
    let line = format!("`frugl encode TEXT.txt --tokenizer {tk} -o {file}` writes");
    let e = train(["train.bin", "val.bin"]);
    let want = format!("error: 2 files are missing. {line} the first from a text file\n");
    assert!(e.ends_with(&want), "{e}");
    std::fs::write(path("val.bin"), "").unwrap();
    let e = train(["train.bin", "val.bin"]);
    let want = format!("error: 1 file is missing. {line} it from a text file\n");
    assert!(e.ends_with(&want), "{e}");

    // `frugl new model.pt2` writes a program without a tokenizer.
    std::fs::remove_file(&tk).unwrap();
    let e = train(["train.bin", "val.bin"]);
    let line = format!("`frugl encode TEXT.txt --tokenizer TOKENIZER.json -o {file}` writes it");
    assert!(e.contains(&line), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// LoRA on a mixture of experts adapts the attention unless
/// `--lora-targets` names a layer of the experts, which have a LoRA for each
/// expert then.
/// `frugl plan` and `frugl fit --task lora` plan that step.
#[test]
fn new_adds_lora_to_a_mixture_of_experts() {
    let dir = folder("cli-moe");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (config, out) = (path("config.json"), path("moe.frugl"));
    let moe = include_str!("../../frugl-train/tests/qwen3_moe_config.json");
    std::fs::write(&config, moe).unwrap();
    let new = ["new", &config, "-o", &out, "--context", "8", "--lora", "4"];
    let run = frugl(&new);
    assert!(run.status.success(), "{run:?}");
    let src = std::fs::read_to_string(&out).unwrap().replace("\n// ", " ");
    assert!(src.contains("Rank-4 LoRA on q, k, v and o adds"), "{src}");
    assert!(src.contains("x = x + experts(m, l, h);"), "{src}");
    let run = frugl(&["plan", &out]);
    assert!(run.status.success(), "{run:?}");
    let plan = String::from_utf8(run.stdout).unwrap();
    assert!(plan.contains("training step with AdamW"), "{plan}");

    for targets in ["all", "q,gate"] {
        let run = frugl(&[&new[..], &["--lora-targets", targets]].concat());
        assert!(run.status.success(), "{targets}: {run:?}");
        let src = std::fs::read_to_string(&out).unwrap();
        assert!(src.contains("gate_lora_a: f32[L, E, RANK, C]"), "{src}");
        let run = frugl(&["plan", &out]);
        assert!(run.status.success(), "{targets}: {run:?}");
    }

    let fit = ["fit", &config, "--task", "lora", "--context", "8"];
    let run = frugl(&[&fit[..], &["--budget", "1GiB"]].concat());
    assert!(run.status.success(), "{run:?}");
    let fits = String::from_utf8(run.stdout).unwrap();
    assert!(fits.contains("a rank-16 LoRA fine-tune"), "{fits}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn new_writes_a_program_for_a_model_of_pytorch() {
    let dir = folder("cli-pt2");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let model = path("model.pt2");
    let from = "../frugl-train/tests/from_torch.pt2";
    std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join(from), &model).unwrap();
    let (out, weights) = (path("mine.frugl"), path("mine.safetensors"));
    let new = |args: &[&str]| {
        let run = frugl(&[&["new", &model], args].concat());
        let stderr = String::from_utf8(run.stderr).unwrap();
        (run.status.success(), stderr)
    };
    let (ok, stderr) = new(&["-o", &out, "--batch", "4"]);
    assert!(!ok);
    assert!(stderr.contains("come from the exported model"), "{stderr}");
    // A link has the name of the weights, also if its file is not there.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(path("new"), &weights).unwrap();
        let (ok, stderr) = new(&["-o", &out]);
        assert!(
            !ok && stderr.contains("mine.safetensors exists."),
            "{stderr}"
        );
        assert!(!Path::new(&path("new")).exists());
        std::fs::remove_file(&weights).unwrap();
    }
    let (ok, stderr) = new(&["-o", &out]);
    assert!(ok, "{stderr}");
    let src = std::fs::read_to_string(&out).unwrap();
    assert!(
        src.contains(r#"model     Model from "mine.safetensors";"#),
        "{src}"
    );

    // The program trains from the weights as it is.
    let tokens: Vec<u32> = (0..200).map(|i| i * 5 % 12).collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &tokens, 12).unwrap();
    }
    let run = frugl(&["train", &out, "--steps", "2", "--backend", "interp"]);
    assert!(run.status.success(), "{run:?}");

    // A second time it leaves both files alone.
    let (ok, stderr) = new(&["-o", &out]);
    assert!(!ok);
    assert!(stderr.contains("mine.frugl exists"), "{stderr}");
    std::fs::remove_file(&out).unwrap();
    std::fs::write(&weights, "mine").unwrap();
    let (ok, stderr) = new(&["-o", &out]);
    assert!(!ok);
    assert!(stderr.contains("mine.safetensors exists"), "{stderr}");
    assert_eq!(std::fs::read(&weights).unwrap(), b"mine");
    assert!(!Path::new(&out).exists());

    std::fs::write(&model, "PK").unwrap();
    let (ok, stderr) = new(&["-o", &path("other.frugl")]);
    assert!(!ok);
    assert!(stderr.contains("torch.export.save("), "{stderr}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A `python3` that stands for PyTorch with the library transformers.
#[cfg(unix)]
#[test]
fn new_asks_python_for_a_model_of_another_family() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("frugl-cli-library-{}", std::process::id()));
    let kept = dir.join("cache/frugl/hf/me/clip");
    std::fs::create_dir_all(&kept).unwrap();
    std::fs::write(
        kept.join("config.json"),
        r#"{"architectures": ["CLIPModel"]}"#,
    )
    .unwrap();
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../frugl-train/tests/from_torch_image.pt2")
        .to_str()
        .unwrap()
        .to_string();
    let python = dir.join("python3");
    let says = |code: &str| {
        std::fs::write(&python, format!("#!/bin/sh\n{code}\n")).unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    let new = |more: &[&str]| {
        let path = std::env::var("PATH").unwrap_or_default();
        let run = std::process::Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["new", "me/clip", "-o", "a.frugl"])
            .args(more)
            .current_dir(&dir)
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .env("PATH", format!("{}:{path}", dir.display()))
            .output()
            .unwrap();
        (run.status.success(), String::from_utf8(run.stderr).unwrap())
    };
    let (ok, stderr) = new(&["--lora", "8"]);
    assert!(!ok);
    assert!(
        stderr.contains("--lora is for the language models"),
        "{stderr}"
    );
    says("echo first >&2; echo 'No module named torch' >&2; exit 1");
    let (ok, stderr) = new(&[]);
    assert!(!ok);
    assert!(
        stderr.contains("me/clip: No module named torch"),
        "{stderr}"
    );

    // Nothing is there while PyTorch loads, so that Ctrl-C leaves nothing.
    says("ls | grep pt2 > seen; exit 1");
    assert!(!new(&[]).0);
    assert_eq!(std::fs::read_to_string(dir.join("seen")).unwrap(), "");

    // The arguments are -c, the code, the model, the batch, the context and
    // the file to write.
    says(&format!(
        "cp '{from}' \"$6\"; echo \"$3 $4 $5\" > asked; echo pairs"
    ));
    let (ok, stderr) = new(&["--batch", "3", "--context", "4"]);
    assert!(ok, "{stderr}");
    let asked = std::fs::read_to_string(dir.join("asked")).unwrap();
    assert_eq!(asked, "me/clip 3 4\n");
    let src = std::fs::read_to_string(dir.join("a.frugl")).unwrap();
    assert!(src.contains("The model of `me/clip`"), "{src}");
    assert!(src.contains("const B = 3;  const T = 4;"), "{src}");
    let left = std::fs::read_dir(&dir).unwrap();
    let left: Vec<_> = left.map(|f| f.unwrap().path()).collect();
    assert!(
        !left
            .iter()
            .any(|f| f.extension().is_some_and(|e| e == "pt2"))
    );
    let run = frugl(&["check", dir.join("a.frugl").to_str().unwrap()]);
    assert!(run.status.success(), "{run:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A multimodal class that no test of frugl ran gives a program and a warning.
#[test]
fn new_warns_of_a_class_that_no_test_ran() {
    let dir = folder("new-unseen");
    let (config, out) = (dir.join("config.json"), dir.join("m.frugl"));
    let new = |class: &str| {
        let text = format!(
            r#"{{"architectures": ["{class}"], "model_type": "other", "text_config":
            {{"model_type": "qwen2", "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2,
            "tie_word_embeddings": true, "vocab_size": 512}}}}"#
        );
        std::fs::write(&config, text).unwrap();
        let run = frugl(&["new", config.to_str().unwrap(), "-o", out.to_str().unwrap()]);
        assert!(run.status.success(), "{run:?}");
        String::from_utf8(run.stderr).unwrap()
    };
    let said = new("BrandNewForConditionalGeneration");
    assert!(
        said.contains("warning: frugl knows the text model inside BrandNew"),
        "{said}"
    );
    let said = new("MiniCPMOcrForConditionalGeneration");
    assert!(!said.contains("warning"), "{said}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With `--rows` each layer runs on some rows of the batch at a time. The step
/// takes less memory, gives the loss of the whole batch and trains in less memory
/// than its smallest plan with all weights in `memory`, with the bits of the
/// interpreter and of a run that holds them all.
#[cfg(unix)]
fn trains_in_rows(name: &str, config_json: &str, weights: &[&str], memory: &str) {
    let dir = std::env::temp_dir().join(format!("frugl-cli-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ternary = weights.contains(&"ternary");
    let path = |name: &str| dir.join(name).display().to_string();
    let config = path("config.json");
    std::fs::write(&config, config_json).unwrap();
    let new = |out: &str, more: &[&str]| {
        let args = ["new", &config, "-o", out, "--batch", "8", "--context", "16"];
        frugl(&[&args[..], &["--lora", "2"], weights, more].concat())
    };
    for (more, why) in [
        (
            &["--rows", "3"][..],
            "--rows 3 has to divide the 8 rows of --batch",
        ),
        (&["--rows", "8"], "into two parts or more"),
        (
            &["--rows", "2", "--grpo"],
            "--rows goes with neither --grpo nor --images",
        ),
    ] {
        let run = new(&path("bad.frugl"), more);
        let e = String::from_utf8(run.stderr).unwrap();
        assert!(!run.status.success() && e.contains(why), "{e}");
    }
    let ids: Vec<u32> = (0..2000).map(|i| i * 7 % 32).collect();
    for file in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(file), &ids, 32).unwrap();
    }
    let program = |name: &str, more: &[&str]| {
        let out = path(name);
        assert!(new(&out, more).status.success());
        let src = std::fs::read_to_string(&out).unwrap();
        // Random weights in place of a file. Ternary holds only those of a file.
        let src = match ternary {
            true => src,
            false => (src.replace(" from \"model.safetensors\";", ";"))
                .replace(" from \"consolidated.safetensors\";", ";"),
        };
        // And numbers made of the tokens in place of the table of n-grams.
        let src = src.replace(", grams = P, eos = EOS)", ")").replace(
            "batch.grams",
            "cos((batch.idx as f32).reshape(8, T, 1) + arange(P))",
        );
        // A plan that stores activations in bf16 has other numbers.
        let src = src.replace("  allow     store bf16 for activations;\n", "");
        if ternary {
            assert!(src.contains("store     ternary for frozen"), "{src}");
            write_three_values(&src, &dir.join("model.safetensors"));
        }
        std::fs::write(&out, src).unwrap();
        out
    };
    let train = |program: &str, save: &str, more: &[&str]| {
        let args = ["train", program, "--steps", "5"];
        let run = frugl(
            &[
                &args[..],
                &["--sample", "0", "--no-check", "--save", save],
                more,
            ]
            .concat(),
        );
        assert!(run.status.success(), "{run:?}");
        let text = String::from_utf8(run.stdout).unwrap();
        let disk = more.contains(&"--host-memory");
        assert_eq!(text.contains("frozen weights on the disk"), disk, "{text}");
        let losses = text.lines().filter_map(|l| {
            let mut words = l.split_whitespace();
            let step = words.next()?.parse::<u32>().ok()?;
            Some((step, words.next()?.parse::<f64>().ok()?))
        });
        losses.collect::<Vec<_>>()
    };
    let (whole, parts) = (
        program("whole.frugl", &[]),
        program("parts.frugl", &["--rows", "2"]),
    );
    let c = ["--backend", "c", "--portable-gemm"];
    let want = train(&whole, &path("whole.ck"), &c);
    let got = train(&parts, &path("parts.ck"), &c);
    assert!(got.len() == 5 && got[0] == want[0], "{got:?} {want:?}");
    let disk = [&c[..], &["--host-memory", memory]].concat();
    assert_eq!(train(&parts, &path("disk.ck"), &disk), got);
    let interp = ["--backend", "interp", "--f32"];
    assert_eq!(train(&parts, &path("interp.ck"), &interp), got);
    let saved = |f: &str| std::fs::read(path(f)).unwrap();
    for f in ["disk.ck", "interp.ck"] {
        assert!(saved(f) == saved("parts.ck"), "{f} has other params");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
#[test]
fn a_layer_of_qwen3_5_runs_on_some_rows_at_a_time() {
    let config = include_str!("../../frugl-train/tests/qwen3_5_moe_config.json");
    trains_in_rows("rows", config, &["--weights", "q4"], "320KiB");
}

/// The config of a small Qwen 3.5 whose matrices have whole blocks of ternary
/// weights in a row.
#[cfg(unix)]
fn wide_config() -> String {
    include_str!("../../frugl-train/tests/qwen3_5_moe_config.json")
        .replace(
            "_size\": 32,\n    \"num_hidden",
            "_size\": 128,\n    \"num_hidden",
        )
        .replace("intermediate_size\": 32", "intermediate_size\": 128")
        .replace("intermediate_size\": 64", "intermediate_size\": 128")
        .replace("\"head_dim\": 8", "\"head_dim\": 32")
        .replace("value_head_dim\": 8", "value_head_dim\": 32")
}

#[cfg(unix)]
#[test]
fn a_layer_with_ternary_weights_runs_on_some_rows_at_a_time() {
    trains_in_rows(
        "rows-ternary",
        &wide_config(),
        &["--weights", "ternary"],
        "1300KiB",
    );
}

/// The config of a small Qwen 3.5 whose matrices are ternary in the basis of Ternary Bonsai.
fn basis_config() -> String {
    include_str!("../../frugl-train/tests/qwen3_5_config.json")
        .replace("\"hidden_size\": 16", "\"hidden_size\": 128")
        .replace("intermediate_size\": 24", "intermediate_size\": 128")
        .replace("\"head_dim\": 8", "\"head_dim\": 32")
        .replace("value_head_dim\": 6", "value_head_dim\": 32")
        .replace(
            "text_config\": {",
            "text_config\": {\n    \"hadamard_block_size\": 64,",
        )
}

/// `--weights` also holds for the matrices that a program trains, which are in f32
/// without it.
#[test]
fn a_ternary_model_without_lora_writes_text_in_the_weights_asked_for() {
    let dir = std::env::temp_dir().join(format!("frugl-ternary-text-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (config, out) = (dir.join("config.json"), dir.join("p.frugl"));
    std::fs::write(&config, basis_config()).unwrap();
    let [config, out] = [&config, &out].map(|p| p.to_str().unwrap());
    let new = frugl(&["new", config, "--batch", "1", "--context", "8", "-o", out]);
    assert!(new.status.success(), "{new:?}");
    let src = std::fs::read_to_string(out).unwrap();
    assert!(src.contains("// what trains is in f32"), "{src}");
    let plan = |more: &[&str]| {
        let plan = frugl(&[&["plan", out, "--sample"], more].concat());
        assert!(plan.status.success(), "{plan:?}");
        let text = String::from_utf8(plan.stdout).unwrap();
        let line = text.lines().find(|l| l.contains("total planned")).unwrap();
        let mut bytes = line.split(['(', ' ']).filter_map(|w| w.parse::<u64>().ok());
        bytes.next_back().unwrap()
    };
    let [ternary, q4, f32] = [&["--weights", "ternary"][..], &["--weights", "q4"], &[]].map(plan);
    assert!(ternary < q4 && q4 < f32, "{ternary} {q4} {f32}");

    // What a LoRA trained has more than three values.
    let new = frugl(&[
        "new",
        config,
        "--lora",
        "128",
        "--batch",
        "1",
        "--context",
        "8",
        "-o",
        out,
    ]);
    assert!(new.status.success(), "{new:?}");
    assert_eq!(plan(&["--weights", "ternary"]), plan(&[]));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With the matrices in the basis of Ternary Bonsai.
#[cfg(unix)]
#[test]
fn a_layer_with_a_basis_runs_on_some_rows_at_a_time() {
    let config = basis_config();
    trains_in_rows("rows-basis", &config, &["--weights", "ternary"], "1300KiB");
}

/// Writes the tensors that the model of the program `src` reads, its matrices
/// with three values in each 128 of a row.
#[cfg(unix)]
fn write_three_values(src: &str, path: &Path) {
    let m = frugl_front::compile(src).unwrap();
    let mut all = Vec::new();
    for (param, from) in &m.train.as_ref().unwrap().tensors {
        let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
        let (names, shape) = frugl_front::tensor_names(from, &p.ty.shape).unwrap();
        for name in names {
            let n: usize = shape.iter().product();
            let salt = name.bytes().map(usize::from).sum::<usize>();
            let x: Vec<f32> = match shape.len() {
                1 => vec![1.0; n],
                _ => (0..n)
                    .map(|i| {
                        let sign = ((i + salt) * 7919 / 5 % 3) as f32 - 1.0;
                        sign * (1 + (i / 128 + salt) % 5) as f32 / 32.0
                    })
                    .collect(),
            };
            all.push((name, shape.clone(), x));
        }
    }
    let out: Vec<_> = (all.iter())
        .map(|(name, shape, x)| frugl_train::safetensors::Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(move || Ok(x.into())),
        })
        .collect();
    let mut file = std::fs::File::create(path).unwrap();
    frugl_train::safetensors::write(&mut file, &[("format", "pt")], &out).unwrap();
}

#[cfg(unix)]
#[test]
fn a_layer_of_qwen4_runs_on_some_rows_at_a_time() {
    let config = include_str!("../../frugl-train/tests/qwen4_moe_config.json");
    trains_in_rows("rows-4", config, &["--weights", "q4"], "600KiB");
}

#[cfg(unix)]
#[test]
fn a_dense_layer_runs_on_some_rows_at_a_time() {
    for name in ["Llama", "Qwen3"] {
        let config = format!(
            r#"{{"architectures": ["{name}ForCausalLM"], "hidden_act": "silu", "hidden_size": 32,
            "intermediate_size": 64, "num_attention_heads": 4, "num_hidden_layers": 3,
            "num_key_value_heads": 2, "head_dim": 8, "rms_norm_eps": 1e-05, "vocab_size": 32,
            "max_position_embeddings": 64, "rope_theta": 10000.0}}"#
        );
        trains_in_rows(
            &format!("rows-{name}"),
            &config,
            &["--weights", "q4"],
            "240KiB",
        );
    }
}

/// The experts of Mistral 5 are stored as they are released.
#[cfg(unix)]
#[test]
fn a_layer_of_mistral_5_runs_on_some_rows_at_a_time() {
    let config = include_str!("../../frugl-train/tests/mistral5_params.json");
    trains_in_rows("rows-mistral5", config, &[], "640KiB");
}

/// A message shows the control characters of a file and does not send them.
#[test]
fn a_message_writes_out_control_characters() {
    let dir = folder("cli-control");
    let (config, out) = (dir.join("config.json"), dir.join("m.frugl"));
    std::fs::write(&config, r#"{"architectures": ["A\u001b[1mB"]}"#).unwrap();
    let run = frugl(&["new", config.to_str().unwrap(), "-o", out.to_str().unwrap()]);
    assert!(!run.status.success(), "{run:?}");
    let said = String::from_utf8(run.stderr).unwrap();
    assert!(
        said.contains(r"`architectures` is A\u{1b}[1mB."),
        "{said:?}"
    );
    assert!(!said.contains('\u{1b}'), "{said:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn new_writes_a_program_for_a_hugging_face_config() {
    let dir = folder("cli-new");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (config, out) = (path("config.json"), path("tinyllama.frugl"));
    // The sizes of TinyLlama-1.1B, with no tied LM head.
    let tinyllama = r#"{"architectures": ["LlamaForCausalLM"], "hidden_act": "silu",
        "hidden_size": 2048, "intermediate_size": 5632, "num_attention_heads": 32,
        "num_hidden_layers": 22, "num_key_value_heads": 4, "rms_norm_eps": 1e-05,
        "rope_scaling": null, "rope_theta": 10000.0, "tie_word_embeddings": false,
        "vocab_size": 32000}"#;
    std::fs::write(&config, tinyllama).unwrap();
    let run = frugl(&[
        "new",
        &config,
        "-o",
        &out,
        "--batch",
        "2",
        "--context",
        "256",
    ]);
    assert!(run.status.success(), "{run:?}");
    assert_eq!(
        String::from_utf8(run.stdout).unwrap(),
        format!("wrote {out}\n")
    );
    // Without its files the next command that works is the plan.
    let next = String::from_utf8(run.stderr).unwrap().replace('\'', "");
    assert!(
        next.contains("put model.safetensors, tokenizer.json, train.bin and val.bin next to it"),
        "{next}"
    );
    assert!(next.ends_with(&format!(": frugl plan {out}\n")), "{next}");
    let src = std::fs::read_to_string(&out).unwrap();
    assert!(src.contains("const B = 2;  const T = 256;"), "{src}");
    assert!(
        src.contains("frugl plan tinyllama.frugl --budget 12GiB"),
        "{src}"
    );
    assert!(
        src.contains("frugl plan tinyllama.frugl --sample --budget 8GiB"),
        "{src}"
    );
    assert!(src.contains(r#"from "model.safetensors";"#), "{src}");
    let run = frugl(&["check", &out]);
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert!(stdout.contains("(1100048384 values)"), "{stdout}");

    // Without --lora it trains the whole model, whose weights take bf16.
    for (option, why) in [
        (
            ["--weights", "q4"],
            "every weight trains, which takes --weights bf16",
        ),
        (["--lora-alpha", "8"], "--lora-alpha need --lora RANK"),
    ] {
        let run = frugl(&[&["new", &config, "-o", &out][..], &option].concat());
        assert!(!run.status.success());
        let e = String::from_utf8(run.stderr).unwrap();
        assert!(e.contains(why), "{e}");
    }
    let whole = path("whole.frugl");
    let run = frugl(&["new", &config, "-o", &whole, "--weights", "bf16"]);
    assert!(run.status.success());
    let src = std::fs::read_to_string(&whole).unwrap();
    let store = "  store     bf16 for params;\n  allow     store bf16 for activations, store int8 for optimizer;\n}";
    assert!(src.contains(store), "{src}");
    assert!(frugl(&["check", &whole]).status.success());
    // ZAYA1.5 has a `store` line for the weights that q4 would round too much.
    let zaya = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../frugl-train/tests/zaya_config.json"
    );
    let run = frugl(&["new", zaya, "-o", &path("zaya.frugl"), "--weights", "bf16"]);
    assert!(!run.status.success());
    let e = String::from_utf8(run.stderr).unwrap();
    assert!(
        e.contains("needs some weights in more than 4 or 8 bits"),
        "{e}"
    );
    assert!(!Path::new(&path("zaya.frugl")).exists());

    // Weights split across several files load from their index.
    std::fs::write(path("model.safetensors.index.json"), "{}").unwrap();
    let run = frugl(&["new", &config, "-o", &out]);
    assert!(run.status.success(), "{run:?}");
    let src = std::fs::read_to_string(&out).unwrap();
    assert!(
        src.contains(r#"from "model.safetensors.index.json";"#),
        "{src}"
    );
    std::fs::write(path("model.safetensors"), "").unwrap();
    let run = frugl(&["new", &config, "-o", &out]);
    assert!(run.status.success(), "{run:?}");
    let src = std::fs::read_to_string(&out).unwrap();
    assert!(src.contains(r#"from "model.safetensors";"#), "{src}");

    // LoRA: all seven linear layers with alpha twice the rank, or the
    // layers and alpha given.
    let run = frugl(&["new", &config, "-o", &out, "--lora", "16"]);
    assert!(run.status.success(), "{run:?}");
    let src = std::fs::read_to_string(&out).unwrap().replace("\n// ", " ");
    assert!(
        src.contains("const RANK = 16;  const ALPHA = 32.0;"),
        "{src}"
    );
    assert!(src.contains("Rank-16 LoRA on q, k, v, o, gate, up and down adds"));
    assert!(
        src.contains("freeze    wte, *_norm, *_w, lm_head;"),
        "{src}"
    );
    let run = frugl(&[
        "new",
        &config,
        "-o",
        &out,
        "--lora",
        "4",
        "--lora-targets",
        "v,q",
        "--lora-alpha",
        "8",
    ]);
    assert!(run.status.success(), "{run:?}");
    let src = std::fs::read_to_string(&out).unwrap().replace("\n// ", " ");
    assert!(src.contains("const RANK = 4;  const ALPHA = 8.0;"), "{src}");
    assert!(src.contains("Rank-4 LoRA on q and v adds"), "{src}");

    // QLoRA: the program stores the frozen weights in q4, and plan
    // --weights overrides it.
    let run = frugl(&["new", &config, "-o", &out, "--lora", "4", "--weights", "q4"]);
    assert!(run.status.success(), "{run:?}");
    let src = std::fs::read_to_string(&out).unwrap();
    assert!(src.contains("\n  store     q4 for frozen;"), "{src}");
    assert!(src.contains("frozen params in 4 bits (QLoRA)\n"), "{src}");
    let persistent = |args: &[&str]| -> u64 {
        let run = frugl(&[&["plan", &out][..], args].concat());
        assert!(run.status.success(), "{run:?}");
        let text = String::from_utf8(run.stdout).unwrap();
        let line = text.lines().find(|l| l.starts_with("persistent")).unwrap();
        let bytes = line.split('(').nth(1).unwrap().split(' ').next().unwrap();
        bytes.parse().unwrap()
    };
    let (q4, bf16) = (persistent(&[]), persistent(&["--weights", "bf16"]));
    assert!(q4 < bf16 / 2, "{q4} {bf16}");
    // f16 is not QLoRA and its line says nothing of bits.
    let f16 = ["--lora", "4", "--weights", "f16"];
    let run = frugl(&[&["new", &config, "-o", &out][..], &f16].concat());
    assert!(run.status.success(), "{run:?}");
    let src = std::fs::read_to_string(&out).unwrap();
    assert!(src.contains("\n  store     f16 for frozen;\n"), "{src}");

    // GRPO: groups of 8 replies by default, scored by reward.py.
    let run = frugl(&["new", &config, "-o", &out, "--grpo"]);
    assert!(run.status.success(), "{run:?}");
    let src = std::fs::read_to_string(&out).unwrap();
    assert!(src.contains("const B = 8;"), "{src}");
    assert!(
        src.contains("\n  reward    \"python3 reward.py\";"),
        "{src}"
    );
    assert!(src.contains("* batch.adv) / sum(batch.mask);"), "{src}");
    let run = frugl(&["check", &out]);
    assert!(run.status.success(), "{run:?}");

    let yarn = tinyllama.replace(
        r#""rope_scaling": null"#,
        r#""rope_scaling": {"factor": 4.0, "rope_type": "yarn"}"#,
    );
    std::fs::write(&config, yarn).unwrap();
    for (args, want) in [
        (
            &["new", &config, "-o", &out][..],
            "`rope_scaling.rope_type` is yarn without `original_max_position_embeddings`, which",
        ),
        (&["new", &config], "new needs -o FILE.frugl"),
        (
            &["new", &config, "-o", &config],
            "the program needs a .frugl name",
        ),
        (
            &["new", &config, "-o", &out, "--batch", "0"],
            "bad --batch `0`",
        ),
        (
            &["new", &config, "-o", &out, "--contxt", "8"],
            "did you mean `--context`?",
        ),
        (
            &["new", &config, "-o", &out, "--lora-alpha", "8"],
            "--lora-targets and --lora-alpha need --lora RANK",
        ),
        (
            &["new", &config, "-o", &out, "--lora", "0"],
            "bad --lora `0`",
        ),
        (
            &["new", &config, "-o", &out, "--grpo", "--chat"],
            "--grpo trains on prompts, so it does not take --chat",
        ),
        (
            &["new", &config, "-o", &out, "--grpo", "--batch", "1"],
            "so --batch has to be 2 or more",
        ),
        (
            &["new", &config, "-o", &out, "--images"],
            "--images needs --chat",
        ),
        (
            &["new", &config, "-o", &out, "--chat", "--images"],
            "frugl reads pictures only with the models of Qwen 3.5 for now",
        ),
        (
            &[
                "new",
                &config,
                "-o",
                &out,
                "--lora",
                "8",
                "--lora-targets",
                "q,mlp",
            ],
            "bad --lora-targets `q,mlp`: no linear layer `mlp`",
        ),
        (
            &[
                "new",
                &config,
                "-o",
                &out,
                "--lora",
                "8",
                "--lora-alpha",
                "-1",
            ],
            "bad --lora-alpha `-1`",
        ),
    ] {
        let run = frugl(args);
        assert!(!run.status.success(), "{args:?}");
        let err = String::from_utf8(run.stderr).unwrap();
        assert!(err.contains(want), "{args:?}: {err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl fit` without a model names the largest that this computer can teach
/// and the commands that start it. It needs no network.
#[test]
fn fit_without_a_model_names_the_largest() {
    // Without the NVIDIA card that this computer may have.
    let fit = |args: &[&str]| {
        let mut fit = Command::new(env!("CARGO_BIN_EXE_frugl"));
        fit.arg("fit").args(args).env("CUDA_VISIBLE_DEVICES", "");
        fit.output().unwrap()
    };
    let said = stdout(fit(&["--budget", "1000MiB"]));
    assert!(said.starts_with("This computer has "), "{said}");
    let best = "The biggest AI that it can teach is Qwen/Qwen3-0.6B with 0.60 billion parameters.";
    assert!(said.contains(best), "{said}");
    let start = "--job labels --model Qwen/Qwen3-0.6B --weights q4 --budget 1000MiB -o my-big-ai";
    assert!(said.contains(start), "{said}");
    let e = String::from_utf8(fit(&["--task", "lora"]).stderr).unwrap();
    let want = "--task is for one model, so name it: frugl fit Qwen/Qwen3-0.6B --task lora";
    assert!(e.contains(want), "{e}");
    let late = fit(&["--budget", "8GiB", "Qwen/Qwen3-4B"]);
    let e = String::from_utf8(late.stderr).unwrap();
    let want = "the model comes first: frugl fit Qwen/Qwen3-4B --budget 8GiB";
    assert!(e.contains(want), "{e}");
}

/// With an NVIDIA card it plans for what is free there and starts on it.
#[cfg(target_os = "linux")]
#[test]
fn fit_without_a_model_reads_the_card() {
    let (dir, vars) = fake_gpus("fit-card");
    let fit = |free: u64, args: &[&str]| {
        let mut fit = Command::new(env!("CARGO_BIN_EXE_frugl"));
        fit.arg("fit").args(args).envs(vars.clone());
        stdout(fit.env("FAKE_FREE", free.to_string()).output().unwrap())
    };
    // A budget above what is free would fail.
    let said = fit(3 << 30, &["--budget", "32GiB"]);
    assert!(
        said.contains("an NVIDIA card with 64.00 GiB of memory with 3.00 GiB free"),
        "{said}"
    );
    let small = "SmolLM2-135M-Instruct  0.13B  bf16       from 1013.76 MiB  up to 801.76 MiB";
    assert!(said.contains(small), "{said}");
    // On a full card it says what the processor can teach.
    let full = fit(700 << 20, &["--budget", "1000MiB"]);
    assert!(full.contains("so this is for the processor.\n"), "{full}");
    assert!(full.ends_with(&said[said.len() - 60..]), "{full}");
    assert!(!full.contains("--backend cuda"), "{full}");
    assert!(
        said.contains(" --budget 2472MiB -o my-big-ai\n  frugl train my-big-ai --backend cuda\n"),
        "{said}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl fit` plans what `frugl new` writes for a config and says whether
/// it fits, and what would make it fit if not.
#[test]
fn fit_says_whether_a_model_fits_and_what_would_make_it() {
    let dir = folder("cli-fit-command");
    let config = dir.join("config.json").to_str().unwrap().to_string();
    let small = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 576,
        "intermediate_size": 1536, "num_attention_heads": 9, "num_hidden_layers": 4,
        "num_key_value_heads": 3, "tie_word_embeddings": true, "vocab_size": 49152}"#;
    std::fs::write(&config, small).unwrap();
    let dir = dir.to_str().unwrap();
    let fit = |args: &[&str]| {
        let out = frugl(&[&["fit"], args].concat());
        let text = String::from_utf8(out.stdout).unwrap() + &String::from_utf8(out.stderr).unwrap();
        (out.status.success(), text)
    };

    // The config or its directory, in the memory that frugl serve takes
    // or in --budget.
    let (ok, text) = fit(&[dir]);
    assert!(ok, "{text}");
    assert!(
        text.starts_with(&format!(
            "{dir}: a full fine-tune at batch 1 x 1024 tokens fits in "
        )),
        "{text}"
    );
    assert!(text.contains(" of this computer's "), "{text}");
    let (ok, text) = fit(&[
        &config,
        "--budget",
        "none",
        "--batch",
        "2",
        "--context",
        "256",
    ]);
    assert!(ok, "{text}");
    assert_eq!(
        text,
        format!("{config}: a full fine-tune at batch 2 x 256 tokens plans 789.53 MiB\n")
    );

    // A step that does not fit gives each allow line, then LoRA.
    let (ok, text) = fit(&[&config, "--budget", "1MiB"]);
    assert!(!ok);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[0],
        format!(
            "error: {config}: a full fine-tune at batch 1 x 1024 tokens does not fit in \
             1.00 MiB: the smallest plan is 689.58 MiB, over by 688.58 MiB"
        )
    );
    assert_eq!(
        lines[3],
        "  with `allow store bf16 for activations, store int8 for optimizer` the smallest \
         plan is 443.19 MiB, still over by 442.19 MiB"
    );
    assert_eq!(
        lines[4],
        "  with --task lora and `allow store bf16 for activations, store int8 for optimizer` \
         the smallest plan is 186.68 MiB, still over by 185.68 MiB"
    );
    assert_eq!(lines.len(), 5, "{text}");
    let (ok, text) = fit(&[&config, "--budget", "600MiB"]);
    assert!(!ok);
    assert!(
        text.contains("\n  with `allow store int8 for optimizer` it fits: "),
        "{text}"
    );
    assert!(!text.contains("--task lora"), "{text}");
    // LoRA that does not fit gives what q8 or q4 frozen weights would.
    let (ok, text) = fit(&[&config, "--budget", "145MiB", "--task", "lora"]);
    assert!(!ok);
    assert!(
        text.ends_with(
            "\n  with --weights q8 the smallest plan is 157.04 MiB, still over by 12.04 MiB\
             \n  with --weights q4 it fits: 136.79 MiB\n"
        ),
        "{text}"
    );
    // One that fits nowhere can keep weights in the memory of the computer.
    let (ok, text) = fit(&[&config, "--budget", "8MiB", "--task", "lora"]);
    assert!(!ok);
    let plan = "\n  frugl plan big.frugl --backend cuda --budget 8MiB\n";
    assert!(text.ends_with(plan), "{text}");
    let (ok, text) = fit(&[&config, "--budget", "1GiB", "--task", "lora"]);
    assert!(ok, "{text}");
    assert!(
        text.starts_with(&format!(
            "{config}: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens fits in 1.00 GiB: "
        )),
        "{text}"
    );
    let (ok, text) = fit(&[
        &config, "--budget", "1GiB", "--task", "lora", "--batch", "2",
    ]);
    assert!(ok, "{text}");
    assert!(!text.contains("accumulate"), "{text}");
    // When nothing else fits: q4 with an allow line, a smaller batch that
    // accumulates to the same rows, from the user's step or the cheapest
    // one, and last a shorter context.
    for (args, want) in [
        (
            &["--budget", "133MiB", "--task", "lora"][..],
            "\n  with --weights q4 the smallest plan is 136.79 MiB, still over by 3.79 MiB\
             \n  with --weights q4 and `allow store bf16 for activations` it fits: 132.17 MiB\n",
        ),
        (
            &["--budget", "370MiB", "--task", "lora", "--batch", "4"],
            "\n  with --weights q4 the smallest plan is 446.40 MiB, still over by 76.40 MiB\
             \n  with --batch 2 and `accumulate 2` it fits: 299.20 MiB\n",
        ),
        (
            &["--budget", "200MiB", "--batch", "4"],
            "\n  with --batch 1, `accumulate 4` and --task lora it fits: 197.49 MiB\n",
        ),
        (
            &["--budget", "60MiB", "--task", "lora"],
            "\n  with --weights q4 the smallest plan is 136.79 MiB, still over by 76.79 MiB\
             \n  with --context 256 and --weights q4 it fits: 57.97 MiB, training on shorter rows\n",
        ),
    ] {
        let (ok, text) = fit(&[&[config.as_str()][..], args].concat());
        assert!(!ok);
        assert!(text.ends_with(want), "{args:?}: {text}");
    }

    // A GRPO step is a LoRA step already.
    let grpo = ["--task", "grpo", "--context", "256", "--batch", "2"];
    let (ok, text) = fit(&[&[&config[..], "--budget", "1MiB"][..], &grpo].concat());
    assert!(!ok);
    let both = "with `allow store bf16 for activations, store int8 for optimizer`";
    assert_eq!(text.matches(both).count(), 1, "{text}");

    // Generating text: smaller weights, then a shorter context.
    let (ok, text) = fit(&[dir, "--task", "infer", "--budget", "45MiB"]);
    assert!(!ok);
    assert_eq!(
        text,
        format!(
            "error: {dir}: generating text with 1024 tokens of context does not fit in \
             45.00 MiB: bf16 weights 81.01 MiB, KV cache 6.00 MiB for 1024 tokens, working \
             memory 19.72 MiB to read 256 tokens at once, 106.73 MiB in all, over by 61.73 MiB\n  \
             with --weights q8 it is 68.76 MiB, still over by 23.76 MiB\n  \
             with --weights q4 it is 48.51 MiB, still over by 3.51 MiB\n  \
             with --context 512 and --weights q4 it fits\n"
        )
    );
    let (ok, text) = fit(&[dir, "--task", "infer", "--budget", "60MiB"]);
    assert!(!ok);
    assert!(
        text.ends_with("\n  with --weights q4 it fits: 48.51 MiB\n"),
        "{text}"
    );
    // GRPO plans the LoRA step on groups of 8 replies, then samples the
    // most rows that fit, up to 4 groups, in its memory.
    let (ok, text) = fit(&[
        &config,
        "--task",
        "grpo",
        "--budget",
        "none",
        "--context",
        "256",
    ]);
    assert!(ok, "{text}");
    assert_eq!(
        text,
        format!(
            "{config}: a rank-16 LoRA GRPO step at batch 8 x 256 tokens plans 867.16 MiB\n  \
             samples 32 rows at once: 74.82 MiB for their caches and working memory, inside \
             the step's working memory\n"
        )
    );
    // A group of one reply learns nothing, so there is no advice to take it.
    let (ok, text) = fit(&[&[&config[..], "--budget", "120MiB"][..], &grpo].concat());
    assert!(!ok && !text.contains("--batch 1"), "{text}");
    // A model with Gated DeltaNet layers samples one reply after another.
    let qwen = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../frugl-train/tests/qwen3_5_config.json"
    );
    for budget in ["none", "1GiB"] {
        let (ok, text) = fit(&[&[qwen, "--budget", budget][..], &grpo].concat());
        assert!(ok, "{text}");
        assert!(
            text.contains("\n  samples one reply after another: "),
            "{text}"
        );
        assert!(!text.contains("do not fit"), "{text}");
    }
    let (ok, text) = fit(&[&[&config[..], "--budget", "190MiB"][..], &grpo].concat());
    assert!(ok, "{text}");
    assert!(
        text.starts_with(&format!(
            "{config}: a rank-16 LoRA GRPO step at batch 2 x 256 tokens fits in 190.00 MiB: \
             planned 188.00 MiB, 2.00 MiB to spare\n  computed in pieces: "
        )),
        "{text}"
    );
    assert!(
        text.ends_with("\n  samples 8 rows at once: 38.82 MiB for their caches and working memory, inside the step's working memory\n"),
        "{text}"
    );
    // `frugl plan` names the same bytes for the program that `frugl new`
    // writes.
    let program = format!("{dir}/grpo.frugl");
    let new = ["--grpo", "--lora", "16", "--batch", "2", "--context", "256"];
    let out = frugl(&[&["new", &config, "-o", &program][..], &new].concat());
    assert!(out.status.success(), "{out:?}");
    for budget in ["190MiB", "300MiB"] {
        let (_, text) = fit(&[&[&config[..], "--budget", budget][..], &grpo].concat());
        let spare = text.split(" MiB, ").nth(1).unwrap().lines().next().unwrap();
        let plan = frugl(&["plan", &program, "--budget", budget]).stdout;
        let plan = String::from_utf8(plan).unwrap();
        assert!(plan.contains(&format!(": fits, {spare}\n")), "{text}{plan}");
    }

    let (ok, text) = fit(&[dir, "--task", "infer", "--budget", "1GiB"]);
    assert!(ok, "{text}");
    assert!(
        text.ends_with(", 106.73 MiB in all, 917.27 MiB to spare\n"),
        "{text}"
    );

    for (args, err) in [
        (
            &["--task", "talk"][..],
            "--task needs finetune, lora, grpo, train or infer",
        ),
        (
            &["--task", "infer", "--batch", "2"],
            "--batch is for training",
        ),
    ] {
        let (ok, text) = fit(&[&[dir][..], args].concat());
        assert!(!ok);
        assert!(
            text.starts_with(&format!("error: {err}")),
            "{args:?}: {text}"
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// A run on pictures needs a program that reads them, the config of the model
/// and the files. What is missing is named with its line.
#[test]
fn training_on_pictures_says_what_is_missing() {
    let dir = folder("train-pictures");
    let stderr = |run: &std::process::Output| String::from_utf8_lossy(&run.stderr).into_owned();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let config = include_str!("../../frugl-train/tests/qwen3_5_images_config.json");
    let template = include_str!("../../frugl-train/tests/chat_templates/Qwen3.5-0.8B.jinja");
    std::fs::create_dir(path("hub")).unwrap();
    std::fs::write(path("hub/config.json"), config).unwrap();
    std::fs::write(path("tokenizer.json"), chatml_tokenizer()).unwrap();
    std::fs::write(path("chat_template.jinja"), template).unwrap();
    let empty = [&2u64.to_le_bytes()[..], b"{}"].concat();
    std::fs::write(path("model.safetensors"), empty).unwrap();
    let chat = r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "pages/1.png"}}]}, {"role": "assistant", "content": "a"}]}"#;
    for file in ["train.jsonl", "val.jsonl"] {
        std::fs::write(path(file), chat).unwrap();
    }
    let new = |out: &str, more: &[&str]| {
        let (config, out) = (path("hub/config.json"), path(out));
        let args = ["new", &config, "-o", &out, "--chat", "--lora", "2"];
        let run = frugl(&[&args, more].concat());
        assert!(run.status.success(), "{}", stderr(&run));
        stderr(&run)
    };
    assert!(!new("text.frugl", &[]).contains("config.json"));
    assert!(new("pages.frugl", &["--images"]).contains("put config.json next to it"));
    let fails = |program: &str, want: &str| {
        let run = frugl(&[
            "train",
            &path(program),
            "--tokenizer",
            &path("tokenizer.json"),
        ]);
        let err = stderr(&run);
        assert!(!run.status.success() && err.contains(want), "{err}");
        assert!(err.contains("train.jsonl:1: "), "{err}");
    };
    fails(
        "text.frugl",
        "Write the program again with `frugl new --chat --images`",
    );
    fails("pages.frugl", "It says how the model reads pictures");
    std::fs::copy(path("hub/config.json"), path("config.json")).unwrap();
    // Each system has its own words for a file that is not there.
    fails("pages.frugl", "1.png: ");
    let run = frugl(&[
        "train",
        &path("pages.frugl"),
        "--tokenizer",
        &path("tokenizer.json"),
        "--backend",
        "interp",
    ]);
    let err = stderr(&run);
    assert!(err.contains("the interpreter reads no pictures"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A byte-level `tokenizer.json` with a token for every byte and the
/// added tokens of ChatML: 259 tokens.
fn chatml_tokenizer() -> String {
    let prints = |b: u8| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut next = 0x100;
    let mut vocab = Vec::new();
    for b in 0..=255u8 {
        let c = match prints(b) {
            true => b as char,
            false => {
                next += 1;
                char::from_u32(next - 1).unwrap()
            }
        };
        let c = match c {
            '"' | '\\' => format!("\\{c}"),
            c => c.to_string(),
        };
        vocab.push(format!("\"{c}\": {b}"));
    }
    let added: Vec<String> = (["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
        .iter()
        .enumerate())
    .map(|(i, t)| {
        format!(
            r#"{{"id": {}, "content": "{t}", "special": true}}"#,
            256 + i
        )
    })
    .collect();
    format!(
        r#"{{"added_tokens": [{}],
           "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
           "decoder": {{"type": "ByteLevel"}},
           "model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}}}"#,
        added.join(", "),
        vocab.join(", ")
    )
}

/// The conversations that [`tiny_chat_model`] trains on.
const PING_CHATS: &str = r#"{"messages": [{"role": "user", "content": "ping"}, {"role": "assistant", "content": "pong"}]}
{"messages": [{"role": "user", "content": "sea"}, {"role": "assistant", "content": "salt"}]}
"#;

/// `frugl train` names the questions of the `eval` clause that the model also
/// trains on, before it trains. Only a program with `reward` never gets a
/// `frugl score`, so there nothing else would tell.
#[test]
fn train_warns_of_questions_that_it_also_trains_on() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-both-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (prog, tokenizer) = (path("tiny.frugl"), path("tokenizer.json"));
    let src = std::fs::read_to_string(&prog).unwrap();
    let train = |src: &str, val: &str| {
        std::fs::write(&prog, src).unwrap();
        std::fs::write(path("val.jsonl"), val).unwrap();
        let args = ["--tokenizer", &tokenizer, "--steps", "1", "--sample", "0"];
        let args = [&["train", &prog, "--backend", "interp"][..], &args].concat();
        let out = frugl(&args);
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    let chat = |q: &str| {
        format!(
            "{{\"messages\": [{{\"role\": \"user\", \"content\": \"{q}\"}}, \
             {{\"role\": \"assistant\", \"content\": \"pong\"}}]}}\n"
        )
    };
    let line = src
        .lines()
        .position(|l| l.trim().starts_with("eval "))
        .unwrap()
        + 1;
    let warning = |of: usize, line_of_val: usize| {
        let (val, train) = (path("val.jsonl"), path("train.jsonl"));
        format!(
            "{prog}:{line}:3: warning: 1 of the {of} questions of {val} is also in {train} \
             (line {line_of_val} of {val}), so `val` will look better than your model is\n  \
             = note: take it out of one of the two files, then `val` asks only what the model \
             has not seen\n"
        )
    };
    // Capitals and spaces do not make it another question.
    let said = train(&src, &[chat("lake"), chat(" PING ")].concat());
    assert!(said.contains(&warning(2, 2)), "{said}");
    let said = train(&src, &[chat("ping"), chat("lake"), chat("ping")].concat());
    let two = format!("2 of the 3 questions of {} are also in ", path("val.jsonl"));
    assert!(said.contains(&two), "{said}");
    let lines = format!("(lines 1, 3 of {})", path("val.jsonl"));
    assert!(said.contains(&lines), "{said}");
    let said = train(&src, &chat("lake"));
    assert!(!said.contains(" also in "), "{said}");

    std::fs::write(
        path("score.sh"),
        "while read -r l; do echo '{\"rewards\": [1, 0]}'; done\n",
    )
    .unwrap();
    let grpo = src
        .replace("* batch.mask) / sum", "* batch.adv) / sum")
        .replace(
            "AdamW(lr = 1e-2);",
            "AdamW(lr = 1e-2); reward \"sh score.sh\"; sample group 2, tokens 6, temperature 1.0;",
        );
    std::fs::write(path("train.jsonl"), "{\"prompt\": \"ping\"}\n").unwrap();
    let said = train(&grpo, "{\"prompt\": \"ping\"}\n{\"prompt\": \"lake\"}\n");
    assert!(said.contains(&warning(2, 1)), "{said}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl train` with `reward` and `sample` draws a group of replies to
/// each prompt, scores them with the reward command and trains on them
/// weighted by their advantage. The interpreter and the C step draw and
/// score the same replies. A group whose replies tie trains nothing.
#[test]
fn train_with_a_reward_runs_grpo() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-grpo-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let prompts = "{\"prompt\": \"ping\", \"id\": 1}\n{\"prompt\": \"salt\"}\n";
    std::fs::write(path("prompts.jsonl"), prompts).unwrap();
    // An evaluation of two batches takes the first and the third.
    let held = "{\"prompt\": \"ping\"}\n{\"prompt\": \"ping\"}\n{\"prompt\": \"salt\"}\n{\"prompt\": \"sea\"}\n";
    std::fs::write(path("held.jsonl"), held).unwrap();
    // The reward of the first reply is the length of the request line, so
    // it changes with the reply. It counts bytes, as dash does, and not
    // characters, as bash does in a UTF-8 locale.
    let score = "export LC_ALL=C\n\
        while read -r line; do echo \"{\\\"rewards\\\": [$(( ${#line} % 3 )), 1]}\"; done\n";
    std::fs::write(path("score.sh"), score).unwrap();
    std::fs::write(
        path("tie.sh"),
        "while read -r l; do echo '{\"rewards\": [1, 1]}'; done\n",
    )
    .unwrap();
    // Every group ties, but the two prompts tie at different rewards, so
    // the mean of a step that drew both is 0.5, which no reply scored.
    std::fs::write(
        path("split.sh"),
        "while read -r l; do case \"$l\" in\n\
         *ping*) echo '{\"rewards\": [1, 1]}';;\n\
         *) echo '{\"rewards\": [0, 0]}';;\n\
         esac; done\n",
    )
    .unwrap();
    let src = std::fs::read_to_string(path("export.frugl")).unwrap();
    // The reward command runs in the program's directory.
    let grpo = |script: &str| {
        let clauses = format!(
            "AdamW(lr = 1e-2);\n  reward    \"sh {script}\";\n  sample    group 2, tokens 6, temperature 1.0;\n  accumulate 2;"
        );
        src.replace(r#"Llama from "model.safetensors""#, "Llama")
            .replace("\"train.jsonl\"", "\"prompts.jsonl\"")
            .replace("\"val.jsonl\"", "\"held.jsonl\"")
            .replace("* batch.mask) / sum", "* batch.adv) / sum")
            .replace("AdamW(lr = 1e-5);", &clauses)
            .replace("every 50 on val batches 10", "every 2 on val batches 2")
    };
    std::fs::write(path("grpo.frugl"), grpo("score.sh")).unwrap();
    std::fs::write(path("tie.frugl"), grpo("tie.sh")).unwrap();
    std::fs::write(path("split.frugl"), grpo("split.sh")).unwrap();
    let run = |prog: &str, more: &[&str]| {
        let (prog, tokenizer) = (path(prog), path("tokenizer.json"));
        let args = [&["train", &prog, "--tokenizer", &tokenizer][..], more];
        frugl(&args.concat())
    };
    let train = |prog: &str, more: &[&str]| {
        let out = run(prog, &[&["--steps", "3"], more].concat());
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(
            out.status.success(),
            "{text}{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let steps: Vec<String> = (text.lines())
            .skip_while(|l| !l.starts_with("step  loss"))
            .take(4)
            .map(String::from)
            .collect();
        (text, steps)
    };
    // Saves on the way change nothing.
    let ck = path("grpo.ck");
    let model = |more: &[&str]| {
        let args = [&["--f32", "--save", &ck], more].concat();
        let (_, steps) = train("grpo.frugl", &args);
        (steps[..2].to_vec(), std::fs::read(&ck).unwrap())
    };
    let often = ["--save-every", "0.000001"];
    assert!(model(&[]) == model(&often));

    let (text, interp) = train("grpo.frugl", &["--backend", "interp"]);
    assert!(
        text.contains(", 2 prompts, 2 replies to each, batch 2x64, 2 batches for each step"),
        "{text}"
    );
    assert_eq!(interp[0], "step  loss     reward", "{text}");
    assert!(interp[2].ends_with("  val reward 0.7500"), "{text}");
    assert!(text.contains("the steps also wrote replies for "), "{text}");
    let log = path("log.jsonl");
    let (_, c) = train(
        "grpo.frugl",
        &["--backend", "c", "--portable-gemm", "--log", &log],
    );
    assert_eq!(c, interp);
    let log = std::fs::read_to_string(&log).unwrap();
    let last = log.lines().last().unwrap();
    for key in ["reward", "reply_tokens", "writing", "scoring"] {
        assert!(last.contains(&format!("\"{key}\":")), "{log}");
    }
    // The caches of all 64 replies take more than the smallest step. In its
    // budget a run draws fewer at once and gets the same ones, as the plan
    // says.
    let many = grpo("score.sh").replace("accumulate 2;", "accumulate 32;");
    std::fs::write(path("many.frugl"), many).unwrap();
    let many = path("many.frugl");
    let plan = |budget: &str| {
        let out = frugl(&["plan", &many, "--budget", budget]);
        String::from_utf8([out.stdout, out.stderr].concat()).unwrap()
    };
    let smallest = plan("1KiB");
    let smallest = smallest.split(" bytes)").next().unwrap();
    let budget = smallest.rsplit('(').next().unwrap();
    let one = ["--steps", "1", "--backend", "c", "--portable-gemm"];
    let whole = run("many.frugl", &one);
    let tight = run("many.frugl", &[&one[..], &["--budget", budget]].concat());
    let losses = |out: &Output| {
        let text = String::from_utf8(out.stdout.clone()).unwrap();
        let steps = text.lines().skip_while(|l| !l.starts_with("step  loss"));
        steps.take(2).map(String::from).collect::<Vec<_>>()
    };
    assert_eq!((losses(&tight), losses(&tight).len()), (losses(&whole), 2));
    let note = "note: sampling 64 rows at once does not fit in the budget. The run samples ";
    let said = String::from_utf8(tight.stderr).unwrap();
    let note = said.lines().find(|l| l.starts_with(note));
    let note = note.unwrap_or_else(|| panic!("{said}"));
    assert!(plan(budget).contains(note), "{}", plan(budget));
    // The replies are drawn in the arena of the step.
    let printed = String::from_utf8(tight.stdout).unwrap();
    let total = printed.split(": planned ").nth(1).unwrap();
    let total = total.split_once("iB").unwrap().0;
    assert!(plan(budget).contains(&format!(" {total}iB")), "{printed}");
    assert!(printed.contains(", arena "), "{printed}");
    assert!(!printed.contains("iB with evaluation"), "{printed}");
    // A run that goes on after step 1 draws the prompts of steps 2 and 3,
    // which with this seed are not those after a single draw.
    let seed = ["--backend", "c", "--portable-gemm", "--seed", "4"];
    let (_, whole) = train("grpo.frugl", &seed);
    let ck = path("grpo.ck");
    let first = [&seed[..], &["--steps", "1", "--save", &ck]].concat();
    assert!(run("grpo.frugl", &first).status.success());
    let rest = [&seed[..], &["--steps", "2", "--load", &ck]].concat();
    let out = run("grpo.frugl", &rest);
    let text_of = |v: &[u8]| String::from_utf8_lossy(v).to_string();
    let rest = text_of(&out.stdout);
    let want = whole[2..].join("\n");
    assert!(rest.contains(&want), "{rest}{}", text_of(&out.stderr));
    // A run that had groups to train on says nothing about ties.
    assert!(!text.contains("every group of all"), "{text}");
    let (text, tie) = train("tie.frugl", &["--backend", "interp"]);
    for line in &tie[1..] {
        assert!(
            line.contains("  0.0000  1.0000  2 of 2 groups tied, "),
            "{text}"
        );
    }
    // Every reply scored the one reward, which is also what a model that
    // always gets it right scores, so the end of the run says both.
    assert!(
        text.contains("every group of all 3 steps tied, with every reply scoring 1.0000"),
        "{text}"
    );
    assert!(
        text.contains("already gets its best number on every reply"),
        "{text}"
    );
    // Here the groups tied at 1 and at 0. Their mean of 0.5 is a reward no
    // reply got, so the line reads the rewards the groups tied at. The log
    // of the run still reports that mean, which is why the line may not be
    // built from it.
    let (text, _) = train("split.frugl", &["--backend", "interp"]);
    let tied = (text.lines())
        .find(|l| l.starts_with("every group of all"))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(tied.contains("at rewards from 0.0000 to 1.0000"), "{tied}");
    assert!(!tied.contains("0.5000"), "{tied}");
    assert!(text.contains("  0.5000  2 of 2 groups tied"), "{text}");
    assert!(text.contains("  val reward 0.5000"), "{text}");
    let one = grpo("tie.sh").replace("group 2", "group 3");
    std::fs::write(path("one.frugl"), one).unwrap();
    let err = text_of(&run("one.frugl", &["--steps", "1"]).stderr);
    let want = "`sample group 3` needs batches of 3 rows, but B is 2";
    assert!(err.contains(want), "{err}");

    // Steps have 2 groups, and those of step 2 tie. AdamW still takes that
    // step, as in TRL: without a gradient its momentum decays and moves the
    // params once more.
    std::fs::write(
        path("late.sh"),
        "n=0\nwhile read -r l; do n=$((n + 1)); if [ $n -gt 2 ]; then echo '{\"rewards\": [1, 1]}'; \
         else echo '{\"rewards\": [1, 0]}'; fi; done\n",
    )
    .unwrap();
    std::fs::write(path("late.frugl"), grpo("late.sh")).unwrap();
    for backend in ["interp", "c"] {
        let [one, two] = ["1", "2"].map(|steps| {
            let ck = path("late.ck");
            let (text, _) = train(
                "late.frugl",
                &["--backend", backend, "--steps", steps, "--save", &ck],
            );
            assert_eq!(text.contains("2 of 2 groups tied"), steps == "2", "{text}");
            ["wte", "m.wte", "v.wte"].map(|name| tensor(&ck, name))
        });
        let ([p, m, v], [after, m2, v2]) = (one, two);
        let mut moved = 0;
        for i in 0..p.len() {
            let (dm, dv) = (0.9 * m[i], 0.95 * v[i]);
            let (mh, vh) = (dm / (1.0 - 0.9f64.powi(2)), dv / (1.0 - 0.95f64.powi(2)));
            let want = p[i] - 1e-2 * mh / (vh.sqrt() + 1e-8);
            assert!(
                (after[i] - want).abs() < 1e-6,
                "{backend}: {} {want}",
                after[i]
            );
            assert!((m2[i] - dm).abs() <= 1e-6 * dm.abs(), "{backend}");
            assert!((v2[i] - dv).abs() <= 1e-6 * dv.abs(), "{backend}");
            moved += usize::from((want - p[i]).abs() > 1e-3);
        }
        assert!(moved > p.len() / 4, "{backend}: {moved} of {}", p.len());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The values of the tensor `name` of the checkpoint `file`.
fn tensor(file: &str, name: &str) -> Vec<f64> {
    let bytes = std::fs::read(file).unwrap();
    let end = bytes.windows(5).position(|w| w == b"\nend\n").unwrap();
    let mut at = end + 5;
    for line in std::str::from_utf8(&bytes[..end]).unwrap().lines() {
        let words: Vec<&str> = line.split(' ').collect();
        if !["param", "state"].contains(&words[0]) {
            continue;
        }
        let shape = words[3..].iter().map(|d| d.parse::<usize>().unwrap());
        let size = 4 * shape.product::<usize>();
        if words[1] == name {
            return (bytes[at..at + size].chunks(4))
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
                .collect();
        }
        at += size;
    }
    panic!("no {name} in {file}")
}

/// A program that trains the model of [`tiny_chat_model`] in `dir` on the runs
/// of `sh agent.sh`. Its reward writes what it reads to `seen.txt`.
fn agent_program(dir: &Path) -> String {
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    std::fs::write(path("prompts.jsonl"), "{\"prompt\": \"ping\"}\n").unwrap();
    let score = "export LC_ALL=C\nwhile read -r line; do echo \"$line\" >> seen.txt; echo '{\"rewards\": [0, 1]}'; done\n";
    std::fs::write(path("score.sh"), score).unwrap();
    let src = std::fs::read_to_string(path("export.frugl")).unwrap();
    let clauses = "AdamW(lr = 1e-2);\n  reward    \"sh score.sh\";\n  agent     \"sh agent.sh\";\n  sample    group 2, tokens 6, temperature 1.0;\n  accumulate 2;";
    (src.replace(r#" from "model.safetensors""#, ""))
        .replace("\"train.jsonl\"", "\"prompts.jsonl\"")
        .replace("\"val.jsonl\"", "\"prompts.jsonl\"")
        .replace("* batch.mask) / sum", "* batch.adv) / sum")
        .replace("AdamW(lr = 1e-5);", clauses)
        .replace("every 50 on val batches 10", "every 2 on val batches 1")
}

/// An agent asks twice in each run. The loss reads what it was served, and
/// the interpreter and C give the same steps.
#[test]
fn an_agent_trains_on_its_own_requests() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-agent-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    // An agent in the shell that sends what it read and then a second
    // message, and prints both replies.
    let agent = r#"read -r q
ask() {
  curl -sS --noproxy '*' "$OPENAI_BASE_URL/chat/completions" -d "{\"temperature\": 0, \"messages\": [{\"role\": \"user\", \"content\": \"$1\"}]}"
}
ask "$q"; ask "$q again"
# Without the token no address is that of a run.
curl -sS --noproxy '*' "${OPENAI_BASE_URL%%/run/*}/run/0/v1/chat/completions" -d "{\"messages\": [{\"role\": \"user\", \"content\": \"ping\"}]}" > wrong.txt
"#;
    std::fs::write(path("agent.sh"), agent).unwrap();
    std::fs::write(path("deaf.sh"), "echo no address >&2\n").unwrap();
    // The four runs of the first step work and all later ones fail.
    let broken = "echo run >> runs.txt\n\
        if [ $(wc -l < runs.txt) -gt 4 ]; then echo no luck >&2; exit 3; fi\n. ./agent.sh\n\
        curl -sS \"$OPENAI_BASE_URL/chat/completions\" -d '{\"response_format\": {\"type\": \
        \"json_object\"}, \"messages\": [{\"role\": \"user\", \"content\": \"ping\"}]}'\n";
    std::fs::write(path("broken.sh"), broken).unwrap();
    let src = agent_program(&dir);
    std::fs::write(path("agent.frugl"), &src).unwrap();
    let long = agent
        .replace("again", &"again ".repeat(80))
        .replace("ask \"$q\"; ", "");
    std::fs::write(path("long.sh"), long).unwrap();
    for name in ["deaf", "broken", "long"] {
        let src = src.replace("agent.sh", &format!("{name}.sh"));
        std::fs::write(path(&format!("{name}.frugl")), src).unwrap();
    }
    let run = |prog: &str, backend: &[&str]| {
        let (prog, tokenizer) = (path(prog), path("tokenizer.json"));
        let args = ["train", &prog, "--tokenizer", &tokenizer, "--steps", "2"];
        frugl(&[&args[..], backend].concat())
    };
    let steps = |backend: &[&str]| {
        let out = run("agent.frugl", backend);
        let text = String::from_utf8(out.stdout.clone()).unwrap();
        assert!(out.status.success(), "{text}{out:?}");
        assert!(text.contains(", 1 prompts, 2 runs of the agent for each, batch 2x64"));
        assert!(text.contains(" tokens a run"), "{text}");
        // The check before the first step takes a program with an agent too.
        let checked = "checked on a small copy of the program";
        assert!(text.contains(checked), "{text}{out:?}");
        let steps = text.lines().skip_while(|l| !l.starts_with("step  loss"));
        steps.take(3).map(String::from).collect::<Vec<_>>()
    };
    let interp = steps(&["--backend", "interp", "--f32"]);
    assert_eq!(steps(&["--backend", "c", "--portable-gemm"]), interp);
    let wrong = std::fs::read_to_string(path("wrong.txt")).unwrap();
    assert!(
        wrong.contains("this is not the address of a run"),
        "{wrong}"
    );
    // The reward read what the agent printed: two answers of the API.
    let seen = std::fs::read_to_string(path("seen.txt")).unwrap();
    let last = seen.lines().last().unwrap();
    assert_eq!(last.matches("chat.completion").count(), 4, "{last}");
    let out = run("deaf.frugl", &["--backend", "interp", "--f32"]);
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(
        e.contains(
            "no run of the agent command `sh deaf.sh` got a reply. It has to send its requests \
             to the address in the environment variable OPENAI_BASE_URL\n  no address"
        ),
        "{e}"
    );
    // Once an agent worked, a step whose runs all fail teaches nothing.
    let out = run("broken.frugl", &["--backend", "interp", "--f32"]);
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        out.status.success(),
        "{text}{:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(text.contains("\n   2  0.0000  "), "{text}");
    let e = String::from_utf8(out.stderr).unwrap();
    // Windows calls it an exit code.
    let status = if cfg!(windows) { "code" } else { "status" };
    let note = format!(
        "note: 4 of 4 runs of the agent failed. One ended with exit {status}: 3. Its last error \
         line: no luck\n"
    );
    assert!(e.contains(&note), "{e}");
    let form = "warning: a request of the agent has a `response_format`. ";
    assert_eq!(e.matches(form).count(), 1, "{e}");
    // The first request that is too long is refused.
    let out = run("long.frugl", &["--backend", "interp", "--f32"]);
    let e = String::from_utf8(out.stderr).unwrap();
    let refused = "no run of the agent command `sh long.sh` got a reply, as frugl refused the \
                   requests: This model's maximum context length is ";
    assert!(e.contains(refused), "{e}");
    // A run does not save over the agent.
    let out = run("agent.frugl", &["--save", &path("agent.sh")]);
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(
        e.contains("would replace a file that this command reads"),
        "{e}"
    );
    assert_eq!(std::fs::read_to_string(path("agent.sh")).unwrap(), agent);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A recurrent model writes one reply after another, so it is refused before
/// anything compiles.
#[test]
fn an_agent_needs_a_model_that_writes_in_rows() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-agent-rows-{}", std::process::id()));
    let config = include_str!("../../frugl-train/tests/qwen3_5_config.json")
        .replace(r#""vocab_size": 64"#, r#""vocab_size": 259"#);
    tiny_chat_model_of(&dir, &config);
    let src = agent_program(&dir);
    assert!(src.contains("sh agent.sh"), "{src}");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    std::fs::write(path("agent.frugl"), src).unwrap();
    let (prog, tokenizer) = (path("agent.frugl"), path("tokenizer.json"));
    for backend in ["interp", "c"] {
        let args = ["train", &prog, "--tokenizer", &tokenizer, "--backend"];
        let out = frugl(&[&args[..], &[backend, "--steps", "1"]].concat());
        let e = String::from_utf8(out.stderr).unwrap();
        let want = "an `agent` clause needs a model that writes several replies at once";
        assert!(!out.status.success() && e.contains(want), "{e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The bench of the cache of experts stops its servers when one gives no
/// answer. One that stayed would answer the next run in place of its own.
#[cfg(unix)]
#[test]
fn the_expert_cache_bench_leaves_no_server() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    // The bench has a port of its own.
    if std::net::TcpListener::bind("127.0.0.1:8100").is_err() {
        eprintln!("skipped: port 8100 is in use");
        return;
    }
    let dir = folder("cli-bench");
    // It answers with an empty page and ends by itself after a minute.
    let server = "import http.server, os, threading\n\
        open('pid', 'w').write(str(os.getpid()))\n\
        class H(http.server.BaseHTTPRequestHandler):\n\
        \x20   def do_GET(self):\n\
        \x20       self.send_response(200)\n\
        \x20       self.end_headers()\n\
        \x20   do_POST = do_GET\n\
        threading.Timer(60, os._exit, [0]).start()\n\
        http.server.HTTPServer(('127.0.0.1', 8100), H).serve_forever()\n";
    std::fs::write(dir.join("server.py"), server).unwrap();
    let bench = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/expert-cache/t4.py"
    );
    let out = Command::new("python3")
        .args([bench, "cpu=python3 server.py", "new=x", "other=y"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let text = String::from_utf8(out.stderr).unwrap();
    assert!(text.contains("cpu wrote 0 tokens"), "{text}");
    let pid = std::fs::read_to_string(dir.join("pid")).unwrap();
    let stays = Command::new("kill").args(["-0", &pid]).output().unwrap();
    assert!(!stays.status.success(), "the server {pid} still runs");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The script that scores the agent of the example counts a run that fails as
/// wrong and stops its server.
#[cfg(unix)]
#[test]
fn a_failed_run_of_the_example_agent_counts_as_wrong() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    let dir = folder("cli-agent-score");
    let example = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/agent");
    for file in ["make.py", "reward.py", "score.py"] {
        std::fs::copy(Path::new(example).join(file), dir.join(file)).unwrap();
    }
    let agent = "import os, sys\nassert os.environ['no_proxy'] == 'a.example,127.0.0.1'\n\
        question = sys.stdin.read()\n\
        if 'fail' in question: sys.exit('no luck')\nprint(7)\n";
    std::fs::write(dir.join("agent.py"), agent).unwrap();
    let tasks = ["one", "fail", "two"]
        .map(|p| format!("{{\"prompt\": \"{p}\", \"answer\": 7, \"kind\": \"k\"}}\n"));
    std::fs::write(dir.join("tasks.jsonl"), tasks.concat()).unwrap();
    // A server that stays until it is stopped.
    let serve = "echo $$ > pid; echo 'serving m at http://127.0.0.1:1/v1'; exec sleep 300";
    fake_program(&dir.join("bin"), "frugl", serve);
    let python = |args: &[&str]| {
        let mut c = Command::new("python3");
        c.args(args)
            .current_dir(&dir)
            .env("FRUGL", dir.join("bin/frugl"));
        c.env_remove("NO_PROXY").env("no_proxy", "a.example");
        c.output().unwrap()
    };
    assert!(python(&["make.py"]).status.success());
    let start = std::time::Instant::now();
    let out = python(&["score.py", "tasks.jsonl", "m"]);
    let text = String::from_utf8(out.stdout).unwrap();
    let want = "failed and so wrong: 1 of 3. One of them: no luck\nright: 2 of 3\n";
    assert!(
        out.status.success() && text.ends_with(want),
        "{text}{:?}",
        out.stderr
    );
    assert!(start.elapsed().as_secs() < 60);
    let pid = std::fs::read_to_string(dir.join("pid")).unwrap();
    let there = Command::new("kill").args(["-0", pid.trim()]).output();
    assert!(!there.unwrap().status.success(), "the server still runs");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The agent of the example says why the server refused its request.
#[test]
fn the_example_agent_says_why_the_server_refused() {
    use std::io::{Read, Write};
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        // The whole request, or the answer could be lost.
        let mut got = Vec::new();
        let end = loop {
            let mut part = [0; 4096];
            let n = s.read(&mut part).unwrap();
            assert!(n > 0, "the request ends early");
            got.extend(&part[..n]);
            if let Some(at) = got.windows(4).position(|w| w == b"\r\n\r\n") {
                break at + 4;
            }
        };
        let head = String::from_utf8(got[..end].to_vec())
            .unwrap()
            .to_lowercase();
        let length = head.split("content-length: ").nth(1).unwrap();
        let length: usize = length.lines().next().unwrap().trim().parse().unwrap();
        let mut rest = vec![0; (end + length).saturating_sub(got.len())];
        s.read_exact(&mut rest).unwrap();
        let body = r#"{"error": {"message": "the prompt is too long"}}"#;
        let n = body.len();
        write!(
            s,
            "HTTP/1.1 400 Bad Request\r\nContent-Length: {n}\r\nConnection: close\r\n\r\n{body}"
        )
        .unwrap();
    });
    let agent = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/agent/agent.py");
    let out = Command::new("python3")
        .arg(agent)
        .env("OPENAI_BASE_URL", url)
        .env("no_proxy", "127.0.0.1")
        .env("NO_PROXY", "127.0.0.1")
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    server.join().unwrap();
    assert!(!out.status.success(), "{out:?}");
    let want = "the server refused the request (400): the prompt is too long\n";
    assert_eq!(c_stderr(out), want);
}

/// The score of the calendar example takes a program with other spaces or
/// another order of conditions and no other program.
#[test]
fn the_calendar_example_scores_whole_programs() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    let example = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/calendar");
    let out = Command::new("python3")
        .args(["-B", "test_score.py"])
        .current_dir(example)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The chess example reads PGN files and teaches only the moves that count.
#[test]
fn the_chess_example_learns_the_moves_that_count() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    let example = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/chess");
    let out = Command::new("python3")
        .args(["-B", "test_chess.py"])
        .current_dir(example)
        .env("FRUGL", env!("CARGO_BIN_EXE_frugl"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The scripts that ask a model through `frugl serve` stop when that server
/// cannot start, also when a server of someone else answers on its port.
#[cfg(unix)]
#[test]
fn the_examples_do_not_ask_the_server_of_someone_else() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-other-server-{}", std::process::id()));
    let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    for folder in ["data", "base", "requests-ai"] {
        std::fs::create_dir_all(dir.join(folder)).unwrap();
    }
    std::fs::copy(format!("{examples}/support/run.sh"), dir.join("run.sh")).unwrap();
    let there = "data/test.jsonl data/train.jsonl data/val.jsonl base/config.json \
        base/generation_config.json base/tokenizer.json base/tokenizer_config.json \
        base/model.safetensors base/new.frugl requests-ai/learned.safetensors";
    for file in there.split_whitespace() {
        std::fs::write(dir.join(file), "").unwrap();
    }
    // The log of an earlier run says that its server was ready.
    for log in ["serve.log", "requests-ai/serve.log"] {
        std::fs::write(dir.join(log), "serving m at http://127.0.0.1:1/v1\n").unwrap();
    }
    // The other server answers every curl, and python3 would ask it.
    let bin = dir.join("bin");
    fake_program(&bin, "curl", "exit 0");
    fake_program(&bin, "python3", "echo asked");
    fake_program(&bin, "frugl", "sleep 2; echo 'error: in use'; exit 1");
    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    for script in [
        format!("{}/run.sh", dir.display()),
        format!("{examples}/injection-test/run.sh"),
    ] {
        let out = Command::new("bash")
            .arg(&script)
            .current_dir(&dir)
            .env("PATH", &path)
            .env_remove("FRUGL")
            .output()
            .unwrap();
        let text = String::from_utf8(out.stdout).unwrap();
        assert_eq!(text, "frugl serve stopped:\nerror: in use\n", "{script}");
        assert_eq!(out.status.code(), Some(1), "{script}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The run of the Qwen4 example stops when a server of someone else has its
/// port, and asks it nothing.
#[cfg(unix)]
#[test]
fn the_qwen4_example_stops_if_its_port_is_in_use() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-qwen4-port-{}", std::process::id()));
    fake_program(&dir, "frugl", "echo 'error: in use'; exit 1");
    let code = r#"
import http.server, threading, time, one_t4
class Other(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self, *_): pass
other = http.server.HTTPServer(("127.0.0.1", 0), Other)
threading.Thread(target=other.serve_forever, daemon=True).start()
one_t4.PORT, one_t4.OUT = other.server_port, "."
one_t4.Serve("m", until=time.time() + 20)
"#;
    let path = format!("{}:{}", dir.display(), std::env::var("PATH").unwrap());
    let out = Command::new("python3")
        .args(["-c", code])
        .current_dir(&dir)
        .env("PATH", path)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("no_proxy", "127.0.0.1")
        .env(
            "PYTHONPATH",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/qwen4"),
        )
        .output()
        .unwrap();
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(!out.status.success() && e.contains("is in use"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The example that blacks out private items asks again for shorter parts when
/// an answer was cut off, and writes no text when none of them gets an end.
#[cfg(unix)]
#[test]
fn the_redact_example_does_not_trust_an_answer_that_was_cut_off() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-redact-{}", std::process::id()));
    // It finds the names, but has no room for the answer to a long text.
    let sample = r#"exec python3 - "$@" <<'END'
import json, os, sys
a = sys.argv
with open(a[a.index("--prompts") + 1]) as f, open(a[a.index("-o") + 1], "w") as out:
    for i, line in enumerate(f, 1):
        text = json.loads(line)["prompt"]
        end = "length" if len(text) > int(os.environ["ROOM"]) else "stop"
        names = [n for n in ("Ana Ruiz", "Tom Berg") if n in text]
        print(json.dumps({"line": i, "end": end, "text": "\n".join(names[:end == "length" or 9])}), file=out)
END"#;
    fake_program(&dir, "frugl", sample);
    let letter = "The invoice of March is still open and nobody has sent a note about it. \
        Ana Ruiz asked for a copy of the invoice twice. Tom Berg will pay it on Friday.\n";
    std::fs::write(dir.join("letter.txt"), letter).unwrap();
    let redact = |room: &str| {
        Command::new("python3")
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../examples/redact/redact.py"
            ))
            .arg("letter.txt")
            .current_dir(&dir)
            .env("FRUGL", dir.join("frugl"))
            .env("ROOM", room)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
            .unwrap()
    };
    let safe = letter
        .replace("Ana Ruiz", "[PRIVATE 1]")
        .replace("Tom Berg", "[PRIVATE 2]");
    for room in ["400", "100"] {
        let out = redact(room);
        assert!(out.status.success(), "{out:?}");
        assert_eq!(String::from_utf8(out.stdout).unwrap(), safe, "{room}");
    }
    let out = redact("5");
    assert!(!out.status.success() && out.stdout.is_empty(), "{out:?}");
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(e.contains("so nothing is blacked out"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The inbox example gives a person each mail with an answer that is not in the
/// mail, two orders, a date that can be read in two ways, an order number only
/// in the older mail below or an answer that the model is not sure of.
#[cfg(unix)]
#[test]
fn the_inbox_example_says_which_mails_a_person_has_to_check() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-inbox-{}", std::process::id()));
    // It answers with the last line of the mail: how sure it is and the fields in hex.
    let serve = r#"exec python3 - 3<&0 <<'END'
import json, math, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Answer(BaseHTTPRequestHandler):
    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        sure, text = asked["messages"][-1]["content"].split("\n")[-1].split(" ")
        text = bytes.fromhex(text).decode()
        token = {"logprob": math.log(float(sure)), "bytes": list(text.encode())}
        reply = {"choices": [{"message": {"content": text}, "logprobs": {"content": [token]}}]}
        reply = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)
    def log_message(self, *_): pass
server = HTTPServer(("127.0.0.1", 0), Answer)
print(f"serving a test at http://127.0.0.1:{server.server_port}/v1, Ctrl-C stops it", flush=True)
import threading
threading.Thread(target=server.serve_forever, daemon=True).start()
os.fdopen(3).read()
END"#;
    fake_program(&dir, "frugl", serve);
    std::fs::create_dir_all(dir.join("ai")).unwrap();
    let task = "The queue is one of: order, return. The customer is who writes.";
    std::fs::write(dir.join("ai/system.txt"), task).unwrap();
    std::fs::write(dir.join("ai/job.frugl"), "param T = 64;").unwrap();
    let learned = |text: &str, queue: &str| {
        format!(
            r#"{{"messages": [{{"content": ""}}, {{"content": "{text}"}}, {{"content": "{{\"queue\":\"{queue}\"}}"}}]}}"#
        ) + "\n"
    };
    let rows = learned("where is it", "order") + &learned("i send it back", "return");
    std::fs::write(dir.join("ai/train.jsonl"), rows).unwrap();
    std::fs::write(dir.join("ai/val.jsonl"), "").unwrap();
    let mail = |body: &str, sure: &str, order: &str, date: &str| {
        let fields = format!(
            r#"{{"queue":"order","customer":"Ada Brendorn","order":"{order}","amount":"","date":"{date}"}}"#
        );
        let fields: String = fields.bytes().map(|b| format!("{b:02x}")).collect();
        format!(
            "From x Mon Jan  5 09:00:00 2026\nFrom: Ada Brendorn <a@example.org>\nSubject: =Hi\n\
             Date: Mon, 05 Jan 2026 09:00:00 +0000\n\n{body}\n{sure} {fields}\n\n"
        )
    };
    let old = "On 3 Jan 2026, Shop <s@example.com> wrote:\n> Your order 48213 is here.\n";
    let mails = [
        mail("Where is 48213?", "0.99", "48213", ""),
        mail("Where is it?", "0.99", "70001", ""),
        mail("Where are 48213 and 48214?", "0.99", "48213, 48214", ""),
        mail(
            "Where is it? I paid on 02/01/2026.",
            "0.99",
            "",
            "02/01/2026",
        ),
        mail(&format!("{old}\nWhere is it?"), "0.99", "", ""),
        mail("Where is 48213?", "0.2", "48213", ""),
        mail("I send 48213 back.", "0.99", "48213", ""),
        mail("Where is 482137?", "0.99", "48213", ""),
        mail("Where are 48213 and 48214?", "0.99", "48213", ""),
        mail("Hi\n\n>From my side: where is 48213?", "0.99", "48213", ""),
    ];
    std::fs::write(dir.join("new.mbox"), mails.concat()).unwrap();
    let out = Command::new("python3")
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/inbox/inbox.py"
        ))
        .args(["sort", "new.mbox", "--ai", "ai"])
        .current_dir(&dir)
        .env("FRUGL", dir.join("frugl"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let table = std::fs::read_to_string(dir.join("new-sorted.csv")).unwrap();
    let starts = [
        "a person,order: 70001 is not in the mail,order,Ada Brendorn,,,,",
        "a person,two orders,order,Ada Brendorn,\"48213, 48214\",,,",
        "a person,date: 02/01/2026 can be read in two ways or is none,order,Ada Brendorn,,,02/01/2026,",
        "a person,the older mail below has an order number,order,Ada Brendorn,,,,",
        "a person,not sure of the queue,order,Ada Brendorn,48213,,,",
        "a person,queue: by its words it is return,order,Ada Brendorn,48213,,,",
        "a person,order: 48213 is not in the mail,order,Ada Brendorn,,,,",
        "a person,order: 48214 is in the mail and was left out,order,Ada Brendorn,48213,,,",
        "nobody,,order,Ada Brendorn,48213,,,",
        "nobody,,order,Ada Brendorn,48213,,,",
    ];
    let rows: Vec<&str> = (table.lines())
        .filter(|l| l.contains(",Ada Brendorn <a@example.org>,"))
        .collect();
    assert_eq!(rows.len(), starts.len(), "{table}");
    // Excel would run it as a formula.
    assert!(table.contains(",'=Hi,"), "{table}");
    for (row, start) in rows.iter().zip(starts) {
        assert!(row.starts_with(start), "{row}\n{start}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl app TABLE` shows the rows for a person first and nothing of the
/// training.
#[test]
fn app_shows_a_finished_table() {
    use std::io::{BufRead, Read, Write};
    let dir = folder("cli-app-table");
    let table = "text,answer,sure,goes to\nfirst,mail,0.9,nobody\nsecond,mail,0.4,a person\n";
    std::fs::write(dir.join("new.csv"), table).unwrap();
    let app = || {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.args(["app", "new.csv", "--no-open", "--port", "0"])
            .current_dir(&dir);
        c
    };
    let out = app().args(["--steps", "3"]).output().unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--steps are for a training"), "{err}");

    let mut process = (app().stdout(std::process::Stdio::piped()))
        .spawn()
        .unwrap();
    let mut said = std::io::BufReader::new(process.stdout.take().unwrap()).lines();
    let line = said.next().unwrap().unwrap();
    assert_eq!(line, "new.csv: 1 for a person to check, 1 done");
    let line = said.next().unwrap().unwrap();
    let port: u16 = line.rsplit_once(':').unwrap().1.parse().unwrap();
    let get = |path: &str, host: &str| {
        let mut conn = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(conn, "GET {path} HTTP/1.1\r\nHost: {host}\r\n\r\n").unwrap();
        let mut text = String::new();
        conn.read_to_string(&mut text).unwrap();
        text
    };
    let own = format!("127.0.0.1:{port}");
    let page = get("/", &own);
    let (foreign, none) = (get("/", "evil.example"), get("/api/state", &own));
    let style = get("/style.css", &own);
    process.kill().unwrap();
    process.wait().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(page.starts_with("HTTP/1.1 200"), "{page}");
    let at = |what: &str| page.find(what).unwrap_or_else(|| panic!("{what}\n{page}"));
    assert!(at("<dd>second</dd>") < at("<dd>first</dd>"), "{page}");
    assert!(style.contains(".rows"));
    assert!(foreign.starts_with("HTTP/1.1 403") && !foreign.contains("second"));
    assert!(none.starts_with("HTTP/1.1 404"), "{none}");
}

/// The examples leave a file that they cannot read to frugl, which says what to
/// do, and print commands that work for a name with a space.
#[cfg(unix)]
#[test]
fn the_examples_take_any_name_and_leave_bad_files_to_frugl() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-any-name-{}", std::process::id()));
    let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    fake_program(&dir.join("bin"), "frugl", "");
    let utf16: Vec<u8> = "\u{feff}text,private\na,b\n"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    std::fs::write(dir.join("my mail.csv"), utf16).unwrap();
    let run = |script: &str, frugl: &Path| {
        Command::new("bash")
            .args([&format!("{examples}/{script}/run.sh"), "my mail.csv"])
            .current_dir(&dir)
            .env("FRUGL", frugl)
            .output()
            .unwrap()
    };
    let out = run("redact", Path::new(env!("CARGO_BIN_EXE_frugl")));
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(!out.status.success() && e.contains("is in UTF-16"), "{e}");
    assert!(!e.contains("Traceback"), "{e}");
    for (script, want) in [
        ("requests", "frugl chat my\\ mail-ai --temperature 0\n"),
        ("redact", "--ai my\\ mail-ai letter.txt\n"),
    ] {
        let text = String::from_utf8(run(script, &dir.join("bin/frugl")).stdout).unwrap();
        assert!(text.contains(want), "{text}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The run of the safety forms does not score a model whose training failed,
/// and its download goes on after a lost connection.
#[cfg(unix)]
#[test]
fn the_safety_forms_stop_after_a_failed_training_and_download_again() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-safety-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("out")).unwrap();
    // The save of an earlier run is there.
    std::fs::write(dir.join("out/job.ck"), "").unwrap();
    fake_program(
        &dir.join("bin"),
        "frugl",
        "echo 'error: no memory' >&2; exit 1",
    );
    let bin = dir.join("bin");
    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    let python = |code: &str| {
        Command::new("python3")
            .args(["-c", code])
            .current_dir(&dir)
            .env("PATH", &path)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("no_proxy", "127.0.0.1")
            .env(
                "PYTHONPATH",
                concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/safety-forms"),
            )
            .output()
            .unwrap()
    };
    let out = python("import run\nrun.train(5, 60)");
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(!out.status.success() && e.contains("ended with 1"), "{e}");
    // The first answer ends in the middle of a part.
    let out = python(
        r#"
import hashlib, socket, threading, lib
s = socket.create_server(("127.0.0.1", 0))
def answer():
    for body in (b"5\r\nhello\r\n5\r\nhe", b"5\r\nhello\r\n0\r\n\r\n"):
        c = s.accept()[0]
        c.recv(9999)
        c.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + body)
        c.close()
threading.Thread(target=answer, daemon=True).start()
lib.time.sleep = lambda seconds: None
lib.download(f"http://127.0.0.1:{s.getsockname()[1]}/", "out/file", hashlib.sha256(b"hello").hexdigest())
"#,
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(std::fs::read(dir.join("out/file")).unwrap(), b"hello");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An agent that asks without end is stopped at the limit, and Ctrl-C ends a
/// step whose agents do nothing.
#[cfg(unix)]
#[test]
fn an_agent_that_does_not_end_is_stopped() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let dir = std::env::temp_dir().join(format!("frugl-cli-agent-ends-{}", std::process::id()));
    tiny_chat_model(&dir);
    std::fs::write(dir.join("agent.frugl"), agent_program(&dir)).unwrap();
    let start = |agent: &str, limit: &str| {
        std::fs::write(dir.join("agent.sh"), agent).unwrap();
        Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", "agent.frugl", "--tokenizer", "tokenizer.json"])
            .args(["--steps", "1", "--backend", "interp", "--f32"])
            .current_dir(&dir)
            .env("FRUGL_AGENT_SECONDS", limit)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let begin = Instant::now();
    let asks = "echo half\nwhile :; do\n\
        curl -sS \"$OPENAI_BASE_URL/chat/completions\" -d '{\"messages\": [{\"role\": \"user\", \
        \"content\": \"ping\"}]}' > /dev/null\ndone\n";
    let out = start(asks, "2").wait_with_output().unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "{err}");
    let said = "the agent command `sh agent.sh` did not end within 2 s, so frugl stopped it";
    assert_eq!(err.matches(said).count(), 1, "{err}");
    let seen = std::fs::read_to_string(dir.join("seen.txt")).unwrap();
    assert_eq!(seen.matches("half").count(), 4, "{seen}");

    // A second Ctrl-C ends frugl while the model answers. The agents end too and
    // so does a reward command that goes on when its input ends.
    let score = std::fs::read_to_string(dir.join("score.sh")).unwrap();
    let stays = format!("echo $$ >> reward.txt\n{score}sleep 300\n");
    std::fs::write(dir.join("score.sh"), stays).unwrap();
    let run = start(&format!("echo $$ >> twice.txt\n{asks}"), "300");
    let twice = || std::fs::read_to_string(dir.join("twice.txt")).unwrap_or_default();
    while twice().lines().count() < 4 {
        assert!(begin.elapsed() < Duration::from_secs(60), "{}", twice());
        std::thread::sleep(Duration::from_millis(20));
    }
    let kill = |args: &[&str]| Command::new("kill").args(args).output().unwrap();
    for _ in 0..2 {
        kill(&["-INT", &run.id().to_string()]);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(!run.wait_with_output().unwrap().status.success());
    let ended = |pid: &str| {
        // In a container one that ended can stay as a zombie.
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
        stat.contains(") Z ") || !kill(&["-0", pid]).status.success()
    };
    std::fs::write(dir.join("score.sh"), score).unwrap();
    let rewards = std::fs::read_to_string(dir.join("reward.txt")).unwrap();
    for pid in twice().lines().chain(rewards.lines()) {
        // The system ends them a moment after the signal.
        let start = Instant::now();
        while !ended(pid) {
            assert!(start.elapsed() < Duration::from_secs(5), "{pid} still runs");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    let run = start("echo $$ >> pids.txt\nsleep 300\n", "300");
    let pids = || std::fs::read_to_string(dir.join("pids.txt")).unwrap_or_default();
    while pids().lines().count() < 4 {
        assert!(begin.elapsed() < Duration::from_secs(60), "{}", pids());
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(kill(&["-INT", &run.id().to_string()]).status.success());
    let out = run.wait_with_output().unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(!out.status.success(), "{err}");
    assert!(
        err.contains("the run was told to end before a step was done"),
        "{err}"
    );
    for pid in pids().lines() {
        assert!(ended(pid), "{pid} still runs");
    }
    // A prompt that no agent can read is an error before the first step and not
    // when a step draws it.
    let ping = "{\"prompt\": \"ping\"}\n".repeat(50);
    let two =
        r#"{"messages": [{"role": "system", "content": "a"}, {"role": "user", "content": "b"}]}"#;
    std::fs::write(dir.join("prompts.jsonl"), ping + two).unwrap();
    let out = start("true", "2").wait_with_output().unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    let want = "prompts.jsonl:51: an agent writes its own messages, so give it one `prompt`";
    assert!(!out.status.success() && err.contains(want), "{err}");
    // One in data that the run does not read is not.
    let src = std::fs::read_to_string(dir.join("agent.frugl")).unwrap();
    let (train, val) = src.split_once("\"prompts.jsonl\"").unwrap();
    let val = val.replacen("prompts.jsonl", "unread.jsonl", 1);
    let val = val.replace("eval ", "// eval ");
    std::fs::write(
        dir.join("agent.frugl"),
        format!("{train}\"prompts.jsonl\"{val}"),
    )
    .unwrap();
    std::fs::rename(dir.join("prompts.jsonl"), dir.join("unread.jsonl")).unwrap();
    std::fs::write(dir.join("prompts.jsonl"), "{\"prompt\": \"ping\"}\n").unwrap();
    let once = asks.replace("while :", "for i in 1");
    let out = start(&once, "20").wait_with_output().unwrap();
    assert!(out.status.success(), "{out:?}");
    assert!(begin.elapsed() < Duration::from_secs(120));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A GRPO run on LoRA params stops, goes on from its checkpoint and ends as
/// the run that never stopped: it draws the same prompts and replies. The
/// checkpoint leaves out the frozen weights, and a resumed run saves only
/// what trained too.
#[test]
fn a_grpo_run_goes_on_from_its_checkpoint() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-grpo-resume-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let prompts = "{\"prompt\": \"ping\"}\n{\"prompt\": \"salt\"}\n{\"prompt\": \"sea\"}\n";
    std::fs::write(path("model/prompts.jsonl"), prompts).unwrap();
    let score = "export LC_ALL=C\n\
        while read -r line; do echo \"{\\\"rewards\\\": [$(( ${#line} % 3 )), 1]}\"; done\n";
    std::fs::write(path("model/score.sh"), score).unwrap();
    let prog = path("model/grpo.frugl");
    let new = [
        "new",
        &path("model/config.json"),
        "-o",
        &prog,
        "--batch",
        "2",
        "--context",
        "64",
        "--chat",
        "--lora",
        "2",
        "--weights",
        "q4",
    ];
    let run = frugl(&new);
    assert!(run.status.success(), "{run:?}");
    let src = std::fs::read_to_string(&prog).unwrap();
    let clauses = "AdamW(lr = 1e-2);\n  reward    \"sh score.sh\";\n  \
                   sample    group 2, tokens 6, temperature 1.0;\n  accumulate 2;";
    let src = src
        .replace("\"train.jsonl\"", "\"prompts.jsonl\"")
        .replace("\"val.jsonl\"", "\"prompts.jsonl\"")
        .replace("* batch.mask) / sum", "* batch.adv) / sum")
        .replace("AdamW(lr = 1e-3);", clauses)
        .replace("every 50 on val batches 10", "every 50 on val batches 2");
    std::fs::write(&prog, src).unwrap();
    let tk = path("model/tokenizer.json");
    let train = |args: &[&str]| {
        let all = ["train", &prog, "--tokenizer", &tk, "--backend", "c"];
        let out = frugl(&[&all[..], &["--portable-gemm"], args].concat());
        let text = String::from_utf8(out.stdout).unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{text}{err}");
        text
    };
    let (whole, part) = (path("whole.ck"), path("part.ck"));
    train(&["--steps", "4", "--save", &whole]);
    let text = train(&["--steps", "2", "--save", &part]);
    let keep = "Keep the model it started from, which has the frozen weights";
    assert!(text.contains(keep), "{text}");
    // The small file of the resumed run is the one of a run that never
    // stopped, and a run may save over the checkpoint it resumes.
    let small = |name: &str| std::fs::read(path(name)).unwrap();
    train(&["--steps", "4", "--save", &path("whole.safetensors")]);
    let go_on = ["--load", &part, "--steps", "2", "--save"];
    train(&[&go_on[..], &[&path("part.safetensors")]].concat());
    assert!(small("part.safetensors") == small("whole.safetensors"));
    let text = train(&[&go_on[..], &[&part]].concat());
    assert!(text.contains("resuming after step 2"), "{text}");
    assert!(small("part.ck") == small("whole.ck"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Writing to a reward command that has ended is an error that says why. It
/// used to end frugl by SIGPIPE without a word in most runs.
#[cfg(unix)]
#[test]
fn a_reward_command_that_is_not_there_is_an_error() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-no-reward-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    std::fs::write(path("train.jsonl"), "{\"prompt\": \"ping\"}\n").unwrap();
    std::fs::write(path("val.jsonl"), "{\"prompt\": \"ping\"}\n").unwrap();
    let clauses = "AdamW(lr = 1e-2);\n  reward    \"no-such-frugl-reward\";\n  \
                   sample    group 2, tokens 6, temperature 1.0;";
    let src = (std::fs::read_to_string(path("export.frugl")).unwrap())
        .replace(r#"Llama from "model.safetensors""#, "Llama")
        .replace("* batch.mask) / sum", "* batch.adv) / sum")
        .replace("AdamW(lr = 1e-5);", clauses);
    let prog = path("typo.frugl");
    std::fs::write(&prog, src).unwrap();
    let tokenizer = path("tokenizer.json");
    for _ in 0..8 {
        let out = frugl(&["train", &prog, "--tokenizer", &tokenizer, "--steps", "1"]);
        let e = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{e}");
        assert!(e.contains("not found"), "{e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A reward command that fails in the middle of a run ends it with an error
/// and keeps the steps before. The command that the error gives goes on from
/// there and ends with the model of a run that never failed.
#[cfg(unix)]
#[test]
fn a_reward_that_fails_keeps_the_steps_before() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-reward-fails-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    std::fs::write(path("prompts.jsonl"), "{\"prompt\": \"ping\"}\n").unwrap();
    // A step has 2 groups and each of the evaluations after steps 2 and 4
    // has 1. While there is a file `fail`, the group with the number in it
    // gets no rewards.
    let score = "n=0; bad=$(cat fail 2>/dev/null)\n\
        while read -r l; do n=$((n + 1)); [ \"$n\" = \"$bad\" ] && { echo oops >&2; exit 3; }\n\
        echo '{\"rewards\": [1, 0]}'; done\n";
    std::fs::write(path("score.sh"), score).unwrap();
    let grpo = |command: &str| {
        let clauses = format!(
            "AdamW(lr = 1e-2);\n  reward    \"{command}\";\n  \
             sample    group 2, tokens 6, temperature 1.0;\n  accumulate 2;"
        );
        (std::fs::read_to_string(path("export.frugl")).unwrap())
            .replace(r#"Llama from "model.safetensors""#, "Llama")
            .replace("\"train.jsonl\"", "\"prompts.jsonl\"")
            .replace("\"val.jsonl\"", "\"prompts.jsonl\"")
            .replace("* batch.mask) / sum", "* batch.adv) / sum")
            .replace("AdamW(lr = 1e-5);", &clauses)
            .replace("every 50 on val batches 10", "every 2 on val batches 2")
    };
    let (prog, ck, tokenizer) = (path("grpo.frugl"), path("run.ck"), path("tokenizer.json"));
    std::fs::write(&prog, grpo("sh score.sh")).unwrap();
    let train = |prog: &str, more: &[&str]| {
        let out = frugl(&[&["train", prog, "--tokenizer", &tokenizer][..], more].concat());
        let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
        (out.status.code(), text(out.stdout), text(out.stderr))
    };
    // Checkpoints hold f32, so a run in f32 resumes exactly.
    for backend in [&["--f32"][..], &["--backend", "c"]] {
        let options = [backend, &["--save", &ck, "--steps", "5"]].concat();
        let (code, _, e) = train(&prog, &options);
        assert_eq!(code, Some(0), "{e}");
        let whole = std::fs::read(&ck).unwrap();
        // Group 7 is the second of step 3 and group 10 the evaluation after
        // step 4, which has trained by then.
        for (group, step) in [("7", 2), ("10", 4)] {
            std::fs::write(path("fail"), group).unwrap();
            let (code, out, e) = train(&prog, &options);
            assert_eq!(code, Some(1), "{out}{e}");
            assert!(out.contains(&format!("saved step {step} to ")), "{out}");
            assert!(
                e.contains("(exit status: 3). The end of its stderr:\noops\n"),
                "{e}"
            );
            let go_on = e.split_once("To go on from there: frugl ").expect(&e).1;
            let args: Vec<&str> = go_on.split_whitespace().collect();
            assert_eq!(args[args.len() - 1], (5 - step).to_string(), "{e}");
            std::fs::remove_file(path("fail")).unwrap();
            // The first command would start over and lose the steps.
            let status = frugl(&["status", &ck]);
            assert_eq!(status.status.code(), Some(1));
            let text = String::from_utf8_lossy(&status.stdout);
            assert!(
                text.contains(&format!("failed: step {step} of 5")),
                "{text}"
            );
            assert!(!text.contains("run it again"), "{text}");
            let out = frugl(&args);
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                whole == std::fs::read(&ck).unwrap(),
                "{backend:?}, group {group}"
            );
        }
        // Before the first step there is nothing to keep, so the file of an
        // earlier run stays.
        std::fs::write(path("fail"), "1").unwrap();
        let (code, _, e) = train(&prog, &options);
        assert_eq!(code, Some(1));
        assert!(!e.contains("is saved in"), "{e}");
        assert!(whole == std::fs::read(&ck).unwrap());
        std::fs::write(path("fail"), "7").unwrap();
        let (_, _, e) = train(&prog, &[backend, &["--steps", "5"]].concat());
        assert!(
            e.contains("Nothing was saved. With --save FILE a run keeps"),
            "{e}"
        );
        std::fs::remove_file(path("fail")).unwrap();
    }

    // The run saves to the last `--save`, and a value can look like an
    // option. The interpreter in f64 keeps the steps too.
    std::fs::write(path("fail"), "7").unwrap();
    let (last, log) = (path("last.ck"), path("log"));
    let options = ["--prompt", "--steps", "--log", &log, "--steps", "5"];
    let (code, _, e) = train(
        &prog,
        &[&options[..], &["--save", &ck, "--save", &last]].concat(),
    );
    assert_eq!(code, Some(1), "{e}");
    let want = format!(
        "Step 2 is saved in {last}. To go on from there: frugl train {prog} --tokenizer \
         {tokenizer} --prompt --steps --log {log}-2 --save {ck} --save {last} --load {last} \
         --steps 3\n"
    );
    assert!(e.ends_with(&want), "{e}");
    // The command holds in the directory of the run.
    let status = frugl_in(&dir, &["status", &last]);
    let e = String::from_utf8(status.stderr).unwrap();
    assert!(e.contains("To go on from there: cd "), "{e}");

    // After the last step and from a file without optimizer state no run
    // can go on.
    std::fs::write(path("fail"), "5").unwrap();
    let (_, _, e) = train(&prog, &["--steps", "2", "--save", &ck]);
    assert!(e.ends_with(&format!("Step 2 is saved in {ck}\n")), "{e}");
    std::fs::write(path("fail"), "7").unwrap();
    let small = path("small.safetensors");
    let (_, _, e) = train(&prog, &["--steps", "5", "--save", &small]);
    assert!(e.ends_with(&format!("Step 2 is saved in {small}\n")), "{e}");

    // A save that has to wait does not hide why the rewards failed.
    let moves = score.replace("echo oops", "mv out gone; touch out; echo oops");
    std::fs::write(path("score.sh"), moves).unwrap();
    std::fs::create_dir(path("out")).unwrap();
    use std::io::BufRead;
    let mut run = std::process::Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", &prog, "--tokenizer", &tokenizer, "--steps", "5"])
        .args(["--save", &path("out/run.ck")])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let lines = std::io::BufReader::new(run.stderr.take().unwrap()).lines();
    let mut e = String::new();
    for line in lines {
        e += &(line.unwrap() + "\n");
        if e.contains("\noops\nwarning: ") && std::path::Path::new(&path("out")).is_file() {
            std::fs::remove_file(path("out")).unwrap();
        }
    }
    assert_eq!(run.wait().unwrap().code(), Some(1), "{e}");
    assert!(e.contains("\nStep 2 is saved in "), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The check of the reward tells what it does on stderr. A run goes on when
/// nobody reads that any more, as after its terminal has closed. A run that
/// goes on from a file checks its reward too.
#[cfg(unix)]
#[test]
fn a_warning_about_a_reward_never_ends_the_run() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-reward-told-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    for file in ["train.jsonl", "val.jsonl"] {
        std::fs::write(path(file), "{\"prompt\": \"ping\"}\n").unwrap();
    }
    // The first command, which is the one that checks, fails.
    let score = "[ -e checked ] || { touch checked; echo oops >&2; exit 3; }\n\
                 while read -r l; do echo '{\"rewards\": [1, 0]}'; done\n";
    std::fs::write(path("score.sh"), score).unwrap();
    let clauses = "AdamW(lr = 1e-2);\n  reward    \"sh score.sh\";\n  \
                   sample    group 2, tokens 6, temperature 1.0;";
    let src = (std::fs::read_to_string(path("export.frugl")).unwrap())
        .replace(r#"Llama from "model.safetensors""#, "Llama")
        .replace("* batch.mask) / sum", "* batch.adv) / sum")
        .replace("AdamW(lr = 1e-5);", clauses);
    let (prog, tokenizer) = (path("told.frugl"), path("tokenizer.json"));
    std::fs::write(&prog, src).unwrap();
    let (a, b) = (path("a.ck"), path("b.ck"));
    let args = ["train", &prog, "--tokenizer", &tokenizer, "--steps", "1"];
    // The step compiles anew, which frugl says on stderr too.
    let mut run = std::process::Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(args)
        .env("XDG_CACHE_HOME", path("cache-a"))
        .args(["--save", &a])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    drop(run.stderr.take());
    assert_eq!(run.wait().unwrap().code(), Some(0));
    assert!(std::path::Path::new(&a).is_file());

    // So does a run that saves nothing.
    std::fs::remove_file(path("checked")).unwrap();
    let mut run = std::process::Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(args)
        .env("XDG_CACHE_HOME", path("cache-b"))
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    drop(run.stderr.take());
    assert_eq!(run.wait().unwrap().code(), Some(0));

    std::fs::remove_file(path("checked")).unwrap();
    let out = frugl(&[&args[..], &["--load", &a, "--save", &b]].concat());
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "{e}");
    assert!(e.contains("warning: "), "{e}");
    assert!(std::path::Path::new(&b).is_file());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The `frugl sample MODEL --prompts FILE` that a tied run offers runs on
/// that run's own model and prompts, and draws a group of replies to each
/// prompt for the reward command to score by hand.
///
/// That scoring is what tells the line's two causes apart. A reply the
/// model drew and a reply that is plainly wrong score the same here, so
/// the reward never reads the reply and the model is not at the top of it.
#[test]
fn the_sample_command_a_tied_grpo_run_offers_draws_its_replies() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-grpo-draw-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let prompts = path("prompts.jsonl");
    std::fs::write(&prompts, "{\"prompt\": \"ping\"}\n{\"prompt\": \"sea\"}\n").unwrap();
    // A reward that never reads the reply, so every group ties at 1.
    let tie = "while read -r l; do echo '{\"rewards\": [1, 1]}'; done\n";
    std::fs::write(path("tie.sh"), tie).unwrap();
    let src = std::fs::read_to_string(path("export.frugl")).unwrap();
    let clauses = "AdamW(lr = 1e-2);\n  reward    \"sh tie.sh\";\n  \
                   sample    group 2, tokens 6, temperature 1.0;";
    let prog = path("tie.frugl");
    std::fs::write(
        &prog,
        src.replace(r#"Llama from "model.safetensors""#, "Llama")
            .replace("\"train.jsonl\"", "\"prompts.jsonl\"")
            .replace("\"val.jsonl\"", "\"prompts.jsonl\"")
            .replace("* batch.mask) / sum", "* batch.adv) / sum")
            .replace("AdamW(lr = 1e-5);", clauses)
            .replace("every 50 on val batches 10", "every 2 on val batches 1"),
    )
    .unwrap();
    let (tk, ck) = (path("tokenizer.json"), path("tie.ck"));
    let args = ["train", &prog, "--tokenizer", &tk, "--steps", "2"];
    let out = frugl(&[&args[..], &["--backend", "interp", "--save", &ck]].concat());
    let text = String::from_utf8(out.stdout).unwrap();
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "{text}{err}");
    let tied = (text.lines())
        .find(|l| l.starts_with("every group of all"))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(
        tied.contains("`frugl sample MODEL --prompts FILE` draws replies"),
        "{tied}"
    );

    // The command the line offers, with the model and the prompts file of
    // the run and the group and temperature of its `sample` clause.
    let replies = path("replies.jsonl");
    let out = frugl(&[
        "sample",
        &prog,
        "--load",
        &ck,
        "--tokenizer",
        &tk,
        "--prompts",
        &prompts,
        "--samples",
        "2",
        "--temperature",
        "1.0",
        "--tokens",
        "6",
        "--backend",
        "interp",
        "-o",
        &replies,
    ]);
    assert!(out.status.success(), "{out:?}");
    let drawn = std::fs::read_to_string(&replies).unwrap();
    let rows: Vec<Json> = (drawn.lines())
        .map(|l| Json::parse(l.as_bytes()).unwrap())
        .collect();
    // A reply a row: the two prompts of the file, a group of 2 to each.
    assert_eq!(rows.len(), 4, "{drawn}");
    let at: Vec<Option<u64>> = (rows.iter())
        .map(|r| r.get("line").and_then(Json::as_u64))
        .collect();
    assert_eq!(at, [Some(1), Some(1), Some(2), Some(2)], "{drawn}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A `reward` clause reads prompts from .jsonl files, not conversations,
/// so the errors about the tokenizer and the chat template name the clause
/// and say what each is for. Before, both blamed conversations that such a
/// program does not have.
#[test]
fn grpo_errors_about_the_tokenizer_name_the_reward_clause() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-grpo-tk-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    std::fs::write(path("prompts.jsonl"), "{\"prompt\": \"ping\"}\n").unwrap();
    std::fs::write(
        path("score.sh"),
        "while read -r l; do echo '{\"rewards\": [1, 1]}'; done\n",
    )
    .unwrap();
    let src = std::fs::read_to_string(path("export.frugl")).unwrap();
    let clauses = "AdamW(lr = 1e-2);\n  reward    \"sh score.sh\";\n  \
                   sample    group 2, tokens 6, temperature 1.0;";
    let grpo = src
        .replace(r#"Llama from "model.safetensors""#, "Llama")
        .replace("\"train.jsonl\"", "\"prompts.jsonl\"")
        .replace("\"val.jsonl\"", "\"prompts.jsonl\"")
        .replace("* batch.mask) / sum", "* batch.adv) / sum")
        .replace("AdamW(lr = 1e-5);", clauses)
        .replace("every 50 on val batches 10", "every 2 on val batches 1");
    std::fs::write(path("grpo.frugl"), &grpo).unwrap();
    // A tokenizer with no tokenizer_config.json next to it, so frugl can
    // read its tokens but not find a chat template.
    std::fs::create_dir_all(dir.join("bare")).unwrap();
    std::fs::copy(path("tokenizer.json"), dir.join("bare/tokenizer.json")).unwrap();

    let prog = path("grpo.frugl");
    let bare = dir
        .join("bare/tokenizer.json")
        .to_str()
        .unwrap()
        .to_string();
    for (args, want) in [
        (
            vec!["train", &prog, "--steps", "1"],
            "the `reward` clause trains with GRPO, which needs a tokenizer to write its \
             prompts and to read the replies it draws: pass --tokenizer with the \
             tokenizer.json of an instruct model",
        ),
        (
            vec!["train", &prog, "--tokenizer", &bare, "--steps", "1"],
            "the `reward` clause trains with GRPO, whose prompts need a chat template to \
             become tokens: no tokenizer_config.json next to",
        ),
    ] {
        let out = frugl(&args);
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success(), "{err}");
        assert!(err.contains(want), "wanted {want:?}, got {err:?}");
        // The program has no conversations, so the error must not claim any.
        assert!(!err.contains("conversations"), "{err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl check --chat` on a folder with a chat template and on a program,
/// from a file and from stdin, with its page.
#[test]
fn check_shows_what_a_chat_teaches() {
    let dir = folder("cli-learns");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "tie_word_embeddings": true, "vocab_size": 259, "hidden_act": "silu"}"#;
    std::fs::write(path("config.json"), config).unwrap();
    std::fs::write(path("tokenizer.json"), chatml_tokenizer()).unwrap();
    let head = "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' }}";
    let tail = "{{ m.content + '<|im_end|>' }}{% endgeneration %}{{ '\\n' }}{% else %}\
                {{ m.content + '<|im_end|>\\n' }}{% endif %}{% endfor %}\
                {% if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>' }}{% endif %}";
    // The reply learns the tag that the prompt holds.
    let wrong = format!(
        "{head}{{% if m.role == 'assistant' %}}{{% generation %}}{{{{ '<think>' }}}}{tail}"
    );
    let right = format!(
        "{head}{{% if m.role == 'assistant' %}}{{{{ '<think>' }}}}{{% generation %}}{tail}"
    );
    let chat = r#"{"messages": [{"role": "user", "content": "Is 7 < 8?"},
        {"role": "assistant", "content": "Yes & no doubt."}]}"#;
    std::fs::write(path("chat.json"), chat).unwrap();
    let (folder, file, html) = (path("."), path("chat.json"), path("page.html"));
    let check = |more: &[&str]| {
        let out = frugl(&[&["check", &folder, "--chat", &file], more].concat());
        let err = String::from_utf8(out.stderr).unwrap();
        (String::from_utf8(out.stdout).unwrap(), err)
    };

    let (_, err) = check(&[]);
    assert!(err.contains("has no chat_template.jinja"), "{err}");

    std::fs::write(path("chat_template.jinja"), wrong).unwrap();
    let (out, err) = check(&["--tool", "trl", "--page", &html]);
    assert_eq!(err, "");
    assert!(out.starts_with("With TRL the model learns from "), "{out}");
    assert!(
        out.contains("learns | <think>Yes & no doubt.<|im_end|>\n"),
        "{out}"
    );
    assert!(
        out.contains("warning: TRL also learns `<think>` at the start of the reply."),
        "{out}"
    );
    let page = std::fs::read_to_string(&html).unwrap();
    assert!(
        page.contains("<b>&lt;think&gt;Yes &amp; no doubt.&lt;|im_end|&gt;</b>"),
        "{page}"
    );
    // The page needs no script and no other file.
    for part in ["<script", "src=", "@import", "url("] {
        assert!(!page.contains(part), "{part}");
    }

    std::fs::write(path("chat_template.jinja"), right).unwrap();
    let (out, _) = check(&["--tool", "trl"]);
    assert!(
        out.contains("learns | Yes & no doubt.<|im_end|>\n"),
        "{out}"
    );
    assert!(!out.contains("TRL also learns"), "{out}");

    let (_, err) = check(&["--tool", "nope"]);
    assert!(err.contains("--tool takes "), "{err}");
    let (_, err) = check(&["--answer-with", "enable_thinking"]);
    assert!(err.contains("--answer-with enable_thinking=false"), "{err}");
    std::fs::write(&file, "[]").unwrap();
    let (_, err) = check(&[]);
    assert!(err.contains("there is nothing to learn"), "{err}");

    // A program reads only as much as its rows hold.
    let plain = "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + \
                 '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}\
                 {{ '<|im_start|>assistant\\n' }}{% endif %}";
    std::fs::write(path("chat_template.jinja"), plain).unwrap();
    std::fs::write(path("train.jsonl"), PING_CHATS).unwrap();
    std::fs::write(path("val.jsonl"), PING_CHATS).unwrap();
    let (config, prog) = (path("config.json"), path("tiny.frugl"));
    let new = frugl(&["new", &config, "-o", &prog, "--context", "32", "--chat"]);
    assert!(new.status.success(), "{new:?}");
    let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["check", &prog, "--chat", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = run.stdin.take().unwrap();
    std::io::Write::write_all(&mut stdin, chat.as_bytes()).unwrap();
    drop(stdin);
    let out = String::from_utf8(run.wait_with_output().unwrap().stdout).unwrap();
    assert!(
        out.starts_with("With frugl the model learns from "),
        "{out}"
    );
    assert!(out.contains("tokens and the program reads 33."), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Trains a tiny model in `dir` on two conversations, ping to pong and
/// sea to salt, and exports it as a Hugging Face directory, `dir/model`.
/// Leaves the program `tiny.frugl` and its checkpoint `tiny.ck` in `dir`.
fn tiny_chat_model(dir: &Path) {
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "tie_word_embeddings": true, "vocab_size": 259, "hidden_act": "silu"}"#;
    let copied = "copied config.json, tokenizer.json and tokenizer_config.json";
    assert!(tiny_chat_model_of(dir, config).contains(copied));
}

/// As [`tiny_chat_model`] for the model of `config`, which must have the 259
/// tokens of the tokenizer. Gives what the export printed.
fn tiny_chat_model_of(dir: &Path, config: &str) -> String {
    std::fs::create_dir_all(dir).unwrap();
    let model = dir.join("model");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let template = r#"{"chat_template": "{% for m in messages %}{% if loop.first and m['role'] != 'system' %}{{ '<|im_start|>system\nBe brief.<|im_end|>\n' }}{% endif %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"}"#;
    std::fs::write(path("config.json"), config).unwrap();
    std::fs::write(path("tokenizer.json"), chatml_tokenizer()).unwrap();
    std::fs::write(path("tokenizer_config.json"), template).unwrap();
    std::fs::write(path("train.jsonl"), PING_CHATS).unwrap();
    std::fs::write(path("val.jsonl"), PING_CHATS).unwrap();
    let run = frugl(&[
        "new",
        &path("config.json"),
        "-o",
        &path("tiny.frugl"),
        "--batch",
        "2",
        "--context",
        "64",
        "--chat",
    ]);
    assert!(run.status.success(), "{run:?}");
    // The program as `frugl new` wrote it starts from `model.safetensors`
    // in `dir`, so its export gets the config and tokenizer files there.
    // The one that trains starts from the init.
    let src = std::fs::read_to_string(path("tiny.frugl")).unwrap();
    std::fs::write(path("export.frugl"), &src).unwrap();
    let src = src
        .replace(r#" from "model.safetensors""#, "")
        .replace("lr = 1e-5", "lr = 1e-2")
        .replace("every 50 on val batches 10", "every 100 on val batches 1");
    std::fs::write(path("tiny.frugl"), src).unwrap();
    let (prog, ck) = (path("tiny.frugl"), path("tiny.ck"));
    let run = frugl(&[
        "train",
        &prog,
        "--backend",
        "interp",
        "--f32",
        "--tokenizer",
        &path("tokenizer.json"),
        "--steps",
        "100",
        "--save",
        &ck,
    ]);
    assert!(run.status.success(), "{run:?}");
    let out = String::from_utf8(run.stdout).unwrap();
    assert!(
        out.contains("2 conversations, 95 tokens with 10 in replies"),
        "{out}"
    );
    // `chat_answers_what_a_fine_tune_taught` runs this command.
    let tk = path("tokenizer.json");
    let next = format!("talk to it: frugl chat {prog} --load {ck} --tokenizer {tk}\n");
    assert!(out.replace('\'', "").ends_with(&next), "{out}");
    let st = model.join("model.safetensors");
    let export = path("export.frugl");
    let run = frugl(&["export", &export, "--load", &ck, "-o", st.to_str().unwrap()]);
    assert!(run.status.success(), "{run:?}");
    let out = String::from_utf8(run.stdout).unwrap();
    let (wrote, from) = (
        format!("wrote {}\n", st.display()),
        format!(" from {}\n", dir.display()),
    );
    assert!(out.starts_with(&wrote) && out.ends_with(&from), "{out}");
    out
}

/// The scores of a model with broken weights are no numbers, and then the first
/// choice of each question must not count as the one it picked.
#[test]
#[cfg(unix)]
fn score_does_not_count_the_choices_of_a_broken_model() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-score-nan-{}", std::process::id()));
    tiny_chat_model(&dir);
    let weights = dir.join("model").join("model.safetensors");
    let mut bytes = std::fs::read(&weights).unwrap();
    let end = bytes.len();
    // NaN in each type of floats.
    bytes[end - 64..].fill(0xff);
    std::fs::write(&weights, bytes).unwrap();
    let file = dir.join("q.jsonl");
    let row = r#"{"question": "ping", "choices": ["pong", "salt"], "answer": 0}"#;
    std::fs::write(&file, format!("{row}\n")).unwrap();
    let model = dir.join("model").display().to_string();
    let file = file.display().to_string();
    let args = ["score", &model, "--choices", &file, "--backend", "interp"];
    let run = frugl(&args);
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(!run.status.success() && run.stdout.is_empty(), "{err}");
    let want = "the scores of the choices on line 1 of ";
    assert!(err.contains(want) && err.contains("(NaN)"), "{err}");
    // It writes no reply either.
    let sh = format!(
        "echo ping | '{}' chat '{model}' --backend interp --temperature 0",
        env!("CARGO_BIN_EXE_frugl")
    );
    let run = Command::new("sh").args(["-c", &sh]).output().unwrap();
    let (out, err) = (run.stdout, String::from_utf8(run.stderr).unwrap());
    assert!(
        !run.status.success() && out.trim_ascii().is_empty(),
        "{err}"
    );
    assert!(err.contains("the model computes NaN"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A program that runs the layers of a looped model another number of times
/// exports a model that says so, and the config that it came from stays.
#[test]
fn an_export_has_the_loops_of_the_program() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-loops-{}", std::process::id()));
    let config = r#"{"architectures": ["NanbeigeForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 1, "num_loops": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "tie_word_embeddings": true, "vocab_size": 259, "hidden_act": "silu"}"#;
    tiny_chat_model_of(&dir, config);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    assert!(read("model/config.json") == config);
    let src = read("export.frugl");
    assert!(src.contains("const LOOPS = 2;"), "{src}");
    std::fs::write(
        path("export.frugl"),
        src.replace("const LOOPS = 2;", "const LOOPS = 1;"),
    )
    .unwrap();
    let export = |out: &str| {
        let (program, load) = (path("export.frugl"), path("tiny.ck"));
        frugl(&["export", &program, "--load", &load, "-o", &path(out)])
    };
    let run = export("once/model.safetensors");
    assert!(run.status.success(), "{run:?}");
    let once = Json::parse(read("once/config.json").as_bytes()).unwrap();
    assert_eq!(once.get("num_loops").and_then(Json::as_u64), Some(1));
    // Not in the folder of the model, whose weights need the old number.
    let run = export("once.safetensors");
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(err.contains("another number of loops"), "{err}");
    assert!(read("config.json") == config && !dir.join("once.safetensors").exists());

    // An adapter has no place for the number, so its run says so.
    for file in ["train.jsonl", "val.jsonl"] {
        std::fs::copy(dir.join(file), dir.join("model").join(file)).unwrap();
    }
    let program = path("model/lora.frugl");
    let new = ["new", &path("model/config.json"), "--chat", "--lora", "2"];
    let run = frugl(&[&new[..], &["-o", &program, "--context", "64"]].concat());
    assert!(run.status.success(), "{run:?}");
    let src = read("model/lora.frugl");
    for loops in [2, 1] {
        let now = format!("const LOOPS = {loops};");
        std::fs::write(&program, src.replace("const LOOPS = 2;", &now)).unwrap();
        // The first adapter has more steps, so it and its config get new
        // names. A link at that of the config gives way to it.
        #[cfg(unix)]
        if loops == 1 {
            let link = path("adapter/adapter_config-2.json");
            std::os::unix::fs::symlink(path("new"), link).unwrap();
        }
        let run = frugl(&[
            "train",
            &program,
            "--tokenizer",
            &path("model/tokenizer.json"),
            "--backend",
            "interp",
            "--f32",
            "--steps",
            &(loops + 1).to_string(),
            "--save",
            &path("adapter/adapter_model.safetensors"),
        ]);
        assert!(run.status.success(), "{run:?}");
        let out = String::from_utf8(run.stdout).unwrap();
        assert_eq!(out.contains("another number of loops"), loops == 1, "{out}");
        // So does an export of the adapter.
        let load = path("adapter/adapter_model.safetensors");
        let to = path("again/adapter_model.safetensors");
        // A link at the name of the config gives way to it.
        #[cfg(unix)]
        {
            let _ = std::fs::remove_dir_all(path("again"));
            std::fs::create_dir(path("again")).unwrap();
            let link = path("again/adapter_config.json");
            std::os::unix::fs::symlink(path("new"), link).unwrap();
        }
        let run = frugl(&["export", &program, "--load", &load, "-o", &to]);
        assert!(run.status.success(), "{run:?}");
        let err = String::from_utf8(run.stderr).unwrap();
        assert_eq!(err.contains("another number of loops"), loops == 1, "{err}");
        assert!(!Path::new(&path("new")).exists());
    }
    // A config that is a link stays where it is and gets no copy.
    #[cfg(unix)]
    {
        let config = path("adapter/adapter_config.json");
        std::fs::rename(&config, path("else.json")).unwrap();
        std::os::unix::fs::symlink(path("else.json"), &config).unwrap();
        let save = path("adapter/adapter_model.safetensors");
        let tokenizer = path("model/tokenizer.json");
        let options = [
            "--backend",
            "interp",
            "--f32",
            "--steps",
            "1",
            "--save",
            &save,
        ];
        let run = frugl(
            &[
                &["train", &program, "--tokenizer", &tokenizer],
                &options[..],
            ]
            .concat(),
        );
        assert!(run.status.success(), "{run:?}");
        assert!(dir.join("adapter/adapter_model-3.safetensors").exists());
        assert!(!dir.join("adapter/adapter_config-3.json").exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The average of the weights that examples/teacher keeps is a model of its own.
#[test]
fn the_average_of_the_weights_is_exported() {
    let dir = folder("cli-average");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let program = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/teacher/teacher.frugl"
    );
    let (ck, last, average) = (path("a.ck"), path("last"), path("average"));
    let out = stdout(frugl(&[
        "train", program, "--steps", "22", "--sample", "0", "--save", &ck,
    ]));
    assert!(
        out.contains("  right 0.") && out.contains("  grad_norm "),
        "{out}"
    );
    let export = |out: &str, more: &[&str]| {
        let args = ["export", program, "--load", &ck, "-o", out];
        frugl(&[&args[..], more].concat())
    };
    stdout(export(&last, &[]));
    stdout(export(&average, &["--state", "average"]));
    let (a, b) = (
        std::fs::read(&last).unwrap(),
        std::fs::read(&average).unwrap(),
    );
    assert!(a.len() == b.len() && a != b);
    let e = export(&average, &["--state", "teacher"]);
    let e = String::from_utf8(e.stderr).unwrap();
    assert!(
        e.contains("the program has no copy of its params `teacher`"),
        "{e}"
    );
    // A score of a loss that reads the copy reads it from the checkpoint.
    let (src, both) = (
        std::fs::read_to_string(program).unwrap(),
        path("both.frugl"),
    );
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/tiny/rhymes");
    // A `\` of a Windows path would start an escape in the program.
    let data = data.replace('\\', "/");
    let src = src.replace("\"../tiny/rhymes", &format!("\"{data}"));
    let read = "forward(model, batch.idx)";
    assert!(src.contains(read));
    let more = format!("{read} + 0.5 * forward(average, batch.idx)");
    let src = src
        .replacen(read, &more, 1)
        .replace("every 100", "every 30");
    std::fs::write(&both, src).unwrap();
    let ck = path("both.ck");
    let out = stdout(frugl(&[
        "train", &both, "--steps", "30", "--sample", "0", "--save", &ck,
    ]));
    let val = out.split("val ").nth(1).unwrap().split(' ').next().unwrap();
    for backend in ["c", "interp"] {
        let args = ["score", &both, "--load", &ck, "--backend", backend];
        let score = stdout(frugl(&args));
        assert!(score.contains(&format!("loss {val} ")), "{val}: {score}");
    }
    let plan = stdout(frugl(&["plan", program]));
    let parts = "these graphs run in the same memory: updates, start";
    assert!(plan.contains(parts), "{plan}");
    assert_ne!(stdout(frugl(&["plan", program, "--part", "updates"])), plan);
}

/// Without `--merge-lora` a GGUF file has the LoRA alone, for `--lora` of llama.cpp.
#[test]
fn export_writes_a_lora_as_a_gguf_file() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-lora-gguf-{}", std::process::id()));
    untrained_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    split_as_smollm(&dir.join("model/tokenizer.json"));
    let trained = |folder: &str, from: &str, name: &str| {
        std::fs::create_dir_all(path(folder)).unwrap();
        for file in ["train.jsonl", "val.jsonl"] {
            std::fs::write(path(&format!("{folder}/{file}")), PING_CHATS).unwrap();
        }
        let program = path(&format!("{folder}/{name}.frugl"));
        let new = ["new", from, "-o", &program, "--context", "64", "--chat"];
        stdout(frugl(&[&new[..], &["--lora", "2"]].concat()));
        let tk = path(&format!("{folder}/tokenizer.json"));
        let ck = path(&format!("{folder}.ck"));
        let train = ["train", &program, "--tokenizer", &tk, "--save", &ck];
        let step = ["--steps", "2", "--backend", "interp", "--f32"];
        stdout(frugl(&[&train[..], &step].concat()));
        (program, ck)
    };
    let export = |(program, ck): &(String, String), out: &str, more: &[&str]| {
        let args = ["export", program, "--load", ck, "--gguf", "-o", out];
        frugl(&[&args[..], more].concat())
    };
    // A program for the files of Hugging Face and one for their GGUF file.
    let whole = path("whole.gguf");
    let hf = trained("model", &path("model"), "chat");
    stdout(export(&hf, &whole, &["--merge-lora"]));
    let own = trained("own", &whole, "job");
    std::fs::write(path("own/system.txt"), "Answer with one word.").unwrap();
    let lora = path("lora.gguf");
    // Windows has backslashes in a path, and a path with one is in quotes.
    let plain = |text: String| text.replace('\\', "/").replace('\'', "");
    assert_eq!(
        plain(stdout(export(&hf, &lora, &["--base", &whole]))),
        plain(format!(
            "wrote {lora}\nrun it: llama-server -m {whole} --lora {lora}\n"
        ))
    );
    let (model, jinja) = (path("own/whole.gguf"), path("lora.jinja"));
    assert_eq!(
        plain(stdout(export(&own, &lora, &[]))),
        plain(format!(
            "wrote {lora}\nwrote {jinja}. its chat template has the system message that the model \
             learned with, so nobody has to send it\nrun it: llama-server -m {model} --lora {lora} \
             --jinja --chat-template-file {jinja}\n"
        ))
    );
    let template = std::fs::read_to_string(&jinja).unwrap();
    assert!(template.contains("\"Answer with one word.\""), "{template}");
    let b = std::fs::read(&lora).unwrap();
    let has = |text: &str| b.windows(text.len()).any(|w| w == text.as_bytes());
    assert!(has("adapter.lora.alpha") && has("blk.0.attn_q.weight.lora_a"));
    assert!(!has("token_embd") && !has("tokenizer"));

    let err = |of: &(String, String), out: &str, more: &[&str]| {
        let run = export(of, out, more);
        assert_eq!(run.status.code(), Some(1), "{run:?}");
        String::from_utf8(run.stderr).unwrap()
    };
    let other = path("other.gguf");
    for (more, want) in [
        (&[][..], "name the GGUF file that will run with this LoRA"),
        (&["--check"], "go with the whole model. Add --merge-lora"),
        (
            &["--weights", "q8"],
            "go with the whole model. Add --merge-lora",
        ),
        (&["--base", &lora], "lora.gguf: "),
        (
            &["--merge-lora", "--base", &whole],
            "--base goes with --gguf for",
        ),
    ] {
        let e = err(&hf, &other, more);
        assert!(e.contains(want), "{e}");
    }
    // The same model in fewer bits takes the LoRA, and another one of the same
    // shape does not. That one has the sign of each value turned.
    let small = path("small.gguf");
    stdout(export(&hf, &small, &["--merge-lora", "--weights", "q8"]));
    stdout(export(&hf, &lora, &["--base", &small]));
    let mut b = std::fs::read(&whole).unwrap();
    let name = b".weight";
    let last = b.windows(name.len()).rposition(|w| w == name).unwrap() + name.len();
    // Behind the last name are the number of axes, the axes, the type and the place.
    let data = (last + 16 + 8 * b[last] as usize).next_multiple_of(32);
    b[data..]
        .iter_mut()
        .skip(1)
        .step_by(2)
        .for_each(|x| *x ^= 0x80);
    let turned = path("turned.gguf");
    std::fs::write(&turned, b).unwrap();
    let e = err(&hf, &other, &["--base", &turned]);
    assert!(e.contains("turned.gguf: it is another model than"), "{e}");
    assert!(!Path::new(&other).exists());
    // The file of the model stays.
    err(&hf, &whole, &["--base", &whole]);
    err(&own, &model, &[]);
    // A param that is no LoRA has no place there.
    let src = std::fs::read_to_string(&hf.0).unwrap();
    let more = src.replace("freeze ", "// freeze ");
    assert_ne!(more, src);
    std::fs::write(&hf.0, more).unwrap();
    let e = err(&hf, &lora, &["--base", &whole]);
    assert!(e.contains("the program also trains `"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl check MODEL.gguf --like ADAPTER` ends well for a merged file and with an error for
/// one of the base model.
#[test]
fn check_says_whether_a_gguf_file_has_the_training() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-kept-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    for file in ["train.jsonl", "val.jsonl"] {
        std::fs::copy(dir.join(file), dir.join("model").join(file)).unwrap();
    }
    let (program, tokenizer) = (path("model/lora.frugl"), path("model/tokenizer.json"));
    let adapter = path("adapter/adapter_model.safetensors");
    let (merged, base) = (path("merged.gguf"), path("base.gguf"));
    let ok = |args: &[&str]| {
        let run = frugl(args);
        assert!(run.status.success(), "{run:?}");
        String::from_utf8(run.stdout).unwrap()
    };
    let config = path("model/config.json");
    let to = ["-o", &program, "--context", "64"];
    ok(&[&["new", &config, "--chat", "--lora", "2"], &to[..]].concat());
    let to = [
        "--backend",
        "interp",
        "--f32",
        "--steps",
        "3",
        "--save",
        &adapter,
    ];
    ok(&[&["train", &program, "--tokenizer", &tokenizer], &to[..]].concat());
    let export = [
        "export",
        &program,
        "--load",
        &adapter,
        "--merge-lora",
        "--gguf",
    ];
    ok(&[&export[..], &["--weights", "f16", "-o", &merged]].concat());
    let export = [
        "export",
        &path("export.frugl"),
        "--load",
        &path("tiny.ck"),
        "--gguf",
    ];
    ok(&[&export[..], &["-o", &base]].concat());

    let (like, model) = (path("adapter"), path("model"));
    let found = ok(&["check", &merged, "--like", &like, "--base", &model]);
    assert!(found.contains("merged.gguf: kept: all "), "{found}");
    for (args, want) in [
        (
            &["--like", &like, "--base", &model][..],
            "base.gguf: lost\n- None of the ",
        ),
        (&[], "write `frugl check "),
        (&["--like", &model], "has no adapter_model.safetensors"),
        (
            &["--like", &like, "--base", "no/such/folder"],
            "there is no folder",
        ),
        (&["--like"], "--like needs a folder"),
    ] {
        let run = frugl(&[&["check", &base], args].concat());
        let err = String::from_utf8(run.stderr).unwrap();
        assert!(!run.status.success() && err.contains(want), "{err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A pipe gets the bytes of the file and no text, and no folder gets the other
/// files of the model.
#[test]
#[cfg(unix)]
fn an_export_to_a_pipe_is_the_file_alone() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-piped-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (prog, ck) = (path("export.frugl"), path("tiny.ck"));
    for (name, more) in [("m.safetensors", &[][..]), ("m.gguf", &["--gguf"])] {
        let file = dir.join("file").join(name);
        let export = |out: &str| {
            let run = frugl(&[&["export", &prog, "--load", &ck, "-o", out], more].concat());
            assert!(run.status.success(), "{:?}", String::from_utf8(run.stderr));
            run
        };
        export(file.to_str().unwrap());
        let piped = export("/dev/fd/1");
        assert!(piped.stdout == std::fs::read(&file).unwrap(), "{name}");
        let said = String::from_utf8(piped.stderr).unwrap();
        assert_eq!(said, "wrote /dev/fd/1\n");
    }
    // Ollama has no use for a pipe.
    let run = frugl(&[
        "export",
        &prog,
        "--load",
        &ck,
        "-o",
        "/dev/fd/1",
        "--ollama",
    ]);
    let said = String::from_utf8(run.stderr).unwrap();
    assert!(!run.status.success() && run.stdout.is_empty(), "{said}");
    assert!(said.contains("Write -o FILE.gguf"), "{said}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An export copies the model's `config.json` and tokenizer next to its file.
/// It keeps what another program or model has there.
#[test]
#[cfg(unix)]
fn an_export_keeps_the_files_of_others() {
    use std::os::unix::fs::symlink;
    let dir = std::env::temp_dir().join(format!("frugl-cli-others-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let export = |to: &str| {
        let (prog, ck, to) = (path("export.frugl"), path("tiny.ck"), path(to));
        frugl(&["export", &prog, "--load", &ck, "-o", &to])
    };
    std::fs::create_dir(dir.join("app")).unwrap();
    std::fs::write(path("app/config.json"), "{\"port\": 80}").unwrap();
    let run = export("app/m.safetensors");
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(err.contains("app/config.json is there already"), "{err}");
    assert_eq!(read("app/config.json"), "{\"port\": 80}");
    assert!(!dir.join("app/m.safetensors").exists());
    // A config.json next to the weights that is not one of a model stays there.
    // So do the files next to it.
    let config = read("config.json");
    std::fs::write(path("config.json"), "{\"auths\": {}}").unwrap();
    let run = export("bare/m.safetensors");
    std::fs::write(path("config.json"), config).unwrap();
    assert!(run.status.success(), "{run:?}");
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(
        err.contains("config.json is not the config of a model"),
        "{err}"
    );
    assert_eq!(std::fs::read_dir(dir.join("bare")).unwrap().count(), 1);
    // A link of the model that leads out of its folder stops the export before
    // it writes a file.
    std::fs::create_dir(dir.join("out")).unwrap();
    let away = std::env::temp_dir().join(format!("frugl-cli-away-{}", std::process::id()));
    std::fs::write(&away, "{{ messages }}").unwrap();
    symlink(&away, path("chat_template.jinja")).unwrap();
    for more in [&["out/m.safetensors"][..], &["out/m.gguf", "--gguf"]] {
        let run = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .current_dir(&dir)
            .args(["export", "export.frugl", "--load", "tiny.ck", "-o"])
            .args(more)
            .output()
            .unwrap();
        let err = String::from_utf8(run.stderr).unwrap();
        assert!(err.contains("chat_template.jinja is a link to "), "{err}");
        assert_eq!(std::fs::read_dir(dir.join("out")).unwrap().count(), 0);
    }
    // One to the cache of Hugging Face is a file of the model, also if the
    // folder there is on another disk.
    let (hub, disk) = (dir.join("hub"), dir.join("disk"));
    std::fs::create_dir(&hub).unwrap();
    std::fs::create_dir_all(disk.join("blobs")).unwrap();
    std::fs::rename(&away, disk.join("blobs/1a")).unwrap();
    symlink(&disk, hub.join("models--o--m")).unwrap();
    std::fs::remove_file(path("chat_template.jinja")).unwrap();
    let from = std::env::temp_dir().join(format!("frugl-cli-from-{}", std::process::id()));
    std::fs::create_dir(&from).unwrap();
    for f in ["export.frugl", "tiny.ck", "config.json", "tokenizer.json"] {
        std::fs::copy(dir.join(f), from.join(f)).unwrap();
    }
    symlink(
        hub.join("models--o--m/blobs/1a"),
        from.join("chat_template.jinja"),
    )
    .unwrap();
    // An export only reads the weights, which can be in a folder of their own.
    symlink(path("bare/m.safetensors"), from.join("model.safetensors")).unwrap();
    for (cache, whole) in [(&hub, true), (&dir.join("none"), false)] {
        let run = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .current_dir(&from)
            .env("HF_HUB_CACHE", cache)
            .args(["export", "export.frugl", "--load", "tiny.ck", "-o"])
            .arg(dir.join("out/m.safetensors"))
            .output()
            .unwrap();
        assert_eq!(run.status.success(), whole, "{run:?}");
    }
    assert_eq!(read("out/chat_template.jinja"), "{{ messages }}");
    std::fs::remove_dir_all(&from).unwrap();
    // Links to another model's config and to the tokenizer it copies from.
    std::fs::create_dir(dir.join("links")).unwrap();
    std::fs::write(path("other.json"), "{\"model_type\": \"other\"}").unwrap();
    symlink(path("other.json"), path("links/config.json")).unwrap();
    symlink(path("tokenizer.json"), path("links/tokenizer.json")).unwrap();
    std::fs::hard_link(
        path("tokenizer_config.json"),
        path("links/tokenizer_config.json"),
    )
    .unwrap();
    let before = ["tokenizer.json", "tokenizer_config.json"].map(read);
    // Twice, because the folder of an export takes the next one.
    for _ in 0..2 {
        assert!(export("links/m.safetensors").status.success());
        assert_eq!(read("other.json"), "{\"model_type\": \"other\"}");
        assert_eq!(
            ["tokenizer.json", "tokenizer_config.json"].map(read),
            before
        );
        assert_eq!(read("links/config.json"), read("config.json"));
        assert_eq!(read("links/tokenizer.json"), before[0]);
        assert_eq!(read("links/tokenizer_config.json"), before[1]);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The export of a multimodal model is its text model: the weights under the
/// text model's own names and a `config.json` that says so, from which
/// `frugl new` writes the same program.
#[test]
fn export_of_a_multimodal_model_is_its_text_model() {
    let dir = folder("cli-multimodal");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let config = include_str!("../../frugl-train/tests/gemma3_multimodal_config.json");
    std::fs::write(path("config.json"), config).unwrap();
    std::fs::write(path("generation_config.json"), "{}").unwrap();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &[7; 64], 32).unwrap();
    }
    let new = |config: &str, out: &str| {
        let run = frugl(&["new", config, "-o", out, "--batch", "1", "--context", "8"]);
        assert!(run.status.success(), "{run:?}");
        std::fs::read_to_string(out).unwrap()
    };
    let src = new(&path("config.json"), &path("m.frugl"));
    // The one that trains starts from the init.
    let init = src.replace(r#"Gemma3 from "model.safetensors""#, "Gemma3");
    std::fs::write(path("init.frugl"), init).unwrap();
    let (init, ck) = (path("init.frugl"), path("m.ck"));
    let run = frugl(&[
        "train",
        &init,
        "--backend",
        "interp",
        "--steps",
        "1",
        "--sample",
        "0",
        "--save",
        &ck,
    ]);
    assert!(run.status.success(), "{run:?}");
    let export = |out: &str| {
        let run = frugl(&["export", &path("m.frugl"), "--load", &ck, "-o", out]);
        assert!(run.status.success(), "{run:?}");
        String::from_utf8(run.stdout).unwrap()
    };
    let out = path("text/model.safetensors");
    assert_eq!(
        export(&out),
        format!(
            "wrote {out}\nwrote config.json for the text model, without the parts that read \
             images\ncopied generation_config.json from {}\n",
            dir.display()
        )
    );
    let alone = new(&path("text/config.json"), &path("text/m.frugl"));
    assert!(src.ends_with(&alone) && alone.starts_with("// A Gemma3ForCausalLM model"));
    // Next to the model it started from, its config.json stays as it is.
    let out = path("tuned.safetensors");
    assert_eq!(export(&out), format!("wrote {out}\n"));
    assert_eq!(
        std::fs::read_to_string(path("config.json")).unwrap(),
        config
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl sample --prompts` writes each prompt of a JSONL file with the
/// chat template and a JSON line for each reply: the tiny chat model
/// answers ping with pong and sea with salt and stops at the end of the
/// message, a reply that reaches `--tokens` ends at its length, and reply
/// `k` draws with seed `--seed + k`. Errors name the line of the file.
#[test]
fn sample_draws_replies_to_a_file_of_prompts() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-prompts-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (prog, tk, ck) = (path("tiny.frugl"), path("tokenizer.json"), path("tiny.ck"));
    let prompts = path("prompts.jsonl");
    std::fs::write(
        &prompts,
        "{\"id\": \"p\", \"prompt\": \"ping\"}\n\n\
         {\"messages\": [{\"role\": \"user\", \"content\": \"sea\"}], \"id\": 7}\n",
    )
    .unwrap();
    let sample = |more: &[&str]| {
        let mut args = vec!["sample", prog.as_str(), "--load", &ck, "--tokenizer", &tk];
        args.extend(["--backend", "interp", "--temperature", "0"]);
        args.extend(more);
        frugl(&args)
    };
    let replies = path("replies.jsonl");
    let out = sample(&[
        "--prompts",
        &prompts,
        "--samples",
        "2",
        "--seed",
        "5",
        "-o",
        &replies,
    ]);
    assert!(out.status.success(), "{out:?}");
    assert!(out.stdout.is_empty(), "{out:?}");
    let pong = r#""end":"stop","text":"pong","tokens":[112,111,110,103]}"#;
    let salt = r#""end":"stop","text":"salt","tokens":[115,97,108,116]}"#;
    let want = [
        format!(r#"{{"line":1,"id":"p","try":0,"seed":5,{pong}"#),
        format!(r#"{{"line":1,"id":"p","try":1,"seed":6,{pong}"#),
        format!(r#"{{"line":3,"id":7,"try":0,"seed":7,{salt}"#),
        format!(r#"{{"line":3,"id":7,"try":1,"seed":8,{salt}"#),
    ];
    let want = want.join("\n") + "\n";
    assert_eq!(std::fs::read_to_string(&replies).unwrap(), want);
    let progress = String::from_utf8(out.stderr).unwrap();
    assert_eq!(progress, "sampled 4 of 4 replies\n");
    // Groups of 3 rows cross from one prompt to the next and give the same
    // lines, each group written as soon as it is done.
    let more = ["-o", replies.as_str(), "--rows", "3"];
    let out = sample(
        &[
            &[
                "--prompts",
                prompts.as_str(),
                "--samples",
                "2",
                "--seed",
                "5",
            ][..],
            &more,
        ]
        .concat(),
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(std::fs::read_to_string(&replies).unwrap(), want);
    let progress = String::from_utf8(out.stderr).unwrap();
    assert_eq!(progress, "sampled 3 of 4 replies\nsampled 4 of 4 replies\n");
    let out = sample(&["--prompts", &prompts, "--tokens", "2"]);
    assert!(out.status.success(), "{out:?}");
    let want = r#"{"line":1,"id":"p","try":0,"seed":0,"end":"length","text":"po","tokens":[112,111]}
{"line":3,"id":7,"try":0,"seed":1,"end":"length","text":"sa","tokens":[115,97]}
"#;
    assert_eq!(String::from_utf8(out.stdout).unwrap(), want);
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(
        e.contains("\n2 of 2 replies were cut off, with `\"end\":\"length\"`"),
        "{e}"
    );

    // A system message goes before a prompt that has none.
    let asks = |file: &str, more: &[&str]| {
        std::fs::write(&prompts, file).unwrap();
        let out = sample(&[&["--prompts", prompts.as_str(), "--tokens", "9"][..], more].concat());
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let system = r#"{"role": "system", "content": "sea"}, "#;
    let whole =
        format!("{{\"messages\": [{system}{{\"role\": \"user\", \"content\": \"ping\"}}]}}");
    let want = asks(&whole, &[]);
    assert_eq!(asks(r#"{"prompt": "ping"}"#, &["--system", "sea"]), want);
    assert_eq!(asks(&whole, &["--system", "ping ping"]), want);

    let error = |file: &str, more: &[&str]| {
        std::fs::write(&prompts, file).unwrap();
        let out = sample(&[&["--prompts", prompts.as_str()][..], more].concat());
        assert!(!out.status.success(), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    let ping = r#"{"prompt": "ping"}"#;
    let e = error(
        &format!("{ping}\n{{\"messages\": [{{\"role\": \"assistant\", \"content\": \"a\"}}]}}\n"),
        &[],
    );
    assert!(
        e.contains("prompts.jsonl:2: the last message is not from the user"),
        "{e}"
    );
    let long = format!(r#"{{"prompt": "{}"}}"#, "x".repeat(64));
    for (file, want) in [
        (
            long.clone(),
            "prompts.jsonl: The prompt on line 1 leaves no room for a reply in the context of 64 \
             tokens. It has ",
        ),
        (
            format!("{long}\n{ping}\n{long}\n"),
            "prompts.jsonl: The prompts on lines 1 and 3 leave no room for a reply in the context \
             of 64 tokens. The longest has ",
        ),
    ] {
        let e = error(&file, &[]);
        assert!(e.contains(want), "{e}");
    }
    let e = error(ping, &["-o", &prompts]);
    assert!(
        e.contains("would replace a file that this command reads"),
        "{e}"
    );
    assert_eq!(std::fs::read_to_string(&prompts).unwrap(), ping);
    let e = error(ping, &["--prompt", "ping"]);
    assert!(e.contains("so it takes no --prompt"), "{e}");
    let out = frugl(&["sample", &prog, "--load", &ck, "--prompts", &prompts]);
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(e.contains("--prompts needs --tokenizer"), "{e}");
    let out = sample(&["--samples", "2"]);
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(
        e.contains("--samples, --system and -o are for --prompts FILE"),
        "{e}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--wrong` says how many texts a model may answer alone and `--sort` sorts new
/// ones by it.
#[test]
fn score_says_how_many_texts_a_model_answers_alone() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-alone-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (prog, ck, out) = (path("tiny.frugl"), path("tiny.ck"), path("out"));
    let score = |more: &[&str]| {
        let args = ["score", &prog, "--load", &ck, "--no-untrained"];
        let run = frugl(&[&args, more].concat());
        let text = |bytes| String::from_utf8(bytes).unwrap();
        (run.status.success(), text(run.stdout), text(run.stderr))
    };
    let interp = |more: &[&str]| score(&[&["--backend", "interp"], more].concat());
    let chat = |asked: &str, right: &str| {
        format!(
            r#"{{"messages": [{{"role": "user", "content": "{asked}"}}, {{"role": "assistant", "content": "{right}"}}]}}"#
        ) + "\n"
    };
    // It learned one text for each of the labels.
    let train: String = (0..8)
        .map(|i| [("ping", "pong"), ("sea", "salt")][i % 2])
        .map(|(asked, right)| chat(asked, right))
        .collect();
    std::fs::write(path("train.jsonl"), train).unwrap();
    let letter = |i: usize| (97 + i as u8) as char;
    let asked = |i: usize| format!("{} {}", ["pin", "see"][i % 2], letter(i));
    let test = path("test.jsonl");
    let write = |rights: &dyn Fn(usize) -> String| {
        let rows: String = (0..20).map(|i| chat(&asked(i), &rights(i))).collect();
        std::fs::write(&test, rows).unwrap();
    };
    write(&|i| ["pong", "salt"][i % 2].into());
    let common = ["--test", &test, "--wrong", "25", "-o", &out];
    let (ok, text, err) = interp(&common);
    assert!(ok, "{text}{err}");
    assert!(
        text.contains("from 20 different rows that it did not learn"),
        "{text}"
    );
    let answers = || -> Vec<Json> {
        let text = std::fs::read_to_string(&out).unwrap();
        (text.lines().map(|l| Json::parse(l.as_bytes()).unwrap())).collect()
    };
    let given = answers();
    let sure = |a: &Json| a.get("sure").and_then(Json::as_f64).unwrap();
    assert!(given.iter().all(|a| (0.5..=1.0).contains(&sure(a))));

    // The compiled model is as sure, bit for bit.
    if have_cc() {
        let (ok, _, err) = score(&[&common[..], &["--backend", "c", "--portable-gemm"]].concat());
        assert!(ok, "{err}");
        assert_eq!(answers(), given);
    }

    // With no wrong answer 20 rows promise 25 of 100, and new texts are sorted.
    let said = |i: usize| given[i].get("given").and_then(Json::as_str).unwrap();
    write(&|i| said(i).into());
    let new = path("new.csv");
    let long = "x".repeat(80);
    std::fs::write(&new, format!("id,text\n1,ping\n2,\"a, b\"\n3,\n4,{long}\n")).unwrap();
    let sort = ["--sort", &new, "--test", &test, "--wrong", "25", "-o", &out];
    let (ok, text, err) = interp(&sort);
    assert!(ok, "{text}{err}");
    assert!(
        text.contains(
            "It answers 100 of 100 texts alone and at most 25 of 100 of those are wrong."
        ),
        "{text}"
    );
    assert!(text.contains("sorted 4 new texts into "), "{text}");
    assert!(
        text.contains(": 2 answered alone, 2 for a person\n"),
        "{text}"
    );
    let table = std::fs::read_to_string(&out).unwrap();
    let lines: Vec<&str> = table.lines().collect();
    assert_eq!(lines[0], "id,text,answer,sure,goes to");
    assert!(lines[1].starts_with("1,ping,pong,") && lines[1].ends_with(",nobody"));
    assert!(lines[2].starts_with("2,\"a, b\","), "{table}");
    assert_eq!(lines[3], "3,,,0.0000,a person");
    assert_eq!(lines[4], format!("4,{long},,0.0000,a person"));

    // A table that was sorted before has the columns already.
    let again = path("again.csv");
    std::fs::write(&again, &table).unwrap();
    let (ok, _, err) = interp(&[
        "--sort", &again, "--test", &test, "--wrong", "5", "-o", &out,
    ]);
    assert!(
        !ok && err.contains("already has a column \"answer\""),
        "{err}"
    );

    // Too few rows promise nothing, so a person gets every text.
    let few = path("few.jsonl");
    std::fs::write(
        &few,
        chat("pin", "pong").repeat(4) + &chat("see", "salt").repeat(4),
    )
    .unwrap();
    let (ok, text, _) = interp(&["--sort", &new, "--test", &few, "--wrong", "5", "-o", &out]);
    assert!(
        ok && text.contains(": 0 answered alone, 4 for a person\n"),
        "{text}"
    );
    // The same text again is no more data.
    assert!(text.contains("from 2 different rows"), "{text}");

    // Words that stand before or after each text belong to new ones too.
    let plain = std::fs::read_to_string(path("train.jsonl")).unwrap();
    for (before, after, why) in [
        (
            "Sort it: ",
            "",
            "starts with \"Sort it: \" and the new text on line 2",
        ),
        (
            "",
            " Label:",
            "ends with \" Label:\" and the new text on line 2",
        ),
    ] {
        let rows = |n: usize| -> String {
            (0..n)
                .map(|i| {
                    chat(
                        &format!("{before}{}{after}", asked(i)),
                        ["pong", "salt"][i % 2],
                    )
                })
                .collect()
        };
        std::fs::write(path("train.jsonl"), rows(16)).unwrap();
        std::fs::write(&few, rows(8)).unwrap();
        let (ok, _, err) = interp(&["--sort", &new, "--test", &few, "--wrong", "5", "-o", &out]);
        assert!(!ok && err.contains(why), "{err}");
    }
    std::fs::write(path("train.jsonl"), plain).unwrap();

    // New texts are asked as the questions were, so these have to agree.
    let system = r#"{"messages": [{"role": "system", "content": "s"}, "#;
    let one = chat("pin", "pong");
    let other = one.replace(r#"{"messages": ["#, system);
    std::fs::write(&few, one + &other).unwrap();
    let (ok, _, err) = interp(&["--sort", &new, "--test", &few, "--wrong", "5", "-o", &out]);
    assert!(!ok && err.contains("the same system message"), "{err}");

    for (args, why) in [
        (&["--wrong", "0"][..], "bad --wrong `0`"),
        (&["--sort", &new, "-o", &out], "--sort needs --wrong"),
        (&["--sort", &new, "--wrong", "5"], "--sort needs -o"),
        (&["--text", "a"], "--sort FILE has"),
        (&["--sort", &new, "--wrong", "5", "-o", &new], "new.csv"),
    ] {
        let (ok, _, err) = interp(args);
        assert!(!ok && err.contains(why), "{args:?}: {err}");
    }
    // Answers that are no labels have no cut-off.
    let free: String = (0..8)
        .map(|i| chat(&asked(i), &format!("reply {i}")))
        .collect();
    std::fs::write(path("train.jsonl"), &free).unwrap();
    std::fs::write(&few, &free).unwrap();
    let (ok, _, err) = interp(&["--test", &few, "--wrong", "5"]);
    assert!(!ok && err.contains("sorts texts into labels"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl score` asks the questions of `val.jsonl` and counts the right
/// answers, those of the model before training and those of always giving
/// the most common answer. It says when questions are in the training file
/// and which ones it cannot ask, and writes every answer to `-o`.
#[test]
fn score_counts_the_right_answers_of_a_fine_tune() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-score-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (prog, ck) = (path("tiny.frugl"), path("tiny.ck"));
    let score = |more: &[&str]| {
        let args = [
            &["score", &prog, "--load", &ck, "--backend", "interp"],
            more,
        ]
        .concat();
        frugl(&args)
    };
    let stdout = |more: &[&str]| {
        let out = score(more);
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let chat = |asked: &str, right: &str| {
        format!(
            r#"{{"messages": [{{"role": "system", "content": "Be brief."}}, {{"role": "user", "content": "{asked}"}}, {{"role": "assistant", "content": "{right}"}}]}}"#
        ) + "\n"
    };

    // Its own `val.jsonl` has the questions of `train.jsonl`. The tokenizer
    // is the one next to the program.
    let text = stdout(&[]);
    assert!(
        text.starts_with(
            "2 of 2 right\nbefore training: 0 of 2. It had not learned your answers yet"
        ),
        "{text}"
    );
    assert!(
        text.contains("warning: every test question is also in"),
        "{text}"
    );
    assert!(!text.contains("It learned"), "{text}");
    let talk = format!("talk to it: frugl chat {prog} --load {ck} --tokenizer ");
    let last = text.lines().last().unwrap().replace('\'', "");
    assert!(last.starts_with(&talk), "{text}");

    // One question of the training file in other letters, one that is new
    // with a wrong answer and one that is too long, after a blank line.
    let test = path("test.jsonl");
    let long = "x".repeat(80);
    let rows = [
        chat("ping", "Pong."),
        "\n".into(),
        chat(&long, "no"),
        chat("lake", "no"),
    ];
    std::fs::write(&test, rows.concat()).unwrap();
    let train = [chat(" PING ", "pong"), chat("a", "no"), chat("b", "no")];
    std::fs::write(path("train.jsonl"), train.concat()).unwrap();
    let out = path("answers.jsonl");
    // --data names the training file and changes no question.
    let run = score(&["--data", &test, "--no-untrained"]);
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(err.contains("still asks the questions of "), "{err}");
    let text = stdout(&["--test", &test, "-o", &out]);
    assert!(
        text.contains(
            "test.jsonl:3: not asked and counted as wrong: the question and its answer have "
        ),
        "{text}"
    );
    assert!(
        text.contains("Set `T` from 64 to 128 in the program and train again"),
        "{text}"
    );
    assert!(
        text.contains("\n1 of 3 right\nalways \"no\": 2 of 3\nbefore training: 0 of 3. It had not learned your answers yet"),
        "{text}"
    );
    assert!(
        text.contains("warning: 1 of the 3 test questions is also in"),
        "{text}"
    );
    assert!(
        text.contains("Without it: 0 of 2 right, always \"no\": 2, before training: 0\n"),
        "{text}"
    );
    assert!(
        text.contains(
            "On the questions that are not in the training file no answer is right. It has not \
             learned the job yet."
        ),
        "{text}"
    );
    assert!(
        text.lines()
            .last()
            .unwrap()
            .ends_with(" --system 'Be brief.'"),
        "{text}"
    );
    let answers = std::fs::read_to_string(&out).unwrap();
    let answers: Vec<Json> = (answers.lines())
        .map(|l| Json::parse(l.as_bytes()).unwrap())
        .collect();
    assert_eq!(answers.len(), 3);
    let text_of = |i: usize, name: &str| answers[i].get(name).and_then(Json::as_str);
    assert_eq!(text_of(0, "question"), Some("ping"));
    assert_eq!(text_of(0, "right"), Some("Pong."));
    assert_eq!(text_of(0, "given"), Some("pong"));
    assert_eq!(answers[0].get("correct"), Some(&Json::Bool(true)));
    assert_eq!(answers[0].get("in_training"), Some(&Json::Bool(true)));
    assert_eq!(answers[1].get("line").and_then(Json::as_u64), Some(3));
    assert_eq!(answers[1].get("given"), None);
    assert_eq!(answers[1].get("untrained"), None);
    assert!(text_of(2, "untrained").is_some());

    let text = stdout(&["--test", &test, "--no-untrained"]);
    assert!(!text.contains("before training"), "{text}");
    // A table asks the same with the system message of the training.
    let table = path("test.csv");
    std::fs::write(&table, "question,answer\nping,Pong.\n\"sea, blue\",no\n").unwrap();
    let same = path("same.jsonl");
    let rows = [chat("ping", "Pong."), chat("sea, blue", "no")];
    std::fs::write(&same, "\n".to_string() + &rows.concat()).unwrap();
    let asked = |test: &str| {
        let text = stdout(&["--test", test, "-o", &out, "--no-untrained"]);
        (
            text.replace(test, ""),
            std::fs::read_to_string(&out).unwrap(),
        )
    };
    assert_eq!(asked(&table), asked(&same));
    assert!(!text.contains("counting words"), "{text}");
    // Other names of columns look like a question, so a note says which to write.
    for (names, noted) in [("Frage,Antwort", true), ("Question,Answer", false)] {
        std::fs::write(&table, format!("{names}\nping,Pong.\n")).unwrap();
        let run = score(&["--test", &table, "--no-untrained"]);
        let err = String::from_utf8(run.stderr).unwrap();
        let note = format!(
            "note: line 1 of {table} counts as a question. If it names the columns, call \
             them `question` and `answer`\n"
        );
        assert!(
            run.status.success() && err.contains(&note) == noted,
            "{names}: {err}"
        );
    }

    // Labels are also sorted by the words in the questions.
    let kinds = [("red cat", "pet"), ("old dog", "pet"), ("fast car", "ride")];
    let rows: String = (0..12)
        .map(|i| {
            let (asked, right) = kinds[i % 3];
            chat(&format!("{asked} {i}"), right)
        })
        .collect();
    std::fs::write(path("train.jsonl"), rows).unwrap();
    let labels = path("labels.jsonl");
    std::fs::write(&labels, chat("a CAR", "ride") + &chat("my cat", "Pet.")).unwrap();
    let text = stdout(&["--test", &labels, "--no-untrained"]);
    assert!(
        text.contains(
            "always \"pet\": 1 of 2\ncounting words: 2 of 2, your model: 0 of 2, \
             -100.0 points\n"
        ),
        "{text}"
    );
    std::fs::write(path("train.jsonl"), train.concat()).unwrap();

    // The compiled model gives the same answers.
    if have_cc() {
        let c = [
            "--test",
            &test,
            "-o",
            &out,
            "--backend",
            "c",
            "--portable-gemm",
        ];
        stdout(&c);
        let again = std::fs::read_to_string(&out).unwrap();
        for (line, was) in again.lines().zip(&answers) {
            assert_eq!(&Json::parse(line.as_bytes()).unwrap(), was);
        }
    }

    // A reply of weight 0 is never the right answer and a later one is not
    // in the question.
    let turn = |role: &str, text: &str, weight: &str| {
        format!(r#"{{"role": "{role}", "content": "{text}"{weight}}}"#)
    };
    let (zero, one) = (r#", "weight": 0"#, r#", "weight": 1"#);
    let weighted = |turns: [String; 4]| format!("{{\"messages\": [{}]}}\n", turns.join(", "));
    let context = path("context.jsonl");
    let rows = [
        weighted([
            turn("user", "ping", ""),
            turn("assistant", "pong", one),
            turn("user", "sea", ""),
            turn("assistant", "never", zero),
        ]),
        weighted([
            turn("user", "x", ""),
            turn("assistant", "never", zero),
            turn("user", "y", ""),
            turn("assistant", "z", ""),
        ]),
    ];
    std::fs::write(&context, rows.concat()).unwrap();
    let text = stdout(&["--test", &context, "-o", &out, "--no-untrained"]);
    assert!(text.contains("1 of 2 right\n"), "{text}");
    let answers = std::fs::read_to_string(&out).unwrap();
    let right: Vec<Json> = (answers.lines())
        .map(|l| Json::parse(l.as_bytes()).unwrap())
        .map(|a| a.get("right").unwrap().clone())
        .collect();
    assert_eq!(right, ["pong", "z"].map(|r| Json::Str(r.into())));
    assert!(answers.starts_with(r#"{"line":1,"question":"ping","right":"pong","given":"pong""#));

    let no_answer = path("open.jsonl");
    std::fs::write(&no_answer, chat("a", "b").replace("assistant", "user")).unwrap();
    let words = path("words.txt");
    std::fs::write(&words, "ping > pong\n").unwrap();
    let wide = path("wide.csv");
    std::fs::write(&wide, "question,answer\na,b,c\n").unwrap();
    let empty = path("empty.csv");
    std::fs::write(&empty, "question,answer\n").unwrap();
    for (more, want) in [
        (
            &["--test", &no_answer][..],
            "open.jsonl:1: no assistant message",
        ),
        (&["--test", &words], "is tested with a .jsonl file"),
        (&["--test", &wide], "wide.csv: Line 2: there are 3 cells"),
        (&["--test", &empty], "empty.csv: no row has a question"),
        (&["--test", "no-such.jsonl"], "no-such.jsonl: "),
        (&["--temperature", "1"], "unknown option `--temperature`"),
    ] {
        let out = score(more);
        assert_eq!(out.status.code(), Some(1), "{more:?}: {out:?}");
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(err.contains(want), "{more:?}: {err}");
    }
    let out = frugl(&["score", &prog]);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("score needs --load FILE"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--page` writes a page that loads nothing, and the last line of `-o` has
/// its numbers. `--other` counts the answers of another tool. How sure an
/// answer is is what `frugl serve` tells of the same one.
#[test]
fn a_score_makes_a_page_for_others() {
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("frugl-cli-page-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let read = |name: &str| std::fs::read_to_string(path(name)).unwrap();
    let (prog, ck) = (path("tiny.frugl"), path("tiny.ck"));
    let (test, other) = (path("test.csv"), path("other.csv"));
    let (page, out) = (path("page.html"), path("out.jsonl"));
    let score = |more: &[&str]| {
        let args = [
            &["score", &prog, "--load", &ck, "--backend", "interp"][..],
            &["--no-untrained"],
            more,
        ];
        let out = frugl(&args.concat());
        let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
        (out.status.success(), text(out.stdout), text(out.stderr))
    };
    // It learned that the answer to `ping` is `pong`.
    let rows = "question,answer\nping,pong\nPing?,<b>Pong</b>\n\"ping, please\",none\n";
    std::fs::write(&test, rows).unwrap();
    std::fs::write(
        &other,
        "question,answer\n\"ping, please\",none\nPING?,<b>pong</b>.\nping,x\n",
    )
    .unwrap();
    let asked = ["--test", &test];
    let (ok, plain, err) = score(&[&asked[..], &["-o", &out]].concat());
    assert!(ok, "{err}");
    assert!(!plain.contains("other.csv"), "{plain}");
    let before = read("out.jsonl");
    assert_eq!(before.lines().count(), 3, "{before}");
    // The limit of --wrong is on the page, also if the answers are no labels.
    let more = [
        "-o", &out, "--page", &page, "--other", &other, "--wrong", "3",
    ];
    let (ok, text, err) = score(&[&asked[..], &more].concat());
    assert!(ok, "{err}");
    let line = format!("\n{other}: 2 of 3\n");
    assert!(text.contains(&line), "{text}");
    let all = read("out.jsonl");
    let (rows, last) = all.trim_end().rsplit_once('\n').unwrap();
    assert_eq!(rows.lines().count(), 3, "{all}");
    let last = Json::parse(last.as_bytes()).unwrap();
    let last = last.get("page").unwrap();
    let html = read("page.html");
    // The person who gets the page learns no folder of the one who made it.
    let folder = dir.file_name().unwrap().to_str().unwrap();
    assert!(!html.contains(folder) && !all.contains(folder), "{html}");
    assert!(html.contains("score tiny.frugl --load tiny.ck"), "{html}");
    let number = |name: &str| last.get(name).and_then(Json::as_u64).unwrap();
    let title = format!(
        "<h1>The AI got {} of {} right</h1>",
        number("right"),
        number("cases")
    );
    assert!(html.contains(&title), "{html}");
    assert!(html.contains("<td>up to 3 wrong<td"), "{html}");
    // `ping` is in the training file, so the page counts the two others.
    assert_eq!((number("cases"), number("asked")), (2, 3), "{all}");
    assert!(
        html.contains("the AI learned from the same text: line 2."),
        "{html}"
    );
    assert!(
        html.contains("&lt;b&gt;Pong&lt;/b&gt;") && !html.contains("<b>Pong"),
        "{html}"
    );
    for outside in ["src=", "url(", "@import", "<link", "fetch("] {
        assert!(!html.contains(outside), "{outside}: {html}");
    }

    // The product of the probabilities of its tokens that the server gives.
    let row = Json::parse(rows.lines().next().unwrap().as_bytes()).unwrap();
    let Some(Json::Num(sure)) = row.get("sure") else {
        panic!("{rows}");
    };
    let sure: f64 = sure.to_string().parse().unwrap();
    let tk = path("tokenizer.json");
    let (mut child, port, _log) = server(&[&prog, "--load", &ck, "--tokenizer", &tk]);
    let body = r#"{"messages": [{"role": "user", "content": "ping"}], "logprobs": true}"#;
    let mut conn = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    let head = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1";
    write!(
        conn,
        "{head}:{port}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut reply = String::new();
    conn.read_to_string(&mut reply).unwrap();
    child.kill().unwrap();
    child.wait().unwrap();
    let served: f64 = (reply.split("\"logprob\":").skip(1))
        .map(|p| {
            p.split([',', '}'])
                .next()
                .unwrap()
                .trim()
                .parse::<f64>()
                .unwrap()
        })
        .sum();
    assert!(
        reply.contains("\"content\":\"pong\"") && served < 0.0,
        "{reply}"
    );
    assert!(
        (served.exp() - sure).abs() < 1e-4,
        "{served} {sure}: {reply}"
    );

    std::fs::write(&other, "question,answer\nping,x\n").unwrap();
    std::fs::write(path("seen.csv"), "question,answer\nping,pong\n").unwrap();
    let (twice, none) = (path("twice.csv"), path("none.csv"));
    std::fs::write(&twice, "question,answer\nping,x\nPing,y\n").unwrap();
    std::fs::write(&none, "question,answer\nping,\n").unwrap();
    for (more, want) in [
        (
            &["--test", &test, "--other", &other][..],
            "other.csv has no answer to the question on line 3 of ",
        ),
        (
            &["--test", &path("seen.csv"), "--page", &page],
            "so a page would show no test",
        ),
        (&["-o", &out, "--page", &out], "name the same file"),
        (
            &["-o", &path("new"), "--page", &path("./new")],
            "name the same file",
        ),
        (
            &["--test", &path("seen.csv"), "--other", &twice],
            "lines 2 and 3 have two answers to the same question",
        ),
        (
            &["--test", &path("seen.csv"), "--other", &none],
            "gave no answer to a question write `none` there",
        ),
        (
            &["--page", &ck],
            "would replace a file that this command reads",
        ),
        (
            &["--other", &other, "--page", &other],
            "would replace a file that this command reads",
        ),
    ] {
        let (ok, _, err) = score(more);
        assert!(!ok && err.contains(want), "{more:?}: {err}");
    }
    assert_eq!(read("page.html"), html);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A tiny chat model that can be scored, with `template` next to its
/// tokenizer if one is given. Trains `steps` steps from the init.
fn tiny_score_model(dir: &Path, template: Option<&str>, chats: &str, context: &str, steps: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "tie_word_embeddings": true, "vocab_size": 259, "hidden_act": "silu"}"#;
    let chatml = r#"{"chat_template": "{% for m in messages %}{% if loop.first and m['role'] != 'system' %}{{ '<|im_start|>system\nBe brief.<|im_end|>\n' }}{% endif %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"}"#;
    std::fs::write(path("config.json"), config).unwrap();
    std::fs::write(path("tokenizer.json"), chatml_tokenizer()).unwrap();
    match template {
        Some(text) => std::fs::write(path("chat_template.jinja"), text).unwrap(),
        None => std::fs::write(path("tokenizer_config.json"), chatml).unwrap(),
    }
    std::fs::write(path("train.jsonl"), chats).unwrap();
    std::fs::write(path("val.jsonl"), chats).unwrap();
    let run = frugl(&[
        "new",
        &path("config.json"),
        "-o",
        &path("tiny.frugl"),
        "--batch",
        "2",
        "--context",
        context,
        "--chat",
    ]);
    assert!(run.status.success(), "{run:?}");
    let src = std::fs::read_to_string(path("tiny.frugl")).unwrap();
    let src = src
        .replace(r#" from "model.safetensors""#, "")
        .replace("lr = 1e-5", "lr = 1e-2")
        .replace("every 50 on val batches 10", "every 100 on val batches 1");
    std::fs::write(path("tiny.frugl"), src).unwrap();
    let run = frugl(&[
        "train",
        &path("tiny.frugl"),
        "--backend",
        "interp",
        "--f32",
        "--tokenizer",
        &path("tokenizer.json"),
        "--steps",
        steps,
        "--save",
        &path("tiny.ck"),
    ]);
    assert!(run.status.success(), "{run:?}");
}

/// `frugl score` counts tool calls of a model whose template writes them.
/// A template that writes none refuses the file with a clear error.
#[test]
fn score_counts_the_right_tool_calls() {
    let tools = r#"{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}"#;
    let call = |asked: &str, city: &str| {
        format!(
            r#"{{"tools": [{tools}], "messages": [{{"role": "user", "content": "{asked}"}}, {{"role": "assistant", "tool_calls": [{{"type": "function", "function": {{"name": "get_weather", "arguments": "{{\"city\": \"{city}\"}}"}}}}]}}]}}"#
        ) + "\n"
    };
    let after = format!(
        r#"{{"tools": [{tools}], "messages": [{{"role": "user", "content": "Weather in Paris?"}}, {{"role": "assistant", "tool_calls": [{{"type": "function", "function": {{"name": "get_weather", "arguments": "{{\"city\": \"Paris\"}}"}}}}]}}, {{"role": "tool", "content": "18 degrees"}}, {{"role": "assistant", "content": "It is 18 degrees in Paris."}}]}}"#
    ) + "\n";
    let chats = call("Weather in Paris?", "Paris") + &call("Weather in Lyon?", "Lyon") + &after;

    let refused = folder("cli-score-no-tools");
    tiny_score_model(&refused, None, PING_CHATS, "64", "2");
    let path = |dir: &Path, name: &str| dir.join(name).to_str().unwrap().to_string();
    let test = path(&refused, "tools.jsonl");
    std::fs::write(&test, &chats).unwrap();
    let run = frugl(&[
        "score",
        &path(&refused, "tiny.frugl"),
        "--load",
        &path(&refused, "tiny.ck"),
        "--backend",
        "interp",
        "--test",
        &test,
        "--no-untrained",
    ]);
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(!run.status.success(), "{err}");
    assert!(
        err.contains("frugl writes `tools`, `tool_calls` and the role \"tool\" only with"),
        "{err}"
    );
    assert!(
        !err.contains("does not compare replies with tools yet"),
        "{err}"
    );
    std::fs::remove_dir_all(&refused).unwrap();

    let dir = folder("cli-score-tools");
    let template = include_str!("../../frugl-train/tests/chat_templates/Qwen3-0.6B.jinja");
    tiny_score_model(&dir, Some(template), &chats, "1024", "2");
    let run = frugl(&[
        "score",
        &path(&dir, "tiny.frugl"),
        "--load",
        &path(&dir, "tiny.ck"),
        "--backend",
        "interp",
        "--no-untrained",
    ]);
    let out = String::from_utf8(run.stdout).unwrap();
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(run.status.success(), "{err}{out}");
    assert!(
        !out.contains("does not compare replies with tools yet")
            && !err.contains("does not compare replies with tools yet"),
        "{out}{err}"
    );
    assert!(out.contains(" of 3 right"), "{out}");

    let text = path(&dir, "after.jsonl");
    std::fs::write(&text, &after).unwrap();
    let run = frugl(&[
        "score",
        &path(&dir, "tiny.frugl"),
        "--load",
        &path(&dir, "tiny.ck"),
        "--backend",
        "interp",
        "--test",
        &text,
        "--no-untrained",
    ]);
    let out = String::from_utf8(run.stdout).unwrap();
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(run.status.success(), "{err}{out}");
    assert!(out.contains(" of 1 right"), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Starts `frugl serve` on a free port in the interpreter at temperature 0
/// and waits until it serves. Gives its process, its port and the lines it
/// writes from then on. The caller stops it.
#[allow(clippy::zombie_processes)]
fn server(
    args: &[&str],
) -> (
    std::process::Child,
    u16,
    std::io::Lines<std::io::BufReader<std::process::ChildStderr>>,
) {
    use std::io::BufRead;
    use std::process::Stdio;
    let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .arg("serve")
        .args(args)
        .args(["--port", "0", "--temperature", "0", "--backend", "interp"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut log = std::io::BufReader::new(child.stderr.take().unwrap()).lines();
    loop {
        let line = log.next().expect("frugl serve ended").unwrap();
        if let Some(rest) = line.split("http://127.0.0.1:").nth(1) {
            return (child, rest.split('/').next().unwrap().parse().unwrap(), log);
        }
    }
}

/// `frugl chat`, `serve` and `new` take the folder of an adapter that another
/// tool trained and find its model by the name in its config. The program of
/// `frugl new` trains it further, and what that saves is such a folder too.
#[test]
fn an_adapter_folder_runs_on_its_model() {
    use frugl_train::safetensors::{Out, write};
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("frugl-cli-adapter-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let base = Json::Str(path("model")).tojson();
    // LoRA on the MLP of the second layer alone. `b` is the size of its update.
    let adapter = |name: &str, config: &str, b: f32| {
        std::fs::create_dir_all(dir.join(name)).unwrap();
        std::fs::write(dir.join(name).join("adapter_config.json"), config).unwrap();
        let tensor = |ab: &str, shape: [usize; 2], x: f32| Out {
            name: format!("base_model.model.model.layers.1.mlp.up_proj.lora_{ab}.weight"),
            shape: shape.to_vec(),
            data: Box::new(move || {
                Ok((0..shape[0] * shape[1])
                    .map(|i| x * (i % 5) as f32)
                    .collect())
            }),
        };
        let tensors = [tensor("A", [2, 32], 0.1), tensor("B", [64, 2], b)];
        let file = dir.join(name).join("adapter_model.safetensors");
        write(&mut std::fs::File::create(file).unwrap(), &[], &tensors).unwrap();
        path(name)
    };
    let config = format!(r#"{{"base_model_name_or_path": {base}, "r": 2, "lora_alpha": 3}}"#);
    let chat = |model: &str, extra: &[&str]| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["chat", model, "--backend", "interp", "--temperature", "0"])
            .args(["--context", "64", "--tokens", "8"])
            .args(extra)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let _ = child.stdin.take().unwrap().write_all(b"ping\n");
        let out = child.wait_with_output().unwrap();
        let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
        (out.status.success(), text(out.stdout), text(out.stderr))
    };
    // An update of zeros leaves the model as it is and a large one does not.
    let none = adapter("none", &config, 0.0);
    let (ok, out, err) = chat(&none, &[]);
    assert!(ok && out == "pong\n", "{out}{err}");
    let (ok, out, err) = chat(&adapter("large", &config, 50.0), &[]);
    assert!(ok && out != "pong\n", "{out}{err}");

    let (mut child, port, _log) = server(&[&none, "--context", "64"]);
    let ping = r#"{"messages": [{"role": "user", "content": "ping"}]}"#;
    let mut conn = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    let head = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1";
    let len = ping.len();
    write!(conn, "{head}:{port}\r\nContent-Length: {len}\r\n\r\n{ping}").unwrap();
    let mut out = String::new();
    conn.read_to_string(&mut out).unwrap();
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(out.contains(r#""content":"pong""#), "{out}");

    // The command that `frugl new` prints trains it further.
    let run = frugl(&[
        "new",
        &none,
        "--chat",
        "-o",
        &path("more.frugl"),
        "--context",
        "64",
    ]);
    let err = String::from_utf8(run.stderr.clone()).unwrap();
    assert!(
        run.status.success() && err.starts_with("train it: "),
        "{run:?}"
    );
    let file = path("none/adapter_model.safetensors");
    assert!(
        err.contains(&format!("--load {}", file.replace('\\', "/"))) || cfg!(windows),
        "{err}"
    );
    let saved = path("more/adapter_model.safetensors");
    std::fs::create_dir_all(dir.join("more")).unwrap();
    let run = frugl(&[
        "train",
        &path("more.frugl"),
        "--load",
        &file,
        "--tokenizer",
        &path("tokenizer.json"),
        "--backend",
        "interp",
        "--f32",
        "--steps",
        "2",
        "--save",
        &saved,
    ]);
    assert!(run.status.success(), "{run:?}");
    let out = String::from_utf8(run.stdout).unwrap();
    assert!(out.contains(&format!("starting from {file}")), "{out}");
    let (ok, out, err) = chat(&path("more"), &[]);
    assert!(ok && out == "pong\n", "{out}{err}");

    // What does not fit says so.
    std::fs::copy(
        dir.join("model/model.safetensors"),
        dir.join("large/model.safetensors"),
    )
    .unwrap();
    let (ok, _, err) = chat(&path("large"), &[]);
    assert!(!ok && err.contains("To run the adapter move it"), "{err}");
    let (_, _, err) = chat(&none, &["--load", &saved]);
    assert!(err.contains("Leave out --load"), "{err}");
    let away = config.replace(&base, r#""/root/of/another/computer""#);
    let (_, _, err) = chat(&adapter("away", &away, 0.0), &[]);
    assert!(
        err.contains("no folder on this computer and no model of Hugging Face"),
        "{err}"
    );
    let run = frugl(&["new", &none, "--lora", "4", "-o", &path("no.frugl")]);
    assert!(
        String::from_utf8(run.stderr)
            .unwrap()
            .contains("Leave out --lora")
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl serve --stop-with-stdin` ends with the program that holds its
/// stdin.
#[test]
fn serve_stops_with_stdin() {
    use std::io::BufRead;
    use std::process::Stdio;
    let dir = std::env::temp_dir().join(format!("frugl-cli-serve-stdin-{}", std::process::id()));
    tiny_chat_model(&dir);
    let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .arg("serve")
        .arg(dir.join("model"))
        .args(["--context", "64", "--port", "0", "--backend", "interp"])
        .arg("--stop-with-stdin")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let log = std::io::BufReader::new(child.stderr.take().unwrap());
    let ready = log
        .lines()
        .find(|l| l.as_ref().unwrap().starts_with("serving "));
    assert!(ready.is_some());
    assert!(child.try_wait().unwrap().is_none());
    drop(child.stdin.take());
    assert!(child.wait().unwrap().success());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl serve` answers chat completions with what a model learned,
/// streamed or not, and reads a conversation that continues the one
/// before only from where it changed.
#[test]
fn serve_answers_chat_completions() {
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("frugl-cli-serve-{}", std::process::id()));
    tiny_chat_model(&dir);
    let model = dir.join("model");
    let (mut child, port, mut log) = server(&[model.to_str().unwrap(), "--context", "256"]);
    let mut next_line = || log.next().expect("frugl serve ended").unwrap();
    // On a busy machine the line also says how long the request waited.
    let said = |line: &str, request: usize, what: &str| {
        let rest = line.strip_prefix(&format!("request {request}"));
        rest.and_then(|r| r.split_once(": "))
            .is_some_and(|(wait, r)| {
                (wait.is_empty() || wait.ends_with(" s in the queue")) && r.starts_with(what)
            })
    };
    // A second server on the same port says how to pick another one.
    let taken = frugl(&[
        "serve",
        model.to_str().unwrap(),
        "--backend",
        "interp",
        "--port",
        &port.to_string(),
    ]);
    assert_eq!(taken.status.code(), Some(1));
    let taken = String::from_utf8(taken.stderr).unwrap();
    let in_use = std::net::TcpListener::bind(("127.0.0.1", port)).unwrap_err();
    let in_use = frugl_train::io_message(&in_use);
    assert!(
        taken.ends_with(&format!(
            "error: 127.0.0.1:{port}: {in_use}. Pick another port with --port N, \
             or any free one with --port 0\n"
        )),
        "{taken}"
    );
    let send_to = |port: u16, head: &str, body: &str| {
        let mut conn = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        let len = body.len();
        write!(
            conn,
            "{head} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {len}\r\n\r\n{body}"
        )
        .unwrap();
        let mut out = String::new();
        conn.read_to_string(&mut out).unwrap();
        out
    };
    let send = |head: &str, body: &str| send_to(port, head, body);
    let post = |body: &str| send("POST /v1/chat/completions", body);
    let ping = r#"{"role": "user", "content": "ping"}"#;
    let out = post(&format!(r#"{{"messages": [{ping}]}}"#));
    assert!(out.starts_with("HTTP/1.1 200 OK\r\n"), "{out}");
    // The prompt is 42 bytes, a token each, with the chat template.
    let want = r#""message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}],"usage":{"prompt_tokens":42,"completion_tokens":4,"total_tokens":46,"prompt_tokens_details":{"cached_tokens":0}}}"#;
    assert!(out.ends_with(want), "{out}");
    let line = next_line();
    assert!(said(&line, 1, "42 prompt tokens, 0 in the cache"), "{line}");

    // The next turn reads only its own tokens.
    let turn = format!(
        r#"{{"messages": [{ping}, {{"role": "assistant", "content": "pong"}}, {{"role": "user", "content": "sea"}}], "max_tokens": 3"#
    );
    let out = post(&format!(
        r#"{turn}, "stream": true, "stream_options": {{"include_usage": true}}}}"#
    ));
    assert!(
        out.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"),
        "{out}"
    );
    let events: Vec<&str> = out
        .split("\n\n")
        .filter_map(|e| e.split("data: ").nth(1))
        .collect();
    assert_eq!(events.last(), Some(&"[DONE]"), "{out}");
    let streamed: String = (events.iter())
        .filter_map(|e| e.split(r#""delta":{"content":""#).nth(1))
        .map(|c| c.split('"').next().unwrap())
        .collect();
    assert!(!streamed.is_empty(), "{out}");
    assert!(
        events[events.len() - 3].contains(r#""delta":{},"finish_reason":"length""#),
        "{out}"
    );
    let usage = r#""usage":{"prompt_tokens":70,"completion_tokens":3,"total_tokens":73,"prompt_tokens_details":{"cached_tokens":46}}"#;
    assert!(events[events.len() - 2].contains(usage), "{out}");
    let line = next_line();
    assert!(
        said(
            &line,
            2,
            "70 prompt tokens, 46 in the cache, read 24 new in a prefill"
        ),
        "{line}"
    );
    // The same request again reads only its last token, and the reply is
    // the same text.
    let out = post(&format!("{turn}}}"));
    let want = format!(r#""content":"{streamed}"}},"finish_reason":"length""#);
    assert!(out.contains(&want), "{out}");
    assert!(out.contains(r#""cached_tokens":69}"#), "{out}");

    let out = send("GET /v1/models", "");
    assert!(
        out.contains(r#""data":[{"id":"model","object":"model""#),
        "{out}"
    );
    for (head, body, want) in [
        (
            "POST /v1/chat/completions",
            format!(r#"{{"messages": [{ping}], "tools": [{{"type": "function"}}]}}"#),
            "HTTP/1.1 400 Bad Request\r\n",
        ),
        ("GET /v1/chat", String::new(), "HTTP/1.1 404 Not Found\r\n"),
    ] {
        let out = send(head, &body);
        assert!(out.starts_with(want), "{out}");
        assert!(out.contains(r#"{"error":{"message":"#), "{out}");
    }
    child.kill().unwrap();
    child.wait().unwrap();

    // A program with the params that a run trained, and the model it
    // started from, which knows the answer.
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let src = std::fs::read_to_string(path("export.frugl")).unwrap();
    let src = src
        .replace("\"model.safetensors\"", "\"model/model.safetensors\"")
        .replace("  optimizer", "  freeze    wte, *_w;\n  optimizer");
    std::fs::write(path("norms.frugl"), src).unwrap();
    let (prog, tk, small) = (
        path("norms.frugl"),
        path("tokenizer.json"),
        path("norms.safetensors"),
    );
    let load = ["--tokenizer", &tk, "--backend", "interp"];
    let train = ["train", &prog, "--f32", "--steps", "1", "--save", &small];
    let run = frugl(&[&train[..], &load].concat());
    assert!(run.status.success(), "{run:?}");
    let (mut child, port, _log) = server(&[&prog, "--load", &small, "--tokenizer", &tk]);
    let body = format!(r#"{{"messages": [{ping}]}}"#);
    let out = send_to(port, "POST /v1/chat/completions", &body);
    assert!(out.contains(r#""content":"pong"}"#), "{out}");
    child.kill().unwrap();
    child.wait().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Runs `tests/PACKAGE_client.py`, an app with the Python client `package`,
/// against `frugl serve`, for each of its parts "chat" and "tools".
/// `FRUGL_PYTHON` names a Python that has the package, as in CI. Without it
/// the test takes `python3` and passes with a note if that has none.
fn client_talks_to_serve(package: &str) {
    let named = std::env::var_os("FRUGL_PYTHON");
    let python = named.clone().unwrap_or("python3".into());
    let has = Command::new(&python)
        .args(["-c", &format!("import {package}")])
        .output();
    if !has.as_ref().is_ok_and(|out| out.status.success()) {
        assert!(
            named.is_none(),
            "{python:?} has no package {package}: {has:?}"
        );
        eprintln!("skipped: python3 has no package {package}");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-{package}-{}", std::process::id()));
    tiny_chat_model(&dir);
    let model = dir.join("model");
    // What Qwen3's template writes, by which frugl knows it.
    let qwen3 = [
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
        "\n</tools>\n\nFor each function call, return a json object with function name \
         and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n",
        "<|im_start|>",
        "<tool_call>\n{\"name\": \"",
        "\", \"arguments\": ",
        "}\n</tool_call>",
        "\n<tool_response>\n",
        "\n</tool_response>",
        "\n<think>\n",
        "\n</think>\n\n",
        "<think>\n\n</think>\n\n",
    ]
    .map(|text| format!("{{{{- {} }}}}", quote(text)))
    .concat();
    let qwen3 = format!("{{% if enable_thinking is false %}}last_query_index{qwen3}{{% endif %}}");
    let qwen3 = format!(r#"{{"chat_template": {}}}"#, quote(&qwen3));
    for part in ["chat", "tools"] {
        if part == "tools" {
            std::fs::write(model.join("tokenizer_config.json"), &qwen3).unwrap();
        }
        let (mut child, port, _log) = server(&[model.to_str().unwrap(), "--context", "2048"]);
        let tests = concat!(env!("CARGO_MANIFEST_DIR"), "/tests");
        let script = format!("{tests}/{package}_client.py");
        let run = Command::new(&python)
            .args([&script, &port.to_string(), part])
            .output();
        child.kill().unwrap();
        child.wait().unwrap();
        let run = run.unwrap();
        let err = String::from_utf8_lossy(&run.stderr);
        assert!(run.status.success(), "{part}: {err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// OpenAI's Python client gets what it asks of `frugl serve`: replies,
/// streams, JSON of a schema and tool calls.
#[test]
fn openai_client_talks_to_serve() {
    client_talks_to_serve("openai");
}

/// So does Anthropic's.
#[test]
fn anthropic_client_talks_to_serve() {
    client_talks_to_serve("anthropic");
}

/// `frugl serve` on a GPU too small for a mixture of experts keeps the
/// experts in the computer's memory and as many on the GPU as fit. The least
/// that a refusal names is what a layer picks at once.
#[cfg(target_os = "linux")]
#[test]
fn serve_keeps_experts_that_do_not_fit_in_host_memory() {
    if !have_cc() {
        return;
    }
    let (dir, vars) = fake_gpus("experts");
    let model = dir.join("model");
    std::fs::create_dir_all(&model).unwrap();
    let config = r#"{"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "decoder_sparse_step": 1, "head_dim": 16, "hidden_act": "silu", "hidden_size": 64,
        "intermediate_size": 64, "max_position_embeddings": 256, "mlp_only_layers": [],
        "moe_intermediate_size": 1024, "norm_topk_prob": true, "num_attention_heads": 4,
        "num_experts": 16, "num_experts_per_tok": 2, "num_hidden_layers": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_theta": 1000000,
        "tie_word_embeddings": false, "vocab_size": 259}"#;
    std::fs::write(model.join("config.json"), config).unwrap();
    std::fs::write(model.join("tokenizer.json"), chatml_tokenizer()).unwrap();
    let template = r#"{"chat_template": "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}"}"#;
    std::fs::write(model.join("tokenizer_config.json"), template).unwrap();
    // Without a tensor every param starts from its init.
    std::fs::write(model.join("model.safetensors"), b"\x02\0\0\0\0\0\0\0{}").unwrap();
    // What it says before it serves.
    let serve_on = |backend: &str, option: &str, size: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["serve", model.to_str().unwrap(), "--port", "0"])
            .args(["--backend", backend, "--weights", "q4", option, size])
            .args(["--rows", "2"])
            .envs(vars.clone())
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let log = std::io::BufReader::new(child.stderr.take().unwrap());
        let lines: Vec<String> = (std::io::BufRead::lines(log).map(Result::unwrap))
            .take_while(|l| !l.starts_with("serving "))
            .collect();
        child.kill().unwrap();
        child.wait().unwrap();
        lines.join("\n")
    };
    let serve = |option: &str, size: &str| serve_on("cuda", option, size);
    let whole = serve("--memory", "1GiB");
    assert!(whole.contains("fits in 1.00 GiB"), "{whole}");
    assert!(!whole.contains("experts"), "{whole}");
    // 64 experts of three matrices of 64 x 1024 take 6.75 MiB in q4.
    let some = serve("--memory", "8MiB");
    // The published command says the same on a GPU.
    let plan = |s: &str| s.lines().nth(1).unwrap().to_string();
    assert_eq!(plan(&some), plan(&serve("--budget", "8MiB")));
    let held = |s: &str| -> usize {
        let at = s.split(" of 64 experts ").next().unwrap();
        at.rsplit(' ').next().unwrap().parse().unwrap()
    };
    assert!((17..64).contains(&held(&some)), "{some}");
    assert!(some.contains("--rows has no effect"), "{some}");
    assert!(
        some.contains("while all wait in the computer's memory with 6.75 MiB")
            && some.contains("fits in 8.00 MiB"),
        "{some}"
    );
    let none = serve("--memory", "1MiB");
    assert!(
        none.contains("the model does not fit in 1.00 MiB"),
        "{none}"
    );
    assert_eq!(held(&none), 16, "{none}");
    // Without a GPU they stay on the disk, in a file that has them in q4.
    let on_disk = serve_on("c", "--budget", "8MiB");
    assert!((17..64).contains(&held(&on_disk)), "{on_disk}");
    assert!(
        on_disk.contains("while all stay on the disk with 6.75 MiB"),
        "{on_disk}"
    );
    assert!(
        on_disk.contains("no file has `gate_w` in q4. Get the model with"),
        "{on_disk}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The commands of frugl 0.5.15 with `--budget` keep their meaning: it is the
/// memory of the weights, the KV cache and the models, as `frugl plan` counts
/// them, and one call runs at a time without `--rows`.
#[test]
fn serve_keeps_the_budget_of_0_5_15() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-budget-{}", std::process::id()));
    tiny_chat_model(&dir);
    let model = dir.join("model");
    let config = model.join("config.json");
    let plain = std::fs::read_to_string(&config).unwrap();
    let long = plain.replacen('{', r#"{"max_position_embeddings": 32768,"#, 1);
    std::fs::write(&config, long).unwrap();
    let args = |extra: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.args(["serve", model.to_str().unwrap(), "--port", "0"]);
        c.args(extra);
        c
    };
    // The lines before the server starts.
    let start = |extra: &[&str]| {
        let mut child = args(extra)
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let log = std::io::BufReader::new(child.stderr.take().unwrap());
        let mut lines: Vec<String> = Vec::new();
        for line in std::io::BufRead::lines(log).map(Result::unwrap) {
            let serves = line.starts_with("serving ");
            lines.push(line);
            if serves {
                break;
            }
        }
        child.kill().unwrap();
        child.wait().unwrap();
        lines.join("\n")
    };
    let interp = ["--backend", "interp"];
    // As in docs/run-qwen.md and docs/newest-models.md, less the GPU.
    let out = start(&[&interp[..], &["--budget", "13GiB", "--context", "1024"]].concat());
    assert!(out.contains("fits in 13.00 GiB"), "{out}");
    assert!(out.contains("\nserving "), "{out}");
    let out = start(&[&interp[..], &["--budget", "13GiB"]].concat());
    assert!(out.starts_with("context: 8192 tokens, "), "{out}");
    let out = start(&[&interp[..], &["--budget", "4MiB"]].concat());
    assert!(out.starts_with("context: 768 tokens, "), "{out}");
    assert!(out.contains("fits in 4.00 MiB"), "{out}");
    if have_cc() {
        // The model with one row takes 2.38 MiB and each more takes 2.33.
        let small = ["--backend", "c", "--context", "512", "--budget", "8MiB"];
        let out = start(&small);
        assert!(!out.contains("calls at once"), "{out}");
        let out = start(&[&small[..], &["--rows", "8"]].concat());
        assert!(out.contains("2 calls at once "), "{out}");
    }
    let run = args(&["--budget", "4MiB", "--memory", "1GB"]).output();
    let out = String::from_utf8(run.unwrap().stderr).unwrap();
    assert!(out.contains("give one of them"), "{out}");
    let run = args(&["--budget", "4MiB", "--context", "4096"]).output();
    let out = String::from_utf8(run.unwrap().stderr).unwrap();
    assert!(out.contains("does not fit in 4.00 MiB: "), "{out}");
    assert!(out.contains("\n  with --context 512 it fits\n"), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

// Slow: it trains a small model and then answers 96 requests.
/// A server that prints how much memory it takes stays inside that while many
/// clients send long prompts, tools and schemas, some of them made to take as
/// much memory as they can, to each of its APIs.
#[cfg(target_os = "linux")]
#[test]
fn serve_stays_in_the_memory_that_it_printed() {
    use std::io::{BufRead, BufReader, Read, Write};
    if !have_cc() {
        eprintln!("skipped, needs `cc`");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-memory-{}", std::process::id()));
    tiny_chat_model(&dir);
    // One that writes tools.
    let template = include_str!("../../frugl-train/tests/chat_templates/Qwen3-0.6B.jinja");
    let template = Json::Obj(vec![("chat_template".into(), Json::Str(template.into()))]);
    std::fs::write(dir.join("model/tokenizer_config.json"), template.tojson()).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["serve", dir.join("model").to_str().unwrap(), "--port", "0"])
        .args(["--backend", "c", "--context", "2048", "--rows", "4"])
        .args(["--memory", "1GiB"])
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut log = BufReader::new(child.stderr.take().unwrap()).lines();
    let (mut plan, mut port) = (0.0, 0);
    while port == 0 {
        let line = log.next().expect("frugl serve ended").unwrap();
        if line.starts_with("memory plan: ") {
            let all = line.split(" MiB in all").next().unwrap();
            plan = all.rsplit(' ').next().unwrap().parse().unwrap();
        }
        if let Some(rest) = line.split("http://127.0.0.1:").nth(1) {
            port = rest.split('/').next().unwrap().parse().unwrap();
        }
    }
    std::thread::spawn(move || log.count());
    let post = |path: &str, body: &str| {
        let mut conn = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        let len = body.len();
        let head = format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}");
        // One that is refused early may close before it has read all.
        let _ = write!(conn, "{head}\r\nContent-Length: {len}\r\n\r\n{body}");
        let mut out = Vec::new();
        let _ = conn.read_to_end(&mut out);
        String::from_utf8_lossy(&out).into_owned()
    };
    // Every other letter, so that each place in the text has many steps.
    let odd: String = ('0'..='z')
        .step_by(2)
        .filter(char::is_ascii_alphanumeric)
        .collect();
    let large = |i: usize| {
        format!(
            r#"{{"type": "object", "properties": {{"n{i}": {{"type": "string", "pattern": "^([{odd}]{{4000}}){{5}}$"}}}}, "required": ["n{i}"]}}"#
        )
    };
    let small = r#"{"type": "object", "properties": {"path": {"type": "string", "maxLength": 400}, "lines": {"type": "array", "maxItems": 30, "items": {"type": "integer"}}}, "required": ["path"]}"#;
    // Fills most of the context.
    let long = "ping ".repeat(80);
    let ask = |i: usize| {
        let stream = i.is_multiple_of(3);
        let schema = if i.is_multiple_of(4) {
            large(i)
        } else {
            small.into()
        };
        let tools = |tool: &dyn Fn(usize) -> String| {
            (0..if i.is_multiple_of(4) { 1 } else { 4 })
                .map(tool)
                .collect::<Vec<_>>()
                .join(", ")
        };
        match i % 5 {
            0 | 1 => {
                let tools = tools(&|k| {
                    format!(r#"{{"type": "function", "name": "t{k}", "parameters": {schema}}}"#)
                });
                let body = format!(
                    r#"{{"input": "{long}", "stream": {stream}, "max_output_tokens": 40, "tool_choice": "required", "tools": [{tools}]}}"#
                );
                post("/v1/responses", &body)
            }
            2 => {
                let tools = tools(&|k| format!(r#"{{"name": "t{k}", "input_schema": {schema}}}"#));
                let body = format!(
                    r#"{{"messages": [{{"role": "user", "content": "{long}"}}], "stream": {stream}, "max_tokens": 40, "tools": [{tools}]}}"#
                );
                post("/v1/messages", &body)
            }
            3 => {
                let body = format!(
                    r#"{{"messages": [{{"role": "user", "content": "{long}"}}], "stream": {stream}, "max_tokens": 40, "response_format": {{"type": "json_schema", "json_schema": {{"name": "a", "strict": true, "schema": {schema}}}}}}}"#
                );
                post("/v1/chat/completions", &body)
            }
            // Nearly as long as a body can be, for an error that names what is
            // odd in it and for one that is longer than the context.
            _ if i.is_multiple_of(2) => {
                let odd = "\u{7f}".repeat(9_800_000);
                post(
                    "/v1/messages",
                    &format!(
                        r#"{{"messages": [{{"role": "user", "content": "a"}}], "max_tokens": 1, "tools": [{{"type": "{odd}"}}]}}"#
                    ),
                )
            }
            _ => {
                let body = "a ".repeat(4_900_000);
                post("/v1/responses", &format!(r#"{{"input": "{body}"}}"#))
            }
        }
    };
    let ask = &ask;
    let status = std::thread::scope(|s| {
        let clients: Vec<_> = (0..32)
            .map(|k| s.spawn(move || (0..3).map(|j| ask(32 * j + k)).collect::<Vec<_>>()))
            .collect();
        let all = clients.into_iter().flat_map(|c| c.join().unwrap());
        all.inspect(|out| assert!(out.len() < 100_000, "{} bytes", out.len()))
            .map(|out| out.get(9..12).unwrap_or(&out).to_string())
            .collect::<Vec<_>>()
    });
    let count = |code: &str| status.iter().filter(|s| *s == code).count();
    let status_file = std::fs::read_to_string(format!("/proc/{}/status", child.id())).unwrap();
    let after = post("/v1/responses", r#"{"input": "ping", "temperature": 0}"#);
    child.kill().unwrap();
    child.wait().unwrap();
    let peak = status_file
        .lines()
        .find(|l| l.starts_with("VmHWM"))
        .unwrap();
    let peak: f64 = peak.split_whitespace().nth(1).unwrap().parse().unwrap();
    let peak = peak / 1024.0;
    eprintln!(
        "{peak} MiB of {plan}, {} answered of {status:?}",
        count("200")
    );
    assert!(after.starts_with("HTTP/1.1 200 OK"), "{after}");
    assert!(count("200") >= 60, "{status:?}");
    assert!(
        count("200") + count("400") + count("413") + count("503") == 96,
        "{status:?}"
    );
    assert!(peak <= plan, "{peak} MiB of the {plan} that it printed");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Without `--context`, `frugl serve` picks one that fits the model and the
/// memory. A context that the user set is refused if it does not fit.
#[test]
fn serve_picks_a_context_that_fits() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    let dir = std::env::temp_dir().join(format!("frugl-cli-fit-{}", std::process::id()));
    tiny_chat_model(&dir);
    let model = dir.join("model");
    let config = model.join("config.json");
    let plain = std::fs::read_to_string(&config).unwrap();
    let long = plain.replacen('{', r#"{"max_position_embeddings": 32768,"#, 1);
    let args = |extra: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.args(["serve", model.to_str().unwrap(), "--port", "0"]);
        c.args(["--backend", "interp"]).args(extra);
        c
    };
    // The lines before the server starts.
    let start = |extra: &[&str]| {
        let mut child = args(extra).stderr(Stdio::piped()).spawn().unwrap();
        let log = BufReader::new(child.stderr.take().unwrap()).lines();
        let lines: Vec<String> = (log.map(Result::unwrap))
            .take_while(|l| !l.starts_with("serving "))
            .collect();
        child.kill().unwrap();
        child.wait().unwrap();
        lines.join("\n")
    };
    let refuse = |extra: &[&str]| {
        let run = args(extra).output().unwrap();
        assert!(!run.status.success(), "{run:?}");
        String::from_utf8(run.stderr).unwrap()
    };
    let out = start(&["--memory", "1GiB"]);
    let want = "context: 1024 tokens, the default when config.json does not say the longest";
    assert!(out.starts_with(want), "{out}");

    std::fs::write(&config, long).unwrap();
    let out = start(&["--memory", "1GiB"]);
    let want = "context: 8192 tokens, though the model takes up to 32768";
    assert!(out.starts_with(want), "{out}");
    assert!(
        out.contains("for 8192 tokens, working memory ") && out.contains(" to read 256 tokens"),
        "{out}"
    );
    let out = start(&["--memory", "159MiB"]);
    let want = "context: 768 tokens, to fit in memory. --context T sets it\nmemory plan: ";
    assert!(out.starts_with(want), "{out}");
    let out = start(&["--memory", "159MiB", "--context", "512"]);
    assert!(out.starts_with("memory plan: "), "{out}");
    // More rows take more memory, so no backend has them without --rows.
    let help = String::from_utf8(frugl(&["help", "serve"]).stdout).unwrap();
    let rows = help.split("  --rows N ").nth(1).unwrap();
    let rows = rows.split("\n  --").next().unwrap();
    let rows: Vec<&str> = rows.split_whitespace().collect();
    assert!(rows.join(" ").contains("(default: 1,"), "{rows:?}");
    if have_cc() {
        let out = start(&["--context", "64", "--backend", "c"]);
        assert!(!out.contains("calls at once"), "{out}");
    }
    // Only a backend that runs rows says what they take.
    let out = start(&["--rows", "8"]);
    assert!(!out.contains("calls at once"), "{out}");
    if have_cc() {
        let out = start(&["--rows", "8", "--context", "64", "--backend", "c"]);
        assert!(out.contains(", 8 calls at once "), "{out}");
        // The model takes 2.38 MiB and the server 153.82 MiB with one row. Each
        // more takes 2.33 MiB and 4 MiB for the schema of its reply.
        let of_8 = ["--rows", "8", "--context", "512", "--backend", "c"];
        let out = start(&[&of_8[..], &["--memory", "166MiB"]].concat());
        assert!(out.contains(", 2 calls at once "), "{out}");
        // With --memory it picks the calls too, as many as fit up to 8.
        let picks = |memory| start(&["--context", "512", "--backend", "c", "--memory", memory]);
        let out = picks("166MiB");
        assert!(out.contains(", 2 calls at once "), "{out}");
        let out = picks("1GB");
        assert!(out.contains(", 8 calls at once "), "{out}");
    }

    let out = refuse(&["--memory", "159MiB", "--context", "4096"]);
    assert!(out.contains("does not fit in 159.00 MiB: "), "{out}");
    assert!(out.contains("\n  with --context 512 it fits\n"), "{out}");
    let out = refuse(&["--memory", "146MiB"]);
    let want = "does not fit in 146.00 MiB even with a context of 256 tokens: ";
    assert!(out.contains(want), "{out}");
    assert!(out.contains("\n  with --weights q4 it is "), "{out}");
    // Nothing that is set already is suggested, nor what does not help.
    let out = refuse(&["--memory", "146MiB", "--weights", "q4"]);
    assert!(out.contains(want) && !out.contains("--"), "{out}");
    let out = refuse(&["--memory", "146MiB", "--weights", "q4", "--context", "512"]);
    assert!(!out.contains("--"), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Where no Ollama answers, so that a test gives no model to that of the
/// person who runs it.
const NO_OLLAMA: &str = "127.0.0.1:1";

/// `export --ollama` gives the model to an Ollama that runs and has none of that
/// name. The line that comes next is the last one to type.
#[cfg(unix)]
#[test]
fn export_gives_the_model_to_ollama() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-create-{}", std::process::id()));
    tiny_chat_model(&dir);
    std::fs::remove_file(dir.join("val.jsonl")).unwrap();
    let list = r#"[ "$1" = list ] && printf 'NAME ID\nTaken:latest 1\n' && exit
echo "$@" >> "$0.log"
[ "$2" != bad ] || { echo "Error: no space left" >&2; exit 1; }"#;
    fake_program(&dir.join("bin"), "ollama", list);
    let export = &|name: &str| {
        let run = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .current_dir(&dir)
            .args(["export", "export.frugl", "--load", "tiny.ck", "--ollama"])
            .args(["-o", &format!("{name}.gguf")])
            .env("PATH", path_with(&dir.join("bin")))
            .output()
            .unwrap();
        assert!(run.status.success(), "{run:?}");
        let [out, err] = [run.stdout, run.stderr].map(|t| String::from_utf8(t).unwrap());
        (out.lines().last().unwrap().to_string(), err)
    };
    let [good, taken, bad] = std::thread::scope(|s| {
        let runs = ["good", "taken", "bad"].map(|name| s.spawn(move || export(name)));
        runs.map(|run| run.join().unwrap())
    });
    assert_eq!(good.0, "talk to it: ollama run good");
    for (name, free, note, (line, err)) in [
        (
            "taken",
            "taken-2",
            "note: Ollama has a model taken already, which stays as it is\n",
            taken,
        ),
        (
            "bad",
            "bad",
            "note: Ollama did not get the model bad: Error: no space left\n",
            bad,
        ),
    ] {
        let want = format!("load it in Ollama: ollama create {free} -f {name}.Modelfile");
        assert_eq!(line, want);
        assert!(err.contains(note), "{err}");
    }
    let log = std::fs::read_to_string(dir.join("bin/ollama.log")).unwrap();
    let mut log: Vec<_> = log.lines().collect();
    log.sort();
    assert_eq!(
        log,
        [
            "create bad -f bad.Modelfile",
            "create good -f good.Modelfile"
        ]
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--ollama` writes the GGUF file and its Modelfile and says how to load
/// them. The Modelfile has all tokens that end a reply in `frugl chat`.
#[test]
fn export_writes_a_model_for_ollama() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-ollama-{}", std::process::id()));
    tiny_chat_model(&dir);
    let export = |more: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_frugl"))
            .current_dir(&dir)
            .args(["export", "export.frugl", "--load", "tiny.ck", "--ollama"])
            .args(more)
            .env("OLLAMA_HOST", NO_OLLAMA)
            .output()
            .unwrap()
    };
    let quote = if cfg!(windows) { "'" } else { "" };
    // A link at the name that frugl picks gives way to the file.
    std::fs::write(dir.join("aside"), "other").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink("aside", dir.join("Tiny-0.1.Modelfile")).unwrap();
    let other = || std::fs::read_to_string(dir.join("aside")).unwrap();
    let run = export(&["-o", "Tiny-0.1.gguf"]);
    assert_eq!(other(), "other");
    assert!(run.status.success(), "{run:?}");
    assert_eq!(
        String::from_utf8(run.stdout).unwrap(),
        format!(
            "wrote Tiny-0.1.gguf\nwrote Tiny-0.1.Modelfile\n\
             load it in Ollama: ollama create tiny-0.1 -f {quote}Tiny-0.1.Modelfile{quote}\n\
             Tiny-0.1.gguf has 2 of 2 questions of val.jsonl right, the trained model 2\n"
        )
    );
    assert!(
        std::fs::read(dir.join("Tiny-0.1.gguf"))
            .unwrap()
            .starts_with(b"GGUF")
    );
    let text = std::fs::read_to_string(dir.join("Tiny-0.1.Modelfile")).unwrap();
    assert!(
        text.starts_with("FROM ./Tiny-0.1.gguf\nTEMPLATE \"\"\""),
        "{text}"
    );
    let stops: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("PARAMETER stop "))
        .collect();
    assert_eq!(
        stops,
        [r#""""<|endoftext|>""""#, r#""""<|im_end|>""""#],
        "{text}"
    );
    // The Modelfile goes where the user says, also through a link.
    #[cfg(unix)]
    std::os::unix::fs::symlink("aside", dir.join("b")).unwrap();
    let run = export(&["-o", "a.gguf", "--modelfile", "b", "--system", "Hi."]);
    let out = String::from_utf8(run.stdout).unwrap();
    let load = format!("load it in Ollama: ollama create a -f {quote}b{quote}\n");
    assert!(out.contains(&load), "{out}");
    let text = std::fs::read_to_string(dir.join("b")).unwrap();
    assert!(text.contains("\nSYSTEM \"\"\"Hi.\"\"\"\n"), "{text}");
    #[cfg(unix)]
    assert_eq!(other(), text);
    // A program of `frugl new --job` has its instruction next to it.
    std::fs::copy(dir.join("export.frugl"), dir.join("job.frugl")).unwrap();
    std::fs::write(dir.join("system.txt"), "Sort it.").unwrap();
    let job = || {
        Command::new(env!("CARGO_BIN_EXE_frugl"))
            .current_dir(&dir)
            .args(["export", "job.frugl", "--load", "tiny.ck", "--ollama"])
            .args(["-o", "job.gguf"])
            .env("OLLAMA_HOST", NO_OLLAMA)
            .output()
            .unwrap()
    };
    let run = job();
    assert!(run.status.success(), "{run:?}");
    let text = std::fs::read_to_string(dir.join("job.Modelfile")).unwrap();
    assert!(text.contains("\nSYSTEM \"\"\"Sort it.\"\"\"\n"), "{text}");
    // It is a file of the job and not a link to one from elsewhere.
    #[cfg(unix)]
    {
        let away = std::env::temp_dir().join(format!("frugl-cli-words-{}", std::process::id()));
        std::fs::write(&away, "Mine.").unwrap();
        std::fs::remove_file(dir.join("job.Modelfile")).unwrap();
        std::fs::remove_file(dir.join("system.txt")).unwrap();
        std::os::unix::fs::symlink(&away, dir.join("system.txt")).unwrap();
        let run = job();
        let err = String::from_utf8(run.stderr).unwrap();
        assert!(err.contains("system.txt is a link to "), "{err}");
        assert!(!dir.join("job.Modelfile").exists());
        std::fs::remove_file(dir.join("system.txt")).unwrap();
        std::fs::write(dir.join("system.txt"), "Sort it.").unwrap();
        std::fs::remove_file(&away).unwrap();
    }
    // A line that cannot be asked leaves the others.
    let val = dir.join("val.jsonl");
    let long = format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}},{{"role":"assistant","content":"a"}}]}}"#,
        "a".repeat(99)
    );
    let empty = long
        .replace(&"a".repeat(99), "a")
        .replace(r#""content":"a"}]"#, r#""content":" "}]"#);
    std::fs::write(&val, format!("{long}\n{PING_CHATS}{empty}\n")).unwrap();
    let run = export(&["-o", "s.gguf"]);
    let out = String::from_utf8(run.stdout).unwrap();
    assert!(
        out.ends_with(
            "s.gguf has 2 of 2 questions of val.jsonl right, the trained model 2\n\
             Left out 2 questions of val.jsonl that have no answer to compare or do not fit in \
             the 64 tokens that the program reads\n"
        ),
        "{out}"
    );
    // When the time is up it counts the replies that are there.
    std::fs::write(&val, PING_CHATS.repeat(20)).unwrap();
    let many = |name: &str| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.current_dir(&dir);
        c.args(["export", "export.frugl", "--load", "tiny.ck", "--ollama"]);
        c.args(["-o", name]).env("OLLAMA_HOST", NO_OLLAMA);
        c
    };
    let mut run = many("u.gguf");
    let run = run.env("FRUGL_ASK_SECONDS", "0").output().unwrap();
    let out = String::from_utf8(run.stdout).unwrap();
    assert!(out.contains(" of 16 questions of val.jsonl right"), "{out}");
    let rest = "\nThe time was up before the other 24 questions\n";
    assert!(run.status.success() && out.contains(rest), "{out}");
    // Ctrl-C leaves out only the score.
    #[cfg(unix)]
    {
        use std::io::BufRead;
        let mut run = many("v.gguf");
        // The models that write replies are not in the cache yet and their
        // compiler does not come to an end.
        run.env("XDG_CACHE_HOME", dir.join("empty"));
        let compiler = pipe(&dir.join("compiler"));
        let hangs = format!(
            "case \"$*\" in *-fPIC*) (sleep 60; echo late) > '{}';; esac\n\
             exec /usr/bin/cc \"$@\"",
            compiler.display()
        );
        fake_program(&dir.join("bin"), "cc", &hangs);
        run.env("PATH", path_with(&dir.join("bin")));
        run.stdout(std::process::Stdio::piped());
        run.stderr(std::process::Stdio::piped());
        let mut run = run.spawn().unwrap();
        let err = std::io::BufReader::new(run.stderr.take().unwrap());
        let mut lines = err.lines().map(Result::unwrap);
        assert!(lines.any(|l| l.starts_with("asking the trained model")));
        // It opens as soon as the compiler starts.
        let (opened, open) = std::sync::mpsc::channel();
        std::thread::spawn(move || opened.send(std::fs::File::open(&compiler).unwrap()));
        let compiler = loop {
            match open.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(pipe) => break pipe,
                Err(_) => assert!(run.try_wait().unwrap().is_none(), "no compiler started"),
            }
        };
        let pid = run.id().to_string();
        let kill = Command::new("kill").args(["-INT", &pid]).status();
        assert!(kill.unwrap().success());
        let run = run.wait_with_output().unwrap();
        let out = String::from_utf8(run.stdout).unwrap();
        assert!(run.status.success(), "{:?} {out}", run.status);
        assert!(out.ends_with(" -f v.Modelfile\n"), "{out}");
        // The compiler ends too. One that was left says so after a minute.
        assert_eq!(std::io::read_to_string(compiler).unwrap(), "");
        assert!(dir.join("v.gguf").exists());
    }
    // Without questions the file is there and has no score.
    std::fs::remove_file(&val).unwrap();
    let run = export(&["-o", "t.gguf"]);
    assert!(
        run.status.success() && dir.join("t.gguf").exists(),
        "{run:?}"
    );
    let e = String::from_utf8(run.stderr).unwrap();
    assert!(
        e.contains("note: the file has no score: val.jsonl: "),
        "{e}"
    );
    // Its folder is made too.
    let run = export(&["-o", "a.gguf", "--modelfile", "new/b"]);
    assert!(
        run.status.success() && dir.join("new/b").is_file(),
        "{run:?}"
    );
    // No file that it reads or writes takes the place of another.
    let ck = std::fs::read(dir.join("tiny.ck")).unwrap();
    std::fs::write(dir.join("model.safetensors"), "weights").unwrap();
    for (args, want) in [
        (
            ["-o", "d.gguf", "--modelfile", "./d.gguf"],
            "error: --modelfile and -o name the same file\n",
        ),
        (
            ["-o", "tiny.ck", "--modelfile", "m"],
            "error: -o tiny.ck would replace a file that this command reads, so name \
             another file\n",
        ),
        (
            ["-o", "train.jsonl", "--modelfile", "m"],
            "error: train.jsonl holds the data of the program, so save to another file\n",
        ),
        (
            ["-o", "d.gguf", "--modelfile", "train.jsonl"],
            "error: train.jsonl holds the data of the program, so save to another file\n",
        ),
        (
            ["-o", "tokenizer.json", "--modelfile", "m"],
            "error: -o tokenizer.json would replace a file that this command reads, so name \
             another file\n",
        ),
    ] {
        let run = export(&args);
        assert_eq!(String::from_utf8(run.stderr).unwrap(), want);
    }
    let refused = |out: &str| {
        let run = export(&["-o", "d.gguf", "--modelfile", out]);
        let want = format!(
            "error: --modelfile {out} would replace a file that this command reads, so name \
             another file\n"
        );
        assert_eq!(String::from_utf8(run.stderr).unwrap(), want);
    };
    for out in [
        "model.safetensors",
        "x/../model.safetensors",
        "config.json",
        "tokenizer.json",
    ] {
        refused(out);
    }
    #[cfg(unix)]
    {
        // Another name of the model is the model too. The other name of any
        // other file keeps what it holds.
        std::fs::hard_link(dir.join("model.safetensors"), dir.join("hard")).unwrap();
        refused("hard");
        std::fs::write(dir.join("notes"), "notes").unwrap();
        std::fs::hard_link(dir.join("notes"), dir.join("other")).unwrap();
        let run = export(&["-o", "a.gguf", "--modelfile", "other"]);
        assert!(run.status.success(), "{run:?}");
        assert_eq!(std::fs::read(dir.join("notes")).unwrap(), b"notes");
        std::os::unix::fs::symlink("d.gguf", dir.join("link")).unwrap();
        let run = export(&["-o", "d.gguf", "--modelfile", "link"]);
        let want = "error: --modelfile and -o name the same file\n";
        assert_eq!(String::from_utf8(run.stderr).unwrap(), want);
    }
    assert_eq!(std::fs::read(dir.join("tiny.ck")).unwrap(), ck);
    let after = std::fs::read(dir.join("model.safetensors")).unwrap();
    assert!(after == b"weights" && !dir.join("d.gguf").exists());
    // Nor do the program and the weights that an index names.
    let program = std::fs::read_to_string(dir.join("export.frugl")).unwrap();
    let index = r#"{"weight_map": {"w": "part-1.safetensors"}}"#;
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    std::fs::write(dir.join("part-1.safetensors"), "weights").unwrap();
    let split = program.replace("model.safetensors", "model.safetensors.index.json");
    assert_ne!(split, program);
    std::fs::write(dir.join("export.frugl"), &split).unwrap();
    refused("export.frugl");
    refused("part-1.safetensors");
    assert_eq!(
        std::fs::read(dir.join("part-1.safetensors")).unwrap(),
        b"weights"
    );
    let run = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .current_dir(&dir)
        .args([
            "export",
            "export.frugl",
            "--load",
            "tiny.ck",
            "-o",
            "e.gguf",
        ])
        .output()
        .unwrap();
    let e = String::from_utf8(run.stderr).unwrap();
    assert!(
        e.contains("Add --gguf or give e.gguf another ending"),
        "{e}"
    );
    let run = export(&["-o", "c.gguf", "--hf-gpt2"]);
    assert_eq!(
        String::from_utf8(run.stderr).unwrap(),
        "error: --ollama does not go with --hf-gpt2\n"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl export --gguf` writes the tiny chat model as a GGUF file with
/// the tokenizer and chat template of the model it starts from, and
/// refuses a program whose params are not that model's.
#[test]
fn export_writes_a_gguf_file() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-gguf-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (gguf, ck) = (path("tiny.gguf"), path("tiny.ck"));
    let export = |prog: &str, more: &[&str]| {
        let args = [
            &["export", prog, "--load", &ck, "-o", &gguf, "--gguf"][..],
            more,
        ]
        .concat();
        frugl(&args)
    };
    let run = export(&path("export.frugl"), &[]);
    assert!(run.status.success(), "{run:?}");
    assert_eq!(
        String::from_utf8(run.stdout).unwrap(),
        format!("wrote {gguf}\n")
    );
    let b = std::fs::read(&gguf).unwrap();
    assert_eq!(&b[..8], b"GGUF\x03\0\0\0");
    // The embedding, 9 tensors in each of 2 layers and the final norm.
    assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), 20);
    let has = |text: &str| b.windows(text.len()).any(|w| w == text.as_bytes());
    for text in [
        "llama.block_count",
        "tokenizer.ggml.pre",
        "gpt-2",
        "<|im_start|>",
        "Be brief.",
        "blk.1.ffn_down.weight",
    ] {
        assert!(has(text), "{text}");
    }
    let err = |run: Output| {
        assert_eq!(run.status.code(), Some(1), "{run:?}");
        String::from_utf8(run.stderr).unwrap()
    };
    // With a Modelfile next to it or in another folder.
    let modelfile = path("Modelfile");
    let run = export(
        &path("export.frugl"),
        &[
            "--modelfile",
            &modelfile,
            "--system",
            "Say \"hi\"\nand stop.",
        ],
    );
    assert!(run.status.success(), "{run:?}");
    let text = std::fs::read_to_string(&modelfile).unwrap();
    assert!(
        text.starts_with("FROM ./tiny.gguf\nTEMPLATE \"\"\""),
        "{text}"
    );
    assert!(text.contains("\nPARSER passthrough\n"), "{text}");
    assert!(
        text.contains("\nSYSTEM \"\"\"Say \"hi\"\nand stop.\"\"\"\n"),
        "{text}"
    );
    let modelfile = path("model/Modelfile");
    let run = export(&path("export.frugl"), &["--modelfile", &modelfile]);
    assert!(run.status.success(), "{run:?}");
    let text = std::fs::read_to_string(&modelfile).unwrap();
    let from = std::path::absolute(&dir).unwrap().join("tiny.gguf");
    assert!(
        text.starts_with(&format!("FROM {}\n", from.display())),
        "{text}"
    );
    assert!(!text.contains("\nSYSTEM "), "{text}");
    // A text that a Modelfile cannot hold stops it before the model is
    // written.
    std::fs::remove_file(&gguf).unwrap();
    let e = err(export(
        &path("export.frugl"),
        &["--modelfile", &modelfile, "--system", "\"\"\""],
    ));
    assert!(e.contains("three quotes in a row"), "{e}");
    assert!(!Path::new(&gguf).exists());
    // The program that trains has no `from`.
    let e = err(export(&path("tiny.frugl"), &[]));
    assert!(
        e.starts_with("error: --gguf writes the model of `model ... from FILE`"),
        "{e}"
    );
    let e = err(export(&path("export.frugl"), &["--hf-gpt2"]));
    assert_eq!(e, "error: --gguf does not go with --hf-gpt2\n");
    // The number that llama.cpp has for the weights of a file.
    for (weights, want) in [("bf16", 32), ("q8", 7)] {
        let run = export(&path("export.frugl"), &["--weights", weights]);
        assert!(run.status.success(), "{run:?}");
        let (file, key) = (std::fs::read(&gguf).unwrap(), b"general.file_type");
        let at = file.windows(key.len()).position(|w| w == key).unwrap();
        // After the type of the value.
        assert_eq!(file[at + key.len() + 4], want, "{weights}");
    }
    let e = err(export(&path("export.frugl"), &["--weights", "f32"]));
    assert_eq!(
        e,
        "error: a GGUF file needs --weights bf16, f16, q8 or q4\n"
    );
    let safetensors = |more: &[&str]| {
        let (prog, out) = (path("export.frugl"), path("x.safetensors"));
        err(frugl(
            &[&["export", &prog, "--load", &ck, "-o", &out], more].concat(),
        ))
    };
    assert_eq!(
        safetensors(&["--weights", "bf16"]),
        "error: --weights goes with --merge-lora, --gguf or --ollama\n"
    );
    assert_eq!(
        safetensors(&["--merge-lora", "--weights", "q4"]),
        "error: --merge-lora needs --weights f32 or bf16, or --gguf for a file with other \
         weights\n"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl chat` and `frugl serve` need no internet for a model that is on
/// this computer. They never start `curl`, which does all of frugl's
/// downloads. The README and the web pages say so.
#[cfg(unix)]
#[test]
fn a_downloaded_model_needs_no_internet() {
    use std::io::{BufRead, Read, Write};
    use std::process::Stdio;
    let dir = std::env::temp_dir().join(format!("frugl-cli-offline-{}", std::process::id()));
    tiny_chat_model(&dir);
    let cache = dir.join("cache");
    let model = cache.join("frugl/hf/some/model");
    std::fs::create_dir_all(model.parent().unwrap()).unwrap();
    std::fs::rename(dir.join("model"), &model).unwrap();
    fake_program(&dir.join("bin"), "curl", r#"echo "$@" >> "$0.log"; exit 6"#);
    let start = |command: &str, id: &str, extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args([command, id, "--backend", "interp", "--temperature", "0"])
            .args(extra)
            .env("PATH", path_with(&dir.join("bin")))
            .env("XDG_CACHE_HOME", &cache)
            .env("HF_ENDPOINT", "http://127.0.0.1:9")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    };

    let mut chat = start("chat", "some/model", &[]);
    chat.stdin.take().unwrap().write_all(b"ping\n").unwrap();
    let out = chat.wait_with_output().unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), "pong");

    let mut serve = start("serve", "some/model", &["--context", "256", "--port", "0"]);
    let mut log = std::io::BufReader::new(serve.stderr.take().unwrap()).lines();
    let port: u16 = loop {
        let line = log.next().expect("frugl serve ended").unwrap();
        if let Some(rest) = line.split("http://127.0.0.1:").nth(1) {
            break rest.split('/').next().unwrap().parse().unwrap();
        }
    };
    let body = r#"{"messages": [{"role": "user", "content": "ping"}]}"#;
    let mut conn = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        conn,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut answer = String::new();
    conn.read_to_string(&mut answer).unwrap();
    serve.kill().unwrap();
    serve.wait().unwrap();
    assert!(answer.contains(r#""content":"pong""#), "{answer}");

    // The fake curl does catch a download: a model that is not here needs one.
    let curl = dir.join("bin/curl.log");
    assert!(!curl.exists());
    let out = start("chat", "some/other", &[]).wait_with_output().unwrap();
    assert!(!out.status.success(), "{out:?}");
    assert!(curl.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Whether llama.cpp's server is on the PATH. Says so if it is not.
fn has_llama_cpp() -> bool {
    let run = Command::new("llama-server").arg("--version").output();
    if run.is_err() {
        eprintln!("skipping: no llama-server on the PATH");
    }
    run.is_ok()
}

/// `--check` says what it needs before the file is written. With llama.cpp
/// on the PATH, which CI does not have, it also compares the replies.
#[test]
fn export_checks_a_gguf_file_in_llama_cpp() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-gguf-check-{}", std::process::id()));
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "max_position_embeddings": 128, "tie_word_embeddings": true, "vocab_size": 259,
        "hidden_act": "silu"}"#;
    tiny_chat_model_of(&dir, config);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    // Room for a prompt and a whole reply.
    let src = std::fs::read_to_string(path("export.frugl")).unwrap();
    assert!(src.contains("const T = 64;") || src.contains(" T = 64;"));
    std::fs::write(path("export.frugl"), src.replace("T = 64;", "T = 128;")).unwrap();
    let (prog, ck, gguf) = (path("export.frugl"), path("tiny.ck"), path("tiny.gguf"));
    let export = |search: Option<&str>, more: &[&str]| {
        let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"));
        run.args(["export", &prog, "--load", &ck, "-o", &gguf])
            .args(more)
            .env("OLLAMA_HOST", NO_OLLAMA);
        if let Some(search) = search {
            run.env("PATH", search);
        }
        run.output().unwrap()
    };
    let err = |run: Output| {
        assert_eq!(run.status.code(), Some(1), "{run:?}");
        assert!(!Path::new(&gguf).exists());
        String::from_utf8(run.stderr).unwrap()
    };
    assert_eq!(
        err(export(None, &["--check"])),
        "error: --check goes with --gguf\n"
    );
    let e = err(export(Some(""), &["--gguf", "--check"]));
    assert!(e.contains("cannot start its `llama-server`"), "{e}");
    let prompts = path("prompts.jsonl");
    // A reply to the last one would not fit.
    let long = "x".repeat(60);
    let lines =
        format!("{{\"prompt\": \"ping\"}}\n{{\"prompt\": \"hi\"}}\n{{\"prompt\": \"{long}\"}}\n");
    std::fs::write(&prompts, lines).unwrap();
    let left_out = |run: &Output| {
        let note = String::from_utf8_lossy(&run.stderr);
        assert!(note.contains("leaves out 1 prompts without room"), "{note}");
    };
    #[cfg(unix)]
    {
        fake_program(&dir.join("bin"), "llama-server", "exit 1");
        let bin = path_with(&dir.join("bin"));
        left_out(&export(Some(&bin), &["--gguf", "--check", &prompts]));
        // The check comes before the score, which takes longer.
        let run = export(Some(&bin), &["--ollama", "--check", &prompts]);
        let note = String::from_utf8_lossy(&run.stderr);
        assert!(note.contains("checking 2 replies"), "{note}");
        assert!(!note.contains("asking the trained model"), "{note}");
    }
    if !has_llama_cpp() {
        std::fs::remove_dir_all(&dir).unwrap();
        return;
    }
    let run = export(None, &["--gguf", "--check", &prompts]);
    assert!(run.status.success(), "{run:?}");
    left_out(&run);
    let out = String::from_utf8(run.stdout).unwrap();
    assert_eq!(out, format!("wrote {gguf}\n2 of 2 replies match\n"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// llama.cpp gives the replies of frugl for a Gemma 3 whose sliding window is
/// shorter than the prompts and whose layer with full attention scales RoPE,
/// as the larger sizes do.
#[test]
fn export_checks_a_gemma_3_in_llama_cpp() {
    if !has_llama_cpp() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-gguf-gemma3-{}", std::process::id()));
    let config = r#"{"architectures": ["Gemma3ForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 16, "num_hidden_layers": 6, "query_pre_attn_scalar": 16,
        "sliding_window": 24, "max_position_embeddings": 128, "vocab_size": 259,
        "rope_scaling": {"rope_type": "linear", "factor": 8.0}}"#;
    tiny_chat_model_of(&dir, config);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let src = std::fs::read_to_string(path("export.frugl")).unwrap();
    std::fs::write(path("export.frugl"), src.replace("T = 64;", "T = 128;")).unwrap();
    let lines = ["ping", "hi", "what is 2 + 2?", "a b c d e f g h i j"]
        .map(|p| format!("{{\"prompt\": \"{p}\"}}\n"));
    std::fs::write(path("prompts.jsonl"), lines.concat()).unwrap();
    let run = frugl(&[
        "export",
        &path("export.frugl"),
        "--load",
        &path("tiny.ck"),
        "--gguf",
        "-o",
        &path("tiny.gguf"),
        "--check",
        &path("prompts.jsonl"),
    ]);
    assert!(run.status.success(), "{run:?}");
    let out = String::from_utf8(run.stdout).unwrap();
    assert!(out.contains(" of 4 replies match"), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The same for a Qwen 3.5 with two value heads for each key head, whose rows and
/// columns llama.cpp has in another order. Build 3aac6b71 of llama.cpp gives
/// wrong scores for matrices this small in Q8_0, also in a file of its own, and
/// right ones with `--no-repack`. So q8 is left to the tests of the writer.
#[test]
fn export_checks_a_qwen3_5_in_llama_cpp() {
    if !has_llama_cpp() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-gguf-qwen35-{}", std::process::id()));
    let config = r#"{"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text",
        "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 16, "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention",
            "full_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000,
            "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]},
        "max_position_embeddings": 128, "tie_word_embeddings": true, "vocab_size": 259}"#;
    tiny_chat_model_of(&dir, config);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let src = std::fs::read_to_string(path("export.frugl")).unwrap();
    std::fs::write(path("export.frugl"), src.replace("T = 64;", "T = 128;")).unwrap();
    let lines = ["ping", "hi", "what is 2 + 2?", "a b c d e f g h i j"]
        .map(|p| format!("{{\"prompt\": \"{p}\"}}\n"));
    std::fs::write(path("prompts.jsonl"), lines.concat()).unwrap();
    for weights in ["bf16", "q4"] {
        let (prog, ck, out) = (path("export.frugl"), path("tiny.ck"), path("tiny.gguf"));
        let mut args = vec!["export", &prog, "--load", &ck, "--gguf", "-o", &out];
        let prompts = path("prompts.jsonl");
        args.extend(["--weights", weights, "--check", &prompts]);
        let run = frugl(&args);
        assert!(run.status.success(), "{run:?}");
        let out = String::from_utf8(run.stdout).unwrap();
        assert!(out.contains(" of 4 replies match"), "{out}");
    }

    // `frugl new` makes a model of the file that gives the same file.
    let split = r#"{"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex":
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
        "behavior": "Isolated"}, {"type": "ByteLevel", "add_prefix_space": false,
        "use_regex": false}]}"#;
    let tokenizer = std::fs::read(path("tokenizer.json")).unwrap();
    let Json::Obj(mut fields) = Json::parse(&tokenizer).unwrap() else {
        panic!("not an object");
    };
    fields.retain(|f| f.0 != "pre_tokenizer");
    let split = Json::parse(split.as_bytes()).unwrap();
    fields.push(("pre_tokenizer".into(), split));
    std::fs::write(path("tokenizer.json"), Json::Obj(fields).tojson()).unwrap();
    let export = |program: &str, load: &str, out: &str| {
        let args = ["--load", load, "--gguf", "--weights", "bf16", "-o", out];
        let run = frugl(&[&["export", program][..], &args].concat());
        assert!(run.status.success(), "{run:?}");
        std::fs::read(out).unwrap()
    };
    let (prog, ck, file) = (path("export.frugl"), path("tiny.ck"), path("tiny.gguf"));
    let first = export(&prog, &ck, &file);
    let back = path("back/chat.frugl");
    let run = frugl(&["new", &file, "--chat", "-o", &back]);
    assert!(run.status.success(), "{run:?}");
    let weights = path("back/model.safetensors");
    assert!(export(&back, &weights, &path("again.gguf")) == first);
    std::fs::write(path("back/config.json"), "{}").unwrap();
    let run = frugl(&["new", &file, "--chat", "-o", &back]);
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(
        err.contains("is there already and is of another model"),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The same for a Qwen3 with a mixture of experts.
#[test]
fn export_checks_a_qwen3_moe_in_llama_cpp() {
    if !has_llama_cpp() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-gguf-moe-{}", std::process::id()));
    let config = r#"{"architectures": ["Qwen3MoeForCausalLM"], "hidden_size": 32,
        "moe_intermediate_size": 32, "num_experts": 4, "num_experts_per_tok": 2,
        "norm_topk_prob": true, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 16, "num_hidden_layers": 2, "rms_norm_eps": 1e-06, "rope_theta": 10000,
        "max_position_embeddings": 128, "tie_word_embeddings": true, "vocab_size": 259}"#;
    tiny_chat_model_of(&dir, config);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let src = std::fs::read_to_string(path("export.frugl")).unwrap();
    std::fs::write(path("export.frugl"), src.replace("T = 64;", "T = 128;")).unwrap();
    let lines = ["ping", "hi", "what is 2 + 2?"].map(|p| format!("{{\"prompt\": \"{p}\"}}\n"));
    std::fs::write(path("prompts.jsonl"), lines.concat()).unwrap();
    let run = frugl(&[
        "export",
        &path("export.frugl"),
        "--load",
        &path("tiny.ck"),
        "--gguf",
        "-o",
        &path("tiny.gguf"),
        "--check",
        &path("prompts.jsonl"),
    ]);
    assert!(run.status.success(), "{run:?}");
    let out = String::from_utf8(run.stdout).unwrap();
    assert!(out.contains(" of 3 replies match"), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A `llama-server` that is a script stops with an error and leaves a process
/// that has its output open. `--check` waits for neither and ends that too.
#[cfg(unix)]
#[test]
fn export_check_ends_all_that_llama_server_started() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("frugl-cli-gguf-end-{}", std::process::id()));
    tiny_chat_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let src = std::fs::read_to_string(path("export.frugl")).unwrap();
    std::fs::write(path("export.frugl"), src.replace("T = 64;", "T = 128;")).unwrap();
    std::fs::write(path("prompts.jsonl"), "{\"prompt\": \"ping\"}\n").unwrap();
    let (script, late) = (path("llama-server"), pipe(&dir.join("late")));
    let text = format!(
        "#!/bin/sh\n[ \"$1\" = --version ] && exit 0\nexec 9>'{}'\n\
         (sleep 60; echo late >&9) &\necho 'no such model' >&2\nexit 3\n",
        late.display()
    );
    let late = std::thread::spawn(|| std::fs::read_to_string(late).unwrap());
    std::fs::write(&script, text).unwrap();
    fake_program(&dir, "ollama", r#"echo "$@" >> "$0.log""#);
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let search = format!("{}:{}", dir.display(), std::env::var("PATH").unwrap());
    let run = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .env("PATH", search)
        .args(["export", &path("export.frugl"), "--load", &path("tiny.ck")])
        .args(["-o", &path("tiny.gguf"), "--ollama"])
        .args(["--check", &path("prompts.jsonl")])
        .output()
        .unwrap();
    let e = String::from_utf8(run.stderr).unwrap();
    // Ollama does not get a file that failed.
    let asked = std::fs::read_to_string(dir.join("ollama.log")).unwrap_or_default();
    assert!(!asked.contains("create"), "{asked}");
    let want = "error: llama-server stopped with exit status 3. Its last lines:\nno such model\n";
    assert!(e.ends_with(want), "{e}");
    // The pipe closes when the last process that has it ends.
    assert_eq!(late.join().unwrap(), "");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// One folder with frugl, a model and a table is all that a computer without a
/// network needs to train, score, chat and serve. docs/air-gapped.md gives
/// these commands. `unshare -rn` runs each command without a network and the
/// fake `curl` shows if one wanted it.
#[cfg(target_os = "linux")]
#[test]
fn one_copied_folder_trains_without_a_network() {
    use std::io::Write;
    use std::process::Stdio;
    if !have_cc() || !tools::have_curl() || !tools::have_unshare() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-copied-{}", std::process::id()));
    tiny_chat_model(&dir);
    let (folder, home) = (dir.join("stick"), dir.join("home"));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::create_dir_all(&home).unwrap();
    std::fs::copy(env!("CARGO_BIN_EXE_frugl"), folder.join("frugl")).unwrap();
    std::fs::rename(dir.join("model"), folder.join("model")).unwrap();
    let rows = (0..30).map(|i| format!("ping {i},a\nsea {i},b\n"));
    let table = format!("text,label\n{}", rows.collect::<String>());
    std::fs::write(folder.join("reviews.csv"), table).unwrap();
    fake_program(&dir.join("bin"), "curl", r#"echo "$@" >> "$0.log"; exit 6"#);
    let run = |program: &str, args: &[&str]| {
        let mut child = Command::new("unshare")
            .args(["-rn", program])
            .args(args)
            .current_dir(&folder)
            .env("PATH", path_with(&dir.join("bin")))
            .env("HOME", &home)
            .env_remove("XDG_CACHE_HOME")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .env_remove("HF_ENDPOINT")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // A command that does not read its stdin may have ended already.
        let _ = child.stdin.take().unwrap().write_all(b"ping 1\n");
        let out = child.wait_with_output().unwrap();
        let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
        (out.status.success(), text(out.stdout), text(out.stderr))
    };
    // Only the loopback device is there and it is down.
    let (_, devices, _) = run("cat", &["/proc/net/dev"]);
    assert_eq!(devices.lines().count(), 3, "{devices}");

    let new = "new reviews.csv --job labels --model ./model -o reviews";
    let page = include_str!("../../../docs/air-gapped.md");
    for command in [
        new,
        "train reviews",
        "score reviews",
        "chat reviews",
        "predict reviews",
        "serve reviews",
    ] {
        assert!(page.contains(&format!("frugl {command}")), "{command}");
    }
    let new = format!("{new} --steps 5");
    for (command, says) in [
        (new.as_str(), "Wrote reviews/job.frugl"),
        ("train reviews", "saved the "),
        ("score reviews", " right"),
        ("chat reviews --tokens 4", "\n"),
        (
            "predict reviews reviews.csv",
            "text,label,predicted\nping 0,a,",
        ),
        ("chat model --tokens 4", "\n"),
        ("fit model --task lora", "fits in"),
    ] {
        let args: Vec<&str> = command.split_whitespace().collect();
        let (ok, out, err) = run("./frugl", &args);
        assert!(ok && out.contains(says), "{command}: {out}{err}");
    }
    // A server answers on this computer. The real curl asks it, by its path.
    let which = Command::new("sh").args(["-c", "command -v curl"]).output();
    let real = String::from_utf8(which.unwrap().stdout).unwrap();
    // Turns on the loopback device as `ip link set lo up`, which not every
    // machine has.
    let up = "#include <net/if.h>\n#include <sys/ioctl.h>\n\
        int main(void) { struct ifreq r = {.ifr_name = \"lo\", .ifr_flags = IFF_UP}; \
        return ioctl(socket(AF_INET, SOCK_DGRAM, 0), SIOCSIFFLAGS, &r) != 0; }\n";
    std::fs::write(dir.join("up.c"), up).unwrap();
    let cc = Command::new("cc")
        .args(["-o", "up", "up.c"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(cc.status.success(), "{cc:?}");
    let ask = |server: &str, path: &str| {
        let script = format!(
            "../up; {server} & for i in $(seq 100); do \
             {} -sf --noproxy '*' http://127.0.0.1:8099/{path} && break; sleep 0.1; done; kill $!",
            real.trim()
        );
        run("sh", &["-c", &script])
    };
    let (_, out, err) = ask("./frugl serve model --port 8099", "v1/models");
    assert!(out.contains(r#""object":"list""#), "{out}{err}");
    let (_, out, err) = ask("./frugl app --no-open --port 8099 --dir runs", "");
    assert!(out.contains("<!doctype html>"), "{out}{err}");
    // The switch of Hugging Face's library stops a download before curl runs.
    let (_, _, err) = run("sh", &["-c", "HF_HUB_OFFLINE=1 ./frugl chat some/model"]);
    let off = "error: HF_HUB_OFFLINE is set, so frugl downloads nothing.\n";
    assert!(err.starts_with(off), "{err}");
    let curl = dir.join("bin/curl.log");
    assert!(!curl.exists());

    // A model that is not here is an error that says what to copy where.
    let cache = home.join(".cache/frugl/hf/some/model");
    let fails = |lacks: &str| {
        let (ok, _, err) = run("./frugl", &["chat", "some/model"]);
        let hint = format!(
            ".\n{} lacks {lacks}. Without internet: run `frugl download some/model` on a computer \
             that has it and copy all files of the folder that it prints to this one. Copy with \
             `cp -RL`, as some can be links\n",
            cache.display()
        );
        assert!(!ok && err.ends_with(&hint), "{err}");
    };
    fails(
        "config.json, tokenizer.json, tokenizer_config.json or chat_template.jinja and \
         model.safetensors",
    );
    assert!(curl.exists());
    // A copy that lacks a file names it.
    std::fs::create_dir_all(cache.parent().unwrap()).unwrap();
    std::fs::rename(folder.join("model"), &cache).unwrap();
    std::fs::remove_file(cache.join("tokenizer.json")).unwrap();
    fails("tokenizer.json");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// On a computer without internet a file that was not copied is the usual
/// mistake. Each error names the file and says where it comes from.
#[test]
fn a_forgotten_file_is_named_with_what_to_do() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-forgot-{}", std::process::id()));
    tiny_chat_model(&dir);
    let rows = (0..30).map(|i| format!("ping {i},a\nsea {i},b\n"));
    let table = format!("text,label\n{}", rows.collect::<String>());
    std::fs::write(dir.join("data.csv"), table).unwrap();
    // No curl is on this PATH, and nothing answers a frugl that finds its library.
    let run = |command: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(command.split_whitespace())
            .current_dir(&dir)
            .env("PATH", dir.join("nothing"))
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .env("HF_ENDPOINT", "http://127.0.0.1:9")
            .env_remove("HF_HUB_OFFLINE")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        (out.status.success(), String::from_utf8(out.stderr).unwrap())
    };
    let fails = |command: &str, want: &str| {
        let (ok, err) = run(command);
        assert!(!ok && err.contains(want), "{command}: {err}");
    };
    // Runs `check` while `file` has another name.
    let without = |file: &str, check: &dyn Fn()| {
        let (file, kept) = (dir.join(file), dir.join("kept"));
        std::fs::rename(&file, &kept).unwrap();
        check();
        std::fs::rename(&kept, &file).unwrap();
    };

    let new = "new data.csv --job labels --steps 1 -o ai --model";
    // Windows has a curl that it finds without the PATH.
    if cfg!(unix) {
        fails(&format!("{new} some/model"), " and run this again.");
    }
    fails(
        &format!("{new} ./modle"),
        "--model ./modle is not here. Give the folder that has the model's files",
    );
    fails(
        &format!("{new} model/config.json"),
        "--model model/config.json is a file. Give the folder that has the model's files",
    );
    let from = "Copy all files of the model to it. On a computer with internet \
                `frugl download OWNER/NAME` prints the folder that has them";
    for file in ["config.json", "tokenizer.json", "model.safetensors"] {
        without(&format!("model/{file}"), &|| {
            fails(
                &format!("{new} model"),
                &format!("model lacks {file}. {from}"),
            )
        });
    }
    without("model/tokenizer_config.json", &|| {
        let lacks = "model lacks tokenizer_config.json or chat_template.jinja. ";
        fails(&format!("{new} model"), &format!("{lacks}{from}"));
    });
    // No folder can take the name of a link that leads nowhere.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("nowhere/else", dir.join("link")).unwrap();
        for out in ["-o link", "-o data.csv/ai"] {
            fails(
                &(new.replace("-o ai", out) + " model"),
                "Name a folder in another place with -o",
            );
        }
    }
    assert!(!dir.join("ai").exists());

    let (ok, err) = run(&format!("{new} model"));
    assert!(ok, "{err}");
    let with = "--tokenizer ai/tokenizer.json --backend interp";
    let train = format!("train ai/job.frugl {with} --save ai/l.safetensors");
    let score = format!("score ai/job.frugl --load ai/l.safetensors {with}");
    let chat = format!("chat ai/job.frugl --load ai/l.safetensors {with}");
    let writes = "ai/l.safetensors: No such file or directory. `frugl train` writes this file";
    fails(&score, writes);
    fails(&chat, writes);
    fails(
        &score.replace("l.safetensors", "gone/model.safetensors"),
        "model.safetensors: No such file or directory. Copy it from the folder that `frugl download",
    );
    let (ok, err) = run(&train);
    assert!(ok, "{err}");
    without("ai/tokenizer.json", &|| {
        for command in [&train, &score, &chat] {
            let of_model = "tokenizer.json: No such file or directory. It is a file of the \
                            model. Copy it from the folder that `frugl download MODEL` prints";
            fails(command, of_model);
        }
    });
    for file in ["ai/train.jsonl", "ai/val.jsonl"] {
        let whole = "so copy the whole folder of the program";
        without(file, &|| fails(&score, whole));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl download` makes folders that only their user can open. In a copy
/// that belongs to another user no file is missing, so the error says that.
#[cfg(unix)]
#[test]
fn a_model_that_another_user_copied_is_not_called_missing() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("frugl-cli-closed-{}", std::process::id()));
    tiny_chat_model(&dir);
    let cached = dir.join("cache/frugl/hf/some/model");
    std::fs::create_dir_all(cached.parent().unwrap()).unwrap();
    std::fs::rename(dir.join("model"), &cached).unwrap();
    let mode = |m| std::fs::set_permissions(&cached, std::fs::Permissions::from_mode(m)).unwrap();
    mode(0o000);
    if std::fs::metadata(cached.join("config.json")).is_ok() {
        eprintln!("skipping: root opens every folder");
        mode(0o700);
        std::fs::remove_dir_all(&dir).unwrap();
        return;
    }
    let rows = (0..30).map(|i| format!("ping {i},a\nsea {i},b\n"));
    let table = format!("text,label\n{}", rows.collect::<String>());
    std::fs::write(dir.join("data.csv"), table).unwrap();
    let by_path = cached.display().to_string();
    for args in [
        &["chat", "some/model"][..],
        &[
            "new", "data.csv", "--job", "labels", "-o", "ai", "--model", &by_path,
        ],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(args)
            .current_dir(&dir)
            .env("HF_HUB_OFFLINE", "1")
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .output()
            .unwrap();
        let err = String::from_utf8(out.stderr).unwrap();
        let want = format!(
            "{by_path}: Permission denied. You may not open this folder. Copy the model to a \
             folder of your own, or let the user who owns it run `chmod -R a+rX {by_path}`"
        );
        assert!(err.contains(&want) && !err.contains("lacks"), "{err}");
    }
    mode(0o700);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A tiny model trains on conversations, and `frugl chat` answers the
/// messages of stdin with what it learned, from the program and its
/// checkpoint or from a model directory.
#[test]
fn chat_answers_what_a_fine_tune_taught() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-chat-{}", std::process::id()));
    tiny_chat_model(&dir);
    let model = dir.join("model");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (prog, tk, ck) = (path("tiny.frugl"), path("tokenizer.json"), path("tiny.ck"));
    let train = |extra: &[&str]| {
        let args = [
            &[
                "train",
                &prog,
                "--backend",
                "interp",
                "--f32",
                "--tokenizer",
                &tk,
            ][..],
            extra,
        ]
        .concat();
        let run = frugl(&args);
        assert!(run.status.success(), "{run:?}");
        String::from_utf8(run.stdout).unwrap()
    };

    let chat = |args: &[&str], input: &str| {
        use std::io::Write;
        use std::process::Stdio;
        let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["chat"].iter().chain(args))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // A run that fails on its arguments can exit before it reads its
        // input, so the pipe may already be closed.
        let wrote = child.stdin.take().unwrap().write_all(input.as_bytes());
        if let Err(e) = wrote {
            assert_eq!(e.kind(), std::io::ErrorKind::BrokenPipe, "{e}");
        }
        child.wait_with_output().unwrap()
    };
    let input = "ping\n\nsea\n/reset\nsea\n/exit\nping\n";
    let want = "pong\nsalt\nsalt\n";
    let from_program = [
        "--load",
        &ck,
        "--tokenizer",
        &tk,
        "--backend",
        "interp",
        "--temperature",
        "0",
    ];
    let run = chat(&[&[&prog[..]][..], &from_program].concat(), input);
    assert!(run.status.success(), "{run:?}");
    assert_eq!(String::from_utf8(run.stdout).unwrap(), want);
    // The second exchange does not fit in T = 64 with the first.
    let dropped = "note: the conversation is longer than the 64 tokens the model reads, \
                   so its 2 oldest messages were left out\n";
    // Without a /reset the lines are one conversation, which it says.
    let one = "note: the model read 2 lines of stdin as one conversation, as each line is a \
               message. Put a text of several lines on one line and /reset on a line before each \
               new text\n";
    assert_eq!(
        String::from_utf8(run.stderr).unwrap(),
        dropped.to_string() + one
    );
    let run = chat(&[&[&prog[..]][..], &from_program].concat(), "ping\n");
    assert_eq!(String::from_utf8(run.stderr).unwrap(), "");
    // With q8 and q4 weights the interpreter answers as the C sampler. At
    // temperature 2 the text depends on small changes to the logits, so
    // q4 changes it.
    let hot = [
        &prog[..],
        "--load",
        &ck,
        "--tokenizer",
        &tk,
        "--temperature",
        "2",
        "--tokens",
        "40",
    ];
    let interp = |w: &str| {
        let run = chat(
            &[&hot[..], &["--weights", w, "--backend", "interp"]].concat(),
            input,
        );
        assert!(run.status.success(), "{run:?}");
        run.stdout
    };
    let bf16 = interp("bf16");
    for w in ["q8", "q4"] {
        let text = interp(w);
        if w == "q4" {
            assert_ne!(text, bf16);
        }
        if have_cc() {
            let c = ["--weights", w, "--backend", "c", "--portable-gemm"];
            let c = chat(&[&hot[..], &c[..]].concat(), input);
            assert_eq!(c.stdout, text, "{w}");
        }
    }

    // The same model as a Hugging Face directory.
    let m = model.to_str().unwrap();
    // A fine-tune from a model file evaluates before its first step. A
    // resumed run does not.
    let tune = src_with(
        &prog,
        "tune",
        "model     Llama;",
        r#"model     Llama from "model/model.safetensors";"#,
    );
    let run = frugl(&[
        "train",
        &tune,
        "--backend",
        "interp",
        "--f32",
        "--tokenizer",
        &tk,
        "--steps",
        "1",
    ]);
    let out = String::from_utf8(run.stdout).unwrap();
    assert!(out.contains("\n   0          val "), "{out}");
    let out = train(&["--steps", "1", "--load", &ck]);
    assert!(!out.contains("\n   0  "), "{out}");

    // The params that trained and the model they started from chat as the
    // full checkpoint, with the program and with the model's directory.
    let norms = src_with(
        &tune,
        "norms",
        "  optimizer",
        "  freeze    wte, *_w;\n  optimizer",
    );
    let mut texts = Vec::new();
    for file in [path("norms.ck"), path("norms.safetensors")] {
        let run = frugl(&[
            "train",
            &norms,
            "--backend",
            "interp",
            "--f32",
            "--tokenizer",
            &tk,
            "--steps",
            "2",
            "--save",
            &file,
        ]);
        assert!(run.status.success(), "{run:?}");
        for from in [&[&norms[..]][..], &[m, "--context", "64"]] {
            let hot = [
                "--tokenizer",
                &tk,
                "--backend",
                "interp",
                "--temperature",
                "2",
            ];
            let load = ["--load", &file, "--tokens", "40"];
            let run = chat(&[from, &load, &hot].concat(), input);
            assert!(run.status.success(), "{run:?}");
            texts.push(run.stdout);
        }
    }
    assert!(texts.iter().all(|t| *t == texts[0]), "{texts:?}");
    let run = chat(
        &[m, "--context", "64", "--temperature", "2", "--tokens", "40"],
        input,
    );
    assert_ne!(run.stdout, texts[0]);
    let run = chat(&[m, "--context", "64", "--temperature", "0"], input);
    assert!(run.status.success(), "{run:?}");
    assert_eq!(String::from_utf8(run.stdout).unwrap(), want);

    // A reply stops at --tokens.
    let run = chat(
        &[m, "--context", "64", "--temperature", "0", "--tokens", "2"],
        "sea\n",
    );
    assert_eq!(String::from_utf8(run.stdout).unwrap(), "sa\n");
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(err.contains("note: the reply stopped at 2 tokens"), "{err}");

    // A message too long for the context gets an empty line and the
    // messages after it get their answers.
    let long = "sea ".repeat(20);
    let run = chat(
        &[m, "--context", "64", "--temperature", "0"],
        &format!("ping\n{long}\n\nsea\n"),
    );
    assert!(!run.status.success(), "{run:?}");
    assert_eq!(String::from_utf8(run.stdout).unwrap(), "pong\n\nsalt\n");
    let err = String::from_utf8(run.stderr).unwrap();
    assert!(err.contains("error: line 2: the message takes "), "{err}");
    assert!(err.contains("Make it shorter or add --context 1"), "{err}");
    assert!(
        err.ends_with("error: 1 of 3 messages got no answer (lines 2)\n"),
        "{err}"
    );

    // The program reads 64 tokens and more with --context, as the error says.
    let run = chat(&[&[&prog[..]][..], &from_program].concat(), &long);
    let err = String::from_utf8(run.stderr).unwrap();
    let (_, more) = err.split_once("add --context ").expect(&err);
    let more = more.split_once(',').unwrap().0;
    let wide = [&[&prog[..]][..], &from_program, &["--context", more]].concat();
    let run = chat(&wide, &long);
    assert!(run.status.success(), "{run:?}");

    // Training says how many conversations T cuts and what T reads them
    // whole.
    let long = format!(
        "{PING_CHATS}{{\"messages\": [{{\"role\": \"user\", \"content\": \"{}\"}}, \
         {{\"role\": \"assistant\", \"content\": \"salt\"}}]}}\n",
        "sea ".repeat(20)
    );
    std::fs::write(path("long.jsonl"), long).unwrap();
    let long = src_with(&prog, "long", "train.jsonl", "long.jsonl");
    let run = frugl(&[
        "train",
        &long,
        "--backend",
        "interp",
        "--f32",
        "--tokenizer",
        &tk,
        "--steps",
        "1",
    ]);
    assert!(run.status.success(), "{run:?}");
    let out = String::from_utf8(run.stdout).unwrap();
    let cut = "long.jsonl: 1 of 3 conversations are longer than T + 1 = 65 tokens \
               and are cut there (lines 3)\n";
    assert!(out.contains(cut), "{out}");
    let whole = "The longest conversation has 124 tokens. Set T to 128 in the program to read \
                 every one whole. frugl plan says whether that fits in memory\n";
    assert!(out.contains(whole), "{out}");

    // An empty reply teaches the model to say nothing.
    let chats = PING_CHATS.to_string() + &PING_CHATS.replace("pong", "");
    std::fs::write(path("empty.jsonl"), chats).unwrap();
    let empty = src_with(&prog, "empty", "train.jsonl", "empty.jsonl");
    let run = frugl(&[
        "train",
        &empty,
        "--backend",
        "interp",
        "--f32",
        "--tokenizer",
        &tk,
        "--steps",
        "1",
    ]);
    assert!(run.status.success(), "{run:?}");
    let out = String::from_utf8(run.stdout).unwrap();
    let note = "empty.jsonl: 1 of 4 conversations teach an empty reply (lines 3). Take them out \
                if the model has to answer\n";
    assert!(out.contains(note), "{out}");

    // Training on preference pairs counts pairs, also those that T cuts,
    // and frugl score says that pairs have no right answers.
    let pair = |q: &str, good: &str, bad: &str| {
        format!("{{\"prompt\": \"{q}\", \"chosen\": \"{good}\", \"rejected\": \"{bad}\"}}\n")
    };
    let pairs = pair("ping", "pong", "salt") + &pair("sea", &"salt ".repeat(20), "pong");
    std::fs::write(path("pairs.jsonl"), pairs).unwrap();
    let paired = src_with(&prog, "paired", "train.jsonl", "pairs.jsonl");
    let paired = src_with(&paired, "paired", "val.jsonl", "pairs.jsonl");
    let run = frugl(&[
        "train",
        &paired,
        "--backend",
        "interp",
        "--f32",
        "--tokenizer",
        &tk,
        "--steps",
        "1",
        "--save",
        &path("paired.ck"),
    ]);
    assert!(run.status.success(), "{run:?}");
    let out = String::from_utf8(run.stdout).unwrap();
    assert!(
        out.contains(", 2 preference pairs, 208 tokens with 39 in replies"),
        "{out}"
    );
    let cut = "pairs.jsonl: 1 of 2 preference pairs are longer than T + 1 = 65 tokens \
               and are cut there (lines 2)\n";
    assert!(out.contains(cut), "{out}");
    let run = frugl(&[
        "score",
        &paired,
        "--load",
        &path("paired.ck"),
        "--tokenizer",
        &tk,
    ]);
    assert!(!run.status.success(), "{run:?}");
    let err = String::from_utf8(run.stderr).unwrap();
    let want = "pairs.jsonl holds preference pairs and no questions with right answers. Look \
                at `val` in what `frugl train` prints: step 0 is the model before training\n";
    assert!(err.ends_with(want), "{err}");

    // The error names the line, counting the blank one.
    let bad = format!(
        "{}\n\n{{\"messages\": 3}}\n",
        PING_CHATS.lines().next().unwrap()
    );
    std::fs::write(path("bad.jsonl"), bad).unwrap();
    let bad = src_with(&prog, "bad", "train.jsonl", "bad.jsonl");
    let no_template = r#"{"bos_token": "<|endoftext|>"}"#;
    std::fs::write(model.join("tokenizer_config.json"), no_template).unwrap();
    for (args, want) in [
        (
            vec!["train", &bad, "--tokenizer", &tk],
            "bad.jsonl:3: expected an object with `messages`, a list of messages".to_string(),
        ),
        (
            vec!["train", &prog],
            "the data holds conversations: pass --tokenizer".into(),
        ),
        (
            vec!["fit", &prog],
            // A path is in quotes on Windows, where it has a backslash.
            format!(
                "is a program. This prints the memory that it needs:\n  frugl plan {}",
                if cfg!(windows) {
                    format!("'{prog}'")
                } else {
                    prog.clone()
                }
            ),
        ),
        (
            vec!["chat", &prog, "--tokenizer", &tk],
            "chat needs --load FILE with a program, the file that `frugl train` wrote with --save"
                .into(),
        ),
        (
            vec![
                "chat",
                &prog,
                "--load",
                &ck,
                "--tokenizer",
                &tk,
                "--prompt",
                "hi",
            ],
            "frugl chat reads the messages from stdin".into(),
        ),
        (
            vec!["chat", &prog, "--load", &ck, "--context", "x"],
            "--context".into(),
        ),
        (
            vec!["chat", &path("train.jsonl")],
            "frugl chat takes a Hugging Face model's directory or a .frugl program".into(),
        ),
        (vec!["chat", m], "not an instruct model".into()),
    ] {
        let run = frugl(&args);
        assert!(!run.status.success(), "{args:?}");
        let err = String::from_utf8(run.stderr).unwrap();
        assert!(err.contains(&want), "{args:?}: {err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl app` with the tiny chat model in the place of its smallest one.
struct AppServer {
    process: std::process::Child,
    port: u16,
    token: String,
}

impl AppServer {
    fn start(dir: &Path, steps: &str) -> AppServer {
        // The other models are not there and nothing downloads them.
        AppServer::start_with(dir, steps, "http://127.0.0.1:9", None, true)
    }

    /// With Hugging Face at `hub` and an access token for it. Without `path`
    /// the app finds no program of this computer, such as a C compiler.
    fn start_with(
        dir: &Path,
        steps: &str,
        hub: &str,
        token: Option<&str>,
        path: bool,
    ) -> AppServer {
        use std::io::BufRead;
        let cache = dir.join("cache");
        let model = cache.join("frugl/hf/HuggingFaceTB/SmolLM2-135M-Instruct");
        if !model.exists() {
            std::fs::create_dir_all(&model).unwrap();
            for f in std::fs::read_dir(dir.join("model")).unwrap() {
                let f = f.unwrap().path();
                std::fs::copy(&f, model.join(f.file_name().unwrap())).unwrap();
            }
        }
        let mut command = Command::new(env!("CARGO_BIN_EXE_frugl"));
        // What the app starts besides frugl. Windows finds rundll32 before
        // the PATH, so there it is not faked.
        #[cfg(unix)]
        {
            for name in ["open", "xdg-open"] {
                fake_program(&dir.join("bin"), name, r#"echo "$@" > "$0.log""#);
            }
            command.env("PATH", path_with(&dir.join("bin")));
        }
        if !path {
            command.env("PATH", "");
        }
        match token {
            Some(t) => command.env("HF_TOKEN", t),
            None => command.env_remove("HF_TOKEN"),
        };
        let mut process = command
            .args(["app", "--no-open", "--port", "0", "--steps", steps, "--dir"])
            .arg(dir.join("my runs"))
            .env("XDG_CACHE_HOME", &cache)
            .env("HF_ENDPOINT", hub)
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let mut line = String::new();
        std::io::BufReader::new(process.stdout.as_mut().unwrap())
            .read_line(&mut line)
            .unwrap();
        let port = line.trim().rsplit_once(':').unwrap().1.parse().unwrap();
        let mut app = AppServer {
            process,
            port,
            token: String::new(),
        };
        let (status, page) = app.send("GET", "/", "");
        assert_eq!(status, 200);
        let at = page.find("name=\"token\" content=\"").unwrap() + 22;
        app.token = page[at..at + 32].to_string();
        app
    }

    /// Ends the app and removes `dir`, where it ran. The server of the model
    /// that the page talks to ends on its own, as its stdin closes. Windows
    /// removes no folder that a process is still in.
    fn end(self, dir: &Path) {
        drop(self);
        let start = std::time::Instant::now();
        while let Err(e) = std::fs::remove_dir_all(dir) {
            assert!(start.elapsed().as_secs() < 10, "{e}");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    /// The status and the body of the answer to a request.
    fn send(&self, method: &str, path: &str, body: &str) -> (u16, String) {
        let (status, body) = self.send_bytes(method, path, body.as_bytes());
        (status, String::from_utf8(body).unwrap())
    }

    fn send_bytes(&self, method: &str, path: &str, body: &[u8]) -> (u16, Vec<u8>) {
        use std::io::{Read, Write};
        let mut conn = std::net::TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        write!(
            conn,
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Frugl-Token: {}\r\n\
             Content-Length: {}\r\n\r\n",
            self.port,
            self.token,
            body.len()
        )
        .unwrap();
        conn.write_all(body).unwrap();
        let mut all = Vec::new();
        conn.read_to_end(&mut all).unwrap();
        let end = all.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let status = std::str::from_utf8(&all[9..12]).unwrap().parse().unwrap();
        (status, all[end + 4..].to_vec())
    }

    /// Saves the trained model as `name` and gives its folder and the line
    /// that talks to it, or the error.
    fn save(&self, name: &str) -> Result<(String, String), String> {
        let copy = self.save_as(name, "saved")?;
        Ok((text_of(&copy, "dir"), text_of(&copy, "command")))
    }

    /// Saves the trained model as `name` for what the page calls `to`.
    fn save_as(&self, name: &str, to: &str) -> Result<Json, String> {
        let body = format!(r#"{{"name":"{name}","ollama":{}}}"#, to == "ollama");
        let (status, text) = self.send("POST", "/api/save", &body);
        if status != 200 {
            return Err(format!("{status} {text}"));
        }
        let copy = |s: &Json| s.get("run")?.get(to).cloned();
        let state = self.wait(|s| copy(s).is_some_and(|c| text_of(&c, "phase") != "working"));
        let copy = copy(&state).unwrap();
        match text_of(&copy, "error") {
            e if e.is_empty() => Ok(copy),
            e => Err(e),
        }
    }

    /// The state once `ready` says that it is there.
    fn wait(&self, ready: impl Fn(&Json) -> bool) -> Json {
        let start = std::time::Instant::now();
        loop {
            let (status, text) = self.send("GET", "/api/state", "");
            assert_eq!(status, 200, "{text}");
            let state = Json::parse(text.as_bytes()).unwrap();
            if ready(&state) {
                return state;
            }
            assert!(start.elapsed().as_secs() < 120, "{text}");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    /// Picks model `id` and gives what the page says of it once it was
    /// checked, with the model that is picked then.
    fn look(&self, id: &str) -> (Json, String) {
        let body = format!(r#"{{"model":"{id}"}}"#);
        let (status, text) = self.send("POST", "/api/pick", &body);
        assert_eq!(status, 200, "{text}");
        let find = |s: &Json| match s.get("models") {
            Some(Json::Arr(models)) => (models.iter())
                .find(|m| m.get("id").and_then(Json::as_str) == Some(id))
                .cloned(),
            _ => None,
        };
        let checked = |m: &Json| m.get("checking") == Some(&Json::Bool(false));
        let state = self.wait(|s| find(s).is_some_and(|m| checked(&m)));
        let pick = state.get("pick").and_then(Json::as_str).unwrap_or("");
        (find(&state).unwrap(), pick.to_string())
    }

    /// Trains the tiny model on a table of 20 rows, one of them long.
    fn train(&self) {
        self.train_model("HuggingFaceTB/SmolLM2-135M-Instruct");
    }

    /// Trains model `id` on that table.
    fn train_model(&self, id: &str) {
        let rows: String = (0..19).map(|i| format!("ping {i},pong {i}\n")).collect();
        let rows = format!("{rows}sea,{}\n", "salt ".repeat(60));
        self.train_on(id, "/api/examples", &format!("my.csv\n{rows}"));
    }

    /// Sends `body` to `path` for the examples and starts to train model
    /// `id` on them.
    fn train_on(&self, id: &str, path: &str, body: &str) {
        self.look(id);
        let (status, text) = self.send("POST", path, body);
        assert_eq!(status, 200, "{text}");
        let model = format!(r#"{{"model":"{id}"}}"#);
        let (status, text) = self.send("POST", "/api/train", &model);
        assert_eq!(status, 200, "{text}");
        // One run at a time.
        assert_eq!(self.send("POST", "/api/train", &model).0, 409);
    }
}

impl Drop for AppServer {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

/// Writes the shell script `text` to the program `name` in `dir`.
#[cfg(unix)]
fn fake_program(dir: &Path, name: &str, text: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{text}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Makes a pipe at `path`. Its reader comes to the end when no process has it
/// open for writing any more, so a test sees that they all ended.
#[cfg(unix)]
fn pipe(path: &Path) -> std::path::PathBuf {
    let made = Command::new("mkfifo").arg(path).status().unwrap();
    assert!(made.success());
    path.to_path_buf()
}

/// The PATH with the programs in `dir` before all others.
#[cfg(unix)]
fn path_with(dir: &Path) -> String {
    format!("{}:{}", dir.display(), std::env::var("PATH").unwrap())
}

/// Runs a line of the page that talks to a model as it is, in PowerShell on
/// Windows.
fn run_chat_line(dir: &Path, line: &str) {
    let bin = Path::new(env!("CARGO_BIN_EXE_frugl")).parent().unwrap();
    let path = std::env::var_os("PATH").unwrap();
    let path = std::iter::once(bin.to_path_buf()).chain(std::env::split_paths(&path));
    let (shell, flag) = match cfg!(windows) {
        true => ("powershell", "-Command"),
        false => ("sh", "-c"),
    };
    let out = Command::new(shell)
        .args([flag, &format!("echo ping | {line} --tokens 4")])
        .env("PATH", std::env::join_paths(path).unwrap())
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{line}: {out:?}");
}

fn phase(state: &Json) -> &str {
    let run = state.get("run").unwrap();
    run.get("phase").and_then(Json::as_str).unwrap()
}

/// `frugl app` trains a model on a table, shows every step and saves the
/// model to a folder that `frugl chat` reads.
#[test]
fn app_trains_on_a_table() {
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-app-{}", std::process::id()));
    tiny_chat_model(&dir);
    let app = AppServer::start(&dir, "6");
    app.train();
    let state = app.wait(|s| !matches!(phase(s), "prepare" | "train" | "test"));
    assert_eq!(phase(&state), "done", "{state:?}");
    let run = state.get("run").unwrap();
    let points = |name| match run.get(name) {
        Some(Json::Arr(points)) => points.len(),
        _ => 0,
    };
    // Every step, and the test before the first and after each second.
    assert_eq!((points("loss"), points("kept")), (6, 4), "{run:?}");
    // The long row makes the rows of a batch longer, so there are fewer of
    // them and more batches for each step.
    let program = std::fs::read_to_string(dir.join("my runs/run-1/job.frugl")).unwrap();
    assert!(
        program.contains("const B = 2;  const T = 512;"),
        "{program}"
    );
    assert!(program.contains("  accumulate 2;\n"), "{program}");
    // The one that talks has room for more than the examples.
    let program = std::fs::read_to_string(dir.join("my runs/run-1/model.frugl")).unwrap();
    assert!(program.contains("const T = 1024;"), "{program}");
    // The two rows kept aside are asked before the training and after it.
    // Their answers are all different, so they have no score.
    let compare = run.get("compare").unwrap();
    let Some(Json::Arr(rows)) = compare.get("rows") else {
        panic!("{run:?}");
    };
    assert_eq!(rows.len(), 2);
    assert!(compare.get("score").is_none());
    for row in rows {
        let text = |name| row.get(name).and_then(Json::as_str).unwrap();
        assert_eq!(text("right"), text("question").replace("ping", "pong"));
        assert!(!text("before").is_empty() && !text("after").is_empty());
    }
    // The folder of the run goes on in the terminal, with a page of its score.
    let score = ["score", "my runs/run-1", "--page", "page.html"];
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(score)
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(stdout(out).contains(" of 2 right\n"));
    assert!(dir.join("page.html").is_file());
    // Only what trained is saved. The folder keeps the rest of the model
    // when the downloaded one is gone.
    let learned = std::fs::read(dir.join("my runs/run-1/learned.safetensors")).unwrap();
    let names = String::from_utf8_lossy(&learned);
    assert!(names.contains(".lora_A.weight") && !names.contains("embed_tokens"));
    std::fs::remove_dir_all(dir.join("cache/frugl/hf")).unwrap();
    // A copy has all in one model. The line on the page works as it is, with
    // a space in the path.
    assert_eq!(text_of(run, "save_as"), "my");
    let models = std::path::absolute(&dir).unwrap().join("my runs/models");
    assert!(app.save("../my").unwrap_err().starts_with("400 "));
    assert!(!models.exists());
    let (copy, line) = app.save("my").unwrap();
    assert_eq!(Path::new(&copy), models.join("my"));
    let saved = std::fs::read(models.join("my/model.safetensors")).unwrap();
    let names = String::from_utf8_lossy(&saved);
    assert!(names.contains("embed_tokens") && !names.contains(".lora_"));
    run_chat_line(&dir, &line);
    // Another copy has another name, and the first one stays as it is.
    assert!(app.save("my").unwrap_err().starts_with("409 "));
    assert_eq!(
        std::fs::read(models.join("my/model.safetensors")).unwrap(),
        saved
    );
    let state = app.wait(|_| true);
    assert_eq!(text_of(state.get("run").unwrap(), "save_as"), "my-2");
    // The programs that the app starts are faked only on Unix.
    #[cfg(unix)]
    {
        assert_eq!(app.send("POST", "/api/show", "").0, 200);
        let program = if cfg!(target_os = "macos") {
            "open"
        } else {
            "xdg-open"
        };
        let log = dir.join(format!("bin/{program}.log"));
        app.wait(|_| std::fs::read_to_string(&log).is_ok_and(|t| t == format!("{copy}\n")));
        // Ollama gets a GGUF file with its Modelfile, if it is there.
        let ollama = dir.join("bin/ollama");
        let to_ollama = |name: &str| app.save_as(name, "ollama");
        let made = |name: &str| models.join(format!("{name}-ollama"));
        fake_program(&dir.join("bin"), "ollama", "exit 1");
        let copy = to_ollama("my").unwrap();
        assert_eq!(text_of(&copy, "phase"), "stopped");
        assert_eq!(Path::new(&text_of(&copy, "dir")), made("my"));
        let file = std::fs::read(made("my").join("my.gguf")).unwrap();
        assert_eq!(&file[..4], b"GGUF");
        let text = std::fs::read_to_string(made("my").join("Modelfile")).unwrap();
        assert!(text.starts_with("FROM ./my.gguf\n"), "{text}");
        let lines = text_of(&copy, "command");
        assert!(lines.starts_with("ollama create my -f '/"), "{lines}");
        assert!(lines.ends_with("/Modelfile'\nollama run my"), "{lines}");
        let list = r#"[ "$1" = list ] && printf 'NAME ID\nTaken:latest 1\n' && exit
echo "$@" >> "$0.log"
[ "$2" != bad ] || { echo "Error: no space left" >&2; exit 1; }"#;
        fake_program(&dir.join("bin"), "ollama", list);
        // A name that Ollama has would be written over.
        let e = to_ollama("taken").unwrap_err();
        assert!(e.contains("has a model with the name taken already"), "{e}");
        assert!(!made("taken").exists());
        let e = to_ollama("bad").unwrap_err();
        assert_eq!(e, "Ollama did not take the model: no space left");
        assert!(!made("bad").exists());
        let copy = to_ollama("good").unwrap();
        assert_eq!(text_of(&copy, "phase"), "done");
        assert_eq!(text_of(&copy, "command"), "ollama run good");
        let log = std::fs::read_to_string(ollama.with_extension("log")).unwrap();
        let created = format!("create good -f {}/Modelfile", made("good").display());
        assert_eq!(log.lines().last(), Some(created.as_str()));
    }
    // Without Ollama the page shows the lines to run later, for PowerShell.
    #[cfg(windows)]
    {
        let copy = app.save_as("my", "ollama").unwrap();
        assert!(matches!(
            text_of(&copy, "phase").as_str(),
            "missing" | "stopped"
        ));
        let lines = text_of(&copy, "command");
        assert!(lines.starts_with("ollama create my -f '"), "{lines}");
        assert!(lines.ends_with("\\Modelfile'\nollama run my"), "{lines}");
    }
    // The page talks to the model too. A model whose file is gone or
    // another one says so.
    let hello = r#"{"messages":[{"role":"user","content":"ping"}]}"#;
    let model = dir.join("my runs/run-1/model.safetensors");
    let bytes = std::fs::read(&model).unwrap();
    std::fs::remove_file(&model).unwrap();
    let (status, text) = app.send("POST", "/api/chat", hello);
    assert_eq!(status, 500);
    assert!(text.contains("has no model.safetensors any more"), "{text}");
    let mut other = bytes.clone();
    *other.last_mut().unwrap() ^= 1;
    std::fs::write(&model, other).unwrap();
    let (status, text) = app.send("POST", "/api/chat", hello);
    assert_eq!(status, 500);
    assert!(text.contains("is not the model that it started"), "{text}");
    // A copy that did not work leaves nothing behind.
    let e = app.save("other").unwrap_err();
    assert!(e.contains("is not the model that it started"), "{e}");
    assert!(!models.join("other").exists() && models.join("my").exists());
    std::fs::write(&model, bytes).unwrap();
    let (status, text) = app.send("POST", "/api/chat", hello);
    assert_eq!(status, 200, "{text}");
    assert!(
        text.contains("chat.completion.chunk") && text.ends_with("data: [DONE]\n\n"),
        "{text}"
    );
    // The next start has the model again. It fills in the table that it learned from, or
    // another one with the same column, as a file that the page reads.
    drop(app);
    let app = AppServer::start(&dir, "6");
    let state = app.wait(|_| true);
    assert_eq!(phase(&state), "done", "{state:?}");
    for (table, rows) in [("\n", 20), ("new.csv\nping 1\u{fc}\nping 2\n", 2)] {
        let (status, file) = app.send_bytes("POST", "/api/fill", table.as_bytes());
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&file));
        // Only empty cells are filled in. What the user wrote stays.
        let state = app.wait(|_| true);
        let run = state.get("run").unwrap();
        let filled = run.get("filled").and_then(Json::as_u64);
        assert_eq!(filled, Some(if rows == 2 { 2 } else { 0 }), "{run:?}");
        if rows == 2 {
            let text = String::from_utf8(file).unwrap();
            assert!(text.starts_with("\u{feff}ping 1\u{fc},"), "{text}");
            assert_eq!(text.matches(",filled in\n").count(), 2, "{text}");
            continue;
        }
        let file = [&b"filled.csv\n"[..], &file].concat();
        let (status, text) = app.send_bytes("POST", "/api/examples", &file);
        let text = String::from_utf8(text).unwrap();
        assert_eq!(status, 200, "{text}");
        let state = Json::parse(text.as_bytes()).unwrap();
        let table = state.get("table").unwrap();
        let text = format!("{:?}", table.get("columns").unwrap());
        // The table has no names, so the new column has none.
        assert!(text.contains("Column 3"), "{text}");
        assert_eq!(table.get("of").and_then(Json::as_u64), Some(rows));
    }
    app.end(&dir);
}

/// A double click opens the page and a second one opens the same page. Only this computer
/// gets to it and no other website, and stopping it on the page leaves nothing.
#[test]
fn a_double_click_opens_a_page_for_this_computer_only() {
    use std::io::{BufRead, Read, Write};
    let dir = std::env::temp_dir().join(format!("frugl-cli-click-{}", std::process::id()));
    let home = dir.join("J\u{f6}rg M");
    std::fs::create_dir_all(&home).unwrap();
    #[cfg(unix)]
    let opened = dir.join("opened");
    #[cfg(unix)]
    for name in ["open", "xdg-open"] {
        let line = format!("echo \"$1\" >> '{}'", opened.display());
        fake_program(&dir.join("bin"), name, &line);
    }
    // The name of the download is all that differs.
    let program = dir.join(format!("frugl-app{}", std::env::consts::EXE_SUFFIX));
    std::fs::copy(env!("CARGO_BIN_EXE_frugl"), &program).unwrap();
    let click = || {
        let mut c = Command::new(&program);
        c.env("HOME", &home).env("USERPROFILE", &home);
        // Windows finds rundll32 before the PATH, so there it is not faked.
        #[cfg(unix)]
        c.env("PATH", path_with(&dir.join("bin")));
        c.env("XDG_CACHE_HOME", dir.join("cache"));
        c.env("HF_ENDPOINT", "http://127.0.0.1:9");
        c.stdin(std::process::Stdio::null());
        c
    };
    let mut first = click()
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let out = std::io::BufReader::new(first.stdout.take().unwrap());
    let mut lines = out.lines().map(Result::unwrap);
    let url = lines.find(|l| l.contains("http://127.0.0.1:")).unwrap();
    let url = url.trim();
    if !url.starts_with("http") {
        eprintln!("skipped: a frugl app runs on this computer");
        first.wait().unwrap();
        return;
    }
    let port: u16 = url.rsplit_once(':').unwrap().1.parse().unwrap();
    let ask = |request: &str, more: &str| {
        let mut conn = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(
            conn,
            "{request} HTTP/1.1\r\n{more}Content-Length: 0\r\n\r\n"
        )
        .unwrap();
        let mut text = String::new();
        conn.read_to_string(&mut text).unwrap();
        text
    };
    let host = format!("Host: 127.0.0.1:{port}\r\n");
    let page = ask("GET /", &host);
    assert!(page.starts_with("HTTP/1.1 200"), "{page}");
    let at = page.find("name=\"token\" content=\"").unwrap() + 22;
    let token = format!("X-Frugl-Token: {}\r\n", &page[at..at + 32]);
    // Another website, a name that leads here and a page without the token.
    let site = format!("{host}{token}Origin: https://example.com\r\n");
    let name = format!("Host: example.com:{port}\r\n{token}");
    for more in [&site, &name, &host] {
        for request in ["GET /api/state", "POST /api/quit", "POST /api/fill"] {
            let answer = ask(request, more);
            assert!(
                answer.starts_with("HTTP/1.1 403"),
                "{request} {more}{answer}"
            );
        }
    }
    // It listens on that one address and not on the others of this computer.
    let other = std::net::SocketAddr::from(([127, 0, 0, 2], port));
    let wait = std::time::Duration::from_secs(2);
    assert!(std::net::TcpStream::connect_timeout(&other, wait).is_err());

    let second = stdout(click().output().unwrap());
    assert!(
        second.contains(&format!("already running at {url}")),
        "{second}"
    );
    #[cfg(unix)]
    {
        let start = std::time::Instant::now();
        while std::fs::read_to_string(&opened).unwrap_or_default() != format!("{url}\n{url}\n") {
            assert!(start.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
    // Another person on this computer gets a page of their own.
    let mut theirs = click()
        .env("HOME", &dir)
        .env("USERPROFILE", &dir)
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let out = std::io::BufReader::new(theirs.stdout.take().unwrap());
    let line = (out.lines().map(Result::unwrap)).find(|l| l.contains("http://127.0.0.1:"));
    theirs.kill().unwrap();
    theirs.wait().unwrap();
    let line = line.unwrap();
    assert!(!line.contains("already") && !line.contains(url), "{line}");
    let answer = ask("POST /api/quit", &format!("{host}{token}"));
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
    assert!(first.wait().unwrap().success());
    // Windows deletes no program that still runs, and lets go of one a moment after its end.
    let start = std::time::Instant::now();
    while let Err(e) = std::fs::remove_file(&program) {
        assert!(start.elapsed().as_secs() < 10, "frugl still runs: {e}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    // The browser is a real one on Windows. It got this folder as its home and goes on.
    let removed = std::fs::remove_dir_all(&dir);
    assert!(cfg!(windows) || removed.is_ok(), "{removed:?}");

    // Without the click frugl prints its help as ever.
    let out = frugl(&[]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8(out.stderr).unwrap().contains("frugl app"));
}

/// The weights of many models are split across files with an index. Such a
/// model also answers before and after the training and on the page. None of
/// it needs another program.
#[test]
fn app_trains_a_model_with_split_weights() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-app-split-{}", std::process::id()));
    tiny_chat_model(&dir);
    let part = "model-00001-of-00001.safetensors";
    let whole = dir.join("model/model.safetensors");
    let bytes = std::fs::read(&whole).unwrap();
    let header = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let Json::Obj(tensors) = Json::parse(&bytes[8..header]).unwrap() else {
        panic!("no tensors");
    };
    let names = tensors.iter().map(|t| &t.0);
    let map: Vec<String> = names
        .filter(|n| *n != "__metadata__")
        .map(|n| format!(r#""{n}": "{part}""#))
        .collect();
    let index = format!(r#"{{"weight_map": {{{}}}}}"#, map.join(", "));
    std::fs::write(dir.join("model/model.safetensors.index.json"), index).unwrap();
    std::fs::rename(&whole, dir.join("model").join(part)).unwrap();
    let app = AppServer::start_with(&dir, "6", "http://127.0.0.1:9", None, false);
    let rows: String = (0..20)
        .map(|i| {
            format!(
                r#"{{"messages": [{{"role": "system", "content": "Say pong."}}, {{"role": "user", "content": "ping {i}"}}, {{"role": "assistant", "content": "pong {i}"}}]}}"#
            ) + "\n"
        })
        .collect();
    let id = "HuggingFaceTB/SmolLM2-135M-Instruct";
    app.train_on(id, "/api/examples", &format!("my.jsonl\n{rows}"));
    let state = app.wait(|s| !matches!(phase(s), "prepare" | "train" | "test"));
    assert_eq!(phase(&state), "done", "{state:?}");
    let compare = state.get("run").and_then(|r| r.get("compare"));
    assert!(
        compare.is_some_and(|c| c.get("rows").is_some()),
        "{state:?}"
    );
    let hello = r#"{"messages":[{"role":"user","content":"ping"}]}"#;
    let file = dir.join("my runs/run-1").join(part);
    let bytes = std::fs::read(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    let (status, text) = app.send("POST", "/api/chat", hello);
    assert_eq!(status, 500);
    assert!(text.contains(&format!("has no {part} any more")), "{text}");
    std::fs::write(&file, bytes).unwrap();
    let (status, text) = app.send("POST", "/api/chat", hello);
    assert_eq!(status, 200, "{text}");
    // Its copy has the system message of the examples.
    let (_, line) = app.save("kind").unwrap();
    assert!(line.contains("--system"), "{line}");
    // It learned with a system message, so it does not answer without it.
    std::fs::remove_file(dir.join("my runs/run-1/system.txt")).unwrap();
    let (status, text) = app.send("POST", "/api/chat", hello);
    assert_eq!(status, 500);
    assert!(text.contains("system message in system.txt"), "{text}");
    app.end(&dir);
}

/// A recurrent model answers one question after another, so it gets only
/// some of those kept aside.
#[test]
fn app_tests_a_recurrent_model() {
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-app-qwen-{}", std::process::id()));
    let config = include_str!("../../frugl-train/tests/qwen3_5_config.json")
        .replace(r#""vocab_size": 64"#, r#""vocab_size": 259"#)
        .replace(
            r#""max_position_embeddings": 64"#,
            r#""max_position_embeddings": 2048"#,
        );
    tiny_chat_model_of(&dir, &config);
    let app = AppServer::start(&dir, "2");
    let id = "HuggingFaceTB/SmolLM2-135M-Instruct";
    app.train_on(id, "/api/own-example", r#"{"example":"requests"}"#);
    let state = app.wait(|s| !matches!(phase(s), "prepare" | "train" | "test"));
    assert_eq!(phase(&state), "done", "{state:?}");
    let run = state.get("run").unwrap();
    let Some(Json::Arr(rows)) = run.get("compare").and_then(|c| c.get("rows")) else {
        panic!("{run:?}");
    };
    assert_eq!(rows.len(), 16);
    let (copy, line) = app.save(&text_of(run, "save_as")).unwrap();
    assert!(Path::new(&copy).ends_with("requests"), "{copy}");
    run_chat_line(&dir, &line);
    // frugl writes no GGUF file of this kind, which the page says from the
    // start.
    let (model, _) = app.look(id);
    assert_eq!(model.get("gguf"), Some(&Json::Bool(false)));
    assert_eq!(run.get("gguf"), Some(&Json::Bool(false)));
    assert!(app.save_as("x", "ollama").unwrap_err().starts_with("409 "));
    drop(app);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The page puts an event together that comes in two parts, also in the
/// middle of a letter.
#[test]
fn the_page_reads_a_reply_in_parts() {
    if Command::new("node").arg("--version").output().is_err() {
        eprintln!("skipped: no node found");
        return;
    }
    let page = include_str!("../src/app/page/app.js").replace('\r', "");
    let from = page.find("async function readStream(").unwrap();
    let to = from + page[from..].find("\n}\n").unwrap() + 3;
    let test = r#"
const event = (text) => `data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`;
const bytes = new TextEncoder().encode(event("één ") + event("twee") + "data: [DONE]\n\n");
for (const size of [1, 7, 1000]) {
  const body = new ReadableStream({ start(c) {
    for (let i = 0; i < bytes.length; i += size) c.enqueue(bytes.slice(i, i + size));
    c.close();
  } });
  let all = "";
  await readStream(body, (text) => { all += text; });
  if (all !== "één twee") throw new Error(`${size}: ${all}`);
}
"#;
    let out = Command::new("node")
        .args(["--input-type=module", "-e"])
        .arg(format!("{}{test}", &page[from..to]))
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
}

/// Whoever skips the test can still save the model. Every message on the
/// page and the copy for Ollama have the whole system message of the
/// examples.
#[cfg(unix)]
#[test]
fn app_keeps_the_system_message_without_a_test() {
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-app-skip-{}", std::process::id()));
    tiny_chat_model(&dir);
    let app = AppServer::start(&dir, "100000000");
    let system = format!("Be kind.\\n{}", "Rule. ".repeat(80));
    let rows: String = (0..40)
        .map(|i| {
            format!(
                r#"{{"messages": [{{"role": "system", "content": "{system}"}}, {{"role": "user", "content": "ping {i}"}}, {{"role": "assistant", "content": "pong"}}]}}"#
            ) + "\n"
        })
        .collect();
    let id = "HuggingFaceTB/SmolLM2-135M-Instruct";
    app.train_on(id, "/api/examples", &format!("my.jsonl\n{rows}"));
    app.wait(|s| s.get("run").unwrap().get("step").and_then(Json::as_u64) > Some(0));
    assert_eq!(app.send("POST", "/api/stop", r#"{"keep":true}"#).0, 200);
    app.wait(|s| phase(s) != "train");
    assert_eq!(app.send("POST", "/api/stop", "").0, 200);
    let state = app.wait(|s| phase(s) != "test");
    assert_eq!(phase(&state), "done", "{state:?}");
    app.save("kind").unwrap();
    fake_program(&dir.join("bin"), "ollama", "exit 1");
    let copy = app.save_as("kind", "ollama").unwrap();
    let file = Path::new(&text_of(&copy, "dir")).join("Modelfile");
    let file = std::fs::read_to_string(file).unwrap();
    assert!(file.contains("Be kind.\nRule. Rule."), "{file}");
    // A long message fits the model only without the system message.
    let ask = |text: &str| {
        let body = format!(r#"{{"messages":[{{"role":"user","content":"{text}"}}]}}"#);
        app.send("POST", "/api/chat", &body)
    };
    let (status, text) = ask("ping");
    assert_eq!(status, 200, "{text}");
    let (status, text) = ask(&"long ".repeat(140));
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("context_length_exceeded"), "{text}");
    app.end(&dir);
}

/// Stop ends the training process of `frugl app`, and so does the end of
/// `frugl app` itself.
#[test]
fn app_stops_what_it_started() {
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-app-stop-{}", std::process::id()));
    tiny_chat_model(&dir);
    let mut app = AppServer::start(&dir, "100000000");
    // Whether the training of run `n` still writes its log.
    let grows = |n: u32| {
        let log = dir.join(format!("my runs/run-{n}/log.jsonl"));
        let size = || std::fs::metadata(&log).unwrap().len();
        let before = size();
        std::thread::sleep(std::time::Duration::from_millis(700));
        size() > before
    };
    let steps = |s: &Json| s.get("run").unwrap().get("step").and_then(Json::as_u64) > Some(0);
    app.train();
    app.wait(steps);
    assert!(grows(1));
    assert_eq!(app.send("POST", "/api/stop", "").0, 200);
    app.wait(|s| phase(s) == "stopped");
    assert!(!grows(1));
    let learned = |n: u32| dir.join(format!("my runs/run-{n}/learned.safetensors"));
    assert!(!learned(1).exists());
    // The next run has its own folder and keeps what it learned so far.
    app.train();
    app.wait(steps);
    assert_eq!(app.send("POST", "/api/stop", r#"{"keep":true}"#).0, 200);
    let state = app.wait(|s| !matches!(phase(s), "train" | "test"));
    assert_eq!(phase(&state), "done", "{state:?}");
    assert!(learned(2).exists());
    app.train();
    app.wait(steps);
    assert!(grows(3));
    if cfg!(windows) {
        app.process.kill().unwrap();
    } else {
        let pid = app.process.id().to_string();
        assert!(Command::new("kill").arg(pid).status().unwrap().success());
    }
    app.process.wait().unwrap();
    // The run ends after the step it is in and saves what it learned.
    let start = std::time::Instant::now();
    while cfg!(unix) && !learned(3).exists() {
        assert!(start.elapsed().as_secs() < 60);
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(!grows(3));
    drop(app);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A trained model that cannot be saved stays in memory. The page shows why
/// until there is a place for it or somebody presses Stop.
#[cfg(unix)]
#[test]
fn app_shows_why_a_model_is_not_saved() {
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-app-full-{}", std::process::id()));
    tiny_chat_model(&dir);
    let app = AppServer::start(&dir, "100000000");
    let blocked = dir.join("blocked");
    let run = |s: &Json| s.get("run").unwrap().clone();
    // Trains until the model has no place: its folder is a file.
    let waits = |n: u32| {
        app.train();
        app.wait(|s| run(s).get("step").and_then(Json::as_u64) > Some(0));
        std::fs::write(&blocked, "").unwrap();
        let learned = dir.join(format!("my runs/run-{n}/learned.safetensors"));
        std::os::unix::fs::symlink(blocked.join("m.safetensors"), learned).unwrap();
        assert_eq!(app.send("POST", "/api/stop", r#"{"keep":true}"#).0, 200);
        let state =
            app.wait(|s| phase(s) != "train" || run(s).get("waits") == Some(&Json::Bool(true)));
        assert_eq!(phase(&state), "train", "{state:?}");
        let note = text_of(&run(&state), "note");
        assert!(note.contains("learned.safetensors: "), "{note}");
        assert!(note.ends_with(" Stop gives it up"), "{note}");
    };
    waits(1);
    std::fs::remove_file(&blocked).unwrap();
    let state = app.wait(|s| !matches!(phase(s), "train" | "test"));
    assert_eq!(phase(&state), "done", "{state:?}");
    assert_eq!(text_of(&run(&state), "note"), "");
    assert!(blocked.join("m.safetensors").exists());
    std::fs::remove_dir_all(&blocked).unwrap();
    waits(2);
    assert_eq!(app.send("POST", "/api/stop", "").0, 200);
    app.wait(|s| phase(s) == "stopped");
    app.end(&dir);
}

/// The answer of a page's model at `name`, as text.
fn text_of(model: &Json, name: &str) -> String {
    (model.get(name).and_then(Json::as_str))
        .unwrap_or("")
        .to_string()
}

/// The page finds a model of Hugging Face, checks it before its weights
/// download and trains it as one of its own. The pick is kept by the
/// server, so it is there after the page loads again.
#[test]
fn app_trains_a_model_that_the_user_found() {
    if !have_cc() || !have_curl() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-app-find-{}", std::process::id()));
    tiny_chat_model(&dir);
    let (url, log) = fake_hub(&dir.join("model"));
    let app = AppServer::start_with(&dir, "6", &url, Some("hf_secret"), true);
    let (status, text) = app.send("POST", "/api/search", r#"{"words":"tiny &limit=1"}"#);
    assert_eq!(status, 200, "{text}");
    assert_eq!(
        text,
        r#"{"id":null,"hits":[{"id":"owner/tiny","size":"200 kB","gated":false},{"id":"owner/gated","size":"","gated":true}]}"#
    );
    // Only the words went out, as one value and without the token.
    let asked = log.lock().unwrap().clone();
    let search = asked.iter().find(|r| r.contains("/api/models?")).unwrap();
    assert!(search.contains("?search=tiny%20%26limit%3D1&"), "{search}");
    assert!(!search.contains("token"), "{search}");
    let link = format!(r#"{{"words":"{url}/owner/tiny/tree/main"}}"#);
    let (_, text) = app.send("POST", "/api/search", &link);
    assert_eq!(text, r#"{"id":"owner/tiny","hits":[]}"#);

    let (model, pick) = app.look("owner/tiny");
    assert_eq!(model.get("fits"), Some(&Json::Bool(true)), "{model:?}");
    assert_eq!(pick, "owner/tiny");
    assert!(text_of(&model, "about").contains("we have not tested it"));
    assert_eq!(text_of(&model, "page"), format!("{url}/owner/tiny"));
    let asked = log.lock().unwrap().clone();
    for large in ["model.safetensors", "tokenizer.json"] {
        assert!(!asked.iter().any(|r| r.contains(large)), "{asked:?}");
    }
    // Other capitals are the same model.
    let (status, _) = app.send("POST", "/api/pick", r#"{"model":"Owner/TINY"}"#);
    assert_eq!(status, 200);
    let state = app.wait(|_| true);
    assert_eq!(text_of(&state, "pick"), "owner/tiny");

    app.train_model("owner/tiny");
    let before = ["download", "prepare", "train", "test"];
    let state = app.wait(|s| !before.contains(&phase(s)));
    assert_eq!(phase(&state), "done", "{state:?}");
    assert_eq!(text_of(state.get("run").unwrap(), "model"), "owner/tiny");
    assert!(dir.join("my runs/run-1/learned.safetensors").exists());
    // A model of the list can be picked after it.
    let first = "HuggingFaceTB/SmolLM2-135M-Instruct";
    assert_eq!(app.look(first).1, first);
    assert!(!app.send("GET", "/api/state", "").1.contains("hf_secret"));
    drop(app);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A fresh Ubuntu desktop has the library of curl and not its command, nor a C compiler.
#[cfg(target_os = "linux")]
#[test]
fn app_downloads_without_the_command_curl() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-app-nocurl-{}", std::process::id()));
    tiny_chat_model(&dir);
    let (url, log) = fake_hub(&dir.join("model"));
    let app = AppServer::start_with(&dir, "2", &url, Some("hf_secret"), false);
    app.train_model("owner/tiny");
    let before = ["download", "prepare", "train", "test"];
    let state = app.wait(|s| !before.contains(&phase(s)));
    assert_eq!(phase(&state), "done", "{state:?}");
    // The token goes with the files as it does with the command.
    let asked = log.lock().unwrap().clone();
    let weights = asked.iter().find(|r| r.contains("model.safetensors"));
    assert!(weights.is_some_and(|r| r.contains("token")), "{asked:?}");
    let none = app.look("owner/none").0;
    assert!(text_of(&none, "room").contains("no public model with the name owner/none"));
    app.end(&dir);
}

/// The page says why it cannot train a model and what to do, and the pick
/// of before stays.
#[test]
fn app_says_why_a_model_cannot_train() {
    if !have_curl() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-app-why-{}", std::process::id()));
    tiny_chat_model(&dir);
    let (url, log) = fake_hub(&dir.join("model"));
    let app = AppServer::start_with(&dir, "6", &url, None, true);
    let first = "HuggingFaceTB/SmolLM2-135M-Instruct";
    app.look(first);
    for (id, why) in [
        ("owner/none", "no public model with the name owner/none"),
        ("owner/gated", "locked until you accept its license"),
        ("owner/gguf", "These are GGUF files."),
        ("owner/lora", "an add-on for another model"),
        ("owner/bin", "does not have the files that frugl trains"),
        ("owner/embed", "It turns text into numbers for a search."),
        ("owner/phi", "cannot train this kind of model yet: Phi3."),
        ("owner/small", "made smaller already"),
        ("owner/base", "has no chat format"),
        ("owner/odd", "cannot write chats in the format"),
        ("owner/huge", "Does not fit: needs at least "),
    ] {
        let (model, pick) = app.look(id);
        assert_eq!(model.get("fits"), Some(&Json::Bool(false)), "{model:?}");
        let room = text_of(&model, "room");
        assert!(room.contains(why), "{id}: {room}");
        assert_eq!(pick, first, "{id}");
        let train = format!(r#"{{"model":"{id}"}}"#);
        assert_eq!(app.send("POST", "/api/train", &train).0, 409, "{id}");
        // Only a model that is there has a page, and only a locked one
        // needs a token.
        assert_eq!(text_of(&model, "page").is_empty(), id == "owner/none");
        assert_eq!(text_of(&model, "tokens").is_empty(), id != "owner/gated");
        let base = matches!(id, "owner/gguf" | "owner/small" | "owner/lora");
        assert_eq!(text_of(&model, "base") == "owner/tiny", base, "{model:?}");
    }
    let asked = log.lock().unwrap().clone();
    assert!(!asked.iter().any(|r| r.contains("model.safetensors from")));
    assert_eq!(app.send("POST", "/api/pick", r#"{"model":"../x"}"#).0, 400);
    drop(app);

    // Without a connection the page says so, for a search too.
    let app = AppServer::start(&dir, "6");
    let (model, _) = app.look("owner/tiny");
    let room = text_of(&model, "room");
    assert!(room.contains("cannot reach Hugging Face"), "{room}");
    assert!(room.contains("run `frugl download owner/tiny`"), "{room}");
    // A model of the list is checked once it is picked and not before.
    let id = "HuggingFaceTB/SmolLM2-360M-Instruct";
    let state = app.wait(|_| true);
    let Some(Json::Arr(models)) = state.get("models") else {
        panic!("{state:?}")
    };
    let listed = models.iter().find(|m| text_of(m, "id") == id).unwrap();
    assert_eq!(listed.get("checking"), Some(&Json::Bool(false)));
    let room = text_of(listed, "room");
    assert!(room.starts_with("Pick it to see if it fits"), "{room}");
    let (model, pick) = app.look(id);
    let room = text_of(&model, "room");
    assert!(
        room.contains(&format!("run `frugl download {id}`")),
        "{room}"
    );
    assert_eq!(pick, "");
    // Once its files are here a second look finds them. One that fails puts
    // the pick back.
    let hf = dir.join("cache/frugl/hf/HuggingFaceTB");
    std::fs::create_dir(hf.join("SmolLM2-360M-Instruct")).unwrap();
    for f in std::fs::read_dir(hf.join("SmolLM2-135M-Instruct")).unwrap() {
        let f = f.unwrap();
        std::fs::copy(
            f.path(),
            hf.join("SmolLM2-360M-Instruct").join(f.file_name()),
        )
        .unwrap();
    }
    assert_eq!(app.look(id).1, id);
    assert_eq!(app.look("Qwen/Qwen3-0.6B").1, id);
    let (status, text) = app.send("POST", "/api/search", r#"{"words":"tiny"}"#);
    assert_eq!(status, 502);
    assert!(text.contains("cannot reach Hugging Face"), "{text}");
    drop(app);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model that `fake_hub` lists besides the one it serves: its name, what
/// the API says of it, its files and its config.json and
/// tokenizer_config.json.
struct Other(
    &'static str,
    &'static str,
    &'static [&'static str],
    String,
    String,
);

/// Models that frugl app cannot train, each for another reason. `config` and
/// `template` are those of a model that it can.
fn others(config: &str, template: &str) -> Vec<Other> {
    const WHOLE: &[&str] = &[
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ];
    let of_tiny = r#""tags": ["base_model:quantized:owner/tiny"]"#;
    let with = |more: &str| config.replacen('{', &format!("{{{more},"), 1);
    let t = || template.to_string();
    // Petabytes of weights, more than any computer has memory for.
    let huge = config
        .replace(r#""hidden_size": 32"#, r#""hidden_size": 1048576"#)
        .replace(
            r#""intermediate_size": 64"#,
            r#""intermediate_size": 4194304"#,
        )
        .replace(r#""vocab_size": 259"#, r#""vocab_size": 4294967296"#);
    vec![
        Other(
            "gguf",
            of_tiny,
            &["tiny-q4.gguf", "config.json"],
            with("\"x\": 1"),
            t(),
        ),
        Other(
            "lora",
            of_tiny,
            &["adapter_config.json", "adapter_model.safetensors"],
            t(),
            t(),
        ),
        Other(
            "bin",
            "\"x\": 1",
            &["config.json", "pytorch_model.bin"],
            t(),
            t(),
        ),
        Other(
            "embed",
            r#""pipeline_tag": "feature-extraction""#,
            WHOLE,
            t(),
            t(),
        ),
        Other(
            "phi",
            "\"x\": 1",
            WHOLE,
            config.replace("Llama", "Phi3"),
            t(),
        ),
        Other(
            "small",
            of_tiny,
            WHOLE,
            with(r#""quantization": {"bits": 4}"#),
            t(),
        ),
        Other("base", "\"x\": 1", WHOLE, config.into(), "{}".into()),
        Other(
            "odd",
            "\"x\": 1",
            WHOLE,
            config.into(),
            r#"{"chat_template": "{{ x }}"}"#.into(),
        ),
        Other("huge", "\"x\": 1", WHOLE, huge, t()),
    ]
}

/// A stand-in for Hugging Face on 127.0.0.1. It serves the files of the
/// model directory `dir` as the model `owner/tiny`, and as `owner/bad`,
/// whose listed SHA-256 of model.safetensors is wrong. It lists them for
/// `owner/gated`, whose files need a token it never accepts. It cuts off
/// the first download of model.safetensors halfway and logs the path and
/// the first byte asked for of each request, with a word for a token. It
/// finds two models in a search and has those of [`others`], of which
/// `owner/base` has the weights and the tokenizer of `owner/tiny`. Returns its
/// URL and the log.
fn fake_hub(dir: &Path) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    use std::io::{BufRead, BufReader, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let (dir, requests) = (dir.to_path_buf(), log.clone());
    let mut files: Vec<String> = (std::fs::read_dir(&dir).unwrap())
        .map(|f| f.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    // The listing, with `lfs` after the size of model.safetensors or its first
    // part.
    let listing = |lfs: &str| {
        let siblings: Vec<String> = files
            .iter()
            .map(|f| {
                let size = std::fs::metadata(dir.join(f)).unwrap().len();
                let first = ["model.safetensors", PARTS[0]].contains(&&f[..]);
                let lfs = if first { lfs } else { "" };
                format!(r#"{{"rfilename": "{f}", "blobId": "b10b", "size": {size}{lfs}}}"#)
            })
            .collect();
        // The last name leads out of the folder of the model.
        format!(
            r#"{{"sha": "c0ffee", "siblings": [{}, {{"rfilename": "../../../../other.safetensors"}}]}}"#,
            siblings.join(", ")
        )
    };
    let api = listing("");
    let bad = listing(&format!(r#", "lfs": {{"sha256": "{}"}}"#, "0".repeat(64)));
    let gated = api.replacen('{', r#"{"gated": "manual", "#, 1);
    // A model with only the files of Mistral has no such names.
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap_or_default();
    let others = others(&read("config.json"), &read("tokenizer_config.json"));
    let tokenizer = read("tokenizer.json");
    std::thread::spawn(move || {
        let mut cut = true;
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let path = line.split(' ').nth(1).unwrap_or_default().to_string();
            let (mut from, mut token) = (0, false);
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h).unwrap() == 0 || h == "\r\n" {
                    break;
                }
                let (name, value) = h.split_once(':').unwrap();
                match name.to_ascii_lowercase().as_str() {
                    "range" => {
                        let r = value.trim().strip_prefix("bytes=").unwrap();
                        from = r.split('-').next().unwrap().parse().unwrap();
                    }
                    "authorization" => token = true,
                    _ => {}
                }
            }
            let with = if token { " with a token" } else { "" };
            requests
                .lock()
                .unwrap()
                .push(format!("{path} from {from}{with}"));
            let other = others.iter().find_map(|o| {
                let api = format!("/api/models/owner/{}?blobs=true", o.0);
                let file = format!("/owner/{}/resolve/c0ffee/", o.0);
                if path == api {
                    let files: Vec<String> = (o.2.iter())
                        .map(|f| format!(r#"{{"rfilename": "{f}"}}"#))
                        .collect();
                    let files = files.join(", ");
                    return Some(format!(
                        r#"{{{}, "sha": "c0ffee", "siblings": [{files}]}}"#,
                        o.1
                    ));
                }
                match path.strip_prefix(&file)? {
                    "config.json" => Some(o.3.clone()),
                    "tokenizer_config.json" => Some(o.4.clone()),
                    "tokenizer.json" => Some(tokenizer.clone()),
                    _ => None,
                }
            });
            let (status, body) = match path.as_str() {
                _ if other.is_some() => ("200 OK", other.unwrap().into_bytes()),
                // The copies with smaller weights come first, as often.
                p if p.starts_with("/api/models?search=") => {
                    let q4 = r#"{"id": "owner/q4", "pipeline_tag": "text-generation",
                                 "safetensors": {"parameters": {"U32": 5}}},"#;
                    let others = r#"
                        {"id": "owner/tiny", "gated": false, "pipeline_tag": "text-generation",
                         "safetensors": {"parameters": {"F32": 50000}}},
                        {"id": "owner/gated", "pipeline_tag": "any-to-any", "gated": "manual"},
                        {"id": "owner/phi", "pipeline_tag": "text-to-image"}]"#;
                    ("200 OK", format!("[{}{others}", q4.repeat(10)).into_bytes())
                }
                "/api/models/owner/tiny?blobs=true"
                | "/api/models/owner/tiny/revision/c0ffee?blobs=true" => {
                    ("200 OK", api.clone().into_bytes())
                }
                // An older commit with the same files, and one that is gone.
                "/api/models/owner/tiny/revision/01d?blobs=true" => {
                    ("200 OK", api.replace("c0ffee", "01d").into_bytes())
                }
                "/api/models/owner/tiny/revision/ab?blobs=true" => (
                    "200 OK",
                    br#"{"sha": "ab", "siblings": [{"rfilename": "config.json"}]}"#.to_vec(),
                ),
                p if p.starts_with("/api/models/owner/tiny/revision/") => ("404 Not Found", vec![]),
                "/api/models/owner/gated?blobs=true" => ("200 OK", gated.clone().into_bytes()),
                "/api/models/owner/bad?blobs=true"
                | "/api/models/owner/bad/revision/c0ffee?blobs=true" => {
                    ("200 OK", bad.clone().into_bytes())
                }
                p if p.starts_with("/owner/tiny/resolve/01d/")
                    || p.starts_with("/owner/tiny/resolve/c0ffee/")
                    || p.starts_with("/owner/bad/resolve/c0ffee/")
                    || p.starts_with("/owner/base/resolve/c0ffee/") =>
                {
                    let f = p.rsplit('/').next().unwrap();
                    let bytes = std::fs::read(dir.join(f)).unwrap();
                    if f == "model.safetensors" && cut {
                        cut = false;
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            bytes.len()
                        );
                        stream.write_all(head.as_bytes()).unwrap();
                        stream.write_all(&bytes[..bytes.len() / 2]).unwrap();
                        continue;
                    }
                    if from > 0 {
                        let range = format!("{from}-{}/{}", bytes.len() - 1, bytes.len());
                        let body = &bytes[from..];
                        let head = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {range}\r\n\
                             Content-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        stream.write_all(head.as_bytes()).unwrap();
                        stream.write_all(body).unwrap();
                        continue;
                    }
                    ("200 OK", bytes)
                }
                _ if path.starts_with("/owner/gated/") && token => ("403 Forbidden", vec![]),
                // Hugging Face answers 401 for a model that is not there.
                _ => ("401 Unauthorized", vec![]),
            };
            let head = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(head.as_bytes()).unwrap();
            stream.write_all(&body).unwrap();
        }
    });
    (url, log)
}

/// All files of a model come from the commit of the first one, also when a
/// later command brings the rest. Where that commit is unknown or gone, no
/// file of it stays.
#[test]
fn a_download_goes_on_from_the_same_commit() {
    if !have_curl() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-commit-{}", std::process::id()));
    tiny_chat_model(&dir);
    let model = dir.join("model");
    let (url, log) = fake_hub(&model);
    let config = std::fs::read(model.join("config.json")).unwrap();
    let files = [
        "tokenizer_config.json",
        "tokenizer.json",
        "config.json",
        "model.safetensors",
    ];
    for (began, commit) in [
        (Some("01d"), "01d"),
        (Some("c0ffee"), "c0ffee"),
        (Some("dead"), "c0ffee"),
        // A commit from before the model had its weights.
        (Some("ab"), "c0ffee"),
        // What frugl 0.5.13 leaves.
        (None, "c0ffee"),
    ] {
        let cache = dir.join(format!("cache-{}", began.unwrap_or("none")));
        let kept = cache.join("frugl/hf/owner/tiny");
        std::fs::create_dir_all(&kept).unwrap();
        std::fs::write(kept.join("mine.safetensors"), "mine").unwrap();
        std::fs::write(cache.join("other.safetensors"), "other").unwrap();
        let known = began == Some(commit);
        if !known {
            // The new commit has no such file.
            std::fs::write(kept.join("chat_template.jinja"), "old").unwrap();
            std::fs::write(kept.join("tokenizer.json.part"), "old").unwrap();
        }
        let first = if known { &config[..] } else { b"old" };
        std::fs::write(kept.join("config.json"), first).unwrap();
        if let Some(c) = began {
            std::fs::write(kept.join(".commit"), c).unwrap();
        }
        log.lock().unwrap().clear();
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["download", "owner/tiny"])
            .env("XDG_CACHE_HOME", &cache)
            .env("HF_ENDPOINT", &url)
            .env_remove("HF_TOKEN")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .output()
            .unwrap();
        assert!(out.status.success(), "{began:?}: {out:?}");
        let err = String::from_utf8(out.stderr).unwrap();
        let changed = "owner/tiny has changed on Hugging Face since its download began";
        assert_eq!(err.contains(changed), began == Some("01d"), "{err}");
        let asked = log.lock().unwrap().clone();
        let mut got: Vec<&str> = (asked.iter())
            .filter(|r| !r.starts_with("/api/"))
            .map(|r| r.split(' ').next().unwrap())
            .collect();
        got.dedup();
        let want: Vec<String> = (files.iter())
            .filter(|f| !(known && **f == "config.json"))
            .map(|f| format!("/owner/tiny/resolve/{commit}/{f}"))
            .collect();
        assert_eq!(got, want, "{began:?}");
        for f in files {
            let (a, b) = (std::fs::read(kept.join(f)), std::fs::read(model.join(f)));
            assert_eq!(a.unwrap(), b.unwrap(), "{began:?} {f}");
        }
        let now = std::fs::read_to_string(kept.join(".commit")).unwrap();
        assert_eq!(now, commit);
        assert!(!kept.join("chat_template.jinja").exists());
        assert!(!kept.join("tokenizer.json.part").exists());
        assert!(kept.join("mine.safetensors").exists());
        assert!(cache.join("other.safetensors").exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

const PARTS: [&str; 3] = [
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
];

/// Splits the weights of the model in `dir` across [`PARTS`], so that no part
/// holds the tensors of a layer that follow one another.
#[cfg(unix)]
fn split_weights(dir: &Path) {
    let whole = dir.join("model.safetensors");
    let mut st = frugl_train::safetensors::SafeTensors::open(&whole).unwrap();
    let (mut heads, mut data) = ([const { Vec::new() }; 3], [const { Vec::new() }; 3]);
    let mut map = Vec::new();
    for (i, t) in st.tensors.clone().iter().enumerate() {
        let k = 2 - i % 3;
        let from = data[k].len();
        let values = st.read(t).unwrap();
        data[k].extend(values.iter().flat_map(|v| v.to_le_bytes()));
        heads[k].push(format!(
            r#""{}": {{"dtype": "F32", "shape": {:?}, "data_offsets": [{from}, {}]}}"#,
            t.name,
            t.shape,
            data[k].len()
        ));
        map.push(format!(r#""{}": "{}""#, t.name, PARTS[k]));
    }
    for ((head, data), name) in heads.iter().zip(data).zip(PARTS) {
        let head = format!("{{{}}}", head.join(", "));
        let len = (head.len() as u64).to_le_bytes();
        std::fs::write(dir.join(name), [&len[..], head.as_bytes(), &data].concat()).unwrap();
    }
    let index = format!(r#"{{"weight_map": {{{}}}}}"#, map.join(", "));
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    std::fs::remove_file(whole).unwrap();
}

/// A run with weights on the disk brings the files of a model one at a time and
/// learns the same bits as from all of them, also when it goes on from a
/// checkpoint. It keeps no file that it brought and each that was there.
#[cfg(unix)]
#[test]
fn a_run_brings_the_files_of_its_model_one_at_a_time() {
    if !have_curl() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-one-{}", std::process::id()));
    tiny_chat_model(&dir);
    split_weights(&dir.join("model"));
    let (url, log) = fake_hub(&dir.join("model"));
    let run = |cache: &str, args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(args)
            .env("XDG_CACHE_HOME", dir.join(cache))
            .env("HF_ENDPOINT", &url)
            .env_remove("HF_TOKEN")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .output()
            .unwrap();
        let text = |b| String::from_utf8(b).unwrap();
        (out.status.success(), text(out.stdout), text(out.stderr))
    };
    let download = |cache: &str, id: &str, more: &[&str]| {
        let (ok, out, err) = run(cache, &[&["download", id], more].concat());
        assert!(ok, "{err}");
        let kept = std::path::PathBuf::from(out.trim_end());
        let config = kept.join("config.json").to_str().unwrap().to_string();
        let program = kept.join("l.frugl").to_str().unwrap().to_string();
        for f in ["train.jsonl", "val.jsonl"] {
            std::fs::copy(dir.join(f), kept.join(f)).unwrap();
        }
        let lora = ["--chat", "--lora", "4", "--weights", "q4", "--batch", "2"];
        let new = [
            &["new", &config],
            &lora[..],
            &["--context", "64", "-o", &program],
        ]
        .concat();
        let (ok, _, err) = run(cache, &new);
        assert!(ok, "{err}");
        kept
    };
    let train = |cache: &str, kept: &Path, steps: &str, save: &str, more: &[&str]| {
        let path = |f: &str| kept.join(f).to_str().unwrap().to_string();
        let (program, tokenizer, save) = (path("l.frugl"), path("tokenizer.json"), path(save));
        let args = ["train", &program, "--backend", "c", "--portable-gemm"];
        let files = ["--tokenizer", &tokenizer, "--save", &save, "--steps", steps];
        let small = ["--host-memory", "1MiB", "--sample", "0", "--no-check"];
        run(cache, &[&args[..], &files, &small, more].concat())
    };
    let losses = |out: &str| {
        let lines = out
            .lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>());
        (lines.filter(|w| w.first().is_some_and(|w| w.parse::<u32>().is_ok()) && w.len() < 5))
            .map(|w| w.join(" "))
            .collect::<Vec<_>>()
    };
    let whole = download("whole", "owner/tiny", &[]);
    let one = download("one", "owner/tiny", &["--no-weights"]);
    assert!(
        PARTS
            .iter()
            .all(|f| whole.join(f).exists() && !one.join(f).exists())
    );
    // One that the user has.
    std::fs::copy(whole.join(PARTS[1]), one.join(PARTS[1])).unwrap();
    let load = |kept: &Path| kept.join("a.ck").to_str().unwrap().to_string();
    let runs = [("whole", &whole), ("one", &one)].map(|(cache, kept)| {
        log.lock().unwrap().clear();
        let (ok, a, err) = train(cache, kept, "2", "a.ck", &[]);
        assert!(ok, "{a}{err}");
        assert_eq!(
            a.contains("the weights download one file at a time"),
            cache == "one"
        );
        let (ok, b, err) = train(cache, kept, "1", "b.safetensors", &["--load", &load(kept)]);
        assert!(ok, "{b}{err}");
        let saved = ["a.ck", "b.safetensors"].map(|f| std::fs::read(kept.join(f)).unwrap());
        (losses(&a), losses(&b), saved)
    });
    assert!(runs[0].0.len() >= 2, "{:?}", runs[0].0);
    assert!(runs[0] == runs[1], "{:?} {:?}", runs[0].0, runs[1].0);
    let asked = log.lock().unwrap().clone();
    assert!(!asked.iter().any(|r| r.contains(PARTS[1])), "{asked:?}");
    let left = |kept: &Path| PARTS.map(|f| kept.join(f).exists());
    assert_eq!(left(&one), [false, true, false]);
    assert!(!one.join(".one-at-a-time").exists());
    // Its first part does not match the SHA-256 that the listing has.
    let bad = download("one", "owner/bad", &["--no-weights"]);
    let (ok, _, err) = train("one", &bad, "2", "a.ck", &[]);
    assert!(!ok && err.contains("does not match the SHA-256"), "{err}");
    assert_eq!(
        err.matches("does not match the SHA-256").count(),
        2,
        "{err}"
    );
    assert!(!bad.join(".one-at-a-time").exists() && left(&bad) == [false; 3]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run with weights on the disk says how long a step takes and what it needs of
/// the disk before it gets the weights.
#[cfg(unix)]
#[test]
fn a_run_says_what_it_takes_before_it_gets_the_weights() {
    if !have_curl() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-cached-{}", std::process::id()));
    let config = include_str!("../../frugl-train/tests/qwen3_5_moe_config.json");
    let config = config.replace(r#""vocab_size": 32"#, r#""vocab_size": 259"#);
    tiny_chat_model_of(&dir, &config);
    split_weights(&dir.join("model"));
    let (url, log) = fake_hub(&dir.join("model"));
    let run = |args: &[&str]| {
        log.lock().unwrap().clear();
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(args)
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .env("HF_ENDPOINT", &url)
            .env_remove("HF_TOKEN")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .output()
            .unwrap();
        let text = |b| String::from_utf8(b).unwrap();
        assert!(out.status.success(), "{}", text(out.stderr));
        let asked = log.lock().unwrap().join(" ");
        (text(out.stdout), text(out.stderr), asked)
    };
    let (kept, _, asked) = run(&["download", "owner/tiny", "--no-weights"]);
    assert!(!asked.contains("-of-00003"), "{asked}");
    let kept = Path::new(kept.trim_end());
    for f in ["train.jsonl", "val.jsonl"] {
        std::fs::copy(dir.join(f), kept.join(f)).unwrap();
    }
    let path = |f: &str| kept.join(f).display().to_string();
    let (program, tokenizer, save) = (path("my.frugl"), path("tokenizer.json"), path("my.ck"));
    let new = ["new", "owner/tiny", "-o", &program, "--batch", "2"];
    let lora = ["--chat", "--lora", "2", "--weights", "q4"];
    run(&[&new[..], &lora, &["--context", "64"]].concat());
    let train = [
        "train",
        &program,
        "--tokenizer",
        &tokenizer,
        "--save",
        &save,
    ];
    let small = ["--backend", "c", "--host-memory", "800KiB", "--steps", "2"];
    let quick = ["--sample", "0", "--no-check"];
    let (out, _, asked) = run(&[&train[..], &small, &quick].concat());
    assert!(PARTS.iter().all(|f| asked.contains(f)), "{asked}");
    let at = |what: &str| {
        out.find(what)
            .unwrap_or_else(|| panic!("no {what:?} in {out}"))
    };
    assert!(at("the run takes ") < at("a step takes "));
    assert!(at("a step takes ") < at("the weights download one file at a time"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl download --weights q4` keeps only the rounded weights, beside the
/// original model, and a LoRA learns the same bits from both.
// Slow: a whole training run from the original files and one from the rounded ones.
#[test]
fn a_model_is_rounded_while_it_downloads() {
    if !have_curl() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-rounded-{}", std::process::id()));
    tiny_chat_model(&dir);
    let (url, _) = fake_hub(&dir.join("model"));
    let cache = dir.join("cache");
    let run = |args: &[&str], hub: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(args)
            .env("XDG_CACHE_HOME", &cache)
            .env("HF_ENDPOINT", hub)
            .env_remove("HF_TOKEN")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .output()
            .unwrap();
        let text = |b| String::from_utf8(b).unwrap();
        (out.status.success(), text(out.stdout), text(out.stderr))
    };
    let kept = cache.join("frugl").join("q4").join("owner").join("tiny");
    let (ok, out, err) = run(&["download", "owner/tiny", "--weights", "q4"], &url);
    assert!(ok, "{err}");
    assert_eq!(out, format!("{}\n", kept.display()));
    assert!(err.contains("Each file is rounded to q4"), "{err}");
    let mut left: Vec<_> = std::fs::read_dir(&kept)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    left.sort();
    let files = [
        ".commit",
        ".lock",
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ];
    assert_eq!(left, files);
    // The next time nothing is asked for.
    let (ok, again, err) = run(
        &["download", "owner/tiny", "--weights", "q4"],
        "http://127.0.0.1:9",
    );
    assert!(ok && err.is_empty(), "{err}");
    assert_eq!(again, out);

    let (ok, whole, err) = run(&["download", "owner/tiny"], &url);
    assert!(ok, "{err}");
    let folders = [Path::new(whole.trim_end()), &kept];
    let [whole, small] = folders.map(|d| std::fs::metadata(d.join(files[3])).unwrap().len());
    assert!(3 * small < whole, "{small} of {whole} bytes");
    let learned = folders.map(|d| {
        for f in ["train.jsonl", "val.jsonl"] {
            std::fs::copy(dir.join(f), d.join(f)).unwrap();
        }
        let path = |f: &str| d.join(f).to_str().unwrap().to_string();
        let (config, program, saved) = (path("config.json"), path("l.frugl"), path("l.ck"));
        let new = [
            "new",
            &config,
            "--chat",
            "--lora",
            "4",
            "--weights",
            "q4",
            "--batch",
            "2",
            "--context",
            "64",
            "-o",
            &program,
        ];
        let (ok, _, err) = run(&new, &url);
        assert!(ok, "{err}");
        let (tokenizer, log) = (path("tokenizer.json"), path("log"));
        let train = [
            "train",
            &program,
            "--backend",
            "interp",
            "--tokenizer",
            &tokenizer,
            "--steps",
            "3",
            "--sample",
            "0",
            "--log",
            &log,
            "--save",
            &saved,
        ];
        let (ok, out, err) = run(&train, &url);
        assert!(ok, "{out}{err}");
        // The third line names the files of the model that the LoRA is for.
        let saved = std::fs::read(saved).unwrap();
        let mut lines: Vec<_> = saved
            .splitn(4, |&b| b == b'\n')
            .map(<[u8]>::to_vec)
            .collect();
        assert!(lines.remove(2).starts_with(b"base "));
        let log = std::fs::read_to_string(path("log")).unwrap();
        let losses = log.lines().map(|l| {
            let l = frugl_train::json::Json::parse(l.as_bytes()).unwrap();
            ["loss", "val"].map(|k| format!("{:?}", l.get(k)))
        });
        (lines, losses.collect::<Vec<_>>())
    });
    assert_eq!(
        learned[0].1.len(),
        4,
        "the model before the first step and 3 steps"
    );
    assert!(
        learned[0] == learned[1],
        "{:?} {:?}",
        learned[0].1,
        learned[1].1
    );

    for (args, want) in [
        (
            ["--weights", "bf16"],
            "`--weights` of download is q4 or q8, not `bf16`",
        ),
        (["--wieghts", "q4"], "unknown option"),
    ] {
        let (ok, _, err) = run(&["download", "owner/tiny", args[0], args[1]], &url);
        assert!(!ok && err.contains(want), "{err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// After `kill` the curl of a download goes on for a while. The same command
/// waits for it, since two of them would write into one file.
#[cfg(unix)]
#[test]
fn a_killed_download_goes_on() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::process::Stdio;
    if !have_curl() {
        return;
    }
    let dir = folder("cli-orphan");
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "tie_word_embeddings": true, "vocab_size": 259, "hidden_act": "silu"}"#;
    let config = config.to_string() + &" ".repeat(100_000);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (sent, half) = std::sync::mpsc::channel();
    let (go, wait) = std::sync::mpsc::channel::<()>();
    let body = config.clone();
    std::thread::spawn(move || {
        let mut wait = Some(wait);
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut lines = BufReader::new(stream.try_clone().unwrap()).lines();
            let first = lines.next().unwrap().unwrap();
            let head: Vec<String> = (lines.map(|l| l.unwrap()))
                .take_while(|l| !l.is_empty())
                .collect();
            let list = format!(
                r#"{{"sha": "c0ffee", "siblings": [{{"rfilename": "config.json", "size": {}}}]}}"#,
                body.len()
            );
            let from = head.iter().find_map(|l| l.strip_prefix("Range: bytes="));
            let from = from.map_or(0, |r| r.trim_end_matches('-').parse().unwrap());
            let (status, bytes) = match first.contains(" /api/") {
                true => ("200 OK".to_string(), &list[..]),
                false if from == 0 => ("200 OK".into(), &body[..]),
                false => (
                    format!(
                        "206 Partial Content\r\nContent-Range: bytes {from}-{}/{}",
                        body.len() - 1,
                        body.len()
                    ),
                    &body[from..],
                ),
            };
            let (a, b) = bytes.split_at(bytes.len() / 2);
            let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}", bytes.len());
            let _ = write!(stream, "{head}\r\nConnection: close\r\n\r\n{a}");
            // The first download waits in the middle.
            if !first.contains(" /api/")
                && let Some(wait) = wait.take()
            {
                let (sent, b) = (sent.clone(), b.to_string());
                std::thread::spawn(move || {
                    sent.send(()).unwrap();
                    let _ = wait.recv();
                    let _ = stream.write_all(b.as_bytes());
                });
                continue;
            }
            let _ = stream.write_all(b.as_bytes());
        }
    });
    let start = || {
        Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["new", "owner/tiny", "-o", "tiny.frugl"])
            .current_dir(&dir)
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .env("HF_ENDPOINT", &url)
            .env_remove("HF_TOKEN")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let mut first = start();
    half.recv().unwrap();
    first.kill().unwrap();
    first.wait().unwrap();
    let mut second = start();
    let mut err = BufReader::new(second.stderr.take().unwrap());
    let mut line = String::new();
    err.read_line(&mut line).unwrap();
    drop(go);
    err.read_to_string(&mut line).unwrap();
    assert!(second.wait().unwrap().success(), "{line}");
    assert!(
        line.starts_with("Another frugl is downloading owner/tiny. Waiting"),
        "{line}"
    );
    let kept = dir.join("cache/frugl/hf/owner/tiny/config.json");
    assert!(std::fs::read_to_string(kept).unwrap() == config);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Hugging Face answers 429 after many downloads from one network. frugl waits
/// for a moment and goes on.
#[test]
fn a_busy_hub_is_asked_again() {
    use std::io::{BufRead, BufReader, Write};
    if !have_curl() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-busy-{}", std::process::id()));
    tiny_chat_model(&dir);
    let config = std::fs::read_to_string(dir.join("model/config.json")).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let mut busy = true;
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut lines = BufReader::new(stream.try_clone().unwrap()).lines();
            let first = lines.next().unwrap().unwrap();
            lines
                .map(|l| l.unwrap())
                .take_while(|l| !l.is_empty())
                .count();
            let size = config.len();
            let (status, body) = match first.contains(" /api/") {
                true => (
                    "200 OK",
                    format!(
                        r#"{{"sha": "c0ffee", "siblings": [{{"rfilename": "config.json", "size": {size}}}]}}"#
                    ),
                ),
                false if std::mem::take(&mut busy) => ("429 Too Many Requests", "busy".into()),
                false => ("200 OK", config.clone()),
            };
            let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}", body.len());
            let _ = write!(stream, "{head}\r\nConnection: close\r\n\r\n{body}");
        }
    });
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["new", "owner/tiny", "-o", "tiny.frugl"])
        .current_dir(&dir)
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .env("HF_ENDPOINT", &url)
        .env_remove("HF_TOKEN")
        .env_remove("HF_HOME")
        .env_remove("HF_HUB_CACHE")
        .output()
        .unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "{err}");
    let wait = "  the server is busy, so frugl goes on in 5 seconds\n";
    assert!(err.contains(wait), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl chat` given a Hugging Face id downloads the model to the cache
/// and uses it from there. A download that stops resumes where it
/// stopped, a directory named like the id comes first, and a gated or
/// unknown model is an error that says what to do. `frugl serve` refuses
/// a model that does not fit before its weights download. A model and a
/// token that Hugging Face's own library keeps are used.
#[test]
fn a_hugging_face_id_downloads_the_model() {
    if !have_curl() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-hub-{}", std::process::id()));
    tiny_chat_model(&dir);
    let model = dir.join("model");
    let (url, log) = fake_hub(&model);
    let cache = dir.join("cache");
    let run = |args: &[&str], hub: &str, token: Option<&str>| {
        use std::io::Write;
        use std::process::Stdio;
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.args(args)
            .current_dir(&dir)
            .env("XDG_CACHE_HOME", &cache)
            .env("HF_ENDPOINT", hub)
            .env_remove("HF_TOKEN")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE");
        if let Some(t) = token {
            c.env("HF_TOKEN", t);
        }
        let mut child = c
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let _ = child.stdin.take().unwrap().write_all(b"ping\n");
        let out = child.wait_with_output().unwrap();
        let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
        (out.status.success(), text(out.stdout), text(out.stderr))
    };
    let chat = [
        "chat",
        "owner/tiny",
        "--backend",
        "interp",
        "--temperature",
        "0",
    ];
    // The start of a file cannot be longer than the file, so it is not used.
    let kept = cache.join("frugl").join("hf").join("owner").join("tiny");
    std::fs::create_dir_all(&kept).unwrap();
    let long = std::fs::read(model.join("config.json")).unwrap().len() + 1;
    std::fs::write(kept.join("config.json.b10b.part"), vec![b' '; long]).unwrap();
    // serve refuses a model that does not fit before its weights download.
    let small = [
        "serve",
        "owner/tiny",
        "--backend",
        "interp",
        "--memory",
        "1KiB",
    ];
    let (ok, _, err) = run(&small, &url, None);
    assert!(!ok);
    assert!(err.contains("error: the model does not fit in 1"), "{err}");
    let asked = log.lock().unwrap().clone();
    assert!(
        asked.iter().all(|r| !r.contains("model.safetensors")),
        "{asked:?}"
    );

    // An adapter that the model does not take is refused before too.
    use frugl_train::safetensors::{Out, write};
    let adapter = dir.join("adapter");
    std::fs::create_dir_all(&adapter).unwrap();
    let config = r#"{"base_model_name_or_path": "owner/tiny", "r": 2, "lora_alpha": 2}"#;
    std::fs::write(adapter.join("adapter_config.json"), config).unwrap();
    for (layer, wide, why) in [
        (1, 48, "is [2, 48] and the program needs [2, 32]"),
        (7, 32, "has no LoRA for `base_model.model.model.layers.7."),
    ] {
        let tensor = |ab: &str, shape: [usize; 2]| Out {
            name: format!("base_model.model.model.layers.{layer}.mlp.up_proj.lora_{ab}.weight"),
            shape: shape.to_vec(),
            data: Box::new(move || Ok(vec![0.0; shape[0] * shape[1]].into())),
        };
        let file = std::fs::File::create(adapter.join("adapter_model.safetensors"));
        let tensors = [tensor("A", [2, wide]), tensor("B", [64, 2])];
        write(&mut file.unwrap(), &[], &tensors).unwrap();
        for args in [
            &["chat", "adapter", "--backend", "interp"][..],
            &["serve", "adapter", "--backend", "interp"],
            &["new", "adapter", "-o", "more.frugl"],
        ] {
            let (ok, _, err) = run(args, &url, None);
            assert!(!ok && err.contains(why), "{args:?} {err}");
            assert!(err.contains("The adapter is for another model"), "{err}");
        }
    }
    // One that is on Hugging Face says how to get its folder.
    let (ok, _, err) = run(&["chat", "owner/lora"], &url, None);
    assert!(
        !ok && err.contains("hf download owner/lora --local-dir lora"),
        "{err}"
    );
    let asked = log.lock().unwrap().clone();
    assert!(
        asked.iter().all(|r| !r.contains("model.safetensors")),
        "{asked:?}"
    );

    // A download that stops resumes on its own where it stopped.
    let (ok, out, err) = run(&chat, &url, None);
    assert!(ok, "{err}");
    assert_eq!(out, "pong\n");
    assert!(
        err.starts_with(&format!(
            "Downloading owner/tiny to {}. If it stops, run the same command again to resume.\n",
            kept.display()
        )),
        "{err}"
    );
    assert!(err.contains("\nThe weights are "), "{err}");
    // That is no failure and does not read like one.
    let on = " are here and the rest follows over a new connection\n";
    assert!(err.contains(on), "{err}");
    assert!(!err.contains("stopped"), "{err}");
    assert!(err.contains(", resuming at "), "{err}");
    let half = std::fs::metadata(model.join("model.safetensors"))
        .unwrap()
        .len()
        / 2;
    let resumed = format!("/owner/tiny/resolve/c0ffee/model.safetensors from {half}");
    assert!(log.lock().unwrap().contains(&resumed), "{:?}", log.lock());
    for f in [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ] {
        let (a, b) = (std::fs::read(kept.join(f)), std::fs::read(model.join(f)));
        assert_eq!(a.unwrap(), b.unwrap(), "{f}");
    }
    let mut left: Vec<_> = std::fs::read_dir(&kept)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    left.sort();
    assert_eq!(
        left,
        [
            ".commit",
            ".lock",
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json"
        ]
    );

    // Then chat, new and download read the cache without asking Hugging
    // Face.
    let offline = "http://127.0.0.1:9";
    let (ok, out, err) = run(&["download", "owner/tiny"], offline, None);
    assert!(ok, "{err}");
    assert_eq!((out, err), (format!("{}\n", kept.display()), String::new()));
    let (ok, out, err) = run(&chat, offline, None);
    assert!(ok, "{err}");
    assert_eq!((out.as_str(), err.as_str()), ("pong\n", ""));
    let (ok, _, err) = run(&["new", "owner/tiny", "-o", "again.frugl"], offline, None);
    assert!(ok, "{err}");

    // A directory comes before an id with the same spelling.
    std::fs::create_dir_all(dir.join("owner/local")).unwrap();
    for f in [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ] {
        std::fs::copy(model.join(f), dir.join("owner/local").join(f)).unwrap();
    }
    let local = [
        "chat",
        "owner/local",
        "--backend",
        "interp",
        "--temperature",
        "0",
    ];
    let (ok, out, err) = run(&local, offline, None);
    assert!(ok, "{err}");
    assert_eq!(out, "pong\n");

    let gated = ["chat", "owner/gated", "--backend", "interp"];
    let (ok, _, err) = run(&gated, &url, None);
    assert!(!ok);
    assert!(
        err.ends_with(&format!(
            "error: owner/gated is gated: accept its license at {url}/owner/gated and set \
             HF_TOKEN to an access token from {url}/settings/tokens\n"
        )),
        "{err}"
    );
    let (ok, _, err) = run(&gated, &url, Some("hf_secret"));
    assert!(!ok);
    assert!(
        err.ends_with(&format!(
            "error: owner/gated is gated and HF_TOKEN cannot read it: accept its license at \
             {url}/owner/gated with the account of the token\n"
        )),
        "{err}"
    );
    assert!(!err.contains("hf_secret"));

    let (ok, _, err) = run(&["serve", "owner/none", "--backend", "interp"], &url, None);
    assert!(!ok);
    assert_eq!(
        err,
        "error: no directory owner/none here, and Hugging Face has no public model owner/none. \
         Check the spelling, or set HF_TOKEN for a private model\n"
    );
    let (ok, _, err) = run(&chat, offline, None);
    assert!(ok, "{err}");

    // A base model without a chat template downloads too.
    let (ok, out, err) = run(&["download", "owner/base"], &url, None);
    assert!(ok, "{err}");
    let base = kept.with_file_name("base");
    assert_eq!(out, format!("{}\n", base.display()));
    assert!(base.join("model.safetensors").is_file());
    // It brings the chat template of a chat model that lacks only that.
    std::fs::remove_file(kept.join("tokenizer_config.json")).unwrap();
    let (ok, out, err) = run(&["download", "owner/tiny"], offline, None);
    assert!(!ok && out.is_empty(), "{out}{err}");
    assert!(
        err.contains("lacks tokenizer_config.json or chat_template.jinja"),
        "{err}"
    );
    let (ok, _, err) = run(&["download", "owner/tiny"], &url, None);
    assert!(ok && kept.join("tokenizer_config.json").is_file(), "{err}");

    // curl does not read brackets in a name as a range of names.
    let (ok, ..) = run(&["download", "owner/none"], &format!("{url}/[1-9]"), None);
    assert!(!ok);
    let last = log.lock().unwrap().last().cloned();
    let asked = "/[1-9]/api/models/owner/none?blobs=true from 0";
    assert_eq!(last.as_deref(), Some(asked));

    // Weights that do not match their SHA-256 are deleted, not used.
    let (ok, _, err) = run(&["chat", "owner/bad", "--backend", "interp"], &url, None);
    assert!(!ok);
    assert!(
        err.ends_with(
            "error: the download of model.safetensors does not match the SHA-256 that Hugging \
             Face lists for it, so frugl deleted it. Run the same command again to download it \
             again\n"
        ),
        "{err}"
    );
    let bad = cache.join("frugl/hf/owner/bad");
    let mut left: Vec<_> = std::fs::read_dir(&bad)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    left.sort();
    assert_eq!(
        left,
        [
            ".commit",
            ".lock",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json"
        ]
    );

    // A model in the cache of Hugging Face's library is used from there.
    let hf = cache.join("huggingface");
    let repo = hf.join("hub/models--owner--cached");
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), "abc123").unwrap();
    let snapshot = repo.join("snapshots/abc123");
    std::fs::create_dir_all(&snapshot).unwrap();
    for f in [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ] {
        std::fs::copy(model.join(f), snapshot.join(f)).unwrap();
    }
    let cached = [
        "chat",
        "owner/cached",
        "--backend",
        "interp",
        "--temperature",
        "0",
    ];
    let (ok, out, err) = run(&cached, offline, None);
    assert!(ok, "{err}");
    assert_eq!((out.as_str(), err.as_str()), ("pong\n", ""));
    assert!(!cache.join("frugl/hf/owner/cached").exists());

    // So is the token that `hf auth login` keeps there, which no message
    // shows.
    std::fs::write(hf.join("token"), "hf_secret\n").unwrap();
    let (ok, _, err) = run(&gated, &url, None);
    assert!(!ok);
    assert!(
        err.ends_with(&format!(
            "error: owner/gated is gated and the token in {} cannot read it: accept its \
             license at {url}/owner/gated with the account of the token\n",
            hf.join("token").display()
        )),
        "{err}"
    );
    assert!(!err.contains("hf_secret"));
    // chat says so of a model that is larger than all the memory and
    // goes on.
    let (_, _, err) = run(&["chat", "owner/huge", "--backend", "interp"], &url, None);
    assert!(err.contains("note: the model does not fit in "), "{err}");
    assert!(err.contains(", all the memory there is: "), "{err}");
    assert!(err.contains("Ctrl-C stops the download\n"), "{err}");
    let weights = "/owner/huge/resolve/";
    let asked = log.lock().unwrap().clone();
    assert!(
        (asked.iter()).any(|r| r.contains(weights) && r.contains("model.safetensors")),
        "{asked:?}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A locked file is asked for once. curl 8.7.1 of macOS ends an HTTP error
/// over HTTP/2 with the exit code of a broken connection, which a curl that
/// does the same over HTTP/1.1 stands in for here.
#[cfg(unix)]
#[test]
fn an_http_error_is_not_resumed() {
    use std::os::unix::fs::PermissionsExt;
    if !have_curl() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-http-{}", std::process::id()));
    tiny_chat_model(&dir);
    let (url, log) = fake_hub(&dir.join("model"));
    let path = std::env::var("PATH").unwrap();
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let curl = format!(
        "#!/bin/sh\nPATH='{path}' curl \"$@\"\ncode=$?\n[ $code = 22 ] && exit 56\nexit $code\n"
    );
    std::fs::write(bin.join("curl"), curl).unwrap();
    std::fs::set_permissions(bin.join("curl"), PermissionsExt::from_mode(0o755)).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["download", "owner/gated"])
        .env("PATH", format!("{}:{path}", bin.display()))
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .env("HF_ENDPOINT", &url)
        .env_remove("HF_TOKEN")
        .env_remove("HF_HOME")
        .env_remove("HF_HUB_CACHE")
        .output()
        .unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("error: owner/gated is gated: "), "{err}");
    assert!(!err.contains("new connection"), "{err}");
    let asked = log.lock().unwrap().clone();
    let files = asked.iter().filter(|r| r.contains("/resolve/")).count();
    assert_eq!(files, 1, "{asked:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Writes a copy of the program at `path`, with `to` for `from`, next to
/// it as NAME.frugl and returns its path.
fn src_with(path: &str, name: &str, from: &str, to: &str) -> String {
    let src = std::fs::read_to_string(path).unwrap();
    assert!(src.contains(from), "{from}");
    let out = Path::new(path).with_file_name(format!("{name}.frugl"));
    std::fs::write(&out, src.replace(from, to)).unwrap();
    out.to_str().unwrap().to_string()
}

/// Runs `frugl new DATA --job ...` in `dir`, where the file `data` has
/// `text`.
fn new_job(dir: &Path, data: &str, text: &[u8], args: &[&str]) -> Output {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(data), text).unwrap();
    Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["new", data].iter().chain(args))
        .current_dir(dir)
        .output()
        .unwrap()
}

/// The stdout of a run that succeeds.
fn stdout(out: Output) -> String {
    assert!(out.status.success(), "{out:?}");
    String::from_utf8(out.stdout).unwrap()
}

/// The command of `text` that starts with or pipes into `frugl {cmd}`.
fn command_of<'a>(text: &'a str, cmd: &str) -> &'a str {
    let is = |l: &&str| l.starts_with("  ") && l.contains(&format!("frugl {cmd} "));
    text.lines().find(is).expect(text).trim()
}

/// Trains with the commands that `said` has, and `more` options, and gives
/// all that the run printed.
#[cfg(unix)]
fn train_as_told(dir: &Path, said: &str, more: &str) -> String {
    let train = command_of(said, "train");
    paste(dir, &format!("{train} --detach{more}"));
    let status = command_of(said, "status");
    while paste(dir, status).starts_with("running") {}
    let folder = train.strip_prefix("frugl train ").unwrap();
    assert_eq!(status, format!("frugl status {folder} --wait 60"));
    paste(dir, &format!("cat {folder}/*.out"))
}

/// Runs `command` as a person who pastes it in a shell in `dir`.
#[cfg(unix)]
fn paste(dir: &Path, command: &str) -> String {
    let bin = Path::new(env!("CARGO_BIN_EXE_frugl")).parent().unwrap();
    let path = std::env::var("PATH").unwrap();
    let out = Command::new("sh")
        .args(["-c", command])
        .env("PATH", format!("{}:{path}", bin.display()))
        .current_dir(dir)
        .output()
        .unwrap();
    stdout(out)
}

/// Texts of two kinds, `n` of each.
fn two_labels(n: usize) -> String {
    (0..n)
        .map(|i| format!("cat number {i} says miau,cat\ndog number {i} barks,dog\n"))
        .collect()
}

/// A label that somebody refused is a wrong one, so `--job labels` and `--job
/// fields` leave it out as `--job answers` does.
#[test]
fn new_job_learns_no_refused_label() {
    let dir = std::env::temp_dir().join(format!("frugl-job-refused-{}", std::process::id()));
    untrained_model(&dir);
    let rows = two_labels(30).replace(",cat\n", ",cat,yes\n");
    let rows = rows.replace(",dog\n", ",dog,yes\n");
    let wrong: String = (0..9)
        .map(|i| format!("cat number {i} sleeps,dog,no\n"))
        .collect();
    let csv = format!("text,label,accepted\n{rows}{wrong}");
    for job in ["labels", "fields"] {
        let args = [
            "--job", job, "--label", "label", "--model", "model", "-o", job,
        ];
        let said = stdout(new_job(&dir, "d.csv", csv.as_bytes(), &args));
        assert!(said.contains("Left out 9 rows (lines 62, 63, "), "{said}");
        for (name, n) in [("train.jsonl", 48), ("val.jsonl", 12)] {
            let rows = contents(&dir.join(job).join(name));
            assert_eq!(rows.len(), n);
            assert!(!rows.iter().any(|c| c[1].contains("sleeps")));
        }
    }
    // The column can be what the model learns.
    let args = ["--job", "labels", "--label", "accepted", "--model", "model"];
    let said = stdout(new_job(
        &dir,
        "d.csv",
        csv.as_bytes(),
        &[&args[..], &["-o", "x"]].concat(),
    ));
    assert!(!said.contains("Left out"), "{said}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The conversations of a file, each as its messages' contents.
fn contents(path: &Path) -> Vec<Vec<String>> {
    let chats = frugl_train::read_chats(path).unwrap();
    let texts = |c: frugl_train::Conversation| c.messages.into_iter().map(|m| m.content);
    chats.into_iter().map(|c| texts(c).collect()).collect()
}

/// Every problem of a data file is an error that names the line and says
/// what to do, before any model is needed. It writes nothing.
#[test]
fn new_with_a_job_says_what_is_wrong_with_the_data() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-job-bad-{}", std::process::id()));
    let head = "text,label\n";
    let good = head.to_string() + &two_labels(10);
    let chat = r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}"#;
    let objects = |label: &str| {
        let row = |i| format!("{{\"text\": \"t{i}\", \"{label}\": \"{}\"}}\n", i % 2);
        (0..20).map(row).collect::<String>()
    };
    let cases: Vec<(&str, Vec<u8>, &str, &[&str])> = vec![
        (
            "a.csv",
            b"PK\x03\x04..".to_vec(),
            "labels",
            &["the Excel file is damaged"],
        ),
        (
            "a.xls",
            b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1\0".to_vec(),
            "labels",
            &["Excel", "save the table as CSV"],
        ),
        (
            "a.csv",
            b"\xff\xfet\0e\0x\0t\0".to_vec(),
            "labels",
            &["a.csv is in UTF-16", "iconv -f UTF-16 -t UTF-8 a.csv"],
        ),
        // Without a mark its bytes are UTF-8 too.
        (
            "a.csv",
            good.bytes().flat_map(|b| [b, 0]).collect(),
            "labels",
            &["a.csv is in UTF-16", "iconv -f UTF-16LE -t UTF-8 a.csv"],
        ),
        // The ending in capitals makes it a table too.
        ("A.CSV", b"[{}]".to_vec(), "tiny", &["one JSON list"]),
        (
            "a.csv",
            b"text,label\nd\xe9j\xe0,b\n".to_vec(),
            "labels",
            &["a.csv line 2 ", "UTF-8", "iconv -f WINDOWS-1252"],
        ),
        (
            "a.json",
            b"[{}]".to_vec(),
            "labels",
            &["one JSON list", "jq -c '.[]' a.json > data.jsonl"],
        ),
        ("a.csv", b" \n".to_vec(), "labels", &["a.csv is empty"]),
        // As a table this would take 32 bytes for each of 10^10 cells.
        (
            "a.jsonl",
            (0..100_000)
                .map(|i| format!("{{\"k{i}\":1}}\n"))
                .collect::<String>()
                .into(),
            "labels",
            &["the 100000 objects of a.jsonl have 100000 different names"],
        ),
        (
            "a.csv",
            b"text\none\n".to_vec(),
            "labels",
            &["one column", "text,label"],
        ),
        (
            "a.csv",
            (good.clone() + "\"open,cat\nx,dog\n").into(),
            "labels",
            &["line 22: a quoted text starts here and never ends"],
        ),
        (
            "a.csv",
            (good.clone() + "\"say \\\"hi\\\" now\",cat\n").into(),
            "labels",
            &[
                "Line 22: a quoted text ends and more text follows it",
                "\"say \"\"hi\"\" now\"",
                "--skip-bad",
            ],
        ),
        // One that ends in a later line may have good rows in it, which
        // --skip-bad would lose.
        (
            "a.csv",
            (good.clone() + "\"open,cat\ngood,dog\n\"next, x\",cat\n").into(),
            "labels",
            &["line 22: a quoted text ends", "Lines 22 to 24 are one row until then"],
        ),
        (
            "a.csv",
            (good.clone() + "\"open,cat\ngood,dog\na pipe of 5\",x,dog\n").into(),
            "labels",
            &["Line 22: there are 3 cells", "This row goes on to line 24, so look for a missing \""],
        ),
        (
            "a.csv",
            (good.clone() + "\"Hello\" she said,\"cat\ngood,dog\n").into(),
            "labels",
            &["line 22: a quoted text starts here and never ends"],
        ),
        // Leaving out the names alone would swap the rows below them.
        (
            "a.csv",
            (good.clone() + "label,text\ncat,a\n").into(),
            "labels",
            &["line 22: this line names the columns in another order"],
        ),
        // The first line names the separator, so the commas cut nothing.
        (
            "a.csv",
            ("sep=;\ntext, short;label\n".to_string()
                + &two_labels(10).replace(",cat", ", eh;cat").replace(",dog", ", eh;dog")
                + "a;b;c\n")
                .into(),
            "labels",
            &["Line 23: there are 3 cells", "a text that has a semicolon in it"],
        ),
        // Two files joined into one, each with a mark.
        (
            "a.csv",
            format!("\u{feff}{good}\u{feff}{good}").into(),
            "labels",
            &["Line 22: this line names the columns again", "--skip-bad"],
        ),
        // Lines that can be left out.
        (
            "a.csv",
            (good.clone() + ",cat\nx, \n,\na,b,c\n").into(),
            "labels",
            &[
                // Line 24 has no text in any column, so it is no row.
                // Line 23 has no label yet, which is no problem.
                "2 rows have a problem in a.csv",
                "Line 22: the text is empty.",
                "Line 25: there are 3 cells and line 1 names 2 columns. Put double quotes",
                "\n  frugl new a.csv --job labels -o out --skip-bad\n",
            ],
        ),
        (
            "a.jsonl",
            (objects("label")
                + "{\"text\": \n[1]\n{\"text\": [1], \"label\": \"0\"}\n{\"label\": \"1\"}\n")
                .into(),
            "labels",
            &[
                "Line 21: this is not one whole JSON",
                "Line 22: this is not a JSON object",
                "Line 23: \"text\" is a list. Write one text there, such as the first one of the \
                 list.",
                "Line 24: the text is empty",
            ],
        ),
        (
            "a.jsonl",
            format!("{chat}\n{{\"messages\": []}}\n{{\"text\": 1}}\n{}", chat.replace("\"b\"", "\"\""))
                .into(),
            "answers",
            &[
                "Line 4: the answer is empty.",
                "Line 2: the last message must be an answer",
                "Line 3: there is no list called \"messages\"",
            ],
        ),
        (
            "a.jsonl",
            "{\n  \"text\": \"a\",\n".into(),
            "labels",
            &[
                "no line of a.jsonl is a JSON object with names, such as {\"text\": ",
                " Line 1: ",
            ],
        ),
        // A row that is not whole takes no other with it.
        (
            "a.jsonl",
            "{\"text\": \"a\", \"label\": \"b\"\n{\"text\": \"a\", \"label\": \"b\"}\n{\"text\": 1}}\n".into(),
            "labels",
            &["2 rows have a problem", "Line 1: ", "Line 3: "],
        ),
        // Objects of several lines, one of them not whole.
        (
            "a.jsonl",
            "{\n  \"text\": \"a {\",\n  \"label\": \"b\"\n}\n{\n  \"text\": \"a\",\n}\n".into(),
            "labels",
            &["1 row has a problem", "Line 5: "],
        ),
        // What an OpenAI fine-tuning file may have and frugl refuses.
        (
            "a.jsonl",
            [
                chat.replace("\"a\"}", "\"a\", \"name\": \"x\"}"),
                chat.replace("\"user\"", "\"developer\""),
                chat.replace("\"a\"", r#"[{"type": "text", "text": "a"}]"#),
                chat.replace("\"a\"", r#"[{"type": "image_url", "image_url": {}}]"#),
                chat.replace("\"b\"", "\"b\", \"weight\": 2"),
                chat.replace("\"b\"", "\"b\", \"weight\": 0"),
            ]
            .join("\n")
            .into(),
            "answers",
            &[
                "6 rows have a problem in a.jsonl, so nothing was written:",
                "Line 1: message 1: \"name\" is not supported in a message of the role \"user\". \
                 Remove it.",
                "Line 2: message 1: the role \"developer\" is not system, user, assistant or tool. \
                 Write it as \"system\".",
                "Line 3: message 1: \"content\" is a list of parts. Write their text as one string.",
                "Line 4: message 1: \"content\" has a part of the type \"image_url\" and only text \
                 works here. \"frugl train\" learns from pictures with the program that \
                 \"frugl new MODEL --chat --images\" writes.",
                "Line 5: message 2: \"weight\" must be 0 or 1: 0 for a reply that is only context",
                "\n  frugl new a.jsonl --job answers -o out --skip-bad\n",
            ],
        ),
        (
            "a.jsonl",
            chat.replace("{\"messages\"", "{\"tools\": [{}], \"messages\"")
                .into(),
            "labels",
            &[
                "Line 1: \"tools\", \"tool_calls\" and the role \"tool\" do not go with --job \
                 labels. Leave this conversation out.",
                " --skip-bad\n",
            ],
        ),
        (
            "a.jsonl",
            r#"{"input": {"messages": []}, "preferred_output": [], "non_preferred_output": []}"#
                .into(),
            "answers",
            &[
                "a.jsonl is a preference (DPO) file: its lines have \"preferred_output\"",
                "\n  jq -c 'select(.preferred_output) | {messages: (.input.messages + \
                 .preferred_output)}' a.jsonl > chats.jsonl\n",
            ],
        ),
        (
            "chats.jsonl",
            r#"{"conversations": [{"from": "human", "value": "a"}, {"from": "gpt", "value": "b"}]}"#
                .into(),
            "answers",
            &[
                "chats.jsonl has \"conversations\" and frugl reads \"messages\"",
                ". == \"\"))' chats.jsonl > chats-2.jsonl\n",
            ],
        ),
        // A conversation without a turn is one of the same format.
        (
            "chats.jsonl",
            concat!(
                r#"{"conversations": [{"from": "human", "value": "a"}, {"from": "gpt", "value": "b"}]}"#,
                "\n",
                r#"{"conversations": []}"#
            )
            .into(),
            "answers",
            &["chats.jsonl has \"conversations\" and frugl reads \"messages\""],
        ),
        // A column without a turn does not hide what the row says.
        (
            "rows.jsonl",
            r#"{"instruction": "a", "output": "b", "conversations": []}"#.into(),
            "answers",
            &["rows.jsonl has \"instruction\" and \"output\" and frugl reads"],
        ),
        // jq would stop at the second line and lose the third.
        (
            "chats.jsonl",
            concat!(
                r#"{"conversations": [{"from": "human", "value": "a"}]}"#,
                "\n{\n",
                r#"{"conversations": [{"from": "human", "value": "a"}]}"#
            )
            .into(),
            "answers",
            &["error: chats.jsonl line 2: ", "Repair the line or take it out\n"],
        ),
        (
            "chats.jsonl",
            r#"{"conversations": [{"speaker": "human", "content": "a"}]}"#.into(),
            "answers",
            &["frugl cannot tell which column of chats.jsonl"],
        ),
        (
            "orders.csv",
            "request,people,place\nA table for two in Rome please,two,Rome\n".into(),
            "fields",
            &["\n  frugl new orders.csv --job fields --text request --label people --label place -o"],
        ),
        (
            "a.csv",
            (good.clone() + "dog number 3 barks,cat\n").into(),
            "labels",
            &[
                "2 rows have",
                "Line 9: the same text has the label \"dog\" here and \"cat\" on line 22.",
                "Line 22: ",
            ],
        ),
        (
            "a.csv",
            "text,a,b\nx,1,2\nx,1,3\n".into(),
            "fields",
            &["Line 2: the same text has other fields on line 3"],
        ),
        (
            "a.csv",
            "question,answer\nx,1\nx,2\n".into(),
            "tiny",
            &["Line 2: the same question has another answer on line 3"],
        ),
        (
            "a.txt",
            "a? > b\nc? > d\ne? f\n".into(),
            "tiny",
            &["Line 3: no question and answer with \" > \" between them"],
        ),
        // Rows that are not enough or not labels.
        (
            "a.csv",
            (head.to_string() + &two_labels(3) + &two_labels(3)).into(),
            "labels",
            &["6 different rows", "at least 10"],
        ),
        (
            "a.csv",
            (head.to_string() + &two_labels(20).replace(",dog", ",cat")).into(),
            "labels",
            &["every row of a.csv has the label \"cat\""],
        ),
        (
            "a.csv",
            (0..20)
                .fold(head.to_string(), |s, i| s + &format!("t{i},l{i}\n"))
                .into(),
            "labels",
            &["20 different labels on 20 rows", "--job answers -o out"],
        ),
        (
            "a.txt",
            "Once upon a time.".into(),
            "tiny",
            &["has 17 characters", "at least 2000"],
        ),
        // Columns.
        (
            "a.csv",
            "id,subject,body,kind\n1,one,a long text here,x\n".into(),
            "labels",
            &[
                "which column of a.csv is the label. Its columns are id, subject, body and kind.",
                "\n  frugl new a.csv --job labels --text body --label kind -o out\n",
            ],
        ),
        (
            "a.jsonl",
            objects("kind of")
                .replace("\"text\"", "\"words\"")
                .replace('}', ", \"n\": 1}")
                .into(),
            "labels",
            &[
                "is the text and which is the label. Its columns are words, kind of and n.",
                "--text words --label 'kind of'",
            ],
        ),
        (
            "a.csv",
            ("where is it?,delivery\n".to_string() + &two_labels(10)).into(),
            "labels",
            &[
                "has to name its columns and looks like a row",
                "\n  (echo 'text,label' && cat a.csv) > named.csv\n",
            ],
        ),
        (
            "a.csv",
            ("sep=|\nwhere is it?|delivery\n".to_string() + &two_labels(10).replace(',', "|"))
                .into(),
            "labels",
            &["\n  (echo 'sep=|' && echo 'text|label' && tail -n +2 a.csv) > named.csv\n"],
        ),
        (
            "a.csv",
            two_labels(10).into(),
            "labels",
            &["looks like a row"],
        ),
        (
            "a.csv",
            format!("where it is,{}\nwhat,that\n", "on the shelf ".repeat(5)).into(),
            "answers",
            &["looks like a row"],
        ),
        (
            "a.csv",
            "review,comment,label\na,b,x\n".into(),
            "labels",
            &["which column of a.csv is the text. Its columns are review, comment and label."],
        ),
        (
            "a.csv",
            "text,x,x\na,b,c\n".into(),
            "fields",
            &["two columns with the name \"x\""],
        ),
        (
            "a.jsonl",
            chat.into(),
            "fields",
            &["has conversations", "--job answers -o out"],
        ),
        // What is wrong with the lines comes before the columns.
        (
            "a.jsonl",
            "{'text': 'x', 'label': 'a'}\n".into(),
            "labels",
            &["Line 1: this is not one whole JSON object"],
        ),
        // A label can have the name of its column.
        (
            "a.csv",
            ("mail,dog\n".to_string() + &two_labels(10)).into(),
            "labels",
            &["say so:\n  frugl new a.csv --job labels --text mail --label dog -o out\n"],
        ),
        // The file keeps the ending that says how to read it.
        (
            "a.txt",
            b"caf\xe9".to_vec(),
            "tiny",
            &["-t UTF-8 a.txt > utf8-a.txt"],
        ),
    ];
    for (name, text, job, want) in cases {
        let out = new_job(&dir, name, &text, &["--job", job, "-o", "out"]);
        let err = String::from_utf8(out.stderr).unwrap().replace("\r\n", "\n");
        assert_eq!(out.status.code(), Some(1), "{want:?}: {err}");
        assert!(out.stdout.is_empty(), "{want:?}");
        for part in want {
            assert!(err.contains(part), "no {part:?} in {err}");
        }
        assert!(!dir.join("out").exists(), "{want:?}");
    }
    let err = |args: &[&str]| {
        let out = new_job(&dir, "a.csv", good.as_bytes(), args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    let e = err(&["--job", "labels", "--text", "texts", "-o", "out"]);
    assert!(
        e.contains("a.csv has no column \"texts\". Its columns are text and label."),
        "{e}"
    );
    // Two names that differ in capitals only are no choice.
    let two = (0..20).map(|i| format!("{i},t{i},{}\n", i % 2));
    let two = "Text,text,label\n".to_string() + &two.collect::<String>();
    for (args, want) in [
        (&["-o", "out"][..], "cannot tell which column"),
        (
            &["--text", "TEXT", "--label", "label", "-o", "out"],
            "two columns \"TEXT\"",
        ),
    ] {
        let args = [&["--job", "labels"], args].concat();
        let out = new_job(&dir, "b.csv", two.as_bytes(), &args);
        let e = String::from_utf8(out.stderr).unwrap();
        assert!(e.contains(want), "{e}");
    }
    // Also if no row can be read.
    let broken = "text,label\n".to_string() + &"a,b,c\n".repeat(20);
    let args = ["--job", "labels", "--text", "texts", "-o", "out"];
    let out = new_job(&dir, "a.csv", broken.as_bytes(), &args);
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(e.contains("has no column \"texts\""), "{e}");
    let e = err(&[
        "--job", "fields", "--text", "words", "--label", "label", "-o", "out",
    ]);
    assert!(e.contains("--text text --label label -o out"), "{e}");
    // Options that are not whole, and data without a job.
    for args in [
        &["-o", "out"][..],
        &["--job"],
        &["--job", "sort", "-o", "out"],
    ] {
        let e = err(args);
        assert!(e.contains("\n  --job labels   sort texts"), "{args:?}: {e}");
    }
    // Without -o the folder has the name of the data.
    let pets = format!("text,label\n{}", two_labels(12));
    let said = stdout(new_job(
        &dir,
        "pets.csv",
        pets.as_bytes(),
        &["--job", "tiny"],
    ));
    assert!(said.contains("\n  frugl train pets\n"), "{said}");
    assert!(err(&["--job", "labels", "-o", "x", "--lora", "8"]).contains("--lora does not go"));
    assert!(err(&["--job", "tiny", "-o", "x", "--model", "m"]).contains("takes no --model"));
    // A folder with files stays as it is.
    std::fs::create_dir_all(dir.join("full")).unwrap();
    std::fs::write(dir.join("full/mine"), "x").unwrap();
    let e = err(&["--job", "labels", "-o", "full"]);
    assert!(e.contains("the folder full has files in it"), "{e}");
    assert!(
        e.contains("\n  frugl new a.csv --job labels -o full-2\n"),
        "{e}"
    );
    for (out, other) in [("full/", "full-2"), (".", "my-labels")] {
        let e = err(&["--job", "labels", "-o", out]);
        assert!(e.contains(&format!("-o {other}\n")), "{out}: {e}");
    }
    assert_eq!(std::fs::read(dir.join("full/mine")).unwrap(), b"x");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Writes the files of a model with random weights to `dir/model`.
fn untrained_model(dir: &Path) {
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 1, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "max_position_embeddings": 2048,
        "tie_word_embeddings": true, "vocab_size": 259, "hidden_act": "silu"}"#;
    tiny_chat_model_of(dir, config);
}

/// Makes the tokenizer `file` split a text the way of SmolLM2, which a GGUF file can
/// name.
fn split_as_smollm(file: &Path) {
    let tokenizer = std::fs::read_to_string(file).unwrap();
    let bytes = r#"{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}"#;
    let digits = r#"{"type": "Digits", "individual_digits": true}"#;
    let both = format!(r#"{{"type": "Sequence", "pretokenizers": [{digits}, {bytes}]}}"#);
    std::fs::write(file, tokenizer.replace(bytes, &both)).unwrap();
}

/// Two short lines teach a model of Ollama: the folder takes the name of the
/// table and Ollama gets what it learned under that name. No model that is there
/// changes.
// Slow: it trains three small models and gives them to a stand-in for Ollama.
#[cfg(unix)]
#[test]
fn a_job_teaches_a_model_of_ollama() {
    let dir = std::env::temp_dir().join(format!("frugl-job-ollama-{}", std::process::id()));
    tiny_chat_model(&dir);
    split_as_smollm(&dir.join("tokenizer.json"));
    let models = dir.join("models");
    let blob = models.join("blobs/sha256-1");
    let manifests = models.join("manifests/registry.ollama.ai/library");
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::create_dir_all(manifests.join("base")).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (program, load, gguf) = (path("export.frugl"), path("tiny.ck"), path("base.gguf"));
    let made = frugl(&[
        "export",
        &program,
        "--load",
        &load,
        "--gguf",
        "--weights",
        "q8",
        "-o",
        &gguf,
    ]);
    assert!(made.status.success(), "{made:?}");
    std::fs::rename(&gguf, &blob).unwrap();
    let layer = r#"{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:1"}"#;
    let manifest = format!(r#"{{"layers":[{layer}]}}"#);
    std::fs::write(manifests.join("base/1b"), manifest).unwrap();
    let before = std::fs::read(&blob).unwrap();
    let list = r#"[ -e "$0.off" ] && exit 1
[ "$1" = list ] && printf 'NAME ID\ntaken:latest 1\n' && exit
echo "$@" >> "$0.log""#;
    fake_program(&dir.join("bin"), "ollama", list);
    let table = format!("text,label\n{}", two_labels(12));
    for name in ["cafe", "taken", "My Cafe (1)"] {
        std::fs::write(dir.join(format!("{name}.csv")), &table).unwrap();
    }
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(args)
            .current_dir(&dir)
            .env("PATH", path_with(&dir.join("bin")))
            .env("OLLAMA_MODELS", &models)
            .output()
            .unwrap();
        let [said, err] = [out.stdout, out.stderr].map(|t| String::from_utf8(t).unwrap());
        (out.status.success(), said, err)
    };
    let new = |data: &str, model: &str| {
        run(&[
            "new", data, "--job", "labels", "--model", model, "--steps", "2",
        ])
    };
    let (ok, said, err) = new("cafe.csv", "ollama:base:1b");
    assert!(ok, "{err}");
    let next = "\n  frugl train cafe\nThen ask it in Ollama:\n  ollama run cafe '";
    assert!(said.contains(next), "{said}");
    let src = std::fs::read_to_string(dir.join("cafe/job.frugl")).unwrap();
    assert!(src.contains("  store     q8 for frozen"), "{src}");
    assert!(src.contains("AdamW(lr = 3e-4)"), "{src}");
    let (ok, said, err) = run(&["train", "cafe"]);
    assert!(ok, "{err}");
    let end = "\nscore it: frugl score cafe\ntalk to it: ollama run cafe\n";
    assert!(said.ends_with(end), "{said}");
    let log = || std::fs::read_to_string(dir.join("bin/ollama.log")).unwrap();
    assert_eq!(log(), "create cafe -f cafe/cafe.Modelfile\n");
    // The files of an earlier run stay, and a run without a test at its end counts.
    let (ok, said, err) = run(&["train", "cafe", "--steps", "1"]);
    assert!(
        ok && said.ends_with("talk to it: ollama run cafe\n"),
        "{said}{err}"
    );
    assert!(
        log().ends_with("create cafe -f cafe/cafe-2.Modelfile\n"),
        "{}",
        log()
    );
    assert!(dir.join("cafe/cafe.gguf").is_file());
    // The one that it started from is the same.
    assert!(std::fs::read(&blob).unwrap() == before);

    // A name that is there stops both commands before their work.
    let (ok, _, err) = new("taken.csv", "ollama:base:1b");
    let want = "error: Ollama has a model taken already and frugl never replaces one. Give yours \
                another name:\n  frugl new taken.csv --job labels --model ollama:base:1b --steps 2 \
                -o taken-2\n";
    assert!(!ok && err == want, "{err}");
    assert!(!dir.join("taken").exists());
    std::fs::rename(dir.join("cafe"), dir.join("taken")).unwrap();
    let (ok, _, err) = run(&["train", "taken"]);
    let want = "another name:\n  mv taken taken-2\n  frugl train taken-2\n";
    assert!(!ok && err.ends_with(want), "{err}");
    // The next command keeps the options.
    let (ok, _, err) = run(&["train", "taken", "--steps", "1", "--log", "taken/log.jsonl"]);
    let want = "  frugl train taken-2 --steps 1 --log taken-2/log.jsonl\n";
    assert!(!ok && err.ends_with(want), "{err}");
    // Without this file the folder is one like any other.
    let from = std::fs::read_to_string(dir.join("taken/ollama.txt"));
    assert_eq!(from.unwrap(), "base:1b\n");

    // Without Ollama the training still ends with the file and the line for it.
    std::fs::write(dir.join("bin/ollama.off"), "").unwrap();
    let (ok, said, err) = new("My Cafe (1).csv", "ollama:base:1b");
    assert!(
        ok && said.contains("\n  ollama run my-cafe-1 '"),
        "{said}{err}"
    );
    let (ok, said, err) = run(&["train", "My Cafe (1)"]);
    assert!(ok, "{err}");
    assert!(
        err.contains("note: Ollama does not run. Open its app or run `ollama serve`"),
        "{err}"
    );
    let end = "ollama create my-cafe-1 -f 'My Cafe (1)/my-cafe-1.Modelfile'\n";
    assert!(said.ends_with(end), "{said}");

    let (ok, _, err) = new("cafe.csv", "ollama:other");
    assert!(
        !ok && err.contains("Get it with `ollama pull other`"),
        "{err}"
    );
    let (ok, _, err) = new("cafe.csv", "base:1b");
    assert!(!ok && err.contains("such as ollama:base:1b"), "{err}");
    assert_eq!(log().lines().count(), 2);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--weights` and `--budget` of a job, which `frugl fit` prints, go in its
/// program, so that the commands after it need neither.
#[test]
fn a_job_keeps_the_weights_and_the_budget() {
    let dir = std::env::temp_dir().join(format!("frugl-job-budget-{}", std::process::id()));
    untrained_model(&dir);
    let args = |budget| {
        [
            "--job",
            "labels",
            "--model",
            "model",
            "--weights",
            "q4",
            "--budget",
            budget,
            "-o",
            "ai",
            "--steps",
            "2",
        ]
    };
    let rows = two_labels(24);
    let text = format!("text,label\n{rows}");
    stdout(new_job(&dir, "a.csv", text.as_bytes(), &args("40MiB")));
    let program = std::fs::read_to_string(dir.join("ai/job.frugl")).unwrap();
    for line in [
        "\n  store     q4 for frozen; ",
        "\n  budget    40MiB;\n",
        "AdamW(lr = 3e-4)",
    ] {
        assert!(program.contains(line), "{program}");
    }
    let mut train = Command::new(env!("CARGO_BIN_EXE_frugl"));
    let said = stdout(
        train
            .current_dir(&dir)
            .args(["train", "ai"])
            .output()
            .unwrap(),
    );
    assert!(said.contains("budget 40.00 MiB: planned "), "{said}");
    // The command that an error names keeps both.
    let e = new_job(&dir, "a.csv", text.as_bytes(), &args("40MiB"));
    let e = String::from_utf8(e.stderr).unwrap();
    let again = "--steps 2 --weights q4 --budget 40MiB -o ai-2\n";
    assert!(e.contains(again), "{e}");
    // A LoRA on a Granite model starts at a lower rate, which stays.
    let granite = r#"{"architectures": ["GraniteForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 1, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "max_position_embeddings": 2048, "attention_multiplier": 0.0625,
        "embedding_multiplier": 12.0, "logits_scaling": 8.0, "residual_multiplier": 0.22,
        "tie_word_embeddings": true, "vocab_size": 259, "hidden_act": "silu"}"#;
    std::fs::write(dir.join("model/config.json"), granite).unwrap();
    let args = [
        "--job",
        "labels",
        "--model",
        "model",
        "--weights",
        "q8",
        "-o",
        "granite",
    ];
    stdout(new_job(&dir, "a.csv", text.as_bytes(), &args));
    let program = std::fs::read_to_string(dir.join("granite/job.frugl")).unwrap();
    assert!(program.contains("AdamW(lr = 2e-4)"), "{program}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A row that the model cannot read whole gives neither a command that does
/// not help nor its label to the task. System messages that differ are not
/// dropped without a word.
#[test]
fn new_job_labels_says_what_it_leaves_out() {
    let dir = std::env::temp_dir().join(format!("frugl-job-left-{}", std::process::id()));
    untrained_model(&dir);
    let args = ["--job", "labels", "--model", "model", "-o"];
    let run = |data: &str, text: &str, out: &str| {
        stdout(new_job(
            &dir,
            data,
            text.as_bytes(),
            &[&args[..], &[out]].concat(),
        ))
    };
    let long = format!("{},rare\n", "long ".repeat(1000));
    let text = format!("message,dog\n{}{long}", two_labels(24));
    let said = run("a.csv", &text, "out");
    assert!(said.contains("Left out 1 row (line 50)"), "{said}");
    assert!(said.contains("so shorten them."), "{said}");
    // A missing quote takes good rows into one, also with the right number of
    // cells, and the lines of each are printed.
    let good = "good,dog\n".repeat(100);
    let text = format!(
        "text,label\n{}\"open,cat\n{good}a pipe of 5\",\n\"open,cat\ngood,dog\nx\",y,dog\n",
        two_labels(24)
    );
    let skip = [&args[..], &["skipped", "--skip-bad"]].concat();
    let said = stdout(new_job(&dir, "a.csv", text.as_bytes(), &skip));
    let lost = "Left out 2 rows (lines 50 and 152) with a problem. If a quote is missing, good \
                rows went with these: lines 50 to 151 and lines 152 to 154.";
    assert!(said.contains(lost), "{said}");
    assert!(!said.contains("This reads"), "{said}");
    let system = std::fs::read_to_string(dir.join("out/system.txt")).unwrap();
    assert!(system.ends_with("The labels: cat, dog."), "{system}");
    // A label is written as most rows do and not as the first one. One with
    // a comma does not read as two.
    let csv = format!("text,label\nfirst,CAT\n{}", two_labels(24)).replace(",dog", ",\"dog, big\"");
    let said = run("s.csv", &csv, "spelled");
    assert!(
        said.contains("The label \"CAT\" on line 2 is \"cat\" now."),
        "{said}"
    );
    let system = std::fs::read_to_string(dir.join("spelled/system.txt")).unwrap();
    assert!(system.ends_with("The labels: cat; dog, big."), "{system}");
    let chats: String = (two_labels(24).lines().enumerate())
        .map(|(i, l)| {
            let (text, label) = l.split_once(',').unwrap();
            let tone = i % 3;
            format!(
                r#"{{"messages": [{{"role": "system", "content": "s{tone}"}}, {{"role": "user", "content": "{text}"}}, {{"role": "assistant", "content": "{label}"}}]}}"#
            ) + "\n"
        })
        .collect();
    let said = run("b.jsonl", &chats, "chats");
    assert!(
        said.contains("without their system messages, which --job answers keeps"),
        "{said}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With --last every row stays on the side that it had, also with a corrected
/// label, and `frugl score --last` compares the two versions on the questions
/// that neither learned.
#[test]
fn a_new_version_keeps_the_test_of_the_last_one() {
    let dir = std::env::temp_dir().join(format!("frugl-job-last-{}", std::process::id()));
    untrained_model(&dir);
    let args = |out| ["--job", "labels", "--model", "model", "-o", out];
    let head = "text,label\n";
    let old = head.to_string() + &two_labels(30);
    stdout(new_job(&dir, "old.csv", old.as_bytes(), &args("one")));
    let side = |out: &str, name: &str| -> Vec<(String, String)> {
        (contents(&dir.join(out).join(name)).into_iter())
            .map(|c| (c[1].clone(), c[2].clone()))
            .collect()
    };
    // A person corrects a row of the test and turns the file around. Another row
    // of the test comes again in capitals, and new rows come on top.
    let (wrong, was) = side("one", "val.jsonl")[0].clone();
    let (twice, its) = side("one", "val.jsonl")[1].clone();
    let twice = twice.to_uppercase();
    let right = if was == "cat" { "dog" } else { "cat" };
    let fixed = two_labels(30).replace(&format!("{wrong},{was}"), &format!("{wrong},{right}"));
    let more: String = (0..40).map(|i| format!("new cat {i},cat\n")).collect();
    let fixed: String = fixed.lines().rev().map(|l| format!("{l}\n")).collect();
    let csv = format!("{head}{more}{twice},{its}\n{fixed}");
    let last = [&args("two")[..], &["--last", "one"]].concat();
    let said = stdout(new_job(&dir, "new.csv", csv.as_bytes(), &last));
    assert!(said.contains("40 rows are new since one: "), "{said}");
    assert!(said.contains("\n  frugl score two --last one\n"), "{said}");
    let (test, learned) = (side("two", "val.jsonl"), side("two", "train.jsonl"));
    let has = |rows: &[(String, String)], text: &str| rows.iter().any(|r| r.0 == text);
    assert!(test.contains(&(wrong, right.into())), "{test:?}");
    assert!(test.contains(&(twice, its)), "{test:?}");
    for (name, rows) in [("val.jsonl", &test), ("train.jsonl", &learned)] {
        assert!(side("one", name).iter().all(|r| has(rows, &r.0)), "{name}");
    }
    let new = test.iter().filter(|r| r.0.starts_with("new")).count();
    assert!((1..=10).contains(&new), "{new} of 40 are tested");
    assert_eq!(test.len() + learned.len(), 101);

    // Rows that come again do not hide those that are gone.
    let old_rows = side("one", "train.jsonl");
    let is_gone = |l: &str| {
        old_rows[..5]
            .iter()
            .any(|r| l == format!("{},{}", r.0, r.1))
    };
    let (mut less, all) = (head.to_string(), two_labels(30));
    all.lines()
        .filter(|l| !is_gone(l))
        .for_each(|l| less += &format!("{l}\n"));
    for (text, label) in &old_rows[5..11] {
        less += &format!("{},{label}\n", text.to_uppercase());
    }
    let last = [&args("less")[..], &["--last", "one"]].concat();
    let said = stdout(new_job(&dir, "less.csv", less.as_bytes(), &last));
    assert!(
        said.contains(" 5 rows of one are not in this version"),
        "{said}"
    );

    // A file with only the new rows would make the model forget the others.
    let err = |csv: &str, args: &[&str]| {
        let out = new_job(&dir, "some.csv", csv.as_bytes(), args);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    let only = format!("{head}{more}{}", "a dog,dog\nold dog,dog\n");
    let four = [&args("four")[..], &["--last", "one"]].concat();
    let e = err(&only, &four);
    let none = "some.csv has 0 of the 48 rows that one learned and 0 of the 12 that it kept back.";
    assert!(e.contains(none), "{e}");
    let e = err(&csv, &[&args("four")[..], &["--last", "model"]].concat());
    let there = Path::new("model").join("train.jsonl");
    assert!(
        e.contains(&format!("{} is not there", there.display())),
        "{e}"
    );
    let e = err(&csv, &["--job", "tiny", "-o", "four", "--last", "one"]);
    assert!(e.contains("--job tiny learns every row"), "{e}");
    assert!(!dir.join("four").exists());

    let run = |args: &[&str]| {
        let mut frugl = Command::new(env!("CARGO_BIN_EXE_frugl"));
        frugl.args(args).args(["--backend", "interp"]);
        frugl.current_dir(&dir).output().unwrap()
    };
    let score = |more: &[&str]| run(&[&["score", "two", "--no-untrained"], more].concat());
    stdout(run(&["train", "two", "--steps", "1", "--no-check"]));
    let out = score(&["--last", "one"]);
    let e = String::from_utf8(out.stderr).unwrap();
    let there = Path::new("one").join("learned.safetensors");
    assert!(
        e.contains(&format!("{} is not there", there.display())),
        "{e}"
    );
    let out = score(&["--last", "one", "--wrong", "5"]);
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(e.contains("--last compares two versions"), "{e}");
    stdout(run(&["train", "one", "--steps", "1", "--no-check"]));
    // The answers go over no file of the last version and not next to them.
    for name in ["train.jsonl", "val.jsonl", "tokenizer.json", "system.txt"] {
        let file = format!("one/{name}");
        let held = std::fs::read(dir.join(&file)).unwrap();
        let out = score(&["--last", "one", "-o", &file]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert_eq!(std::fs::read(dir.join(&file)).unwrap(), held, "{name}");
    }
    let out = score(&["--last", "one", "-o", "one/answers.jsonl"]);
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(e.contains("--last writes compared.txt"), "{e}");
    assert!(!dir.join("one/answers.jsonl").exists());
    let said = stdout(score(&["--last", "one/", "-o", "answers.jsonl"]));
    let n = test.len();
    // The row that comes twice counts once.
    let line = format!(
        "Next to the last version in one: 0 of {} right now and 0 before\n",
        n - 1
    );
    assert!(said.contains(&line), "{said}");
    assert!(!said.contains("One of the two versions learned"), "{said}");
    let answers = std::fs::read_to_string(dir.join("answers.jsonl")).unwrap();
    assert_eq!(answers.matches(",\"last_correct\":false,").count(), n);

    // The log has a line for the new version, also if it is scored again, and
    // goes along with it.
    let log = |name: &str| std::fs::read_to_string(dir.join(name).join("compared.txt")).unwrap();
    let line = format!(" | two | 0 of {} right, one has 0 | ", n - 1);
    assert_eq!(log("one").matches(&line).count(), 1, "{}", log("one"));
    assert_eq!(log("one"), log("two"));
    stdout(score(&["--last", "one"]));
    assert_eq!(log("one").matches(&line).count(), 1, "{}", log("one"));

    // Whoever runs an export gives it only the question: its chat template has the
    // system message that the model learned with.
    let read = |file: &str| std::fs::read_to_string(dir.join(file)).unwrap();
    let system = read("two/system.txt");
    for (file, more) in [
        ("whole/model.safetensors", &["--merge-lora"][..]),
        ("lora/adapter_model.safetensors", &[]),
    ] {
        let mut frugl = Command::new(env!("CARGO_BIN_EXE_frugl"));
        frugl.current_dir(&dir).args(["export", "two", "-o", file]);
        let said = stdout(frugl.args(more).output().unwrap()).replace('\\', "/");
        let to = file.split_once('/').unwrap().0;
        let line = format!(
            "wrote {to}/chat_template.jinja. its chat template has the system message that the \
             model learned with, so nobody has to send it\n"
        );
        assert!(said.ends_with(&line), "{said}");
        let template = read(&format!("{to}/chat_template.jinja"));
        let says = format!("\"content\": \"{}\"", system.replace('\n', "\\n"));
        assert!(template.contains(&says), "{template}");
        assert!(dir.join(to).join("tokenizer.json").is_file());
        assert!(!dir.join(to).join("system.txt").exists());
    }

    // The folder knows its columns, so another table is asked by the same ones.
    let columns = dir.join("two/columns.json");
    let held = std::fs::read_to_string(&columns).unwrap();
    assert_eq!(held, "{\"text\": [\"text\"], \"label\": [\"label\"]}\n");
    let named = held.replace("[\"text\"]", "[\"subject\"]");
    std::fs::write(&columns, named.replace("[\"label\"]", "[\"team\"]")).unwrap();
    let table = "message,subject,topic,team\nHello,my cat,x,cat\n";
    std::fs::write(dir.join("new.csv"), table).unwrap();
    stdout(score(&["--test", "new.csv", "-o", "new.jsonl"]));
    let answers = std::fs::read_to_string(dir.join("new.jsonl")).unwrap();
    assert!(answers.contains("my cat"), "{answers}");
    assert!(!answers.contains("Hello"), "{answers}");
    // The folder of an older frugl has no such file, so the score says what it read.
    std::fs::rename(&columns, dir.join("two/old.json")).unwrap();
    let table = "text,subject,label,team\nHello,my cat,x,cat\n";
    std::fs::write(dir.join("new.csv"), table).unwrap();
    let out = score(&["--test", "new.csv"]);
    let e = String::from_utf8_lossy(&out.stderr);
    let note =
        "the questions of new.csv are those in \"text\" and the right answers those in \"label\"";
    assert!(out.status.success() && e.contains(note), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With --last chats that ask the same with other system messages stay apart, a
/// chat that goes on stays with the one that it was and a question with several
/// answers is no new test.
#[test]
fn a_new_version_knows_chats_again() {
    let dir = std::env::temp_dir().join(format!("frugl-job-again-{}", std::process::id()));
    untrained_model(&dir);
    let turn = |role: &str, text: &str| format!(r#"{{"role": "{role}", "content": "{text}"}}"#);
    let chat = |turns: &[String]| format!("{{\"messages\": [{}]}}\n", turns.join(", "));
    let row = |system: &str, i: usize, answer: &str| {
        [
            turn("system", system),
            turn("user", &format!("question {i}")),
            turn("assistant", &format!("{answer} {i} {system}")),
        ]
    };
    let make = |rows: &str, out: &str, more: &[&str]| {
        let args = ["--job", "answers", "--model", "model", "-o", out];
        let args = [&args[..], more].concat();
        stdout(new_job(&dir, "chats.jsonl", rows.as_bytes(), &args))
    };
    let side = |out: &str, name: &str| contents(&dir.join(out).join(name));
    let both = |i: usize| {
        ["short", "long"]
            .map(|s| chat(&row(s, i, "answer")))
            .concat()
    };
    let rows: String = (0..60).map(both).collect();
    make(&rows, "one", &[]);
    let said = make(&rows, "two", &["--last", "one"]);
    let none = "0 rows are new since one: 0 for the score";
    assert!(said.contains(none), "{said}");
    for name in ["train.jsonl", "val.jsonl"] {
        assert_eq!(side("one", name), side("two", name), "{name}");
    }

    // Each chat goes on, and 40 new questions have two answers each.
    let next = [turn("user", "And then?"), turn("assistant", "That is all.")];
    let longer = |i: usize| {
        let of = |s| chat(&[&row(s, i, "answer")[..], &next].concat());
        ["short", "long"].map(of).concat()
    };
    let more = |i: usize| {
        ["answer", "reply"]
            .map(|a| chat(&row("short", i, a)))
            .concat()
    };
    let rows = (0..60).map(longer).chain((100..140).map(more));
    make(&rows.collect::<String>(), "three", &["--last", "one"]);
    let (learned, test) = (side("three", "train.jsonl"), side("three", "val.jsonl"));
    for c in side("one", "val.jsonl") {
        let asks = |rows: &[Vec<String>]| rows.iter().any(|r| r[1] == c[1]);
        assert!(asks(&test) && !asks(&learned), "{c:?}");
    }
    let new = test.iter().find(|c| c.len() == 3);
    assert!(new.is_none(), "{new:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model whose end of a reply has the row of another token in its frozen
/// head can never learn to end one, and `frugl train` says so.
#[test]
fn train_notes_a_model_that_cannot_end_a_reply() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-end-{}", std::process::id()));
    untrained_model(&dir);
    let path = |name: &str| dir.join("model").join(name).to_str().unwrap().to_string();
    for file in ["train.jsonl", "val.jsonl"] {
        std::fs::write(path(file), PING_CHATS).unwrap();
    }
    let train = |lora: &[&str]| {
        let (config, program) = (path("config.json"), path("chat.frugl"));
        let new = ["new", &config, "-o", &program, "--context", "64", "--chat"];
        stdout(frugl(&[&new[..], lora].concat()));
        let tk = path("tokenizer.json");
        let step = ["--steps", "1", "--backend", "interp", "--f32"];
        let run = frugl(&[&["train", &program, "--tokenizer", &tk][..], &step].concat());
        assert!(run.status.success(), "{run:?}");
        String::from_utf8(run.stderr).unwrap()
    };
    let lora = ["--lora", "2"];
    assert!(!train(&lora).contains("end a reply"));

    // <|im_start|> gets the row of <|im_end|>.
    let file = path("model.safetensors");
    let mut bytes = std::fs::read(&file).unwrap();
    let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let head = Json::parse(&bytes[8..data]).unwrap();
    let embedding = head.get("model.embed_tokens.weight").unwrap();
    let Some(Json::Arr(at)) = embedding.get("data_offsets") else {
        panic!("no offsets")
    };
    let at: Vec<usize> = at
        .iter()
        .map(|x| data + x.as_f64().unwrap() as usize)
        .collect();
    let row = (at[1] - at[0]) / 259;
    let end = at[0] + 258 * row;
    bytes.copy_within(end..end + row, end - row);
    std::fs::write(&file, bytes).unwrap();
    let said = train(&lora);
    assert!(
        said.contains(
            "note: this model cannot learn to end a reply. <|im_end|> has the same output \
             weights as 1 other token and they are frozen, so its loss stays above 0.69."
        ),
        "{said}"
    );
    // A full fine-tune also trains the head.
    assert!(!train(&[]).contains("end a reply"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An export says with which system message its model learned. A new job on that model
/// teaches another thing, so its rows are read without that message.
#[test]
fn a_new_job_forgets_what_the_last_one_learned_with() {
    let dir = std::env::temp_dir().join(format!("frugl-job-forgets-{}", std::process::id()));
    untrained_model(&dir);
    let model = dir.join("model");
    let text = |dir: &Path| frugl_train::template_text(&dir.join("tokenizer.json")).unwrap();
    let own = text(&model);
    let learned = frugl_train::Usual {
        system: Some("Sort it.".into()),
        bare: true,
    };
    assert_eq!(frugl_train::write_told(&model, &model, &learned), Ok(true));
    assert!(text(&model).unwrap().contains("Sort it."));
    let rows: String = (0..30)
        .map(|i| format!("Is {i} odd?,It is {}.\n", i % 2))
        .collect();
    stdout(new_job(
        &dir,
        "asked.csv",
        ("question,answer\n".to_string() + &rows).as_bytes(),
        &["--job", "answers", "--model", "model", "-o", "second"],
    ));
    assert_eq!(text(&dir.join("second")), own);
    let config = std::fs::read_to_string(dir.join("second/tokenizer_config.json")).unwrap();
    assert!(!config.contains("Sort it."), "{config}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--job labels` writes a folder that trains and answers with the commands
/// that it prints. The rows kept back are not in the training.
#[test]
fn new_job_labels_trains_and_answers() {
    let dir = std::env::temp_dir().join(format!("frugl cli job {}", std::process::id()));
    untrained_model(&dir);
    let rows = "Kind,Id,Body\r\n".to_string()
        + &(two_labels(60).lines())
            .enumerate()
            .map(|(i, l)| {
                let (text, label) = l.split_once(',').unwrap();
                format!("{label},{i},\"{text}, ok\"\r\n")
            })
            .collect::<String>();
    let more = "CAT,900,one more\r\nowl,901,hoo\r\ndog,902,\r\n\
                cat,0,\"cat number 0 says miau, ok\"\r\ndog,903,\"CAT number 5 says miau, ok\"\r\n";
    let long = format!("cat,904,{}\r\n", "long ".repeat(300));
    let text = rows + more + &long;
    let args = [
        "--job",
        "labels",
        "--text",
        "body",
        "--label",
        "kind",
        "--model",
        "model",
        "--steps",
        "40",
        "--skip-bad",
        "-o",
    ];
    let run = |out: &str| {
        new_job(
            &dir,
            "my data.csv",
            text.as_bytes(),
            &[&args[..], &[out]].concat(),
        )
    };
    let said = stdout(run("my job"));
    for part in [
        "Read 126 rows of my data.csv: the text from \"Body\", the label from \"Kind\".",
        "The label \"CAT\" on line 122 is \"cat\" now.",
        "Left out 1 row (line 125) with the same text and label as an earlier row",
        "Left out 1 row (line 124) with a problem.",
        "Left out 1 row (line 127) longer than 1024 tokens.",
        "--context 2048 --steps 40 -o 'my job-2048' --skip-bad",
        "\n  cat     61   50%\n  dog     61   50%\n  owl      1    1%\n",
        "Always saying \"cat\" is right for 50% of the rows.",
        "\"owl\" has 1 row (line 123)",
        "It trains on 103 rows. 20 are kept back",
        "Counting words, a plain method without a model, gets 20 of these 20 right. These are easy",
    ] {
        assert!(said.contains(part), "no {part:?} in {said}");
    }
    for cmd in ["train", "score", "serve"] {
        assert_eq!(command_of(&said, cmd), format!("frugl {cmd} 'my job'"));
    }
    // Windows joins paths with a backslash.
    assert!(
        said.replace('\\', "/")
            .contains(" It gets the system message of 'my job/system.txt'."),
        "{said}"
    );
    let job = dir.join("my job");
    // The error without a tokenizer names the one that is there.
    let train = (Command::new(env!("CARGO_BIN_EXE_frugl")).current_dir(&dir))
        .args(["train", "my job/job.frugl"])
        .output()
        .unwrap();
    let err = String::from_utf8(train.stderr).unwrap();
    assert!(
        err.replace('\\', "/")
            .ends_with(" Such as:\n  --tokenizer 'my job/tokenizer.json'\n"),
        "{err}"
    );
    let (train, val) = (
        contents(&job.join("train.jsonl")),
        contents(&job.join("val.jsonl")),
    );
    assert_eq!((train.len(), val.len()), (103, 20));
    // Each label has its share of them, so the most common answer is as
    // common there as in the file.
    let kept = |label: &str| val.iter().filter(|c| c[2] == label).count();
    assert_eq!((kept("cat"), kept("dog")), (10, 10));
    let system = std::fs::read_to_string(job.join("system.txt")).unwrap();
    assert!(system.ends_with("The labels: cat, dog, owl."), "{system}");
    for c in train.iter().chain(&val) {
        assert_eq!((c.len(), &c[0]), (3, &system));
    }
    let learned: Vec<String> = train.iter().map(|c| c[1].to_lowercase()).collect();
    assert!(val.iter().all(|c| !learned.contains(&c[1].to_lowercase())));
    // The same file gives the same rows.
    stdout(run("again"));
    assert_eq!(contents(&dir.join("again/val.jsonl")), val);
    let program = std::fs::read_to_string(job.join("job.frugl")).unwrap();
    for line in [
        "\nconst STEPS = 40;\n",
        "let rate = lr * max(1.0 - t / STEPS, 0.1);",
        "p = p - rate * (mh",
        "\n  steps     STEPS;\n",
    ] {
        assert!(program.contains(line), "{program}");
    }
    // Without rows that are longer T is as long as the others need.
    let short = stdout(new_job(
        &dir,
        "short.csv",
        ("text,label\n".to_string() + &two_labels(20)).as_bytes(),
        &["--job", "labels", "--model", "model", "-o", "short"],
    ));
    assert!(short.contains("T is 256."), "{short}");
    let program = std::fs::read_to_string(dir.join("short/job.frugl")).unwrap();
    assert!(
        program.contains("const B = 4;  const T = 256;"),
        "{program}"
    );
    assert!(program.contains("\nconst STEPS = 60;\n"), "{program}");
    #[cfg(unix)]
    if have_cc() {
        let trained = train_as_told(&dir, &said, "");
        let score = trained.lines().find_map(|l| l.strip_prefix("score it: "));
        assert_eq!(score, Some(command_of(&said, "score")), "{trained}");
        let last = trained.lines().last().unwrap();
        assert_eq!(last, "talk to it: frugl chat 'my job'");
        let answer = paste(&dir, command_of(&said, "chat"));
        assert!(answer.ends_with('\n'), "{answer:?}");
        // Each line of a pipe is a text here, which a mail of several lines is not.
        let mail = "printf 'cat miau\\ncat purr\\n' | $FRUGL chat 'my job' --tokens 2 2>&1";
        let out = (Command::new("sh").current_dir(&dir))
            .args(["-c", mail])
            .env("FRUGL", env!("CARGO_BIN_EXE_frugl"))
            .output()
            .unwrap();
        let said = String::from_utf8(out.stdout).unwrap();
        let note = "note: the model read 2 lines of stdin as 2 texts. Put a text of several lines";
        assert!(said.contains(note), "{said}");
        // A table comes back with one more column. The second text is longer
        // than all that the model learned and the last one than it can read.
        let texts = [
            "cat number 1 says miau",
            &"dog ".repeat(300),
            "",
            &"dog ".repeat(9000),
        ];
        let table = |more: &str| -> String {
            let rows = texts.iter().enumerate();
            let rows = rows.map(|(i, t)| format!("{i};{}{more}\n", t.trim_end()));
            format!("id;Body{more}\n{}", rows.collect::<String>())
        };
        std::fs::write(dir.join("new.csv"), table("")).unwrap();
        let out = (Command::new(env!("CARGO_BIN_EXE_frugl")).current_dir(&dir))
            .args([
                "predict",
                "my job",
                "new.csv",
                "--text",
                "body",
                "-o",
                "answers.csv",
            ])
            .output()
            .unwrap();
        let e = String::from_utf8(out.stderr).unwrap();
        assert_eq!(out.status.code(), Some(1), "{e}");
        assert!(
            e.contains("could not read 1 of the 4 texts of new.csv (line 5)"),
            "{e}"
        );
        let answers = std::fs::read_to_string(dir.join("answers.csv")).unwrap();
        let cells: Vec<_> = answers
            .lines()
            .map(|l| l.rsplit_once(';').unwrap())
            .collect();
        let before: String = cells.iter().map(|c| format!("{}\n", c.0)).collect();
        assert_eq!(before, table(""));
        assert_eq!(cells[0].1, "predicted");
        assert!(
            !cells[1].1.is_empty() && !cells[2].1.is_empty(),
            "{answers}"
        );
        assert_eq!((cells[3].1, cells[4].1), ("", ""));
        // A list without a name for its column may lose its first text, and
        // a folder that is missing is found before the work.
        std::fs::write(dir.join("list.csv"), "cat miau\ndog wuff\n").unwrap();
        let out = (Command::new(env!("CARGO_BIN_EXE_frugl")).current_dir(&dir))
            .args(["predict", "my job", "list.csv", "-o", "none/x.csv"])
            .output()
            .unwrap();
        let e = String::from_utf8(out.stderr).unwrap();
        let note =
            "note: the first line of list.csv, \"cat miau\", counts as the name of the column";
        assert!(e.starts_with(note), "{e}");
        assert!(e.contains("Name a file in a folder that is there"), "{e}");
        assert!(!e.contains("texts are done"), "{e}");
        // A folder has each text once, also those in the folders inside it, and its
        // links lead to nothing outside.
        std::fs::create_dir_all(dir.join("mails/2026/may")).unwrap();
        for (name, text) in [
            ("mails/b.txt", "cat miau"),
            ("mails/2026/a.txt", "dog wuff"),
            ("mails/2026/may/c.md", "cat miau"),
            ("mails/2026/d.pdf", "%PDF"),
        ] {
            std::fs::write(dir.join(name), text).unwrap();
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(&dir, dir.join("mails/up")).unwrap();
            symlink(dir.join("list.csv"), dir.join("mails/list.txt")).unwrap();
        }
        let out = (Command::new(env!("CARGO_BIN_EXE_frugl")).current_dir(&dir))
            .args(["predict", "my job", "mails"])
            .output()
            .unwrap();
        let (e, rows) = (String::from_utf8_lossy(&out.stderr), stdout(out.clone()));
        let files: Vec<&str> = rows.lines().filter_map(|l| l.split(',').next()).collect();
        let want = ["file", "2026/a.txt", "2026/may/c.md", "b.txt"];
        assert_eq!(files, want, "{e}");
        assert!(
            e.contains("2 of the 3 texts of mails are in folders inside it"),
            "{e}"
        );
        let others = if cfg!(unix) {
            "3 other names"
        } else {
            "1 other name"
        };
        assert!(e.contains(&format!("{others}, such as 2026/d.pdf")), "{e}");
        // Without the file that it learned from it says how to get one.
        let (train, away) = (job.join("train.jsonl"), job.join("away.jsonl"));
        std::fs::rename(&train, &away).unwrap();
        let out = (Command::new(env!("CARGO_BIN_EXE_frugl")).current_dir(&dir))
            .args(["predict", "my job", "new.csv", "--text", "body"])
            .output()
            .unwrap();
        std::fs::rename(&away, &train).unwrap();
        let e = String::from_utf8(out.stderr).unwrap();
        assert!(e.contains("error: cannot find the data file "), "{e}");
        assert!(
            e.contains("error: 1 file is missing. The .jsonl files are your examples"),
            "{e}"
        );
        // The answers are those that the score counts.
        let scored = paste(&dir, "frugl score 'my job' --no-untrained -o scored.jsonl");
        assert!(scored.contains(" of 20 right\n"), "{scored}");
        let scored = std::fs::read_to_string(dir.join("scored.jsonl")).unwrap();
        let field = |l: &str, name: &str| -> String {
            let at = format!("\"{name}\":");
            let rest = l.split_once(&at).expect(l).1.trim_start();
            rest[1..].split_once('"').unwrap().0.to_string()
        };
        let asked: String = scored
            .lines()
            .map(|l| field(l, "question") + "\n")
            .collect();
        std::fs::write(dir.join("asked.txt"), asked).unwrap();
        let score = (Command::new(env!("CARGO_BIN_EXE_frugl")).current_dir(&dir))
            .args(["score", "my job", "--test", "asked.txt"])
            .output()
            .unwrap();
        let e = String::from_utf8(score.stderr).unwrap();
        let next = "\n  frugl predict 'my job' asked.txt -o answers.csv\n";
        assert!(e.ends_with(next), "{e}");
        let answers = paste(&dir, "frugl predict 'my job' asked.txt");
        let given = |l: &str| format!("\"{}\",{}", field(l, "question"), field(l, "given"));
        assert_eq!(
            answers.lines().skip(1).collect::<Vec<_>>(),
            scored.lines().map(given).collect::<Vec<_>>()
        );
    }
    let line = "\n".to_string() + said.lines().last().unwrap() + "\n";
    assert!(line.contains("`frugl skill`"), "{said}");
    let readme = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../README.md");
    let readme = std::fs::read_to_string(readme).unwrap();
    assert!(readme.replace('\r', "").contains(&line), "{line}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A table of numbers has no text to learn from, so no command names the number
/// of a customer as one.
#[test]
fn new_job_sends_a_table_of_numbers_to_its_guide() {
    let dir = folder("cli-job-numbers");
    let new = |rows: &str| {
        let table = format!("id,plan,months,fee,churned\n{rows}");
        let args = ["--job", "labels", "-o", "out"];
        String::from_utf8(new_job(&dir, "c.csv", table.as_bytes(), &args).stderr).unwrap()
    };
    let e = new("C1,basic,51,16.5,yes\nC2,pro,9,,no\n");
    assert!(e.contains("c.csv is a table of numbers"), "{e}");
    assert!(
        e.contains("train-on-numbers.md#from-a-csv-table-to-a-model"),
        "{e}"
    );
    let e = new("C1,he pays too late,51,16.5,yes\nC2,pro,9,,no\n");
    assert!(e.contains("cannot tell which column"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Files that other trainers read are refused with a command that turns them
/// into conversations. What a command cannot guess the person chooses.
#[test]
fn new_job_says_how_to_write_other_files() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-job-other-{}", std::process::id()));
    let err = |data: &str, text: &str, args: &[&str]| {
        let out = new_job(&dir, data, text.as_bytes(), args);
        assert!(!out.status.success(), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    let answers = ["--job", "answers", "-o", "out"];
    let sharegpt = r#"{"system": "s", "tools": "", "conversations": [{"from": "human", "value": "a"}, {"from": "gpt", "value": "b"}]}"#;
    // The first line has no `input` and the second one has.
    let alpaca = r#"{"instruction": "a", "output": "b"}
{"instruction": "a", "input": "c", "output": "b", "system": "s", "history": [["x", "y"]]}"#;
    let trl = r#"{"prompt": [{"role": "user", "content": "a"}], "completion": [{"role": "assistant", "content": "b"}]}"#;
    let both: &[&[&str]] = &[&["a", "b"], &["s", "x", "y", "a\n\nc", "b"]];
    for (row, has, want) in [
        (sharegpt, "\"conversations\"", &[&["s", "a", "b"][..]][..]),
        (alpaca, "\"instruction\" and \"output\"", both),
        (
            trl,
            "lists in \"prompt\" and \"completion\"",
            &[&["a", "b"][..]][..],
        ),
    ] {
        let text = format!("{row}\n").repeat(20);
        let e = err("a.jsonl", &text, &answers);
        assert!(e.contains(&format!("a.jsonl has {has} and")), "{e}");
        let command = e.lines().find(|l| l.contains("jq -c")).unwrap().trim();
        assert!(command.ends_with(" a.jsonl > chats.jsonl"), "{e}");
        #[cfg(not(unix))]
        let _ = want;
        #[cfg(unix)]
        if Command::new("jq").arg("--version").output().is_ok() {
            paste(&dir, command);
            let chats = contents(&dir.join("chats.jsonl"));
            assert_eq!(chats, want.repeat(20));
            std::fs::remove_file(dir.join("chats.jsonl")).unwrap();
        }
    }

    // A line that the command would write wrongly stops it.
    let twice = r#"{"system": "s", "conversations": [{"from": "system", "value": "s"}, {"from": "human", "value": "a"}, {"from": "gpt", "value": "b"}]}"#;
    let list = r#"{"system": "s", "prompt": [{"role": "user", "content": "a"}], "completion": [{"role": "assistant", "content": "b"}]}"#;
    #[cfg(unix)]
    if Command::new("jq").arg("--version").output().is_ok() {
        for row in [twice, list] {
            let e = err("a.jsonl", &format!("{row}\n").repeat(20), &answers);
            paste(&dir, e.lines().find(|l| l.contains("jq -c")).unwrap());
            let chats = contents(&dir.join("chats.jsonl"));
            assert_eq!(chats, vec![["s", "a", "b"]; 20], "{row}");
            std::fs::remove_file(dir.join("chats.jsonl")).unwrap();
        }
    }
    let pair = r#""prompt": "a", "completion": "b""#;
    let alpaca = r#""instruction": "a", "output": "b""#;
    for (row, odd) in [
        (twice.replacen("\"s\"", "\"t\"", 1), "two system messages"),
        (list.replacen("\"s\"", "\" \"", 1), "\"system\" is blank"),
        (
            sharegpt.replace("\"b\"", "\"b\", \"weight\": 0"),
            "a turn has \"weight\"",
        ),
        (format!("{{{pair}, \"input\": \"c\"}}"), "it has \"input\""),
        (
            format!("{{{pair}, \"history\": [[\"x\", \"y\"]]}}"),
            "it has \"history\"",
        ),
        (
            format!("{{{alpaca}, \"history\": [{{\"x\": \"y\"}}]}}"),
            "\"history\" is not",
        ),
        (
            format!("{{{alpaca}, \"tools\": \"none\"}}"),
            "\"tools\" is not",
        ),
    ] {
        let e = err("a.jsonl", &format!("{row}\n").repeat(20), &answers);
        assert!(e.contains("a.jsonl line 1: ") && e.contains(odd), "{e}");
        assert!(!e.contains("jq -c"), "{e}");
        let texts = !row.contains("[{\"role") && !row.contains("[{\"from");
        assert_eq!(e.contains(" --text "), texts, "{e}");
    }
    // `tiny` learns the two columns of a file with a history or tools.
    for more in [r#""history": [["x", "y"]]"#, r#""tools": [{"name": "t"}]"#] {
        let row = |i| format!("{{\"instruction\": \"q{i}\", \"output\": \"a{i}\", {more}}}\n");
        let rows: String = (0..20).map(row).collect();
        let tiny = ["--job", "tiny", "-o", "tiny"];
        let out = new_job(&dir, "h.jsonl", rows.as_bytes(), &tiny);
        assert!(out.status.success(), "{out:?}");
        std::fs::remove_dir_all(dir.join("tiny")).unwrap();
        // With another text too the person says which two columns.
        for other in ["input", "system"] {
            let row = format!("{{{alpaca}, \"{other}\": \"c\", {more}}}\n");
            let e = err("a.jsonl", &row.repeat(20), &tiny);
            assert!(e.contains("--job tiny does not learn it"), "{e}");
            assert!(e.contains(" --text instruction --label output "), "{e}");
        }
    }
    // A row without its answer does not hide the `input` of the others.
    let rows = format!("{{{alpaca}, \"input\": \"c\"}}\n").repeat(20)
        + "{\"instruction\": \"a\", \"output\": null}\n";
    let e = err("a.jsonl", &rows, &[&answers[..], &["--skip-bad"]].concat());
    assert!(e.contains("jq -c"), "{e}");

    // Both columns have few values, so either can be the label.
    let rows: String = (0..20)
        .map(|i| format!("text {i},q{},p{}\n", i % 2, i % 3))
        .collect();
    let rows = format!("body,queue,priority\n{rows}");
    let labels = ["--job", "labels", "-o", "out"];
    let e = err("b.csv", &rows, &labels);
    for label in ["queue", "priority"] {
        assert!(e.contains(&format!("--label {label} ")), "{e}");
    }
    let two = [&labels[..], &["--text", "body", "--text", "queue"]].concat();
    assert!(err("b.csv", &rows, &two).contains("reads one --text column"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A checkpoint of a LoRA run becomes an adapter for PEFT: the file that
/// `frugl train --save` writes under that name. `frugl new` takes the folder
/// of a model.
#[test]
fn export_writes_an_adapter_from_a_checkpoint() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-adapter-{}", std::process::id()));
    untrained_model(&dir);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    for file in ["model/train.jsonl", "model/val.jsonl"] {
        std::fs::write(path(file), PING_CHATS).unwrap();
    }
    let (program, tk) = (path("model/chat.frugl"), path("model/tokenizer.json"));
    let new = ["new", &path("model"), "-o", &program, "--context", "64"];
    stdout(frugl(&[&new[..], &["--chat", "--lora", "2"]].concat()));
    let save = |file: &str| {
        let train = ["train", &program, "--tokenizer", &tk, "--save", file];
        let step = ["--steps", "2", "--backend", "interp", "--f32"];
        stdout(frugl(&[&train[..], &step].concat()));
    };
    std::fs::create_dir_all(dir.join("saved")).unwrap();
    let (ck, saved) = (path("a.ck"), path("saved/adapter_model.safetensors"));
    save(&ck);
    save(&saved);
    let out = path("lora/adapter_model.safetensors");
    let said = stdout(frugl(&["export", &program, "--load", &ck, "-o", &out]));
    assert!(said.contains(&format!("wrote {out}\n")), "{said}");
    for file in ["adapter_model.safetensors", "adapter_config.json"] {
        let of = |folder: &str| std::fs::read(dir.join(folder).join(file)).unwrap();
        assert!(of("lora") == of("saved"), "{file} differs");
    }
    // It names the folder of the model, so it runs as it is.
    let mut chat = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args([
            "chat",
            &path("lora"),
            "--backend",
            "interp",
            "--tokens",
            "1",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let _ = std::io::Write::write_all(&mut chat.stdin.take().unwrap(), b"ping\n");
    let run = chat.wait_with_output().unwrap();
    assert!(run.status.success(), "{run:?}");

    // A model of frugl's cache has its id as the name. Other weights in the folder
    // of a model are not the ones that its name gives.
    let cached = path("cache/frugl/hf/owner/tiny");
    std::fs::create_dir_all(&cached).unwrap();
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(dir.join("model").join(file), Path::new(&cached).join(file)).unwrap();
    }
    std::fs::copy(
        path("model/model.safetensors"),
        path("model/whole.safetensors"),
    )
    .unwrap();
    let src = std::fs::read_to_string(&program).unwrap();
    for (from, named) in [
        (
            format!("{cached}/model.safetensors"),
            Some(r#""base_model_name_or_path": "owner/tiny""#),
        ),
        ("whole.safetensors".to_string(), None),
    ] {
        let from = format!("from {}", Json::Str(from).tojson());
        let own = src.replace(r#"from "model.safetensors""#, &from);
        assert_ne!(own, src);
        std::fs::write(path("model/own.frugl"), own).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["export", &path("model/own.frugl"), "--load", &ck])
            .args(["-o", &path("named/adapter_model.safetensors")])
            .env("XDG_CACHE_HOME", path("cache"))
            .output()
            .unwrap();
        assert!(run.status.success(), "{run:?}");
        let config = std::fs::read_to_string(path("named/adapter_config.json")).unwrap();
        let e = String::from_utf8(run.stderr).unwrap();
        match named {
            Some(name) => assert!(config.contains(name) && !e.contains("note"), "{config}{e}"),
            None => assert!(
                config.contains(r#""base_model_name_or_path": null"#)
                    && e.contains("frugl does not know which model")
                    && e.contains("whole.safetensors is. `frugl chat` needs")
                    && e.contains(r#"such as "base_model_name_or_path": ""#),
                "{config}{e}"
            ),
        }
    }

    // A checkpoint with other frozen weights is not one of this model.
    let random = path("model/random.frugl");
    std::fs::write(&random, src.replace(r#" from "model.safetensors""#, "")).unwrap();
    let other = path("other.ck");
    let train = ["train", &random, "--tokenizer", &tk, "--save", &other];
    let step = ["--steps", "1", "--backend", "interp", "--f32"];
    stdout(frugl(&[&train[..], &step].concat()));
    let out = path("other/adapter_model.safetensors");
    let run = frugl(&["export", &program, "--load", &other, "-o", &out]);
    let e = String::from_utf8(run.stderr).unwrap();
    assert!(run.status.success() && e.contains("other.ck was not trained on the weights in"));
    let config = std::fs::read_to_string(path("other/adapter_config.json")).unwrap();
    assert!(config.contains(r#""base_model_name_or_path": null"#));

    // Without the config of the model the merged one says what it needs.
    std::fs::remove_file(path("model/config.json")).unwrap();
    let merged = path("merged/model.safetensors");
    let export = ["export", &program, "--load", &ck, "--merge-lora", "-o"];
    let run = frugl(&[&export[..], &[&merged]].concat());
    assert!(run.status.success(), "{run:?}");
    let e = String::from_utf8(run.stderr).unwrap();
    assert!(e.contains("need the model's config.json: put it at"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model from a stranger cannot make `--job` write outside its folder.
#[test]
fn new_job_copies_no_weights_from_elsewhere() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-job-out-{}", std::process::id()));
    untrained_model(&dir);
    let part = "../kept/w.safetensors";
    for d in ["kept", "runs/kept"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    std::fs::rename(
        dir.join("model/model.safetensors"),
        dir.join("kept/w.safetensors"),
    )
    .unwrap();
    let index = format!(r#"{{"weight_map": {{"a": "{part}"}}}}"#);
    std::fs::write(dir.join("model/model.safetensors.index.json"), index).unwrap();
    let rows = "text,label\n".to_string() + &two_labels(20);
    let args = ["--job", "labels", "--model", "model", "-o", "runs/job"];
    let out = new_job(&dir, "rows.csv", rows.as_bytes(), &args);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(!out.status.success());
    let want = format!("`{part}` is not a .safetensors or .gguf file next to it");
    assert!(err.contains(&want), "{err}");
    assert!(!dir.join("runs/kept/w.safetensors").exists());
    assert!(!dir.join("runs/job").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--job fields` and `--job answers` write the rows of tables, objects and
/// conversations, and a model without its files leaves no folder.
#[test]
fn new_job_fields_and_answers_write_the_rows() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-job-rows-{}", std::process::id()));
    untrained_model(&dir);
    let new = |data: &str, text: &str, job: &str, out: &str, extra: &[&str]| {
        let args = [&["--job", job, "--model", "model", "-o", out][..], extra].concat();
        new_job(&dir, data, text.as_bytes(), &args)
    };
    let all = |out: &str| {
        let part = |name: &str| contents(&dir.join(out).join(name));
        let mut all = [part("train.jsonl"), part("val.jsonl")].concat();
        all.sort();
        all
    };
    let csv: String = (0..20)
        .map(|i| format!("{i:02} at Bo's;Bo;{i};\n"))
        .collect();
    let said = stdout(new(
        "a.csv",
        &format!("text;shop;total;note\n{csv}"),
        "fields",
        "csv",
        &[],
    ));
    assert!(
        said.contains("the fields from \"shop\", \"total\" and \"note\""),
        "{said}"
    );
    assert!(said.contains("20 empty fields are \"\""), "{said}");
    assert_eq!(
        all("csv")[3][1..],
        ["03 at Bo's", r#"{"shop":"Bo","total":"3","note":""}"#]
    );
    assert!(all("csv")[0][0].contains("these fields: shop, total, note."));
    // A book is no JSON list and no table, also if it starts with a bracket
    // or has a comma in the first line.
    for (job, want) in [
        ("answers", " needs questions with their answers. "),
        ("labels", " such as a text and its label. "),
    ] {
        for first in ["[Picture]", "[\"Tea\" said he]", "Alice, by Lewis Carroll"] {
            let book = format!("{first}\nCHAPTER I\n\nIt was late.\n");
            let out = new("book.txt", &book, job, "x", &[]);
            let err = String::from_utf8(out.stderr).unwrap();
            assert!(err.contains(want), "{err}");
        }
        let out = new("hand book.txt", "Alice\nIt was late.\n", job, "x", &[]);
        let err = String::from_utf8(out.stderr).unwrap();
        let ask = " --system \"$(cat 'hand book.txt')\"\n";
        assert_eq!(err.ends_with(ask), job == "answers", "{err}");
    }
    let out = new_job(
        &dir,
        "one.csv",
        b"text\nIt was late.\n",
        &["--job", "tiny", "-o", "x"],
    );
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains(" a file that ends in .txt\n"), "{err}");

    // An answer that somebody refused or did not decide on is not learned.
    let table = |head: &str, says: [&str; 3]| {
        let row = |i: usize| format!("q {i:02},a {i:02},{}\n", says[i % 3]);
        format!("question,answer,{head}\n") + &(0..60).map(row).collect::<String>()
    };
    let decided = table("accepted", ["yes", "no", ""]);
    let said = stdout(new("d.csv", &decided, "answers", "yes", &[]));
    let want = "Left out 40 rows (lines 3, 4, 6, 7, 9 and 35 more) that \"accepted\" does not \
                accept. To learn them too, take that column out.";
    assert!(said.contains(want), "{said}");
    let good: Vec<String> = all("yes").into_iter().map(|c| c[1].clone()).collect();
    let accepted: Vec<String> = (0..60).step_by(3).map(|i| format!("a {i:02}")).collect();
    assert_eq!(good, accepted);
    let doubt = table("accepted", ["1", "0", "7"]);
    // A word that may be a no stops it before a refused answer is learned.
    let out = new("d.csv", &doubt, "answers", "doubt", &[]);
    let err = String::from_utf8(out.stderr).unwrap();
    let want = "d.csv line 4: \"accepted\" has \"7\" there and frugl cannot tell if that answer is";
    assert!(err.contains(want), "{err}");
    assert!(!dir.join("doubt").exists());
    let out = new("d.csv", &table("rejected", ["yes"; 3]), "answers", "x", &[]);
    let err = String::from_utf8(out.stderr).unwrap();
    let want =
        "\"rejected\" accepts no row of d.csv, so there is no answer to learn. Write no there";
    assert!(err.contains(want), "{err}");

    // A character without a token is a problem of its row. SmolLM2 has none
    // for some control characters.
    let tokenizer = dir.join("model/tokenizer.json");
    let json = std::fs::read_to_string(&tokenizer).unwrap();
    let without = json.replace("\"\u{116}\": 22", "\"none\": 22");
    assert_ne!(json, without);
    std::fs::write(&tokenizer, without).unwrap();
    let row = |i| format!("a {i}{},b {i}\n", if i == 7 { "\u{16}" } else { "" });
    let rows = "question,answer\n".to_string() + &(0..20).map(row).collect::<String>();
    let out = new("c.csv", &rows, "answers", "control", &[]);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(
        err.contains("1 row has a problem in c.csv") && err.contains("\n  Line 9: the "),
        "{err}"
    );
    let said = stdout(new("c.csv", &rows, "answers", "control", &["--skip-bad"]));
    assert!(
        said.contains("Left out 1 row (line 9) with a problem."),
        "{said}"
    );
    assert_eq!(all("control").len(), 19);
    assert!(!said.contains("system.txt as the system message"), "{said}");

    // Nor does a label without one, which the system message would name, spoil
    // the other rows.
    let row = |i: usize| {
        format!(
            "a {i},{}\n",
            ["x", "y", "z\u{16}"][if i == 7 { 2 } else { i % 2 }]
        )
    };
    let rows = "text,label\n".to_string() + &(0..30).map(row).collect::<String>();
    let said = stdout(new("l.csv", &rows, "labels", "label", &["--skip-bad"]));
    assert!(
        said.contains("Left out 1 row (line 9) with a problem."),
        "{said}"
    );
    let system = std::fs::read_to_string(dir.join("label/system.txt")).unwrap();
    assert!(system.ends_with("The labels: x, y."), "{system}");
    for c in all("label") {
        let i: usize = c[1]["a ".len()..].parse().unwrap();
        assert_eq!(c[2], ["x", "y"][i % 2], "{c:?}");
    }

    // A table in a .txt file with many broken rows stays a table.
    let broken = "text,label\n".to_string() + &"a, b,c\n".repeat(20) + &two_labels(5);
    let out = new("table.txt", &broken, "labels", "x", &[]);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("Line 2: there are 3 cells"), "{err}");

    // A folder is no data. Labels are often the names of folders.
    std::fs::create_dir_all(dir.join("my mail/spam")).unwrap();
    for (job, want) in [
        (
            "labels",
            "\n  for f in 'my mail'/*/*; do jq -Rsc --arg label ",
        ),
        (
            "fields",
            "a CSV file with a column for the text and one for each field. It also reads",
        ),
        ("answers", "\n  for f in 'my mail'/*; do jq -c 'if type == "),
    ] {
        let out = frugl_in(&dir, &["new", "my mail/", "--job", job, "-o", "x"]);
        let err = String::from_utf8(out.stderr).unwrap();
        let start = "error: my mail/ is a folder and frugl reads one file";
        assert!(err.starts_with(start) && err.contains(want), "{err}");
    }

    // The printed commands make one file of a folder of chats, also of those
    // that are a list or have many lines, and give it to frugl.
    let chat = |i| {
        format!(
            "{{\n  \"messages\": [\n    {{\"role\": \"user\", \"content\": \"q {i}\"}},\n    \
             {{\"role\": \"assistant\", \"content\": \"a {i}\"}}\n  ]\n}}\n"
        )
    };
    std::fs::create_dir_all(dir.join("my chats")).unwrap();
    for i in 0..18 {
        std::fs::write(dir.join(format!("my chats/{i}.json")), chat(i)).unwrap();
    }
    let list = format!("[{},{}]", chat(18), chat(19));
    std::fs::write(dir.join("my chats/list.json"), list).unwrap();
    let frugl = |args: &[&str]| {
        let out = frugl_in(&dir, args);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    let e = frugl(&["new", "my chats"]);
    assert!(
        e.contains("\n  frugl new 'my chats' --job answers -o "),
        "{e}"
    );
    let args = ["new", "my chats", "--job", "answers", "--model", "model"];
    let e = frugl(&[&args[..], &["-o", "folder"]].concat());
    let next = command_of(&e, "new");
    assert!(next.ends_with(" -o folder"), "{next}");
    #[cfg(unix)]
    if Command::new("jq").arg("--version").output().is_ok() {
        let write = e.lines().find(|l| l.contains("jq -c ")).expect(&e);
        paste(&dir, write);
        let said = paste(&dir, next);
        assert!(said.contains("Wrote folder/job.frugl"), "{said}");
        assert_eq!(all("folder").len(), 20);
    }

    // Without --job a folder could be a model, and its name could be an option.
    std::fs::create_dir_all(dir.join("-lead")).unwrap();
    for (args, want) in [
        (
            &["new", "my mail", "-o", "x"][..],
            "\n  frugl new 'my mail' --job labels -o ",
        ),
        (
            &["new", "-lead", "--job", "labels", "-o", "x"],
            "\n  for f in ./-lead/*/*; do ",
        ),
    ] {
        let out = frugl_in(&dir, args);
        // A path is in quotes on Windows, where it can have a backslash.
        let err = (String::from_utf8(out.stderr).unwrap()).replace("'./-lead'", "./-lead");
        assert!(err.contains(want), "{err}");
    }

    // Texts of several lines come from a file, which is one line for the chat.
    let lines: String = (0..20)
        .map(|i| format!("\"shop {i}\ntotal {i}\",{i}\n"))
        .collect();
    let said = stdout(new(
        "l.csv",
        &format!("text,total\n{lines}"),
        "fields",
        "lines",
        &[],
    ));
    let ask = command_of(&said, "chat");
    assert!(
        ask.starts_with("tr '\\n' ' ' < YOUR_TEXT.txt | frugl chat "),
        "{ask}"
    );

    let json: String = (0..20)
        .map(|i| {
            format!("{{\"text\": \"{i:02}\", \"id\": 1, \"total\": {i}.50, \"paid\": true}}\n")
        })
        .collect();
    let picked = ["--label", "paid", "--label", "total"];
    // An object may take several lines.
    let json = json.replace(", ", ",\n  ");
    stdout(new("a.jsonl", &json, "fields", "json", &picked));
    assert_eq!(all("json")[3][1..], ["03", r#"{"paid":true,"total":3.5}"#]);
    let mixed: String = (0..20)
        .map(|i| match i % 2 {
            0 => format!("{{\"text\": \"{i:02}\", \"label\": \"even\"}}\n"),
            _ => format!("{{\n  \"text\": \"{i:02}\",\n  \"label\": \"odd\"\n}}\n"),
        })
        .collect();
    stdout(new("m.jsonl", &mixed, "labels", "mixed", &[]));
    assert_eq!(all("mixed").len(), 20);

    // Of two names that differ in capitals the exact one counts.
    let csv: String = (0..20).map(|i| format!("a{i},{i:02},b{i}\n")).collect();
    let csv = format!("Type,text,type\n{csv}");
    stdout(new(
        "t.csv",
        &csv,
        "fields",
        "type",
        &["--text", "text", "--label", "type"],
    ));
    assert_eq!(all("type")[3][1..], ["03", r#"{"type":"b3"}"#]);

    let csv: String = (0..20).map(|i| format!("q{i:02},a{i}\n")).collect();
    let said = stdout(new(
        "b.csv",
        &format!("frage,antwort\n{csv}q03,b\n"),
        "answers",
        "b",
        &[],
    ));
    assert!(
        said.contains("2 rows (lines 5 and 22) ask what another one asks"),
        "{said}"
    );
    assert!(!said.contains("--system") && !dir.join("b/system.txt").exists());
    let val = contents(&dir.join("b/val.jsonl"));
    assert!(
        val.len() == 4 && val.iter().all(|c| c[0] != "q03"),
        "{val:?}"
    );
    let chats: String = (0..20)
        .map(|i| {
            format!(
                r#"{{"messages": [{{"role": "system", "content": "Be short."}}, {{"role": "user", "content": "q{i}"}}, {{"role": "assistant", "content": "a{}"}}]}}"#,
                i % 2
            ) + "\r\n"
        })
        .collect();
    for job in ["answers", "labels"] {
        stdout(new("c.jsonl", &chats, job, job, &[]));
        let system = std::fs::read_to_string(dir.join(job).join("system.txt")).unwrap();
        assert_eq!(system, "Be short.");
        assert_eq!(all(job).len(), 20);
    }

    // Replies of weight 0 stay in the rows as they are. Two rows whose
    // questions differ only in a weight ask the same, so none is kept back.
    let weighted = |q: &str, first: u8, answer: &str| {
        format!(
            r#"{{"messages": [{{"role": "user", "content": "{q}"}}, {{"role": "assistant", "content": "plain", "weight": {first}}}, {{"role": "user", "content": "more"}}, {{"role": "assistant", "content": "{answer}", "weight": 1}}]}}"#
        ) + "\n"
    };
    let chats: String = (0..8)
        .map(|i| {
            let q = format!("q{i}");
            weighted(&q, 0, "a") + &weighted(&q, 1, "b")
        })
        .chain((8..12).map(|i| weighted(&format!("q{i}"), 0, "a")))
        .collect();
    let said = stdout(new("w.jsonl", &chats, "answers", "weights", &[]));
    assert!(
        said.contains("16 rows (lines 1, 2, 3") && said.contains("ask what another one asks"),
        "{said}"
    );
    let part = |name: &str| std::fs::read_to_string(dir.join("weights").join(name)).unwrap();
    let (train, val) = (part("train.jsonl"), part("val.jsonl"));
    assert!(val.lines().count() == 4 && !val.contains(r#""b""#), "{val}");
    assert!(train.contains(r#""weight": 0"#), "{train}");
    let mut lines: Vec<&str> = train.lines().chain(val.lines()).collect();
    let mut want: Vec<&str> = chats.lines().collect();
    lines.sort_unstable();
    want.sort_unstable();
    assert_eq!(lines, want);

    let chats: String = (0..20)
        .map(|i| format!(r#"{{"messages": [{{"role": "user", "content": "q{i}"}}, {{"role": "assistant", "content": "a"}}]}}"#) + "\n")
        .collect();
    // A system message that only one conversation has is not that of all.
    let system = r#"{"messages": [{"role": "system", "content": "Be short."}, "#;
    let one = chats.replacen(r#"{"messages": ["#, system, 1);
    let said = stdout(new("one.jsonl", &one, "answers", "one", &[]));
    assert!(!dir.join("one/system.txt").exists());
    // A row fills the context and one more token, its last target.
    let (_, longest) = said.split_once("The longest row has ").unwrap();
    let longest: usize = longest.split(' ').next().unwrap().parse().unwrap();
    let context = (longest - 1).to_string();
    let said = stdout(new(
        "one.jsonl",
        &one,
        "answers",
        "fits",
        &["--context", &context],
    ));
    assert!(!said.contains("Left out"), "{said}");
    assert_eq!(all("fits").len(), 20);
    // An empty list of tools is none.
    let first = chats.lines().next().unwrap();
    let same = first.replacen('{', r#"{"tools": [], "#, 1);
    let same = format!("{chats}{same}\n");
    let said = stdout(new("same.jsonl", &same, "answers", "same", &[]));
    assert!(
        said.contains(
            "Left out 1 row (line 21) with the same question and answer as an earlier row"
        ),
        "{said}"
    );
    // The template of this model writes no tools.
    let call = r#"{"messages": [{"role": "user", "content": "t"}, {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{}"}}]}], "tools": [{"type": "function"}], "parallel_tool_calls": false}"#;
    // One that differs only in its tools is another row.
    let other = call.replace(
        r#"[{"type": "function"}]"#,
        r#"[{"type": "function", "n": 1}]"#,
    );
    let mixed = format!("{chats}{call}\n{other}\n");
    let run = new("t.jsonl", &mixed, "answers", "tools", &[]);
    // On Windows a name with a slash has quotes in a command.
    let e = String::from_utf8(run.stderr).unwrap().replace('\'', "");
    for want in [
        "t.jsonl has 2 rows (lines 21 and 22) with \"tools\", \"tool_calls\" or the role \"tool\", which \
         model does not read, so nothing was written.",
        "\n  frugl new t.jsonl --job answers --model model -o tools --skip-bad\n",
        "Qwen/Qwen3-0.6B learns them. Then `frugl score` counts a call as right when it has \
         the same tool and the same arguments:",
        "\n  frugl new t.jsonl --job answers --model Qwen/Qwen3-0.6B -o tools\n",
    ] {
        assert!(e.contains(want), "{want}: {e}");
    }
    assert!(!dir.join("tools").exists());
    let said = stdout(new("t.jsonl", &mixed, "answers", "tools", &["--skip-bad"]));
    assert!(
        said.contains("Left out 2 rows (lines 21 and 22) with tools"),
        "{said}"
    );
    // Both ask the same, so neither is kept back to test the other.
    assert!(
        said.contains("2 rows (lines 21 and 22) ask what another one asks"),
        "{said}"
    );
    assert_eq!(all("tools").len(), 20);

    std::fs::remove_file(dir.join("model/model.safetensors")).unwrap();
    std::fs::create_dir(dir.join("empty")).unwrap();
    for out in ["none", "empty"] {
        let run = new("c.jsonl", &chats, "answers", out, &[]);
        assert_eq!(run.status.code(), Some(1), "{run:?}");
    }
    assert!(!dir.join("none").exists());
    assert_eq!(std::fs::read_dir(dir.join("empty")).unwrap().count(), 0);
    let run = new(
        "c.jsonl",
        &chats,
        "answers",
        "none",
        &["--model", "nothing"],
    );
    assert!(
        String::from_utf8(run.stderr)
            .unwrap()
            .contains("--model nothing is not")
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An untrained model that reads pictures, in the directory `model` of `dir`.
fn untrained_eyes(dir: &Path) {
    use frugl_train::json::Json;
    use frugl_train::safetensors::{self, Out};
    let model = dir.join("model");
    std::fs::create_dir_all(&model).unwrap();
    let config = include_str!("../../frugl-train/tests/qwen3_5_images_config.json")
        .replace(r#""vocab_size": 64"#, r#""vocab_size": 263"#)
        .replace(
            r#""max_position_embeddings": 64"#,
            r#""max_position_embeddings": 2048"#,
        )
        .replace(r#""image_token_id": 60"#, r#""image_token_id": 259"#)
        .replace(
            r#""vision_start_token_id": 61"#,
            r#""vision_start_token_id": 260"#,
        )
        .replace(
            r#""vision_end_token_id": 62"#,
            r#""vision_end_token_id": 261"#,
        )
        .replace(r#""video_token_id": 63"#, r#""video_token_id": 262"#)
        .replace(r#""patch_size": 4"#, r#""patch_size": 16"#);
    std::fs::write(model.join("config.json"), config).unwrap();
    let names = [
        "<|image_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|video_pad|>",
    ];
    let more: String = (names.iter().zip(259..))
        .map(|(t, id)| format!(r#", {{"id": {id}, "content": "{t}", "special": true}}"#))
        .collect();
    let end = r#""content": "<|im_end|>", "special": true}"#;
    let tokenizer = chatml_tokenizer().replace(end, &format!("{end}{more}"));
    std::fs::write(model.join("tokenizer.json"), tokenizer).unwrap();
    let template = include_str!("../../frugl-train/tests/chat_templates/Qwen3.5-0.8B.jinja");
    std::fs::write(model.join("chat_template.jinja"), template).unwrap();
    let golden = include_str!("../../frugl-train/tests/qwen3_5_images_golden.json");
    let golden = Json::parse(golden.as_bytes()).unwrap();
    let Some(Json::Obj(tensors)) = golden.get("tensors") else {
        panic!("no tensors")
    };
    let mut rng = frugl_train::Rng(5);
    let outs: Vec<Out> = (tensors.iter())
        .map(|(name, shape)| {
            let Json::Arr(shape) = shape else {
                panic!("{name} has no shape")
            };
            let mut shape: Vec<usize> = (shape.iter())
                .map(|d| d.as_u64().unwrap() as usize)
                .collect();
            if name.ends_with("embed_tokens.weight") {
                shape[0] = 263;
            }
            if let [_, 3, 2, h, w] = &mut shape[..] {
                (*h, *w) = (16, 16);
            }
            let n = shape.iter().product();
            let values: Vec<f32> = (0..n)
                .map(|_| (rng.next_u64() % 256) as f32 / 256.0 - 0.5)
                .collect();
            Out {
                name: name.clone(),
                shape,
                data: Box::new(move || Ok(values.clone().into())),
            }
        })
        .collect();
    let mut file = std::fs::File::create(model.join("model.safetensors")).unwrap();
    safetensors::write(&mut file, &[], &outs).unwrap();
}

/// A table of questions can have the text that holds the answer in a column of its
/// own. A model that learned without it makes things up.
#[test]
fn new_job_does_not_leave_out_what_a_question_needs() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-job-context-{}", std::process::id()));
    untrained_model(&dir);
    let run = |head: &str, more: &[&str]| {
        let rows = (0..30).map(|i| format!("Which one is {i}?,No {i} is Bo.,It is Bo {i}.\n"));
        let table = format!("{head}\n") + &rows.collect::<String>();
        std::fs::write(dir.join("t.csv"), table).unwrap();
        let mut new = Command::new(env!("CARGO_BIN_EXE_frugl"));
        new.args(["new", "t.csv", "--job", "answers", "--model", "model"]);
        let out = new.current_dir(&dir).args(more).output().unwrap();
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    for (head, named) in [
        ("question,context,answer", ["question", "context", "answer"]),
        ("Question,System,Answer", ["Question", "System", "Answer"]),
        (
            "instruction,input,output",
            ["instruction", "input", "output"],
        ),
    ] {
        let e = run(head, &["-o", "x"]);
        let [text, more, label] = named;
        let command = format!("--text {text} --label {label} --model model -o x");
        for want in [
            format!("t.csv has the columns {text:?} and {more:?} and the model would read only"),
            format!("Put both texts into the column {text:?}."),
            command,
        ] {
            assert!(e.contains(&want), "{want}\n{e}");
        }
        assert!(!dir.join("x").exists());
    }
    let named = ["--text", "question", "--label", "answer", "-o", "named"];
    assert_eq!(run("question,context,answer", &named), "");
    // Another column is only not learned.
    assert_eq!(run("question,seen by,answer", &["-o", "other"]), "");
    let e = run("question,passage,answer", &["-o", "x"]);
    assert!(
        e.contains("the columns \"question\" and \"passage\""),
        "{e}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--job fields` reads the texts of a folder with a table that names its files.
/// The number of a row and the day when somebody typed it are in no text, so no
/// model can learn them.
#[test]
fn new_job_fields_reads_a_folder_of_texts() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-job-texts-{}", std::process::id()));
    untrained_model(&dir);
    let bills = dir.join("bills");
    std::fs::create_dir(&bills).unwrap();
    let mut table = "File,Entered on,Shop,Total,Kind\n".to_string();
    for i in 0..30 {
        let (shop, kind) = (format!("Shop {}", i % 7), ["food", "tools"][i % 2]);
        let bill = format!("{shop}\nbill no {i}\nTOTAL 4.{i:02}\n");
        std::fs::write(bills.join(format!("bill-{i:02}.txt")), bill).unwrap();
        table += &format!(
            "bill-{i:02}.txt,2026-03-{:02},{shop},4.{i:02},{kind}\n",
            i + 1
        );
    }
    let named = |data: &str, out: &str, more: &[&str]| {
        let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"));
        run.current_dir(&dir);
        run.args([
            "new", data, "--job", "fields", "--model", "model", "-o", out,
        ]);
        run.args(more).output().unwrap()
    };
    let run = |data: &str, out: &str| named(data, out, &[]);
    let error = |data: &str| {
        let out = run(data, "x");
        assert!(!out.status.success() && !dir.join("x").exists());
        String::from_utf8(out.stderr).unwrap()
    };
    // Without a table it says what to write, and with one next to it which to give.
    let e = error("bills");
    assert!(
        e.contains("has texts and no table") && e.contains("\n  bill-00.txt,2026"),
        "{e}"
    );
    let more = "bill-30.txt,2026-04-01,Shop 1,4.30,food\n";
    std::fs::write(dir.join("bills.csv"), table.clone() + more).unwrap();
    let e = error("bills");
    assert!(
        e.contains("\n  frugl new bills.csv --job fields --model model -o x"),
        "{e}"
    );
    // The new folder is not the one with the texts.
    let mut same = Command::new(env!("CARGO_BIN_EXE_frugl"));
    same.args(["new", "bills", "--job", "fields"]);
    let e = String::from_utf8(same.current_dir(&dir).output().unwrap().stderr).unwrap();
    assert!(
        e.contains("\n  frugl new bills.csv --job fields -o bills-2"),
        "{e}"
    );
    let labels = ["--label", "Shop", "--label", "Total", "--label", "Kind"];
    let e = String::from_utf8(named("bills.csv", "x", &labels).stderr).unwrap();
    assert!(
        e.contains("Line 32: there is no file \"bill-30.txt\" in bills."),
        "{e}"
    );
    std::fs::write(dir.join("bills.csv"), &table).unwrap();
    // The day may be on the bill in other words, so the person decides.
    let e = error("bills.csv").replace('\'', "\"");
    for want in [
        "frugl cannot tell if \"Entered on\" is a field, as its values are not in the texts.",
        "--text File --label Shop --label Total --label Kind",
        "--text File --label \"Entered on\" --label Shop --label Total --label Kind",
    ] {
        assert!(e.contains(want), "{want}\n{e}");
    }
    // A text of its own in the table is the text, and no file takes its place.
    let beside: String = (table.lines().enumerate())
        .map(|(i, l)| match i {
            0 => format!("{l},Text\n"),
            _ => format!("{l},bill {i}\n"),
        })
        .collect();
    std::fs::write(dir.join("beside.csv"), beside).unwrap();
    let said = stdout(named("beside.csv", "beside", &labels));
    assert!(said.contains("the text from \"Text\""), "{said}");
    assert!(!said.contains("The texts are the files"), "{said}");
    // Unless that column has the names of the files.
    std::fs::write(dir.join("named.csv"), table.replacen("File", "Text", 1)).unwrap();
    let said = stdout(named("named.csv", "named", &labels));
    assert!(said.contains("The texts are the files in bills"), "{said}");
    // A file that is no text is a row with a problem.
    let third = bills.join("bill-03.txt");
    let good = std::fs::read(&third).unwrap();
    std::fs::write(&third, [b'a', 0xff, 0, 0xfe]).unwrap();
    let e = String::from_utf8(named("bills.csv", "x", &labels).stderr).unwrap();
    assert!(e.contains("Line 5: ") && e.contains("--skip-bad"), "{e}");
    std::fs::write(&third, good).unwrap();
    let said = stdout(named("bills.csv", "out", &labels));
    for want in [
        "the text from \"File\", the fields from \"Shop\", \"Total\" and \"Kind\". The texts are the \
         files in bills.",
        "Then put new texts in a folder",
        "frugl predict out NEW_FOLDER -o answers.csv",
    ] {
        assert!(said.contains(want), "{want}\n{said}");
    }
    let mut all = contents(&dir.join("out/train.jsonl"));
    all.extend(contents(&dir.join("out/val.jsonl")));
    let want = [
        "Shop 3\nbill no 3\nTOTAL 4.03",
        r#"{"Shop":"Shop 3","Total":"4.03","Kind":"tools"}"#,
    ];
    assert!(all.iter().any(|c| c[1..] == want), "{all:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--job fields` takes a folder of pictures with a table of the right
/// answers. What it writes trains, is scored and answers with the commands
/// that it prints. A picture with a problem is named with its line.
#[test]
fn new_job_fields_learns_from_a_folder_of_pictures() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-job-pages-{}", std::process::id()));
    untrained_eyes(&dir);
    let pages = dir.join("my pages");
    std::fs::create_dir_all(pages.join("may")).unwrap();
    let new = |more: &[&str]| {
        let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"));
        run.args(["new", "my pages", "--job", "fields", "-o", "out"]);
        run.args(more).current_dir(&dir).output().unwrap()
    };
    let error = |out: Output| {
        assert!(!out.status.success(), "{out:?}");
        assert!(!dir.join("out").exists());
        String::from_utf8(out.stderr).unwrap().replace('\\', "/")
    };
    assert!(error(new(&[])).contains("a folder of text, PNG or JPEG files with such a table"));
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../frugl-image/tests/pictures");
    // Bytes after the end of a picture make another file of it.
    let picture = |kind: &str, name: &str, more: &str| {
        let bytes = std::fs::read(from.join(kind)).unwrap();
        std::fs::write(pages.join(name), [&bytes, more.as_bytes()].concat()).unwrap();
    };
    let mut table = "total,file,shop\n".to_string();
    for i in 0..20 {
        let kind = ["photo.png", "tall.jpg"][i % 2];
        let name = format!("may/{i:02}-{kind}");
        picture(kind, &name, &name);
        table += &format!("{i}.50,{name},Bo's\n");
    }
    std::fs::copy(from.join("photo.png"), pages.join("a.png")).unwrap();
    let e = error(new(&[]));
    assert!(
        e.contains("such as my pages/answers.csv:\n  file,date,total\n  a.png,"),
        "{e}"
    );
    let write = |name: &str, text: &str| std::fs::write(pages.join(name), text).unwrap();
    let bad = table.clone() + "1,no.png,Al\n2,../model/x.png,Al\n3,b.png,Al\n4,c,Al\n";
    write("answers.csv", &bad);
    write("b.png", "no picture");
    let model = ["--model", "model"];
    let e = error(new(&model));
    for part in [
        "4 rows have a problem in my pages/answers.csv, so nothing was written:",
        "Line 22: my pages/no.png: ",
        "Line 23: \"../model/x.png\" is no name of a file in the folder of the table.",
        "Line 24: my pages/b.png: ",
        "Line 25: my pages/c: ",
        "\n  frugl new 'my pages/answers.csv' --job fields --model model -o out --skip-bad\n",
    ] {
        assert!(e.contains(part), "no {part:?} in {e}");
    }
    write("._answers.csv", "macOS");
    write("other.csv", &table);
    let e = error(new(&model));
    assert!(
        e.contains("has the tables answers.csv and other.csv. Give"),
        "{e}"
    );
    std::fs::remove_file(pages.join("other.csv")).unwrap();
    write("answers.csv", &table);
    // A model that reads only text is refused with what to do.
    let config = std::fs::read_to_string(dir.join("model/config.json")).unwrap();
    let text = config.replace("\"vision_config\"", "\"other\"");
    std::fs::write(dir.join("model/config.json"), text).unwrap();
    let e = error(new(&model));
    assert!(e.contains("names pictures and model reads none"), "{e}");
    std::fs::write(dir.join("model/config.json"), &config).unwrap();

    // One picture under two names would be learned and tested.
    picture("photo.png", "twin.png", "may/00-photo.png");
    write("answers.csv", &format!("{table}0.50,twin.png,Bo's\n"));
    let e = error(new(&model));
    let twin = "Line 22: \"twin.png\" is the same picture as \"may/00-photo.png\" on line 2.";
    assert!(e.contains(twin), "{e}");
    write("answers.csv", &table);

    // A text with a column of attachments is still a text.
    let mail = |i: usize| format!("Text {i} costs {i}.,{i},{}\n", ["", "a.png"][i / 19]);
    let mails: String = (0..20).map(mail).collect();
    std::fs::write(dir.join("mail.csv"), format!("text,total,file\n{mails}")).unwrap();
    let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"));
    run.args(["new", "mail.csv", "--job", "fields", "--model", "model"]);
    let texts = stdout(run.args(["-o", "mail"]).current_dir(&dir).output().unwrap());
    assert!(texts.contains("the text from \"text\""), "{texts}");

    let said = stdout(new(&[&model[..], &["--steps", "5"]].concat()));
    for part in [
        "the picture from \"file\", the fields from \"total\" and \"shop\".",
        "It trains on 16 rows. 4 are kept back",
    ] {
        assert!(said.contains(part), "no {part:?} in {said}");
    }
    let question = std::fs::read_to_string(dir.join("out/question.txt")).unwrap();
    assert!(
        question.starts_with("Read the picture and give these fields: total, shop."),
        "{question}"
    );
    assert!(!dir.join("out/system.txt").exists());
    let train = std::fs::read_to_string(dir.join("out/train.jsonl")).unwrap();
    assert!(train.contains(r#"{"url": "pictures/may/"#), "{train}");
    let program = std::fs::read_to_string(dir.join("out/job.frugl")).unwrap();
    assert!(program.contains("AdamW(lr = 2e-4);"), "{program}");
    #[cfg(unix)]
    if have_cc() {
        let trained = train_as_told(&dir, &said, "");
        assert!(trained.contains("score it: "), "{trained}");
        assert!(!trained.contains("frugl predict"), "{trained}");
        let score = command_of(&said, "score");
        let scored = paste(&dir, &format!("{score} -o rows.jsonl"));
        assert!(scored.contains("0 of 4 right"), "{scored}");
        assert!(scored.contains("before training: 0 of 4"), "{scored}");
        let rows = std::fs::read_to_string(dir.join("rows.jsonl")).unwrap();
        assert!(rows.contains(r#""question":"pictures/may/"#), "{rows}");
        let ask = command_of(&said, "chat");
        assert!(ask.ends_with(" < out/question.txt"), "{ask}");
        assert!(paste(&dir, ask).ends_with('\n'));
        let trained = paste(&dir, "frugl train out --steps 1 --image-tokens 80");
        assert!(
            trained.contains("score it: frugl score out --image-tokens 80"),
            "{trained}"
        );
        // The next version keeps each picture on its side and learns no refused
        // answer. Its page and the last version read the pictures too.
        let mut more = "file,total,shop,Accepted\n".to_string();
        for line in table.lines().skip(1) {
            let c: Vec<&str> = line.split(',').collect();
            more += &format!("{},{},{},yes\n", c[1], c[0], c[2]);
        }
        for i in 20..26 {
            let name = format!("may/{i}.png");
            picture("photo.png", &name, &name);
            more += &format!("{name},{i}.50,Al's,{}\n", ["yes", "no"][i / 25]);
        }
        write("answers.csv", &more);
        // A picture keeps its name from version to version.
        picture("photo.png", "may/00-photo.png", "new");
        std::fs::rename(pages.join("may/02-photo.png"), pages.join("b.png")).unwrap();
        write("answers.csv", &more.replace("may/02-photo.png", "b.png"));
        let last = ["--last", "out", "--label", "total", "--label", "shop"];
        let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"));
        run.args(["new", "my pages", "--job", "fields", "-o", "next"]);
        let e = {
            let out = run
                .args(model)
                .args(last)
                .current_dir(&dir)
                .output()
                .unwrap();
            assert!(!out.status.success(), "{out:?}");
            String::from_utf8(out.stderr).unwrap().replace('\\', "/")
        };
        for part in [
            "Line 2: \"may/00-photo.png\" is another picture in out. Give the new one",
            "Line 4: \"b.png\" is the picture \"may/02-photo.png\" of out. Give it that name",
        ] {
            assert!(e.contains(part), "no {part:?} in {e}");
        }
        picture("photo.png", "may/00-photo.png", "may/00-photo.png");
        std::fs::rename(pages.join("b.png"), pages.join("may/02-photo.png")).unwrap();
        write("answers.csv", &more);
        let next = "frugl new 'my pages' --job fields --model model --last out -o next --steps 1";
        let said = paste(&dir, &format!("{next} --label total --label shop"));
        assert!(said.contains("5 rows are new since out: "), "{said}");
        assert!(!said.contains("are not in this version"), "{said}");
        let names = |out: &str, file: &str| -> Vec<String> {
            let text = std::fs::read_to_string(dir.join(out).join(file)).unwrap();
            let part = |l: &str| l.split_once("pictures/").unwrap().1.to_string();
            let name = |l: &str| part(l).split('"').next().unwrap().to_string();
            text.lines().map(name).collect()
        };
        for file in ["train.jsonl", "val.jsonl"] {
            let new = names("next", file);
            assert!(names("out", file).iter().all(|n| new.contains(n)), "{file}");
            assert!(!new.contains(&"may/25.png".into()), "{file}");
        }
        paste(&dir, "frugl train next --steps 1");
        let score = "frugl score next --last out --no-untrained --page page.html";
        let scored = paste(&dir, score);
        assert!(
            scored.contains("Next to the last version in out: 0 of "),
            "{scored}"
        );
        assert!(!scored.contains("One of the two versions"), "{scored}");
        let page = std::fs::read_to_string(dir.join("page.html")).unwrap();
        assert!(page.contains("pictures/may/"), "{page}");
        // These read only texts.
        std::fs::write(dir.join("new.txt"), "a text\n").unwrap();
        for (args, want) in [
            (
                ["predict", "out", "new.txt"],
                "this model learned from pictures",
            ),
            (["score", "out", "--wrong=5"], "--wrong sorts texts"),
        ] {
            let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"));
            let run = run.args(args.iter().flat_map(|a| a.split('=')));
            let out = run.current_dir(&dir).output().unwrap();
            let e = String::from_utf8(out.stderr).unwrap();
            assert!(!out.status.success() && e.contains(want), "{e}");
        }
    }
    assert!(!said.contains("frugl predict"), "{said}");
    assert!(command_of(&said, "serve").ends_with(" --image-tokens 1024"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--job tiny` writes a program for questions from any format and one for a
/// text, and both train with the commands that it prints.
#[test]
fn new_job_tiny_trains_from_nothing() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-job-tiny-{}", std::process::id()));
    let csv = "question,answer\n\"2 > 1?\",\"yes,\nit is\"\nred or blue?,red\nred or blue?,red\n";
    let jsonl =
        "{\"q\": \"2 > 1?\", \"a\": \"yes, it is\"}\n{\"q\": \"red or blue?\", \"a\": \"red\"}\n";
    let txt = "2 > 1? => yes, it is\r\n\r\nred or blue? => red\r\n";
    let mut said = String::new();
    for (name, text, out) in [
        ("a.csv", csv, "a"),
        ("b.jsonl", jsonl, "b"),
        ("c.txt", txt, "c"),
    ] {
        said = stdout(new_job(
            &dir,
            name,
            text.as_bytes(),
            &["--job", "tiny", "-o", out],
        ));
        assert!(
            said.contains("trains on all 2 rows and keeps none back"),
            "{said}"
        );
        let train = std::fs::read_to_string(dir.join(out).join("train.txt")).unwrap();
        assert_eq!(train, "2 > 1? => yes, it is\nred or blue? => red\n");
        assert!(!dir.join(out).join("val.txt").exists());
    }
    let ask = command_of(&said, "chat");
    assert!(ask.starts_with("echo '2 > 1?' | "), "{ask}");
    // `frugl serve` takes no model without a tokenizer.
    assert!(!said.contains("frugl serve"), "{said}");
    assert!(said.contains("send the whole folder c."), "{said}");
    let long = format!("question,answer\n{},b\nc,d\ne,f\n", "x".repeat(600));
    let args = ["--job", "tiny", "-o", "d", "--skip-bad"];
    let out = new_job(&dir, "d.csv", long.as_bytes(), &args[..4]);
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(
        e.contains("1 row (line 2) longer than 512 characters."),
        "{e}"
    );
    assert!(
        e.contains("\n  frugl new d.csv --job tiny --context 604 -o d\n"),
        "{e}"
    );
    let short = stdout(new_job(&dir, "d.csv", long.as_bytes(), &args));
    assert!(short.contains("Left out 1 row (line 2) longer"), "{short}");
    assert!(short.contains("trains on all 2 rows"), "{short}");
    let story: String = (0..200)
        .map(|i| format!("Day {i} was a good day.\n"))
        .collect();
    let args = ["--job", "tiny", "--steps", "10", "-o", "s"];
    let text = stdout(new_job(&dir, "s.txt", story.as_bytes(), &args));
    assert!(text.contains("Read s.txt as a text to continue."), "{text}");
    assert!(text.contains("again with --steps 40 and"), "{text}");
    #[cfg(unix)]
    if have_cc() {
        // It knows both answers after 100 steps.
        train_as_told(&dir, &said, " --steps 1000");
        assert_eq!(paste(&dir, ask), "yes, it is\n");
        // As the PowerShell of Windows writes it.
        let wide = "\u{feff}red or blue?\r\n2 > 1?\r\n".encode_utf16();
        let wide: Vec<u8> = wide.flat_map(u16::to_le_bytes).collect();
        std::fs::write(dir.join("new.txt"), wide).unwrap();
        paste(&dir, command_of(&said, "predict"));
        assert_eq!(
            std::fs::read_to_string(dir.join("answers.csv")).unwrap(),
            "text,predicted\r\nred or blue?,red\r\n2 > 1?,\"yes, it is\"\r\n"
        );
        // A run that saves nothing says how to save, and that run what to do
        // with the model.
        let run = "frugl train s/job.frugl --steps 2 --sample 0";
        let again = paste(&dir, run);
        let again = again.lines().last().unwrap().split_once(": ").unwrap().1;
        assert_eq!(again, format!("{run} --save s/job.ck"));
        paste(&dir, again);
        let saved = paste(&dir, again);
        assert!(saved.contains("\nscore it: frugl score s/job.frugl --load s/job.ck\n"));
        let more = paste(&dir, "frugl train s/job.frugl --steps 2 --sample 0");
        assert!(more.ends_with(" --save s/job-2.ck\n"), "{more}");
        train_as_told(&dir, &text, "");
        paste(&dir, command_of(&text, "sample"));
        // Its steps get smaller until the last one, so more teach nothing.
        let on = paste(&dir, "frugl train s/job.frugl --load s/mine.ck --steps 2");
        assert!(
            on.contains("note: after step 10 the optimizer of this program changes nothing"),
            "{on}"
        );
        assert!(!saved.contains("changes nothing"), "{saved}");
        // Nobody reads the file of a detached run, so its command and its
        // status say so too.
        let on = "frugl train s/job.frugl --load s/mine.ck --steps 2 --save s/on.ck --detach";
        let on = paste(&dir, on);
        assert_eq!(
            on.matches("note: after step 10 the optimizer").count(),
            1,
            "{on}"
        );
        let done = paste(&dir, "frugl status s/on.ck --wait 60");
        assert!(done.contains("note: after step 10 the optimizer"), "{done}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Each tensor of these programs is within its limit, but all of them
/// together are more than any computer can address.
#[test]
fn a_program_that_no_computer_can_address_is_an_error() {
    let dir = folder("huge");
    let n = 1u64 << 59;
    let decls = |line: &dyn Fn(char) -> String| ('a'..='h').map(line).collect::<String>();
    let ty = format!("f32[{n},2]");
    let sum: String = ('b'..='h')
        .zip(
            ["a"]
                .into_iter()
                .chain(["sb", "sc", "sd", "se", "sf", "sg"]),
        )
        .map(|(p, x)| format!("%s{p} = add(%{x}, %{p}) : {ty}\n"))
        .collect();
    let graph = decls(&|p| format!("param {p}: {ty} = zeros\n%{p} = param({p}) : {ty}\n"))
        + &sum
        + "%l = reduce_sum(%sh, axes=[0,1]) : f32[]\noutput loss = %l\n";
    // 16 params, so that the number of their values is 2^64.
    let params: String = (0..16)
        .map(|i| format!("  param p{i}: f32[{n}, 2] = zeros;\n"))
        .collect();
    let program = format!(
        "model M {{\n{params}}}\n\
         optimizer S(lr: f32) {{ step(p, g, t) {{ p = p - lr * g; }} }}\n\
         train x {{ model M; data train = tokens(\"a.txt\", 2, 4); loss mean(model.p0 * model.p1);\n\
         optimizer S(lr = 0.1); steps 1; }}\n"
    );
    let files = [("huge.fgir", graph), ("huge.frugl", program)].map(|(name, text)| {
        let path = dir.join(name).to_str().unwrap().to_string();
        std::fs::write(&path, text).unwrap();
        path
    });
    let out = dir.join("c").to_str().unwrap().to_string();
    let want = "the program needs more memory than a computer can address";
    for file in &files {
        let commands: [&[&str]; 6] = [
            &["plan", file],
            &["plan", file, "--budget", "8GiB"],
            &["build", file, "-o", &out],
            &["build", file, "-o", &out, "--no-reuse"],
            &["run", file],
            &["run", file, "--f32"],
        ];
        for args in commands {
            let r = frugl(args);
            assert_eq!(r.status.code(), Some(1), "{args:?}");
            let e = String::from_utf8(r.stderr).unwrap();
            let e = e.replace(&format!("{file}: "), "");
            assert_eq!(e, format!("error: {want}\n"), "{args:?}");
        }
        // Both need no memory for the values.
        assert!(frugl(&["check", file]).status.success());
        assert!(frugl(&["grad", file]).status.success());
    }
    let check = String::from_utf8(frugl(&["check", &files[1]]).stdout).unwrap();
    assert!(
        check.contains("16 params (18446744073709551616 values)"),
        "{check}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl fmt` writes the files that need it, `--check` only names them and
/// a file with a mistake stays as it is.
#[test]
fn fmt_writes_and_checks() {
    let dir = folder("cli-fmt");
    let file = |name: &str, text: &str| {
        let path = dir.join(name).to_str().unwrap().to_string();
        std::fs::write(&path, text).unwrap();
        path
    };
    let a = file("a.frugl", "const A=1;// one\n");
    let b = file("b.frugl", "const B = 2;\n");
    let bad = file("bad.frugl", "const C = ;\n");
    let run = |args: &[&str]| {
        let out = frugl(args);
        let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
        (out.status.code(), text(out.stdout), text(out.stderr))
    };
    let say = format!("{a}: not formatted\n");
    let want = (
        Some(1),
        say,
        "error: run `frugl fmt` on 1 file\n".to_string(),
    );
    assert_eq!(run(&["fmt", "--check", &a, &b]), want);
    assert_eq!(std::fs::read_to_string(&a).unwrap(), "const A=1;// one\n");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&a, PermissionsExt::from_mode(0o750)).unwrap();
    }
    // The mistake in one file does not stop the others.
    let (code, stdout, stderr) = run(&["fmt", &bad, &a, &b]);
    assert_eq!((code, stdout), (Some(1), format!("{a}: formatted\n")));
    assert!(
        stderr.starts_with(&format!("{bad}:1:11: error: expected an expression")),
        "{stderr}"
    );
    assert!(
        stderr.ends_with("error: could not format 1 file\n"),
        "{stderr}"
    );
    assert_eq!(std::fs::read_to_string(&bad).unwrap(), "const C = ;\n");
    assert_eq!(
        std::fs::read_to_string(&a).unwrap(),
        "const A = 1; // one\n"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&a).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o750);
    }
    let nothing = (Some(0), String::new(), String::new());
    assert_eq!(run(&["fmt", "--check", &a, &b]), nothing);
    let (code, _, stderr) = run(&["fmt", "--chek", &a]);
    assert_eq!(code, Some(1));
    assert!(stderr.contains("did you mean `--check`?"), "{stderr}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A program that reads columns trains and reports its rows. What needs text
/// says so and a missing file comes with the Python that writes it.
#[test]
fn columns_train_and_the_text_commands_say_why_they_cannot() {
    let dir = folder("cli-columns");
    let path = |f: &str| dir.join(f).to_str().unwrap().to_string();
    let prog = path("mean.frugl");
    let src = "model M { param w: f32 = zeros; }
train mean {
  model M;
  data train = columns(\"train.safetensors\"), val = columns(\"val.safetensors\");
  batch y: f32[2];
  loss mean((batch.y - model.w) ** 2);
  optimizer AdamW(lr = 0.1);
  steps 4;
  eval every 4 on val batches 1;
}
";
    std::fs::write(&prog, src).unwrap();
    let fails = |args: &[&str]| {
        let out = frugl(args);
        assert!(!out.status.success(), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    let train = ["train", &prog, "--backend", "interp"];
    let e = fails(&train);
    assert!(e.contains("save_file({\"y\": y.copy()}"), "{e}");
    let csv = path("csv.frugl");
    std::fs::write(&csv, src.replace("train.safetensors", "t.csv")).unwrap();
    let e = fails(&["train", &csv, "--backend", "interp"]);
    assert!(e.contains("`columns` reads a .safetensors file"), "{e}");
    assert!(e.contains("t.safetensors\")"), "{e}");

    for file in ["train", "val"] {
        let head = r#"{"y":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
        bytes.extend(head.as_bytes());
        bytes.extend([1.0f32, 2.0, 3.0, 4.0].map(f32::to_le_bytes).concat());
        std::fs::write(path(&format!("{file}.safetensors")), bytes).unwrap();
    }
    let ck = path("mean.ck");
    let out = frugl(&[&train[..], &["--save", &ck]].concat());
    let text = stdout(out);
    assert!(
        text.contains("1 params, 4 training rows, batch 2 rows"),
        "{text}"
    );
    assert!(text.contains(" rows/s"), "{text}");

    // No command writes over the table.
    for file in ["train.safetensors", "val.safetensors"] {
        let file = path(file);
        let before = std::fs::read(&file).unwrap();
        for args in [
            [&train[..], &["--save", &file]].concat(),
            vec!["export", &prog, "--load", &ck, "-o", &file],
        ] {
            let e = fails(&args);
            assert!(e.contains("holds the data of the program"), "{e}");
            assert!(std::fs::read(&file).unwrap() == before, "{args:?}");
        }
    }

    let e = fails(&["chat", &prog, "--load", &ck]);
    assert!(e.contains("the program reads `columns`"), "{e}");
    let e = fails(&["score", &prog, "--load", &ck]);
    assert!(e.contains("Its score is the `val`"), "{e}");

    // The params go to another program without the table.
    std::fs::remove_file(path("train.safetensors")).unwrap();
    std::fs::remove_file(path("val.safetensors")).unwrap();
    let out = frugl(&[
        "export",
        &prog,
        "--load",
        &ck,
        "-o",
        &path("out.safetensors"),
    ]);
    assert!(out.status.success(), "{out:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--profile` prints a table of lines after the run, which trains as it
/// does without. Only the C backend has one.
#[test]
fn train_shows_the_lines_that_take_the_time() {
    let dir = folder("cli-profile");
    std::fs::write(dir.join("a.txt"), "one two three four five six seven\n").unwrap();
    let file = dir.join("m.frugl");
    let src = "model M { param w: f32[32, 32] = normal(1.0); }
fn forward(x: f32[2, 4, 32]) -> f32[2, 4, 32] {
  return gelu(x * 2.0);
}
train t {
  model M;
  data train = tokens(\"a.txt\", 2, 4);
  loss mean(cross_entropy(forward(model.w[batch.idx]), batch.tgt));
  optimizer AdamW(lr = 0.1);
  steps 4;
}
";
    std::fs::write(&file, src).unwrap();
    let train = |args: &[&str]| {
        let all = ["train", file.to_str().unwrap(), "--sample", "0"];
        frugl(&[&all, args].concat())
    };
    let out = train(&["--backend", "interp", "--profile"]);
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    let want = "error: --profile times the step of the C backend, write --backend c\n";
    assert_eq!(stderr, want);
    if have_cc() {
        let cc = ["--backend", "c", "--portable-gemm"];
        let stdout = |out: Output| {
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap()
        };
        let plain = stdout(train(&cc));
        let timed = stdout(train(&[&cc[..], &["--profile"]].concat()));
        assert!(!plain.contains("of a training step go"), "{plain}");
        let table = &timed[timed.find("where the ").expect(&timed)..];
        for part in [
            "  line 3, forward: return gelu(x * 2.0);\n",
            "  line 9, t: optimizer AdamW(lr = 0.1);\n",
            "  everything else\n",
        ] {
            assert!(table.contains(part), "{part:?} in {timed}");
        }
        let losses = |s: &str| {
            let end = s.find("4 steps in").unwrap();
            s[s.find("step  loss").unwrap()..end].to_string()
        };
        assert_eq!(losses(&plain), losses(&timed));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The options at the ends of the rows of `frugl plan --choices` and what
/// each says of memory in its first columns.
fn choices(table: &str) -> Vec<(Vec<String>, String)> {
    let row = |l: &str| {
        let (cells, options) = l.split_once("--")?;
        let cells = cells.trim();
        if !cells.ends_with(['x', '*']) {
            return None;
        }
        let options = format!("--{options}");
        let options = options.split("  ").next()?.split(' ').map(String::from);
        Some((options.collect(), cells.to_string()))
    };
    table.lines().skip(2).filter_map(row).collect()
}

/// Each row of `frugl plan --choices` names the options that plan and train
/// with exactly its memory. The first is the fastest and the last the
/// smallest, each a tenth smaller than the one before in some memory.
#[test]
fn each_choice_trains_in_the_memory_it_shows() {
    let program = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/gpt2-124m/gpt2_16x256.frugl"
    );
    for backend in ["c", "cuda"] {
        let on = |more: &[&str]| {
            let out = frugl(&[&["plan", program, "--backend", backend], more].concat());
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap()
        };
        let table = on(&["--choices"]);
        // A path with a backslash stands in quotes.
        let named = match program.contains('\\') {
            true => format!("'{program}'"),
            false => program.to_string(),
        };
        let command = format!("  frugl train {named} --backend {backend}\n");
        assert!(table.contains(&command), "{table}");
        let rows = choices(&table);
        assert!((3..=6).contains(&rows.len()), "{table}");
        assert_eq!(rows[0].0, ["--budget", "none"], "{table}");
        assert!(rows[0].1.ends_with("1.0x"), "{table}");
        for (options, cells) in &rows {
            let plan = on(&options.iter().map(String::as_str).collect::<Vec<_>>());
            let size = cells.split(" GiB").next().unwrap();
            let says = match backend {
                "c" => format!("total planned          {size} GiB"),
                _ => format!("on a CUDA GPU {size} GiB in all"),
            };
            assert!(plan.contains(&says), "{says}\n{plan}\n{table}");
        }
        let again = table.contains("* computes some values again");
        assert_eq!(again, backend == "cuda", "{table}");
    }
}

/// A step that has no smaller plan gives no choice and says so.
#[test]
fn a_step_without_a_choice_says_so() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/wine/wine.frugl"
    );
    let out = frugl(&["plan", path, "--choices"]);
    let table = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success(), "{table}");
    let says = "there is nothing to choose, no other plan is clearly smaller\n";
    assert!(table.contains(says), "{table}");
    assert_eq!(choices(&table).len(), 1, "{table}");
    for (flag, value) in [("--budget", "1GiB"), ("--rows", "2")] {
        let out = frugl(&["plan", path, "--choices", flag, value]);
        let e = String::from_utf8(out.stderr).unwrap();
        assert!(
            !out.status.success() && e.contains(&format!("leave out {flag}")),
            "{e}"
        );
    }
}

/// A budget that is too small names the nearest plans that fit, with the
/// options to copy, and each of them plans.
#[test]
fn a_refused_budget_names_the_nearest_plans() {
    let program = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/gpt2-124m/gpt2_16x256.frugl"
    );
    let plan = |budget: &str| frugl(&["plan", program, "--backend", "c", "--budget", budget]);
    let out = plan("1GiB");
    let e = String::from_utf8(out.stderr).unwrap();
    assert!(!out.status.success(), "{e}");
    let (why, near) = e.split_once("\n  the nearest plans that fit:\n").expect(&e);
    assert!(
        why.contains("training step does not fit: budget 1.00 GiB"),
        "{e}"
    );
    let rows = choices(&format!("\n{near}"));
    assert!(!rows.is_empty(), "{e}");
    for (options, _) in rows {
        assert_eq!(options[0], "--budget", "{e}");
        assert!(plan(&options[1]).status.success(), "{e}");
    }
}

/// The cafe commands of the README fail with the next command, so that a first
/// run can go on after a missing file, a wrong folder, no `--job` or no Ollama.
#[test]
fn the_cafe_commands_name_the_next_step() {
    let dir = std::env::temp_dir().join(format!("frugl-cafe-first-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let csv = include_str!("../../../docs/cafe/cafe.csv");
    let curl = if cfg!(windows) { "curl.exe" } else { "curl" };
    let get = format!("{curl} -fLO https://ambujone.github.io/frugl/cafe/cafe.csv");
    let run = |args: &[&str], path: Option<&str>| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_frugl"));
        cmd.args(args).current_dir(&dir);
        if let Some(path) = path {
            cmd.env("PATH", path);
        }
        cmd.env("OLLAMA_MODELS", dir.join("no-ollama"));
        let out = cmd.output().unwrap();
        let err = String::from_utf8(out.stderr).unwrap().replace("\r\n", "\n");
        (out.status.success(), err)
    };
    let (ok, err) = run(
        &[
            "new",
            "cafe.csv",
            "--job",
            "answers",
            "--model",
            "ollama:qwen3:0.6b",
        ],
        None,
    );
    assert!(!ok, "{err}");
    assert!(err.contains(&get), "{err}");
    let (ok, err) = run(&["train", "cafe"], None);
    assert!(!ok, "{err}");
    assert!(
        err.contains(&get)
            && err.contains("frugl new cafe.csv --job answers --model ollama:qwen3:0.6b")
            && err.contains("frugl train cafe"),
        "{err}"
    );
    std::fs::write(dir.join("cafe.csv"), csv).unwrap();
    let (ok, err) = run(&["new", "cafe.csv"], None);
    assert!(!ok, "{err}");
    assert!(
        err.contains("frugl new cafe.csv --job answers -o my-answers"),
        "{err}"
    );
    let (ok, err) = run(&["train", "cafe"], None);
    assert!(!ok, "{err}");
    assert!(
        err.contains("frugl new cafe.csv --job answers --model ollama:qwen3:0.6b"),
        "{err}"
    );
    let (ok, err) = run(&["train", "cafe.csv"], None);
    assert!(!ok, "{err}");
    assert!(
        err.contains("frugl new cafe.csv --job answers --model ollama:qwen3:0.6b"),
        "{err}"
    );
    std::fs::create_dir(dir.join("cafe")).unwrap();
    let (ok, err) = run(&["train", "cafe"], None);
    assert!(!ok, "{err}");
    assert!(err.contains("folder without a job"), "{err}");
    assert!(
        err.contains("frugl new cafe.csv --job answers --model ollama:qwen3:0.6b"),
        "{err}"
    );
    // The slash that a shell adds to the name of a folder changes nothing.
    let (ok, err) = run(&["train", "cafe/"], None);
    assert!(!ok, "{err}");
    assert!(
        err.contains("frugl new cafe.csv --job answers --model ollama:qwen3:0.6b")
            && !err.contains("curl"),
        "{err}"
    );
    // A folder with one program of another name can train that one.
    std::fs::write(dir.join("cafe").join("chat.frugl"), "").unwrap();
    let (ok, err) = run(&["train", "cafe"], None);
    assert!(!ok, "{err}");
    let program = Path::new("cafe").join("chat.frugl");
    assert!(
        err.contains("Train the program in it:\n  frugl train ")
            && err.contains(program.to_str().unwrap())
            && !err.contains("frugl new"),
        "{err}"
    );
    std::fs::remove_dir_all(dir.join("cafe")).unwrap();
    let empty = dir.join("no-bin");
    std::fs::create_dir(&empty).unwrap();
    let (ok, err) = run(
        &[
            "new",
            "cafe.csv",
            "--job",
            "answers",
            "--model",
            "ollama:qwen3:0.6b",
        ],
        Some(empty.to_str().unwrap()),
    );
    assert!(!ok, "{err}");
    assert!(
        err.contains("Ollama is not installed") && err.contains("ollama pull qwen3:0.6b"),
        "{err}"
    );
    let (ok, err) = run(&["new", "gone.csv", "--job", "answers"], None);
    assert!(!ok, "{err}");
    assert!(
        err.contains("Put gone.csv in this folder, or run this in the folder that has it"),
        "{err}"
    );
    let gone = dir.join("no-such").join("gone.csv");
    let (ok, err) = run(&["new", gone.to_str().unwrap(), "--job", "answers"], None);
    assert!(!ok, "{err}");
    assert!(
        err.contains("gone.csv") && !err.contains("in this folder"),
        "{err}"
    );
    let bom = format!("\u{feff}{csv}");
    std::fs::write(dir.join("cafe.csv"), bom).unwrap();
    let (ok, err) = run(&["new", "cafe.csv"], None);
    assert!(!ok, "{err}");
    assert!(
        err.contains("frugl new cafe.csv --job answers -o my-answers"),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `frugl new` reads a live call log and writes the same conversations as
/// from a training file. A line with no reply names the line and the field.
#[test]
fn new_job_reads_call_logs() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-job-calls-{}", std::process::id()));
    let answers = ["--job", "answers", "-o", "out"];
    let asked = |i: usize| format!("q{i:02}");
    let reply = |i: usize| format!("a{i:02}");
    let train = |i: usize| {
        format!(
            r#"{{"messages": [{{"role": "user", "content": "{}"}}, {{"role": "assistant", "content": "{}"}}]}}"#,
            asked(i),
            reply(i)
        )
    };
    let openai = |i: usize| {
        format!(
            r#"{{"messages": [{{"role": "user", "content": "{}"}}], "choices": [{{"message": {{"role": "assistant", "content": "{}", "refusal": null}}}}]}}"#,
            asked(i),
            reply(i)
        )
    };
    let nested = |i: usize| {
        format!(
            r#"{{"request": {{"messages": [{{"role": "user", "content": "{}"}}]}}, "response": {{"choices": [{{"message": {{"role": "assistant", "content": "{}"}}}}]}}}}"#,
            asked(i),
            reply(i)
        )
    };
    let litellm = |i: usize| {
        format!(
            r#"{{"id": "chatcmpl-{i}", "call_type": "completion", "model": "gpt", "messages": [{{"role": "user", "content": "{}"}}], "response": {{"choices": [{{"message": {{"role": "assistant", "content": "{}"}}}}]}}}}"#,
            asked(i),
            reply(i)
        )
    };
    let litellm_text = |i: usize| {
        format!(
            r#"{{"messages": "[{{\"role\": \"user\", \"content\": \"{}\"}}]", "response": "{{\"choices\": [{{\"message\": {{\"role\": \"assistant\", \"content\": \"{}\"}}}}]}}"}}"#,
            asked(i),
            reply(i)
        )
    };
    let file = |row: &dyn Fn(usize) -> String| (0..12).map(|i| row(i) + "\n").collect::<String>();
    let e = {
        let rows = file(&openai)
            + r#"{"messages": [{"role": "user", "content": "q12"}], "choices": []}"#
            + "\n";
        let out = new_job(&dir, "bad.jsonl", rows.as_bytes(), &answers);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    assert!(e.contains("Line 13: \"choices\" is empty."), "{e}");
    assert!(e.contains("--skip-bad"), "{e}");
    assert!(!dir.join("out").exists());
    let only = (0..12)
        .map(|i| {
            format!(
                r#"{{"choices": [{{"message": {{"role": "assistant", "content": "a{i:02}"}}}}]}}"#
            ) + "\n"
        })
        .collect::<String>();
    let e = {
        let out = new_job(&dir, "choices.jsonl", only.as_bytes(), &answers);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    assert!(
        e.contains("Line 1: there is no list called \"messages\"."),
        "{e}"
    );

    untrained_model(&dir);
    let new = |data: &str, text: &str, out: &str, extra: &[&str]| {
        let args = [
            &["--job", "answers", "--model", "model", "-o", out][..],
            extra,
        ]
        .concat();
        new_job(&dir, data, text.as_bytes(), &args)
    };
    let all = |out: &str| {
        let part = |name: &str| contents(&dir.join(out).join(name));
        let mut all = [part("train.jsonl"), part("val.jsonl")].concat();
        all.sort();
        all
    };
    let want: Vec<Vec<String>> = (0..12).map(|i| vec![asked(i), reply(i)]).collect();
    for (name, rows, out) in [
        ("openai.jsonl", file(&openai), "openai"),
        ("nested.jsonl", file(&nested), "nested"),
        ("lite.jsonl", file(&litellm), "lite"),
        ("lite-text.jsonl", file(&litellm_text), "lite-text"),
        ("train.jsonl", file(&train), "train"),
    ] {
        let said = stdout(new(name, &rows, out, &[]));
        assert!(said.contains("Wrote "), "{said}");
        assert!(said.contains("frugl train "), "{said}");
        assert!(said.contains("frugl score "), "{said}");
        assert_eq!(all(out), want, "{name}");
    }
    let mixed: String = (0..12)
        .map(|i| match i % 3 {
            0 => train(i),
            1 => openai(i),
            _ => litellm(i),
        } + "\n")
        .collect();
    stdout(new("mixed.jsonl", &mixed, "mixed", &[]));
    assert_eq!(all("mixed"), want);
    let skipped = file(&openai)
        + r#"{"messages": [{"role": "user", "content": "q12"}], "choices": []}"#
        + "\n";
    let said = stdout(new("skip.jsonl", &skipped, "skip", &["--skip-bad"]));
    assert!(
        said.contains("Left out 1 row (line 13) with a problem."),
        "{said}"
    );
    assert_eq!(all("skip"), want);
    // A reply that only calls tools often has `"content": null`. A model
    // whose template writes tools keeps that row.
    let template = include_str!("../../frugl-train/tests/chat_templates/Qwen3-0.6B.jinja");
    let template = Json::Obj(vec![("chat_template".into(), Json::Str(template.into()))]);
    std::fs::write(dir.join("model/tokenizer_config.json"), template.tojson()).unwrap();
    let tools = |i: usize| {
        format!(
            r#"{{"messages": [{{"role": "user", "content": "{}"}}], "tools": [{{"type": "function", "function": {{"name": "f"}}}}], "choices": [{{"message": {{"role": "assistant", "content": null, "tool_calls": [{{"type": "function", "function": {{"name": "f", "arguments": "{{}}"}}}}]}}}}]}}"#,
            asked(i)
        )
    };
    let said = stdout(new("tools.jsonl", &file(&tools), "tools", &[]));
    assert!(said.contains("Wrote "), "{said}");
    let written = std::fs::read_to_string(dir.join("tools/train.jsonl")).unwrap()
        + &std::fs::read_to_string(dir.join("tools/val.jsonl")).unwrap();
    assert!(written.contains("tool_calls"), "{written}");
    assert!(!written.contains("null"), "{written}");
    assert_eq!(all("tools").len(), 12);
    // A later turn keeps an earlier assistant call with `"content": null`.
    let turns = |i: usize| {
        format!(
            r#"{{"messages": [{{"role": "user", "content": "{}", "name": "n"}}, {{"role": "assistant", "content": null, "refusal": null, "tool_calls": [{{"id": "c1", "type": "function", "function": {{"name": "f", "arguments": "{{}}"}}}}]}}, {{"role": "tool", "tool_call_id": "c1", "name": "f", "content": "ok"}}], "tools": [{{"type": "function", "function": {{"name": "f"}}}}], "choices": [{{"message": {{"role": "assistant", "content": "{}"}}}}]}}"#,
            asked(i),
            reply(i)
        )
    };
    let said = stdout(new("turns.jsonl", &file(&turns), "turns", &[]));
    assert!(said.contains("Wrote "), "{said}");
    let written = std::fs::read_to_string(dir.join("turns/train.jsonl")).unwrap()
        + &std::fs::read_to_string(dir.join("turns/val.jsonl")).unwrap();
    assert!(written.contains("tool_calls"), "{written}");
    assert!(written.contains("tool_call_id"), "{written}");
    assert!(!written.contains("null"), "{written}");
    assert!(!written.contains("refusal"), "{written}");
    assert_eq!(all("turns").len(), 12);
    // The second call of a chat has the first one in it. No row teaches the
    // reply of another, or the score would count an answer that it learned.
    let chat = |i: usize| {
        let (q, a) = (asked(i), reply(i));
        let first = format!(r#"{{"role": "user", "content": "{q}"}}"#);
        let both = format!(
            r#"{first}, {{"role": "assistant", "content": "{a}"}}, {{"role": "user", "content": "more {q}"}}"#
        );
        let call = |messages: &str, a: &str| {
            format!(
                r#"{{"messages": [{messages}], "choices": [{{"finish_reason": "stop", "message": {{"role": "assistant", "content": "{a}"}}}}]}}"#
            )
        };
        call(&first, &a) + "\n" + &call(&both, &format!("more {a}"))
    };
    stdout(new("chat.jsonl", &file(&chat), "chat", &[]));
    let learned = |name: &str| -> Vec<String> {
        let chats = frugl_train::read_chats(&dir.join("chat").join(name)).unwrap();
        (chats.into_iter().flat_map(|c| c.messages))
            .filter(|m| m.role == frugl_train::Role::Assistant && m.learned)
            .map(|m| m.content)
            .collect()
    };
    let (train, val) = (learned("train.jsonl"), learned("val.jsonl"));
    assert!(
        !val.is_empty() && val.iter().all(|a| !train.contains(a)),
        "{train:?} {val:?}"
    );
    assert_eq!(train.len() + val.len(), 24, "{train:?} {val:?}");
    // Tables with columns of the same names stay tables.
    let quiz = |i: usize| {
        format!(
            r#"{{"question": "{}", "choices": ["{}", "b"], "answer": "{1}"}}"#,
            asked(i),
            reply(i)
        )
    };
    let mail = |i: usize| {
        format!(
            r#"{{"request": "{}", "response": "{}"}}"#,
            asked(i),
            reply(i)
        )
    };
    for (name, rows, out) in [
        ("quiz.jsonl", file(&quiz), "quiz"),
        ("mail.jsonl", file(&mail), "mail"),
    ] {
        stdout(new(name, &rows, out, &[]));
        assert_eq!(all(out), want, "{name}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model with only the files of Mistral, as NemoChonk Nano, downloads, trains
/// on weights that come one file at a time and answers in a chat. An export has
/// its files too.
#[cfg(unix)]
#[test]
fn a_model_with_only_the_files_of_mistral_trains_and_chats() {
    use std::{io::Write, process::Stdio};
    if !have_curl() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-cli-own-{}", std::process::id()));
    let model = dir.join("model");
    std::fs::create_dir_all(&model).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "tie_word_embeddings": true, "vocab_size": 1175, "hidden_act": "silu"}"#;
    std::fs::write(path("params.json"), config).unwrap();
    let tekken = include_str!("../../frugl-train/tests/tekken.json");
    std::fs::write(path("tekken.json"), tekken).unwrap();
    for f in ["train.jsonl", "val.jsonl"] {
        std::fs::write(path(f), PING_CHATS).unwrap();
    }
    let run = |args: &[&str]| {
        let out = frugl(args);
        assert!(out.status.success(), "{args:?} {out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let new = ["--chat", "--batch", "2", "--context", "64", "-o"];
    let program = path("export.frugl");
    run(&[&["new", &path("params.json")], &new[..], &[&program]].concat());
    let src = std::fs::read_to_string(&program).unwrap();
    assert!(src.contains("--tokenizer tekken.json"), "{src}");
    let from = r#" from "consolidated.safetensors""#;
    assert!(src.contains(from), "{src}");
    std::fs::write(path("tiny.frugl"), src.replace(from, "")).unwrap();
    let (tiny, tk, ck) = (path("tiny.frugl"), path("tekken.json"), path("tiny.ck"));
    let steps = ["--backend", "interp", "--steps", "1", "--save", &ck];
    run(&[&["train", &tiny, "--tokenizer", &tk], &steps[..]].concat());
    let st = model.join("model.safetensors");
    let out = run(&[
        "export",
        &program,
        "--load",
        &ck,
        "-o",
        st.to_str().unwrap(),
    ]);
    assert!(out.contains("copied params.json and tekken.json"), "{out}");
    // Next to the names of Mistral it can have the name that the export wrote.
    let chat = |model: &Path| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["chat", model.to_str().unwrap(), "--backend", "interp"])
            .args(["--context", "64", "--tokens", "2"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"ping\n").unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{out:?}");
    };
    chat(&model);

    split_weights(&model);
    for f in PARTS {
        let own = f.replace("model-", "consolidated-");
        std::fs::rename(model.join(f), model.join(own)).unwrap();
    }
    let index = model.join("model.safetensors.index.json");
    let text = std::fs::read_to_string(&index).unwrap();
    let own = model.join("consolidated.safetensors.index.json");
    std::fs::write(own, text.replace("model-", "consolidated-")).unwrap();
    std::fs::remove_file(index).unwrap();
    let (url, log) = fake_hub(&model);
    let hub = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(args)
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .env("HF_ENDPOINT", &url)
            .env_remove("HF_TOKEN")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?} {out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let kept = hub(&["download", "owner/tiny", "--no-weights"]);
    let kept = Path::new(kept.trim_end());
    let own = [
        "consolidated.safetensors.index.json",
        "params.json",
        "tekken.json",
    ];
    let mut got: Vec<String> = (std::fs::read_dir(kept).unwrap())
        .map(|f| f.unwrap().file_name().into_string().unwrap())
        .filter(|f| !f.starts_with('.'))
        .collect();
    got.sort();
    assert_eq!(got, own);
    for f in ["train.jsonl", "val.jsonl"] {
        std::fs::copy(path(f), kept.join(f)).unwrap();
    }
    let at = |f: &str| kept.join(f).to_str().unwrap().to_string();
    let (program, tk, save) = (at("l.frugl"), at("tekken.json"), at("l.safetensors"));
    let lora = ["--lora", "4", "--weights", "q8"];
    hub(&[&["new", "owner/tiny"], &lora[..], &new[..], &[&program]].concat());
    let files = ["--tokenizer", &tk, "--save", &save, "--steps", "1"];
    let small = ["--host-memory", "1MiB", "--sample", "0", "--no-check"];
    let out = hub(&[&["train", &program, "--backend", "c"], &files[..], &small].concat());
    assert!(
        out.contains("the weights download one file at a time"),
        "{out}"
    );
    let asked = log.lock().unwrap().join(" ");
    assert!(asked.contains("/consolidated-00003-of-00003"), "{asked}");
    assert!(
        !kept
            .join("consolidated-00003-of-00003.safetensors")
            .exists()
    );
    // All of them.
    hub(&["download", "owner/tiny"]);
    assert!(
        kept.join("consolidated-00003-of-00003.safetensors")
            .exists()
    );
    chat(kept);
    std::fs::remove_dir_all(&dir).unwrap();
}
