#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use std::path::Path;
use std::process::{Command, Output};
use tools::{have_cc, have_metal};

fn frugl(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn help_prints_usage_and_succeeds() {
    for args in [&["help"][..], &["--help"], &["-h"], &["train", "--help"]] {
        let out = frugl(args);
        assert!(out.status.success(), "{args:?}: {out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.starts_with("usage:\n"), "{args:?}: {stdout}");
        assert!(out.stderr.is_empty(), "{args:?}");
    }
}

#[test]
fn version_prints_version_and_succeeds() {
    for args in [&["--version"][..], &["-V"]] {
        let out = frugl(args);
        assert!(out.status.success(), "{args:?}: {out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_eq!(stdout, format!("frugl {}\n", env!("CARGO_PKG_VERSION")));
    }
}

#[test]
fn no_command_is_an_error() {
    let out = frugl(&[]);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.starts_with("usage:\n"), "{stderr}");
    assert!(
        stderr.ends_with("error: missing command or file\n"),
        "{stderr}"
    );
}

/// `frugl train` runs the C step when there is a C compiler, and falls back
/// to the interpreter with a note when there is none.
#[test]
fn train_runs_the_c_step_by_default() {
    let tiny = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/tiny/tiny.frugl"
    );
    let cache = std::env::temp_dir().join(format!("frugl-cli-cache-{}", std::process::id()));
    let train = |path: &str| {
        Command::new(env!("CARGO_BIN_EXE_frugl"))
            .args(["train", tiny, "--steps", "2", "--sample", "0"])
            .env("PATH", path)
            .env("XDG_CACHE_HOME", &cache)
            .output()
            .unwrap()
    };
    let out = train("");
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(!stdout.contains("C step"), "{stdout}");
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        "note: no C compiler (`cc`) found, so this runs in the slower interpreter\n"
    );
    if have_cc() {
        let out = train(&std::env::var("PATH").unwrap());
        assert!(out.status.success(), "{out:?}");
        assert!(out.stderr.is_empty(), "{out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.contains("C step compiled"), "{stdout}");
    }
    let _ = std::fs::remove_dir_all(&cache);
}

/// `frugl build` of a program emits its training step, planned within the
/// train block's budget. With the portable GEMM the driver's losses are
/// the f32 interpreter's.
#[test]
fn build_of_a_program_emits_its_training_step() {
    let dir = std::env::temp_dir().join(format!("frugl-cli-build-{}", std::process::id()));
    let tiny = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/tiny/tiny.frugl"
    );
    let out = frugl(&["build", tiny, "-o", dir.to_str().unwrap(), "--emit-main"]);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout.ends_with("scalars: t is the step number, lr = 0.003\n"),
        "{stdout}"
    );
    let header = std::fs::read_to_string(dir.join("tiny.h")).unwrap();
    assert!(header.contains("#define TINY_NUM_SCALARS 2\n"), "{header}");
    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }

    let m = frugl_front::compile(&std::fs::read_to_string(tiny).unwrap()).unwrap();
    let mut t = frugl_train::Trainer::new(&m, Path::new(tiny).parent().unwrap(), None).unwrap();
    t.fit(m.train.as_ref().unwrap().budget).unwrap();
    let [_, bt] = t.shape;
    let b = frugl_train::batch(&t.sources[0].1, bt, &[0, 7, 50, 99, 130, 400, 777, 1000]);
    let steps = 5;
    let mut feed = Vec::new();
    for k in 1..=steps {
        for v in b.idx.iter().chain(&b.tgt) {
            feed.extend((*v as i32).to_ne_bytes());
        }
        for v in [k as f32, 0.003] {
            feed.extend(v.to_ne_bytes());
        }
    }
    std::fs::write(dir.join("feed.bin"), feed).unwrap();
    let cc = Command::new("cc")
        .current_dir(&dir)
        .args([
            "-std=c99",
            "-O2",
            "-ffp-contract=off",
            "-DFRUGL_GEMM_PORTABLE",
        ])
        .args(["tiny.c", "tiny_main.c", "-o", "tiny", "-lm", "-pthread"])
        .output()
        .unwrap();
    assert!(cc.status.success(), "{cc:?}");
    let run = Command::new(dir.join("tiny"))
        .args(["-n", &steps.to_string(), "--feed"])
        .arg(dir.join("feed.bin"))
        .output()
        .unwrap();
    assert!(run.status.success(), "{run:?}");
    let got: Vec<f32> = String::from_utf8(run.stdout)
        .unwrap()
        .lines()
        .map(|l| l.rsplit(' ').next().unwrap().parse().unwrap())
        .collect();

    let o = frugl_train::RunOptions {
        batch: Some(&b),
        ..frugl_train::RunOptions::new(steps, 0)
    };
    let want: Vec<f32> = t
        .run::<f32>(&o, |_| {})
        .unwrap()
        .losses
        .iter()
        .map(|&l| l as f32)
        .collect();
    assert_eq!(got, want);
    assert!(want[steps as usize - 1] < want[0], "{want:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--backend metal` trains on a Mac with a Metal GPU, and elsewhere fails
/// and says why.
#[test]
fn metal_backend_trains_or_says_why_not() {
    let tiny = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/tiny/tiny.frugl"
    );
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
