//! Training the tiny example on its nursery rhymes.

use frugl_train::{COptions, Trainer};
use std::path::{Path, PathBuf};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny")
}

/// The shipped program with one layer, 16 channels and smaller batches, so
/// that 200 steps stay fast in debug builds.
fn small() -> Trainer {
    let mut src = TINY.to_string();
    for (from, to) in [
        ("const C = 32;", "const C = 16;"),
        ("const L = 2; ", "const L = 1; "),
        ("const B = 8; ", "const B = 4; "),
        ("const T = 16;", "const T = 8;"),
    ] {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", &src)));
    Trainer::new(&m, &dir(), None).unwrap()
}

/// How far below a uniform guess, ln(30), the loss must end. With seed 0 it
/// ends 0.72 below for training (mean of the last 20 steps) and 0.62 below
/// on the held-out rhymes.
const MARGIN: f64 = 0.5;

#[test]
fn loss_falls_well_below_a_uniform_guess() {
    let t = small();
    assert_eq!(t.vocab.len(), 30);
    assert_eq!(t.shape, [4, 8]);
    let mut vals = Vec::new();
    let run = t
        .run::<f64>(200, 0, |l| vals.extend(l.val.map(|v| (l.step, v))))
        .unwrap();
    let uniform = 30f64.ln();
    let first = run.losses[0];
    let last = run.losses[180..].iter().sum::<f64>() / 20.0;
    let (step, val) = *vals.last().unwrap();
    assert!((first - uniform).abs() < 0.1, "first loss {first}");
    assert_eq!(step, 200);
    assert!(last < uniform - MARGIN, "train loss {last}");
    assert!(val < uniform - MARGIN, "val loss {val}");

    let s = t.sample(&run.env, "mary ", 12).unwrap();
    assert_eq!(s.chars().count(), 12);
    assert_eq!(s, t.sample(&run.env, "mary ", 12).unwrap());
}

#[test]
fn the_same_seed_gives_the_same_losses() {
    let t = small();
    let run = |seed| t.run::<f64>(8, seed, |_| {}).unwrap().losses;
    let a = run(3);
    assert_eq!(a, run(3));
    assert_ne!(a, run(4));
}

#[test]
fn only_text_data_is_read() {
    let m = frugl_front::compile(TINY).unwrap();
    let e = Trainer::new(&m, &dir(), Some(Path::new("tokens.bin")))
        .err()
        .unwrap();
    assert!(e.contains("only .txt files"), "{e}");
}

fn have_cc() -> bool {
    std::process::Command::new("cc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// With the portable GEMM the C step computes exactly what the f32
/// interpreter does, so every loss, evaluation and trained value is equal.
#[test]
fn c_step_with_the_portable_gemm_matches_the_interpreter_exactly() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = small();
    let steps = 50;
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let interp = t.run::<f32>(steps, 2, |l| want.push(*l)).unwrap();
    let opts = COptions {
        portable_gemm: true,
        cache: None,
    };
    let c = t.build_c(&opts).unwrap();
    let native = t.run_c(&c, steps, 2, |l| got.push(*l)).unwrap();
    assert_eq!(got, want);
    assert!(got.iter().any(|l| l.val.is_some()));
    assert_eq!(native.env.params, interp.env.params);
    assert_eq!(native.env.states, interp.env.states);
    assert_eq!(
        t.sample(&native.env, "mary ", 12).unwrap(),
        t.sample(&interp.env, "mary ", 12).unwrap()
    );
}

/// A second build of the same step loads the kept library.
#[test]
fn compiled_steps_are_kept_in_the_cache() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = small();
    let dir = std::env::temp_dir().join(format!("frugl-cache-test-{}", std::process::id()));
    let opts = COptions {
        portable_gemm: true,
        cache: Some(dir.clone()),
    };
    let a = t.build_c(&opts).unwrap();
    let b = t.build_c(&opts).unwrap();
    assert!(!a.cached && b.cached);
    let run = |c| t.run_c(c, 5, 1, |_| {}).unwrap().losses;
    assert_eq!(run(&a), run(&b));
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Accelerate sums GEMMs in its own order, so its losses are only close.
#[test]
fn c_step_with_accelerate_is_close_to_the_interpreter() {
    if !have_cc() || !cfg!(target_os = "macos") {
        eprintln!("skipped, needs `cc` and Accelerate");
        return;
    }
    let t = small();
    let want = t.run::<f32>(50, 2, |_| {}).unwrap().losses;
    let c = t.build_c(&COptions::default()).unwrap();
    assert!(!c.cached);
    let got = t.run_c(&c, 50, 2, |_| {}).unwrap().losses;
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 1e-3 * w.abs(),
            "step {}: C {g}, interpreter {w}",
            k + 1
        );
    }
}
