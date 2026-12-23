//! Training the tiny example on its nursery rhymes.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{COptions, Checkpoint, Device, RunOptions, Sampling, Trainer};
use std::path::{Path, PathBuf};
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny")
}

/// The shipped program with one layer, 16 channels and smaller batches, so
/// that 200 steps stay fast in debug builds.
fn small() -> Trainer {
    small_with(&[])
}

/// [`small`] with more replacements in the source.
fn small_with(more: &[(&str, &str)]) -> Trainer {
    let mut src = TINY.to_string();
    let sizes = [
        ("const C = 32;", "const C = 16;"),
        ("const L = 2; ", "const L = 1; "),
        ("const B = 8; ", "const B = 4; "),
        ("const T = 16;", "const T = 8;"),
    ];
    for &(from, to) in sizes.iter().chain(more) {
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
    assert_eq!(t.vocab.as_ref().unwrap().len(), 30);
    assert_eq!(t.shape, [4, 8]);
    let mut vals = Vec::new();
    let run = t
        .run::<f64>(RunOptions::new(200, 0), |l| {
            vals.extend(l.val.map(|v| (l.step, v)))
        })
        .unwrap();
    let uniform = 30f64.ln();
    let first = run.losses[0];
    let last = run.losses[180..].iter().sum::<f64>() / 20.0;
    let (step, val) = *vals.last().unwrap();
    assert!((first - uniform).abs() < 0.1, "first loss {first}");
    assert_eq!(step, 200);
    assert!(last < uniform - MARGIN, "train loss {last}");
    assert!(val < uniform - MARGIN, "val loss {val}");

    let s = t.sample(&run.env, &greedy(12)).unwrap();
    assert_eq!(s.chars().count(), 12);
    assert_eq!(s, t.sample(&run.env, &greedy(12)).unwrap());
}

fn greedy(tokens: usize) -> Sampling {
    Sampling {
        prompt: "mary ".into(),
        tokens,
        temperature: 0.0,
        seed: 0,
    }
}

#[test]
fn the_same_seed_gives_the_same_losses() {
    let t = small();
    let run = |seed| {
        t.run::<f64>(RunOptions::new(8, seed), |_| {})
            .unwrap()
            .losses
    };
    let a = run(3);
    assert_eq!(a, run(3));
    assert_ne!(a, run(4));
}

#[test]
fn unknown_data_files_are_rejected() {
    let m = frugl_front::compile(TINY).unwrap();
    let e = Trainer::new(&m, &dir(), Some(Path::new("tokens.dat")))
        .err()
        .unwrap();
    assert!(e.contains("unknown data file"), "{e}");
}

/// Tokens are 16 bits, so text may have at most 65536 distinct characters.
#[test]
fn too_many_characters_are_rejected() {
    let m = frugl_front::compile(TINY).unwrap();
    let text: String = (0..70_000)
        .filter_map(char::from_u32)
        .take(65_537)
        .collect();
    let e = Trainer::from_texts(&m, &[&text, "ab"]).err().unwrap();
    assert_eq!(
        e,
        "the data has 65537 distinct characters, frugl supports at most 65536"
    );
}

/// Plain SGD never reads the step number, so the step has no scalar for it.
/// It trains in the interpreter and in C with the same losses.
#[test]
fn an_optimizer_that_ignores_the_step_number_trains() {
    let sgd = "optimizer SGD(lr: f32) {\n  step(p, g, t) {\n    p = p - lr * g;\n  }\n}\n\ntrain";
    let t = small_with(&[
        ("\ntrain", sgd),
        (
            "optimizer AdamW(lr = 3e-3, wd = 0.1);",
            "optimizer SGD(lr = 0.5);",
        ),
    ]);
    let mut want = Vec::new();
    let run = t
        .run::<f32>(RunOptions::new(100, 0), |l| want.push(l.clone()))
        .unwrap();
    let last = run.losses[80..].iter().sum::<f64>() / 20.0;
    assert!(last < run.losses[0] - 0.25, "train loss {last}");
    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let mut got = Vec::new();
    t.run_c(&t.build_c(&opts).unwrap(), RunOptions::new(100, 0), |l| {
        got.push(l.clone())
    })
    .unwrap();
    assert_eq!(got, want);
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
    let interp = t
        .run::<f32>(RunOptions::new(steps, 2), |l| want.push(l.clone()))
        .unwrap();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let native = t
        .run_c(&c, RunOptions::new(steps, 2), |l| got.push(l.clone()))
        .unwrap();
    assert_eq!(got, want);
    assert!(got.iter().any(|l| l.val.is_some()));
    assert_eq!(native.env.params, interp.env.params);
    assert_eq!(native.env.states, interp.env.states);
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
        ..COptions::default()
    };
    // Only a build that compiles says so first.
    let mut compiling = 0;
    let a = t
        .build_native(&opts, Device::Cpu, || compiling += 1)
        .unwrap();
    assert_eq!(compiling, 1);
    let b = t
        .build_native(&opts, Device::Cpu, || compiling += 1)
        .unwrap();
    assert_eq!(compiling, 1);
    assert!(!a.cached && b.cached);
    let run = |c| t.run_c(c, RunOptions::new(5, 1), |_| {}).unwrap().losses;
    assert_eq!(run(&a), run(&b));
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    // Windows does not remove a library that is loaded.
    drop((a, b));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The default GEMM is Accelerate's on macOS and that of a CBLAS library
/// such as OpenBLAS elsewhere, if there is one. They sum GEMMs in their own
/// order, so the losses are only close.
#[test]
fn c_step_with_the_default_gemm_is_close_to_the_interpreter() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = small();
    let want = t.run::<f32>(RunOptions::new(50, 2), |_| {}).unwrap().losses;
    let c = t.build_c(&COptions::default()).unwrap();
    assert!(!c.cached);
    let got = t.run_c(&c, RunOptions::new(50, 2), |_| {}).unwrap().losses;
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 1e-3 * w.abs(),
            "step {}: C {g}, interpreter {w}",
            k + 1
        );
    }
}

/// With the portable GEMM the C forward model gives the interpreter's
/// logits, so both backends generate the same text for the same seed.
#[test]
fn c_and_interpreter_samples_match_with_the_portable_gemm() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = small();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let env = t.run_c(&c, RunOptions::new(100, 0), |_| {}).unwrap().env;
    let greedy = greedy(40);
    let want = t.sample(&env, &greedy).unwrap();
    assert_eq!(t.sample_c(&c, &env, &greedy).unwrap(), want);

    let warm = Sampling {
        temperature: 0.8,
        seed: 5,
        ..greedy
    };
    let want = t.sample(&env, &warm).unwrap();
    assert_eq!(t.sample_c(&c, &env, &warm).unwrap(), want);
    let other = Sampling { seed: 6, ..warm };
    assert_ne!(t.sample_c(&c, &env, &other).unwrap(), want);
}

/// A run of the compiled step samples where its params are, without a
/// copy of them. That gives the same text as sampling a copy, also after
/// a save, as `frugl train` saves first. Sampling leaves the params and
/// optimizer state as they were.
#[test]
fn compiled_runs_sample_in_place() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = small();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let o = RunOptions::new(30, 0);
    let env = t.run_c(&c, o.clone(), |_| {}).unwrap().env;
    let mut run = t.train_c(&c, o, |_| {}).unwrap();
    let warm = Sampling {
        temperature: 0.8,
        seed: 5,
        ..greedy(40)
    };
    let (a, b) = (temp_file("in-place"), temp_file("copied"));
    run.save(&a, 30).unwrap();
    let before = std::fs::read(&a).unwrap();
    for s in [greedy(40), warm] {
        assert_eq!(run.sample(&s).unwrap(), t.sample_c(&c, &env, &s).unwrap());
    }
    run.save(&a, 30).unwrap();
    t.checkpoint(env, 30).unwrap().write(&b).unwrap();
    let after = std::fs::read(&a).unwrap();
    let same = before == after && after == std::fs::read(&b).unwrap();
    std::fs::remove_file(&a).unwrap();
    std::fs::remove_file(&b).unwrap();
    assert!(same, "sampling changed the params or the optimizer state");
}

/// Training samples at every evaluation when asked to.
#[test]
fn evaluations_can_sample() {
    let t = small();
    let s = greedy(10);
    let o = RunOptions {
        sample: Some(&s),
        ..RunOptions::new(50, 0)
    };
    let mut samples = Vec::new();
    t.run::<f32>(o.clone(), |l| samples.extend(l.sample.clone()))
        .unwrap();
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].chars().count(), 10);
}

fn temp_file(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("frugl-{name}-{}.bin", std::process::id()))
}

/// A checkpoint written and read back holds the same values and restores
/// the trained params and optimizer state.
#[test]
fn checkpoints_round_trip() {
    let t = small();
    let run = t.run::<f32>(RunOptions::new(20, 1), |_| {}).unwrap();
    let ck = t.checkpoint(run.env.clone(), 20).unwrap();
    assert_eq!(ck.params.len(), 16);
    assert_eq!(ck.states.len(), t.step.states.len());
    let path = temp_file("ck");
    ck.write(&path).unwrap();
    let back = Checkpoint::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(back, ck);
    let env = t.restore::<f32>(back).unwrap();
    assert_eq!(env.params, run.env.params);
    assert_eq!(env.states, run.env.states);
}

#[test]
fn bad_checkpoints_are_rejected() {
    let t = small();
    let run = t.run::<f32>(RunOptions::new(1, 0), |_| {}).unwrap();
    let ck = t.checkpoint(run.env, 1).unwrap();

    let path = temp_file("bad");
    ck.write(&path).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.pop();
    std::fs::write(&path, &bytes).unwrap();
    let e = Checkpoint::read(&path).unwrap_err();
    std::fs::remove_file(&path).unwrap();
    assert!(e.contains("ends early"), "{e}");

    // Sizes whose product wraps around to 0 or to a small number, and
    // character 97 plus 2^32.
    for (line, want) in [
        ("param w f32 4611686018427387904", "ends early"),
        ("param w f32 4294967296 4294967297", "ends early"),
        ("param w f32 18446744073709551615 2", "ends early"),
        ("vocab 1 4294967393", "bad character 4294967393"),
    ] {
        std::fs::write(&path, format!("frugl checkpoint 1\n{line}\nend\n1234")).unwrap();
        let e = Checkpoint::read(&path).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert!(e.contains(want), "{line}: {e}");
    }

    // As many characters, but another one.
    let mut wrong = ck.clone();
    *wrong.vocab.as_mut().unwrap().chars.last_mut().unwrap() = '\u{e9}';
    let e = t.restore::<f32>(wrong).err().unwrap();
    assert!(e.contains("train and sample on the same data"), "{e}");

    let mut wrong = ck.clone();
    wrong.params[0].shape = vec![1, 2];
    let e = t.restore::<f32>(wrong).err().unwrap();
    assert!(e.contains("has shape"), "{e}");

    let mut wrong = ck.clone();
    wrong.states.pop();
    let e = t.restore::<f32>(wrong).err().unwrap();
    assert!(e.contains("has no state"), "{e}");

    // State or a param that only another program has is not dropped.
    let mut wrong = ck.clone();
    wrong.states.push(ck.states[0].clone());
    wrong.states.last_mut().unwrap().name = "other".into();
    let e = t.restore::<f32>(wrong).err().unwrap();
    assert!(e.contains("params or state the program does not"), "{e}");
    let mut wrong = ck.clone();
    wrong.params.push(ck.params[0].clone());
    wrong.params.last_mut().unwrap().name = "other".into();
    let e = t.restore::<f32>(wrong).err().unwrap();
    assert!(e.contains("params the program does not"), "{e}");

    let mut wrong = ck;
    wrong.vocab.as_mut().unwrap().chars.pop();
    let e = t.restore::<f32>(wrong).err().unwrap();
    assert!(
        e.contains("trained on text of 29 distinct characters"),
        "{e}"
    );
}

/// Training 30 steps, saving and resuming for 20 more gives exactly the
/// losses and values of training 50 steps, in the interpreter and in C.
#[test]
fn resuming_from_a_checkpoint_continues_the_run() {
    let t = small();
    let whole = t.run::<f32>(RunOptions::new(50, 4), |_| {}).unwrap();
    let first = t.run::<f32>(RunOptions::new(30, 4), |_| {}).unwrap();
    let ck = t.checkpoint(first.env, 30).unwrap();
    let o = RunOptions {
        resume: Some(ck.clone()),
        ..RunOptions::new(20, 4)
    };
    let mut steps = Vec::new();
    let rest = t.run::<f32>(o.clone(), |l| steps.push(l.step)).unwrap();
    assert_eq!(steps, (31..=50).collect::<Vec<_>>());
    assert_eq!(rest.losses, whole.losses[30..]);
    assert_eq!(rest.env.params, whole.env.params);
    assert_eq!(rest.env.states, whole.env.states);

    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let native = t.run_c(&c, o.clone(), |_| {}).unwrap();
    assert_eq!(native.losses, whole.losses[30..]);
    assert_eq!(native.env.params, whole.env.params);
    assert_eq!(native.env.states, whole.env.states);
}
