//! The Llama example at toy size, trained on the tiny example's nursery
//! rhymes.

use frugl_train::{COptions, RunOptions, Sampling, Trainer};
use std::path::Path;

const LLAMA: &str = include_str!("../../../examples/tinystories/llama.frugl");

/// The shipped program with one layer, 16 channels, a 30-character
/// vocabulary and small batches, reading the rhymes of examples/tiny.
fn small() -> Trainer {
    let mut src = LLAMA.to_string();
    for (from, to) in [
        (
            "const V = 50257;  const Vp = 50304;",
            "const V = 30;  const Vp = 32;",
        ),
        ("const C = 128;", "const C = 16;"),
        ("const L = 6; ", "const L = 1; "),
        ("const H = 352;", "const H = 44;"),
        ("const B = 16; ", "const B = 4; "),
        ("const T = 128;", "const T = 8;"),
        (
            "const STEPS = 12000;  const WARMUP = 200;",
            "const STEPS = 200;  const WARMUP = 20;",
        ),
        ("\"TinyStories_train.bin\"", "\"rhymes.txt\""),
        ("\"TinyStories_val.bin\"", "\"rhymes_val.txt\""),
        ("every 1000 on val batches 50", "every 50 on val batches 4"),
    ] {
        assert!(src.contains(from), "llama.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "llama.frugl", &src)));
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    Trainer::new(&m, &dir, None).unwrap()
}

fn have_cc() -> bool {
    std::process::Command::new("cc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// With seed 0 the loss ends 0.60 below a uniform guess, ln(30), for
/// training (mean of the last 20 steps) and 0.52 below on the held-out
/// rhymes.
#[test]
fn loss_falls_well_below_a_uniform_guess() {
    let t = small();
    let mut vals = Vec::new();
    let run = t
        .run::<f64>(&RunOptions::new(200, 0), |l| {
            vals.extend(l.val.map(|v| (l.step, v)))
        })
        .unwrap();
    let uniform = 30f64.ln();
    let first = run.losses[0];
    let last = run.losses[180..].iter().sum::<f64>() / 20.0;
    let (step, val) = *vals.last().unwrap();
    assert!((first - uniform).abs() < 0.1, "first loss {first}");
    assert_eq!(step, 200);
    assert!(last < uniform - 0.4, "train loss {last}");
    assert!(val < uniform - 0.4, "val loss {val}");
}

/// With the portable GEMM the C step computes exactly what the f32
/// interpreter does, and both backends sample the same text.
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
        .run::<f32>(&RunOptions::new(steps, 2), |l| want.push(l.clone()))
        .unwrap();
    let opts = COptions {
        portable_gemm: true,
        cache: None,
    };
    let c = t.build_c(&opts).unwrap();
    let native = t
        .run_c(&c, &RunOptions::new(steps, 2), |l| got.push(l.clone()))
        .unwrap();
    assert_eq!(got, want);
    assert!(got.iter().any(|l| l.val.is_some()));
    assert_eq!(native.env.params, interp.env.params);
    assert_eq!(native.env.states, interp.env.states);

    let s = Sampling {
        prompt: "mary ".into(),
        tokens: 40,
        temperature: 0.8,
        seed: 5,
    };
    let text = t.sample(&native.env, &s).unwrap();
    assert_eq!(text.chars().count(), 40);
    assert_eq!(t.sample_c(&c, &native.env, &s).unwrap(), text);
}
