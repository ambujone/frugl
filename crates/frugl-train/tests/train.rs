//! Training the tiny example on its nursery rhymes.

use frugl_train::Trainer;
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
