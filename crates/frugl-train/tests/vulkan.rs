//! Training with the step's kernels on a graphics card through Vulkan. The
//! losses stay as close to the interpreter's as those of Metal and CUDA. Mesa
//! lavapipe runs the same kernels on the processor, so these tests need no
//! card. They pass with a note where there is no Vulkan driver, unless
//! `FRUGL_REQUIRE_VULKAN=1` is set.

use frugl_train::{COptions, Device, Log, Run, RunOptions, Trainer, check_vulkan};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const SHAKESPEARE: &str = include_str!("../../../examples/shakespeare/shakespeare.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// True if there is a Vulkan driver, or else says why not.
fn can_run() -> bool {
    match check_vulkan() {
        Ok(_) => true,
        Err(e) if std::env::var_os("FRUGL_REQUIRE_VULKAN").is_some() => panic!("{e}"),
        Err(e) => {
            eprintln!("skipped: {e}");
            false
        }
    }
}

/// A program trained on the nursery rhymes, with `edits`.
fn trainer(src: &str, edits: &[(&str, &str)]) -> Trainer {
    let mut src = src.to_string();
    for (from, to) in edits {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src).unwrap();
    Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap()
}

/// The tiny program with one layer, 16 channels and smaller batches, as in
/// metal.rs.
const SMALL: [(&str, &str); 4] = [
    ("const C = 32;", "const C = 16;"),
    ("const L = 2; ", "const L = 1; "),
    ("const B = 8; ", "const B = 4; "),
    ("const T = 16;", "const T = 8;"),
];

fn interp(t: &Trainer, o: &RunOptions) -> Vec<Log> {
    let mut logs = Vec::new();
    t.run::<f32>(o.clone(), |l| logs.push(l.clone())).unwrap();
    logs
}

fn vulkan(t: &Trainer, o: &RunOptions) -> (Vec<Log>, Run<f32>) {
    let c = t.build_native(&COptions::default(), Device::Vulkan, || {});
    let mut logs = Vec::new();
    let run = t.run_c(&c.unwrap(), o.clone(), |l| logs.push(l.clone()));
    (logs, run.unwrap())
}

/// Requires every training and evaluation loss of `got` within `tol` of
/// `want`, relative to it, and returns the largest such error.
fn close(what: &str, got: &[Log], want: &[Log], tol: f64) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0f64;
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.val.is_some(), w.val.is_some());
        let pairs = [(Some(g.loss), Some(w.loss)), (g.val, w.val)];
        for (gv, wv) in pairs.into_iter().filter_map(|(g, w)| Some((g?, w?))) {
            let e = (gv - wv).abs() / wv.abs();
            assert!(
                e < tol,
                "{what} step {}: Vulkan {gv}, reference {wv}",
                g.step
            );
            worst = worst.max(e);
        }
    }
    worst
}

#[test]
fn a_step_of_shakespeare_is_close_to_the_interpreter() {
    if !can_run() {
        return;
    }
    let t = trainer(SHAKESPEARE, &[]);
    let o = RunOptions::new(1, 0);
    let worst = close("shakespeare", &vulkan(&t, &o).0, &interp(&t, &o), 1e-4);
    eprintln!("one step: relative loss error {worst:.1e}");
}

/// Two runs give the same bits.
#[test]
fn tiny_is_close_to_the_interpreter() {
    if !can_run() {
        return;
    }
    let t = trainer(TINY, &SMALL);
    let o = RunOptions::new(50, 2);
    let (got, again) = (vulkan(&t, &o), vulkan(&t, &o));
    assert_eq!(got.0, again.0);
    assert_eq!(got.1.env.params, again.1.env.params);
    assert_eq!(got.1.env.states, again.1.env.states);
    let worst = close("tiny", &got.0, &interp(&t, &o), 1e-4);
    eprintln!("50 steps, two runs identical: max relative loss error {worst:.1e}");
}
