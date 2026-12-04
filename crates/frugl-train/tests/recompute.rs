//! A step that recomputes forward values to fit a budget trains exactly
//! like the step that keeps them, in the interpreter and in C.

use frugl_interp::Float;
use frugl_plan::{Allow, FitError};
use frugl_train::{COptions, Log, Run, RunOptions, Trainer};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const SHAKESPEARE: &str = include_str!("../../../examples/shakespeare/shakespeare.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// A program trained on the nursery rhymes, which are in the repository,
/// with every value kept in f32 whatever its `allow` line says.
fn trainer(src: &str) -> Trainer {
    let m = frugl_front::compile(src).unwrap();
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    t.allow = Allow::default();
    t
}

/// The program's step planned with no budget, and planned within the
/// budgets of two plans that recompute: the first one tried, which
/// recomputes cheap ops in layer 0, and the smallest, which
/// recomputes whole layers.
fn steps(src: &str) -> [Trainer; 3] {
    let mut base = trainer(src);
    let plain = base.fit(None).unwrap();
    assert!(plain.recompute.is_empty());
    let smallest = match frugl_plan::fit(&base.step, Some(1), Allow::default()) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes() as u64,
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    };
    let mut first = trainer(src);
    let f = first.fit(Some(plain.total_bytes() as u64 - 1)).unwrap();
    assert_eq!(f.recompute.to_string(), "cheap ops in layer 0");
    let mut least = trainer(src);
    let f = least.fit(Some(smallest)).unwrap();
    assert!(!f.recompute.all.is_empty(), "{}", f.recompute);
    assert!(f.total_bytes() < plain.total_bytes() * 2 / 3);
    assert!(f.extra_flops() > 0);
    [base, first, least]
}

fn same<F: Float>(a: &(Vec<Log>, Run<F>), b: &(Vec<Log>, Run<F>)) {
    assert_eq!(a.0, b.0);
    assert_eq!(a.1.env.params, b.1.env.params);
    assert_eq!(a.1.env.states, b.1.env.states);
}

fn interp<F: Float>(t: &Trainer, steps: u64) -> (Vec<Log>, Run<F>) {
    let mut logs = Vec::new();
    let run = t
        .run::<F>(&RunOptions::new(steps, 1), |l| logs.push(l.clone()))
        .unwrap();
    (logs, run)
}

fn native(t: &Trainer, steps: u64, portable_gemm: bool) -> (Vec<Log>, Run<f32>) {
    let opts = COptions {
        portable_gemm,
        cache: None,
    };
    let c = t.build_c(&opts).unwrap();
    let mut logs = Vec::new();
    let run = t
        .run_c(&c, &RunOptions::new(steps, 1), |l| logs.push(l.clone()))
        .unwrap();
    (logs, run)
}

fn have_cc() -> bool {
    std::process::Command::new("cc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

#[test]
fn tiny_recomputed_is_exact_in_the_interpreter() {
    let [base, first, least] = steps(TINY);
    let want = interp::<f64>(&base, 20);
    same(&want, &interp::<f64>(&first, 20));
    same(&want, &interp::<f64>(&least, 20));
    same(&interp::<f32>(&base, 20), &interp::<f32>(&least, 20));
}

/// The Shakespeare model with batches of 2 windows instead of 12, so that
/// the interpreter stays fast in debug builds. The layers are unchanged.
#[test]
fn shakespeare_recomputed_is_exact_in_the_interpreter() {
    let from = "const B = 12;";
    assert!(SHAKESPEARE.contains(from));
    let src = SHAKESPEARE.replacen(from, "const B = 2; ", 1);
    let [base, _, least] = steps(&src);
    same(&interp::<f32>(&base, 2), &interp::<f32>(&least, 2));
}

/// With either GEMM, and with Accelerate's too, the recomputed step gives
/// the same bits.
#[test]
fn recomputed_is_exact_in_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let [base, first, least] = steps(TINY);
    let want = native(&base, 100, true);
    same(&want, &native(&first, 100, true));
    same(&want, &native(&least, 100, true));
    same(&native(&base, 100, false), &native(&least, 100, false));
    let [base, _, least] = steps(SHAKESPEARE);
    for portable in [true, false] {
        same(&native(&base, 10, portable), &native(&least, 10, portable));
    }
}
