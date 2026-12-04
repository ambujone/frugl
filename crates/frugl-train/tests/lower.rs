//! A step that stores activations in bf16 or f16 to fit a budget gives the
//! same bits in the interpreter and in C with the portable GEMM, and still
//! trains about as well as in f32.

use frugl_ir::DType;
use frugl_plan::{Allow, FitError};
use frugl_train::{COptions, Log, Run, RunOptions, Trainer};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

fn trainer(activations: Option<DType>) -> Trainer {
    let m = frugl_front::compile(TINY).unwrap();
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    t.allow = Allow {
        activations,
        optimizer: None,
    };
    t
}

/// The tiny program planned within the largest budget that needs
/// activations in `dtype`, and within the smallest budget any plan fits.
fn lowered(dtype: DType) -> [Trainer; 2] {
    let mut first = trainer(Some(dtype));
    let mut budget = first.fit(None).unwrap().total_bytes() as u64;
    let f = loop {
        let f = frugl_plan::fit(&first.step, Some(budget), first.allow).unwrap();
        if f.lowered.is_some() {
            break f;
        }
        budget = f.total_bytes() as u64 - 1;
    };
    first.step = f.graph;
    let mut least = trainer(Some(dtype));
    let smallest = match frugl_plan::fit(&least.step, Some(1), least.allow) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes() as u64,
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    };
    let f = least.fit(Some(smallest)).unwrap();
    assert_eq!(f.lowered.unwrap().dtype, dtype);
    assert!(!f.recompute.all.is_empty(), "{}", f.recompute);
    [first, least]
}

fn interp(t: &Trainer, steps: u64) -> (Vec<Log>, Run<f32>) {
    let mut logs = Vec::new();
    let run = t
        .run::<f32>(&RunOptions::new(steps, 1), |l| logs.push(l.clone()))
        .unwrap();
    (logs, run)
}

fn native(t: &Trainer, steps: u64) -> (Vec<Log>, Run<f32>) {
    let opts = COptions {
        portable_gemm: true,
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
fn lowered_steps_match_between_interpreter_and_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    for dtype in [DType::BF16, DType::F16] {
        for t in lowered(dtype) {
            let (a, b) = (interp(&t, 10), native(&t, 10));
            assert_eq!(a.0, b.0, "{dtype}");
            assert_eq!(a.1.env.params, b.1.env.params, "{dtype}");
            assert_eq!(a.1.env.states, b.1.env.states, "{dtype}");
        }
    }
}

/// Activations in bf16 change the losses, but not by much: after 200
/// steps the training and validation losses are within 1% of f32's.
#[test]
fn bf16_activations_still_train() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let mut base = trainer(None);
    base.fit(None).unwrap();
    let [_, least] = lowered(DType::BF16);
    let (want, got) = (native(&base, 200).0, native(&least, 200).0);
    assert_ne!(want, got);
    let (w, g) = (want.last().unwrap(), got.last().unwrap());
    eprintln!(
        "f32 {} val {:?}, bf16 {} val {:?}",
        w.loss, w.val, g.loss, g.val
    );
    assert!(g.loss < got[0].loss - 0.8, "{} to {}", got[0].loss, g.loss);
    assert!((g.loss - w.loss).abs() < 0.01 * w.loss);
    let (wv, gv) = (w.val.unwrap(), g.val.unwrap());
    assert!((gv - wv).abs() < 0.01 * wv);
}
