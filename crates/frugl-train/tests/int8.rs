//! A step that stores optimizer state in int8 to fit a budget gives the
//! same bits in the interpreter and in C with the portable GEMM, resumes
//! from a checkpoint exactly, and still trains about as well as in f32.

use frugl_ir::DType;
use frugl_plan::{Allow, FitError};
use frugl_train::{COptions, Checkpoint, Log, Run, RunOptions, Trainer};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

fn trainer(optimizer: Option<DType>) -> Trainer {
    let m = frugl_front::compile(TINY).unwrap();
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    t.allow = Allow {
        activations: None,
        optimizer,
    };
    t
}

/// The tiny program planned within a budget just below its smallest f32
/// plan, so that it stores its optimizer state in int8.
fn int8() -> Trainer {
    let mut t = trainer(Some(DType::I8));
    let smallest = match frugl_plan::fit(&t.step, Some(1), Allow::default()) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes() as u64,
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    };
    let f = t.fit(Some(smallest - 1)).unwrap();
    assert_eq!(f.quantized.unwrap().states.len(), 56);
    t
}

fn f32() -> Trainer {
    let mut t = trainer(None);
    t.fit(None).unwrap();
    t
}

fn interp(t: &Trainer, o: &RunOptions) -> (Vec<Log>, Run<f32>) {
    let mut logs = Vec::new();
    let run = t.run::<f32>(o, |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

fn native(t: &Trainer, o: &RunOptions) -> (Vec<Log>, Run<f32>) {
    let opts = COptions {
        portable_gemm: true,
        cache: None,
    };
    let c = t.build_c(&opts).unwrap();
    let mut logs = Vec::new();
    let run = t.run_c(&c, o, |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

fn have_cc() -> bool {
    std::process::Command::new("cc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

#[test]
fn int8_steps_match_between_interpreter_and_c() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = int8();
    let o = RunOptions::new(10, 1);
    let (a, b) = (interp(&t, &o), native(&t, &o));
    assert_eq!(a.0, b.0);
    assert_eq!(a.1.env.params, b.1.env.params);
    assert_eq!(a.1.env.states, b.1.env.states);
}

/// Checkpoints hold the f32 values of int8 state. Resuming one gives the
/// same codes and scales, so 10 steps and 10 more give the same model as
/// 20, in the interpreter and in C. The f32 program loads the checkpoint,
/// and the int8 program loads a checkpoint of the f32 program.
#[test]
fn int8_checkpoints_resume_exactly() {
    let (t, base) = (int8(), f32());
    let first = interp(&t, &RunOptions::new(10, 1)).1;
    let ck = t.checkpoint(&first.env, 10).unwrap();
    let path = std::env::temp_dir().join(format!("frugl-int8-{}.ck", std::process::id()));
    ck.write(&path).unwrap();
    let ck = Checkpoint::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let plain = base.checkpoint(&interp(&base, &RunOptions::new(1, 1)).1.env, 1);
    let names = |c: &Checkpoint| -> Vec<(String, Vec<usize>)> {
        c.states
            .iter()
            .map(|s| (s.name.clone(), s.shape.clone()))
            .collect()
    };
    let plain = plain.unwrap();
    assert_eq!(names(&ck), names(&plain));

    let resume = RunOptions {
        resume: Some(&ck),
        ..RunOptions::new(10, 1)
    };
    let all = RunOptions::new(20, 1);
    let (a, b) = (interp(&t, &resume), interp(&t, &all));
    assert_eq!(a.0[..], b.0[10..]);
    assert_eq!(a.1.env.params, b.1.env.params);
    assert_eq!(a.1.env.states, b.1.env.states);
    if have_cc() {
        let (c, d) = (native(&t, &resume), native(&t, &all));
        assert_eq!(c.0[..], d.0[10..]);
        assert_eq!(c.1.env.params, d.1.env.params);
        assert_eq!(c.1.env.states, d.1.env.states);
        assert_eq!(c.1.env.states, b.1.env.states);
    }

    base.restore::<f32>(&ck).unwrap();
    let from_f32 = RunOptions {
        resume: Some(&plain),
        ..RunOptions::new(1, 1)
    };
    interp(&t, &from_f32);
}

/// int8 optimizer state changes the losses, but not by much: after 200
/// steps the training and validation losses are within 1% of f32's.
#[test]
fn int8_state_still_trains() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let o = RunOptions::new(200, 1);
    let (want, got) = (native(&f32(), &o).0, native(&int8(), &o).0);
    assert_ne!(want, got);
    let (w, g) = (want.last().unwrap(), got.last().unwrap());
    eprintln!(
        "f32 {} val {:?}, int8 {} val {:?}",
        w.loss, w.val, g.loss, g.val
    );
    assert!(g.loss < got[0].loss - 0.8, "{} to {}", got[0].loss, g.loss);
    assert!((g.loss - w.loss).abs() < 0.01 * w.loss);
    let (wv, gv) = (w.val.unwrap(), g.val.unwrap());
    assert!((gv - wv).abs() < 0.01 * wv);
}
