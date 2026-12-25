//! A run of the compiled step saves its checkpoint from the step's memory
//! a piece at a time. Neither a large tensor nor its int8 optimizer state
//! is ever held as f32 all at once, as they are when the run is turned into
//! an environment.
//!
//! This file counts the heap memory of its process, so it holds one test.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

#[path = "support/heap.rs"]
mod heap;

use frugl_ir::DType;
use frugl_plan::{Allow, FitError};
use frugl_train::{COptions, RunOptions, Trainer};
use heap::peak;
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// The tiny program with wider tensors, planned within a budget just below
/// its smallest f32 plan, so that it stores its optimizer state in int8.
fn int8() -> Trainer {
    let wide = TINY.replace("const C = 32;", "const C = 128;");
    let m = frugl_front::compile(&wide).unwrap();
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    t.allow = Allow {
        activations: None,
        optimizer: Some(DType::I8),
    };
    let smallest = match frugl_plan::fit(&t.step, Some(1), Allow::default()) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    };
    t.fit(Some(smallest - 1)).unwrap();
    t
}

#[test]
fn saving_keeps_int8_state_in_int8() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = int8();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let o = RunOptions::new(10, 1);
    let codes: usize = (t.step.states.iter())
        .filter(|s| s.ty.dtype == DType::I8)
        .map(|s| s.ty.elems())
        .sum();
    let largest = (t.step.params.iter().map(|p| p.ty.elems()))
        .chain(t.step.states.iter().map(|s| s.ty.elems()))
        .max()
        .unwrap();

    let dir = std::env::temp_dir();
    let streamed = dir.join(format!("frugl-save-{}-a.ck", std::process::id()));
    let mut run = t.train_c(&c, o.clone(), |_| {}).unwrap();
    let (saved, saving) = peak(|| run.save(&streamed, 10));
    saved.unwrap();
    // The params alone, as a safetensors file.
    let params = dir.join(format!("frugl-save-{}.safetensors", std::process::id()));
    let learned = t.learned(&params, None).unwrap();
    let (saved, saving_params) = peak(|| run.save_learned(&learned, &params, 0));
    saved.unwrap();
    let loaded = t.load_from(&params).unwrap();
    std::fs::remove_file(&params).unwrap();
    drop(run);

    let run = t.train_c(&c, o, |_| {}).unwrap();
    let (run, expanding) = peak(|| run.into_run());
    let whole = dir.join(format!("frugl-save-{}-b.ck", std::process::id()));
    let ck = t.checkpoint(run.env, 10).unwrap();
    ck.write(&whole).unwrap();
    assert_eq!(loaded, ck.params);
    let (a, b) = (
        std::fs::read(&streamed).unwrap(),
        std::fs::read(&whole).unwrap(),
    );
    std::fs::remove_file(&streamed).unwrap();
    std::fs::remove_file(&whole).unwrap();
    assert!(a == b, "the saved checkpoints differ");

    // An environment holds each int8 code as an f32. Saving holds less
    // than the largest tensor takes as f32.
    eprintln!("{codes} int8 values, saving held {saving} bytes, the environment {expanding}");
    assert!(expanding >= 4 * codes);
    assert!(saving < 4 * largest);
    let param = t.step.params.iter().map(|p| p.ty.elems()).max().unwrap();
    assert!(saving_params < 4 * param, "{saving_params}");
}
