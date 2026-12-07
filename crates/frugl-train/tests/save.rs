//! A run of the compiled step saves its checkpoint from the step's memory
//! one tensor at a time. Its int8 optimizer state is never held as f32 all
//! at once, as it is when the run is turned into an environment.
//!
//! This file counts the heap memory of its process, so it holds one test.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_ir::DType;
use frugl_plan::{Allow, FitError};
use frugl_train::{COptions, RunOptions, Trainer};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// The system allocator, counting the bytes in use and their peak.
struct Counting;

static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            PEAK.fetch_max(
                NOW.fetch_add(l.size(), Ordering::SeqCst) + l.size(),
                Ordering::SeqCst,
            );
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        NOW.fetch_sub(l.size(), Ordering::SeqCst);
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// The result of `f` and the most heap memory it held at once.
fn peak<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let base = NOW.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    let r = f();
    (r, PEAK.load(Ordering::SeqCst) - base)
}

/// The tiny program planned within a budget just below its smallest f32
/// plan, so that it stores its optimizer state in int8.
fn int8() -> Trainer {
    let m = frugl_front::compile(TINY).unwrap();
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    t.allow = Allow {
        activations: None,
        optimizer: Some(DType::I8),
    };
    let smallest = match frugl_plan::fit(&t.step, Some(1), Allow::default()) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes() as u64,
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
    drop(run);

    let run = t.train_c(&c, o, |_| {}).unwrap();
    let (run, expanding) = peak(|| run.into_run());
    let whole = dir.join(format!("frugl-save-{}-b.ck", std::process::id()));
    t.checkpoint(run.env, 10).unwrap().write(&whole).unwrap();
    let (a, b) = (
        std::fs::read(&streamed).unwrap(),
        std::fs::read(&whole).unwrap(),
    );
    std::fs::remove_file(&streamed).unwrap();
    std::fs::remove_file(&whole).unwrap();
    assert!(a == b, "the saved checkpoints differ");

    // An environment holds each int8 code as an f32. Saving holds one
    // tensor at a time as f32 and as codes. It also holds the writer's
    // buffer.
    eprintln!("{codes} int8 values, saving held {saving} bytes, the environment {expanding}");
    assert!(expanding >= 4 * codes);
    assert!(saving <= 5 * largest + (64 << 10));
    assert!(5 * largest + (64 << 10) < 4 * codes);
}
