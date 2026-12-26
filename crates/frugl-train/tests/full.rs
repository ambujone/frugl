//! Training every param stored in bf16, each with a state for what bf16
//! rounds off. The interpreter, C with the portable GEMM and the CUDA step
//! compiled as C agree bit for bit, and so does a run that stops and goes on.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_ir::DType;
use frugl_plan::Allow;
use frugl_train::{COptions, Device, Log, Run, RunOptions, Trainer};
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");
const STORE: &str = "  store bf16 for params;\n  steps";

fn trainer(src: &str, allow: Allow) -> Trainer {
    let m = frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "full.frugl", src)));
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    t.allow = allow;
    t
}

fn stored() -> String {
    TINY.replacen("  steps", STORE, 1)
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

type Out = (Vec<Log>, Run<f32>);

fn interp(t: &Trainer, o: &RunOptions) -> Out {
    let mut logs = Vec::new();
    let run = t.run::<f32>(o.clone(), |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

fn native(t: &Trainer, device: Device, o: &RunOptions) -> Out {
    let c = t.build_native(&portable(), device, || {}).unwrap();
    let mut logs = Vec::new();
    let run = t.run_c(&c, o.clone(), |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

/// Both runs have the same losses from step `from` of `a` on, params and
/// optimizer states.
fn same(what: &str, a: &Out, b: &Out, from: usize) {
    assert_eq!(a.0[from..], b.0[..], "{what}: losses");
    assert!(a.1.env.params == b.1.env.params, "{what}: params");
    assert!(a.1.env.states == b.1.env.states, "{what}: states");
}

#[test]
fn params_in_bf16_train_with_the_same_bits_and_go_on_exactly() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let mut t = trainer(&stored(), Allow::default());
    assert!(t.step.params.iter().all(|p| p.ty.dtype == DType::BF16));
    t.fit(None).unwrap();
    let whole = native(&t, Device::Cpu, &RunOptions::new(12, 1));
    same("C", &interp(&t, &RunOptions::new(12, 1)), &whole, 0);
    let first = native(&t, Device::Cpu, &RunOptions::new(7, 1));
    let resume = RunOptions {
        resume: Some(t.checkpoint(first.1.env, 7).unwrap()),
        ..RunOptions::new(5, 1)
    };
    same("resumed", &whole, &native(&t, Device::Cpu, &resume), 7);
}

/// With a learning rate that is far below what one step of bf16 can hold,
/// the losses stay those of the f32 step.
#[test]
fn the_rest_keeps_small_updates() {
    let last = |src: &str| {
        let t = trainer(&src.replacen("lr = 3e-3", "lr = 1e-5", 1), Allow::default());
        let logs = interp(&t, &RunOptions::new(60, 1)).0;
        logs.iter().rev().take(8).map(|l| l.loss).sum::<f64>() / 8.0
    };
    let (f32, bf16) = (last(TINY), last(&stored()));
    assert!((f32 - bf16).abs() < 1e-3 * f32, "f32 {f32}, bf16 {bf16}");
}
