//! Training with the step's kernels on the GPU. The losses stay close to the
//! interpreter's and the C step's, two runs give the same bits, resuming
//! continues a run exactly, and steps that recompute, store activations in
//! bf16 or f16 or store optimizer state in int8 train as they do in C. Tests
//! pass with a note when there is no `cc` or no Metal device.

use frugl_interp::Float;
use frugl_ir::DType;
use frugl_plan::{Allow, FitError};
use frugl_train::{COptions, Log, Run, RunOptions, Trainer};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const GPT_3M: &str = include_str!("../../../bench/gpt_3m.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

fn have_cc() -> bool {
    std::process::Command::new("cc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// True if the tests can build and run Metal steps, or else says why not.
fn can_run() -> bool {
    match (have_cc(), frugl_train::check_metal()) {
        (true, Ok(())) => true,
        (false, _) => {
            eprintln!("skipped, no `cc` found");
            false
        }
        (_, Err(e)) => {
            eprintln!("skipped: {e}");
            false
        }
    }
}

/// A program trained on the nursery rhymes, with the given storage `allow`.
fn trainer(src: &str, allow: Allow) -> Trainer {
    let m = frugl_front::compile(src).unwrap();
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    t.allow = allow;
    t
}

/// The tiny program with one layer, 16 channels and smaller batches, as
/// in train.rs.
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
    trainer(&src, Allow::default())
}

fn interp<F: Float>(t: &Trainer, o: &RunOptions) -> (Vec<Log>, Run<F>) {
    let mut logs = Vec::new();
    let run = t.run::<F>(o, |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

/// Trains with the C step and its portable GEMM, or with `metal` on the
/// GPU with the tiled GEMM. Only the GEMMs of the 3.2M GPT have enough
/// tiles to run tiled.
fn native(t: &Trainer, o: &RunOptions, metal: bool) -> (Vec<Log>, Run<f32>) {
    let opts = COptions {
        portable_gemm: !metal,
        cache: None,
    };
    let c = if metal {
        t.build_metal(&opts)
    } else {
        t.build_c(&opts)
    };
    let mut logs = Vec::new();
    let run = t.run_c(&c.unwrap(), o, |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

fn metal(t: &Trainer, o: &RunOptions) -> (Vec<Log>, Run<f32>) {
    native(t, o, true)
}

fn same(a: &(Vec<Log>, Run<f32>), b: &(Vec<Log>, Run<f32>)) {
    assert_eq!(a.0, b.0);
    assert_eq!(a.1.env.params, b.1.env.params);
    assert_eq!(a.1.env.states, b.1.env.states);
}

/// Requires every training and evaluation loss of `got` within `tol` of
/// `want`, relative to it, and returns the largest such error.
fn close(what: &str, got: &[Log], want: &[Log], tol: f64) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0f64;
    for (g, w) in got.iter().zip(want) {
        let pairs = [(Some(g.loss), Some(w.loss)), (g.val, w.val)];
        for (gv, wv) in pairs.into_iter().filter_map(|(g, w)| Some((g?, w?))) {
            let e = (gv - wv).abs() / wv.abs();
            assert!(
                e < tol,
                "{what} step {}: Metal {gv}, reference {wv}",
                g.step
            );
            worst = worst.max(e);
        }
        assert_eq!(g.val.is_some(), w.val.is_some());
    }
    worst
}

/// With the whole step on the GPU, the losses stay close to the
/// interpreter's, and two runs give the same bits.
#[test]
fn tiny_is_close_to_the_interpreter() {
    if !can_run() {
        return;
    }
    let t = small();
    let o = RunOptions::new(50, 2);
    let want = interp::<f32>(&t, &o).0;
    let got = metal(&t, &o);
    same(&got, &metal(&t, &o));
    let worst = close("tiny", &got.0, &want, 1e-4);
    eprintln!("50 steps, two runs identical: max relative loss error {worst:.1e}");
}

/// The 3.2M-param GPT of bench/ stays close to the C step, and two runs
/// give the same bits. Its losses are sensitive to rounding: from step 14
/// on, those of the C step with Accelerate differ from the portable GEMM's
/// by up to 6e-4, and the GPU's by up to 4e-3.
#[test]
fn gpt_3m_is_close_to_c() {
    if !can_run() {
        return;
    }
    let t = trainer(GPT_3M, Allow::default());
    let o = RunOptions::new(50, 0);
    let want = native(&t, &o, false).0;
    let got = metal(&t, &o);
    same(&got, &metal(&t, &o));
    close("gpt_3m", &got.0[..10], &want[..10], 1e-3);
    let worst = close("gpt_3m", &got.0, &want, 1e-2);
    eprintln!("gpt_3m: 50 steps, two runs identical: max relative loss error {worst:.1e}");
}

/// Training 30 steps, saving and resuming for 20 more gives exactly the
/// losses and values of training 50 steps on the GPU.
#[test]
fn resuming_continues_the_run_exactly() {
    if !can_run() {
        return;
    }
    let t = small();
    let whole = metal(&t, &RunOptions::new(50, 4));
    let first = metal(&t, &RunOptions::new(30, 4));
    let ck = t.checkpoint(&first.1.env, 30).unwrap();
    let o = RunOptions {
        resume: Some(&ck),
        ..RunOptions::new(20, 4)
    };
    let rest = metal(&t, &o);
    assert_eq!(rest.0[..], whole.0[30..]);
    assert_eq!(rest.1.env.params, whole.1.env.params);
    assert_eq!(rest.1.env.states, whole.1.env.states);
}

/// The smallest budget any plan of `t` fits.
fn smallest(t: &Trainer) -> u64 {
    match frugl_plan::fit(&t.step, Some(1), t.allow) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes() as u64,
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    }
}

/// A step that recomputes forward values gives the bits of the step that
/// keeps them on the GPU too, since the GPU never contracts `a * b + c`.
#[test]
fn recomputed_steps_give_the_same_bits() {
    if !can_run() {
        return;
    }
    let mut base = trainer(TINY, Allow::default());
    let plain = base.fit(None).unwrap();
    let mut first = trainer(TINY, Allow::default());
    let f = first.fit(Some(plain.total_bytes() as u64 - 1)).unwrap();
    assert_eq!(f.recompute.to_string(), "cheap ops in layer 0");
    let mut least = trainer(TINY, Allow::default());
    let f = least.fit(Some(smallest(&least))).unwrap();
    assert!(!f.recompute.all.is_empty(), "{}", f.recompute);
    let o = RunOptions::new(30, 1);
    let want = metal(&base, &o);
    same(&want, &metal(&first, &o));
    same(&want, &metal(&least, &o));
}

/// Steps planned within the smallest budget that stores activations in
/// bf16 or f16, or optimizer state in int8, stay close to the C step. In
/// int8, 10 steps and 10 more after a checkpoint give the same bits as 20.
#[test]
fn lower_precision_steps_are_close_to_c() {
    if !can_run() {
        return;
    }
    let o = RunOptions::new(20, 1);
    for (name, activations, optimizer) in [
        ("bf16", Some(DType::BF16), None),
        ("f16", Some(DType::F16), None),
        ("int8", None, Some(DType::I8)),
    ] {
        let allow = Allow {
            activations,
            optimizer,
        };
        let mut t = trainer(TINY, allow);
        let f = t.fit(Some(smallest(&t))).unwrap();
        assert!(f.lowered.is_some() || f.quantized.is_some(), "{name}");
        let want = native(&t, &o, false).0;
        let got = metal(&t, &o);
        let worst = close(name, &got.0, &want, 1e-3);
        eprintln!("{name}: 20 steps, max relative loss error {worst:.1e}");
        if name == "int8" {
            let first = metal(&t, &RunOptions::new(10, 1));
            let ck = t.checkpoint(&first.1.env, 10).unwrap();
            let resume = RunOptions {
                resume: Some(&ck),
                ..RunOptions::new(10, 1)
            };
            let rest = metal(&t, &resume);
            assert_eq!(rest.0[..], got.0[10..]);
            assert_eq!(rest.1.env.params, got.1.env.params);
            assert_eq!(rest.1.env.states, got.1.env.states);
        }
    }
}
