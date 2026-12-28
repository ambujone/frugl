//! Batches of short rows run in steps for fewer tokens. They train as the
//! program's own step does on the same batches, on every backend.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_front::Module;
use frugl_interp::Float;
use frugl_ir::DType;
use frugl_plan::{Allow, FitError};
use frugl_sched::BufKind;
use frugl_train::{COptions, Device, Log, Run, RunOptions, Trainer};
use tools::{have_cc, have_metal, largest};

/// The example of questions, small enough for the interpreter.
const QUESTIONS: &str = include_str!("../../../examples/questions/questions.frugl");
const SIZES: [(&str, &str); 4] = [
    ("const LOOK_BACK = 64;", "const LOOK_BACK = 32;"),
    ("const BATCH = 8;", "const BATCH = 3;"),
    ("const STEPS = 5000;", "const STEPS = 100;"),
    ("const WIDTH = 64;", "const WIDTH = 16;"),
];
const PAIRS: &str = "a > b\nab > c\nb > ab\nabc > cab\naab > bba\ncapital of peru > lima\n\
                     capital of france > paris\na > c\nthe number after eight > nine\nc > a\n";

fn module(edits: &[(&str, &str)]) -> Module {
    let mut src = QUESTIONS.to_string();
    for &(from, to) in SIZES.iter().chain(edits) {
        assert!(src.contains(from), "questions.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "", &src)))
}

/// A trainer of `m` with rows in groups. It has steps for all lengths of
/// the groups, or with `short` unset only the program's own.
fn trainer(m: &Module, allow: Allow, budget: Option<u64>, short: bool, want: &[usize]) -> Trainer {
    let mut t = Trainer::from_texts(m, &[PAIRS]).unwrap();
    t.allow = allow;
    let fit = t.fit(budget).unwrap();
    let steps = if short { u64::MAX } else { 0 };
    let lengths = t.add_short_steps(m, &fit, steps).unwrap();
    assert_eq!(lengths, if short { want } else { &want[want.len() - 1..] });
    t
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

fn interp<F: Float>(t: &Trainer, steps: u64) -> (Vec<Log>, Run<F>) {
    let mut logs = Vec::new();
    let run = t.run::<F>(RunOptions::new(steps, 3), |l| logs.push(l.clone()));
    (logs, run.unwrap())
}

/// The largest difference between the losses of two runs and between their
/// params.
fn gap<F: Float, G: Float>(a: &Run<F>, b: &Run<G>) -> f64 {
    let losses = a.losses.iter().zip(&b.losses).map(|(x, y)| (x - y).abs());
    let params = (a.env.params.iter().flatten()).zip(b.env.params.iter().flatten());
    let params = params.flat_map(|(x, y)| {
        let (x, y) = (x.to_f64(), y.to_f64());
        assert_eq!(x.len(), y.len());
        x.into_iter().zip(y).map(|(x, y)| (x - y).abs())
    });
    largest(losses.chain(params))
}

/// The same batches give the same losses and params in the shorter steps as
/// in the program's step, also when a step takes several batches. The C step
/// gives the bits of the interpreter and the other backends agree to
/// rounding. No arena grows.
#[test]
fn shorter_steps_train_like_the_long_one() {
    let two = ("  steps     STEPS;", "  accumulate 2;\n  steps     STEPS;");
    for edits in [&[][..], &[two]] {
        let m = module(edits);
        let of = |short| trainer(&m, Allow::default(), None, short, &[6, 10, 26, 32]);
        let (short, long) = (of(true), of(false));
        let ((a, x), (b, y)) = (interp::<f64>(&short, 12), interp::<f64>(&long, 12));
        assert!(gap(&x, &y) < 1e-12, "f64: {:e}", gap(&x, &y));
        // Each of the steps ran.
        let mut read: Vec<usize> = a.iter().map(|l| l.tokens).collect();
        assert!(read.iter().zip(&b).all(|(&n, l)| n <= l.tokens));
        read.sort_unstable();
        read.dedup();
        match edits {
            [] => assert_eq!(read, [6, 10, 26, 32].map(|t| 3 * t)),
            _ => assert!(read.len() > 3, "{read:?}"),
        }
        let (logs, x) = interp::<f32>(&short, 12);
        if !have_cc() {
            eprintln!("skipped the compiled steps, no `cc` found");
            continue;
        }
        let mut got = Vec::new();
        let c = short.build_c(&portable()).unwrap();
        let run = short.run_c(&c, RunOptions::new(12, 3), |l| got.push(l.clone()));
        let run = run.unwrap();
        assert_eq!(got, logs);
        assert_eq!(run.env.params, x.env.params);
        assert_eq!(run.env.states, x.env.states);
        assert_eq!(
            c.arena_bytes,
            long.build_c(&portable()).unwrap().arena_bytes
        );
    }
}

/// On two devices the part of each shorter step that runs for a batch keeps to
/// the memory that the run planned before the program had these steps.
#[test]
fn shorter_steps_keep_to_the_plan_of_two_devices() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let m = module(&[("  steps ", "  accumulate 2;\n  steps ")]);
    let device = Device::CudaEmulated;
    let trainer = || {
        let mut t = Trainer::from_texts(&m, &[PAIRS]).unwrap();
        t.devices = 2;
        t.write_no_text();
        t
    };
    let total = |budget| match trainer().fit_for(budget, device.target()) {
        Ok(fit) => fit.total_bytes(),
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        Err(e) => panic!("{e}"),
    };
    let (least, most) = (total(Some(1)), total(None));
    for budget in [least, least.midpoint(most), most] {
        let mut t = trainer();
        let fit = t.fit_for(Some(budget), device.target()).unwrap();
        let run = t.plan_run(&fit, None, false).unwrap();
        t.add_short_steps(&m, &fit, u64::MAX).unwrap();
        let c = t.build_native(&portable(), device, || {}).unwrap();
        // The arena holds a 64-byte header before the planned memory.
        let taken = (c.arena_bytes - c.host_bytes) as u64 - 64 + run.outside;
        assert!(taken <= run.total_bytes() && run.total_bytes() <= budget);
    }
}

/// The steps of the GPU backends share the arena too.
#[test]
fn shorter_steps_run_on_gpus() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let m = module(&[]);
    for device in [Device::Metal, Device::CudaEmulated] {
        if device == Device::Metal && !have_metal() {
            eprintln!("skipped Metal, no device");
            continue;
        }
        let run = |short: bool| {
            let mut t = Trainer::from_texts(&m, &[PAIRS]).unwrap();
            let fit = t.fit_for(None, device.target()).unwrap();
            let steps = if short { u64::MAX } else { 0 };
            t.add_short_steps(&m, &fit, steps).unwrap();
            let c = t.build_native(&portable(), device, || {}).unwrap();
            let run = t.run_c(&c, RunOptions::new(12, 3), |_| {}).unwrap();
            (run, interp::<f32>(&t, 12).1, c.arena_bytes)
        };
        let ((short, want, bytes), (long, _, most)) = (run(true), run(false));
        assert!(
            gap(&short, &want) < 1e-4,
            "{device:?}: {:e}",
            gap(&short, &want)
        );
        assert!(
            gap(&short, &long) < 1e-4,
            "{device:?}: {:e}",
            gap(&short, &long)
        );
        assert_eq!(bytes, most, "{device:?}");
    }
}

/// Steps for fewer tokens leave the frozen weights in host memory that the
/// program's step leaves there and need no more of the GPU than that step.
#[test]
fn shorter_steps_run_with_weights_in_host_memory() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let m = module(&[(
        "  steps     STEPS;",
        "  freeze    wte, qkv, up;\n  store     bf16 for frozen;\n  steps     STEPS;",
    )]);
    let target = Device::CudaEmulated.target();
    let new = || Trainer::from_texts(&m, &[PAIRS]).unwrap();
    let Err(FitError::TooBig { best, .. }) = new().fit_for(Some(1), target) else {
        panic!("a budget of 1 byte fits");
    };
    let run = |short: bool| {
        let mut t = new();
        let fit = t.fit_for(Some(best.total_bytes()), target).unwrap();
        assert!(fit.hosted.is_some());
        let steps = if short { u64::MAX } else { 0 };
        let lengths = t.add_short_steps(&m, &fit, steps).unwrap();
        assert_eq!(lengths.len() > 1, short, "{lengths:?}");
        let c = t.build_native(&portable(), Device::CudaEmulated, || {});
        let c = c.unwrap();
        let run = t.run_c(&c, RunOptions::new(12, 3), |_| {}).unwrap();
        (run, interp::<f32>(&t, 12).1, c.arena_bytes)
    };
    let ((short, want, bytes), (long, _, most)) = (run(true), run(false));
    assert!(gap(&short, &want) < 1e-4, "{:e}", gap(&short, &want));
    assert!(gap(&short, &long) < 1e-4, "{:e}", gap(&short, &long));
    assert_eq!(bytes, most);
}

/// The steps for each length of rows keep f16 copies of the weights that
/// their own large matmuls read. After a step of another length they make
/// them again, so a run gives the bits of one that starts again at every
/// step. In the first program only the long step has a copy, of `up`. In
/// the second one only the short steps have one, of `head`, as the long step
/// multiplies by it in pieces.
#[test]
fn steps_of_each_length_read_the_trained_weights_in_f16() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let layer = ("const LAYERS = 2;", "const LAYERS = 1;");
    let up = [("const WIDTH = 16;", "const WIDTH = 640;"), layer];
    let head = [
        ("const LETTERS = 64; ", "const LETTERS = 8192; "),
        ("const LOOK_BACK = 32;", "const LOOK_BACK = 64;"),
        ("const BATCH = 3;", "const BATCH = 8;"),
        ("const WIDTH = 16;", "const WIDTH = 120;"),
        layer,
    ];
    let lines = "a > the next one is b\nc > the next one is d\n".repeat(8);
    let long = "e > the letter after it is an f and the one after that is g\n".repeat(8);
    for (edits, text, budget) in [
        (&up[..], PAIRS.to_string(), None),
        (&head, lines + &long, Some(1)),
    ] {
        let m = module(edits);
        let target = Device::CudaEmulated.step_target(true);
        let new = || {
            let mut t = Trainer::from_texts(&m, &[&text]).unwrap();
            t.allow = Allow::default();
            t.f16_matmuls = true;
            t
        };
        let budget = budget.map(|b| match new().fit_for(Some(b), target) {
            // With room for the states that wait in host memory.
            Err(FitError::TooBig { best, .. }) => {
                best.total_bytes() + best.hosted.as_ref().map_or(0, |h| h.bytes)
            }
            r => panic!("a budget of {b} fits: {:?}", r.map(|f| f.total_bytes())),
        });
        let mut t = new();
        let fit = t.fit_for(budget, target).unwrap();
        let lengths = t.add_short_steps(&m, &fit, u64::MAX).unwrap();
        assert!(lengths.len() > 1, "{lengths:?}");
        let c = t.build_native(&portable(), Device::CudaEmulated, || {});
        let c = c.unwrap();
        let mut read = Vec::new();
        let whole = t.run_c(&c, RunOptions::new(8, 3), |l| read.push(l.tokens));
        let whole = whole.unwrap();
        read.dedup();
        assert!(read.len() > 2, "{read:?}");
        let (mut losses, mut last) = (Vec::new(), None);
        for k in 0..8 {
            let resume = last.map(|env| t.checkpoint(env, k).unwrap());
            let o = RunOptions {
                resume,
                ..RunOptions::new(1, 3)
            };
            let run = t.run_c(&c, o, |_| {}).unwrap();
            losses.extend(run.losses);
            last = Some(run.env);
        }
        assert_eq!(whole.losses, losses);
        let env = last.unwrap();
        assert!(whole.env.params == env.params && whole.env.states == env.states);
    }
}

/// The plan of a run holds what its models take in the arena, also if one
/// keeps less there than the step, whose f16 copies of the weights follow the
/// optimizer state. The step for short rows, the update of two devices and
/// the forward model of a step without optimizer state have no copies.
#[test]
fn the_plan_of_a_run_holds_models_without_the_f16_copies_of_the_step() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let up = [
        ("const WIDTH = 16;", "const WIDTH = 640;"),
        ("const LAYERS = 2;", "const LAYERS = 1;"),
    ];
    let two = [("  steps     STEPS;", "  accumulate 2;\n  steps     STEPS;")];
    let sgd = [
        (
            "optimizer AdamW(lr: f32,",
            "optimizer SGD(lr: f32) {\n  step(p, g, t) { p = p - lr * g; }\n}\noptimizer AdamW(lr: f32,",
        ),
        ("AdamW(lr = 1e-3, wd = 0.1)", "SGD(lr = 1e-3)"),
    ];
    for (name, edits, devices, short) in [
        ("short rows", &[][..], 1, true),
        ("two devices", &two, 2, false),
        ("both", &two, 2, true),
        ("no optimizer state", &sgd, 1, false),
    ] {
        let m = module(&[&up, edits].concat());
        let mut t = Trainer::from_texts(&m, &[PAIRS]).unwrap();
        t.f16_matmuls = true;
        t.devices = devices;
        t.write_no_text();
        let target = Device::CudaEmulated.step_target(true);
        let fit = t.fit_for(None, target).unwrap();
        let mut copies = (fit.program.buffers.iter()).filter(|b| b.kind == BufKind::Copy);
        assert!(copies.next().is_some(), "{name}: no f16 copies");
        if short {
            assert!(t.add_short_steps(&m, &fit, u64::MAX).unwrap().len() > 1);
        }
        let run = t.plan_run(&fit, None, false).unwrap();
        let c = (t.build_native(&portable(), Device::CudaEmulated, || {})).unwrap();
        // The arena starts with a header of 64 bytes. On several devices the
        // plan holds the whole step too, which can take more than its part
        // for a batch.
        let arena = c.arena_bytes as u64 - 64;
        let most = run.total_bytes() - run.outside;
        match devices {
            1 => assert_eq!(arena, most, "{name}: {run:?}"),
            _ => assert!(arena <= most, "{name}: {arena} {run:?}"),
        }
        // A budget that fits is not refused for the other models.
        let fits = t.plan_for(&t.step, Some(fit.total_bytes()), target);
        assert!(fits.is_ok(), "{name}: {}", fits.err().unwrap());
    }
}

/// A run that resumes draws the batches of one long run, also when it is
/// too short for more steps or a step takes several batches.
#[test]
fn resuming_continues_the_batches() {
    let two = ("  steps     STEPS;", "  accumulate 2;\n  steps     STEPS;");
    for edits in [&[][..], &[two]] {
        let m = module(edits);
        let of = |short| trainer(&m, Allow::default(), None, short, &[6, 10, 26, 32]);
        let t = of(true);
        let whole = interp::<f64>(&t, 10).1;
        let first = interp::<f32>(&t, 4).1;
        let ck = t.checkpoint(first.env, 4).unwrap();
        for (t, most) in [(t, 1e-5), (of(false), 1e-5)] {
            let o = RunOptions {
                resume: Some(ck.clone()),
                ..RunOptions::new(6, 3)
            };
            let rest = t.run::<f32>(o, |_| {}).unwrap();
            for (a, b) in rest.losses.iter().zip(&whole.losses[4..]) {
                assert!((a - b).abs() < most, "{:?} {:?}", rest.losses, whole.losses);
            }
        }
    }
}

/// A plan that stores activations in bf16 gets the same steps in every part of a
/// run, as a shorter step can store others and so give other bits.
#[test]
fn parts_of_a_run_in_bf16_have_the_same_steps() {
    let m = module(&[]);
    let mut t = Trainer::from_texts(&m, &[PAIRS]).unwrap();
    let Err(FitError::TooBig { best, .. }) = frugl_plan::fit(&t.step, Some(1), Allow::default())
    else {
        panic!("a budget of 1 byte fits")
    };
    t.allow = Allow {
        activations: Some(DType::BF16),
        optimizer: None,
    };
    let fit = t.fit(Some(best.total_bytes() - 1)).unwrap();
    assert!(fit.lowered.is_some());
    let [one, many] = [1, u64::MAX].map(|steps| t.add_short_steps(&m, &fit, steps).unwrap());
    assert_eq!(one, many);
}

/// The shorter steps keep the optimizer state in int8 where the program's
/// step does.
#[test]
fn shorter_steps_read_int8_state() {
    let m = module(&[]);
    let allow = Allow {
        activations: None,
        optimizer: Some(DType::I8),
    };
    let t = Trainer::from_texts(&m, &[PAIRS]).unwrap();
    let Err(e) = frugl_plan::fit(&t.step, Some(1), Allow::default()) else {
        panic!("a budget of 1 byte fits")
    };
    let frugl_plan::FitError::TooBig { best, .. } = e else {
        panic!("{e}")
    };
    let budget = Some(best.total_bytes() - 1);
    let of = |short| trainer(&m, allow, budget, short, &[6, 10, 26, 32]);
    let (short, long) = (of(true), of(false));
    assert!(short.step.states.iter().any(|s| s.ty.dtype == DType::I8));
    let (x, y) = (interp::<f32>(&short, 6).1, interp::<f32>(&long, 6).1);
    assert!(gap(&x, &y) < 1e-3, "{:e}", gap(&x, &y));
    if have_cc() {
        let c = short.build_c(&portable()).unwrap();
        let run = short.run_c(&c, RunOptions::new(6, 3), |_| {}).unwrap();
        assert_eq!((&run.losses, &run.env.states), (&x.losses, &x.env.states));
    }
}
