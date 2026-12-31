//! Training with the step's kernels on a graphics card through Vulkan. The
//! losses stay as close to the interpreter's as those of Metal and CUDA. Mesa
//! lavapipe runs the same kernels on the processor, so these tests need no
//! card. They pass with a note where there is no Vulkan driver, unless
//! `FRUGL_REQUIRE_VULKAN=1` is set.

use crate::lora::of_three_values;
use frugl_sched::Target;
use frugl_train::{
    COptions, Checkpoint, Device, Log, Run, RunOptions, Sampling, Trainer, Weights, build_step,
    check_program, check_vulkan, step_options,
};
use std::path::{Path, PathBuf};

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

/// Training next to frozen weights, as LoRA does, in each type that they are
/// stored in.
#[test]
fn frozen_weights_train_close_to_the_interpreter() {
    if !can_run() {
        return;
    }
    for d in ["bf16", "f16", "q8", "q4", "ternary", "fp4"] {
        let stored = match d {
            "fp4" => "q8 for frozen, fp4 for qkv_w",
            _ => &format!("{d} for frozen"),
        };
        let store = format!("  freeze    wte, qkv_w;\n  store     {stored};\n  steps ");
        let mut edits = SMALL.to_vec();
        // A block of q8 and q4 has 32 values and one of three values 128.
        edits[0].1 = match d {
            "ternary" => "const C = 128;",
            _ => "const C = 32;",
        };
        edits.push(("  steps ", &store));
        let t = trainer(TINY, &edits);
        let from =
            (d == "ternary").then(|| of_three_values(&trainer(TINY, &edits[..edits.len() - 1])));
        let o = RunOptions {
            from,
            ..RunOptions::new(20, 0)
        };
        let worst = close(d, &vulkan(&t, &o).0, &interp(&t, &o), 1e-4);
        eprintln!("frozen in {d}: max relative loss error {worst:.1e}");
    }
}

/// Params that train in bf16, each with a state for what it rounds off. The
/// check before a run takes them too.
#[test]
fn params_in_bf16_train_close_to_the_interpreter() {
    if !can_run() {
        return;
    }
    let mut edits = SMALL.to_vec();
    edits.push(("  steps ", "  store     bf16 for params;\n  steps "));
    let t = trainer(TINY, &edits);
    let o = RunOptions::new(20, 0);
    let worst = close("params in bf16", &vulkan(&t, &o).0, &interp(&t, &o), 1e-4);
    eprintln!("params in bf16: max relative loss error {worst:.1e}");

    let src = TINY.replace("  steps ", "  store     bf16 for params;\n  steps ");
    let m = frugl_front::compile(&src).unwrap();
    let (train, opt) = (m.train.as_ref().unwrap(), m.step.as_ref().unwrap());
    let step = build_step(&m.graph, "loss", opt, &step_options(train), Weights::F32).unwrap();
    let like = frugl_plan::fit_for(&step, None, Default::default(), Target::Gpu).unwrap();
    let c = COptions::default();
    let done = check_program(&src, Weights::F32, &like, Some((Device::Vulkan, &c)));
    assert!(done.unwrap_or_else(|e| panic!("{e}")).compiled);
}

/// A run that saves, stops and goes on gives the bits of one that does not,
/// and text from its checkpoint is the text of the C code.
#[test]
fn a_run_resumes_exactly_and_samples_as_c_does() {
    if !can_run() {
        return;
    }
    let t = trainer(TINY, &SMALL);
    let whole = vulkan(&t, &RunOptions::new(50, 4));
    let opts = COptions::default();
    let step = t.build_native(&opts, Device::Vulkan, || {}).unwrap();
    let path = std::env::temp_dir().join(format!("frugl-vulkan-{}.ck", std::process::id()));
    let mut first = t.train_c(&step, RunOptions::new(30, 4), |_| {}).unwrap();
    first.save(&path, 30).unwrap();
    drop(first);
    let ck = Checkpoint::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let params = ck.params.clone();
    let o = RunOptions {
        resume: Some(ck),
        ..RunOptions::new(20, 4)
    };
    let rest = vulkan(&t, &o);
    assert_eq!(rest.0[..], whole.0[30..]);
    assert_eq!(rest.1.env.params, whole.1.env.params);
    assert_eq!(rest.1.env.states, whole.1.env.states);
    for weights in [Weights::F32, Weights::Bf16, Weights::F16] {
        let [card, c] = [Device::Vulkan, Device::Cpu].map(|device| {
            let sampler = t.build_sampler(&opts, device, weights, || {}).unwrap();
            let s = Sampling {
                prompt: "mary ".into(),
                tokens: 20,
                temperature: 0.0,
                seed: 0,
            };
            t.sample_from(&sampler, params.clone(), &s).unwrap()
        });
        assert_eq!(card, c, "{weights:?}");
    }
}

/// The check before a run trains a small copy of each example on the card and
/// finds nothing wrong. Each of four tests takes a share, since the driver
/// compiles the kernels of a process one after the other.
fn check_examples(share: usize) {
    if !can_run() {
        return;
    }
    let mut files = Vec::new();
    programs(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples"),
        &mut files,
    );
    files.sort();
    let mut checked = 0;
    for (i, f) in files.iter().enumerate() {
        let src = std::fs::read_to_string(f).unwrap();
        let m = frugl_front::compile(&src).unwrap();
        let (Some(train), Some(opt)) = (&m.train, &m.step) else {
            continue;
        };
        let options = step_options(train);
        let all = [Weights::Bf16, Weights::F16, Weights::Q4];
        let all = if options.frozen.is_empty() {
            &all[..1]
        } else {
            &all
        };
        for (k, &weights) in all.iter().enumerate() {
            if (i + k) % 4 != share {
                continue;
            }
            let step = build_step(&m.graph, "loss", opt, &options, weights).unwrap();
            let like = match frugl_plan::fit_for(&step, None, Default::default(), Target::Gpu) {
                Ok(like) => like,
                Err(e) if e.to_string().contains("conv2d") => break,
                Err(e) => panic!("{}: {e}", f.display()),
            };
            let c = COptions::default();
            // If the test is stopped, its output ends with the program.
            eprint!("{} {weights:?}: ", f.display());
            let start = std::time::Instant::now();
            let done = check_program(&src, weights, &like, Some((Device::Vulkan, &c)));
            let done = done.unwrap_or_else(|e| panic!("{}: {e}", f.display()));
            eprintln!("{:.1} s", start.elapsed().as_secs_f64());
            assert!(done.compiled);
            checked += 1;
        }
    }
    // All four together check more than 30.
    assert!(checked > 7, "{checked}");
}

// Slow: the driver compiles the kernels of about 15 programs.
#[test]
fn the_check_of_every_example_runs_on_the_card_1() {
    check_examples(0);
}

// Slow: the driver compiles the kernels of about 15 programs.
#[test]
fn the_check_of_every_example_runs_on_the_card_2() {
    check_examples(1);
}

// Slow: the driver compiles the kernels of about 15 programs.
#[test]
fn the_check_of_every_example_runs_on_the_card_3() {
    check_examples(2);
}

// Slow: the driver compiles the kernels of about 15 programs.
#[test]
fn the_check_of_every_example_runs_on_the_card_4() {
    check_examples(3);
}

fn programs(dir: &Path, found: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            programs(&p, found);
        } else if p.extension().is_some_and(|e| e == "frugl") {
            found.push(p);
        }
    }
}
