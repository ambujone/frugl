//! The check that `frugl train` runs before the first step: no alarm on the
//! example programs and on random ones, and an error for a wrong plan or a
//! wrong compiled step.
//!
//! For a longer search run
//!
//! ```sh
//! FRUGL_FUZZ_COUNT=6300 cargo test --release -p frugl-train \
//!     --test all selfcheck:: -- --ignored --nocapture
//! ```
//!
//! `FRUGL_FUZZ_SEED` sets the first seed and `FRUGL_FUZZ_COUNT` how many there
//! are. About four of five give a program that trains.

use crate::program;
use crate::support::{Rng, have_cc};
use frugl_autodiff::StepOptions;
use frugl_front::Step;
use frugl_ir::{DType, Graph, Op};
use frugl_plan::{Allow, Fit, FitError, fit, fit_for};
use frugl_sched::{KernelBody, Target};
use frugl_train::{
    COptions, Checked, Device, Weights, Wrong, build_step, check_program, check_step,
};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const ON: Device = Device::Cpu;
const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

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

/// Runs `job` for each number below `n` on a few threads.
fn each(n: usize, job: impl Fn(usize) + Sync) {
    let next = AtomicU64::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Relaxed) as usize;
                    if i >= n {
                        break;
                    }
                    job(i);
                }
            });
        }
    });
}

/// Every example passes, planned as it is and in the least memory.
#[test]
fn examples_pass() {
    let mut files = Vec::new();
    programs(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples"),
        &mut files,
    );
    assert!(files.len() > 20);
    let c = have_cc().then(COptions::default);
    each(files.len(), |i| {
        let name = files[i].display();
        let src = std::fs::read_to_string(&files[i]).unwrap();
        let m = frugl_front::compile(&src).unwrap();
        // The program of examples/speech only runs in `frugl predict`. Its search
        // writes whole tokens, so its loss has no gradient to check.
        if files[i].ends_with("speech/speech.frugl") {
            return;
        }
        let (Some(train), Some(opt)) = (&m.train, &m.step) else {
            return;
        };
        let options = frugl_train::step_options(train);
        let step = build_step(&m.graph, "loss", opt, &options, Weights::Bf16).unwrap();
        let allow = Allow {
            activations: Some(DType::BF16),
            optimizer: Some(DType::I8),
        };
        let least = match fit(&step, Some(1), allow) {
            Err(FitError::TooBig { best, .. }) => *best,
            other => panic!("{name}: {other:?}"),
        };
        for like in [fit(&step, None, Allow::default()).unwrap(), least] {
            let done = check_program(&src, Weights::Bf16, &like, c.as_ref().map(|c| (ON, c)));
            let done = done.unwrap_or_else(|e| panic!("{name}: {e}"));
            // The program of examples/silicon rounds its weights and values, so
            // its loss is a staircase and no difference can check a gradient.
            // Its compiled step is still compared with the interpreter.
            let staircase = files[i].ends_with("silicon/chip.frugl");
            assert!(
                staircase || done.gradients > 0 && done.gradients == done.trained,
                "{name}: {done:?}"
            );
            assert_eq!(done.compiled, c.is_some());
        }
    });
}

/// The GEMM of a graphics card reads frozen f16 weights as they lie and that
/// of C does not, so the check of such a plan runs no C.
#[test]
fn frozen_f16_on_a_card_raises_no_alarm() {
    let src = include_str!("../../../examples/lora/lora.frugl");
    let m = frugl_front::compile(src).unwrap();
    let (train, opt) = (m.train.as_ref().unwrap(), m.step.as_ref().unwrap());
    let options = frugl_train::step_options(train);
    for weights in [Weights::F16, Weights::Bf16] {
        let step = build_step(&m.graph, "loss", opt, &options, weights).unwrap();
        let like = fit_for(&step, None, Allow::default(), Target::Gpu).unwrap();
        let c = have_cc().then(COptions::default);
        let done = check_program(src, weights, &like, c.as_ref().map(|c| (ON, c))).unwrap();
        assert_eq!(done.compiled, c.is_some() && weights == Weights::Bf16);
    }
}

/// The optimizers that a random program trains with: AdamW, SGD, the sign of
/// the gradient and Lion.
fn optimizers() -> [Step; 4] {
    let others = [SGD, SIGN, LION].map(|(states, step)| with_optimizer(TINY, states, step));
    let [sgd, sign, lion] = &others;
    [TINY, sgd, sign, lion].map(|src| {
        let m = frugl_front::compile(src).unwrap_or_else(|e| panic!("{e:?}"));
        m.step.unwrap()
    })
}

/// Checks the random program of `seed`, or gives `None` if it has no loss or
/// frugl refuses to train with it.
fn check(
    seed: u64,
    optimizers: &[Step; 4],
    c: Option<&COptions>,
) -> Option<Result<Checked, Wrong>> {
    let p = program::generate(seed);
    if !p.trains {
        return None;
    }
    let mut rng = Rng::seeded(seed ^ 0x5E1F);
    // Only a param that no update writes may be stored in fewer bits.
    let mut frozen: Vec<String> = (p.graph.params.iter())
        .filter(|q| q.ty.dtype != DType::F32)
        .map(|q| q.name.clone())
        .collect();
    let mut fwd = p.graph;
    fwd.params.iter_mut().for_each(|p| p.ty.dtype = DType::F32);
    for n in &mut fwd.nodes {
        if matches!(n.op, Op::Param(_)) {
            n.ty.dtype = DType::F32;
        }
    }
    // The generator has its own name for the seed of dropout.
    for s in fwd.scalars.iter_mut().filter(|s| s.name == "run") {
        s.name = frugl_ir::dropout::SEED.into();
    }
    if rng.one_in(3) {
        frozen.push(fwd.params[0].name.clone());
    }
    let o = StepOptions {
        frozen,
        clip_grad_norm: rng.one_in(2).then_some(0.5),
        accumulate: 1 + rng.pick(4) as u64,
        rest: rng.one_in(3),
    };
    let opt = &optimizers[rng.pick(4)];
    let weights = rng.of(&[Weights::F32, Weights::Bf16, Weights::Q8, Weights::Q4]);
    let allow = Allow {
        activations: rng.of(&[None, Some(DType::BF16)]),
        optimizer: rng.of(&[None, Some(DType::I8)]),
    };
    build_step(&fwd, "loss", opt, &o, weights).ok()?;
    let percent = rng.of(&[None, Some(30), Some(60)]);
    let plan = |g: &Graph| -> Result<Fit, FitError> {
        let whole = fit(g, None, allow)?;
        match percent.map(|n| fit(g, Some(whole.total_bytes() * n / 100), allow)) {
            None => Ok(whole),
            Some(Err(FitError::TooBig { best, .. })) => Ok(*best),
            Some(f) => f,
        }
    };
    Some(check_step(&fwd, opt, &o, weights, c.map(|c| (ON, c)), plan))
}

/// Checks the random programs of `seeds` that train and fails if one raises an
/// alarm. Gives how many it checked.
fn quiet(seeds: Range<u64>) -> u64 {
    let c = COptions::default();
    let c = have_cc().then_some(&c);
    let optimizers = optimizers();
    let [checked, infinite, slopes, trained] = [0; 4].map(AtomicU64::new);
    let wrong = Mutex::new(Vec::new());
    each((seeds.end - seeds.start) as usize, |i| {
        let seed = seeds.start + i as u64;
        match check(seed, &optimizers, c) {
            None => return,
            Some(Ok(done)) => {
                slopes.fetch_add(done.gradients as u64, Relaxed);
                trained.fetch_add(done.trained as u64, Relaxed);
            }
            Some(Err(Wrong::Unchecked(e))) if e.contains("not a finite number") => {
                infinite.fetch_add(1, Relaxed);
                return;
            }
            Some(Err(e)) => wrong.lock().unwrap().push(format!("seed {seed}: {e:?}")),
        }
        checked.fetch_add(1, Relaxed);
    });
    let wrong = wrong.into_inner().unwrap();
    println!(
        "{checked:?} random programs, {slopes:?} of {trained:?} gradients, {} alarms, \
         {infinite:?} more without a finite loss",
        wrong.len()
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    checked.into_inner()
}

#[test]
fn random_programs_raise_no_alarm() {
    assert!(quiet(0..60) >= 40);
}

/// The random programs of `FRUGL_FUZZ_COUNT` seeds, or of 1000.
#[test]
#[ignore = "takes minutes, see the module docs"]
fn more_random_programs_raise_no_alarm() {
    let var = |name: &str, or: u64| std::env::var(name).map_or(or, |v| v.parse().unwrap());
    let first = var("FRUGL_FUZZ_SEED", 1_000_000);
    assert!(quiet(first..first + var("FRUGL_FUZZ_COUNT", 1000)) > 0);
}

/// The loss of this program is so large that its own digits hide the slope of
/// a small param.
#[test]
fn a_large_loss_raises_no_alarm() {
    assert_eq!(quiet(5_004_850..5_004_851), 1);
}

/// A large number that is added to the logits rounds the loss away, also in
/// f64. That is no fault of the compiler.
#[test]
fn a_loss_that_rounds_away_raises_no_alarm() {
    let logits = "m.lnf_b) @ m.wte.T;";
    assert!(TINY.contains(logits));
    let shares = |more: &str| {
        let src = TINY.replace(logits, &format!("m.lnf_b) @ m.wte.T{more};"));
        let m = frugl_front::compile(&src).unwrap();
        let options = frugl_train::step_options(m.train.as_ref().unwrap());
        let opt = m.step.as_ref().unwrap();
        let step = build_step(&m.graph, "loss", opt, &options, Weights::F32).unwrap();
        let like = fit(&step, None, Allow::default()).unwrap();
        let done = check_program(&src, Weights::F32, &like, None);
        done.unwrap_or_else(|e| panic!("{more}: {e}"))
    };
    for large in ["1e4", "1e6", "1e8", "1e10", "1e12", "1e15", "1e30"] {
        shares(&format!(" + {large}"));
        shares(&format!(" - {large}"));
        shares(&format!(" + where(arange(Vp) >= 30.0, {large}, 0.0)"));
    }
    assert_eq!(shares(" + 100.0").gradients, 16);
    assert_eq!(
        shares(" + where(arange(Vp) >= 30.0, -1e9, 0.0)").gradients,
        16
    );
}

/// `src` without its optimizer, with one called AdamW that has the states
/// `states` and the step `step` in its place.
fn with_optimizer(src: &str, states: &str, step: &str) -> String {
    let at = src.find("optimizer AdamW").unwrap();
    let end = at + src[at..].find("\n}").unwrap() + 2;
    let new = format!(
        "optimizer AdamW(lr: f32, wd: f32 = 0.0) {{\n  {states}\n  step(p, g, t) {{\n    {step}\n  }}\n}}"
    );
    format!("{}{new}{}", &src[..at], &src[end..])
}

/// The states and the step of plain SGD.
const SGD: (&str, &str) = ("", "p = p - lr * (g + wd * p);");
/// Those of an update that reads only the sign of the gradient.
const SIGN: (&str, &str) = (
    "",
    "p = p - lr * (where(g > 0.0, 1.0, 0.0) - where(g < 0.0, 1.0, 0.0) + wd * p);",
);
/// Those of Lion.
const LION: (&str, &str) = (
    "state m = zeros;",
    "let c = 0.9 * m + 0.1 * g;
    m = 0.99 * m + 0.01 * g;
    p = p - lr * (where(c > 0.0, 1.0, 0.0) - where(c < 0.0, 1.0, 0.0) + wd * p);",
);

/// The loss does not depend on the gain before a norm, so its gradient is
/// only what rounding leaves of 0. An optimizer that reads the sign of that
/// takes a whole step all the same.
#[test]
fn the_sign_of_a_tiny_gradient_raises_no_alarm() {
    const RMS: &str = "fn rms[..N, D](x: f32[..N, D]) -> f32[..N, D] {
  return x * rsqrt(mean(x * x, -1, keep));
}

";
    let gained = (TINY.replace("layernorm(x, m.ln1_w", "layernorm(rms(m.gain * x), m.ln1_w"))
        .replace(
            "  param ln1_w:",
            "  param gain: f32[] = ones;\n  param ln1_w:",
        )
        .replace("fn gelu", &format!("{RMS}fn gelu"));
    for accumulate in ["", "accumulate 3;"] {
        for (states, step) in [SIGN, LION] {
            let src = with_optimizer(&gained, states, step)
                .replace("steps     200;", &format!("steps 200; {accumulate}"));
            assert!(src.contains(&format!("steps 200; {accumulate}")));
            let done = check_alone(&src).unwrap_or_else(|e| panic!("{accumulate} {step}: {e}"));
            assert_eq!(done.gradients, 17);
        }
    }
}

/// A loss that divides by the targets of its batch and a constant. The step
/// adds that constant once to the targets of all batches, so equal batches
/// together have another loss than one of them.
#[test]
fn a_divisor_with_a_constant_raises_no_alarm() {
    let words = include_str!("../../../examples/web/words.frugl");
    let divisor = "/ sum(batch.mask);";
    let optimizer = "  optimizer AdamW(lr = 5e-3, b2 = 0.99);";
    assert!(words.contains(divisor) && words.contains(optimizer));
    for by in [
        "sum(batch.mask) + 1.0",
        "sum(batch.mask) + 1e-3",
        "sum(batch.mask) + 1e-8",
    ]
    .into_iter()
    .chain(["max(sum(batch.mask), 1.0)", "sum(batch.mask)"])
    {
        for accumulate in [
            "",
            "\n  accumulate 3;",
            "\n  accumulate 3;\n  clip_grad_norm 0.1;",
        ] {
            let src = (words.replace(divisor, &format!("/ ({by});")))
                .replace(optimizer, &format!("{optimizer}{accumulate}"));
            let done = check_alone(&src).unwrap_or_else(|e| panic!("{by} {accumulate}: {e}"));
            assert!(done.gradients > 0, "{by}: {done:?}");
        }
    }
}

/// A large number in a `const` line and an index that the program moves on by
/// one stay in range in the small copy.
#[test]
fn large_numbers_and_moved_indices_raise_no_alarm() {
    let loss = "batch.tgt, classes = V)";
    let embed = "m.wte[idx]";
    assert!(TINY.contains(loss) && TINY.contains(embed), "{TINY}");
    let src = (TINY.replace(loss, "(batch.tgt as f32 + 1.0) as i32, classes = V)"))
        .replace(embed, "m.wte[(idx as f32 + 1.0) as i32]")
        .replace(
            "const C = ",
            "const SEED = 4000000000000000000;\nconst C = ",
        );
    let done = check_alone(&src).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((done.gradients, done.trained), (16, 16));
}

/// Sizes that no `const` line names stay in the small copy. The check of such
/// a program would take long and much memory, so there is none.
#[test]
fn a_program_that_stays_large_is_not_checked() {
    let gpt2 = include_str!("../../../examples/gpt2-124m/gpt2.frugl");
    let wte = "param wte:    f32[Vp, C]";
    assert!(gpt2.contains(wte), "{gpt2}");
    // Sizes as sums, and the sizes of one param in its type.
    let literal = |line: &str| {
        let value = |c: &str| line.contains(&format!("const {c}"));
        value("C ") || value("Vp") || value("T ")
    };
    let sums = gpt2.lines().map(|l| match literal(l) {
        true => l.replace(";", " + 0;"),
        false => l.to_string(),
    });
    let sums = sums.collect::<Vec<_>>().join("\n");
    let like = {
        let m = frugl_front::compile(TINY).unwrap();
        fit(&m.graph, None, Allow::default()).unwrap()
    };
    for src in [&sums, &gpt2.replace(wte, "param wte: f32[50304, 768]")] {
        assert_ne!(src, gpt2);
        frugl_front::compile(src).unwrap_or_else(|e| panic!("{e:?}"));
        let start = std::time::Instant::now();
        let e = check_program(src, Weights::F32, &like, None).unwrap_err();
        assert!(matches!(e, Wrong::Unchecked(_)), "{e:?}");
        assert!(e.to_string().contains("in `const` lines"), "{e}");
        assert!(start.elapsed().as_secs() < 60);
    }
}

/// The check of `src` with a plan that has no budget.
fn check_alone(src: &str) -> Result<Checked, Wrong> {
    let m = frugl_front::compile(src).unwrap_or_else(|e| panic!("{e:?}"));
    let options = frugl_train::step_options(m.train.as_ref().unwrap());
    let opt = m.step.as_ref().unwrap();
    let step = build_step(&m.graph, "loss", opt, &options, Weights::F32).unwrap();
    let like = fit(&step, None, Allow::default()).unwrap();
    check_program(src, Weights::F32, &like, None)
}

/// The check of tiny with the plan that `plan` makes.
fn tiny(plan: impl Fn(&Graph) -> Result<Fit, FitError>) -> Result<Checked, Wrong> {
    let m = frugl_front::shrink(TINY, 100_000, || true).unwrap();
    let options = frugl_train::step_options(m.train.as_ref().unwrap());
    let (c, opt) = (COptions::default(), m.step.as_ref().unwrap());
    let c = have_cc().then_some(&c);
    check_step(
        &m.graph,
        opt,
        &options,
        Weights::F32,
        c.map(|c| (ON, c)),
        plan,
    )
}

/// Plans for a GPU, with and without a budget. The kernels of a Metal plan are
/// compared as C and those of a CUDA plan are left out.
#[test]
fn plans_for_a_gpu_raise_no_alarm() {
    let m = frugl_front::compile(TINY).unwrap();
    let options = frugl_train::step_options(m.train.as_ref().unwrap());
    let opt = m.step.as_ref().unwrap();
    let step = build_step(&m.graph, "loss", opt, &options, Weights::F32).unwrap();
    let c = have_cc().then(COptions::default);
    for target in [Target::Gpu, Target::Metal, Target::Cuda] {
        let whole = fit_for(&step, None, Allow::default(), target).unwrap();
        let allow = Allow {
            activations: Some(DType::BF16),
            optimizer: Some(DType::I8),
        };
        let least = match fit_for(&step, Some(1), allow, target) {
            Err(FitError::TooBig { best, .. }) => *best,
            other => panic!("{other:?}"),
        };
        for like in [whole, least] {
            let done = check_program(TINY, Weights::F32, &like, c.as_ref().map(|c| (ON, c)));
            let done = done.unwrap_or_else(|e| panic!("{target:?}: {e}"));
            assert_eq!((done.gradients, done.trained), (16, 16));
            assert_eq!(done.compiled, c.is_some() && target != Target::Cuda);
        }
    }
}

/// Attention with a mask from the data runs by tiles on Metal, which adds in
/// another order than the interpreter. Its sizes are no `const`, so the small
/// copy keeps the tiles.
#[test]
fn masked_attention_on_metal_raises_no_alarm() {
    let src = "model M {
           param q: f32[64, 16] = normal(0.5);
           param k: f32[64, 16] = normal(0.5);
           param v: f32[64, 16] = normal(0.5);
         }
         fn forward(m: M, id: i32[64]) -> f32 {
           let see = id.reshape(64, 1) <= id.reshape(1, 64);
           let q = (m.q + 1.0).reshape(64, 2, 8).permute(1, 0, 2);
           let k = (m.k + 1.0).reshape(64, 2, 8).permute(1, 0, 2);
           let v = (m.v + 1.0).reshape(64, 2, 8).permute(1, 0, 2);
           let o = softmax(where(see, q @ k.T * 0.3, -1e39), -1) @ v;
           return sum(o * o * o);
         }
         optimizer Sgd(lr: f32) { step(p, g, t) { p = p - lr * g; } }
         train t {
           model M;
           data train = columns(\"train.safetensors\");
           batch id: i32[64];
           loss forward(model, batch.id);
           optimizer Sgd(lr = 1e-2);
           steps 4;
         }";
    let m = frugl_front::compile(src).unwrap_or_else(|e| panic!("{e:?}"));
    let options = frugl_train::step_options(m.train.as_ref().unwrap());
    let opt = m.step.as_ref().unwrap();
    let step = build_step(&m.graph, "loss", opt, &options, Weights::F32).unwrap();
    let like = fit_for(&step, None, Allow::default(), Target::Metal).unwrap();
    let mut kernels = like.program.kernels.iter();
    assert!(kernels.any(|k| matches!(k.body, KernelBody::Masked(_))));
    let c = have_cc().then(COptions::default);
    let done = check_program(src, Weights::F32, &like, c.as_ref().map(|c| (ON, c)));
    let done = done.unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((done.trained, done.compiled), (3, false));
}

/// `g` with the first `gelu` or division by a constant made a bit wrong.
fn a_bit_wrong(g: &Graph) -> Graph {
    let mut g = g.clone();
    let c = (g.nodes.iter_mut()).find_map(|n| match &mut n.op {
        Op::Const(v) if *v != 0.0 && *v != 1.0 => Some(v),
        _ => None,
    });
    *c.expect("tiny has constants") *= 1.001;
    g
}

#[test]
fn a_wrong_plan_is_an_error() {
    let plan = |g: &Graph| fit(&a_bit_wrong(g), None, Allow::default());
    let e = tiny(plan).unwrap_err();
    assert!(matches!(e, Wrong::Planned { .. }), "{e:?}");
}

#[test]
fn a_wrong_kernel_is_an_error() {
    if !have_cc() {
        return;
    }
    let plan = |g: &Graph| {
        let good = fit(g, None, Allow::default())?;
        let mut bad = fit(&a_bit_wrong(&good.graph), None, Allow::default())?;
        bad.graph = good.graph;
        Ok(bad)
    };
    let e = tiny(plan).unwrap_err();
    assert!(matches!(e, Wrong::Compiled { .. }), "{e:?}");
}
