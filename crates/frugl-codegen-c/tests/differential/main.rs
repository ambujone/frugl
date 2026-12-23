//! A differential test: random programs whose results two parts of frugl
//! compute in different ways.
//!
//! For each seed [`program::generate`] writes a small program in Graph IR and
//! [`check`] compares:
//!
//! - the gradients of the loss with central differences, both in f64,
//! - the step the planner rewrote with the step it was given, in the
//!   interpreter,
//! - the generated C with the interpreter: every output, param and state
//!   of a few steps, with an optimizer, a schedule and a plan that the
//!   seed picks.
//!
//! The tolerances:
//!
//! - C against the interpreter has none, for any dtype. Both compute in
//!   f32, round a bf16, f16, i8, q8 or q4 value at the same nodes and add
//!   in the same order, so CONTRIBUTING.md asks for the same bits. A
//!   tolerance would hide a wrong order or a missing rounding. Any NaN equals
//!   any other, since no op shows its bits.
//! - A CBLAS library adds in an order of its own, which rounds in another
//!   way. How far that carries depends on the program, so no fixed tolerance
//!   is right. Instead it runs only programs whose products and sums f32
//!   holds without rounding ([`run::sums_are_exact`]). Every order gives the same
//!   value there and the tolerance is again 0, apart from the sign of a 0.
//! - Gradients run with bf16 and f16 nodes made f32 and in f64, since a
//!   rounded value is a staircase with no useful difference. The central
//!   difference has an error of its own, which [`check_gradient`] measures.
//!
//! `random_programs` runs fixed seeds. For a longer search run
//!
//! ```sh
//! FRUGL_FUZZ_SECONDS=600 cargo test --release -p frugl-codegen-c \
//!     --test differential -- --ignored --nocapture
//! ```
//!
//! It prints the seed and the program of each failure, cut down to the nodes
//! that it needs. `FRUGL_FUZZ_SEED` sets the first seed and
//! `FRUGL_FUZZ_COUNT=1` with it runs one program again.
//!
//! `mixed_sums_for_a_time` runs the programs of [`sums::generate`] the same
//! way: several sums and maxima of one product or of an input, on 1 to 4
//! threads. It compares only the C with the interpreter and cuts nothing
//! down.

#[allow(dead_code)]
#[path = "../support/mod.rs"]
mod support;

mod program;
mod run;
mod sums;

use frugl_autodiff::{
    Optimizer, StepOptions, Template, build_step, build_template_step_with, grad,
};
use frugl_codegen_c::{GemmLib, Options, emit};
use frugl_interp::{Env, eval_nodes};
use frugl_ir::{DType, Graph, Leaf, NodeId, Op, TensorType, text};
use frugl_plan::{Allow, FitError};
use frugl_sched::{KernelProgram, Layout, Target, schedule};
use program::{Program, STEPS, generate, without_unused};
use run::{Failure, bind, compare, fail, interpret, scalar, sums_are_exact};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use support::{Rng, cblas, have_cc, parse_dump, push_values};

/// What the checks of some programs covered.
#[derive(Default)]
struct Counts {
    programs: AtomicU64,
    trained: AtomicU64,
    blas: AtomicU64,
    /// Gradient entries compared with a difference that has few errors.
    slopes: AtomicU64,
    /// Entries at a kink or with a difference too rough to say anything.
    rough: AtomicU64,
}

/// How the C of a program is made.
#[derive(Copy, Clone, Debug)]
enum Build {
    /// As scheduled, each buffer with its own memory.
    Plain,
    /// With updates in place and planned memory.
    Planned(Target),
    /// As `frugl train` makes it without a budget.
    Fit,
    /// With this many percent of the memory of [`Build::Fit`] and the
    /// values that a program may store in fewer bits.
    Budget(u64, Allow),
}

/// The step of a program with an optimizer that `rng` picks: SGD, AdamW or
/// one with frozen params, clipped gradients and gradients of two batches.
fn train(p: &Program, rng: &mut Rng, how: &mut String) -> Result<Graph, Failure> {
    const SGD: &str = "param p: f32[] = zeros\ninput g: f32[]\nscalar lr\n\
        %p = param(p) : f32[]\n%g = input(g) : f32[]\n%lr = scalar(lr) : f32[]\n\
        %d = mul(%lr, %g) : f32[]\n%q = sub(%p, %d) : f32[]\nupdate p = %q\n";
    static TEMPLATES: OnceLock<[Graph; 2]> = OnceLock::new();
    let bad = |e: frugl_autodiff::AdError| Failure {
        kind: "autodiff",
        detail: e.to_string(),
    };
    // Only a param that no update writes may be stored in bf16 or f16.
    let mut frozen: Vec<String> = (p.graph.params.iter())
        .filter(|q| matches!(q.ty.dtype, DType::BF16 | DType::F16))
        .map(|q| q.name.clone())
        .collect();
    let choice = match (p.exact, frozen.is_empty()) {
        (true, _) => 0,
        (_, true) => rng.pick(4),
        (_, false) => rng.pick(2),
    };
    let step = match choice {
        2 | 3 => {
            let optimizer = [Optimizer::Sgd, Optimizer::adamw()][choice - 2];
            *how += &format!("{optimizer:?}, ");
            build_step(&p.graph, "loss", optimizer)
        }
        k => {
            let templates = TEMPLATES.get_or_init(|| {
                let src = include_str!("../../../../examples/tiny/tiny.frugl");
                let adamw = frugl_front::compile(src).unwrap().step.unwrap().graph;
                [text::parse(SGD).unwrap(), adamw]
            });
            if rng.one_in(3) {
                frozen.push(p.graph.params[0].name.clone());
            }
            let o = StepOptions {
                frozen,
                clip_grad_norm: (!p.exact && rng.one_in(2)).then_some(0.5),
                accumulate: 1 + rng.pick(2) as u64,
            };
            *how += &format!("{} with {o:?}, ", ["SGD", "AdamW"][k]);
            build_template_step_with(&p.graph, "loss", Template::Each(&templates[k]), &[], &o)
        }
    };
    let mut g = step.map_err(bad)?.graph;
    // A gradient that is wrong shows here before Adam scales it away.
    if choice == 2 {
        for u in g.updates.clone() {
            if let Op::Param(_) = g
                .node(g.node(u.value).args.first().copied().unwrap_or(u.value))
                .op
            {
                let name = format!("new{}", g.outputs.len());
                g.add_output(&name, u.value);
            }
        }
    }
    Ok(g)
}

/// `g` with bf16 and f16 values kept in f32.
fn widened(g: &Graph) -> Graph {
    let mut g = g.clone();
    let widen = |t: &mut TensorType| {
        if matches!(t.dtype, DType::BF16 | DType::F16) {
            t.dtype = DType::F32;
        }
    };
    g.params.iter_mut().for_each(|p| widen(&mut p.ty));
    g.nodes.iter_mut().for_each(|n| widen(&mut n.ty));
    g
}

/// Compares the gradient of the loss with central differences at a few
/// elements of each param, both in f64.
///
/// The difference over `2 h` has an error of about `h^2` times the third
/// derivative, and one of rounding of about `2^-52 / h` times the largest
/// value of the program, taken 64 times since the errors of many nodes add
/// up. The first is measured: the difference over a step 10 times as large
/// has an error 100 times as large, so the distance of the two is well above
/// it. `max`, `abs` and a cast to an integer have kinks and jumps, where the
/// gradient lies between the slopes to the left and to the right. So the
/// gradient must be within that distance, the rounding, half the difference
/// of the two slopes and a part in 10^6. An element is skipped where the two
/// slopes differ much or the bound is so wide that a wrong gradient could
/// pass.
fn check_gradient(p: &Program, rng: &mut Rng, counts: &Counts) -> Result<(), Failure> {
    let mut g = widened(&p.graph);
    let loss = g.output("loss").unwrap();
    let forward = g.clone();
    let wrt: Vec<Leaf> = (0..g.params.len() as u32)
        .filter(|&i| p.graph.params[i as usize].ty.dtype == DType::F32)
        .map(Leaf::Param)
        .collect();
    let grads = match grad(&mut g, loss, &wrt) {
        Ok(d) => d,
        Err(e) => return fail("autodiff", e),
    };
    let mut env = Env::<f64>::new(&g, p.seed);
    bind(p, &g, 0, &mut env);
    let vals = match eval_nodes(&g, &env) {
        Ok(v) => v,
        Err(e) => return fail("eval", e),
    };
    let numbers = vals[..forward.nodes.len()].iter().flat_map(|t| &t.data);
    // `max` drops a NaN, but the NaN still has no slope.
    if numbers.clone().any(|v| v.is_nan()) {
        return Ok(());
    }
    let top = numbers.fold(
        1.0f64,
        |m, v| if v.is_finite() { m.max(v.abs()) } else { m },
    );
    let base = vals[loss.index()].data[0];
    if !base.is_finite() {
        return Ok(());
    }
    const H: f64 = 1e-5;
    let noise = 64.0 * f64::EPSILON * top / H;
    for (&leaf, d) in wrt.iter().zip(&grads) {
        let name = forward.leaf_name(leaf).unwrap().to_string();
        let x = env.get(&forward, leaf).unwrap();
        let n = x.data.len();
        for _ in 0..n.min(5) {
            let i = rng.pick(n);
            let mut at = |h: f64| {
                let mut x = x.clone();
                x.data[i] += h;
                env.set(&forward, &name, x).unwrap();
                eval_nodes(&forward, &env).unwrap()[loss.index()].data[0]
            };
            let (lo, hi) = (at(-H), at(H));
            let (lo10, hi10) = (at(-10.0 * H), at(10.0 * H));
            env.set(&forward, &name, x.clone()).unwrap();
            let (left, right) = ((base - lo) / H, (hi - base) / H);
            let numeric = (hi - lo) / (2.0 * H);
            let rough = (numeric - (hi10 - lo10) / (20.0 * H)).abs();
            let size = left.abs().max(right.abs());
            let exact = d.map_or(0.0, |d| vals[d.index()].data[i]);
            let bound = rough + noise + 1e-6 * size + (left - right).abs() / 2.0;
            let skip = (left - right).abs() > 1e-2 * size + 4.0 * noise
                || bound > 1e-2 * size + 1e-4
                || !numeric.is_finite();
            if skip {
                counts.rough.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let off = (exact - numeric).abs();
            // An `eq` may hold or a maximum may tie at this one point, where
            // the gradient is that of no side. Then the gradients on both
            // sides are right.
            let mut beside = |h: f64| {
                let mut x = x.clone();
                x.data[i] += h;
                env.set(&g, &name, x).unwrap();
                let v = eval_nodes(&g, &env).unwrap();
                let slope = d.map_or(0.0, |d| v[d.index()].data[i]);
                (slope - numeric).abs() <= bound + (left - right).abs()
            };
            if off > bound && beside(-H) && beside(H) {
                env.set(&g, &name, x.clone()).unwrap();
                counts.rough.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            env.set(&g, &name, x.clone()).unwrap();
            counts.slopes.fetch_add(1, Ordering::Relaxed);
            if off.is_nan() || off > bound {
                let what = format!(
                    "d loss / d {name}[{i}]: {exact:e} vs {numeric:e} by differences (bound {bound:.1e})"
                );
                return fail("gradient", what);
            }
        }
    }
    Ok(())
}

/// The graph that `build` runs, its kernels and its memory.
fn compile(g: &Graph, build: Build) -> Result<(Graph, KernelProgram, Layout), Failure> {
    let plan = |e: FitError| match e {
        FitError::Internal(m) => Failure {
            kind: "plan",
            detail: m,
        },
        e => Failure {
            kind: "schedule",
            detail: e.to_string(),
        },
    };
    match build {
        Build::Plain => match schedule(g) {
            Ok(p) => {
                let layout = Layout::no_reuse(&p);
                match frugl_plan::verify(&p, &layout) {
                    Ok(()) => Ok((g.clone(), p, layout)),
                    Err(e) => fail("verify", e.0),
                }
            }
            Err(e) => fail("schedule", e),
        },
        Build::Planned(target) => {
            let (p, _, plan) = frugl_plan::prepare(g, target).map_err(plan)?;
            Ok((g.clone(), p, plan.layout))
        }
        Build::Fit => {
            let f = frugl_plan::fit(g, None, Allow::default()).map_err(plan)?;
            Ok((f.graph, f.program, f.plan.layout))
        }
        Build::Budget(percent, allow) => {
            let whole = frugl_plan::fit(g, None, allow).map_err(plan)?;
            let budget = whole.total_bytes() * percent / 100;
            let f = match frugl_plan::fit(g, Some(budget), allow) {
                Ok(f) if f.total_bytes() > budget => {
                    let n = f.total_bytes();
                    return fail("budget", format!("a plan of {n} bytes for {budget}"));
                }
                Ok(f) => f,
                Err(FitError::TooBig { best, .. }) => {
                    // The reported plan fits its own size and nothing less does.
                    let n = best.total_bytes();
                    if n <= budget || frugl_plan::fit(g, Some(n), allow).is_err() {
                        return fail("budget", format!("{n} bytes refused, budget {budget}"));
                    }
                    if n > 0 && frugl_plan::fit(g, Some(n - 1), allow).is_ok() {
                        return fail("budget", format!("{n} bytes is not the smallest plan"));
                    }
                    *best
                }
                Err(e) => return Err(plan(e)),
            };
            Ok((f.graph, f.program, f.plan.layout))
        }
    }
}

/// Compiles the C in `dir` with the flags `gemm`, runs it and returns what
/// it writes.
fn run_c(dir: &Path, native: bool, gemm: &[String], seed: u64) -> Result<Vec<u8>, Failure> {
    let mut cc = Command::new(frugl_codegen_c::CC);
    cc.current_dir(dir);
    cc.args([
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pedantic",
        "-O2",
    ]);
    if native {
        // The flags of `frugl train`.
        cc.args(["-ffp-contract=off", "-march=native"]);
        if cfg!(target_arch = "x86_64") {
            cc.arg("-mprefer-vector-width=256");
        }
    }
    cc.args(["m.c", "m_main.c", "-o", "m", "-lm", "-pthread"]);
    let mut run = Command::new(dir.join("m"));
    run.current_dir(dir)
        .args(["-q", "-n", &STEPS.to_string(), "--seed", &seed.to_string()])
        .args(["--dump", "dump.bin"]);
    // The driver takes no empty feed.
    if std::fs::metadata(dir.join("feed.bin")).is_ok_and(|m| m.len() > 0) {
        run.args(["--feed", "feed.bin"]);
    }
    for (kind, cmd) in [("cc", cc.args(gemm)), ("run", &mut run)] {
        let out = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
        if !out.status.success() {
            let text = String::from_utf8_lossy(&out.stderr);
            let text: String = text.chars().take(2000).collect();
            return fail(kind, format!("{}\n{text}", out.status));
        }
    }
    Ok(std::fs::read(dir.join("dump.bin")).unwrap())
}

/// Checks one program. `dir` is a directory of the caller for the C. `how`
/// gets the optimizer and the build.
fn check(p: &Program, dir: &Path, counts: &Counts, how: &mut String) -> Result<(), Failure> {
    // The choices follow from the seed alone, so a program that is cut down
    // is still built the same way.
    let mut rng = Rng::seeded(!p.seed);
    let (mut grad_rng, mut train_rng) = (Rng(rng.next() | 1), Rng(rng.next() | 1));
    if let Err(e) = p.graph.validate() {
        return fail("validate", format!("{e:?}"));
    }
    match text::parse(&text::print(&p.graph)) {
        Ok(g) if g == p.graph => {}
        Ok(_) => return fail("text", "the printed program parses to another one"),
        Err(e) => return fail("text", e),
    }
    let g = if p.trains {
        check_gradient(p, &mut grad_rng, counts)?;
        counts.trained.fetch_add(1, Ordering::Relaxed);
        train(p, &mut train_rng, how)?
    } else {
        p.graph.clone()
    };

    let build = match rng.pick(8) {
        0 => Build::Plain,
        1 => Build::Planned(Target::Cpu),
        // A GPU's GEMM reads an f16 operand as it is. C has no such GEMM.
        2 | 3 if !g.nodes.iter().any(|n| n.ty.dtype == DType::F16) => Build::Planned(Target::Gpu),
        2..=4 => Build::Fit,
        5 | 6 => Build::Budget(30 + 10 * rng.pick(7) as u64, Allow::default()),
        _ => {
            let allow = Allow {
                activations: rng.of(&[None, Some(DType::BF16), Some(DType::F16)]),
                optimizer: rng.of(&[None, Some(DType::I8)]),
            };
            Build::Budget(30, allow)
        }
    };
    let native = rng.one_in(2);
    *how += &format!("{build:?}{}", if native { ", -march=native" } else { "" });
    let (built, kernels, layout) = compile(&g, build)?;
    let expect = interpret(p, &built)?;
    if !matches!(build, Build::Budget(_, a) if a != Allow::default()) {
        let given = interpret(p, &g)?;
        let got: Vec<Vec<f64>> = expect.iter().map(|e| e.1.clone()).collect();
        compare("rewrite", &got, &given, false)?;
    }

    let opts = Options {
        name: "m".into(),
        emit_main: true,
        driver_scalars: Vec::new(),
        split: None,
    };
    let src = match emit(&kernels, &layout, &opts) {
        Ok(s) => s,
        Err(e) => return fail("emit", e),
    };
    for (file, text) in &src.files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let mut feed = Vec::new();
    for step in 0..STEPS {
        for i in &built.inputs {
            push_values(&mut feed, i.ty.dtype, &p.feeds[step][&i.name]);
        }
        for s in &built.scalars {
            push_values(&mut feed, DType::F32, &[scalar(p, &built, &s.name, step)]);
        }
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let portable = ["-DFRUGL_GEMM_PORTABLE".to_string()];
    let dump = run_c(dir, native, &portable, p.seed)?;
    compare("bits", &parse_dump(&kernels, &dump, STEPS), &expect, false)?;

    static BLAS: OnceLock<Option<GemmLib>> = OnceLock::new();
    let products = built
        .nodes
        .iter()
        .any(|n| matches!(n.op, Op::MatMul { .. } | Op::MatMulAdd { .. }));
    if p.exact
        && products
        && let Some(lib) = BLAS.get_or_init(cblas)
        && sums_are_exact(p, &built)
    {
        let dump = run_c(dir, native, &lib.flags(), p.seed)?;
        compare("blas", &parse_dump(&kernels, &dump, STEPS), &expect, true)?;
        counts.blas.fetch_add(1, Ordering::Relaxed);
    }
    counts.programs.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// [`check`], with a panic of the compiler as a failure.
fn check_caught(p: &Program, dir: &Path, counts: &Counts) -> Result<(), Failure> {
    let mut how = String::new();
    let run = AssertUnwindSafe(|| check(p, dir, counts, &mut how));
    let result = catch_unwind(run).unwrap_or_else(|e| {
        let text = (e.downcast_ref::<String>().cloned())
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
        fail("panic", text.unwrap_or_default())
    });
    result.map_err(|f| Failure {
        detail: format!("{} ({how})", f.detail),
        ..f
    })
}

/// Cuts `p` down while it fails in the way `f` says: drops outputs and
/// updates, puts an argument or a constant in the place of a node and drops
/// what nothing reads any more.
fn cut_down(p: &Program, f: Failure, dir: &Path) -> (Program, Failure) {
    let end = Instant::now() + Duration::from_secs(60);
    let (mut p, mut f) = (p.clone(), f);
    let counts = Counts::default();
    let attempt = |p: &mut Program, f: &mut Failure, q: Program| {
        let q = without_unused(&q);
        let smaller = q.graph != p.graph && Instant::now() < end;
        match smaller.then(|| check_caught(&q, dir, &counts)) {
            Some(Err(g)) if g.kind == f.kind => {
                (*p, *f) = (q, g);
                true
            }
            _ => false,
        }
    };
    let first = p.clone();
    attempt(&mut p, &mut f, first);
    loop {
        let size = |p: &Program| {
            let g = &p.graph;
            let leaves = g.params.len() + g.inputs.len();
            (g.nodes.len(), g.outputs.len() + g.updates.len(), leaves)
        };
        let before = size(&p);
        for k in (0..p.graph.updates.len()).rev() {
            let mut q = p.clone();
            q.graph.updates.remove(k);
            attempt(&mut p, &mut f, q);
        }
        for k in (0..p.graph.outputs.len()).rev() {
            if p.graph.outputs[k].name != "loss" && p.graph.outputs.len() > 1 {
                let mut q = p.clone();
                q.graph.outputs.remove(k);
                attempt(&mut p, &mut f, q);
            }
        }
        let mut i = p.graph.nodes.len();
        while i > 0 {
            i = (i - 1).min(p.graph.nodes.len() - 1);
            let n = &p.graph.nodes[i];
            let reads_param = matches!(n.op, Op::Param(_));
            let args = n.args.iter().filter(|a| p.graph.ty(**a) == &n.ty);
            let mut with: Vec<Option<NodeId>> = args.map(|&a| Some(a)).collect();
            let narrow = !matches!(n.ty.dtype, DType::F32 | DType::I32 | DType::Bool);
            if !reads_param && !narrow && !matches!(n.op, Op::Const(_)) {
                with.push(None);
            }
            for by in with {
                let mut q = p.clone();
                match by {
                    Some(a) => {
                        let swap = |x: &mut NodeId| {
                            if x.index() == i {
                                *x = a;
                            }
                        };
                        q.graph
                            .nodes
                            .iter_mut()
                            .flat_map(|n| &mut n.args)
                            .for_each(swap);
                        q.graph.outputs.iter_mut().for_each(|o| swap(&mut o.node));
                        q.graph.updates.iter_mut().for_each(|u| swap(&mut u.value));
                    }
                    None => {
                        q.graph.nodes[i].op = Op::Const(1.0);
                        q.graph.nodes[i].args.clear();
                    }
                }
                if attempt(&mut p, &mut f, q) {
                    break;
                }
            }
        }
        if size(&p) == before {
            return (p, f);
        }
    }
}

/// Checks the programs of `seeds` until `end` on `threads` threads and
/// returns the text of each failure.
fn search(seeds: std::ops::Range<u64>, end: Instant, threads: usize) -> (Vec<String>, Counts) {
    let next = AtomicU64::new(seeds.start);
    let counts = Counts::default();
    let failures = Mutex::new(Vec::new());
    let enough = AtomicBool::new(false);
    let work = || {
        let dir = frugl_codegen_c::new_temp_dir("frugl-differential").unwrap();
        while Instant::now() < end && !enough.load(Ordering::Relaxed) {
            let seed = next.fetch_add(1, Ordering::Relaxed);
            if seed >= seeds.end {
                break;
            }
            let p = generate(seed);
            let Err(f) = check_caught(&p, &dir, &counts) else {
                continue;
            };
            let (small, f) = cut_down(&p, f, &dir);
            let text = format!(
                "seed {seed}: {}: {}\n{}",
                f.kind,
                f.detail,
                text::print(&small.graph)
            );
            eprintln!("{text}");
            let mut all = failures.lock().unwrap();
            all.push(text);
            enough.store(all.len() >= 50, Ordering::Relaxed);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    };
    std::thread::scope(|s| (0..threads).for_each(|_| _ = s.spawn(work)));
    (failures.into_inner().unwrap(), counts)
}

fn report(failures: &[String], c: &Counts) {
    let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
    eprintln!(
        "{} programs passed and {} failed, {} with an optimizer and {} with a CBLAS library. \
         {} gradients compared with differences and {} skipped",
        n(&c.programs),
        failures.len(),
        n(&c.trained),
        n(&c.blas),
        n(&c.slopes),
        n(&c.rough)
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn threads(most: usize) -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(most))
}

/// Random programs of fixed seeds.
#[test]
#[cfg_attr(windows, ignore = "`expf` of Rust and of the C compiler may differ")]
fn random_programs() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let end = Instant::now() + Duration::from_secs(600);
    let (failures, counts) = search(0..60, end, threads(4));
    report(&failures, &counts);
}

/// Random programs for `FRUGL_FUZZ_SECONDS` seconds, or 60.
#[test]
#[ignore = "runs for a given time, see the module docs"]
fn random_programs_for_a_time() {
    assert!(have_cc(), "the search needs `cc`");
    let var = |name: &str, or: u64| match std::env::var(name) {
        Ok(v) => v.parse().unwrap_or_else(|_| panic!("{name} is `{v}`")),
        Err(_) => or,
    };
    let start = var("FRUGL_FUZZ_SEED", 1_000_000);
    let end = start.saturating_add(var("FRUGL_FUZZ_COUNT", u64::MAX));
    let time = Duration::from_secs(var("FRUGL_FUZZ_SECONDS", 60));
    let (failures, counts) = search(start..end, Instant::now() + time, threads(64));
    report(&failures, &counts);
}

/// Checks the programs of [`sums::generate`] for `seeds` until `end`. Prints
/// each program in a few words and how many loops of its C run on threads
/// and in chunks or lanes, to compare two commits.
fn search_sums(seeds: std::ops::Range<u64>, end: Instant) {
    let next = AtomicU64::new(seeds.start);
    let failures = Mutex::new(Vec::new());
    let work = || {
        let dir = frugl_codegen_c::new_temp_dir("frugl-sums").unwrap();
        while Instant::now() < end && failures.lock().unwrap().len() < 50 {
            let seed = next.fetch_add(1, Ordering::Relaxed);
            if seed >= seeds.end {
                break;
            }
            let mut what = String::new();
            let run = AssertUnwindSafe(|| check_sums(seed, &dir, &mut what));
            let result = catch_unwind(run).unwrap_or_else(|e| {
                let text = (e.downcast_ref::<String>().cloned())
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
                fail("panic", text.unwrap_or_default())
            });
            match result {
                Ok(paths) => println!("seed {seed}: {what}: {paths}"),
                Err(f) => {
                    let text = format!("seed {seed}: {what}: {}: {}", f.kind, f.detail);
                    eprintln!("{text}");
                    failures.lock().unwrap().push(text);
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    };
    std::thread::scope(|s| (0..threads(2)).for_each(|_| _ = s.spawn(work)));
    let failures = failures.into_inner().unwrap();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Sums and maxima of one product, of fixed seeds.
#[test]
#[cfg_attr(windows, ignore = "`expf` of Rust and of the C compiler may differ")]
fn mixed_sums() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    search_sums(0..6, Instant::now() + Duration::from_secs(600));
}

/// Sums and maxima of one product for `FRUGL_FUZZ_SECONDS` seconds, or 60.
#[test]
#[ignore = "runs for a given time, see the module docs"]
fn mixed_sums_for_a_time() {
    assert!(have_cc(), "the search needs `cc`");
    let var = |name: &str, or: u64| match std::env::var(name) {
        Ok(v) => v.parse().unwrap_or_else(|_| panic!("{name} is `{v}`")),
        Err(_) => or,
    };
    let start = var("FRUGL_FUZZ_SEED", 1_000_000);
    let end = start.saturating_add(var("FRUGL_FUZZ_COUNT", u64::MAX));
    let time = Duration::from_secs(var("FRUGL_FUZZ_SECONDS", 60));
    search_sums(start..end, Instant::now() + time);
}

/// Compares the C of the program of `seed` with the interpreter for three
/// chunk sizes, on 1 to 4 threads if a loop runs on threads. `what` gets the
/// program in a few words and its build. Returns how many loops take which
/// path.
fn check_sums(seed: u64, dir: &Path, what: &mut String) -> Result<String, Failure> {
    let (p, text) = sums::generate(seed);
    let build = [Build::Plain, Build::Planned(Target::Cpu), Build::Fit][(seed % 3) as usize];
    *what = format!("{text}, {build:?}");
    let (built, kernels, layout) = compile(&p.graph, build)?;
    let expect = interpret(&p, &built)?;
    let opts = Options {
        name: "m".into(),
        emit_main: true,
        driver_scalars: Vec::new(),
        split: None,
    };
    let src = match emit(&kernels, &layout, &opts) {
        Ok(s) => s,
        Err(e) => return fail("emit", e),
    };
    for (file, text) in &src.files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let mut feed = Vec::new();
    for step in &p.feeds {
        for i in &built.inputs {
            push_values(&mut feed, i.ty.dtype, &step[&i.name]);
        }
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let c = &src.files.iter().find(|f| f.0 == "m.c").unwrap().1;
    let lines = |s: &str| c.lines().filter(|l| l.contains(s)).count();
    let on_threads = lines("frugl_parallel(") + lines("_split(");
    let paths = format!(
        "{} kernels, {on_threads} loops on threads, {} in chunks or lanes",
        kernels.kernels.len(),
        lines("[FRUGL_CHUNK];"),
    );
    // The flags of `frugl train` with the chunks of a step.
    let mut step = vec!["-DFRUGL_CHUNK=64", "-ffp-contract=off", "-march=native"];
    if cfg!(target_arch = "x86_64") {
        step.push("-mprefer-vector-width=256");
    }
    for flags in [&["-DFRUGL_CHUNK=1"][..], &["-DFRUGL_CHUNK=16"], &step] {
        let mut cc = Command::new(frugl_codegen_c::CC);
        cc.current_dir(dir);
        cc.args([
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-O2",
        ]);
        cc.args(flags);
        cc.args([
            "-DFRUGL_GEMM_PORTABLE",
            "m.c",
            "m_main.c",
            "-o",
            "m",
            "-lm",
            "-pthread",
        ]);
        for threads in 0..=if on_threads > 0 { 4 } else { 1 } {
            // First the compiler, then the program on each number of threads.
            let mut run = Command::new(dir.join("m"));
            run.current_dir(dir)
                .env("FRUGL_THREADS", threads.to_string())
                .args(["-q", "-n", &STEPS.to_string(), "--seed", &seed.to_string()])
                .args(["--dump", "dump.bin", "--feed", "feed.bin"]);
            let (kind, cmd) = if threads == 0 {
                ("cc", &mut cc)
            } else {
                ("run", &mut run)
            };
            let out = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
            if !out.status.success() {
                let text: String = String::from_utf8_lossy(&out.stderr)
                    .chars()
                    .take(2000)
                    .collect();
                return fail(
                    kind,
                    format!("{flags:?}, {threads} threads: {}\n{text}", out.status),
                );
            }
            if threads == 0 {
                continue;
            }
            let dump = std::fs::read(dir.join("dump.bin")).unwrap();
            let got = parse_dump(&kernels, &dump, STEPS);
            if let Err(f) = compare("bits", &got, &expect, false) {
                return fail(
                    f.kind,
                    format!("{flags:?}, {threads} threads: {}", f.detail),
                );
            }
        }
    }
    Ok(paths)
}
