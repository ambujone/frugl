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
//!   holds without rounding ([`sums_are_exact`]). Every order gives the same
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

#[allow(dead_code)]
#[path = "../support/mod.rs"]
mod support;

mod program;

use frugl_autodiff::{MICRO, Optimizer, StepOptions, build_step, build_template_step_with, grad};
use frugl_codegen_c::{GemmLib, Options, emit};
use frugl_interp::{Env, Tensor, eval_graph, eval_nodes};
use frugl_ir::{DType, Graph, Leaf, NodeId, Op, TensorType, text};
use frugl_plan::{Allow, FitError};
use frugl_sched::{KernelProgram, Layout, Target, schedule};
use program::{Program, STEPS, generate, without_unused};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use support::{Rng, cblas, have_cc, parse_dump, push_values};

/// What went wrong. `kind` says which comparison failed, so that cutting a
/// program down keeps the failure it has.
#[derive(Debug)]
struct Failure {
    kind: &'static str,
    detail: String,
}

fn fail<T>(kind: &'static str, detail: impl ToString) -> Result<T, Failure> {
    Err(Failure {
        kind,
        detail: detail.to_string(),
    })
}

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
            build_template_step_with(&p.graph, "loss", &templates[k], &[], &o)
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

/// The value of a scalar at `step`, counted from 0. With a scalar that
/// counts batches, every second step updates the params.
fn scalar(p: &Program, g: &Graph, name: &str, step: usize) -> f64 {
    let batches = 1 + g.scalars.iter().any(|s| s.name == MICRO) as usize;
    match name {
        "lr" if p.exact => 1.0,
        "lr" => 0.05,
        "t" => (step / batches + 1) as f64,
        MICRO => (step % batches + 1) as f64,
        "run" => (p.seed & 0xFFFFFF) as f64,
        _ => panic!("no value for the scalar `{name}`"),
    }
}

fn bind(p: &Program, g: &Graph, step: usize, env: &mut Env<impl frugl_interp::Float>) {
    for i in &g.inputs {
        let t = Tensor::from_f64(i.ty.shape.clone(), &p.feeds[step][&i.name]);
        env.set(g, &i.name, t).unwrap();
    }
    for s in &g.scalars {
        let v = scalar(p, g, &s.name, step);
        env.set(g, &s.name, Tensor::from_f64([], &[v])).unwrap();
    }
}

/// The interpreter's values of `g`, in the order the C driver writes them.
fn interpret(p: &Program, g: &Graph) -> Result<Vec<(String, Vec<f64>)>, Failure> {
    let mut env = Env::<f32>::new(g, p.seed);
    let mut out = Vec::new();
    let persistent = |env: &Env<f32>, at: usize, out: &mut Vec<(String, Vec<f64>)>| {
        for (q, t) in g.params.iter().zip(&env.params) {
            let Some(t) = t else { continue };
            out.push((format!("{} after step {at}", q.name), t.to_f64()));
        }
        for (s, t) in g.states.iter().zip(&env.states) {
            out.push((format!("{} after step {at}", s.name), t.to_f64()));
        }
    };
    persistent(&env, 0, &mut out);
    for step in 0..STEPS {
        bind(p, g, step, &mut env);
        let outs = match eval_graph(g, &mut env) {
            Ok(o) => o,
            Err(e) => return fail("eval", e),
        };
        for (o, t) in g.outputs.iter().zip(outs) {
            out.push((
                format!("output {} of step {}", o.name, step + 1),
                t.to_f64(),
            ));
        }
        persistent(&env, step + 1, &mut out);
    }
    Ok(out)
}

/// Whether two values are the same f32. With `zeros`, 0 and -0 are too.
fn same(a: f64, b: f64, zeros: bool) -> bool {
    let (a, b) = (a as f32, b as f32);
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) || (zeros && a == b)
}

fn compare(
    kind: &'static str,
    got: &[Vec<f64>],
    expect: &[(String, Vec<f64>)],
    zeros: bool,
) -> Result<(), Failure> {
    assert_eq!(got.len(), expect.len());
    for (c, (what, r)) in got.iter().zip(expect) {
        assert_eq!(c.len(), r.len(), "{what}");
        if let Some(i) = (0..c.len()).find(|&i| !same(c[i], r[i], zeros)) {
            let (c, r) = (c[i] as f32, r[i] as f32);
            let bits = format!("{:#010x} vs {:#010x}", c.to_bits(), r.to_bits());
            return fail(kind, format!("{what}[{i}]: {c:?} vs {r:?} ({bits})"));
        }
    }
    Ok(())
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
            counts.slopes.fetch_add(1, Ordering::Relaxed);
            let off = (exact - numeric).abs();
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

/// Whether f32 holds every product and partial sum of `g` without rounding
/// at every step, whatever the order. The operands of each matmul and sum
/// must be multiples of 1/16 and the sum of the magnitudes, in units of the
/// products, below 2^24. The other nodes must have the same value in f64.
fn sums_are_exact(p: &Program, g: &Graph) -> bool {
    const UNIT: f64 = 16.0;
    let (mut narrow, mut wide) = (Env::<f32>::new(g, p.seed), Env::<f64>::new(g, p.seed));
    for step in 0..STEPS {
        bind(p, g, step, &mut narrow);
        bind(p, g, step, &mut wide);
        let (Ok(a), Ok(b)) = (eval_nodes(g, &narrow), eval_nodes(g, &wide)) else {
            return false;
        };
        for (n, (x, y)) in g.nodes.iter().zip(a.iter().zip(&b)) {
            if x.data.iter().zip(&y.data).any(|(&x, &y)| x as f64 != y) {
                return false;
            }
            let size = |x: NodeId| {
                let whole = |v: &f64| (v * UNIT).fract() == 0.0;
                let v = &b[x.index()].data;
                (v.iter().all(whole)).then(|| v.iter().fold(0.0f64, |m, v| m.max(v.abs())) * UNIT)
            };
            let bound = match n.op {
                Op::MatMul { ta, .. } => {
                    let shape = &g.ty(n.args[0]).shape;
                    let k = shape[shape.len() - if ta { 2 } else { 1 }];
                    // An add may join the product, so its result counts too.
                    size(n.args[0])
                        .zip(size(n.args[1]))
                        .map(|(a, b)| k as f64 * a * b * 2.0)
                }
                Op::Reduce { .. } => size(n.args[0]).map(|a| a * g.ty(n.args[0]).elems() as f64),
                _ => Some(0.0),
            };
            if !bound.is_some_and(|b| b < 16_777_216.0) {
                return false;
            }
        }
        eval_graph(g, &mut narrow).unwrap();
        eval_graph(g, &mut wide).unwrap();
    }
    true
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
                Ok((g.clone(), p, layout))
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
                Ok(f) => f,
                Err(FitError::TooBig { best, .. }) => *best,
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
        .any(|n| matches!(n.op, Op::MatMul { .. }));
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
