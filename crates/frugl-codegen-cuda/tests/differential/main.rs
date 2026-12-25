//! Random programs on the CUDA backend, compiled as C.
//!
//! The programs are those of `frugl-codegen-c`'s differential test. For each
//! seed [`check`] picks an optimizer, a budget, what may be stored in fewer
//! bits, whether matmuls run in f16 and how large one must be for that, and
//! compares the step with the interpreter:
//!
//! - Two builds, with the threads of every kernel in order and in reverse
//!   order, give the same bits. One reads the params after each step as
//!   `frugl train` does and the other as a caller that writes them.
//! - Where f32 holds every sum without rounding, the values are the
//!   interpreter's. Elsewhere a wide tolerance finds values that are plainly
//!   wrong, as in `cuda_vs_interp.rs`.
//! - No two threads touch the same memory without a wait between them
//!   and every load of 16 bytes is aligned (see `races.h`, on Linux).
//!
//! `random_programs` runs fixed seeds. For a longer search run
//!
//! ```sh
//! FRUGL_FUZZ_SECONDS=600 cargo test --release -p frugl-codegen-cuda \
//!     --test differential -- --ignored --nocapture
//! ```
//!
//! `FRUGL_FUZZ_SEED` and `FRUGL_FUZZ_COUNT` pick the seeds. Each failure is
//! cut down to the nodes that it needs.

#[allow(dead_code)]
#[path = "../../../frugl-codegen-c/tests/support/mod.rs"]
mod support;

#[path = "../../../frugl-codegen-c/tests/differential/cut.rs"]
mod cut;

#[path = "../../../frugl-codegen-c/tests/differential/program.rs"]
mod program;

#[allow(dead_code)]
#[path = "../../../frugl-codegen-c/tests/differential/run.rs"]
mod run;

#[path = "../../../frugl-codegen-c/tests/differential/step.rs"]
mod step;

use cut::cut_down;
use frugl_codegen_c::{CC, Options};
use frugl_codegen_cuda::{EMULATE_FLAGS, Widen, emit_with, kernels};
use frugl_ir::{DType, Graph, Op, text};
use frugl_plan::{Allow, FitError};
use frugl_sched::{KernelProgram, Layout, Target};
use program::{Program, STEPS, generate};
use run::{Failure, compare, fail, interpret, interpret_in, scalar, sums_are_exact};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use support::{Rng, have_cc, parse_dump, push_values};

/// What the programs covered.
#[derive(Default)]
struct Counts {
    programs: AtomicU64,
    trained: AtomicU64,
    exact: AtomicU64,
    waiting: AtomicU64,
    halves: AtomicU64,
}

/// What one of the builds of a step is for.
#[derive(Copy, Clone, PartialEq, Debug)]
enum Way {
    InOrder,
    Reverse,
    Races,
}

/// Whether f16 holds every operand of a matmul of `g`, since each is a small
/// multiple of 1/16, so rounding it changes nothing.
fn operands_fit_f16(p: &Program, g: &Graph) -> bool {
    let mut env = frugl_interp::Env::<f32>::new(g, p.seed);
    (0..STEPS).all(|step| {
        run::bind(p, g, step, &mut env);
        let Ok(vals) = frugl_interp::eval_nodes(g, &env) else {
            return false;
        };
        let fits = g.nodes.iter().all(|n| {
            !matches!(n.op, Op::MatMul { .. } | Op::MatMulAdd { .. })
                || n.args[..2]
                    .iter()
                    .all(|a| (vals[a.index()].data.iter()).all(|v| v.abs() * 16.0 < 2048.0))
        });
        frugl_interp::eval_graph(g, &mut env).unwrap();
        fits
    })
}

/// Builds the step in `files` one `way`, runs it and returns its dump.
fn build_and_run(
    dir: &Path,
    files: &[(String, String)],
    way: Way,
    seed: u64,
) -> Result<Vec<u8>, Failure> {
    for (file, text) in files {
        let mut text = text.clone();
        if file == "m_main.c" && way != Way::Reverse {
            let get = "    return m_persistent_data(m, i);";
            assert!(text.contains(get));
            text = text.replace(get, "    return m_persistent_read(m, i);").replace(
                "static const void *get_persistent",
                "const void *m_persistent_read(m_model *model, int i);\nstatic const void *get_persistent",
            );
        }
        if file == "frugl_cuda.h" && way == Way::Races {
            for (from, to) in [
                (
                    "        gridDim.x = (unsigned)(grid); ",
                    "        races_start(#f, (m)->dev); gridDim.x = (unsigned)(grid); ",
                ),
                (
                    "                    f args; ",
                    "                    races_on = 1; f args; races_on = 0; ",
                ),
                // An atomic operation on a GPU.
                (
                    "    *most = top > *most ? top : *most;",
                    "    races_on = 0; *most = top > *most ? top : *most;",
                ),
                (
                    "    frugl_f4 v;\n",
                    "    frugl_f4 v;\n    races_aligned(p);\n",
                ),
                (
                    "    frugl_u4 v;\n",
                    "    frugl_u4 v;\n    races_aligned(p);\n",
                ),
                (
                    "static int frugl_cuda_phase;\n",
                    "static int frugl_cuda_phase;\n#include \"races.h\"\n",
                ),
            ] {
                assert!(text.contains(from), "frugl_cuda.h no longer has `{from}`");
                text = text.replacen(from, to, 1);
            }
        }
        std::fs::write(dir.join(file), text).unwrap();
    }
    std::fs::write(dir.join("races.h"), include_str!("races.h")).unwrap();
    let mut cc = Command::new(CC);
    cc.current_dir(dir).args(EMULATE_FLAGS);
    cc.args(["-DFRUGL_GEMM_PORTABLE", "-ffp-contract=off"]);
    cc.args(match way {
        Way::InOrder => &["-O2"][..],
        Way::Reverse => &["-O1", "-DFRUGL_CUDA_REVERSE"],
        Way::Races => &["-O1", "-fsanitize=thread"],
    });
    cc.args(["-c", "m.cu", "-o", "m.o"]);
    let mut link = Command::new(CC);
    link.current_dir(dir)
        .args(["-O0", "m_main.c", "m.o", "-o", "m", "-lm"]);
    let mut run = Command::new(dir.join("m"));
    run.current_dir(dir)
        .env("MALLOC_PERTURB_", "165")
        .args(["-q", "-n", &STEPS.to_string(), "--seed", &seed.to_string()])
        .args(["--dump", "dump.bin"]);
    // The driver takes no empty feed.
    if std::fs::metadata(dir.join("feed.bin")).is_ok_and(|m| m.len() > 0) {
        run.args(["--feed", "feed.bin"]);
    }
    for (kind, cmd) in [("cc", &mut cc), ("cc", &mut link), ("run", &mut run)] {
        let out = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
        if !out.status.success() {
            let text: String = String::from_utf8_lossy(&out.stderr)
                .chars()
                .take(2000)
                .collect();
            // A weight can grow too large for f16, which stops the step.
            if text.contains("failed with error 3") {
                return Ok(Vec::new());
            }
            let kind = if text.starts_with("race: ") {
                "race"
            } else {
                kind
            };
            let cu = &files.iter().find(|f| f.0 == "m.cu").unwrap().1;
            let kernel: String = (kernels(cu))
                .filter(|k| text.contains(&format!("{},", k.0)))
                .map(|k| k.1)
                .collect();
            return fail(kind, format!("{way:?}: {}\n{text}{kernel}", out.status));
        }
    }
    Ok(std::fs::read(dir.join("dump.bin")).unwrap())
}

/// The step that `rng` picks for `g`: the graph it runs, its kernels, their
/// memory and how it widens.
#[allow(clippy::type_complexity)]
fn compile(
    g: &Graph,
    rng: &mut Rng,
    counts: &Counts,
    how: &mut String,
) -> Result<(Graph, KernelProgram, Layout, Widen), Failure> {
    let (target, widen) = match rng.pick(6) {
        0 | 1 => (Target::Cuda, Widen::F32),
        2 => (Target::Cuda, Widen::F16),
        3 => (Target::Cuda, Widen::F16Step),
        _ => {
            let least = rng.of(&[1, 30, 200]);
            (Target::CudaF16 { least }, Widen::F16From(least))
        }
    };
    let budget = rng.of(&[None, None, Some(0), Some(0), Some(25), Some(60), Some(85)]);
    let allow = match rng.pick(4) {
        0 => Allow {
            activations: rng.of(&[None, Some(DType::BF16), Some(DType::F16)]),
            optimizer: rng.of(&[None, Some(DType::I8)]),
        },
        _ => Allow::default(),
    };
    let plan = |e: FitError| Failure {
        kind: "plan",
        detail: e.to_string(),
    };
    *how += &format!("{target:?}, {widen:?}, budget {budget:?}%, {allow:?}");
    if rng.one_in(5) {
        *how += ", prepared";
        let (p, _, plan) = frugl_plan::prepare(g, target).map_err(plan)?;
        return Ok((g.clone(), p, plan.layout, widen));
    }
    let mut f = frugl_plan::fit_for(g, None, allow, target).map_err(plan)?;
    if let Some(percent) = budget {
        // Between the smallest plan and the one without a budget.
        let most = f.total_bytes();
        let least = match frugl_plan::fit_for(g, Some(1), allow, target) {
            Err(FitError::TooBig { best, .. }) => best.total_bytes(),
            Err(e) => return Err(plan(e)),
            Ok(f) => f.total_bytes(),
        };
        let budget = least + most.saturating_sub(least) * percent / 100;
        f = frugl_plan::fit_for(g, Some(budget), allow, target).map_err(plan)?;
        if f.total_bytes() > budget {
            return fail("budget", format!("{} bytes in {budget}", f.total_bytes()));
        }
    }
    if let Some(h) = &f.hosted {
        counts.waiting.fetch_add(1, Ordering::Relaxed);
        *how += &format!(", {} waiting", h.names.len());
    }
    Ok((f.graph, f.program, f.plan.layout, widen))
}

/// Checks one program in the directory `dir` of the caller. `how` gets the
/// optimizer and the build.
fn check(p: &Program, dir: &Path, counts: &Counts, how: &mut String) -> Result<(), Failure> {
    // The choices follow from the seed alone, so a program that is cut down
    // is still built the same way.
    let mut rng = Rng::seeded(p.seed ^ 0xC0DA);
    let mut train_rng = Rng(rng.next() | 1);
    let g = match p.trains {
        true => match step::train(p, &mut train_rng, how) {
            Ok(g) => g,
            // The search of the C backend looks at what autodiff refuses.
            Err(_) => return Ok(()),
        },
        false => p.graph.clone(),
    };
    let (built, program, layout, widen) = compile(&g, &mut rng, counts, how)?;
    let expect = interpret(p, &built)?;
    let options = Options {
        name: "m".into(),
        emit_main: true,
        driver_scalars: Vec::new(),
        split: None,
    };
    let src = match emit_with(&program, &layout, &options, widen) {
        Ok(s) => s,
        // Not supported yet.
        Err(e) if e.0.contains("picks its B from a table") => return Ok(()),
        Err(e) => return fail("emit", e),
    };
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
    let dump = build_and_run(dir, &src.files, Way::InOrder, p.seed)?;
    if dump.is_empty() {
        return Ok(());
    }
    let got = parse_dump(&program, &dump, STEPS);
    let halves = src.files.iter().any(|f| {
        f.0 == "m.cu"
            && (f.1.contains("_gemm_ha")
                || f.1.contains("_stored_")
                || f.1.contains("_narrow(m_, 1")
                || f.1.contains("_narrow(m_, 2"))
    });
    let exact = p.exact
        && sums_are_exact(p, &built)
        && (!halves || !matches!(widen, Widen::F16From(_)) && operands_fit_f16(p, &built));
    if exact {
        compare("exact", &got, &expect, true)?;
    }
    let tol = if halves { 3e-2 } else { 1e-3 };
    // How far rounding alone takes the values of this program. f16 rounds
    // more than f32.
    let most = if halves { 1e-7 } else { 1e-5 };
    let exactly = interpret_in::<f64>(p, &built)?;
    for ((c, (name, r)), (_, e)) in got.iter().zip(&expect).zip(&exactly) {
        let far = r.iter().zip(e).fold(0f64, |m, (r, e)| m.max((r - e).abs()));
        if far.is_nan() || far > most * r.iter().fold(1e-2f64, |m, v| m.max(v.abs())) {
            // Rounding decides the rest of the program.
            break;
        }
        let top = r.iter().fold(1e-2f64, |m, v| m.max(v.abs()));
        for (i, (c, r)) in c.iter().zip(r).enumerate() {
            if r.is_finite() && (c.is_nan() || (c - r).abs() > tol * top) {
                return fail("far", format!("{name}[{i}]: {c} vs {r}, largest {top}"));
            }
        }
    }
    // races.h finds shared memory by names that the linker of Linux gives.
    let ways = [Way::Reverse, Way::Races];
    let ways = if cfg!(target_os = "linux") {
        &ways[..]
    } else {
        &ways[..1]
    };
    for &way in ways {
        let other = build_and_run(dir, &src.files, way, p.seed)?;
        if other != dump {
            let first: Vec<_> = (expect.iter().map(|e| e.0.clone()))
                .zip(got.clone())
                .collect();
            compare("order", &parse_dump(&program, &other, STEPS), &first, false)?;
        }
    }
    let count = |c: &AtomicU64, one: bool| c.fetch_add(one as u64, Ordering::Relaxed);
    count(&counts.programs, true);
    count(&counts.trained, p.trains);
    count(&counts.exact, exact);
    count(&counts.halves, halves);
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

/// Checks the programs of `seeds` until `end` and fails with the text of each
/// failure.
fn search(seeds: std::ops::Range<u64>, end: Instant) {
    assert!(have_cc(), "the search needs `cc`");
    let next = AtomicU64::new(seeds.start);
    let counts = Counts::default();
    let failures = Mutex::new(Vec::new());
    let work = || {
        let dir = frugl_codegen_c::new_temp_dir("frugl-cuda-differential").unwrap();
        while Instant::now() < end && failures.lock().unwrap().len() < 50 {
            let seed = next.fetch_add(1, Ordering::Relaxed);
            if seed >= seeds.end {
                break;
            }
            let p = generate(seed);
            let Err(f) = check_caught(&p, &dir, &counts) else {
                continue;
            };
            let (small, f) = cut_down(&p, f, |q| check_caught(q, &dir, &Counts::default()));
            let (kind, detail) = (f.kind, f.detail);
            let text = format!(
                "seed {seed}: {kind}: {detail}\n{}",
                text::print(&small.graph)
            );
            eprintln!("{text}");
            failures.lock().unwrap().push(text);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|s| (0..threads).for_each(|_| _ = s.spawn(work)));
    let failures = failures.into_inner().unwrap();
    let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
    eprintln!(
        "{} programs passed and {} failed, {} with an optimizer, {} with exact values, \
         {} with weights in host memory and {} with matmuls in f16",
        n(&counts.programs),
        failures.len(),
        n(&counts.trained),
        n(&counts.exact),
        n(&counts.waiting),
        n(&counts.halves)
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Random programs of fixed seeds.
#[test]
fn random_programs() {
    search(0..24, Instant::now() + Duration::from_secs(600));
}

/// Random programs for `FRUGL_FUZZ_SECONDS` seconds, or 60.
#[test]
#[ignore = "runs for a given time, see the module docs"]
fn random_programs_for_a_time() {
    let var = |name: &str, or: u64| match std::env::var(name) {
        Ok(v) => v.parse().unwrap_or_else(|_| panic!("{name} is `{v}`")),
        Err(_) => or,
    };
    let start = var("FRUGL_FUZZ_SEED", 1_000_000);
    let end = start.saturating_add(var("FRUGL_FUZZ_COUNT", u64::MAX));
    let time = Duration::from_secs(var("FRUGL_FUZZ_SECONDS", 60));
    search(start..end, Instant::now() + time);
}
