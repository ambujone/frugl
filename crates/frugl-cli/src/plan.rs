//! `frugl plan` and the fitting of a step in a budget, which `train` and `build` do too.

use crate::help::unknown_option;
use crate::options::{MATMUL_NEEDS_CUDA, count, parse_budget, parse_matmul, parse_weights};
use crate::program::{program_dir, step_weights, training_step};
use crate::{kinds, program};
use frugl_front::Module;
use frugl_train::Device;
use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;

/// `frugl plan`: the memory plan of a training step or of sampling.
pub fn command(path: &str, args: &[String]) -> Result<(), String> {
    let frugl = path.ends_with(".frugl");
    let (mut budget, mut sample, mut weights, mut rows) = (None, false, None, None);
    let (mut device, mut matmul) = (None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--budget" => budget = Some(parse_budget(rest.next())?),
            "--matmul" => matmul = Some(parse_matmul(rest.next())?),
            "--sample" => sample = true,
            "--weights" => weights = Some(parse_weights(rest.next())?),
            "--rows" => rows = Some(count(a, rest.next())?),
            "--backend" => {
                device = match rest.next().map(String::as_str) {
                    Some("c") => Some(Device::Cpu),
                    Some("metal") => Some(Device::Metal),
                    Some("cuda") => Some(Device::Cuda),
                    _ => return Err("--backend needs c, metal or cuda".into()),
                }
            }
            _ => return Err(unknown_option("plan", a)),
        }
    }
    let given = [
        ("--weights", weights.is_some()),
        ("--rows", rows.is_some()),
        ("--backend", device.is_some()),
    ];
    for (flag, given) in given {
        if given && !frugl {
            return Err(format!("{flag} needs a .frugl program, got `{path}`"));
        }
    }
    if sample && rows.is_some() {
        return Err("--rows plans sampling in the training step's memory, \
                    so it does not go with --sample"
            .into());
    }
    if sample && device.is_some() {
        return Err("--backend plans the training step, so it does not go with --sample".into());
    }
    let device = device.unwrap_or(Device::Cpu);
    if matmul.is_some() && device != Device::Cuda {
        return Err(MATMUL_NEEDS_CUDA.into());
    }
    if rows.is_some() && device == Device::Cuda {
        return Err("--rows does not go with --backend cuda yet".into());
    }
    if sample {
        if !frugl {
            return Err(format!("--sample needs a .frugl program, got `{path}`"));
        }
        // The train block's budget is for the training step.
        let budget = budget.flatten();
        let m = program::program(path)?.1;
        kinds::check_lines(&m, program_dir(path), None, None)?;
        let weights = weights.unwrap_or_else(|| frugl_train::Weights::of(&m));
        let p = frugl_train::plan_sampling(&m, frugl_sched::Target::Cpu, weights)
            .map_err(|e| format!("{path}: {e}"))?;
        let text = p.text(budget).map_err(|e| format!("{path}: {e}"))?;
        print!("{path}: {text}");
        return Ok(());
    }
    let weights = |m: &Module| step_weights(weights, m, device);
    let (g, own, allow, at) = if frugl {
        let (src, m) = program::compile_source(path)?;
        let at = budget_place(path, &src, &m);
        kinds::check_lines(&m, program_dir(path), None, None)?;
        let weights = weights(&m);
        let (g, t, s) = training_step(path, m, weights)?;
        println!("{path}: training step with {}", s.optimizer);
        (g, t.budget, t.allow, at)
    } else {
        (
            program::load("plan", path)?,
            None,
            Vec::new(),
            path.to_string(),
        )
    };
    let at = if budget.is_some() { path } else { &at };
    let budget = budget.unwrap_or(own);
    let (allow, notes) = frugl_plan::Allow::of(&allow);
    for n in notes {
        println!("{n}");
    }
    // On a CUDA GPU the budget also holds for the memory that the
    // step takes outside the arena, as for frugl train.
    let outside = match device {
        Device::Cuda => {
            let m = program::compile(path)?;
            frugl_train::Trainer::for_plan(&m, weights(&m))
                .and_then(|mut t| {
                    t.f16_matmuls = matmul == Some(true);
                    t.cuda_outside()
                })
                .map_err(|e| format!("{path}: {e}"))?
        }
        _ => 0,
    };
    let fit = fit_outside(at, budget, outside, |arena| {
        frugl_plan::fit_for(&g, arena, allow, device.step_target(matmul == Some(true)))
    })?;
    print!(
        "{}",
        fit.plan_text(budget.map(|b| b.saturating_sub(outside)))
    );
    if device == Device::Cuda {
        println!("{}", on_cuda(fit.total_bytes(), outside));
    }
    if let Some(rows) = rows {
        let m = program::compile(path)?;
        let p = frugl_train::Trainer::for_plan(&m, weights(&m))
            .and_then(|t| t.plan_rows(&fit, rows))
            .map_err(|e| format!("{path}: {e}"))?;
        let total = p.total_bytes();
        println!(
            "sampling {rows} rows at once: {} for their caches and working memory, {} in all",
            frugl_plan::fmt_bytes(p.rows_bytes),
            frugl_plan::fmt_bytes(total)
        );
        if let Some(b) = budget
            && total > b
        {
            return Err(format!(
                "{path}: sampling {rows} rows at once does not fit in {}: over by {}",
                frugl_plan::fmt_bytes(b),
                frugl_plan::fmt_bytes(total - b)
            ));
        }
    }
    Ok(())
}

/// Runs `plan`, which fits a step in `budget`. If the search is still
/// running after 2 seconds, this says so on stderr.
pub fn noting_slow_plan<T>(budget: Option<u64>, plan: impl FnOnce() -> T) -> T {
    let Some(b) = budget else {
        return plan();
    };
    let (done, wait) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|s| {
        s.spawn(move || {
            if let Err(RecvTimeoutError::Timeout) = wait.recv_timeout(Duration::from_secs(2)) {
                eprintln!(
                    "searching for a plan that fits {}...",
                    frugl_plan::fmt_bytes(b)
                );
            }
        });
        let r = plan();
        drop(done);
        r
    })
}

/// The place of the `budget` clause of program `m` at `path`, as
/// `path:line:column`, or `path` if it has none.
pub fn budget_place(path: &str, src: &str, m: &Module) -> String {
    m.budget_at.map_or(path.to_string(), |at| {
        let (line, col) = frugl_front::line_col(src, at.lo as usize);
        format!("{path}:{line}:{col}")
    })
}

/// Runs `fit`, which fits a training step in the budget it gets: `budget`
/// less the `outside` bytes that the step takes outside its arena. An error
/// starts with `path`, the place it is about.
pub fn fit_outside<E: std::fmt::Display>(
    path: &str,
    budget: Option<u64>,
    outside: u64,
    fit: impl FnOnce(Option<u64>) -> Result<frugl_plan::Fit, E>,
) -> Result<frugl_plan::Fit, String> {
    let arena = budget.map(|b| b.saturating_sub(outside));
    noting_slow_plan(budget, || fit(arena)).map_err(|e| match budget {
        Some(b) if outside > 0 => format!(
            "{path}: {e}\n  {} of the budget of {} is for matmuls outside the arena",
            frugl_plan::fmt_bytes(outside),
            frugl_plan::fmt_bytes(b)
        ),
        _ => format!("{path}: {e}"),
    })
}

/// What a CUDA step with an arena of `arena` bytes takes on the GPU in
/// all: the arena, the `outside` bytes where its matmuls widen weights
/// and what CUDA keeps for itself, which no budget counts.
pub fn on_cuda(arena: u64, outside: u64) -> String {
    let own = frugl_train::CUDA_RESERVED;
    let parts = match outside {
        0 => String::new(),
        n => format!(
            "{} for matmuls outside the arena and ",
            frugl_plan::fmt_bytes(n)
        ),
    };
    format!(
        "on a CUDA GPU {} in all, with {parts}{} for CUDA itself",
        frugl_plan::fmt_bytes(arena + outside + own),
        frugl_plan::fmt_bytes(own)
    )
}
