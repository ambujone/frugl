//! `frugl build STEP.fgir --library`: a step as a library for a program that
//! has its own tensors, such as the Python package in `python/frugl`.

use crate::help::unknown_option;
use crate::options::parse_budget;
use crate::plan::noting_slow_plan;
use crate::program;
use frugl_plan::{Allow, FitError};
use frugl_train::json::quote;
use frugl_train::{build_bound, default_cache};

/// Whether the options of `frugl build` ask for a library.
pub fn asked(args: &[String]) -> bool {
    args.iter().any(|a| a == "--library")
}

/// Plans and compiles the graph at `path` and prints one line of JSON: where
/// the library is and what it needs. If no plan fits the budget, the line has
/// only the bytes of the smallest one.
pub fn command(path: &str, args: &[String]) -> Result<(), String> {
    let (mut late, mut budget, mut caller) = (Vec::new(), None, false);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--library" => {}
            "--late" => late.push(rest.next().ok_or("--late needs a name")?.clone()),
            "--budget" => budget = parse_budget(a, rest.next())?,
            "--caller" => caller = true,
            _ => return Err(unknown_option("build", a)),
        }
    }
    let g = program::load("build", path)?;
    let cache = default_cache()
        .ok_or("no folder for the compiled step: set HOME or XDG_CACHE_HOME to one")?;
    let fit = noting_slow_plan(budget, || frugl_plan::fit(&g, budget, Allow::default()));
    let fit = match fit {
        Ok(fit) => fit,
        Err(FitError::TooBig { best, .. }) => {
            println!("{{\"smallest\": {}}}", best.total_bytes());
            return Ok(());
        }
        Err(e) => return Err(format!("{path}: {e}")),
    };
    let layout = &fit.plan.layout;
    let b = build_bound(&fit.program, layout, &late, caller, &cache)?;
    println!(
        "{{\"library\": {}, \"arena\": {}, \"total\": {}, \"without_budget\": {}, \
         \"more_work\": {:.4}, \"again\": [{}]}}",
        quote(&b.path.to_string_lossy()),
        b.arena_bytes,
        fit.total_bytes(),
        fit.base_bytes,
        fit.flops as f64 / fit.base_flops.max(1) as f64 - 1.0,
        b.again
            .iter()
            .map(|n| quote(n))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(())
}
