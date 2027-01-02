//! `frugl build`: a training step or a graph as C.

use crate::help::unknown_option;
use crate::options::parse_budget;
use crate::plan::noting_slow_plan;
use crate::program::{step_weights, training_step};
use crate::{chip, file_error, library, program, web};
use frugl_codegen_c::{CC, DriverScalar, GemmLib};
use frugl_ir::Graph;
use frugl_train::{Device, check_drawn};
use std::path::Path;

/// `frugl build`: writes the C of a training step or of a graph.
pub fn command(path: &str, args: &[String]) -> Result<(), String> {
    if web::asked(args) {
        let target = args.iter().skip_while(|a| *a != "--target").nth(1);
        let c = target.is_some_and(|t| t == "c");
        if !path.ends_with(".frugl") {
            let target = target.map_or("web", |t| t);
            return Err(format!(
                "--target {target} needs a .frugl program, got `{path}`"
            ));
        }
        let (src, m) = program::compile_source(path)?;
        if c {
            return chip::command(path, &src, &m, args);
        }
        return web::command(path, &src, &m, args);
    }
    if library::asked(args) {
        return library::command(path, args);
    }
    if !path.ends_with(".frugl") {
        let g = program::forward("build", path)?;
        check_drawn(&g).map_err(|e| format!("{path}: {e}"))?;
        return build(path, &g, None, &[], Vec::new(), args);
    }
    let m = program::compile(path)?;
    let weights = step_weights(None, &m, Device::Cpu);
    let (part, args) = part_of(args)?;
    let args = &args[..];
    let (g, t, s) = training_step(path, m.clone(), weights, part.as_deref())?;
    tell_parts(path, &m, part.as_deref())?;
    // Whoever calls the C gives it the weights of a file. It draws others itself,
    // and its own driver draws all.
    let driver = args.iter().any(|a| a == "--emit-main");
    if t.checkpoint.is_none() || driver {
        check_drawn(&g).map_err(|e| format!("{path}: {e}"))?;
    }
    // The driver counts the steps in the optimizer's step number,
    // gives dropout the seed of the run and gives the other scalars
    // the train block's values.
    let step = (s.graph.scalars[0].name.clone(), DriverScalar::Step);
    let seed = (frugl_ir::dropout::SEED.to_string(), DriverScalar::Seed);
    let values = s
        .values
        .iter()
        .map(|(n, v)| (n.clone(), DriverScalar::Value(*v)));
    let scalars = [step, seed].into_iter().chain(values).collect();
    if driver && !m.one_graph() {
        return Err(format!(
            "{path}: --emit-main runs one graph in each step and this program has more. Build each \
             one with --part and run them in this order from your own code"
        ));
    }
    if t.accumulate > 1 && driver {
        return Err(format!(
            "{path}: --emit-main does not support `accumulate` yet: its driver runs \
             one batch for each step. Build without it and set the scalar `{}` \
             to the number of the batch, from 1 to {}",
            frugl_autodiff::MICRO,
            t.accumulate
        ));
    }
    build(path, &g, t.budget, &t.allow, scalars, args)
}

/// The further graph of the step that `--part` names and the other arguments.
pub fn part_of(args: &[String]) -> Result<(Option<String>, Vec<String>), String> {
    let mut args = args.to_vec();
    let Some(i) = args.iter().position(|a| a == "--part") else {
        return Ok((None, args));
    };
    if i + 1 == args.len() {
        return Err("--part needs a name, such as `critic` for `step critic { }`".into());
    }
    let name = args.remove(i + 1);
    args.remove(i);
    Ok((Some(name), args))
}

/// The names of the graphs of a training step of `m` after the first one.
fn other_parts(m: &frugl_front::Module) -> Result<Vec<String>, String> {
    if m.one_graph() {
        return Ok(Vec::new());
    }
    let (_, parts) = frugl_train::graphs(m, frugl_train::Weights::F32)?;
    Ok(parts.into_iter().map(|p| p.name).collect())
}

/// Says which graphs a training step of `m` has beside the one that is shown.
pub fn tell_parts(path: &str, m: &frugl_front::Module, part: Option<&str>) -> Result<(), String> {
    let all = other_parts(m)?;
    if part.is_none() && !all.is_empty() {
        eprintln!(
            "note: this is the first graph of a step of {path}. Those after it: {}. `--part NAME` \
             gives one of them",
            all.join(", ")
        );
    }
    Ok(())
}

/// Compiles step `g` to C. `budget` and `allow` are the program's, which
/// `--budget` overrides, and `scalars` the driver's scalar values.
fn build(
    path: &str,
    g: &Graph,
    budget: Option<u64>,
    allow: &[(frugl_ir::DType, String)],
    scalars: Vec<(String, DriverScalar)>,
    args: &[String],
) -> Result<(), String> {
    let stem = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let mut opts = frugl_codegen_c::Options {
        name: frugl_codegen_c::c_ident(stem),
        emit_main: false,
        driver_scalars: scalars,
        split: None,
    };
    let (mut out, mut no_reuse, mut given) = (None, false, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "-o" => out = Some(rest.next().ok_or("-o needs a directory")?),
            "--budget" => given = Some(parse_budget(a, rest.next())?),
            "--name" => opts.name = rest.next().ok_or("--name needs a value")?.clone(),
            "--emit-main" => opts.emit_main = true,
            "--no-reuse" => no_reuse = true,
            _ => return Err(unknown_option("build", a)),
        }
    }
    let out = out.ok_or("build needs -o DIR")?;
    if no_reuse && given.flatten().is_some() {
        return Err("--no-reuse and --budget do not go together".into());
    }
    let (prog, layout) = if no_reuse {
        let prog = frugl_sched::schedule(g).map_err(|e| format!("{path}: {e}"))?;
        let layout = frugl_sched::Layout::no_reuse(&prog);
        (prog, layout)
    } else {
        let budget = given.unwrap_or(budget);
        let (allow, notes) = frugl_plan::Allow::of(allow);
        for n in notes {
            println!("{n}");
        }
        let fit = noting_slow_plan(budget, || frugl_plan::fit(g, budget, allow))
            .map_err(|e| format!("{path}: {e}"))?;
        if let Some(d) = fit.describe() {
            println!("{d}");
        }
        (fit.program, fit.plan.layout)
    };
    let src = frugl_codegen_c::emit(&prog, &layout, &opts).map_err(|e| e.0)?;
    std::fs::create_dir_all(out).map_err(|e| file_error(Path::new(out), &e))?;
    for (file, text) in &src.files {
        let p = Path::new(out).join(file);
        (frugl_train::create(&p))
            .and_then(|mut f| std::io::Write::write_all(&mut f, text.as_bytes()))
            .map_err(|e| file_error(&p, &e))?;
    }
    println!(
        "{out}: {} kernels, persistent {} bytes, transient {} bytes",
        frugl_codegen_c::merge_elementwise(&prog, &layout)
            .kernels
            .len(),
        layout.persistent_bytes,
        layout.transient_bytes
    );
    if opts.emit_main {
        let n = &opts.name;
        let gemm = GemmLib::from_env()?.flags().join(" ");
        let fast = frugl_codegen_c::LOOP_FLAGS.join(" ");
        println!(
            "build: {CC} -std=c99 -O2 -ffp-contract=off {fast} {n}.c {n}_main.c -o {n} -lm -pthread {gemm}"
        );
    }
    Ok(())
}
