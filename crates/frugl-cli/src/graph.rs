//! The commands that work on a graph: `check`, `lower`, `print`, `grad` and `run`.

use crate::help::unknown_option;
use crate::program::{program_dir, warn};
use crate::{kinds, program};
use frugl_autodiff::{Optimizer, build_step};
use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_ir::{Graph, Persistent, text};
use std::path::Path;

/// `frugl check`: whether a program or a graph is right, and with `--like`
/// whether it computes what the model does that it was written after.
pub fn check(path: &str, args: &[String]) -> Result<(), String> {
    if path.ends_with(".gguf") {
        return crate::kept::check(path, args);
    }
    match args {
        [] => {}
        [like, file] if like == "--like" && path.ends_with(".frugl") => {
            let m = program::compile(path)?;
            let same = frugl_train::compare(&m, program_dir(path), Path::new(file))
                .map_err(|e| format!("{path}: {e}"))?;
            println!("{path}: ok: {same}");
            return Ok(());
        }
        [like, ..] if like == "--like" => {
            return Err(
                "--like needs one file, as in `frugl check FILE.frugl --like \
                        original.safetensors`"
                    .into(),
            );
        }
        [a, ..] if a.starts_with('-') => return Err(unknown_option("check", a)),
        [a, ..] => return Err(format!("check takes only one file, got `{a}` too")),
    }
    if !path.ends_with(".frugl") {
        return check_graph(path);
    }
    let (src, m) = program::compile_source(path)?;
    kinds::check_lines(&m, program_dir(path), None, None)?;
    let g = &m.graph;
    // A step that declares the type of its param fits a param only once the
    // stacked params are split, which happens when the step is built, so
    // build it here too.
    if let (Some(t), Some(s)) = (&m.train, &m.step)
        && (!s.at.is_empty() || s.groups.iter().any(|gr| !gr.at.is_empty()))
    {
        let (template, groups) = frugl_train::templates(s);
        let o = frugl_train::step_options(t);
        frugl_autodiff::build_template_step_with(g, "loss", template, &groups, &o)
            .map_err(|e| format!("{path}: cannot build the training step: {e}"))?;
    }
    let elems: u128 = g.params.iter().map(|p| p.ty.elems() as u128).sum();
    match (&m.train, &m.step) {
        (Some(t), step) => {
            println!(
                "{path}: ok: train `{}`: {} params ({elems} values), loss {}, {} nodes, optimizer {}",
                t.name,
                g.params.len(),
                g.ty(g.output("loss").unwrap()),
                g.nodes.len(),
                step.as_ref().map_or("none", |s| &s.optimizer)
            );
            // The params of each `with ... for ...` group, so that the
            // patterns can be checked.
            for (k, gr) in step.iter().flat_map(|s| &s.groups).enumerate() {
                let other = match step.as_ref() {
                    Some(s) if s.optimizer != gr.optimizer => format!(" with {}", gr.optimizer),
                    _ => String::new(),
                };
                println!("  group {}{other}: {}", k + 1, gr.params.join(", "));
            }
            // The params that each `step` block trains, for the same reason.
            let mine = |kept: &[String]| {
                let own = g.params.iter().map(|p| &*p.name);
                own.filter(|p| !t.frozen.iter().chain(kept).any(|k| k == p))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            if !t.when.name.is_empty() {
                let named = step.as_ref().map_or("no optimizer", |s| &s.optimizer);
                println!("  step {}: {named} for {}", t.when.name, mine(&t.kept));
            }
            for p in &m.more {
                match &p.step {
                    Some(s) => {
                        println!(
                            "  step {}: {} for {}",
                            p.when.name,
                            s.optimizer,
                            mine(&p.kept)
                        )
                    }
                    None => println!("  step {}: only updates", p.when.name),
                }
            }
            if !t.frozen.is_empty() {
                let own = g.params.iter().filter(|p| t.frozen.contains(&p.name));
                let values: u128 = own.map(|p| p.ty.elems() as u128).sum();
                println!("  frozen: {values} values in {}", t.frozen.join(", "));
            }
            let budget = match t.budget {
                Some(b) => format!(" and the budget of {}", frugl_plan::fmt_bytes(b)),
                None => String::new(),
            };
            println!("  not checked: the files{budget}. `frugl train` checks before it starts");
            warn(path, &src, &m);
            if let Some(note) = t.unused_data() {
                eprintln!("note: {note}");
            }
        }
        (None, _) => println!("{path}: ok: no train block"),
    }
    Ok(())
}

/// `frugl check` of a `.fgir` graph.
fn check_graph(path: &str) -> Result<(), String> {
    let g = program::load("check", path)?;
    println!(
        "{path}: ok: {} nodes, {} params, {} states, {} inputs, {} scalars, {} outputs, {} updates",
        g.nodes.len(),
        g.params.len(),
        g.states.len(),
        g.inputs.len(),
        g.scalars.len(),
        g.outputs.len(),
        g.updates.len()
    );
    Ok(())
}

/// `frugl lower`: the graph of a program, or of its training step.
pub fn lower(path: &str, args: &[String]) -> Result<(), String> {
    let m = program::compile(path)?;
    if m.train.is_none() {
        return Err(format!("`{path}` has no train block to lower"));
    }
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => print!("{}", text::print(&m.graph)),
        ["--step"] => match &m.step {
            Some(s) => {
                print!("{}", text::print(&s.graph));
                // The step printed is that of one param. Say which steps it
                // leaves out and where to see them.
                let mut notes = Vec::new();
                if !s.at.is_empty() {
                    notes.push(format!(
                        "the step of `{}` sees the whole param. This is its step for one type \
                         of param",
                        s.optimizer
                    ));
                }
                for (k, gr) in s.groups.iter().enumerate() {
                    if gr.optimizer != s.optimizer {
                        notes.push(format!(
                            "group {} uses `{}`, which is not printed: {}",
                            k + 1,
                            gr.optimizer,
                            gr.params.join(", ")
                        ));
                    }
                }
                for note in &notes {
                    eprintln!("note: {note}");
                }
                if !notes.is_empty() {
                    eprintln!("note: `frugl grad {path}` prints the step of every param");
                }
            }
            None => return Err(format!("`{path}` selects no optimizer")),
        },
        _ => return Err("lower takes only --step".into()),
    }
    Ok(())
}

/// `frugl print`: a graph in the form of its text format.
pub fn print(path: &str) -> Result<(), String> {
    print!("{}", text::print(&program::load("print", path)?));
    Ok(())
}

/// `frugl grad`: a graph with its gradients and its optimizer.
pub fn grad(path: &str, args: &[String]) -> Result<(), String> {
    let (part, args) = crate::build::part_of(args)?;
    let frugl = path.ends_with(".frugl");
    let (mut loss, mut opt) = ("loss", None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--loss" => loss = rest.next().ok_or("--loss needs a name")?,
            "--opt" => {
                opt = match rest.next().map(String::as_str) {
                    Some("sgd") => Some(Optimizer::Sgd),
                    Some("adamw") => Some(Optimizer::adamw()),
                    _ => return Err("--opt needs sgd or adamw".into()),
                }
            }
            _ => return Err(unknown_option("grad", a)),
        }
    }
    let step = if frugl {
        if opt.is_some() {
            return Err("a .frugl program uses its own optimizer, --opt is for .fgir".into());
        }
        let m = program::compile(path)?;
        crate::build::tell_parts(path, &m, part.as_deref())?;
        if loss != "loss" {
            return Err("--loss is for .fgir, a program has its `loss` clause".into());
        }
        let weights = Default::default();
        Ok(program::training_step(path, m, weights, part.as_deref())?.0)
    } else {
        build_step(
            &program::load("grad", path)?,
            loss,
            opt.unwrap_or_else(Optimizer::adamw),
        )
        .map(|s| s.graph)
    };
    let step = step.map_err(|e| e.to_string())?;
    print!("{}", text::print(&step));
    Ok(())
}

/// `frugl run`: runs a graph once in the interpreter.
pub fn run(path: &str, args: &[String]) -> Result<(), String> {
    let g = program::load("run", path)?;
    let (mut single, mut seed, mut sets) = (false, 0, Vec::new());
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--f32" => single = true,
            "--f64" => single = false,
            "--seed" => {
                let v = rest.next().ok_or("--seed needs a value")?;
                seed = v.parse().map_err(|_| format!("bad seed `{v}`"))?;
            }
            "--set" => sets.push(parse_set(rest.next().ok_or("--set needs NAME=VALUES")?)?),
            _ => return Err(unknown_option("run", a)),
        }
    }
    if single {
        step::<f32>(&g, seed, &sets)
    } else {
        step::<f64>(&g, seed, &sets)
    }
}

fn parse_set(s: &str) -> Result<(String, Vec<f64>), String> {
    let (name, vals) = s
        .split_once('=')
        .ok_or_else(|| format!("expected NAME=VALUES, got `{s}`"))?;
    let vals = vals
        .split(',')
        .map(|v| {
            v.trim()
                .parse::<f64>()
                .map_err(|_| format!("bad number `{v}` in --set {name}"))
        })
        .collect::<Result<_, _>>()?;
    Ok((name.to_string(), vals))
}

/// An error with the names that `--set` knows.
fn no_leaf(g: &Graph, name: &str) -> String {
    let inputs = g.inputs.iter().map(|i| &i.name);
    let names = inputs.chain(g.scalars.iter().map(|s| &s.name));
    let names: Vec<String> = names.map(|n| format!("--set {n}=...")).collect();
    match names.is_empty() {
        true => format!("no declaration named `{name}`, this graph takes no input"),
        false => format!(
            "no declaration named `{name}`, write {}",
            names.join(" or ")
        ),
    }
}

fn step<F: Float>(g: &Graph, seed: u64, sets: &[(String, Vec<f64>)]) -> Result<(), String> {
    let mut env = Env::<F>::try_new(g, seed).map_err(|e| e.0)?;
    for (name, vals) in sets {
        let leaf = g.lookup(name).ok_or_else(|| no_leaf(g, name))?;
        let ty = g.leaf_type(leaf).unwrap();
        if vals.len() != ty.elems() {
            return Err(format!(
                "`{name}` is {ty} ({} values), got {}",
                ty.elems(),
                vals.len()
            ));
        }
        env.set_f64(g, name, ty.shape, vals).map_err(|e| e.0)?;
    }
    let outs = eval_graph(g, &mut env).map_err(|e| e.0)?;
    for (o, v) in g.outputs.iter().zip(&outs) {
        println!("{} : {} = {}", o.name, g.ty(o.node), fmt_values(v));
    }
    for u in &g.updates {
        let leaf = match u.target {
            Persistent::Param(i) => frugl_ir::Leaf::Param(i),
            Persistent::State(i) => frugl_ir::Leaf::State(i),
        };
        let v = env.get(g, leaf).map_err(|e| e.0)?;
        println!("{} <- {}", g.leaf_name(leaf).unwrap(), fmt_values(&v));
    }
    Ok(())
}

fn fmt_values<F: Float>(t: &Tensor<F>) -> String {
    const MAX: usize = 16;
    let mut s: Vec<String> = t.data.iter().take(MAX).map(|v| format!("{v}")).collect();
    if t.data.len() > MAX {
        s.push(format!("... ({} more)", t.data.len() - MAX));
    }
    if t.shape.is_empty() {
        s.join("")
    } else {
        format!("[{}]", s.join(", "))
    }
}
