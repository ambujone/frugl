use frugl_autodiff::{Optimizer, build_step};
use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_ir::{Graph, Persistent, text};
use std::process::ExitCode;

const USAGE: &str = "\
usage:
  frugl check FILE.fgir        parse and validate a graph, print a summary
  frugl print FILE.fgir        print the graph in canonical form
  frugl grad FILE.fgir [options]
                               derive the training step (backward pass and
                               optimizer update) and print it
  frugl run FILE.fgir [options]
                               run one step in the interpreter, print outputs
                               and updated values
options for run:
  --set NAME=V,V,...           bind an input or scalar, or override a param
                               or state (row-major values)
  --f32                        evaluate in f32 (default: f64)
  --seed N                     seed for normal() initializers (default: 0)
options for grad:
  --loss NAME                  the scalar output to minimize (default: loss)
  --opt sgd|adamw              the optimizer (default: adamw)
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let (cmd, path) = match args {
        [c, p, ..] => (c.as_str(), p.as_str()),
        _ => {
            eprint!("{USAGE}");
            return Err("missing command or file".into());
        }
    };
    let load = || -> Result<Graph, String> {
        let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        text::parse(&src).map_err(|e| format!("{path}:{e}"))
    };
    match cmd {
        "check" => {
            let g = load()?;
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
        "print" => {
            print!("{}", text::print(&load()?));
            Ok(())
        }
        "grad" => {
            let (mut loss, mut opt) = ("loss", Optimizer::adamw());
            let mut rest = args[2..].iter();
            while let Some(a) = rest.next() {
                match a.as_str() {
                    "--loss" => loss = rest.next().ok_or("--loss needs a name")?,
                    "--opt" => {
                        opt = match rest.next().map(String::as_str) {
                            Some("sgd") => Optimizer::Sgd,
                            Some("adamw") => Optimizer::adamw(),
                            _ => return Err("--opt needs sgd or adamw".into()),
                        }
                    }
                    _ => return Err(format!("unknown option `{a}`")),
                }
            }
            let step = build_step(&load()?, loss, opt).map_err(|e| e.to_string())?;
            print!("{}", text::print(&step.graph));
            Ok(())
        }
        "run" => {
            let g = load()?;
            let mut opts = RunOpts {
                f32: false,
                seed: 0,
                sets: Vec::new(),
            };
            let mut rest = args[2..].iter();
            while let Some(a) = rest.next() {
                match a.as_str() {
                    "--f32" => opts.f32 = true,
                    "--f64" => opts.f32 = false,
                    "--seed" => {
                        let v = rest.next().ok_or("--seed needs a value")?;
                        opts.seed = v.parse().map_err(|_| format!("bad seed `{v}`"))?;
                    }
                    "--set" => opts
                        .sets
                        .push(parse_set(rest.next().ok_or("--set needs NAME=VALUES")?)?),
                    _ => return Err(format!("unknown option `{a}`")),
                }
            }
            if opts.f32 {
                step::<f32>(&g, &opts)
            } else {
                step::<f64>(&g, &opts)
            }
        }
        _ => {
            eprint!("{USAGE}");
            Err(format!("unknown command `{cmd}`"))
        }
    }
}

struct RunOpts {
    f32: bool,
    seed: u64,
    sets: Vec<(String, Vec<f64>)>,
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

fn step<F: Float>(g: &Graph, opts: &RunOpts) -> Result<(), String> {
    let mut env = Env::<F>::new(g, opts.seed);
    for (name, vals) in &opts.sets {
        let leaf = g
            .lookup(name)
            .ok_or_else(|| format!("no declaration named `{name}`"))?;
        let ty = g.leaf_type(leaf).unwrap();
        if vals.len() != ty.elems() {
            return Err(format!(
                "`{name}` is {ty} ({} values), got {}",
                ty.elems(),
                vals.len()
            ));
        }
        env.set(g, name, Tensor::from_f64(ty.shape, vals))
            .map_err(|e| e.0)?;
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
