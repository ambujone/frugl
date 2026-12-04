use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_ir::{Graph, Persistent, text};
use std::process::ExitCode;

const USAGE: &str = "\
usage:
  frugl check FILE.fgir        parse and validate a graph, print a summary
  frugl print FILE.fgir        print the graph in canonical form
  frugl run FILE.fgir [options]
                               run one step in the interpreter, print outputs
                               and updated values
  frugl build FILE.fgir -o DIR [--name NAME] [--emit-main]
                               compile the step to C99 in DIR: NAME.c, NAME.h
                               and frugl_rt.h, plus NAME_main.c with
                               --emit-main (NAME defaults to the file stem)
options for run:
  --set NAME=V,V,...           bind an input or scalar, or override a param
                               or state (row-major values)
  --f32                        evaluate in f32 (default: f64)
  --seed N                     seed for normal() initializers (default: 0)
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
        "build" => build(path, &load()?, &args[2..]),
        _ => {
            eprint!("{USAGE}");
            Err(format!("unknown command `{cmd}`"))
        }
    }
}

fn build(path: &str, g: &Graph, args: &[String]) -> Result<(), String> {
    let stem = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let mut opts = frugl_codegen_c::Options {
        name: frugl_codegen_c::c_ident(stem),
        emit_main: false,
    };
    let mut out = None;
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "-o" => out = Some(rest.next().ok_or("-o needs a directory")?),
            "--name" => opts.name = rest.next().ok_or("--name needs a value")?.clone(),
            "--emit-main" => opts.emit_main = true,
            _ => return Err(format!("unknown option `{a}`")),
        }
    }
    let out = out.ok_or("build needs -o DIR")?;
    let prog = frugl_sched::schedule(g).map_err(|e| format!("{path}: {e}"))?;
    let layout = frugl_sched::Layout::no_reuse(&prog);
    let src = frugl_codegen_c::emit(&prog, &layout, &opts).map_err(|e| e.0)?;
    std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
    for (file, text) in &src.files {
        let p = std::path::Path::new(out).join(file);
        std::fs::write(&p, text).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    println!(
        "{out}: {} kernels, persistent {} bytes, transient {} bytes",
        prog.kernels.len(),
        layout.persistent_bytes,
        layout.transient_bytes
    );
    if opts.emit_main {
        let n = &opts.name;
        let blas = if cfg!(target_os = "macos") {
            " -framework Accelerate"
        } else {
            ""
        };
        println!("build: cc -std=c99 -O2 {n}.c {n}_main.c -o {n} -lm{blas}");
    }
    Ok(())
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
