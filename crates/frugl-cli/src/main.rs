use frugl_autodiff::{Optimizer, build_step, build_template_step};
use frugl_front::Module;
use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_ir::{Graph, Persistent, text};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

const USAGE: &str = "\
usage:
  frugl check FILE             check a .frugl program or a .fgir graph,
                               print a summary
  frugl lower FILE.frugl [--step]
                               print the forward graph of a .frugl program
                               as .fgir, or with --step its optimizer step
  frugl print FILE.fgir        print the graph in canonical form
  frugl grad FILE [options]    derive the training step (backward pass and
                               optimizer update) and print it. A .frugl
                               program uses its own optimizer
  frugl run FILE [options]     run one step of a graph, or of a program's
                               forward graph, in the interpreter, print
                               outputs and updated values
  frugl plan FILE              plan the memory of a step graph, or of a
                               program's training step, print the arena
                               sizes and what is live at the peak, and check
                               the program's budget
  frugl build FILE.fgir -o DIR [--name NAME] [--emit-main] [--no-reuse]
                               compile the step to C99 in DIR: NAME.c, NAME.h
                               and frugl_rt.h, plus NAME_main.c with
                               --emit-main (NAME defaults to the file stem),
                               with planned memory and in-place updates
                               unless --no-reuse
  frugl train FILE.frugl [options]
                               train a program on its text data in the
                               interpreter or with the generated C step,
                               print the loss
options for run:
  --set NAME=V,V,...           bind an input or scalar, or override a param
                               or state (row-major values)
  --f32                        evaluate in f32 (default: f64)
  --seed N                     seed for normal() initializers (default: 0)
options for grad:
  --loss NAME                  the scalar output to minimize (default: loss)
  --opt sgd|adamw              the optimizer of a .fgir graph (default: adamw)
options for train:
  --steps N                    number of steps (default: the train block's)
  --seed N                     seed for initializers and batches (default: 0)
  --data FILE                  train on this text file instead of the first
                               data source
  --f32                        evaluate in f32 (default: f64)
  --backend interp|c           run the step in the interpreter (default) or
                               compile it to C with `cc` and run that (f32).
                               Compiled steps are kept in ~/.cache/frugl
  --portable-gemm              with --backend c, use the portable GEMM
                               instead of Accelerate on macOS
  --warmup N                   also report the time of the steps after the
                               first N
  --sample N                   then greedily decode N characters
  --prompt TEXT                prompt for --sample (default: the first
                               character of the training text)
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
    let source = || std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"));
    let compile = || -> Result<Module, String> {
        let src = source()?;
        frugl_front::compile(&src).map_err(|errs| {
            eprint!("{}", frugl_front::render_all(&errs, path, &src));
            let s = if errs.len() == 1 { "" } else { "s" };
            format!("could not compile `{path}` ({} error{s})", errs.len())
        })
    };
    let frugl = path.ends_with(".frugl");
    let load = || -> Result<Graph, String> {
        if frugl {
            return Ok(compile()?.graph);
        }
        text::parse(&source()?).map_err(|e| format!("{path}:{e}"))
    };
    match cmd {
        "check" if frugl => {
            let m = compile()?;
            let g = &m.graph;
            let elems: usize = g.params.iter().map(|p| p.ty.elems()).sum();
            match (&m.train, &m.step) {
                (Some(t), step) => println!(
                    "{path}: ok: train `{}`: {} params ({elems} values), loss {}, {} nodes, optimizer {}",
                    t.name,
                    g.params.len(),
                    g.ty(g.output("loss").unwrap()),
                    g.nodes.len(),
                    step.as_ref().map_or("none", |s| &s.optimizer)
                ),
                (None, _) => println!("{path}: ok: no train block"),
            }
            Ok(())
        }
        "lower" => {
            let m = compile()?;
            if m.train.is_none() {
                return Err(format!("`{path}` has no train block to lower"));
            }
            match args[2..].iter().map(String::as_str).collect::<Vec<_>>()[..] {
                [] => print!("{}", text::print(&m.graph)),
                ["--step"] => match &m.step {
                    Some(s) => print!("{}", text::print(&s.graph)),
                    None => return Err(format!("`{path}` selects no optimizer")),
                },
                _ => return Err("lower takes only --step".into()),
            }
            Ok(())
        }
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
            let (mut loss, mut opt) = ("loss", None);
            let mut rest = args[2..].iter();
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
                    _ => return Err(format!("unknown option `{a}`")),
                }
            }
            let step = if frugl {
                if opt.is_some() {
                    return Err(
                        "a .frugl program uses its own optimizer, --opt is for .fgir".into(),
                    );
                }
                let m = compile()?;
                let s = m
                    .step
                    .ok_or_else(|| format!("`{path}` selects no optimizer"))?;
                build_template_step(&m.graph, loss, &s.graph)
            } else {
                build_step(&load()?, loss, opt.unwrap_or_else(Optimizer::adamw))
            };
            let step = step.map_err(|e| e.to_string())?;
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
        "plan" => {
            if args.len() > 2 {
                return Err("plan takes no options".into());
            }
            let (g, budget) = if frugl {
                let m = compile()?;
                if m.train.is_none() {
                    return Err(format!("`{path}` has no train block to plan"));
                }
                let s = m
                    .step
                    .ok_or_else(|| format!("`{path}` selects no optimizer"))?;
                let step = build_template_step(&m.graph, "loss", &s.graph)
                    .map_err(|e| format!("{path}: {e}"))?;
                println!("{path}: training step with {}", s.optimizer);
                (step.graph, m.train.and_then(|t| t.budget))
            } else {
                (load()?, None)
            };
            let mut prog = frugl_sched::schedule(&g).map_err(|e| format!("{path}: {e}"))?;
            let in_place = frugl_plan::update_in_place(&mut prog);
            let plan = planned(&prog)?;
            println!("updates in place: {} of {}", in_place.done, in_place.total);
            let report = frugl_plan::Report::new(&prog, &plan);
            let fit = budget.map(|b| report.check_budget(b, 10)).transpose()?;
            print!("{}", report.summary(5));
            println!("{}", fit.as_deref().unwrap_or("no budget"));
            Ok(())
        }
        "build" => build(path, &load()?, &args[2..]),
        "train" if frugl => train(path, &compile()?, &args[2..]),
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
    let (mut out, mut no_reuse) = (None, false);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "-o" => out = Some(rest.next().ok_or("-o needs a directory")?),
            "--name" => opts.name = rest.next().ok_or("--name needs a value")?.clone(),
            "--emit-main" => opts.emit_main = true,
            "--no-reuse" => no_reuse = true,
            _ => return Err(format!("unknown option `{a}`")),
        }
    }
    let out = out.ok_or("build needs -o DIR")?;
    let mut prog = frugl_sched::schedule(g).map_err(|e| format!("{path}: {e}"))?;
    let layout = if no_reuse {
        frugl_sched::Layout::no_reuse(&prog)
    } else {
        frugl_plan::update_in_place(&mut prog);
        planned(&prog)?.layout
    };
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

fn train(path: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut steps = m.train.as_ref().and_then(|t| t.steps);
    let (mut seed, mut warmup, mut data, mut sample, mut prompt) = (0, 0, None, 0, None);
    let (mut f32, mut f64, mut c, mut portable) = (false, false, false, false);
    let mut rest = args.iter();
    let num = |name: &str, v: Option<&String>| -> Result<u64, String> {
        let v = v.ok_or_else(|| format!("{name} needs a value"))?;
        v.parse().map_err(|_| format!("bad {name} `{v}`"))
    };
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--steps" => steps = Some(num("--steps", rest.next())?),
            "--seed" => seed = num("--seed", rest.next())?,
            "--warmup" => warmup = num("--warmup", rest.next())?,
            "--sample" => sample = num("--sample", rest.next())? as usize,
            "--data" => data = Some(Path::new(rest.next().ok_or("--data needs a file")?)),
            "--prompt" => prompt = Some(rest.next().ok_or("--prompt needs text")?.as_str()),
            "--f32" => (f32, f64) = (true, false),
            "--f64" => (f32, f64) = (false, true),
            "--backend" => {
                c = match rest.next().map(String::as_str) {
                    Some("interp") => false,
                    Some("c") => true,
                    _ => return Err("--backend needs interp or c".into()),
                }
            }
            "--portable-gemm" => portable = true,
            _ => return Err(format!("unknown option `{a}`")),
        }
    }
    if c && f64 {
        return Err("the C backend computes in f32, --f64 is for the interpreter".into());
    }
    if portable && !c {
        return Err("--portable-gemm needs --backend c".into());
    }
    let steps = steps.ok_or("the train block has no `steps`, pass --steps N")?;
    let dir = Path::new(path).parent().unwrap_or(Path::new("."));
    let t = frugl_train::Trainer::new(m, dir, data)?;
    let prompt = prompt.map_or_else(|| t.vocab.decode(&t.sources[0].1[..1]), String::from);
    let engine = if c {
        Engine::C(frugl_train::COptions {
            portable_gemm: portable,
            cache: frugl_train::default_cache(),
        })
    } else if f32 {
        Engine::F32
    } else {
        Engine::F64
    };
    train_with(&t, &engine, steps, seed, warmup, sample, &prompt)
}

enum Engine {
    F32,
    F64,
    C(frugl_train::COptions),
}

fn train_with(
    t: &frugl_train::Trainer,
    engine: &Engine,
    steps: u64,
    seed: u64,
    warmup: u64,
    sample: usize,
    prompt: &str,
) -> Result<(), String> {
    let elems: usize = t.fwd.params.iter().map(|p| p.ty.elems()).sum();
    let [b, bt] = t.shape;
    println!(
        "{elems} params, {} characters in the vocabulary, {} training tokens, batch {b}x{bt}",
        t.vocab.len(),
        t.sources[0].1.len()
    );
    let compiled = match engine {
        Engine::C(opts) => {
            let start = Instant::now();
            let c = t.build_c(opts)?;
            let how = if c.cached { "loaded" } else { "compiled" };
            println!(
                "C step {how} in {:.2} s, arena {}",
                start.elapsed().as_secs_f64(),
                frugl_plan::fmt_bytes(c.step_arena_bytes)
            );
            Some(c)
        }
        _ => None,
    };
    println!("step  loss");
    let every = steps.div_ceil(20);
    let wall = Instant::now();
    let log = |l: &frugl_train::Log| {
        if l.step == 1 || l.step.is_multiple_of(every) || l.step == steps || l.val.is_some() {
            match l.val {
                Some(v) => println!("{:4}  {:.4}  val {v:.4}", l.step, l.loss),
                None => println!("{:4}  {:.4}", l.step, l.loss),
            }
        }
    };
    let (times, wall, sampled) = match (engine, &compiled) {
        (Engine::C(_), Some(c)) => {
            let run = t.run_c(c, steps, seed, log)?;
            let wall = wall.elapsed();
            (run.times, wall, sampled(t, &run.env, prompt, sample)?)
        }
        (Engine::F32, _) => {
            let run = t.run::<f32>(steps, seed, log)?;
            let wall = wall.elapsed();
            (run.times, wall, sampled(t, &run.env, prompt, sample)?)
        }
        _ => {
            let run = t.run::<f64>(steps, seed, log)?;
            let wall = wall.elapsed();
            (run.times, wall, sampled(t, &run.env, prompt, sample)?)
        }
    };
    let secs = times.iter().sum::<Duration>().as_secs_f64();
    println!(
        "{steps} steps in {secs:.2} s ({:.2} s with evaluation), {:.0} tokens/s",
        wall.as_secs_f64(),
        (steps as usize * b * bt) as f64 / secs
    );
    let timed = times.get(warmup as usize..).unwrap_or_default();
    if warmup > 0 && !timed.is_empty() {
        let secs = timed.iter().sum::<Duration>().as_secs_f64();
        println!(
            "after {warmup} warmup steps: {} steps in {secs:.3} s, {:.3} ms/step, {:.0} tokens/s",
            timed.len(),
            1000.0 * secs / timed.len() as f64,
            (timed.len() * b * bt) as f64 / secs
        );
    }
    if let Some(s) = sampled {
        println!("{prompt}{s}");
    }
    Ok(())
}

/// `n` characters greedily decoded after `prompt`, if `n > 0`.
fn sampled<F: Float>(
    t: &frugl_train::Trainer,
    env: &Env<F>,
    prompt: &str,
    n: usize,
) -> Result<Option<String>, String> {
    (n > 0).then(|| t.sample(env, prompt, n)).transpose()
}

/// Plans `p`'s memory and checks the layout.
fn planned(p: &frugl_sched::KernelProgram) -> Result<frugl_plan::Plan, String> {
    let plan = frugl_plan::plan(p);
    frugl_plan::verify(p, &plan.layout)
        .map_err(|e| format!("internal error: bad memory plan: {e}"))?;
    Ok(plan)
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
