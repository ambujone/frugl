//! `frugl build FILE.frugl --target web -o DIR`: the training step and the
//! model that predicts in one WebAssembly file with a small ES module, for a
//! page whose model goes on learning from its user.
//!
//! The C is what `frugl build` writes, compiled for a wasm32 without a C
//! library. `web/libc.h` has the few functions it calls and `web/model.c`
//! what the ES module `web/model.js` calls. The C is compiled twice. The
//! build with relaxed SIMD, which not every browser has, is a custom section
//! of the one that runs everywhere, so there is one file to copy. The params
//! of a model that starts from a file are custom sections too.
//!
//! A program that reads `columns` gets a module that only predicts, made of
//! `web/reader.c` and `web/reader.js`.
//!
//! With `--target webgpu` one more section holds the step as WGSL and the
//! module gets `trainOnGpu`, which runs it on the graphics chip. Both steps
//! keep the same tensors, so a model can go on with either. A model that does
//! not fit in its budget learns from the disk, as `web/disk.rs` says.

mod disk;

use crate::predicted::{predicted, prune};
use crate::sha256::Sha256;
use frugl_codegen_c::expr::literal;
use frugl_codegen_c::{Options, c_ident, emit, new_temp_dir};
use frugl_codegen_wgsl::Wgsl;
use frugl_front::{Module, Step};
use frugl_interp::{persistents, quantize, to_bf16, to_f16};
use frugl_ir::{DType, Graph, Init, Op, Origin, Output as Value, ParamSource, dropout, text};
use frugl_plan::{Fit, store_params};
use frugl_sched::{BufferId, KernelProgram, Layout, Target};
use frugl_train::json::quote;
use frugl_train::{RunOptions, Trainer, Weights};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const LIBC: &str = include_str!("web/libc.h");
const RELAXED: &str = include_str!("web/relaxed.h");
const MODEL_C: &str = include_str!("web/model.c");
const MODEL_JS: &str = include_str!("web/model.js");
const READER_C: &str = include_str!("web/reader.c");
const READER_JS: &str = include_str!("web/reader.js");
const BLOCK: &str = include_str!("web/block.h");
const SECTIONS_JS: &str = include_str!("web/sections.js");
const OPEN_JS: &str = include_str!("web/open.js");
const GPU_JS: &str = include_str!("web/gpu.js");
const OPEN_GPU_JS: &str = include_str!("web/open_gpu.js");
const GPU_STEP_JS: &str = include_str!("web/gpu_step.js");

const GPU_STATE: &str = "
  let gpu = null, busy = false;
  // What trainOnGpu copies back would go over what these calls do.
  const idle = (call) => {
    if (busy) throw new Error(`trainOnGpu still runs: wait for its promise before you call ${call}`);
  };";

/// The name of the custom section that holds the build with relaxed SIMD.
const FAST: &str = "fast";

/// A pointer of WebAssembly is a signed number in JavaScript.
const MOST_BYTES: u64 = 2 << 30;

/// What `--target` takes.
const TARGETS: &str = "`web`, `webgpu` and `c`";

/// Whether the options of `frugl build` ask for this target.
pub fn asked(args: &[String]) -> bool {
    args.iter().any(|a| a == "--target")
}

/// `frugl build` of the program `m` at `path`, with the text `src`, for a page.
pub fn command(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let (mut out, mut gpu, mut budget) = (None, false, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a directory")?)),
            "--target" => match rest.next().map(String::as_str) {
                Some("web") => gpu = false,
                Some("webgpu") => gpu = true,
                Some(t) => {
                    return Err(format!("unknown target `{t}`, there is {TARGETS}"));
                }
                None => return Err(format!("--target needs a value, there is {TARGETS}")),
            },
            "--budget" => budget = Some(crate::options::parse_budget(a, rest.next())?),
            _ => return Err(format!("`{a}` does not go with --target web")),
        }
    }
    if budget.is_some() && !gpu {
        return Err("--budget needs --target webgpu, where weights can wait on the disk".into());
    }
    let mut m = m.clone();
    if let (Some(train), Some(budget)) = (&mut m.train, budget) {
        train.budget = budget;
    }
    let m = &m;
    let out = out.ok_or("build needs -o DIR")?;
    let stem = Path::new(path).file_stem().and_then(|s| s.to_str());
    let name = c_ident(stem.unwrap_or("model"));
    let dir = crate::program::program_dir(path);
    crate::kinds::check_lines(m, dir, None, None)?;
    let columns = m.train.as_ref().is_some_and(|t| !t.columns.is_empty());
    if gpu
        && !columns
        && let Some(done) = disk::build(src, m, dir, out, &name)
    {
        return done.map_err(|e| format!("{path}: {e}"));
    }
    let web = match (columns, gpu) {
        (false, _) => sources(m, dir, gpu.then_some(src)),
        (true, false) => reader(src, m, dir),
        (true, true) => Err("--target webgpu does not support `columns`: \
                             write `--target web`, which predicts from them"
            .into()),
    };
    let web = web.map_err(|e| format!("{path}: {e}"))?;
    let mut wasm = compile(&web.files)?;
    for (name, bytes) in &web.sections {
        section(&mut wasm, name, bytes);
    }
    let js = (web.js.replace("SECTIONS\n", SECTIONS_JS)).replace("OPEN_MODULE\n", OPEN_JS);
    let mut names = web.names;
    names.push(("NAME", name.clone()));
    let js = fill(&js, &names);
    std::fs::create_dir_all(out).map_err(|e| crate::file_error(out, &e))?;
    for (file, bytes) in [
        (format!("{name}.wasm"), &wasm[..]),
        (format!("{name}.js"), js.as_bytes()),
    ] {
        let p = out.join(file);
        (frugl_train::create(&p))
            .and_then(|mut f| std::io::Write::write_all(&mut f, bytes))
            .map_err(|e| crate::file_error(&p, &e))?;
        println!("{}: {} bytes", p.display(), bytes.len());
    }
    Ok(())
}

/// What a web build of a program is made of.
struct Web {
    /// The C files, by name.
    files: Vec<(String, String)>,
    /// The custom sections with the params of the file that the model starts
    /// from, by name: `param2` for the piece of that number in `web/model.c`,
    /// or `frozen2` if it never changes, so that no saved model holds it.
    sections: Vec<(String, Vec<u8>)>,
    /// The ES module, without the parts that all builds share and the name.
    js: String,
    /// What to write for words of the module, with names of the program.
    names: Vec<(&'static str, String)>,
}

/// The text `js` with the value for each of the `words` in it. It does not look
/// for words in the values, which can have any name of a program.
fn fill(js: &str, words: &[(&str, String)]) -> String {
    let (mut out, mut rest) = (String::new(), js);
    while let Some((at, (word, value))) = (words.iter())
        .filter_map(|w| Some((rest.find(w.0)?, w)))
        .min_by_key(|(at, _)| *at)
    {
        out += &rest[..at];
        out += value;
        rest = &rest[at + word.len()..];
    }
    out + rest
}

/// The ES module of a model that learns, whose rows can have different lengths
/// if it is `masked`.
fn learns(masked: bool, gpu: bool) -> String {
    let short = match masked {
        true => " A shorter one is fine too.",
        false => "",
    };
    let (train, open, state) = match gpu {
        true => (GPU_JS, open_gpu(GPU_STEP_JS, ""), GPU_STATE),
        false => ("", String::new(), ""),
    };
    let js = (MODEL_JS.replace("GPU_TRAIN\n", &format!("{train}\n")))
        .replace("GPU_OPEN\n", &format!("{open}\n"))
        .replace("GPU_STATE", state);
    // Only a module with trainOnGpu can be busy.
    let js: String = (js.split_inclusive('\n'))
        .filter(|line| gpu || !line.starts_with("      idle("))
        .collect();
    js.replace("SHORT_ROWS", short)
}

/// The functions that open the graphics chip, with the function `step` that
/// runs the kernels and what `disk` it needs to read weights there.
fn open_gpu(step: &str, disk: &str) -> String {
    (OPEN_GPU_JS.replace("GPU_STEP\n", step)).replace("GPU_DISK\n", disk)
}

/// The number of pieces of a saved model before the params.
const PIECES_BEFORE: usize = 2;

/// The sections of the params that the file of `model ... from` holds. The
/// training step of `t` then no longer draws them. `dir` is the program's.
fn start(t: &mut Trainer, m: &Module, dir: &Path) -> Result<Vec<(String, Vec<u8>)>, String> {
    let train = m.train.as_ref().ok_or("no train block")?;
    let Some(file) = &train.checkpoint else {
        return Ok(Vec::new());
    };
    let params = t.open_from(&dir.join(file))?;
    if let Some(line) = crate::train::missing_line(t, &params) {
        println!("{line}");
    }
    let missing = t.missing_params(&params);
    let env = t.start_env::<f32>(RunOptions {
        from: Some(params.read_all()?),
        ..Default::default()
    })?;
    let mut sections = Vec::new();
    let roots = (t.step.params.iter_mut()).filter_map(|p| match &mut p.source {
        ParamSource::Init(init) => Some((&p.name, &p.ty, init)),
        ParamSource::Slice { .. } => None,
    });
    for (i, ((name, ty, init), x)) in roots.zip(env.params.iter().flatten()).enumerate() {
        if missing.contains(name) {
            continue;
        }
        *init = Init::Zeros;
        let kind = match train.frozen.contains(name) {
            true => "frozen",
            false => "param",
        };
        let name = format!("{kind}{}", PIECES_BEFORE + i);
        sections.push((name, stored(ty.dtype, &x.data)?));
    }
    Ok(sections)
}

/// The train block of `m`, if a page can train as it says.
fn supported(m: &Module) -> Result<&frugl_front::Train, String> {
    let train = m.train.as_ref().ok_or("no train block")?;
    let refused = if train.accumulate > 1 {
        "`accumulate`"
    } else if train.answer_after.is_some() {
        "`lines`, use `tokens`"
    } else if train.grpo.is_some() {
        "`reward`"
    } else if !m.one_graph() {
        "`state` and several `step` blocks"
    } else {
        return Ok(train);
    };
    Err(format!("--target web does not support {refused}"))
}

/// Prepares `m`, whose files are relative to `dir`, with a step for WebGPU if
/// it gets the text of the program in `gpu`.
fn sources(m: &Module, dir: &Path, gpu: Option<&str>) -> Result<Web, String> {
    let train = supported(m)?;
    let mut t = Trainer::for_plan(m, Weights::of(m))?;
    let mut sections = start(&mut t, m, dir)?;
    frugl_train::check_drawn(&t.step)?;
    let [batch, context] = t.shape;
    t.set_kv(m, context, DType::F32)?;
    // The model that reads one row, or the whole forward graph where that
    // cannot be made. Its scores then have a row for each token, and those of
    // the next token are `stride` rows further. A model that gives one answer
    // for a whole row of tokens has the scores of the first row first.
    let one_answer = context > 1
        && (t.fwd.output("logits"))
            .is_some_and(|l| matches!(t.fwd.ty(l).shape[..], [rows, _] if rows == batch));
    let (reader, stride) = match &t.kv {
        Ok(kv) => (kv.prefill.clone(), 0),
        Err(_) => {
            let mut g = t.fwd.clone();
            g.outputs.retain(|o| o.name == "logits");
            let stride = if one_answer { 0 } else { t.logits_stride()? };
            (g, stride)
        }
    };
    let reader = as_in_step(&t, &reader);
    let (mut allow, notes) = frugl_plan::Allow::of(&train.allow);
    for n in notes {
        println!("{n}");
    }
    if gpu.is_some() {
        // Its values are words of 32 bits, and both steps keep the same ones.
        allow_nothing(train);
        allow = Default::default();
    }
    let step = crate::plan::noting_slow_plan(train.budget, || {
        frugl_plan::fit(&t.step, train.budget, allow)
    });
    let step = step.map_err(|e| e.to_string())?;
    if let Some(d) = step.describe() {
        println!("{d}");
    }
    let reader = frugl_plan::fit(&reader, None, Default::default()).map_err(|e| e.to_string())?;
    let bytes = step.total_bytes() + reader.total_bytes();
    if bytes > MOST_BYTES {
        let mut why = too_large(bytes);
        if gpu.is_some() {
            why += " or a smaller --budget, which leaves the frozen weights on the disk of the visitor";
        }
        return Err(why);
    }

    let params = persistents(&m.graph).count();
    let first = |f: &Fit| -> Vec<(String, DType, usize)> {
        let of = |&b| {
            let b = f.program.buffer(b);
            (b.name.clone(), b.dtype, b.elems)
        };
        f.program.persistent.iter().take(params).map(of).collect()
    };
    assert_eq!(first(&step), first(&reader), "both start with the params");

    let inputs = |g: &Graph| -> Result<String, String> {
        let mut s = String::new();
        for i in &g.inputs {
            s += match i.name.as_str() {
                "idx" => "idx, ",
                "tgt" => "tgt, ",
                "mask" => "mask, ",
                "pos" => "pos, ",
                "from" => "zeros, ",
                n => return Err(no_input(n)),
            };
        }
        Ok(s + "0")
    };
    let step_inputs = inputs(&t.step)?;
    let opt = m.step.as_ref().ok_or("no optimizer")?;
    let scalars: Vec<String> = (t.step.scalars.iter())
        .map(|s| match opt.values.iter().find(|(n, _)| *n == s.name) {
            Some((_, v)) => literal(*v, DType::F32),
            None if s.name == dropout::SEED => {
                format!("(float)(run.seed & {:#X})", dropout::SEED_MASK)
            }
            None => "(float)run.steps".into(),
        })
        .collect();
    let classes = (m.graph.nodes.iter())
        .filter_map(|n| match n.op {
            Op::SoftmaxXent { classes } => {
                // The logits can have any axes before the last one.
                Some((classes, *m.graph.ty(n.args[0]).shape.last()?))
            }
            _ => None,
        })
        .min();
    let (vocab, width) = classes.ok_or("the loss has no cross_entropy")?;
    let scores = (reader.graph.outputs.iter()).position(|o| o.name == "logits");
    let masked = m.graph.inputs.iter().any(|i| i.name == "mask");

    let mut h = String::new();
    for (name, value) in [
        (
            "ID",
            format!("\"FRUGLWEB{}\"", id(&m.graph, &step, &sections)),
        ),
        ("BATCH", batch.to_string()),
        ("CONTEXT", context.to_string()),
        ("VOCAB", vocab.to_string()),
        ("CLASSES", width.to_string()),
        ("MASKED", (masked as u8).to_string()),
        ("PARAMS", params.to_string()),
        ("SCORES", scores.expect("the logits").to_string()),
        ("SCORES_STRIDE", stride.to_string()),
        ("ONE_ANSWER", (one_answer as u8).to_string()),
        ("STEP_INPUTS", step_inputs),
        ("STEP_SCALARS", scalars.join(", ")),
        ("PREDICT_INPUTS", inputs(&reader.graph)?),
    ] {
        writeln!(h, "#define {name} {value}").unwrap();
    }
    if let Some(src) = gpu {
        let conv = (t.step.nodes.iter()).find(|n| matches!(n.op, Op::Conv2d { .. }));
        if let Some(n) = conv {
            let instead = "`--target web` instead";
            return Err(not_on_gpu(src, &n.origin, "`conv2d`", instead));
        }
        let fit = frugl_plan::fit_for(&t.step, train.budget, allow, Target::Gpu)
            .map_err(|e| e.to_string())?;
        let all = |f: &Fit| -> Vec<(DType, usize)> {
            let of = |&b| (f.program.buffer(b).dtype, f.program.buffer(b).elems);
            f.program.persistent.iter().map(of).collect()
        };
        assert_eq!(all(&step), all(&fit), "both steps keep the same tensors");
        sections.push(("gpu".into(), gpu_step(&fit, opt).into_bytes()));
    }
    let mut files = vec![("web.h".to_string(), h)];
    files.extend(library("step", &step)?);
    files.extend(library("predict", &reader)?);
    files.push(("model.c".into(), MODEL_C.into()));
    files.extend(shared());
    Ok(Web {
        files,
        sections,
        js: learns(masked, gpu.is_some()),
        names: Vec::new(),
    })
}

/// Prepares the model of `m`, a program with the text `src` that reads columns,
/// to predict with the params of the file that it starts from. That file is
/// relative to `dir`.
fn reader(src: &str, m: &Module, dir: &Path) -> Result<Web, String> {
    let train = m.train.as_ref().ok_or("no train block")?;
    let name = &train.name;
    let file = (train.checkpoint.as_ref()).ok_or_else(|| {
        format!(
            "--target web needs a trained model for a program that reads `columns`: \
             train it with `--save {name}.ck` and write `model ... from \"{name}.ck\";`"
        )
    })?;
    let t = Trainer::for_plan(m, Weights::of(m))?;
    let mut g = m.graph.eval_mode();
    let node = predicted(src, &g)?;
    let ty = g.ty(node).clone();
    if ty.dtype != DType::F32 {
        return Err(format!(
            "--target web predicts f32 and not {}: write `as f32` after what the loss compares",
            ty.dtype
        ));
    }
    let name = "predicted".into();
    g.outputs = vec![Value { name, node }];
    prune(&mut g);
    if !g.scalars.is_empty() {
        return Err(match g.scalars.iter().any(|s| s.name == dropout::SEED) {
            true => {
                "the model draws random numbers when it predicts, so a page would always \
                     get the same: write it without `rand` and `randn`"
            }
            false => {
                "the model reads `batch.step`, which a page does not have: \
                      write a number instead"
            }
        }
        .into());
    }
    if g.inputs.is_empty() {
        return Err(
            "the model predicts without reading a column: let it read one, as in \
             `forward(model, batch.x)`"
                .into(),
        );
    }
    let g = as_in_step(&t, &g);
    let params = t.open_from(&dir.join(file))?;
    let missing = t.missing_params(&params);
    if let Some(p) = g.params.iter().find(|p| missing.contains(&p.name)) {
        return Err(format!("{file} has no `{}`, which the model reads", p.name));
    }
    let env = t.start_env::<f32>(RunOptions {
        from: Some(params.read_all()?),
        ..Default::default()
    })?;
    let fit = frugl_plan::fit(&g, None, Default::default()).map_err(|e| e.to_string())?;
    let p = &fit.program;
    let (mut sections, mut params) = (Vec::new(), Vec::new());
    for (i, &b) in p.persistent.iter().enumerate() {
        let b = p.buffer(b);
        if b.dtype == DType::F32 {
            params.push(format!(
                "      [{}]: new Float32Array(c.memory.buffer, c.param({i}), {}),",
                quote(&b.name),
                b.elems
            ));
        }
        let at = t.step.params.iter().position(|p| p.name == b.name);
        let x = at.and_then(|at| env.params[at].as_ref());
        let state = || t.step.states.iter().position(|s| s.name == b.name);
        let x = x.or_else(|| Some(&env.states[state()?]));
        let x = x.ok_or_else(|| format!("no weights for `{}`", b.name))?;
        sections.push((format!("param{i}"), stored(b.dtype, &x.data)?));
    }

    let (mut memory, mut list, mut views) = (Vec::new(), Vec::new(), Vec::new());
    let mut bytes = fit.total_bytes();
    for (k, i) in g.inputs.iter().enumerate() {
        let (c, js) = match i.ty.dtype {
            DType::I32 => ("int32_t", "Int32Array"),
            _ => ("float", "Float32Array"),
        };
        let (n, name) = (i.ty.elems(), i.name.trim_start_matches("batch."));
        bytes += 4 * n as u64;
        memory.push(format!("static {c} column{k}[{n}];"));
        list.push(format!("//   {name}: {}", i.ty));
        views.push(format!(
            "      [{}]: new {js}(c.memory.buffer, c.column({k}), {n}),",
            quote(name)
        ));
    }
    if bytes > MOST_BYTES {
        return Err(too_large(bytes));
    }
    let inputs: Vec<String> = (0..g.inputs.len()).map(|k| format!("column{k}")).collect();
    let mut files = vec![
        (
            "web.h".to_string(),
            format!("#define INPUTS {}\n", inputs.join(", ")),
        ),
        (
            "model.c".into(),
            READER_C.replace("COLUMNS", &memory.join("\n")),
        ),
    ];
    files.extend(shared());
    files.extend(library("predict", &fit)?);
    let first = g.inputs[0].name.trim_start_matches("batch.").to_string();
    Ok(Web {
        files,
        sections,
        js: READER_JS.into(),
        names: vec![
            ("COLUMN", first),
            ("LIST", list.join("\n")),
            ("VIEWS", views.join("\n")),
            ("PARAMS", params.join("\n")),
            ("SHAPE", format!("{:?}", ty.shape)),
            ("SIZE", ty.elems().to_string()),
        ],
    })
}

/// `g`, a part of the model of `t`, with its frozen params stored as the step
/// stores them.
fn as_in_step(t: &Trainer, g: &Graph) -> Graph {
    store_params(g, |p| {
        let name = &g.params[p].name;
        let same = t.step.params.iter().find(|q| q.name == *name);
        same.map_or(DType::F32, |q| q.ty.dtype)
    })
}

fn no_input(name: &str) -> String {
    format!("--target web does not support `batch.{name}`")
}

/// Says so if the program has an `allow` line, which --target webgpu ignores.
fn allow_nothing(train: &frugl_front::Train) {
    let allow = frugl_plan::Allow::of(&train.allow).0;
    if allow != Default::default() {
        println!(
            "`{}` does nothing with --target webgpu, which stores activations and optimizer state in f32",
            allow.line()
        );
    }
}

fn too_large(bytes: u64) -> String {
    format!(
        "this model needs {} and --target web has room for {}: use a smaller one",
        frugl_plan::fmt_bytes(bytes),
        frugl_plan::fmt_bytes(MOST_BYTES)
    )
}

/// The headers of every build.
fn shared() -> Vec<(String, String)> {
    let mut files = vec![
        ("libc.h".to_string(), LIBC.to_string()),
        ("relaxed.h".into(), RELAXED.into()),
        ("block.h".into(), BLOCK.into()),
    ];
    for header in ["math.h", "stdio.h", "stdlib.h", "string.h"] {
        files.push((header.into(), "#include \"libc.h\"\n".into()));
    }
    files
}

/// The C of the planned program `f` as `name`.c with its header.
fn library(name: &str, f: &Fit) -> Result<Vec<(String, String)>, String> {
    let opts = Options {
        name: name.into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    Ok(emit(&f.program, &f.plan.layout, &opts)
        .map_err(|e| e.0)?
        .files)
}

/// The values `x` of a param as its bytes in `dtype`.
fn stored(dtype: DType, x: &[f32]) -> Result<Vec<u8>, String> {
    Ok(match dtype {
        DType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::BF16 => x.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect(),
        DType::F16 => x.iter().flat_map(|v| to_f16(*v).to_le_bytes()).collect(),
        DType::Q8 | DType::Q4 | DType::Ternary | DType::Fp4 => quantize(dtype, x),
        d => return Err(format!("--target web has no params in {d}")),
    })
}

/// The error for `what` at `origin` in the program `src`.
fn not_on_gpu(src: &str, origin: &Origin, what: &str, instead: &str) -> String {
    let at = origin.span.filter(|s| s.file == 0);
    let line = at.map(|s| frugl_front::line_col(src, s.lo as usize).0);
    let line = line.map_or(String::new(), |l| format!("line {l}: "));
    format!("{line}--target webgpu does not support {what}: write {instead}")
}

/// The step `f` for `web/open_gpu.js`, as JSON.
fn gpu_step(f: &Fit, opt: &Step) -> String {
    gpu_program(&f.program, &f.plan.layout, opt, "loss", |gpu| {
        let at = |b: &BufferId| gpu.addr[b.index()].to_string();
        format!("\"kept\":{}", list(f.program.persistent.iter().map(at)))
    })
}

fn list(all: impl Iterator<Item = String>) -> String {
    format!("[{}]", all.collect::<Vec<_>>().join(","))
}

/// The program `p` with its memory for `web/open_gpu.js`, as JSON. `output`
/// names the one whose first number shows that it ran, and `more` gives what
/// the page needs beside that.
fn gpu_program(
    p: &KernelProgram,
    layout: &Layout,
    opt: &Step,
    output: &str,
    more: impl FnOnce(&Wgsl) -> String,
) -> String {
    let gpu = frugl_codegen_wgsl::emit(p, layout);
    let at = |b: &BufferId| gpu.addr[b.index()];
    let name = |b: &BufferId| p.buffer(*b).name.as_str();
    let inputs = p
        .inputs
        .iter()
        .map(|b| format!("[{},{}]", at(b), quote(name(b))));
    let scalars = p.scalars.iter().map(|b| {
        let value = match opt.values.iter().find(|(n, _)| n == name(b)) {
            Some((_, v)) => v.to_string(),
            None if name(b) == dropout::SEED => "\"seed\"".into(),
            None => "\"step\"".into(),
        };
        format!("[{},{value}]", at(b))
    });
    let output = p.outputs.iter().find(|(name, _)| name == output);
    let slots = gpu.kernels.iter().map(|k| k.at.len().div_ceil(4)).max();
    let slots = slots.unwrap_or(1).max(1);
    let kernels = gpu.kernels.iter().map(|k| {
        let numbers = [k.pipeline as u64, k.workgroups as u64];
        list(numbers.iter().chain(&k.at).map(u64::to_string))
    });
    let end = |b| (at(b) + p.buffer(*b).bytes()).next_multiple_of(4);
    let kept = p.persistent.iter().filter(|b| !p.host.contains(b));
    format!(
        "{{\"bytes\":{},\"keeps\":{},{},\"inputs\":{},\"scalars\":{},\"loss\":{},\"slots\":{slots},\
         \"prelude\":{},\"pipelines\":{},\"kernels\":{}}}",
        gpu.bytes.next_multiple_of(4),
        kept.map(end).max().unwrap_or(0),
        more(&gpu),
        list(inputs),
        list(scalars),
        at(&output.expect("the program has this output").1),
        quote(&frugl_codegen_wgsl::prelude(slots)),
        list(gpu.pipelines.iter().map(|s| quote(s))),
        list(kernels),
    )
}

/// Tells programs apart in saved models: 16 hex digits of the hash of the
/// forward graph, of the tensors that a step keeps and of the frozen params
/// in `sections`, which a saved model leaves out. Comments, names of
/// functions and the learning rate do not count.
fn id(fwd: &Graph, step: &Fit, sections: &[(String, Vec<u8>)]) -> String {
    let mut g = fwd.clone();
    for n in &mut g.nodes {
        n.origin = Origin::default();
    }
    let mut s = text::print(&g);
    for &b in &step.program.persistent {
        let b = step.program.buffer(b);
        writeln!(s, "{} {} {}", b.name, b.dtype, b.elems).unwrap();
    }
    let mut hash = Sha256::new();
    hash.update(s.as_bytes());
    for (name, bytes) in sections {
        if name.starts_with("frozen") {
            hash.update(name.as_bytes());
            hash.update(bytes);
        }
    }
    hash.hex()[..16].to_string()
}

/// A folder that is removed when it goes out of scope.
pub struct TempDir(pub PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Compiles `files` to one WebAssembly module with [`FAST`] in it.
fn compile(files: &[(String, String)]) -> Result<Vec<u8>, String> {
    let dir = new_temp_dir("web").map_err(|(p, e)| crate::file_error(&p, &e))?;
    let dir = TempDir(dir);
    for (name, text) in files {
        let p = dir.0.join(name);
        std::fs::write(&p, text).map_err(|e| crate::file_error(&p, &e))?;
    }
    let cc = compiler(&dir.0).ok_or(MISSING)?;
    let sources = files.iter().map(|f| f.0.as_str());
    let sources: Vec<&str> = sources.filter(|f| f.ends_with(".c")).collect();
    // Each compiler run takes a while and uses one core.
    let (plain, fast) = std::thread::scope(|s| {
        let fast = s.spawn(|| cc.run(&dir.0, &sources, "fast.wasm", true));
        let plain = cc.run(&dir.0, &sources, "plain.wasm", false);
        (plain, fast.join().unwrap())
    });
    let mut wasm = plain?;
    section(&mut wasm, FAST, &fast?);
    Ok(wasm)
}

/// Appends a custom section to `wasm`: 0, its size, the length of its name,
/// which is short, its name and its bytes.
fn section(wasm: &mut Vec<u8>, name: &str, bytes: &[u8]) {
    wasm.push(0);
    leb(wasm, 1 + name.len() + bytes.len());
    leb(wasm, name.len());
    wasm.extend(name.as_bytes());
    wasm.extend(bytes);
}

/// Appends `n` in LEB128, as WebAssembly writes sizes.
fn leb(out: &mut Vec<u8>, mut n: usize) {
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

const MISSING: &str = "--target web needs zig or a clang 18 or newer with wasm-ld: \
    install one with `brew install zig` on macOS, `sudo apt install clang lld` on Linux \
    or `winget install zig.zig` on Windows";

/// A C compiler that makes WebAssembly, with the arguments that come first.
struct Compiler(&'static [&'static str]);

/// The clang of Homebrew is not on the `PATH` and Apple's has no WebAssembly.
const COMPILERS: [Compiler; 4] = [
    Compiler(&["clang", "--target=wasm32"]),
    Compiler(&["/opt/homebrew/opt/llvm/bin/clang", "--target=wasm32"]),
    Compiler(&["/usr/local/opt/llvm/bin/clang", "--target=wasm32"]),
    Compiler(&["zig", "cc", "--target=wasm32-freestanding"]),
];

/// The first compiler that builds a small program with all that the real one
/// needs, in `dir`.
fn compiler(dir: &Path) -> Option<&'static Compiler> {
    let probe = "#include <stdint.h>\n__attribute__((export_name(\"f\"))) void f(float a[4][8]) { web_gemm_kernel(1, a[0], a[1], a); }\n";
    std::fs::write(dir.join("probe.c"), probe).ok()?;
    (COMPILERS.iter()).find(|c| c.run(dir, &["probe.c"], "probe.wasm", true).is_ok())
}

impl Compiler {
    /// Compiles `sources` in `dir` to the module `out` there and gives its
    /// bytes. `relaxed` lets it use relaxed SIMD.
    fn run(
        &self,
        dir: &Path,
        sources: &[&str],
        out: &str,
        relaxed: bool,
    ) -> Result<Vec<u8>, String> {
        let mut c = Command::new(self.0[0]);
        c.args(&self.0[1..]).current_dir(dir);
        // Two runs of zig that share a cache can wait for each other forever.
        c.env("ZIG_LOCAL_CACHE_DIR", dir.join(format!("{out}.cache")));
        c.args(["-O2", "-msimd128", "-mbulk-memory"]);
        if relaxed {
            c.args(["-mrelaxed-simd", "-include", "relaxed.h"]);
        }
        c.args(["-ffreestanding", "-fno-math-errno", "-ffp-contract=off"]);
        c.args(["-w", "-I.", "-DFRUGL_GEMM_PORTABLE", "-DFRUGL_MR=4"]);
        c.args(["-DFRUGL_CHUNK=16", "-DFRUGL_NO_THREADS"]);
        c.args(["-nostdlib", "-Wl,--no-entry"]);
        c.args(["-Wl,--strip-all", "-Wl,-z,stack-size=1048576"]);
        c.args(sources).args(["-o", out]);
        let failed = |why: &str| format!("`{}` cannot compile the C: {why}", self.0[0]);
        let Output { status, stderr, .. } = c.output().map_err(|e| failed(&e.to_string()))?;
        if !status.success() {
            return Err(failed(String::from_utf8_lossy(&stderr).trim()));
        }
        std::fs::read(dir.join(out)).map_err(|e| failed(&e.to_string()))
    }
}
