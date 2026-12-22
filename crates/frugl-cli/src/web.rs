//! `frugl build FILE.frugl --target web -o DIR`: the training step and the
//! model that predicts in one WebAssembly file with a small ES module, for a
//! page whose model goes on learning from its user.
//!
//! The C is what `frugl build` writes, compiled for a wasm32 without a C
//! library. `web/libc.h` has the few functions it calls and `web/model.c`
//! what the ES module `web/model.js` calls. The C is compiled twice. The
//! build with relaxed SIMD, which not every browser has, is a custom section
//! of the one that runs everywhere, so there is one file to copy.

use crate::sha256::Sha256;
use frugl_codegen_c::expr::literal;
use frugl_codegen_c::{Options, c_ident, emit, new_temp_dir};
use frugl_front::Module;
use frugl_ir::{DType, Graph, Op, Origin, dropout, text};
use frugl_plan::Fit;
use frugl_train::{Trainer, Weights};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const LIBC: &str = include_str!("web/libc.h");
const RELAXED: &str = include_str!("web/relaxed.h");
const MODEL_C: &str = include_str!("web/model.c");
const MODEL_JS: &str = include_str!("web/model.js");

/// The name of the custom section that holds the build with relaxed SIMD.
const FAST: &str = "fast";

/// A pointer of WebAssembly is a signed number in JavaScript.
const MOST_BYTES: u64 = 2 << 30;

/// Whether the options of `frugl build` ask for this target.
pub fn asked(args: &[String]) -> bool {
    args.iter().any(|a| a == "--target")
}

/// `frugl build` of the program `m` at `path` with `--target web`.
pub fn command(path: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut out = None;
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a directory")?)),
            "--target" => match rest.next().map(String::as_str) {
                Some("web") => {}
                Some(t) => return Err(format!("unknown target `{t}`, there is `web`")),
                None => return Err("--target needs a value, there is `web`".into()),
            },
            _ => return Err(format!("`{a}` does not go with --target web")),
        }
    }
    let out = out.ok_or("build needs -o DIR")?;
    let stem = Path::new(path).file_stem().and_then(|s| s.to_str());
    let name = c_ident(stem.unwrap_or("model"));
    let (files, masked) = sources(m).map_err(|e| format!("{path}: {e}"))?;
    let wasm = compile(&files)?;
    let short = match masked {
        true => " A shorter one is fine too.",
        false => "",
    };
    let js = MODEL_JS.replace("NAME", &name).replace("SHORT_ROWS", short);
    std::fs::create_dir_all(out).map_err(|e| crate::file_error(out, &e))?;
    for (file, bytes) in [
        (format!("{name}.wasm"), &wasm[..]),
        (format!("{name}.js"), js.as_bytes()),
    ] {
        let p = out.join(file);
        std::fs::write(&p, bytes).map_err(|e| crate::file_error(&p, &e))?;
        println!("{}: {} bytes", p.display(), bytes.len());
    }
    Ok(())
}

/// The C files of a web build of `m`, by name, and whether its loss reads
/// `batch.mask`, so that rows can have different lengths.
fn sources(m: &Module) -> Result<(Vec<(String, String)>, bool), String> {
    let train = m.train.as_ref().ok_or("no train block")?;
    let refused = if train.checkpoint.is_some() {
        "a model that starts from a file"
    } else if !train.frozen.is_empty() {
        "`freeze`"
    } else if train.accumulate > 1 {
        "`accumulate`"
    } else if train.answer_after.is_some() {
        "`lines`, use `tokens`"
    } else if train.grpo.is_some() {
        "`reward`"
    } else {
        ""
    };
    if !refused.is_empty() {
        return Err(format!("--target web does not support {refused}"));
    }
    let mut t = Trainer::for_plan(m, Weights::F32)?;
    let [batch, context] = t.shape;
    t.set_kv(m, context, DType::F32)?;
    // The model that reads one row, or the whole forward graph where that
    // cannot be made. Its scores then have a row for each token.
    let (reader, per_token) = match &t.kv {
        Ok(kv) => (kv.prefill.clone(), false),
        Err(_) => {
            let mut g = t.fwd.clone();
            g.outputs.retain(|o| o.name == "logits");
            (g, true)
        }
    };
    let (allow, notes) = frugl_plan::Allow::of(&train.allow);
    for n in notes {
        println!("{n}");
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
        return Err(format!(
            "this model needs {} and --target web has room for {}: use a smaller one",
            frugl_plan::fmt_bytes(bytes),
            frugl_plan::fmt_bytes(MOST_BYTES)
        ));
    }

    let params = m.graph.params.len();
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
                n => return Err(format!("--target web does not support `batch.{n}`")),
            };
        }
        Ok(s + "0")
    };
    let step_inputs = inputs(&t.step)?;
    let opt = m.step.as_ref().ok_or("no optimizer")?;
    let scalars: Vec<String> = (t.step.scalars.iter())
        .map(|s| match opt.values.iter().find(|(n, _)| *n == s.name) {
            Some((_, v)) => literal(*v, DType::F32),
            // As frugl_ir::dropout::run_seed.
            None if s.name == dropout::SEED => "(float)(run.seed & 0xFFFFFF)".into(),
            None => "(float)run.steps".into(),
        })
        .collect();
    let classes = (m.graph.nodes.iter())
        .filter_map(|n| match n.op {
            Op::SoftmaxXent { classes } => Some((classes, m.graph.ty(n.args[0]).shape[2])),
            _ => None,
        })
        .min();
    let (vocab, width) = classes.ok_or("the loss has no cross_entropy")?;
    let scores = (reader.graph.outputs.iter()).position(|o| o.name == "logits");
    let masked = m.graph.inputs.iter().any(|i| i.name == "mask");

    let mut h = String::new();
    for (name, value) in [
        ("ID", format!("\"FRUGLWEB{}\"", id(&m.graph, &step))),
        ("BATCH", batch.to_string()),
        ("CONTEXT", context.to_string()),
        ("VOCAB", vocab.to_string()),
        ("CLASSES", width.to_string()),
        ("MASKED", (masked as u8).to_string()),
        ("PARAMS", params.to_string()),
        ("SCORES", scores.expect("the logits").to_string()),
        ("SCORES_PER_TOKEN", (per_token as u8).to_string()),
        ("STEP_INPUTS", step_inputs),
        ("STEP_SCALARS", scalars.join(", ")),
        ("PREDICT_INPUTS", inputs(&reader.graph)?),
    ] {
        writeln!(h, "#define {name} {value}").unwrap();
    }
    let mut files = vec![
        ("web.h".to_string(), h),
        ("libc.h".into(), LIBC.into()),
        ("relaxed.h".into(), RELAXED.into()),
        ("model.c".into(), MODEL_C.into()),
    ];
    for header in ["math.h", "stdio.h", "stdlib.h", "string.h"] {
        files.push((header.into(), "#include \"libc.h\"\n".into()));
    }
    for (name, f) in [("step", &step), ("predict", &reader)] {
        let opts = Options {
            name: name.into(),
            emit_main: false,
            driver_scalars: Vec::new(),
            split: None,
        };
        let src = emit(&f.program, &f.plan.layout, &opts).map_err(|e| e.0)?;
        files.extend(src.files);
    }
    Ok((files, masked))
}

/// Tells programs apart in saved models: 16 hex digits of the hash of the
/// forward graph and of the tensors that a step keeps. Comments, names of
/// functions and the learning rate do not count.
fn id(fwd: &Graph, step: &Fit) -> String {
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
    hash.hex()[..16].to_string()
}

/// A folder that is removed when it goes out of scope.
struct TempDir(PathBuf);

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
    let sources = ["step.c", "predict.c", "model.c"];
    // Each compiler run takes a while and uses one core.
    let (plain, fast) = std::thread::scope(|s| {
        let fast = s.spawn(|| cc.run(&dir.0, &sources, "fast.wasm", true));
        let plain = cc.run(&dir.0, &sources, "plain.wasm", false);
        (plain, fast.join().unwrap())
    });
    let mut wasm = plain?;
    let fast = fast?;
    // A custom section: 0, its size, the length of its name, its name and
    // its bytes.
    wasm.push(0);
    leb(&mut wasm, 1 + FAST.len() + fast.len());
    leb(&mut wasm, FAST.len());
    wasm.extend(FAST.as_bytes());
    wasm.extend(fast);
    Ok(wasm)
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
        c.args(["-O2", "-msimd128", "-mbulk-memory"]);
        if relaxed {
            c.args(["-mrelaxed-simd", "-include", "relaxed.h"]);
        }
        c.args(["-ffreestanding", "-fno-math-errno", "-ffp-contract=off"]);
        c.args(["-w", "-I.", "-DFRUGL_GEMM_PORTABLE", "-DFRUGL_MR=4"]);
        c.args(["-DFRUGL_NO_THREADS", "-nostdlib", "-Wl,--no-entry"]);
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
