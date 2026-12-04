//! Compiles generated C with the system `cc`, runs it for several steps and
//! compares every output and every persistent tensor (params and optimizer
//! state, including their initial values) with the f32 interpreter. Each
//! graph is built with in-place updates, the planned memory layout and both GEMM
//! implementations where both exist. Tests pass with a note when no `cc` is
//! found.

use frugl_autodiff::build_template_step;
use frugl_codegen_c::{Options, emit};
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_ir::{DType, Graph, Leaf, Op, text};
use frugl_sched::{KernelProgram, Layout, schedule};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

/// Largest relative error accepted between C and the interpreter.
const TOL: f64 = 1e-5;

/// C builds and runs one at a time, to keep the machine's load low.
static CC: Mutex<()> = Mutex::new(());

fn have_cc() -> bool {
    Command::new("cc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// xorshift64*, for test inputs.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [-1, 1), with 2^-20 resolution so values are exact in f32.
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 44) as f64) / (1u64 << 19) as f64 - 1.0
    }

    fn below(&mut self, n: u64) -> f64 {
        (self.next() % n) as f64
    }
}

struct Case {
    name: &'static str,
    src: &'static str,
    steps: usize,
    seed: u64,
    /// Exclusive upper bound of each i32 input's values.
    int_bounds: &'static [(&'static str, u64)],
    scalars: &'static [(&'static str, f64)],
}

#[derive(Copy, Clone, Debug)]
enum GemmImpl {
    Portable,
    Accelerate,
}

/// One step's values of every input, as row-major f64.
type Feed = Vec<Vec<f64>>;

fn gen_feed(g: &Graph, case: &Case, rng: &mut Rng) -> Feed {
    g.inputs
        .iter()
        .map(|inp| {
            (0..inp.ty.elems())
                .map(|_| match inp.ty.dtype {
                    DType::F32 => rng.uniform(),
                    DType::I32 => {
                        let (_, n) = case
                            .int_bounds
                            .iter()
                            .find(|(name, _)| *name == inp.name)
                            .unwrap_or_else(|| panic!("no bound for i32 input `{}`", inp.name));
                        rng.below(*n)
                    }
                    DType::Bool => rng.below(2),
                    d => panic!("unsupported input dtype {d}"),
                })
                .collect()
        })
        .collect()
}

fn push_values(out: &mut Vec<u8>, dtype: DType, vals: &[f64]) {
    for &v in vals {
        match dtype {
            DType::F32 => out.extend((v as f32).to_ne_bytes()),
            DType::I32 => out.extend((v as i32).to_ne_bytes()),
            DType::Bool => out.push((v != 0.0) as u8),
            d => panic!("unsupported dtype {d}"),
        }
    }
}

/// Reads `elems` values of `dtype` from `bytes` at `*pos`.
fn read_values(bytes: &[u8], pos: &mut usize, dtype: DType, elems: usize) -> Vec<f64> {
    let size = dtype.size();
    let chunk = &bytes[*pos..*pos + elems * size];
    *pos += elems * size;
    chunk
        .chunks(size)
        .map(|c| match dtype {
            DType::F32 => f32::from_ne_bytes(c.try_into().unwrap()) as f64,
            DType::I32 => i32::from_ne_bytes(c.try_into().unwrap()) as f64,
            DType::Bool => c[0] as f64,
            d => panic!("unsupported dtype {d}"),
        })
        .collect()
}

/// Relative error of `c` against the reference `r`. Infinities and NaNs must
/// match exactly.
fn rel_err(c: f64, r: f64) -> f64 {
    if c == r || (c.is_nan() && r.is_nan()) {
        0.0
    } else if !c.is_finite() || !r.is_finite() {
        f64::INFINITY
    } else {
        (c - r).abs() / r.abs().max(f64::MIN_POSITIVE)
    }
}

/// The interpreter's values, in the order the C driver dumps them: initial
/// persistent tensors, then per step all outputs and persistent tensors.
fn reference(g: &Graph, case: &Case, feeds: &[Feed]) -> Vec<(String, Vec<f64>)> {
    let mut env = Env::<f32>::new(g, case.seed);
    let persistent = |env: &Env<f32>, step: usize, out: &mut Vec<(String, Vec<f64>)>| {
        let roots = g
            .params
            .iter()
            .enumerate()
            .filter(|(i, _)| env.params[*i].is_some())
            .map(|(i, p)| (Leaf::Param(i as u32), &p.name));
        let states = g
            .states
            .iter()
            .enumerate()
            .map(|(i, s)| (Leaf::State(i as u32), &s.name));
        for (leaf, name) in roots.chain(states) {
            let t = env.get(g, leaf).unwrap();
            out.push((format!("step {step} {name}"), t.to_f64()));
        }
    };
    let mut out = Vec::new();
    persistent(&env, 0, &mut out);
    for (step, feed) in feeds.iter().enumerate() {
        for (inp, vals) in g.inputs.iter().zip(feed) {
            env.set(g, &inp.name, Tensor::from_f64(inp.ty.shape.clone(), vals))
                .unwrap();
        }
        for (name, v) in case.scalars {
            env.set(g, name, Tensor::from_f64([], &[*v])).unwrap();
        }
        let outs = eval_graph(g, &mut env).unwrap();
        for (o, t) in g.outputs.iter().zip(outs) {
            out.push((format!("step {} output {}", step + 1, o.name), t.to_f64()));
        }
        persistent(&env, step + 1, &mut out);
    }
    out
}

/// The C driver's dump, split by the same tensors as [`reference`].
fn parse_dump(p: &KernelProgram, bytes: &[u8], steps: usize) -> Vec<Vec<f64>> {
    let mut pos = 0;
    let mut out = Vec::new();
    let mut read = |b: frugl_sched::BufferId, out: &mut Vec<Vec<f64>>| {
        let buf = p.buffer(b);
        out.push(read_values(bytes, &mut pos, buf.dtype, buf.elems));
    };
    for &b in &p.persistent {
        read(b, &mut out);
    }
    for _ in 0..steps {
        for (_, b) in &p.outputs {
            read(*b, &mut out);
        }
        for &b in &p.persistent {
            read(b, &mut out);
        }
    }
    assert_eq!(pos, bytes.len(), "dump has trailing bytes");
    out
}

fn run(cmd: &mut Command) {
    let out = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(
        out.status.success(),
        "{cmd:?} failed\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Compiles `<n>.c` and `<n>_main.c` in `dir` with one GEMM, runs `steps`
/// steps on `feed` and returns the driver's dump.
fn build_and_dump(
    dir: &Path,
    n: &str,
    steps: usize,
    seed: u64,
    scalars: &[(&str, f64)],
    feed: &Path,
    gemm: GemmImpl,
) -> Vec<u8> {
    let exe = dir.join(format!("{n}_{gemm:?}"));
    let dump = dir.join(format!("{n}_{gemm:?}.dump"));
    let mut cc = Command::new("cc");
    cc.current_dir(dir)
        .args([
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-O2",
        ])
        .args([format!("{n}.c"), format!("{n}_main.c")])
        .arg("-o")
        .arg(&exe)
        .args(["-lm", "-pthread"]);
    match gemm {
        GemmImpl::Portable => {
            cc.arg("-DFRUGL_GEMM_PORTABLE");
        }
        GemmImpl::Accelerate => {
            cc.args(["-framework", "Accelerate"]);
        }
    }
    run(&mut cc);
    let mut prog = Command::new(&exe);
    prog.args(["-q", "-n", &steps.to_string()])
        .args(["--seed", &seed.to_string()])
        .arg("--feed")
        .arg(feed)
        .arg("--dump")
        .arg(&dump);
    for (name, v) in scalars {
        prog.args(["--scalar", &format!("{name}={v}")]);
    }
    run(&mut prog);
    std::fs::read(&dump).unwrap()
}

/// Builds the graph with one GEMM and returns the largest errors.
fn run_c(
    dir: &Path,
    p: &KernelProgram,
    case: &Case,
    feed: &Path,
    expect: &[(String, Vec<f64>)],
    gemm: GemmImpl,
) -> Errors {
    let n = case.name;
    let dump = build_and_dump(dir, n, case.steps, case.seed, case.scalars, feed, gemm);
    let got = parse_dump(p, &dump, case.steps);
    assert_eq!(got.len(), expect.len());
    let (mut elem, mut norm) = (0.0f64, 0.0f64);
    for (c, (what, r)) in got.iter().zip(expect) {
        assert_eq!(c.len(), r.len(), "{n} {what}: length");
        let scale = r
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0f64, |m, v| m.max(v.abs()));
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let e = rel_err(cv, rv);
            let ne = if e == 0.0 || !rv.is_finite() {
                e
            } else {
                (cv - rv).abs() / scale.max(rv.abs()).max(f64::MIN_POSITIVE)
            };
            // The portable GEMM sums in the interpreter's order, so every
            // element must match. Accelerate sums in its own order, which
            // only bounds the error relative to the tensor's magnitude.
            let bound = match gemm {
                GemmImpl::Portable => e,
                GemmImpl::Accelerate => ne,
            };
            assert!(
                bound <= TOL,
                "{n} ({gemm:?}) {what}[{i}]: C {cv} vs interpreter {rv} (relative error {e:e}, to tensor max {ne:e})"
            );
            elem = elem.max(e);
            norm = norm.max(ne);
        }
    }
    Errors { elem, norm }
}

/// Largest error per element and relative to each tensor's largest value.
struct Errors {
    elem: f64,
    norm: f64,
}

fn check(case: Case) {
    if !have_cc() {
        eprintln!("{}: skipped, no `cc` found", case.name);
        return;
    }
    let g = text::parse(case.src).unwrap_or_else(|e| panic!("{}: {e}", case.name));
    g.validate().unwrap();
    let mut p = schedule(&g).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    frugl_plan::verify(&p, &layout).unwrap();
    let opts = Options {
        name: case.name.into(),
        emit_main: true,
    };
    let src = emit(&p, &layout, &opts).unwrap();

    let mut rng = Rng(0x9E37_79B9 ^ case.seed.wrapping_add(1));
    let feeds: Vec<Feed> = (0..case.steps)
        .map(|_| gen_feed(&g, &case, &mut rng))
        .collect();
    let mut feed_bytes = Vec::new();
    for f in &feeds {
        for (inp, vals) in g.inputs.iter().zip(f) {
            push_values(&mut feed_bytes, inp.ty.dtype, vals);
        }
        for s in &g.scalars {
            let v = case.scalars.iter().find(|(n, _)| *n == s.name).unwrap().1;
            push_values(&mut feed_bytes, DType::F32, &[v]);
        }
    }
    let expect = reference(&g, &case, &feeds);

    let dir: PathBuf =
        std::env::temp_dir().join(format!("frugl-c-{}-{}", std::process::id(), case.name));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &src.files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let feed = dir.join("feed.bin");
    std::fs::write(&feed, &feed_bytes).unwrap();

    let mut gemms = vec![GemmImpl::Portable];
    if cfg!(target_os = "macos") {
        gemms.push(GemmImpl::Accelerate);
    }
    for gemm in gemms {
        let err = {
            let _lock = CC.lock().unwrap_or_else(|e| e.into_inner());
            run_c(&dir, &p, &case, &feed, &expect, gemm)
        };
        eprintln!(
            "{}: {} kernels, {} steps, {gemm:?} GEMM: max relative error {:.1e} per element, {:.1e} to tensor max",
            case.name,
            p.kernels.len(),
            case.steps,
            err.elem,
            err.norm
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn mlp_trains_like_the_interpreter() {
    check(Case {
        name: "mlp",
        src: include_str!("../../../examples/mlp.fgir"),
        steps: 8,
        seed: 0,
        int_bounds: &[],
        scalars: &[("lr", 0.1)],
    });
}

#[test]
fn split_params_with_momentum() {
    check(Case {
        name: "split_momentum",
        src: include_str!("graphs/split_momentum.fgir"),
        steps: 6,
        seed: 7,
        int_bounds: &[],
        scalars: &[("lr", 0.05), ("mu", 0.9)],
    });
}

#[test]
fn updates_in_place_and_copied() {
    check(Case {
        name: "late_read",
        src: include_str!("graphs/late_read.fgir"),
        steps: 4,
        seed: 0,
        int_bounds: &[],
        scalars: &[("lr", 0.25)],
    });
}

#[test]
fn matmul_flags_batches_and_views() {
    check(Case {
        name: "matmul",
        src: include_str!("graphs/matmul.fgir"),
        steps: 2,
        seed: 1,
        int_bounds: &[],
        scalars: &[],
    });
}

#[test]
fn large_gemm_and_parallel_loops() {
    check(Case {
        name: "big",
        src: include_str!("graphs/big.fgir"),
        steps: 1,
        seed: 9,
        int_bounds: &[],
        scalars: &[],
    });
}

#[test]
fn elementwise_broadcast_cast_iota() {
    check(Case {
        name: "elementwise",
        src: include_str!("graphs/elementwise.fgir"),
        steps: 2,
        seed: 2,
        int_bounds: &[],
        scalars: &[("s", -1.5)],
    });
}

#[test]
fn reductions() {
    check(Case {
        name: "reduce",
        src: include_str!("graphs/reduce.fgir"),
        steps: 2,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    });
}

#[test]
fn softmax_and_causal_mask() {
    check(Case {
        name: "softmax",
        src: include_str!("graphs/softmax.fgir"),
        steps: 2,
        seed: 4,
        int_bounds: &[],
        scalars: &[],
    });
}

#[test]
fn softmax_xent_with_padding() {
    check(Case {
        name: "xent",
        src: include_str!("graphs/xent.fgir"),
        steps: 3,
        seed: 5,
        int_bounds: &[("tgt", 5)],
        scalars: &[],
    });
}

/// Long rows of widely spread logits, whose softmax sums lose their small
/// terms unless both backends add them in f64.
#[test]
fn softmax_xent_long_rows() {
    check(Case {
        name: "xent_long",
        src: include_str!("graphs/xent_long.fgir"),
        steps: 1,
        seed: 7,
        int_bounds: &[("tgt", 50000)],
        scalars: &[],
    });
}

#[test]
fn gather_and_scatter_add() {
    check(Case {
        name: "gather",
        src: include_str!("graphs/gather.fgir"),
        steps: 4,
        seed: 6,
        int_bounds: &[("idx", 5), ("idx1", 4)],
        scalars: &[("lr", 0.25)],
    });
}

#[test]
fn slice_pad_permute_reshape() {
    check(Case {
        name: "views",
        src: include_str!("graphs/views.fgir"),
        steps: 1,
        seed: 8,
        int_bounds: &[],
        scalars: &[],
    });
}

/// An out-of-range gather index fails the step instead of reading outside
/// the table.
#[test]
fn bad_index_fails_the_step() {
    if !have_cc() {
        eprintln!("bad_index: skipped, no `cc` found");
        return;
    }
    let g = text::parse(include_str!("graphs/gather.fgir")).unwrap();
    let p = schedule(&g).unwrap();
    let opts = Options {
        name: "badidx".into(),
        emit_main: true,
    };
    let src = emit(&p, &Layout::no_reuse(&p), &opts).unwrap();
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-badidx", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &src.files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    // idx = [0, 1, 2, 3, 4, 5]: the last index is out of range for 5 rows.
    let mut feed = Vec::new();
    push_values(&mut feed, DType::I32, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    push_values(&mut feed, DType::I32, &[0.0, 1.0, 2.0]);
    push_values(&mut feed, DType::F32, &[0.0; 24]);
    push_values(&mut feed, DType::F32, &[0.1]);
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let _lock = CC.lock().unwrap_or_else(|e| e.into_inner());
    run(Command::new("cc")
        .current_dir(&dir)
        .args(["-std=c99", "-O2", "-DFRUGL_GEMM_PORTABLE"])
        .args([
            "badidx.c",
            "badidx_main.c",
            "-o",
            "badidx",
            "-lm",
            "-pthread",
        ]));
    let out = Command::new(dir.join("badidx"))
        .args(["--feed", "feed.bin"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("failed with error 1"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Builds `g` with in-place updates and the planned layout, and as
/// scheduled with [`Layout::no_reuse`], runs both with the portable GEMM on
/// the same inputs and requires identical dumps. Every i32 input takes values below `int_bound`.
fn planned_matches_no_reuse(
    name: &str,
    g: &Graph,
    steps: usize,
    int_bound: u64,
    scalars: &[(&str, f64)],
) {
    if !have_cc() {
        eprintln!("{name}: skipped, no `cc` found");
        return;
    }
    let p = schedule(g).unwrap();
    let mut in_place = p.clone();
    let updates = frugl_plan::update_in_place(&mut in_place);
    assert_eq!(updates.done, updates.total);
    let planned = frugl_plan::plan(&in_place).layout;
    frugl_plan::verify(&in_place, &planned).unwrap();
    let no_reuse = Layout::no_reuse(&p);
    assert!(planned.transient_bytes < no_reuse.transient_bytes);

    let mut rng = Rng(0x5EED_0000 ^ steps as u64);
    let mut feed = Vec::new();
    for _ in 0..steps {
        for inp in &g.inputs {
            let vals: Vec<f64> = (0..inp.ty.elems())
                .map(|_| match inp.ty.dtype {
                    DType::F32 => rng.uniform(),
                    DType::I32 => rng.below(int_bound),
                    DType::Bool => rng.below(2),
                    d => panic!("unsupported input dtype {d}"),
                })
                .collect();
            push_values(&mut feed, inp.ty.dtype, &vals);
        }
        for s in &g.scalars {
            let v = scalars.iter().find(|(n, _)| *n == s.name).unwrap().1;
            push_values(&mut feed, DType::F32, &[v]);
        }
    }
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-{name}-reuse", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let feed_path = dir.join("feed.bin");
    std::fs::write(&feed_path, &feed).unwrap();
    let mut dumps = Vec::new();
    for (tag, p, layout) in [
        ("planned", &in_place, &planned),
        ("no_reuse", &p, &no_reuse),
    ] {
        let n = format!("{name}_{tag}");
        let opts = Options {
            name: n.clone(),
            emit_main: true,
        };
        for (file, text) in &emit(p, layout, &opts).unwrap().files {
            std::fs::write(dir.join(file), text).unwrap();
        }
        let _lock = CC.lock().unwrap_or_else(|e| e.into_inner());
        dumps.push(build_and_dump(
            &dir,
            &n,
            steps,
            1,
            scalars,
            &feed_path,
            GemmImpl::Portable,
        ));
    }
    assert!(
        dumps[0] == dumps[1],
        "{name}: planned and no_reuse layouts give different results"
    );
    eprintln!(
        "{name}: {steps} steps bit-identical, transient {} bytes planned, {} without reuse",
        planned.transient_bytes, no_reuse.transient_bytes
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn planned_layout_is_bit_identical_to_no_reuse() {
    let mlp = text::parse(include_str!("../../../examples/mlp.fgir")).unwrap();
    planned_matches_no_reuse("mlp_plan", &mlp, 4, 1, &[("lr", 0.1)]);
    let softmax = text::parse(include_str!("graphs/softmax.fgir")).unwrap();
    planned_matches_no_reuse("softmax_plan", &softmax, 2, 1, &[]);
    let split = text::parse(include_str!("graphs/split_momentum.fgir")).unwrap();
    planned_matches_no_reuse("split_plan", &split, 3, 1, &[("lr", 0.1), ("mu", 0.9)]);

    let m = frugl_front::compile(include_str!("../../../examples/tiny/tiny.frugl")).unwrap();
    let step = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap();
    let classes = step
        .graph
        .nodes
        .iter()
        .find_map(|n| match n.op {
            Op::SoftmaxXent { classes } => Some(classes as u64),
            _ => None,
        })
        .unwrap();
    planned_matches_no_reuse(
        "tiny_gpt_plan",
        &step.graph,
        3,
        classes,
        &[("lr", 1e-3), ("t", 1.0)],
    );
}

/// A GPT step large enough for the thread pool, which also splits single
/// GEMMs by tiles, gives the same bytes with 1 to 4 threads as a build
/// without threads.
#[test]
fn thread_count_does_not_change_results() {
    if !have_cc() {
        eprintln!("threads: skipped, no `cc` found");
        return;
    }
    let mut src = include_str!("../../../examples/tiny/tiny.frugl").to_string();
    for (from, to) in [
        ("const maxT = 16;", "const maxT = 32;"),
        ("const C = 32;", "const C = 128;"),
        ("const B = 8;", "const B = 10;"),
        ("const T = 16;", "const T = 32;"),
    ] {
        assert!(src.contains(from), "tiny.frugl has no `{from}`");
        src = src.replace(from, to);
    }
    let m = frugl_front::compile(&src).unwrap();
    let step = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap();
    let g = &step.graph;
    let mut p = schedule(g).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    let opts = Options {
        name: "threads".into(),
        emit_main: true,
    };
    let files = emit(&p, &layout, &opts).unwrap().files;
    let c = &files.iter().find(|f| f.0 == "threads.c").unwrap().1;
    assert!(c.matches("frugl_parallel(").count() > 50);
    assert!(c.contains("frugl_sgemm_split(&pool_"));

    let steps = 3;
    let mut rng = Rng(0x7468_7265_6164);
    let mut feed = Vec::new();
    for _ in 0..steps {
        for inp in &g.inputs {
            let vals: Vec<f64> = (0..inp.ty.elems()).map(|_| rng.below(30)).collect();
            push_values(&mut feed, inp.ty.dtype, &vals);
        }
        for s in &g.scalars {
            let v = match s.name.as_str() {
                "lr" => 1e-3,
                _ => 1.0,
            };
            push_values(&mut feed, DType::F32, &[v]);
        }
    }
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-threads", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let _lock = CC.lock().unwrap_or_else(|e| e.into_inner());
    let mut dumps = Vec::new();
    for (exe, threads) in [
        ("serial", None),
        ("pool", Some(1)),
        ("pool", Some(2)),
        ("pool", Some(3)),
        ("pool", Some(4)),
    ] {
        if !dir.join(exe).exists() {
            let mut cc = Command::new("cc");
            cc.current_dir(&dir)
                .args(["-std=c99", "-O2", "-DFRUGL_GEMM_PORTABLE"])
                .args(["threads.c", "threads_main.c", "-o", exe, "-lm", "-pthread"]);
            if threads.is_none() {
                cc.arg("-DFRUGL_NO_THREADS");
            }
            run(&mut cc);
        }
        let dump = dir.join("dump.bin");
        let mut prog = Command::new(dir.join(exe));
        prog.current_dir(&dir)
            .args([
                "-q",
                "-n",
                &steps.to_string(),
                "--feed",
                "feed.bin",
                "--dump",
            ])
            .arg(&dump);
        if let Some(n) = threads {
            prog.env("FRUGL_THREADS", n.to_string());
        }
        run(&mut prog);
        dumps.push((threads, std::fs::read(&dump).unwrap()));
    }
    for (threads, d) in &dumps[1..] {
        assert!(
            *d == dumps[0].1,
            "{threads:?} threads give different results than a build without threads"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Storing to bf16 and f16 rounds to nearest, ties to even, and loading
/// widens exactly, in C as in the interpreter: on ties, values just past a
/// tie, the largest finite values, infinities, NaN, signed zeros and
/// subnormals of f32, bf16 and f16, then random bit patterns. The bf16
/// copy is also read through a transposed view. Storing to i8 truncates
/// and saturates, with NaN stored as 0.
#[test]
fn bf16_f16_and_i8_round_trip_exactly() {
    const N: usize = 4096;
    let src = format!(
        "input x: f32[{N}]\n\
         %x = input(x) : f32[{N}]\n\
         %b = cast(%x) : bf16[{N}]\n\
         %y = cast(%b) : f32[{N}]\n\
         %b2 = reshape(%b) : bf16[64,64]\n\
         %bt = permute(%b2, perm=[1,0]) : bf16[64,64]\n\
         %yt = cast(%bt) : f32[64,64]\n\
         %h = cast(%x) : f16[{N}]\n\
         %z = cast(%h) : f32[{N}]\n\
         %c = cast(%x) : i8[{N}]\n\
         %i = cast(%c) : f32[{N}]\n\
         output y = %y\n\
         output yt = %yt\n\
         output z = %z\n\
         output i = %i\n"
    );
    let g = text::parse(&src).unwrap();
    g.validate().unwrap();
    let p = schedule(&g).unwrap();
    let narrow: Vec<DType> = p
        .buffers
        .iter()
        .map(|b| b.dtype)
        .filter(|d| matches!(d, DType::BF16 | DType::F16 | DType::I8))
        .collect();
    assert_eq!(narrow, [DType::BF16, DType::F16, DType::I8]);
    if !have_cc() {
        eprintln!("round trip: skipped, no `cc` found");
        return;
    }

    let mut bits: Vec<u32> = vec![
        0x0000_0000, // 0
        0x8000_0000, // -0
        0x3F80_0000, // 1
        0x3F80_8000, // 1 + 2^-8, a bf16 tie that rounds down to even
        0x3F81_8000, // 1 + 3 * 2^-8, a bf16 tie that rounds up to even
        0x3F80_8001, // just past a bf16 tie
        0x3F7F_FFFF, // just below 1
        0x3F80_1000, // 1 + 2^-11, an f16 tie that rounds down to even
        0x3F80_3000, // 1 + 3 * 2^-11, an f16 tie that rounds up to even
        0x7F7F_FFFF, // largest f32, bf16 infinity
        0xFF7F_FFFF,
        0x7F7F_7FFF, // largest f32 that rounds to a finite bf16
        0x7F80_0000, // infinity
        0xFF80_0000,
        0x7FC0_0000, // quiet NaN
        0xFFC0_0001,
        0x7F80_0001, // signalling NaN
        0x0000_0001, // smallest f32 subnormal
        0x0000_8000, // an f32 subnormal on a bf16 tie, rounds down
        0x0001_8000, // an f32 subnormal on a bf16 tie, rounds up
        0x007F_FFFF, // largest f32 subnormal, rounds up to a normal bf16
        0x8000_8001,
        0x477F_E000, // 65504, the largest f16
        0x477F_EFFF, // just below 65520
        0x477F_F000, // 65520, f16 infinity
        0x3880_0000, // 2^-14, the smallest normal f16
        0x387F_F000, // just below 2^-14, rounds up to it
        0x3380_0000, // 2^-24, the smallest f16 subnormal
        0x3300_0000, // 2^-25, an f16 tie that rounds to 0
        0x3300_0001, // just past it
        0x3340_0000, // 0.75 * 2^-24, rounds up to 2^-24
        0x33C0_0000, // 1.5 * 2^-24, a tie that rounds up to 2^-23
        0x3500_0000, // 2^-21, a multiple of 2^-24
        0x3501_0000, // between two f16 subnormals
        0xC02C_CCCD, // -2.7
        0x42FE_0000, // 127
        0x4300_0000, // 128, past the largest i8
        0xC300_0000, // -128, the smallest i8
        0xC301_0000, // -129
    ];
    let mut rng = Rng(0xB16);
    while bits.len() < N {
        bits.push(rng.next() as u32);
    }
    let feed: Vec<f64> = bits.iter().map(|&b| f32::from_bits(b) as f64).collect();
    let mut feed_bytes = Vec::new();
    push_values(&mut feed_bytes, DType::F32, &feed);
    let case = Case {
        name: "round_trip",
        src: "",
        steps: 1,
        seed: 0,
        int_bounds: &[],
        scalars: &[],
    };
    let expect = reference(&g, &case, &[vec![feed.clone()]]);

    let opts = Options {
        name: case.name.into(),
        emit_main: true,
    };
    let layout = frugl_plan::plan(&p).layout;
    let files = emit(&p, &layout, &opts).unwrap().files;
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-round-trip", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let feed_path = dir.join("feed.bin");
    std::fs::write(&feed_path, &feed_bytes).unwrap();
    let dump = {
        let _lock = CC.lock().unwrap_or_else(|e| e.into_inner());
        build_and_dump(&dir, case.name, 1, 0, &[], &feed_path, GemmImpl::Portable)
    };
    let got = parse_dump(&p, &dump, 1);
    assert_eq!(got.len(), expect.len());
    for (c, (what, r)) in got.iter().zip(&expect) {
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
            assert!(
                cb == rb || cv.is_nan() && rv.is_nan(),
                "{what}[{i}]: C {cb:#010x} vs interpreter {rb:#010x}"
            );
        }
    }
    // The values the C step stored, against rounding done by hand.
    let y = &got[got.len() - 4];
    let z = &got[got.len() - 2];
    let i = &got[got.len() - 1];
    let at = |v: &Vec<f64>, b: u32| v[bits.iter().position(|&x| x == b).unwrap()] as f32;
    assert_eq!(at(y, 0x3F80_8000), 1.0);
    assert_eq!(at(y, 0x3F81_8000).to_bits(), 0x3F82_0000);
    assert_eq!(at(y, 0x7F7F_FFFF), f32::INFINITY);
    assert_eq!(at(y, 0x7F7F_7FFF).to_bits(), 0x7F7F_0000);
    assert_eq!(at(y, 0x8000_0000).to_bits(), 0x8000_0000);
    assert_eq!(at(y, 0x0000_8000).to_bits(), 0);
    assert_eq!(at(y, 0x0001_8000).to_bits(), 0x0002_0000);
    assert_eq!(at(y, 0x007F_FFFF).to_bits(), 0x0080_0000);
    assert!(at(y, 0x7F80_0001).is_nan());
    assert_eq!(at(z, 0x3F80_1000), 1.0);
    assert_eq!(at(z, 0x477F_EFFF), 65504.0);
    assert_eq!(at(z, 0x477F_F000), f32::INFINITY);
    assert_eq!(at(z, 0x387F_F000), 2f32.powi(-14));
    assert_eq!(at(z, 0x3300_0000), 0.0);
    assert_eq!(at(z, 0x3300_0001), 2f32.powi(-24));
    assert_eq!(at(z, 0x33C0_0000), 2f32.powi(-23));
    assert!(at(z, 0x7FC0_0000).is_nan());
    assert_eq!(at(i, 0xC02C_CCCD), -2.0);
    assert_eq!(at(i, 0x42FE_0000), 127.0);
    assert_eq!(at(i, 0x4300_0000), 127.0);
    assert_eq!(at(i, 0xC300_0000), -128.0);
    assert_eq!(at(i, 0xC301_0000), -128.0);
    assert_eq!(at(i, 0x7F80_0000), 127.0);
    assert_eq!(at(i, 0x7FC0_0000), 0.0);
    std::fs::remove_dir_all(&dir).unwrap();
}
