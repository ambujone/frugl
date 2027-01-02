//! Builds graphs for CUDA, runs them for several steps and compares every
//! output and persistent tensor with the f32 interpreter, relative to each
//! tensor's largest value.
//!
//! Without a GPU the generated file is compiled as C (see `frugl_cuda.h`),
//! once with the threads of every kernel in order and once in reverse
//! order. Both must give the same bits, since a GPU runs them in any order.
//! With `FRUGL_CUDA_NVCC=1` the file is built with `nvcc` and runs on the
//! GPU, twice, and both runs must give the same bits. Tests pass with a
//! note when there is no `cc`, unless `FRUGL_REQUIRE_TOOLS=1` is set.

#[path = "../../frugl-codegen-c/tests/support/mod.rs"]
mod support;

#[allow(dead_code)]
#[path = "../../frugl-codegen-c/tests/differential/program.rs"]
mod program;

#[allow(dead_code)]
#[path = "../../frugl-codegen-c/tests/differential/run.rs"]
mod run;

#[path = "graphs/prompt.rs"]
mod prompt;

use frugl_autodiff::{
    Optimizer, StepOptions, Template, build_step, build_template_step, build_template_step_with,
};
use frugl_codegen_c::Options;
use frugl_codegen_cuda::{
    EMULATE_FLAGS, Launch, Widen, emit, emit_with, halves, kernels, launches, link_kernels,
    wide_bytes,
};
use frugl_ir::{DType, Graph, Phase, text};
use frugl_plan::{Waiting, cache_tables, prepare, prepare_waiting};
use frugl_sched::{
    Access, BufKind, Buffer, BufferId, Gemm, Inst, Kernel, KernelBody, KernelProgram, Layout,
    Limit, LoopNest, Matrix, Part, Pass, Reg, Store, Target, Way, schedule_for,
};
use run::{compare, interpret, scalar, sums_are_exact};
use std::collections::HashSet;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use support::*;

/// Largest error relative to the tensor's largest value when the kernels
/// run on the CPU. Only the order of additions in reductions that the
/// threads of a block split differs from the interpreter's.
const TOL: f64 = 1e-6;

/// The same on a GPU, where `exp`, `log`, `tanh`, `sin`, `cos` and `pow`
/// also round differently and cuBLAS adds the products of a GEMM in its
/// own order.
const GPU_TOL: f64 = 1e-5;

/// True if the tests build with `nvcc` and run on the GPU.
fn on_gpu() -> bool {
    std::env::var_os("FRUGL_CUDA_NVCC").is_some_and(|v| v == "1")
}

fn tol() -> f64 {
    if on_gpu() { GPU_TOL } else { TOL }
}

/// A new directory for the files of `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-cuda-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes `files` to `dir` and compiles the model `n` with its driver into
/// the program `exe`: with `nvcc`, or as C with the threads of each kernel
/// in order. The `other` way has the kernels and the host code compiled on
/// their own by `nvcc`, or the threads of the C in reverse order.
fn build(dir: &Path, n: &str, files: &[(String, String)], exe: &str, other: bool) {
    for (file, text) in files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let sources = [format!("{n}.cu"), format!("{n}_main.c")];
    if on_gpu() && other {
        std::fs::write(dir.join("kernels.c"), link_kernels([n].into_iter())).unwrap();
        for half in halves(n) {
            run(Command::new("nvcc").current_dir(dir).args(half.split(' ')));
        }
        run(Command::new("nvcc")
            .current_dir(dir)
            .args([&format!("{n}.cu.o"), "kernels.c", &sources[1]])
            .args(["-o", exe, "-lcublas"]));
        return;
    }
    if on_gpu() {
        run(Command::new("nvcc")
            .current_dir(dir)
            .args(["-O2", "--fmad=false"])
            .args(sources)
            .args(["-o", exe, "-lcublas"]));
        return;
    }
    let mut flags = EMULATE_FLAGS.to_vec();
    // The warnings of -O2 are the same for both ways and -O1 compiles sooner.
    let level = if other { "-O1" } else { "-O2" };
    flags.extend(["-Wall", "-Wextra", "-Werror", level]);
    // Kernels declare every register and accumulator, used or not.
    flags.extend(["-Wno-unused-variable", "-Wno-unused-but-set-variable"]);
    // gcc does not see that a thread's index is below the size of its block
    // and warns of sums past the end of shared memory.
    flags.push("-Wno-array-bounds");
    flags.extend(["-DFRUGL_GEMM_PORTABLE", "-ffp-contract=off"]);
    if other {
        flags.push("-DFRUGL_CUDA_REVERSE");
    }
    build_c(dir, &flags, &sources, exe, &["-lm"]);
}

/// The program `exe` built in `dir`, to run there. malloc fills the
/// memory it returns with nonzero bytes, as reused memory can hold, so a
/// model that reads an arena it did not set fails here too.
fn driver(dir: &Path, exe: &str) -> Command {
    let mut prog = Command::new(dir.join(exe));
    prog.current_dir(dir)
        .env("MallocScribble", "1")
        .env("MallocPreScribble", "1")
        .env("MALLOC_PERTURB_", "165");
    prog
}

/// Runs `steps` steps of the program `exe` built in `dir` on `feed.bin`
/// and returns the driver's dump, written to `file`.
fn dump(
    dir: &Path,
    exe: &str,
    steps: usize,
    seed: u64,
    scalars: &[(&str, f64)],
    file: &str,
    more: &[&str],
) -> Vec<u8> {
    let mut prog = driver(dir, exe);
    prog.args(["-q", "-n", &steps.to_string()])
        .args(["--seed", &seed.to_string()])
        .args(["--dump", file])
        .args(more);
    // The driver takes no empty feed.
    if std::fs::metadata(dir.join("feed.bin")).is_ok_and(|m| m.len() > 0) {
        prog.args(["--feed", "feed.bin"]);
    }
    for (name, v) in scalars {
        prog.args(["--scalar", &format!("{name}={v}")]);
    }
    run(&mut prog);
    std::fs::read(dir.join(file)).unwrap()
}

/// Builds the model `n` and returns its dump after `steps` steps. Fails
/// unless two builds give the same bits (see [`build`]).
fn build_and_dump(
    dir: &Path,
    n: &str,
    files: &[(String, String)],
    steps: usize,
    seed: u64,
    scalars: &[(&str, f64)],
) -> Vec<u8> {
    let _slot = slot();
    build(dir, n, files, n, false);
    let first = dump(dir, n, steps, seed, scalars, "1.dump", &[]);
    let other = format!("{n}_other");
    build(dir, n, files, &other, true);
    let second = dump(dir, &other, steps, seed, scalars, "2.dump", &[]);
    assert!(first == second, "{n}: two builds differ");
    first
}

fn options(name: &str) -> Options {
    Options {
        name: name.into(),
        emit_main: true,
        driver_scalars: Vec::new(),
        split: None,
    }
}

/// How many loop kernels of a build run which way and its GEMMs.
#[derive(Copy, Clone, PartialEq, Debug, Default)]
struct Counts {
    elementwise: usize,
    rows: usize,
    /// The ones of `rows` that take 32 rows a block.
    lanes: usize,
    threads: usize,
    scatters: usize,
    scans: usize,
    serial: usize,
    gemm: usize,
}

impl Counts {
    fn loops(self) -> usize {
        self.elementwise + self.rows + self.threads + self.scatters + self.scans + self.serial
    }
}

fn counts(p: &KernelProgram, layout: &Layout) -> Counts {
    let mut c = Counts::default();
    for l in launches(p, layout) {
        match l {
            Some(Launch::Elementwise) => c.elementwise += 1,
            Some(Launch::Rows { lanes, .. }) => {
                c.rows += 1;
                c.lanes += usize::from(lanes > 1);
            }
            Some(Launch::Threads) => c.threads += 1,
            Some(Launch::Scatter) => c.scatters += 1,
            Some(Launch::Scan) => c.scans += 1,
            Some(Launch::Serial) => c.serial += 1,
            None => c.gemm += 1,
        }
    }
    c
}

/// Checks `case` scheduled for a GPU.
fn check(case: Case) -> Counts {
    check_for(case, Target::Cuda, tol())
}

/// Checks `case` scheduled for `target`, with errors up to `tol`, and
/// returns how its kernels run.
fn check_for(case: Case, target: Target, tol: f64) -> Counts {
    check_with(case, target, tol, Widen::F32)
}

/// As [`check_for`], with the B of GEMMs widened as `widen` says.
fn check_with(case: Case, target: Target, tol: f64, widen: Widen) -> Counts {
    let g = text::parse(case.src).unwrap();
    g.validate().unwrap();
    let mut p = schedule_for(&g, target).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan_for(&p, target).layout;
    frugl_plan::verify(&p, &layout).unwrap();
    check_program(case, &g, &p, &layout, tol, widen)
}

/// As [`check_with`], with the step `g` scheduled as `p` and laid out.
fn check_program(
    case: Case,
    g: &Graph,
    p: &KernelProgram,
    layout: &Layout,
    tol: f64,
    widen: Widen,
) -> Counts {
    let counts = counts(p, layout);
    if !have_cc() {
        eprintln!("{}: not run, no `cc` found", case.name);
        return counts;
    }
    let src = emit_with(p, layout, &options(case.name), widen).unwrap();

    let mut rng = Rng(0x9E37_79B9 ^ case.seed.wrapping_add(1));
    let feeds: Vec<Feed> = (0..case.steps)
        .map(|_| gen_feed(g, &case, &mut rng))
        .collect();
    let expect = reference(g, &case, &feeds);
    let n = case.name;
    let dir = scratch(n);
    std::fs::write(dir.join("feed.bin"), feed_bytes(g, &case, &feeds)).unwrap();
    let bytes = build_and_dump(&dir, n, &src.files, case.steps, case.seed, case.scalars);
    let got = parse_dump(p, &bytes, case.steps);
    let err = errors(&got, &expect, |what, i, cv, rv, e| {
        assert!(
            e.norm <= tol,
            "{n} {what}[{i}]: CUDA {cv} vs interpreter {rv} (relative error {:e}, to tensor max {:e})",
            e.elem,
            e.norm
        );
    });
    eprintln!(
        "{n}: {counts:?}, {} steps, two runs identical: max relative error {:.1e} per element, {:.1e} to tensor max",
        case.steps, err.elem, err.norm
    );
    std::fs::remove_dir_all(&dir).unwrap();
    counts
}

#[test]
fn elementwise_broadcast_cast_iota() {
    let n = check(Case {
        name: "elementwise",
        src: include_str!("../../frugl-codegen-c/tests/graphs/elementwise.fgir"),
        steps: 2,
        seed: 2,
        int_bounds: &[],
        scalars: &[("s", -1.5)],
    });
    assert_eq!(n.serial, 0);
}

/// tanh of inputs up to 200 is finite and close to the CPU's.
#[test]
fn tanh_of_large_inputs() {
    let n = check(Case {
        name: "tanh",
        src: include_str!("../../frugl-codegen-metal/tests/graphs/tanh.fgir"),
        steps: 1,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
}

/// No dropout kernel runs on one thread and each drops the elements the
/// interpreter drops: a wrong mask bit would be an error of the size of
/// the element.
#[test]
fn dropout_masks_like_the_interpreter() {
    let n = check(Case {
        name: "dropout",
        src: include_str!("../../frugl-codegen-c/tests/graphs/dropout.fgir"),
        steps: 3,
        seed: 10,
        int_bounds: &[],
        scalars: &[("t", 5.0), ("r", 3.0)],
    });
    assert_eq!(n.serial, 0);
}

/// No kernel of random numbers runs on one thread and each makes the
/// interpreter's numbers, as dropout does with its masks.
#[test]
fn random_numbers_like_the_interpreter() {
    let n = check(Case {
        name: "random",
        src: include_str!("../../frugl-codegen-c/tests/graphs/random.fgir"),
        steps: 3,
        seed: 10,
        int_bounds: &[],
        scalars: &[("t", 5.0), ("r", 3.0)],
    });
    assert_eq!(n.serial, 0);
}

#[test]
fn slice_pad_permute_reshape() {
    let n = check(Case {
        name: "views",
        src: include_str!("../../frugl-codegen-c/tests/graphs/views.fgir"),
        steps: 1,
        seed: 8,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
}

#[test]
fn decay_scans() {
    let n = check(Case {
        name: "decay",
        src: include_str!("../../frugl-codegen-c/tests/graphs/decay.fgir"),
        steps: 1,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!((n.scans, n.serial), (8, 0));
}

#[test]
fn matmuls_add_to_a_buffer_or_a_copy() {
    check(Case {
        name: "matmul_add",
        src: include_str!("../../frugl-codegen-c/tests/graphs/matmul_add.fgir"),
        steps: 2,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    });
}

/// A matmul reads the f16 copy of a value that takes a product after it, also
/// of random numbers.
#[test]
fn products_go_into_a_copy_of_what_a_matmul_reads_in_f16() {
    let case = Case {
        name: "add_to_half",
        src: include_str!("../../frugl-sched/tests/add_to_half.fgir"),
        steps: 2,
        seed: 5,
        int_bounds: &[],
        scalars: &[("t", 5.0), ("r", 3.0)],
    };
    // Two values on the way to a product are rounded.
    check_for(case, Target::Cuda, 2.0 * ROUNDED_TOL);
}

/// The first step of a scan loads the state before any step stored it.
/// gcc 11 warns about that if the array is this short and nothing set it.
#[test]
fn decay_scans_with_a_short_state() {
    let n = check(Case {
        name: "short_state",
        src: include_str!("graphs/short_state.fgir"),
        steps: 1,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!((n.scans, n.serial), (3, 0));
}

/// Only the gradients of the inputs add into memory, so they alone are not
/// split over all their elements.
#[test]
fn conv2d() {
    let fwd = text::parse(include_str!(
        "../../frugl-codegen-c/tests/graphs/conv2d.fgir"
    ))
    .unwrap();
    let g = build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph;
    let n = check(Case {
        name: "conv2d",
        src: Box::leak(text::print(&g).into_boxed_str()),
        steps: 2,
        seed: 3,
        int_bounds: &[],
        scalars: &[("lr", 1e-4)],
    });
    assert_eq!(n.serial, 0);
}

#[test]
fn concat() {
    let n = check(Case {
        name: "concat",
        src: include_str!("../../frugl-codegen-c/tests/graphs/concat.fgir"),
        steps: 1,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
}

/// A training step whose gradients add pads, such as those of the halves
/// that RoPE turns. Each add computes the pads it reads in its own kernel.
#[test]
fn pad_sums_train_like_the_interpreter() {
    let fwd = text::parse(include_str!(
        "../../frugl-codegen-c/tests/graphs/pad_sum.fgir"
    ))
    .unwrap();
    let step = build_step(&fwd, "loss", Optimizer::Sgd).unwrap();
    let p = schedule_for(&step.graph, Target::Cuda).unwrap();
    assert!(p.kernels.iter().all(|k| !k.label.starts_with("pad ")));
    let src: &'static str = Box::leak(text::print(&step.graph).into_boxed_str());
    let n = check(Case {
        name: "pad_sum",
        src,
        steps: 3,
        seed: 4,
        int_bounds: &[],
        scalars: &[("lr", 0.01)],
    });
    assert_eq!(n.serial, 0);
}

/// Weights stored in q8 and q4: matmuls that read them as B, transposed
/// and as stored, and loops that read their codes.
#[test]
fn quantized_weights() {
    check(Case {
        name: "quant",
        src: include_str!("../../frugl-codegen-c/tests/graphs/quant.fgir"),
        steps: 2,
        seed: 3,
        int_bounds: &[("idx", 7)],
        scalars: &[],
    });
}

/// Weights stored in ternary, read in the same ways. f16 holds their values,
/// so a training step widens them to f16 as a prompt does.
#[test]
fn ternary_weights() {
    let src = include_str!("../../frugl-codegen-c/tests/graphs/ternary.fgir");
    let case = |name| Case {
        name,
        src,
        steps: 2,
        seed: 3,
        int_bounds: &[("idx", 24), ("pick", 5)],
        scalars: &[],
    };
    check_for(case("ternary"), Target::Cuda, GEMM_TOL);
    check_with(case("ternary_f16"), Target::Cuda, ROUNDED_TOL, Widen::F16);
    let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    for widen in [Widen::F16, Widen::F16Step] {
        let files = emit_with(&p, &Layout::no_reuse(&p), &options("ternary"), widen);
        let mut files = files.unwrap().files.into_iter();
        let cu = files.find(|f| f.0.ends_with(".cu")).unwrap().1;
        assert_eq!(
            cu.matches("    frugl_cuda_gemm_narrow(m_, 1, 5, ").count(),
            5
        );
    }
}

/// `src` with its q4 weights in fp4.
fn in_fp4(src: &str) -> &'static str {
    src.replace("q4[", "fp4[").leak()
}

/// As [`quantized_weights`] with fp4 in place of q4.
#[test]
fn fp4_weights() {
    check(Case {
        name: "fp4",
        src: in_fp4(include_str!(
            "../../frugl-codegen-c/tests/graphs/quant.fgir"
        )),
        steps: 2,
        seed: 3,
        int_bounds: &[("idx", 7)],
        scalars: &[],
    });
}

/// The same with A and B rounded to f16 for cuBLAS, as a prompt is read. A
/// training step keeps a q8 B in f32.
#[test]
fn quantized_weights_in_f16() {
    let src = include_str!("../../frugl-codegen-c/tests/graphs/quant.fgir");
    weights_in_f16("quant_f16", src, 2);
}

/// So does one in fp4, whose kernel that unpacks it is that of q4 with another
/// constant.
#[test]
fn fp4_weights_in_f16() {
    let src = include_str!("../../frugl-codegen-c/tests/graphs/quant.fgir");
    weights_in_f16("fp4_f16", in_fp4(src), 6);
}

/// Checks `src`, whose weights are in q8 and in the dtype that the runtime
/// calls `other`.
fn weights_in_f16(name: &'static str, src: &'static str, other: usize) {
    let count = |widen, call: &str| {
        let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
        let files = emit_with(&p, &Layout::no_reuse(&p), &options(name), widen);
        let mut files = files.unwrap().files.into_iter();
        let cu = files.find(|f| f.0.ends_with(".cu")).unwrap().1;
        cu.matches(&format!("    frugl_cuda_gemm_narrow(m_, {call}, "))
            .count()
    };
    for q in [1, other] {
        let step = if q == 1 { 0 } else { 1 };
        let gemms = count(Widen::F16, &format!("1, {q}"));
        assert!(gemms > 0);
        assert_eq!(count(Widen::F16Step, &format!("{step}, {q}")), gemms);
    }
    let case = Case {
        name,
        src,
        steps: 2,
        seed: 3,
        int_bounds: &[("idx", 7)],
        scalars: &[],
    };
    check_with(case, Target::Cuda, ROUNDED_TOL, Widen::F16);
}

/// Weights in q4 with a LoRA update, unpacked to f16 with the update added:
/// read transposed and as stored, with factors stored either way.
#[test]
fn quantized_weights_with_their_lora_update_in_f16() {
    let src = "param w: q4[2,48,64] = normal(0.1)\n\
               param a: f32[2,4,64] = normal(0.2)\n\
               param b: f32[2,48,4] = normal(0.2)\n\
               param c: f32[48,4] = normal(0.2)\n\
               param d: f32[4,64] = normal(0.2)\n\
               input x: f32[12,64]\n\
               %x = input(x) : f32[12,64]\n\
               %w = param(w) : q4[2,48,64]\n\
               %wf = cast(%w) : f32[2,48,64]\n\
               %a = param(a) : f32[2,4,64]\n\
               %b = param(b) : f32[2,48,4]\n\
               %c = param(c) : f32[48,4]\n\
               %d = param(d) : f32[4,64]\n\
               %w0 = slice(%wf, start=[0,0,0], end=[1,48,64]) : f32[1,48,64]\n\
               %w1 = slice(%wf, start=[1,0,0], end=[2,48,64]) : f32[1,48,64]\n\
               %a1 = slice(%a, start=[1,0,0], end=[2,4,64]) : f32[1,4,64]\n\
               %b1 = slice(%b, start=[1,0,0], end=[2,48,4]) : f32[1,48,4]\n\
               %v0 = reshape(%w0) : f32[48,64]\n\
               %v1 = reshape(%w1) : f32[48,64]\n\
               %am = reshape(%a1) : f32[4,64]\n\
               %bm = reshape(%b1) : f32[48,4]\n\
               %y = matmul(%x, %v1, tb) : f32[12,48]\n\
               %t = matmul(%x, %am, tb) : f32[12,4]\n\
               %u = matmul(%t, %bm, tb) : f32[12,48]\n\
               %two = const(2.0) : f32[12,48]\n\
               %s = mul(%u, %two) : f32[12,48]\n\
               %z = add(%y, %s) : f32[12,48]\n\
               %h = tanh(%z) : f32[12,48]\n\
               %k = matmul(%h, %v0) : f32[12,64]\n\
               %p = matmul(%h, %c) : f32[12,4]\n\
               %q = matmul(%p, %d) : f32[12,64]\n\
               %r = add(%k, %q) : f32[12,64]\n\
               output z = %z\n\
               output r = %r\n";
    let g = text::parse(src).unwrap();
    let mut p = schedule_for(&g, Target::Cuda).unwrap();
    let bytes = 2 * 48 * 64;
    assert_eq!(frugl_sched::unpack(&mut p, 1 << 20, 64), 2 * bytes);
    let gemms = |k: &&Arc<Kernel>| matches!(k.body, KernelBody::Gemm(_));
    assert_eq!(p.kernels.iter().filter(gemms).count(), 2);
    let case = Case {
        name: "lora_f16",
        src,
        steps: 2,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    };
    let layout = Layout::no_reuse(&p);
    check_program(case, &g, &p, &layout, ROUNDED_TOL, Widen::F16);
}

/// Weights stored in f16: matmuls that read them as B, transposed and as
/// stored, and loops that read their values. cuBLAS reads them where they
/// lie with A in f16, as a prompt is read and as a training step runs, and
/// widened to f32 otherwise.
#[test]
fn f16_weights() {
    let case = || Case {
        name: "f16_weights",
        src: include_str!("../../frugl-codegen-c/tests/graphs/f16_weights.fgir"),
        steps: 2,
        seed: 3,
        int_bounds: &[("idx", 7)],
        scalars: &[],
    };
    let cu = |widen| {
        let p = schedule_for(&text::parse(case().src).unwrap(), Target::Cuda).unwrap();
        let files = emit_with(&p, &Layout::no_reuse(&p), &options("f16_weights"), widen);
        let cu = files
            .unwrap()
            .files
            .into_iter()
            .find(|f| f.0.ends_with(".cu"));
        cu.unwrap().1
    };
    assert_eq!(
        cu(Widen::F32)
            .matches("    frugl_cuda_gemm_f16(m_, ")
            .count(),
        5
    );
    assert_eq!(
        cu(Widen::F16)
            .matches("    frugl_cuda_gemm_half(m_, ")
            .count(),
        5
    );
    assert_eq!(cu(Widen::F16), cu(Widen::F16Step));
    check_with(case(), Target::Cuda, tol(), Widen::F32);
    check_with(case(), Target::Cuda, ROUNDED_TOL, Widen::F16);
}

/// A value that frozen weights, trained ones and a gradient multiply has one
/// copy in f16, which all three matmuls read. It has a scale of its own, so
/// small and large values keep as many bits as others.
#[test]
fn matmuls_share_an_activation_of_any_size_in_f16() {
    for frozen in ["f16", "bf16", "q4", "fp4"] {
        for (size, by) in [("small", "2e-9"), ("mid", "1.0"), ("large", "2e9")] {
            let src: &str = format!(
                "param f: {frozen}[12,32] = normal(0.1)\n\
                 param w: f32[12,32] = normal(0.1)\n\
                 input x: f32[64,32]\n\
                 input d: f32[64,12]\n\
                 %x = input(x) : f32[64,32]\n\
                 %d = input(d) : f32[64,12]\n\
                 %f = param(f) : {frozen}[12,32]\n\
                 %w = param(w) : f32[12,32]\n\
                 %by = const({by}) : f32[64,32]\n\
                 %sized = mul(%x, %by) : f32[64,32]\n\
                 %e = exp(%x) : f32[64,32]\n\
                 %h = mul(%sized, %e) : f32[64,32]\n\
                 %wide = cast(%f) : f32[12,32]\n\
                 %z = matmul(%h, %wide, tb) : f32[64,12]\n\
                 %y = matmul(%h, %w, tb) : f32[64,12]\n\
                 %g = matmul(%d, %h, ta) : f32[12,32] loc(\"\", phase=bwd)\n\
                 output z = %z\n\
                 output y = %y\n\
                 output g = %g\n"
            )
            .leak();
            let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
            let gemms = p.kernels.iter().filter_map(|k| match &k.body {
                KernelBody::Gemm(g) => Some(g),
                _ => None,
            });
            let h: Vec<BufferId> = (gemms.flat_map(|g| [&g.a, &g.b]))
                .filter(|m| m.dtype == DType::F16 && p.buffer(m.buf).kind == BufKind::Temp)
                .map(|m| m.buf)
                .collect();
            assert_eq!(h, [h[0]; 3]);
            let case = Case {
                name: format!("shared_{frozen}_{size}").leak(),
                src,
                steps: 2,
                seed: 3,
                int_bounds: &[],
                scalars: &[],
            };
            check_with(case, Target::Cuda, ROUNDED_TOL, Widen::F16Step);
            // A loop of the backward pass that reads it keeps it in f32, so
            // it gets no copy.
            let kept = "%l = neg(%h) : f32[64,32] loc(\"\", phase=bwd)\noutput l = %l\n";
            let p = schedule_for(
                &text::parse(&(src.to_string() + kept)).unwrap(),
                Target::Cuda,
            );
            let f16 = |b: &frugl_sched::Buffer| b.dtype == DType::F16 && b.kind == BufKind::Temp;
            assert!(!p.unwrap().buffers.iter().any(f16));
        }
    }
}

/// The matmuls of attention in a step with frozen weights read f16. The softmax
/// has no other copy, though its gradient reads it too. Each of its rows is
/// almost sure of one element, so that gradient is a small difference. The other
/// values have scales, so they may be smaller or larger than what f16 holds.
/// A softmax that is computed again for its gradient alone is in f16 too. The
/// scores stay in f32, so a softmax of scores over 65504 is still right.
// Slow: the emulated GEMMs take 400 million products in each of four steps.
#[test]
fn matmuls_of_heads_read_f16() {
    let again = "%p2 = softmax(%s) : f32[16,256,256] loc(\"\", phase=recompute)\n";
    let sizes = [
        ("small", 2e-9, 10.0, "", "%p"),
        ("large", 2e9, 10.0, "", "%p"),
        ("again", 1.0, 10.0, again, "%p2"),
        ("sure", 1.0, 1e6, "", "%p"),
    ];
    for (size, by, own, again, p2) in sizes {
        // Of a product with a constant a GEMM reads the other factor, so each
        // large or small value is multiplied once more.
        let c = 0.125 / by;
        let src: &str = format!(
            "param f: f16[8,64] = normal(0.1)\n\
             input x: f32[16,256,64]\n\
             input y: f32[16,256,64]\n\
             input d: f32[16,256,64]\n\
             %x = input(x) : f32[16,256,64]\n\
             %y = input(y) : f32[16,256,64]\n\
             %d = input(d) : f32[16,256,64]\n\
             %f = param(f) : f16[8,64]\n\
             %w = cast(%f) : f32[8,64]\n\
             %z = matmul(%x, %w, tb) : f32[16,256,8]\n\
             %by = const({by:e}) : f32[16,256,64]\n\
             %yby = mul(%y, %by) : f32[16,256,64]\n\
             %q = mul(%yby, %x) : f32[16,256,64]\n\
             %k = exp(%x) : f32[16,256,64]\n\
             %v = mul(%yby, %y) : f32[16,256,64]\n\
             %qk = matmul(%q, %k, tb) : f32[16,256,256]\n\
             %c = const({c:e}) : f32[16,256,256]\n\
             %qkc = mul(%qk, %c) : f32[16,256,256]\n\
             %i = iota(axis=1) : i32[16,256,256]\n\
             %j = iota(axis=2) : i32[16,256,256]\n\
             %own = eq(%i, %j) : bool[16,256,256]\n\
             %ten = const({own:e}) : f32[16,256,256]\n\
             %none = const(0) : f32[16,256,256]\n\
             %add = where(%own, %ten, %none) : f32[16,256,256]\n\
             %s = add(%qkc, %add) : f32[16,256,256]\n\
             %p = softmax(%s) : f32[16,256,256]\n\
             %o = matmul(%p, %v) : f32[16,256,64]\n\
             %dt = tanh(%d) : f32[16,256,64] loc(\"\", phase=bwd)\n\
             %dby = mul(%dt, %by) : f32[16,256,64] loc(\"\", phase=bwd)\n\
             %do = mul(%dby, %y) : f32[16,256,64] loc(\"\", phase=bwd)\n\
             %dp = matmul(%do, %v, tb) : f32[16,256,256] loc(\"\", phase=bwd)\n\
             %dv = matmul(%p, %do, ta) : f32[16,256,64] loc(\"\", phase=bwd)\n\
             {again}\
             %ds = softmax_bwd({p2}, %dp) : f32[16,256,256] loc(\"\", phase=bwd)\n\
             %dq = matmul(%ds, %k) : f32[16,256,64] loc(\"\", phase=bwd)\n\
             %dk = matmul(%ds, %q, ta) : f32[16,256,64] loc(\"\", phase=bwd)\n\
             output z = %z\n\
             output o = %o\n\
             output dv = %dv\n\
             output dq = %dq\n\
             output dk = %dk\n"
        )
        .leak();
        let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
        let of = |k: &KernelBody| match k {
            KernelBody::Gemm(g) => Some([g.a.clone(), g.b.clone()]),
            _ => None,
        };
        let heads = p.kernels.iter().filter_map(|k| of(&k.body));
        let heads: Vec<_> = heads.filter(|m| m[1].dtype == DType::F16).collect();
        // One of them multiplies by the frozen weights.
        assert_eq!(heads.len(), 1 + 6);
        // The softmax, which two of them read, the weights and what they multiply.
        let names = heads.iter().flatten().map(|m| &p.buffer(m.buf).name);
        assert_eq!(names.filter(|n| !n.ends_with(" in f16")).count(), 2 + 2);
        let softmaxes = p
            .kernels
            .iter()
            .filter(|k| k.label.starts_with("softmax f32"));
        let made: Vec<_> = softmaxes.flat_map(|k| k.writes()).collect();
        assert_eq!(made.len(), 1 + !again.is_empty() as usize);
        assert!(made.iter().all(|b| p.buffer(*b).dtype == DType::F16));
        let case = Case {
            name: format!("heads_{size}").leak(),
            src,
            steps: 1,
            seed: 3,
            int_bounds: &[],
            scalars: &[],
        };
        // Up to four values on the way to a gradient are rounded.
        check_with(case, Target::Cuda, 4.0 * ROUNDED_TOL, Widen::F16Step);
    }
}

/// Two matmuls of one large matrix by thin ones, as the gradients of the two
/// factors of a LoRA are, and one by weights stored as `frozen`. A kernel of `by`
/// makes the large matrix and one of the thin ones. The matmul `y` of another
/// matrix by the weights comes first, or between two of the others as `y_at`
/// says. Rows and columns fill their last tile in part.
fn thin_step(frozen: &str, by: &str, y_at: usize) -> String {
    let mut products = vec![
        "%p = matmul(%h, %b) : f32[200,12]\n",
        "%q = matmul(%h, %d, ta) : f32[608,12]\n",
        "%z = matmul(%h, %w, tb) : f32[200,40]\n",
    ];
    products.insert(y_at, "%y = matmul(%x, %w, tb) : f32[200,40]\n");
    let products = products.concat();
    format!(
        "param f: {frozen}[40,608] = normal(0.1)\n\
         param b: f32[608,12] = normal(0.1)\n\
         input x: f32[200,608]\n\
         input e: f32[200,12]\n\
         %x = input(x) : f32[200,608]\n\
         %e = input(e) : f32[200,12]\n\
         %b = param(b) : f32[608,12]\n\
         %f = param(f) : {frozen}[40,608]\n\
         %w = cast(%f) : f32[40,608]\n\
         %u = exp(%x) : f32[200,608]\n\
         {by}\
         {products}\
         output p = %p\n\
         output q = %q\n\
         output z = %z\n\
         output y = %y\n"
    )
}

/// `h` and `d` of [`thin_step`], both times `by`, which a value multiplied
/// last keeps out of the factor of the matmuls.
fn times(by: &str) -> String {
    format!(
        "%by = const({by}) : f32[200,608]\n\
         %sized = mul(%x, %by) : f32[200,608]\n\
         %h = mul(%sized, %u) : f32[200,608]\n\
         %of = const({by}) : f32[200,12]\n\
         %small = mul(%e, %of) : f32[200,12]\n\
         %g = exp(%e) : f32[200,12]\n\
         %d = mul(%small, %g) : f32[200,12]\n"
    )
}

fn check_thin(name: String, src: String) {
    let case = Case {
        name: name.leak(),
        src: src.leak(),
        steps: 2,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    };
    check_with(case, Target::Cuda, ROUNDED_TOL, Widen::F16Step);
}

/// The calls of `name` in the code of [`thin_step`] `src`.
fn calls_of(src: &str, name: &str) -> Vec<String> {
    let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    let files = emit_with(&p, &Layout::no_reuse(&p), &options("thin"), Widen::F16Step);
    let files = files.unwrap().files;
    let (_, cu) = files.iter().find(|f| f.0.ends_with(".cu")).unwrap();
    let lines = cu.lines().filter(|l| l.starts_with("    frugl_cuda_"));
    let calls = lines.flat_map(|l| l.trim().split("; "));
    let of = calls.filter(|c| c.starts_with(&format!("{name}(m_, ")));
    of.map(|c| c.trim_end_matches(';').to_string()).collect()
}

/// In a step with frozen weights that are multiplied in f16, the thin matmuls
/// and that of the weights read one copy of the large matrix in f16, whether
/// other matmuls run between them or not. It has a scale of its own and so do
/// the thin matrices, so values of any size keep their bits.
#[test]
fn thin_matmuls_read_the_f16_copy_of_the_weights() {
    for (i, (frozen, by, y_at)) in [
        ("f16", "2e-9", 0),
        ("f16", "1e-7", 2),
        ("f16", "0.0", 2),
        ("f16", "2e9", 1),
        ("bf16", "1e-7", 2),
        ("q4", "2e9", 1),
    ]
    .into_iter()
    .enumerate()
    {
        let src = thin_step(frozen, &times(by), y_at);
        // Whether the copy was there: it was not for the first thin matmul.
        let thin = calls_of(&src, "frugl_cuda_thin");
        let known: Vec<bool> = thin.iter().map(|c| c.contains("(m_, 1, ")).collect();
        assert_eq!(
            known,
            if y_at == 1 {
                &[false, true][..]
            } else {
                &[false]
            }
        );
        assert_eq!(calls_of(&src, "frugl_cuda_gemm_thin").len(), 2);
        let name = match frozen {
            "f16" => "frugl_cuda_gemm_half",
            _ => "frugl_cuda_gemm_narrow",
        };
        let weights = calls_of(&src, name);
        let known: Vec<bool> = (weights.iter())
            .map(|c| c.ends_with(", 1)") || c.ends_with(", 1, 0)"))
            .collect();
        assert_eq!(known, [false, true]);
        assert!(calls_of(&src, "frugl_cuda_tiles").is_empty());
        check_thin(format!("thin_{frozen}_{i}"), src);
    }
    // A copy of 200 x 608 values, with 16 values of factors after it, stays
    // while `y` rounds as large a matrix, whose factors take 5.
    let src = thin_step("f16", &times("1.0"), 2);
    let p = schedule_for(&text::parse(&src).unwrap(), Target::Cuda).unwrap();
    let copy = 2 * 200 * 608;
    assert_eq!(wide_bytes(&p, Widen::F16Step), 2 * copy + 4 * (16 + 5));
}

/// An infinity in the large matrix gives the infinities that it gives in f32
/// and leaves all other products as they are.
#[test]
fn thin_matmuls_in_f16_keep_an_infinity() {
    let one = "%v = mul(%x, %u) : f32[200,608]\n\
               %i = iota(axis=0) : i32[200,608]\n\
               %j = iota(axis=1) : i32[200,608]\n\
               %r = const(130) : i32[200,608]\n\
               %c = const(7) : i32[200,608]\n\
               %ir = eq(%i, %r) : bool[200,608]\n\
               %jc = eq(%j, %c) : bool[200,608]\n\
               %inf = const(inf) : f32[200,608]\n\
               %s = where(%ir, %inf, %v) : f32[200,608]\n\
               %h = where(%jc, %s, %v) : f32[200,608]\n\
               %d = exp(%e) : f32[200,12]\n";
    let src = thin_step("f16", one, 2);
    assert_eq!(calls_of(&src, "frugl_cuda_gemm_thin").len(), 2);
    check_thin("thin_infinity".into(), src);
}

/// Without weights that are multiplied in f16 the thin matmuls stay in f32 and
/// run as one kernel over the large matrix.
#[test]
fn thin_matmuls_of_a_step_in_f32_read_their_matrix_once() {
    for (size, by) in [("small", "2e-9"), ("large", "2e9")] {
        let src = thin_step("q8", &times(by), 2);
        assert_eq!(calls_of(&src, "frugl_cuda_tiles").len(), 1);
        assert_eq!(calls_of(&src, "frugl_cuda_gemm_tiles").len(), 2);
        assert!(calls_of(&src, "frugl_cuda_gemm_thin").is_empty());
        check_thin(format!("tiles_{size}"), src);
    }
}

/// The gradient of the logits is stored in f16 at a scale that is known before
/// it, from the gradients of the losses. It keeps its values where every row
/// is sure of its target, here with losses near 1e-7.
#[test]
fn the_gradient_of_sure_logits_keeps_its_values_in_f16() {
    let src = "param w: f16[2048,32] = normal(0.1)
input t: i32[16]
input d: f32[16]
input z: f32[16,2048]
%z = input(z) : f32[16,2048]
%n = param(w) : f16[2048,32]
%w = cast(%n) : f32[2048,32]
%t = input(t) : i32[16]
%d = input(d) : f32[16]
%j = iota(axis=1) : i32[16,2048]
%t1 = reshape(%t) : i32[16,1]
%tb = broadcast(%t1) : i32[16,2048]
%h = eq(%j, %tb) : bool[16,2048]
%big = const(24.0) : f32[16,2048]
%l = where(%h, %big, %z) : f32[16,2048]
%o = softmax_xent(%l, %t, classes=2048) : f32[16]
%g = softmax_xent_bwd(%l, %t, %d, classes=2048) : f32[16,2048] loc(\"\", phase=bwd)
%y = matmul(%g, %w) : f32[16,32] loc(\"\", phase=bwd)
output o = %o
output y = %y
";
    let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    let half = |b: &Buffer| b.dtype == DType::F16 && b.elems == 16 * 2048;
    assert_eq!(p.buffers.iter().filter(|b| half(b)).count(), 1);
    let case = Case {
        name: "sure",
        src,
        steps: 1,
        seed: 5,
        int_bounds: &[("t", 2048)],
        scalars: &[],
    };
    check_with(case, Target::Cuda, 1e-3, Widen::F16Step);
}

/// The matmuls of a model that generates text with q8 or q4 weights, of
/// few rows of C and a transposed B, run as kernels that read the codes
/// and widen nothing for cuBLAS. Their sums of thousands of products are
/// added in another order than the interpreter's.
#[test]
fn quantized_matrix_vector_products() {
    let src = include_str!("graphs/quant_rows.fgir");
    let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    let layout = frugl_plan::plan(&p).layout;
    let files = emit(&p, &layout, &options("quant_rows")).unwrap().files;
    let (_, cu) = files.iter().find(|(f, _)| f == "quant_rows.cu").unwrap();
    assert!(!cu.contains("frugl_cuda_gemm_narrow("));
    // The kernels that take eight columns of C at once and four.
    assert!(cu.contains("(live7_ ? ") && cu.contains("s1_3 = s1_3 + "));
    // Those for q4 multiply whole numbers, for one row of A and for two.
    assert!(cu.contains("frugl_cuda_q4_dot(y7_0, &w0)"));
    assert!(cu.contains("frugl_cuda_q4_dot(y3_0, &w1)"));
    // A lane loads its blocks of B before the block of A.
    let (b, a) = (
        "frugl_load_u4((const uint16_t *)(b + ",
        "frugl_load_f4(a + ",
    );
    assert!(cu.find(b).unwrap() < cu.find(a).unwrap());
    let n = check_for(
        Case {
            name: "quant_rows",
            src,
            steps: 2,
            seed: 5,
            int_bounds: &[],
            scalars: &[],
        },
        Target::Cuda,
        GEMM_TOL,
    );
    assert_eq!(n.gemm, 10);
}

/// The same with fp4 in place of q4, whose products are not whole numbers.
#[test]
fn fp4_matrix_vector_products() {
    let src = in_fp4(include_str!("graphs/quant_rows.fgir"));
    let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    let layout = frugl_plan::plan(&p).layout;
    let files = emit(&p, &layout, &options("fp4_rows")).unwrap().files;
    let (_, cu) = files.iter().find(|(f, _)| f == "fp4_rows.cu").unwrap();
    assert!(!cu.contains("frugl_cuda_gemm_narrow(") && !cu.contains("frugl_cuda_q4_dot("));
    assert!(cu.contains("(float)frugl_fp4_code((int)(y0.x >> 4 & 15u))"));
    let n = check_for(
        Case {
            name: "fp4_rows",
            src,
            steps: 2,
            seed: 5,
            int_bounds: &[],
            scalars: &[],
        },
        Target::Cuda,
        GEMM_TOL,
    );
    assert_eq!(n.gemm, 10);
}

/// The kernels of a step without inputs that do not wait for each other
/// share a launch. A store that must not follow a bad index waits for the
/// store that checks it.
#[test]
fn independent_kernels_share_a_launch() {
    let src = include_str!("graphs/together.fgir");
    let mut p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan_for(&p, Target::Cuda).layout;
    let files = emit(&p, &layout, &options("together")).unwrap().files;
    let (_, cu) = files.iter().find(|(f, _)| f == "together.cu").unwrap();
    // The labels of the kernels of each launch.
    let mut launches: Vec<Vec<&str>> = vec![Vec::new()];
    for line in cu.lines().map(str::trim) {
        if let Some((_, label)) = line.strip_prefix("/* k").and_then(|l| l.split_once(": ")) {
            launches.last_mut().unwrap().push(label);
        } else if line.starts_with("FRUGL_RUN(") {
            launches.push(Vec::new());
        }
    }
    let of = |what: &str| -> Vec<usize> {
        let has = |l: &&Vec<&str>| l.iter().filter(|k| k.contains(what)).count();
        launches
            .iter()
            .map(|l| has(&l))
            .filter(|&n| n > 0)
            .collect()
    };
    assert_eq!(of("matmul"), [2, 2], "{launches:?}");
    assert_eq!(of("put_along_axis"), [1, 1], "{launches:?}");
    // NVRTC gets the kernels one by one, each with all of its body.
    for (name, text) in kernels(cu) {
        let count = |c: char| text.matches(c).count();
        assert_eq!(count('{'), count('}'), "{name} is cut");
    }
    let n = check_for(
        Case {
            name: "together",
            src,
            steps: 3,
            seed: 6,
            int_bounds: &[],
            scalars: &[],
        },
        Target::Cuda,
        GEMM_TOL,
    );
    assert_eq!(n.gemm, 4);
}

/// A loop that changes a state in place runs once in a launch that it shares
/// with a softmax, whose threads wait for each other.
#[test]
fn a_loop_runs_once_next_to_waiting_threads() {
    let src = "state h: f32[1,300000] = normal(1.0)
state s: f32[1,256] = normal(1.0)
%h = state(h) : f32[1,300000]
%hn = tanh(%h) : f32[1,300000]
%s = state(s) : f32[1,256]
%p = softmax(%s) : f32[1,256]
update h = %hn
update s = %p
output p = %p
";
    let mut p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan_for(&p, Target::Cuda).layout;
    let files = emit(&p, &layout, &options("once")).unwrap().files;
    let (_, cu) = files.iter().find(|(f, _)| f == "once.cu").unwrap();
    assert!(cu.contains("    /* k0: tanh f32[1,300000] */\n    /* k1: "));
    check(Case {
        name: "once",
        src,
        steps: 2,
        seed: 4,
        int_bounds: &[],
        scalars: &[],
    });
}

/// Kernels share a launch only while their arrays fit in the 48 KiB of
/// shared memory that a block has: seven products take 8,224 bytes each.
#[test]
fn a_shared_launch_fits_in_shared_memory() {
    let mut src = String::from("state x: f32[1,2048] = normal(1.0)\n");
    for i in 0..7 {
        writeln!(src, "param w{i}: q4[16384,2048] = normal(1.0)").unwrap();
    }
    src.push_str("%x = state(x) : f32[1,2048]\n");
    for i in 0..7 {
        writeln!(src, "%w{i} = param(w{i}) : q4[16384,2048]").unwrap();
        writeln!(src, "%f{i} = cast(%w{i}) : f32[16384,2048]").unwrap();
        writeln!(src, "%y{i} = matmul(%x, %f{i}, tb) : f32[1,16384]").unwrap();
    }
    for i in 0..7 {
        writeln!(src, "output y{i} = %y{i}").unwrap();
    }
    let p = schedule_for(&text::parse(&src).unwrap(), Target::Cuda).unwrap();
    let layout = frugl_plan::plan(&p).layout;
    let files = emit(&p, &layout, &options("arrays")).unwrap().files;
    let (_, cu) = files.iter().find(|(f, _)| f == "arrays.cu").unwrap();
    let arrays = |text: &str| text.matches("FRUGL_SHARED float pf_[2056];").count();
    let counts: Vec<usize> = kernels(cu).map(|(_, text)| arrays(text)).collect();
    assert_eq!(counts, [5, 2]);
}

/// As values_with_names_of_c in c_vs_interp.rs.
#[test]
fn values_with_names_of_c() {
    check(Case {
        name: "c_names",
        src: include_str!("../../frugl-codegen-c/tests/graphs/names.fgir"),
        steps: 1,
        seed: 3,
        int_bounds: &[],
        scalars: &[("EOF", 0.5), ("a.b", 2.0), ("a_b", 3.0)],
    });
}

/// Matmuls that read matrices gathered from a table as B, as a
/// mixture-of-experts layer reads its experts, run as kernels that read
/// the matrices their indices pick where the table holds them.
#[test]
fn matmuls_pick_their_b_from_a_table() {
    let src = include_str!("../../frugl-codegen-c/tests/graphs/picked.fgir");
    let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    assert!(p.kernels.iter().all(|k| !k.label.starts_with("gather")));
    let layout = frugl_plan::plan(&p).layout;
    let files = emit(&p, &layout, &options("picked")).unwrap().files;
    let (_, cu) = files.iter().find(|(f, _)| f == "picked.cu").unwrap();
    assert!(!cu.contains("frugl_cuda_gemm"));
    // The kernels that take eight columns of C of a batch at once and four.
    assert!(cu.contains("(live7_ ? ") && cu.contains("int live3_") && cu.contains("x_"));
    // A quantized table read as stored gives one code at a time.
    assert!(cu.contains("frugl_q8_at(b, bs, ") && cu.contains("frugl_q4_at(b, bs, "));
    let n = check_for(
        Case {
            name: "picked",
            src,
            steps: 2,
            seed: 9,
            int_bounds: &[("idx", 5), ("idxp", 5), ("one", 5), ("idxw", 3)],
            scalars: &[],
        },
        Target::Cuda,
        GEMM_TOL,
    );
    assert_eq!(n.gemm, 16);
}

/// Matmuls whose batches pick large matrices from a small table, more rows
/// for each than a GEMV takes, multiply the sorted rows of each matrix in
/// cuBLAS. Matrix 3 is picked by no row. One of nine rows a batch does so
/// for matrices of any size.
#[test]
fn rows_that_pick_a_matrix_multiply_it_together() {
    let src = include_str!("graphs/sorted.fgir");
    for (name, widen, tol) in [
        ("sorted", Widen::F32, GEMM_TOL),
        ("sorted_step", Widen::F16Step, ROUNDED_TOL),
        ("sorted_from", Widen::F16From(0), ROUNDED_TOL),
    ] {
        let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
        let layout = frugl_plan::plan(&p).layout;
        let files = emit_with(&p, &layout, &options(name), widen).unwrap().files;
        let cu = &files.iter().find(|(f, _)| f.ends_with(".cu")).unwrap().1;
        assert_eq!(cu.matches("frugl_cuda_gemm_picked(m_").count(), 14);
        let case = Case {
            name,
            src,
            steps: 2,
            seed: 4,
            int_bounds: &[("idx", 3), ("pair", 2), ("few", 4)],
            scalars: &[],
        };
        check_with(case, Target::Cuda, tol, widen);
    }
}

/// Rows that every batch shares lie in no even distance from those of the
/// next batch, so they are not sorted.
#[test]
fn rows_that_batches_share_are_not_sorted() {
    let src = "param t: q4[2,384,352] = normal(0.02)\n\
               input idx: i32[40]\n\
               input x: f32[1,2,352]\n\
               %t = param(t) : q4[2,384,352]\n\
               %c = cast(%t) : f32[2,384,352]\n\
               %i = input(idx) : i32[40]\n\
               %x = input(x) : f32[1,2,352]\n\
               %b = broadcast(%x) : f32[40,2,352]\n\
               %g = gather(%c, %i, axis=0) : f32[40,384,352]\n\
               %o = matmul(%b, %g, tb) : f32[40,2,384]\n\
               output o = %o\n";
    let case = Case {
        name: "shared_rows",
        src,
        steps: 1,
        seed: 7,
        int_bounds: &[("idx", 2)],
        scalars: &[],
    };
    check_with(case, Target::Cuda, ROUNDED_TOL, Widen::F16Step);
}

/// One index that all batches read picks the same matrix for all of them.
#[test]
fn batches_that_share_an_index_multiply_one_matrix() {
    let src = "param t: q4[4,384,352] = normal(0.02)\n\
               input idx: i32[1]\n\
               input x: f32[40,1,352]\n\
               %t = param(t) : q4[4,384,352]\n\
               %c = cast(%t) : f32[4,384,352]\n\
               %one = input(idx) : i32[1]\n\
               %i = broadcast(%one) : i32[40]\n\
               %x = input(x) : f32[40,1,352]\n\
               %g = gather(%c, %i, axis=0) : f32[40,384,352]\n\
               %o = matmul(%x, %g, tb) : f32[40,1,384]\n\
               output o = %o\n";
    let case = Case {
        name: "one_index",
        src,
        steps: 2,
        seed: 7,
        int_bounds: &[("idx", 4)],
        scalars: &[],
    };
    check_with(case, Target::Cuda, GEMM_TOL, Widen::F32);
}

/// In the graph of [`quantized_weights`], only the matmuls with many rows
/// of C or with B as stored widen their weights for cuBLAS.
#[test]
fn only_large_quantized_matmuls_widen() {
    let src = include_str!("../../frugl-codegen-c/tests/graphs/quant.fgir");
    let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    let large = (p.kernels.iter())
        .filter(|k| match &k.body {
            KernelBody::Gemm(g) => g.b.dtype.is_quantized() && (g.m > 8 || !g.tb),
            _ => false,
        })
        .count();
    assert_eq!(large, 7);
    let layout = frugl_plan::plan(&p).layout;
    let files = emit(&p, &layout, &options("quant")).unwrap().files;
    let (_, cu) = files.iter().find(|(f, _)| f == "quant.cu").unwrap();
    assert_eq!(cu.matches("frugl_cuda_gemm_narrow(").count(), large);
}

/// The memory outside the arena that the GEMMs of a model widen B and
/// store A in is the most that one of them needs. In the graph of
/// [`quantized_weights`] that is the slice of `big`, 512 x 256 values,
/// plus A in f16 for the GEMM of the larger A. A slice of B is at most
/// 2^22 values, but A in f16 is whole, so the gradient of a large A by
/// a q4 LM head as stored needs more than the slice does.
#[test]
fn gemms_widen_into_memory_outside_the_arena() {
    let bytes = |src: &str, widen| {
        let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
        wide_bytes(&p, widen)
    };
    let quant = include_str!("../../frugl-codegen-c/tests/graphs/quant.fgir");
    let slice = 512 * 256;
    assert_eq!(bytes(quant, Widen::F32), 4 * slice);
    // The slice in f16, A of 64 x 512 values in f16 and the factors of A.
    assert_eq!(bytes(quant, Widen::F16), 2 * slice + 2 * 64 * 512 + 20);
    // Weights in f16 are read where they lie, with A in f16, or widened
    // to f32 a slice of a power of two values at a time.
    let f16 = include_str!("../../frugl-codegen-c/tests/graphs/f16_weights.fgir");
    assert_eq!(bytes(f16, Widen::F32), 4 * slice);
    assert_eq!(bytes(f16, Widen::F16), 2 * 64 * 512 + 20);
    let head = "param head: q4[16384,512] = normal(0.02)\n\
                input dy: f32[512,16384]\n\
                %h = param(head) : q4[16384,512]\n\
                %hf = cast(%h) : f32[16384,512]\n\
                %dy = input(dy) : f32[512,16384]\n\
                %dx = matmul(%dy, %hf) : f32[512,512]\n\
                output dx = %dx\n";
    assert_eq!(bytes(head, Widen::F32), 4 << 22);
    assert_eq!(
        bytes(head, Widen::F16Step),
        (2 << 22) + 2 * 512 * 16384 + 20
    );
    // For more than 2,048 rows of C a slice has four times as many as C.
    let tall = head.replace("[512,", "[2100,");
    assert_eq!(
        bytes(&tall, Widen::F16Step),
        2 * 8400 * 512 + 2 * 2100 * 16384 + 20
    );
    // Weights in f32 take as much if they are rounded and else nothing.
    let trained = head
        .replace("q4[", "f32[")
        .replace("%hf = cast(%h) : f32[16384,512]\n", "")
        .replace("%hf", "%h");
    for widen in [Widen::F32, Widen::F16Step, Widen::F16From(1 << 33)] {
        assert_eq!(bytes(&trained, widen), 0);
    }
    assert_eq!(
        bytes(&trained, Widen::F16From(1 << 32)),
        bytes(head, Widen::F16Step)
    );
    // An activation that a kernel of a training step stored in f16 takes
    // no room there: only the slice of B does, or an A for it as B.
    let shared = "param f: q4[4096,2048] = normal(0.02)\n\
                  input x: f32[64,2048]\n\
                  input d: f32[64,16]\n\
                  %f = param(f) : q4[4096,2048]\n\
                  %x = input(x) : f32[64,2048]\n\
                  %d = input(d) : f32[64,16]\n\
                  %h = exp(%x) : f32[64,2048]\n\
                  %w = cast(%f) : f32[4096,2048]\n\
                  %y = matmul(%h, %w, tb) : f32[64,4096]\n\
                  %g = matmul(%d, %h, ta) : f32[16,2048] loc(\"\", phase=bwd)\n\
                  output y = %y\n\
                  output g = %g\n";
    assert_eq!(bytes(shared, Widen::F16Step), (2 << 22) + 20);
    // A slice has a multiple of 8 rows: 1632 of the 1638 that fit.
    let odd = shared.replace("2048", "2560");
    assert_eq!(bytes(&odd, Widen::F16Step), 2 * 1632 * 2560 + 20);
    // Sorted rows take room for a matrix, themselves, the rows of C and
    // their order. A step keeps those of the q8 matrix in f32.
    let sorted = include_str!("graphs/sorted.fgir");
    let most = 4 * (384 * 352 + 40 * 352 + 40 * 384 + 40) + 20;
    assert_eq!(bytes(sorted, Widen::F16Step), most);
    let only_b = shared.replace("[4096,2048]", "[32,2048]");
    let only_b = only_b.replace("[64,4096]", "[64,32]");
    assert_eq!(bytes(&only_b, Widen::F16Step), 2 * 32 * 2048 + 20);
}

/// A frozen B that is widened in several slices, as stored and transposed,
/// for an activation that a kernel stored in f16. A slice holds 1152 of the
/// 1159 rows that fit, or as stored 1160 for the 290 rows that it adds to.
// Slow: a B of several slices has more than 2^22 values.
#[test]
fn a_shared_activation_multiplies_slices_of_b() {
    let src = "param f: q4[2112,3616] = normal(0.02)\n\
               param d: f32[3616,2] = normal(0.02)\n\
               param e: f32[2112,2] = normal(0.02)\n\
               input x: f32[9,3616]\n\
               input z: f32[290,2112]\n\
               %f = param(f) : q4[2112,3616]\n\
               %d = param(d) : f32[3616,2]\n\
               %e = param(e) : f32[2112,2]\n\
               %x = input(x) : f32[9,3616]\n\
               %z = input(z) : f32[290,2112]\n\
               %w = cast(%f) : f32[2112,3616]\n\
               %hx = exp(%x) : f32[9,3616]\n\
               %hz = exp(%z) : f32[290,2112]\n\
               %y = matmul(%hx, %w, tb) : f32[9,2112]\n\
               %v = matmul(%hz, %w) : f32[290,3616]\n\
               %dx = matmul(%hx, %d) : f32[9,2]\n\
               %ez = matmul(%hz, %e) : f32[290,2]\n\
               %g = neg(%y) : f32[9,2112] loc(\"\", phase=bwd)\n\
               output y = %g\n\
               output v = %v\n\
               output dx = %dx\n\
               output ez = %ez\n";
    let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    let stored = p.kernels.iter().filter(
        |k| matches!(&k.body, KernelBody::Gemm(g) if g.a.dtype == DType::F16 && g.n * g.k > 1 << 22),
    );
    assert_eq!(stored.count(), 2);
    let case = Case {
        name: "slices",
        src,
        steps: 1,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    };
    check_with(case, Target::Cuda, ROUNDED_TOL, Widen::F16Step);
}

/// Max and min give the interpreter's bits on NaN, signed zeros and
/// infinities, elementwise and in a reduction whose threads split a row.
#[test]
fn max_and_min_of_nan_zeros_and_infinities() {
    if !have_cc() {
        eprintln!("max_min: skipped, no `cc` found");
        return;
    }
    let (src, feed) = max_min_pairs();
    let g = text::parse(&src).unwrap();
    let p = schedule_for(&g, Target::Cuda).unwrap();
    let layout = frugl_plan::plan(&p).layout;
    let n = counts(&p, &layout);
    assert!(n.serial == 0 && n.rows > 0, "{n:?}");
    let case = Case {
        name: "max_min",
        src: "",
        steps: 1,
        seed: 0,
        int_bounds: &[],
        scalars: &[],
    };
    let expect = reference(&g, &case, std::slice::from_ref(&feed));
    let dir = scratch(case.name);
    let mut feed_bytes = Vec::new();
    for v in &feed {
        push_values(&mut feed_bytes, DType::F32, v);
    }
    std::fs::write(dir.join("feed.bin"), &feed_bytes).unwrap();
    let files = emit(&p, &layout, &options(case.name)).unwrap().files;
    let got = parse_dump(&p, &build_and_dump(&dir, case.name, &files, 1, 0, &[]), 1);
    assert_eq!(got.len(), expect.len());
    let mut bad = Vec::new();
    for (c, (what, r)) in got.iter().zip(&expect) {
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
            if !(cb == rb || cv.is_nan() && rv.is_nan()) {
                bad.push(format!(
                    "{what}[{i}]: CUDA {cb:#010x} vs interpreter {rb:#010x}"
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    // -0 is below +0 in either order and in the reduction.
    let bits = |o: usize, i: usize| (got[o][i] as f32).to_bits();
    let neg = 0x8000_0000;
    let (zero_neg, neg_zero) = (7 + 2, 2 * 7 + 1);
    assert_eq!((bits(0, zero_neg), bits(0, neg_zero)), (0, 0));
    assert_eq!((bits(1, zero_neg), bits(1, neg_zero)), (neg, neg));
    let rz: Vec<u32> = (0..4).map(|i| bits(2, i)).collect();
    assert_eq!(rz, [0, 0, neg, neg]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn mlp_trains_like_the_interpreter() {
    let n = check(Case {
        name: "mlp",
        src: include_str!("../../../docs/compiler/mlp.fgir"),
        steps: 8,
        seed: 0,
        int_bounds: &[],
        scalars: &[("lr", 0.1)],
    });
    assert_eq!(n.serial, 0);
    assert!(n.gemm > 0);
}

/// The step of examples/muon, whose update of the weight matrices
/// multiplies matrices. The threads of a block add the terms of a
/// reduction in another order than the interpreter, and Newton-Schulz
/// scales the small singular values of the update up by about 3.4 in each
/// of its 5 iterations, so the bound is wider than [`TOL`].
#[test]
fn muon_trains_like_the_interpreter() {
    let m = frugl_front::compile(include_str!("../../../examples/muon/muon.frugl")).unwrap();
    let opt = m.step.unwrap();
    let group = &opt.groups[0];
    let muon = Template::At {
        name: &group.optimizer,
        steps: &group.at,
    };
    let groups = [(&group.params[..], muon)];
    let each = Template::Each(&opt.graph);
    let step = build_template_step_with(&m.graph, "loss", each, &groups, &StepOptions::default())
        .unwrap()
        .graph;
    let n = check_for(
        Case {
            name: "muon",
            src: Box::leak(text::print(&step).into_boxed_str()),
            steps: 4,
            seed: 5,
            int_bounds: &[("idx", 30), ("tgt", 30)],
            scalars: &[("lr", 3e-3), ("lr.1", 0.02), ("t", 1.0)],
        },
        Target::Cuda,
        5e-3,
    );
    assert!(n.gemm > 0);
}

/// A training step with every GEMM in f16: products by weights that train
/// keep the scale of the weights and the gradient of a weight, which reads
/// activations, scales both operands. One layer multiplies by its weights
/// from the left.
#[test]
fn weights_train_in_f16_like_in_the_interpreter() {
    let fwd = "param w: f32[24,32] = normal(0.1)\n\
               param v: f32[12,24] = normal(0.1)\n\
               input x: f32[64,32]\n\
               %x = input(x) : f32[64,32]\n\
               %w = param(w) : f32[24,32]\n\
               %v = param(v) : f32[12,24]\n\
               %y = matmul(%x, %w, tb) : f32[64,24]\n\
               %h = tanh(%y) : f32[64,24]\n\
               %z = matmul(%v, %h, tb) : f32[12,64]\n\
               %sq = mul(%z, %z) : f32[12,64]\n\
               %loss = reduce_sum(%sq, axes=[0,1]) : f32[]\n\
               output loss = %loss\n";
    let step = build_step(&text::parse(fwd).unwrap(), "loss", Optimizer::Sgd).unwrap();
    let p = schedule_for(&step.graph, Target::Cuda).unwrap();
    let at = Layout::no_reuse(&p);
    let files = emit_with(&p, &at, &options("train_f16"), Widen::F16From(0)).unwrap();
    let (_, cu) = (files.files.iter()).find(|f| f.0.ends_with(".cu")).unwrap();
    let count = |callee: &str| cu.matches(&format!("    {callee}")).count();
    assert_eq!(count("frugl_cuda_gemm(m_, "), 0);
    assert_eq!(count("frugl_cuda_gemm_narrow(m_, 1, 3, "), 2);
    assert_eq!(count("frugl_cuda_gemm_narrow(m_, 2, 3, "), 3);
    let case = Case {
        name: "train_f16",
        src: Box::leak(text::print(&step.graph).into_boxed_str()),
        steps: 4,
        seed: 6,
        int_bounds: &[],
        scalars: &[("lr", 0.001)],
    };
    check_with(case, Target::Cuda, ROUNDED_TOL, Widen::F16From(0));
}

/// A training step whose values stay in f16 between its kernels. Each
/// operand of its matmuls comes another way: an input, weights, the result
/// of a matmul, activations that only matmuls read and ones that loops read
/// too, and gradients that one loop makes, some from pads. It runs with a
/// loss so small or so large that f16 holds none of its gradients, which
/// changes no bit but by the scale: the update is most of each new param.
#[test]
fn values_stay_in_f16_between_kernels() {
    let target = Target::CudaF16 { least: 0 };
    for (name, s) in [
        ("values_f16", 1.0),
        ("values_f16_small", 1e-30),
        ("values_f16_large", 1e30),
    ] {
        let fwd = format!(
            "param w: f32[24,32] = normal(0.1)\n\
             param u: f32[40,24] = normal(0.1)\n\
             param v: f32[12,20] = normal(0.1)\n\
             input x: f32[64,32]\n\
             %x = input(x) : f32[64,32]\n\
             %w = param(w) : f32[24,32]\n\
             %u = param(u) : f32[40,24]\n\
             %v = param(v) : f32[12,20]\n\
             %y = matmul(%x, %w, tb) : f32[64,24]\n\
             %k = matmul(%y, %u, tb) : f32[64,40]\n\
             %h = tanh(%k) : f32[64,40]\n\
             %l = slice(%h, start=[0,0], end=[64,20]) : f32[64,20]\n\
             %r = slice(%h, start=[0,20], end=[64,40]) : f32[64,20]\n\
             %g = mul(%l, %r) : f32[64,20]\n\
             %z = matmul(%g, %v, tb) : f32[64,12]\n\
             %q = matmul(%z, %z, ta) : f32[12,12]\n\
             %sum = reduce_sum(%q, axes=[0,1]) : f32[]\n\
             %s = const({s:e}) : f32[]\n\
             %loss = mul(%sum, %s) : f32[]\n\
             output loss = %loss\n"
        );
        let fwd = text::parse(&fwd).unwrap();
        let step = build_step(&fwd, "loss", Optimizer::Sgd).unwrap();
        let p = schedule_for(&step.graph, target).unwrap();
        for k in &p.kernels {
            if let KernelBody::Gemm(g) = &k.body {
                assert_eq!([g.a.dtype, g.b.dtype], [DType::F16; 2], "{}", k.label);
                assert!(g.factors.is_some());
            }
        }
        assert_eq!(frugl_codegen_cuda::wide_bytes(&p, Widen::F16From(0)), 0);
        let case = Case {
            name,
            src: Box::leak(text::print(&step.graph).into_boxed_str()),
            steps: 1,
            seed: 6,
            int_bounds: &[],
            scalars: Box::leak(Box::new([("lr", 10.0 / s)])),
        };
        check_with(case, target, ROUNDED_TOL, Widen::F16From(0));
    }
}

#[test]
fn reductions() {
    let n = check(Case {
        name: "reduce",
        src: include_str!("../../frugl-codegen-c/tests/graphs/reduce.fgir"),
        steps: 2,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
    assert!(n.rows > 0);
}

#[test]
fn softmax_and_causal_mask() {
    let n = check(Case {
        name: "softmax",
        src: include_str!("../../frugl-codegen-c/tests/graphs/softmax.fgir"),
        steps: 2,
        seed: 4,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
    assert!(n.threads > 0);
}

/// One token of attention over a KV cache.
#[test]
fn attention_over_a_kv_cache() {
    let n = check(Case {
        name: "kv_attention",
        src: include_str!("../../frugl-codegen-c/tests/graphs/kv_attention.fgir"),
        steps: 6,
        seed: 21,
        int_bounds: &[("pos", 8)],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
}

/// Attention over a KV cache in f16, as `frugl serve` keeps it: one token,
/// whose step rounds its key and value into the slot at `pos` in place, and
/// a chunk of a prompt. The GEMMs read the f16 cache itself.
#[test]
fn attention_over_an_f16_kv_cache() {
    let cases = [
        Case {
            name: "kv_attention_f16",
            src: include_str!("../../frugl-codegen-metal/tests/graphs/kv_attention_f16.fgir"),
            steps: 8,
            seed: 9,
            int_bounds: &[("pos", 8)],
            scalars: &[],
        },
        Case {
            name: "kv_chunk_f16",
            src: include_str!("../../frugl-codegen-metal/tests/graphs/kv_chunk_f16.fgir"),
            steps: 6,
            seed: 4,
            int_bounds: &[("pos", 200)],
            scalars: &[],
        },
    ];
    for case in cases {
        let p = schedule_for(&text::parse(case.src).unwrap(), Target::Cuda).unwrap();
        for k in &p.kernels {
            if let KernelBody::Gemm(g) = &k.body {
                assert_eq!(g.b.dtype, DType::F16, "{}", case.name);
            }
        }
        // A B in f16 is widened the same way for a prompt and a step.
        for widen in [Widen::F32, Widen::F16] {
            assert_eq!(check_with(case, Target::Cuda, tol(), widen).serial, 0);
        }
    }
}

/// The attention of a prompt runs as one kernel and gives the interpreter's values but for the rounding of the
/// queries and the weights to f16. The rows fill blocks of the kernel or
/// not, the cache is as long as some tiles or ends within one, and a window
/// hides all of the tiles before it. Only the
/// filled part of the cache is read, also where the mask keeps more.
#[test]
fn a_prompt_runs_its_attention_as_one_kernel() {
    for (name, t, heads, keys, window, ahead) in [
        ("prompt_attention", 128, 2, 256, 256, 0),
        ("prompt_attention_uneven", 70, 3, 200, 200, 0),
        ("prompt_attention_window", 65, 1, 400, 40, 0),
        ("prompt_attention_ahead", 70, 1, 200, 200, 200),
    ] {
        let case = Case {
            name,
            src: Box::leak(prompt::attention(t, heads, keys, window, ahead).into_boxed_str()),
            steps: 6,
            seed: 17,
            int_bounds: &[("pos", 129)],
            scalars: &[],
        };
        let g = text::parse(case.src).unwrap();
        g.validate().unwrap();
        let (p, _, plan) = prepare_waiting(&g, Target::Cuda, &Waiting::default(), 0).unwrap();
        let fused = |k: &Kernel| matches!(k.body, KernelBody::Attention(_));
        assert_eq!(p.kernels.iter().filter(|k| fused(k)).count(), 1, "{name}");
        let gemm = |k: &Arc<Kernel>| matches!(k.body, KernelBody::Gemm(_));
        assert!(!p.kernels.iter().any(gemm), "{name}");
        check_program(case, &g, &p, &plan.layout, 1e-3, Widen::F16);
    }
}

/// A step that trains two attentions with masks of their own, which share
/// keys and values, runs each as one kernel forward and two backward. Its
/// loss and its new weights are those of the interpreter, which computes
/// every pair, up to what f16 rounds.
#[test]
fn masked_attention_learns_by_tiles() {
    let case = |(name, t, k, n)| {
        let g = text::parse(&prompt::masked(t, k, n)).unwrap();
        g.validate().unwrap();
        let step = build_step(&g, "loss", Optimizer::Sgd).unwrap();
        let (p, _, plan) = prepare(&step.graph, Target::CudaF16 { least: 0 }).unwrap();
        let parts: Vec<Part> = (p.kernels.iter())
            .filter_map(|k| match &k.body {
                KernelBody::Masked(a) => Some(a.part),
                _ => None,
            })
            .collect();
        let count = |part| parts.iter().filter(|&&x| x == part).count();
        assert_eq!([Part::Values, Part::Queries, Part::Keys].map(count), [2; 3]);
        // No buffer holds an f32 for each pair of a head.
        let pairs = 2 * 2 * t * t;
        assert!((p.buffers.iter()).all(|b| b.dtype != DType::F32 || b.elems != pairs));
        let case = Case {
            name,
            src: "",
            steps: 1,
            seed: 23,
            int_bounds: &[("tile", 2), ("id", 9)],
            // The new weights are mostly the gradient.
            scalars: &[("lr", 1.0)],
        };
        check_program(case, &step.graph, &p, &plan.layout, 1e-3, Widen::F16From(0));
    };
    std::thread::scope(|s| {
        s.spawn(|| case(("masked", 192, 24, 16)));
        s.spawn(|| case(("masked_keys", 128, 64, 8)));
        s.spawn(|| case(("masked_values", 128, 8, 64)));
    });
}

/// Another matmul adds its product to the output of an attention, which the
/// kernels of the gradients read. The step has the interpreter's new weights.
#[test]
fn masked_attention_learns_where_a_matmul_adds_to_it() {
    let own = prompt::masked(128, 24, 16).replace("mul(%o, %o0)", "mul(%o, %o)");
    let plain = own
        .replace("input x:", "param u: f32[2,2,24,16] = normal(0.2)\ninput x:")
        .replace(
            "%o = add(%o0, %o1)",
            "%u = param(u) : f32[2,2,24,16]\n%e = matmul(%q, %u) : f32[2,2,128,16]\n%o = add(%o0, %e)",
        );
    for (name, src) in [("masked_sum", own), ("masked_and_plain", plain)] {
        let g = text::parse(&src).unwrap();
        g.validate().unwrap();
        let step = build_step(&g, "loss", Optimizer::Sgd).unwrap();
        let (p, _, plan) = prepare(&step.graph, Target::CudaF16 { least: 0 }).unwrap();
        let case = Case {
            name,
            src: "",
            steps: 1,
            seed: 23,
            int_bounds: &[("tile", 2), ("id", 9)],
            scalars: &[("lr", 1.0)],
        };
        check_program(case, &step.graph, &p, &plan.layout, 1e-3, Widen::F16From(0));
    }
}

/// Weights that one softmax gives to two values stay whole, as the
/// gradients of both values read them.
#[test]
fn masked_weights_read_twice_stay_dense() {
    let src = prompt::masked(128, 24, 16)
        .replace(
            "input x:",
            "param u: f32[2,2,128,16] = normal(0.2)\ninput x:",
        )
        .replace(
            "%o = add(%o0, %o1)",
            "%u = param(u) : f32[2,2,128,16]\n%e = matmul(%p0, %u) : f32[2,2,128,16]\n\
             %o2 = add(%o0, %e) : f32[2,2,128,16]\n%o = add(%o2, %o1)",
        );
    let g = text::parse(&src).unwrap();
    g.validate().unwrap();
    let step = build_step(&g, "loss", Optimizer::Sgd).unwrap();
    let (p, _, plan) = prepare(&step.graph, Target::CudaF16 { least: 0 }).unwrap();
    let case = Case {
        name: "masked_twice",
        src: "",
        steps: 1,
        seed: 23,
        int_bounds: &[("tile", 2), ("id", 9)],
        scalars: &[("lr", 1.0)],
    };
    check_program(case, &step.graph, &p, &plan.layout, 1e-3, Widen::F16From(0));
}

/// The same with a second mask of its own for each row, as sparse attention
/// has it. The heads of 256 channels run in two parts of 128.
#[test]
fn a_sparse_prompt_runs_its_attention_in_parts() {
    for (name, t, heads, keys) in [
        ("prompt_sparse", 128, 2, 256),
        ("prompt_sparse_uneven", 70, 3, 200),
    ] {
        let all = format!("2,{heads},{t},{keys}");
        let one = format!("2,1,{t},{keys}");
        // Each token reads itself and the keys whose `r` is large.
        let picks = format!(
            "%r = input(r) : f32[{one}]\n\
             %least = const(0.2) : f32[{one}]\n\
             %large = gt(%r, %least) : bool[{one}]\n\
             %mine = eq(%own, %key) : bool[{t},{keys}]\n\
             %self = broadcast(%mine) : bool[{one}]\n\
             %yes = const(1) : bool[{one}]\n\
             %pick = where(%self, %yes, %large) : bool[{one}]\n\
             %picks = broadcast(%pick) : bool[{all}]\n\
             %few = where(%picks, %s, %low) : f32[{all}]\n\
             %m = where(%keeps, %few, %low)"
        );
        let src = prompt::attention(t, heads, keys, keys, 0)
            .replace(",16]", ",128]")
            .replace(",8]", ",128]")
            .replace(",40]", ",256]")
            .replace("input pos:", &format!("input r: f32[{one}]\ninput pos:"))
            .replace("%m = where(%keeps, %s, %low)", &picks);
        let case = Case {
            name,
            src: Box::leak(src.into_boxed_str()),
            steps: 4,
            seed: 17,
            int_bounds: &[("pos", 129)],
            scalars: &[],
        };
        let g = text::parse(case.src).unwrap();
        g.validate().unwrap();
        let (p, _, plan) = prepare_waiting(&g, Target::Cuda, &Waiting::default(), 0).unwrap();
        let mut all = p.kernels.iter().filter_map(|k| match &k.body {
            KernelBody::Attention(a) => Some((a.masks.len(), a.n / a.part())),
            _ => None,
        });
        assert_eq!((all.next(), all.next()), (Some((2, 2)), None), "{name}");
        // Its scores, in two halves, and its weights take no memory.
        let none = p.buffers.iter().filter(|b| b.elems == 0);
        assert_eq!(none.count(), 3, "{name}");
        check_program(case, &g, &p, &plan.layout, 1e-3, Widen::F16);
    }
}

/// A key with nearly all of the weight and values of 0, like the first token
/// of many prompts, leaves the output to the weights of the others. The
/// kernel keeps them although each is far below what f16 holds next to 1.
#[test]
fn a_prompt_keeps_the_small_weights_beside_a_large_one() {
    let first = |x: &str, k: usize, to: f64| {
        format!(
            "%i{x} = iota(axis=2) : f32[2,1,256,{k}]\n\
             %c{x} = const(0.5) : f32[2,1,256,{k}]\n\
             %f{x} = lt(%i{x}, %c{x}) : bool[2,1,256,{k}]\n\
             %t{x} = const({to}) : f32[2,1,256,{k}]\n\
             %z{x} = const(0) : f32[2,1,256,{k}]\n"
        )
    };
    for (name, gap) in [("prompt_gap_14", 14.0), ("prompt_gap_18", 18.0)] {
        // Key 0 scores `gap` and the others 0, before those of the second half.
        let src = prompt::attention(64, 1, 256, 256, 0)
            .replace(
                "%h0 = cast(%k0)",
                &(first("k", 16, gap / 8.0)
                    + "%nk = mul(%k0, %zk) : f32[2,1,256,16]\n\
                       %kk = where(%fk, %tk, %nk) : f32[2,1,256,16]\n\
                       %h0 = cast(%kk)"),
            )
            .replace(
                "%s0 = matmul(%q0,",
                "%zq = const(0) : f32[2,1,64,16]\n\
                 %oq = const(1) : f32[2,1,64,16]\n\
                 %nq = mul(%q0, %zq) : f32[2,1,64,16]\n\
                 %qq = add(%nq, %oq) : f32[2,1,64,16]\n\
                 %s0 = matmul(%qq,",
            )
            .replace(
                "%vh = cast(%v)",
                &(first("v", 40, 0.0)
                    + "%vv = where(%fv, %tv, %v) : f32[2,1,256,40]\n%vh = cast(%vv)"),
            );
        let case = Case {
            name,
            src: Box::leak(src.into_boxed_str()),
            steps: 4,
            seed: 3,
            int_bounds: &[("pos", 129)],
            scalars: &[],
        };
        let g = text::parse(case.src).unwrap();
        g.validate().unwrap();
        let (p, _, plan) = prepare_waiting(&g, Target::Cuda, &Waiting::default(), 0).unwrap();
        let fused = |k: &Arc<Kernel>| matches!(k.body, KernelBody::Attention(_));
        assert!(p.kernels.iter().any(fused), "{name}");
        check_program(case, &g, &p, &plan.layout, 1e-3, Widen::F16);
    }
}

/// Values in an f16 param, which may wait in host memory, keep the kernels
/// that can read a part of it.
#[test]
fn a_prompt_over_a_param_keeps_its_kernels() {
    let src = prompt::attention(64, 1, 256, 256, 0)
        .replace(
            "input v: f32[2,1,256,40]",
            "param v: f16[2,1,256,40] = zeros",
        )
        .replace("%v = input(v) : f32[2,1,256,40]\n", "")
        .replace("cast(%v) :", "param(v) :");
    let g = text::parse(&src).unwrap();
    g.validate().unwrap();
    for wait in [&[][..], &["v".to_string()]] {
        let (p, ..) =
            prepare_waiting(&g, Target::Cuda, &Waiting::in_memory(wait.to_vec()), 0).unwrap();
        let fused = |k: &Arc<Kernel>| matches!(k.body, KernelBody::Attention(_));
        assert!(!p.kernels.iter().any(fused));
    }
}

/// Every GEMM with a B in f16 reads each value as the interpreter does:
/// zeros, subnormals, the largest f16, values that rounded to infinity and
/// NaN. Each row of B along k holds one value and zeros, and A is all
/// ones, so each element of C is one value of B and no sum rounds.
#[test]
fn f16_matrices_hold_every_kind_of_value() {
    if !have_cc() {
        eprintln!("f16 values: skipped, no `cc` found");
        return;
    }
    let bits = round_trip().1;
    let n = bits.len();
    // Each k is read another way: 8 values at once by one thread or by
    // many, or one value at a time.
    let ks = [8, 64, 320, 12];
    let mut src = String::new();
    let mut feed = Vec::new();
    for k in ks {
        for (name, shape) in [("b", [n, k]), ("d", [k, n])] {
            let ty = format!("[{},{}]", shape[0], shape[1]);
            src += &format!("input {name}{k}: f32{ty}\n");
            let mut v = vec![0.0; n * k];
            for (j, &x) in bits.iter().enumerate() {
                let at = if name == "b" {
                    j * k + j % k
                } else {
                    j % k * n + j
                };
                v[at] = f32::from_bits(x) as f64;
            }
            feed.push(v);
        }
    }
    let mut out = String::new();
    for k in ks {
        for (name, ty, tb) in [
            ("b", format!("[{n},{k}]"), ", tb"),
            ("d", format!("[{k},{n}]"), ""),
        ] {
            let b = format!("{name}{k}");
            src += &format!(
                "%{b} = input({b}) : f32{ty}\n%{b}h = cast(%{b}) : f16{ty}\n%{b}w = cast(%{b}h) : f32{ty}\n"
            );
            // A C of few rows and one of many.
            for m in [1, 2, 9] {
                let c = format!("{b}m{m}");
                src += &format!(
                    "%{c}a = const(1.0) : f32[{m},{k}]\n%{c} = matmul(%{c}a, %{b}w{tb}) : f32[{m},{n}]\n"
                );
                out += &format!("output {c} = %{c}\n");
            }
        }
    }
    src += &out;
    let g = text::parse(&src).unwrap();
    g.validate().unwrap();
    let p = schedule_for(&g, Target::Cuda).unwrap();
    let mut few = 0;
    for k in &p.kernels {
        if let KernelBody::Gemm(g) = &k.body {
            assert_eq!(g.b.dtype, DType::F16);
            few += (g.m <= 8) as usize;
        }
    }
    assert_eq!(few, 2 * 2 * ks.len());
    let layout = frugl_plan::plan(&p).layout;
    let case = Case {
        name: "f16_values",
        src: "",
        steps: 1,
        seed: 0,
        int_bounds: &[],
        scalars: &[],
    };
    let expect = reference(&g, &case, std::slice::from_ref(&feed));
    let dir = scratch(case.name);
    let mut feed_bytes = Vec::new();
    for v in &feed {
        push_values(&mut feed_bytes, DType::F32, v);
    }
    std::fs::write(dir.join("feed.bin"), &feed_bytes).unwrap();
    let files = emit(&p, &layout, &options(case.name)).unwrap().files;
    let got = parse_dump(&p, &build_and_dump(&dir, case.name, &files, 1, 0, &[]), 1);
    assert_eq!(got.len(), expect.len());
    let mut kinds = [0; 4];
    for (c, (what, r)) in got.iter().zip(&expect) {
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let x = bits[i % n];
            assert!(
                cv == rv || cv.is_nan() && rv.is_nan(),
                "{what}[{i}] (x {x:#010x}): CUDA {cv} vs interpreter {rv}"
            );
            let a = rv.abs();
            let kind = [
                a > 0.0 && a < 2f64.powi(-14),
                a == 65504.0,
                a.is_infinite() && f32::from_bits(x).is_finite(),
                a.is_nan(),
            ];
            for (n, k) in kinds.iter_mut().zip(kind) {
                *n += k as usize;
            }
        }
    }
    assert!(kinds.iter().all(|&n| n > 0), "{kinds:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Softmaxes of rows masked past a position, longer and shorter than the
/// threads of a block. The rows are outputs, so each step must store the
/// zeros past its position over the larger values of earlier steps.
#[test]
fn masked_softmax_stores_zeros_past_the_position() {
    let n = check(Case {
        name: "masked_softmax",
        src: include_str!("graphs/masked_softmax.fgir"),
        steps: 12,
        seed: 22,
        int_bounds: &[("pos", 700), ("at", 40)],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
    assert_eq!(n.rows, 2);
}

#[test]
fn softmax_xent_with_padding() {
    let n = check(Case {
        name: "xent",
        src: include_str!("../../frugl-codegen-c/tests/graphs/xent.fgir"),
        steps: 3,
        seed: 5,
        int_bounds: &[("tgt", 5)],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
}

/// Long rows of widely spread logits, with 256 threads per row and wide
/// softmax sums.
#[test]
fn softmax_xent_long_rows() {
    let n = check(Case {
        name: "xent_long",
        src: include_str!("../../frugl-codegen-c/tests/graphs/xent_long.fgir"),
        steps: 1,
        seed: 7,
        int_bounds: &[("tgt", 50000)],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
    assert!(n.rows > 0);
}

/// Row kernels of every block size: 32, 64, 128 and 256 threads.
#[test]
fn rows_of_every_width() {
    let n = check(Case {
        name: "rows",
        src: include_str!("../../frugl-codegen-metal/tests/graphs/rows.fgir"),
        steps: 2,
        seed: 10,
        int_bounds: &[("tgt", 97)],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
    assert!(n.rows >= 4);
}

/// Kernels with at most 8 inner iterations for each of many rows run one
/// thread per row. One with 9 and one with a single row run as blocks.
#[test]
fn short_rows_run_one_thread_each() {
    let n = check(Case {
        name: "short_rows",
        src: include_str!("graphs/short_rows.fgir"),
        steps: 2,
        seed: 4,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!((n.threads, n.rows, n.serial), (5, 2, 0));
}

#[test]
fn gather_and_scatter_add() {
    let n = check(Case {
        name: "gather",
        src: include_str!("../../frugl-codegen-c/tests/graphs/gather.fgir"),
        steps: 4,
        seed: 6,
        int_bounds: &[("idx", 5), ("idx1", 4)],
        scalars: &[("lr", 0.25)],
    });
    assert_eq!(n.serial, 0);
    assert!(n.threads > 0);
}

#[test]
fn scatter_add_into_an_accumulator() {
    let n = check(Case {
        name: "scatter_acc",
        src: include_str!("../../frugl-codegen-c/tests/graphs/scatter_acc.fgir"),
        steps: 4,
        seed: 8,
        int_bounds: &[("idx", 5), ("idx1", 4)],
        scalars: &[("lr", 0.25)],
    });
    assert_eq!(n.serial, 0);
}

/// A scatter_add of more rows than threads share runs 32 threads for each
/// column, from zeros, into an accumulator and along the last axis. Some
/// rows come several times and some not at all. One to 3 rows is a matmul
/// with a table that one thread for each token writes.
#[test]
fn scatter_add_of_many_rows() {
    let n = check(Case {
        name: "scatter_rows",
        src: include_str!("graphs/scatter_rows.fgir"),
        steps: 3,
        seed: 12,
        int_bounds: &[("idx", 70), ("few", 3)],
        scalars: &[],
    });
    assert_eq!((n.scatters, n.threads, n.serial), (3, 1, 0));
    assert_eq!(n.gemm, 2);
}

/// The gradient of a weight that holds a matrix for each expert, one row of
/// it for each expert that a token picked, is summed with a matmul too, from
/// zeros and into an accumulator. Matrix 5 gets no row.
#[test]
fn scatter_add_of_matrices() {
    let n = check(Case {
        name: "scatter_matrices",
        src: "input x: f32[2,20,6,4]\n\
              input y: f32[2,20,6,4]\n\
              input idx: i32[2,20]\n\
              %x = input(x) : f32[2,20,6,4]\n\
              %y = input(y) : f32[2,20,6,4]\n\
              %i = input(idx) : i32[2,20]\n\
              %s = scatter_add(%x, %i, axis=0) : f32[6,6,4]\n\
              %t = scatter_add(%y, %i, %s, axis=0) : f32[6,6,4]\n\
              output t = %t\n",
        steps: 2,
        seed: 6,
        int_bounds: &[("idx", 5)],
        scalars: &[],
    });
    assert_eq!((n.scatters, n.gemm), (0, 2));
}

/// Sums over the columns of matrices take 32 columns a block if there are
/// that many, also over a batch and with a mean. 48 columns and a sum whose
/// columns do not lie next to each other take a block each.
#[test]
fn column_sums_share_blocks() {
    let n = check(Case {
        name: "columns",
        src: include_str!("graphs/columns.fgir"),
        steps: 2,
        seed: 14,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!((n.lanes, n.rows, n.serial), (4, 6, 0));
}

#[test]
fn put_along_axis() {
    let n = check(Case {
        name: "put",
        src: include_str!("../../frugl-codegen-c/tests/graphs/put.fgir"),
        steps: 4,
        seed: 9,
        int_bounds: &[("pos", 5), ("at", 4)],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
}

/// Programs scheduled for a CPU have kernels whose outer iterations depend
/// on each other. Those run on one thread and give the same results.
#[test]
fn serial_kernels() {
    for case in [
        Case {
            name: "reduce_serial",
            src: include_str!("../../frugl-codegen-c/tests/graphs/reduce.fgir"),
            steps: 2,
            seed: 3,
            int_bounds: &[],
            scalars: &[],
        },
        Case {
            name: "gather_serial",
            src: include_str!("../../frugl-codegen-c/tests/graphs/gather.fgir"),
            steps: 4,
            seed: 6,
            int_bounds: &[("idx", 5), ("idx1", 4)],
            scalars: &[("lr", 0.25)],
        },
    ] {
        assert!(check_for(case, Target::Cpu, tol()).serial > 0);
    }
}

#[test]
fn split_params_with_momentum() {
    let n = check(Case {
        name: "split_momentum",
        src: include_str!("../../frugl-codegen-c/tests/graphs/split_momentum.fgir"),
        steps: 6,
        seed: 7,
        int_bounds: &[],
        scalars: &[("lr", 0.05), ("mu", 0.9)],
    });
    assert_eq!(n.serial, 0);
}

/// A kernel over values of one element runs on one thread of its block. The
/// others would add to the state once more each.
#[test]
fn a_scalar_in_two_passes_is_updated_once() {
    check(Case {
        name: "scalar_passes",
        src: "state s: f32[] = ones\n\
              input x: f32[]\n\
              %s = state(s) : f32[]\n\
              %x = input(x) : f32[]\n\
              %t = add(%s, %x) : f32[]\n\
              %h = cast(%t) : bf16[]\n\
              %y = cast(%h) : f32[]\n\
              output y = %y\n\
              update s = %t\n",
        steps: 3,
        seed: 1,
        int_bounds: &[],
        scalars: &[],
    });
}

#[test]
fn updates_in_place_and_copied() {
    let n = check(Case {
        name: "late_read",
        src: include_str!("../../frugl-codegen-c/tests/graphs/late_read.fgir"),
        steps: 4,
        seed: 0,
        int_bounds: &[],
        scalars: &[("lr", 0.25)],
    });
    assert_eq!(n.serial, 0);
}

#[test]
fn matmul_flags_batches_and_views() {
    let n = check(Case {
        name: "matmul",
        src: include_str!("../../frugl-codegen-c/tests/graphs/matmul.fgir"),
        steps: 2,
        seed: 1,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
    assert!(n.gemm > 0);
}

/// The matmuls of two adapters that read the same value and of their
/// gradients, joined for an NVIDIA GPU into three GEMMs that read and
/// write parts of shared buffers, next to the six GEMMs that stay as they
/// are. Scheduled as for Metal, each of the twelve matmuls has its GEMM.
#[test]
fn joined_matmuls() {
    let case = || Case {
        name: "joined",
        src: include_str!("graphs/joined_matmuls.fgir"),
        steps: 3,
        seed: 12,
        int_bounds: &[],
        scalars: &[],
    };
    assert_eq!(check(case()).gemm, 9);
    assert_eq!(check_for(case(), Target::Gpu, tol()).gemm, 12);
}

#[test]
fn large_gemm_and_parallel_loops() {
    let n = check(Case {
        name: "big",
        src: include_str!("../../frugl-codegen-c/tests/graphs/big.fgir"),
        steps: 1,
        seed: 9,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.serial, 0);
}

/// The tiny GPT's training step: every op of a transformer, AdamW and the
/// planned layout with in-place updates.
///
/// AdamW divides each gradient by the root of its running square plus
/// `eps`. With the program's `eps` of 1e-8 a rounding difference in a
/// gradient close to zero moves the param by up to the learning rate.
/// No bound holds. With an `eps` of 1e-3 the update is in proportion to
/// such gradients. An update can still be ten times more sensitive than
/// its gradient, relative to the largest of each, so the bound is ten
/// times the one for single ops.
#[test]
fn tiny_gpt_step() {
    let src = include_str!("../../../examples/tiny/tiny.frugl");
    let eps = "eps: f32 = 1e-8";
    assert!(src.contains(eps), "tiny.frugl no longer has `{eps}`");
    let m = frugl_front::compile(&src.replacen(eps, "eps: f32 = 1e-3", 1)).unwrap();
    let step = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap();
    let (_, classes) = tiny_step();
    let src: &'static str = Box::leak(text::print(&step.graph).into_boxed_str());
    let bound: &'static [(&str, u64)] = Box::leak(Box::new([("idx", classes), ("tgt", classes)]));
    let case = Case {
        name: "tiny_gpt",
        src,
        steps: 3,
        seed: 1,
        int_bounds: bound,
        scalars: &[("lr", 1e-3), ("t", 1.0)],
    };
    let n = check_for(case, Target::Cuda, 10.0 * tol());
    assert_eq!(n.serial, 0);
    assert!(n.elementwise > 0 && n.rows > 0 && n.gemm > 0);
}

/// The tiny GPT's forward and backward pass with SGD, whose updates are
/// in proportion to the gradients, within the bound for single ops.
#[test]
fn tiny_gpt_sgd_step() {
    let m = frugl_front::compile(include_str!("../../../examples/tiny/tiny.frugl")).unwrap();
    let step = build_step(&m.graph, "loss", Optimizer::Sgd).unwrap();
    let (_, classes) = tiny_step();
    let src: &'static str = Box::leak(text::print(&step.graph).into_boxed_str());
    let bound: &'static [(&str, u64)] = Box::leak(Box::new([("idx", classes), ("tgt", classes)]));
    let n = check(Case {
        name: "tiny_sgd",
        src,
        steps: 3,
        seed: 1,
        int_bounds: bound,
        scalars: &[("lr", 0.1)],
    });
    assert_eq!(n.serial, 0);
    assert!(n.elementwise > 0 && n.rows > 0 && n.gemm > 0);
}

/// Kernels that differ only in where their buffers live share a function.
/// The three kernels of each AdamW update are merged into one, so the
/// tiny GPT's step has far fewer functions than kernels.
#[test]
fn kernels_share_functions() {
    let (g, _) = tiny_step();
    let mut p = schedule_for(&g, Target::Cuda).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    let src = emit(&p, &layout, &options("tiny")).unwrap();
    let cu = &src.files.iter().find(|f| f.0 == "tiny.cu").unwrap().1;
    let names: HashSet<_> = kernels(cu).map(|k| k.0).collect();
    let functions = names.len();
    assert_eq!(functions, cu.matches("\nFRUGL_CUDA_KERNEL void ").count());
    assert!(functions > 0);
    let launched = cu.matches("    FRUGL_RUN(").count();
    let loops = p
        .kernels
        .iter()
        .filter(|k| matches!(k.body, KernelBody::Loop(_)))
        .count();
    assert!(launched < loops, "{launched} launches for {loops} kernels");
    assert!(
        functions * 3 < launched * 2,
        "{functions} functions for {launched} launches"
    );
    assert_eq!(launched, counts(&p, &layout).loops());
}

/// The small kernels between the matrix-vector products of a model that
/// generates one token at a time: an add, the sum of squares of a norm,
/// its scale, the scaling and the two halves of a rotation. They run as
/// one kernel, on one block, with the values of one kernel each.
#[test]
fn small_kernels_run_as_one() {
    let src = include_str!("graphs/small_kernels.fgir");
    let mut p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    frugl_plan::update_in_place(&mut p);
    assert!(p.kernels.len() >= 5, "{} kernels", p.kernels.len());
    let n = check(Case {
        name: "small_kernels",
        src,
        steps: 5,
        seed: 31,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!((n.rows, n.loops(), n.gemm), (1, 1, 0));
}

/// An RMS norm over 24 rows and its gradient, eight loop kernels as
/// scheduled, run as one kernel each with a block per row.
#[test]
fn norm_runs_as_one_kernel_each_way() {
    let src = include_str!("graphs/norm.fgir");
    let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    assert_eq!(p.kernels.len(), 9);
    let n = check(Case {
        name: "norm",
        src,
        steps: 2,
        seed: 37,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!((n.rows, n.loops(), n.gemm), (2, 2, 1));
}

/// A kernel over the rows of a sum joins it only if each row reads the
/// sums of its own row. `z` scales each row of `x` by its sum and joins
/// the kernel of the sum. `u` scales each column of `a` by the sum of a
/// row and stays a kernel of its own.
#[test]
fn rows_join_only_their_own_sums() {
    let n = check(Case {
        name: "own_rows",
        src: "input x: f32[12,24]\ninput a: f32[16,16]\n\
              %x = input(x) : f32[12,24]\n%a = input(a) : f32[16,16]\n\
              %s = reduce_sum(%x, axes=[1], keep) : f32[12,1]\n\
              %sb = broadcast(%s) : f32[12,24]\n%z = mul(%x, %sb) : f32[12,24]\n\
              %t = reduce_sum(%a, axes=[1]) : f32[16]\n\
              %tb = broadcast(%t) : f32[16,16]\n%u = mul(%a, %tb) : f32[16,16]\n\
              output z = %z\noutput u = %u\n",
        steps: 2,
        seed: 41,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!((n.rows, n.elementwise, n.loops()), (2, 1, 3));
}

/// The training step of one attention layer with `heads` query heads for
/// each of two key and value heads, over a batch of `batch` rows of 40
/// tokens, with `scores` as the operand of its softmax. Queries, keys and
/// values come from tables of their own, so no gradient is a sum of
/// matmuls, whose last bits CUDA does not keep. The tables have more rows
/// than a batch has tokens, so no matmul adds up their gradients.
fn attention_step(batch: usize, heads: usize, scores: &str) -> Graph {
    let src = format!(
        "const V = 128;  const B = {batch};  const T = 40;
const NKV = 2;  const G = {heads};  const HS = 8;
const QC = NKV * G * HS;  const KC = NKV * HS;

model Attention {{
  param q_e: f32[V, QC] = normal(0.5);
  param k_e: f32[V, KC] = normal(0.5);
  param v_e: f32[V, KC] = normal(0.5);
  param o_w: f32[V, QC] = normal(0.5);
}}

fn forward(m: Attention, idx: i32[B, T]) -> f32[B, T, V] {{
  let q = m.q_e[idx].reshape(B, T, NKV, G, HS).permute(0, 2, 3, 1, 4);
  let k = m.k_e[idx].reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let v = m.v_e[idx].reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let keep = (idx != 0).reshape(B, 1, 1, 1, T);
  let s = q @ k.T * (1.0 / sqrt(HS));
  let p = softmax({scores}, -1);
  return (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, QC) @ m.o_w.T;
}}

optimizer SGD(lr: f32) {{
  step(p, g, t) {{
    p = p - lr * g;
  }}
}}

train attention {{
  model     Attention;
  data      train = tokens(\"train.bin\", B, T);
  loss      mean(sum(tanh(forward(model, batch.idx)) + 1.0, -1));
  optimizer SGD(lr = 0.5);
  steps     1;
}}
"
    );
    let m = frugl_front::compile(&src).unwrap();
    build_step(&m.graph, "loss", Optimizer::Sgd).unwrap().graph
}

/// The softmax of an attention runs as one kernel each way with its mask
/// and scale, for a causal mask, a window, a batch with padding, grouped
/// heads and a batch of one. CUDA keeps the bits of the kernels of
/// [`Target::Cpu`], which store the masked scores and each gradient and
/// copy the heads for each matmul. The loop kernels of both are counted.
#[test]
fn attention_runs_its_softmax_as_one_kernel_each_way() {
    let causal = "causal_mask(s)";
    let padded = "causal_mask(where(keep, s, -1e9))";
    let masked = "softmax_bwd+causal_mask+mul";
    for (name, batch, heads, scores, grad, loops) in [
        ("causal", 3, 2, causal, masked, (25, 21)),
        ("window", 3, 2, "causal_mask(s, window=5)", masked, (25, 21)),
        (
            "padded",
            3,
            2,
            padded,
            "softmax_bwd+causal_mask+where+mul",
            (25, 21),
        ),
        (
            "padded_only",
            3,
            2,
            "where(keep, s, -1e9)",
            "softmax_bwd+where+mul",
            (25, 21),
        ),
        ("no_groups", 3, 1, causal, masked, (16, 14)),
        ("batch_of_one", 1, 2, causal, masked, (20, 19)),
    ] {
        let g = attention_step(batch, heads, scores);
        let src: &'static str = Box::leak(text::print(&g).into_boxed_str());
        let kernels = |target| {
            let mut p = schedule_for(&g, target).unwrap();
            frugl_plan::update_in_place(&mut p);
            let layout = frugl_plan::plan_for(&p, target).layout;
            (p, layout)
        };
        let ((p, layout), (cp, clayout)) = (kernels(Target::Cuda), kernels(Target::Cpu));
        let softmax: Vec<&str> = (p.kernels.iter())
            .filter_map(|k| k.label.split(' ').next())
            .filter(|l| l.contains("mask") || l.contains("softmax") && !l.contains("xent"))
            .collect();
        assert_eq!(softmax, ["softmax", grad], "{name}");
        let n = check(Case {
            name: Box::leak(format!("attention_{name}").into_boxed_str()),
            src,
            steps: 2,
            seed: 43,
            int_bounds: &[("idx", 11), ("tgt", 11)],
            scalars: &[("lr", 0.5)],
        });
        let before = counts(&cp, &clayout).loops();
        assert_eq!((before, n.loops()), loops, "{name}");
        if !have_cc() {
            continue;
        }
        let dir = scratch(&format!("attention_bits_{name}"));
        let scalars = [("lr", 0.5)];
        let feed = random_feed(&g, 3, 11, &scalars);
        std::fs::write(dir.join("feed.bin"), feed).unwrap();
        let _slot = slot();
        let [cuda, cpu] = [("cuda", &p, &layout), ("cpu", &cp, &clayout)].map(|(n, p, layout)| {
            let files = emit(p, layout, &options(n)).unwrap().files;
            build(&dir, n, &files, n, false);
            dump(&dir, n, 3, 1, &scalars, &format!("{n}.dump"), &[])
        });
        assert!(cuda == cpu, "{name}: the results differ");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// A step without inputs, scalars or states can queue and has nothing to
/// report. It still compiles and runs.
#[test]
fn a_step_that_reads_nothing_runs() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let src = "param p: f32[4] = [1.0, 2.0, 3.0, 4.0]\n%p = param(p) : f32[4]\n\
        %q = add(%p, %p) : f32[4]\nupdate p = %q\n";
    let g = text::parse(src).unwrap();
    let p = schedule_for(&g, Target::Cuda).unwrap();
    let layout = frugl_plan::plan_for(&p, Target::Cuda).layout;
    let files = emit(&p, &layout, &options("alone")).unwrap().files;
    let dir = scratch("alone");
    let bytes = {
        let _slot = slot();
        build(&dir, "alone", &files, "alone", false);
        run(driver(&dir, "alone").args(["-q", "-n", "2", "--dump", "1.dump"]));
        std::fs::read(dir.join("1.dump")).unwrap()
    };
    let got = parse_dump(&p, &bytes, 2);
    assert_eq!(got.last().unwrap(), &[4.0, 8.0, 12.0, 16.0]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An out-of-range index fails the step instead of reading or writing
/// outside the table, in gather and in scatter_add.
#[test]
fn bad_index_fails_the_step() {
    if !have_cc() {
        eprintln!("bad_index: skipped, no `cc` found");
        return;
    }
    let gather = "param table: f32[5,4] = normal(1.0)\n\
         input idx: i32[6]\n\
         %t = param(table) : f32[5,4]\n\
         %i = input(idx) : i32[6]\n\
         %g = gather(%t, %i, axis=0) : f32[6,4]\n\
         output g = %g\n";
    let scatter = "input idx: i32[6]\n\
         input src: f32[6,4]\n\
         %i = input(idx) : i32[6]\n\
         %x = input(src) : f32[6,4]\n\
         %s = scatter_add(%x, %i, axis=0) : f32[5,4]\n\
         output s = %s\n";
    // Rows that are sorted by the matrix they pick, on the host.
    let sorted = "param table: f32[5,4,3] = normal(1.0)\n\
         input idx: i32[6]\n\
         %t = param(table) : f32[5,4,3]\n\
         %i = input(idx) : i32[6]\n\
         %x = const(1) : f32[6,9,3]\n\
         %g = gather(%t, %i, axis=0) : f32[6,4,3]\n\
         %y = matmul(%x, %g, tb) : f32[6,9,4]\n\
         output y = %y\n";
    for (n, src) in [
        ("badgather", gather),
        ("badscatter", scatter),
        ("badsorted", sorted),
    ] {
        let g = text::parse(src).unwrap();
        let p = schedule_for(&g, Target::Cuda).unwrap();
        let layout = Layout::no_reuse(&p);
        let src = emit(&p, &layout, &options(n)).unwrap();
        let dir = scratch(n);
        // The last index is out of range for 5 rows.
        let mut feed = Vec::new();
        push_values(&mut feed, DType::I32, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        if n == "badscatter" {
            push_values(&mut feed, DType::F32, &[1.0; 24]);
        }
        std::fs::write(dir.join("feed.bin"), &feed).unwrap();
        let _slot = slot();
        build(&dir, n, &src.files, n, false);
        let out = driver(&dir, n)
            .args(["--feed", "feed.bin"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.code() == Some(1) && stderr.contains("failed with error 1"),
            "{n}: {}\n{stderr}",
            out.status
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// A step that fails on an index leaves the params as they were, though
/// the host only reads the step status at the end: the kernel that updates
/// the table reads it on the GPU. The next step runs as usual.
#[test]
fn failed_step_leaves_params_alone() {
    if !have_cc() {
        eprintln!("failed_step: skipped, no `cc` found");
        return;
    }
    let n = "failed_step";
    let g = text::parse(include_str!(
        "../../frugl-codegen-c/tests/graphs/gather.fgir"
    ))
    .unwrap();
    let p = schedule_for(&g, Target::Cuda).unwrap();
    let layout = Layout::no_reuse(&p);
    let mut files = emit(&p, &layout, &options(n)).unwrap().files;
    let cu = &files.iter().find(|f| f.0.ends_with(".cu")).unwrap().1;
    assert!(!cu.contains("frugl_cuda_status(m_)"), "{cu}");
    let main = files.iter_mut().find(|f| f.0.ends_with("_main.c")).unwrap();
    main.1 = format!(
        "#include \"{n}.h\"
int main(void)
{{
    {n}_model *m = {n}_create(malloc({n}_arena_bytes()), 3);
    int32_t idx[6] = {{0, 1, 2, 3, 4, 5}}, idx1[3] = {{0, 1, 2}};
    float src[24], before[20], lr = 0.25f;
    const void *in[3] = {{idx, idx1, src}};
    int i;
    for (i = 0; i < 24; i++)
        src[i] = (float)(i + 1);
    memcpy(before, {n}_persistent_data(m, 0), sizeof before);
    /* The last index is out of range for 5 rows. */
    {n}_step_v(m, in, &lr);
    if ({n}_error(m) != FRUGL_ERR_INDEX)
        return 2;
    if (memcmp(before, {n}_persistent_data(m, 0), sizeof before))
        return 3;
    idx[5] = 0;
    {n}_step_v(m, in, &lr);
    if ({n}_error(m) != FRUGL_OK)
        return 4;
    return memcmp(before, {n}_persistent_data(m, 0), sizeof before) ? 0 : 5;
}}
"
    );
    let dir = scratch(n);
    let _slot = slot();
    for (exe, other) in [("one", false), ("other", true)] {
        build(&dir, n, &files, exe, other);
        let out = driver(&dir, exe).output().unwrap();
        assert!(out.status.success(), "{n} {exe}: {}", out.status);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A step that picks rows of the frozen table `e` and multiplies them by the
/// two layers of the frozen `w`, all stored as `d`. It trains `t`.
fn frozen_step(d: &str) -> String {
    format!(
        "param e: {d}[40,64] = normal(0.5)\nparam w: {d}[2,64,64] = normal(0.1)\n\
         param t: f32[64] = zeros\ninput idx: i32[3,5]\nscalar lr\n\
         %e = param(e) : {d}[40,64]\n%idx = input(idx) : i32[3,5]\n\
         %e1 = cast(%e) : f32[40,64]\n%x1 = gather(%e1, %idx, axis=0) : f32[3,5,64]\n\
         %x2 = reshape(%x1) : f32[15,64]\n%w = param(w) : {d}[2,64,64]\n%w1 = cast(%w) : f32[2,64,64]\n\
         %a = slice(%w1, start=[0,0,0], end=[1,64,64]) : f32[1,64,64]\n\
         %a1 = reshape(%a) : f32[64,64]\n\
         %b = slice(%w1, start=[1,0,0], end=[2,64,64]) : f32[1,64,64]\n\
         %b1 = reshape(%b) : f32[64,64]\n\
         %y = matmul(%x2, %a1, tb) : f32[15,64]\n%z = matmul(%y, %b1, tb) : f32[15,64]\n\
         %s = reduce_sum(%z, axes=[0]) : f32[64]\n%lr = scalar(lr) : f32[]\n\
         %lr1 = broadcast(%lr) : f32[64]\n%g = mul(%s, %lr1) : f32[64]\n\
         %t = param(t) : f32[64]\n%u = add(%t, %g) : f32[64]\n\
         output z = %z\nupdate t = %u\n"
    )
}

/// Frozen weights in host memory: of a table the step copies the rows that
/// the batch picks and of a stack a layer at a time, while kernels run. The
/// second build ends each copy as late as a GPU may, with NaNs until then.
#[test]
fn copies_from_host_memory_arrive_in_time() {
    for (d, name) in [("bf16", "wait_bf16"), ("q8", "wait_q8"), ("q4", "wait_q4")] {
        waits_in_time(d, name, &[]);
    }
}

/// The same with the stack on the disk. A run has more reads than there are
/// buffers for them, so a later one takes the buffer of an earlier one.
#[test]
fn copies_from_the_disk_arrive_in_time() {
    for (d, name) in [("bf16", "disk_bf16"), ("q8", "disk_q8"), ("q4", "disk_q4")] {
        waits_in_time(d, name, &["w"]);
    }
}

/// Checks the step of [`frozen_step`] in `d` with its table and its stack in
/// host memory, `disk` of them on the disk.
fn waits_in_time(d: &str, name: &'static str, disk: &[&str]) {
    let src: &'static str = Box::leak(frozen_step(d).into_boxed_str());
    let g = text::parse(src).unwrap();
    let waiting = Waiting {
        names: ["e", "w"].map(String::from).to_vec(),
        disk: disk.iter().map(|n| n.to_string()).collect(),
        kept: 0,
    };
    let (p, _, plan) = prepare_waiting(&g, Target::Cuda, &waiting, 1 << 20).unwrap();
    assert_eq!(frugl_plan::waiting(&p), waiting);
    let rows = |k: &Arc<Kernel>| match &k.body {
        KernelBody::Fetch(f) => f.rows.map(|r| (r.bound, p.buffer(f.to).elems)),
        _ => None,
    };
    let rows: Vec<_> = p.kernels.iter().filter_map(rows).collect();
    assert_eq!(rows, [(40, 15 * 64)]);
    let files = emit(&p, &plan.layout, &options(name)).unwrap().files;
    let source = &files.iter().find(|f| f.0.ends_with(".cu")).unwrap().1;
    let reads = source.matches("frugl_cuda_read(m_").count();
    assert_eq!(reads, 2 * disk.len(), "{source}");
    let case = Case {
        name,
        src,
        steps: if disk.is_empty() { 3 } else { 6 },
        seed: 5,
        int_bounds: &[("idx", 40)],
        scalars: &[("lr", 0.01)],
    };
    check_program(case, &g, &p, &plan.layout, tol(), Widen::F32);
}

/// Optimizer states and gradients that go to host memory and come back, in a
/// step that clips the norm of all gradients, so that the first of them waits
/// for the last one. The second build ends each copy as late as a GPU may, with
/// NaNs until then, in both ways. It takes up to a minute, as `cc` compiles 12
/// layers. With 6 of them only 8 gradients wait.
#[test]
fn copies_back_to_host_memory_land_in_time() {
    let states = |g: &Graph| g.states.iter().map(|s| s.name.clone()).collect();
    let grads = |b: &Buffer| b.origin.phase == Phase::Backward;
    back_in_time("back", &small(12, 8), 1 << 20, states, grads);
}

/// The same where each layer runs on some texts after another. What waits while
/// the other texts run takes over the host memory of an earlier layer.
// Slow: `cc` compiles 8 parts of 4 layers.
#[test]
fn shared_host_memory_is_free_in_time() {
    let states = |g: &Graph| g.states.iter().map(|s| s.name.clone()).collect();
    let src = include_str!("../../frugl-plan/tests/tiny_in_parts.frugl")
        .replacen("const L = 2; ", "const L = 4; ", 1)
        .replacen("const B = 8; ", "const B = 1; ", 1);
    let grads = |b: &Buffer| b.origin.phase == Phase::Backward;
    let [places, copies] = back_in_time("shared", &src, 1 << 20, states, grads);
    assert!(places < copies, "{copies} copies to {places} places");
}

/// The same for the values that the backward pass reads, such as the input of
/// each layer. Those of 1 MiB and more wait, so the batch is large.
#[test]
fn values_for_the_backward_pass_land_in_time() {
    let values = |_: &Graph| vec!["kept values".to_string()];
    back_in_time("values", &small(12, 512), 1 << 30, values, |b| {
        b.origin.phase == Phase::Forward
    });
}

/// examples/tiny with these layers on `rows` texts.
fn small(layers: usize, rows: usize) -> String {
    include_str!("../../../examples/tiny/tiny.frugl")
        .replacen("const L = 2; ", &format!("const L = {layers}; "), 1)
        .replacen("const B = 8; ", &format!("const B = {rows}; "), 1)
}

/// Trains the small layers of `src` with what `names` gives in host memory and
/// `room` bytes on the GPU, where more than 10 temps like `waits` go too. Gives
/// how many places in host memory they have and how many copies go there.
fn back_in_time(
    name: &'static str,
    src: &str,
    room: u64,
    names: impl Fn(&Graph) -> Vec<String>,
    waits: impl Fn(&Buffer) -> bool,
) -> [usize; 2] {
    let tiny = src.replacen(
        "  steps",
        "  store bf16 for params;\n  clip_grad_norm 0.5;\n  steps",
        1,
    );
    let texts = [
        include_str!("../../../examples/tiny/rhymes.txt"),
        include_str!("../../../examples/tiny/rhymes_val.txt"),
    ];
    let t = frugl_train::Trainer::from_texts(&frugl_front::compile(&tiny).unwrap(), &texts);
    let g = t.unwrap().step;
    let names = Waiting::in_memory(names(&g));
    let (p, _, plan) = prepare_waiting(&g, Target::Cuda, &names, room).unwrap();
    let temps = p.host.iter().map(|&b| p.buffer(b));
    let temps = temps.filter(|b| !b.kind.is_persistent());
    let temps = temps.filter(|b| waits(b)).count();
    assert!(temps > 10, "{temps} of {} kernels", p.kernels.len());
    // Kernels run while a copy goes back.
    let way = |k: &Kernel| match &k.body {
        KernelBody::Fetch(f) => Some(f.way),
        _ => None,
    };
    let next = |w: &[Arc<Kernel>]| way(&w[0]) == Some(Way::ToHost) && way(&w[1]).is_none();
    assert!(p.kernels.windows(2).any(next));
    let to_host = |k: &&Arc<Kernel>| {
        matches!(&k.body, KernelBody::Fetch(f)
            if f.way == Way::ToHost && !p.buffer(f.to).kind.is_persistent() && waits(p.buffer(f.to)))
    };
    let shared = [temps, p.kernels.iter().filter(to_host).count()];
    let case = Case {
        name,
        src: "",
        steps: 3,
        seed: 5,
        int_bounds: &[("idx", 30), ("tgt", 30)],
        scalars: &[("t", 1.0), ("lr", 1e-3)],
    };
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return shared;
    }
    let mut rng = Rng(7);
    let feeds: Vec<Feed> = (0..case.steps)
        .map(|_| gen_feed(&g, &case, &mut rng))
        .collect();
    let dir = scratch(case.name);
    std::fs::write(dir.join("feed.bin"), feed_bytes(&g, &case, &feeds)).unwrap();
    let (plain, _, on_gpu) = prepare_waiting(&g, Target::Cuda, &Waiting::default(), 0).unwrap();
    let [want, got] = [("plain", &plain, &on_gpu), ("host", &p, &plan)].map(|(n, p, plan)| {
        let files = emit(p, &plan.layout, &options(n)).unwrap().files;
        build_and_dump(&dir, n, &files, case.steps, case.seed, case.scalars)
    });
    assert!(want == got, "the step in host memory gives other bits");
    std::fs::remove_dir_all(&dir).unwrap();
    shared
}

/// The host finds a row that the table in its memory does not have. The step
/// fails as it does when a kernel finds it, and the next one runs.
#[test]
fn a_bad_row_of_a_table_in_host_memory_fails_the_step() {
    if !have_cc() {
        eprintln!("bad_row: skipped, no `cc` found");
        return;
    }
    let n = "bad_row";
    let g = text::parse(&frozen_step("q4")).unwrap();
    let names = ["e", "w"].map(String::from);
    let (p, _, plan) =
        prepare_waiting(&g, Target::Cuda, &Waiting::in_memory(names.to_vec()), 0).unwrap();
    let mut files = emit(&p, &plan.layout, &options(n)).unwrap().files;
    let main = files.iter_mut().find(|f| f.0.ends_with("_main.c")).unwrap();
    main.1 = format!(
        "#include \"{n}.h\"
int main(void)
{{
    {n}_model *m = {n}_create(malloc({n}_arena_bytes()), 3);
    int32_t idx[15] = {{0}};
    float before[64], lr = 0.25f;
    const void *in[1] = {{idx}};
    const int32_t bad[2] = {{40, -1}};
    int i;
    memcpy(before, {n}_persistent_data(m, 2), sizeof before);
    for (i = 0; i < 2; i++) {{
        idx[14] = bad[i];
        {n}_step_v(m, in, &lr);
        if ({n}_error(m) != FRUGL_ERR_INDEX)
            return 2;
        if (memcmp(before, {n}_persistent_data(m, 2), sizeof before))
            return 3;
    }}
    idx[14] = 39;
    {n}_step_v(m, in, &lr);
    if ({n}_error(m) != FRUGL_OK)
        return 4;
    return memcmp(before, {n}_persistent_data(m, 2), sizeof before) ? 0 : 5;
}}
"
    );
    let dir = scratch(n);
    let _slot = slot();
    for (exe, other) in [("one", false), ("other", true)] {
        build(&dir, n, &files, exe, other);
        let out = driver(&dir, exe).output().unwrap();
        assert!(out.status.success(), "{n} {exe}: {}", out.status);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Two layers that pick experts of 6 each from two tables, as a mixture of
/// experts does. The first layer's are read again at the end.
fn experts(up: &str, down: &str) -> String {
    let mut src = format!(
        "param u: {up}[12,128,256] = normal(0.3)\nparam d: {down}[12,256,128] = normal(0.3)\n\
         param bias: f32[256] = normal(0.1)\n\
         input a: i32[4]\ninput b: i32[4]\ninput x: f32[4,1,256]\n\
         %us = param(u) : {up}[12,128,256]\n%ds = param(d) : {down}[12,256,128]\n\
         %u = cast(%us) : f32[12,128,256]\n%d = cast(%ds) : f32[12,256,128]\n\
         %bias = param(bias) : f32[256]\n\
         %a = input(a) : i32[4]\n%b = input(b) : i32[4]\n%x0 = input(x) : f32[4,1,256]\n"
    );
    for (k, (first, pick)) in [(0, "a"), (6, "b"), (0, "a")].into_iter().enumerate() {
        let (end, next) = (first + 6, k + 1);
        src += &format!(
            "%p{k} = slice(%u, start=[{first},0,0], end=[{end},128,256]) : f32[6,128,256]\n\
             %q{k} = slice(%d, start=[{first},0,0], end=[{end},256,128]) : f32[6,256,128]\n\
             %g{k} = gather(%p{k}, %{pick}, axis=0) : f32[4,128,256]\n\
             %h{k} = gather(%q{k}, %{pick}, axis=0) : f32[4,256,128]\n\
             %y{k} = matmul(%x{k}, %g{k}, tb) : f32[4,1,128]\n%t{k} = tanh(%y{k}) : f32[4,1,128]\n\
             %z{k} = matmul(%t{k}, %h{k}, tb) : f32[4,1,256]\n\
             %x{next} = add(%x{k}, %z{k}) : f32[4,1,256]\n"
        );
    }
    src + "%s = add(%bias, %bias) : f32[256]\noutput o = %x3\nupdate bias = %s\n"
}

/// Experts wait in host memory and the GPU holds those used last: as few as
/// a layer picks, some and all. Each picks what the interpreter picks from the
/// tables, step after step.
#[test]
fn experts_in_host_memory_come_when_they_are_picked() {
    for (up, down) in [
        ("q4", "q4"),
        ("q8", "bf16"),
        ("f16", "q4"),
        ("ternary", "ternary"),
    ] {
        let src: &'static str = Box::leak(experts(up, down).into_boxed_str());
        let g = text::parse(src).unwrap();
        let (whole, ..) = prepare(&g, Target::Cuda).unwrap();
        for slots in [4, 7, 12] {
            let mut p = whole.clone();
            let plan = cache_tables(&mut p, Target::Cuda, &["u", "d"].map(String::from), slots);
            let layout = plan.unwrap().layout;
            let files = emit(&p, &layout, &options("experts")).unwrap().files;
            let cu = &files.iter().find(|(f, _)| f.ends_with(".cu")).unwrap().1;
            // One look for the two matmuls of a layer.
            assert_eq!(cu.matches("frugl_cuda_keep(m_").count(), 3);
            let case = Case {
                name: Box::leak(format!("experts_{up}_{down}_{slots}").into_boxed_str()),
                src,
                steps: 6,
                seed: 3,
                int_bounds: &[("a", 6), ("b", 6)],
                scalars: &[],
            };
            check_program(case, &g, &p, &layout, GEMM_TOL, Widen::F32);
        }
    }
}

/// A layer whose many rows run in cuBLAS, sorted by their expert, does so with
/// any number of experts on the GPU, since a GEMV rounds in another way.
#[test]
fn a_cache_does_not_change_how_experts_multiply() {
    let src = "param w: bf16[12,256,512] = normal(0.1)\n\
               input a: i32[64]\ninput b: i32[64]\ninput x: f32[64,1,512]\n\
               %ws = param(w) : bf16[12,256,512]\n%w = cast(%ws) : f32[12,256,512]\n\
               %a = input(a) : i32[64]\n%b = input(b) : i32[64]\n\
               %x = input(x) : f32[64,1,512]\n\
               %p = slice(%w, start=[0,0,0], end=[6,256,512]) : f32[6,256,512]\n\
               %q = slice(%w, start=[6,0,0], end=[12,256,512]) : f32[6,256,512]\n\
               %g = gather(%p, %a, axis=0) : f32[64,256,512]\n\
               %h = gather(%q, %b, axis=0) : f32[64,256,512]\n\
               %y = matmul(%x, %g, tb) : f32[64,1,256]\n\
               %z = matmul(%x, %h, tb) : f32[64,1,256]\n\
               output y = %y\noutput z = %z\n";
    let g = text::parse(src).unwrap();
    let (whole, _, plan) = prepare(&g, Target::Cuda).unwrap();
    let sorted = |p: &KernelProgram, at: &Layout| {
        let files = emit(p, at, &options("sorted")).unwrap().files;
        let cu = &files.iter().find(|(f, _)| f.ends_with(".cu")).unwrap().1;
        cu.matches("frugl_cuda_gemm_picked(m_").count()
    };
    assert_eq!(sorted(&whole, &plan.layout), 2);
    for slots in [6, 12] {
        let mut p = whole.clone();
        let layout = (cache_tables(&mut p, Target::Cuda, &["w".into()], slots).unwrap()).layout;
        assert_eq!(sorted(&p, &layout), 2);
        if !have_cc() {
            eprintln!("experts_sorted: skipped, no `cc` found");
            continue;
        }
        let case = Case {
            name: ["experts_sorted_6", "experts_sorted_12"][slots / 12],
            src,
            steps: 3,
            seed: 5,
            int_bounds: &[("a", 6), ("b", 6)],
            scalars: &[],
        };
        check_program(case, &g, &p, &layout, GEMM_TOL, Widen::F32);
    }
}

/// An expert that its table does not have fails the step before a param
/// changes, and the steps after it run. One that the caller writes between two
/// steps is copied again.
#[test]
fn a_bad_expert_fails_the_step_and_a_new_one_is_read() {
    if !have_cc() {
        eprintln!("bad_expert: skipped, no `cc` found");
        return;
    }
    let n = "bad_expert";
    let g = text::parse(&experts("bf16", "bf16")).unwrap();
    let (mut p, ..) = prepare(&g, Target::Cuda).unwrap();
    let plan = cache_tables(&mut p, Target::Cuda, &["u", "d"].map(String::from), 5).unwrap();
    let mut files = emit(&p, &plan.layout, &options(n)).unwrap().files;
    let main = files.iter_mut().find(|f| f.0.ends_with("_main.c")).unwrap();
    main.1 = format!(
        "#include \"{n}.h\"
void {n}_release(void *arena);
int main(void)
{{
    void *arena = malloc({n}_arena_bytes());
    {n}_model *m = {n}_create(arena, 3);
    int32_t a[4] = {{0, 1, 2, 3}}, b[4] = {{5, 5, 0, 1}};
    float x[1024], before[256], first[1024], bias[256];
    const void *in[3] = {{a, b, x}};
    const int32_t bad[2] = {{6, -1}};
    uint16_t *d;
    int i;
    for (i = 0; i < 1024; i++)
        x[i] = (float)(i % 7) - 3.0f;
    {n}_step_v(m, in, NULL);
    if ({n}_error(m) != FRUGL_OK)
        return 2;
    memcpy(first, {n}_output(m, 0), sizeof first);
    memcpy(before, {n}_persistent_data(m, 2), sizeof before);
    for (i = 0; i < 2; i++) {{
        b[3] = bad[i];
        {n}_step_v(m, in, NULL);
        if ({n}_error(m) != FRUGL_ERR_INDEX)
            return 3;
        if (memcmp(before, {n}_persistent_data(m, 2), sizeof before))
            return 4;
    }}
    b[3] = 1;
    {n}_step_v(m, in, NULL);
    if ({n}_error(m) != FRUGL_OK || memcmp(first, {n}_output(m, 0), sizeof first))
        return 5;
    memcpy(bias, {n}_persistent_data(m, 2), sizeof bias);
    if (!memcmp(before, bias, sizeof bias))
        return 6;
    d = (uint16_t *){n}_persistent_data(m, 1);
    for (i = 0; i < 12 * 256 * 128; i++)
        d[i] = 0;
    {n}_step_v(m, in, NULL);
    if ({n}_error(m) != FRUGL_OK || memcmp(x, {n}_output(m, 0), sizeof x))
        return 7;
    {n}_release(arena);
    free(arena);
    return 0;
}}
"
    );
    let dir = scratch(n);
    let _slot = slot();
    for (exe, other) in [("one", false), ("other", true)] {
        build(&dir, n, &files, exe, other);
        let out = driver(&dir, exe).output().unwrap();
        assert!(out.status.success(), "{n} {exe}: {}", out.status);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Layers that run one after another and pick more experts than the GPU
/// holds, as the chunks of a long prompt do, leave most of them there for the
/// next pass. Leaving out the oldest one each time would copy all of them in
/// each pass. Picks that fit are copied once, and every pick finds its expert.
#[test]
fn a_pass_over_more_experts_than_fit_copies_only_a_few() {
    if !have_cc() {
        eprintln!("expert_passes: skipped, no `cc` found");
        return;
    }
    let dir = scratch("expert_passes");
    std::fs::write(dir.join("frugl_cuda.h"), frugl_codegen_cuda::HOST).unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    // Four layers of six experts, each a matrix of eight bytes. The arena on
    // the GPU has the picks, their slots and then the experts.
    let main = "#define FRUGL_CUDA_HOST_AT 4096
#include \"frugl_cuda.h\"
#include <stdio.h>
enum { LAYERS = 4, EXPERTS = 6, ALL = LAYERS * EXPERTS, BYTES = 8 };
static uint8_t host[ALL * BYTES], dev[64 + ALL * BYTES];
/* What four passes after the first copy with `slots` slots, or -1 for a
 * wrong expert. */
static int copies(int slots, int picks)
{
    static frugl_cuda_model m;
    const frugl_cuda_table table = {0, 0, 64, 0, BYTES, 0};
    int pass, l, i, n = 0;
    memset(&m, 0, sizeof m);
    m.dev = dev;
    for (pass = 0; pass < 5; pass++)
        for (l = 0; l < LAYERS; l++) {
            int32_t *at = (int32_t *)dev;
            for (i = 0; i < picks; i++) {
                at[i] = (i + pass) % picks;
                if (pass)
                    n += !m.cache || m.cache->slot[l * EXPERTS + at[i]] < 0;
            }
            frugl_cuda_keep(&m, host, &table, 1, ALL, slots, 0, 1, (size_t)picks, l * EXPERTS,
                            EXPERTS, 32);
            for (i = 0; i < picks; i++)
                if (memcmp(dev + 64 + ((int32_t *)(dev + 32))[i] * BYTES,
                           host + (l * EXPERTS + at[i]) * BYTES, BYTES))
                    return -1;
        }
    free(m.cache);
    return n;
}
int main(void)
{
    int i;
    for (i = 0; i < ALL * BYTES; i++)
        host[i] = (uint8_t)(i * 7 + i / 8);
    printf(\"%d %d %d %d\", copies(24, 6), copies(18, 6), copies(6, 6),
           copies(18, 4));
    return 0;
}
";
    std::fs::write(dir.join("main.c"), main).unwrap();
    let mut flags = EMULATE_FLAGS.to_vec();
    flags.extend(["-Wall", "-Wextra", "-Werror", "-O2", "-Wno-unused-function"]);
    build_c(&dir, &flags, &["main.c"], "passes", &["-lm"]);
    let out = driver(&dir, "passes").output().unwrap();
    assert!(out.status.success(), "{}", out.status);
    // With 18 slots no way copies fewer than 24 of the 96 picks.
    assert_eq!(String::from_utf8_lossy(&out.stdout), "0 30 96 0");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Matmuls in f16 stop a step at a weight that f16 cannot hold before any
/// param changes. `w` is read as B before the first update. `v`
/// multiplies from the left, so no matmul reads it as B by then, and the
/// step may also train on it. An infinite weight is no error, as in f32.
#[test]
fn a_weight_too_large_for_f16_changes_no_params() {
    if !have_cc() {
        eprintln!("large_weight: skipped, no `cc` found");
        return;
    }
    large_weight("large_weight", Target::Cuda);
    large_weight("large_weight_once", Target::CudaF16 { least: 0 });
}

/// The test above for a step scheduled for `target`.
fn large_weight(n: &str, target: Target) {
    let fwd = "param w: f32[24,32] = normal(0.1)\n\
               param v: f32[12,24] = normal(0.1)\n\
               param c: f32[12,64] = normal(0.1)\n\
               input x: f32[64,32]\n\
               %x = input(x) : f32[64,32]\n\
               %w = param(w) : f32[24,32]\n\
               %v = param(v) : f32[12,24]\n\
               %c = param(c) : f32[12,64]\n\
               %y = matmul(%x, %w, tb) : f32[64,24]\n\
               %h = tanh(%y) : f32[64,24]\n\
               %vh = matmul(%v, %h, tb) : f32[12,64]\n\
               %z = add(%vh, %c) : f32[12,64]\n\
               %sq = mul(%z, %z) : f32[12,64]\n\
               %loss = reduce_sum(%sq, axes=[0,1]) : f32[]\n\
               output loss = %loss\n";
    let step = build_step(&text::parse(fwd).unwrap(), "loss", Optimizer::Sgd).unwrap();
    let mut p = schedule_for(&step.graph, target).unwrap();
    assert!(frugl_plan::update_in_place(&mut p).done > 0);
    let names: Vec<_> = (p.persistent.iter())
        .map(|&b| p.buffer(b).name.clone())
        .collect();
    assert_eq!(names, ["w", "v", "c"]);
    let at = Layout::no_reuse(&p);
    let mut files = emit_with(&p, &at, &options(n), Widen::F16From(0))
        .unwrap()
        .files;
    let main = files.iter_mut().find(|f| f.0.ends_with("_main.c")).unwrap();
    main.1 = format!(
        "#include \"{n}.h\"
static const size_t bytes[3] = {{24 * 32 * 4, 12 * 24 * 4, 12 * 64 * 4}};
static float before[3][1024];
/* 1 if a step changed no param, with the old value back in param `i`. */
static int same({n}_model *m)
{{
    int i, ok = 1;
    for (i = 0; i < 3; i++)
        ok = ok && !memcmp(before[i], {n}_persistent_data(m, i), bytes[i]);
    return ok;
}}
int main(void)
{{
    {n}_model *m = {n}_create(malloc({n}_arena_bytes()), 3);
    static float x[64 * 32];
    float lr = 1e-9f, old;
    const void *in[1] = {{x}};
    int i, e;
    for (i = 0; i < 64 * 32; i++)
        x[i] = (float)(i % 7) - 3.0f;
    for (i = 0; i < 2; i++) {{
        float *p = (float *){n}_persistent_data(m, i);
        int j;
        old = p[5];
        p[5] = i ? 70000.0f : -65520.0f;
        for (j = 0; j < 3; j++)
            memcpy(before[j], {n}_persistent_data(m, j), bytes[j]);
        {n}_step_v(m, in, &lr);
        e = {n}_error(m);
        if (e != 3 && (e != FRUGL_OK || i == 0))
            return 2 + i;
        if (e == 3 && !same(m))
            return 4 + i;
        p = (float *){n}_persistent_data(m, i);
        p[5] = old;
    }}
    /* The largest value that f16 holds trains. */
    lr = 1e-3f;
    ((float *){n}_persistent_data(m, 0))[5] = 65504.0f;
    {n}_step_v(m, in, &lr);
    if ({n}_error(m) != FRUGL_OK || same(m))
        return 6;
    ((float *){n}_persistent_data(m, 0))[5] = INFINITY;
    {n}_step_v(m, in, &lr);
    return {n}_error(m) == FRUGL_OK ? 0 : 7;
}}
"
    );
    let dir = scratch(n);
    let _slot = slot();
    for (exe, reverse) in [("fwd", false), ("rev", !on_gpu())] {
        build(&dir, n, &files, exe, reverse);
        let out = driver(&dir, exe).output().unwrap();
        assert!(out.status.success(), "{n} {exe}: {}", out.status);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A step that has changed a param must not stop at a weight too large for
/// f16, so a matmul may only keep the scale of weights that one checked
/// before. Here `w` grows past 65504 between two matmuls that read it. The
/// second one scales it. `a` was checked and has not changed since. No
/// matmul read `v` before the update.
#[test]
fn weights_that_changed_are_scaled_in_f16() {
    let src = "param w: f32[32,32] = normal(0.1)\n\
               param a: f32[24,32] = normal(0.1)\n\
               param v: f32[24,32] = normal(0.1)\n\
               input x: f32[64,32]\n\
               scalar lr\n\
               %x = input(x) : f32[64,32]\n\
               %w = param(w) : f32[32,32]\n\
               %a = param(a) : f32[24,32]\n\
               %v = param(v) : f32[24,32]\n\
               %lr = scalar(lr) : f32[]\n\
               %grow = broadcast(%lr) : f32[32,32]\n\
               %xw = matmul(%x, %w, tb) : f32[64,32]\n\
               %xa = matmul(%x, %a, tb) : f32[64,24]\n\
               %wn = mul(%w, %grow) : f32[32,32] loc(\"update/w\", phase=update)\n\
               %h = matmul(%xw, %wn, tb) : f32[64,32]\n\
               %t = tanh(%h) : f32[64,32]\n\
               %ta = matmul(%t, %a, tb) : f32[64,24]\n\
               %tv = matmul(%t, %v, tb) : f32[64,24]\n\
               output xa = %xa\n\
               output h = %h\n\
               output ta = %ta\n\
               output tv = %tv\n\
               update w = %wn\n";
    let mut p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    assert_eq!(frugl_plan::update_in_place(&mut p).done, 1);
    let at = Layout::no_reuse(&p);
    let files = emit_with(&p, &at, &options("changed"), Widen::F16From(0)).unwrap();
    let (_, cu) = (files.files.iter()).find(|f| f.0.ends_with(".cu")).unwrap();
    // How each matmul stores its B: 2 keeps the scale and checks the size.
    let half: Vec<&str> = (cu.split("    frugl_cuda_gemm_narrow(m_, ").skip(1))
        .map(|call| &call[..1])
        .collect();
    assert_eq!(half, ["1", "1", "2", "1", "2"]);
    let case = Case {
        name: "changed",
        src,
        steps: 1,
        seed: 5,
        int_bounds: &[],
        scalars: &[("lr", 1e6)],
    };
    check_with(case, Target::Cuda, ROUNDED_TOL, Widen::F16From(0));
    // So does a step that keeps its values in f16 between kernels. A small
    // factor stands in for tanh, which turns the rounding of a value near 0
    // into another sign.
    let small = "%s = const(1e-6) : f32[]\n\
                 %sb = broadcast(%s) : f32[64,32]\n\
                 %t = mul(%h, %sb)";
    let case = Case {
        name: "changed_once",
        src: Box::leak(src.replace("%t = tanh(%h)", small).into_boxed_str()),
        ..case
    };
    let target = Target::CudaF16 { least: 0 };
    check_with(case, target, ROUNDED_TOL, Widen::F16From(0));
}

/// The f16 copies of weights stay from step to step. Steps whose copies the
/// updates wrote end with the same params as steps that made each copy
/// again. An update that makes a weight too large for f16 ends its step and
/// the next one stops before it changes a param.
#[test]
fn copies_of_weights_follow_their_updates() {
    if !have_cc() {
        eprintln!("copies: skipped, no `cc` found");
        return;
    }
    let n = "copies";
    let fwd = "param w: f32[2,24,32] = normal(0.1)\n\
               param v: f32[12,32] = normal(0.1)\n\
               input x: f32[64,32]\n\
               %x = input(x) : f32[64,32]\n\
               %w = param(w) : f32[2,24,32]\n\
               %v = param(v) : f32[12,32]\n\
               %a = slice(%w, start=[0,0,0], end=[1,24,32]) : f32[1,24,32]\n\
               %b = slice(%w, start=[1,0,0], end=[2,24,32]) : f32[1,24,32]\n\
               %wa = reshape(%a) : f32[24,32]\n\
               %wb = reshape(%b) : f32[24,32]\n\
               %y = matmul(%x, %wa, tb) : f32[64,24]\n\
               %h = tanh(%y) : f32[64,24]\n\
               %k = matmul(%h, %wb) : f32[64,32]\n\
               %t = tanh(%k) : f32[64,32]\n\
               %z = matmul(%t, %v, tb) : f32[64,12]\n\
               %sq = mul(%z, %z) : f32[64,12]\n\
               %loss = reduce_sum(%sq, axes=[0,1]) : f32[]\n\
               output loss = %loss\n";
    let step = build_step(&text::parse(fwd).unwrap(), "loss", Optimizer::Sgd).unwrap();
    let target = Target::CudaF16 { least: 0 };
    let (p, _, plan) = frugl_plan::prepare(&step.graph, target).unwrap();
    let copies = |k: BufKind| p.buffers.iter().filter(|b| b.kind == k).count();
    assert_eq!((copies(BufKind::Copy), p.refresh.len()), (2, 2));
    assert_eq!(p.persistent.len(), 2);
    let mut files = emit_with(&p, &plan.layout, &options(n), Widen::F16From(0))
        .unwrap()
        .files;
    let main = files.iter_mut().find(|f| f.0.ends_with("_main.c")).unwrap();
    main.1 = format!(
        "#include \"{n}.h\"
static float x[64 * 32], params[2][2 * 24 * 32 + 12 * 32];
static const size_t count[2] = {{2 * 24 * 32, 12 * 32}};
static void get({n}_model *m, float *to)
{{
    memcpy(to, {n}_persistent_data(m, 0), count[0] * 4);
    memcpy(to + count[0], {n}_persistent_data(m, 1), count[1] * 4);
}}
/* Trains with lr[0] to lr[count - 1]. The calls for the params make the next
 * step upload them, and so make its copies again. Returns the error of the
 * last step. */
static int train({n}_model *m, const float *lr, int steps, int touch)
{{
    const void *in[1] = {{x}};
    int i, e = FRUGL_OK;
    for (i = 0; i < steps && e == FRUGL_OK; i++) {{
        {n}_step_v(m, in, &lr[i]);
        e = {n}_error(m);
        if (touch)
            get(m, params[1]);
    }}
    return e;
}}
int main(void)
{{
    static const float lr[6] = {{1e-3f, 1e-3f, 2e-3f, 1e-3f, 1e9f, 1e-3f}};
    {n}_model *m[2];
    int i;
    for (i = 0; i < 64 * 32; i++)
        x[i] = (float)(i % 7) * 0.5f - 1.5f;
    for (i = 0; i < 2; i++)
        m[i] = {n}_create(malloc({n}_arena_bytes()), 3);
    for (i = 0; i < 2; i++)
        if (train(m[i], lr, 4, i) != FRUGL_OK)
            return 2;
    get(m[0], params[0]);
    if (memcmp(params[0], params[1], sizeof params[0]))
        return 3;
    /* A step makes weights of about 1e9, which is no error, and the next
     * one stops, whether the step or the caller made the copies old. */
    if (train(m[1], lr + 4, 1, 1) != FRUGL_OK || train(m[0], lr + 4, 2, 0) != 3)
        return 4;
    get(m[0], params[0]);
    if (memcmp(params[0], params[1], sizeof params[0]))
        return 5;
    if (train(m[0], lr, 1, 0) != 3 || train(m[0], lr, 1, 0) != 3)
        return 6;
    /* Params that fit train again. */
    for (i = 0; i < 2; i++)
        memset({n}_persistent_data(m[0], i), 0, count[i] * 4);
    return train(m[0], lr, 2, 0) == FRUGL_OK ? 0 : 7;
}}
"
    );
    let dir = scratch(n);
    let _slot = slot();
    for (exe, reverse) in [("fwd", false), ("rev", !on_gpu())] {
        build(&dir, n, &files, exe, reverse);
        let out = driver(&dir, exe).output().unwrap();
        assert!(out.status.success(), "{n} {exe}: {}", out.status);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An activation that f16 cannot hold stops the step before any param
/// changes. An infinite one is no error, as in f32.
#[test]
fn an_activation_too_large_for_f16_changes_no_params() {
    if !have_cc() {
        eprintln!("large_value: skipped, no `cc` found");
        return;
    }
    let n = "large_value";
    let fwd = "param w: f32[12,32] = normal(0.1)\n\
               input x: f32[64,32]\n\
               %x = input(x) : f32[64,32]\n\
               %w = param(w) : f32[12,32]\n\
               %h = mul(%x, %x) : f32[64,32]\n\
               %z = matmul(%h, %w, tb) : f32[64,12]\n\
               %t = tanh(%z) : f32[64,12]\n\
               %loss = reduce_sum(%t, axes=[0,1]) : f32[]\n\
               output loss = %loss\n";
    let step = build_step(&text::parse(fwd).unwrap(), "loss", Optimizer::Sgd).unwrap();
    let target = Target::CudaF16 { least: 0 };
    let (p, _, plan) = frugl_plan::prepare(&step.graph, target).unwrap();
    let mut files = emit_with(&p, &plan.layout, &options(n), Widen::F16From(0))
        .unwrap()
        .files;
    let main = files.iter_mut().find(|f| f.0.ends_with("_main.c")).unwrap();
    main.1 = format!(
        "#include \"{n}.h\"
int main(void)
{{
    {n}_model *m = {n}_create(malloc({n}_arena_bytes()), 3);
    static float x[64 * 32], before[12 * 32];
    static const float large[4] = {{255.0f, 256.0f, -1e6f, INFINITY}};
    float lr = 1e-9f;
    const void *in[1] = {{x}};
    int i;
    for (i = 0; i < 64 * 32; i++)
        x[i] = (float)(i % 7) - 3.0f;
    for (i = 0; i < 4; i++) {{
        int stops = i == 1 || i == 2, same;
        x[77] = large[i];
        memcpy(before, {n}_persistent_data(m, 0), sizeof before);
        {n}_step_v(m, in, &lr);
        same = !memcmp(before, {n}_persistent_data(m, 0), sizeof before);
        if ({n}_error(m) != (stops ? 3 : FRUGL_OK) || (stops && !same))
            return 2 + i;
        lr = 1e-3f;
    }}
    return 0;
}}
"
    );
    let dir = scratch(n);
    let _slot = slot();
    for (exe, reverse) in [("fwd", false), ("rev", !on_gpu())] {
        build(&dir, n, &files, exe, reverse);
        let out = driver(&dir, exe).output().unwrap();
        assert!(out.status.success(), "{n} {exe}: {}", out.status);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The planned layout, which reuses memory and updates in place, gives the
/// same bits as a layout where every buffer has its own memory.
fn planned_matches_no_reuse(
    name: &str,
    g: &Graph,
    steps: usize,
    int_bound: u64,
    scalars: &[(&str, f64)],
) {
    let p = schedule_for(g, Target::Cuda).unwrap();
    let mut in_place = p.clone();
    frugl_plan::update_in_place(&mut in_place);
    let planned = frugl_plan::plan(&in_place).layout;
    frugl_plan::verify(&in_place, &planned).unwrap();
    let no_reuse = Layout::no_reuse(&p);
    assert!(planned.transient_bytes < no_reuse.transient_bytes);
    let dir = scratch(name);
    std::fs::write(
        dir.join("feed.bin"),
        random_feed(g, steps, int_bound, scalars),
    )
    .unwrap();
    let mut dumps = Vec::new();
    for (tag, p, layout) in [
        ("planned", &in_place, &planned),
        ("no_reuse", &p, &no_reuse),
    ] {
        let n = format!("{name}_{tag}");
        let files = emit(p, layout, &options(&n)).unwrap().files;
        dumps.push(build_and_dump(&dir, &n, &files, steps, 1, scalars));
    }
    assert!(
        dumps[0] == dumps[1],
        "{name}: the planned and no_reuse layouts give different results"
    );
    eprintln!("{name}: {steps} steps bit-identical with the planned layout and without reuse");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn planned_layout_is_bit_identical_to_no_reuse() {
    if !have_cc() {
        eprintln!("planned layout: skipped, no `cc` found");
        return;
    }
    let graph = |src| text::parse(src).unwrap();
    let mlp = graph(include_str!("../../../docs/compiler/mlp.fgir"));
    planned_matches_no_reuse("mlp_plan", &mlp, 4, 1, &[("lr", 0.1)]);
    let split = graph(include_str!(
        "../../frugl-codegen-c/tests/graphs/split_momentum.fgir"
    ));
    planned_matches_no_reuse("split_plan", &split, 3, 1, &[("lr", 0.1), ("mu", 0.9)]);
    planned_matches_no_reuse("losses_plan", &losses_step(), 3, 37, &[("lr", 0.1)]);
    let (tiny, classes) = tiny_step();
    planned_matches_no_reuse(
        "tiny_gpt_plan",
        &tiny,
        3,
        classes,
        &[("lr", 1e-3), ("t", 1.0)],
    );
}

/// A gradient of a cross entropy that is written over its logits runs as a
/// block of threads per row, as it does with memory of its own.
#[test]
fn gradients_over_their_logits_run_as_rows() {
    let g = losses_step();
    let mut p = schedule_for(&g, Target::Cuda).unwrap();
    frugl_plan::update_in_place(&mut p);
    let planned = frugl_plan::plan(&p);
    let over = |k: &Kernel| {
        k.label.starts_with("softmax_xent_bwd")
            && planned.liveness.takes[k.writes()[0].index()].is_some()
    };
    assert_eq!(p.kernels.iter().filter(|k| over(k)).count(), 1);
    let own = counts(&p, &Layout::no_reuse(&p));
    assert_eq!(counts(&p, &planned.layout), own);
}

/// A step that computes values again where the backward pass reads them
/// runs no more kernels than the one that keeps them and gives its bits.
#[test]
fn values_computed_where_they_are_read_give_the_same_bits() {
    let mut dumps = Vec::new();
    let mut loops = Vec::new();
    let steps = swiglu_steps(Target::Cuda);
    for (n, g) in ["swiglu_keep", "swiglu_inline"].iter().zip(steps) {
        let (p, _, plan) = frugl_plan::prepare(&g, Target::Cuda).unwrap();
        loops.push(counts(&p, &plan.layout).loops());
        if !have_cc() {
            continue;
        }
        let dir = scratch(n);
        let scalars = [("lr", 0.01)];
        std::fs::write(dir.join("feed.bin"), random_feed(&g, 3, 1, &scalars)).unwrap();
        let files = emit(&p, &plan.layout, &options(n)).unwrap().files;
        dumps.push(build_and_dump(&dir, n, &files, 3, 1, &scalars));
        std::fs::remove_dir_all(&dir).unwrap();
    }
    assert!(loops[1] <= loops[0], "{loops:?}");
    assert!(dumps.windows(2).all(|d| d[0] == d[1]), "the bits differ");
}

/// Saving downloads the params from the device and loading uploads them:
/// two steps, a save, a load in a new process and two more steps end with
/// the bits of four steps in one process.
#[test]
fn save_and_load_continue_a_run() {
    if !have_cc() {
        eprintln!("save and load: skipped, no `cc` found");
        return;
    }
    let g = text::parse(include_str!(
        "../../frugl-codegen-c/tests/graphs/split_momentum.fgir"
    ))
    .unwrap();
    let mut p = schedule_for(&g, Target::Cuda).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    let n = "save_load";
    let scalars = [("lr", 0.05), ("mu", 0.9)];
    let dir = scratch(n);
    // Every step reads the same record, so a run that starts at step 3
    // sees the inputs of the run it continues.
    let record = random_feed(&g, 1, 1, &scalars);
    std::fs::write(dir.join("feed.bin"), record.repeat(4)).unwrap();
    let files = emit(&p, &layout, &options(n)).unwrap().files;
    let _slot = slot();
    build(&dir, n, &files, n, false);
    let whole = dump(&dir, n, 4, 3, &scalars, "whole.dump", &[]);
    dump(&dir, n, 2, 3, &scalars, "a.dump", &["--save", "ck.bin"]);
    let rest = dump(&dir, n, 2, 3, &scalars, "b.dump", &["--load", "ck.bin"]);
    let persistent = p.persistent.len();
    let (whole, rest) = (parse_dump(&p, &whole, 4), parse_dump(&p, &rest, 2));
    assert!(persistent > 0);
    assert_eq!(
        whole[whole.len() - persistent..],
        rest[rest.len() - persistent..]
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Stores to bf16, f16 and i8 round like the interpreter's, bit for bit.
#[test]
fn bf16_f16_and_i8_round_trip_exactly() {
    if !have_cc() {
        eprintln!("round trip: skipped, no `cc` found");
        return;
    }
    let (src, bits) = round_trip();
    let g = text::parse(&src).unwrap();
    let p = schedule_for(&g, Target::Cuda).unwrap();
    let layout = frugl_plan::plan(&p).layout;
    let feed: Vec<f64> = bits.iter().map(|&b| f32::from_bits(b) as f64).collect();
    let case = Case {
        name: "round_trip",
        src: "",
        steps: 1,
        seed: 0,
        int_bounds: &[],
        scalars: &[],
    };
    let expect = reference(&g, &case, &[vec![feed.clone()]]);
    let dir = scratch(case.name);
    let mut feed_bytes = Vec::new();
    push_values(&mut feed_bytes, DType::F32, &feed);
    std::fs::write(dir.join("feed.bin"), &feed_bytes).unwrap();
    let files = emit(&p, &layout, &options(case.name)).unwrap().files;
    let got = parse_dump(&p, &build_and_dump(&dir, case.name, &files, 1, 0, &[]), 1);
    assert_eq!(got.len(), expect.len());
    let mut bad = Vec::new();
    for (c, (what, r)) in got.iter().zip(&expect) {
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
            if !(cb == rb || cv.is_nan() && rv.is_nan()) {
                let x = bits.get(i % bits.len()).copied().unwrap_or(0);
                bad.push(format!(
                    "{what}[{i}] (x {x:#010x}): CUDA {cb:#010x} vs interpreter {rb:#010x}"
                ));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} mismatches:\n{}",
        bad.len(),
        bad[..bad.len().min(40)].join("\n")
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A GEMM of the sweep: its sizes and flags, and the operand, `a` or `b`,
/// that all batches share, if any.
struct Sweep {
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    ta: bool,
    tb: bool,
    alpha: f32,
    beta: f32,
    shared: Option<char>,
    /// How B is stored: in f32, bf16 or f16.
    b: DType,
    /// The rows of the operands start at multiples of 16 bytes.
    aligned: bool,
}

/// Rows and columns as stored, for an operand that is transposed if `t`.
fn stored(rows: usize, cols: usize, t: bool) -> (usize, usize) {
    if t { (cols, rows) } else { (rows, cols) }
}

/// Adds the buffers and kernels of GEMM `i` to `p`: inputs for A, B and
/// the old C, each at an offset in a buffer with padded rows, a copy of
/// the old C into the output and the GEMM into it.
fn add_gemm(p: &mut KernelProgram, i: usize, s: &Sweep) -> [Matrix; 3] {
    let mut buffer = |name: String, dtype: DType, elems: usize, kind: BufKind| {
        p.buffers.push(Buffer {
            name,
            dtype,
            elems,
            kind,
            init: None,
            origin: Default::default(),
        });
        BufferId(p.buffers.len() as u32 - 1)
    };
    let mut matrix = |name: String, dtype: DType, (rows, cols): (usize, usize), batch: usize| {
        let (offset, ld) = match s.aligned {
            true => (16, (cols + 3).next_multiple_of(8)),
            false => (5, cols + 3),
        };
        let elems = offset + batch * rows * ld;
        let buf = buffer(name, dtype, elems, BufKind::Input);
        let batch_stride = if batch > 1 { rows * ld } else { 0 };
        let m = Matrix {
            buf,
            dtype,
            offset,
            ld,
            batch_stride,
        };
        (m, elems)
    };
    let shared = |x| if s.shared == Some(x) { 1 } else { s.batch };
    let f32 = DType::F32;
    let (a, _) = matrix(format!("a{i}"), f32, stored(s.m, s.k, s.ta), shared('a'));
    let (b, _) = matrix(format!("b{i}"), s.b, stored(s.k, s.n, s.tb), shared('b'));
    let (old, elems) = matrix(format!("c{i}"), f32, (s.m, s.n), s.batch);
    let c = Matrix {
        buf: buffer(format!("out{i}"), f32, elems, BufKind::Temp),
        ..old.clone()
    };
    let access = |buf| Access {
        buf,
        offset: 0,
        strides: vec![1],
        index: None,
    };
    let kernel = |body, label: &str| {
        Arc::new(Kernel {
            body,
            label: label.into(),
            origin: Default::default(),
            nodes: Vec::new(),
        })
    };
    p.kernels.push(kernel(
        KernelBody::Loop(LoopNest {
            outer: vec![elems],
            parallel: true,
            ordered: 0,
            regs: vec![DType::F32],
            passes: vec![Pass {
                insts: vec![(Reg(0), Inst::Load(access(old.buf)))],
                stores: vec![Store {
                    access: access(c.buf),
                    value: Reg(0),
                    accumulate: false,
                    checked: false,
                }],
                ..Pass::default()
            }],
        }),
        "copy",
    ));
    p.kernels.push(kernel(
        KernelBody::Gemm(Gemm {
            batch: s.batch,
            m: s.m,
            n: s.n,
            k: s.k,
            ta: s.ta,
            tb: s.tb,
            a: a.clone(),
            b: b.clone(),
            c: c.clone(),
            alpha: s.alpha,
            beta: s.beta,
            n_limit: None,
            k_limit: None,
            pick: None,
            factors: None,
        }),
        "gemm",
    ));
    p.inputs.extend([a.buf, b.buf, old.buf]);
    p.outputs.push((format!("out{i}"), c.buf));
    [a, b, c]
}

/// The output buffer of a GEMM, computed in f64.
fn sweep_reference(s: &Sweep, m: &[Matrix; 3], a: &[f64], b: &[f64], c: &[f64]) -> Vec<f64> {
    let mut out = c.to_vec();
    for p in 0..s.batch {
        for i in 0..s.m {
            for j in 0..s.n {
                let at = m[2].offset + p * m[2].batch_stride + i * m[2].ld + j;
                let mut acc = s.beta as f64 * c[at];
                for l in 0..s.k {
                    let (ar, ac) = if s.ta { (l, i) } else { (i, l) };
                    let (br, bc) = if s.tb { (j, l) } else { (l, j) };
                    let x = a[m[0].offset + p * m[0].batch_stride + ar * m[0].ld + ac];
                    let y = b[m[1].offset + p * m[1].batch_stride + br * m[1].ld + bc];
                    acc += s.alpha as f64 * x * y;
                }
                out[at] = acc;
            }
        }
    }
    out
}

/// Largest error of a GEMM relative to the largest element of C.
const GEMM_TOL: f64 = 1e-5;

/// The same for a GEMM whose A is rounded to f16, where each
/// product is off by up to 2^-12 of its size.
const ROUNDED_TOL: f64 = 1e-3;

/// GEMMs of many shapes, with each transpose flag, batches with and
/// without a shared operand, alpha and beta, and operands at an offset in
/// buffers with padded rows. The memory around C keeps its bits.
#[test]
fn gemm_sweep_matches_an_f64_gemm() {
    if !have_cc() {
        eprintln!("gemm sweep: skipped, no `cc` found");
        return;
    }
    let sweep = |batch, m, n, k, ta, tb| Sweep {
        batch,
        m,
        n,
        k,
        ta,
        tb,
        alpha: 1.0,
        beta: 0.0,
        shared: None,
        b: DType::F32,
        aligned: false,
    };
    let wide = |s: Sweep| Sweep { aligned: true, ..s };
    let bf16 = |s: Sweep| Sweep {
        b: DType::BF16,
        ..s
    };
    let f16 = |s: Sweep| Sweep { b: DType::F16, ..s };
    let cases = [
        sweep(1, 256, 128, 64, false, false),
        sweep(1, 200, 150, 77, false, false),
        sweep(1, 130, 260, 33, true, false),
        sweep(1, 129, 257, 95, false, true),
        sweep(1, 100, 300, 1, true, true),
        sweep(3, 70, 90, 50, false, false),
        sweep(5, 33, 47, 29, true, false),
        sweep(5, 47, 33, 29, false, true),
        sweep(6, 16, 16, 8, true, true),
        Sweep {
            shared: Some('b'),
            ..sweep(4, 65, 64, 40, false, true)
        },
        Sweep {
            shared: Some('a'),
            ..sweep(2, 96, 160, 70, true, false)
        },
        Sweep {
            alpha: 0.5,
            beta: 0.75,
            ..sweep(2, 128, 128, 200, true, true)
        },
        Sweep {
            alpha: -2.0,
            beta: 1.0,
            ..sweep(1, 520, 17, 31, false, false)
        },
        sweep(1, 16, 600, 45, true, false),
        sweep(1, 7, 9, 5, true, true),
        sweep(2, 40, 30, 300, false, false),
        // Few rows of C: the GEMV kernels.
        sweep(1, 1, 300, 1024, false, true),
        sweep(1, 1, 37, 3075, false, true),
        sweep(3, 2, 50, 64, false, true),
        sweep(2, 8, 9, 130, true, true),
        sweep(1, 1, 5, 3, false, true),
        Sweep {
            shared: Some('b'),
            alpha: 0.5,
            beta: 0.75,
            ..sweep(4, 3, 65, 41, false, true)
        },
        sweep(1, 1, 300, 1024, false, false),
        sweep(3, 2, 64, 300, false, false),
        sweep(2, 8, 130, 9, true, false),
        sweep(1, 1, 1, 77, false, false),
        Sweep {
            shared: Some('a'),
            alpha: -2.0,
            beta: 1.0,
            ..sweep(4, 3, 41, 65, true, false)
        },
        // Rows that start at multiples of 16 bytes, loaded several
        // elements at a time, and a B in bf16.
        wide(sweep(1, 1, 300, 1024, false, true)),
        wide(sweep(3, 2, 50, 67, false, true)),
        wide(sweep(2, 8, 9, 130, true, true)),
        wide(bf16(sweep(1, 1, 300, 1024, false, true))),
        wide(bf16(sweep(1, 2, 37, 3075, false, true))),
        wide(bf16(sweep(3, 8, 20, 70, true, true))),
        bf16(sweep(2, 3, 50, 67, false, true)),
        bf16(sweep(2, 3, 64, 300, false, false)),
        wide(bf16(sweep(1, 1, 130, 40, true, false))),
        // Short rows of B, which one thread adds up for a column of C.
        wide(sweep(8, 2, 300, 64, false, true)),
        wide(bf16(sweep(2, 2, 300, 256, false, true))),
        sweep(1, 3, 70, 32, false, true),
        Sweep {
            shared: Some('b'),
            alpha: 0.5,
            beta: 0.75,
            ..wide(sweep(4, 3, 65, 32, false, true))
        },
        // A bf16 B with a C of many rows, widened for cuBLAS.
        bf16(sweep(1, 129, 257, 95, false, true)),
        bf16(sweep(1, 200, 150, 77, false, false)),
        bf16(sweep(3, 33, 47, 29, true, false)),
        Sweep {
            shared: Some('b'),
            alpha: 0.5,
            beta: 0.75,
            ..bf16(sweep(2, 65, 64, 40, true, true))
        },
        // A B in f16, such as a KV cache: the GEMV kernels.
        wide(f16(sweep(1, 1, 300, 1024, false, true))),
        wide(f16(sweep(1, 2, 37, 3075, false, true))),
        wide(f16(sweep(3, 8, 20, 70, true, true))),
        wide(f16(sweep(8, 2, 300, 64, false, true))),
        wide(f16(sweep(2, 2, 300, 256, false, true))),
        f16(sweep(2, 3, 50, 67, false, true)),
        f16(sweep(2, 3, 64, 300, false, false)),
        wide(f16(sweep(1, 1, 130, 40, true, false))),
        // Several rows of C with long rows of B, as the weights of a step
        // on rows: a few lanes a column.
        wide(f16(sweep(1, 8, 300, 1024, false, true))),
        wide(f16(sweep(2, 4, 70, 3080, false, true))),
        wide(sweep(1, 8, 40, 1030, false, true)),
        // A long k, as over a long cache: blocks of 1024 threads.
        f16(sweep(2, 2, 128, 2100, false, false)),
        sweep(2, 4, 256, 4100, false, false),
        wide(f16(sweep(1, 8, 40, 2048, false, false))),
        // With a C of many rows, widened for cuBLAS.
        f16(sweep(1, 129, 257, 95, false, true)),
        f16(sweep(1, 200, 150, 77, false, false)),
        f16(sweep(3, 33, 47, 29, true, false)),
        wide(f16(sweep(8, 64, 96, 64, false, true))),
        Sweep {
            shared: Some('b'),
            alpha: 0.5,
            beta: 0.75,
            ..f16(sweep(2, 65, 64, 40, true, true))
        },
        Sweep {
            shared: Some('a'),
            ..f16(sweep(3, 40, 64, 50, false, false))
        },
        // More values than are widened at once: slices along n and k.
        f16(sweep(2, 9, 2100, 1100, false, true)),
        Sweep {
            alpha: -2.0,
            beta: 0.5,
            ..f16(sweep(2, 9, 1100, 2100, false, false))
        },
        Sweep {
            beta: 0.5,
            ..f16(sweep(1, 9, 1100, 4100, true, false))
        },
    ];
    let cu = check_sweep("gemm_sweep", &cases, [1.0; 2], Widen::F32);
    assert_eq!(cu.matches("    frugl_cuda_gemm_f16(m_, ").count(), 9);
    // One thread for a column of C with a short row of B.
    assert!(cu.contains("unsigned u_ = blockIdx.x * 256u + threadIdx.x;"));
}

/// GEMMs with a bf16 B in f16, with each transpose flag, batches, alpha
/// and beta, for an A whose values f16 cannot hold: too large, too small
/// and in its range. A is split in two parts or rounded.
#[test]
fn gemms_in_f16_scale_a() {
    if !have_cc() {
        eprintln!("gemms in f16: skipped, no `cc` found");
        return;
    }
    let sweep = |batch, m, n, k, ta, tb| Sweep {
        batch,
        m,
        n,
        k,
        ta,
        tb,
        alpha: 1.0,
        beta: 0.0,
        shared: None,
        b: DType::BF16,
        aligned: false,
    };
    let cases = [
        sweep(1, 129, 257, 95, false, true),
        sweep(1, 200, 150, 77, false, false),
        sweep(3, 33, 47, 29, true, false),
        Sweep {
            shared: Some('b'),
            alpha: 0.5,
            beta: 0.75,
            ..sweep(2, 65, 64, 40, true, true)
        },
        // Two slices of B as stored: the second adds to the first.
        Sweep {
            alpha: -2.0,
            beta: 0.5,
            ..sweep(1, 9, 2048, 2100, false, false)
        },
    ];
    for (name, size) in [("f16_large", 1e7), ("f16_small", 1e-9), ("f16_mid", 1.0)] {
        let cu = check_sweep(name, &cases, [size, 1.0], Widen::F16);
        assert_eq!(
            cu.matches("frugl_cuda_gemm_narrow(m_, 1, 0, ").count(),
            cases.len()
        );
    }
}

/// GEMMs with an f32 B that holds no weights round it to f16 with a scale
/// of its own, for values that f16 cannot hold in A and in B. A batch of
/// GEMMs stays in f32.
#[test]
fn gemms_in_f16_scale_an_f32_b() {
    if !have_cc() {
        eprintln!("gemms in f16: skipped, no `cc` found");
        return;
    }
    let sweep = |batch, m, n, k, ta, tb| Sweep {
        batch,
        m,
        n,
        k,
        ta,
        tb,
        alpha: 1.0,
        beta: 0.0,
        shared: None,
        b: DType::F32,
        aligned: false,
    };
    let cases = [
        sweep(1, 129, 257, 95, false, true),
        sweep(1, 200, 150, 77, false, false),
        sweep(1, 33, 47, 129, true, false),
        Sweep {
            alpha: 0.5,
            beta: 0.75,
            ..sweep(1, 65, 64, 40, true, true)
        },
        // Two slices of B as stored and of a transposed one.
        Sweep {
            alpha: -2.0,
            beta: 0.5,
            ..sweep(1, 9, 2048, 2100, false, false)
        },
        sweep(1, 9, 2100, 2048, false, true),
        sweep(3, 33, 47, 29, true, false),
    ];
    for (name, size) in [
        ("both_large", [1e7, 1e7]),
        ("both_small", [1e-9, 1e-9]),
        ("large_by_small", [1e7, 1e-9]),
        ("small_by_large", [1e-9, 1e7]),
        ("both_mid", [1.0, 1.0]),
    ] {
        let cu = check_sweep(name, &cases, size, Widen::F16From(0));
        assert_eq!(
            cu.matches("    frugl_cuda_gemm_narrow(m_, 2, 3, ").count(),
            6
        );
        assert_eq!(cu.matches("    frugl_cuda_gemm(m_, ").count(), 1);
    }
}

/// Only GEMMs of many products round an f32 B, since rounding a small one
/// takes longer than it saves.
#[test]
fn small_gemms_stay_in_f32() {
    let mut p = KernelProgram::default();
    for (i, (m, n, k)) in [(64, 32, 16), (64, 32, 15), (32, 16, 64)]
        .into_iter()
        .enumerate()
    {
        let s = Sweep {
            batch: 1,
            m,
            n,
            k,
            ta: false,
            tb: true,
            alpha: 1.0,
            beta: 0.0,
            shared: None,
            b: DType::F32,
            aligned: false,
        };
        add_gemm(&mut p, i, &s);
    }
    let at = Layout::no_reuse(&p);
    let files = emit_with(&p, &at, &options("small"), Widen::F16From(64 * 32 * 16)).unwrap();
    let (_, cu) = (files.files.iter()).find(|f| f.0.ends_with(".cu")).unwrap();
    assert_eq!(
        cu.matches("    frugl_cuda_gemm_narrow(m_, 2, 3, ").count(),
        2
    );
    assert_eq!(cu.matches("    frugl_cuda_gemm(m_, ").count(), 1);
}

/// Runs the GEMMs of `cases`, with values of A and B up to the two of
/// `size` and of the old C up to their product, and checks them against [`sweep_reference`]. Returns the CUDA
/// file.
fn check_sweep(n: &str, cases: &[Sweep], size: [f64; 2], widen: Widen) -> String {
    let mut p = KernelProgram::default();
    let mats: Vec<[Matrix; 3]> = cases
        .iter()
        .enumerate()
        .map(|(i, s)| add_gemm(&mut p, i, s))
        .collect();
    let layout = Layout::no_reuse(&p);
    let mut rng = Rng(0x6E33);
    // A bf16 or f16 input holds values that its dtype has.
    let inputs: Vec<Vec<f64>> = p
        .inputs
        .iter()
        .map(|&b| {
            let b = p.buffer(b);
            let size = match &b.name[..1] {
                "a" => size[0],
                "b" => size[1],
                _ => size[0] * size[1],
            };
            let v = (0..b.elems).map(|_| size * rng.uniform()).collect();
            frugl_interp::round_values(b.dtype, v)
        })
        .collect();
    let dir = scratch(n);
    let mut feed = Vec::new();
    for (v, &b) in inputs.iter().zip(&p.inputs) {
        push_values(&mut feed, p.buffer(b).dtype, v);
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let files = emit_with(&p, &layout, &options(n), widen).unwrap().files;
    let got = parse_dump(&p, &build_and_dump(&dir, n, &files, 1, 0, &[]), 1);
    let mut worst = 0f64;
    for (i, s) in cases.iter().enumerate() {
        let [a, b, c] = [0, 1, 2].map(|j| &inputs[3 * i + j][..]);
        let want = sweep_reference(s, &mats[i], a, b, c);
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let tol = match widen {
            Widen::F32 => GEMM_TOL,
            _ => ROUNDED_TOL,
        };
        for (j, (&g, &w)) in got[i].iter().zip(&want).enumerate() {
            let e = (g - w).abs() / scale;
            assert!(e <= tol, "{n} case {i}, element {j}: {g} vs {w}");
            worst = worst.max(e);
        }
    }
    eprintln!(
        "{n}: {} GEMMs, two runs identical: max error {worst:.1e} relative to the largest element of C",
        cases.len()
    );
    std::fs::remove_dir_all(&dir).unwrap();
    let cu = files.into_iter().find(|f| f.0.ends_with(".cu"));
    cu.unwrap().1
}

/// A cuBLAS GEMM stops at a limit that is an input: B is NaN past a limit
/// along k, and the columns of C past one along n keep their bits. So does
/// one with an f16 B. A GEMM with a bf16 B ignores its limits.
#[test]
fn gemms_stop_at_limits_from_inputs() {
    if !have_cc() {
        eprintln!("gemm limits: skipped, no `cc` found");
        return;
    }
    let (m, n, k) = (20, 48, 40);
    let mut p = KernelProgram::default();
    let mut inputs: Vec<Vec<f64>> = Vec::new();
    let mut wants = Vec::new();
    let mut rng = Rng(0x11F7);
    for along_k in [true, false] {
        let full = if along_k { k } else { n };
        let all = [-1, 0, 1, 17, full as i32 - 2, full as i32 - 1, 1000];
        for (pos, b) in (all.map(|pos| (pos, DType::F32)).into_iter())
            .chain(all.map(|pos| (pos, DType::F16)))
            .chain([(-1, DType::BF16), (17, DType::BF16)])
        {
            let s = Sweep {
                batch: 2,
                m,
                n,
                k,
                ta: false,
                tb: !along_k,
                alpha: 1.0,
                // With no row of B along k, C is still scaled.
                beta: if b == DType::F16 { 0.5 } else { 0.0 },
                shared: None,
                b,
                aligned: false,
            };
            let mats = add_gemm(&mut p, wants.len(), &s);
            p.buffers.push(Buffer {
                name: format!("pos{}", wants.len()),
                dtype: DType::I32,
                elems: 2,
                kind: BufKind::Input,
                init: None,
                origin: Default::default(),
            });
            let buf = BufferId(p.buffers.len() as u32 - 1);
            p.inputs.push(buf);
            let limit = Some(Limit { buf, offset: 1 });
            let KernelBody::Gemm(g) = &mut Arc::make_mut(p.kernels.last_mut().unwrap()).body else {
                unreachable!()
            };
            if along_k {
                g.k_limit = limit;
            } else {
                g.n_limit = limit;
            }
            let stop = if b == DType::BF16 {
                full
            } else {
                (pos + 1).clamp(0, full as i32) as usize
            };
            let [a, mut b, c] = [0, 1, 2].map(|j| {
                let buf = p.buffer(p.inputs[p.inputs.len() - 4 + j]);
                let v = (0..buf.elems).map(|_| rng.uniform()).collect();
                frugl_interp::round_values(buf.dtype, v)
            });
            let small = if along_k {
                Sweep { k: stop, ..s }
            } else {
                Sweep { n: stop, ..s }
            };
            wants.push(sweep_reference(&small, &mats, &a, &b, &c));
            // Rows of the stored B are k, or n if it is transposed.
            for batch in 0..s.batch {
                for row in stop..full {
                    let at = mats[1].offset + batch * mats[1].batch_stride + row * mats[1].ld;
                    b[at..at + if along_k { n } else { k }].fill(f64::NAN);
                }
            }
            inputs.extend([a, b, c, vec![0.0, pos as f64]]);
        }
    }
    let name = "gemm_limits";
    let dir = scratch(name);
    let mut feed = Vec::new();
    for (v, &b) in inputs.iter().zip(&p.inputs) {
        push_values(&mut feed, p.buffer(b).dtype, v);
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let files = emit(&p, &Layout::no_reuse(&p), &options(name))
        .unwrap()
        .files;
    let got = parse_dump(&p, &build_and_dump(&dir, name, &files, 1, 0, &[]), 1);
    for (i, want) in wants.iter().enumerate() {
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        for (j, (&g, &w)) in got[i].iter().zip(want).enumerate() {
            let ok = (g - w).abs() / scale <= GEMM_TOL;
            assert!(ok, "{name} case {i}, element {j}: {g} vs {w}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// How many random programs run.
const RANDOM: u64 = 24;

/// Checks the random program of `seed`, with a step of SGD if it has a loss,
/// and returns whether its values had to be exact.
fn check_random(seed: u64) -> bool {
    let p = program::generate(seed);
    // The scheduler refuses updates of bf16 and f16 weights.
    let narrow = |q: &frugl_ir::ParamInfo| matches!(q.ty.dtype, DType::BF16 | DType::F16);
    let g = match p.trains && !p.graph.params.iter().any(narrow) {
        true => build_step(&p.graph, "loss", Optimizer::Sgd).unwrap().graph,
        false => p.graph.clone(),
    };
    let what = format!("seed {seed}:\n{}", text::print(&g));
    let (kernels, _, plan) =
        frugl_plan::prepare(&g, Target::Cuda).unwrap_or_else(|e| panic!("{e}\n{what}"));
    let src = emit(&kernels, &plan.layout, &options("random")).unwrap();
    let mut feed = Vec::new();
    for step in 0..program::STEPS {
        for i in &g.inputs {
            push_values(&mut feed, i.ty.dtype, &p.feeds[step][&i.name]);
        }
        for s in &g.scalars {
            push_values(&mut feed, DType::F32, &[scalar(&p, &g, &s.name, step)]);
        }
    }
    let dir = scratch(&format!("random{seed}"));
    std::fs::write(dir.join("feed.bin"), feed).unwrap();
    let steps = program::STEPS;
    let bytes = build_and_dump(&dir, "random", &src.files, steps, seed, &[]);
    let got = parse_dump(&kernels, &bytes, steps);
    let expect = interpret(&p, &g).unwrap();
    let exact = p.exact && sums_are_exact(&p, &g);
    if exact {
        compare("exact", &got, &expect, true).unwrap_or_else(|e| panic!("{e:?}\n{what}"));
    }
    for (c, (name, r)) in got.iter().zip(&expect) {
        let top = r.iter().fold(1e-2f64, |m, v| m.max(v.abs()));
        for (i, (c, r)) in c.iter().zip(r).enumerate() {
            let far = r.is_finite() && (c.is_nan() || (c - r).abs() > 1e-3 * top);
            assert!(!far, "{name}[{i}]: {c} vs {r}\n{what}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    exact
}

/// The programs of `frugl-codegen-c`'s differential test on CUDA. Two orders
/// of the threads give the same bits. Where f32 holds every sum without
/// rounding the values are the interpreter's. Elsewhere the blocks add in
/// another order and later ops can enlarge the rounding of that, so a wide
/// tolerance only finds values that are plainly wrong.
#[test]
fn random_programs() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let next = AtomicU64::new(0);
    let work = || {
        let mut exact = 0;
        loop {
            let seed = next.fetch_add(1, Ordering::Relaxed);
            if seed >= RANDOM {
                return exact;
            }
            exact += check_random(seed) as usize;
        }
    };
    let exact: usize = std::thread::scope(|s| {
        let threads: Vec<_> = (0..4).map(|_| s.spawn(work)).collect();
        threads.into_iter().map(|t| t.join().unwrap()).sum()
    });
    assert!(exact > 0);
}
