//! Builds graphs for Metal, with the kernels the GPU supports on the GPU and
//! the others in C, runs them for several steps and compares every output and
//! persistent tensor with the f32 interpreter, relative to each tensor's
//! largest value. Each build runs twice and must give the same bits both
//! times, except with the MPS GEMM, which is only compared within a
//! tolerance. Tests pass with a note when there is no `cc` or no Metal device,
//! unless `FRUGL_REQUIRE_TOOLS=1` is set.

#[path = "../../frugl-codegen-c/tests/support/mod.rs"]
mod support;

use frugl_autodiff::{Optimizer, build_step, build_template_step};
use frugl_codegen_c::Options;
use frugl_codegen_metal::{
    COMPILE_FLAGS, GemmKernel, LINK_FLAGS, Place, emit, emit_with, placement,
};
use frugl_ir::{DType, Graph, text};
use frugl_sched::{
    Access, BufKind, Buffer, BufferId, Gemm, Inst, Kernel, KernelBody, KernelProgram, Layout,
    LoopNest, Matrix, Part, Pass, Reg, Store, Target, schedule_for,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use support::*;

/// Largest error relative to the tensor's largest value. Only the GPU's
/// `exp`, `log`, `sqrt`, `tanh`, `sin`, `cos`, `pow`, division, wide sums
/// and the order of additions in reductions differ from the CPU's.
const TOL: f64 = 1e-6;

/// True if the tests can run the MPS GEMM: they need `cc` and a Metal
/// device that Metal Performance Shaders supports.
#[cfg(target_os = "macos")]
fn have_mps() -> bool {
    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut std::ffi::c_void;
    }
    #[link(name = "MetalPerformanceShaders", kind = "framework")]
    unsafe extern "C" {
        fn MPSSupportsMTLDevice(device: *mut std::ffi::c_void) -> bool;
    }
    // SAFETY: `have_metal` found a device, so the one passed on is not null.
    have_cc() && have_metal() && unsafe { MPSSupportsMTLDevice(MTLCreateSystemDefaultDevice()) }
}

#[cfg(not(target_os = "macos"))]
fn have_mps() -> bool {
    false
}

/// A new directory for the files of `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-mtl-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes `files` to `dir` and compiles the model `n` with its driver.
fn build(dir: &Path, n: &str, files: &[(String, String)]) {
    for (file, text) in files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    run(Command::new("cc")
        .current_dir(dir)
        .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-O2"])
        .args(["-DFRUGL_GEMM_PORTABLE", "-ffp-contract=off"])
        .args([
            format!("{n}.c"),
            format!("{n}_metal.m"),
            format!("{n}_main.c"),
        ])
        .args(["-o", n, "-lm", "-pthread"])
        .args(COMPILE_FLAGS)
        .args(LINK_FLAGS));
}

/// Runs `steps` steps of the model `n` built in `dir` on `feed.bin` and
/// returns the driver's dump, written to `file`.
fn dump(
    dir: &Path,
    n: &str,
    steps: usize,
    seed: u64,
    scalars: &[(&str, f64)],
    file: &str,
) -> Vec<u8> {
    let mut prog = Command::new(dir.join(n));
    prog.current_dir(dir)
        .args(["-q", "-n", &steps.to_string()])
        .args(["--seed", &seed.to_string()])
        .args(["--feed", "feed.bin", "--dump", file]);
    for (name, v) in scalars {
        prog.args(["--scalar", &format!("{name}={v}")]);
    }
    // A kernel that does not compile for Metal 4 runs in its other form
    // with a note, which would hide that the form with matmul2d is broken.
    let out = prog.output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "{prog:?} failed with {}\n{err}",
        out.status
    );
    assert!(!err.contains("did not compile"), "{err}");
    std::fs::read(dir.join(file)).unwrap()
}

/// How many kernels of a build ran where.
#[derive(Copy, Clone, PartialEq, Debug, Default)]
struct Counts {
    gpu: usize,
    serial: usize,
    c: usize,
}

impl Counts {
    fn all(self) -> usize {
        self.gpu + self.serial + self.c
    }
}

/// The kernels of `src` as scheduled for a GPU and as a step dispatches
/// them.
fn kernels(src: &str) -> (usize, usize) {
    let p = schedule_for(&text::parse(src).unwrap(), Target::Metal).unwrap();
    let opts = Options::named("t");
    let src = emit(&p, &Layout::no_reuse(&p), &opts).unwrap();
    let host = &src.files.iter().find(|f| f.0.ends_with(".m")).unwrap().1;
    let (_, n) = host.split_once("kernels_[").unwrap();
    (
        p.kernels.len(),
        n.split(']').next().unwrap().parse().unwrap(),
    )
}

/// Checks `case` scheduled for a GPU.
fn check(case: Case) -> Counts {
    check_for(case, Target::Metal)
}

/// Checks `case` scheduled for `target` with the tiled GEMM.
fn check_for(case: Case, target: Target) -> Counts {
    check_with(case, target, GemmKernel::Tiled)
}

/// Checks `case` scheduled for `target` with GEMMs run by `gemm` and
/// returns how many of its kernels ran where.
fn check_with(case: Case, target: Target, gemm: GemmKernel) -> Counts {
    if !have_cc() || !have_metal() {
        eprintln!("{}: skipped, needs `cc` and a Metal device", case.name);
        return Counts::default();
    }
    if gemm == GemmKernel::Mps && !have_mps() {
        eprintln!("{}: skipped, the GPU does not run MPS", case.name);
        return Counts::default();
    }
    let g = text::parse(case.src).unwrap();
    g.validate().unwrap();
    let mut p = schedule_for(&g, target).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    frugl_plan::verify(&p, &layout).unwrap();
    let opts = support::options(case.name);
    let src = emit_with(&p, &layout, &opts, gemm).unwrap();
    let place = placement(&p, &layout);
    let count = |w| place.iter().filter(|&&p| p == w).count();
    let counts = Counts {
        gpu: count(Place::Gpu),
        serial: count(Place::Serial),
        c: count(Place::C),
    };

    let mut rng = Rng(0x9E37_79B9 ^ case.seed.wrapping_add(1));
    let feeds: Vec<Feed> = (0..case.steps)
        .map(|_| gen_feed(&g, &case, &mut rng))
        .collect();
    let expect = reference(&g, &case, &feeds);
    let n = case.name;
    let dir = scratch(n);
    std::fs::write(dir.join("feed.bin"), feed_bytes(&g, &case, &feeds)).unwrap();
    let _slot = slot();
    build(&dir, n, &src.files);
    let dump = |file| dump(&dir, n, case.steps, case.seed, case.scalars, file);
    let first = dump("1.dump");
    // MPS does not promise the same bits on every run.
    let twice = gemm != GemmKernel::Mps;
    if twice {
        assert!(first == dump("2.dump"), "{n}: two GPU runs differ");
    }
    let got = parse_dump(&p, &first, case.steps);
    // MPS adds the products of a GEMM in its own order.
    let tol = if twice { TOL } else { GEMM_TOL };
    let err = errors(&got, &expect, |what, i, cv, rv, e| {
        assert!(
            e.norm <= tol,
            "{n} {what}[{i}]: Metal {cv} vs interpreter {rv} (relative error {:e}, to tensor max {:e})",
            e.elem,
            e.norm
        );
    });
    eprintln!(
        "{n}: {} of {} kernels on the GPU, {} of them on one thread, {} steps{}: max relative error {:.1e} per element, {:.1e} to tensor max",
        counts.gpu + counts.serial,
        p.kernels.len(),
        counts.serial,
        case.steps,
        if twice { ", two runs identical" } else { "" },
        err.elem,
        err.norm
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
    assert_eq!(n.gpu, n.all());
}

/// tanh of inputs up to 200 is finite and close to the CPU's.
#[test]
fn tanh_of_large_inputs() {
    let n = check(Case {
        name: "tanh",
        src: include_str!("graphs/tanh.fgir"),
        steps: 1,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.gpu, n.all());
}

/// Every dropout kernel runs on the GPU and drops the elements the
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
    assert_eq!(n.gpu, n.all());
}

/// Every kernel of random numbers runs on the GPU and makes the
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
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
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
    let p = schedule_for(&step.graph, Target::Metal).unwrap();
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
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
}

/// Sums over the rows of a matrix run a simdgroup on 32 neighbouring
/// columns, with one simdgroup for `s`, three for `t` and columns past the
/// end for both.
#[test]
fn column_sums() {
    let n = check(Case {
        name: "column_sums",
        src: "input x: f32[20,33]\ninput y: f32[3,30,70]\n\
              %x = input(x) : f32[20,33]\n%y = input(y) : f32[3,30,70]\n\
              %s = reduce_sum(%x, axes=[0]) : f32[33]\n\
              %t = reduce_sum(%y, axes=[0,1]) : f32[70]\n\
              output s = %s\noutput t = %t\n",
        steps: 2,
        seed: 43,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
}

/// Long rows of widely spread logits, with 256 threads per row and
/// compensated softmax sums.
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
    assert_eq!(n.gpu, n.all());
}

/// Matmuls that read matrices gathered from a table as B run as C
/// functions on the arena, between the GPU's kernels.
#[test]
fn matmuls_pick_their_b_from_a_table() {
    let n = check(Case {
        name: "picked",
        src: include_str!("../../frugl-codegen-c/tests/graphs/picked.fgir"),
        steps: 2,
        seed: 9,
        int_bounds: &[("idx", 5), ("idxp", 5), ("one", 5), ("idxw", 3)],
        scalars: &[],
    });
    assert!(n.c == 16 || n.all() == 0);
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
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
}

/// The gradient of a table with more rows and columns than a simdgroup has
/// threads, where rows of the table get many sums and others none.
#[test]
fn scatter_add_into_a_wide_table() {
    let n = check(Case {
        name: "scatter_wide",
        src: "input x: f32[4,30,40]\ninput idx: i32[4,30]\n\
              %x = input(x) : f32[4,30,40]\n%i = input(idx) : i32[4,30]\n\
              %s = scatter_add(%x, %i, axis=0) : f32[70,40]\noutput s = %s\n",
        steps: 3,
        seed: 47,
        int_bounds: &[("idx", 70)],
        scalars: &[],
    });
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
}

/// An out-of-range index on the GPU fails the step instead of reading or
/// writing outside the table, in gather and in scatter_add.
#[test]
fn bad_index_fails_the_step() {
    if !have_cc() || !have_metal() {
        eprintln!("bad_index: skipped, needs `cc` and a Metal device");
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
    for (n, src) in [("badgather", gather), ("badscatter", scatter)] {
        let g = text::parse(src).unwrap();
        let p = schedule_for(&g, Target::Metal).unwrap();
        let layout = Layout::no_reuse(&p);
        assert!(placement(&p, &layout).iter().all(|&p| p == Place::Gpu));
        let opts = support::options(n);
        let src = emit(&p, &layout, &opts).unwrap();
        let dir = std::env::temp_dir().join(format!("frugl-mtl-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (file, text) in &src.files {
            std::fs::write(dir.join(file), text).unwrap();
        }
        // The last index is out of range for 5 rows.
        let mut feed = Vec::new();
        push_values(&mut feed, DType::I32, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        if n == "badscatter" {
            push_values(&mut feed, DType::F32, &[1.0; 24]);
        }
        std::fs::write(dir.join("feed.bin"), &feed).unwrap();
        let _slot = slot();
        run(Command::new("cc")
            .current_dir(&dir)
            .args(["-std=c99", "-O2", "-DFRUGL_GEMM_PORTABLE"])
            .args([
                format!("{n}.c"),
                format!("{n}_metal.m"),
                format!("{n}_main.c"),
            ])
            .args(["-o", n, "-lm", "-pthread"])
            .args(COMPILE_FLAGS)
            .args(LINK_FLAGS));
        let out = Command::new(dir.join(n))
            .args(["--feed", "feed.bin"])
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{n}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("failed with error 1"),
            "{n}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn rows_of_every_width() {
    let n = check(Case {
        name: "rows",
        src: include_str!("graphs/rows.fgir"),
        steps: 2,
        seed: 10,
        int_bounds: &[("tgt", 97)],
        scalars: &[],
    });
    assert_eq!(n.gpu, n.all());
}

#[test]
fn small_kernels_of_one_row_run_as_one() {
    let case = || Case {
        name: "norm",
        src: include_str!("graphs/norm.fgir"),
        steps: 1,
        seed: 11,
        int_bounds: &[],
        scalars: &[],
    };
    let n = check(case());
    assert_eq!(n.gpu, n.all());
    assert_eq!(kernels(case().src), (4, 1));
}

/// An RMS norm over 24 rows and its gradient, eight loop kernels as
/// scheduled, run as one kernel each with a threadgroup per row.
#[test]
fn norm_runs_as_one_kernel_each_way() {
    let src = include_str!("../../frugl-codegen-cuda/tests/graphs/norm.fgir");
    let n = check(Case {
        name: "norm_rows",
        src,
        steps: 2,
        seed: 37,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.gpu, n.all());
    assert_eq!(kernels(src), (9, 3));
}

/// A kernel over the rows of a sum joins it only if each row reads the
/// sums of its own row. `z` scales each row of `x` by its sum and joins
/// the kernel of the sum. `u` scales each column of `a` by the sum of a
/// row and stays a kernel of its own.
#[test]
fn rows_join_only_their_own_sums() {
    let src = "input x: f32[12,24]\ninput a: f32[16,16]\n\
              %x = input(x) : f32[12,24]\n%a = input(a) : f32[16,16]\n\
              %s = reduce_sum(%x, axes=[1], keep) : f32[12,1]\n\
              %sb = broadcast(%s) : f32[12,24]\n%z = mul(%x, %sb) : f32[12,24]\n\
              %t = reduce_sum(%a, axes=[1]) : f32[16]\n\
              %tb = broadcast(%t) : f32[16,16]\n%u = mul(%a, %tb) : f32[16,16]\n\
              output z = %z\noutput u = %u\n";
    let n = check(Case {
        name: "own_rows",
        src,
        steps: 2,
        seed: 41,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.gpu, n.all());
    assert_eq!(kernels(src), (4, 3));
}

/// A small kernel joins the last kernel it waits for, past a kernel that
/// does not touch what it reads or writes: the key's kernel and its write
/// into the cache run as one kernel, beside the write of the value.
#[test]
fn small_kernels_join_past_kernels_they_do_not_wait_for() {
    let case = || Case {
        name: "kv_write",
        src: include_str!("graphs/kv_write.fgir"),
        steps: 4,
        seed: 12,
        int_bounds: &[("pos", 8)],
        scalars: &[],
    };
    let n = check(case());
    assert_eq!(n.gpu, n.all());
    assert_eq!(kernels(case().src), (3, 2));
}

/// Scheduled for a CPU, sums over leading axes and scatter_add accumulate
/// into memory with a loop whose iterations may depend on each other, so
/// they run on one GPU thread and still match the interpreter.
#[test]
fn serial_fallback() {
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
        let n = check_for(case, Target::Cpu);
        assert!(n.serial > 0 && n.c == 0 || n.all() == 0);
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
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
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
    assert_eq!(n.gpu, n.all());
}

/// Checks [`products`] of `ms`, `ks` and `ns` with B in `d`.
fn check_products(d: DType, ms: &[usize], ks: &[usize], ns: &[usize]) {
    let n = check(Case {
        name: format!("products_{d}").leak(),
        src: products(d, ms, ks, ns).leak(),
        steps: 1,
        seed: 5,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(n.gpu, n.all());
}

/// Small products on both sides of the 8 rows that the GEMV takes, with fewer and with
/// more products per sum than rows, wide enough that a threadgroup has
/// few threads left to split k.
#[test]
fn small_products_of_few_rows() {
    for d in [DType::F32, DType::BF16, DType::Q8, DType::Q4] {
        check_products(d, &[1, 2, 3, 5, 8, 9], &[1, 2, 4, 9], &[7, 544]);
    }
}

/// Weights stored in f16, read by the GEMV, the tiled and the reference
/// GEMM, and by loops. MPS runs only f32 weights, so its build leaves
/// these GEMMs to the tiled GEMM.
#[test]
fn f16_weights() {
    for gemm in [GemmKernel::Tiled, GemmKernel::Reference, GemmKernel::Mps] {
        let n = check_with(
            Case {
                name: "f16_weights",
                src: include_str!("../../frugl-codegen-c/tests/graphs/f16_weights.fgir"),
                steps: 2,
                seed: 3,
                int_bounds: &[("idx", 7)],
                scalars: &[],
            },
            Target::Metal,
            gemm,
        );
        assert_eq!(n.gpu, n.all());
    }
}

/// Weights stored in q8 and q4, read by the GEMV, the tiled and the
/// reference GEMM, and by loops. MPS runs only f32 weights, so its build
/// leaves the quantized GEMMs to the tiled GEMM.
#[test]
fn quantized_weights() {
    for gemm in [GemmKernel::Tiled, GemmKernel::Reference, GemmKernel::Mps] {
        let n = check_with(
            Case {
                name: "quant",
                src: include_str!("../../frugl-codegen-c/tests/graphs/quant.fgir"),
                steps: 2,
                seed: 3,
                int_bounds: &[("idx", 7)],
                scalars: &[],
            },
            Target::Metal,
            gemm,
        );
        assert_eq!(n.gpu, n.all());
    }
}

/// The tiled GEMM stages the tiles of q8 and q4 weights a block at a time.
/// The products are those of the reference GEMM within the rounding of their
/// sums.
#[test]
fn quantized_weights_in_tiles() {
    for gemm in [GemmKernel::Tiled, GemmKernel::Reference] {
        let n = check_with(
            Case {
                name: "quant_tiles",
                src: include_str!("graphs/quant_tiles.fgir"),
                steps: 2,
                seed: 6,
                int_bounds: &[],
                scalars: &[],
            },
            Target::Metal,
            gemm,
        );
        assert_eq!(n.gpu, n.all());
    }
}

/// Builds `g` for a GPU with in-place updates and the planned layout, and
/// as scheduled with [`Layout::no_reuse`], runs both on the same inputs and
/// requires identical dumps.
fn planned_matches_no_reuse(
    name: &str,
    g: &Graph,
    steps: usize,
    int_bound: u64,
    scalars: &[(&str, f64)],
) {
    let p = schedule_for(g, Target::Metal).unwrap();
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
        assert!(placement(p, layout).iter().all(|&p| p == Place::Gpu));
        let n = format!("{name}_{tag}");
        let opts = support::options(&n);
        let _slot = slot();
        build(&dir, &n, &emit(p, layout, &opts).unwrap().files);
        dumps.push(dump(&dir, &n, steps, 1, scalars, "dump.bin"));
    }
    assert!(
        dumps[0] == dumps[1],
        "{name}: planned and no_reuse layouts give different results on the GPU"
    );
    eprintln!(
        "{name}: {steps} steps on the GPU bit-identical with the planned layout and without reuse"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn planned_layout_is_bit_identical_to_no_reuse() {
    if !have_cc() || !have_metal() {
        eprintln!("planned layout: skipped, needs `cc` and a Metal device");
        return;
    }
    let graph = |src| text::parse(src).unwrap();
    let mlp = graph(include_str!("../../../docs/compiler/mlp.fgir"));
    planned_matches_no_reuse("mlp_plan", &mlp, 4, 1, &[("lr", 0.1)]);
    let softmax = graph(include_str!(
        "../../frugl-codegen-c/tests/graphs/softmax.fgir"
    ));
    planned_matches_no_reuse("softmax_plan", &softmax, 2, 1, &[]);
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

/// Builds `src` for the GPU as scheduled and without the limits of its
/// GEMMs and passes, with GEMMs run by `gemm`, and requires the same bits
/// from both on `steps` steps with `pos` below `bound`.
fn limits_keep_the_bits(name: &str, src: &str, steps: usize, bound: u64, gemm: GemmKernel) {
    let g = text::parse(src).unwrap();
    let mut p = schedule_for(&g, Target::Metal).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    let mut full = p.clone();
    let mut limits = 0;
    for k in &mut full.kernels {
        match &mut Arc::make_mut(k).body {
            KernelBody::Gemm(g) => {
                limits += g.limits().count();
                (g.n_limit, g.k_limit) = (None, None);
            }
            KernelBody::Loop(l) => {
                for pass in &mut l.passes {
                    limits += pass.limit.take().iter().count();
                }
            }
            KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => {}
        }
    }
    assert!(limits >= 5, "{name}: {limits} limits");
    let dir = scratch(name);
    std::fs::write(dir.join("feed.bin"), random_feed(&g, steps, bound, &[])).unwrap();
    let mut dumps = Vec::new();
    for (tag, p) in [("limited", &p), ("full", &full)] {
        let n = format!("{name}_{tag}_{gemm:?}");
        let opts = support::options(&n);
        let _slot = slot();
        build(&dir, &n, &emit_with(p, &layout, &opts, gemm).unwrap().files);
        dumps.push(dump(&dir, &n, steps, 1, &[], "dump.bin"));
    }
    assert!(
        dumps[0] == dumps[1],
        "{name}, {gemm:?}: the limits change the results on the GPU"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Attention over a KV cache, as the model that generates the next token
/// runs it, with the GEMV and with the reference GEMM: the GEMMs and the
/// softmax stop at the filled positions and give the same bits as without
/// the limits.
#[test]
fn kv_cache_attention_stops_at_the_filled_positions() {
    let src = include_str!("../../frugl-codegen-c/tests/graphs/kv_attention.fgir");
    let steps = 8;
    for gemm in [GemmKernel::Tiled, GemmKernel::Reference] {
        let n = check_with(
            Case {
                name: "kv_attention",
                src,
                steps,
                seed: 9,
                int_bounds: &[("pos", 8)],
                scalars: &[],
            },
            Target::Metal,
            gemm,
        );
        assert_eq!(n.gpu, n.all());
    }
    if !have_cc() || !have_metal() {
        return;
    }
    for gemm in [GemmKernel::Tiled, GemmKernel::Reference] {
        limits_keep_the_bits("kv_limits", src, steps, 8, gemm);
    }
}

/// Attention of a chunk of queries over a KV cache, as a prefill runs it,
/// with the tiled GEMM: the GEMMs and the softmax stop at the filled
/// positions, also where the keys and values past them are not zeros, and
/// give the same bits as without the limits. So they do when the softmax
/// is an output too, and stores the zeros past the limit.
#[test]
fn kv_cache_chunks_stop_at_the_filled_positions() {
    let src = include_str!("graphs/kv_chunk.fgir");
    let n = check_with(
        Case {
            name: "kv_chunk",
            src,
            steps: 6,
            seed: 4,
            int_bounds: &[("pos", 200)],
            scalars: &[],
        },
        Target::Metal,
        GemmKernel::Tiled,
    );
    assert_eq!(n.gpu, n.all());
    if !have_cc() || !have_metal() {
        return;
    }
    limits_keep_the_bits("kv_chunk_limits", src, 12, 200, GemmKernel::Tiled);
    let kept = format!("{src}output p = %p\n");
    limits_keep_the_bits("kv_chunk_kept", &kept, 12, 200, GemmKernel::Tiled);
}

/// Attention over a KV cache stored in f16, as `frugl serve` keeps it on
/// Metal: the step writes its rounded key and value into the slot at `pos`
/// in place, and the GEMV and the reference GEMM read the f16 cache as it
/// is and stop at the filled positions. A prefill's tiled GEMMs read f16
/// keys and values too.
#[test]
fn f16_kv_cache_is_read_as_it_is() {
    let src = include_str!("graphs/kv_attention_f16.fgir");
    let g = text::parse(src).unwrap();
    let p = schedule_for(&g, Target::Metal).unwrap();
    let gemms: Vec<&Gemm> = (p.kernels.iter())
        .filter_map(|k| match &k.body {
            KernelBody::Gemm(g) => Some(g),
            _ => None,
        })
        .collect();
    assert_eq!(gemms.len(), 3);
    assert!(gemms.iter().all(|g| g.b.dtype == DType::F16));
    let mut states = p.buffers.iter().filter(|b| b.kind == BufKind::State);
    assert!(states.all(|b| b.dtype == DType::F16));
    for gemm in [GemmKernel::Tiled, GemmKernel::Reference] {
        let case = Case {
            name: "kv_attention_f16",
            src,
            steps: 8,
            seed: 9,
            int_bounds: &[("pos", 8)],
            scalars: &[],
        };
        let n = check_with(case, Target::Metal, gemm);
        assert_eq!(n.gpu, n.all());
    }
    let n = check_with(
        Case {
            name: "kv_chunk_f16",
            src: include_str!("graphs/kv_chunk_f16.fgir"),
            steps: 6,
            seed: 4,
            int_bounds: &[("pos", 200)],
            scalars: &[],
        },
        Target::Metal,
        GemmKernel::Tiled,
    );
    assert_eq!(n.gpu, n.all());
    if !have_cc() || !have_metal() {
        return;
    }
    for gemm in [GemmKernel::Tiled, GemmKernel::Reference] {
        limits_keep_the_bits("kv_f16_limits", src, 8, 8, gemm);
    }
}

/// Max and min on the GPU give the interpreter's bits on NaN, signed zeros
/// and infinities.
#[test]
fn max_and_min_of_nan_zeros_and_infinities() {
    if !have_cc() || !have_metal() {
        eprintln!("max_min: skipped, needs `cc` and a Metal device");
        return;
    }
    let (src, feed) = max_min_pairs();
    let g = text::parse(&src).unwrap();
    let p = schedule_for(&g, Target::Metal).unwrap();
    let layout = frugl_plan::plan(&p).layout;
    assert!(placement(&p, &layout).iter().all(|&p| p == Place::Gpu));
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
    let opts = support::options(case.name);
    let got = {
        let _slot = slot();
        build(&dir, case.name, &emit(&p, &layout, &opts).unwrap().files);
        parse_dump(&p, &dump(&dir, case.name, 1, 0, &[], "dump.bin"), 1)
    };
    assert_eq!(got.len(), expect.len());
    let mut bad = Vec::new();
    for (c, (what, r)) in got.iter().zip(&expect) {
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
            if !(cb == rb || cv.is_nan() && rv.is_nan()) {
                let (a, b) = (feed[0][i], feed[1][i]);
                bad.push(format!(
                    "{what} of {a} and {b}: Metal {cb:#010x} vs interpreter {rb:#010x}"
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Storing to bf16, f16 and i8 on the GPU gives the interpreter's bits.
#[test]
fn bf16_f16_and_i8_round_trip_exactly() {
    if !have_cc() || !have_metal() {
        eprintln!("round trip: skipped, needs `cc` and a Metal device");
        return;
    }
    let (src, bits) = round_trip();
    let g = text::parse(&src).unwrap();
    let p = schedule_for(&g, Target::Metal).unwrap();
    let layout = frugl_plan::plan(&p).layout;
    assert!(placement(&p, &layout).iter().all(|&p| p == Place::Gpu));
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
    let opts = support::options(case.name);
    let got = {
        let _slot = slot();
        build(&dir, case.name, &emit(&p, &layout, &opts).unwrap().files);
        parse_dump(&p, &dump(&dir, case.name, 1, 0, &[], "dump.bin"), 1)
    };
    assert_eq!(got.len(), expect.len());
    let mut bad = Vec::new();
    for (c, (what, r)) in got.iter().zip(&expect) {
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
            if !(cb == rb || cv.is_nan() && rv.is_nan()) {
                let x = bits.get(i % bits.len()).copied().unwrap_or(0);
                bad.push(format!(
                    "{what}[{i}] (x {x:#010x}): Metal {cb:#010x} vs interpreter {rb:#010x}"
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

/// One GEMM of the sweep: `C = alpha * op(A) * op(B) + beta * C` for each
/// batch, with A or B shared by every batch if `shared` says so.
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
}

/// Adds the buffers and kernels of GEMM `s` to `p`: inputs for A, B and
/// the old C, a copy of the old C into C, and the GEMM. Operands start at
/// an element offset and have rows longer than they use. C's unused
/// elements must keep their values.
fn add_gemm(p: &mut KernelProgram, i: usize, s: &Sweep) -> [Matrix; 3] {
    let mut buffer = |name: String, elems: usize, kind: BufKind| {
        p.buffers.push(Buffer {
            name,
            dtype: DType::F32,
            elems,
            kind,
            init: None,
            origin: Default::default(),
        });
        BufferId(p.buffers.len() as u32 - 1)
    };
    let mut matrix = |name: String, (rows, cols): (usize, usize), batch: usize| {
        let (offset, ld) = (5, cols + 3);
        let elems = offset + batch * rows * ld;
        let buf = buffer(name, elems, BufKind::Input);
        let batch_stride = if batch > 1 { rows * ld } else { 0 };
        let m = Matrix {
            buf,
            dtype: DType::F32,
            offset,
            ld,
            batch_stride,
        };
        (m, elems)
    };
    let shared = |x| if s.shared == Some(x) { 1 } else { s.batch };
    let (a, _) = matrix(format!("a{i}"), stored(s.m, s.k, s.ta), shared('a'));
    let (b, _) = matrix(format!("b{i}"), stored(s.k, s.n, s.tb), shared('b'));
    let (old, elems) = matrix(format!("c{i}"), (s.m, s.n), s.batch);
    let c = Matrix {
        buf: buffer(format!("out{i}"), elems, BufKind::Temp),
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

/// The GEMM of `s` in f64 on `a`, `b` and the old C, `c`, as the reference
/// kernel computes it. Elements of C outside the GEMM keep their values.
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

/// Error of the GPU GEMMs against an f64 GEMM, relative to the largest
/// element of each C. Both kernels sum in f32, so the bound grows with k.
const GEMM_TOL: f64 = 1e-5;

/// The tiled, the reference and the MPS GEMM on odd sizes, every
/// transpose, batches with separate and shared operands, alpha and beta,
/// and operands with padded rows. All stay within [`GEMM_TOL`] of an f64
/// GEMM and leave the rest of C alone. The tiled and the reference
/// GEMM give the same bits on two runs.
#[test]
fn gemm_sweep_matches_an_f64_gemm() {
    if !have_cc() || !have_metal() {
        eprintln!("gemm sweep: skipped, needs `cc` and a Metal device");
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
    };
    let cases = [
        sweep(1, 256, 128, 64, false, false),
        sweep(1, 200, 150, 77, false, false),
        sweep(1, 130, 260, 33, true, false),
        sweep(1, 129, 257, 95, false, true),
        sweep(1, 100, 300, 1, true, true),
        sweep(3, 70, 90, 50, false, false),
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
    ];
    let mut p = KernelProgram {
        buffers: Vec::new(),
        kernels: Vec::new(),
        inputs: Vec::new(),
        scalars: Vec::new(),
        outputs: Vec::new(),
        persistent: Vec::new(),
        refresh: Vec::new(),
        host: Vec::new(),
        disk: 0,
        kept: 0,
        cache: 0,
    };
    let mats: Vec<[Matrix; 3]> = cases
        .iter()
        .enumerate()
        .map(|(i, s)| add_gemm(&mut p, i, s))
        .collect();
    let layout = Layout::no_reuse(&p);
    assert!(placement(&p, &layout).iter().all(|&p| p == Place::Gpu));
    let mut rng = Rng(0x6E33);
    let inputs: Vec<Vec<f64>> = p
        .inputs
        .iter()
        .map(|&b| (0..p.buffer(b).elems).map(|_| rng.uniform()).collect())
        .collect();
    let dir = scratch("gemm_sweep");
    let mut feed = Vec::new();
    for v in &inputs {
        push_values(&mut feed, DType::F32, v);
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    for gemm in [GemmKernel::Tiled, GemmKernel::Reference, GemmKernel::Mps] {
        if gemm == GemmKernel::Mps && !have_mps() {
            eprintln!("gemm sweep: MPS skipped, the GPU does not run it");
            continue;
        }
        let n = format!("sweep_{gemm:?}").to_lowercase();
        let opts = support::options(&n);
        let src = emit_with(&p, &layout, &opts, gemm).unwrap();
        let host = &src.files.iter().find(|f| f.0.ends_with(".m")).unwrap().1;
        let tiled = host.matches("simdgroup_multiply_accumulate").count();
        let _slot = slot();
        build(&dir, &n, &src.files);
        let first = dump(&dir, &n, 1, 0, &[], "1.dump");
        if gemm != GemmKernel::Mps {
            assert!(
                first == dump(&dir, &n, 1, 0, &[], "2.dump"),
                "{n}: two runs differ"
            );
        }
        let got = parse_dump(&p, &first, 1);
        let mut worst = 0f64;
        for (i, s) in cases.iter().enumerate() {
            let [a, b, c] = [0, 1, 2].map(|j| &inputs[3 * i + j][..]);
            let want = sweep_reference(s, &mats[i], a, b, c);
            let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            for (j, (&g, &w)) in got[i].iter().zip(&want).enumerate() {
                let e = (g - w).abs() / scale;
                assert!(e <= GEMM_TOL, "{n} case {i}, element {j}: {g} vs {w}");
                worst = worst.max(e);
            }
        }
        match gemm {
            // The last two cases have too few tiles to run tiled.
            GemmKernel::Tiled => assert_eq!(tiled, cases.len() - 2),
            GemmKernel::Reference => assert_eq!(tiled, 0),
            // MPS runs every case and none is left to a Metal function.
            GemmKernel::Mps => {
                assert_eq!(tiled, 0);
                assert!(host.contains(&format!("gemms_[{}]", cases.len())));
                assert!(!host.contains("float acc"));
            }
        }
        eprintln!(
            "{n}: {} GEMMs: max error {worst:.1e} relative to the largest element of C",
            cases.len()
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `v` rounded to bf16 as `frugl_bf16_store` rounds it, to nearest even.
fn bf16_round(v: f64) -> f64 {
    let u = (v as f32).to_bits();
    f32::from_bits((u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16) as f64
}

/// Makes the B of the GEMM that `add_gemm` just added a bf16 copy of it,
/// stored by a kernel before the GEMM.
fn bf16_b(p: &mut KernelProgram, i: usize, b: &Matrix) {
    let elems = p.buffer(b.buf).elems;
    p.buffers.push(Buffer {
        name: format!("b{i}h"),
        dtype: DType::BF16,
        elems,
        kind: BufKind::Temp,
        init: None,
        origin: Default::default(),
    });
    let half = BufferId(p.buffers.len() as u32 - 1);
    let access = |buf| Access {
        buf,
        offset: 0,
        strides: vec![1],
        index: None,
    };
    let at = p.kernels.len() - 1;
    p.kernels.insert(
        at,
        Arc::new(Kernel {
            body: KernelBody::Loop(LoopNest {
                outer: vec![elems],
                parallel: true,
                ordered: 0,
                regs: vec![DType::F32],
                passes: vec![Pass {
                    insts: vec![(Reg(0), Inst::Load(access(b.buf)))],
                    stores: vec![Store {
                        access: access(half),
                        value: Reg(0),
                        accumulate: false,
                        checked: false,
                    }],
                    ..Pass::default()
                }],
            }),
            label: "to bf16".into(),
            origin: Default::default(),
            nodes: Vec::new(),
        }),
    );
    let KernelBody::Gemm(g) = &mut p.kernel_mut(at + 1).body else {
        unreachable!("add_gemm adds the GEMM last");
    };
    g.b.buf = half;
    g.b.dtype = DType::BF16;
}

/// The GEMV, for C of one to a few rows, on odd sizes with f32 and bf16
/// B, every transpose, batches with separate and shared operands, alpha
/// and beta, and operands with padded rows: within [`GEMM_TOL`] of an f64
/// GEMM on the same (for bf16, rounded) B, the same bits on two runs, and
/// the rest of C left alone. The reference GEMM runs the same program.
#[test]
fn gemv_matches_an_f64_gemm() {
    if !have_cc() || !have_metal() {
        eprintln!("gemv: skipped, needs `cc` and a Metal device");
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
    };
    let shapes = || {
        [
            sweep(1, 1, 37, 77, false, true),
            sweep(1, 1, 301, 513, false, true),
            sweep(1, 1, 45, 3, false, true),
            sweep(3, 1, 50, 33, true, true),
            sweep(1, 5, 29, 41, false, true),
            sweep(1, 1, 37, 77, false, false),
            sweep(2, 1, 130, 19, true, false),
            sweep(1, 3, 70, 9, true, false),
            sweep(1, 1, 1, 300, false, false),
            sweep(1, 1, 300, 1, false, false),
            sweep(1, 8, 21, 50, true, true),
            sweep(1, 8, 70, 40, false, false),
            sweep(1, 8, 256, 4, false, false),
            sweep(2, 3, 300, 2, true, false),
            sweep(1, 2, 513, 1, false, false),
            Sweep {
                alpha: 0.5,
                beta: 0.75,
                ..sweep(2, 1, 33, 65, false, true)
            },
            Sweep {
                alpha: -2.0,
                beta: 1.0,
                shared: Some('b'),
                ..sweep(4, 1, 40, 23, false, false)
            },
        ]
    };
    let cases: Vec<(Sweep, bool)> = shapes()
        .into_iter()
        .map(|s| (s, false))
        .chain(shapes().into_iter().map(|s| (s, true)))
        .collect();
    let mut p = KernelProgram {
        buffers: Vec::new(),
        kernels: Vec::new(),
        inputs: Vec::new(),
        scalars: Vec::new(),
        outputs: Vec::new(),
        persistent: Vec::new(),
        refresh: Vec::new(),
        host: Vec::new(),
        disk: 0,
        kept: 0,
        cache: 0,
    };
    let mats: Vec<[Matrix; 3]> = cases
        .iter()
        .enumerate()
        .map(|(i, (s, half))| {
            let m = add_gemm(&mut p, i, s);
            if *half {
                bf16_b(&mut p, i, &m[1]);
            }
            m
        })
        .collect();
    let layout = Layout::no_reuse(&p);
    assert!(placement(&p, &layout).iter().all(|&p| p == Place::Gpu));
    let mut rng = Rng(0x6E34);
    let inputs: Vec<Vec<f64>> = p
        .inputs
        .iter()
        .map(|&b| (0..p.buffer(b).elems).map(|_| rng.uniform()).collect())
        .collect();
    let dir = scratch("gemv");
    let mut feed = Vec::new();
    for v in &inputs {
        push_values(&mut feed, DType::F32, v);
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    for gemm in [GemmKernel::Tiled, GemmKernel::Reference] {
        let n = format!("gemv_{gemm:?}").to_lowercase();
        let opts = support::options(&n);
        let src = emit_with(&p, &layout, &opts, gemm).unwrap();
        let host = &src.files.iter().find(|f| f.0.ends_with(".m")).unwrap().1;
        // Every case runs as a GEMV, or with the reference GEMM as that.
        assert_eq!(host.contains("float acc"), gemm == GemmKernel::Reference);
        let _slot = slot();
        build(&dir, &n, &src.files);
        let first = dump(&dir, &n, 1, 0, &[], "1.dump");
        assert!(
            first == dump(&dir, &n, 1, 0, &[], "2.dump"),
            "{n}: two runs differ"
        );
        let got = parse_dump(&p, &first, 1);
        let mut worst = 0f64;
        for (i, (s, half)) in cases.iter().enumerate() {
            let [a, b, c] = [0, 1, 2].map(|j| &inputs[3 * i + j][..]);
            let b: Vec<f64> = if *half {
                b.iter().map(|&v| bf16_round(v)).collect()
            } else {
                b.to_vec()
            };
            let want = sweep_reference(s, &mats[i], a, &b, c);
            let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            for (j, (&g, &w)) in got[i].iter().zip(&want).enumerate() {
                let e = (g - w).abs() / scale;
                assert!(e <= GEMM_TOL, "{n} case {i}, element {j}: {g} vs {w}");
                worst = worst.max(e);
            }
        }
        eprintln!(
            "{n}: {} GEMMs: max error {worst:.1e} relative to the largest element of C",
            cases.len()
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The training step of bench/gpt_3m.frugl and its number of classes.
fn gpt_3m_step() -> (Graph, u64) {
    let m = frugl_front::compile(include_str!("../../../bench/gpt_3m.frugl")).unwrap();
    let step = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap();
    (step.graph, 30)
}

/// Graphs with GEMMs match the interpreter with the MPS GEMM, within
/// [`GEMM_TOL`] of each tensor's largest value.
#[test]
fn mps_gemm_matches_the_interpreter() {
    for (name, src, steps, scalars) in [
        (
            "matmul_mps",
            include_str!("../../frugl-codegen-c/tests/graphs/matmul.fgir"),
            2,
            &[][..],
        ),
        (
            "big_mps",
            include_str!("../../frugl-codegen-c/tests/graphs/big.fgir"),
            1,
            &[][..],
        ),
        (
            "mlp_mps",
            include_str!("../../../docs/compiler/mlp.fgir"),
            8,
            &[("lr", 0.1)][..],
        ),
    ] {
        let case = Case {
            name,
            src,
            steps,
            seed: 1,
            int_bounds: &[],
            scalars,
        };
        let n = check_with(case, Target::Metal, GemmKernel::Mps);
        assert_eq!(n.gpu, n.all());
    }
}

/// Every distinct GEMM of `graphs` scheduled for a GPU, as a sweep case.
fn gemms_of(graphs: &[&Graph]) -> Vec<Sweep> {
    let mut seen = Vec::new();
    let mut cases = Vec::new();
    for g in graphs {
        let p = schedule_for(g, Target::Metal).unwrap();
        for k in &p.kernels {
            let KernelBody::Gemm(g) = &k.body else {
                continue;
            };
            let shared = |m: &Matrix| g.batch > 1 && m.batch_stride == 0;
            let shared = match (shared(&g.a), shared(&g.b)) {
                (true, _) => Some('a'),
                (_, true) => Some('b'),
                _ => None,
            };
            let key = (g.batch, g.m, g.n, g.k, g.ta, g.tb, shared);
            let bits = (g.alpha.to_bits(), g.beta.to_bits());
            if !seen.contains(&(key, bits)) {
                seen.push((key, bits));
                cases.push(Sweep {
                    batch: g.batch,
                    m: g.m,
                    n: g.n,
                    k: g.k,
                    ta: g.ta,
                    tb: g.tb,
                    alpha: g.alpha,
                    beta: g.beta,
                    shared,
                });
            }
        }
    }
    cases
}

/// Every GEMM shape and transpose of the tiny example's and the 3.2M-param
/// GPT's training steps: the MPS GEMM stays within [`GEMM_TOL`] of the
/// reference GEMM, relative to the largest element of each C, and leaves
/// the rest of C alone.
#[test]
fn mps_gemm_matches_the_reference_gemm_on_the_examples_shapes() {
    if !have_mps() {
        eprintln!("mps shapes: skipped, needs `cc` and a GPU that runs MPS");
        return;
    }
    let cases = gemms_of(&[&tiny_step().0, &gpt_3m_step().0]);
    assert!(cases.len() >= 30, "{} shapes", cases.len());
    let mut p = KernelProgram::default();
    for (i, s) in cases.iter().enumerate() {
        add_gemm(&mut p, i, s);
    }
    let layout = Layout::no_reuse(&p);
    let mut rng = Rng(0x3A7);
    let dir = scratch("mps_shapes");
    let mut feed = Vec::new();
    for &b in &p.inputs {
        let v: Vec<f64> = (0..p.buffer(b).elems).map(|_| rng.uniform()).collect();
        push_values(&mut feed, DType::F32, &v);
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let _slot = slot();
    let [want, got] = [GemmKernel::Reference, GemmKernel::Mps].map(|gemm| {
        let n = format!("shapes_{gemm:?}").to_lowercase();
        let opts = support::options(&n);
        build(
            &dir,
            &n,
            &emit_with(&p, &layout, &opts, gemm).unwrap().files,
        );
        parse_dump(&p, &dump(&dir, &n, 1, 0, &[], "dump.bin"), 1)
    });
    let mut worst = 0f64;
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let scale = w.iter().fold(0f64, |m, v| m.max(v.abs()));
        for (j, (&g, &w)) in g.iter().zip(w).enumerate() {
            let e = (g - w).abs() / scale;
            assert!(e <= GEMM_TOL, "case {i}, element {j}: {g} vs {w}");
            worst = worst.max(e);
        }
    }
    eprintln!(
        "mps shapes: {} GEMMs: max difference {worst:.1e} from the reference GEMM, relative to the largest element of C",
        cases.len()
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Largest relative difference of a loss of a GPT trained with the MPS
/// GEMM from the loss of the same step with the tiled GEMM.
const LOSS_TOL: f64 = 1e-5;

/// The tiny example and the 3.2M-param GPT train with the MPS GEMM as
/// with the tiled one, on the same tokens: the loss of every step is
/// within [`LOSS_TOL`] and it falls.
#[test]
fn mps_gemm_trains_gpts_like_the_tiled_gemm() {
    if !have_mps() {
        eprintln!("mps training: skipped, needs `cc` and a GPU that runs MPS");
        return;
    }
    for (name, (g, classes), steps, lr) in [
        ("tiny_mps", tiny_step(), 20, 3e-3),
        ("gpt_3m_mps", gpt_3m_step(), 6, 1e-3),
    ] {
        let scalars = [("lr", lr), ("t", 1.0)];
        let (p, _, plan) = frugl_plan::prepare(&g, Target::Metal).unwrap();
        let dir = scratch(name);
        // One batch for every step, so that the loss falls.
        let feed = random_feed(&g, 1, classes, &scalars);
        std::fs::write(dir.join("feed.bin"), feed).unwrap();
        let _slot = slot();
        let [tiled, mps] = [GemmKernel::Tiled, GemmKernel::Mps].map(|gemm| {
            let n = format!("{name}_{gemm:?}").to_lowercase();
            let opts = support::options(&n);
            let src = emit_with(&p, &plan.layout, &opts, gemm).unwrap();
            let host = &src.files.iter().find(|f| f.0.ends_with(".m")).unwrap().1;
            let metal_gemms = host.contains("simdgroup_multiply") || host.contains("float acc");
            assert_eq!(metal_gemms, gemm == GemmKernel::Tiled, "{n}");
            build(&dir, &n, &src.files);
            let out = Command::new(dir.join(&n))
                .current_dir(&dir)
                .args(["-n", &steps.to_string(), "--seed", "1"])
                .args(["--feed", "feed.bin"])
                .output()
                .unwrap();
            assert!(out.status.success(), "{n} failed");
            // The driver prints `step N loss X`.
            let losses: Vec<f64> = String::from_utf8(out.stdout)
                .unwrap()
                .lines()
                .map(|l| l.rsplit(' ').next().unwrap().parse().unwrap())
                .collect();
            assert_eq!(losses.len(), steps, "{n}");
            losses
        });
        assert!(tiled[steps - 1] < tiled[0], "{name}: {tiled:?}");
        let mut worst = 0f64;
        for (t, m) in tiled.iter().zip(&mps) {
            let e = (t - m).abs() / t.abs();
            assert!(e <= LOSS_TOL, "{name}: tiled {tiled:?} vs MPS {mps:?}");
            worst = worst.max(e);
        }
        eprintln!(
            "{name}: loss {} to {} in {steps} steps, max relative difference from the tiled GEMM {worst:.1e}",
            mps[0],
            mps[steps - 1]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Two attentions of `t` tokens in 2 batches of 2 heads, whose loss trains
/// their weights. They share the keys and the values. A token of the first
/// sees those whose tiles of 64 have the same `tile` as its own, and one of
/// the second itself and those with the same `id`.
fn masked_train(t: usize, k: usize, n: usize) -> String {
    let all = format!("2,2,{t},{t}");
    let one = format!("2,1,{t},{t}");
    let c = 2 * (2 * k + k + n);
    let heads = |name: &str, first: usize, k: usize| {
        let to = first + 2 * k;
        format!(
            "%{name}0 = slice(%y, start=[0,0,{first}], end=[2,{t},{to}]) : f32[2,{t},{}]\n\
             %{name}1 = reshape(%{name}0) : f32[2,{t},2,{k}]\n\
             %{name} = permute(%{name}1, perm=[0,2,1,3]) : f32[2,2,{t},{k}]\n",
            2 * k
        )
    };
    let look = |i: usize, q: &str, mask: &str| {
        format!(
            "%s{i} = matmul(%{q}, %k, tb) : f32[{all}]\n\
             %z{i} = mul(%s{i}, %by) : f32[{all}]\n\
             %w{i} = where({mask}, %z{i}, %low) : f32[{all}]\n\
             %p{i} = softmax(%w{i}) : f32[{all}]\n\
             %o{i} = matmul(%p{i}, %v) : f32[2,2,{t},{n}]\n"
        )
    };
    let same = |name: &str, len: usize| {
        format!(
            "%{name} = input({name}) : i32[2,{len}]\n\
             %{name}q = reshape(%{name}) : i32[2,1,{len},1]\n\
             %{name}k = reshape(%{name}) : i32[2,1,1,{len}]\n\
             %{name}r = broadcast(%{name}q) : i32[2,1,{len},{len}]\n\
             %{name}c = broadcast(%{name}k) : i32[2,1,{len},{len}]\n\
             %{name}s = eq(%{name}r, %{name}c) : bool[2,1,{len},{len}]\n"
        )
    };
    let tiles = t / 64;
    format!(
        "param w: f32[{c},32] = normal(0.2)\ninput x: f32[2,{t},32]\n\
         input tile: i32[2,{tiles}]\ninput id: i32[2,{t}]\n\
         %x = input(x) : f32[2,{t},32]\n%w = param(w) : f32[{c},32]\n\
         %y = matmul(%x, %w, tb) : f32[2,{t},{c}]\n{}{}{}{}{}{}\
         %tile5 = reshape(%tiles) : bool[2,1,{tiles},1,{tiles},1]\n\
         %tile6 = broadcast(%tile5) : bool[2,1,{tiles},64,{tiles},64]\n\
         %one = reshape(%tile6) : bool[{one}]\n\
         %row = iota(axis=2) : i32[{one}]\n%col = iota(axis=3) : i32[{one}]\n\
         %self = eq(%row, %col) : bool[{one}]\n%yes = const(1) : bool[{one}]\n\
         %two = where(%self, %yes, %ids) : bool[{one}]\n\
         %ones = broadcast(%one) : bool[{all}]\n%twos = broadcast(%two) : bool[{all}]\n\
         %by = const(0.2) : f32[{all}]\n%low = const(-inf) : f32[{all}]\n{}{}\
         %o = add(%o0, %o1) : f32[2,2,{t},{n}]\n%sq = mul(%o, %o0) : f32[2,2,{t},{n}]\n\
         %loss = reduce_sum(%sq, axes=[0,1,2,3]) : f32[]\noutput loss = %loss\n",
        heads("q", 0, k),
        heads("r", 2 * k, k),
        heads("k", 4 * k, k),
        heads("v", 6 * k, n),
        same("tile", tiles),
        same("id", t),
        look(0, "q", "%ones"),
        look(1, "r", "%twos"),
    )
}

/// A step that trains two attentions with masks of their own runs each as
/// one kernel forward and two backward on the GPU. Its loss and its new
/// weights stay within the usual Metal tolerance of the interpreter.
#[test]
fn masked_attention_learns_by_tiles() {
    let t = 128;
    let g = text::parse(&masked_train(t, 24, 16)).unwrap();
    g.validate().unwrap();
    let step = build_step(&g, "loss", Optimizer::Sgd).unwrap();
    let p = schedule_for(&step.graph, Target::Metal).unwrap();
    let parts: Vec<Part> = (p.kernels.iter())
        .filter_map(|k| match &k.body {
            KernelBody::Masked(a) => Some(a.part),
            _ => None,
        })
        .collect();
    let count = |part| parts.iter().filter(|&&x| x == part).count();
    assert_eq!([Part::Values, Part::Queries, Part::Keys].map(count), [2; 3]);
    let pairs = 2 * 2 * t * t;
    assert!((p.buffers.iter()).all(|b| b.dtype != DType::F32 || b.elems != pairs));
    let layout = Layout::no_reuse(&p);
    let place = placement(&p, &layout);
    for (k, at) in p.kernels.iter().zip(&place) {
        if matches!(k.body, KernelBody::Masked(_)) {
            assert_eq!(*at, Place::Gpu, "{}", k.label);
        }
    }
    let src: &'static str = Box::leak(text::print(&step.graph).into_boxed_str());
    let n = check(Case {
        name: "masked_train",
        src,
        steps: 1,
        seed: 23,
        int_bounds: &[("tile", 2), ("id", 9)],
        scalars: &[("lr", 1.0)],
    });
    assert_eq!(n.c, 0);
    assert_eq!(n.gpu + n.serial, n.all());
}

/// A query that the mask hides from every key gives NaN, as in the
/// interpreter.
#[test]
fn a_query_without_keys_gives_nan() {
    let src = include_str!("../../frugl-codegen-c/tests/support/masked_hidden.fgir");
    let p = schedule_for(&text::parse(src).unwrap(), Target::Metal).unwrap();
    let mut kernels = p.kernels.iter();
    assert!(kernels.any(|k| matches!(k.body, KernelBody::Masked(_))));
    let n = check(Case {
        name: "masked_hidden",
        src,
        steps: 1,
        seed: 5,
        int_bounds: &[("id", 9)],
        scalars: &[],
    });
    assert_eq!(n.c, 0);
}
