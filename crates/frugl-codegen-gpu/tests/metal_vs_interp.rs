//! Builds graphs for Metal, with the kernels the GPU supports on the GPU and
//! the others in C, runs them for several steps and compares every output and
//! persistent tensor with the f32 interpreter, relative to each tensor's
//! largest value. Each build runs twice and must give the same bits both
//! times. Tests pass with a note when there is no `cc` or no Metal device,
//! unless `FRUGL_REQUIRE_TOOLS=1` is set.

#[path = "../../frugl-codegen-c/tests/support/mod.rs"]
mod support;

use frugl_codegen_c::Options;
use frugl_codegen_gpu::{FLAGS, GemmKernel, Place, emit, emit_with, placement};
use frugl_ir::{DType, Graph, text};
use frugl_sched::{
    Access, BufKind, Buffer, BufferId, Gemm, Inst, Kernel, KernelBody, KernelProgram, Layout,
    LoopNest, Matrix, Pass, Reg, Store, Target, schedule_for,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use support::*;

/// Largest error relative to the tensor's largest value. Only the GPU's
/// `exp`, `log`, `sqrt`, `tanh`, `sin`, `cos`, `pow`, division, wide sums
/// and the order of additions in reductions differ from the CPU's.
const TOL: f64 = 1e-6;

/// Builds and runs one at a time, to keep the machine's load low.
static BUILD: Mutex<()> = Mutex::new(());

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
        .args(FLAGS));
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
    run(&mut prog);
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

/// Checks `case` scheduled for a GPU.
fn check(case: Case) -> Counts {
    check_for(case, Target::Gpu)
}

/// Checks `case` scheduled for `target` and returns how many of its
/// kernels ran where.
fn check_for(case: Case, target: Target) -> Counts {
    if !have_cc() || !have_metal() {
        eprintln!("{}: skipped, needs `cc` and a Metal device", case.name);
        return Counts::default();
    }
    let g = text::parse(case.src).unwrap();
    g.validate().unwrap();
    let mut p = schedule_for(&g, target).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    frugl_plan::verify(&p, &layout).unwrap();
    let opts = Options {
        name: case.name.into(),
        emit_main: true,
        driver_scalars: Vec::new(),
    };
    let src = emit(&p, &layout, &opts).unwrap();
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
    let _lock = BUILD.lock().unwrap_or_else(|e| e.into_inner());
    build(&dir, n, &src.files);
    let dump = |file| dump(&dir, n, case.steps, case.seed, case.scalars, file);
    let first = dump("1.dump");
    assert!(first == dump("2.dump"), "{n}: two GPU runs differ");
    let got = parse_dump(&p, &first, case.steps);
    let err = errors(&got, &expect, |what, i, cv, rv, e| {
        assert!(
            e.norm <= TOL,
            "{n} {what}[{i}]: Metal {cv} vs interpreter {rv} (relative error {:e}, to tensor max {:e})",
            e.elem,
            e.norm
        );
    });
    eprintln!(
        "{n}: {} of {} kernels on the GPU, {} of them on one thread, {} steps, two runs identical: max relative error {:.1e} per element, {:.1e} to tensor max",
        counts.gpu + counts.serial,
        p.kernels.len(),
        counts.serial,
        case.steps,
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
fn mlp_trains_like_the_interpreter() {
    let n = check(Case {
        name: "mlp",
        src: include_str!("../../../examples/mlp.fgir"),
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
        let p = schedule_for(&g, Target::Gpu).unwrap();
        let layout = Layout::no_reuse(&p);
        assert!(placement(&p, &layout).iter().all(|&p| p == Place::Gpu));
        let opts = Options {
            name: n.into(),
            emit_main: true,
            driver_scalars: Vec::new(),
        };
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
        let _lock = BUILD.lock().unwrap_or_else(|e| e.into_inner());
        run(Command::new("cc")
            .current_dir(&dir)
            .args(["-std=c99", "-O2", "-DFRUGL_GEMM_PORTABLE"])
            .args([
                format!("{n}.c"),
                format!("{n}_metal.m"),
                format!("{n}_main.c"),
            ])
            .args(["-o", n, "-lm", "-pthread"])
            .args(FLAGS));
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
    let p = schedule_for(g, Target::Gpu).unwrap();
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
        let opts = Options {
            name: n.clone(),
            emit_main: true,
            driver_scalars: Vec::new(),
        };
        let _lock = BUILD.lock().unwrap_or_else(|e| e.into_inner());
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
    let mlp = graph(include_str!("../../../examples/mlp.fgir"));
    planned_matches_no_reuse("mlp_plan", &mlp, 4, 1, &[("lr", 0.1)]);
    let softmax = graph(include_str!(
        "../../frugl-codegen-c/tests/graphs/softmax.fgir"
    ));
    planned_matches_no_reuse("softmax_plan", &softmax, 2, 1, &[]);
    let split = graph(include_str!(
        "../../frugl-codegen-c/tests/graphs/split_momentum.fgir"
    ));
    planned_matches_no_reuse("split_plan", &split, 3, 1, &[("lr", 0.1), ("mu", 0.9)]);
    let (tiny, classes) = tiny_step();
    planned_matches_no_reuse(
        "tiny_gpt_plan",
        &tiny,
        3,
        classes,
        &[("lr", 1e-3), ("t", 1.0)],
    );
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
    let p = schedule_for(&g, Target::Gpu).unwrap();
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
    let opts = Options {
        name: case.name.into(),
        emit_main: true,
        driver_scalars: Vec::new(),
    };
    let got = {
        let _lock = BUILD.lock().unwrap_or_else(|e| e.into_inner());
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

/// Rows and columns of an operand as stored.
fn stored(rows: usize, cols: usize, t: bool) -> (usize, usize) {
    if t { (cols, rows) } else { (rows, cols) }
}

/// Adds the buffers and kernels of GEMM `s` to `p`: inputs for A, B and
/// the old C, a copy of the old C into C, and the GEMM. Operands start at
/// an element offset and have rows longer than they use, and C's unused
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
    let kernel = |body, label: &str| Kernel {
        body,
        label: label.into(),
        origin: Default::default(),
        nodes: Vec::new(),
    };
    p.kernels.push(kernel(
        KernelBody::Loop(LoopNest {
            outer: vec![elems],
            parallel: true,
            regs: vec![DType::F32],
            passes: vec![Pass {
                insts: vec![(Reg(0), Inst::Load(access(old.buf)))],
                stores: vec![Store {
                    access: access(c.buf),
                    value: Reg(0),
                    accumulate: false,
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

/// The tiled and the reference GEMM on odd sizes, every transpose, batches
/// with separate and shared operands, alpha and beta, and operands with
/// padded rows. Both stay within [`GEMM_TOL`] of an f64 GEMM, leave the
/// rest of C alone, and give the same bits on two runs.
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
    for gemm in [GemmKernel::Tiled, GemmKernel::Reference] {
        let n = format!("sweep_{gemm:?}").to_lowercase();
        let opts = Options {
            name: n.clone(),
            emit_main: true,
            driver_scalars: Vec::new(),
        };
        let src = emit_with(&p, &layout, &opts, gemm).unwrap();
        let host = &src.files.iter().find(|f| f.0.ends_with(".m")).unwrap().1;
        let tiled = host.matches("simdgroup_multiply_accumulate").count();
        let _lock = BUILD.lock().unwrap_or_else(|e| e.into_inner());
        build(&dir, &n, &src.files);
        let first = dump(&dir, &n, 1, 0, &[], "1.dump");
        assert!(
            first == dump(&dir, &n, 1, 0, &[], "2.dump"),
            "{n}: two runs differ"
        );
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
        }
        eprintln!(
            "{n}: {} GEMMs, two runs identical: max error {worst:.1e} relative to the largest element of C",
            cases.len()
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
