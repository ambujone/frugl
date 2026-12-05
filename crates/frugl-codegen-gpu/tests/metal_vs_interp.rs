//! Builds graphs for Metal, with the kernels the GPU supports on the GPU and
//! the others in C, runs them for several steps and compares every output and
//! persistent tensor with the f32 interpreter, relative to each tensor's
//! largest value. Each build runs twice and must give the same bits both
//! times. Tests pass with a note when there is no `cc` or no Metal device.

#[path = "../../frugl-codegen-c/tests/support/mod.rs"]
mod support;

use frugl_codegen_c::Options;
use frugl_codegen_gpu::{FLAGS, Place, emit, placement};
use frugl_ir::{DType, Graph, text};
use frugl_sched::{Layout, Target, schedule_for};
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

#[cfg(target_os = "macos")]
fn have_metal() -> bool {
    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut std::ffi::c_void;
    }
    !unsafe { MTLCreateSystemDefaultDevice() }.is_null()
}

#[cfg(not(target_os = "macos"))]
fn have_metal() -> bool {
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
