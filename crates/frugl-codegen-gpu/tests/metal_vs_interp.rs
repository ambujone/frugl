//! Builds graphs for Metal, with the kernels the GPU supports on the GPU and
//! the others in C, runs them for several steps and compares every output and
//! persistent tensor with the f32 interpreter, relative to each tensor's
//! largest value. Each build runs twice and must give the same bits both
//! times. Tests pass with a note when there is no `cc` or no Metal device.

#[path = "../../frugl-codegen-c/tests/support/mod.rs"]
mod support;

use frugl_codegen_c::Options;
use frugl_codegen_gpu::{FLAGS, emit, on_gpu};
use frugl_ir::{DType, text};
use frugl_sched::{Layout, schedule};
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

/// Checks `case` and returns how many of its kernels ran on the GPU, and
/// how many there are.
fn check(case: Case) -> (usize, usize) {
    if !have_cc() || !have_metal() {
        eprintln!("{}: skipped, needs `cc` and a Metal device", case.name);
        return (0, 0);
    }
    let g = text::parse(case.src).unwrap();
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
    let gpu = on_gpu(&p, &layout).iter().filter(|&&g| g).count();

    let mut rng = Rng(0x9E37_79B9 ^ case.seed.wrapping_add(1));
    let feeds: Vec<Feed> = (0..case.steps)
        .map(|_| gen_feed(&g, &case, &mut rng))
        .collect();
    let expect = reference(&g, &case, &feeds);
    let dir = std::env::temp_dir().join(format!("frugl-mtl-{}-{}", std::process::id(), case.name));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &src.files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    std::fs::write(dir.join("feed.bin"), feed_bytes(&g, &case, &feeds)).unwrap();

    let n = case.name;
    let _lock = BUILD.lock().unwrap_or_else(|e| e.into_inner());
    run(Command::new("cc")
        .current_dir(&dir)
        .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-O2"])
        .args(["-DFRUGL_GEMM_PORTABLE", "-ffp-contract=off"])
        .args([
            format!("{n}.c"),
            format!("{n}_metal.m"),
            format!("{n}_main.c"),
        ])
        .args(["-o", n, "-lm", "-pthread"])
        .args(FLAGS));
    let dump = |file: &str| {
        let mut prog = Command::new(dir.join(n));
        prog.current_dir(&dir)
            .args(["-q", "-n", &case.steps.to_string()])
            .args(["--seed", &case.seed.to_string()])
            .args(["--feed", "feed.bin", "--dump", file]);
        for (name, v) in case.scalars {
            prog.args(["--scalar", &format!("{name}={v}")]);
        }
        run(&mut prog);
        std::fs::read(dir.join(file)).unwrap()
    };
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
        "{n}: {gpu} of {} kernels on the GPU, {} steps, two runs identical: max relative error {:.1e} per element, {:.1e} to tensor max",
        p.kernels.len(),
        case.steps,
        err.elem,
        err.norm
    );
    std::fs::remove_dir_all(&dir).unwrap();
    (gpu, p.kernels.len())
}

#[test]
fn elementwise_broadcast_cast_iota() {
    let (gpu, all) = check(Case {
        name: "elementwise",
        src: include_str!("../../frugl-codegen-c/tests/graphs/elementwise.fgir"),
        steps: 2,
        seed: 2,
        int_bounds: &[],
        scalars: &[("s", -1.5)],
    });
    assert_eq!(gpu, all);
}

#[test]
fn slice_pad_permute_reshape() {
    let (gpu, all) = check(Case {
        name: "views",
        src: include_str!("../../frugl-codegen-c/tests/graphs/views.fgir"),
        steps: 1,
        seed: 8,
        int_bounds: &[],
        scalars: &[],
    });
    assert_eq!(gpu, all);
}

#[test]
fn mlp_trains_like_the_interpreter() {
    let (gpu, all) = check(Case {
        name: "mlp",
        src: include_str!("../../../examples/mlp.fgir"),
        steps: 8,
        seed: 0,
        int_bounds: &[],
        scalars: &[("lr", 0.1)],
    });
    assert!(gpu > 0 && gpu < all || all == 0);
}

#[test]
fn reductions() {
    let (gpu, all) = check(Case {
        name: "reduce",
        src: include_str!("../../frugl-codegen-c/tests/graphs/reduce.fgir"),
        steps: 2,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    });
    // Sums over leading axes accumulate into memory and stay in C.
    assert!(gpu > 0 && gpu < all || all == 0);
}

#[test]
fn softmax_and_causal_mask() {
    let (gpu, all) = check(Case {
        name: "softmax",
        src: include_str!("../../frugl-codegen-c/tests/graphs/softmax.fgir"),
        steps: 2,
        seed: 4,
        int_bounds: &[],
        scalars: &[],
    });
    // Only the GEMM runs in C.
    assert_eq!(gpu + 1, all.max(1));
}

#[test]
fn softmax_xent_with_padding() {
    let (gpu, all) = check(Case {
        name: "xent",
        src: include_str!("../../frugl-codegen-c/tests/graphs/xent.fgir"),
        steps: 3,
        seed: 5,
        int_bounds: &[("tgt", 5)],
        scalars: &[],
    });
    assert_eq!(gpu, all);
}

/// Long rows of widely spread logits, with 256 threads per row and
/// compensated softmax sums.
#[test]
fn softmax_xent_long_rows() {
    let (gpu, all) = check(Case {
        name: "xent_long",
        src: include_str!("../../frugl-codegen-c/tests/graphs/xent_long.fgir"),
        steps: 1,
        seed: 7,
        int_bounds: &[("tgt", 50000)],
        scalars: &[],
    });
    assert_eq!(gpu, all);
}

#[test]
fn gather_and_scatter_add() {
    let (gpu, all) = check(Case {
        name: "gather",
        src: include_str!("../../frugl-codegen-c/tests/graphs/gather.fgir"),
        steps: 4,
        seed: 6,
        int_bounds: &[("idx", 5), ("idx1", 4)],
        scalars: &[("lr", 0.25)],
    });
    // scatter_add accumulates through a runtime index and stays in C.
    assert!(gpu > 0 && gpu < all || all == 0);
}

/// An out-of-range gather index on the GPU fails the step instead of
/// reading outside the table.
#[test]
fn bad_index_fails_the_step() {
    if !have_cc() || !have_metal() {
        eprintln!("bad_index: skipped, needs `cc` and a Metal device");
        return;
    }
    let g = text::parse(
        "param table: f32[5,4] = normal(1.0)\n\
         input idx: i32[6]\n\
         %t = param(table) : f32[5,4]\n\
         %i = input(idx) : i32[6]\n\
         %g = gather(%t, %i, axis=0) : f32[6,4]\n\
         output g = %g\n",
    )
    .unwrap();
    let p = schedule(&g).unwrap();
    let layout = Layout::no_reuse(&p);
    assert!(on_gpu(&p, &layout).iter().all(|&g| g));
    let opts = Options {
        name: "badidx".into(),
        emit_main: true,
    };
    let src = emit(&p, &layout, &opts).unwrap();
    let dir = std::env::temp_dir().join(format!("frugl-mtl-{}-badidx", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &src.files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    // The last index is out of range for 5 rows.
    let mut feed = Vec::new();
    push_values(&mut feed, DType::I32, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let _lock = BUILD.lock().unwrap_or_else(|e| e.into_inner());
    run(Command::new("cc")
        .current_dir(&dir)
        .args(["-std=c99", "-O2", "-DFRUGL_GEMM_PORTABLE"])
        .args(["badidx.c", "badidx_metal.m", "badidx_main.c"])
        .args(["-o", "badidx", "-lm", "-pthread"])
        .args(FLAGS));
    let out = Command::new(dir.join("badidx"))
        .args(["--feed", "feed.bin"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("failed with error 1"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn rows_of_every_width() {
    let (gpu, all) = check(Case {
        name: "rows",
        src: include_str!("graphs/rows.fgir"),
        steps: 2,
        seed: 10,
        int_bounds: &[("tgt", 97)],
        scalars: &[],
    });
    assert_eq!(gpu, all);
}
