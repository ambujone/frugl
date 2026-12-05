//! Builds graphs for Metal, with the elementwise kernels on the GPU and the
//! others in C, runs them for several steps and compares every output and
//! persistent tensor with the f32 interpreter, relative to each tensor's
//! largest value. Each build runs twice and must give the same bits both
//! times. Tests pass with a note when there is no `cc` or no Metal device.

#[path = "../../frugl-codegen-c/tests/support/mod.rs"]
mod support;

use frugl_codegen_c::Options;
use frugl_codegen_gpu::{FLAGS, emit, on_gpu};
use frugl_ir::text;
use frugl_sched::schedule;
use std::process::Command;
use std::sync::Mutex;
use support::*;

/// Largest error relative to the tensor's largest value. Only the GPU's
/// `exp`, `log`, `sqrt`, `tanh`, `sin`, `cos`, `pow` and division differ
/// from the CPU's.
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
    assert!(gpu > 0 && gpu < all || all == 0);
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
