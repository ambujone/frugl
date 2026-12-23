//! Training without a C compiler on the GEMM of Accelerate on macOS and of
//! OpenBLAS on Linux, which frugl loads itself. This file holds one test,
//! because it removes `FRUGL_BLAS` for its whole process.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{BLAS_VAR, COptions, GemmLib, RunOptions, Trainer};
use std::path::Path;
use tools::{largest, missing};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

/// A library sums GEMMs in its own order, so the losses are close to those
/// of the interpreter. With the portable GEMM they are the same bits.
#[test]
fn own_kernels_load_the_library_of_this_computer() {
    // SAFETY: this is the only test of this process and nothing has read
    // the variable yet.
    unsafe { std::env::remove_var(BLAS_VAR) };
    let m = frugl_front::compile(TINY).unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let t = Trainer::new(&m, &dir, None).unwrap();
    let o = RunOptions::new(50, 3);
    let want = t.run::<f32>(o.clone(), |_| {}).unwrap().losses;
    let run = |portable_gemm: bool| {
        let opts = COptions {
            own_kernels: true,
            portable_gemm,
            ..COptions::default()
        };
        let c = t.build_c(&opts).unwrap();
        let losses = t.run_c(&c, o.clone(), |_| {}).unwrap().losses;
        (c.gemm, losses)
    };
    let (gemm, losses) = run(true);
    assert_eq!(gemm, GemmLib::Portable);
    // As in the test of the command, Windows is not compared.
    if !cfg!(windows) {
        assert_eq!(losses, want);
    }
    let (gemm, losses) = run(false);
    let library = match std::env::consts::OS {
        "macos" => "Accelerate",
        "linux" => "OpenBLAS",
        _ => "portable",
    };
    if gemm.describe() != library {
        assert!(library == "OpenBLAS" && !missing(library), "{gemm:?}");
    }
    let errors = losses.iter().zip(&want).map(|(g, w)| (g - w).abs() / w);
    let worst = largest(errors);
    assert!(worst < 1e-3, "{gemm:?}: {worst}");
}
