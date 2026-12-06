//! Training with the GEMM of a CBLAS library such as OpenBLAS. This file
//! holds one test, because it sets `FRUGL_BLAS` for its whole process. It
//! passes with a note when there is no such library, unless
//! `FRUGL_REQUIRE_TOOLS=1` is set on Linux.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{BLAS_VAR, COptions, GemmLib, RunOptions, Trainer};
use std::path::Path;
use tools::{CBLAS_REQUEST, cblas, have_cc};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

/// A CBLAS library sums GEMMs in its own order, so its losses are only
/// close to those of the interpreter and of the portable GEMM, which are
/// the same bits.
#[test]
fn c_step_with_a_cblas_library_is_close_to_the_portable_gemm() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let Some(lib) = cblas() else {
        eprintln!("skipped, no CBLAS library found");
        return;
    };
    // SAFETY: this is the only test of this process, and nothing has read
    // the variable yet.
    unsafe { std::env::set_var(BLAS_VAR, CBLAS_REQUEST) };
    let m = frugl_front::compile(TINY).unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let t = Trainer::new(&m, &dir, None).unwrap();
    let o = RunOptions::new(30, 3);
    let want = t.run::<f32>(o.clone(), |_| {}).unwrap().losses;
    let losses = |portable_gemm: bool| {
        let opts = COptions {
            portable_gemm,
            ..COptions::default()
        };
        let c = t.build_c(&opts).unwrap();
        let gemm = if portable_gemm {
            GemmLib::Portable
        } else {
            lib.clone()
        };
        assert_eq!(c.gemm, gemm);
        t.run_c(&c, o.clone(), |_| {}).unwrap().losses
    };
    assert_eq!(losses(true), want);
    let got = losses(false);
    let mut worst = 0f64;
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        let e = (g - w).abs() / w.abs();
        assert!(e < 1e-3, "step {}: {lib:?} {g}, portable {w}", k + 1);
        worst = worst.max(e);
    }
    eprintln!("{lib:?}: 30 steps, max relative loss error {worst:.1e}");
}
