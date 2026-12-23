//! The tools some tests need: a C compiler, curl, `unshare`, on macOS a Metal
//! device and elsewhere a CBLAS library. A test whose tool is missing passes with a
//! note, unless `FRUGL_REQUIRE_TOOLS=1` is set, as in CI, where it fails
//! instead. Test crates of other packages include this file with `#[path]`.
//! It also has [`largest`], which those crates share.

#![allow(dead_code)]

use frugl_codegen_c::{CC, GemmLib};
use std::process::Command;

/// Returns false with a note, or fails the test if `FRUGL_REQUIRE_TOOLS=1` is
/// set.
pub fn missing(tool: &str) -> bool {
    if std::env::var_os("FRUGL_REQUIRE_TOOLS").is_some_and(|v| v == "1") {
        panic!("no {tool} found and FRUGL_REQUIRE_TOOLS=1 requires it");
    }
    eprintln!("skipped, no {tool} found");
    false
}

pub fn have_cc() -> bool {
    Command::new(CC)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
        || missing(&format!("`{CC}`"))
}

pub fn have_curl() -> bool {
    Command::new("curl")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
        || missing("`curl`")
}

/// Whether `unshare -rn` starts a program without a network and `ip` turns
/// on the loopback device there. Ubuntu 24.04 forbids it unless
/// `kernel.apparmor_restrict_unprivileged_userns` is 0.
pub fn have_unshare() -> bool {
    Command::new("unshare")
        .args(["-rn", "ip", "link", "set", "lo", "up"])
        .output()
        .is_ok_and(|o| o.status.success())
        || missing("working `unshare -rn ip link set lo up`")
}

#[cfg(target_os = "macos")]
pub fn have_metal() -> bool {
    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut std::ffi::c_void;
    }
    // SAFETY: the function takes nothing and may be called at any time.
    !unsafe { MTLCreateSystemDefaultDevice() }.is_null() || missing("Metal device")
}

/// Metal is only on macOS, so elsewhere no test requires it.
#[cfg(not(target_os = "macos"))]
pub fn have_metal() -> bool {
    false
}

/// The value of `FRUGL_BLAS` that picks the CBLAS library the tests of the
/// `cblas_sgemm` path run with: the one frugl finds by itself, or on macOS,
/// where that is Accelerate, a Homebrew OpenBLAS.
pub const CBLAS_REQUEST: &str = if cfg!(target_os = "macos") {
    "openblas"
} else {
    "auto"
};

/// The CBLAS library of [`CBLAS_REQUEST`], if there is one. Only Linux
/// requires it: macOS has Accelerate, whose tests always run.
pub fn cblas() -> Option<GemmLib> {
    match GemmLib::find(CBLAS_REQUEST) {
        Ok(lib @ GemmLib::Cblas(_)) => Some(lib),
        _ => {
            let _ = cfg!(target_os = "linux") && missing("CBLAS library such as OpenBLAS");
            None
        }
    }
}

/// The largest of `errors`, or 0 if there are none. It fails if one is NaN,
/// which `f64::max` leaves out: a model that computes NaN would else be
/// within every limit.
pub fn largest(errors: impl IntoIterator<Item = f64>) -> f64 {
    errors.into_iter().fold(0.0, |most, e| {
        assert!(!e.is_nan(), "an error is NaN");
        most.max(e)
    })
}
