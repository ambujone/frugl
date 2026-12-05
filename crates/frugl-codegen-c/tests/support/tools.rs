//! The tools some tests need: a C compiler and, on macOS, a Metal device. A
//! test whose tool is missing passes with a note, unless
//! `FRUGL_REQUIRE_TOOLS=1` is set, as in CI, where it fails instead. Test
//! crates of other packages include this file with `#[path]`.

#![allow(dead_code)]

use std::process::Command;

/// Returns false, or fails the test if `FRUGL_REQUIRE_TOOLS=1` is set.
fn missing(tool: &str) -> bool {
    if std::env::var_os("FRUGL_REQUIRE_TOOLS").is_some_and(|v| v == "1") {
        panic!("no {tool} found, and FRUGL_REQUIRE_TOOLS=1 requires it");
    }
    false
}

pub fn have_cc() -> bool {
    Command::new("cc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
        || missing("`cc`")
}

#[cfg(target_os = "macos")]
pub fn have_metal() -> bool {
    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut std::ffi::c_void;
    }
    !unsafe { MTLCreateSystemDefaultDevice() }.is_null() || missing("Metal device")
}

/// Metal is only on macOS, so elsewhere no test requires it.
#[cfg(not(target_os = "macos"))]
pub fn have_metal() -> bool {
    false
}
