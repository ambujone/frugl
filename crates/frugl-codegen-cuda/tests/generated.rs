//! Pins the CUDA kernels of a step whose update kernels merge, of small
//! kernels that run as one, of a norm that runs as one and of scans with a
//! short state, so that a change to the passes that produce them shows up
//! as a change to the text. The golden files start at the first generated
//! kernel, so they leave out the host code before it. Set `FRUGL_BLESS=1`
//! to rewrite them.

use frugl_codegen_c::Options;
use frugl_codegen_cuda::emit;
use frugl_ir::text;
use frugl_plan::{plan_for, update_in_place};
use frugl_sched::{Target, schedule_for};
use std::path::Path;

/// The files emitted for the graph `src`.
fn files(name: &str, src: &str) -> Vec<(String, String)> {
    let mut p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    update_in_place(&mut p);
    let layout = plan_for(&p, Target::Cuda).layout;
    let opts = Options {
        name: name.into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    emit(&p, &layout, &opts).unwrap().files
}

/// Checks the `.cu` file emitted for the graph `src`, from the line of its
/// first generated kernel on, against the golden file
/// `tests/golden/<name>.cu`.
fn golden(name: &str, src: &str) {
    let file = format!("{name}.cu");
    let files = files(name, src);
    let source = &files.iter().find(|f| f.0 == file).unwrap().1;
    let first = source.find("FRUGL_CUDA_KERNEL void ").unwrap();
    let got = &source[source[..first].rfind('\n').map_or(0, |i| i + 1)..];
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(&file);
    if std::env::var_os("FRUGL_BLESS").is_some() {
        std::fs::write(&path, got).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap();
    assert_eq!(got, want, "{file} differs, rerun with FRUGL_BLESS=1");
}

#[test]
fn momentum_source_is_unchanged() {
    golden(
        "momentum",
        include_str!("../../frugl-codegen-metal/tests/graphs/momentum.fgir"),
    );
}

#[test]
fn small_kernels_source_is_unchanged() {
    golden("small", include_str!("graphs/small_kernels.fgir"));
}

#[test]
fn norm_source_is_unchanged() {
    golden("norm", include_str!("graphs/norm.fgir"));
}

#[test]
fn short_state_source_is_unchanged() {
    golden("short_state", include_str!("graphs/short_state.fgir"));
}

/// `cc` compiles the host code without a file of the CUDA toolkit, and the
/// functions that `frugl train` looks up have their names in C. Without
/// a C++ compiler the test passes with a note, unless
/// `FRUGL_REQUIRE_TOOLS=1` is set.
#[cfg(target_os = "linux")]
#[test]
fn host_code_compiles_without_the_cuda_toolkit() {
    let dir = std::env::temp_dir().join(format!("frugl-cuda-host-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("empty.cc"), "").unwrap();
    let cxx = std::process::Command::new(frugl_codegen_c::CC)
        .current_dir(&dir)
        .args(["-x", "c++", "-fsyntax-only", "empty.cc"])
        .output();
    if !cxx.is_ok_and(|o| o.status.success()) {
        std::fs::remove_dir_all(&dir).unwrap();
        let required = std::env::var_os("FRUGL_REQUIRE_TOOLS").is_some_and(|v| v == "1");
        assert!(
            !required,
            "`{}` compiles no C++ and FRUGL_REQUIRE_TOOLS=1 requires it",
            frugl_codegen_c::CC
        );
        return eprintln!("skipped: `{}` compiles no C++", frugl_codegen_c::CC);
    }
    for (file, text) in files("small", include_str!("graphs/small_kernels.fgir")) {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let out = std::process::Command::new(frugl_codegen_c::CC)
        .current_dir(&dir)
        .args(frugl_codegen_cuda::host_half("small").split(' '))
        .output()
        .unwrap();
    let object = std::fs::read(dir.join("small.cu.o"));
    std::fs::remove_dir_all(&dir).unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    let object = object.unwrap();
    for f in [
        "arena_bytes",
        "create_uninit",
        "step_v",
        "error",
        "persistent_data",
        "persistent_read",
        "output",
        "reserve",
        "release",
        "device",
    ] {
        let name = format!("\0small_{f}\0");
        let found = object.windows(name.len()).any(|w| w == name.as_bytes());
        assert!(found, "small_{f} has no C name");
    }
}
