//! Pins the Metal kernels of a step whose update kernels merge and of
//! small kernels that run as one, so that a change to the passes that
//! produce them shows up as a change to the text. The golden files start
//! at the first generated kernel, so they leave out the runtime that the source embeds.
//! Set `FRUGL_BLESS=1` to rewrite them.

use frugl_codegen_c::Options;
use frugl_codegen_metal::emit;
use frugl_ir::text;
use frugl_plan::{plan_for, update_in_place};
use frugl_sched::{Target, schedule_for};
use std::path::Path;

/// Checks the `_metal.m` file emitted for the graph `src`, from the line of its
/// first generated kernel on, against the golden file
/// `tests/golden/<name>_metal.m`.
fn golden(name: &str, src: &str) {
    let mut p = schedule_for(&text::parse(src).unwrap(), Target::Gpu).unwrap();
    update_in_place(&mut p);
    let layout = plan_for(&p, Target::Gpu).layout;
    let opts = Options {
        name: name.into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    let file = format!("{name}_metal.m");
    let files = emit(&p, &layout, &opts).unwrap().files;
    let source = &files.iter().find(|f| f.0 == file).unwrap().1;
    let first = source.find(r#""kernel void f0("#).unwrap();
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
    golden("momentum", include_str!("graphs/momentum.fgir"));
}

#[test]
fn small_kernels_source_is_unchanged() {
    golden(
        "small",
        include_str!("../../frugl-codegen-cuda/tests/graphs/small_kernels.fgir"),
    );
}

/// Metal runs a norm as the kernels that `frugl-sched` and its own passes
/// make, not as the one row kernel of the CUDA backend.
#[test]
fn norm_source_is_unchanged() {
    golden(
        "norm",
        include_str!("../../frugl-codegen-cuda/tests/graphs/norm.fgir"),
    );
}
