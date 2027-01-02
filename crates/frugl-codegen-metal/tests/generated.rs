//! Pins the Metal kernels of a step whose update kernels merge and of
//! small kernels that run as one, so that a change to the passes that
//! produce them shows up as a change to the text. The golden files start
//! at the first generated kernel, so they leave out the runtime that the source embeds.
//! Set `FRUGL_BLESS=1` to rewrite them.

use frugl_codegen_c::Options;
use frugl_codegen_metal::{GemmKernel, describe, emit};
use frugl_ir::text;
use frugl_plan::{plan_for, update_in_place};
use frugl_sched::{Target, schedule_for};
use std::path::Path;

/// The `_metal.m` file emitted for the graph `src`, from the line of its
/// first generated kernel on.
fn kernels(name: &str, src: &str) -> String {
    let mut p = schedule_for(&text::parse(src).unwrap(), Target::Gpu).unwrap();
    update_in_place(&mut p);
    let layout = plan_for(&p, Target::Gpu).layout;
    let opts = Options::named(name);
    let file = format!("{name}_metal.m");
    let files = emit(&p, &layout, &opts).unwrap().files;
    let source = &files.iter().find(|f| f.0 == file).unwrap().1;
    let first = source.find(r#""kernel void f0("#).unwrap();
    source[source[..first].rfind('\n').map_or(0, |i| i + 1)..].to_string()
}

/// Checks [`kernels`] against the golden file `tests/golden/<name>_metal.m`.
fn golden(name: &str, src: &str) {
    let file = format!("{name}_metal.m");
    let got = kernels(name, src);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(&file);
    if std::env::var_os("FRUGL_BLESS").is_some() {
        std::fs::write(&path, &got).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap();
    assert_eq!(got, want, "{file} differs, rerun with FRUGL_BLESS=1");
}

/// Metal has no text that reads fp4, so it says which param has it and what to
/// write.
#[test]
fn fp4_is_refused() {
    let src = "param up_w: fp4[64,32] = zeros\ninput x: f32[4,32]\n\
               %x = input(x) : f32[4,32]\n%w = param(up_w) : fp4[64,32]\n\
               %f = cast(%w) : f32[64,32]\n\
               %y = matmul(%x, %f, tb) : f32[4,64]\noutput y = %y\n";
    let p = schedule_for(&text::parse(src).unwrap(), Target::Gpu).unwrap();
    let layout = plan_for(&p, Target::Gpu).layout;
    assert_eq!(
        emit(&p, &layout, &Options::named("m"))
            .unwrap_err()
            .to_string(),
        "Metal has no kernels for `up_w` in fp4. Write `store q4 for frozen` without `fp4 for` \
         or use `--backend c`"
    );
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

/// Metal runs a norm as one row kernel each way, as the CUDA backend does.
#[test]
fn norm_source_is_unchanged() {
    golden(
        "norm",
        include_str!("../../frugl-codegen-cuda/tests/graphs/norm.fgir"),
    );
}

/// The reference GEMM reads a KV cache up to the last position that is
/// filled, also where it computes four products at once.
#[test]
fn the_reference_gemm_stops_at_the_filled_positions() {
    // Attention that is too small for tiles.
    let src = include_str!("graphs/kv_chunk.fgir")
        .replace(",128,", ",12,")
        .replace("200", "24")
        .replace(",32]", ",10]");
    let got = kernels("kv_small", &src);
    for ends in ["l + 4 <= (uint)k_; l += 4", "l < (uint)k_; l++"] {
        assert_eq!(got.matches(ends).count(), 1, "{ends}\n{got}");
    }
}

/// Two kernels that write the same memory keep their order. The put reads
/// only inputs, so nothing else keeps it after the second product, which
/// would overwrite it.
#[test]
fn a_put_runs_after_the_product_it_writes_into() {
    let src = "input a: f32[4,4]\ninput at: i32[1,4]\ninput v: f32[1,4]\n\
               %a = input(a) : f32[4,4]\n%at = input(at) : i32[1,4]\n%v = input(v) : f32[1,4]\n\
               %b = matmul(%a, %a) : f32[4,4]\n%c = matmul(%b, %a) : f32[4,4]\n\
               %p = put_along_axis(%c, %at, %v, axis=0) : f32[4,4]\noutput p = %p\n";
    let mut p = schedule_for(&text::parse(src).unwrap(), Target::Gpu).unwrap();
    update_in_place(&mut p);
    let layout = plan_for(&p, Target::Gpu).layout;
    let order = describe(&p, &layout, GemmKernel::Tiled);
    assert_eq!(order.len(), 3, "{order:?}");
    assert!(order[2].contains("put_along_axis"), "{order:?}");
}
