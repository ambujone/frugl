//! Pins the WGSL of a small training step, so that a change to a pass or to
//! the printer shows up as a change to the text. Set `FRUGL_BLESS=1` to
//! rewrite the golden file. The tests of `frugl build --target webgpu` in
//! `frugl-cli` run the kernels.

use frugl_codegen_wgsl::{emit, prelude, spirv};
use frugl_ir::text;
use frugl_plan::prepare;
use frugl_sched::Target;
use std::fmt::Write;
use std::path::Path;
use std::process::Command;

#[test]
fn a_step_with_momentum_is_unchanged() {
    let src = include_str!("../../frugl-codegen-metal/tests/graphs/momentum.fgir");
    let (p, _, plan) = prepare(&text::parse(src).unwrap(), Target::Gpu).unwrap();
    let gpu = emit(&p, &plan.layout);
    let mut got = String::new();
    for k in &gpu.kernels {
        let (pipeline, workgroups) = (k.pipeline, k.workgroups);
        writeln!(
            got,
            "// pipeline {pipeline}, {workgroups} workgroups, at {:?}",
            k.at
        )
        .unwrap();
    }
    for (i, text) in gpu.pipelines.iter().enumerate() {
        writeln!(got, "\n// pipeline {i}\n{text}").unwrap();
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/momentum.wgsl");
    if std::env::var_os("FRUGL_BLESS").is_some() {
        std::fs::write(&path, &got).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap();
    assert_eq!(got, want, "momentum.wgsl differs, rerun with FRUGL_BLESS=1");
}

/// f32 does not hold this number, so it must not go through one.
#[test]
fn a_large_i32_is_exact() {
    let src = "input a: i32[2]\n%a = input(a) : i32[2]\n%n = const(16777217.0) : i32[2]\n\
               %e = eq(%a, %n) : bool[2]\n%y = cast(%e) : f32[2]\noutput y = %y\n";
    let (p, _, plan) = prepare(&text::parse(src).unwrap(), Target::Gpu).unwrap();
    let gpu = emit(&p, &plan.layout);
    assert!(gpu.pipelines.concat().contains("i32(16777217)"));
}

/// The `i32(x)` of WGSL gives any number for NaN and never the largest i32.
#[test]
fn a_float_becomes_an_i32_as_in_c() {
    let src = "input a: f32[2]\n%a = input(a) : f32[2]\n%i = cast(%a) : i32[2]\n\
               %y = cast(%i) : f32[2]\noutput y = %y\n";
    let (p, _, plan) = prepare(&text::parse(src).unwrap(), Target::Gpu).unwrap();
    let gpu = emit(&p, &plan.layout);
    let text = gpu.pipelines.concat();
    let main = &text[text.find("fn main").unwrap()..];
    assert!(
        main.contains("frugl_int(r") && main.contains("= f32(r"),
        "{main}"
    );
}

/// Every kernel of a program with each kind of kernel and of helper is SPIR-V
/// that `spirv-val` accepts, for the version of Vulkan that frugl asks for, with
/// the memory in one block and in several. Without `spirv-val` each still
/// compiles, which refuses what a browser does not parse.
#[test]
fn the_validator_accepts_the_spirv() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let dir = std::env::temp_dir();
    let graphs = [
        "momentum",
        "norm",
        "rows",
        "tanh",
        "kv_write",
        "kv_chunk_f16",
        "quant_tiles",
    ]
    .map(|g| format!("frugl-codegen-metal/tests/graphs/{g}.fgir"))
    .into_iter()
    .chain(
        ["quant", "ternary", "xent_narrow", "picked"]
            .map(|g| format!("frugl-codegen-c/tests/graphs/{g}.fgir")),
    );
    let mut skipped = false;
    let sources = graphs.map(|path| std::fs::read_to_string(crates.join(path)).unwrap());
    let mut sources: Vec<String> = sources.collect();
    sources.push(sources[7].replace("q4[", "fp4["));
    for (g, src) in sources.iter().enumerate() {
        let (p, _, plan) = prepare(&text::parse(src).unwrap(), Target::Gpu).unwrap();
        let pipelines = emit(&p, &plan.layout).pipelines;
        let both = |text| [(text, None), (text, Some(1 << 30))];
        for (i, (text, split)) in pipelines.iter().flat_map(both).enumerate() {
            let words = spirv::compile(&format!("{}{text}", prelude(4)), split);
            let path = dir.join(format!("frugl-{}-{g}-{i}.spv", std::process::id()));
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&path, bytes).unwrap();
            let out = Command::new("spirv-val")
                .args(["--target-env", "vulkan1.2"])
                .arg(&path)
                .output();
            std::fs::remove_file(&path).unwrap();
            match out {
                Ok(out) => assert!(
                    out.status.success(),
                    "{}\n{text}",
                    String::from_utf8_lossy(&out.stderr)
                ),
                Err(_) => skipped = true,
            }
        }
    }
    if skipped {
        eprintln!("skipped, needs `spirv-val` of spirv-tools");
    }
}
