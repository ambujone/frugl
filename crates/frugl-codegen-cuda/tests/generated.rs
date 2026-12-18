//! Pins the CUDA kernels of a step whose update kernels merge, of small
//! kernels that run as one and of a norm that runs as one, so that a
//! change to the passes that produce them shows up as a change to the
//! text. The golden files start at the first generated kernel, so they
//! leave out the host code before it. Set `FRUGL_BLESS=1` to rewrite them.
//! Another test checks that a step without inputs runs as one CUDA graph.

use frugl_codegen_c::Options;
use frugl_codegen_cuda::emit;
use frugl_ir::text;
use frugl_plan::{plan_for, update_in_place};
use frugl_sched::{KernelProgram, Layout, Target, schedule_for};
use std::path::Path;

/// The `.cu` file emitted for `p`.
fn source(name: &str, p: &KernelProgram, layout: &Layout) -> String {
    let opts = Options {
        name: name.into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    let file = format!("{name}.cu");
    let files = emit(p, layout, &opts).unwrap().files;
    files.into_iter().find(|f| f.0 == file).unwrap().1
}

/// Checks the `.cu` file emitted for the graph `src`, from the line of its
/// first generated kernel on, against the golden file
/// `tests/golden/<name>.cu`.
fn golden(name: &str, src: &str) {
    let mut p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    update_in_place(&mut p);
    let layout = plan_for(&p, Target::Cuda).layout;
    let file = format!("{name}.cu");
    let source = source(name, &p, &layout);
    let first = source.find("__global__ void ").unwrap();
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

/// A step that reads the row of `t` at its state `pos`, as the model that
/// generates text reads its token.
const NO_INPUTS: &str = "\
param t: f32[4,8] = normal(1.0)
param w: f32[6,8] = normal(1.0)
state pos: i32[1] = zeros
state seen: f32[1,6] = zeros

%t = param(t) : f32[4,8]
%pos = state(pos) : i32[1]
%x = gather(%t, %pos, axis=0) : f32[1,8]
%w = param(w) : f32[6,8]
%y = matmul(%x, %w, tb) : f32[1,6]
%seen = state(seen) : f32[1,6]
%s = add(%seen, %y) : f32[1,6]
%f = cast(%pos) : f32[1]
%one = const(1.0) : f32[1]
%g = add(%f, %one) : f32[1]
%n = cast(%g) : i32[1]

output y = %y
update pos = %n
update seen = %s
";

/// A step that takes nothing from the host launches all its kernels in one
/// function, which runs as a CUDA graph both when the step is called and
/// when it is queued.
#[test]
fn a_step_without_inputs_runs_as_one_graph() {
    let p = schedule_for(&text::parse(NO_INPUTS).unwrap(), Target::Cuda).unwrap();
    let layout = plan_for(&p, Target::Cuda).layout;
    let source = source("fed", &p, &layout);
    let launch = "static void fed_launch(frugl_cuda_model *m_)\n{";
    let start = source.find(launch).expect("no function launches them");
    let body = &source[start..];
    let body = &body[..body.find("\n}\n").unwrap()];
    let launches = |s: &str| s.matches("FRUGL_LAUNCH(").count();
    assert_eq!(launches(body), launches(&source));
    assert!(launches(body) > 1);
    let run = "frugl_cuda_run(m_, &fed_graph, fed_launch);";
    assert_eq!(source.matches(run).count(), 2);
    // Nothing else calls the function that launches them.
    assert_eq!(source.matches("fed_launch(").count(), 1);
}
