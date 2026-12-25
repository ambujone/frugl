//! A step that is built to be watched is the normal step with calls between
//! its kernels.

use frugl_codegen_c::{Options, emit, emit_library, emit_watched};
use frugl_ir::text;
use frugl_sched::{Layout, schedule};

const GRAPH: &str = "\
param w: f32[4,3] = normal(1.0)
input x: f32[2,3]
%w = param(w) : f32[4,3]
%x = input(x) : f32[2,3]
%y = matmul(%x, %w, tb) : f32[2,4]
%a = exp(%y) : f32[2,4]
%b = tanh(%a) : f32[2,4]
%c = mul(%b, %b) : f32[2,4]
%loss = reduce_sum(%c, axes=[0,1]) : f32[]
output loss = %loss
";

#[test]
fn only_a_watched_step_has_calls_between_its_kernels() {
    let g = text::parse(GRAPH).unwrap();
    let p = schedule(&g).unwrap();
    let layout = Layout::no_reuse(&p);
    let opts = Options {
        name: "m".into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    let plain = emit(&p, &layout, &opts).unwrap();
    let watched = emit_watched(&p, &layout, &opts).unwrap();
    assert_eq!(plain.files.len(), watched.files.len());
    let mut calls = Vec::new();
    for ((name, plain), (other, watched)) in plain.files.iter().zip(&watched.files) {
        assert_eq!(name, other);
        assert!(!plain.contains("watch"), "{name}");
        // Without the hook and its calls the text is the plain one.
        let mut rest = watched.clone();
        if let Some(start) = rest.find("/* The step calls `watch`") {
            let end = start + rest[start..].find("}\n\n").unwrap() + 3;
            rest.replace_range(start..end, "");
        }
        let (called, kept): (Vec<&str>, Vec<&str>) =
            (rest.split_inclusive('\n')).partition(|l| l.contains("watch_(on_, "));
        assert_eq!(kept.concat(), *plain, "{name}");
        calls.extend(called.iter().map(|l| l.trim().to_string()));
    }
    let want: Vec<String> = (0..=p.kernels.len())
        .map(|i| format!("watch_(on_, {i});"))
        .collect();
    assert_eq!(calls, want);
}

/// The models of a library run their kernels from a table. A watched one
/// calls them one by one, with a call of `watch` after each.
#[test]
fn a_watched_step_of_a_library_has_a_call_after_each_kernel() {
    let g = text::parse(GRAPH).unwrap();
    let p = schedule(&g).unwrap();
    let layout = Layout::no_reuse(&p);
    let models = ["step", "other"].map(|name| {
        let opts = Options {
            name: name.into(),
            emit_main: false,
            driver_scalars: Vec::new(),
            split: None,
        };
        (&p, &layout, opts)
    });
    let files = emit_library(&models, |name| name == "step").unwrap().files;
    let text = |name: &str| &files.iter().find(|f| f.0 == format!("{name}.c")).unwrap().1;
    let calls: Vec<&str> = (text("step").lines().map(str::trim))
        .filter(|l| l.starts_with("watch_(on_, "))
        .collect();
    let want: Vec<String> = (0..=p.kernels.len())
        .map(|i| format!("watch_(on_, {i});"))
        .collect();
    assert_eq!(calls, want);
    assert!(!text("step").contains("step_[]"));
    assert!(text("other").contains("step_[]") && !text("other").contains("watch"));
}
