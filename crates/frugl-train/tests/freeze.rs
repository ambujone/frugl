//! Training with frozen params, as LoRA trains: in the interpreter and in C,
//! frozen params keep their values bit for bit and have no optimizer state.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{COptions, RunOptions, Saved, Trainer};
use std::path::Path;
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

/// The tiny program with a rank-4 term added to the query, key and value
/// projection of each layer and every other param frozen.
fn lora() -> Trainer {
    let mut src = TINY.to_string();
    for (from, to) in [
        (
            "  param lnf_b:  f32[C]          = zeros;\n",
            "  param lnf_b:  f32[C]          = zeros;\n  param lora_down: f32[L, 4, C] = normal(0.02);\n  param lora_up:   f32[L, 3*C, 4] = zeros;\n",
        ),
        (
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]))",
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.lora_down[l].T) @ m.lora_up[l].T)",
        ),
        ("  steps", "  freeze wte, wpe, *_w, *_b;\n  steps"),
    ] {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "lora.frugl", &src)));
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    Trainer::new(&m, &dir, None).unwrap()
}

/// Asserts that `after` holds the frozen params of `before` bit for bit
/// and that the low-rank params moved.
fn only_lora_moved(before: &[Saved], after: &[Saved]) {
    assert_eq!(before.len(), after.len());
    for (a, b) in before.iter().zip(after) {
        assert_eq!(a.name, b.name);
        let same = a
            .data
            .iter()
            .zip(&b.data)
            .all(|(x, y)| x.to_bits() == y.to_bits());
        assert_eq!(same, !a.name.starts_with("lora_"), "{}", a.name);
    }
}

#[test]
fn frozen_params_keep_their_values_and_have_no_state() {
    let t = lora();
    let start = t.start_env::<f32>(RunOptions::new(0, 3)).unwrap();
    let before = t.checkpoint(start, 0).unwrap().params;
    let run = t.run::<f32>(RunOptions::new(20, 3), |_| {}).unwrap();
    let ck = t.checkpoint(run.env, 20).unwrap();
    only_lora_moved(&before, &ck.params);
    let states: Vec<&str> = ck.states.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        states,
        [
            "m.lora_down.0",
            "v.lora_down.0",
            "m.lora_down.1",
            "v.lora_down.1",
            "m.lora_up.0",
            "v.lora_up.0",
            "m.lora_up.1",
            "v.lora_up.1"
        ]
    );
    assert!(run.losses.last() < run.losses.first(), "{:?}", run.losses);

    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let native = t.run_c(&c, RunOptions::new(20, 3), |_| {}).unwrap();
    assert_eq!(native.losses, run.losses);
    let ck = t.checkpoint(native.env, 20).unwrap();
    only_lora_moved(&before, &ck.params);
}
