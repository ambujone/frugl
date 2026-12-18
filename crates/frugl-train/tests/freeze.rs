//! Training with frozen params, as LoRA trains: in the interpreter and in C,
//! frozen params keep their values bit for bit and have no optimizer state.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_interp::{round_values, to_bf16};
use frugl_ir::DType;
use frugl_train::{COptions, Run, RunOptions, Saved, SavedData, Trainer, Weights};
use std::path::Path;
use tools::{have_cc, have_metal};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

/// The tiny program with a rank-4 term added to the query, key and value
/// projection of each layer and every other param frozen, stored in bf16.
fn lora() -> Trainer {
    lora_with(Weights::Bf16)
}

/// As [`lora`], with the frozen params stored as `weights`.
fn lora_with(weights: Weights) -> Trainer {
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
    Trainer::with_weights(&m, &dir, None, weights).unwrap()
}

/// Asserts that `after` holds the frozen params of `before` bit for bit
/// and that the low-rank params moved.
fn only_lora_moved(before: &[Saved], after: &[Saved]) {
    assert_eq!(before.len(), after.len());
    for (a, b) in before.iter().zip(after) {
        assert_eq!(a.name, b.name);
        let same = (a.data.to_f32().iter())
            .zip(b.data.to_f32().iter())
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

/// Frozen params are stored in bf16 by default, which halves their memory.
/// A run from f32 values that bf16 cannot hold rounds each one to nearest
/// even, and then trains the same bits in the interpreter and in C, with
/// or without recomputation.
#[test]
fn frozen_params_are_stored_in_bf16() {
    let wide = lora_with(Weights::F32);
    let mut t = lora();
    let frozen = |name: &str| !name.starts_with("lora_");
    for (p, q) in t.step.params.iter().zip(&wide.step.params) {
        let want = if frozen(&p.name) {
            DType::BF16
        } else {
            DType::F32
        };
        assert_eq!(p.ty.dtype, want, "{}", p.name);
        assert_eq!(q.ty.dtype, DType::F32, "{}", q.name);
    }
    // The plan holds the frozen params in half the bytes, and nothing else
    // changes size.
    let frozen_bytes: u64 = (t.fwd.params.iter())
        .filter(|p| frozen(&p.name))
        .map(|p| p.ty.elems() as u64 * 2)
        .sum();
    let narrow = frugl_plan::fit(&t.step, None, Default::default()).unwrap();
    let f32s = frugl_plan::fit(&wide.step, None, Default::default()).unwrap();
    let (a, b) = (narrow.report(), f32s.report());
    assert_eq!(a.params_bytes + frozen_bytes, b.params_bytes);
    assert_eq!(a.states_bytes, b.states_bytes);
    assert_eq!(a.transient_bytes(), b.transient_bytes());
    assert!(a.total_bytes() < b.total_bytes());

    // f32 values with low bits that bf16 drops.
    let start = wide.start_env::<f32>(RunOptions::new(0, 3)).unwrap();
    let params = wide.checkpoint(start, 0).unwrap().params;
    let from = || RunOptions {
        from: Some(params.clone()),
        ..RunOptions::new(10, 3)
    };
    let run = t.run::<f32>(from(), |_| {}).unwrap();
    let rounded = |s: &Saved| match &s.data {
        SavedData::F32(v) if frozen(&s.name) => (v.iter())
            .map(|&x| f32::from_bits((to_bf16(x) as u32) << 16))
            .collect(),
        d => d.to_f32().into_owned(),
    };
    let ck = t.checkpoint(run.env.clone(), 10).unwrap();
    let mut changed = 0;
    for (before, after) in params.iter().zip(&ck.params) {
        if frozen(&before.name) {
            changed += (rounded(before) != *before.data.to_f32()) as usize;
            assert_eq!(rounded(before), *after.data.to_f32(), "{}", before.name);
        }
    }
    assert!(changed > 0);
    let same = |a: &Run<f32>, b: &Run<f32>| {
        assert_eq!(a.losses, b.losses);
        assert_eq!(a.env.params, b.env.params);
        assert_eq!(a.env.states, b.env.states);
    };
    let mut fitted = lora();
    let plain = fitted.fit(None).unwrap().total_bytes();
    let f = fitted.fit(Some(plain - 1)).unwrap();
    assert!(!f.recompute.is_empty());
    same(&run, &fitted.run::<f32>(from(), |_| {}).unwrap());

    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    t.fit(None).unwrap();
    for t in [&t, &fitted] {
        let c = t.build_c(&opts).unwrap();
        same(&run, &t.run_c(&c, from(), |_| {}).unwrap());
    }
}

/// Frozen params stored in f16, as a GPU with tensor cores multiplies by
/// them: every frozen param is rounded to f16, and a run gives the bits of
/// a run with the frozen params in f32 that starts from those values, in
/// the interpreter and in C, and is close to them on the GPU.
#[test]
fn f16_frozen_params_train_as_their_values() {
    let wide = lora_with(Weights::F32);
    let start = wide.start_env::<f32>(RunOptions::new(0, 3)).unwrap();
    let params = wide.checkpoint(start, 0).unwrap().params;
    let from = |params: &[Saved]| RunOptions {
        from: Some(params.to_vec()),
        ..RunOptions::new(10, 3)
    };
    let t = lora_with(Weights::F16);
    let frozen = |name: &str| !name.starts_with("lora_");
    for p in &t.step.params {
        let want = if frozen(&p.name) {
            DType::F16
        } else {
            DType::F32
        };
        assert_eq!(p.ty.dtype, want, "{}", p.name);
    }
    // The frozen params as the step holds them.
    let held: Vec<Saved> = (params.iter())
        .map(|s| match frozen(&s.name) {
            true => Saved {
                data: SavedData::F32(round_values(DType::F16, s.data.to_f32().into_owned())),
                ..s.clone()
            },
            false => s.clone(),
        })
        .collect();
    assert_ne!(held, params);
    let ref_run = wide.run::<f32>(from(&held), |_| {}).unwrap();
    let run = t.run::<f32>(from(&params), |_| {}).unwrap();
    assert_eq!(run.losses, ref_run.losses);
    assert!(run.losses.last() < run.losses.first(), "{:?}", run.losses);
    let ck = t.checkpoint(run.env.clone(), 10).unwrap();
    assert_eq!(ck.params, wide.checkpoint(ref_run.env, 10).unwrap().params);
    only_lora_moved(&held, &ck.params);

    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let native = t.run_c(&c, from(&params), |_| {}).unwrap();
    assert_eq!(native.losses, run.losses);
    assert_eq!(native.env.params, run.env.params);
    if !have_metal() {
        eprintln!("Metal part skipped, no Metal device");
        return;
    }
    let gpu = t.build_metal(&COptions::default()).unwrap();
    let gpu = t.run_c(&gpu, from(&params), |_| {}).unwrap();
    for (a, b) in gpu.losses.iter().zip(&run.losses) {
        assert!((a - b).abs() < 1e-4 * b.abs(), "Metal {a}, interpreter {b}");
    }
}

/// Frozen params stored in q8 or q4, as QLoRA stores them: the weights of
/// matmuls and the token embedding are quantized, the forward pass reads
/// them as their codes give them and the backward pass computes the
/// gradient of each matmul's input with the same values. So a run gives
/// the bits of a run with the frozen params in f32 that start from those
/// values, in the interpreter, in C and close to them on the GPU.
#[test]
fn quantized_frozen_params_train_as_their_values() {
    let wide = lora_with(Weights::F32);
    let start = wide.start_env::<f32>(RunOptions::new(0, 3)).unwrap();
    let params = wide.checkpoint(start, 0).unwrap().params;
    let from = |params: &[Saved]| RunOptions {
        from: Some(params.to_vec()),
        ..RunOptions::new(10, 3)
    };
    let want = wide.run::<f32>(from(&params), |_| {}).unwrap();
    for weights in [Weights::Q8, Weights::Q4] {
        let t = lora_with(weights);
        let d = weights.dtype();
        let dtype = |name: &str| {
            t.step
                .params
                .iter()
                .find(|p| p.name == name)
                .unwrap()
                .ty
                .dtype
        };
        for name in ["wte", "qkv_w", "attn_w", "fc_w", "proj_w"] {
            assert_eq!(dtype(name), d, "{name}");
        }
        for name in ["wpe", "ln1_w", "qkv_b", "lnf_b"] {
            assert_eq!(dtype(name), DType::BF16, "{name}");
        }
        for name in ["lora_down", "lora_up"] {
            assert_eq!(dtype(name), DType::F32, "{name}");
        }
        // The frozen params as the step holds them.
        let held: Vec<Saved> = (params.iter())
            .map(|s| Saved {
                data: SavedData::F32(round_values(dtype(&s.name), s.data.to_f32().into_owned())),
                ..s.clone()
            })
            .collect();
        let ref_run = wide.run::<f32>(from(&held), |_| {}).unwrap();
        let run = t.run::<f32>(from(&params), |_| {}).unwrap();
        assert_eq!(run.losses, ref_run.losses, "{d}");
        assert_ne!(run.losses, want.losses, "{d}");
        assert!(
            run.losses.last() < run.losses.first(),
            "{d} {:?}",
            run.losses
        );
        let ck = t.checkpoint(run.env.clone(), 10).unwrap();
        let ref_ck = wide.checkpoint(ref_run.env, 10).unwrap();
        assert_eq!(ck.params, ref_ck.params, "{d}");
        only_lora_moved(&held, &ck.params);

        if !have_cc() {
            eprintln!("C part skipped, no `cc` found");
            continue;
        }
        let opts = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = t.build_c(&opts).unwrap();
        let native = t.run_c(&c, from(&params), |_| {}).unwrap();
        assert_eq!(native.losses, run.losses, "{d}");
        assert_eq!(native.env.params, run.env.params, "{d}");
        if !have_metal() {
            eprintln!("Metal part skipped, no Metal device");
            continue;
        }
        let gpu = t.build_metal(&COptions::default()).unwrap();
        let gpu = t.run_c(&gpu, from(&params), |_| {}).unwrap();
        for (a, b) in gpu.losses.iter().zip(&run.losses) {
            assert!(
                (a - b).abs() < 1e-4 * b.abs(),
                "{d}: Metal {a}, interpreter {b}"
            );
        }
    }
}
