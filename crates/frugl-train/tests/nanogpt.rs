//! examples/nanogpt against nanoGPT.
//!
//! `nanogpt_reference.py` next to this file trains nanoGPT's own model at a
//! small size from the same weights on the same batch and prints the losses
//! below. They cover the exact GELU, the tied head, the param groups, the
//! clipping and the learning rate schedule.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{Batch, COptions, RunOptions, Saved, Trainer};
use tools::{have_cc, largest};

const NANOGPT: &str = include_str!("../../../examples/nanogpt/nanogpt.frugl");

/// How close the losses are in f64. The formula of the GELU leaves about
/// 6e-10 and its tanh form is off by 2.5e-8.
const TOLERANCE: f64 = 5e-9;

/// The losses of the 12 steps.
const LOSSES: [f64; 12] = [
    4.185994893861374,
    4.174256570698163,
    4.152078116947399,
    4.121733129045727,
    4.084393753321446,
    4.0490332050354825,
    4.016133430426933,
    3.988005196171032,
    3.9659429757290967,
    3.950039972103885,
    3.9399677069656294,
    3.9348820706479537,
];

/// The example at the size of the reference, with `change` made to it.
fn small(change: [&str; 2]) -> Trainer {
    let mut src = NANOGPT.to_string();
    for [from, to] in [
        ["C = 128;", "C = 16;"],
        ["L = 4;", "L = 2;"],
        ["HEADS = 4;", "HEADS = 2;"],
        ["B = 12;", "B = 2;"],
        ["T = 64;", "T = 8;"],
        ["STEPS = 2000;", "STEPS = 12;"],
        ["WARMUP = 100;", "WARMUP = 3;"],
        ["lr = 1e-3, min_lr", "lr = 1e-2, min_lr"],
        ["clip_grad_norm 1.0;", "clip_grad_norm 0.1;"],
        change,
    ] {
        assert!(src.contains(from), "{from}");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "nanogpt.frugl", &src)));
    let text = "abcdefghijklmnopqrstuvwxyz";
    Trainer::from_texts(&m, &[text, text]).unwrap()
}

/// The weights and the batch of the reference.
fn start(t: &Trainer) -> (Vec<Saved>, Batch) {
    let weights = (t.fwd.params.iter().enumerate())
        .map(|(k, p)| Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: (0..p.ty.shape.iter().product())
                .map(|i: usize| ((i * 37 + k * 11) % 101) as f32 / 256.0 - 50.0 / 256.0)
                .collect(),
        })
        .collect();
    let tokens = |a: usize, b: usize| (0..16).map(|i| ((i * a + b) % 65) as f64).collect();
    let batch = Batch {
        idx: tokens(7, 3),
        tgt: tokens(5, 1),
        mask: None,
        adv: None,
    };
    (weights, batch)
}

/// The largest difference between `losses` and those of nanoGPT.
fn error(losses: &[f64]) -> f64 {
    assert_eq!(losses.len(), LOSSES.len());
    let pairs = losses.iter().zip(LOSSES);
    largest(pairs.map(|(a, b)| (a - b).abs()))
}

#[test]
fn trains_like_nanogpt() {
    let t = small(["", ""]);
    let (weights, batch) = start(&t);
    let options = || RunOptions {
        from: Some(weights.clone()),
        batch: Some(&batch),
        ..RunOptions::new(LOSSES.len() as u64, 0)
    };
    let wide = error(&t.run::<f64>(options(), |_| {}).unwrap().losses);
    println!("off by {wide:e} in f64");
    assert!(wide < TOLERANCE, "f64: {wide}");
    if have_cc() {
        let c = t.build_c(&COptions::default()).unwrap();
        let native = error(&t.run_c(&c, options(), |_| {}).unwrap().losses);
        println!("off by {native:e} in C");
        assert!(native < 2e-5, "C: {native}");
    }
}

/// A program with one thing not as in nanoGPT ends elsewhere, so the test
/// above can fail.
#[test]
fn a_change_shows_in_the_losses() {
    for change in [
        [" with wd = 0 for ln*", ""],
        ["  clip_grad_norm 0.1;\n", ""],
        ["t - 1.0 - WARMUP", "t - WARMUP"],
        ["b2: f32 = 0.99,", "b2: f32 = 0.999,"],
        ["fn gelu", "fn other"],
    ] {
        let t = small(change);
        let (weights, batch) = start(&t);
        let options = RunOptions {
            from: Some(weights),
            batch: Some(&batch),
            ..RunOptions::new(LOSSES.len() as u64, 0)
        };
        let e = error(&t.run::<f64>(options, |_| {}).unwrap().losses);
        println!("off by {e:e} with {change:?}");
        assert!(e > TOLERANCE, "{change:?}: {e}");
    }
}
