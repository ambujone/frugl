//! examples/cifar against the same model in PyTorch.
//!
//! `cifar_reference.py` next to this file trains the model of
//! examples/cifar/reference.py at a small size from the same weights on the
//! same batch and prints the losses below.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_sched::Target;
use frugl_train::{Batch, COptions, RunOptions, Saved, Trainer};
use tools::{have_cc, largest};

const CIFAR: &str = include_str!("../../../examples/cifar/cifar.frugl");

/// The letters and the tokens of a line, with photos of 8 x 8.
const PIXELS: usize = 3 * 8 * 8;
const T: usize = PIXELS + 5;

/// How close the losses are in f64.
const TOLERANCE: f64 = 1e-10;

/// The losses of the 8 steps.
const LOSSES: [f64; 8] = [
    2.472494934450692,
    2.4626737908084744,
    2.442768029811956,
    2.4140352930081024,
    2.3877380656395486,
    2.366683989898793,
    2.352628762202303,
    2.3456246881481078,
];

/// The example at the size of the reference, with `change` made to it.
fn small(change: [&str; 2]) -> Trainer {
    let mut src = CIFAR.to_string();
    for [from, to] in [
        ["B = 64;", "B = 2;"],
        ["S = 32;", "S = 8;"],
        ["C1 = 32;", "C1 = 4;"],
        ["C2 = 32;", "C2 = 5;"],
        ["C3 = 64;", "C3 = 6;"],
        ["H = 128;", "H = 7;"],
        ["STEPS = 3000;", "STEPS = 8;"],
        ["WARMUP = 200;", "WARMUP = 3;"],
        ["lr = 2e-3,", "lr = 1e-2,"],
        change,
    ] {
        assert!(src.contains(from), "{from}");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "cifar.frugl", &src)));
    // All letters and numbers, so that every token is the one in the example.
    let text: String = (0..10)
        .map(|k| format!("ABCDEFGHIJKLMNOP > {k}\n"))
        .collect();
    Trainer::from_texts(&m, &[&text, &text]).unwrap()
}

/// The losses of [`small`] with `change`, from the weights and on the batch
/// of the reference: in f64 and, if `native`, in C.
fn error(change: [&str; 2], native: bool) -> f64 {
    let t = small(change);
    let weights = (t.fwd.params.iter().enumerate())
        .map(|(k, p)| Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: (0..p.ty.shape.iter().product())
                .map(|i: usize| (((i * i * 7 + i * 37 + k * 11) % 101) as f32 - 50.0) / 256.0)
                .collect(),
        })
        .collect();
    let mut batch = Batch {
        idx: vec![0.0; 2 * T],
        tgt: vec![0.0; 2 * T],
        mask: Some(vec![0.0; 2 * T]),
        adv: None,
    };
    for (row, kind) in [6, 3].into_iter().enumerate() {
        for i in 0..PIXELS {
            let n = row * PIXELS + i;
            let letter = (n * n * 5 + n * 7 + 3) % 23 % 16;
            batch.idx[row * T + i] = (13 + letter) as f64;
        }
        // The number after ` > ` and the line break after it.
        let at = row * T + PIXELS + 2;
        batch.tgt[at] = (2 + kind) as f64;
        batch.mask.as_mut().unwrap()[at..at + 2].fill(1.0);
    }
    let options = RunOptions {
        from: Some(weights),
        batch: Some(&batch),
        ..RunOptions::new(LOSSES.len() as u64, 0)
    };
    let losses = if native {
        let c = t.build_c(&COptions::default()).unwrap();
        t.run_c(&c, options, |_| {}).unwrap().losses
    } else {
        t.run::<f64>(options, |_| {}).unwrap().losses
    };
    assert_eq!(losses.len(), LOSSES.len());
    largest(losses.iter().zip(LOSSES).map(|(a, b)| (a - b).abs()))
}

#[test]
fn trains_like_pytorch() {
    let wide = error(["", ""], false);
    println!("off by {wide:e} in f64");
    assert!(wide < TOLERANCE, "f64: {wide}");
    if have_cc() {
        let native = error(["", ""], true);
        println!("off by {native:e} in C");
        assert!(native < 1e-5, "C: {native}");
    }
}

/// A program with one thing not as in PyTorch ends elsewhere, so the test
/// above can fail.
#[test]
fn a_change_shows_in_the_losses() {
    for change in [
        ["keep) + 1e-5", "keep) + 1e-6"],
        ["t - 1.0", "t"],
        ["wd = 0.05", "wd = 0.0"],
        ["b2: f32 = 0.999", "b2: f32 = 0.99"],
        ["/ 7.5 - 1.0", "/ 7.5"],
        [
            "cnn(m, reshape(x, B, 3, S, S)),",
            "cnn(m, reshape(x, B, 3, S, S)) * 1.01,",
        ],
    ] {
        let e = error(change, false);
        println!("off by {e:e} with {change:?}");
        assert!(e > 1e-7, "{change:?}: {e}");
    }
}

/// Evaluation runs in the arena of the step. The logits of this model take
/// more memory than its smallest step, so evaluation that writes no text
/// does not compute them whole and the run keeps to the budget of the step.
#[test]
fn evaluation_keeps_to_the_budget_of_the_step() {
    let mut t = small(["", ""]);
    t.write_no_text();
    let Err(frugl_plan::FitError::TooBig { best, .. }) = t.fit_for(Some(1), Target::Cpu) else {
        panic!("a step fits in one byte");
    };
    let budget = best.total_bytes();
    let fit = t.fit_for(Some(budget), Target::Cpu).unwrap();
    let whole = frugl_plan::prepare(&t.fwd, Target::Cpu).unwrap().2.layout;
    assert!(whole.transient_bytes > fit.plan.layout.transient_bytes);
    let run = t.plan_run(&fit, None, true).unwrap();
    assert_eq!(run.total_bytes(), budget);
    if have_cc() {
        // 64 bytes are the header of the arena.
        let c = t.build_c(&COptions::default()).unwrap();
        assert!(c.arena_bytes as u64 <= budget + 64, "{}", c.arena_bytes);
    }
}
