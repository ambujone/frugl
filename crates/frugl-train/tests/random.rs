//! Random numbers, `stop_gradient`, the step number in the loss, a schedule
//! in the train block and a function with two values, at toy size on the
//! rhymes of examples/tiny.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{COptions, RunOptions, Trainer};
use std::path::Path;
use tools::have_cc;

const SRC: &str = r#"
const V = 30;  const C = 16;  const B = 4;  const T = 8;

model M {
  param emb: f32[V, C] = normal(0.1);
  param out: f32[V, C] = normal(0.1);
}

fn halves(x: f32[B, T, C]) -> f32[B, T, C / 2], f32[B, T, C / 2] {
  return x[:, :, 0:C / 2], x[:, :, C / 2:C];
}

fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
  let lo, hi = halves(m.emb[idx] + 0.1 * randn(B, T, C));
  let h = concat(tanh(lo), hi * where(rand(B, T, 1) < 0.9, 1.0, 0.0), axis = -1);
  return h @ m.out.T;
}

fn total(m: M, idx: i32[B, T], tgt: i32[B, T], now: f32) -> f32 {
  let logits = forward(m, idx);
  let held = mean(stop_gradient(logits) * logits);
  return mean(cross_entropy(logits, tgt)) + min(now / 20.0, 1.0) * 0.01 * held;
}

train t {
  model     M;
  data      train = tokens("rhymes.txt", B, T),
            val   = tokens("rhymes_val.txt", B, T);
  loss      total(model, batch.idx, batch.tgt, batch.step);
  optimizer AdamW(lr = 1e-2 * min(batch.step / 10.0, 1.0));
  steps     40;
  eval      every 20 on val batches 2;
}
"#;

fn trainer() -> Trainer {
    trainer_of(SRC)
}

fn trainer_of(src: &str) -> Trainer {
    let m = frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t.frugl", src)));
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    Trainer::new(&m, &dir, None).unwrap()
}

/// The loss falls, and the seed of the run picks the random numbers.
#[test]
fn the_loss_falls_and_the_seed_picks_the_numbers() {
    let t = trainer();
    let a = t.run::<f32>(RunOptions::new(40, 1), |_| {}).unwrap();
    let b = t.run::<f32>(RunOptions::new(40, 1), |_| {}).unwrap();
    let c = t.run::<f32>(RunOptions::new(40, 2), |_| {}).unwrap();
    assert_eq!(a.losses, b.losses);
    assert_ne!(a.losses, c.losses);
    let first = a.losses[0];
    let last = a.losses[30..].iter().sum::<f64>() / 10.0;
    assert!(last < first - 0.1, "{first} then {last}");
}

/// A run that stops and goes on draws the numbers of one that never
/// stopped: they follow the number of the step.
#[test]
fn a_resumed_run_draws_the_same_numbers() {
    let t = trainer();
    let whole = t.run::<f32>(RunOptions::new(30, 5), |_| {}).unwrap();
    let first = t.run::<f32>(RunOptions::new(20, 5), |_| {}).unwrap();
    let o = RunOptions {
        resume: Some(t.checkpoint(first.env, 20).unwrap()),
        ..RunOptions::new(10, 5)
    };
    let rest = t.run::<f32>(o, |_| {}).unwrap();
    assert_eq!(rest.losses[..], whole.losses[20..]);
    assert_eq!(rest.env.params, whole.env.params);
    assert_eq!(rest.env.states, whole.env.states);
}

/// A loop over two layers draws the numbers of the two layers written out.
#[test]
fn a_loop_draws_what_the_layers_written_out_draw() {
    let one = "  let lo, hi = halves(m.emb[idx] + 0.1 * randn(B, T, C));";
    let looped = "  var e = m.emb[idx];\n  for l in 0..2 {\n    e = e + 0.1 * randn(B, T, C);\n  }\n  \
                  let lo, hi = halves(e);";
    let written = "  var e = m.emb[idx];\n  e = e + 0.1 * randn(B, T, C);\n  \
                   e = e + 0.1 * randn(B, T, C);\n  let lo, hi = halves(e);";
    assert!(SRC.contains(one));
    let losses = |body: &str| {
        let t = trainer_of(&SRC.replace(one, body));
        t.run::<f32>(RunOptions::new(5, 1), |_| {}).unwrap().losses
    };
    assert_eq!(losses(looped), losses(written));
}

/// With the portable GEMM the C step computes exactly what the f32
/// interpreter does, the evaluations included.
#[test]
fn c_matches_the_interpreter_exactly() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = trainer();
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let interp = t
        .run::<f32>(RunOptions::new(40, 3), |l| want.push(l.clone()))
        .unwrap();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let native = t
        .run_c(&c, RunOptions::new(40, 3), |l| got.push(l.clone()))
        .unwrap();
    assert_eq!(got, want);
    assert!(got.iter().any(|l| l.val.is_some()));
    assert_eq!(native.env.params, interp.env.params);
    assert_eq!(native.env.states, interp.env.states);
}

/// A param group that sets another value follows the schedule of the
/// learning rate, which has no default.
#[test]
fn a_group_follows_the_schedule() {
    let lr = "AdamW(lr = 1e-2 * min(batch.step / 10.0, 1.0));";
    let src = SRC.replace(lr, &lr.replace(");", ", wd = 0.1) with wd = 0.0 for out;"));
    assert_ne!(src, SRC);
    let grouped = trainer_of(&src).run::<f32>(RunOptions::new(10, 1), |_| {});
    let one = trainer()
        .run::<f32>(RunOptions::new(10, 1), |_| {})
        .unwrap();
    let grouped = grouped.unwrap();
    // `emb` decays, so the losses part after the first update.
    assert_eq!(grouped.losses[0], one.losses[0]);
    assert_ne!(grouped.losses, one.losses);
}
