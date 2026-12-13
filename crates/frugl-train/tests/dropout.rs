//! Training the tiny example with dropout.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_interp::Float;
use frugl_train::{Batch, COptions, Log, RunOptions, Sampling, Trainer};
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// One layer, 16 channels and small batches, so that runs stay fast in
/// debug builds.
const SIZES: [(&str, &str); 4] = [
    ("const C = 32;", "const C = 16;"),
    ("const L = 2; ", "const L = 1; "),
    ("const B = 8; ", "const B = 4; "),
    ("const T = 16;", "const T = 8;"),
];

/// Dropout where GPT-2 has it: on the embeddings, on the attention
/// weights and on what each block adds to the residual stream.
const DROPOUT: [(&str, &str); 4] = [
    (
        "var x = m.wte[idx] + m.wpe[0:T];",
        "var x = dropout(m.wte[idx] + m.wpe[0:T], 0.1);",
    ),
    (
        "let p = softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1);",
        "let p = dropout(softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1), 0.1);",
    ),
    (
        "m.attn_w[l], m.attn_b[l]);",
        "m.attn_w[l], m.attn_b[l]).dropout(0.1);",
    ),
    (
        "m.proj_w[l], m.proj_b[l]);",
        "m.proj_w[l], m.proj_b[l]).dropout(0.1);",
    ),
];

/// A learning rate of 0, so the params stay as they start, and an
/// evaluation every 2 steps.
const FROZEN: [(&str, &str); 2] = [
    ("AdamW(lr = 3e-3, wd = 0.1);", "AdamW(lr = 0.0, wd = 0.1);"),
    ("eval      every 50", "eval      every 2"),
];

/// The small tiny example with `edits` and with dropout if `dropout`.
fn trainer(dropout: bool, edits: &[(&str, &str)]) -> Trainer {
    let mut src = TINY.to_string();
    let dropout = if dropout { &DROPOUT[..] } else { &[] };
    for &(from, to) in SIZES.iter().chain(dropout).chain(edits) {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", &src)));
    Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap()
}

fn logs<F: Float>(t: &Trainer, o: &RunOptions) -> Vec<Log> {
    let mut logs = Vec::new();
    t.run::<F>(o.clone(), |l| logs.push(l.clone())).unwrap();
    logs
}

fn bits<F: Float>(v: &[F]) -> Vec<u64> {
    v.iter().map(|x| x.to_f64().to_bits()).collect()
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

/// A batch of the tiny example's shape.
fn batch() -> Batch {
    let tokens: Vec<f64> = (0..33).map(|i| (i * 7 % 30) as f64).collect();
    Batch {
        idx: tokens[..32].to_vec(),
        tgt: tokens[1..].to_vec(),
        mask: None,
        adv: None,
    }
}

fn sampling(temperature: f64) -> Sampling {
    Sampling {
        prompt: "mary ".into(),
        tokens: 24,
        temperature,
        seed: 5,
    }
}

/// The forward model of a program with dropout is the model without it:
/// on the same params it gives the same loss, logits and text, bit for
/// bit, with the KV cache and with the whole forward graph.
#[test]
fn the_forward_model_has_no_dropout() {
    let (plain, drop) = (trainer(false, &[]), trainer(true, &[]));
    let env = drop.run::<f32>(RunOptions::new(30, 0), |_| {}).unwrap().env;
    let (loss, logits) = drop.forward(&env, &batch()).unwrap();
    let (want_loss, want) = plain.forward(&env, &batch()).unwrap();
    assert_eq!(loss.to_bits(), want_loss.to_bits());
    assert_eq!(bits(&logits), bits(&want));

    let off = |mut t: Trainer| {
        t.kv = Err("turned off".into());
        t
    };
    assert!(drop.kv.is_ok());
    let (plain, full) = (off(plain), off(trainer(true, &[])));
    for s in [sampling(0.0), sampling(0.8)] {
        let want = plain.sample(&env, &s).unwrap();
        assert_eq!(drop.sample(&env, &s).unwrap(), want);
        assert_eq!(full.sample(&env, &s).unwrap(), want);
    }
}

/// With a learning rate of 0 the params never change, so a run with
/// dropout must report the evaluation losses of the run without it, while
/// its training losses differ at every step. The compiled step agrees.
#[test]
fn evaluation_runs_without_dropout() {
    let (plain, drop) = (trainer(false, &FROZEN), trainer(true, &FROZEN));
    let o = RunOptions::new(4, 3);
    let (want, got) = (logs::<f32>(&plain, &o), logs::<f32>(&drop, &o));
    let vals = |l: &[Log]| l.iter().map(|l| l.val).collect::<Vec<_>>();
    assert_eq!(vals(&got), vals(&want));
    assert_eq!(vals(&got).iter().flatten().count(), 2);
    for (g, w) in got.iter().zip(&want) {
        assert_ne!(g.loss, w.loss, "step {}", g.step);
    }

    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let c = drop.build_c(&portable()).unwrap();
    let mut native = Vec::new();
    drop.run_c(&c, o.clone(), |l| native.push(l.clone()))
        .unwrap();
    assert_eq!(native, got);
}

/// With the portable GEMM the C step drops the elements the interpreter
/// drops: every loss, evaluation and trained value is equal, and so are
/// the logits and the text of the forward model.
#[test]
fn c_step_with_dropout_matches_the_interpreter_exactly() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = trainer(true, &[]);
    let o = RunOptions::new(50, 2);
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let interp = t.run::<f32>(o.clone(), |l| want.push(l.clone())).unwrap();
    let c = t.build_c(&portable()).unwrap();
    let native = t.run_c(&c, o.clone(), |l| got.push(l.clone())).unwrap();
    assert_eq!(got, want);
    assert!(got.iter().any(|l| l.val.is_some()));
    assert_eq!(native.env.params, interp.env.params);
    assert_eq!(native.env.states, interp.env.states);

    let (loss, logits) = t.forward(&interp.env, &batch()).unwrap();
    let (c_loss, c_logits) = t.forward_c(&c, &interp.env, &batch()).unwrap();
    assert_eq!(c_loss.to_bits(), loss.to_bits());
    assert_eq!(bits(&c_logits), bits(&logits));
    let s = sampling(0.8);
    assert_eq!(
        t.sample_c(&c, &interp.env, &s).unwrap(),
        t.sample(&interp.env, &s).unwrap()
    );

    // The seed reaches the compiled masks too.
    let ck = t.checkpoint(interp.env, 50).unwrap();
    let b = batch();
    for seed in [1, 2] {
        let o = RunOptions {
            resume: Some(ck.clone()),
            batch: Some(&b),
            ..RunOptions::new(3, seed)
        };
        let want = t.run::<f32>(o.clone(), |_| {}).unwrap().losses;
        assert_eq!(t.run_c(&c, o.clone(), |_| {}).unwrap().losses, want);
    }
}

/// From the same params and on the same batch, the seed of a run changes
/// its losses only through the dropout masks.
#[test]
fn the_seed_changes_the_masks() {
    let b = batch();
    let losses = |t: &Trainer, seed| {
        let start = t.run::<f32>(RunOptions::new(0, 0), |_| {}).unwrap();
        let ck = t.checkpoint(start.env, 0).unwrap();
        let o = RunOptions {
            resume: Some(ck.clone()),
            batch: Some(&b),
            ..RunOptions::new(3, seed)
        };
        t.run::<f32>(o.clone(), |_| {}).unwrap().losses
    };
    let (plain, drop) = (trainer(false, &[]), trainer(true, &[]));
    assert_eq!(losses(&plain, 1), losses(&plain, 2));
    let a = losses(&drop, 1);
    assert_eq!(a, losses(&drop, 1));
    assert_ne!(a, losses(&drop, 2));
    // Only the low 24 bits of the seed count.
    assert_eq!(a, losses(&drop, (1 << 24) + 1));
}

/// The model still learns with dropout: after 200 steps the training loss
/// and the loss on the held-out rhymes are well below a uniform guess,
/// ln(30).
#[test]
fn loss_falls_with_dropout() {
    let t = trainer(true, &[]);
    let mut vals = Vec::new();
    let run = t
        .run::<f64>(RunOptions::new(200, 0), |l| vals.extend(l.val))
        .unwrap();
    let uniform = 30f64.ln();
    let last = run.losses[180..].iter().sum::<f64>() / 20.0;
    let val = *vals.last().unwrap();
    assert!((run.losses[0] - uniform).abs() < 0.1, "{}", run.losses[0]);
    assert!(last < uniform - MARGIN, "train loss {last}");
    assert!(val < uniform - MARGIN, "val loss {val}");
}

/// How far below a uniform guess the losses must end. With seed 0 the
/// training loss (mean of the last 20 steps) ends 0.72 below and the loss
/// on the held-out rhymes 0.64 below.
const MARGIN: f64 = 0.5;
