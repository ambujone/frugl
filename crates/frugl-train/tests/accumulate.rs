//! Gradient accumulation on the tiny example: several small batches for
//! each optimizer step train like one large batch, also when different
//! numbers of targets count in them.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_autodiff::{ACCUM, LOSS_SUM};
use frugl_interp::Float;
use frugl_ir::DType;
use frugl_plan::{Allow, FitError};
use frugl_train::{Batch, COptions, Log, Run, RunOptions, Session, Trainer};
use tools::{have_cc, largest};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// One layer, 16 channels and a short context, so that runs stay fast in
/// debug builds.
const SIZES: [(&str, &str); 3] = [
    ("const C = 32;", "const C = 16;"),
    ("const L = 2; ", "const L = 1; "),
    ("const T = 16;", "const T = 8;"),
];
const STEPS: &str = "  steps     200;";

/// The small tiny example with batches of `b` rows and the train clauses
/// `grads`, and with `edits`.
fn trainer(b: usize, grads: &str, edits: &[(&str, &str)]) -> Trainer {
    try_trainer(b, grads, edits).unwrap()
}

fn try_trainer(b: usize, grads: &str, edits: &[(&str, &str)]) -> Result<Trainer, String> {
    let batch = format!("const B = {b}; ");
    let clauses = format!("  {grads}\n{STEPS}");
    let own = [("const B = 8; ", batch.as_str()), (STEPS, clauses.as_str())];
    let mut src = TINY.to_string();
    for &(from, to) in SIZES.iter().chain(&own).chain(edits) {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", &src)));
    Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL])
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

fn interp<F: Float>(t: &Trainer, o: &RunOptions) -> (Vec<Log>, Run<F>) {
    let mut logs = Vec::new();
    let run = t.run::<F>(o.clone(), |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

/// The largest difference between the losses of two runs and between
/// their params.
fn gap<F: Float, G: Float>(a: &Run<F>, b: &Run<G>) -> [f64; 2] {
    let max = |x: &[f64], y: &[f64]| {
        assert_eq!(x.len(), y.len());
        let d = x.iter().zip(y).map(|(x, y)| (x - y).abs());
        largest(d)
    };
    let (pa, pb): (Vec<f64>, Vec<f64>) = (
        (a.env.params.iter().flatten())
            .flat_map(|t| t.to_f64())
            .collect(),
        (b.env.params.iter().flatten())
            .flat_map(|t| t.to_f64())
            .collect(),
    );
    [max(&a.losses, &b.losses), max(&pa, &pb)]
}

/// 12 windows of the rhymes, the rows of one batch of 12 or of 4 batches
/// of 3.
fn rows() -> Batch {
    let t = trainer(12, "", &[]);
    let starts: Vec<usize> = (0..12).map(|r| 5 + 97 * r).collect();
    frugl_train::batch(t.sources[0].1.tokens().unwrap(), 8, &starts)
}

/// Four batches of 3 rows give the loss and, after 5 AdamW steps, the
/// params of one batch of the same 12 rows: to rounding in f64, and to f32
/// rounding in f32 and in C.
#[test]
fn small_batches_match_one_large_batch() {
    let (big, small) = (trainer(12, "", &[]), trainer(3, "accumulate 4;", &[]));
    let batch = rows();
    let o = RunOptions {
        batch: Some(&batch),
        ..RunOptions::new(5, 3)
    };
    let wide = gap(&interp::<f64>(&big, &o).1, &interp::<f64>(&small, &o).1);
    println!(
        "f64: losses differ by {:e}, params by {:e}",
        wide[0], wide[1]
    );
    assert!(wide[0] < 1e-13 && wide[1] < 1e-12, "{wide:?}");
    let reference = interp::<f32>(&big, &o).1;
    let narrow = gap(&reference, &interp::<f32>(&small, &o).1);
    println!(
        "f32: losses differ by {:e}, params by {:e}",
        narrow[0], narrow[1]
    );
    assert!(narrow[0] < 2e-6 && narrow[1] < 2e-4, "{narrow:?}");
    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let c = small.build_c(&COptions::default()).unwrap();
    let native = gap(&reference, &small.run_c(&c, o, |_| {}).unwrap());
    println!(
        "C: losses differ by {:e}, params by {:e}",
        native[0], native[1]
    );
    assert!(native[0] < 2e-6 && native[1] < 2e-4, "{native:?}");
}

const LOSS: &str = "mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));";
const EACH: &str = "cross_entropy(forward(model, batch.idx), batch.tgt, classes = V)";

/// The rows of [`rows`] with 1 to 8 targets that count in each, between 5 and
/// 21 in a batch of 3 rows.
fn uneven() -> Batch {
    let counted = [1, 2, 2, 8, 6, 7, 3, 1, 4, 5, 8, 8];
    let mask = (0..12 * 8).map(|i| f64::from(i % 8 < counted[i / 8]));
    Batch {
        mask: Some(mask.collect()),
        ..rows()
    }
}

/// With a loss that divides by the targets that count, 4 batches train like
/// one batch of all rows too, although different numbers of targets count in
/// them: every target weighs the same. So does the loss of the step. The
/// interpreter and C give the same bits.
#[test]
fn every_target_weighs_the_same() {
    for (loss, clipped) in [
        // A mask of the program itself: no spaces.
        (
            "sum(EACH * where(batch.tgt == 0, 0.0, batch.mask)) / sum(where(batch.tgt == 0, 0.0, batch.mask));",
            false,
        ),
        ("sum(EACH * batch.mask) / sum(batch.mask);", false),
        ("sum(EACH * batch.mask) / sum(batch.mask);", true),
        // A constant factor, a term with the same divisor and one without.
        (
            "0.5 * (sum(EACH * batch.mask) / sum(batch.mask)) - sum(EACH * batch.mask * 0.25) / sum(batch.mask) + 1.0;",
            false,
        ),
    ] {
        trains_like_one_batch(loss, clipped, &uneven());
    }
}

/// [`uneven`] with no target that counts in the second batch of 3 rows.
fn one_empty() -> Batch {
    let mut batch = uneven();
    batch.mask.as_mut().unwrap()[3 * 8..6 * 8].fill(0.0);
    batch
}

/// `max(sum(batch.mask), 1.0)` guards a batch in which no target counts. Such a
/// batch adds nothing to the step. If no batch has a target, the loss is 0, as
/// that of one large batch is.
#[test]
fn a_guarded_sum_weighs_like_the_sum() {
    for d in ["max(sum(batch.mask), 1.0)", "max(1.0, sum(batch.mask))"] {
        let loss = format!("sum(EACH * batch.mask) / {d};");
        for batch in [uneven(), one_empty()] {
            trains_like_one_batch(&loss, false, &batch);
        }
    }
    let mut none = uneven();
    none.mask.as_mut().unwrap().fill(0.0);
    let loss = "sum(EACH * batch.mask) / max(sum(batch.mask), 1.0);";
    let losses = trains_like_one_batch(loss, false, &none);
    assert_eq!(losses, [0.0; 5]);
}

/// A constant of at most one target that the divisor adds to the count is added
/// once, as in one large batch, however many batches there are.
#[test]
fn a_constant_added_to_the_count_is_added_once() {
    for (x, d) in [
        ("sum", "(sum(batch.mask) + 1e-8)"),
        ("sum", "(1.0 + sum(batch.mask))"),
        ("mean", "(mean(batch.mask) + 1e-8)"),
        // The constant is 0.6 of a target.
        ("sum", "(sum(batch.mask) / 2.0 / 3.0 + 0.1)"),
    ] {
        let loss = format!("{x}(EACH * batch.mask) / {d};");
        // The mean of the large batch is over 4 times as many tokens.
        let close = if x == "mean" { 1e-7 } else { 1e-13 };
        for batch in [uneven(), one_empty()] {
            trains_within(&loss, false, &batch, close);
        }
    }
    let mut none = uneven();
    none.mask.as_mut().unwrap().fill(0.0);
    let loss = "sum(EACH * batch.mask) / (sum(batch.mask) + 1e-8);";
    assert_eq!(trains_like_one_batch(loss, false, &none), [0.0; 5]);
}

/// The count may also divide inside the sum or be a factor `1 / D`.
#[test]
fn a_division_inside_the_sum_weighs_too() {
    for loss in [
        "sum(EACH * batch.mask / sum(batch.mask));",
        "sum(EACH * batch.mask) * (1.0 / sum(batch.mask));",
        "sum(EACH * (batch.mask / (sum(batch.mask) + 1e-8)));",
        "(1.0 / max(sum(batch.mask), 1.0)) * sum(sum(EACH * batch.mask, 1));",
        "sum(where(batch.tgt == 0, 0.0, EACH * batch.mask / sum(batch.mask)));",
    ] {
        trains_like_one_batch(loss, false, &uneven());
    }
}

/// `mean(X * batch.mask) / mean(batch.mask)` is the mean over the targets that
/// count too.
#[test]
fn the_mean_of_a_mask_weighs_like_the_sum() {
    let loss = "mean(EACH * batch.mask) / mean(batch.mask);";
    let losses = trains_like_one_batch(loss, false, &uneven());
    let sums = "sum(EACH * batch.mask) / sum(batch.mask);";
    let of_sums = trains_like_one_batch(sums, false, &uneven());
    let close = |(a, b): (&f64, &f64)| (a - b).abs() < 1e-13;
    assert!(losses.iter().zip(&of_sums).all(close));
}

/// Checks that 5 steps on 4 batches of 3 rows end at the losses and params of 5
/// steps on the same rows as one batch, in f64, and that C has the bits of the
/// interpreter. Returns the losses.
fn trains_like_one_batch(loss: &str, clipped: bool, batch: &Batch) -> Vec<f64> {
    trains_within(loss, clipped, batch, 1e-13)
}

/// The same with losses within `close` and params within 10 times that.
fn trains_within(loss: &str, clipped: bool, batch: &Batch, close: f64) -> Vec<f64> {
    let o = RunOptions {
        batch: Some(batch),
        ..RunOptions::new(5, 3)
    };
    let loss = loss.replace("EACH", EACH);
    let clip = if clipped { "clip_grad_norm 0.1;" } else { "" };
    let edits = [(LOSS, loss.as_str())];
    let four = format!("accumulate 4; {clip}");
    let (big, small) = (trainer(12, clip, &edits), trainer(3, &four, &edits));
    let run = interp::<f64>(&small, &o).1;
    let losses = run.losses.clone();
    let wide = gap(&interp::<f64>(&big, &o).1, &run);
    println!("losses differ by {:e}, params by {:e}", wide[0], wide[1]);
    assert!(
        wide[0] < close && wide[1] < 10.0 * close,
        "{loss}: {wide:?}"
    );
    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return losses;
    }
    let (logs, run) = interp::<f32>(&small, &o);
    let c = small.build_c(&portable()).unwrap();
    let mut native = Vec::new();
    let c_run = (small.run_c(&c, o.clone(), |l| native.push(l.clone()))).unwrap();
    assert_eq!(native, logs);
    assert_eq!(c_run.env.params, run.env.params);
    assert_eq!(c_run.env.states, run.env.states);
    losses
}

/// A term without a divisor is weighed by the targets of its batch like the
/// rest of the loss.
#[test]
fn a_term_without_a_divisor_is_weighed_too() {
    let loss = format!("sum({EACH} * batch.mask) / sum(batch.mask) + mean({EACH});");
    let edits = [(LOSS, loss.as_str())];
    let first = |t: &Trainer, batch: &Batch| {
        let o = RunOptions {
            batch: Some(batch),
            ..RunOptions::new(1, 3)
        };
        interp::<f64>(t, &o).1.losses[0]
    };
    let batch = uneven();
    let mask = batch.mask.as_ref().unwrap();
    let one = trainer(3, "", &edits);
    let (mut sum, mut plain, mut targets) = (0.0, 0.0, 0.0);
    for at in (0..12 * 8).step_by(3 * 8) {
        let part = at..at + 3 * 8;
        let d: f64 = mask[part.clone()].iter().sum();
        let l = first(
            &one,
            &Batch {
                idx: batch.idx[part.clone()].to_vec(),
                tgt: batch.tgt[part.clone()].to_vec(),
                mask: Some(mask[part].to_vec()),
                adv: None,
            },
        );
        (sum, plain, targets) = (sum + l * d, plain + l / 4.0, targets + d);
    }
    let l = first(&trainer(3, "accumulate 4;", &edits), &batch);
    assert!((l - sum / targets).abs() < 1e-13, "{l} {}", sum / targets);
    assert!((l - plain).abs() > 1e-4, "{l} {plain}");
}

/// Whether batches of `b` rows with `loss` are weighed by their targets.
fn weighs(b: usize, loss: &str, edits: &[(&str, &str)]) -> bool {
    let loss = loss.replace("EACH", EACH);
    let edits = [&[(LOSS, loss.as_str())], edits].concat();
    let t = trainer(b, "accumulate 4;", &edits);
    t.step.states.iter().any(|s| s.name == LOSS_SUM)
}

/// Every batch counts the same with a loss that does not divide by the
/// targets that count, as `mean`, with one that divides by those of each row
/// and with one whose terms divide by the sums of different masks. The loss
/// of the step is then the mean of those of its batches.
#[test]
fn other_losses_are_averaged_over_the_batches() {
    for b in [1, 3] {
        for loss in [
            "mean(sum(EACH * batch.mask, 1) / sum(batch.mask, 1));",
            // Numbers of the batch that the program scales itself.
            "mean(EACH * (batch.adv - sum(batch.adv * batch.mask) / sum(batch.mask)));",
            "mean(EACH * (batch.adv / max(batch.adv)));",
            "mean(EACH) * (sum(batch.adv * batch.mask) / sum(batch.mask));",
        ] {
            assert!(!weighs(b, loss, &[]), "{b}: {loss}");
        }
    }
    let weighs = |loss: &str| weighs(3, loss, &[]);
    assert!(weighs("sum(EACH * batch.mask) / sum(batch.mask);"));
    assert!(!weighs("mean(EACH);"));
    assert!(!weighs("sum(EACH * batch.mask) / (B * T);"));
    assert!(!weighs(
        "sum(EACH * batch.mask) / sum(batch.mask) + sum(EACH) / sum(where(batch.tgt == 0, 0.0, 1.0));"
    ));
    // Two masks that differ only in a constant.
    assert!(!weighs(
        "sum(EACH) / sum(where(batch.tgt == 1, 0.0, 1.0)) + sum(EACH) / sum(where(batch.tgt == 0, 0.0, 1.0));"
    ));
}

/// Rows may change their batch only if the loss has no number of the batch but
/// the count of its targets.
#[test]
fn only_a_sum_over_targets_lets_rows_change_their_batch() {
    let sums = |loss: &str| {
        let loss = loss.replace("EACH", EACH);
        let t = trainer(3, "accumulate 4;", &[(LOSS, loss.as_str())]);
        frugl_autodiff::sums_targets(&t.fwd, "loss")
    };
    for loss in [
        "sum(EACH * batch.adv) / sum(batch.mask);",
        "sum(EACH * batch.adv) / max(sum(batch.mask), 1.0);",
        "sum(EACH * batch.adv * batch.mask) / (sum(batch.mask) + 1e-3);",
        "mean(EACH * where(batch.adv > 0.0, batch.adv, 0.0));",
        "sum(EACH * batch.adv) / 100.0;",
    ] {
        assert!(sums(loss), "{loss}");
    }
    for loss in [
        "mean(EACH * (batch.adv / max(batch.adv)));",
        "mean(EACH * (batch.adv - sum(batch.adv * batch.mask) / sum(batch.mask)));",
        "sum(EACH * batch.adv) / sum(batch.mask) + 0.01 * mean(EACH);",
        "mean(EACH * batch.adv) * (sum(batch.adv * batch.mask) / sum(batch.mask));",
        "sum(EACH * batch.adv) / sum(batch.mask) * max(batch.adv);",
        "mean(sum(EACH * batch.adv, 1) / sum(batch.mask, 1));",
        "sum(mean(EACH) * batch.adv);",
    ] {
        assert!(!sums(loss), "{loss}");
    }
}

/// A program that names a value and reads it twice, 40 times over, is checked
/// in no time: each value is looked at once and not once for each of the 2^40
/// ways to it.
#[test]
fn values_that_are_read_twice_are_looked_at_once() {
    let twice = |name: &str, op: &str, shape: &str| {
        let lines = format!("  let x = x {op} x;\n").repeat(40);
        format!("fn {name}(x: f32{shape}) -> f32{shape} {{\n{lines}  return x;\n}}\n")
    };
    let fns = twice("squares", "*", "[B, T]") + &twice("doubles", "+", "[]");
    let context = "const T = 8;";
    let with = format!("{context}\n{fns}");
    let edits = [(context, with.as_str())];
    let sum = "sum(EACH * batch.mask) / sum(squares(batch.mask))";
    // The factors of the mask, two divisors that are compared and the terms.
    assert!(weighs(3, &format!("{sum};"), &edits));
    assert!(weighs(3, &format!("{sum} + {sum};"), &edits));
    assert!(weighs(3, &format!("doubles({sum});"), &edits));
}

/// Two terms with the same count have one weight, so they must add the same
/// constant to it.
#[test]
fn terms_with_the_same_count_add_the_same_constant() {
    let loss = |c: &str| {
        format!(
            "sum({EACH} * batch.mask) / (sum(batch.mask) + 1e-8) + sum({EACH} * batch.mask) / (sum(batch.mask){c});"
        )
    };
    let of = |c: &str| try_trainer(3, "accumulate 4;", &[(LOSS, &loss(c))]);
    assert!(of(" + 1e-8").is_ok());
    let e = of("").err().unwrap();
    assert!(e.ends_with("must add the same constant to it"), "{e}");
}

/// A number of the batch that is not the sum of a mask can be 0 or negative,
/// so it cannot weigh the batches. A loss that divides by one is an error
/// with `accumulate` and only then.
#[test]
fn only_the_sum_of_a_mask_weighs_a_batch() {
    for d in [
        "sum(batch.adv)",
        "sum(batch.mask * batch.adv)",
        "sum(batch.mask - 1.0)",
        "sum(where(batch.tgt == 0, -1.0, 1.0))",
        "sum(where(batch.tgt == 0, 0.0, 0.5))",
        "max(batch.mask)",
        // These are not in proportion to the targets.
        "max(sum(batch.mask), 2.0)",
        "max(mean(batch.mask), 1.0)",
        "(sum(batch.mask) + 2.0)",
        "(sum(batch.mask) - 1.0)",
        "(mean(batch.mask) + 1.0)",
        "(sum(batch.adv) + 1e-8)",
        "max(sum(batch.adv), 1.0)",
        "mean(batch.adv)",
        "(sum(batch.mask) / -2.0)",
    ] {
        for loss in [
            format!("sum({EACH} * batch.mask) / {d};"),
            format!("sum({EACH} * batch.mask) / sum(batch.mask) + sum({EACH}) / {d};"),
            format!("sum({EACH} * batch.mask / {d});"),
        ] {
            let edits = [(LOSS, loss.as_str())];
            assert!(try_trainer(3, "", &edits).is_ok(), "{loss}");
            let e = try_trainer(3, "accumulate 4;", &edits).err().expect(&loss);
            assert_eq!(
                e,
                "cannot build the training step: with `accumulate`, the only number of the batch \
                 that the loss can divide by is how many targets a mask counts. Divide by \
                 `sum(batch.mask)`, `max(sum(batch.mask), 1.0)`, `sum(batch.mask) + 1e-8`, \
                 `mean(batch.mask)` or a constant such as `(B * T)`"
            );
        }
    }
}

/// Each optimizer step draws its batches one after the other, so with the
/// same seed, two batches of 4 rows are the rows of one batch of 8. Steps
/// and evaluations are counted in optimizer steps.
#[test]
fn a_step_draws_all_its_batches() {
    let every = [("eval      every 50", "eval      every 3")];
    let (big, small) = (trainer(8, "", &every), trainer(4, "accumulate 2;", &every));
    let o = RunOptions::new(6, 9);
    let (a, b) = (interp::<f64>(&big, &o), interp::<f64>(&small, &o));
    let d = gap(&a.1, &b.1);
    assert!(d[0] < 1e-13 && d[1] < 1e-12, "{d:?}");
    let steps: Vec<(u64, bool)> = b.0.iter().map(|l| (l.step, l.val.is_some())).collect();
    let evaluated = [false, false, true, false, false, true];
    assert_eq!(steps, (1..=6).zip(evaluated).collect::<Vec<_>>());

    // A session steps the same way.
    let mut s = Session::<f64>::new(trainer(4, "accumulate 2;", &every), 9).unwrap();
    let losses: Vec<f64> = (0..6).map(|_| s.step().unwrap().loss).collect();
    assert_eq!(losses, b.1.losses);
    assert_eq!(s.steps(), 6);
}

/// The gradient sums are f32 state the size of the params. The plan
/// and the budget count them.
#[test]
fn the_budget_counts_the_gradient_sums() {
    let (mut plain, mut acc) = (trainer(4, "", &[]), trainer(4, "accumulate 2;", &[]));
    let params: u64 = plain.fwd.params.iter().map(|p| p.ty.bytes()).sum();
    let sums: Vec<_> = (acc.step.states.iter())
        .filter(|s| s.name.starts_with(ACCUM))
        .collect();
    assert_eq!(sums.iter().map(|s| s.ty.bytes()).sum::<u64>(), params);
    assert!(sums.iter().all(|s| s.ty.dtype == DType::F32));

    let (a, b) = (plain.fit(None).unwrap(), acc.fit(None).unwrap());
    let (ra, rb) = (a.report(), b.report());
    assert_eq!(rb.persistent_bytes(), ra.persistent_bytes() + params);
    // The sums are written in place, so the step needs no more transient
    // memory than the two kernels that read the batch number.
    assert_eq!(b.in_place.done, b.in_place.total);
    assert!(rb.transient_bytes() <= ra.transient_bytes() + 256);

    let total = b.total_bytes();
    let mut exact = trainer(4, "accumulate 2;", &[]);
    exact.allow = Allow::default();
    let smallest = match frugl_plan::fit(&exact.step, Some(1), Allow::default()) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    };
    assert!(smallest <= total);
    assert!(exact.fit(Some(smallest)).is_ok());
    let e = trainer(4, "accumulate 2;", &[])
        .fit(Some(a.report().persistent_bytes()))
        .unwrap_err();
    assert!(e.contains("does not fit"), "{e}");
}

/// With accumulation and clipping, a budget that needs int8 optimizer
/// state keeps the gradient sums in f32. The interpreter and C give
/// the same bits.
#[test]
fn int8_state_goes_with_accumulation_and_clipping() {
    let grads = "accumulate 2; clip_grad_norm 1.0;";
    let mut t = trainer(4, grads, &[]);
    t.allow = Allow {
        activations: None,
        optimizer: Some(DType::I8),
    };
    let smallest = match frugl_plan::fit(&t.step, Some(1), Allow::default()) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    };
    let f = t.fit(Some(smallest - 1)).unwrap();
    let stored = f.quantized.unwrap().states;
    let sums: Vec<_> = (t.step.states.iter())
        .filter(|s| s.name.starts_with(ACCUM))
        .collect();
    // Both AdamW states of every param and no sum.
    assert_eq!(stored.len(), 2 * sums.len());
    assert!(stored.iter().all(|s| !s.name.starts_with(ACCUM)));
    assert!(sums.iter().all(|s| s.ty.dtype == DType::F32));
    // Only the int8 codes go through a temporary buffer, as without
    // accumulation. The sums are written in place.
    assert_eq!(f.in_place.total - f.in_place.done, stored.len());

    let o = RunOptions::new(60, 1);
    let (logs, run) = interp::<f32>(&t, &o);
    let mean = |l: &[Log]| l.iter().map(|l| l.loss).sum::<f64>() / l.len() as f64;
    assert!(mean(&logs[50..]) < mean(&logs[..10]) - 0.3, "{logs:?}");
    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let c = t.build_c(&portable()).unwrap();
    let mut native = Vec::new();
    let c_run = t.run_c(&c, o, |l| native.push(l.clone())).unwrap();
    assert_eq!(native, logs);
    assert_eq!(c_run.env.params, run.env.params);
    assert_eq!(c_run.env.states, run.env.states);
}

/// A checkpoint holds no gradient sums and resuming one continues the
/// run exactly: 4 steps and 3 more give the losses and params of 7, in
/// the interpreter and in C. So it is with a loss averaged over the batches
/// and with one that weighs them by their targets.
#[test]
fn resuming_continues_a_run_that_accumulates() {
    resumes(LOSS, false);
    let weighed = format!("sum({EACH} * batch.mask) / sum(batch.mask);");
    resumes(&weighed, true);
}

fn resumes(loss: &str, weighed: bool) {
    let grads = "accumulate 3; clip_grad_norm 1.0;";
    let t = trainer(4, grads, &[(LOSS, loss)]);
    let sums = t.step.states.iter().any(|s| s.name == LOSS_SUM);
    assert_eq!(sums, weighed);
    let whole = t.run::<f32>(RunOptions::new(7, 4), |_| {}).unwrap();
    let first = t.run::<f32>(RunOptions::new(4, 4), |_| {}).unwrap();
    let ck = t.checkpoint(first.env, 4).unwrap();
    let plain = trainer(4, "", &[]);
    let names = |t: &Trainer| -> Vec<String> {
        let ck = t.checkpoint(t.start_env::<f32>(RunOptions::new(0, 4)).unwrap(), 0);
        ck.unwrap().states.into_iter().map(|s| s.name).collect()
    };
    let saved: Vec<String> = ck.states.iter().map(|s| s.name.clone()).collect();
    assert_eq!(saved, names(&plain));

    let o = RunOptions {
        resume: Some(ck),
        ..RunOptions::new(3, 4)
    };
    let rest = t.run::<f32>(o.clone(), |_| {}).unwrap();
    assert_eq!(rest.losses, whole.losses[4..]);
    assert_eq!(rest.env.params, whole.env.params);
    assert_eq!(rest.env.states, whole.env.states);
    // The program without accumulation loads the checkpoint too.
    assert!(plain.run::<f32>(o.clone(), |_| {}).is_ok());

    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let c = t.build_c(&portable()).unwrap();
    let native = t.run_c(&c, o, |_| {}).unwrap();
    assert_eq!(native.losses, whole.losses[4..]);
    assert_eq!(native.env.params, whole.env.params);
    assert_eq!(native.env.states, whole.env.states);
}

/// An optimizer may call its own state `accumulate`. A checkpoint holds that
/// state and a resumed run goes on with it, with and without sums.
#[test]
fn a_state_named_accumulate_is_saved() {
    let edits = [
        ("state m = zeros;", "state accumulate = zeros;"),
        ("m = b1 * m +", "accumulate = b1 * accumulate +"),
        ("mh = m /", "mh = accumulate /"),
    ];
    for grads in ["", "accumulate 3;"] {
        let t = trainer(4, grads, &edits);
        let whole = t.run::<f32>(RunOptions::new(5, 4), |_| {}).unwrap();
        let first = t.run::<f32>(RunOptions::new(3, 4), |_| {}).unwrap();
        let ck = t.checkpoint(first.env, 3).unwrap();
        assert!(ck.states.iter().any(|s| s.name.starts_with(ACCUM)));
        let o = RunOptions {
            resume: Some(ck),
            ..RunOptions::new(2, 4)
        };
        let rest = t.run::<f32>(o, |_| {}).unwrap();
        assert_eq!(rest.losses, whole.losses[3..], "{grads}");
        assert_eq!(rest.env.params, whole.env.params, "{grads}");
    }
}

/// The batches of one step get different dropout masks. With a learning
/// rate of 0, a step on the same rows twice has the loss of one batch
/// only if both drop the same elements.
#[test]
fn each_batch_of_a_step_has_its_own_dropout_masks() {
    let edits = [
        (
            "var x = m.wte[idx] + m.wpe[0:T];",
            "var x = dropout(m.wte[idx] + m.wpe[0:T], 0.2);",
        ),
        ("AdamW(lr = 3e-3, wd = 0.1);", "AdamW(lr = 0.0, wd = 0.1);"),
    ];
    let (one, two) = (trainer(4, "", &edits), trainer(4, "accumulate 2;", &edits));
    let starts = [3, 40, 77, 110];
    let rows = frugl_train::batch(one.sources[0].1.tokens().unwrap(), 8, &starts);
    let twice = Batch {
        idx: [&rows.idx[..], &rows.idx[..]].concat(),
        tgt: [&rows.tgt[..], &rows.tgt[..]].concat(),
        mask: None,
        adv: None,
    };
    let run = |t: &Trainer, batch: &Batch| {
        let o = RunOptions {
            batch: Some(batch),
            ..RunOptions::new(1, 2)
        };
        t.run::<f64>(o, |_| {}).unwrap().losses[0]
    };
    let (a, b) = (run(&one, &rows), run(&two, &twice));
    assert!((a - b).abs() > 1e-4, "{a} {b}");
    assert!((a - b).abs() < 0.2, "{a} {b}");
}
