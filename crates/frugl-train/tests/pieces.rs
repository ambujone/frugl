//! A step that computes the LM head and the loss for a few rows of tokens
//! at a time gives the bits of the step that keeps whole logits, in the
//! interpreter and in C with the portable GEMM.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_front::Module;
use frugl_ir::{DType, Graph, Op};
use frugl_plan::{Allow, Fit, FitError, Planner};
use frugl_sched::Target;
use frugl_train::{COptions, Device, Log, Run, RunOptions, Trainer};
use std::borrow::Cow;
use tools::have_cc;

const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// A model with one MLP layer, 512 tokens and 8192 classes, so that its
/// logits take 16 MiB.
const MODEL: &str = "
const V = 8192;  const C = 16;  const B = 2;  const T = 256;  const R = 2;

model Small {
  param wte:  f32[V, C] = normal(0.02);
  param up:   f32[C, C] = normal(0.2);
  param norm: f32[C]    = ones;
  param head: f32[V, C] = normal(0.02);
  param a:    f32[R, C] = normal(0.02);
  param b:    f32[V, R] = normal(0.02);
  param bias: f32[V]    = zeros;
}

fn forward(m: Small, idx: i32[B, T]) -> f32[B, T, V] {
  let x = m.wte[idx];
  let x = (x + tanh(x @ m.up.T)) * m.norm;
  return HEAD;
}

fn twice(ce: f32[B, T], w: f32[B, T]) -> f32[] {
  return mean(ce) + 0.1 * mean(ce * w);
}

fn squared(l: f32[]) -> f32[] {
  return l * l;
}

fn small_logits(x: f32[B, T, V], tgt: i32[B, T]) -> f32[] {
  return mean(cross_entropy(x, tgt)) + 0.01 * mean(x * x);
}

optimizer AdamW(lr: f32, b1: f32 = 0.9, b2: f32 = 0.95, eps: f32 = 1e-8) {
  state m = zeros;
  state v = zeros;
  step(p, g, t) {
    m = b1 * m + (1.0 - b1) * g;
    v = b2 * v + (1.0 - b2) * g * g;
    p = p - lr * (m / (1.0 - b1 ** t)) / (sqrt(v / (1.0 - b2 ** t)) + eps);
  }
}

train small {
  model     Small;
  data      train = tokens(\"train.bin\", B, T),
            val   = tokens(\"val.bin\", B, T);
  loss      LOSS;
  optimizer AdamW(lr = 1e-2);
  CLAUSES
  steps     2;
  eval      every 2 on val batches 1;
  budget    none;
}
";

const TIED: &str = "x @ m.wte.T";
const OWN: &str = "x @ m.head.T";
const LORA: &str = "x @ m.head.T + (x @ m.a.T) @ m.b.T * 2.0";
const MEAN: &str = "mean(cross_entropy(forward(model, batch.idx), batch.tgt))";
const MASKED: &str =
    "sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.mask) / sum(batch.mask)";

fn source(model: &str, head: &str, loss: &str, clauses: &str) -> String {
    let src = (model.replace("HEAD", head))
        .replace("LOSS", loss)
        .replace("CLAUSES", clauses);
    // Params that the head does not read take no gradient.
    let unused = ["head", "a", "b", "bias"]
        .into_iter()
        .filter(|p| !head.contains(&format!("m.{p}")));
    unused.fold(src, |s, p| {
        let at = s.find(&format!("  param {p}: ")).unwrap();
        let end = at + s[at..].find('\n').unwrap() + 1;
        s[..at].to_string() + &s[end..]
    })
}

fn compile(src: &str) -> Module {
    frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "small.frugl", src)))
}

fn trainer(head: &str, loss: &str, clauses: &str) -> Trainer {
    trainer_of(MODEL, head, loss, clauses)
}

fn trainer_of(src: &str, head: &str, loss: &str, clauses: &str) -> Trainer {
    let m = compile(&source(src, head, loss, clauses));
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    t.allow = Allow::default();
    t
}

fn sums(g: &Graph) -> usize {
    let sum = |op: &Op| matches!(op, Op::MatMulAdd { .. });
    g.nodes.iter().filter(|n| sum(&n.op)).count()
}

fn interp(t: &Trainer) -> (Vec<Log>, Run<f32>) {
    let mut logs = Vec::new();
    let run = t.run::<f32>(RunOptions::new(2, 1), |l| logs.push(l.clone()));
    (logs, run.unwrap())
}

fn native(t: &Trainer) -> (Vec<Log>, Run<f32>) {
    native_on(t, Device::Cpu)
}

fn native_on(t: &Trainer, device: Device) -> (Vec<Log>, Run<f32>) {
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_native(&opts, device, || {}).unwrap();
    let mut logs = Vec::new();
    let run = t.run_c(&c, RunOptions::new(2, 1), |l| logs.push(l.clone()));
    (logs, run.unwrap())
}

/// Checks that the step in pieces trains as the whole one does. `grads` is
/// the number of gradients that the pieces add up.
fn check(name: &str, head: &str, loss: &str, clauses: &str, grads: usize) {
    let whole = trainer(head, loss, clauses);
    let mut cut = trainer(head, loss, clauses);
    let (g, how) = frugl_plan::pieces(&cut.step).unwrap_or_else(|| panic!("{name}: no pieces"));
    g.validate().unwrap();
    assert_eq!((how.count, how.logits, how.piece), (4, 16 << 20, 4 << 20));
    assert_eq!(sums(&g), 3 * grads, "{name}");
    cut.step = g;
    let same = |what: &str, a: &(Vec<Log>, Run<f32>), b: &(Vec<Log>, Run<f32>)| {
        assert_eq!(a.0, b.0, "{name}, {what}");
        assert!(a.1.env.params == b.1.env.params, "{name}, {what}: params");
        assert!(a.1.env.states == b.1.env.states, "{name}, {what}: states");
    };
    let want = interp(&whole);
    assert!(want.0.iter().any(|l| l.val.is_some()));
    assert!(want.0[0].loss != want.0[1].loss);
    same("interpreter", &interp(&cut), &want);
    if !have_cc() {
        eprintln!("{name}: C part skipped, no `cc` found");
        return;
    }
    same("whole in C", &native(&whole), &want);
    same("C", &native(&cut), &want);
}

#[test]
fn a_tied_head_in_pieces_is_exact() {
    check("tied", TIED, MEAN, "", 1);
}

#[test]
fn lora_in_the_head_in_pieces_is_exact() {
    check("LoRA", LORA, MASKED, "freeze wte, up, norm, head;", 1);
    check("all", LORA, MEAN, "", 2);
}

#[test]
fn frozen_and_quantized_heads_in_pieces_are_exact() {
    // Each trains for some seconds in a debug build.
    std::thread::scope(|s| {
        for store in [
            "",
            "store bf16 for frozen;",
            "store q8 for frozen;",
            "store q4 for frozen;",
        ] {
            let clauses = format!("freeze wte, head; {store}");
            s.spawn(move || check(store, OWN, MASKED, &clauses, 0));
        }
    });
}

#[test]
fn accumulated_and_clipped_gradients_in_pieces_are_exact() {
    let clauses = "accumulate 2; clip_grad_norm 1.0;";
    check("accumulate", OWN, MASKED, clauses, 1);
}

/// A loss that weighs each token by its own number and reads the cross
/// entropy twice.
#[test]
fn a_loss_read_twice_in_pieces_is_exact() {
    let loss = "twice(cross_entropy(forward(model, batch.idx), batch.tgt), batch.adv)";
    check("twice", OWN, loss, "", 1);
}

/// The planner takes the pieces when the budget needs them, and evaluation
/// runs in the same memory.
#[test]
fn a_small_budget_takes_the_pieces() {
    let base = trainer(TIED, MEAN, "");
    let mut least = trainer(TIED, MEAN, "");
    let whole = least.fit(None).unwrap();
    assert!(whole.pieces.is_none());
    let smallest = match frugl_plan::fit(&base.step, Some(1), Allow::default()) {
        Err(FitError::TooBig { best, .. }) => best,
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    };
    let how = smallest.pieces.unwrap();
    let saved = whole.total_bytes() - smallest.total_bytes();
    assert!(saved > how.logits / 2, "{saved}");
    let f = least.fit(Some(smallest.total_bytes())).unwrap();
    assert_eq!(f.pieces, Some(how));
    let want = interp(&base);
    let got = interp(&least);
    assert_eq!(got.0, want.0);
    assert!(got.1.env.params == want.1.env.params);
    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = least.build_c(&opts).unwrap();
    assert_eq!(c.arena_bytes, c.step_arena_bytes);
    // Without the models that write text too.
    least.write_no_text();
    let c = least.build_c(&opts).unwrap();
    assert_eq!(c.arena_bytes, c.step_arena_bytes);
    let got = native(&least);
    assert_eq!(got.0, want.0);
    assert!(got.1.env.params == want.1.env.params);
}

/// Activations in bf16 round what the backward pass reads and not what the
/// loss reads, so the first loss stays exact.
#[test]
fn the_loss_of_the_pieces_reads_exact_values() {
    let mut t = trainer(TIED, MEAN, "");
    let want = interp(&t).0[0].loss;
    t.step = frugl_plan::pieces(&t.step).unwrap().0;
    t.allow = Allow {
        activations: Some(DType::BF16),
        optimizer: None,
    };
    let fit = [None, Some(1)].map(|b| match frugl_plan::fit(&t.step, b, t.allow) {
        Ok(fit) => fit.total_bytes(),
        Err(FitError::TooBig { best, .. }) => {
            assert!(best.lowered.is_some());
            best.total_bytes()
        }
        Err(e) => panic!("{e}"),
    });
    t.fit(Some(fit[1])).unwrap();
    assert_eq!(interp(&t).0[0].loss, want);
}

/// The products of fewer rows run slower, so a step that fits by computing
/// small matmuls again keeps whole logits.
#[test]
fn little_recomputation_comes_before_the_pieces() {
    let layers = "x + tanh(tanh(x @ m.mid[l]) @ m.mid[l].T)";
    let src = MODEL
        .replace(
            "model Small {",
            "model Small {\n  param mid: f32[3, C, C] = normal(0.2);",
        )
        .replace(
            "  return HEAD;",
            &format!("  for l in 0..3 {{ x = {layers}; }}\n  return HEAD;"),
        )
        .replace("let x = (x", "var x = (x");
    let t = trainer_of(&src, TIED, MEAN, "");
    let (mut budget, mut again) = (None, 0);
    loop {
        let fit = frugl_plan::fit(&t.step, budget, Allow::default()).unwrap();
        if let Some(p) = fit.pieces {
            assert!(0 < again && again < p.slower, "{again} FLOPs again, {p:?}");
            break;
        }
        if !fit.recompute.all.is_empty() {
            again = fit.flops - fit.base_flops;
        }
        budget = Some(fit.total_bytes() - 1);
    }
}

const HALVES: &str = "freeze wte, head; store q4 for frozen;";

/// A CUDA budget counts the memory that the gradient of the logits takes
/// outside the arena for the plan that is made, so a plan in pieces counts
/// that of a piece.
#[test]
fn a_cuda_budget_counts_the_logits_of_a_piece() {
    let fit = |budget| trainer(OWN, MASKED, HALVES).fit_for(budget, Target::Cuda);
    let whole = fit(None).unwrap();
    let Err(FitError::TooBig { best, .. }) = fit(Some(1)) else {
        panic!("a budget of 1 byte fits")
    };
    let how = best.pieces.unwrap();
    // The gradient in f16 next to a slice of the head in f16.
    let head = 2 * 8192 * 16 + 20;
    assert_eq!(whole.outside, how.logits / 2 + head);
    assert_eq!(best.outside, how.piece / 2 + head);
    let least = fit(Some(best.total_bytes())).unwrap();
    assert_eq!(least.total_bytes(), best.total_bytes());
    assert!(fit(Some(best.total_bytes() - 1)).is_err());
}

/// The program `src` on lines whose loss counts what follows ` > `.
fn in_lines(src: String) -> String {
    src.replace("B, T)", "B, T, answer_after = \" > \")")
        .replace("tokens(\"train.bin\"", "lines(\"train.txt\"")
        .replace("tokens(\"val.bin\"", "lines(\"val.txt\"")
}

/// The smallest plan of `t` on CUDA with every weight on the GPU.
fn least_on_gpu(t: &Trainer) -> Fit {
    let mut planner = Planner::new(Cow::Borrowed(&t.step), Target::Cuda)
        .counting(t.outside(Target::Cuda).unwrap());
    let mut on_gpu = |budget| {
        let fit = planner.fit_as_allowed(Some(budget), t.allow).ok();
        fit.filter(|f| f.hosted.is_none())
    };
    let (mut over, mut least) = (0, on_gpu(1 << 30).unwrap());
    while least.total_bytes() - over > 1 {
        let budget = over + (least.total_bytes() - over) / 2;
        match on_gpu(budget) {
            Some(fit) => least = fit,
            None => over = budget,
        }
    }
    least
}

/// A step for short rows takes no more memory outside the arena than the
/// program's step, which the budget counted. Here the logits of 2 rows of
/// 128 tokens are too small to cut and larger than a piece of the program's.
#[test]
fn a_step_for_short_rows_keeps_to_the_cuda_budget() {
    let src = in_lines(source(MODEL, OWN, MEAN, HALVES));
    let rows = format!("a > {}\na > {}\n", "b".repeat(110), "b".repeat(240)).repeat(4);
    let m = compile(&src);
    let lengths = |budget| {
        let mut t = Trainer::from_texts(&m, &[&rows, &rows]).unwrap();
        let fit = t.fit_for(budget, Target::Cuda).unwrap();
        let lengths = t.add_short_steps(&m, &fit, u64::MAX).unwrap();
        (fit, lengths)
    };
    let (whole, all) = lengths(None);
    let best = least_on_gpu(&trainer(OWN, MASKED, HALVES));
    let (cut, some) = lengths(Some(best.total_bytes()));
    assert!(cut.pieces.is_some() && cut.outside < whole.outside);
    assert_eq!((&all[..], &some[..]), (&[128, 256][..], &[256][..]));
    // Room in the arena is no room outside it.
    let mut wide = cut.clone();
    wide.plan.layout.transient_bytes = whole.plan.layout.transient_bytes;
    let within = |fit: &frugl_plan::Fit| {
        let mut t = Trainer::from_texts(&m, &[&rows, &rows]).unwrap();
        t.add_short_steps(&m, fit, u64::MAX).unwrap()
    };
    assert_eq!(within(&wide), [256]);
    wide.outside = whole.outside;
    assert_eq!(within(&wide), [128, 256]);
    // Whole logits in a step for short rows are faster than pieces, so a
    // budget that has room for them outside the arena keeps it for them.
    let room = best.total_bytes() - best.outside + whole.outside;
    let (roomy, _) = lengths(Some(room));
    assert!(roomy.pieces.is_some() && roomy.total_bytes() <= room);
    assert_eq!(roomy.outside, whole.outside);
}

/// Room for whole logits in steps for short rows moves no weights to host
/// memory: a step in pieces with every weight on the GPU copies nothing.
#[test]
fn no_weights_wait_to_make_room_for_whole_logits() {
    let frozen = "freeze wte, up, head;\n  store bf16 for frozen;";
    let src = source(MODEL, LORA, MEAN, frozen).replace("const C = 16;", "const C = 1024;");
    let m = compile(&in_lines(src));
    let rows = format!("a > {}\na > {}\n", "b".repeat(110), "b".repeat(240)).repeat(4);
    let mut t = Trainer::from_texts(&m, &[&rows, &rows]).unwrap();
    t.allow = Allow::default();
    let least = least_on_gpu(&t).total_bytes();
    let fit = t.fit_for(Some(least), Target::Cuda).unwrap();
    assert!(fit.pieces.is_some() && fit.hosted.is_none());
}

/// With matmuls in f16 a step for short rows rounds their operands in the
/// arena, as the program's step does, so it fits in what the budget counted.
#[test]
fn a_step_for_short_rows_rounds_as_the_programs_step() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let src = in_lines(source(MODEL, OWN, MEAN, "")).replace("const C = 16;", "const C = 128;");
    let rows = [20, 110, 240].map(|n| format!("a > {}\n", "b".repeat(n)));
    let rows = rows.concat().repeat(4);
    let m = compile(&src);
    let target = Device::CudaEmulated.step_target(true);
    let mut t = Trainer::from_texts(&m, &[&rows, &rows]).unwrap();
    t.f16_matmuls = true;
    let Err(FitError::TooBig { best, .. }) = t.fit_for(Some(1), target) else {
        panic!("a budget of 1 byte fits")
    };
    let fit = t.fit_for(Some(best.total_bytes()), target).unwrap();
    assert!(t.add_short_steps(&m, &fit, u64::MAX).unwrap().len() > 1);
    let c = t.build_native(&COptions::default(), Device::CudaEmulated, || {});
    let c = c.unwrap();
    assert_eq!(c.arena_bytes - c.host_bytes, c.step_arena_bytes);
}

/// The CUDA step in pieces, compiled as C as in cuda.rs or for the GPU with
/// `FRUGL_CUDA_NVCC=1`, stays close to the C step with whole logits.
#[test]
fn a_cuda_step_in_pieces_stays_close() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let device = match std::env::var("FRUGL_CUDA_NVCC").as_deref() {
        Ok("1") => Device::Cuda,
        _ => Device::CudaEmulated,
    };
    let whole = trainer(LORA, MASKED, "");
    let mut cut = trainer(LORA, MASKED, "");
    cut.step = frugl_plan::pieces(&cut.step).unwrap().0;
    let (want, got) = (native(&whole).0, native_on(&cut, device).0);
    for (g, w) in got.iter().zip(&want) {
        assert!((g.loss - w.loss).abs() < 1e-5 * w.loss, "{g:?}, {w:?}");
    }
    assert_eq!(got.len(), 2);
}

/// These need all rows of the logits at once.
#[test]
fn other_losses_keep_whole_logits() {
    let none = |head: &str, loss: &str| {
        let t = trainer(head, loss, "");
        assert!(frugl_plan::pieces(&t.step).is_none(), "{head}, {loss}");
    };
    // The gradient of the bias is a sum over the rows of tokens.
    none("x @ m.head.T + m.bias", MEAN);
    // The gradient of the loss depends on its value.
    none(
        OWN,
        "squared(mean(cross_entropy(forward(model, batch.idx), batch.tgt)))",
    );
    // The gradient of the logits has a part of their own.
    none(OWN, "small_logits(forward(model, batch.idx), batch.tgt)");
}

/// The updates of Muon take the most memory here, and in them one value
/// takes over the memory of another. The planner counts that memory once.
#[test]
fn a_budget_for_the_largest_update_fits() {
    let src = "const N = 64;
model Net { param w: f32[N, N] = normal(0.1); }
optimizer Muon(lr: f32) {
  state m = zeros;
  step[M, N](p: f32[M, N], g, t) {
    m = 0.95 * m + 0.05 * g;
    var x = m / (sqrt(sum(m * m)) + 1e-7);
    for i in 0..3 {
      let a = x @ x.T;
      x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x;
    }
    p = p - lr * x;
  }
}
fn logits(m: Net, i: i32[1, 2]) -> f32[1, 2, N] { return m.w[i]; }
train net {
  model Net;
  data train = tokens(\"x.bin\", 1, 2);
  loss mean(cross_entropy(logits(model, batch.idx), batch.tgt));
  optimizer Muon(lr = 0.1);
  steps 1;
}";
    let m = frugl_front::compile(src).unwrap();
    let g = Trainer::from_texts(&m, &[RHYMES]).unwrap().step;
    let Err(FitError::TooBig { best, .. }) = frugl_plan::fit(&g, Some(1), Allow::default()) else {
        panic!("one byte is enough");
    };
    let least = best.total_bytes();
    assert_eq!(
        frugl_plan::fit(&g, Some(least), Allow::default())
            .unwrap()
            .total_bytes(),
        least
    );
}
