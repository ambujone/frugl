//! Losses computed in chunks of rows: the same values, less memory and the
//! losses that have to stay whole.

use frugl_autodiff::{Optimizer, build_step};
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_ir::{DType, Graph, Op, Phase, text};
use frugl_plan::{Allow, Chunked, FitError, chunk_loss, chunk_rows, fit_for, rewrite};
use frugl_sched::Target;

/// The training step of `src`, with its updates moved up.
fn step(src: &str) -> Graph {
    let fwd = text::parse(src).unwrap();
    let step = build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph;
    rewrite(&step, &[], Target::Cpu)
}

/// The outputs and params of two steps of `g` in the interpreter.
fn run(g: &Graph) -> Vec<Tensor<f32>> {
    let mut env = Env::<f32>::new(g, 1);
    env.set(g, "lr", Tensor::from_f64([], &[0.05])).unwrap();
    let mut out = Vec::new();
    for step in 0..2 {
        for (k, i) in g.inputs.iter().enumerate() {
            let value = |j: usize| {
                let n = (j * 7919 + k * 104_729 + step * 31) % 1009;
                match i.ty.dtype {
                    DType::I32 => (n % 30) as f64,
                    _ => n as f64 / 504.5 - 1.0,
                }
            };
            let vals: Vec<f64> = (0..i.ty.elems()).map(value).collect();
            let t = Tensor::from_f64(i.ty.shape.clone(), &vals);
            env.set(g, &i.name, t).unwrap();
        }
        out.extend(eval_graph(g, &mut env).unwrap());
        out.extend(env.params.iter().flatten().cloned());
    }
    out
}

/// Every chunk size gives the same bits, also one that does not divide the
/// rows, and splits a masked loss, one over logits of rank 2 and no loss
/// whose logits something else reads. Splitting again changes nothing.
#[test]
fn chunks_give_the_same_bits() {
    let g = step(include_str!(
        "../../frugl-codegen-c/tests/graphs/chunks.fgir"
    ));
    let want = run(&g);
    let xents = |g: &Graph| {
        let xent = |op: &Op| matches!(op, Op::SoftmaxXent { .. });
        g.nodes.iter().filter(|n| xent(&n.op)).count()
    };
    for (rows, split, n) in [(1, 2, 60), (7, 2, 11), (10, 2, 7), (29, 1, 4), (30, 0, 3)] {
        let (c, losses) = chunk_loss(&g, |_| rows);
        c.validate().unwrap();
        assert_eq!((losses.len(), xents(&c)), (split, n), "{rows} rows");
        assert!(want == run(&c), "{rows} rows: the bits differ");
        assert_eq!(chunk_loss(&c, |_| rows), (c, vec![]));
    }
}

/// A chunk computes its part of the gradient before the next one starts,
/// so the logits of one chunk are all that is there at once.
#[test]
fn a_chunk_ends_before_the_next_one_starts() {
    let g = step(include_str!(
        "../../frugl-codegen-c/tests/graphs/chunks.fgir"
    ));
    let (c, _) = chunk_loss(&g, |_| 12);
    let order: Vec<(usize, Phase)> = (c.nodes.iter())
        .filter(|n| matches!(n.op, Op::SoftmaxXent { .. } | Op::SoftmaxXentBwd { .. }))
        .filter(|n| c.ty(n.args[0]).shape[1] == 40)
        .map(|n| (c.ty(n.args[0]).shape[0], n.origin.phase))
        .collect();
    let of = |rows| [(rows, Phase::Forward), (rows, Phase::Backward)];
    assert_eq!(order, [of(12), of(12), of(6)].concat());
}

/// Losses that cannot be split stay whole.
#[test]
fn some_losses_stay_whole() {
    let head = "param u: f32[6,8] = normal(0.5)\nparam p: f32[9,8] = normal(0.5)\n\
        input x: f32[5,6]\ninput w: f32[9,8]\ninput tgt: i32[5]\n\
        %u = param(u) : f32[6,8]\n%x = input(x) : f32[5,6]\n%w = input(w) : f32[9,8]\n\
        %tgt = input(tgt) : i32[5]\n%h = matmul(%x, %u) : f32[5,8]\n";
    let loss = "%l = softmax_xent(%a, %tgt, classes=9) : f32[5]\n\
        %loss = reduce_sum(%l, axes=[0]) : f32[]\noutput loss = %loss\n";
    let logits = "%a = matmul(%h, %w, tb) : f32[5,9]\n";
    let split = |body: &str| {
        let g = step(&format!("{head}{body}"));
        chunk_loss(&g, |_| 2).1.len()
    };
    assert_eq!(split(&format!("{logits}{loss}")), 1);
    for (name, body) in [
        (
            "the head trains",
            format!("%p = param(p) : f32[9,8]\n%a = matmul(%h, %p, tb) : f32[5,9]\n{loss}"),
        ),
        (
            "the logits are an output",
            format!("{logits}{loss}output logits = %a\n"),
        ),
        (
            "a bias",
            format!(
                "%b = matmul(%h, %w, tb) : f32[5,9]\n%c = const(0.5) : f32[5,9]\n\
                 %a = add(%b, %c) : f32[5,9]\n{loss}"
            ),
        ),
        (
            "the weights need the loss",
            format!(
                "{logits}%l = softmax_xent(%a, %tgt, classes=9) : f32[5]\n\
                 %e = mul(%l, %l) : f32[5]\n\
                 %loss = reduce_sum(%e, axes=[0]) : f32[]\noutput loss = %loss\n"
            ),
        ),
    ] {
        assert_eq!(split(&body), 0, "{name}");
    }
}

/// A LoRA-like step whose 512 rows of logits take 205 MB, with a hidden
/// state that the backward pass reads.
fn large() -> Graph {
    let fwd = text::parse(
        "param u: f32[64,64] = normal(0.5)\ninput x: f32[2,256,64]\n\
         input w: f32[100000,64]\ninput tgt: i32[2,256]\n\
         %u = param(u) : f32[64,64]\n%x = input(x) : f32[2,256,64]\n\
         %w = input(w) : f32[100000,64]\n%tgt = input(tgt) : i32[2,256]\n\
         %y = matmul(%x, %u) : f32[2,256,64] loc(\"fwd/l0\", layer=0)\n\
         %h = tanh(%y) : f32[2,256,64] loc(\"fwd/l0\", layer=0)\n\
         %a = matmul(%h, %w, tb) : f32[2,256,100000]\n\
         %l = softmax_xent(%a, %tgt, classes=100000) : f32[2,256]\n\
         %s = reduce_sum(%l, axes=[0,1]) : f32[]\n%n = const(512.0) : f32[]\n\
         %loss = div(%s, %n) : f32[]\noutput loss = %loss\n",
    );
    build_step(&fwd.unwrap(), "loss", Optimizer::Sgd)
        .unwrap()
        .graph
}

/// Chunks are multiples of 256 rows whose logits take at most 160 MiB, or
/// 256 rows of longer ones.
#[test]
fn the_rows_of_a_chunk() {
    let rows = |v: u64| chunk_rows(4 * v);
    assert_eq!(rows(151_936), 256); // Qwen3, 148 MiB.
    assert_eq!(rows(262_144), 256); // Gemma 3, 256 MiB.
    assert_eq!(rows(49_152), 768); // SmolLM2, 144 MiB.
    assert_eq!(rows(32_000), 1280);
}

/// A CUDA step always has its loss in chunks. One for the CPU or Metal has
/// it only if a budget needs that, and rather than any recomputation.
/// Chunks of 64 rows come when nothing else fits.
#[test]
fn a_budget_leads_to_chunks() {
    let g = large();
    let none = Allow::default();
    let want = vec![Chunked {
        rows: 512,
        at_once: 256,
    }];
    let half = 256 * 100_000 * 4;
    for target in [Target::Cpu, Target::Gpu] {
        let whole = fit_for(&g, None, none, target).unwrap();
        assert!(whole.chunked.is_empty() && whole.describe().is_none());
        let least = whole.total_bytes() - 1;
        let f = fit_for(&g, Some(least), none, target).unwrap();
        assert_eq!(f.chunked, want, "{target:?}");
        assert!(f.recompute.is_empty());
        assert_eq!((f.extra_flops(), f.base_bytes), (0, whole.total_bytes()));
        assert!(whole.total_bytes() - f.total_bytes() > half * 9 / 10);
        assert_eq!(
            f.describe().unwrap(),
            "logits computed in chunks: 256 of 512 rows at a time"
        );
    }
    let f = fit_for(&g, None, none, Target::Cuda).unwrap();
    assert_eq!((&f.chunked, f.base_bytes), (&want, f.total_bytes()));
    for target in [Target::Cpu, Target::Gpu, Target::Cuda] {
        let Err(FitError::TooBig { best, .. }) = fit_for(&g, Some(1), none, target) else {
            panic!("a budget of 1 byte fits")
        };
        assert_eq!(best.chunked[0].at_once, 64, "{target:?}");
        let f = fit_for(&g, Some(best.total_bytes()), none, target).unwrap();
        assert_eq!(f.chunked, best.chunked, "{target:?}");
        let more = best.total_bytes() + half;
        let f = fit_for(&g, Some(more), none, target).unwrap();
        assert_eq!(f.chunked, want, "{target:?}");
    }
}
