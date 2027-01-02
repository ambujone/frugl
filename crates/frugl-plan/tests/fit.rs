//! Fitting a training step into a budget: updates moved up, outputs that
//! take over the memory of dying inputs and recomputation.

use frugl_autodiff::{Optimizer, StepOptions, Template, build_step, build_template_step_with};
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_ir::{BinaryOp, DType, Graph, Op, Phase, text};
use frugl_plan::{
    Allow, Fit, FitError, Planner, Tier, Waiting, choose, fit, fit_for, fit_like, fmt_bytes,
    inline, liveness, prepare, prepare_waiting, rewrite, verify,
};
use frugl_sched::{BufKind, Kernel, KernelBody, KernelProgram, Target, schedule};
use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

fn step(src: &str) -> Graph {
    let m = frugl_front::compile(src).unwrap();
    frugl_autodiff::build_template_step(&m.graph, "loss", &m.step.unwrap().graph)
        .unwrap()
        .graph
}

/// The step of an optimizer: `each`, or `at` the types that it declares.
fn template<'a>(name: &'a str, each: &'a Graph, at: &'a [Graph]) -> Template<'a> {
    match at {
        [] => Template::Each(each),
        steps => Template::At { name, steps },
    }
}

/// The training step of an example, with its frozen params and the
/// optimizers of its groups.
fn example_step(src: &str) -> Graph {
    let m = frugl_front::compile(src).unwrap();
    let (opt, train) = (m.step.unwrap(), m.train.unwrap());
    let groups: Vec<_> = (opt.groups.iter())
        .map(|g| (&g.params[..], template(&g.optimizer, &g.graph, &g.at)))
        .collect();
    let options = StepOptions {
        frozen: train.frozen,
        clip_grad_norm: train.clip_grad_norm,
        accumulate: train.accumulate,
        rest: train.params_bf16,
        ..StepOptions::default()
    };
    let own = template(&opt.optimizer, &opt.graph, &opt.at);
    build_template_step_with(&m.graph, "loss", own, &groups, &options)
        .unwrap()
        .graph
}

fn tiny() -> Graph {
    step(include_str!("../../../examples/tiny/tiny.frugl"))
}

/// Transient bytes live while the last backward kernel of `p` runs.
fn live_at_backward_end(p: &KernelProgram) -> u64 {
    let t = 1 + p
        .kernels
        .iter()
        .rposition(|k| k.origin.phase == Phase::Backward)
        .unwrap();
    let l = liveness(p);
    p.buffers
        .iter()
        .zip(&l.live)
        .filter(|(_, iv)| iv.is_some_and(|iv| iv.first <= t && t <= iv.last))
        .map(|(b, _)| b.bytes())
        .sum()
}

/// Each update runs as soon as its gradient is complete, so gradients no
/// longer stay alive until the end of the step. Every update is still
/// written in place.
#[test]
fn moving_updates_up_frees_the_gradients() {
    let g = step(include_str!("../../../examples/gpt2-124m/gpt2.frugl"));
    let f = fit(&g, None, Allow::default()).unwrap();
    f.graph.validate().unwrap();
    assert!(f.recompute.is_empty());
    assert_eq!(f.graph.updates.len(), g.updates.len());
    assert_eq!((f.in_place.done, f.in_place.total), (444, 444));
    // When the backward pass ends, 148 MiB is live instead of 476 MiB.
    let mut p = schedule(&g).unwrap();
    frugl_plan::update_in_place(&mut p);
    assert!(live_at_backward_end(&f.program) * 3 < live_at_backward_end(&p));
    // The gradient of the tied `wte` takes one buffer: the embedding's
    // scatter_add adds to the LM head's part in place.
    let l = liveness(&f.program);
    let wte = f
        .program
        .buffers
        .iter()
        .zip(&l.live)
        .filter(|(b, iv)| b.kind == BufKind::Temp && b.elems == 50304 * 768 && iv.is_some());
    assert_eq!(wte.count(), 1);
    // Updates that run before the backward pass ends.
    let early = |g: &Graph| {
        let end = g
            .nodes
            .iter()
            .rposition(|n| n.origin.phase == Phase::Backward)
            .unwrap();
        g.updates.iter().filter(|u| u.value.index() < end).count()
    };
    assert_eq!(early(&g), 0);
    assert!(early(&f.graph) * 10 > g.updates.len() * 9);
}

/// An elementwise kernel may write its output over an input that dies in
/// it, such as a gradient sum over one of its terms. The pair shares an
/// offset and the peak counts it once.
#[test]
fn outputs_take_over_dying_inputs() {
    let f = fit(&tiny(), None, Allow::default()).unwrap();
    let l = liveness(&f.program);
    let pairs: Vec<_> = l
        .takes
        .iter()
        .enumerate()
        .filter_map(|(b, a)| a.map(|a| (b, a.index())))
        .collect();
    assert!(pairs.len() > 10, "{} pairs", pairs.len());
    for &(b, a) in &pairs {
        assert_eq!(f.plan.layout.place[b], f.plan.layout.place[a]);
        let (ib, ia) = (l.live[b].unwrap(), l.live[a].unwrap());
        assert_eq!(ia.last, ib.first);
    }
    verify(&f.program, &f.plan.layout).unwrap();
    assert!(l.peak(&f.program).bytes <= f.plan.layout.transient_bytes);
}

#[test]
fn tiers_choose_what_to_recompute() {
    let g = tiny();
    let marked = |t: Tier| choose(&g, |_| t);
    let matmuls = |m: &[bool]| {
        (0..g.nodes.len())
            .filter(|&i| m[i] && matches!(g.nodes[i].op, Op::MatMul { .. }))
            .count()
    };
    assert!(!marked(Tier::Keep).contains(&true));
    let cheap = marked(Tier::Cheap);
    assert!(cheap.contains(&true));
    assert_eq!(matmuls(&cheap), 0);
    let all = marked(Tier::All);
    assert!(matmuls(&all) > 0);
    for (i, n) in g.nodes.iter().enumerate() {
        assert!(!all[i] || n.origin.phase == Phase::Forward);
        assert!(!cheap[i] || all[i]);
    }
    // A price says which matmuls pay. Those of attention in the tiny model
    // sum over 8 or 16 numbers, 4 or 8 FLOPs for each byte of the product, and
    // the others over 32 or more.
    let worth = |price| matmuls(&marked(Tier::Worth(price)));
    assert_eq!(worth(2), 0);
    assert!(0 < worth(16) && worth(16) < matmuls(&all));
    assert_eq!(worth(1 << 20), matmuls(&all));

    // Only the layers asked for recompute.
    let layer1 = choose(&g, |l| if l == Some(1) { Tier::All } else { Tier::Keep });
    assert!(layer1.contains(&true));
    for (i, n) in g.nodes.iter().enumerate() {
        assert!(!layer1[i] || n.origin.layer == Some(1));
    }
}

/// Smaller budgets give plans that recompute more. Each plan fits its
/// budget and recomputes nothing a larger budget did not need.
#[test]
fn smaller_budgets_recompute_more() {
    let g = tiny();
    let base = fit(&g, None, Allow::default()).unwrap();
    let mut budget = base.total_bytes();
    let mut last = base.flops;
    let mut seen = Vec::new();
    while let Ok(f) = fit(&g, Some(budget), Allow::default()) {
        f.graph.validate().unwrap();
        assert!(f.total_bytes() <= budget);
        assert!(f.flops >= last);
        assert_eq!(f.base_flops, base.flops);
        assert_eq!(f.base_bytes, base.total_bytes());
        let recomputed = f
            .graph
            .nodes
            .iter()
            .filter(|n| n.origin.phase == Phase::Recompute)
            .filter(|n| {
                f.recompute.cheap.contains(&n.origin.layer)
                    || f.recompute.all.contains(&n.origin.layer)
            })
            .count();
        assert_eq!(recomputed, f.recomputed);
        last = f.flops;
        seen.push(f.recompute.to_string());
        budget = f.total_bytes() - 1;
    }
    assert_eq!(
        seen,
        [
            "nothing",
            "cheap ops in layer 0",
            "cheap ops in layers 0-1",
            "cheap ops in layer 1 and outside the layers, ops that cost up to 16 FLOP a byte \
             freed in layer 0",
            "cheap ops outside the layers, ops that cost up to 16 FLOP a byte freed in layers 0-1",
            "cheap ops in layer 1 and outside the layers, every op in layer 0",
            "ops that cost up to 16 FLOP a byte freed in layer 1 and outside the layers, ops that \
             cost up to 256 FLOP a byte freed in layer 0",
            "cheap ops outside the layers, every op a short stretch at a time in layers 0-1",
        ]
    );
}

#[test]
fn the_smallest_plan_is_reported() {
    let g = tiny();
    let Err(e) = fit(&g, Some(512 << 10), Allow::default()) else {
        panic!("512 KiB fits")
    };
    let FitError::TooBig { budget, best, .. } = &e else {
        panic!("{e}")
    };
    assert_eq!(*budget, 512 << 10);
    assert!(fit(&g, Some(best.total_bytes()), Allow::default()).is_ok());
    assert!(fit(&g, Some(best.total_bytes() - 1), Allow::default()).is_err());
    let msg = e.to_string();
    let first = msg.lines().next().unwrap();
    assert!(
        first.starts_with("training step does not fit: budget 512.00 KiB, smallest plan "),
        "{msg}"
    );
    assert!(
        msg.contains(
            "\n  recomputing cheap ops outside the layers, every op a short stretch at a time "
        ),
        "{msg}"
    );
    assert!(msg.contains("\n  live at the peak:"), "{msg}");
}

/// When no `allow` line the program lacks would help, the report ends
/// with the smallest budget that fits. The persistent bytes are the params,
/// the optimizer state and the padding that aligns each buffer.
#[test]
fn the_smallest_budget_that_fits_is_reported() {
    let g = tiny();
    let both = Allow {
        activations: Some(DType::BF16),
        optimizer: Some(DType::I8),
    };
    let e = fit(&g, Some(1), both).unwrap_err();
    let FitError::TooBig { best, more, .. } = &e else {
        panic!("{e}")
    };
    assert!(more.is_empty());
    let n = best.total_bytes();
    let msg = e.to_string();
    assert!(
        msg.ends_with(&format!(
            "\n  the smallest budget that fits is {} ({n} bytes)",
            fmt_bytes(n)
        )),
        "{msg}"
    );
    assert!(fit(&g, Some(n), both).is_ok());

    let r = best.report();
    let padding = r.persistent_bytes() - r.params_bytes - r.states_bytes;
    assert!(
        padding > 0,
        "int8 scales are not a multiple of the alignment"
    );
    let split = format!(
        "params {}, optimizer state {}, alignment padding {}\n",
        fmt_bytes(r.params_bytes),
        fmt_bytes(r.states_bytes),
        fmt_bytes(padding)
    );
    assert!(msg.contains(&split), "{msg}");
}

/// On CUDA a plan with its state in int8 can take less than what the one in
/// f32 has beside its updates, as its kernels may run in another order.
#[test]
fn a_tight_cuda_budget_says_what_int8_would_give() {
    let designs = [
        (
            include_str!("../../../examples/designs/diffusion.frugl"),
            774_527,
        ),
        (
            include_str!("../../../examples/designs/sparse.frugl"),
            817_889,
        ),
    ];
    for (src, budget) in designs {
        let g = example_step(src);
        let target = Target::Cuda;
        let e = fit_for(&g, Some(budget), Allow::default(), target).unwrap_err();
        let FitError::TooBig { more, .. } = &e else {
            panic!("{e}")
        };
        assert!(!more.is_empty(), "{e}");
    }
}

/// When the `allow` lines the program lacks would lower the smallest plan
/// but not enough, the last line says that its budget is the one without
/// them.
#[test]
fn the_smallest_budget_without_new_allow_lines_is_reported() {
    let e = fit(&tiny(), Some(1), Allow::default()).unwrap_err();
    let FitError::TooBig { best, more, .. } = &e else {
        panic!("{e}")
    };
    assert_eq!(more.len(), 3);
    let n = best.total_bytes();
    let msg = e.to_string();
    assert!(
        msg.ends_with(&format!(
            "\n  without a new `allow` line, the smallest budget that fits is {} ({n} bytes)",
            fmt_bytes(n)
        )),
        "{msg}"
    );
}

/// For a step that takes memory outside its arena, every size of the report
/// counts that memory and the budget is the whole one.
#[test]
fn the_report_counts_memory_outside_the_arena() {
    const OUTSIDE: u64 = (1 << 20) + 20;
    let g = tiny();
    let mut planner = Planner::new(Cow::Borrowed(&g), Target::Cpu).counting(|_| OUTSIDE);
    let e = planner.fit(Some(1 << 10), Allow::default()).unwrap_err();
    let FitError::TooBig { best, more, .. } = &e else {
        panic!("{e}")
    };
    let sizes = |f: &Fit| {
        let n = f.total_bytes();
        assert_eq!(n, f.report().total_bytes());
        (n, fmt_bytes(n), fmt_bytes(n - (1 << 10)))
    };
    let msg = e.to_string();
    let (n, total, over) = sizes(best);
    let head = format!(
        "training step does not fit: budget 1.00 KiB, smallest plan {total}, over by {over}\n  \
         with 1.00 MiB outside the arena\n"
    );
    assert!(msg.starts_with(&head), "{msg}");
    let tail = format!("smallest budget that fits is {total} ({n} bytes)");
    assert!(msg.ends_with(&tail), "{msg}");
    assert_eq!(more.len(), 3);
    for (allow, r) in more {
        let Err(FitError::TooBig { best, .. }) = r else {
            panic!("{msg}")
        };
        let (_, total, over) = sizes(best);
        let line = format!(
            "\n  with `{}` the smallest plan is {total}, still over by {over}\n",
            allow.line()
        );
        assert!(msg.contains(&line), "{msg}");
    }
    // Every size of a plan that fits counts them too.
    let f = planner.fit(Some(n), Allow::default()).unwrap();
    let text = f.plan_text(None);
    let total = |n: u64| format!("total planned {:>17}  ({n} bytes)\n", fmt_bytes(n));
    assert!(
        text.contains("outside the arena      1.00 MiB  (1048596 bytes)\n"),
        "{text}"
    );
    assert!(text.contains(&total(f.total_bytes())), "{text}");
    let whole = planner.fit(None, Allow::default()).unwrap();
    assert_eq!(f.base_bytes, whole.report().total_bytes());
}

/// A planner that keeps the sizes of the plans it made gives the plans
/// and reports of a fresh search, for budgets in any order and with any
/// `allow` line, before and after it makes every plan ahead of time.
#[test]
fn a_reused_planner_plans_as_a_fresh_search() {
    let g = tiny();
    let text = |r: Result<Fit, FitError>, budget| match r {
        Ok(f) => format!("{} {}", f.plan_text(budget), f.flops),
        Err(e) => e.to_string(),
    };
    // Without an `allow` line, a failure searches with each one. With
    // both the search merges every way to store a plan.
    let both = Allow {
        activations: Some(DType::BF16),
        optimizer: Some(DType::I8),
    };
    let budgets = [Some(1), Some(700 << 10), None, Some(1 << 20)];
    let check = |planner: &mut Planner, budgets: &[Option<u64>]| {
        for &budget in budgets {
            for allow in [Allow::default(), both] {
                assert_eq!(
                    text(planner.fit(budget, allow), budget),
                    text(fit(&g, budget, allow), budget),
                    "budget {budget:?}, {allow:?}"
                );
            }
        }
    };
    check(&mut Planner::new(Cow::Borrowed(&g), Target::Cpu), &budgets);
    let mut warm = Planner::new(Cow::Borrowed(&g), Target::Cpu);
    let mut made = 0;
    while warm.warm(both).unwrap() {
        made += 1;
    }
    assert!(made > 4, "{made}");
    let mut budgets = budgets;
    budgets.reverse();
    check(&mut warm, &budgets);
}

/// A planner that is told to leave room outside its plans gives those of a
/// planner that counts the room, and none where only shorter stretches or
/// nothing fits. The plans that it made keep their size once no room is left.
#[test]
fn a_planner_that_leaves_room_plans_as_one_that_counts_it() {
    const ROOM: u64 = 300 << 10;
    let g = tiny();
    let new = || Planner::new(Cow::Borrowed(&g), Target::Cpu);
    let text = |f: Option<Fit>, budget| f.map(|f| format!("{} {}", f.plan_text(budget), f.flops));
    let mut planner = new();
    for room in [ROOM, 0] {
        planner.leave(room);
        let mut fits = 0;
        for kib in (600..1400).step_by(100) {
            let budget = Some(kib << 10);
            let first = planner.first(budget, Allow::default()).unwrap();
            fits += usize::from(first.is_some());
            let counted = new().counting(move |_| room).fit(budget, Allow::default());
            let counted = counted.ok().filter(|f| f.recompute.apart.is_empty());
            assert_eq!(text(first, budget), text(counted, budget), "{kib} KiB");
        }
        assert!((1..8).contains(&fits), "{fits}");
    }
}

/// A planner that is told what the other models of a run take counts that in
/// each plan that takes less, as one that made every plan before does. It then
/// stores the optimizer state in int8 where the step alone would fit in f32.
#[test]
fn a_planner_counts_the_other_models_of_a_run() {
    let g = tiny();
    let allow = Allow {
        activations: None,
        optimizer: Some(DType::I8),
    };
    let new = || Planner::new(Cow::Borrowed(&g), Target::Cpu);
    let alone = new().fit(None, allow).unwrap();
    let work = 2 * alone.plan.layout.transient_bytes;
    let mut every = new();
    while every.warm(allow).unwrap() {}
    every.beside(work, work);
    let least = |r: Result<Fit, FitError>| match r {
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("{:?}", r.map(|f| f.total_bytes())),
    };
    let smallest = least(every.fit(Some(1), allow));
    let f32 = alone.plan.layout.persistent_bytes + work;
    assert!(alone.total_bytes() < smallest && smallest < f32);
    for (budget, int8) in [(smallest, true), (f32 - 1, true), (f32, false)] {
        let mut planner = new();
        planner.beside(work, work);
        assert_eq!(least(planner.fit(Some(1), allow)), smallest);
        let fit = planner.fit(Some(budget), allow).unwrap();
        let all = every.fit(Some(budget), allow).unwrap();
        assert_eq!(fit.plan_text(Some(budget)), all.plan_text(Some(budget)));
        assert_eq!(fit.quantized.is_some(), int8, "{budget}");
    }
    assert_eq!(least(every.fit(Some(smallest - 1), allow)), smallest);
}

/// What a plan takes outside its arena can fall as it computes more again. The
/// search then still gives the plans of a planner that made every plan.
#[test]
fn a_plan_that_takes_less_outside_the_arena_is_found() {
    let g = tiny();
    let outside = |p: &KernelProgram| {
        let again = p.kernels.iter();
        let again = again.filter(|k| k.origin.phase == Phase::Recompute).count() as u64;
        (1u64 << 20).saturating_sub(again << 17)
    };
    let new = || Planner::new(Cow::Borrowed(&g), Target::Cpu).counting(outside);
    let mut every = new();
    while every.warm(Allow::default()).unwrap() {}
    for kib in (600..2200).step_by(200) {
        let text = |r: Result<Fit, FitError>| match r {
            Ok(f) => f.plan_text(None),
            Err(e) => e.to_string(),
        };
        let budget = Some(kib << 10);
        let found = new().fit(budget, Allow::default());
        let all = every.fit(budget, Allow::default());
        assert_eq!(text(found), text(all), "{kib} KiB");
    }
}

/// SmolLM2 scaled down to 4 layers of 64 channels: a Llama-shaped step
/// that plans in a moment.
fn small_llama() -> Graph {
    let mut src = include_str!("../../frugl-train/tests/models/smollm2.frugl").to_string();
    for (from, to) in [
        ("const V = 49152;", "const V = 512;"),
        ("const C = 576;", "const C = 64;"),
        ("const L = 30;", "const L = 4;"),
        ("const NH = 9;", "const NH = 4;"),
        ("const NKV = 3;", "const NKV = 2;"),
        ("const H = 1536;", "const H = 128;"),
        ("const B = 4;", "const B = 2;"),
        ("const T = 128;", "const T = 32;"),
    ] {
        assert!(src.contains(from), "{from}");
        src = src.replace(from, to);
    }
    step(&src)
}

/// A search does not make the plans that its lower bounds show to be
/// over the budget or, if none fits, bigger than a plan it made. It gives
/// the plans of a planner that made every plan, at budgets around each
/// plan's size.
#[test]
fn skipped_plans_change_no_result() {
    let g = small_llama();
    let both = Allow {
        activations: Some(DType::BF16),
        optimizer: Some(DType::I8),
    };
    let text = |r: Result<Fit, FitError>, budget| match r {
        Ok(f) => format!("{} {}", f.plan_text(budget), f.flops),
        Err(e) => e.to_string(),
    };
    let mut every = Planner::new(Cow::Borrowed(&g), Target::Cpu);
    while every.warm(both).unwrap() {}
    let mut sizes = Vec::new();
    for allow in [Allow::default(), both] {
        if let Err(FitError::TooBig { best, more, .. }) = every.fit(Some(1), allow) {
            sizes.push(best.total_bytes());
            sizes.extend(more.iter().filter_map(|m| match &m.1 {
                Err(FitError::TooBig { best, .. }) => Some(best.total_bytes()),
                _ => None,
            }));
        }
        sizes.push(every.fit(None, allow).unwrap().total_bytes());
    }
    let (lo, hi) = (*sizes.iter().min().unwrap(), *sizes.iter().max().unwrap());
    let mut budgets: Vec<u64> = (1..4).map(|i| lo + (hi - lo) * i / 4).collect();
    budgets.extend(sizes.iter().flat_map(|&n| [n - 1, n]));
    budgets.sort_unstable();
    budgets.dedup();
    for b in budgets {
        for allow in [Allow::default(), both] {
            let fresh = Planner::new(Cow::Borrowed(&g), Target::Cpu).fit(Some(b), allow);
            assert_eq!(
                text(fresh, Some(b)),
                text(every.fit(Some(b), allow), Some(b)),
                "budget {b}, {allow:?}"
            );
        }
    }
}

/// No plan is smaller than its lower bound, which the planner asserts for
/// each plan it makes, for any target.
#[test]
fn no_plan_is_smaller_than_its_lower_bound() {
    let both = Allow {
        activations: Some(DType::BF16),
        optimizer: Some(DType::I8),
    };
    for g in [tiny(), small_llama()] {
        for target in [Target::Gpu, Target::Cuda, Target::CudaF16 { least: 0 }] {
            let mut every = Planner::new(Cow::Borrowed(&g), target);
            while every.warm(both).unwrap() {}
        }
    }
}

/// A step for CUDA that trains `model` with `forward`.
fn cuda_step(consts: &str, params: &str, forward: &str) -> Graph {
    step(&format!(
        "{consts}
         model M {{ {params} }}
         fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {{ {forward} }}
         optimizer Sgd(lr: f32) {{ state m = zeros; step(p, g, t) {{ m = 0.9 * m + g; p = p - lr * m; }} }}
         train t {{
           model M;
           data train = tokens(\"a\", B, T);
           loss mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
           optimizer Sgd(lr = 0.1);
           steps 1;
         }}"
    ))
}

/// The planner checks each plan that it makes against its bound. A kernel
/// that moves next to one that reads the same value frees what only it read
/// sooner, and attention in parts holds only a part of its scores.
#[test]
fn the_bound_holds_for_moved_kernels_and_parts() {
    let moved = cuda_step(
        "const V = 32; const C = 256; const M3 = 1024; const B = 16; const T = 256;",
        "param e: f32[V, C] = normal(0.02); param a: f32[8, C, C] = normal(0.02);
         param w: f32[C, M3] = normal(0.02); param o: f32[C, V] = normal(0.02);
         param q: f32[M3, V] = normal(0.02);",
        "let g = tanh(m.e[idx]);
         let a = g @ m.a[0]; let b = g @ m.a[1]; let c = g @ m.a[2]; let d = g @ m.a[3];
         let e = g @ m.a[4]; let f = g @ m.a[5]; let h = g @ m.a[6]; let i = g @ m.a[7];
         let big = tanh(a) @ m.w;
         return big @ m.q + tanh(a + b + c + d + e + f + h + i) @ m.o;",
    );
    let parts = cuda_step(
        "const V = 32; const C = 64; const NH = 4; const HS = C / NH; const B = 4;
         const T = 1024;",
        "param w: f32[V, C] = normal(0.02);",
        "let h = m.w[idx].reshape(B, T, NH, HS).permute(0, 2, 1, 3);
         let y = softmax(h @ h.T, -1) @ h;
         return y.permute(0, 2, 1, 3).reshape(B, T, C) @ m.w.T;",
    );
    for g in [moved, parts] {
        let mut every = Planner::new(Cow::Borrowed(&g), Target::Cuda);
        while every.warm(Allow::default()).unwrap() {}
    }
}

/// Where kernels that move together or attention in parts would take more
/// memory, the step runs without them.
#[test]
fn no_change_for_cuda_makes_a_plan_larger() {
    let questions = step(include_str!("../../../examples/questions/questions.frugl"));
    // Without attention between its layers, which keep 20 MiB each.
    let deep = cuda_step(
        "const V = 32; const C = 320; const B = 16; const T = 1024;",
        "param e: f32[V, C] = normal(0.02); param a: f32[12, C] = normal(0.02);",
        "var x = m.e[idx];
         for l in 0..12 { x = x + softmax(x * m.a[l], -1); }
         return x[:, :, 0:V];",
    );
    let f = fit_for(&deep, None, Allow::default(), Target::Cuda).unwrap();
    // The loss keeps two values of each token for its gradient.
    let sums = 2 * 4 * 16 * 1024;
    assert!(f.total_bytes() <= 526_694_592 + sums, "{}", f.total_bytes());
    let e = fit_for(&questions, Some(1), Allow::default(), Target::Cuda).unwrap_err();
    let FitError::TooBig { best, .. } = &e else {
        panic!("{e}")
    };
    assert!(best.total_bytes() <= 5_076_992, "{e}");
}

/// A layer that computes every op again computes its scores once for its
/// output and once for its backward pass, so that neither they nor their
/// gradient is whole while the rest of the layer runs. Only a small budget
/// needs that.
#[test]
fn a_small_budget_computes_the_scores_of_a_layer_twice() {
    let g = cuda_step(
        "const V = 32; const C = 64; const NKV = 4; const G = 2; const HS = 8;
         const KC = NKV * HS; const B = 1; const T = 2048;",
        "param e: f32[V, C] = normal(0.02); param q: f32[2, C, C] = normal(0.02);
         param k: f32[2, KC, C] = normal(0.02); param u: f32[2, C, C] = normal(0.02);",
        "var x = m.e[idx];
         for l in 0..2 {
           let q = (x @ m.q[l].T).reshape(B, T, NKV, G, HS).permute(0, 2, 3, 1, 4);
           let k = (x @ m.k[l].T).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
           let y = softmax(causal_mask(q @ k.T), -1) @ k;
           x = x + tanh(y.permute(0, 3, 1, 2, 4).reshape(B, T, C) @ m.u[l].T);
         }
         return x @ m.e.T;",
    );
    let e = fit_for(&g, Some(1), Allow::default(), Target::Cuda).unwrap_err();
    let FitError::TooBig { best, .. } = &e else {
        panic!("{e}")
    };
    assert!(best.total_bytes() <= 141_000_000, "{e}");
    assert!(
        e.to_string().contains("attention scores twice in layer 0"),
        "{e}"
    );
    let f = fit_for(&g, None, Allow::default(), Target::Cuda).unwrap();
    assert!(f.recompute.is_empty(), "{}", f.recompute);
}

/// Computing scores again in a few layers does not hide the plans that
/// compute every op of the others again and keep the scores of the rest. The
/// scores of a single head are whole wherever they are computed.
#[test]
fn plans_that_keep_the_scores_of_a_layer_are_tried() {
    let mut src = include_str!("../../../examples/tiny/tiny.frugl").to_string();
    for (from, to) in [
        ("const B = 8; ", "const B = 2; "),
        ("const T = 16;", "const T = 2048;"),
        ("const maxT = 16;", "const maxT = 2048;"),
        ("const C = 32;", "const C = 256;"),
        ("const NH = 4;", "const NH = 1;"),
        ("const L = 2; ", "const L = 4; "),
    ] {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let g = step(&src);
    let f = fit_for(&g, Some(208_030_976), Allow::default(), Target::Cuda).unwrap();
    let r = &f.recompute;
    assert!(!r.all.is_empty() || !r.worth.is_empty(), "{r}");
    assert!(r.scores.is_empty(), "{r}");
}

/// The update of a param of more than 16 MiB is not split into parts and
/// writes the param in place.
#[test]
fn the_update_of_a_large_param_stays_in_place_on_cuda() {
    let g = cuda_step(
        "const V = 4096; const B = 2; const T = 256;",
        "param w: f32[V, V] = normal(0.02);",
        "return m.w[idx];",
    );
    let f = fit_for(&g, None, Allow::default(), Target::Cuda).unwrap();
    assert_eq!((f.in_place.done, f.in_place.total), (2, 2));
}

/// The plans of a Llama-shaped step stay as they are.
#[test]
fn a_llama_step_keeps_its_plans() {
    let g = small_llama();
    let both = Allow {
        activations: Some(DType::BF16),
        optimizer: Some(DType::I8),
    };
    let Err(FitError::TooBig { best, .. }) = fit(&g, Some(1), both) else {
        panic!("a 1-byte budget fits")
    };
    assert_eq!(best.total_bytes(), 1552896);
    assert_eq!(
        best.recompute.to_string(),
        "cheap ops in layer 3 and outside the layers, every op a short stretch at a time in \
         layers 0-2"
    );
    // The smallest plan that recomputes no stretch at a time.
    let whole = fit(&g, Some(1586176), both).unwrap();
    assert_eq!(whole.total_bytes(), 1586176);
    assert_eq!(
        whole.recompute.to_string(),
        "ops that cost up to 16 FLOP a byte freed in layers 2-3 and outside the layers, \
         ops that cost up to 256 FLOP a byte freed in layers 0-1"
    );
    assert_eq!(whole.lowered.as_ref().unwrap().values, 31);
    assert_eq!(whole.quantized.as_ref().unwrap().states.len(), 76);
    let fit = fit(&g, Some(1700000), both).unwrap();
    assert_eq!(fit.total_bytes(), 1626624);
    assert_eq!(
        fit.recompute.to_string(),
        "cheap ops in layers 2-3 and outside the layers, every op in layers 0-1"
    );
}

/// A step with no recomputation and its updates moved up computes what
/// the original graph does. Recomputing everything only adds nodes in
/// the recompute phase.
#[test]
fn rewrite_keeps_outputs_and_updates() {
    let g = tiny();
    let same = rewrite(&g, &[], Target::Cpu);
    same.validate().unwrap();
    assert_eq!(same.outputs.len(), g.outputs.len());
    assert!(same.nodes.len() <= g.nodes.len());
    let all = choose(&g, |_| Tier::All);
    let r = rewrite(&g, &all, Target::Cpu);
    r.validate().unwrap();
    let phases = |g: &Graph, p: Phase| g.nodes.iter().filter(|n| n.origin.phase == p).count();
    for p in [Phase::Backward, Phase::Update] {
        assert_eq!(phases(&r, p), phases(&same, p));
    }
    assert!(phases(&r, Phase::Forward) <= phases(&same, Phase::Forward));
    assert!(phases(&r, Phase::Recompute) > 0);
    assert!(r.nodes.iter().all(|n| n.origin.phase != Phase::Recompute
        || n.origin.scope.starts_with("recompute/")));
}

/// Three adapters of rank 2 that read the same value in each of two layers,
/// between full matrices with more rows than fit in a join with them.
const ADAPTERS: &str = "
const V = 16;  const C = 16;  const L = 2;  const K = 2;  const B = 2;  const T = 4;
model Net {
  param emb: f32[V, C]    = normal(0.5);
  param w:   f32[L, C, C] = normal(0.2);
  param a1:  f32[L, K, C] = normal(0.2);
  param b1:  f32[L, C, K] = normal(0.2);
  param a2:  f32[L, K, C] = normal(0.2);
  param b2:  f32[L, C, K] = normal(0.2);
  param a3:  f32[L, K, C] = normal(0.2);
  param b3:  f32[L, C, K] = normal(0.2);
}
fn forward(m: Net, idx: i32[B, T]) -> f32[B, T, V] {
  var x = m.emb[idx];
  for l in 0..L {
    let h = tanh(x);
    let p = h @ m.w[l].T + (h @ m.a1[l].T) @ m.b1[l].T;
    let q = h @ m.w[l].T + (h @ m.a2[l].T) @ m.b2[l].T;
    let r = h @ m.w[l].T + (h @ m.a3[l].T) @ m.b3[l].T;
    x = x + tanh(p) * tanh(q) + tanh(r);
  }
  return x @ m.emb.T;
}
optimizer Momentum(lr: f32, mu: f32 = 0.9) {
  state u = zeros;
  step(p, g, t) {
    u = mu * u + g;
    p = p - lr * u;
  }
}
train net {
  model     Net;
  data      train = tokens(\"chars.txt\", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer Momentum(lr = 0.1);
  steps     1;
}";

/// For CUDA the updates of adapters that read the same value wait until
/// the gradients of all their matrices are computed, so that one GEMM
/// computes them. They come right after each other and are still written in
/// place. The step of another target keeps its order.
#[test]
fn updates_wait_for_gradients_that_are_joined_for_cuda() {
    let g = step(ADAPTERS);
    let plan = |target| fit_for(&g, None, Allow::default(), target).unwrap();
    let (cpu, gpu, cuda) = (plan(Target::Cpu), plan(Target::Gpu), plan(Target::Cuda));
    assert_eq!(cpu.graph, gpu.graph);
    assert_ne!(cpu.graph, cuda.graph);
    cuda.graph.validate().unwrap();
    assert_eq!(cuda.in_place.done, cuda.in_place.total);
    let gemms = |f: &Fit| {
        let gemm = |k: &&Arc<Kernel>| matches!(k.body, KernelBody::Gemm(_));
        f.program.kernels.iter().filter(gemm).count()
    };
    // Each layer saves 2 of the 3 products with the matrices, 2 of their
    // gradients and 2 parts of the gradient of the value.
    assert_eq!(gemms(&gpu) - gemms(&cuda), 2 * 6);
    let kernels = &cuda.program.kernels;
    for layer in ["1", "0"] {
        let of = |k: &Arc<Kernel>| {
            let scope = &k.origin.scope;
            scope.starts_with("update/a") && scope.ends_with(&format!(".{layer}"))
        };
        let first = kernels.iter().position(of).unwrap();
        // One kernel for each state and one for each matrix.
        assert!(kernels[first..first + 6].iter().all(of), "layer {layer}");
        assert_eq!(kernels.iter().filter(|k| of(k)).count(), 6);
    }
}

/// A cheap value that several matmuls of the backward pass read is computed
/// again once for CUDA, so one GEMM can compute their gradients together.
/// Other targets compute it for each of them.
#[test]
fn matmuls_share_a_recomputed_input_on_cuda() {
    let g = step(&ADAPTERS.replace("let h = tanh(x);", "let h = x * x;"));
    // Each layer computes one, which six matmuls of its backward pass read.
    let copies = |target| {
        let r = rewrite(&g, &choose(&g, |_| Tier::Cheap), target);
        let again = r
            .nodes
            .iter()
            .filter(|n| n.origin.phase == Phase::Recompute);
        let half = Op::Binary(BinaryOp::Mul);
        again
            .filter(|n| n.op == half && n.ty.elems() == 128)
            .count()
    };
    assert_eq!([Target::Cuda, Target::Cpu].map(copies), [2, 12]);
}

/// Every plan of a step with joined matmuls computes the same loss and
/// updates, whatever it recomputes.
#[test]
fn plans_with_joined_gradients_give_the_same_results() {
    let g = step(ADAPTERS);
    let mut env: Env<f64> = Env::new(&g, 3);
    let tokens = |k: usize| Tensor::new([2, 4], (0..8).map(|i| (i * k % 16) as f64).collect());
    env.inputs = [5, 3].map(|k| Some(tokens(k))).to_vec();
    env.scalars = vec![Some(1.0); g.scalars.len()];
    let run = |g: &Graph| {
        let mut env = env.clone();
        let loss = eval_graph(g, &mut env).unwrap().remove(0).data;
        (loss, env.params, env.states)
    };
    let want = run(&g);
    for tier in [Tier::Keep, Tier::Cheap, Tier::All] {
        let r = rewrite(&g, &choose(&g, |_| tier), Target::Cuda);
        r.validate().unwrap();
        assert!(run(&r) == want, "{tier:?}");
        frugl_plan::prepare(&r, Target::Cuda).unwrap();
    }
}

/// A step without a loop, whose sublayers are all in one group. Each widens
/// its input and sums it over four tokens, as a convolution over time does.
fn one_group() -> Graph {
    let sublayer = "{ let h = tanh(x @ m.up);
           let c = h + 0.5 * shift(h, 1, axis = 1) + 0.25 * shift(h, 2, axis = 1);
           x = x + (c * tanh(c)) @ m.down; }";
    let src = format!(
        "const V = 32; const C = 16; const H = 128; const B = 1; const T = 64;
         model M {{ param e: f32[V, C] = normal(0.02); param up: f32[C, H] = normal(0.1);
                    param down: f32[H, C] = normal(0.1); }}
         fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {{
           var x = m.e[idx]; {} return x @ m.e.T;
         }}
         optimizer Sgd(lr: f32) {{ step(p, g, t) {{ p = p - lr * g; }} }}
         train t {{
           model M;
           data train = tokens(\"a\", B, T);
           loss mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
           optimizer Sgd(lr = 0.1);
           steps 1;
         }}",
        sublayer.replace('{', "if 1 == 1 {").repeat(8)
    );
    step(&src)
}

/// Where the values that one group recomputes do not fit at once, the backward
/// pass recomputes a short stretch of it at a time. A budget that fits without
/// that keeps its plan.
#[test]
fn a_small_budget_recomputes_a_short_stretch_at_a_time() {
    let g = one_group();
    for target in [Target::Cpu, Target::Gpu, Target::Cuda] {
        let Err(FitError::TooBig { best, .. }) = fit_for(&g, Some(1), Allow::default(), target)
        else {
            panic!("a 1-byte budget fits")
        };
        // What every op of the group takes at once.
        let marks = choose(&g, |_| Tier::All);
        let whole = prepare(&rewrite(&g, &marks, target), target).unwrap().2;
        let (least, whole) = (
            best.plan.layout.transient_bytes,
            whole.layout.transient_bytes,
        );
        assert!(least < whole / 2, "{target:?}: {least} of {whole}");
        let text = best.recompute.to_string();
        let part = "every op a short stretch at a time outside the layers";
        assert!(text.contains(part), "{target:?}: {text}");
        let again = fit_for(&g, Some(best.total_bytes()), Allow::default(), target).unwrap();
        assert_eq!(again.program, best.program);
        // A reused planner that knows these plans takes none where others fit.
        let mut planner = Planner::new(Cow::Borrowed(&g), target);
        let budget = Some(again.base_bytes * 9 / 10);
        let fresh = planner.fit(budget, Allow::default()).unwrap();
        assert!(fresh.recompute.apart.is_empty(), "{}", fresh.recompute);
        planner.fit(Some(1), Allow::default()).unwrap_err();
        let reused = planner.fit(budget, Allow::default()).unwrap();
        assert_eq!(reused.program, fresh.program);
        assert_eq!(reused.recompute, fresh.recompute);
    }
}

/// The step computes the same loss and updates a stretch at a time.
#[test]
fn short_stretches_give_the_same_results() {
    let g = one_group();
    let mut env: Env<f32> = Env::new(&g, 3);
    let tokens = |k: usize| Tensor::new([1, 64], (0..64).map(|i| (i * k % 32) as f32).collect());
    env.inputs = [5, 3].map(|k| Some(tokens(k))).to_vec();
    env.scalars = vec![Some(1.0); g.scalars.len()];
    let run = |g: &Graph| {
        let mut env = env.clone();
        let loss = eval_graph(g, &mut env).unwrap().remove(0).data;
        (loss, env.params, env.states)
    };
    let want = run(&g);
    for target in [Target::Cpu, Target::Cuda] {
        let Err(FitError::TooBig { best, .. }) = fit_for(&g, Some(1), Allow::default(), target)
        else {
            panic!("a 1-byte budget fits")
        };
        assert!(!best.recompute.apart.is_empty());
        assert!(run(&best.graph) == want, "{target:?}");
    }
}

/// examples/tiny with these layers on `rows` texts.
fn tiny_with(layers: usize, rows: usize) -> String {
    include_str!("../../../examples/tiny/tiny.frugl")
        .replacen("const L = 2; ", &format!("const L = {layers}; "), 1)
        .replacen("const B = 8; ", &format!("const B = {rows}; "), 1)
}

/// The inputs of the layers wait in host memory also where the attention is not
/// large enough to be cut. A step on many short texts keeps as much as one on a
/// long text.
#[test]
fn inputs_of_the_layers_wait_on_the_host_for_short_texts() {
    let g = example_step(&tiny_with(16, 512));
    let Err(FitError::TooBig { best, .. }) = fit_for(&g, Some(1), Allow::default(), Target::Cuda)
    else {
        panic!("a 1-byte budget fits")
    };
    let budget = best.total_bytes() * 6 / 10;
    let Ok(fit) = fit_for(&g, Some(budget), Allow::default(), Target::Cuda) else {
        panic!("{budget} bytes do not fit")
    };
    assert!(fit.rows.is_none());
    let inputs = 14 * 512 * 16 * 32 * 4;
    let values = fit.hosted.as_ref().map_or(0, |h| h.values);
    assert!(values >= inputs, "{values} of {inputs}");
    // Not in more than the computer has to spare.
    let spare = Some(inputs / 2);
    let mut p = Planner::new(Cow::Borrowed(&g), Target::Cuda).spare(spare);
    let fit = p.fit_as_allowed(Some(budget), Allow::default());
    assert!(matches!(fit, Err(FitError::TooBig { .. })));
}

/// [`tiny_with`] these layers, each of which runs on `rows` texts at a time, all
/// 8 parts of the batch before the next layer.
fn tiny_in_parts(layers: usize, rows: usize) -> String {
    include_str!("tiny_in_parts.frugl")
        .replacen("const L = 2; ", &format!("const L = {layers}; "), 1)
        .replacen("const B = 8; ", &format!("const B = {rows}; "), 1)
}

/// The values that wait may take as much host memory as `--host-memory` gives,
/// also where that is more than 1.5 times the budget.
#[test]
fn values_wait_in_the_host_memory_that_is_there() {
    let g = example_step(&tiny_in_parts(16, 64));
    let budget = 8 << 20;
    let mut p = Planner::new(Cow::Borrowed(&g), Target::Cuda);
    p.host_memory(Some(1 << 30));
    let Ok(fit) = p.fit_as_allowed(Some(budget), Allow::default()) else {
        panic!("{budget} bytes do not fit")
    };
    // The inputs of 15 layers, 1 MiB each.
    let values = fit.hosted.as_ref().map_or(0, |h| h.values);
    assert!(values >= 15 << 20 && values > budget * 3 / 2, "{values}");
}

/// The gradients that wait in host memory while other rows of a layer run are
/// done before those of the next layer, so all layers use the same memory. Only
/// the gradients of the params themselves wait for the update.
#[test]
fn gradients_of_all_layers_wait_in_the_same_host_memory() {
    let bytes = |layers: usize| {
        let g = example_step(&tiny_in_parts(layers, 1));
        let states = Waiting::in_memory(g.states.iter().map(|s| s.name.clone()).collect());
        let (p, ..) = prepare_waiting(&g, Target::Cuda, &states, 0).unwrap();
        let temps = p.host.iter().map(|&b| p.buffer(b));
        let temps = temps.filter(|b| b.kind == BufKind::Temp);
        temps.map(|b| b.bytes()).sum::<u64>()
    };
    let (few, many) = (bytes(4), bytes(8));
    // The gradients of a layer that take 1 KiB: qkv_w, attn_w, fc_w and proj_w.
    let layer = 12 * 32 * 32 * 4;
    assert_eq!(many - few, 4 * layer, "{few} for 4 layers, {many} for 8");
}

const BF16: Allow = Allow {
    activations: Some(DType::BF16),
    optimizer: None,
};

/// A step that fits keeps every value in f32 even where bf16 is allowed
/// and gets the same plan as without the permission.
#[test]
fn lowering_is_used_only_when_needed() {
    let g = tiny();
    let base = fit(&g, None, Allow::default()).unwrap();
    for budget in [None, Some(base.total_bytes())] {
        let f = fit(&g, budget, BF16).unwrap();
        assert!(f.lowered.is_none());
        assert_eq!(f.graph, base.graph);
        assert_eq!(f.program, base.program);
        assert_eq!(f.plan.layout, base.plan.layout);
    }
}

/// Below the smallest f32 plan, only a plan with activations in bf16
/// fits and only if the program allows it. Without the permission, the
/// error says that bf16 would fit.
#[test]
fn lowering_is_used_only_when_allowed() {
    let g = tiny();
    let Err(FitError::TooBig { best, .. }) = fit(&g, Some(1), Allow::default()) else {
        panic!("a budget of 1 byte fits")
    };
    let budget = best.total_bytes() - 1;
    let e = fit(&g, Some(budget), Allow::default()).unwrap_err();
    let FitError::TooBig { more, .. } = &e else {
        panic!("{e}")
    };
    let with = more
        .iter()
        .find(|m| m.0 == BF16)
        .unwrap()
        .1
        .as_ref()
        .unwrap();
    assert!(with.total_bytes() <= budget);
    assert!(
        e.to_string()
            .contains("\n  with `allow store bf16 for activations` it fits: "),
        "{e}"
    );
    let f = fit(&g, Some(budget), BF16).unwrap();
    assert!(f.total_bytes() <= budget);
    assert_eq!(f.graph, with.graph);
    let l = f.lowered.as_ref().unwrap();
    assert_eq!(l.dtype, DType::BF16);
    assert!(l.f32_bytes > f.total_bytes());
    assert!(
        f.describe()
            .unwrap()
            .contains("stored in bf16 for the backward pass: ")
    );
    // bf16 values are only made by casts and views, each lowered value
    // has a bf16 buffer, and every f32 value is still computed in f32.
    f.graph.validate().unwrap();
    for n in &f.graph.nodes {
        if n.ty.dtype == DType::BF16 {
            assert!(matches!(n.op, Op::Cast) || is_view(&n.op), "{:?}", n.op);
        }
    }
    let bufs = f
        .program
        .buffers
        .iter()
        .filter(|b| b.dtype == DType::BF16)
        .count();
    assert_eq!(bufs, l.values);
}

fn is_view(op: &Op) -> bool {
    matches!(
        op,
        Op::Reshape | Op::Permute(_) | Op::Broadcast | Op::Slice { .. }
    )
}

/// The quick search gives a plan in every budget in which the full one does,
/// wherever it starts, and the plan without recomputation if that fits.
#[test]
fn the_quick_search_finds_a_plan_that_fits() {
    let g = tiny();
    let near = |budget: u64, share: f64| {
        let mut planner = Planner::new(Cow::Borrowed(&g), Target::Cuda);
        planner.near(budget, Allow::default(), share).unwrap()
    };
    let first = |budget: Option<u64>| {
        let mut planner = Planner::new(Cow::Borrowed(&g), Target::Cuda);
        planner.first(budget, Allow::default()).unwrap()
    };
    let base = first(None).unwrap();
    assert_eq!(near(base.total_bytes(), 0.5).unwrap().graph, base.graph);
    let mut budget = base.total_bytes() - 1;
    let mut plans = 0;
    while let Some(f) = first(Some(budget)) {
        for share in [0.0, 0.1, 5.0] {
            let quick = near(budget, share).unwrap();
            quick.graph.validate().unwrap();
            assert!(quick.total_bytes() <= budget);
            assert!(quick.flops >= f.flops);
        }
        plans += 1;
        budget = f.total_bytes() - 1;
    }
    assert!(plans >= 2, "{plans}");
    assert!(near(budget, 0.1).is_none());
}

/// As the budget shrinks, each plan is the one with the least extra work
/// that fits: a plan that stores activations in bf16 is chosen only when
/// every f32 plan that fits needs more work. Otherwise the plan is the
/// one chosen without the permission.
#[test]
fn the_cheapest_plan_that_fits_is_chosen() {
    let g = tiny();
    let mut budget = fit(&g, None, Allow::default()).unwrap().total_bytes();
    let (mut f32_plans, mut bf16_plans) = (0, 0);
    while let Ok(a) = fit(&g, Some(budget), BF16) {
        let f = fit(&g, Some(budget), Allow::default());
        match (&a.lowered, &f) {
            (None, Ok(f)) => {
                assert_eq!(a.graph, f.graph);
                f32_plans += 1;
            }
            (Some(_), Ok(f)) => {
                assert!(a.extra_flops() < f.extra_flops());
                bf16_plans += 1;
            }
            (Some(_), Err(_)) => bf16_plans += 1,
            (None, Err(e)) => panic!("{e}"),
        }
        budget = a.total_bytes() - 1;
    }
    assert!(
        f32_plans >= 2 && bf16_plans >= 2,
        "{f32_plans} {bf16_plans}"
    );
}

const INT8: Allow = Allow {
    activations: None,
    optimizer: Some(DType::I8),
};

/// A step that fits keeps its optimizer state in f32 even where int8 is
/// allowed and gets the same plan as without the permission.
#[test]
fn int8_state_is_used_only_when_needed() {
    let g = tiny();
    let base = fit(&g, None, Allow::default()).unwrap();
    // The smallest f32 plan before those that recompute a stretch at a time,
    // which come after int8.
    let mut best = base.clone();
    while let Ok(f) = fit(&g, Some(best.total_bytes() - 1), Allow::default())
        && f.recompute.apart.is_empty()
    {
        best = f;
    }
    for budget in [None, Some(base.total_bytes())] {
        let f = fit(&g, budget, INT8).unwrap();
        assert!(f.quantized.is_none());
        assert_eq!(f.graph, base.graph);
        assert_eq!(f.program, base.program);
        assert_eq!(f.plan.layout, base.plan.layout);
    }
    let budget = best.total_bytes();
    let (a, b) = (
        fit(&g, Some(budget), INT8),
        fit(&g, Some(budget), Allow::default()),
    );
    assert!(a.unwrap().quantized.is_none());
    assert_eq!(b.unwrap().total_bytes(), best.total_bytes());
}

/// Below the smallest f32 plan, a plan with optimizer state in int8 fits
/// and only if the program allows it. Without the permission, the error
/// says that int8 would fit. Each state becomes i8 codes and f32 scales.
/// No f32 copy of a whole state is stored.
#[test]
fn int8_state_is_used_only_when_allowed() {
    let g = tiny();
    let Err(FitError::TooBig { best, .. }) = fit(&g, Some(1), Allow::default()) else {
        panic!("a budget of 1 byte fits")
    };
    let budget = best.total_bytes() - 1;
    let e = fit(&g, Some(budget), Allow::default()).unwrap_err();
    let FitError::TooBig { more, .. } = &e else {
        panic!("{e}")
    };
    let with = more
        .iter()
        .find(|m| m.0 == INT8)
        .unwrap()
        .1
        .as_ref()
        .unwrap();
    assert!(
        e.to_string()
            .contains("\n  with `allow store int8 for optimizer` it fits: "),
        "{e}"
    );
    assert!(!e.to_string().contains("smallest budget that fits"), "{e}");
    let f = fit(&g, Some(budget), INT8).unwrap();
    assert!(f.total_bytes() <= budget);
    assert_eq!(f.graph, with.graph);
    assert!(f.lowered.is_none());
    f.graph.validate().unwrap();
    let q = f.quantized.as_ref().unwrap();
    assert_eq!(q.states.len(), g.states.len());
    assert!(q.f32_bytes > f.total_bytes() && q.flops > 0);
    assert!(
        f.describe()
            .unwrap()
            .contains("optimizer state stored in int8: 56 states, ")
    );
    for s in &q.states {
        let n: usize = s.shape.iter().product();
        assert_eq!(f.graph.states[s.codes as usize].ty.elems(), n);
        assert_eq!(f.graph.states[s.codes as usize].ty.dtype, DType::I8);
        assert_eq!(f.graph.states[s.scales as usize].ty.elems(), n / s.block);
        assert!(s.block <= 256 && n.is_multiple_of(s.block));
    }
    for n in &f.graph.nodes {
        if n.ty.dtype == DType::I8 {
            assert!(matches!(n.op, Op::Cast | Op::State(_)), "{:?}", n.op);
        }
    }
    // The f32 temp buffers of the updates are the new scales, never a
    // whole state.
    let scales: Vec<usize> = q
        .states
        .iter()
        .map(|s| s.shape.iter().product::<usize>() / s.block)
        .collect();
    for b in &f.program.buffers {
        if b.kind == frugl_sched::BufKind::Temp
            && b.origin.phase == Phase::Update
            && b.dtype == DType::F32
        {
            assert!(scales.contains(&b.elems), "{} {}", b.name, b.elems);
        }
    }
}

/// The training step of `src` and the names of its forward ops that the
/// backward pass computes where it reads them.
fn inlined(src: &str, target: Target) -> (Graph, Vec<String>) {
    let fwd = text::parse(src).unwrap();
    let g = build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph;
    let marks = inline(&g, target);
    let ops = (g.nodes.iter().zip(marks)).filter(|x| x.1);
    let ops = ops.map(|(n, _)| n.op.name().to_string()).collect();
    (g, ops)
}

/// The backward pass of a SwiGLU layer reads the gate, the tanh of half of
/// it, the sigmoid and the SiLU. The last two are a few ops on the first
/// two, so a step planned without a budget does not keep them. It has no
/// more kernels for it.
#[test]
fn a_swiglu_layer_keeps_only_the_gate_and_its_tanh() {
    let src = include_str!("../../frugl-codegen-c/tests/graphs/swiglu.fgir");
    let (g, ops) = inlined(src, Target::Cpu);
    assert_eq!(ops, ["mul", "add", "mul"]);
    for target in [Target::Cpu, Target::Gpu, Target::Cuda] {
        let keep = rewrite(&g, &[], target);
        let (p, _, _) = prepare(&keep, target).unwrap();
        let f = fit_for(&g, None, Allow::default(), target).unwrap();
        assert!(f.recompute.is_empty());
        assert!(f.program.kernels.len() <= p.kernels.len(), "{target:?}");
        // The values of the layer that its backward pass reads.
        let kept = |p: &KernelProgram| {
            let l = liveness(p);
            let end = (p.kernels.iter())
                .rposition(|k| k.origin.phase == Phase::Forward)
                .unwrap();
            let kept = |iv: &frugl_plan::Interval| iv.first <= end && iv.last > end + 1;
            (p.buffers.iter().zip(&l.live))
                .filter(|(b, iv)| b.elems == 96 && iv.as_ref().is_some_and(kept))
                .count()
        };
        // CUDA computes the tanh again as well.
        let fewer = if target == Target::Cuda { 3 } else { 2 };
        assert_eq!(kept(&p), kept(&f.program) + fewer, "{target:?}");
    }
}

/// A value stays a buffer when computing it again would cost more than a
/// few ops on values that are there anyway.
#[test]
fn values_that_are_not_free_to_compute_are_kept() {
    let head = "param w: f32[8,8] = normal(0.5)\ninput x: f32[8,8]\n\
        %x = input(x) : f32[8,8]\n%w = param(w) : f32[8,8]\n\
        %h = const(0.5) : f32[8,8]\n%z = matmul(%x, %w) : f32[8,8]\n";
    let tail = "%loss = reduce_sum(%l, axes=[0,1]) : f32[]\noutput loss = %loss\n";
    for (name, body, want) in [
        (
            // The backward pass reads %z and %v.
            "read with its argument",
            "%v = add(%z, %h) : f32[8,8]\n%l = mul(%z, %v) : f32[8,8]\n",
            vec!["add"],
        ),
        (
            // It reads %v, but %z only to compute it.
            "from a value that is not kept",
            "%v = add(%z, %h) : f32[8,8]\n%l = mul(%v, %v) : f32[8,8]\n",
            vec![],
        ),
        (
            // That keeps %v, so %n is computed from %z and %v.
            "read by a matmul",
            "%v = add(%z, %h) : f32[8,8]\n%m = matmul(%v, %x) : f32[8,8]\n\
             %n = mul(%z, %v) : f32[8,8]\n%k = mul(%m, %n) : f32[8,8]\n\
             %l = mul(%k, %x) : f32[8,8]\n",
            vec!["mul"],
        ),
        (
            "a costly op",
            "%v = exp(%z) : f32[8,8]\n%l = mul(%z, %v) : f32[8,8]\n",
            vec![],
        ),
        (
            "an output",
            "%v = add(%z, %h) : f32[8,8]\n%l = mul(%z, %v) : f32[8,8]\noutput v = %v\n",
            vec![],
        ),
        (
            // The update of %w would have to wait for it.
            "from a param that trains",
            "%v = add(%w, %h) : f32[8,8]\n%l = mul(%z, %v) : f32[8,8]\n",
            vec![],
        ),
    ] {
        let (_, ops) = inlined(&format!("{head}{body}{tail}"), Target::Cpu);
        assert_eq!(ops, want, "{name}");
    }
}

/// On CUDA the backward pass of a gelu computes the tanh again from the
/// input, so the layer keeps its input and nothing else.
#[test]
fn a_gelu_keeps_only_its_input_on_cuda() {
    let src = "param w: f32[8,8] = normal(0.5)\ninput x: f32[8,8]\n\
        %x = input(x) : f32[8,8]\n%w = param(w) : f32[8,8]\n\
        %h = const(0.5) : f32[8,8]\n%c = const(0.044715) : f32[8,8]\n\
        %z = matmul(%x, %w) : f32[8,8]\n%z2 = mul(%z, %z) : f32[8,8]\n\
        %z3 = mul(%z2, %z) : f32[8,8]\n%c3 = mul(%z3, %c) : f32[8,8]\n\
        %u = add(%z, %c3) : f32[8,8]\n%t = tanh(%u) : f32[8,8]\n\
        %s = add(%t, %h) : f32[8,8]\n%y = mul(%z, %s) : f32[8,8]\n\
        %m = matmul(%y, %x) : f32[8,8]\n%l = mul(%m, %m) : f32[8,8]\n\
        %loss = reduce_sum(%l, axes=[0,1]) : f32[]\noutput loss = %loss\n";
    let has_tanh = |target| inlined(src, target).1.iter().any(|op| op == "tanh");
    assert!(has_tanh(Target::Cuda));
    assert!(!has_tanh(Target::Cpu) && !has_tanh(Target::Gpu));
}

#[test]
fn a_step_that_no_computer_can_address_is_an_error() {
    let n = 1usize << 60;
    let mut src = String::new();
    for p in ["a", "b", "c", "d"] {
        src += &format!("param {p}: f32[{n}] = zeros\n%{p} = param({p}) : f32[{n}]\n");
    }
    src += &format!(
        "%x = mul(%a, %b) : f32[{n}]\n%y = mul(%c, %d) : f32[{n}]\n%z = add(%x, %y) : f32[{n}]\n\
         %l = reduce_sum(%z, axes=[0]) : f32[]\noutput loss = %l\n"
    );
    let fwd = text::parse(&src).unwrap();
    let step = build_step(&fwd, "loss", Optimizer::adamw()).unwrap().graph;
    let allow = Allow {
        activations: Some(DType::BF16),
        optimizer: Some(DType::I8),
    };
    for g in [&fwd, &step] {
        for budget in [None, Some(1 << 30), Some(u64::MAX)] {
            for target in [Target::Cpu, Target::Gpu, Target::Cuda] {
                let e = fit_for(g, budget, allow, target).unwrap_err();
                assert!(matches!(e, FitError::Schedule(_)), "{e}");
                assert_eq!(
                    e.to_string(),
                    "the program needs more memory than a computer can address"
                );
            }
        }
    }
}

/// The matrices take 192 TiB, which can be planned, but their product takes
/// 2^67 FLOP.
#[test]
fn flops_that_do_not_fit_in_64_bits_are_the_most_that_do() {
    let n = 1usize << 22;
    let g = text::parse(&format!(
        "input a: f32[{n},{n}]\n%a = input(a) : f32[{n},{n}]\n\
         %b = matmul(%a, %a) : f32[{n},{n}]\n%c = matmul(%b, %a) : f32[{n},{n}]\noutput c = %c\n"
    ))
    .unwrap();
    let f = fit(&g, None, Allow::default()).unwrap();
    assert_eq!((f.flops, f.total_bytes()), (u64::MAX, 3 << 46));
}

/// The gradient of the first layer of this MLP reads `w2` after the gradient
/// of `w2` is complete. The update of `w2` waits for that read, so it needs
/// no copy.
#[test]
fn an_update_waits_for_the_last_read_of_its_param() {
    let g = text::parse(include_str!("../../../docs/compiler/mlp.fgir")).unwrap();
    for target in [Target::Cpu, Target::Gpu, Target::Cuda] {
        let f = fit_for(&g, None, Allow::default(), target).unwrap();
        assert_eq!((f.in_place.done, f.in_place.total), (4, 4), "{target:?}");
    }
}

/// Every example plans on each target, without a budget and with one that
/// makes it recompute. [`prepare`] verifies each plan that the search tries.
#[test]
fn every_example_has_a_plan_that_verifies() {
    let mut left = vec![PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples"
    ))];
    let mut graphs = Vec::new();
    while let Some(path) = left.pop() {
        if path.is_dir() {
            left.extend(std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
            continue;
        }
        let read = || std::fs::read_to_string(&path).unwrap();
        match path.extension().and_then(|e| e.to_str()) {
            Some("fgir") => graphs.push((path.clone(), text::parse(&read()).unwrap())),
            Some("frugl") => graphs.push((path.clone(), example_step(&read()))),
            _ => {}
        }
    }
    assert!(graphs.len() > 20, "{} examples", graphs.len());
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            s.spawn(|| {
                while let Some((path, g)) = graphs.get(next.fetch_add(1, Relaxed)) {
                    let half = Target::CudaF16 { least: 1 };
                    for target in [Target::Cpu, Target::Gpu, Target::Cuda, half] {
                        let whole = match fit_for(g, None, Allow::default(), target) {
                            Ok(whole) => whole,
                            // Only the CPU and CUDA have a conv2d.
                            Err(FitError::Schedule(_)) if target == Target::Gpu => continue,
                            Err(e) => panic!("{} for {target:?}: {e}", path.display()),
                        };
                        // The search for f16 takes a minute for the largest steps.
                        if target == half && g.nodes.len() > 10_000 {
                            continue;
                        }
                        let budget = Some(whole.total_bytes() * 7 / 10);
                        match fit_for(g, budget, Allow::default(), target) {
                            Ok(_) | Err(FitError::TooBig { .. }) => {}
                            Err(e) => panic!("{} for {target:?}: {e}", path.display()),
                        }
                    }
                }
            });
        }
    });
}

/// The plan of a small copy recomputes, cuts and stores what the plan of the
/// program does.
#[test]
fn a_small_copy_is_planned_like_the_program() {
    let src = include_str!("../../frugl-train/tests/models/stories.frugl");
    let whole = example_step(src);
    let small = frugl_front::shrink(src, 300_000, || true).unwrap();
    let small = frugl_autodiff::build_template_step(
        &small.graph,
        "loss",
        &small.step.as_ref().unwrap().graph,
    );
    let small = small.unwrap().graph;
    let allow = Allow {
        activations: Some(DType::BF16),
        optimizer: Some(DType::I8),
    };
    let least = match fit(&whole, Some(1), allow) {
        Err(FitError::TooBig { best, .. }) => *best,
        other => panic!("{other:?}"),
    };
    let like = fit_like(&small, &least).unwrap();
    assert!(least.pieces.is_some() && least.lowered.is_some() && least.quantized.is_some());
    assert!(like.pieces.is_some() && like.lowered.is_some() && like.quantized.is_some());
    assert_eq!(like.recompute, least.recompute);
    // Without a budget nothing is recomputed, cut or lowered.
    let plain = fit(&whole, None, Allow::default()).unwrap();
    let like = fit_like(&small, &plain).unwrap();
    assert!(like.pieces.is_none() && like.lowered.is_none() && like.quantized.is_none());
}

/// A convolution has at most 2^60 multiply-adds, so its FLOPs fit.
#[test]
fn the_flops_of_a_large_convolution_are_counted() {
    let flops = |x: [usize; 4], w: [usize; 4], y: [usize; 4]| {
        let src = format!(
            "input x: f32{x:?}\ninput w: f32{w:?}\n%x = input(x) : f32{x:?}\n\
             %w = input(w) : f32{w:?}\n%y = conv2d(%x, %w, stride=1) : f32{y:?}\n\
             output y = %y\n"
        );
        frugl_plan::flops(&text::parse(&src.replace(", ", ",")).unwrap())
    };
    let n = 1 << 30;
    assert_eq!(flops([1, n, 1, 1], [n, n, 1, 1], [1, n, 1, 1]), 1 << 61);
}

/// A value that a kernel reads twice is looked at once, also when what it is
/// made of is read twice as well.
#[test]
fn an_optimizer_that_squares_a_value_many_times_plans() {
    let src = include_str!("../../../examples/tiny/tiny.frugl");
    let mh = "let mh = m";
    assert!(src.contains(mh));
    let squares = format!("for i in 0..60 {{ v = v * v; }}\n    {mh}");
    let f = fit(&step(&src.replace(mh, &squares)), None, Allow::default()).unwrap();
    let label = |k: &Kernel| k.label.matches("mul").count() > 60;
    assert!(f.program.kernels.iter().any(|k| label(k)));
}

/// The same for the values of a forward pass, their gradients and a sum over
/// the rows of such a value.
#[test]
fn a_long_chain_plans() {
    let src = include_str!("../../../examples/tiny/tiny.frugl");
    let end = "  return layernorm(x, m.lnf_w";
    assert!(src.contains(end));
    for chain in [
        "for i in 0..60 { x = x * (1.5 - 0.5 * x * x); }",
        "var y = tanh(m.wte);
         for i in 0..60 { y = y * y; }
         x = x + sum((y > 0.5) as f32, axis = 0);",
    ] {
        let g = step(&src.replace(end, &format!("{chain}\n{end}")));
        for target in [Target::Cpu, Target::Cuda] {
            fit_for(&g, None, Allow::default(), target).unwrap();
        }
    }
}
