//! Fitting a training step into a budget: updates moved up, outputs that
//! take over the memory of dying inputs, and recomputation.

use frugl_ir::{Graph, Op, Phase};
use frugl_plan::{FitError, Tier, choose, fit, liveness, plan, rewrite, verify};
use frugl_sched::schedule;

fn step(src: &str) -> Graph {
    let m = frugl_front::compile(src).unwrap();
    frugl_autodiff::build_template_step(&m.graph, "loss", &m.step.unwrap().graph)
        .unwrap()
        .graph
}

fn tiny() -> Graph {
    step(include_str!("../../../examples/tiny/tiny.frugl"))
}

fn transient_bytes(g: &Graph) -> usize {
    let mut p = schedule(g).unwrap();
    frugl_plan::update_in_place(&mut p);
    plan(&p).layout.transient_bytes
}

/// Each update runs as soon as its gradient is complete, so gradients no
/// longer stay alive until the end of the step, and every update is still
/// written in place.
#[test]
fn moving_updates_up_frees_the_gradients() {
    let g = step(include_str!("../../../examples/gpt2-124m/gpt2.frugl"));
    let f = fit(&g, None).unwrap();
    f.graph.validate().unwrap();
    assert!(f.recompute.is_empty());
    assert_eq!(f.graph.updates.len(), g.updates.len());
    assert_eq!((f.in_place.done, f.in_place.total), (444, 444));
    // 551 MiB instead of 623 MiB.
    assert!(f.plan.layout.transient_bytes * 10 < transient_bytes(&g) * 9);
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
/// offset, and the peak counts it once.
#[test]
fn outputs_take_over_dying_inputs() {
    let f = fit(&tiny(), None).unwrap();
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
    let base = fit(&g, None).unwrap();
    let mut budget = base.total_bytes() as u64;
    let mut last = base.flops;
    let mut seen = Vec::new();
    while let Ok(f) = fit(&g, Some(budget)) {
        f.graph.validate().unwrap();
        assert!(f.total_bytes() as u64 <= budget);
        assert!(f.flops >= last);
        assert_eq!(f.base_flops, base.flops);
        assert_eq!(f.base_bytes, base.total_bytes());
        let recomputed = f
            .graph
            .nodes
            .iter()
            .filter(|n| n.origin.phase == Phase::Recompute)
            .count();
        assert_eq!(recomputed, f.recomputed);
        last = f.flops;
        seen.push(f.recompute.to_string());
        budget = f.total_bytes() as u64 - 1;
    }
    assert_eq!(
        seen,
        [
            "nothing",
            "cheap ops in layer 0",
            "cheap ops in layers 0-1",
            "cheap ops in layer 1 and outside the layers, every op in layer 0",
        ]
    );
}

#[test]
fn the_smallest_plan_is_reported() {
    let g = tiny();
    let Err(e) = fit(&g, Some(512 << 10)) else {
        panic!("512 KiB fits")
    };
    let FitError::TooBig { budget, best } = &e else {
        panic!("{e}")
    };
    assert_eq!(*budget, 512 << 10);
    assert!(fit(&g, Some(best.total_bytes() as u64)).is_ok());
    assert!(fit(&g, Some(best.total_bytes() as u64 - 1)).is_err());
    let msg = e.to_string();
    let first = msg.lines().next().unwrap();
    assert!(
        first.starts_with("training step does not fit: budget 512.00 KiB, smallest plan "),
        "{msg}"
    );
    assert!(msg.contains("\n  recomputing cheap ops"), "{msg}");
    assert!(msg.contains("\n  live at the peak:"), "{msg}");
}

/// A step with no recomputation and its updates moved up computes what
/// the original graph does, and recomputing everything only adds nodes in
/// the recompute phase.
#[test]
fn rewrite_keeps_outputs_and_updates() {
    let g = tiny();
    let same = rewrite(&g, &[]);
    same.validate().unwrap();
    assert_eq!(same.outputs.len(), g.outputs.len());
    assert!(same.nodes.len() <= g.nodes.len());
    let all = choose(&g, |_| Tier::All);
    let r = rewrite(&g, &all);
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
