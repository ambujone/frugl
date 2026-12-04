//! A program's own optimizer, instantiated for every parameter.

use frugl_autodiff::{Optimizer, build_step, build_template_step};
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_ir::{Graph, Leaf, Op, Phase, text};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

fn tiny() -> frugl_front::Module {
    frugl_front::compile(TINY)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", TINY)))
}

/// Runs three steps on fixed batches and returns every param and state by
/// name.
fn train(g: &Graph, lr: f64) -> Vec<(String, Vec<f64>)> {
    let mut env = Env::<f64>::new(g, 7);
    let shape = g.inputs[0].ty.shape.clone();
    let n: usize = shape.iter().product();
    for t in 1..=3 {
        let tok = |k: usize| ((k * 7 + t * 3) % 11) as f64;
        let idx: Vec<f64> = (0..n).map(tok).collect();
        let tgt: Vec<f64> = (1..=n).map(tok).collect();
        env.set(g, "idx", Tensor::from_f64(shape.clone(), &idx))
            .unwrap();
        env.set(g, "tgt", Tensor::from_f64(shape.clone(), &tgt))
            .unwrap();
        env.set(g, "lr", Tensor::from_f64([], &[lr])).unwrap();
        env.set(g, "t", Tensor::from_f64([], &[t as f64])).unwrap();
        eval_graph(g, &mut env).unwrap();
    }
    let params = (0..g.params.len() as u32).map(Leaf::Param);
    let states = (0..g.states.len() as u32).map(Leaf::State);
    let mut out: Vec<(String, Vec<f64>)> = params
        .chain(states)
        .map(|l| {
            let name = g.leaf_name(l).unwrap().to_string();
            (name, env.get(g, l).unwrap().to_f64())
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

#[test]
fn program_adamw_matches_the_built_in_adamw() {
    let m = tiny();
    let step = m.step.unwrap();
    assert_eq!(step.values, [("lr".to_string(), 1e-3)]);
    let ours = build_template_step(&m.graph, "loss", &step.graph).unwrap();
    let builtin = Optimizer::AdamW {
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.1,
    };
    let reference = build_step(&m.graph, "loss", builtin).unwrap();
    let g = &ours.graph;
    g.validate().unwrap();
    assert_eq!(&text::parse(&text::print(g)).unwrap(), g);
    assert_eq!(ours.grads, reference.grads);

    let (got, want) = (train(g, 1e-3), train(&reference.graph, 1e-3));
    let names = |v: &[(String, Vec<f64>)]| v.iter().map(|x| x.0.clone()).collect::<Vec<_>>();
    assert_eq!(names(&got), names(&want));
    assert!(got.iter().any(|(n, _)| n == "m.qkv_w.1"));
    for ((name, a), (_, b)) in got.iter().zip(&want) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-12, "{name}: {x} vs {y}");
        }
    }
}

#[test]
fn values_shared_by_all_params_are_computed_once() {
    let m = tiny();
    let s = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap();
    let g = &s.graph;
    let pows = g
        .nodes
        .iter()
        .filter(|n| n.op == Op::Binary(frugl_ir::BinaryOp::Pow))
        .collect::<Vec<_>>();
    // 1 - b1 ** t and 1 - b2 ** t.
    assert_eq!(pows.len(), 2);
    assert!(pows.iter().all(|n| n.ty.rank() == 0));
    let update: Vec<_> = g
        .nodes
        .iter()
        .filter(|n| n.origin.phase == Phase::Update)
        .collect();
    assert!(update.iter().all(|n| n.origin.span.is_some()));
    assert!(
        update
            .iter()
            .any(|n| n.origin.scope == "update/wte" && n.ty.shape == g.params[0].ty.shape)
    );
}

#[test]
fn steps_with_non_scalar_values_are_rejected() {
    let m = tiny();
    let mut t = m.step.unwrap().graph;
    t.nodes.iter_mut().for_each(|n| {
        if n.ty.rank() == 0 && n.op == Op::Unary(frugl_ir::UnaryOp::Sqrt) {
            n.ty.shape = vec![1];
        }
    });
    let e = build_template_step(&m.graph, "loss", &t).unwrap_err();
    assert!(e.message.contains("scalar"), "{e}");
}
