//! Whole training steps: the MLP example against its hand-written backward
//! pass and AdamW against a hand computation.

use frugl_autodiff::{Optimizer, build_step, split_params};
use frugl_interp::{Env, Tensor, eval_graph, eval_nodes};
use frugl_ir::{Graph, Leaf, text};

const MLP: &str = include_str!("../../../docs/compiler/mlp.fgir");
const MLP_FORWARD: &str = include_str!("../../../docs/compiler/mlp_forward.fgir");

fn bind(g: &Graph, env: &mut Env<f64>, name: &str, vals: &[f64]) {
    let ty = g.leaf_type(g.lookup(name).unwrap()).unwrap();
    env.set(g, name, Tensor::from_f64(ty.shape, vals)).unwrap();
}

#[test]
fn mlp_step_matches_the_hand_written_backward_pass() {
    let hand = text::parse(MLP).unwrap();
    let step = build_step(&text::parse(MLP_FORWARD).unwrap(), "loss", Optimizer::Sgd).unwrap();
    let g = &step.graph;
    assert!(g.validate().is_ok());
    let round_trip = text::parse(&text::print(g)).unwrap();
    assert_eq!(&round_trip, g);

    let mut runs = Vec::new();
    for g in [&hand, g] {
        let mut env = Env::<f64>::new(g, 0);
        bind(g, &mut env, "x", &[1.0, 2.0, 0.0, 0.0, -1.0, 1.0]);
        bind(g, &mut env, "y", &[7.0, 1.5, 1.0, 2.0]);
        bind(g, &mut env, "lr", &[0.5]);
        let vals = eval_nodes(g, &env).unwrap();
        eval_graph(g, &mut env).unwrap();
        runs.push((env, vals));
    }
    let (hand_env, hand_vals) = &runs[0];
    let (env, vals) = &runs[1];
    for (p, d) in &step.grads {
        let name = &g.params[*p as usize].name;
        let want = &hand_vals[hand.output(&format!("d{name}")).unwrap().index()];
        assert_eq!(&vals[d.index()], want, "gradient of {name}");
        let leaf = Leaf::Param(*p);
        assert_eq!(
            env.get(g, leaf),
            hand_env.get(&hand, leaf),
            "update of {name}"
        );
    }
    assert_eq!(step.grads.len(), 4);
}

#[test]
fn adamw_matches_a_hand_computation() {
    let src = "param w: f32[3] = [0.5, -1, 2]\ninput x: f32[3]\n%w = param(w) : f32[3]\n\
               %x = input(x) : f32[3]\n%p = mul(%w, %x) : f32[3]\n%l = reduce_sum(%p, axes=[0]) : f32[]\n\
               output loss = %l\n";
    let (b1, b2, eps, wd, lr) = (0.9, 0.999, 1e-8, 0.1, 0.01);
    let opt = Optimizer::AdamW {
        beta1: b1,
        beta2: b2,
        eps,
        weight_decay: wd,
    };
    let g = build_step(&text::parse(src).unwrap(), "loss", opt)
        .unwrap()
        .graph;
    assert!(g.validate().is_ok());
    let mut env = Env::<f64>::new(&g, 0);
    bind(&g, &mut env, "lr", &[lr]);

    // The gradient of sum(w * x) is x.
    let (mut w, mut m, mut v) = ([0.5, -1.0, 2.0], [0.0; 3], [0.0; 3]);
    for (t, x) in [[1.0, -2.0, 0.5], [0.5, 1.0, -1.0], [-3.0, 0.25, 2.0]]
        .iter()
        .enumerate()
    {
        let t = t as i32 + 1;
        bind(&g, &mut env, "x", x);
        bind(&g, &mut env, "t", &[t as f64]);
        eval_graph(&g, &mut env).unwrap();
        for i in 0..3 {
            m[i] = b1 * m[i] + (1.0 - b1) * x[i];
            v[i] = b2 * v[i] + (1.0 - b2) * x[i] * x[i];
            let mh = m[i] / (1.0 - b1.powi(t));
            let vh = v[i] / (1.0 - b2.powi(t));
            w[i] -= lr * (mh / (vh.sqrt() + eps) + wd * w[i]);
        }
        for (name, want) in [("w", w), ("m.w", m), ("v.w", v)] {
            let got = env.get(&g, g.lookup(name).unwrap()).unwrap().to_f64();
            for (a, b) in got.iter().zip(want) {
                assert!(
                    (a - b).abs() <= 1e-15 * b.abs().max(1.0),
                    "{name} at t={t}: {got:?} vs {want:?}"
                );
            }
        }
    }
}

/// Only the first row of the param is read, by a slice that could split it.
/// No loop may go over its rows.
#[test]
fn a_table_with_too_many_rows_for_layers_is_not_split() {
    let graph = |rows: usize| {
        let src = format!(
            "param w: f32[{rows},2] = zeros\n%w = param(w) : f32[{rows},2]\n\
             %r = slice(%w, start=[0,0], end=[1,2]) : f32[1,2]\n\
             %l = reduce_sum(%r, axes=[0,1]) : f32[]\noutput loss = %l\n"
        );
        text::parse(&src).unwrap()
    };
    assert_eq!(split_params(&graph(100)).params.len(), 101);
    for rows in [(1 << 16) + 1, 1 << 59] {
        let g = graph(rows);
        assert_eq!(split_params(&g), g);
        let step = build_step(&g, "loss", Optimizer::adamw()).unwrap();
        assert!(step.graph.validate().is_ok());
        assert_eq!(step.grads.len(), 1);
    }
}

/// Each tensor of the forward graph is small enough, but the gradient of the
/// shared operand has a matrix for every batch before they are added up.
#[test]
fn a_gradient_too_large_for_a_tensor_is_an_error() {
    let n = 1usize << 21;
    let batched = format!("f32[{n},1,{n}]");
    let cases = [
        (
            format!("f32[{n},{n}]"),
            format!("f32[{n},{n},1]"),
            format!("matmul(%a, %b) : f32[{n},{n},1]"),
        ),
        (
            format!("f32[{n},{n},1]"),
            format!("f32[{n},{n}]"),
            format!("matmul(%a, %b, ta) : {batched}"),
        ),
    ];
    for (a, b, y) in cases {
        let g = text::parse(&format!(
            "param a: {a} = zeros\nparam b: {b} = zeros\n%a = param(a) : {a}\n\
             %b = param(b) : {b}\n%y = {y}\n%l = reduce_sum(%y, axes=[0,1,2]) : f32[]\n\
             output loss = %l\n"
        ))
        .unwrap();
        let e = build_step(&g, "loss", Optimizer::Sgd).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!(
                "%2: the gradient of a matmul operand for every batch: f32[{n},{n},{n}] is \
                 too large: a tensor has at most 2^60 elements"
            )
        );
    }
}
