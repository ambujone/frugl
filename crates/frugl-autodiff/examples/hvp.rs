//! The product of the Hessian of the loss of examples/tiny with a vector:
//! how the gradient changes along a direction. Here the direction is the
//! gradient itself, so the product also gives the curvature of the loss
//! along the step that SGD would take. It runs in the interpreter in f64 and
//! compares the product with the difference of two gradients.
//!
//!     cargo run --release -p frugl-autodiff --example hvp

use frugl_autodiff::{grad, hvp, split_params};
use frugl_interp::{Env, Tensor, eval_nodes};
use frugl_ir::{Leaf, NodeId, Op};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const TEXT: &str = include_str!("../../../examples/tiny/rhymes.txt");

fn dot(a: &[Tensor<f64>], b: &[Tensor<f64>]) -> f64 {
    let pairs = a
        .iter()
        .zip(b)
        .flat_map(|(a, b)| a.data.iter().zip(&b.data));
    pairs.map(|(a, b)| a * b).sum()
}

fn main() {
    let program = frugl_front::compile(TINY).expect("examples/tiny compiles");
    let mut g = split_params(&program.graph);
    let loss = g.output("loss").unwrap();

    // Every param that nodes read: a stacked one is read by its layers.
    let read = |p: &u32| g.nodes.iter().any(|n| n.op == Op::Param(*p));
    let params: Vec<u32> = (0..g.params.len() as u32).filter(read).collect();
    let wrt: Vec<Leaf> = params.iter().map(|&p| Leaf::Param(p)).collect();

    // The vector has one input for each param.
    let mut v = Vec::new();
    for &p in &params {
        let (name, ty) = (format!("vec.{p}"), g.params[p as usize].ty.clone());
        let input = g.add_input(&name, ty);
        v.push(g.op(Op::Input(input), &[]));
    }
    let hv = hvp(&mut g, loss, &wrt, &v).expect("the loss can be differentiated twice");
    let d = grad(&mut g, loss, &wrt).expect("the loss can be differentiated");
    let [hv, d] = [hv, d].map(|n| n.into_iter().map(Option::unwrap).collect::<Vec<_>>());

    // One batch: windows of the text, one token for each character.
    let mut chars: Vec<char> = TEXT.chars().collect();
    chars.sort_unstable();
    chars.dedup();
    let tokens: Vec<f64> = (TEXT.chars())
        .map(|c| chars.binary_search(&c).unwrap() as f64)
        .collect();
    let mut env = Env::<f64>::new(&g, 0);
    for (name, shift) in [("idx", 0), ("tgt", 1)] {
        let shape = g.leaf_type(g.lookup(name).unwrap()).unwrap().shape;
        let (rows, len) = (shape[0], shape[1]);
        let at = |i: usize| tokens[i / len * 100 + i % len + shift];
        let batch: Vec<f64> = (0..rows * len).map(at).collect();
        env.set(&g, name, Tensor::from_f64(shape, &batch)).unwrap();
    }
    for &p in &params {
        let zero = Tensor::full(g.params[p as usize].ty.shape.clone(), 0.0);
        env.set(&g, &format!("vec.{p}"), zero).unwrap();
    }

    let eval = |env: &Env<f64>, nodes: &[NodeId]| -> Vec<Tensor<f64>> {
        let vals = eval_nodes(&g, env).unwrap();
        nodes.iter().map(|n| vals[n.index()].clone()).collect()
    };
    let v = eval(&env, &d);
    for (p, v) in params.iter().zip(&v) {
        env.set(&g, &format!("vec.{p}"), v.clone()).unwrap();
    }
    let hv = eval(&env, &hv);

    // The same from two gradients, a small step along the vector apart.
    let eps = 1e-5;
    let moved = |eps: f64| {
        let mut env = env.clone();
        for (&p, v) in params.iter().zip(&v) {
            let mut w = env.get(&g, Leaf::Param(p)).unwrap();
            (w.data.iter_mut().zip(&v.data)).for_each(|(w, v)| *w += eps * v);
            env.set(&g, &g.params[p as usize].name, w).unwrap();
        }
        eval(&env, &d)
    };
    let (hi, lo) = (moved(eps), moved(-eps));
    let mut worst = 0.0f64;
    for ((hv, hi), lo) in hv.iter().zip(&hi).zip(&lo) {
        for ((hv, hi), lo) in hv.data.iter().zip(&hi.data).zip(&lo.data) {
            worst = worst.max((hv - (hi - lo) / (2.0 * eps)).abs());
        }
    }

    let count: usize = v.iter().map(|v| v.data.len()).sum();
    println!("params                          {count}");
    println!(
        "loss                            {:.6}",
        eval(&env, &[loss])[0].data[0]
    );
    println!("length of the gradient v        {:.6}", dot(&v, &v).sqrt());
    println!(
        "length of H v                   {:.6}",
        dot(&hv, &hv).sqrt()
    );
    println!(
        "curvature along v, vHv / vv     {:.6}",
        dot(&v, &hv) / dot(&v, &v)
    );
    println!("H v against two gradients       within {worst:.0e}");
}
