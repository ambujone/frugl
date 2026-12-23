//! The sharpest direction of the loss of examples/tiny while it trains.
//! The largest eigenvalue of the Hessian says how strongly the loss curves
//! along that direction. Power iteration finds both: multiply a vector by the
//! Hessian and scale it to length 1, over and over. Each product is one run
//! of the graph that `hvp` makes. All of it runs in the interpreter in f64.
//!
//!     cargo run --release -p frugl-autodiff --example sharpness

use frugl_autodiff::{build_template_step, hvp, split_params};
use frugl_interp::{Env, Tensor, eval_graph, eval_nodes};
use frugl_ir::{Graph, Leaf, NodeId, Op};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const TEXT: &str = include_str!("../../../examples/tiny/rhymes.txt");

/// The graph of the product of the Hessian of a loss with a vector.
pub struct Hessian {
    pub g: Graph,
    /// The input that holds the vector's part for each param and the node of
    /// the product's part.
    parts: Vec<(String, NodeId)>,
}

impl Hessian {
    /// For the output `loss` of a forward graph.
    pub fn new(forward: &Graph) -> Hessian {
        let mut g = split_params(forward);
        let loss = g.output("loss").unwrap();
        // Every param that nodes read: a stacked one is read by its layers.
        let read = |p: &u32| g.nodes.iter().any(|n| n.op == Op::Param(*p));
        let params: Vec<u32> = (0..g.params.len() as u32).filter(read).collect();
        let wrt: Vec<Leaf> = params.iter().map(|&p| Leaf::Param(p)).collect();
        let names: Vec<String> = params.iter().map(|p| format!("vec.{p}")).collect();
        let mut v = Vec::new();
        for (&p, name) in params.iter().zip(&names) {
            let input = g.add_input(name, g.params[p as usize].ty.clone());
            v.push(g.op(Op::Input(input), &[]));
        }
        let hv = hvp(&mut g, loss, &wrt, &v).expect("the loss can be differentiated twice");
        let parts = names.into_iter().zip(hv.into_iter().map(Option::unwrap));
        let parts = parts.collect();
        Hessian { g, parts }
    }

    /// The number of params.
    pub fn size(&self) -> usize {
        self.parts.iter().map(|p| self.g.ty(p.1).elems()).sum()
    }

    /// The product with `v` at the params and tokens of `env`.
    pub fn times(&self, env: &mut Env<f64>, v: &[f64]) -> Vec<f64> {
        let mut rest = v;
        for (name, node) in &self.parts {
            let ty = self.g.ty(*node);
            let (part, more) = rest.split_at(ty.elems());
            rest = more;
            let part = Tensor::from_f64(ty.shape.clone(), part);
            env.set(&self.g, name, part).unwrap();
        }
        let vals = eval_nodes(&self.g, env).unwrap();
        let parts = self.parts.iter().map(|p| vals[p.1.index()].to_f64());
        parts.flatten().collect()
    }

    /// The largest eigenvalue, its direction and the number of products it
    /// took. It stops when the product differs from `eigenvalue * v` by at
    /// most `tol` of its length.
    pub fn sharpest(&self, env: &mut Env<f64>, tol: f64) -> (f64, Vec<f64>, usize) {
        // Any start will do that is not at a right angle to the direction.
        let mut v: Vec<f64> = (0..self.size()).map(|i| (i as f64).sin()).collect();
        let (mut shift, mut products) = (0.0, 0);
        loop {
            let length = dot(&v, &v).sqrt();
            // A zero product, or two eigenvalues of the same size and opposite
            // sign, never settle: stop after a fixed number of products.
            if length == 0.0 || products == 10_000 {
                return (
                    dot(&v, &self.times(env, &v)) / length.max(f64::MIN_POSITIVE),
                    v,
                    products,
                );
            }
            v.iter_mut().for_each(|x| *x /= length);
            let mut hv = self.times(env, &v);
            products += 1;
            hv.iter_mut().zip(&v).for_each(|(hv, v)| *hv += shift * v);
            let eigenvalue = dot(&v, &hv);
            let off: f64 = (v.iter().zip(&hv))
                .map(|(v, hv)| (hv - eigenvalue * v).powi(2))
                .sum();
            if off.sqrt() <= tol * eigenvalue.abs() {
                if eigenvalue > 0.0 {
                    return (eigenvalue - shift, v, products);
                }
                // The iteration finds the eigenvalue of largest size. If it
                // is negative, add its size to all of them: then the largest
                // one has the largest size too.
                shift = -eigenvalue;
            }
            v = hv;
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn main() {
    let program = frugl_front::compile(TINY).expect("examples/tiny compiles");
    let hessian = Hessian::new(&program.graph);
    let step = build_template_step(&program.graph, "loss", &program.step.unwrap().graph);
    let step = step.expect("examples/tiny trains").graph;

    // One token for each character of the text.
    let mut chars: Vec<char> = TEXT.chars().collect();
    chars.sort_unstable();
    chars.dedup();
    let tokens: Vec<f64> = (TEXT.chars())
        .map(|c| chars.binary_search(&c).unwrap() as f64)
        .collect();
    // Batch `k`: 8 windows of 16 tokens spread over the text.
    let batch = |g: &Graph, env: &mut Env<f64>, k: usize| {
        for (name, shift) in [("idx", 0), ("tgt", 1)] {
            let at =
                |i: usize| tokens[(i / 16 * 211 + k * 37) % (tokens.len() - 17) + i % 16 + shift];
            let vals: Vec<f64> = (0..8 * 16).map(at).collect();
            env.set(g, name, Tensor::from_f64([8, 16], &vals)).unwrap();
        }
    };

    let mut train = Env::<f64>::new(&step, 0);
    let mut probe = Env::<f64>::new(&hessian.g, 0);
    batch(&hessian.g, &mut probe, 0);
    println!("step   loss    largest eigenvalue   products");
    for t in 0..=200 {
        if t % 50 == 0 {
            // The params of the step, always on the first batch.
            probe.params.clone_from(&train.params);
            let (eigenvalue, _, products) = hessian.sharpest(&mut probe, 1e-4);
            let loss = eval_nodes(&hessian.g, &probe).unwrap();
            let loss = loss[hessian.g.output("loss").unwrap().index()].data[0];
            println!("{t:>4}   {loss:.4}   {eigenvalue:>18.3}   {products:>8}");
        }
        batch(&step, &mut train, t);
        let scalar = |v: f64| Tensor::from_f64([], &[v]);
        train.set(&step, "lr", scalar(3e-3)).unwrap();
        train.set(&step, "t", scalar((t + 1) as f64)).unwrap();
        eval_graph(&step, &mut train).unwrap();
    }
}
