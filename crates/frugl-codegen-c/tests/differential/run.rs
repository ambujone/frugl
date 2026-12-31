//! Runs a random program in the interpreter and compares what a backend
//! gives with it.

use crate::program::{Program, STEPS};
use frugl_autodiff::MICRO;
use frugl_interp::{Env, Float, Tensor, eval_graph, eval_nodes};
use frugl_ir::{Graph, NodeId, Op, dropout};

/// What went wrong. `kind` says which comparison failed, so that cutting a
/// program down keeps the failure it has.
#[derive(Debug)]
pub struct Failure {
    pub kind: &'static str,
    pub detail: String,
}

pub fn fail<T>(kind: &'static str, detail: impl ToString) -> Result<T, Failure> {
    Err(Failure {
        kind,
        detail: detail.to_string(),
    })
}

/// The value of a scalar at `step`, counted from 0. With a scalar that
/// counts batches, every second step updates the params.
pub fn scalar(p: &Program, g: &Graph, name: &str, step: usize) -> f64 {
    let batches = 1 + g.scalars.iter().any(|s| s.name == MICRO) as usize;
    if let Some((_, v)) = p.scalars.iter().find(|(n, _)| n == name) {
        return *v;
    }
    match name {
        "lr" if p.exact => 1.0,
        "lr" => 0.05,
        "t" => (step / batches + 1) as f64,
        MICRO => (step % batches + 1) as f64,
        "run" | dropout::SEED => (p.seed & 0xFFFFFF) as f64,
        _ => panic!("no value for the scalar `{name}`"),
    }
}

pub fn bind(p: &Program, g: &Graph, step: usize, env: &mut Env<impl Float>) {
    for i in &g.inputs {
        let t = Tensor::from_f64(i.ty.shape.clone(), &p.feeds[step][&i.name]);
        env.set(g, &i.name, t).unwrap();
    }
    for s in &g.scalars {
        let v = scalar(p, g, &s.name, step);
        env.set(g, &s.name, Tensor::from_f64([], &[v])).unwrap();
    }
}

/// The interpreter's values of `g`, in the order the C driver writes them.
pub fn interpret(p: &Program, g: &Graph) -> Result<Vec<(String, Vec<f64>)>, Failure> {
    interpret_in::<f32>(p, g)
}

/// As [`interpret`], computed in `F`.
pub fn interpret_in<F: Float>(p: &Program, g: &Graph) -> Result<Vec<(String, Vec<f64>)>, Failure> {
    let mut env = Env::<F>::new(g, p.seed);
    let mut out = Vec::new();
    let persistent = |env: &Env<F>, at: usize, out: &mut Vec<(String, Vec<f64>)>| {
        for (q, t) in g.params.iter().zip(&env.params) {
            let Some(t) = t else { continue };
            out.push((format!("{} after step {at}", q.name), t.to_f64()));
        }
        for (s, t) in g.states.iter().zip(&env.states) {
            out.push((format!("{} after step {at}", s.name), t.to_f64()));
        }
    };
    persistent(&env, 0, &mut out);
    for step in 0..STEPS {
        bind(p, g, step, &mut env);
        let outs = match eval_graph(g, &mut env) {
            Ok(o) => o,
            Err(e) => return fail("eval", e),
        };
        for (o, t) in g.outputs.iter().zip(outs) {
            out.push((
                format!("output {} of step {}", o.name, step + 1),
                t.to_f64(),
            ));
        }
        persistent(&env, step + 1, &mut out);
    }
    Ok(out)
}

/// Whether two values are the same f32. With `zeros`, 0 and -0 are too.
pub fn same(a: f64, b: f64, zeros: bool) -> bool {
    let (a, b) = (a as f32, b as f32);
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) || (zeros && a == b)
}

pub fn compare(
    kind: &'static str,
    got: &[Vec<f64>],
    expect: &[(String, Vec<f64>)],
    zeros: bool,
) -> Result<(), Failure> {
    assert_eq!(got.len(), expect.len());
    for (c, (what, r)) in got.iter().zip(expect) {
        assert_eq!(c.len(), r.len(), "{what}");
        if let Some(i) = (0..c.len()).find(|&i| !same(c[i], r[i], zeros)) {
            let (c, r) = (c[i] as f32, r[i] as f32);
            let bits = format!("{:#010x} vs {:#010x}", c.to_bits(), r.to_bits());
            return fail(kind, format!("{what}[{i}]: {c:?} vs {r:?} ({bits})"));
        }
    }
    Ok(())
}

/// Whether f32 holds every product and partial sum of `g` without rounding
/// at every step, whatever the order. The operands of each matmul and sum
/// must be multiples of 1/16 and the sum of the magnitudes, in units of the
/// products, below 2^24. The other nodes must have the same value in f64.
pub fn sums_are_exact(p: &Program, g: &Graph) -> bool {
    const UNIT: f64 = 16.0;
    let (mut narrow, mut wide) = (Env::<f32>::new(g, p.seed), Env::<f64>::new(g, p.seed));
    for step in 0..STEPS {
        bind(p, g, step, &mut narrow);
        bind(p, g, step, &mut wide);
        let (Ok(a), Ok(b)) = (eval_nodes(g, &narrow), eval_nodes(g, &wide)) else {
            return false;
        };
        for (n, (x, y)) in g.nodes.iter().zip(a.iter().zip(&b)) {
            if x.data.iter().zip(&y.data).any(|(&x, &y)| x as f64 != y) {
                return false;
            }
            let size = |x: NodeId| {
                let whole = |v: &f64| (v * UNIT).fract() == 0.0;
                let v = &b[x.index()].data;
                (v.iter().all(whole)).then(|| v.iter().fold(0.0f64, |m, v| m.max(v.abs())) * UNIT)
            };
            let bound = match n.op {
                Op::MatMul { ta, .. } | Op::MatMulAdd { ta, .. } => {
                    let shape = &g.ty(n.args[0]).shape;
                    let k = shape[shape.len() - if ta { 2 } else { 1 }];
                    // An add may join the product, so its result counts too.
                    let acc = n.args.get(2).map_or(Some(0.0), |&acc| size(acc));
                    (size(n.args[0]).zip(size(n.args[1])).zip(acc))
                        .map(|((a, b), acc)| k as f64 * a * b * 2.0 + acc * UNIT)
                }
                Op::Reduce { .. } => size(n.args[0]).map(|a| a * g.ty(n.args[0]).elems() as f64),
                _ => Some(0.0),
            };
            if !bound.is_some_and(|b| b < 16_777_216.0) {
                return false;
            }
        }
        eval_graph(g, &mut narrow).unwrap();
        eval_graph(g, &mut wide).unwrap();
    }
    true
}
