//! The half of `torch_search.py` that runs frugl.
//!
//! Reads programs with values for their params and their batch from stdin.
//! Prints for each what `frugl export --torch` writes, the loss and the
//! gradient of every param, computed by the interpreter in f64. `step` is the
//! gradient once more, as the step of `frugl train` with SGD applies it.

use frugl_autodiff::{StepOptions, Template, build_template_step_with, grad};
use frugl_interp::{Env, Tensor, eval_graph, eval_nodes};
use frugl_ir::{BinaryOp, Leaf, NodeId, Op, UnaryOp};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Read as _;

fn main() {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap();
    for case in text.split_terminator('\x01') {
        let out = std::panic::catch_unwind(|| run(case)).unwrap_or_else(|_| Err("a panic".into()));
        match out {
            Ok(out) => print!("{out}\x01"),
            Err(e) => print!("error {e}\x01"),
        }
    }
}

fn almost(x: f64, y: f64) -> bool {
    x != y && (x - y).abs() < 1e-12 * x.abs().max(1.0)
}

fn show(out: &mut String, name: &str, values: impl IntoIterator<Item = f64>) {
    write!(out, "\n{name}").unwrap();
    values
        .into_iter()
        .for_each(|v| write!(out, " {v:?}").unwrap());
}

fn run(case: &str) -> Result<String, String> {
    let (src, values) = case.split_once('\0').ok_or("no values")?;
    let values: HashMap<&str, Vec<f64>> = values
        .lines()
        .filter_map(|line| line.split_once(' '))
        .map(|(name, v)| (name, v.split(' ').map(|v| v.parse().unwrap()).collect()))
        .collect();
    let errors = |e: Vec<_>| frugl_front::render_all(&e, "program", src);
    let m = frugl_front::compile(src).map_err(errors)?;
    let mut out = frugl_front::torch(src, "program").map_err(errors)?.text;
    out.push('\0');

    let mut g = m.graph.clone();
    let loss = g.output("loss").unwrap();
    let wrt: Vec<Leaf> = (0..g.params.len() as u32).map(Leaf::Param).collect();
    let grads = grad(&mut g, loss, &wrt).map_err(|e| e.to_string())?;
    g.validate().map_err(|e| format!("{e:?}"))?;
    let sgd = Template::Each(&m.step.as_ref().unwrap().graph);
    let step = build_template_step_with(&m.graph, "loss", sgd, &[], &StepOptions::default())
        .map_err(|e| e.to_string())?
        .graph;

    let (mut env, mut trained) = (Env::<f64>::new(&g, 0), Env::<f64>::new(&step, 0));
    let params = g.params.iter().map(|p| (&p.name, &p.ty));
    for (name, ty) in params.chain(g.inputs.iter().map(|i| (&i.name, &i.ty))) {
        let x = Tensor::from_f64(ty.shape.clone(), &values[&**name]);
        env.set(&g, name, x.clone()).map_err(|e| e.to_string())?;
        if step.lookup(name).is_some() {
            trained.set(&step, name, x).map_err(|e| e.to_string())?;
        }
    }
    for s in &step.scalars {
        let one = Tensor::full([], 1.0);
        trained
            .set(&step, &s.name, one)
            .map_err(|e| e.to_string())?;
    }
    let vals = eval_nodes(&g, &env).map_err(|e| e.to_string())?;
    eval_graph(&step, &mut trained).map_err(|e| e.to_string())?;

    let all = vals.iter().flat_map(|t| &t.data).filter(|v| v.is_finite());
    let top = all.fold(1.0, |m: f64, v| m.max(v.abs()));
    show(&mut out, "top", [top]);
    // Whether two values that the program or a gradient compares are almost
    // equal, or one that it divides by or takes a root of is almost 0, so
    // that rounding decides.
    let zero = |x: NodeId| vals[x.index()].data.iter().any(|&x| almost(x, 0.0));
    let whole = |x: NodeId| {
        let mut values = vals[x.index()].data.iter();
        values.any(|&x| almost(x, x.round()))
    };
    let close = g.nodes.iter().any(|n| match (&n.op, &n.args[..]) {
        (Op::Binary(b), &[x, y]) if b.is_comparison() => {
            let (x, y) = (&vals[x.index()].data, &vals[y.index()].data);
            x.iter().zip(y).any(|(x, y)| almost(*x, *y))
        }
        (Op::Cast, &[x]) if n.ty.dtype.is_int() => whole(x),
        (Op::Binary(BinaryOp::Div), &[_, x]) => zero(x),
        // A negative number has a power only if the exponent is whole.
        (Op::Binary(BinaryOp::Pow), &[x, y]) => zero(x) || whole(y),
        (Op::Unary(UnaryOp::Sqrt | UnaryOp::Rsqrt | UnaryOp::Recip | UnaryOp::Log), &[x]) => {
            zero(x)
        }
        _ => false,
    });
    show(&mut out, "close", [f64::from(u8::from(close))]);
    show(&mut out, "loss", vals[loss.index()].data.iter().copied());
    for (p, (d, &leaf)) in g.params.iter().zip(grads.iter().zip(&wrt)) {
        match d {
            Some(d) => show(&mut out, &p.name, vals[d.index()].data.iter().copied()),
            None => show(&mut out, &p.name, vec![0.0; p.ty.elems()]),
        }
        let old = env.get(&g, leaf).unwrap();
        let new = trained.get(&step, leaf).unwrap();
        let moved = old.data.iter().zip(&new.data).map(|(a, b)| a - b);
        show(&mut out, &format!("step {}", p.name), moved);
    }
    Ok(out)
}
