//! What a program with data in columns predicts: the value that its loss
//! compares with a column, and the graph that gives only that.

use frugl_front::{ClauseKind, Item, line_col};
use frugl_ir::{BinaryOp, Graph, Node, NodeId, Op, ParamInfo, ParamSource};

/// The value that the loss of `g`, the graph of the program `src`, compares
/// with a column: the logits of a `cross_entropy` or what the model gives before
/// a column is subtracted. A loss may take a part of it, a function of it or its
/// product with a weight first.
pub fn predicted(src: &str, g: &Graph) -> Result<NodeId, String> {
    let at = |e: &str| format!("line {}: {e}", loss_line(src));
    let g = &once(g);
    let all = reach(g, None);
    let logits = g
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::SoftmaxXent { .. }));
    let pair = match logits {
        Some(n) => Some((n.args[0], n.args[1])),
        None => compared(g, &all),
    };
    let (made, column) = pair.ok_or_else(|| {
        at(
            "the loss compares no prediction with a column: write one such as \
             `loss mean((forward(model, batch.x) - batch.y) ** 2);`",
        )
    })?;
    let rows = g.inputs.first().and_then(|i| i.ty.shape.first());
    let target = &all[column.index()].1;
    // The last value that has a row for each one of the batch and none of the
    // columns to compare with, and that is all that the loss reads of the model.
    let whole = |&n: &NodeId| {
        let (params, inputs) = &all[n.index()];
        // What `made` depends on besides `n`.
        let more = &reach(g, Some(n))[made.index()];
        *params
            && !inputs.is_empty()
            && !inputs.iter().any(|i| target.contains(i))
            && g.ty(n).shape.first() == rows
            && !more.0
            && more.1.iter().all(|i| target.contains(i))
            && apart(g, n)
    };
    let mut before = (0..=made.0).rev().map(NodeId);
    // The columns to compare with can also be some that the model reads.
    let node = before.find(whole).or(Some(made).filter(|&n| apart(g, n)));
    node.ok_or_else(|| {
        at(
            "the loss reads more than one value that the model predicts: \
             let it give all of them in one array and compare that with one column",
        )
    })
}

/// The line of the loss in the program `src`.
fn loss_line(src: &str) -> usize {
    let items = frugl_front::parse(src).map_or(Vec::new(), |p| p.items);
    let clauses = items.into_iter().find_map(|i| match i {
        Item::Train(t) => Some(t.clauses),
        _ => None,
    });
    let mut clauses = clauses.into_iter().flatten();
    let loss = clauses.find(|c| matches!(c.kind, ClauseKind::Loss(_)));
    loss.map_or(1, |c| line_col(src, c.span.lo as usize).0)
}

/// `g` where no node reads the second of two equal ones, such as those of a
/// loss that writes `forward(model, batch.x)` twice. Every node keeps its id.
fn once(g: &Graph) -> Graph {
    let mut g = g.clone();
    let mut first: Vec<NodeId> = Vec::with_capacity(g.nodes.len());
    for k in 0..g.nodes.len() {
        let (before, rest) = g.nodes.split_at_mut(k);
        let n = &mut rest[0];
        n.args.iter_mut().for_each(|a| *a = first[a.index()]);
        let same = |m: &Node| m.op == n.op && m.args == n.args && m.ty == n.ty;
        let same = before.iter().position(same);
        first.push(NodeId(same.unwrap_or(k) as u32));
    }
    g
}

/// Which nodes of `g` its outputs need if the value of `node` is known.
fn needed(g: &Graph, node: NodeId) -> Vec<bool> {
    let mut needed = vec![false; g.nodes.len()];
    (g.outputs.iter()).for_each(|o| needed[o.node.index()] = true);
    for i in (0..g.nodes.len()).rev().filter(|&i| i != node.index()) {
        if needed[i] {
            (g.nodes[i].args.iter()).for_each(|a| needed[a.index()] = true);
        }
    }
    needed
}

/// Whether nothing else that the model makes of the inputs of `node` reaches
/// the loss.
fn apart(g: &Graph, node: NodeId) -> bool {
    let read = &reach(g, None)[node.index()].1;
    let past = reach(g, Some(node));
    let other = |((params, inputs), needed): (&(bool, Vec<u32>), bool)| {
        needed && *params && inputs.iter().any(|i| read.contains(i))
    };
    !past.iter().zip(needed(g, node)).any(other)
}

/// Whether the model ends with `node`: no param meets it or a column after it,
/// but for a sum over all params in the loss.
fn ends(g: &Graph, node: NodeId) -> bool {
    let needed = needed(g, node);
    let mut after = reach(g, Some(node));
    after[node.index()].1.push(u32::MAX);
    for (k, n) in g.nodes.iter().enumerate().skip(node.index() + 1) {
        if n.args
            .iter()
            .any(|a| after[a.index()].1.contains(&u32::MAX))
        {
            after[k].1.push(u32::MAX);
        }
    }
    let meets = |k: usize| after[k].0 && !after[k].1.is_empty() && g.nodes[k].ty.rank() > 0;
    !(0..g.nodes.len()).any(|k| needed[k] && meets(k))
}

/// For each node of `g` whether it depends on a param and the inputs that it
/// depends on. The node `known` counts as one that depends on nothing.
fn reach(g: &Graph, known: Option<NodeId>) -> Vec<(bool, Vec<u32>)> {
    let mut reach: Vec<(bool, Vec<u32>)> = Vec::with_capacity(g.nodes.len());
    for (k, n) in g.nodes.iter().enumerate() {
        let mut r = match n.op {
            Op::Param(_) => (true, Vec::new()),
            Op::Input(i) => (false, vec![i]),
            _ => (false, Vec::new()),
        };
        if known.is_none_or(|n| n.index() != k) {
            for a in &n.args {
                let (params, inputs) = &reach[a.index()];
                r.0 |= params;
                let new: Vec<u32> = inputs
                    .iter()
                    .copied()
                    .filter(|i| !r.1.contains(i))
                    .collect();
                r.1.extend(new);
            }
        }
        reach.push(r);
    }
    reach
}

/// What a loss without `cross_entropy` compares, given what each node depends on:
/// a value of the model and one of columns alone. The loss subtracts one from
/// the other. Or it multiplies them and reads the value of the model once more,
/// as the loss for several labels does. A weight only multiplies.
fn compared(g: &Graph, reach: &[(bool, Vec<u32>)]) -> Option<(NodeId, NodeId)> {
    // The function that first computes with both is the model.
    let both = |(n, r): (&Node, &(bool, Vec<u32>))| {
        (r.0 && !r.1.is_empty()).then(|| call(&n.origin.scope).to_string())
    };
    let model = g.nodes.iter().zip(reach).find_map(both)?;
    let pairs = |op: BinaryOp, inside: bool| {
        let nodes = g.nodes.iter().filter(move |n| n.op == Op::Binary(op));
        let model = &model;
        let nodes =
            nodes.filter(move |n| inside != (model.is_empty() || model != call(&n.origin.scope)));
        let sides = nodes.flat_map(|n| [(n.args[0], n.args[1]), (n.args[1], n.args[0])]);
        sides.filter(|(x, y)| {
            let ((made, from), (other, column)) = (&reach[x.index()], &reach[y.index()]);
            *made && !from.is_empty() && !other && column.iter().any(|i| !from.contains(i))
        })
    };
    let ends = |p: &(NodeId, NodeId)| ends(g, p.0);
    let again = |p: &(NodeId, NodeId)| {
        let needed = needed(g, p.0);
        let reads = |(n, needed): (&Node, bool)| needed && n.args.contains(&p.0);
        g.nodes.iter().zip(needed).filter(|&n| reads(n)).count() > 1
    };
    let sub = BinaryOp::Sub;
    (pairs(sub, false).find(ends))
        .or_else(|| pairs(BinaryOp::Mul, false).find(|p| again(p) && ends(p)))
        // A param can weight the errors.
        .or_else(|| pairs(sub, false).next())
        // One function can hold the model and the loss.
        .or_else(|| pairs(sub, true).find(ends))
}

/// The function that the train block calls, in the scope of a node.
fn call(scope: &str) -> &str {
    scope.split('/').nth(1).unwrap_or("")
}

/// Removes the nodes, params, inputs and scalars that no output and no update
/// of `g` needs. A state of the train block stays as it is then, so it becomes a
/// param.
pub fn prune(g: &mut Graph) {
    if g.updates.is_empty() {
        let first = g.params.len() as u32;
        for s in std::mem::take(&mut g.states) {
            g.params.push(ParamInfo {
                name: s.name,
                ty: s.ty,
                source: ParamSource::Init(s.init),
                stored: None,
            });
        }
        for n in &mut g.nodes {
            if let Op::State(i) = n.op {
                n.op = Op::Param(first + i);
            }
        }
    }
    let mut needed = vec![false; g.nodes.len()];
    let roots = g.outputs.iter().map(|o| o.node);
    for n in roots.chain(g.updates.iter().map(|u| u.value)) {
        needed[n.index()] = true;
    }
    for i in (0..g.nodes.len()).rev() {
        if needed[i] {
            g.nodes[i]
                .args
                .iter()
                .for_each(|a| needed[a.index()] = true);
        }
    }
    let mut params = vec![false; g.params.len()];
    let mut inputs = vec![false; g.inputs.len()];
    let mut scalars = vec![false; g.scalars.len()];
    for (n, _) in g.nodes.iter().zip(&needed).filter(|n| *n.1) {
        match n.op {
            Op::Param(i) => params[i as usize] = true,
            Op::Input(i) => inputs[i as usize] = true,
            Op::Scalar(i) => scalars[i as usize] = true,
            _ => {}
        }
    }
    let places = |kept: &[bool]| -> Vec<u32> {
        let mut n = 0;
        let place = |&k: &bool| {
            n += k as u32;
            n.wrapping_sub(1)
        };
        kept.iter().map(place).collect()
    };
    let nodes = places(&needed);
    let (at_param, at_input, at_scalar) = (places(&params), places(&inputs), places(&scalars));
    let at = |n: NodeId| NodeId(nodes[n.index()]);
    let mut i = 0;
    g.nodes.retain(|_| {
        i += 1;
        needed[i - 1]
    });
    for n in &mut g.nodes {
        n.args.iter_mut().for_each(|a| *a = at(*a));
        match &mut n.op {
            Op::Param(p) => *p = at_param[*p as usize],
            Op::Input(p) => *p = at_input[*p as usize],
            Op::Scalar(p) => *p = at_scalar[*p as usize],
            _ => {}
        }
    }
    g.outputs.iter_mut().for_each(|o| o.node = at(o.node));
    g.updates.iter_mut().for_each(|u| u.value = at(u.value));
    keep(&mut g.params, &params);
    keep(&mut g.inputs, &inputs);
    keep(&mut g.scalars, &scalars);
}

/// Keeps the items of `all` that `kept` marks.
fn keep<T>(all: &mut Vec<T>, kept: &[bool]) {
    let mut kept = kept.iter();
    all.retain(|_| *kept.next().expect("a mark for each item"));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program whose `forward` gives `[B, K]` numbers and whose loss is `loss`.
    fn program(loss: &str) -> String {
        format!(
            "const B = 4; const K = 3;
model M {{
  param a: f32[K, 5] = normal(0.5);
  param b: f32[K, K] = normal(0.5);
  param s: f32[K] = zeros;
}}
fn forward(m: M, x: f32[B, 5], base: f32[B, K]) -> f32[B, K] {{
  let h = tanh(linear(x, m.a)) - base;
  return dropout(linear(h, m.b), 0.5) + 1.0;
}}
fn pinball(z: f32[B], y: f32[B], q: f32) -> f32[B] {{
  return max(q * (y - z), (q - 1.0) * (y - z));
}}
fn softplus[..S](x: f32[..S]) -> f32[..S] {{ return max(x, 0.0) + log(1.0 + exp(-abs(x))); }}
fn all(m: M, x: f32[B, 5], base: f32[B, K], y: f32[B, K]) -> f32 {{
  return mean((forward(m, x, base) - y) ** 2);
}}
train t {{
  model M;
  data train = columns(\"train.safetensors\");
  batch x: f32[B, 5], base: f32[B, K], y: f32[B, K], w: f32[B], label: i32[B];
  loss {loss};
  optimizer AdamW(lr = 1e-3);
  steps 10;
}}
"
        )
    }

    fn find(loss: &str) -> (Graph, Result<NodeId, String>) {
        let src = program(&loss.replace('Z', "forward(model, batch.x, batch.base)"));
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t.frugl", &src)));
        let g = m.graph.eval_mode();
        let node = predicted(&src, &g);
        (g, node)
    }

    #[test]
    fn a_loss_of_many_kinds_shows_what_the_model_gives() {
        for loss in [
            "mean((Z - batch.y) ** 2)",
            "mean(abs(batch.y - Z) * reshape(batch.w, B, 1))",
            "mean(abs(Z - batch.y) ** 2 * reshape(batch.w, B, 1)) / max(mean(batch.w), 1e-6)",
            "mean((Z * reshape(batch.w, B, 1) - batch.y * reshape(batch.w, B, 1)) ** 2)",
            "mean(where(batch.y > 0.0, Z - batch.y, 0.0) ** 2)",
            "mean((Z - (batch.y - batch.base)) ** 2)",
            // Quantiles, alone and one for each number of the model.
            "mean(max(0.9 * (batch.y - Z), -0.1 * (batch.y - Z)))",
            "mean(where(batch.y > Z, 0.9 * (batch.y - Z), 0.1 * (Z - batch.y)))",
            "mean(max(0.9 * batch.y - 0.9 * Z, 0.1 * Z - 0.1 * batch.y))",
            "mean(pinball((Z)[:, 0], batch.y[:, 0], 0.1) + pinball((Z)[:, 2], batch.y[:, 0], 0.9))",
            // A mean and the logarithm of a variance.
            "mean(((Z)[:, 0] - batch.y[:, 0]) ** 2 * exp(-(Z)[:, 1]) + (Z)[:, 1])",
            "mean(softplus(Z) - Z * batch.y)",
            "mean((softplus(Z) - Z * batch.y) * reshape(batch.w, B, 1))",
            "mean(cross_entropy(Z, batch.label) * batch.w)",
            // Params in the loss.
            "mean((Z - batch.y) ** 2) + 1e-4 * sum(model.a ** 2)",
            "mean((Z - batch.y) ** 2 * exp(-model.s) + model.s)",
            "all(model, batch.x, batch.base, batch.y)",
        ] {
            let (g, node) = find(loss);
            let node = node.unwrap_or_else(|e| panic!("{loss}: {e}"));
            let last = |n: &Node| {
                let inside = |n: &Node| n.origin.scope.contains("forward");
                let read = |k: &Node| k.args.iter().any(|a| std::ptr::eq(g.node(*a), n));
                inside(n) && !g.nodes.iter().any(|k| inside(k) && read(k))
            };
            assert!(last(g.node(node)), "{loss}: {node:?} {:?}", g.node(node));
            assert_eq!(g.ty(node).shape, [4, 3], "{loss}");
        }
    }

    #[test]
    fn a_loss_without_an_answer_names_its_line() {
        for (loss, why) in [
            ("mean(Z * batch.y)", "compares no prediction with a column"),
            (
                "mean(softplus((Z)[:, 0] - (Z)[:, 1]) * batch.w)",
                "compares no",
            ),
            (
                "mean((Z - batch.y) ** 2 * linear(batch.x, model.a))",
                "more than one value that the model predicts",
            ),
        ] {
            let e = find(loss).1.unwrap_err();
            assert!(
                e.starts_with("line 22: the loss ") && e.contains(why),
                "{loss}: {e}"
            );
        }
    }
}
