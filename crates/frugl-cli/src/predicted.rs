//! What a program with data in columns predicts: the value that its loss
//! compares with a column, and the graph that gives only that.

use frugl_ir::{BinaryOp, Graph, Node, NodeId, Op};

/// The value that the loss of `g` compares with a column: the logits of a
/// `cross_entropy` or what the model gives before a column is subtracted.
pub fn predicted(g: &Graph) -> Result<NodeId, String> {
    let logits = g
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::SoftmaxXent { .. }));
    let node = match logits {
        Some(n) => Some(n.args[0]),
        None => compared(g),
    };
    let node = node.ok_or(
        "the loss compares no prediction with a column: write one such as \
         `loss mean((forward(model, batch.x) - batch.y) ** 2);`",
    )?;
    // Nothing else that the model makes of its inputs may reach the loss.
    let read = &reach(g, None)[node.index()].1;
    let past = reach(g, Some(node));
    let mut needed = vec![false; g.nodes.len()];
    (g.outputs.iter()).for_each(|o| needed[o.node.index()] = true);
    for i in (0..g.nodes.len()).rev().filter(|&i| i != node.index()) {
        if needed[i] {
            (g.nodes[i].args.iter()).for_each(|a| needed[a.index()] = true);
        }
    }
    let other = |((params, inputs), needed): (&(bool, Vec<u32>), &bool)| {
        *needed && *params && inputs.iter().any(|i| read.contains(i))
    };
    if past.iter().zip(&needed).any(other) {
        return Err(
            "the loss reads more than one value that the model predicts: \
                    let it give all of them in one array and compare that with one column"
                .into(),
        );
    }
    Ok(node)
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

/// What a loss without `cross_entropy` subtracts from a column, or a column
/// from it.
fn compared(g: &Graph) -> Option<NodeId> {
    let reach = reach(g, None);
    // The function that first computes with both is the model.
    let both = |(n, r): (&Node, &(bool, Vec<u32>))| {
        (r.0 && !r.1.is_empty()).then(|| call(&n.origin.scope).to_string())
    };
    let model = g.nodes.iter().zip(&reach).find_map(both)?;
    for n in &g.nodes {
        if let (Op::Binary(BinaryOp::Sub), [a, b]) = (&n.op, &n.args[..])
            && (model.is_empty() || model != call(&n.origin.scope))
        {
            for (x, y) in [(a, b), (b, a)] {
                let ((made, from), (other, column)) = (&reach[x.index()], &reach[y.index()]);
                let apart = column.iter().all(|i| !from.contains(i));
                if *made && !from.is_empty() && !other && !column.is_empty() && apart {
                    return Some(*x);
                }
            }
        }
    }
    None
}

/// The function that the train block calls, in the scope of a node.
fn call(scope: &str) -> &str {
    scope.split('/').nth(1).unwrap_or("")
}

/// Removes the nodes, params, inputs and scalars that no output and no update
/// of `g` needs.
pub fn prune(g: &mut Graph) {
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
    let read = |leaf: &dyn Fn(&Op) -> Option<u32>, n: usize| {
        let mut read = vec![false; n];
        let ops = g.nodes.iter().zip(&needed).filter(|(_, needed)| **needed);
        ops.filter_map(|(n, _)| leaf(&n.op))
            .for_each(|i| read[i as usize] = true);
        read
    };
    let params = read(
        &|op| match op {
            Op::Param(i) => Some(*i),
            _ => None,
        },
        g.params.len(),
    );
    let inputs = read(
        &|op| match op {
            Op::Input(i) => Some(*i),
            _ => None,
        },
        g.inputs.len(),
    );
    let scalars = read(
        &|op| match op {
            Op::Scalar(i) => Some(*i),
            _ => None,
        },
        g.scalars.len(),
    );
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
