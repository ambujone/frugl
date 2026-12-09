//! Merging LoRA updates into the weights they adapt, for
//! [`Trainer::write_merged`](crate::Trainer::write_merged).
//!
//! The forward graph says which params adapt which weight. A LoRA update is
//! an `add` of two terms that read the same input `x`:
//!
//! ```text
//! x @ w.T + (x @ a.T) @ b.T * s
//! ```
//!
//! where `w`, `a` and `b` are params, or one index of a param's first axis
//! such as `m.q_w[l]`, and `s` is a constant that may multiply either
//! product, or divide it. Other terms, such as a bias, may be added to
//! `x @ w.T` first. The sum equals `x @ (w + s * b @ a).T`, so the merged weight is
//! `w + s * b @ a` and `a` and `b` are no longer needed. The function that
//! computes the update is inlined in the graph, so any way of writing it
//! that lowers to these ops is found. The terms must have no other use and
//! `w`, `a` and `b` no other read, or the merged model would compute
//! something else.

use frugl_ir::{BinaryOp, DType, Graph, NodeId, Op};
use std::borrow::Cow;

/// A param, or with `index` one index of its first axis.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) struct Part {
    pub param: usize,
    pub index: Option<usize>,
}

/// One LoRA update: `w` becomes `w + scale * b @ a`.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Update {
    pub w: Part,
    pub a: Part,
    pub b: Part,
    pub scale: f64,
    /// The `matmul` nodes of `x @ w.T`, `x @ a.T` and `(..) @ b.T`.
    matmuls: [NodeId; 3],
}

/// The LoRA updates of `g`, a forward graph. Fails when it has none, when
/// a param is both a weight and the `a` or `b` of an update, when a LoRA
/// param is read anywhere but in an update, or when an adapted weight is
/// read anywhere but in its own update: merging would change what those
/// other reads compute.
pub(crate) fn updates(g: &Graph) -> Result<Vec<Update>, String> {
    let name = |p: usize| g.params[p].name.as_str();
    let uses = g.use_counts();
    let mut found = Vec::new();
    for n in &g.nodes {
        if n.op != Op::Binary(BinaryOp::Add) {
            continue;
        }
        let [p, q] = [n.args[0], n.args[1]];
        if let Some(u) = update(g, &uses, p, q).or_else(|| update(g, &uses, q, p)) {
            found.push(u);
        }
    }
    if found.is_empty() {
        return Err("the program has no LoRA update to merge: no sum \
                    `x @ w.T + (x @ a.T) @ b.T * s` of params `w`, `a` and `b`"
            .into());
    }
    let adapter = |p: usize| found.iter().any(|u| u.a.param == p || u.b.param == p);
    for u in &found {
        if adapter(u.w.param) {
            return Err(format!(
                "param `{}` is both a weight that a LoRA update adapts and a LoRA param",
                name(u.w.param)
            ));
        }
        if found.iter().filter(|v| v.w == u.w).count() > 1 {
            return Err(format!(
                "{} has more than one LoRA update",
                describe(g, u.w)
            ));
        }
    }
    // Every read of a LoRA param and of an adapted weight must be one of
    // the updates.
    for (id, n) in g.nodes.iter().enumerate() {
        if view(g, NodeId(id as u32)).is_some() {
            continue;
        }
        for (k, &arg) in n.args.iter().enumerate() {
            let Some(p) = view(g, arg) else { continue };
            let read = part(g, arg);
            let id = NodeId(id as u32);
            // Each matmul of an update reads its param second.
            let own = |u: &Update, slot: usize| u.matmuls[slot] == id && k == 1;
            if adapter(p) {
                let ok = found
                    .iter()
                    .any(|u| (read == Some(u.a) && own(u, 1)) || (read == Some(u.b) && own(u, 2)));
                if !ok {
                    return Err(format!(
                        "LoRA param `{}` is also read outside a LoRA update",
                        name(p)
                    ));
                }
            } else if found.iter().any(|u| u.w.param == p) {
                // A read of an adapted part must be its update. A read of
                // an index that no update adapts is fine, unless an update
                // adapts the whole param.
                let ok = match found.iter().find(|v| Some(v.w) == read) {
                    Some(v) => own(v, 0),
                    None => {
                        matches!(read, Some(Part { index: Some(_), .. }))
                            && !found.iter().any(|v| {
                                v.w == Part {
                                    param: p,
                                    index: None,
                                }
                            })
                    }
                };
                if !ok {
                    return Err(format!(
                        "param `{}` is adapted by a LoRA update and also read outside it",
                        name(p)
                    ));
                }
            }
        }
    }
    Ok(found)
}

/// The update that `sum + term` is, if `term` is `(x @ a.T) @ b.T` times
/// a constant and `sum` is `x @ w.T` for the same `x`, maybe plus other
/// terms such as a bias. Every node below the sum, down to the matmuls,
/// must have no other use, or merging would change what those uses
/// compute.
fn update(g: &Graph, uses: &[usize], sum: NodeId, term: NodeId) -> Option<Update> {
    let one = |n: NodeId| uses[n.index()] == 1;
    let (s1, outer) = scaled(g, uses, term)?;
    let (y, b) = linear(g, outer)?;
    let (s2, inner) = scaled(g, uses, y)?;
    let (x, a) = linear(g, inner)?;
    if !one(outer) || !one(inner) {
        return None;
    }
    // The matmul `x @ w.T` among the terms of `sum`, the only one.
    let mut base = None;
    let mut todo = vec![sum];
    while let Some(n) = todo.pop() {
        let node = g.node(n);
        match linear(g, n) {
            Some((x2, w)) if x2 == x => {
                if base.replace((n, w)).is_some() {
                    return None;
                }
            }
            _ if node.op == Op::Binary(BinaryOp::Add) => todo.extend(&node.args),
            _ => {}
        }
        if !one(n) {
            return None;
        }
    }
    let (base, w) = base?;
    Some(Update {
        w: part(g, w)?,
        a: part(g, a)?,
        b: part(g, b)?,
        scale: s1 * s2,
        matmuls: [base, inner, outer],
    })
}

/// `(x, w)` if `n` is `x @ w.T` with `w` a param or one index of one.
fn linear(g: &Graph, n: NodeId) -> Option<(NodeId, NodeId)> {
    let node = g.node(n);
    let ok = node.op
        == Op::MatMul {
            ta: false,
            tb: true,
        }
        && g.ty(node.args[1]).rank() == 2
        && part(g, node.args[1]).is_some();
    ok.then(|| (node.args[0], node.args[1]))
}

/// `n` as `s * m` for a constant `s`: the product of the constants that
/// multiply `n`, and divide it, and the node they apply to. `None` if one
/// of those products has another use.
fn scaled(g: &Graph, uses: &[usize], mut n: NodeId) -> Option<(f64, NodeId)> {
    let mut s = 1.0;
    loop {
        let node = g.node(n);
        let [x, y] = node.args[..] else { break };
        let (t, m) = match node.op {
            Op::Binary(BinaryOp::Mul) => match (constant(g, x), constant(g, y)) {
                (_, Some(c)) => (s * c, x),
                (Some(c), _) => (s * c, y),
                _ => break,
            },
            Op::Binary(BinaryOp::Div) => match constant(g, y) {
                Some(c) => (s / c, x),
                None => break,
            },
            _ => break,
        };
        if uses[n.index()] != 1 {
            return None;
        }
        (s, n) = (t, m);
    }
    Some((s, n))
}

/// The value of `n` if it is a float constant, maybe broadcast.
fn constant(g: &Graph, n: NodeId) -> Option<f64> {
    let node = g.node(n);
    match node.op {
        Op::Const(c) if node.ty.dtype == DType::F32 => Some(c as f32 as f64),
        Op::Broadcast => constant(g, node.args[0]),
        _ => None,
    }
}

/// The param `n` reads, if `n` only reads one: a `param` node, maybe
/// widened to f32 as stored weights are, sliced or reshaped.
fn view(g: &Graph, n: NodeId) -> Option<usize> {
    let node = g.node(n);
    match node.op {
        Op::Param(p) => Some(p as usize),
        Op::Cast if node.ty.dtype == DType::F32 => view(g, node.args[0]),
        Op::Slice { .. } | Op::Reshape => view(g, node.args[0]),
        _ => None,
    }
}

/// The part of a param that `n` is: the whole param, or one index of its
/// first axis taken by a slice and a reshape that drops the axis.
fn part(g: &Graph, n: NodeId) -> Option<Part> {
    let whole = |n: NodeId| match g.node(n).op {
        Op::Param(p) => Some(p as usize),
        Op::Cast if g.ty(n).dtype == DType::F32 => match g.node(g.node(n).args[0]).op {
            Op::Param(p) => Some(p as usize),
            _ => None,
        },
        _ => None,
    };
    if let Some(param) = whole(n) {
        return Some(Part { param, index: None });
    }
    let node = g.node(n);
    if node.op != Op::Reshape {
        return None;
    }
    let from = node.args[0];
    let inner = &g.ty(from).shape;
    if inner.len() != node.ty.rank() + 1 || inner[0] != 1 || inner[1..] != node.ty.shape[..] {
        return None;
    }
    // A param of one index along its first axis is read without a slice.
    if let Some(param) = whole(from) {
        return Some(Part {
            param,
            index: Some(0),
        });
    }
    let slice = g.node(from);
    let Op::Slice { start, end } = &slice.op else {
        return None;
    };
    let param = whole(slice.args[0])?;
    let full = &g.ty(slice.args[0]).shape;
    let rest = (1..full.len()).all(|k| start[k] == 0 && end[k] == full[k]);
    rest.then_some(Part {
        param,
        index: Some(start[0]),
    })
}

/// `name` or `name[i]`, for errors.
fn describe(g: &Graph, p: Part) -> String {
    let name = &g.params[p.param].name;
    match p.index {
        Some(i) => format!("`{name}[{i}]`"),
        None => format!("`{name}`"),
    }
}

/// The values of the params of `g`, `values`, with `updates` merged into
/// the weights they adapt, and `None` for the LoRA params.
pub(crate) fn merged<'a>(
    g: &Graph,
    values: Vec<Cow<'a, [f32]>>,
    updates: &[Update],
) -> Vec<Option<Cow<'a, [f32]>>> {
    let mut out: Vec<Option<Cow<[f32]>>> = values.into_iter().map(Some).collect();
    // The values of a part, and its shape.
    let range = |p: Part| {
        let shape = &g.params[p.param].ty.shape;
        match p.index {
            Some(i) => {
                let n: usize = shape[1..].iter().product();
                (i * n..(i + 1) * n, &shape[1..])
            }
            None => (0..shape.iter().product(), &shape[..]),
        }
    };
    for u in updates {
        let values = |p: Part| out[p.param].as_deref().unwrap()[range(p).0].to_vec();
        let (a, b) = (values(u.a), values(u.b));
        let (rw, shape) = range(u.w);
        let w = out[u.w.param].as_mut().unwrap().to_mut();
        let m = merge(&w[rw.clone()], &a, &b, [shape[0], shape[1]], u.scale);
        w[rw].copy_from_slice(&m);
    }
    for u in updates {
        out[u.a.param] = None;
        out[u.b.param] = None;
    }
    out
}

/// `w + scale * b @ a` for row-major `w` of shape `[o, i]`, `a` of
/// `[k, i]` and `b` of `[o, k]`, with the products added in f64.
pub(crate) fn merge(w: &[f32], a: &[f32], b: &[f32], [o, i]: [usize; 2], scale: f64) -> Vec<f32> {
    let k = a.len() / i;
    assert!(w.len() == o * i && a.len() == k * i && b.len() == o * k);
    let mut out = Vec::with_capacity(w.len());
    for r in 0..o {
        for c in 0..i {
            let sum: f64 = (0..k)
                .map(|j| b[r * k + j] as f64 * a[j * i + c] as f64)
                .sum();
            out.push((w[r * i + c] as f64 + scale * sum) as f32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::merge;

    #[test]
    fn merge_adds_the_scaled_product() {
        // w is [2, 3], a is [1, 3] and b is [2, 1]: b @ a is
        // [[1, 2, 3], [-2, -4, -6]].
        let w = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let (a, b) = ([1.0, 2.0, 3.0], [1.0, -2.0]);
        let m = merge(&w, &a, &b, [2, 3], 0.5);
        assert_eq!(m, [1.5, 1.0, 1.5, -1.0, -1.0, -3.0]);
        // Rank 2: b @ a is the sum of two rank-1 products.
        let (a, b) = ([1.0, 0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 2.0]);
        assert_eq!(
            merge(&w, &a, &b, [2, 3], 2.0),
            [3.0, 0.0, 2.0, 0.0, 1.0, 4.0]
        );
    }
}
