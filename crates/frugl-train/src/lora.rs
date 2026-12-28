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
//! such as `m.q_w[l]`. A weight that is stored as `[in, out]`, as GPT-2's
//! are, has `x @ w` instead of `x @ w.T`. `s` is a constant that may multiply either
//! product, or divide it. Other terms, such as a bias, may be added to
//! `x @ w.T` first. The sum equals `x @ (w + s * b @ a).T`, so the merged weight is
//! `w + s * b @ a` and `a` and `b` are no longer needed. The function that
//! computes the update is inlined in the graph, so any way of writing it
//! that lowers to these ops is found. In a mixture of experts `w`, `a` and
//! `b` may each hold a matrix for each expert, read as `m.gate_w[l][idx]`
//! with the same `idx`. Then the matrix of each expert is merged. The terms must have no other use and
//! `w`, `a` and `b` no other read, or the merged model would compute
//! something else. A ternary `w` may read `x` in another basis, which gives an
//! adapter and no merged weight. If the whole graph breaks these rules, only what the
//! model's logits need counts: the reference model of a DPO loss reads `w`
//! too.

use crate::checkpoint::transpose;
use crate::{LOGITS, needed};
use frugl_ir::{BinaryOp, DType, Graph, NodeId, Op};
use std::borrow::Cow;
use std::collections::HashSet;
use std::io;
use std::ops::Range;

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
    /// Whether `w` is `[in, out]`: it becomes `w + scale * (b @ a).T`.
    pub turned: bool,
    /// The nodes that read `w`, `a` and `b`: the matmuls of `x @ w.T`,
    /// `x @ a.T` and `(..) @ b.T`, or the gathers of their matrices, for each
    /// `x` that the program updates this way.
    reads: Vec<[NodeId; 3]>,
    /// Whether an index picks the matrices of `w`, `a` and `b`, each of
    /// which then holds several.
    pub picked: bool,
    /// Whether `w` reads its input in another basis: `x` times signs and an
    /// orthogonal matrix, both params, as the ternary matrices of
    /// [`crate::hf`]'s GGUF import do. The sum is then that of the matrix that
    /// `w` stands for, and `w` itself cannot take up `b @ a`.
    pub basis: bool,
}

/// The LoRA updates of `g`, a forward graph: those of all of it, or if that
/// fails, those in what its logits need. The error is that of all of it.
pub(crate) fn updates(g: &Graph) -> Result<Vec<Update>, String> {
    let all: Vec<NodeId> = g.outputs.iter().map(|o| o.node).collect();
    updates_in(g, &all).or_else(|e| match g.output(LOGITS) {
        Some(logits) => updates_in(g, &[logits]).map_err(|_| e),
        None => Err(e),
    })
}

/// The LoRA updates in what the nodes `roots` need. Fails when it has none, when
/// a param is both a weight and the `a` or `b` of an update, when a LoRA
/// param is read anywhere but in an update, or when an adapted weight is
/// read anywhere but in its own update: merging would change what those
/// other reads compute.
fn updates_in(g: &Graph, roots: &[NodeId]) -> Result<Vec<Update>, String> {
    let name = |p: usize| g.params[p].name.as_str();
    let needed = needed(g, roots);
    let nodes = || g.nodes.iter().enumerate().filter(|(i, _)| needed[*i]);
    let mut uses = vec![0; g.nodes.len()];
    let args = nodes().flat_map(|(_, n)| &n.args);
    args.chain(roots).for_each(|n| uses[n.index()] += 1);
    let mut found: Vec<Update> = Vec::new();
    for (_, n) in nodes() {
        if n.op != Op::Binary(BinaryOp::Add) {
            continue;
        }
        let [p, q] = [n.args[0], n.args[1]];
        if let Some(u) = update(g, &uses, p, q).or_else(|| update(g, &uses, q, p)) {
            // A model that runs its layers more than once has the same update
            // for each time.
            let same = |v: &&mut Update| {
                let part = |u: &Update| (u.w, u.a, u.b, u.scale, u.turned);
                part(v) == part(&u)
            };
            match found.iter_mut().find(same) {
                Some(v) => v.reads.extend(u.reads),
                None => found.push(u),
            }
        }
    }
    if found.is_empty() {
        all_merged(g, &[])?;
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
    for (id, n) in nodes() {
        if view(g, NodeId(id as u32)).is_some() {
            continue;
        }
        for (k, &arg) in n.args.iter().enumerate() {
            let Some(p) = view(g, arg) else { continue };
            let read = part(g, arg);
            let id = NodeId(id as u32);
            // Each matmul of an update reads its param second, and each
            // gather first.
            let own = |u: &Update, slot: usize| {
                k == usize::from(!u.picked) && u.reads.iter().any(|r| r[slot] == id)
            };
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

/// Fails if `g`, a forward graph, has a LoRA update that is not among
/// `updates`, which the merged weights would leave out: a sum of `x @ w.T` or
/// `x @ w` and `(y @ a.T) @ b.T`, where `y` may be another value than `x` and a
/// factor may be a param, of rows `w[i]` and `a[i] @ b.T` of an embedding, or of the
/// params `w` and `b @ a`. `a` and `b` go through a smaller size than those of
/// `w`.
pub(crate) fn all_merged(g: &Graph, updates: &[Update]) -> Result<(), String> {
    let mut batch = vec![false; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        batch[i] = matches!(n.op, Op::Input(_)) || n.args.iter().any(|a| batch[a.index()]);
    }
    for n in &g.nodes {
        if n.op != Op::Binary(BinaryOp::Add) {
            continue;
        }
        for (sum, term) in [(n.args[0], n.args[1]), (n.args[1], n.args[0])] {
            for (a, b) in pairs(g, &batch, term) {
                let ([r, i], [o, _]) = (a.size, b.size);
                let (kind, a, b) = (a.kind, a.of.param, b.of.param);
                if (updates.iter()).any(|u| u.a.param == a && u.b.param == b) {
                    continue;
                }
                // An embedding has its rows first.
                let (rank, w) = match kind {
                    Kind::Rows => (i, [r, o]),
                    _ => (r, [o, i]),
                };
                let adapted = products(g, &batch, sum, true)
                    .into_iter()
                    .find(|p| p.kind == kind && p.size == w);
                if let Some(p) = adapted.filter(|_| rank < w[0].min(w[1])) {
                    let name = |p: usize| &g.params[p].name;
                    return Err(format!(
                        "LoRA params `{}` and `{}` cannot be merged into `{}`: write the update \
                         as `x @ w.T + (x @ a.T) @ b.T * s` with the same `x` twice and a \
                         constant `s`, or export a safetensors file without --merge-lora",
                        name(a),
                        name(b),
                        name(p.of.param)
                    ));
                }
            }
        }
    }
    Ok(())
}

/// How a value reads a param.
#[derive(Copy, Clone, PartialEq)]
enum Kind {
    /// `x @ p.T` or `x @ p`
    Product,
    /// `p[i]`
    Rows,
    /// `p`
    Itself,
}

/// A value that reads the param `of`, and the `x` of a [`Kind::Product`].
#[derive(Copy, Clone)]
struct Read {
    kind: Kind,
    of: Part,
    /// The last two sizes of the param, turned for `x @ p`, so that those of
    /// a product are `[out, in]`.
    size: [usize; 2],
    x: Option<NodeId>,
}

impl Read {
    /// `None` if `of` is no param with two sizes or more.
    fn new(g: &Graph, kind: Kind, of: Part, turned: bool, x: Option<NodeId>) -> Option<Read> {
        let [.., p, q] = g.params[of.param].ty.shape[..] else {
            return None;
        };
        let size = if turned { [q, p] } else { [p, q] };
        Some(Read { kind, of, size, x })
    }
}

/// The reads of `a` and `b` in the term of a LoRA update that `n` may be.
fn pairs(g: &Graph, batch: &[bool], n: NodeId) -> Vec<(Read, Read)> {
    let mut found = Vec::new();
    for outer in products(g, batch, n, false) {
        let Some(x) = outer.x else { continue };
        let inner = products(g, batch, x, false);
        found.extend(inner.into_iter().map(|a| (a, outer)));
    }
    // `b @ a`, which `products` does not walk through.
    for m in factors(g, batch, n, false) {
        let node = g.node(m);
        if let Op::MatMul {
            ta: false,
            tb: false,
        } = node.op
            && let [Some(b), Some(a)] =
                [0, 1].map(|k| Read::new(g, Kind::Itself, part(g, node.args[k])?, false, None))
        {
            found.push((a, b));
        }
    }
    found
}

/// The reads of params with two sizes or more among [`factors`].
fn products(g: &Graph, batch: &[bool], n: NodeId, sums: bool) -> Vec<Read> {
    let read = |n: NodeId| {
        let node = g.node(n);
        match linear(g, n) {
            Some((x, w, t)) => Read::new(g, Kind::Product, w.part, !t, Some(x)),
            None if node.op == (Op::Gather { axis: 0 }) => {
                Read::new(g, Kind::Rows, part(g, node.args[0])?, false, None)
            }
            None => Read::new(g, Kind::Itself, part(g, n)?, false, None),
        }
    };
    let all = factors(g, batch, n, sums);
    all.into_iter().filter_map(read).collect()
}

/// `n` and the values that it is a multiple of by a factor that no batch
/// changes, and with `sums` also those that it adds up.
fn factors(g: &Graph, batch: &[bool], n: NodeId, sums: bool) -> Vec<NodeId> {
    let (mut all, mut todo) = (Vec::new(), vec![n]);
    let mut seen = HashSet::new();
    while let Some(n) = todo.pop() {
        if !seen.insert(n) {
            continue;
        }
        all.push(n);
        let node = g.node(n);
        match node.op {
            Op::Binary(BinaryOp::Add | BinaryOp::Sub) if sums => todo.extend(&node.args),
            Op::Binary(BinaryOp::Mul | BinaryOp::Div) => {
                let [x, y] = [node.args[0], node.args[1]];
                if !batch[y.index()] {
                    todo.push(x);
                }
                if !batch[x.index()] && node.op == Op::Binary(BinaryOp::Mul) {
                    todo.push(y);
                }
            }
            Op::Reshape | Op::Cast | Op::Broadcast => todo.push(node.args[0]),
            _ => {}
        }
    }
    all
}

/// The update that `sum + term` is, if `term` is `(x @ a.T) @ b.T` times
/// a constant and `sum` is `x @ w.T` for the same `x`, maybe plus other
/// terms such as a bias. Every node below the sum, down to the matmuls,
/// must have no other use, or merging would change what those uses
/// compute.
fn update(g: &Graph, uses: &[usize], sum: NodeId, term: NodeId) -> Option<Update> {
    let one = |n: NodeId| uses[n.index()] == 1;
    let (s1, outer) = scaled(g, uses, term)?;
    let (y, b, true) = linear(g, outer)? else {
        return None;
    };
    let (s2, inner) = scaled(g, uses, y)?;
    let (x, a, true) = linear(g, inner)? else {
        return None;
    };
    // Picked matrices are for this update alone.
    let own = |f: &Factor| f.idx.is_none() || one(f.read);
    if !one(outer) || !one(inner) || a.idx != b.idx || !own(&a) || !own(&b) {
        return None;
    }
    // The matmul `x @ w.T` among the terms of `sum`, the only one.
    let mut base = None;
    let mut todo = vec![sum];
    while let Some(n) = todo.pop() {
        let node = g.node(n);
        match linear(g, n) {
            Some((x2, w, t)) if w.idx == a.idx && own(&w) && comes_from(g, x2, x).is_some() => {
                if base.replace((w, !t, comes_from(g, x2, x)?)).is_some() {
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
    let (w, turned, basis) = base?;
    Some(Update {
        w: w.part,
        a: a.part,
        b: b.part,
        scale: s1 * s2,
        turned,
        reads: vec![[w.read, a.read, b.read]],
        picked: a.idx.is_some(),
        basis,
    })
}

/// Whether `y` is `x` in another basis, `((x * signs).reshape(..) @ h).reshape(..)`
/// with the params `signs` and `h`. `None` if it is neither that nor `x`.
fn comes_from(g: &Graph, y: NodeId, x: NodeId) -> Option<bool> {
    if same(g, y, x) {
        return Some(false);
    }
    let through = |mut n: NodeId| {
        while let Op::Reshape | Op::Broadcast = g.node(n).op {
            n = g.node(n).args[0];
        }
        n
    };
    let (y, h, _) = linear(g, through(y))?;
    let y = g.node(through(y));
    let signs = |n: NodeId| part(g, through(n)).is_some_and(|p| p.index.is_none());
    let turned = h.part.index.is_none()
        && y.op == Op::Binary(BinaryOp::Mul)
        && ((y.args[0] == x && signs(y.args[1])) || (y.args[1] == x && signs(y.args[0])));
    turned.then_some(true)
}

/// Whether `x` and `y` are one value: the same node, or broadcasts of the
/// same node to the same shape, as each matmul of an expert has its own.
fn same(g: &Graph, x: NodeId, y: NodeId) -> bool {
    let (a, b) = (g.node(x), g.node(y));
    x == y || (a.op == Op::Broadcast && a.op == b.op && a.args == b.args && a.ty == b.ty)
}

/// The second factor of a matmul that reads a param.
struct Factor {
    part: Part,
    /// The node that reads the part: the matmul, or the gather.
    read: NodeId,
    /// The index that picks one of the part's matrices, if it holds several.
    idx: Option<NodeId>,
}

/// `(x, w, t)` if `n` is `x @ w.T`, where `t` is true, or `x @ w`, where it is
/// false. `w` is a param or one index of one, or the matrices that an index
/// picks there.
fn linear(g: &Graph, n: NodeId) -> Option<(NodeId, Factor, bool)> {
    let node = g.node(n);
    let Op::MatMul { ta: false, tb } = node.op else {
        return None;
    };
    let (x, w) = (node.args[0], node.args[1]);
    let (from, read, idx) = match g.node(w).op {
        Op::Gather { axis: 0 } => (g.node(w).args[0], w, Some(g.node(w).args[1])),
        _ => (w, n, None),
    };
    let rank = if idx.is_some() { 3 } else { 2 };
    let part = part(g, from).filter(|_| g.ty(from).rank() == rank)?;
    Some((x, Factor { part, read, idx }, tb))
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

/// Gives the values in a range of a param of a graph, by its number.
pub(crate) type ReadParam<'a> = dyn Fn(usize, Range<usize>) -> io::Result<Cow<'a, [f32]>> + 'a;

/// `out`, the values in `range` of param `p` of `g`, with those of `updates`
/// merged that adapt them. `read` gives the params of `g`. The range holds
/// whole rows of the weights, and whole matrices of a weight that holds
/// several.
pub(crate) fn merged<'a>(
    g: &Graph,
    read: &ReadParam,
    updates: &[Update],
    p: usize,
    range: Range<usize>,
    mut out: Cow<'a, [f32]>,
) -> io::Result<Cow<'a, [f32]>> {
    // The place of a part in its param, and its shape.
    let place = |p: Part| {
        let shape = &g.params[p.param].ty.shape;
        let shape = &shape[p.index.map_or(0, |_| 1)..];
        let n: usize = shape.iter().product();
        let at = p.index.unwrap_or(0) * n;
        (at..at + n, shape)
    };
    let values = |p: Part| read(p.param, place(p).0);
    for u in updates.iter().filter(|u| u.w.param == p) {
        let (w, shape) = place(u.w);
        let (start, end) = (w.start.max(range.start), w.end.min(range.end));
        if start >= end {
            continue;
        }
        // The matrices of the weight, each with its own `a` and `b`.
        let (count, shape) = match u.picked {
            true => (shape[0], &shape[1..]),
            false => (1, shape),
        };
        let n = shape[0] * shape[1];
        let (a, b) = (values(u.a)?, values(u.b)?);
        let (na, nb) = (a.len() / count, b.len() / count);
        for e in (start - w.start) / n..(end - w.start).div_ceil(n) {
            let (a, b) = (&a[e * na..][..na], &b[e * nb..][..nb]);
            let (mut a, mut b) = (Cow::Borrowed(a), Cow::Borrowed(b));
            if u.turned {
                // (b @ a).T is a.T @ b.T.
                let rank = na / shape[0];
                (a, b) = (transpose(&b, shape[1]).into(), transpose(&a, rank).into());
            }
            let at = w.start + e * n;
            let (start, end) = (start.max(at), end.min(at + n));
            let (first, rows) = ((start - at) / shape[1], (end - start) / shape[1]);
            let k = b.len() / shape[0];
            let w = &mut out.to_mut()[start - range.start..end - range.start];
            merge(w, &a, &b[first * k..][..rows * k], shape[1], u.scale);
        }
    }
    Ok(out)
}

/// Makes row-major `w`, with rows of `i` values, `w + scale * b @ a`, with
/// the products added in f64.
pub(crate) fn merge(w: &mut [f32], a: &[f32], b: &[f32], i: usize, scale: f64) {
    let k = a.len() / i;
    assert!(a.len() == k * i && w.len() * k == b.len() * i);
    let mut sums = vec![0.0; i];
    for (w, b) in w.chunks_mut(i).zip(b.chunks(k)) {
        sums.fill(-0.0);
        for (&b, a) in b.iter().zip(a.chunks(i)) {
            for (sum, &a) in sums.iter_mut().zip(a) {
                *sum += b as f64 * a as f64;
            }
        }
        for (w, &sum) in w.iter_mut().zip(&sums) {
            *w = (*w as f64 + scale * sum) as f32;
        }
    }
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
        let merged = |a: &[f32], b: &[f32], scale| {
            let mut w = w;
            merge(&mut w, a, b, 3, scale);
            w
        };
        assert_eq!(merged(&a, &b, 0.5), [1.5, 1.0, 1.5, -1.0, -1.0, -3.0]);
        // Rank 2: b @ a is the sum of two rank-1 products.
        let (a, b) = ([1.0, 0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 2.0]);
        assert_eq!(merged(&a, &b, 2.0), [3.0, 0.0, 2.0, 0.0, 1.0, 4.0]);
    }
}
