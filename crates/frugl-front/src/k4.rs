//! `store k4 for frozen`: weights in 4 bits with the lowest value of each
//! block, as the K blocks of GGUF have them.
//!
//! q4 holds 32 values as `code * scale` with codes from -8 to 7. A block
//! whose values are `code * scale + low` fits it once `low` is taken away. So
//! each matrix `w` that k4 keeps becomes two params here: `w` without the low
//! values, which q4 then holds, and `w.low` with one value for each block in
//! bf16. The product with `w` becomes
//!
//! ```text
//! x @ w.T + blocks(x) @ w.low.T
//! ```
//!
//! where `blocks` adds up each 32 values of a row of `x`. What follows sees
//! a program that was written like that.

use frugl_ir::{
    BinaryOp, DType, Graph, NodeId, Op, Origin, ParamInfo, ParamSource, QBLOCK, ReduceOp,
    TensorType,
};

/// What the name of the param with the low values ends with, after that of the
/// matrix. No param of a program has such a name.
pub const LOW: &str = ".low";

/// Which node reads a param as it is, and where the dim of its blocks is.
#[derive(Copy, Clone)]
struct View {
    param: usize,
    at: usize,
    /// Whether an index picked the rows, as those of an embedding.
    picked: bool,
}

/// How each node of `g` views a param.
fn views(g: &Graph) -> Vec<Option<View>> {
    let mut views: Vec<Option<View>> = Vec::with_capacity(g.nodes.len());
    for node in &g.nodes {
        let of = node.args.first().and_then(|a| views[a.index()]);
        let rank = node.ty.rank();
        let to = |at| of.map(|v| View { at, ..v });
        let view = match (&node.op, of) {
            (Op::Param(p), _) => rank.checked_sub(1).map(|at| View {
                param: *p as usize,
                at,
                picked: false,
            }),
            (Op::Cast, Some(v)) if node.ty.dtype == DType::F32 => Some(v),
            (Op::Permute(perm), Some(v)) => perm.iter().position(|&d| d == v.at).and_then(to),
            (Op::Slice { start, end }, Some(v)) => {
                let all = start[v.at] == 0 && end[v.at] == g.ty(node.args[0]).shape[v.at];
                all.then_some(v)
            }
            (Op::Reshape, Some(v)) => {
                let from = &g.ty(node.args[0]).shape;
                (v.at + 1 == from.len() && node.ty.shape.last() == from.last())
                    .then(|| rank - 1)
                    .and_then(to)
            }
            (Op::Broadcast, Some(v)) => to(v.at + rank - g.ty(node.args[0]).rank()),
            (Op::Gather { axis }, Some(v)) if *axis < v.at => Some(View {
                at: v.at + g.ty(node.args[1]).rank() - 1,
                picked: true,
                ..v
            }),
            _ => None,
        };
        views.push(view);
    }
    views
}

/// Whether arg `k` of node `n` is a matrix whose rows of blocks, dim `at`, a
/// product sums over.
fn summed(g: &Graph, n: usize, k: usize, at: usize) -> bool {
    let node = &g.nodes[n];
    let rank = g.ty(node.args[k]).rank();
    matches!(node.op, Op::MatMul { tb, .. } if k == 1 && at + if tb { 1 } else { 2 } == rank)
}

/// `g` with the low values of each param that `keeps` names in a param of its
/// own. A param stays whole if its rows have no whole blocks or if more than
/// products and embeddings read it.
pub(crate) fn split(g: Graph, keeps: impl Fn(&ParamInfo) -> bool) -> Graph {
    let views = views(&g);
    let mut ok: Vec<bool> = (g.params.iter())
        .map(|p| {
            let blocks = p.ty.shape.last().is_some_and(|n| n.is_multiple_of(QBLOCK));
            p.ty.rank() >= 2 && blocks && matches!(p.source, ParamSource::Init(_)) && keeps(p)
        })
        .collect();
    for (n, node) in g.nodes.iter().enumerate() {
        for (k, a) in node.args.iter().enumerate() {
            let Some(v) = views[a.index()] else { continue };
            ok[v.param] &= v.picked || k == 0 && views[n].is_some() || summed(&g, n, k, v.at);
        }
    }
    let read = g.outputs.iter().filter_map(|o| views[o.node.index()]);
    read.for_each(|v| ok[v.param] = false);

    let mut out = Graph {
        nodes: Vec::with_capacity(g.nodes.len()),
        ..g.clone()
    };
    let lows: Vec<Option<u32>> = (g.params.iter().zip(&ok))
        .map(|(p, ok)| {
            let ParamSource::Init(init) = &p.source else {
                return None;
            };
            ok.then(|| {
                let low = out.add_param(&(p.name.clone() + LOW), small(&p.ty, None), init.clone());
                out.params[low as usize].stored = Some(DType::BF16);
                low
            })
        })
        .collect();
    let mut at: Vec<NodeId> = Vec::with_capacity(g.nodes.len());
    let mut low: Vec<Option<NodeId>> = Vec::with_capacity(g.nodes.len());
    for (n, node) in g.nodes.iter().enumerate() {
        let mut to = Builder {
            g: &mut out,
            origin: node.origin.clone(),
        };
        let args: Vec<NodeId> = (node.args.iter().enumerate())
            .map(|(k, a)| match (low[a.index()], views[a.index()]) {
                (Some(l), Some(v)) if views[n].is_none() && !summed(&g, n, k, v.at) => {
                    to.whole(at[a.index()], l, v.at)
                }
                _ => at[a.index()],
            })
            .collect();
        let mut new = to.push(node.op.clone(), &args, &node.ty);
        let of = |k: usize| low[node.args.get(k)?.index()];
        let mut mine = None;
        if let Some(v) = views[n] {
            let mut op = node.op.clone();
            if matches!(op, Op::Param(_)) {
                let ty = small(&node.ty, None);
                mine = lows[v.param].map(|l| to.push(Op::Param(l), &[], &ty));
            } else if let Some(l) = of(0) {
                if let Op::Slice { end, .. } = &mut op {
                    end[v.at] /= QBLOCK;
                }
                let args: Vec<NodeId> = (std::iter::once(l))
                    .chain(args[1..].iter().copied())
                    .collect();
                mine = Some(to.push(op, &args, &small(&node.ty, Some(v.at))));
            }
        } else if let (Op::MatMul { ta, .. }, Some(l)) = (&node.op, of(1))
            && let Some(v) = views[node.args[1].index()]
            && summed(&g, n, 1, v.at)
        {
            let rank = g.ty(node.args[0]).rank();
            let x = to.blocks(args[0], rank - if *ta { 2 } else { 1 });
            let more = to.push(node.op.clone(), &[x, l], &node.ty);
            new = to.push(Op::Binary(BinaryOp::Add), &[new, more], &node.ty);
        }
        at.push(new);
        low.push(mine);
    }
    out.outputs
        .iter_mut()
        .for_each(|o| o.node = at[o.node.index()]);
    out
}

/// `ty` with one value for each block of dim `at`, or of the last.
fn small(ty: &TensorType, at: Option<usize>) -> TensorType {
    let mut ty = ty.clone();
    let at = at.unwrap_or(ty.rank() - 1);
    ty.shape[at] /= QBLOCK;
    ty
}

/// Adds nodes that the program has at one place.
struct Builder<'a> {
    g: &'a mut Graph,
    origin: Origin,
}

impl Builder<'_> {
    fn push(&mut self, op: Op, args: &[NodeId], ty: &TensorType) -> NodeId {
        let ty = op.is_declared().then(|| ty.clone());
        let node = self.g.push(op, args, ty, self.origin.clone());
        node.expect("the node has the type of the one it stands for")
    }

    /// The shape of `x` with dim `at` as `[n / QBLOCK, size]`.
    fn parted(&self, x: NodeId, at: usize, blocks: usize, size: usize) -> TensorType {
        let mut ty = self.g.ty(x).clone();
        ty.shape[at] = blocks;
        ty.shape.insert(at + 1, size);
        ty
    }

    /// The sum of each block of dim `at` of `x`.
    fn blocks(&mut self, x: NodeId, at: usize) -> NodeId {
        let n = self.g.ty(x).shape[at] / QBLOCK;
        let ty = self.parted(x, at, n, QBLOCK);
        let x = self.push(Op::Reshape, &[x], &ty);
        let sum = Op::Reduce {
            op: ReduceOp::Sum,
            axes: vec![at + 1],
            keep: false,
        };
        self.push(sum, &[x], &ty)
    }

    /// The values that `codes` and `low` stand for, whose blocks are dim `at`.
    fn whole(&mut self, codes: NodeId, low: NodeId, at: usize) -> NodeId {
        let ty = self.g.ty(codes).clone();
        let n = self.g.ty(low).shape[at];
        let one = self.parted(low, at, n, 1);
        let all = self.parted(low, at, n, QBLOCK);
        let low = self.push(Op::Reshape, &[low], &one);
        let low = self.push(Op::Broadcast, &[low], &all);
        let low = self.push(Op::Reshape, &[low], &ty);
        self.push(Op::Binary(BinaryOp::Add), &[codes, low], &ty)
    }
}
