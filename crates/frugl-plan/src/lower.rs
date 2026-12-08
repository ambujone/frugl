//! Lower-precision storage of the forward values the backward pass reads.

use crate::remat::{finish, forward, is_given, is_view};
use frugl_ir::{DType, Graph, Node, NodeId, Op, Origin, Persistent};

/// Stores the f32 forward values that the rest of the step reads in
/// `dtype` instead. Returns the new graph and the nodes of `g` it stores
/// that way.
///
/// Each such value is cast to `dtype` right after it is computed. Every
/// node after the forward pass that reads it, directly or through forward
/// views, reads its own cast back to f32 instead, made right before it.
/// The f32 value is then free once the forward pass is done with it.
/// Only the narrow copy stays alive until the backward pass. The scheduler
/// fuses each cast back into the elementwise op that reads it, so only
/// ops like matmuls get an f32 copy, alive just while they run. Outputs
/// and update values stay as they are.
pub(crate) fn lower(g: &Graph, dtype: DType) -> (Graph, Vec<usize>) {
    let fwd = forward(g);
    let n = g.nodes.len();
    // The node whose memory each forward view shows.
    let mut base: Vec<usize> = (0..n).collect();
    for (i, node) in g.nodes.iter().enumerate() {
        if fwd[i] && is_view(&node.op) {
            base[i] = base[node.args[0].index()];
        }
    }
    let mut kept = vec![false; n];
    for v in g
        .outputs
        .iter()
        .map(|o| o.node)
        .chain(g.updates.iter().map(|u| u.value))
    {
        kept[base[v.index()]] = true;
    }
    let mut low = vec![false; n];
    for (i, node) in g.nodes.iter().enumerate() {
        if fwd[i] {
            continue;
        }
        for a in &node.args {
            let b = base[a.index()];
            let bn = &g.nodes[b];
            low[b] |= fwd[b] && !kept[b] && !is_given(&bn.op) && bn.ty.dtype == DType::F32;
        }
    }

    let mut nodes: Vec<Node> = Vec::with_capacity(n + n / 2);
    let mut map: Vec<NodeId> = Vec::with_capacity(n);
    let mut narrow: Vec<Option<NodeId>> = vec![None; n];
    for (i, node) in g.nodes.iter().enumerate() {
        let mut args = Vec::with_capacity(node.args.len());
        for a in &node.args {
            let a = a.index();
            args.push(match narrow[base[a]] {
                Some(nb) if !fwd[i] => {
                    let v = replay(g, &mut nodes, a, base[a], nb, dtype, &node.origin);
                    push(&mut nodes, Op::Cast, v, g.nodes[a].ty.clone(), &node.origin)
                }
                _ => map[a],
            });
        }
        nodes.push(Node {
            args,
            ..node.clone()
        });
        let id = NodeId(nodes.len() as u32 - 1);
        map.push(id);
        if low[i] {
            let ty = node.ty.with_dtype(dtype);
            narrow[i] = Some(push(&mut nodes, Op::Cast, id, ty, &node.origin));
        }
    }
    let order: Vec<usize> = (0..nodes.len()).collect();
    let lowered = (0..n).filter(|&i| low[i]).collect();
    (finish(g, nodes, &order, |i| map[i]), lowered)
}

fn push(
    nodes: &mut Vec<Node>,
    op: Op,
    arg: NodeId,
    ty: frugl_ir::TensorType,
    o: &Origin,
) -> NodeId {
    nodes.push(Node {
        op,
        args: vec![arg],
        ty,
        origin: o.clone(),
    });
    NodeId(nodes.len() as u32 - 1)
}

/// The views from node `b` to node `a` of `g`, made again over `nb`, the
/// narrow copy of `b`.
fn replay(
    g: &Graph,
    nodes: &mut Vec<Node>,
    a: usize,
    b: usize,
    nb: NodeId,
    dtype: DType,
    o: &Origin,
) -> NodeId {
    if a == b {
        return nb;
    }
    let node = &g.nodes[a];
    let inner = replay(g, nodes, node.args[0].index(), b, nb, dtype, o);
    push(nodes, node.op.clone(), inner, node.ty.with_dtype(dtype), o)
}

/// Stores the params of `g`, a graph that reads its params and updates
/// none of them, in `dtype` instead of f32, as a model that samples may
/// keep them. Each node that reads a param reads it in `dtype` and casts it
/// to f32 right after, so every op still computes in f32. The scheduler
/// makes each cast a view of the param, so a load widens each value
/// where it is read, and a GEMM reads a bf16 `B` as it is.
pub fn store_params(g: &Graph, dtype: DType) -> Graph {
    assert!(
        g.updates
            .iter()
            .all(|u| matches!(u.target, Persistent::State(_))),
        "a graph that stores its params narrow updates none of them"
    );
    let mut nodes: Vec<Node> = Vec::with_capacity(g.nodes.len() + g.params.len());
    let mut map: Vec<NodeId> = Vec::with_capacity(g.nodes.len());
    for node in &g.nodes {
        let mut n = Node {
            args: node.args.iter().map(|a| map[a.index()]).collect(),
            ..node.clone()
        };
        let read = matches!(n.op, Op::Param(_)) && n.ty.dtype == DType::F32;
        if read {
            n.ty = n.ty.with_dtype(dtype);
        }
        nodes.push(n);
        let mut id = NodeId(nodes.len() as u32 - 1);
        if read {
            id = push(&mut nodes, Op::Cast, id, node.ty.clone(), &node.origin);
        }
        map.push(id);
    }
    let order: Vec<usize> = (0..nodes.len()).collect();
    let mut out = finish(g, nodes, &order, |i| map[i]);
    for p in &mut out.params {
        if p.ty.dtype == DType::F32 {
            p.ty = p.ty.with_dtype(dtype);
        }
    }
    out
}
