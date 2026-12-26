//! Param split: per-layer leaves for stacked parameters.

use frugl_ir::{Graph, Node, NodeId, Op, ParamInfo, ParamSource, Persistent};

/// Most indices of a param that is split. A layer has a 16-bit index (see
/// [`Origin::layer`](frugl_ir::Origin)), so more of them are rows of a table
/// and no layers. A leaf for each row could take more memory than there is.
const MAX_LEAVES: usize = 1 << 16;

/// Returns `g` with every stacked parameter split into per-index leaves.
///
/// A root parameter `w` of type `[n, ..s]` qualifies when every node that
/// reads it is used only by slices that select one index `l` along axis 0
/// and the whole of every other axis and `n` is at most [`MAX_LEAVES`]. Params
/// that are read by an output or
/// an update, are updated, or own optimizer state stay whole. A qualifying
/// param gets `n` children `w.0 .. w.{n-1}` of type `[..s]`, views of the
/// same storage (see [`ParamSource::Slice`]). Each slice `w[l]` becomes
/// a reshape of `param(w.l)` to the slice type. The children are appended to the
/// parameter list, so existing parameter indices are unchanged.
///
/// Gradients are then per index and no gradient of the full stacked shape
/// is built.
pub fn split_params(g: &Graph) -> Graph {
    let mut child_base: Vec<Option<u32>> = vec![None; g.params.len()];
    let mut params = g.params.clone();
    for (p, info) in g.params.iter().enumerate() {
        if splittable(g, p as u32) {
            child_base[p] = Some(params.len() as u32);
            for l in 0..info.ty.shape[0] {
                params.push(ParamInfo {
                    name: format!("{}.{l}", info.name),
                    ty: info.ty.with_shape(&info.ty.shape[1..]),
                    source: ParamSource::Slice {
                        parent: p as u32,
                        index: l,
                    },
                    exact: info.exact,
                });
            }
        }
    }
    if child_base.iter().all(Option::is_none) {
        return g.clone();
    }

    let split = |op: &Op| match op {
        Op::Param(p) => child_base[*p as usize],
        _ => None,
    };
    let mut out = Graph {
        params,
        states: g.states.clone(),
        inputs: g.inputs.clone(),
        scalars: g.scalars.clone(),
        ..Graph::default()
    };
    let mut map: Vec<Option<NodeId>> = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        if split(&n.op).is_some() {
            map.push(None);
            continue;
        }
        let new = match (&n.op, n.args.first()) {
            (Op::Slice { start, .. }, Some(&a)) if split(&g.node(a).op).is_some() => {
                let base = split(&g.node(a).op).unwrap();
                let child = base + start[0] as u32;
                let leaf = Node {
                    op: Op::Param(child),
                    args: vec![],
                    ty: out.params[child as usize].ty.clone(),
                    origin: n.origin.clone(),
                };
                out.nodes.push(leaf);
                Node {
                    op: Op::Reshape,
                    args: vec![NodeId(out.nodes.len() as u32 - 1)],
                    ty: n.ty.clone(),
                    origin: n.origin.clone(),
                }
            }
            _ => Node {
                args: n.args.iter().map(|a| map[a.index()].unwrap()).collect(),
                ..n.clone()
            },
        };
        out.nodes.push(new);
        map.push(Some(NodeId(out.nodes.len() as u32 - 1)));
    }
    for o in &g.outputs {
        out.add_output(&o.name, map[o.node.index()].unwrap());
    }
    for u in &g.updates {
        out.add_update(u.target, map[u.value.index()].unwrap());
    }
    out
}

fn splittable(g: &Graph, p: u32) -> bool {
    let info = &g.params[p as usize];
    if !matches!(info.source, ParamSource::Init(_))
        || info.ty.rank() == 0
        || info.ty.shape[0] > MAX_LEAVES
        || g.params
            .iter()
            .any(|q| matches!(q.source, ParamSource::Slice { parent, .. } if parent == p))
        || g.updates.iter().any(|u| u.target == Persistent::Param(p))
        || g.states.iter().any(|s| s.param == Some(p))
        || (0..info.ty.shape[0]).any(|l| g.lookup(&format!("{}.{l}", info.name)).is_some())
    {
        return false;
    }
    let reads: Vec<NodeId> = (0..g.nodes.len() as u32)
        .map(NodeId)
        .filter(|&id| g.node(id).op == Op::Param(p))
        .collect();
    if reads.is_empty()
        || g.outputs.iter().any(|o| reads.contains(&o.node))
        || g.updates.iter().any(|u| reads.contains(&u.value))
    {
        return false;
    }
    let shape = &info.ty.shape;
    g.nodes.iter().all(|n| {
        if !n.args.iter().any(|a| reads.contains(a)) {
            return true;
        }
        match &n.op {
            Op::Slice { start, end } => {
                start[0] + 1 == end[0]
                    && start[1..].iter().all(|&s| s == 0)
                    && end[1..] == shape[1..]
            }
            _ => false,
        }
    })
}
