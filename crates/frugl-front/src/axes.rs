//! The names of the axes of a value, for error messages.
//!
//! A size such as 32 says less than `C = 32`. The name of an axis is the
//! constant, or the expression of constants, that the program gives as its
//! size where a param, an input, a reshape or a slice is written. It is looked
//! up only for an error or for a `@` by a square matrix, by following the axis
//! back through the graph.

use frugl_ir::{Graph, NodeId, Op};
use std::collections::{HashMap, HashSet};

/// The size of each axis as the program writes it, where it does, for the
/// nodes whose sizes the program writes.
pub(crate) type Written = HashMap<NodeId, Vec<Option<String>>>;

/// The size of `axis` of node `n`, with its name if it has one: `C = 32`.
pub(crate) fn size(g: &Graph, written: &Written, n: NodeId, axis: usize) -> String {
    let size = g.ty(n).shape[axis];
    match name(g, written, n, axis) {
        Some(name) => format!("{name} = {size}"),
        None => size.to_string(),
    }
}

/// The name of `axis` of node `n`, if it has one.
pub(crate) fn name(g: &Graph, written: &Written, n: NodeId, axis: usize) -> Option<String> {
    follow(g, written, n, axis, &mut HashSet::new())
}

/// `seen` holds the axes already followed, so that a value read many times
/// is followed once.
fn follow(
    g: &Graph,
    written: &Written,
    n: NodeId,
    axis: usize,
    seen: &mut HashSet<(NodeId, usize)>,
) -> Option<String> {
    if !seen.insert((n, axis)) {
        return None;
    }
    if let Some(Some(name)) = written.get(&n).map(|w| &w[axis]) {
        return Some(name.clone());
    }
    let node = g.node(n);
    let shape = &node.ty.shape;
    let of = |k: usize| &g.ty(node.args[k]).shape;
    // The axes of the args that this axis can come from.
    let from: Vec<(usize, usize)> = match &node.op {
        Op::Unary(_) | Op::Cast | Op::Softmax | Op::CausalMask { .. } | Op::Dropout { .. } => {
            vec![(0, axis)]
        }
        Op::Binary(_) | Op::Where => (0..node.args.len()).map(|k| (k, axis)).collect(),
        Op::SoftmaxXent { .. } => vec![(0, axis)],
        Op::Broadcast => match (axis + of(0).len()).checked_sub(shape.len()) {
            Some(k) if of(0)[k] == shape[axis] => vec![(0, k)],
            _ => vec![],
        },
        Op::Permute(perm) => vec![(0, perm[axis])],
        Op::Reduce { axes, keep, .. } => {
            let kept = |k: &usize| *keep || !axes.contains(k);
            let k = (0..of(0).len()).filter(kept).nth(axis);
            k.filter(|k| !axes.contains(k))
                .map(|k| (0, k))
                .into_iter()
                .collect()
        }
        Op::Slice { start, end } if start[axis] == 0 && end[axis] == of(0)[axis] => {
            vec![(0, axis)]
        }
        // An index such as `x[l]` drops axes of size 1.
        Op::Reshape => {
            let wide = |s: &[usize]| (0..s.len()).filter(|&k| s[k] != 1).collect::<Vec<_>>();
            let (a, b) = (wide(of(0)), wide(shape));
            let same = a.iter().map(|&k| of(0)[k]).eq(b.iter().map(|&k| shape[k]));
            let k = b.iter().position(|&k| k == axis).filter(|_| same);
            k.map(|k| (0, a[k])).into_iter().collect()
        }
        Op::Gather { axis: gathered } => {
            let n = of(1).len();
            if axis < *gathered {
                vec![(0, axis)]
            } else if axis < gathered + n {
                vec![(1, axis - gathered)]
            } else {
                vec![(0, axis - n + 1)]
            }
        }
        Op::Concat { axis: joined } if axis != *joined => vec![(0, axis)],
        Op::MatMul { ta, tb } => {
            let r = shape.len();
            match r - axis {
                1 => vec![(1, of(1).len() - 1 - usize::from(*tb))],
                2 => vec![(0, of(0).len() - 2 + usize::from(*ta))],
                _ => (0..2)
                    .filter_map(|k| Some((k, (axis + of(k).len()).checked_sub(r)?)))
                    .collect(),
            }
        }
        _ => vec![],
    };
    from.into_iter()
        .find_map(|(k, axis)| follow(g, written, node.args[k], axis, seen))
}
