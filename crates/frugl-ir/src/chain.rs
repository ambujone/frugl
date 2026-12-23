//! Chains of args from one node to another.
//!
//! A graph has no control flow and every shape is known when it is built,
//! so a value depends on another only through the args of the nodes between
//! them. A chain is a real dependence of the ops as written, though it can
//! be one that no number moves along, as in `x * 0`.

use crate::{Graph, Node, NodeId};

/// The shortest chain of args from a node for which `from` holds to one of
/// the nodes `to`, which are tried in order for chains of the same length.
pub fn chain(g: &Graph, from: impl Fn(&Node) -> bool, to: &[NodeId]) -> Option<Vec<NodeId>> {
    // The nodes are in topological order, so one pass finds for each node
    // the shortest chain to it and the arg it comes through.
    let mut best: Vec<Option<(usize, Option<NodeId>)>> = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let b = if from(n) {
            Some((0, None))
        } else {
            (n.args.iter())
                .filter_map(|&a| best[a.index()].map(|(d, _)| (d + 1, Some(a))))
                .min_by_key(|x| x.0)
        };
        best.push(b);
    }
    let end = (to.iter())
        .filter_map(|&n| best[n.index()].map(|(d, _)| (d, n)))
        .min_by_key(|x| x.0)?
        .1;
    let mut path = vec![end];
    while let Some((_, Some(prev))) = best[path.last().unwrap().index()] {
        path.push(prev);
    }
    path.reverse();
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse;

    const STEP: &str = "
param w: f32[2] = [1, 2]
state m: f32[2] = zeros
input x: f32[2]
input val: f32[2]
%w = param(w) : f32[2]
%m = state(m) : f32[2]
%x = input(x) : f32[2]
%v = input(val) : f32[2]
%g = mul(%x, %w) : f32[2]
%e = mul(%v, %w) : f32[2]
%m2 = add(%m, %g) : f32[2]
%w2 = sub(%w, %m2) : f32[2]
output eval = %e
update w = %w2
update m = %m2
";

    fn ops(g: &Graph, path: &[NodeId]) -> Vec<&'static str> {
        path.iter().map(|&n| g.node(n).op.name()).collect()
    }

    #[test]
    fn finds_the_shortest_chain_to_the_first_end() {
        let g = parse(STEP).unwrap();
        let ends: Vec<NodeId> = g.updates.iter().map(|u| u.value).collect();
        let input = |name: &'static str| {
            let leaf = g.lookup(name).unwrap();
            move |n: &Node| n.op.leaf() == Some(leaf)
        };
        // x -> g -> m2 writes the state, one node shorter than to w.
        let path = chain(&g, input("x"), &ends).unwrap();
        assert_eq!(ops(&g, &path), ["input", "mul", "add"]);
        assert_eq!(path.last(), Some(&g.updates[1].value));
        // val only scores.
        assert_eq!(chain(&g, input("val"), &ends), None);
    }
}
