//! Whether data that must not train a model can reach its params.
//!
//! A graph has no control flow and every shape is known when it is built,
//! so a value can depend on another only through the args of the nodes
//! between them. A loop is unrolled, `where` and the index of a gather are
//! args and a step that accumulates gradients is one graph. The only way a
//! value outlives a step is an update of a param or an optimizer state. So
//! if no chain of args leads from a node that reads held-out data to the
//! value of an update, no step can change the params or the state with that
//! data, whatever the data holds.
//!
//! The answer is exact for the graph: a chain is a real dependence of the
//! ops as written. It can be one that no number ever moves along, as in
//! `x * 0`, which is then refused too.

use crate::{Graph, Leaf, Node, NodeId, Persistent};

/// A chain of nodes from held-out data to the new value of a persistent
/// buffer.
#[derive(Clone, PartialEq, Debug)]
pub struct Leak {
    /// The nodes in order: first the one that reads the data, last the
    /// value of the update.
    pub path: Vec<NodeId>,
    /// The param or optimizer state that the update writes.
    pub target: Persistent,
}

/// The shortest chain from a node that reads one of the leaves `sealed` to
/// the value of an update of `g`, if there is one. Of chains of the same
/// length it gives the one to the first update.
pub fn leak(g: &Graph, sealed: &[Leaf]) -> Option<Leak> {
    let ends: Vec<NodeId> = g.updates.iter().map(|u| u.value).collect();
    let reads = |n: &Node| n.op.leaf().is_some_and(|l| sealed.contains(&l));
    let path = chain(g, reads, &ends)?;
    let last = *path.last().unwrap();
    let target = g.updates.iter().find(|u| u.value == last).unwrap().target;
    Some(Leak { path, target })
}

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

    fn input(g: &Graph, name: &str) -> Leaf {
        g.lookup(name).unwrap()
    }

    #[test]
    fn data_that_only_scores_does_not_leak() {
        let g = parse(STEP).unwrap();
        assert_eq!(leak(&g, &[input(&g, "val")]), None);
    }

    #[test]
    fn finds_the_shortest_chain_to_the_first_update() {
        let g = parse(STEP).unwrap();
        let l = leak(&g, &[input(&g, "x")]).unwrap();
        // x -> g -> m2 writes the state, one node shorter than to w.
        let ops: Vec<&str> = l.path.iter().map(|&n| g.node(n).op.name()).collect();
        assert_eq!(ops, ["input", "mul", "add"]);
        assert_eq!(l.target, Persistent::State(0));
    }

    #[test]
    fn a_state_written_from_held_out_data_leaks() {
        let src = STEP.replace("%m2 = add(%m, %g)", "%m2 = add(%m, %e)");
        let g = parse(&src).unwrap();
        let l = leak(&g, &[input(&g, "val")]).unwrap();
        assert_eq!(l.target, Persistent::State(0));
        assert_eq!(g.node(l.path[0]).op.name(), "input");
    }
}
