//! A graph with some of its nodes computed piece by piece.
//!
//! [`rows`](crate::rows), [`tokens`](crate::tokens) and
//! [`pieces`](crate::pieces) choose the nodes and say what a piece of each is.
//! This puts the pieces where they belong.

use frugl_ir::{Graph, Node, NodeId, Op, Phase, TensorType};

/// The nodes that read each node of `g`. What an output or an update keeps has
/// a reader `usize::MAX`, which is no node.
pub(crate) fn readers(g: &Graph) -> Vec<Vec<usize>> {
    let mut readers = vec![Vec::new(); g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        n.args.iter().for_each(|a| readers[a.index()].push(i));
    }
    let kept = (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value));
    kept.for_each(|n| readers[n.index()].push(usize::MAX));
    readers
}

/// Nodes that are computed piece by piece, all of a piece before the next one.
pub(crate) struct Run {
    /// The first node that they may come before.
    at: usize,
    /// The nodes that they read and that are not cut.
    reads: Vec<usize>,
    /// Which cut they are of.
    pub(crate) cut: usize,
    pub(crate) nodes: Vec<usize>,
}

impl Run {
    /// The `nodes` of cut `cut` before node `at`.
    pub(crate) fn before(at: usize, cut: usize, nodes: Vec<usize>) -> Run {
        let reads = Vec::new();
        Run {
            at,
            reads,
            cut,
            nodes,
        }
    }

    /// The `nodes` of cut `cut` of `g`, in order: those of the forward pass as
    /// soon as all that they read is there, and then so those of the backward
    /// pass. As each node keeps its phase, the planner can recompute a piece of
    /// the forward pass right before the piece of the backward pass that reads it.
    pub(crate) fn both_ways(g: &Graph, cut: usize, nodes: &[usize]) -> Vec<Run> {
        let forward = |i: &usize| g.nodes[*i].origin.phase == Phase::Forward;
        let (first, last): (Vec<usize>, Vec<usize>) = nodes.iter().partition(|i| forward(i));
        let mut at = 0;
        let mut run = |of: Vec<usize>| {
            let args = of.iter().flat_map(|&i| &g.nodes[i].args);
            let mut reads: Vec<usize> = args.map(|a| a.index()).collect();
            reads.retain(|a| nodes.binary_search(a).is_err());
            at = reads.iter().map(|a| a + 1).fold(at, usize::max);
            Run {
                reads,
                ..Run::before(at, cut, of)
            }
        };
        let runs = [run(first), run(last)];
        runs.into_iter().filter(|r| !r.nodes.is_empty()).collect()
    }
}

/// The new graph while it is made.
pub(crate) struct Build<'g> {
    pub(crate) g: &'g Graph,
    pub(crate) out: Graph,
    /// The new node of each node that is there whole.
    pub(crate) map: Vec<Option<NodeId>>,
}

impl<'g> Build<'g> {
    /// `g` with its nodes in `runs` made by `make`, which adds the pieces of a run
    /// and maps what others read of them. `None` if that is not possible.
    pub(crate) fn all(
        g: &'g Graph,
        mut runs: Vec<Run>,
        mut make: impl FnMut(&mut Build, &Run) -> Result<(), String>,
    ) -> Option<Graph> {
        let mut build = Build {
            g,
            out: g.declarations(),
            map: vec![None; g.nodes.len()],
        };
        let mut is_cut = vec![false; g.nodes.len()];
        let cut = runs.iter().flat_map(|r| &r.nodes);
        cut.for_each(|&i| is_cut[i] = true);
        runs.sort_by_key(|r| r.at);
        let mut runs = runs.into_iter().peekable();
        // The nodes that read what a later run gives.
        let mut wait: Vec<usize> = Vec::new();
        // The runs that read one of those, and so on.
        let mut late: Vec<Run> = Vec::new();
        // After the last node come the runs that read it.
        for (i, is_cut) in is_cut.into_iter().chain([true]).enumerate() {
            late.extend(std::iter::from_fn(|| runs.next_if(|r| r.at <= i)));
            let there = |b: &Build, r: &Run| r.reads.iter().all(|&a| b.map[a].is_some());
            while let Some(k) = late.iter().position(|r| there(&build, r)) {
                let made = make(&mut build, &late.remove(k));
                debug_assert!(made.is_ok(), "{made:?}");
                made.ok()?;
                wait.retain(|&i| !build.copy(i));
            }
            if !is_cut && !build.copy(i) {
                wait.push(i);
            }
        }
        for o in &g.outputs {
            build.out.add_output(&o.name, build.map[o.node.index()]?);
        }
        for u in &g.updates {
            build.out.add_update(u.target, build.map[u.value.index()]?);
        }
        Some(build.out)
    }

    /// Adds node `i` as it is. False if what it reads is not there yet.
    fn copy(&mut self, i: usize) -> bool {
        let n = &self.g.nodes[i];
        let args: Option<Vec<NodeId>> = n.args.iter().map(|a| self.map[a.index()]).collect();
        if let Some(args) = args {
            self.out.nodes.push(Node { args, ..n.clone() });
            self.map[i] = Some(NodeId(self.out.nodes.len() as u32 - 1));
        }
        self.map[i].is_some()
    }

    /// Adds a node for node `of`.
    pub(crate) fn push(
        &mut self,
        op: Op,
        args: &[NodeId],
        ty: Option<TensorType>,
        of: usize,
    ) -> Result<NodeId, String> {
        (self.out).push(op, args, ty, self.g.nodes[of].origin.clone())
    }

    /// `x` with the shape `shape`, for node `of`.
    pub(crate) fn reshape(
        &mut self,
        x: NodeId,
        shape: &[usize],
        of: usize,
    ) -> Result<NodeId, String> {
        let ty = self.out.ty(x).clone();
        match ty.shape == shape {
            true => Ok(x),
            false => self.push(Op::Reshape, &[x], Some(ty.with_shape(shape)), of),
        }
    }

    /// Elements `from..to` of `x` along its axis `back` from the last, for node
    /// `of`.
    pub(crate) fn slice(
        &mut self,
        x: NodeId,
        back: usize,
        (from, to): (usize, usize),
        of: usize,
    ) -> Result<NodeId, String> {
        let mut end = self.out.ty(x).shape.clone();
        let axis = end.len() - 1 - back;
        if (from, to) == (0, end[axis]) {
            return Ok(x);
        }
        let mut start = vec![0; end.len()];
        (start[axis], end[axis]) = (from, to);
        self.push(Op::Slice { start, end }, &[x], None, of)
    }

    /// The value of node `a`, which no piece computes.
    pub(crate) fn whole(&self, a: NodeId) -> Result<NodeId, String> {
        self.map[a.index()].ok_or_else(|| "a piece reads a later value".to_string())
    }
}
