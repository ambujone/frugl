//! Which forward values to recompute: a minimum cut between the forward
//! and the backward pass.

use crate::remat::{forward, is_costly, is_given, is_view, node_flops};
use frugl_ir::Graph;
use std::collections::VecDeque;

/// How much of a group of forward nodes (one unrolled layer, or everything
/// outside the layers) may be recomputed.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Tier {
    /// Nothing: the backward pass reads the forward values.
    Keep,
    /// Cheap ops: every op but matmuls, softmax, the cross-entropy and
    /// `exp`, `log`, `tanh`, `sin`, `cos` and `pow`. That leaves
    /// elementwise arithmetic, reductions such as a layernorm's mean and
    /// variance, masks and ops that move data.
    Cheap,
    /// The ops whose values cost more to keep than to compute again, when a
    /// byte kept costs as much as this many FLOPs. So a group recomputes
    /// a GEMM over a short inner axis long before one over a long axis.
    Worth(u64),
    /// Every op, from the values the group reads from other groups.
    All,
}

/// The forward nodes to recompute when each group may recompute what
/// `tier` gives for its layer (`None` for nodes outside the layers).
///
/// The backward pass needs some forward values. Each one is either kept
/// from the forward pass or recomputed from kept values. Every value
/// kept costs its bytes. The choice is a minimum cut (as in the "min-cut
/// rematerialization" of PyTorch's AOTAutograd): the cheapest set of
/// values to keep such that everything else the backward pass reads can be
/// recomputed from them by the ops the tiers allow. Views cost nothing,
/// since they share their argument's memory. Leaves and constants are
/// always available. Values another group reads, and outputs, are always
/// kept, so recomputing one group never recomputes another. Among the
/// cheapest cuts this takes the one that recomputes the fewest nodes. In a
/// group of [`Tier::Worth`] a value kept costs its bytes times the price and
/// a node recomputed costs its FLOPs, so the cut weighs memory against work.
pub fn choose(g: &Graph, tier: impl Fn(Option<u16>) -> Tier) -> Vec<bool> {
    choose_apart(g, tier, &[])
}

/// As [`choose`], where a group never recomputes the values that `stops`
/// marks. What lies between two stops is then recomputed alone.
pub(crate) fn choose_apart(
    g: &Graph,
    tier: impl Fn(Option<u16>) -> Tier,
    stops: &[bool],
) -> Vec<bool> {
    let fwd = forward(g);
    let n = g.nodes.len();
    let group = |i: usize| g.nodes[i].origin.layer;
    let Reads { exit, needed } = reads(g, &fwd);

    // The forward pass comes first, so the net needs no other nodes.
    let ends = fwd.iter().rposition(|&f| f).map_or(0, |i| i + 1);
    let mut net = Net::new(2 + 2 * ends);
    let (src, sink) = (0, 1);
    let vin = |i: usize| 2 + 2 * i;
    let vout = |i: usize| 3 + 2 * i;
    for (i, node) in g.nodes.iter().enumerate().filter(|&(i, _)| fwd[i]) {
        if is_given(g, node) {
            net.edge(src, vin(i), INF);
        } else {
            let t = tier(group(i));
            let stop = exit[i] || stops.get(i) == Some(&true);
            let pinned = stop || t == Tier::Keep || (t == Tier::Cheap && is_costly(&node.op));
            let price = match t {
                Tier::Worth(price) => Some(price),
                _ => None,
            };
            let cost = if is_view(&node.op) && !pinned {
                INF
            } else {
                node.ty.bytes().saturating_mul(price.unwrap_or(1)).min(INF)
            };
            net.edge(vin(i), vout(i), cost);
            if pinned {
                net.edge(src, vin(i), INF);
            } else if price.is_some() {
                net.edge(src, vin(i), node_flops(g, node).min(INF));
            }
        }
        for a in &node.args {
            net.edge(vout(a.index()), vin(i), INF);
        }
        if needed[i] {
            net.edge(vout(i), sink, INF);
        }
    }
    net.max_flow(src, sink);
    let side = net.reaches(sink);
    (0..n)
        .map(|i| {
            fwd[i] && side[vin(i)] && !is_given(g, &g.nodes[i]) && tier(group(i)) != Tier::Keep
        })
        .collect()
}

/// Who reads the values of the forward pass.
struct Reads {
    /// Values that another group, an output or an update reads.
    exit: Vec<bool>,
    /// Values that the rest of the step reads.
    needed: Vec<bool>,
}

fn reads(g: &Graph, fwd: &[bool]) -> Reads {
    let mut exit = vec![false; g.nodes.len()];
    let mut needed = exit.clone();
    for (i, node) in g.nodes.iter().enumerate() {
        for a in &node.args {
            let a = a.index();
            if !fwd[i] {
                needed[a] |= fwd[a];
            } else if g.nodes[a].origin.layer != node.origin.layer {
                exit[a] = true;
            }
        }
    }
    let outputs = g.outputs.iter().map(|o| o.node);
    for v in outputs.chain(g.updates.iter().map(|u| u.value)) {
        exit[v.index()] = true;
        needed[v.index()] |= fwd[v.index()];
    }
    Reads { exit, needed }
}

const INF: u64 = u64::MAX / 4;

/// A flow network, with Dinic's maximum flow.
struct Net {
    /// Edges in pairs: edge `e` and its reverse `e ^ 1`.
    to: Vec<usize>,
    cap: Vec<u64>,
    adj: Vec<Vec<usize>>,
}

impl Net {
    fn new(n: usize) -> Net {
        Net {
            to: Vec::new(),
            cap: Vec::new(),
            adj: vec![Vec::new(); n],
        }
    }

    fn edge(&mut self, a: usize, b: usize, cap: u64) {
        for (x, y, c) in [(a, b, cap), (b, a, 0)] {
            self.adj[x].push(self.to.len());
            self.to.push(y);
            self.cap.push(c);
        }
    }

    fn max_flow(&mut self, s: usize, t: usize) {
        loop {
            let mut level = vec![usize::MAX; self.adj.len()];
            level[s] = 0;
            let mut q = VecDeque::from([s]);
            while let Some(x) = q.pop_front() {
                for &e in &self.adj[x] {
                    let y = self.to[e];
                    if self.cap[e] > 0 && level[y] == usize::MAX {
                        level[y] = level[x] + 1;
                        q.push_back(y);
                    }
                }
            }
            if level[t] == usize::MAX {
                return;
            }
            let mut next = vec![0; self.adj.len()];
            while self.push(s, t, INF, &level, &mut next) > 0 {}
        }
    }

    /// Sends up to `f` units along shortest paths from `x` to `t`.
    fn push(&mut self, x: usize, t: usize, f: u64, level: &[usize], next: &mut [usize]) -> u64 {
        if x == t {
            return f;
        }
        while next[x] < self.adj[x].len() {
            let e = self.adj[x][next[x]];
            let y = self.to[e];
            if self.cap[e] > 0 && level[y] == level[x] + 1 {
                let got = self.push(y, t, f.min(self.cap[e]), level, next);
                if got > 0 {
                    self.cap[e] -= got;
                    self.cap[e ^ 1] += got;
                    return got;
                }
            }
            next[x] += 1;
        }
        0
    }

    /// The vertices that can still reach `t` through edges with capacity
    /// left.
    fn reaches(&self, t: usize) -> Vec<bool> {
        let mut seen = vec![false; self.adj.len()];
        seen[t] = true;
        let mut q = VecDeque::from([t]);
        while let Some(y) = q.pop_front() {
            for &e in &self.adj[y] {
                let x = self.to[e];
                if !seen[x] && self.cap[e ^ 1] > 0 {
                    seen[x] = true;
                    q.push_back(x);
                }
            }
        }
        seen
    }
}
