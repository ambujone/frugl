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

/// Ways to cut the forward pass into short stretches, so that the backward
/// pass recomputes one at a time, such as a sublayer in place of a layer. Each
/// gives the values to keep. `parts` marks the values that a kernel may hold in
/// parts only.
///
/// The forward pass may stop after each node where fewer bytes are live than
/// just before and no more than just after it, as between two sublayers, where
/// only the residual stream is. The values that are live at a stop are kept.
/// While the backward pass goes through a stretch between two stops it holds
/// about what it needs of that stretch. So for a limit on that, the stops that
/// keep the fewest bytes are found. Of several limits this gives the one with
/// the smallest sum of both and the one before it, whose shorter stretches keep
/// more and repeat less work. It does so once with the kept bytes in full and
/// once with half of them, as a plan may store them in lower precision.
pub(crate) fn stops(g: &Graph, parts: &[bool]) -> Vec<Vec<bool>> {
    let fwd = forward(g);
    let Reads { exit, needed } = reads(g, &fwd);
    let n = g.nodes.len();
    // The value whose memory a view reads.
    let mut base: Vec<usize> = (0..n).collect();
    let mut last = vec![0; n];
    let (mut read, mut out) = (vec![false; n], vec![false; n]);
    for (i, node) in g.nodes.iter().enumerate().filter(|&(i, _)| fwd[i]) {
        node.args.iter().for_each(|a| last[base[a.index()]] = i);
        if is_view(&node.op) {
            base[i] = base[node.args[0].index()];
        }
        read[base[i]] |= needed[i];
        out[base[i]] |= exit[i];
    }
    // What another group reads is kept in any case.
    let bytes: Vec<u64> = (g.nodes.iter().enumerate())
        .map(|(i, node)| match fwd[i] && base[i] == i && !out[i] {
            true if !is_given(g, node) => node.ty.bytes(),
            _ => 0,
        })
        .collect();
    // The bytes live after each node, and those that the backward pass needs
    // of all nodes before it.
    let (mut live, mut held) = (Vec::with_capacity(n), vec![0u64]);
    let mut dies = vec![0u64; n];
    let mut now = 0u64;
    for i in 0..n {
        if last[i] > i {
            now = now.saturating_add(bytes[i]);
            dies[last[i]] = dies[last[i]].saturating_add(bytes[i]);
        }
        now = now.saturating_sub(dies[i]);
        live.push(now);
        let whole = read[i] && parts.get(i) != Some(&true);
        held.push(held[i].saturating_add(if whole { bytes[i] } else { 0 }));
    }
    // Where it may stop, from before the first node to after the last.
    let least = |&e: &usize| live[e - 2] > live[e - 1] && live[e] >= live[e - 1];
    let mut at = vec![0];
    at.extend((2..n).filter(least));
    at.push(n);
    // The values live at each stop, the last made first.
    let mut values = vec![Vec::new(); at.len()];
    for i in (0..n).rev().filter(|&i| bytes[i] > 0) {
        let from = at.partition_point(|&e| e <= i);
        let to = at.partition_point(|&e| e <= last[i]);
        (from..to).for_each(|k| values[k].push(i));
    }
    let stretch = |j: usize, k: usize| held[at[k]] - held[at[j]];
    let end = at.len() - 1;
    let mut limit = (1..=end).map(|k| stretch(k - 1, k)).max().unwrap_or(0);
    // The bytes kept, the limit and the stops, from the shortest stretches on.
    let mut found: Vec<(u64, u64, Vec<usize>)> = Vec::new();
    let sum = |f: &(u64, u64, Vec<usize>), part: u64| (f.0 / part).saturating_add(f.1);
    // A longer stretch than the smallest sum cannot give a smaller one.
    while limit > 0 && found.iter().all(|f| sum(f, 1) > limit) {
        // The fewest bytes kept with a stop at each place and the stop before.
        let mut best = vec![(0u64, 0usize)];
        for (k, live) in values.iter().enumerate().skip(1) {
            let (mut kept, mut next) = (0u64, 0);
            let mut min = (u64::MAX, k - 1);
            for j in (0..k).rev().take_while(|&j| stretch(j, k) <= limit) {
                while let Some(&v) = live.get(next).filter(|&&v| v >= at[j]) {
                    kept = kept.saturating_add(bytes[v]);
                    next += 1;
                }
                min = min.min((best[j].0.saturating_add(kept), j));
            }
            best.push(min);
        }
        let before = |&k: &usize| Some(best[k].1).filter(|&j| j > 0);
        let path: Vec<usize> = std::iter::successors(before(&end), before).collect();
        if found.last().is_none_or(|f| f.2 != path) {
            found.push((best[end].0, limit, path));
        }
        limit = limit.saturating_add((limit / 4).max(1));
    }
    let mut ways: Vec<usize> = Vec::new();
    for part in [1, 2] {
        let best = (0..found.len()).min_by_key(|&i| sum(&found[i], part));
        ways.extend(best.into_iter().flat_map(|i| [i, i.saturating_sub(1)]));
    }
    ways.sort_unstable();
    ways.dedup();
    let keep = |i: usize| {
        let mut stops = vec![false; n];
        let live = found[i].2.iter().flat_map(|&k| &values[k]);
        live.for_each(|&v| stops[v] = true);
        stops
    };
    let ways = ways.into_iter().map(keep);
    ways.filter(|s: &Vec<bool>| s.contains(&true)).collect()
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
