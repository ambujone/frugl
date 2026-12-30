//! Which forward values to recompute: a minimum cut between the forward
//! and the backward pass.

use crate::remat::{forward, is_costly, is_given, is_view, node_flops};
use frugl_ir::{Graph, Node};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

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
    Cuts::new(g).recomputed(&tiers(g, tier), &[])
}

/// What `tier` gives for the layer of each node of `g`.
pub(crate) fn tiers(g: &Graph, tier: impl Fn(Option<u16>) -> Tier) -> Vec<Tier> {
    let mut last = None;
    let layers = g.nodes.iter().map(|n| n.origin.layer);
    let tiers = layers.map(|l| match last {
        Some((layer, tier)) if layer == l => tier,
        _ => {
            let tier = tier(l);
            last = Some((l, tier));
            tier
        }
    });
    tiers.collect()
}

/// What the cuts of a graph need to know of a node.
struct Value {
    /// The arguments that are not given.
    args: Vec<usize>,
    /// Whether its group may recompute it.
    free: bool,
    /// Whether the rest of the step reads it.
    needed: bool,
    view: bool,
    costly: bool,
    bytes: u64,
    flops: u64,
}

/// The cuts of one graph. A search makes one for each plan it may try.
pub(crate) struct Cuts {
    values: Vec<Value>,
    /// The nets cut so far and the side of the sink of each. Layers that are
    /// the same have the same net, and so has a layer in every plan that
    /// treats it the same.
    nets: Mutex<HashMap<Net, Arc<[bool]>>>,
}

impl Cuts {
    pub fn new(g: &Graph) -> Cuts {
        let fwd = forward(g);
        let Reads { exit, needed } = reads(g, &fwd);
        let given: Vec<bool> = g.nodes.iter().map(|n| is_given(g, n)).collect();
        let value = |(i, n): (usize, &Node)| Value {
            args: (n.args.iter().map(|a| a.index()))
                .filter(|&a| !given[a])
                .collect(),
            free: fwd[i] && !given[i] && !exit[i],
            needed: needed[i],
            view: is_view(&n.op),
            costly: is_costly(&n.op),
            bytes: n.ty.bytes(),
            flops: node_flops(g, n),
        };
        Cuts {
            values: g.nodes.iter().enumerate().map(value).collect(),
            nets: Mutex::default(),
        }
    }

    /// As [`choose`], for the tier of each node, where a group never
    /// recomputes the values that `stops` marks. What lies between two stops
    /// is then recomputed alone.
    pub fn recomputed(&self, tiers: &[Tier], stops: &[bool]) -> Vec<bool> {
        let values = &self.values;
        // The net needs no nodes but those that a group may recompute and the
        // values they read. Every other node is on the side of the source.
        let free = |i: usize| {
            let may = match tiers[i] {
                Tier::Keep => false,
                Tier::Cheap => !values[i].costly,
                Tier::Worth(_) | Tier::All => true,
            };
            may && values[i].free && stops.get(i) != Some(&true)
        };
        let free: Vec<bool> = (0..values.len()).map(free).collect();
        let price = |i: usize| match tiers[i] {
            Tier::Worth(price) => Some(price),
            _ => None,
        };
        // What it costs to keep a value.
        let cost = |i: usize| match values[i].view && free[i] {
            true => INF,
            false => (values[i].bytes)
                .saturating_mul(price(i).unwrap_or(1))
                .min(INF),
        };
        // Nodes that no path joins, such as those of two layers, have a net each.
        fn find(root: &mut [usize], mut i: usize) -> usize {
            while root[i] != i {
                root[i] = root[root[i]];
                i = root[i];
            }
            i
        }
        let mut root: Vec<usize> = (0..values.len()).collect();
        for i in (0..values.len()).filter(|&i| free[i]) {
            for &a in &values[i].args {
                let [i, a] = [i, a].map(|x| find(&mut root, x));
                root[a] = i;
            }
        }
        let mut nets: Vec<Net> = Vec::new();
        let mut of: Vec<Option<usize>> = vec![None; values.len()];
        // The vertex that gives the value of each node, once it has one.
        let mut out: Vec<Option<usize>> = vec![None; values.len()];
        let mut marked = Vec::new();
        for (i, value) in values.iter().enumerate().filter(|&(i, _)| free[i]) {
            let k = *of[find(&mut root, i)].get_or_insert_with(|| {
                nets.push(Net::default());
                nets.len() - 1
            });
            let net = &mut nets[k];
            // One vertex takes the arguments and the next one gives the value.
            let vin = net.vertex();
            for &a in &value.args {
                let from = *out[a].get_or_insert_with(|| {
                    let v = net.vertex();
                    net.edge(SRC, v, cost(a));
                    if values[a].needed {
                        net.edge(v, SINK, INF);
                    }
                    v
                });
                net.edge(from, vin, INF);
            }
            let v = net.vertex();
            net.edge(vin, v, cost(i));
            if price(i).is_some() {
                net.edge(SRC, vin, value.flops.min(INF));
            }
            if value.needed {
                net.edge(v, SINK, INF);
            }
            out[i] = Some(v);
            marked.push((i, k, vin));
        }
        let sides: Vec<Arc<[bool]>> = nets.into_iter().map(|net| self.side(net)).collect();
        let mut marks = vec![false; values.len()];
        for (i, k, vin) in marked {
            marks[i] = sides[k][vin];
        }
        marks
    }

    /// The vertices of `net` on the side of the sink.
    fn side(&self, net: Net) -> Arc<[bool]> {
        if let Some(side) = self.nets.lock().unwrap().get(&net) {
            return side.clone();
        }
        let mut flow = Flow::of(&net);
        flow.max_flow();
        let side: Arc<[bool]> = flow.reaches().into();
        self.nets.lock().unwrap().insert(net, side.clone());
        side
    }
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

/// The source and the sink of a [`Net`].
const SRC: usize = 0;
const SINK: usize = 1;

/// A flow network: how many vertices it has beside [`SRC`] and [`SINK`] and
/// its edges, from one vertex to another with a capacity.
#[derive(Default, PartialEq, Eq, Hash)]
struct Net {
    vertices: usize,
    edges: Vec<(usize, usize, u64)>,
}

impl Net {
    fn vertex(&mut self) -> usize {
        self.vertices += 1;
        self.vertices + 1
    }

    fn edge(&mut self, a: usize, b: usize, cap: u64) {
        self.edges.push((a, b, cap));
    }
}

/// Dinic's maximum flow of a [`Net`].
struct Flow {
    /// Edges in pairs: edge `e` and its reverse `e ^ 1`.
    to: Vec<usize>,
    cap: Vec<u64>,
    adj: Vec<Vec<usize>>,
}

impl Flow {
    fn of(net: &Net) -> Flow {
        let mut flow = Flow {
            to: Vec::new(),
            cap: Vec::new(),
            adj: vec![Vec::new(); net.vertices + 2],
        };
        for &(a, b, cap) in &net.edges {
            for (x, y, c) in [(a, b, cap), (b, a, 0)] {
                flow.adj[x].push(flow.to.len());
                flow.to.push(y);
                flow.cap.push(c);
            }
        }
        flow
    }

    fn max_flow(&mut self) {
        let (s, t) = (SRC, SINK);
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

    /// The vertices that can still reach the sink through edges with capacity
    /// left.
    fn reaches(&self) -> Vec<bool> {
        let t = SINK;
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
