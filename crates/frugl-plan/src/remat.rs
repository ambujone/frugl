//! The order of a training step graph and recomputation of forward values
//! in the backward pass.

use frugl_ir::{
    BinaryOp, DType, Graph, Node, NodeId, Op, Origin, Persistent, Phase, SCALE, UnaryOp,
};
pub(crate) use frugl_sched::is_view;
use frugl_sched::{Target, compute_dtype, joined_gradients};

/// Whether each node belongs to the forward pass: its phase is forward and
/// so are all its arguments.
pub(crate) fn forward(g: &Graph) -> Vec<bool> {
    let mut f = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let v = n.origin.phase == Phase::Forward && n.args.iter().all(|a| f[a.index()]);
        f.push(v);
    }
    f
}

/// True for nodes whose value is given, not computed: leaves, constants
/// and a param stored narrow, such as in bf16, read as f32, which the
/// scheduler makes a view of the param (see [`crate::store_params`]).
pub(crate) fn is_given(g: &Graph, n: &Node) -> bool {
    let narrow = |d: DType| compute_dtype(d) != Some(d);
    let param_read = |a: &Node| matches!(a.op, Op::Param(_)) && narrow(a.ty.dtype);
    n.op.leaf().is_some()
        || matches!(n.op, Op::Const(_))
        || (n.op == Op::Cast && n.ty.dtype == DType::F32 && param_read(g.node(n.args[0])))
}

/// The most arithmetic ops a recomputed value may take to be computed
/// again for each node that reads it.
pub(crate) const INLINE: usize = 8;

/// Rewrites a training step graph. Returns a graph with the same outputs
/// and updates, which computes the same values.
///
/// Every forward node marked in `recompute` that a later node reads is
/// computed again, with [`Phase::Recompute`], right before the first node
/// after the forward pass that needs it. Those nodes then read the copy
/// instead of the forward value, which no longer has to stay alive until
/// the backward pass. A copy reads the copies of its own marked arguments,
/// so a marked chain is recomputed from the unmarked values it starts from.
/// A marked value made by at most [`INLINE`] arithmetic ops, such as a
/// bias add or a layernorm's scaling, is copied for each node that reads it
/// instead, so the scheduler can fuse it into that node and it needs no
/// memory at all. Ops like `exp` and `tanh` cost much more than arithmetic,
/// so their values are recomputed once and shared. With CUDA so are those that
/// several matmuls of the backward pass read, which fuse with nothing: one copy
/// lets one GEMM compute their gradients together (see [`joined_gradients`])
/// and is rounded to f16 once.
///
/// Optimizer update nodes move up to just after the last node they depend
/// on and, for the node that gives a param or state its new value, after
/// the last other node that reads that param or state. Each gradient can
/// then be used and freed as soon as it is complete, instead of staying
/// alive until the end of the backward pass. For [`Target::Cuda`] an update
/// also waits for the gradients that one GEMM computes together with its own
/// (see [`joined_gradients`]). An input that only updates read comes from
/// another card (see [`frugl_ir::CROSS`]), so it stays after the backward
/// pass. In a step with a [`SCALE`] all updates stay there: if a gradient does
/// not fit f16, the step runs again and may have changed nothing. Nodes that no
/// output or update needs are dropped.
pub fn rewrite(g: &Graph, recompute: &[bool], target: Target) -> Graph {
    rewrite_mapped(g, recompute, &[], false, target).0
}

/// As [`rewrite`], with the new node of each node of `g` that is still
/// there. Of the nodes that `twice` marks, the backward pass reads a copy of
/// its own and the recomputed values another, each made right before the first
/// node that needs it.
pub(crate) fn rewrite_mapped(
    g: &Graph,
    recompute: &[bool],
    twice: &[bool],
    short: bool,
    target: Target,
) -> (Graph, Vec<Option<NodeId>>) {
    let fwd = forward(g);
    let marked: Vec<bool> = (0..g.nodes.len())
        .map(|i| fwd[i] && recompute.get(i).copied().unwrap_or(false))
        .collect();
    let mut b = Builder {
        g,
        nodes: Vec::with_capacity(2 * g.nodes.len()),
        update: Vec::with_capacity(2 * g.nodes.len()),
        map: vec![None; g.nodes.len()],
        copy: vec![[None; 2]; g.nodes.len()],
        twice,
        each: for_each_reader(g, &marked, target.cuda(), short),
        marked,
    };
    for i in (0..g.nodes.len()).filter(|&i| fwd[i]) {
        let n = &g.nodes[i];
        let args = n.args.iter().map(|a| b.map[a.index()].unwrap()).collect();
        b.map[i] = Some(b.push(n, n.origin.clone(), args, false));
    }
    for i in (0..g.nodes.len()).filter(|&i| !fwd[i]) {
        let n = &g.nodes[i];
        let args = n.args.iter().map(|a| b.value(a.index(), true)).collect();
        let update = n.origin.phase == Phase::Update;
        b.map[i] = Some(b.push(n, n.origin.clone(), args, update));
    }
    let groups = match target {
        Target::Cuda | Target::CudaF16 { .. } => b.joined(),
        Target::Cpu | Target::Gpu | Target::Chip => Vec::new(),
    };
    let order = b.order(&groups);
    let (out, new) = finish(g, b.nodes, &order, |i| b.map[i].unwrap());
    let map = b.map.iter().map(|m| new[m.unwrap().index()]).collect();
    (out, map)
}

/// The nodes that [`rewrite`] copies for each node that reads them, given
/// the forward nodes it recomputes. With `short`, not those that would keep
/// more memory than they save: a sum of several values that nothing else reads
/// after the forward pass, such as a convolution over time, is computed once.
/// So is a value that is read in slices, which are views of all of it and fuse
/// with nothing.
pub(crate) fn for_each_reader(g: &Graph, marked: &[bool], cuda: bool, short: bool) -> Vec<bool> {
    let fwd = match short {
        true => forward(g),
        false => Vec::new(),
    };
    let mut read = vec![false; fwd.len()];
    for (n, _) in g.nodes.iter().zip(&fwd).filter(|(_, f)| !**f) {
        n.args.iter().for_each(|a| read[a.index()] = true);
    }
    for (i, n) in g.nodes.iter().enumerate().rev() {
        if short && is_view(&n.op) && read[i] {
            read[n.args[0].index()] = true;
        }
    }
    let mut sliced = vec![false; g.nodes.len()];
    for n in g
        .nodes
        .iter()
        .filter(|n| short && matches!(n.op, Op::Slice { .. }))
    {
        sliced[n.args[0].index()] = true;
    }
    // How many matmuls of the backward pass read each.
    let mut matmuls = vec![0; g.nodes.len()];
    let backward = |n: &&Node| n.origin.phase == Phase::Backward;
    for n in g.nodes.iter().filter(backward).filter(|_| cuda) {
        if let Op::MatMul { .. } = n.op {
            for a in &n.args {
                let mut a = a.index();
                while g.nodes[a].op == Op::Reshape {
                    a = g.nodes[a].args[0].index();
                }
                matmuls[a] += 1;
            }
        }
    }
    // The ops of each such value, itself included, and the values it reads
    // that would live for it alone.
    let mut ops = vec![0usize; g.nodes.len()];
    let mut alone: Vec<Vec<usize>> = vec![Vec::new(); fwd.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        if short && marked[i] {
            let mut of: Vec<usize> = Vec::new();
            for a in n.args.iter().map(|a| a.index()).filter(|&a| marked[a]) {
                match ops[a] > 0 && matmuls[a] < 2 || is_view(&g.nodes[a].op) {
                    true => of.extend(&alone[a]),
                    false if !read[a] => of.push(a),
                    false => {}
                }
            }
            of.sort_unstable();
            of.dedup();
            alone[i] = of;
        }
        if marked[i] && is_arithmetic(&n.op) {
            let count = n.args.iter().fold(1, |s, a| s + ops[a.index()]);
            let held = alone.get(i).into_iter().flatten();
            let held: u64 = held.map(|&a| g.nodes[a].ty.bytes()).sum();
            let pays = held < 2 * n.ty.bytes() && !sliced[i];
            ops[i] = if count <= INLINE && pays { count } else { 0 };
        }
    }
    let each = |(ops, matmuls): (&usize, &i32)| *ops > 0 && *matmuls < 2;
    ops.iter().zip(&matmuls).map(each).collect()
}

/// Elementwise ops that cost about as much as an add.
pub(crate) fn is_arithmetic(op: &Op) -> bool {
    matches!(op, Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast) && !is_costly(op)
}

/// Ops that cost much more than an add per element: matmuls, convolutions,
/// softmax and the cross-entropy, and `exp`, `log`, `tanh`, `sin`, `cos` and `pow`.
pub(crate) fn is_costly(op: &Op) -> bool {
    match op {
        Op::Unary(u) => matches!(
            u,
            UnaryOp::Exp | UnaryOp::Log | UnaryOp::Tanh | UnaryOp::Sin | UnaryOp::Cos
        ),
        Op::Binary(b) => *b == BinaryOp::Pow,
        Op::MatMul { .. }
        | Op::MatMulAdd { .. }
        | Op::DecayMul { .. }
        | Op::DecaySolve { .. }
        | Op::Conv2d { .. }
        | Op::Softmax
        | Op::SoftmaxXent { .. } => true,
        _ => false,
    }
}

/// A copy of `n` without the path of its scope, which only reports read.
pub(crate) fn without_scope(n: &Node) -> Node {
    Node {
        op: n.op.clone(),
        args: n.args.clone(),
        ty: n.ty.clone(),
        origin: Origin {
            scope: String::new(),
            ..n.origin
        },
    }
}

struct Builder<'g> {
    g: &'g Graph,
    /// Nodes in the order they are made, with arguments that index this
    /// list.
    nodes: Vec<Node>,
    /// Whether each made node is an optimizer update node.
    update: Vec<bool>,
    /// The made node of each node of `g`.
    map: Vec<Option<NodeId>>,
    /// The shared recomputed copy of each marked forward node of `g`, and
    /// that of a node in `twice` for the backward pass.
    copy: Vec<[Option<NodeId>; 2]>,
    twice: &'g [bool],
    /// Forward nodes of `g` to recompute.
    marked: Vec<bool>,
    /// Marked nodes that are copied for each reader.
    each: Vec<bool>,
}

impl Builder<'_> {
    /// Makes node `n` of the graph again, to read `args`.
    fn push(&mut self, n: &Node, origin: Origin, args: Vec<NodeId>, update: bool) -> NodeId {
        self.nodes.push(Node {
            op: n.op.clone(),
            args,
            ty: n.ty.clone(),
            origin,
        });
        self.update.push(update);
        NodeId(self.nodes.len() as u32 - 1)
    }

    /// The value of node `i` of `g` for a node after the forward pass: the
    /// forward node, or a recomputed copy if `i` is marked. `own` says that
    /// the backward pass reads it, itself or through nodes in `twice`.
    fn value(&mut self, i: usize, own: bool) -> NodeId {
        if !self.marked[i] {
            return self.map[i].unwrap();
        }
        let own = own && self.twice.get(i).copied().unwrap_or(false);
        if let Some(c) = self.copy[i][own as usize] {
            return c;
        }
        let n = &self.g.nodes[i];
        // A value in `twice` comes last, so that only what needs it runs while
        // it lives.
        let mut order: Vec<usize> = (0..n.args.len()).collect();
        order.sort_by_key(|&k| self.twice.get(n.args[k].index()) == Some(&true));
        let mut args = n.args.clone();
        for k in order {
            args[k] = self.value(n.args[k].index(), own);
        }
        let scope = match n.origin.scope.strip_prefix("fwd") {
            Some(rest) if rest.is_empty() || rest.starts_with('/') => format!("recompute{rest}"),
            _ => format!("recompute/{}", n.origin.scope),
        };
        let origin = Origin {
            phase: Phase::Recompute,
            scope,
            ..n.origin
        };
        let c = self.push(n, origin, args, false);
        if !self.each[i] {
            self.copy[i][own as usize] = Some(c);
        }
        c
    }

    /// The made nodes of each group of [`joined_gradients`], found with
    /// every update after the backward pass, where it reads no gradient
    /// early.
    fn joined(&self) -> Vec<Vec<usize>> {
        let (update, other): (Vec<usize>, Vec<usize>) =
            (0..self.nodes.len()).partition(|&i| self.update[i]);
        let order = [other, update].concat();
        let nodes = self.nodes.iter().map(without_scope).collect();
        let (g, new) = finish(self.g, nodes, &order, |i| self.map[i].unwrap());
        let mut made = vec![0; g.nodes.len()];
        for (i, n) in new.iter().enumerate() {
            if let Some(n) = n {
                made[n.index()] = i;
            }
        }
        let nodes = |group: Vec<NodeId>| group.iter().map(|n| made[n.index()]).collect();
        joined_gradients(&g).into_iter().map(nodes).collect()
    }

    /// The final order of the made nodes. Other nodes keep the order they
    /// were made in. Each update node goes right after the latest node it
    /// must follow. One that reads a node of one of `groups`, or a reshape
    /// of it, follows all nodes of the group and their reshapes.
    fn order(&self, groups: &[Vec<usize>]) -> Vec<usize> {
        let n = self.nodes.len();
        // Position of each non-update node and the param or state each
        // node reads or views directly.
        let mut pos = vec![0usize; n];
        let mut aliases: Vec<Option<Persistent>> = vec![None; n];
        let mut last_read: Vec<(Persistent, usize)> = Vec::new();
        let mut k = 0;
        for (i, node) in self.nodes.iter().enumerate() {
            aliases[i] = match node.op {
                Op::Param(p) => Some(Persistent::Param(p)),
                Op::State(s) => Some(Persistent::State(s)),
                ref op if is_view(op) => aliases[node.args[0].index()],
                _ => None,
            };
            if self.update[i] {
                continue;
            }
            k += 1;
            pos[i] = k;
            for a in &node.args {
                if let Some(t) = aliases[a.index()] {
                    match last_read.iter_mut().find(|x| x.0 == t) {
                        Some(x) => x.1 = k,
                        None => last_read.push((t, k)),
                    }
                }
            }
        }
        // The group of each node and the last position of each group.
        let mut group = vec![None; n];
        let mut last = vec![0; groups.len()];
        for (k, nodes) in groups.iter().enumerate() {
            nodes.iter().for_each(|&i| group[i] = Some(k));
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if node.op == Op::Reshape {
                group[i] = group[node.args[0].index()];
            }
            if let Some(k) = group[i] {
                last[k] = pos[i].max(last[k]);
            }
        }
        let mut target = vec![None; n];
        for u in &self.g.updates {
            target[self.map[u.value.index()].unwrap().index()] = Some(u.target);
        }
        let again = self.g.scalars.iter().any(|s| s.name == SCALE);
        let mut after: Vec<Vec<usize>> = vec![Vec::new(); k + 1];
        for (i, node) in self.nodes.iter().enumerate() {
            if !self.update[i] {
                continue;
            }
            let ready = |a: usize| group[a].map_or(pos[a], |k| last[k]);
            let mut slot = node
                .args
                .iter()
                .map(|a| ready(a.index()))
                .max()
                .unwrap_or(0);
            // A value that comes from another card waits for its pass, which
            // may need every gradient of this one.
            if again || matches!(node.op, Op::Input(_)) {
                slot = k;
            }
            if let Some(t) = target[i]
                && let Some(x) = last_read.iter().find(|x| x.0 == t)
            {
                slot = slot.max(x.1);
            }
            pos[i] = slot;
            after[slot].push(i);
        }
        let mut order = Vec::with_capacity(n);
        order.extend(&after[0]);
        let rest = (0..n).filter(|&i| !self.update[i]);
        for (k, i) in rest.enumerate() {
            order.push(i);
            order.extend(&after[k + 1]);
        }
        order
    }
}

/// Builds the graph of `nodes` (whose arguments index `nodes`) in `order`,
/// with `g`'s declarations and with outputs and updates mapped by `map`,
/// keeping only the nodes they need. Also gives the new node of each of
/// `nodes`.
pub(crate) fn finish(
    g: &Graph,
    nodes: Vec<Node>,
    order: &[usize],
    map: impl Fn(usize) -> NodeId,
) -> (Graph, Vec<Option<NodeId>>) {
    let mut live = vec![false; nodes.len()];
    let mut stack: Vec<usize> = g
        .outputs
        .iter()
        .map(|o| o.node)
        .chain(g.updates.iter().map(|u| u.value))
        .map(|v| map(v.index()).index())
        .collect();
    while let Some(i) = stack.pop() {
        if !std::mem::replace(&mut live[i], true) {
            stack.extend(nodes[i].args.iter().map(|a| a.index()));
        }
    }
    let mut out = Graph {
        params: g.params.clone(),
        states: g.states.clone(),
        inputs: g.inputs.clone(),
        scalars: g.scalars.clone(),
        ..Graph::default()
    };
    out.nodes.reserve(live.iter().filter(|&&l| l).count());
    let mut new = vec![None; nodes.len()];
    let mut nodes: Vec<Option<Node>> = nodes.into_iter().map(Some).collect();
    for &i in order.iter().filter(|&&i| live[i]) {
        let mut n = nodes[i].take().unwrap();
        for a in &mut n.args {
            *a = new[a.index()].expect("arguments come first");
        }
        out.nodes.push(n);
        new[i] = Some(NodeId(out.nodes.len() as u32 - 1));
    }
    let at = |v: NodeId| new[map(v.index()).index()].unwrap();
    for o in &g.outputs {
        out.add_output(&o.name, at(o.node));
    }
    for u in &g.updates {
        out.add_update(u.target, at(u.value));
    }
    (out, new)
}

/// Floating-point operations of node `n` of `g`, by a simple model: a
/// matmul or a convolution does 2 per multiply-add, a softmax 5 per element, a reduction one
/// per element it reads and other elementwise ops, masks and the
/// cross-entropy ops one per element they write. Leaves, constants, views
/// and ops that only move data (pad, gather, scatter_add, iota) count 0. A
/// count that does not fit in 64 bits is `u64::MAX`.
pub fn node_flops(g: &Graph, n: &Node) -> u64 {
    let out = n.ty.elems() as u64;
    let arg = |k: usize| g.ty(n.args[k]).elems() as u64;
    match &n.op {
        Op::MatMul { ta, .. } | Op::MatMulAdd { ta, .. } => {
            let a = g.ty(n.args[0]);
            let r = a.rank();
            let k = if *ta { a.shape[r - 2] } else { a.shape[r - 1] };
            (2 * out).saturating_mul(k as u64)
        }
        // Each step decays the state, adds to it and multiplies it.
        Op::DecayMul { .. } | Op::DecaySolve { .. } => {
            let k = *g.ty(n.args[0]).shape.last().unwrap();
            (5 * out).saturating_mul(k as u64)
        }
        // All three multiply each element of `y` by one filter `w[o]`.
        Op::Conv2d { .. } | Op::Conv2dInputBwd { .. } | Op::Conv2dWeightBwd { .. } => {
            let (y, w) = match &n.op {
                Op::Conv2d { .. } => (&n.ty, g.ty(n.args[1])),
                Op::Conv2dInputBwd { .. } => (g.ty(n.args[0]), g.ty(n.args[1])),
                _ => (g.ty(n.args[0]), &n.ty),
            };
            2 * (y.elems() * (w.elems() / w.shape[0])) as u64
        }
        Op::Softmax | Op::SoftmaxBwd => 5 * out,
        Op::Reduce { .. } => arg(0),
        Op::SoftmaxXent { .. } => 5 * arg(0),
        Op::SoftmaxXentBwd { .. } => 5 * out,
        Op::Unary(_)
        | Op::Binary(_)
        | Op::Where
        | Op::Cast
        | Op::CausalMask { .. }
        | Op::Dropout { .. }
        | Op::Random { .. } => out,
        _ => 0,
    }
}

/// The floating-point operations of a whole step, by [`node_flops`].
pub fn flops(g: &Graph) -> u64 {
    (g.nodes.iter()).fold(0, |sum: u64, n| sum.saturating_add(node_flops(g, n)))
}
