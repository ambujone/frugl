//! Forward values that the backward pass can compute where it reads them,
//! from values that it keeps anyway.

use crate::remat::{INLINE, forward, is_arithmetic, is_given, is_view};
use frugl_ir::{Graph, Op, Persistent, Phase};
use frugl_sched::{Target, compute_dtype, fusing_readers};

/// The most values a kernel loads to compute one again. It then loads at
/// most one more than it did, and the forward pass stores one less.
const LOADS: usize = 2;

/// The forward nodes that are worth computing again even without a budget,
/// to pass to [`crate::rewrite`]. That gives each backward node that reads
/// one a copy of its own, which the scheduler fuses into the kernel of that
/// node. So the step has no more kernels than before and one buffer less
/// for each such value. A SwiGLU layer keeps its gate `z` and
/// `t = tanh(z / 2)` for the backward pass. It need not keep
/// `s = t / 2 + 1 / 2` and `z * s` as well.
///
/// A value that the backward pass reads is marked, with the nodes between
/// it and the values its copy loads, when:
///
/// - the copy takes at most [`INLINE`] arithmetic ops and loads at most
///   [`LOADS`] values,
/// - each of those is given or is kept for the backward pass in any case,
///   at least until the last node that reads the copy,
/// - only nodes that fuse their operands read the value after the forward
///   pass, and none reads a view of it,
/// - no matmul of the forward pass reads it. It has a buffer there in any
///   case. A GEMM on CUDA also multiplies its products by a constant
///   instead of reading a scaled value that only matmuls read, and that
///   rounds in another way. So a value that loses its other readers could
///   change the bits of the step,
/// - it is no output and no other layer reads it.
///
/// On an NVIDIA GPU the ops may also be `tanh`, `exp` and the like: they
/// take less time there than a load and a store of their value. And a value
/// is there until the kernel that reads it runs, which computes all ops
/// fused into it. So a GELU layer keeps its input and nothing else.
pub fn inline(g: &Graph, target: Target) -> Vec<bool> {
    let n = g.nodes.len();
    let fwd = forward(g);
    let fusing = fusing_readers(g);
    let cuda = target.cuda();
    let cheap = |op: &Op| is_arithmetic(op) || (cuda && matches!(op, Op::Unary(_)));
    // The nodes that read each value, and the last node of the kernel that
    // computes it, as far as values with one reader tell.
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut end: Vec<usize> = (0..n).collect();
    // The last node after the forward pass that reads each value, itself or
    // through views, and whether the value has to stay as it is.
    let mut last: Vec<Option<usize>> = vec![None; n];
    let mut stays = vec![false; n];
    let mut to_matmul = vec![false; n];
    for v in (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value)) {
        stays[v.index()] = true;
    }
    for (i, node) in g.nodes.iter().enumerate().rev() {
        let view = is_view(&node.op);
        let matmul = matches!(node.op, Op::MatMul { .. }) || (view && to_matmul[i]);
        if let &[r] = &readers[i][..]
            && cuda
            && fusing[r]
            && !stays[i]
            && cheap(&node.op)
        {
            end[i] = end[r];
        }
        for a in node.args.iter().map(|a| a.index()) {
            if readers[a].last() != Some(&i) {
                readers[a].push(i);
            }
            if !fwd[i] {
                last[a] = last[a].max(Some(end[i]));
                stays[a] |= !fusing[i] || node.origin.phase == Phase::Update;
            } else {
                to_matmul[a] |= matmul;
                stays[a] |= matmul
                    || (view && last[i].is_some())
                    || node.origin.layer != g.nodes[a].origin.layer;
            }
            if view {
                last[a] = last[a].max(last[i]);
            }
        }
    }
    let mut marked = vec![false; n];
    for i in 0..n {
        let Some(end) = last[i].filter(|_| fwd[i] && !stays[i]) else {
            continue;
        };
        let mut copy = Inlined {
            g,
            last: &last,
            marked: &marked,
            cheap: &cheap,
            end,
            nodes: Vec::new(),
            loads: Vec::new(),
        };
        if copy.compute(i) {
            for k in copy.nodes {
                marked[k] = true;
            }
        }
    }
    marked
}

/// The copy of a value that nodes up to `end` read.
struct Inlined<'a> {
    g: &'a Graph,
    /// The last node after the forward pass that reads each value.
    last: &'a [Option<usize>],
    /// The values that are not kept.
    marked: &'a [bool],
    /// Whether the copy may compute an op.
    cheap: &'a dyn Fn(&Op) -> bool,
    end: usize,
    /// The ops it computes. One that it computes twice is in here twice.
    nodes: Vec<usize>,
    /// The values it loads.
    loads: Vec<usize>,
}

impl Inlined<'_> {
    /// Adds node `i`. Returns false if the copy would cost too much.
    fn compute(&mut self, i: usize) -> bool {
        let n = &self.g.nodes[i];
        self.nodes.push(i);
        self.nodes.len() <= INLINE
            && (self.cheap)(&n.op)
            && compute_dtype(n.ty.dtype) == Some(n.ty.dtype)
            && n.args.iter().all(|a| self.read(a.index()))
    }

    /// Adds what gives the value of node `a`: a load if the value is there,
    /// or its ops if the backward pass does not read it otherwise.
    fn read(&mut self, a: usize) -> bool {
        let b = buffer(self.g, a);
        let node = &self.g.nodes[b];
        let trains = |t: Persistent| self.g.updates.iter().any(|u| u.target == t);
        let there = match node.op {
            Op::Const(_) => return true,
            // An update waits for the last node that reads the old value.
            Op::Param(p) => !trains(Persistent::Param(p)),
            Op::State(s) => !trains(Persistent::State(s)),
            _ => is_given(self.g, node) || (!self.marked[b] && self.last[b] >= Some(self.end)),
        };
        if !there {
            let free = self.marked[b] || self.last[b].is_none();
            return a == b && free && self.compute(b);
        }
        if !self.loads.contains(&b) {
            self.loads.push(b);
        }
        self.loads.len() <= LOADS
    }
}

/// The node whose buffer node `i` reads: itself or, for a view, the value
/// that it is a view of.
pub(crate) fn buffer(g: &Graph, mut i: usize) -> usize {
    while is_view(&g.nodes[i].op) {
        i = g.nodes[i].args[0].index();
    }
    i
}
