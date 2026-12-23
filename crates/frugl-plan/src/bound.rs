//! A lower bound on the transient memory of a plan, found without making
//! the plan.

use crate::live::aligned;
use crate::remat::{for_each_reader, forward, is_view, rewrite_mapped};
use frugl_ir::{DType, Graph, Op, Phase};
use frugl_sched::{REACH, Target, by_frozen, in_parts, own_buffers};

/// What [`Bound::transient`] needs to know of a step, which is the same for
/// every plan.
///
/// The scheduler makes kernels in node order. A plan keeps the nodes of the
/// step without recomputation in their order and puts each copy right
/// before the first node that needs it (see [`crate::rewrite`]). Only
/// updates may move further back. On CUDA a kernel that runs one thread per
/// element may move forward, past at most [`REACH`] nodes.
pub(crate) struct Bound {
    /// The step without recomputation.
    g: Graph,
    /// The node of the original step that each node is.
    node: Vec<usize>,
    forward: Vec<bool>,
    /// Values with a buffer of their own (see [`own_buffers`]), apart from
    /// those of updates, which may move into a param or state (see
    /// [`crate::update_in_place`]).
    own: Vec<bool>,
    /// Those of `own` whose copy surely has one too, as far as its op tells.
    /// A copy has fewer readers, so a matmul may pick its matrices from the
    /// table of a gather, and on CUDA a GEMM may compute a sum or a scaled
    /// value.
    copied: Vec<bool>,
    /// Whether kernels may move forward.
    moves: bool,
    /// Whether kernels may store the f32 value of a forward node in f16.
    half: Vec<bool>,
    /// Whether the kernels that make and read a value may run in parts, which
    /// takes only a part of its memory. A value that the backward pass reads
    /// from the forward pass is whole.
    parts: Vec<bool>,
}

impl Bound {
    pub fn new(step: &Graph, target: Target) -> Bound {
        let (g, map) = rewrite_mapped(step, &[], target);
        let mut node = vec![0; g.nodes.len()];
        for (i, new) in map.iter().enumerate() {
            if let Some(new) = new {
                node[new.index()] = i;
            }
        }
        let mut own = own_buffers(&g, target);
        for u in &g.updates {
            let mut v = u.value.index();
            while is_view(&g.nodes[v].op) || g.nodes[v].op == Op::Cast {
                own[v] = false;
                v = g.nodes[v].args[0].index();
            }
            own[v] = false;
        }
        for (own, n) in own.iter_mut().zip(&g.nodes) {
            *own &= n.origin.phase != Phase::Update;
        }
        let copied = (g.nodes.iter().zip(&own))
            .map(|(n, &own)| {
                let by_gemm = matches!(n.op, Op::MatMul { .. } | Op::Binary(_));
                own && !matches!(n.op, Op::Gather { .. }) && !(target.cuda() && by_gemm)
            })
            .collect();
        let mut half = vec![matches!(target, Target::CudaF16 { .. }); g.nodes.len()];
        if target.cuda() {
            by_frozen(&g).for_each(|x| half[x] = true);
        }
        Bound {
            node,
            forward: forward(&g),
            own,
            copied,
            moves: target.cuda(),
            half,
            parts: match target.cuda() {
                true => in_parts(&g),
                false => vec![false; g.nodes.len()],
            },
            g,
        }
    }

    /// The least transient bytes of the plan that recomputes the nodes of
    /// the step that `marks` marks and stores the forward values that the
    /// backward pass reads as `activations`, if given.
    ///
    /// It is the most that the values which surely have a buffer take at
    /// once, each from the kernel that computes it to the last that reads it.
    pub fn transient(&self, marks: &[bool], activations: Option<DType>) -> u64 {
        let nodes = &self.g.nodes;
        let n = nodes.len();
        let marked: Vec<bool> = (0..n)
            .map(|i| self.forward[i] && marks[self.node[i]])
            .collect();
        let each = for_each_reader(&self.g, &marked);
        // The forward pass comes first.
        let forward_nodes = self.forward.iter().filter(|&&f| f).count();
        // For each node the first one that is at most `REACH` nodes before it
        // in every plan. A plan may drop a marked node.
        let mut near = vec![0; n];
        let (mut first, mut between) = (0, 0);
        for i in 0..n {
            near[i] = first;
            between += usize::from(!marked[i]);
            while between > REACH {
                between -= usize::from(!marked[first]);
                first += 1;
            }
        }
        // When a node that runs at time `t` may have run already.
        let sooner = |op: &Op, t: usize| match op {
            _ if !self.moves => t,
            Op::MatMul { .. } | Op::MatMulAdd { .. } | Op::Softmax | Op::SoftmaxBwd => t,
            _ => (2 * near[t / 2]).saturating_sub(2),
        };
        // Node `i` runs at time `2 * i + 1`, after the copies made for it.
        // For each value, or the copies of a marked one: the last time that
        // it is read and the first and the last time that a copy is made.
        let mut last = vec![0; n];
        let mut made = vec![usize::MAX; n];
        let mut again = vec![0; n];
        // Whether a matmul or a view reads it, which compute no op where they
        // read its value, whether a kernel of the forward pass reads it and
        // whether a later one does. No value fuses into two kernels.
        let mut stored = vec![false; n];
        let mut early = vec![false; n];
        let mut late = vec![false; n];
        // Copies that an update may need first, so that `made` is too early.
        let mut vague = vec![false; n];
        // The plan is not scheduled yet, so no check says that the sizes add
        // up in 64 bits.
        let mut delta = vec![0i128; 2 * n + 2];
        let mut product = vec![0i128; 2 * n + 2];
        for (i, node) in nodes.iter().enumerate().rev() {
            let copy = marked[i];
            let fuses = fuses(&node.op);
            if self.forward[i] && (early[i] || !copy && (stored[i] || !fuses)) {
                node.args.iter().for_each(|a| early[a.index()] = true);
            }
            let time = if copy { made[i] } else { 2 * i + 1 };
            if time == usize::MAX {
                continue;
            }
            let buffer = match copy {
                true => self.copied[i] && !each[i] && !vague[i] && (stored[i] || !fuses),
                false => self.own[i] && (stored[i] || !fuses || early[i] && late[i]),
            };
            let kept = self.forward[i] && !copy && last[i] > 2 * forward_nodes;
            if buffer && last[i] > time && (kept || !self.parts[i]) {
                let forward = self.forward[i] && node.ty.dtype == DType::F32;
                let dtype = match activations {
                    Some(d) if forward && !copy => d,
                    _ if forward && self.half[i] => DType::F16,
                    _ => node.ty.dtype,
                };
                let bytes = aligned(dtype.bytes(node.ty.elems())) as i128;
                delta[time + 1] += bytes;
                delta[last[i] + 1] -= bytes;
                // A GEMM writes its product next to all that it reads.
                if !copy && matches!(node.op, Op::MatMul { .. }) {
                    product[time] = bytes;
                }
            }

            let view = is_view(&node.op);
            let forward = self.forward[i] && !copy;
            // A matmul_add adds to the value or to a copy as large.
            let sum = matches!(node.op, Op::MatMulAdd { .. }).then(|| node.args[2]);
            let reads = match node.origin.phase {
                Phase::Update => time,
                _ => sooner(&node.op, time),
            };
            for a in &node.args {
                let view = view || sum == Some(*a);
                let x = self.g.node(*a);
                let a = a.index();
                // A view of the whole value keeps it for the view's readers.
                let until = match view && node.ty.elems() >= x.ty.elems() {
                    true => last[i].max(reads),
                    false if each[i] => sooner(&node.op, again[i]),
                    false => reads,
                };
                last[a] = last[a].max(until);
                // A view of a sum may fuse with it.
                let stores = matches!(node.op, Op::MatMul { .. } | Op::MatMulAdd { .. })
                    || view && !matches!(x.op, Op::Reduce { .. });
                if forward {
                    stored[a] |= stores && !marked[a];
                    continue;
                }
                stored[a] |= stores;
                late[a] = true;
                made[a] = made[a].min(time & !1);
                again[a] = again[a].max(if each[i] { again[i] } else { time & !1 });
                vague[a] |= node.origin.phase == Phase::Update || vague[i];
            }
        }
        let (mut live, mut most) = (0, 0);
        for (d, p) in delta.iter().zip(&product) {
            live += d;
            most = most.max(live + p);
        }
        u64::try_from(most).unwrap_or(u64::MAX)
    }
}

/// Whether a kernel may compute `op` where it reads its value, on any
/// target.
fn fuses(op: &Op) -> bool {
    matches!(
        op,
        Op::Unary(_)
            | Op::Binary(_)
            | Op::Where
            | Op::Cast
            | Op::Reduce { .. }
            | Op::Pad { .. }
            | Op::SoftmaxBwd
            | Op::CausalMask { .. }
    ) || is_view(op)
}
