//! A lower bound on the transient memory of a plan, found without making
//! the plan.

use crate::live::aligned;
use crate::lower::lower;
use crate::remat::{for_each_reader, forward, is_view, rewrite_mapped, without_scope};
use frugl_ir::{DType, Graph, NodeId, Op, Phase};
use frugl_sched::{REACH, Target, Values, in_f16, in_parts, may_be_f16, never_in_parts, values};

/// What [`Bound::transient`] needs to know of a step, which is the same for
/// every plan. [`Bound::close`] makes one of the graph of a single plan.
///
/// The scheduler makes kernels in node order. A plan keeps the nodes of the
/// step without recomputation in their order and puts each copy right
/// before the first node that needs it (see [`crate::rewrite`]). Only
/// updates may move further back. On CUDA a kernel that runs one thread per
/// element may move forward, past at most [`REACH`] nodes.
pub(crate) struct Bound {
    /// The original step, for [`Bound::close`], which copies its nodes.
    step: Graph,
    /// The step without recomputation.
    g: Graph,
    /// The node of the original step that each node is.
    node: Vec<usize>,
    forward: Vec<bool>,
    /// Values with a buffer of their own (see [`Values::own`]), apart from
    /// those of updates, which may move into a param or state (see
    /// [`crate::update_in_place`]).
    own: Vec<bool>,
    /// Those of `own` whose copy surely has one too, as far as its op tells.
    /// A copy has fewer readers, so a matmul may pick its matrices from the
    /// table of a gather, and on CUDA a GEMM may compute a sum or a scaled
    /// value.
    copied: Vec<bool>,
    /// See [`Values::fused`].
    fused: Vec<bool>,
    /// For each add that a GEMM computes in place, the operand whose buffer
    /// then holds the sum.
    added_to: Vec<Option<NodeId>>,
    /// Whether kernels may move forward.
    moves: bool,
    /// Whether kernels may store the f32 value of a node in f16.
    half: Vec<bool>,
    /// Whether a value may be made only right before its last reader: the
    /// gradient of a softmax in f16, whose GEMM waits for its reader.
    waits: Vec<bool>,
    /// The first node of the kernel that may compute a node together with
    /// others, or the node itself (see [`by_tiles`]).
    with: Vec<usize>,
    /// Whether the kernels that make and read a value may run in parts, which
    /// takes only a part of its memory. A value that the backward pass reads
    /// from the forward pass is whole. So is one that lives across a kernel
    /// of `whole`.
    parts: Vec<bool>,
    /// How many of the first `i` nodes are kernels that surely run whole.
    whole: Vec<usize>,
    /// The nodes of the original step that [`never_in_parts`] gives.
    never: Vec<bool>,
}

impl Bound {
    pub fn new(step: &Graph, target: Target) -> Bound {
        let (g, map) = rewrite_mapped(step, &[], &[], false, target);
        let mut never = vec![false; step.nodes.len()];
        if target.cuda() && in_parts(&g).contains(&true) {
            let of = never_in_parts(&g, target);
            for (never, new) in never.iter_mut().zip(&map) {
                *never = new.is_some_and(|n| of[n.index()]);
            }
        }
        let mut half = vec![false; g.nodes.len()];
        if target.cuda() {
            may_be_f16(&g).for_each(|x| half[x] = true);
        }
        let nodes = step.nodes.iter().map(without_scope).collect();
        Bound {
            step: Graph {
                nodes,
                params: step.params.clone(),
                states: step.states.clone(),
                inputs: step.inputs.clone(),
                scalars: step.scalars.clone(),
                outputs: step.outputs.clone(),
                updates: step.updates.clone(),
            },
            ..Bound::of(g, &map, half, never, target)
        }
    }

    /// The least transient bytes that [`Bound::transient`] bounds, found from
    /// the graph of the plan itself. It takes longer and comes closer, as it
    /// knows which values of the plan have a buffer and which kernel reads
    /// them.
    pub fn close(
        &self,
        marks: &[bool],
        twice: &[bool],
        short: bool,
        activations: Option<DType>,
        target: Target,
    ) -> u64 {
        let (mut g, mut map) = rewrite_mapped(&self.step, marks, twice, short, target);
        if let Some(dtype) = activations {
            let (low, _, new) = lower(&g, dtype);
            for n in &mut map {
                *n = n.and_then(|n| new[n.index()]);
            }
            g = low;
        }
        let half = match target.cuda() {
            true => in_f16(&g),
            false => vec![false; g.nodes.len()],
        };
        Bound::of(g, &map, half, self.never.clone(), target).transient(&[], &[], false, None)
    }

    /// The bound of `g`, in which `map` gives the new nodes of the original
    /// step. `half` marks what a matmul by frozen weights may read in f16.
    fn of(
        g: Graph,
        map: &[Option<NodeId>],
        mut half: Vec<bool>,
        never: Vec<bool>,
        target: Target,
    ) -> Bound {
        let mut node = vec![usize::MAX; g.nodes.len()];
        for (i, new) in map.iter().enumerate() {
            if let Some(new) = new {
                node[new.index()] = i;
            }
        }
        let Values {
            mut own,
            fused,
            added_to,
        } = values(&g, target);
        for u in &g.updates {
            // A sum is where the value is that it goes on from.
            let mut at = Some(u.value);
            while let Some(v) = at {
                own[v.index()] = false;
                let n = g.node(v);
                at = match n.op {
                    Op::Cast => Some(n.args[0]),
                    Op::MatMulAdd { .. } | Op::ScatterAdd { acc: true, .. } => Some(n.args[2]),
                    _ if is_view(&n.op) => Some(n.args[0]),
                    _ => added_to[v.index()],
                };
            }
        }
        for (own, n) in own.iter_mut().zip(&g.nodes) {
            *own &= n.origin.phase != Phase::Update;
        }
        let mut with: Vec<usize> = (0..g.nodes.len()).collect();
        if matches!(target, Target::CudaF16 { .. }) {
            for (none, first) in by_tiles(&g) {
                for i in none {
                    own[i] = false;
                    with[i] = first.min(i);
                }
            }
        }
        let copied = (g.nodes.iter().zip(&own))
            .map(|(n, &own)| {
                let by_gemm = matches!(n.op, Op::MatMul { .. } | Op::Binary(_));
                own && !matches!(n.op, Op::Gather { .. }) && !(target.cuda() && by_gemm)
            })
            .collect();
        let forward = forward(&g);
        if matches!(target, Target::CudaF16 { .. }) {
            // What a GEMM multiplies has a copy in f16, which may live on alone.
            for n in g.nodes.iter().filter(|n| matches!(n.op, Op::MatMul { .. })) {
                for a in &n.args {
                    let mut a = a.index();
                    while is_view(&g.nodes[a].op) {
                        a = g.nodes[a].args[0].index();
                    }
                    half[a] = true;
                }
            }
            half.iter_mut().zip(&forward).for_each(|(h, f)| *h |= f);
        }
        let mut parts = match target.cuda() {
            true => in_parts(&g),
            false => vec![false; g.nodes.len()],
        };
        for (part, &i) in parts.iter_mut().zip(&node) {
            *part &= never.get(i) != Some(&true);
        }
        // A matmul by one matrix runs whole. Its batches fold into its rows,
        // unless A is a view, and up to three batches make no parts.
        let mut whole = vec![0];
        for (n, own) in g.nodes.iter().zip(&own) {
            let one = match n.op {
                Op::MatMul { ta, .. } if *own && n.origin.phase != Phase::Forward => {
                    let batches = n.ty.shape.iter().rev().skip(2).product::<usize>();
                    let [a, b] = [n.args[0], n.args[1]].map(|a| g.node(a));
                    let folds = !ta && !is_view(&a.op) && b.ty.shape.len() == 2;
                    batches <= 3 || folds
                }
                _ => false,
            };
            whole.push(whole[whole.len() - 1] + usize::from(one));
        }
        for (i, acc) in added_to.iter().enumerate().rev() {
            let Some(mut a) = acc.map(|a| a.index()) else {
                continue;
            };
            while is_view(&g.nodes[a].op) {
                a = g.nodes[a].args[0].index();
            }
            half[a] |= half[i];
            parts[a] |= parts[i];
        }
        let root = |n: NodeId| {
            let mut i = n.index();
            while is_view(&g.nodes[i].op) {
                i = g.nodes[i].args[0].index();
            }
            i
        };
        let mut waits = vec![false; g.nodes.len()];
        for n in g.nodes.iter().filter(|n| n.op == Op::SoftmaxBwd) {
            waits[root(n.args[1])] |= half[root(n.args[0])];
        }
        Bound {
            step: Graph::default(),
            node,
            forward,
            own,
            copied,
            fused,
            moves: target.cuda(),
            half,
            waits,
            with,
            parts,
            whole,
            never,
            added_to,
            g,
        }
    }

    /// The least transient bytes of the plan that recomputes the nodes of
    /// the step that `marks` marks, those that `twice` marks once for each of
    /// their two uses, and stores the forward values that the backward pass
    /// reads as `activations`, if given.
    ///
    /// It is the most that the values which surely have a buffer take at
    /// once, each from the kernel that computes it to the last that reads it.
    pub fn transient(
        &self,
        marks: &[bool],
        twice: &[bool],
        short: bool,
        activations: Option<DType>,
    ) -> u64 {
        let nodes = &self.g.nodes;
        let n = nodes.len();
        let marked: Vec<bool> = (0..n)
            .map(|i| self.forward[i] && marks.get(self.node[i]) == Some(&true))
            .collect();
        // Whether this is the graph that the plan schedules.
        let exact = activations.is_none() && !marked.contains(&true);
        let each = for_each_reader(&self.g, &marked, self.moves, short);
        // The forward pass comes first, with nodes of updates between its own.
        let forward_nodes = self.forward.iter().rposition(|&f| f).map_or(0, |i| i + 1);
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
                _ if exact => self.own[i],
                true => self.copied[i] && !each[i] && !vague[i] && (stored[i] || !fuses),
                false => self.own[i] && (stored[i] || !fuses || early[i] && late[i]),
            };
            let kept = self.forward[i] && !copy && last[i] > 2 * forward_nodes;
            // Kernels run in parts only if all of them between those that
            // make and read the value do. A value that is computed twice has a
            // copy on each side of the others.
            let twice = twice.get(self.node[i]) == Some(&true);
            let from = if self.waits[i] {
                last[i].max(1) - 1
            } else {
                time
            };
            let across = || !twice && self.whole[last[i] / 2] > self.whole[from.div_ceil(2)];
            if buffer && last[i] > time && (kept || !self.parts[i] || across()) {
                let dtype = match (activations, node.ty.dtype) {
                    (Some(d), DType::F32) if self.forward[i] && !copy => d,
                    (_, DType::F32) if self.half[i] => DType::F16,
                    (_, d) => d,
                };
                let bytes = aligned(dtype.bytes(node.ty.elems())) as i128;
                delta[from + 1] += bytes;
                delta[last[i] + 1] -= bytes;
                // A GEMM writes its product next to all that it reads.
                if !copy && !self.waits[i] && matches!(node.op, Op::MatMul { .. }) {
                    product[time] = bytes;
                }
            }

            let view = is_view(&node.op);
            let forward = self.forward[i] && !copy;
            // A matmul_add adds to the value or to a copy as large.
            let sum = matches!(node.op, Op::MatMulAdd { .. }).then(|| node.args[2]);
            let reads = match node.origin.phase {
                Phase::Update => time,
                _ => sooner(&node.op, time.min(2 * self.with[i] + 1)),
            };
            for n in &node.args {
                let view = view || sum == Some(*n);
                let x = self.g.node(*n);
                let a = n.index();
                // A view of the whole value keeps it for the view's readers.
                // So does a sum in its buffer, and a kernel that computes the
                // node reads what the node reads.
                let into = self.added_to[i] == Some(*n) && (exact || forward && !marked[a]);
                let into = into || exact && self.fused[i];
                let until = match (view || into) && node.ty.elems() >= x.ty.elems() {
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
                vague[a] |= node.origin.phase == Phase::Update || copy && vague[i];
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

/// The attentions that may run by tiles, which store no scores and compute
/// their gradients together (see [`frugl_sched::Masked`]). For each the nodes
/// that may then have no buffer or a later one, and the first of its backward
/// pass, where its kernels may run.
fn by_tiles(g: &Graph) -> Vec<(Vec<usize>, usize)> {
    let is_matmul = |i: usize| matches!(g.nodes[i].op, Op::MatMul { .. } | Op::MatMulAdd { .. });
    // The matmul that `i` is made of by ops on each element.
    let made_by = |mut i: usize| {
        while !is_matmul(i) {
            let n = &g.nodes[i];
            i = match n.op {
                Op::Where => n.args[1].index(),
                Op::Binary(_) | Op::Cast => n.args[0].index(),
                _ if is_view(&n.op) => n.args[0].index(),
                _ => return None,
            };
        }
        Some(i)
    };
    let masked = |n: &frugl_ir::Node| n.op == Op::Softmax && g.node(n.args[0]).op == Op::Where;
    let softmaxes = (0..g.nodes.len()).filter(|&i| masked(&g.nodes[i]));
    softmaxes
        .map(|p| {
            // The weights and what comes of them up to the next matmuls.
            let mut of = vec![false; g.nodes.len()];
            of[p] = true;
            let mut none = vec![p];
            none.extend(made_by(g.nodes[p].args[0].index()));
            let mut first = usize::MAX;
            for (i, n) in g.nodes.iter().enumerate().skip(p + 1) {
                if n.origin.phase == Phase::Forward || !n.args.iter().any(|a| of[a.index()]) {
                    continue;
                }
                of[i] = !is_matmul(i);
                none.push(i);
                first = first.min(i);
                if n.op == Op::SoftmaxBwd
                    && let Some(slope) = made_by(n.args[1].index())
                {
                    none.push(slope);
                    first = first.min(slope);
                }
            }
            (none, first)
        })
        .collect()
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

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_ir::text;

    /// A GEMM adds the small product of a LoRA layer to the large one in
    /// place. The sum, which the backward pass reads, then keeps its buffer.
    #[test]
    fn a_sum_in_place_counts_until_it_is_read() {
        let step = "param w: f32[64,64] = normal(1.0)\n\
             param v: f32[64,64] = normal(1.0)\n\
             param a: f32[64,2] = normal(1.0)\n\
             param b: f32[2,64] = normal(1.0)\n\
             input x: f32[4096,64]\n\n\
             %x = input(x) : f32[4096,64]\n\
             %w = param(w) : f32[64,64]\n\
             %a = param(a) : f32[64,2]\n\
             %b = param(b) : f32[2,64]\n\
             %v = param(v) : f32[64,64]\n\
             %xw = matmul(%x, %w) : f32[4096,64]\n\
             %xa = matmul(%x, %a) : f32[4096,2]\n\
             %xab = matmul(%xa, %b) : f32[4096,64]\n\
             %y = add(%xw, %xab) : f32[4096,64]\n\
             %z = tanh(%y) : f32[4096,64]\n\
             %zv = matmul(%z, %v) : f32[4096,64]\n\
             %d = matmul(%zv, %y, ta) : f32[64,64] loc(\"d\", phase=bwd)\n\
             %s = reduce_sum(%d, axes=[0,1]) : f32[] loc(\"d\", phase=bwd)\n\n\
             output s = %s\n";
        let g = text::parse(step).unwrap();
        let none = vec![false; g.nodes.len()];
        let bound = Bound::new(&g, Target::Cuda).transient(&none, &[], false, None);
        // The sum, `z` and `zv` while the last matmul runs.
        assert_eq!(bound, 3 << 20);
        let (.., plan) = crate::prepare(&g, Target::Cuda).unwrap();
        assert!(bound <= plan.layout.transient_bytes);
    }

    /// A state that takes a product in place needs no other buffer, for the
    /// value that the product is added to either.
    #[test]
    fn a_state_with_a_product_does_not_count() {
        let step = "state s: f32[256,256] = zeros\n\
             input b: f32[1,256]\n\n\
             %s = state(s) : f32[256,256]\n\
             %b = input(b) : f32[1,256]\n\
             %h = const(0.5) : f32[256,256]\n\
             %left = mul(%s, %h) : f32[256,256]\n\
             %read = matmul(%b, %left) : f32[1,256]\n\
             %new = matmul_add(%b, %b, %left, ta) : f32[256,256]\n\n\
             output y = %read\nupdate s = %new\n";
        let g = text::parse(step).unwrap();
        let none = vec![false; g.nodes.len()];
        for target in [Target::Cpu, Target::Gpu, Target::Cuda] {
            let bound = Bound::new(&g, target).transient(&none, &[], false, None);
            let (.., plan) = crate::prepare(&g, target).unwrap();
            assert!(bound <= plan.layout.transient_bytes);
            assert!(plan.layout.transient_bytes < 256 * 256 * 4);
        }
    }

    /// With f16 matmuls only an f16 copy of such a sum may live on in the
    /// backward pass, so it does not count in full.
    #[test]
    fn a_backward_sum_may_live_on_in_f16() {
        let step = "param w: f32[64,64] = normal(1.0)\n\
             param a: f32[64,2] = normal(1.0)\n\
             param b: f32[2,64] = normal(1.0)\n\
             input x: f32[4096,64]\n\n\
             %x = input(x) : f32[4096,64]\n\
             %w = param(w) : f32[64,64]\n\
             %a = param(a) : f32[64,2]\n\
             %b = param(b) : f32[2,64]\n\
             %xw = matmul(%x, %w) : f32[4096,64] loc(\"d\", phase=bwd)\n\
             %xa = matmul(%x, %a) : f32[4096,2] loc(\"d\", phase=bwd)\n\
             %xab = matmul(%xa, %b) : f32[4096,64] loc(\"d\", phase=bwd)\n\
             %y = add(%xw, %xab) : f32[4096,64] loc(\"d\", phase=bwd)\n\
             %z = matmul(%y, %w) : f32[4096,64] loc(\"d\", phase=bwd)\n\
             %v = matmul(%z, %w) : f32[4096,64] loc(\"d\", phase=bwd)\n\
             %d = matmul(%v, %y, ta) : f32[64,64] loc(\"d\", phase=bwd)\n\n\
             output d = %d\n";
        let g = text::parse(step).unwrap();
        let target = Target::CudaF16 { least: 0 };
        let none = vec![false; g.nodes.len()];
        let bound = Bound::new(&g, target).transient(&none, &[], false, None);
        let (.., plan) = crate::prepare(&g, target).unwrap();
        assert!(
            bound <= plan.layout.transient_bytes,
            "{bound} {}",
            plan.layout.transient_bytes
        );
    }

    /// The scores of attention that a layer computes again live across the
    /// gradient of its feed-forward matrix, so they are never held in parts.
    /// Neither are the gradients of the scores, as the kernel that transposes
    /// the gradient of the values between them has no parts. The bound counts
    /// both, which are most of the plan.
    #[test]
    fn scores_that_never_run_in_parts_count_whole() {
        let src = "const V = 32; const C = 64; const NH = 4; const HS = C / NH; const B = 1;
             const T = 2048;
             model M {
               param e: f32[V, C] = normal(0.02);
               param q: f32[C, C] = normal(0.02);
               param k: f32[C, C] = normal(0.02);
               param v: f32[C, C] = normal(0.02);
               param w: f32[C, C] = normal(0.02);
             }
             fn heads(x: f32[B, T, C]) -> f32[B, NH, T, HS] {
               return x.reshape(B, T, NH, HS).permute(0, 2, 1, 3);
             }
             fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
               let h = m.e[idx];
               let s = softmax(heads(h @ m.q) @ heads(h @ m.k).T, -1);
               let y = (s @ heads(h @ m.v)).permute(0, 2, 1, 3).reshape(B, T, C);
               return tanh(y @ m.w) @ m.e.T;
             }
             optimizer Sgd(lr: f32) { step(p, g, t) { p = p - lr * g; } }
             train t {
               model M;
               data train = tokens(\"a\", B, T);
               loss mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
               optimizer Sgd(lr = 0.1);
               steps 1;
             }";
        let m = frugl_front::compile(src).unwrap();
        let step = frugl_autodiff::build_template_step(&m.graph, "loss", &m.step.unwrap().graph);
        let g = step.unwrap().graph;
        let marks = forward(&g);
        let bound = Bound::new(&g, Target::Cuda).transient(&marks, &[], false, None);
        let again = crate::rewrite(&g, &marks, Target::Cuda);
        let (.., plan) = crate::prepare(&again, Target::Cuda).unwrap();
        let least = plan.layout.transient_bytes;
        assert!(
            bound <= least && bound > least / 10 * 9,
            "{bound} of {least}"
        );
    }

    /// The gradient of a softmax in f16 is made right before it is read, after
    /// the matmuls that compute the scores again. It may run in parts.
    #[test]
    fn a_gradient_that_waits_for_its_scores_may_run_in_parts() {
        let src = "const V = 32; const C = 64; const NH = 2; const HS = C / NH; const B = 4;
             const T = 1448;
             model M {
               param e: f32[V, C] = normal(0.02);
               param q: f32[C, C] = normal(0.02);
               param k: f32[C, C] = normal(0.02);
               param v: f32[C, C] = normal(0.02);
               param w: f32[C, C] = normal(0.02);
               param a: f32[C, 4] = normal(0.02);
               param b: f32[4, C] = normal(0.02);
             }
             fn heads(x: f32[B, T, C]) -> f32[B, NH, T, HS] {
               return x.reshape(B, T, NH, HS).permute(0, 2, 1, 3);
             }
             fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
               let h = m.e[idx];
               let turn = cos(arange(T)).reshape(T, 1);
               let q = heads(h @ m.q + h @ m.a @ m.b) * turn;
               let p = softmax(causal_mask(q @ (heads(h @ m.k) * turn).T), -1);
               let y = (p @ heads(h @ m.v)).permute(0, 2, 1, 3).reshape(B, T, C);
               let x = h + y @ m.w;
               return (x + tanh(x @ m.w) @ m.k) @ m.e.T;
             }
             optimizer Sgd(lr: f32) { step(p, g, t) { p = p - lr * g; } }
             train t {
               model M;
               data train = tokens(\"a\", B, T);
               loss mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
               optimizer Sgd(lr = 0.1);
               steps 1;
             }";
        let m = frugl_front::compile(src).unwrap();
        let template = frugl_autodiff::Template::Each(&m.step.as_ref().unwrap().graph);
        let options = frugl_autodiff::StepOptions {
            frozen: ["e", "q", "k", "v", "w"].map(String::from).to_vec(),
            ..Default::default()
        };
        let step =
            frugl_autodiff::build_template_step_with(&m.graph, "loss", template, &[], &options);
        let g = step.unwrap().graph;
        let lora = |p: usize| ["a", "b"].contains(&&*g.params[p].name);
        let g = crate::store_params(&g, |p| if lora(p) { DType::F32 } else { DType::F16 });
        let of = Bound::new(&g, Target::Cuda);
        assert!(of.waits.contains(&true));
        let mut marks = forward(&g);
        // The forward pass keeps the product with the values.
        let kept = |n: &frugl_ir::Node| {
            let batched = matches!(n.op, Op::MatMul { .. }) && n.ty.shape.len() == 4;
            batched && n.origin.phase == Phase::Forward
        };
        let kept = g.nodes.iter().rposition(kept).unwrap();
        marks[kept] = false;
        let again = crate::rewrite(&g, &marks, Target::Cuda);
        let (.., plan) = crate::prepare(&again, Target::Cuda).unwrap();
        let least = plan.layout.transient_bytes;
        let first = of.transient(&marks, &[], false, None);
        let close = of.close(&marks, &[], false, None, Target::Cuda);
        assert!(
            first <= close && close <= least,
            "{first} and {close} of {least}"
        );
    }
}
