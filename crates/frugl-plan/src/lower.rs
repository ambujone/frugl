//! Lower-precision storage of the forward values the backward pass reads and of
//! gradients.

use crate::inline::buffer;
use crate::inline::inline;
use crate::remat::{finish, forward, is_given, is_view, rewrite_mapped};
use frugl_ir::{
    BinaryOp, DType, Graph, Node, NodeId, Op, Origin, ParamSource, Persistent, Phase, ReduceOp,
    SCALE, ScalarInfo, TensorType, UnaryOp, Update,
};
use frugl_sched::{Target, Values, by_frozen, values};

/// The fewest elements of a value that [`halve`] rounds in a training step. A
/// smaller one is read and written in less time than its kernel takes to
/// start.
pub const HALF_VALUES: usize = 1 << 16;

/// Rounds the large forward values of `g` to f16, those of `least` elements or
/// more, if `g` is a step for CUDA that multiplies by frozen weights in f16.
/// The loops of such a step take as long as the GPU takes to read and write
/// their values, and f16 has half the bytes.
///
/// Each such value is cast to f16 right after it is computed. All its readers
/// read a cast back, those of the forward pass too. So the rounding is a part
/// of the step, and a plan that computes a value again gets the same bits. The
/// scheduler makes the cast back a view and fuses the cast into the kernel of
/// the value.
///
/// Only elementwise ops and matmuls that a matmul of the forward pass depends
/// on are rounded. So the logits and the loss stay as they are. So do outputs
/// and the scores of attention, since a softmax makes the rounding of a large
/// score a large part of a weight. Of a matmul that others are added to, as a
/// LoRA adds its own, only the last sum is rounded, so that their GEMMs still
/// add up in one buffer. The backward pass reads none of its parts, so no plan
/// keeps one without the others and all round alike.
///
/// With `back` it rounds the large gradients of the backward pass too. Many are
/// too small for f16, so the step multiplies the gradient of the loss by the
/// runtime scalar [`SCALE`] and divides the gradient of each param by it, in
/// f32. Both are exact, since the scale is a power of two. If a gradient does
/// not fit f16 then, the step stops before its updates and can run again with
/// a smaller scale. The gradients of params stay in f32. A step whose gradients
/// do not all grow with the scale keeps its backward pass (see [`scaled`]).
pub fn halve(g: &Graph, least: usize, back: bool) -> Graph {
    if g.scalars.iter().any(|s| s.name == SCALE) {
        return g.clone();
    }
    let fwd = forward(g);
    let n = g.nodes.len();
    let root = |i: usize| buffer(g, i);
    let elementwise = |op: &Op| matches!(op, Op::Unary(_) | Op::Binary(_) | Op::Where);
    let frozen = by_frozen(g).next().is_some();
    let grads = (frozen && back).then(|| scaled(g)).flatten();
    let mut kept = vec![!frozen; n];
    let given = (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value));
    given.for_each(|v| kept[root(v.index())] = true);
    let updates = || (g.nodes.iter()).filter(|n| n.origin.phase == Phase::Update);
    (updates().flat_map(|n| &n.args)).for_each(|a| kept[root(a.index())] = true);
    let mut multiplied = vec![false; n];
    let mut scores = vec![false; n];
    for (i, node) in g.nodes.iter().enumerate().rev().filter(|(i, _)| fwd[*i]) {
        let by = multiplied[i] || matches!(node.op, Op::MatMul { .. });
        for a in &node.args {
            multiplied[a.index()] |= by;
            let passes = scores[i] && (elementwise(&node.op) || is_view(&node.op));
            scores[a.index()] |= passes || matches!(node.op, Op::Softmax | Op::CausalMask { .. });
        }
    }
    // Of the values that every plan computes where it reads them none is
    // stored, so none is rounded.
    let (plan, at) = rewrite_mapped(g, &inline(g, Target::Cuda), &[], false, Target::Cuda);
    let Values { own, added_to, .. } = values(&plan, Target::Cuda);
    let mut last: Vec<bool> = (own.iter().zip(&added_to))
        .map(|(own, sum)| *own || sum.is_some())
        .collect();
    for a in added_to.iter().flatten() {
        last[a.index()] = false;
    }
    let stored = |i: usize| at[i].is_some_and(|i| last[i.index()]);
    let rounds = |i: usize| {
        let node = &g.nodes[i];
        let op = elementwise(&node.op) || matches!(node.op, Op::MatMul { .. });
        let large = node.ty.dtype == DType::F32 && node.ty.elems() >= least;
        op && large && stored(i) && !kept[i] && !scores[i]
    };
    // A step without large gradients needs no scale.
    let grads = grads.filter(|grads| (0..n).any(|i| grads[i] && rounds(i)));
    let grad = |i: usize| grads.as_ref().is_some_and(|grads| grads[i]);
    let mut nodes: Vec<Node> = Vec::with_capacity(n + n / 8);
    let mut map: Vec<NodeId> = Vec::with_capacity(n);
    // The gradient of each param without the scale.
    let mut whole: Vec<Option<NodeId>> = vec![None; n];
    let scale = Op::Scalar(g.scalars.len() as u32);
    for (i, node) in g.nodes.iter().enumerate() {
        let mut args: Vec<NodeId> = node.args.iter().map(|a| map[a.index()]).collect();
        let by_scale = |nodes: &mut Vec<Node>, op, x: NodeId| {
            let ty = nodes[x.index()].ty.clone();
            let mut add = |op, args, ty| {
                let origin = node.origin.clone();
                nodes.push(Node {
                    op,
                    args,
                    ty,
                    origin,
                });
                NodeId(nodes.len() as u32 - 1)
            };
            let s = add(scale.clone(), vec![], TensorType::scalar(DType::F32));
            let s = add(Op::Broadcast, vec![s], ty.clone());
            add(Op::Binary(op), vec![x, s], ty)
        };
        if grad(i) && matches!(node.op, Op::SoftmaxXentBwd { .. }) {
            args[2] = by_scale(&mut nodes, BinaryOp::Mul, args[2]);
        }
        if node.origin.phase == Phase::Update {
            for (new, old) in args.iter_mut().zip(&node.args) {
                if grad(old.index()) {
                    *new = *whole[old.index()]
                        .get_or_insert_with(|| by_scale(&mut nodes, BinaryOp::Div, *new));
                }
            }
        }
        nodes.push(Node {
            args,
            ..node.clone()
        });
        let mut id = NodeId(nodes.len() as u32 - 1);
        if rounds(i) && (multiplied[i] || grad(i)) {
            for dtype in [DType::F16, DType::F32] {
                let ty = node.ty.with_dtype(dtype);
                id = push(&mut nodes, Op::Cast, id, ty, &node.origin);
            }
        }
        map.push(id);
    }
    let order: Vec<usize> = (0..nodes.len()).collect();
    let mut out = finish(g, nodes, &order, |i| map[i]).0;
    if grads.is_some() {
        out.scalars.push(ScalarInfo { name: SCALE.into() });
    }
    out
}

/// The nodes of the backward pass of `g` that a factor on the gradients of its
/// cross-entropy losses multiplies, or `None` if the pass has a value that such
/// a factor changes in another way, as a sum with the gradient of another loss.
fn scaled(g: &Graph) -> Option<Vec<bool>> {
    let mut by = vec![false; g.nodes.len()];
    let mut zero = by.clone();
    for (i, n) in g.nodes.iter().enumerate() {
        let is = |k: usize| by[n.args[k].index()];
        let any = (0..n.args.len()).any(is);
        zero[i] = match n.op {
            Op::Const(v) => v == 0.0,
            Op::Broadcast | Op::Cast => zero[n.args[0].index()],
            _ => false,
        };
        // Whether the values of all these args have the factor, as 0 does.
        let all = |k: &[usize]| k.iter().all(|&k| is(k) || zero[n.args[k].index()]);
        if n.origin.phase == Phase::Update {
            continue;
        }
        if let Op::SoftmaxXentBwd { .. } = n.op {
            if any || n.ty.dtype != DType::F32 {
                return None;
            }
            by[i] = true;
            continue;
        }
        if !any {
            continue;
        }
        by[i] = match n.op {
            Op::Unary(UnaryOp::Neg) | Op::Reshape | Op::Broadcast | Op::Permute(_) => true,
            Op::Cast => n.ty.dtype.is_float(),
            Op::Slice { .. } | Op::Pad { .. } | Op::StopGradient | Op::Dropout { .. } => true,
            Op::Reduce { op, .. } => op == ReduceOp::Sum,
            Op::CausalMask { fill, .. } => fill == 0.0,
            Op::Binary(BinaryOp::Add | BinaryOp::Sub) => all(&[0, 1]),
            Op::Binary(BinaryOp::Mul) | Op::MatMul { .. } => is(0) != is(1),
            Op::Binary(BinaryOp::Div) => !is(1),
            Op::MatMulAdd { .. } => is(0) != is(1) && all(&[2]),
            Op::Where => !is(0) && all(&[1, 2]),
            Op::Concat { .. } => all(&(0..n.args.len()).collect::<Vec<_>>()),
            Op::SoftmaxBwd => !is(0),
            Op::Gather { .. } => true,
            Op::ScatterAdd { acc, .. } => is(0) && (!acc || all(&[2])),
            _ => return None,
        };
        if !by[i] {
            return None;
        }
    }
    // An output or a state would keep the factor.
    let mut given = (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value));
    let kept = given.any(|v| by[v.index()]);
    (by.contains(&true) && !kept).then_some(by)
}

/// Stores the f32 forward values that the rest of the step reads in
/// `dtype` instead. Returns the new graph, the nodes of `g` it stores
/// that way and the new node of each node of `g`.
///
/// Each such value is cast to `dtype` right after it is computed. Every
/// node after the forward pass that reads it, directly or through forward
/// views, reads its own cast back to f32 instead, made right before it.
/// The f32 value is then free once the forward pass is done with it.
/// Only the narrow copy stays alive until the backward pass. The scheduler
/// fuses each cast back into the elementwise op that reads it, so only
/// ops like matmuls get an f32 copy, alive just while they run. Outputs,
/// update values and what the losses read stay as they are.
pub(crate) fn lower(g: &Graph, dtype: DType) -> (Graph, Vec<usize>, Vec<Option<NodeId>>) {
    let fwd = forward(g);
    let n = g.nodes.len();
    // The node whose memory each forward view shows.
    let mut base: Vec<usize> = (0..n).collect();
    for (i, node) in g.nodes.iter().enumerate() {
        if fwd[i] && is_view(&node.op) {
            base[i] = base[node.args[0].index()];
        }
    }
    let mut kept = vec![false; n];
    for v in g
        .outputs
        .iter()
        .map(|o| o.node)
        .chain(g.updates.iter().map(|u| u.value))
    {
        kept[base[v.index()]] = true;
    }
    // The losses of a step in pieces (see [`crate::pieces()`]) come after the
    // forward pass and read exact values too.
    let mut losses = vec![false; n];
    for (i, node) in g.nodes.iter().enumerate().rev() {
        losses[i] |= matches!(node.op, Op::SoftmaxXent { .. });
        if !losses[i] || fwd[i] {
            continue;
        }
        for a in &node.args {
            match fwd[a.index()] {
                true => kept[base[a.index()]] = true,
                false => losses[a.index()] = true,
            }
        }
    }
    let mut low = vec![false; n];
    for (i, node) in g.nodes.iter().enumerate() {
        if fwd[i] {
            continue;
        }
        for a in &node.args {
            let b = base[a.index()];
            let bn = &g.nodes[b];
            // One that [`halve`] rounded is in f16 already.
            let halved = || bn.op == Op::Cast && g.node(bn.args[0]).ty.dtype == DType::F16;
            let given = is_given(g, bn) || (dtype == DType::F16 && halved());
            low[b] |= fwd[b] && !kept[b] && !given && bn.ty.dtype == DType::F32;
        }
    }

    let mut nodes: Vec<Node> = Vec::with_capacity(n + n / 2);
    let mut map: Vec<NodeId> = Vec::with_capacity(n);
    let mut narrow: Vec<Option<NodeId>> = vec![None; n];
    for (i, node) in g.nodes.iter().enumerate() {
        let mut args = Vec::with_capacity(node.args.len());
        for a in &node.args {
            let a = a.index();
            args.push(match narrow[base[a]] {
                Some(nb) if !fwd[i] => {
                    let v = replay(g, &mut nodes, a, base[a], nb, dtype, &node.origin);
                    push(&mut nodes, Op::Cast, v, g.nodes[a].ty.clone(), &node.origin)
                }
                _ => map[a],
            });
        }
        nodes.push(Node {
            args,
            ..node.clone()
        });
        let id = NodeId(nodes.len() as u32 - 1);
        map.push(id);
        if low[i] {
            let ty = node.ty.with_dtype(dtype);
            narrow[i] = Some(push(&mut nodes, Op::Cast, id, ty, &node.origin));
        }
    }
    let order: Vec<usize> = (0..nodes.len()).collect();
    let lowered = (0..n).filter(|&i| low[i]).collect();
    let (out, new) = finish(g, nodes, &order, |i| map[i]);
    let map = map.iter().map(|m| new[m.index()]).collect();
    (out, lowered, map)
}

fn push(
    nodes: &mut Vec<Node>,
    op: Op,
    arg: NodeId,
    ty: frugl_ir::TensorType,
    o: &Origin,
) -> NodeId {
    nodes.push(Node {
        op,
        args: vec![arg],
        ty,
        origin: o.clone(),
    });
    NodeId(nodes.len() as u32 - 1)
}

/// The views from node `b` to node `a` of `g`, made again over `nb`, the
/// narrow copy of `b`.
fn replay(
    g: &Graph,
    nodes: &mut Vec<Node>,
    a: usize,
    b: usize,
    nb: NodeId,
    dtype: DType,
    o: &Origin,
) -> NodeId {
    if a == b {
        return nb;
    }
    let node = &g.nodes[a];
    let inner = replay(g, nodes, node.args[0].index(), b, nb, dtype, o);
    push(nodes, node.op.clone(), inner, node.ty.with_dtype(dtype), o)
}

/// Stores each f32 param of `g` in `dtype(p)` instead, where `p` is the
/// param or the param it is a slice of, as a model that samples may keep
/// its params and a training step its frozen ones. A param stays f32 if
/// `dtype(p)` is f32. One that an update writes, itself, its parent or its
/// slices, takes only bf16. Each node that reads a stored param reads it in its dtype and casts it
/// to f32 right after, so every op still computes in f32. The scheduler
/// makes each cast a view of the param, so a load widens each value where
/// it is read, and a GEMM reads a bf16, q8 or q4 `B` as it is.
pub fn store_params(g: &Graph, dtype: impl Fn(usize) -> DType) -> Graph {
    let root = |p: usize| match g.params[p].source {
        ParamSource::Slice { parent, .. } => parent as usize,
        ParamSource::Init(_) => p,
    };
    let mut written = vec![false; g.params.len()];
    for u in &g.updates {
        if let Persistent::Param(p) = u.target {
            written[root(p as usize)] = true;
        }
    }
    let stored: Vec<Option<DType>> = (0..g.params.len())
        .map(|p| {
            let (r, d) = (root(p), dtype(root(p)));
            let ok = d != DType::F32 && (d == DType::BF16 || !written[r]);
            (g.params[p].ty.dtype == DType::F32 && ok).then_some(d)
        })
        .collect();
    let mut nodes: Vec<Node> = Vec::with_capacity(g.nodes.len() + g.params.len());
    let mut map: Vec<NodeId> = Vec::with_capacity(g.nodes.len());
    for node in &g.nodes {
        let mut n = Node {
            args: node.args.iter().map(|a| map[a.index()]).collect(),
            ..node.clone()
        };
        let read = match n.op {
            Op::Param(p) => stored[p as usize],
            _ => None,
        };
        if let Some(d) = read {
            n.ty = n.ty.with_dtype(d);
        }
        nodes.push(n);
        let mut id = NodeId(nodes.len() as u32 - 1);
        if read.is_some() {
            id = push(&mut nodes, Op::Cast, id, node.ty.clone(), &node.origin);
        }
        map.push(id);
    }
    let order: Vec<usize> = (0..nodes.len()).collect();
    let mut out = finish(g, nodes, &order, |i| map[i]).0;
    for u in 0..out.updates.len() {
        let Update { target, value } = out.updates[u];
        if let Persistent::Param(p) = target
            && let Some(d) = stored[p as usize]
        {
            let n = out.node(value);
            // The new value was rounded to the dtype already.
            let whole = n.op == Op::Cast && out.ty(n.args[0]).dtype == d;
            out.updates[u].value = match whole {
                true => n.args[0],
                false => {
                    let (ty, o) = (n.ty.with_dtype(d), n.origin.clone());
                    push(&mut out.nodes, Op::Cast, value, ty, &o)
                }
            };
        }
    }
    for (info, d) in out.params.iter_mut().zip(&stored) {
        if let Some(d) = d {
            info.ty = info.ty.with_dtype(*d);
        }
    }
    out
}

/// Whether each param of `g` can be stored as `dtype`, quantized along the dim that a matmul
/// sums over: it is a root param of rank 2 or more, in f32 or stored as the program says, whose last dim is
/// a multiple of [`DType::block`], of its own type if the program names one,
/// and the sum's dim, wherever it is read. Every
/// node that reads it, through views that keep its last dim whole, is a
/// matmul that reads it as `B` and sums over its last dim, or a gather
/// that reads it as the table, such as a token embedding. A GEMM then
/// reads it as it is stored, with each row as stored a run of blocks. A
/// param that the program keeps in bf16 cannot.
///
/// With `columns`, a matmul may also read it with its last dim as the
/// columns of `op(B)`, as the backward pass reads a weight to compute the
/// gradient of the matmul's input.
pub fn quantizable(g: &Graph, dtype: DType, columns: bool) -> Vec<bool> {
    let mut ok: Vec<bool> = (g.params.iter())
        .map(|p| {
            let n = p.ty.rank();
            (p.ty.dtype == DType::F32 || Some(p.ty.dtype) == p.stored)
                && n >= 2
                && p.ty.shape[n - 1].is_multiple_of(p.stored.unwrap_or(dtype).block())
                && matches!(p.source, ParamSource::Init(_))
                && p.stored.is_none_or(DType::is_quantized)
        })
        .collect();
    // For each node that is a view of a root param: the param and where
    // the param's last dim is among the node's dims. A slice of a param
    // has its last dim and starts a row of it, so a read of the slice is
    // a read of the param.
    let mut view: Vec<Option<(usize, usize)>> = vec![None; g.nodes.len()];
    for (i, node) in g.nodes.iter().enumerate() {
        if let Op::Param(p) = node.op {
            let root = match g.params[p as usize].source {
                ParamSource::Slice { parent, .. } => parent as usize,
                ParamSource::Init(_) => p as usize,
            };
            // A scalar has no last dim.
            view[i] = node.ty.rank().checked_sub(1).map(|at| (root, at));
            continue;
        }
        for (k, a) in node.args.iter().enumerate() {
            let Some((p, at)) = view[a.index()] else {
                continue;
            };
            let from = g.ty(*a);
            let r = node.ty.rank();
            let kept = match &node.op {
                Op::Cast if node.ty.dtype == DType::F32 => Some(at),
                Op::Permute(perm) => perm.iter().position(|&d| d == at),
                Op::Slice { start, end } => {
                    (start[at] == 0 && end[at] == from.shape[at]).then_some(at)
                }
                Op::Reshape => (at + 1 == from.rank() && node.ty.shape.last() == from.shape.last())
                    .then(|| r - 1),
                Op::Broadcast => Some(at + r - from.rank()),
                _ => None,
            };
            if let Some(at) = kept {
                view[i] = Some((p, at));
                continue;
            }
            let read = match node.op {
                Op::MatMul { tb, .. } | Op::MatMulAdd { tb, .. } if k == 1 => {
                    let (sum, col) = if tb { (1, 2) } else { (2, 1) };
                    at + sum == from.rank() || columns && at + col == from.rank()
                }
                Op::Gather { .. } => k == 0,
                _ => false,
            };
            ok[p] &= read;
        }
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_autodiff::{StepOptions, Template, build_template_step_with};

    #[test]
    fn a_scalar_or_a_param_kept_in_bf16_is_not_quantized() {
        let mut g = frugl_ir::text::parse(
            "param w: f32[2,32] = zeros\n\
             param b: f32[] = zeros\n\
             input x: f32[4,32]\n\
             %w = param(w) : f32[2,32]\n\
             %b = param(b) : f32[]\n\
             %x = input(x) : f32[4,32]\n\
             %y = matmul(%x, %w, tb) : f32[4,2]\n\
             %c = broadcast(%b) : f32[4,2]\n\
             %z = add(%y, %c) : f32[4,2]\n\
             output z = %z\n",
        )
        .unwrap();
        assert_eq!(quantizable(&g, DType::Q4, false), [true, false]);
        assert_eq!(quantizable(&g, DType::Ternary, false), [false, false]);
        g.params[0].stored = Some(DType::Fp4);
        assert_eq!(quantizable(&g, DType::Ternary, false), [true, false]);
        g.params[0].stored = Some(DType::BF16);
        assert_eq!(quantizable(&g, DType::Q4, false), [false, false]);
    }

    /// A frozen param stored in bf16 is read as f32 through a cast that
    /// the scheduler makes a view of it. Storing activations in bf16 must
    /// not store that cast again: it lowers the same values as with the
    /// param in f32.
    #[test]
    fn params_stored_narrow_are_not_stored_again() {
        let m = frugl_front::compile(include_str!("../../../examples/tiny/tiny.frugl")).unwrap();
        let frozen: Vec<String> = (m.graph.params.iter())
            .map(|p| p.name.clone())
            .filter(|n| n != "lnf_b")
            .collect();
        let o = StepOptions {
            frozen: frozen.clone(),
            ..StepOptions::default()
        };
        let opt = &m.step.unwrap().graph;
        let wide = build_template_step_with(&m.graph, "loss", Template::Each(opt), &[], &o)
            .unwrap()
            .graph;
        let narrow = store_params(&wide, |p| match frozen.contains(&wide.params[p].name) {
            true => DType::BF16,
            false => DType::F32,
        });
        let stored = narrow.params.iter().filter(|p| p.ty.dtype == DType::BF16);
        assert!(stored.count() > frozen.len());
        assert_eq!(
            lower(&narrow, DType::BF16).1.len(),
            lower(&wide, DType::BF16).1.len()
        );
    }

    /// Only a narrow float param read as f32 is a view. Casting an i32 or
    /// bool param computes new values.
    #[test]
    fn only_narrow_float_param_casts_are_given() {
        use frugl_ir::{Init, TensorType};
        let mut g = Graph::default();
        let read_as_f32 = |g: &mut Graph, dtype| {
            let p = g.add_param("p", TensorType::new(dtype, [4]), Init::Zeros);
            let x = g.op(Op::Param(p), &[]);
            let c = g.op_typed(Op::Cast, &[x], TensorType::new(DType::F32, [4]));
            is_given(g, g.node(c))
        };
        assert!(read_as_f32(&mut g, DType::BF16));
        assert!(read_as_f32(&mut g, DType::F16));
        assert!(!read_as_f32(&mut g, DType::I32));
        assert!(!read_as_f32(&mut g, DType::Bool));
    }
}
