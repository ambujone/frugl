//! Vector-Jacobian product rules, one per differentiable op.
//!
//! Given a node `y = op(args)` and the gradient `dy` of the loss with respect
//! to `y`, a rule builds the gradient contribution for each argument. Only
//! float arguments in a differentiable position get one: gather and
//! scatter_add indices, cross-entropy targets, `where` conditions and the
//! step of a dropout never do.

use crate::emit::Emit;
use frugl_ir::{BinaryOp, DType, Node, NodeId, Op, ReduceOp, TensorType, UnaryOp};

/// Whether argument `k` of `op` can carry a gradient (if it is float).
pub(crate) fn differentiable(op: &Op, k: usize) -> bool {
    match op {
        Op::Binary(b) => !b.is_comparison(),
        Op::Where => k > 0,
        Op::Gather { .. }
        | Op::ScatterAdd { .. }
        | Op::PutAlongAxis { .. }
        | Op::SoftmaxXent { .. } => k != 1,
        Op::Dropout { .. } => k == 0,
        Op::Cast
        | Op::Unary(_)
        | Op::Reshape
        | Op::Permute(_)
        | Op::Broadcast
        | Op::Slice { .. }
        | Op::Pad { .. }
        | Op::Concat { .. }
        | Op::Reduce { .. }
        | Op::MatMul { .. }
        | Op::DecayMul { .. }
        | Op::DecaySolve { .. }
        | Op::Conv2d { .. }
        | Op::Softmax
        | Op::CausalMask { .. }
        | Op::SoftmaxBwd
        | Op::Conv2dInputBwd { .. }
        | Op::Conv2dWeightBwd { .. }
        | Op::SoftmaxXentBwd { .. } => true,
        Op::Param(_)
        | Op::State(_)
        | Op::Input(_)
        | Op::Scalar(_)
        | Op::Const(_)
        | Op::Iota { .. } => false,
    }
}

/// Gradient contributions of node `n`, whose value is `y` and whose gradient
/// is `dy`, to each argument with `want[k]` set. Other entries are `None`.
pub(crate) fn vjp(
    e: &mut Emit,
    n: &Node,
    y: NodeId,
    dy: NodeId,
    want: &[bool],
) -> Result<Vec<Option<NodeId>>, String> {
    let a = &n.args;
    let mut out = vec![None; a.len()];
    match &n.op {
        Op::Unary(u) => out[0] = Some(unary(e, *u, a[0], y, dy)),
        Op::Binary(b) => binary(e, *b, a[0], a[1], y, dy, want, &mut out),
        Op::Where => {
            let zero = e.konst_like(0.0, dy);
            if want[1] {
                out[1] = Some(e.select(a[0], dy, zero));
            }
            if want[2] {
                out[2] = Some(e.select(a[0], zero, dy));
            }
        }
        Op::Cast => {
            let xt = e.ty(a[0]);
            out[0] = Some(if xt == n.ty {
                dy
            } else {
                e.typed(Op::Cast, &[dy], &xt)
            });
        }
        Op::Reshape => {
            let xt = e.ty(a[0]);
            out[0] = Some(e.reshape(dy, &xt));
        }
        Op::Permute(perm) => {
            let mut inv = vec![0; perm.len()];
            for (k, &p) in perm.iter().enumerate() {
                inv[p] = k;
            }
            out[0] = Some(e.op(Op::Permute(inv), &[dy]));
        }
        Op::Broadcast => {
            let xt = e.ty(a[0]);
            out[0] = Some(unbroadcast(e, dy, &xt));
        }
        Op::Slice { start, .. } => {
            let xt = e.ty(a[0]);
            let start = start.clone();
            out[0] = Some(e.typed(Op::Pad { start }, &[dy], &xt));
        }
        Op::Pad { start } => {
            let xt = e.ty(a[0]);
            let end = start.iter().zip(&xt.shape).map(|(s, d)| s + d).collect();
            let start = start.clone();
            out[0] = Some(e.op(Op::Slice { start, end }, &[dy]));
        }
        Op::Concat { axis } => {
            let mut at = 0;
            for (k, &x) in a.iter().enumerate() {
                let xt = e.ty(x);
                let mut start = vec![0; xt.rank()];
                start[*axis] = at;
                at += xt.shape[*axis];
                if want[k] {
                    let mut end = xt.shape.clone();
                    end[*axis] = at;
                    out[k] = Some(e.op(Op::Slice { start, end }, &[dy]));
                }
            }
        }
        Op::Reduce { op, axes, keep } => {
            let xt = e.ty(a[0]);
            let kept = keep_type(&xt, axes);
            let dyk = if *keep { dy } else { e.reshape(dy, &kept) };
            let dyb = e.broadcast(dyk, &xt);
            out[0] = Some(match op {
                ReduceOp::Sum => dyb,
                ReduceOp::Max => {
                    let yk = if *keep { y } else { e.reshape(y, &kept) };
                    let mask = first_max_mask(e, a[0], yk, axes);
                    let zero = e.konst(0.0, &xt);
                    e.select(mask, dyb, zero)
                }
            });
        }
        Op::MatMul { ta, tb } => matmul(e, a[0], a[1], *ta, *tb, dy, want, &mut out)?,
        Op::Gather { axis } => {
            let table = e.ty(a[0]);
            let op = Op::ScatterAdd {
                axis: *axis,
                acc: false,
            };
            out[0] = Some(e.typed(op, &[dy, a[1]], &table));
        }
        Op::ScatterAdd { axis, acc } => {
            out[0] = Some(e.op(Op::Gather { axis: *axis }, &[dy, a[1]]));
            if *acc {
                out[2] = Some(dy);
            }
        }
        Op::Softmax => out[0] = Some(e.op(Op::SoftmaxBwd, &[y, dy])),
        Op::CausalMask { window, .. } => {
            let op = Op::CausalMask {
                fill: 0.0,
                window: *window,
            };
            out[0] = Some(e.op(op, &[dy]))
        }
        Op::SoftmaxXent { classes } => {
            let op = Op::SoftmaxXentBwd { classes: *classes };
            out[0] = Some(e.op(op, &[a[0], a[1], dy]));
        }
        // The op is linear in `x`, so its gradient is the same op on `dy`:
        // the same seeds and step make the same mask again.
        Op::Dropout { .. } => out[0] = Some(e.op(n.op.clone(), &[dy, a[1], a[2]])),
        Op::DecayMul { reverse } => decay_mul(e, a, *reverse, y, dy, want, &mut out),
        Op::DecaySolve { reverse } => decay_solve(e, a, *reverse, y, dy, want, &mut out),
        Op::Conv2d { stride } => {
            let stride = *stride;
            let (xt, wt) = (e.ty(a[0]), e.ty(a[1]));
            if want[0] {
                out[0] = Some(e.typed(Op::Conv2dInputBwd { stride }, &[dy, a[1]], &xt));
            }
            if want[1] {
                out[1] = Some(e.typed(Op::Conv2dWeightBwd { stride }, &[dy, a[0]], &wt));
            }
        }
        Op::PutAlongAxis { .. } => {
            return Err("no VJP rule for put_along_axis".into());
        }
        Op::SoftmaxBwd => softmax_bwd(e, a[0], a[1], dy, want, &mut out),
        Op::SoftmaxXentBwd { classes } => xent_bwd(e, *classes, a, dy, want, &mut out),
        // A convolution is linear in the image and in the filters. So the
        // gradients of its backward ops are the convolution and its other
        // backward op, with the cotangent in the place of what they made.
        Op::Conv2dInputBwd { stride } => {
            let stride = *stride;
            let wt = e.ty(a[1]);
            if want[0] {
                out[0] = Some(e.op(Op::Conv2d { stride }, &[dy, a[1]]));
            }
            if want[1] {
                out[1] = Some(e.typed(Op::Conv2dWeightBwd { stride }, &[a[0], dy], &wt));
            }
        }
        Op::Conv2dWeightBwd { stride } => {
            let stride = *stride;
            let xt = e.ty(a[1]);
            if want[0] {
                out[0] = Some(e.op(Op::Conv2d { stride }, &[a[1], dy]));
            }
            if want[1] {
                out[1] = Some(e.typed(Op::Conv2dInputBwd { stride }, &[a[0], dy], &xt));
            }
        }
        Op::Param(_)
        | Op::State(_)
        | Op::Input(_)
        | Op::Scalar(_)
        | Op::Const(_)
        | Op::Iota { .. } => unreachable!("leaves and constants have no arguments"),
    }
    for (k, o) in out.iter_mut().enumerate() {
        if !want[k] {
            *o = None;
        }
    }
    Ok(out)
}

fn unary(e: &mut Emit, u: UnaryOp, x: NodeId, y: NodeId, dy: NodeId) -> NodeId {
    match u {
        UnaryOp::Neg => e.neg(dy),
        // sign(x) * dy, with sign(0) = 0.
        UnaryOp::Abs => {
            let zero = e.konst_like(0.0, x);
            let pos = e.bin(BinaryOp::Gt, x, zero);
            let neg = e.bin(BinaryOp::Lt, x, zero);
            let ndy = e.neg(dy);
            let inner = e.select(pos, dy, zero);
            e.select(neg, ndy, inner)
        }
        UnaryOp::Exp => e.mul(dy, y),
        UnaryOp::Log => e.div(dy, x),
        // dy / (2 sqrt(x)), taken as 0 at x = 0. AdamW takes the root of a
        // mean of squares, where the chain rule would give inf * 0 = NaN for
        // a param whose gradients were all 0. Dividing by inf there keeps
        // the derivatives of this rule finite too.
        UnaryOp::Sqrt => {
            let two = e.konst_like(2.0, y);
            let d = e.mul(y, two);
            let zero = e.konst_like(0.0, y);
            let at_zero = e.bin(BinaryOp::Eq, y, zero);
            let inf = e.konst_like(f64::INFINITY, y);
            let d = e.select(at_zero, inf, d);
            e.div(dy, d)
        }
        // d/dx x^(-1/2) = -0.5 * y / x
        UnaryOp::Rsqrt => {
            let r = e.div(y, x);
            let h = e.konst_like(-0.5, y);
            let s = e.mul(r, h);
            e.mul(dy, s)
        }
        // d/dx 1/x = -y^2
        UnaryOp::Recip => {
            let y2 = e.mul(y, y);
            let d = e.mul(dy, y2);
            e.neg(d)
        }
        // d/dx tanh(x) = 1 - y^2
        UnaryOp::Tanh => {
            let one = e.konst_like(1.0, y);
            let y2 = e.mul(y, y);
            let s = e.sub(one, y2);
            e.mul(dy, s)
        }
        UnaryOp::Sin => {
            let c = e.un(UnaryOp::Cos, x);
            e.mul(dy, c)
        }
        UnaryOp::Cos => {
            let s = e.un(UnaryOp::Sin, x);
            let d = e.mul(dy, s);
            e.neg(d)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn binary(
    e: &mut Emit,
    b: BinaryOp,
    x: NodeId,
    z: NodeId,
    y: NodeId,
    dy: NodeId,
    want: &[bool],
    out: &mut [Option<NodeId>],
) {
    match b {
        BinaryOp::Add => {
            out[0] = Some(dy);
            out[1] = Some(dy);
        }
        BinaryOp::Sub => {
            out[0] = Some(dy);
            if want[1] {
                out[1] = Some(e.neg(dy));
            }
        }
        BinaryOp::Mul => {
            if want[0] {
                out[0] = Some(e.mul(dy, z));
            }
            if want[1] {
                out[1] = Some(e.mul(dy, x));
            }
        }
        BinaryOp::Div => {
            if want[0] {
                out[0] = Some(e.div(dy, z));
            }
            // d/dz x/z = -y/z
            if want[1] {
                let r = e.div(y, z);
                let d = e.mul(dy, r);
                out[1] = Some(e.neg(d));
            }
        }
        // The gradient goes to the operand that was returned and on a tie
        // half to each, as in PyTorch. `y == z` also holds when only `x` is
        // NaN. If both are, `x` gets the gradient.
        BinaryOp::Max | BinaryOp::Min => {
            let tie = e.bin(BinaryOp::Eq, x, z);
            let took_z = e.bin(BinaryOp::Eq, y, z);
            let zero = e.konst_like(0.0, dy);
            let half = e.konst_like(0.5, dy);
            let half = e.mul(dy, half);
            if want[0] {
                let d = e.select(took_z, zero, dy);
                out[0] = Some(e.select(tie, half, d));
            }
            if want[1] {
                let d = e.select(took_z, dy, zero);
                out[1] = Some(e.select(tie, half, d));
            }
        }
        BinaryOp::Pow => {
            // d/dx x^z = z * x^(z-1), and 0 for z = 0 also at x = 0, where
            // the product is 0 * inf.
            if want[0] {
                let one = e.konst_like(1.0, z);
                let zm1 = e.sub(z, one);
                let p = e.bin(BinaryOp::Pow, x, zm1);
                let s = e.mul(z, p);
                let d = e.mul(dy, s);
                out[0] = Some(match e.g.node(z).op {
                    Op::Const(c) if c != 0.0 => d,
                    _ => {
                        let zero = e.konst_like(0.0, z);
                        let flat = e.bin(BinaryOp::Eq, z, zero);
                        e.select(flat, zero, d)
                    }
                });
            }
            // d/dz x^z = y * ln(x), taken as 0 where x <= 0.
            if want[1] {
                let zero = e.konst_like(0.0, x);
                let pos = e.bin(BinaryOp::Gt, x, zero);
                let l = e.un(UnaryOp::Log, x);
                let s = e.mul(y, l);
                let d = e.mul(dy, s);
                out[1] = Some(e.select(pos, d, zero));
            }
        }
        BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
        }
    }
}

/// The gradients of `p * (d - sum(p * d))` for the cotangent `u`. The op is
/// symmetric in `d` and `u`, so the one of `d` is the same op on `u`. `p`
/// counts as free here: the softmax that made it has its own rule.
fn softmax_bwd(
    e: &mut Emit,
    p: NodeId,
    d: NodeId,
    u: NodeId,
    want: &[bool],
    out: &mut [Option<NodeId>],
) {
    if want[0] {
        let ty = e.ty(p);
        let row_dot = |e: &mut Emit, x| {
            let s = dot(e, x, p);
            let s = e.reshape(s, &keep_type(&ty, &[ty.rank() - 1]));
            e.broadcast(s, &ty)
        };
        let dp = row_dot(e, d);
        let up = row_dot(e, u);
        let centered = e.sub(d, dp);
        let l = e.mul(u, centered);
        let r = e.mul(d, up);
        out[0] = Some(e.sub(l, r));
    }
    if want[1] {
        out[1] = Some(e.op(Op::SoftmaxBwd, &[p, u]));
    }
}

/// The gradients of `(softmax(x) - onehot(t)) * d` over the first `classes`
/// columns for the cotangent `u`. The one hot part is constant in `x`, which
/// leaves the gradient of the softmax, and the op is linear in `d`.
fn xent_bwd(
    e: &mut Emit,
    classes: usize,
    args: &[NodeId],
    u: NodeId,
    want: &[bool],
    out: &mut [Option<NodeId>],
) {
    let &[x, t, d] = args else {
        unreachable!("softmax_xent_bwd has 3 args")
    };
    if want[0] {
        let ty = e.ty(x);
        let last = ty.rank() - 1;
        let start = vec![0; last + 1];
        let mut end = ty.shape.clone();
        end[last] = classes;
        let part = ty.with_shape(&end[..]);
        let columns = |e: &mut Emit, x| match part == ty {
            true => x,
            false => {
                let (start, end) = (start.clone(), end.clone());
                e.op(Op::Slice { start, end }, &[x])
            }
        };
        let x = columns(e, x);
        let u = columns(e, u);
        let p = e.op(Op::Softmax, &[x]);
        let g = e.op(Op::SoftmaxBwd, &[p, u]);
        let d = e.reshape(d, &keep_type(&part, &[last]));
        let d = e.broadcast(d, &part);
        let g = e.mul(g, d);
        out[0] = Some(match part == ty {
            true => g,
            false => e.typed(Op::Pad { start }, &[g], &ty),
        });
    }
    if want[2] {
        let one = e.konst_like(1.0, d);
        let g = e.op(Op::SoftmaxXentBwd { classes }, &[x, t, one]);
        out[2] = Some(dot(e, g, u));
    }
}

/// `t` with the dims in `axes` set to 1.
fn keep_type(t: &TensorType, axes: &[usize]) -> TensorType {
    let shape: Vec<usize> = (0..t.rank())
        .map(|k| if axes.contains(&k) { 1 } else { t.shape[k] })
        .collect();
    t.with_shape(shape)
}

/// Sums `dy` over the dims that broadcasting to `dy`'s shape created, giving
/// a gradient of type `xt`.
fn unbroadcast(e: &mut Emit, dy: NodeId, xt: &TensorType) -> NodeId {
    let ot = e.ty(dy);
    let lead = ot.rank() - xt.rank();
    let axes: Vec<usize> = (0..ot.rank())
        .filter(|&k| k < lead || (xt.shape[k - lead] == 1 && ot.shape[k] != 1))
        .collect();
    if axes.is_empty() {
        return e.reshape(dy, xt);
    }
    let s = e.sum(dy, axes, false);
    e.reshape(s, xt)
}

/// A bool mask over `x` that is true at the first index (in row-major order
/// over `axes`) where `x` equals the reduced maximum `yk`, which has the
/// reduced dims kept as 1.
fn first_max_mask(e: &mut Emit, x: NodeId, yk: NodeId, axes: &[usize]) -> NodeId {
    let xt = e.ty(x);
    let yb = e.broadcast(yk, &xt);
    let hit = e.bin(BinaryOp::Eq, x, yb);
    // Position within the reduced block, in f32 so it is exact up to 2^24
    // whatever the dtype of x.
    let pt = TensorType::new(DType::F32, xt.shape.clone());
    let mut pos = None;
    let mut stride = 1usize;
    for &k in axes.iter().rev() {
        let io = e.typed(Op::Iota { axis: k }, &[], &pt);
        let term = if stride == 1 {
            io
        } else {
            let s = e.konst(stride as f64, &pt);
            e.mul(io, s)
        };
        pos = Some(match pos {
            None => term,
            Some(p) => e.add(p, term),
        });
        stride *= xt.shape[k];
    }
    // The first hit has the largest negated position. Rows without a hit
    // (all NaN) reduce to -stride, which matches no position.
    let npos = e.neg(pos.unwrap());
    let none = e.konst(-(stride as f64), &pt);
    let cand = e.select(hit, npos, none);
    let first = e.op(
        Op::Reduce {
            op: ReduceOp::Max,
            axes: axes.to_vec(),
            keep: true,
        },
        &[cand],
    );
    let firstb = e.broadcast(first, &pt);
    e.bin(BinaryOp::Eq, npos, firstb)
}

/// `y = M x` with the matrix `M` of `Op::DecayMul`. Each gradient is a scan
/// of the same kind: `M^T` is the `M` of the reversed scan with `a` and `b`
/// swapped, and an entry of `M` is linear in `a[t]` and in `b[i]`.
fn decay_mul(
    e: &mut Emit,
    args: &[NodeId],
    reverse: bool,
    y: NodeId,
    dy: NodeId,
    want: &[bool],
    out: &mut [Option<NodeId>],
) {
    let &[a, b, x, g] = args else {
        unreachable!("a scan has 4 args")
    };
    let (there, back) = (Op::DecayMul { reverse }, Op::DecayMul { reverse: !reverse });
    let gb = reversed_decay(e, g, reverse);
    if want[0] {
        out[0] = Some(e.op(there, &[dy, x, b, g]));
    }
    if want[1] {
        out[1] = Some(e.op(back.clone(), &[x, dy, a, gb]));
    }
    if want[2] || want[3] {
        let dx = e.op(back, &[b, a, dy, gb]);
        out[2] = Some(dx);
        if want[3] {
            // `g[t]` scales the part of the state that steps before `t`
            // wrote and steps from `t` on read: what the latter read less
            // what they wrote themselves.
            let read = dot(e, dy, y);
            let wrote = dot(e, x, dx);
            let own = e.sub(read, wrote);
            out[3] = Some(sum_from(e, own, reverse));
        }
    }
}

/// `x = (I + M') y` with the `M'` of `Op::DecaySolve`. So `dx` solves the
/// transposed system, and the gradients of `a`, `b` and `g` are those of
/// `-M' y` for the cotangent `dx`.
fn decay_solve(
    e: &mut Emit,
    args: &[NodeId],
    reverse: bool,
    y: NodeId,
    dy: NodeId,
    want: &[bool],
    out: &mut [Option<NodeId>],
) {
    let &[a, b, x, g] = args else {
        unreachable!("a scan has 4 args")
    };
    let (there, back) = (Op::DecayMul { reverse }, Op::DecayMul { reverse: !reverse });
    let gb = reversed_decay(e, g, reverse);
    let dx = e.op(Op::DecaySolve { reverse: !reverse }, &[b, a, dy, gb]);
    out[2] = Some(dx);
    // `z p^T c` over all steps less the term of each step alone.
    let strict = |e: &mut Emit, op: Op, z, p, c, g| {
        let all = e.op(op, &[z, p, c, g]);
        let own = dot(e, z, p);
        let ct = e.ty(c);
        let kept = keep_type(&ct, &[ct.rank() - 1]);
        let own = e.reshape(own, &kept);
        let own = e.broadcast(own, &ct);
        let own = e.mul(own, c);
        e.sub(own, all)
    };
    if want[0] {
        out[0] = Some(strict(e, there, dx, y, b, g));
    }
    if want[1] {
        out[1] = Some(strict(e, back, y, dx, a, gb));
    }
    if want[3] {
        // As for `decay_mul`: `x - y` is what each step read and `dy - dx`
        // the cotangent of what it wrote.
        let read = e.sub(y, x);
        let read = dot(e, dx, read);
        let wrote = e.sub(dx, dy);
        let wrote = dot(e, y, wrote);
        let own = e.sub(read, wrote);
        out[3] = Some(sum_from(e, own, reverse));
    }
}

/// The log decays `g`, `[..N, T]`, of a scan, for the one that runs the
/// other way: the decay between two steps belongs to the step that comes
/// later in the scan.
fn reversed_decay(e: &mut Emit, g: NodeId, reverse: bool) -> NodeId {
    let ty = e.ty(g);
    let time = ty.rank() - 1;
    let t = ty.shape[time];
    if t == 1 {
        return g;
    }
    let (mut start, mut end) = (vec![0; time + 1], ty.shape.clone());
    let mut at = start.clone();
    if reverse {
        end[time] = t - 1;
        at[time] = 1;
    } else {
        start[time] = 1;
    }
    let kept = e.op(Op::Slice { start, end }, &[g]);
    e.typed(Op::Pad { start: at }, &[kept], &ty)
}

/// The sum over the last axis of `x * y`.
fn dot(e: &mut Emit, x: NodeId, y: NodeId) -> NodeId {
    let last = e.ty(x).rank() - 1;
    let p = e.mul(x, y);
    e.sum(p, vec![last], false)
}

/// For each `t` of the last axis, the sum of `x` over the steps from `t` on
/// in the order of a scan, which `reverse` says. It is a scan that runs
/// against that order without a decay.
fn sum_from(e: &mut Emit, x: NodeId, reverse: bool) -> NodeId {
    let ty = e.ty(x);
    let column = ty.with_shape([&ty.shape[..], &[1]].concat());
    let x = e.reshape(x, &column);
    let one = e.konst(1.0, &column);
    let zero = e.konst(0.0, &ty);
    let s = e.op(Op::DecayMul { reverse: !reverse }, &[one, one, x, zero]);
    e.reshape(s, &ty)
}

/// `op(a) @ op(b)` with `dc = d(a @ b)`:
/// `d op(a) = dc @ op(b)^T` and `d op(b) = op(a)^T @ dc`, expressed with
/// transpose flags so that no operand is transposed in memory. A rank-2
/// operand shared across a batch gets the sum over the batch. Fails if the
/// gradients of a shared operand for every batch are too large for a tensor.
#[allow(clippy::too_many_arguments)]
fn matmul(
    e: &mut Emit,
    a: NodeId,
    b: NodeId,
    ta: bool,
    tb: bool,
    dc: NodeId,
    want: &[bool],
    out: &mut [Option<NodeId>],
) -> Result<(), String> {
    let mm = |ta, tb| Op::MatMul { ta, tb };
    let (at, bt, ct) = (e.ty(a), e.ty(b), e.ty(dc));
    let batch = ct.rank() - 2;
    let check = |t: &TensorType| {
        let own = &t.shape[t.rank() - 2..];
        let all = ct.with_shape([&ct.shape[..batch], own].concat());
        let why = |m| format!("the gradient of a matmul operand for every batch: {m}");
        all.check_size().map_err(why)
    };
    if want[0] {
        check(&at)?;
        let d = if ta {
            e.op(mm(tb, true), &[b, dc])
        } else {
            e.op(mm(false, !tb), &[dc, b])
        };
        out[0] = Some(sum_batch(e, d, &at, batch));
    }
    if want[1] {
        out[1] = Some(if bt.rank() == 2 && batch > 0 && !ta {
            // Shared b with row-major a: fold the batch into the rows of one
            // product instead of summing per-batch products.
            let rows = ct.elems() / ct.shape[batch + 1];
            let k = at.shape[at.rank() - 1];
            let a2 = e.reshape(a, &at.with_shape([rows, k]));
            let d2 = e.reshape(dc, &ct.with_shape([rows, ct.shape[batch + 1]]));
            if tb {
                e.op(mm(true, false), &[d2, a2])
            } else {
                e.op(mm(true, false), &[a2, d2])
            }
        } else {
            check(&bt)?;
            let d = if tb {
                e.op(mm(true, ta), &[dc, a])
            } else {
                e.op(mm(!ta, false), &[a, dc])
            };
            sum_batch(e, d, &bt, batch)
        });
    }
    Ok(())
}

/// Reduces a per-batch gradient `d` to `target`, summing over the leading
/// `batch` dims when the operand was shared.
fn sum_batch(e: &mut Emit, d: NodeId, target: &TensorType, batch: usize) -> NodeId {
    if *e.g.ty(d) == *target {
        d
    } else {
        e.sum(d, (0..batch).collect(), false)
    }
}
