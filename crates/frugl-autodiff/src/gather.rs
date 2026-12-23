//! What a program's optimizer step reads as the gradient: the gradient of
//! one batch, or the mean over several batches, clipped by its global norm.

use crate::emit::Emit;
use crate::optim::{scalar, splat, state, update_origin};
use crate::{AdError, Step};
use frugl_ir::{BinaryOp, DType, Init, NodeId, Op, Persistent, TensorType, UnaryOp};

/// How the gradients of a `train` block reach its optimizer step.
#[derive(Clone, PartialEq, Debug)]
pub struct StepOptions {
    /// The params, by name, that keep their values: they get no gradient,
    /// no update and no optimizer state. Gradients still flow through
    /// them to the params that train. A param that param split makes from
    /// a slice of `P` is frozen with `P`.
    pub frozen: Vec<String>,
    /// Scale the gradients down so that their global norm, the square root
    /// of the sum of squares over every param, is at most this, as
    /// PyTorch's `clip_grad_norm_` does: by `max / (norm + 1e-6)` when
    /// that is below 1.
    pub clip_grad_norm: Option<f64>,
    /// The number of batches whose gradients are averaged for one optimizer
    /// step. With more than one, the step graph is run once for each batch.
    pub accumulate: u64,
}

impl Default for StepOptions {
    fn default() -> StepOptions {
        StepOptions {
            frozen: Vec::new(),
            clip_grad_norm: None,
            accumulate: 1,
        }
    }
}

/// The runtime scalar that holds the 1-based number of the batch within an
/// optimizer step that accumulates gradients. No name in a program has a
/// dot.
pub const MICRO: &str = "accumulate.batch";

/// The prefix of the states that hold the sum of the gradients of a param
/// over the batches of an optimizer step, as in `accumulate.grad.wte`. They
/// are scratch memory: the first batch of every step starts them again, so
/// they are not part of a checkpoint.
pub const ACCUM: &str = "accumulate.grad.";

/// The most elements added into one f32 sum. A longer sum is split in two
/// levels, so that small squares are not rounded away against a large
/// running total.
const RUN: usize = 4096;

/// The gradients the optimizer step reads, in the order of `step.grads`,
/// and with accumulation the bool scalar that is true on the last batch,
/// the one that updates the params and the optimizer state.
///
/// With `accumulate` above 1, each param gets an f32 state
/// `accumulate.grad.<param>` that sums the gradients of the batches. The
/// first batch starts it again. The optimizer reads the sum divided by the
/// number of batches, which is the gradient of the mean loss over all of
/// them. Clipping applies to what the optimizer reads, so with both, the
/// norm is that of the averaged gradient.
pub(crate) fn gather(
    step: &mut Step,
    o: &StepOptions,
) -> Result<(Vec<NodeId>, Option<NodeId>), AdError> {
    let mut e = Emit {
        g: &mut step.graph,
        origin: update_origin("update"),
    };
    let f32s = TensorType::scalar(DType::F32);
    let mut ds: Vec<NodeId> = step.grads.iter().map(|x| x.1).collect();
    let mut last = None;
    if o.accumulate > 1 {
        let micro = scalar(&mut e, MICRO)?;
        let one = e.konst(1.0, &f32s);
        let n = e.konst(o.accumulate as f64, &f32s);
        let later = e.bin(BinaryOp::Gt, micro, one);
        last = Some(e.bin(BinaryOp::Ge, micro, n));
        for (d, &(p, _)) in ds.iter_mut().zip(&step.grads) {
            let (name, ty) = {
                let info = &e.g.params[p as usize];
                (info.name.clone(), info.ty.clone())
            };
            let wide = ty.with_dtype(DType::F32);
            e.origin = update_origin(&format!("update/{name}"));
            let acc = state(e.g, &format!("{ACCUM}{name}"), &wide, Init::Zeros, None)?;
            let old = e.op(Op::State(acc), &[]);
            let zero = e.konst(0.0, &wide);
            let later = e.broadcast(later, &ty.with_dtype(DType::Bool));
            let kept = e.select(later, old, zero);
            let g = cast(&mut e, *d, &wide);
            let sum = e.add(kept, g);
            e.g.add_update(Persistent::State(acc), sum);
            let n = e.konst(o.accumulate as f64, &wide);
            let mean = e.div(sum, n);
            *d = cast(&mut e, mean, &ty);
        }
    }
    if let Some(max) = o.clip_grad_norm
        && !ds.is_empty()
    {
        e.origin = update_origin("update");
        let squares: Vec<NodeId> = ds.iter().map(|&d| sum_squares(&mut e, d)).collect();
        let total = squares
            .into_iter()
            .reduce(|a, b| e.add(a, b))
            .expect("there is a gradient");
        let norm = e.un(UnaryOp::Sqrt, total);
        let eps = e.konst(1e-6, &f32s);
        let den = e.add(norm, eps);
        let max = e.konst(max, &f32s);
        let coef = e.div(max, den);
        let one = e.konst(1.0, &f32s);
        let scale = e.bin(BinaryOp::Min, coef, one);
        for (d, &(p, _)) in ds.iter_mut().zip(&step.grads) {
            let ty = e.ty(*d);
            let name = e.g.params[p as usize].name.clone();
            e.origin = update_origin(&format!("update/{name}"));
            let s = splat(&mut e, scale, &ty);
            *d = e.mul(*d, s);
        }
    }
    Ok((ds, last))
}

pub fn cast(e: &mut Emit, x: NodeId, ty: &TensorType) -> NodeId {
    if e.ty(x) == *ty {
        x
    } else {
        e.typed(Op::Cast, &[x], ty)
    }
}

/// The sum of the squares of `d` as an f32 scalar.
fn sum_squares(e: &mut Emit, d: NodeId) -> NodeId {
    let ty = e.ty(d);
    let n = ty.elems();
    let block = (2..=n.isqrt()).rev().find(|b| n.is_multiple_of(*b));
    let d = match block {
        Some(b) if n > RUN => e.reshape(d, &ty.with_shape([n / b, b])),
        _ => d,
    };
    let ty = e.ty(d).with_dtype(DType::F32);
    let x = cast(e, d, &ty);
    let mut s = e.mul(x, x);
    for axis in (0..ty.rank()).rev() {
        s = e.sum(s, vec![axis], false);
    }
    s
}
