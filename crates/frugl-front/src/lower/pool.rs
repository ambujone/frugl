//! `max_pool2d(x, k, stride = S, padding = P)` and `avg_pool2d` of images
//! `[N, C, H, W]`. Both lower to pad, slice, reshape and the comparisons or
//! sums a program would write, so every backend already runs them.
//!
//! The windows follow the `place` of the PyTorch bridge: a slice of
//! `h * s` by `w * s`, a reshape and the first of each stride. `max_pool2d`
//! pads with negative infinity and keeps the first of equal values with
//! `where(z > y, z, y)`, as that bridge does. `avg_pool2d` pads with 0 and
//! divides by `k * k`, padding included. Its windows lie side by side if it
//! has no padding and strides by `k`, so one reduction takes them all.

use super::{CallArg, Lowerer, R, err, positional};
use crate::ast::{Expr, Ident};
use crate::diag::Span;
use crate::num::Num;
use frugl_ir::{BinaryOp, NodeId, Op, ReduceOp};

/// The largest window of which each place gets ops of its own. That is some
/// 6,000 ops, and `MAX_OPS` counts only those of loops.
const MOST: usize = 32;

impl Lowerer<'_> {
    /// `max_pool2d` or `avg_pool2d` of images `[N, C, H, W]`. `kernel` is a
    /// square window. `stride` is the kernel if it is left out and
    /// `padding` is 0.
    pub(super) fn pool(
        &mut self,
        f: &Ident,
        args: &[CallArg],
        span: Span,
        max: bool,
    ) -> R<super::Val> {
        let name = f.name.as_str();
        self.arity(f, args, 2, 2, &["stride", "padding"])?;
        let pos = positional(args);
        let mut x = self.float_tensor(pos[0], &format!("`{name}`"))?;
        let xt = self.ty(x).clone();
        let [n, c, h, width] = xt.shape[..] else {
            let hint = match xt.shape[..] {
                [n, h, w] => format!(": for one channel write `reshape(x, {n}, 1, {h}, {w})`"),
                _ => String::new(),
            };
            return err(
                pos[0].span,
                format!("`{name}` needs images of shape [N, C, H, W], got {xt}{hint}"),
            );
        };
        let k = self.pool_int(pos[1], 1, "kernel")?;
        let named = |key: &str| {
            args.iter()
                .find(|a| a.name.is_some_and(|n| n.name == key))
                .map(|a| a.value)
        };
        let stride = match named("stride") {
            Some(e) => self.pool_int(e, 1, "stride")?,
            None => k,
        };
        let pad = match named("padding") {
            Some(e) => match self.pool_int(e, 0, "padding")? {
                // PyTorch refuses it too. A window could lie in the padding.
                p if p > k / 2 => {
                    return err(
                        e.span,
                        format!(
                            "padding = {p} is more than half of the window of {k} x {k}, use at most {}",
                            k / 2
                        ),
                    );
                }
                p => p,
            },
            None => 0,
        };
        let both = pad.saturating_mul(2);
        let padded = [n, c, h.saturating_add(both), width.saturating_add(both)];
        let short = k.saturating_sub(h).max(k.saturating_sub(width));
        if short > both {
            return err(
                span,
                format!(
                    "the window of {k} x {k} is larger than the image of {h} x {width} with padding = {pad}: use a smaller window or padding = {}",
                    short.div_ceil(2)
                ),
            );
        }
        let (hp, wp) = (padded[2], padded[3]);
        // A longer step leaves the same one window and only adds padding.
        let stride = stride.min(hp.max(wp));
        let (oh, ow) = ((hp - k) / stride + 1, (wp - k) / stride + 1);
        let need = |out: usize| (k - 1).checked_add(out.checked_mul(stride)?);
        let (Some(need_h), Some(need_w)) = (need(oh), need(ow)) else {
            return err(span, format!("`{name}` of {xt} needs a smaller window"));
        };
        let (extra_h, extra_w) = (need_h.saturating_sub(hp), need_w.saturating_sub(wp));
        let work = [n, c, oh, ow, k, k]
            .iter()
            .try_fold(1u64, |all, &d| all.checked_mul(d as u64));
        if work.is_none_or(|all| all > 1 << 60) {
            return err(
                span,
                format!("`{name}` of {xt} with a window of {k} needs more than 2^60 values"),
            );
        }
        let cells = (k as i64).saturating_mul(k as i64);
        if !max && stride == k && pad == 0 {
            let y = self.side_by_side(x, k, oh, ow, span)?;
            let d = self.constant(Num::Int(cells), self.ty(y).clone(), span)?;
            return self.op(Op::Binary(BinaryOp::Div), &[y, d], span);
        }
        if k > MOST {
            let or = match max {
                true => "",
                false => " or leave out `stride` and `padding`",
            };
            return err(
                pos[1].span,
                format!(
                    "a window of {k} x {k} is too large for `{name}`, use at most {MOST} x {MOST}{or}"
                ),
            );
        }
        x = self.pad_pool(x, pad, extra_h, extra_w, max, span)?;
        let win = Windows { stride, oh, ow };
        let mut y = None;
        for i in 0..k {
            for j in 0..k {
                let z = self.window(x, i, j, win, span)?;
                y = Some(match (y, max) {
                    (None, _) => z,
                    (Some(prev), true) => {
                        let gt = self.emit(Op::Binary(BinaryOp::Gt), &[z, prev], None, span)?;
                        self.emit(Op::Where, &[gt, z, prev], None, span)?
                    }
                    (Some(prev), false) => {
                        self.emit(Op::Binary(BinaryOp::Add), &[prev, z], None, span)?
                    }
                });
            }
        }
        let y = y.expect("a window of at least 1");
        if max {
            return Ok(super::Val::Tensor(y));
        }
        let d = self.constant(Num::Int(cells), self.ty(y).clone(), span)?;
        self.op(Op::Binary(BinaryOp::Div), &[y, d], span)
    }

    /// The sum of each of the `oh` by `ow` windows of `k` by `k`, which lie
    /// side by side.
    fn side_by_side(&mut self, x: NodeId, k: usize, oh: usize, ow: usize, span: Span) -> R<NodeId> {
        let xt = self.ty(x).clone();
        let (n, c) = (xt.shape[0], xt.shape[1]);
        let end = vec![n, c, oh * k, ow * k];
        let x = match xt.shape == end {
            true => x,
            false => {
                let start = vec![0; 4];
                self.emit(Op::Slice { start, end }, &[x], None, span)?
            }
        };
        let six = xt.with_shape([n, c, oh, k, ow, k]);
        let x = self.emit(Op::Reshape, &[x], Some(six), span)?;
        let sum = Op::Reduce {
            op: ReduceOp::Sum,
            axes: vec![3, 5],
            keep: false,
        };
        self.emit(sum, &[x], None, span)
    }

    fn pool_int(&mut self, e: &Expr, least: i64, what: &str) -> R<usize> {
        match self.int(e)? {
            v if v >= least => Ok(v as usize),
            v => err(e.span, format!("{what} = {v} must be at least {least}")),
        }
    }

    /// Pads `x` by `pad` on every side and by `extra_h` and `extra_w` after
    /// the last row and column. `max_pool2d` fills with negative infinity
    /// and `avg_pool2d` with 0.
    fn pad_pool(
        &mut self,
        x: NodeId,
        pad: usize,
        extra_h: usize,
        extra_w: usize,
        max: bool,
        span: Span,
    ) -> R<NodeId> {
        let xt = self.ty(x).clone();
        let [n, c, h, w] = xt.shape[..] else {
            unreachable!("images of rank 4")
        };
        let after_h = pad.saturating_add(extra_h);
        let after_w = pad.saturating_add(extra_w);
        if pad == 0 && extra_h == 0 && extra_w == 0 {
            return Ok(x);
        }
        if !max {
            let shape = [
                n,
                c,
                h.saturating_add(pad).saturating_add(after_h),
                w.saturating_add(pad).saturating_add(after_w),
            ];
            return self.emit(
                Op::Pad {
                    start: vec![0, 0, pad, pad],
                },
                &[x],
                Some(xt.with_shape(shape)),
                span,
            );
        }
        let fill = f64::NEG_INFINITY;
        let mut y = x;
        let mut hh = h;
        if pad > 0 || after_h > 0 {
            let mut parts = Vec::new();
            if pad > 0 {
                parts.push(self.constant(Num::Float(fill), xt.with_shape([n, c, pad, w]), span)?);
            }
            parts.push(y);
            if after_h > 0 {
                parts.push(self.constant(
                    Num::Float(fill),
                    xt.with_shape([n, c, after_h, w]),
                    span,
                )?);
            }
            y = self.emit(Op::Concat { axis: 2 }, &parts, None, span)?;
            hh += pad + after_h;
        }
        if pad > 0 || after_w > 0 {
            let mut parts = Vec::new();
            if pad > 0 {
                parts.push(self.constant(
                    Num::Float(fill),
                    xt.with_shape([n, c, hh, pad]),
                    span,
                )?);
            }
            parts.push(y);
            if after_w > 0 {
                parts.push(self.constant(
                    Num::Float(fill),
                    xt.with_shape([n, c, hh, after_w]),
                    span,
                )?);
            }
            y = self.emit(Op::Concat { axis: 3 }, &parts, None, span)?;
        }
        Ok(y)
    }

    /// The number at row `i` and column `j` of each window of `x`. There
    /// are `oh` by `ow` windows, `stride` apart.
    fn window(&mut self, x: NodeId, i: usize, j: usize, win: Windows, span: Span) -> R<NodeId> {
        let [n, c, ..] = self.ty(x).shape[..] else {
            unreachable!("images of rank 4")
        };
        let Windows { stride, oh, ow } = win;
        let h_end = i + oh * stride;
        let w_end = j + ow * stride;
        let sliced = self.emit(
            Op::Slice {
                start: vec![0, 0, i, j],
                end: vec![n, c, h_end, w_end],
            },
            &[x],
            None,
            span,
        )?;
        if stride == 1 {
            return Ok(sliced);
        }
        let six = self.ty(sliced).with_shape([n, c, oh, stride, ow, stride]);
        let reshaped = self.emit(Op::Reshape, &[sliced], Some(six), span)?;
        let picked = self.emit(
            Op::Slice {
                start: vec![0, 0, 0, 0, 0, 0],
                end: vec![n, c, oh, 1, ow, 1],
            },
            &[reshaped],
            None,
            span,
        )?;
        let four = self.ty(picked).with_shape([n, c, oh, ow]);
        self.emit(Op::Reshape, &[picked], Some(four), span)
    }
}

/// How the windows of a pool sit on the padded image.
#[derive(Clone, Copy)]
struct Windows {
    stride: usize,
    oh: usize,
    ow: usize,
}
