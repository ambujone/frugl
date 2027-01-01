//! Evaluation of each non-leaf op. Operand types have been validated, so only
//! value-dependent conditions (index ranges) are checked here.

use crate::{Float, Tensor, round_to};
use frugl_ir::{BinaryOp, DType, Op, ReduceOp, TensorType, UnaryOp, contiguous_strides, dropout};

type R<F> = Result<Tensor<F>, String>;

fn map<F: Float>(x: &Tensor<F>, f: impl Fn(F) -> F) -> Tensor<F> {
    Tensor::new(x.shape.clone(), x.data.iter().map(|&v| f(v)).collect())
}

fn bool_of<F: Float>(b: bool) -> F {
    if b { F::ONE } else { F::ZERO }
}

/// `add`, `sub` and `mul` of i32 wrap modulo 2^32. The result has to be
/// exact in `F`, as every other i32 that the interpreter computes with.
fn i32_arith<F: Float>(b: BinaryOp, x: F, y: F) -> Result<F, String> {
    let (x, y) = (x.to_f64() as i32, y.to_f64() as i32);
    let r = match b {
        BinaryOp::Add => x.wrapping_add(y),
        BinaryOp::Sub => x.wrapping_sub(y),
        BinaryOp::Mul => x.wrapping_mul(y),
        _ => unreachable!("i32 binary arithmetic is add, sub or mul"),
    };
    let v = r as f64;
    let s = F::from_f64(v);
    if s.to_f64() == v {
        Ok(s)
    } else {
        Err(format!(
            "{v}, which the interpreter in f32 would round: run it with `--f64`"
        ))
    }
}

fn ravel(idx: &[usize], strides: &[usize]) -> usize {
    idx.iter().zip(strides).map(|(i, s)| i * s).sum()
}

/// Goes through the elements of a tensor of shape `shape` in order, where the
/// first has the place `first` and a step along axis `k` goes `strides[k]`
/// places further. Calls `f` for each run along the last axis with the place
/// of its first element, its length and the stride within it.
fn runs(shape: &[usize], first: usize, strides: &[usize], mut f: impl FnMut(usize, usize, usize)) {
    // A scalar is a run of one element.
    let (&len, outer) = shape.split_last().unwrap_or((&1, &[]));
    let step = strides.last().map_or(0, |&s| s);
    let (mut index, mut at) = (vec![0; outer.len()], first);
    for _ in 0..outer.iter().product() {
        f(at, len, step);
        for (k, i) in index.iter_mut().enumerate().rev() {
            (*i, at) = (*i + 1, at + strides[k]);
            if *i < outer[k] {
                break;
            }
            at -= *i * strides[k];
            *i = 0;
        }
    }
}

/// A tensor of shape `out` from the elements of `x` at the places that
/// [`runs`] gives.
fn gather_by<F: Float>(x: &Tensor<F>, out: &[usize], first: usize, strides: &[usize]) -> Tensor<F> {
    let mut data = Vec::with_capacity(out.iter().product());
    runs(out, first, strides, |at, len, step| {
        data.extend((0..len).map(|i| x.data[at + i * step]));
    });
    Tensor::new(out.to_vec(), data)
}

/// Rows of the last axis: `(number of rows, row length)`.
fn rows(shape: &[usize]) -> (usize, usize) {
    let n = *shape.last().unwrap();
    (shape.iter().product::<usize>() / n, n)
}

fn check_index(v: f64, n: usize, what: &str) -> Result<usize, String> {
    if v >= 0.0 && (v as usize) < n {
        Ok(v as usize)
    } else {
        Err(format!("{what} {v} out of range 0..{n}"))
    }
}

/// The value of `op`, which is no leaf, of type `ty` on the args `a`.
pub fn eval_op<F: Float>(op: &Op, a: &[&Tensor<F>], ty: &TensorType) -> R<F> {
    F::eval_op(op, a, ty)
}

/// As [`eval_op`] with the arithmetic of any `F`, for a type whose own
/// [`Float::eval_op`] has other rules for a few ops only.
pub fn compute<F: Float>(op: &Op, a: &[&Tensor<F>], ty: &TensorType) -> R<F> {
    let shape = ty.shape.clone();
    Ok(match op {
        Op::Param(_) | Op::State(_) | Op::Input(_) | Op::Scalar(_) => {
            unreachable!("leaves are bound by the caller")
        }
        Op::Const(v) => Tensor::full(shape, F::from_f64(*v)),
        Op::Iota { axis } => {
            let s = contiguous_strides(&shape);
            let n = ty.elems();
            Tensor::new(
                shape.clone(),
                (0..n)
                    .map(|f| F::from_f64(((f / s[*axis]) % shape[*axis]) as f64))
                    .collect(),
            )
        }
        Op::Unary(u) => map(a[0], |x| match u {
            UnaryOp::Neg => -x,
            UnaryOp::Abs => x.abs(),
            UnaryOp::Exp => x.exp(),
            UnaryOp::Log => x.ln(),
            UnaryOp::Sqrt => x.sqrt(),
            UnaryOp::Rsqrt => F::ONE / x.sqrt(),
            UnaryOp::Recip => F::ONE / x,
            UnaryOp::Tanh => x.tanh(),
            UnaryOp::Sin => x.sin(),
            UnaryOp::Cos => x.cos(),
        }),
        Op::Binary(b) => {
            let data = if ty.dtype == DType::I32 {
                a[0].data
                    .iter()
                    .zip(&a[1].data)
                    .map(|(&x, &y)| i32_arith(*b, x, y))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                a[0].data
                    .iter()
                    .zip(&a[1].data)
                    .map(|(&x, &y)| match b {
                        BinaryOp::Add => x + y,
                        BinaryOp::Sub => x - y,
                        BinaryOp::Mul => x * y,
                        BinaryOp::Div => x / y,
                        BinaryOp::Max => x.max(y),
                        BinaryOp::Min => x.min(y),
                        BinaryOp::Pow => x.powf(y),
                        BinaryOp::Eq => bool_of(x == y),
                        BinaryOp::Ne => bool_of(x != y),
                        BinaryOp::Lt => bool_of(x < y),
                        BinaryOp::Le => bool_of(x <= y),
                        BinaryOp::Gt => bool_of(x > y),
                        BinaryOp::Ge => bool_of(x >= y),
                    })
                    .collect()
            };
            Tensor::new(shape, data)
        }
        Op::Where => {
            let data = (0..ty.elems())
                .map(|i| {
                    if a[0].data[i] != F::ZERO {
                        a[1].data[i]
                    } else {
                        a[2].data[i]
                    }
                })
                .collect();
            Tensor::new(shape, data)
        }
        Op::Cast => map(a[0], |x| round_to(ty.dtype, x)),
        Op::Reshape => Tensor::new(shape, a[0].data.clone()),
        Op::Permute(perm) => {
            let xs = contiguous_strides(&a[0].shape);
            let strides: Vec<usize> = perm.iter().map(|&p| xs[p]).collect();
            gather_by(a[0], &shape, 0, &strides)
        }
        Op::Broadcast => {
            // New axes and those of size 1 repeat the same elements.
            let xs = contiguous_strides(&a[0].shape);
            let mut strides = vec![0; shape.len() - xs.len()];
            let axes = a[0].shape.iter().zip(&xs);
            strides.extend(axes.map(|(&n, &s)| if n == 1 { 0 } else { s }));
            gather_by(a[0], &shape, 0, &strides)
        }
        Op::Slice { start, .. } => {
            let xs = contiguous_strides(&a[0].shape);
            gather_by(a[0], &shape, ravel(start, &xs), &xs)
        }
        Op::Pad { start } => {
            let os = contiguous_strides(&shape);
            let mut out = Tensor::full(shape, F::ZERO);
            let mut from = a[0].data.iter();
            runs(&a[0].shape, ravel(start, &os), &os, |at, len, step| {
                for (i, &v) in from.by_ref().take(len).enumerate() {
                    out.data[at + i * step] = v;
                }
            });
            out
        }
        Op::Concat { axis } => {
            // Each arg is a run of rows, one for each index of the axes
            // before `axis`, and the output takes one row of each in turn.
            let outer: usize = shape[..*axis].iter().product();
            let mut data = Vec::with_capacity(ty.elems());
            for i in 0..outer {
                for x in a {
                    let n = x.data.len() / outer;
                    data.extend_from_slice(&x.data[i * n..(i + 1) * n]);
                }
            }
            Tensor::new(shape, data)
        }
        Op::Reduce { op, axes, .. } => {
            let x = a[0];
            let init = match op {
                ReduceOp::Sum => F::ZERO,
                ReduceOp::Max => -F::INFINITY,
            };
            let mut out = Tensor::full(shape, init);
            // Output strides indexed by input axis. Reduced axes contribute 0.
            let kept: Vec<usize> = (0..x.shape.len()).filter(|k| !axes.contains(k)).collect();
            let ks = contiguous_strides(&kept.iter().map(|&k| x.shape[k]).collect::<Vec<_>>());
            let mut ostride = vec![0; x.shape.len()];
            for (j, &k) in kept.iter().enumerate() {
                ostride[k] = ks[j];
            }
            let mut from = x.data.iter();
            runs(&x.shape, 0, &ostride, |at, len, step| {
                for (i, &v) in from.by_ref().take(len).enumerate() {
                    let o = &mut out.data[at + i * step];
                    *o = match op {
                        ReduceOp::Sum => *o + v,
                        ReduceOp::Max => o.max(v),
                    };
                }
            });
            out
        }
        Op::MatMul { ta, tb } | Op::MatMulAdd { ta, tb } => {
            let (x, y) = (a[0], a[1]);
            let (rx, ry, r) = (x.shape.len(), y.shape.len(), shape.len());
            let (m, n) = (shape[r - 2], shape[r - 1]);
            let k = if *ta {
                x.shape[rx - 2]
            } else {
                x.shape[rx - 1]
            };
            let batch: usize = shape[..r - 2].iter().product();
            let (xb, yb) = (
                if rx == 2 { 0 } else { m * k },
                if ry == 2 { 0 } else { k * n },
            );
            let mut out = match a.get(2) {
                Some(from) => from.data.clone(),
                None => vec![F::ZERO; batch * m * n],
            };
            // The rows of B as the product takes them.
            let mut turned = Vec::new();
            if *tb {
                for y in y.data.chunks_exact(k * n) {
                    turned.extend((0..k).flat_map(|l| y[l..].iter().step_by(k)));
                }
            }
            let y = if *tb { &turned } else { &y.data };
            // Each element is a sum over l in order. The loop over the
            // elements of a row is inside, so that it uses vectors.
            for (at, row) in out.chunks_exact_mut(n).enumerate() {
                let (b, i) = (at / m, at % m);
                let (x, y) = (&x.data[b * xb..], &y[b * yb..]);
                for (l, y) in y.chunks_exact(n).take(k).enumerate() {
                    let xv = x[if *ta { l * m + i } else { i * k + l }];
                    for (o, &yv) in row.iter_mut().zip(y) {
                        *o = *o + xv * yv;
                    }
                }
            }
            Tensor::new(shape, out)
        }
        Op::DecayMul { reverse } => decay(a, false, *reverse),
        Op::DecaySolve { reverse } => decay(a, true, *reverse),
        Op::Conv2d { stride } | Op::Conv2dInputBwd { stride } | Op::Conv2dWeightBwd { stride } => {
            let (p, q, stride) = (a[0], a[1], *stride);
            let mut out = Tensor::full(shape.clone(), F::ZERO);
            let mut add = |o: usize, i: usize, j: usize| {
                out.data[o] = out.data[o] + p.data[i] * q.data[j];
            };
            let (p, q, out_shape) = (&p.shape, &q.shape, &shape);
            match op {
                Op::Conv2d { .. } => conv2d(p, q, out_shape, stride, |x, w, y| add(y, x, w)),
                Op::Conv2dInputBwd { .. } => {
                    conv2d(out_shape, q, p, stride, |x, w, y| add(x, y, w))
                }
                _ => conv2d(q, out_shape, p, stride, |x, w, y| add(w, y, x)),
            }
            out
        }
        Op::Gather { axis } => {
            let (t, idx) = (a[0], a[1]);
            let outer: usize = t.shape[..*axis].iter().product();
            let (r, inner) = (
                t.shape[*axis],
                t.shape[axis + 1..].iter().product::<usize>(),
            );
            let mut out = Vec::with_capacity(ty.elems());
            for p in 0..outer {
                for &iv in &idx.data {
                    let row = check_index(iv.to_f64(), r, "gather index")?;
                    let base = (p * r + row) * inner;
                    out.extend_from_slice(&t.data[base..base + inner]);
                }
            }
            Tensor::new(shape, out)
        }
        Op::ScatterAdd { axis, acc } => {
            let (src, idx) = (a[0], a[1]);
            let outer: usize = shape[..*axis].iter().product();
            let (r, inner) = (shape[*axis], shape[axis + 1..].iter().product::<usize>());
            let mut out = if *acc {
                a[2].clone()
            } else {
                Tensor::full(shape.clone(), F::ZERO)
            };
            let j = idx.data.len();
            for p in 0..outer {
                for (jj, &iv) in idx.data.iter().enumerate() {
                    let row = check_index(iv.to_f64(), r, "scatter_add index")?;
                    let (dst, s) = ((p * r + row) * inner, (p * j + jj) * inner);
                    for c in 0..inner {
                        out.data[dst + c] = out.data[dst + c] + src.data[s + c];
                    }
                }
            }
            out
        }
        Op::PutAlongAxis { axis } => {
            let (idx, values) = (a[1], a[2]);
            let (r, w) = (shape[*axis], values.shape[*axis]);
            let inner: usize = shape[axis + 1..].iter().product();
            let mut out = a[0].clone();
            for (j, (&iv, &v)) in idx.data.iter().zip(&values.data).enumerate() {
                let row = check_index(iv.to_f64(), r, "put_along_axis index")?;
                let (p, s) = (j / (w * inner), j % inner);
                out.data[(p * r + row) * inner + s] = round_to(ty.dtype, v);
            }
            out
        }
        Op::Softmax => {
            let (nr, n) = rows(&shape);
            let mut out = a[0].clone();
            for row in out.data.chunks_mut(n).take(nr) {
                softmax_row(row);
            }
            out
        }
        Op::SoftmaxBwd => {
            let (y, dy) = (a[0], a[1]);
            let (_, n) = rows(&shape);
            let mut out = Vec::with_capacity(ty.elems());
            for (yr, dr) in y.data.chunks(n).zip(dy.data.chunks(n)) {
                let dot = yr.iter().zip(dr).fold(F::ZERO, |s, (&p, &d)| s + p * d);
                out.extend(yr.iter().zip(dr).map(|(&p, &d)| p * (d - dot)));
            }
            Tensor::new(shape, out)
        }
        Op::CausalMask { fill, window } => {
            let t = shape[shape.len() - 1];
            let w = window.unwrap_or(t);
            let fill = F::from_f64(*fill);
            let mut out = a[0].clone();
            for (f, v) in out.data.iter_mut().enumerate() {
                let (i, j) = ((f / t) % t, f % t);
                if j > i || i - j >= w {
                    *v = fill;
                }
            }
            out
        }
        Op::SoftmaxXent { classes } => {
            let (lg, tg) = (a[0], a[1]);
            let n = *lg.shape.last().unwrap();
            let mut out = Vec::with_capacity(ty.elems());
            for (row, &t) in lg.data.chunks(n).zip(&tg.data) {
                let t = check_index(t.to_f64(), *classes, "target")?;
                let row = &row[..*classes];
                let m = row.iter().fold(-F::INFINITY, |m, &v| m.max(v));
                out.push(m + sum_exp(row, m).ln() - row[t]);
            }
            Tensor::new(shape, out)
        }
        Op::SoftmaxXentBwd { classes } => {
            let (lg, tg, dl) = (a[0], a[1], a[2]);
            let n = *lg.shape.last().unwrap();
            let mut out = Vec::with_capacity(ty.elems());
            for ((row, &t), &d) in lg.data.chunks(n).zip(&tg.data).zip(&dl.data) {
                let t = check_index(t.to_f64(), *classes, "target")?;
                let mut p = row[..*classes].to_vec();
                softmax_row(&mut p);
                p[t] = p[t] - F::ONE;
                out.extend(p.into_iter().map(|v| v * d));
                out.extend(std::iter::repeat_n(F::ZERO, n - classes));
            }
            Tensor::new(shape, out)
        }
        Op::Dropout { p, seed } => {
            let (step, run) = (a[1].data[0].to_f64() as i32, a[2].data[0].to_f64() as i32);
            let (min, scale) = (dropout::threshold(*p), F::from_f64(dropout::scale(*p)));
            let data = a[0].data.iter().enumerate().map(|(i, &x)| {
                if dropout::bits(*seed, run, step, i as u32) >= min {
                    x * scale
                } else {
                    F::ZERO
                }
            });
            Tensor::new(shape, data.collect())
        }
        Op::Random { seed } => {
            let (step, run) = (a[0].data[0].to_f64() as i32, a[1].data[0].to_f64() as i32);
            let n = ty.elems() as u32;
            let data = (0..n).map(|i| F::from_f64(dropout::uniform(*seed, run, step, i)));
            Tensor::new(shape, data.collect())
        }
        Op::StopGradient => a[0].clone(),
    })
}

/// Calls `f` with the flat indices in `x`, `w` and `y` of every product of
/// the convolution `y` of `x` with `w`. The nest visits the products of each
/// element of `x`, `w` and `y` in the order that `Op::Conv2d` and its
/// gradients add them.
fn conv2d(
    x: &[usize],
    w: &[usize],
    y: &[usize],
    stride: usize,
    mut f: impl FnMut(usize, usize, usize),
) {
    let (xs, ws, ys) = (
        contiguous_strides(x),
        contiguous_strides(w),
        contiguous_strides(y),
    );
    let [channels, kh, kw] = w[1..] else {
        unreachable!("a filter has 4 axes")
    };
    for (n, o, c) in triples(y[0], y[1], channels) {
        for (p, q, i) in triples(kh, kw, y[2]) {
            let x = n * xs[0] + c * xs[1] + (i * stride + p) * xs[2] + q;
            let w = o * ws[0] + c * ws[1] + p * ws[2] + q;
            let y0 = n * ys[0] + o * ys[1] + i * ys[2];
            for j in 0..y[3] {
                f(x + j * stride, w, y0 + j);
            }
        }
    }
}

/// The indices of three nested loops.
fn triples(a: usize, b: usize, c: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..a).flat_map(move |i| (0..b).flat_map(move |j| (0..c).map(move |k| (i, j, k))))
}

/// `Op::DecayMul`, or `Op::DecaySolve` with `solve`, as the scan that their
/// docs give.
fn decay<F: Float>(args: &[&Tensor<F>], solve: bool, reverse: bool) -> Tensor<F> {
    let (a, b, x, g) = (args[0], args[1], args[2], args[3]);
    let r = x.shape.len();
    let (t, k, v) = (x.shape[r - 2], a.shape[r - 1], x.shape[r - 1]);
    let mut out = Tensor::full(x.shape.clone(), F::ZERO);
    let mut s = vec![F::ZERO; k * v];
    for i in 0..x.data.len() / v {
        // `row` goes through each run of `t` rows from its end if `reverse`.
        let row = match reverse {
            true => i - i % t + (t - 1 - i % t),
            false => i,
        };
        let (ar, br) = (&a.data[row * k..][..k], &b.data[row * k..][..k]);
        let (xr, y) = (&x.data[row * v..][..v], &mut out.data[row * v..][..v]);
        if i % t == 0 {
            s.fill(F::ZERO);
        } else {
            let d = g.data[row].exp().no_tiny();
            s.iter_mut().for_each(|s| *s = (*s * d).no_tiny());
        }
        let add = |s: &mut [F], x: &[F]| {
            for (s, &b) in s.chunks_mut(v).zip(br) {
                s.iter_mut().zip(x).for_each(|(s, &x)| *s = *s + b * x);
            }
        };
        if !solve {
            add(&mut s, xr);
        }
        for (s, &a) in s.chunks(v).zip(ar) {
            y.iter_mut().zip(s).for_each(|(y, &s)| *y = *y + a * s);
        }
        if solve {
            y.iter_mut().zip(xr).for_each(|(y, &x)| *y = x - *y);
            add(&mut s, y);
        }
    }
    out
}

fn softmax_row<F: Float>(row: &mut [F]) {
    let m = row.iter().fold(-F::INFINITY, |m, &v| m.max(v));
    let s = sum_exp(row, m);
    for v in row.iter_mut() {
        *v = (*v - m).exp() / s;
    }
}

/// `sum(exp(row - m))`, added in order in f64 and rounded once, so that
/// the many small terms of a long row are not lost.
fn sum_exp<F: Float>(row: &[F], m: F) -> F {
    F::wide_sum(row.iter().map(|&v| (v - m).exp()))
}
