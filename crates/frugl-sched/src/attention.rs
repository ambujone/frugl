//! Attention as the scheduler gives it, found in a [`KernelProgram`] so
//! that a backend can run it as one kernel and the planner can keep what
//! that kernel reads.

use crate::{
    Access, BufKind, BufferId, Gemm, Inst, KernelBody, KernelProgram, LoopNest, Matrix, Pass,
    Reduction, Reg, Store,
};
use frugl_ir::{BinaryOp, ReduceOp, UnaryOp};

/// The kernels of an attention: GEMMs of the scores, one per part of the
/// queries and keys (the halves of Qwen3's rotations are two), a softmax
/// over the keys of an expression of the scores, such as their sum scaled
/// and masked, and the GEMM of its probabilities with the values. Each
/// writes a temp that only the next reads. A backend that runs them as one
/// kernel at the place of the GEMM of the values reads there what the
/// others read.
#[derive(Clone, PartialEq, Debug)]
pub struct Attention {
    /// The kernels of the GEMMs of the scores.
    pub scores: Vec<usize>,
    /// The kernel of the softmax.
    pub softmax: usize,
    /// The kernel of the GEMM of the values.
    pub values: usize,
}

impl Attention {
    /// The kernels of the scores and the softmax.
    pub fn parts(&self) -> impl Iterator<Item = usize> + '_ {
        self.scores.iter().copied().chain([self.softmax])
    }
}

/// The attentions of `p`, by the kernel of their values.
pub fn attentions(p: &KernelProgram) -> Vec<Attention> {
    (0..p.kernels.len()).filter_map(|i| find(p, i)).collect()
}

/// The attention whose GEMM of the values is kernel `i`. Its softmax is the
/// kernel that last writes the GEMM's A before it, with the three passes
/// that the scheduler gives a softmax. A GEMM of the scores is the kernel
/// that last writes a buffer that the first pass of the softmax loads,
/// before it, if it is a GEMM. Every row of the softmax is a row of the
/// GEMMs, and its elements lie where they write and read them.
fn find(p: &KernelProgram, i: usize) -> Option<Attention> {
    let KernelBody::Gemm(values) = &p.kernels[i].body else {
        return None;
    };
    let plain = |g: &Gemm| !g.ta && (g.alpha, g.beta) == (1.0, 0.0) && g.pick.is_none();
    // Read only by `readers`, and not kept after the step.
    let only = |b: BufferId, readers: &[usize]| {
        p.buffer(b).kind == BufKind::Temp
            && !p.outputs.iter().any(|o| o.1 == b)
            && (p.kernels.iter().enumerate())
                .all(|(j, k)| readers.contains(&j) || !k.reads().contains(&b))
    };
    let writer = |b: BufferId, before: usize| {
        (0..before)
            .rev()
            .find(|&j| p.kernels[j].writes().contains(&b))
    };
    if !plain(values) || values.tb {
        return None;
    }
    let softmax = writer(values.a.buf, i)?;
    let KernelBody::Loop(l) = &p.kernels[softmax].body else {
        return None;
    };
    if !probabilities(l, values) || !only(values.a.buf, &[softmax, i]) {
        return None;
    }
    let mut scores = Vec::new();
    for (_, inst) in &l.passes[0].insts {
        let Inst::Load(a) = inst else { continue };
        let Some(j) = writer(a.buf, softmax) else {
            continue;
        };
        let KernelBody::Gemm(g) = &p.kernels[j].body else {
            continue;
        };
        if scores.contains(&j) {
            continue;
        }
        let score = plain(g)
            && g.tb
            && (g.batch, g.m, g.n) == (values.batch, values.m, values.k)
            && g.k_limit.is_none()
            && (g.n_limit.is_none() || g.n_limit == values.k_limit)
            && lies(a, &g.c, g.batch, g.m, &l.outer)
            && only(g.c.buf, &[softmax]);
        if !score {
            return None;
        }
        scores.push(j);
    }
    (!scores.is_empty()).then_some(Attention {
        scores,
        softmax,
        values: i,
    })
}

/// Whether `l` is the softmax that the scheduler gives, of an expression
/// that its first pass computes, with its probabilities where `values`
/// reads them as A. The first pass takes the maximum of the expression.
/// The second computes it again, subtracts the maximum, takes the
/// exponential, sums it and stores it, and the third divides what it
/// stored by the sum.
fn probabilities(l: &LoopNest, values: &Gemm) -> bool {
    let [x, e, d] = &l.passes[..] else {
        return false;
    };
    let rows: usize = l.outer.iter().product();
    let same = |q: &Pass| q.inner == [values.k] && q.limit == values.k_limit;
    if !l.parallel || rows != values.batch * values.m || ![x, e, d].into_iter().all(same) {
        return false;
    }
    let [
        Reduction {
            acc: max,
            op: ReduceOp::Max,
            value,
            ..
        },
    ] = x.reductions[..]
    else {
        return false;
    };
    let n = x.insts.len();
    if n == 0 || !x.stores.is_empty() || e.insts.len() != n + 2 {
        return false;
    }
    let Some(base) = e.insts[0].0.0.checked_sub(x.insts[0].0.0) else {
        return false;
    };
    if e.insts[..n] != x.renumbered(base).insts[..] {
        return false;
    }
    let (diff, Inst::Binary(BinaryOp::Sub, a, b)) = &e.insts[n] else {
        return false;
    };
    let (exp, Inst::Unary(UnaryOp::Exp, c)) = &e.insts[n + 1] else {
        return false;
    };
    let [
        Reduction {
            acc: sum,
            op: ReduceOp::Sum,
            value: summed,
            ..
        },
    ] = e.reductions[..]
    else {
        return false;
    };
    let [
        Store {
            access: probs,
            value: stored,
            accumulate: false,
        },
    ] = &e.stores[..]
    else {
        return false;
    };
    let second = (*a, *b, c, summed, *stored) == (Reg(value.0 + base), max, diff, *exp, *exp);
    let [
        (loaded, Inst::Load(again)),
        (div, Inst::Binary(BinaryOp::Div, y, z)),
    ] = &d.insts[..]
    else {
        return false;
    };
    let third = again == probs
        && (*y, *z) == (*loaded, sum)
        && d.reductions.is_empty()
        && d.stores
            == [Store {
                access: probs.clone(),
                value: *div,
                accumulate: false,
            }];
    second && third && lies(probs, &values.a, values.batch, values.m, &l.outer)
}

/// Whether `a`, over the outer loops `outer` and one inner loop, reaches
/// the element of `m` in the row of the flat index of the outer loops and
/// the column of the inner one, as C or A of a GEMM of `batch` batches of
/// `rows` rows.
fn lies(a: &Access, m: &Matrix, batch: usize, rows: usize, outer: &[usize]) -> bool {
    let whole = batch == 1 || m.batch_stride == rows * m.ld;
    let shape = a.strides.len() == outer.len() + 1 && a.strides[outer.len()] == 1;
    let strides = shape
        && outer.iter().enumerate().all(|(k, &n)| {
            let below: usize = outer[k + 1..].iter().product();
            n == 1 || a.strides[k] == (below * m.ld) as isize
        });
    a.buf == m.buf && a.index.is_none() && a.offset == m.offset as isize && whole && strides
}
