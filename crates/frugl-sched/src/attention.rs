//! Attention as one kernel, for [`Target::Cuda`](crate::Target::Cuda).
//!
//! A prompt that is read into a KV cache makes a score for each new token
//! and each token before it, in each head. Three kinds of kernels pass
//! these scores through memory: the GEMMs of the queries and the keys, the
//! softmax, and the GEMM of its rows and the values. Moving them there and
//! back takes a GPU longer than the products. [`fuse_attention`] makes an
//! [`Attention`] of these kernels, which computes the scores of a few tokens
//! at a time and adds up the values they weigh at once, as FlashAttention
//! does (Dao et al., <https://arxiv.org/abs/2205.14135>).
//!
//! The weights are rounded to f16 and scaled again whenever a later token
//! has a larger score, so the results differ from those of the kernels it
//! replaces by about what f16 rounds. Only programs that read more than
//! [`TOKENS`] new tokens over an f16 cache get it. Their matmuls round to
//! f16 anyway.

use crate::{
    Access, BufKind, BufferId, Gemm, Inst, Iota, Kernel, KernelBody, KernelProgram, Limit,
    LoopNest, Matrix, Pass, Reg,
};
use frugl_ir::{BinaryOp, DType, ReduceOp, UnaryOp};

/// A program that reads at most this many new tokens at once keeps its
/// kernels. So the model that makes one token at a time gives the bits it
/// gave before.
const TOKENS: usize = 8;

/// The widest queries, keys and values. A thread of the kernel keeps its part
/// of the queries and of the sums in registers, of which a GPU has 255.
const WIDEST: usize = 160;

/// The widest ones of an attention with a mask of its own, such as a sparse
/// one, whose scores for a long context would take most of a GPU's memory.
/// Those wider than [`WIDEST`] have the sums in parts of [`Attention::part`]
/// columns, each of which computes the scores again.
const WIDEST_MASKED: usize = 256;

/// For each batch: `C = softmax(scale * Q @ K.T, but -inf where masked) @ V`,
/// where `C` is `[m, n]`, `V` is `[keys, n]` and `Q` and `K` are `[m, k]` and
/// `[keys, k]`. `C` and `Q` are f32, `K` and `V` f16.
#[derive(Clone, PartialEq, Debug)]
pub struct Attention {
    pub batch: usize,
    pub m: usize,
    pub n: usize,
    pub keys: usize,
    /// `Q`, `K` and `k` of parts of the queries and keys that lie next to
    /// each other along `k`, as the halves that a rotary embedding makes.
    pub parts: Vec<(Matrix, Matrix, usize)>,
    pub scale: f32,
    pub v: Matrix,
    pub c: Matrix,
    /// The loops whose iterations are the rows of all batches, in order, and
    /// one or more bools for each of them and each key, false where masked.
    pub rows: Vec<usize>,
    pub masks: Vec<Access>,
    /// The keys from this limit on are masked too.
    pub limit: Limit,
}

impl Attention {
    /// The columns of `C` that a block of threads computes.
    pub fn part(&self) -> usize {
        let k: usize = self.parts.iter().map(|p| p.2).sum();
        match self.n.max(k) <= WIDEST {
            true => self.n,
            false => self.n.min(WIDEST_MASKED / 2),
        }
    }

    /// The buffers it uses.
    pub fn buffers(&mut self) -> impl Iterator<Item = &mut BufferId> {
        let parts = self.parts.iter_mut().flat_map(|(q, k, _)| [q, k]);
        let matrices = parts.chain([&mut self.v, &mut self.c]);
        let masks = self.masks.iter_mut().map(|m| &mut m.buf);
        (matrices.map(|m| &mut m.buf).chain(masks)).chain([&mut self.limit.buf])
    }
}

/// Makes an [`Attention`] of the kernels of each attention over an f16 cache
/// that computes the scores of more than [`TOKENS`] tokens and that the
/// kernel can run. Returns whether there was any.
pub fn fuse_attention(p: &mut KernelProgram) -> bool {
    let mut any = false;
    let mut at = 0;
    while at < p.kernels.len() {
        if let Some((a, scores)) = fused(p, at) {
            let mut nodes = Vec::new();
            // From the last on, so that each index stays right.
            for &i in &scores {
                let k = p.kernels.remove(i);
                nodes.splice(..0, k.nodes.iter().copied());
                // Nothing uses what it wrote, but a buffer would still take
                // its place in the plan.
                k.writes()
                    .iter()
                    .for_each(|b| p.buffers[b.index()].elems = 0);
            }
            let k = p.kernel_mut(at - scores.len());
            nodes.append(&mut k.nodes);
            k.label = format!("attention f32[{},{},{}]", a.batch, a.m, a.n);
            k.nodes = nodes;
            k.body = KernelBody::Attention(a);
            at -= scores.len();
            any = true;
        }
        at += 1;
    }
    any
}

/// The attention whose values kernel `last` weighs, and the other kernels
/// that it replaces, the last one first.
fn fused(p: &KernelProgram, last: usize) -> Option<(Attention, Vec<usize>)> {
    let KernelBody::Gemm(values) = &p.kernels[last].body else {
        return None;
    };
    let Gemm { batch, m, n, .. } = *values;
    let plain = |g: &Gemm| {
        (g.batch, g.m, g.beta, g.ta) == (batch, m, 0.0, false)
            && g.pick.is_none()
            && g.factors.is_none()
            // The parts of a param that waits in host memory come and go.
            && p.buffer(g.b.buf).kind != BufKind::Param
            && (g.a.dtype, g.b.dtype) == (DType::F32, DType::F16)
            // The kernel loads eight f16 values at a time.
            && [g.b.offset, g.b.ld, g.b.batch_stride].iter().all(|x| x % 8 == 0)
    };
    let limit = values.k_limit?;
    let softmax = only_writer(p, values.a.buf, last)?;
    let KernelBody::Loop(l) = &p.kernels[softmax].body else {
        return None;
    };
    let s = Softmax::of(p, l, limit)?;
    let keys = values.k;
    // The rows of scores and of weights lie one after another.
    let rows_of =
        |x: &Matrix| (x.ld, x.offset) == (keys, 0) && (batch == 1 || x.batch_stride == m * keys);
    let ok = plain(values)
        && !values.tb
        && values.alpha == 1.0
        && (s.keys, l.outer.iter().product::<usize>()) == (keys, batch * m)
        && l.outer.last().is_some_and(|&t| t > TOKENS)
        && rows_of(&values.a)
        && s.weights == values.a.buf
        && dies(p, values.a.buf, &[softmax, last])
        && p.buffer(values.c.buf).kind == BufKind::Temp
        && n % 8 == 0;
    if !ok {
        return None;
    }
    let (mut parts, mut gone, mut alpha) = (Vec::new(), vec![softmax], None);
    for &b in &s.scores {
        let i = only_writer(p, b, softmax)?;
        let KernelBody::Gemm(g) = &p.kernels[i].body else {
            return None;
        };
        let ok = plain(g)
            && (g.tb, g.n, g.k % 8) == (true, keys, 0)
            && *alpha.get_or_insert(g.alpha) == g.alpha
            && rows_of(&g.c)
            && dies(p, b, &[i, softmax]);
        if !ok {
            return None;
        }
        parts.push((g.a.clone(), g.b.clone(), g.k));
        gone.push(i);
    }
    let a = Attention {
        batch,
        m,
        n,
        keys,
        scale: alpha? * s.scale,
        parts,
        v: values.b.clone(),
        c: values.c.clone(),
        rows: l.outer.clone(),
        masks: s.masks,
        limit,
    };
    gone.sort_unstable_by(|a, b| b.cmp(a));
    gone.dedup();
    // It reads all at the place of the last kernel, so nothing may write what
    // an earlier one read, up to there.
    let kept = gone.iter().all(|&i| {
        let read = p.kernels[i].reads();
        let mut between = (i..last).filter(|j| !gone.contains(j));
        between.all(|j| p.kernels[j].writes().iter().all(|b| !read.contains(b)))
    });
    let widest = match a.masks.len() {
        1 => WIDEST,
        _ => WIDEST_MASKED,
    };
    let k: usize = a.parts.iter().map(|p| p.2).sum();
    let fits = k.max(n) <= widest && n % a.part() == 0;
    (kept && fits && gone.len() == s.scores.len() + 1).then_some((a, gone))
}

/// The one kernel that writes `b`, if it runs before kernel `end`.
fn only_writer(p: &KernelProgram, b: BufferId, end: usize) -> Option<usize> {
    let mut all = (0..p.kernels.len()).filter(|&i| p.kernels[i].writes().contains(&b));
    all.next().filter(|&i| i < end && all.next().is_none())
}

/// True if only the kernels `by` use the temp `b`.
fn dies(p: &KernelProgram, b: BufferId, by: &[usize]) -> bool {
    let uses = |k: &Kernel| k.reads().contains(&b) || k.writes().contains(&b);
    p.buffer(b).kind == BufKind::Temp
        && p.outputs.iter().all(|(_, o)| *o != b)
        && (p.kernels.iter().enumerate()).all(|(i, k)| by.contains(&i) || !uses(k))
}

/// What a kernel that computes the softmax of masked scores reads and where
/// it stores it.
struct Softmax {
    keys: usize,
    /// The buffers whose sum, times `scale`, is the scores.
    scores: Vec<BufferId>,
    scale: f32,
    masks: Vec<Access>,
    weights: BufferId,
}

impl Softmax {
    /// `l` as one that masks the keys from `limit` on.
    fn of(p: &KernelProgram, l: &LoopNest, limit: Limit) -> Option<Softmax> {
        let [top, exp, div] = &l.passes[..] else {
            return None;
        };
        let [keys] = top.inner[..] else { return None };
        let same = |pass: &Pass| pass.inner == [keys] && pass.limit == Some(limit);
        let ([max], [sum], [], [], [e], [w]) = (
            &top.reductions[..],
            &exp.reductions[..],
            &div.reductions[..],
            &top.stores[..],
            &exp.stores[..],
            &div.stores[..],
        ) else {
            return None;
        };
        let of = |pass: &Pass, r: Reg| pass.insts.iter().find(|i| i.0 == r).map(|i| i.1.clone());
        let Some(Inst::Unary(UnaryOp::Exp, x)) = of(exp, sum.value) else {
            return None;
        };
        let Some(Inst::Binary(BinaryOp::Sub, x, by)) = of(exp, x) else {
            return None;
        };
        let Some(Inst::Binary(BinaryOp::Div, y, total)) = of(div, w.value) else {
            return None;
        };
        let Some(Inst::Load(y)) = of(div, y) else {
            return None;
        };
        // The rows of a buffer of scores or weights, one after another.
        let ext = [&l.outer[..], &[keys]].concat();
        let whole = |a: &Access| {
            let mut below = 1;
            let along = ext.iter().zip(&a.strides).rev().all(|(&e, &s)| {
                let ok = e == 1 || s == below;
                below *= e as isize;
                ok
            });
            along && a.offset == 0 && a.index.is_none()
        };
        let mut scores = Scores::default();
        let mut again = Scores::default();
        let ok = [top, exp, div].into_iter().all(same)
            && (max.op, sum.op) == (ReduceOp::Max, ReduceOp::Sum)
            && (by, total, e.value) == (max.acc, sum.acc, sum.value)
            && y == e.access
            && e.access == w.access
            && !e.accumulate
            && !w.accumulate
            && p.buffer(w.access.buf).dtype == DType::F32
            && whole(&w.access)
            && scores.masked(p, top, max.value, limit, &ext)
            && again.masked(p, exp, x, limit, &ext)
            && scores == again
            && scores.loads.iter().all(whole);
        (ok && !scores.masks.is_empty()).then(|| Softmax {
            keys,
            scores: scores.loads.iter().map(|a| a.buf).collect(),
            scale: scores.scale.unwrap_or(1.0) as f32,
            masks: scores.masks,
            weights: w.access.buf,
        })
    }
}

/// The masked scores that a pass of a softmax reads.
#[derive(PartialEq, Default)]
struct Scores {
    masks: Vec<Access>,
    scale: Option<f64>,
    loads: Vec<Access>,
}

impl Scores {
    /// Adds what register `r` of `pass`, over the loops `ext`, is made of.
    /// False if that is something else than scores that are masked first,
    /// then scaled and then added up.
    fn masked(
        &mut self,
        p: &KernelProgram,
        pass: &Pass,
        r: Reg,
        limit: Limit,
        ext: &[usize],
    ) -> bool {
        let of = |r: Reg| pass.insts.iter().find(|i| i.0 == r).map(|i| &i.1);
        let key = ext.len() - 1;
        match of(r) {
            Some(Inst::Select(keep, x, low)) => {
                let keeps = match of(*keep) {
                    Some(Inst::Load(a)) => {
                        let dtype = p.buffer(a.buf).dtype;
                        self.masks.push(a.clone());
                        dtype == DType::Bool && a.index.is_none() && a.strides[key] == 1
                    }
                    // The keys up to the position that the limit is of.
                    Some(Inst::Binary(BinaryOp::Le, i, at)) => {
                        let counts = |a: &Access| {
                            let mut all = p.kernels.iter().filter(|k| k.writes().contains(&a.buf));
                            let one = all.next().filter(|_| all.next().is_none());
                            let iota = one.and_then(|k| Iota::of(p, k));
                            iota.is_some_and(|io| io.walks(a, ext) == Some(key))
                        };
                        let at_limit = |a: &Access| {
                            (a.buf, a.offset) == (limit.buf, limit.offset as isize)
                                && a.index.is_none()
                                && a.strides.iter().all(|&s| s == 0)
                        };
                        matches!((of(*i), of(*at)), (Some(Inst::Load(i)), Some(Inst::Load(at)))
                            if counts(i) && at_limit(at))
                    }
                    _ => false,
                };
                // A program writes -1e39 for the -inf of an f32.
                let low =
                    matches!(of(*low), Some(Inst::Const(c)) if *c as f32 == f32::NEG_INFINITY);
                let first = self.loads.is_empty() && self.scale.is_none();
                keeps && low && first && self.masked(p, pass, *x, limit, ext)
            }
            Some(Inst::Binary(BinaryOp::Mul, x, c)) => match of(*c) {
                Some(Inst::Const(c)) if self.scale.is_none() => {
                    self.scale = Some(*c);
                    self.sum(pass, *x)
                }
                _ => false,
            },
            _ => self.sum(pass, r),
        }
    }

    /// Adds the loads whose sum is register `r` of `pass`.
    fn sum(&mut self, pass: &Pass, r: Reg) -> bool {
        match pass.insts.iter().find(|i| i.0 == r).map(|i| &i.1) {
            Some(Inst::Binary(BinaryOp::Add, x, y)) => self.sum(pass, *x) && self.sum(pass, *y),
            Some(Inst::Load(a)) => {
                self.loads.push(a.clone());
                true
            }
            _ => false,
        }
    }
}
