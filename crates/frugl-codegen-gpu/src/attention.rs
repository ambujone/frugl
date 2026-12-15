//! Attention of many rows of queries, as reading a prompt runs it, in one
//! kernel instead of four.
//!
//! The scheduler gives attention as GEMMs of the scores, a softmax of an
//! expression of them and a GEMM of the probabilities with the values
//! (see [`frugl_sched::Attention`]). Each writes its whole result to
//! memory and the next reads it back, and the scores and softmax run for
//! the keys that a causal mask hides too. [`fuse`] puts the kernel of
//! `metal::fused_attention` in place of the GEMM of the values instead.
//! It computes each block of scores in threadgroup memory and leaves out
//! the blocks of keys that the mask hides from every row of the block. A
//! first pass over the blocks keeps a running maximum and sum of each row
//! (online softmax). A second divides each probability by the sum as the
//! softmax does and multiplies the probabilities with the values. Between
//! them the elements of the softmax stay in the memory of the
//! probabilities. Its results are within rounding of the separate
//! kernels', not the same bits, since it adds the products in another
//! order.
//!
//! The fused kernel reads at the place of the GEMM of the values what the
//! others read at theirs, so the planner keeps that memory until then on a
//! GPU, and [`touches`] makes the passes that reorder kernels keep it too.

use crate::{GemmKernel, Launch};
use frugl_ir::DType;
use frugl_sched::{
    Access, BufferId, Gemm, Inst, KernelBody, KernelProgram, Limit, LoopNest, Reg, Touch,
    attentions,
};

/// Rows of queries that a threadgroup of the fused kernel takes.
pub const ROWS: usize = 8;

/// Keys per block of the fused kernel.
pub const KEYS: usize = 64;

/// Most columns of the queries and keys, summed over the GEMMs of the
/// scores, and of the values, so that a simdgroup keeps its 8x8 matrices
/// of them in registers.
const MOST: usize = 256;

/// An attention that runs as one kernel.
#[derive(Clone, Debug)]
pub struct Attention {
    /// The GEMMs of the scores.
    pub scores: Vec<Gemm>,
    /// The softmax. Its first pass computes each element of the row from
    /// the scores and its maximum.
    pub softmax: LoopNest,
    /// The GEMM of the probabilities with the values.
    pub values: Gemm,
}

impl Attention {
    /// The GEMM of the scores whose C `a` reads, if any.
    pub fn score(&self, a: &Access) -> Option<usize> {
        self.scores.iter().position(|g| g.c.buf == a.buf)
    }

    /// The limit on the keys, as the softmax has it.
    pub fn limit(&self) -> Option<Limit> {
        self.softmax.passes[0].limit
    }

    /// The mask of the expression of the softmax: the conditions of the
    /// selects of -inf around it that do not read the scores, as a causal
    /// mask has, and which instructions of the first pass they need. Where
    /// one is false, the probability is 0.
    pub fn mask(&self) -> (Vec<Reg>, Vec<bool>) {
        let x = &self.softmax.passes[0];
        let def = |r: Reg| x.insts.iter().position(|(d, _)| *d == r);
        let needs = |regs: &[Reg]| {
            let mut need = vec![false; x.insts.len()];
            for &r in regs {
                need[def(r).unwrap()] = true;
            }
            for k in (0..x.insts.len()).rev() {
                if need[k] {
                    for u in uses(&x.insts[k].1) {
                        if let Some(j) = def(u) {
                            need[j] = true;
                        }
                    }
                }
            }
            need
        };
        let scores = |need: &[bool]| {
            (x.insts.iter().zip(need))
                .any(|((_, i), n)| *n && matches!(i, Inst::Load(a) if self.score(a).is_some()))
        };
        let ninf = |r: Reg| {
            def(r).is_some_and(|k| matches!(x.insts[k].1, Inst::Const(c) if c == f64::NEG_INFINITY))
        };
        let mut conds = Vec::new();
        let mut v = x.reductions[0].value;
        while let Some(k) = def(v)
            && let Inst::Select(c, t, f) = x.insts[k].1
            && ninf(f)
            && !scores(&needs(&[c]))
        {
            conds.push(c);
            v = t;
        }
        let need = needs(&conds);
        (conds, need)
    }

    /// Buffers the fused kernel reads.
    pub fn reads(&self) -> Vec<BufferId> {
        let mut v: Vec<BufferId> = (self.scores.iter())
            .flat_map(|g| [g.a.buf, g.b.buf])
            .collect();
        v.extend(self.limit().map(|l| l.buf));
        for (_, i) in &self.softmax.passes[0].insts {
            if let Inst::Load(a) = i
                && self.score(a).is_none()
            {
                v.push(a.buf);
            }
        }
        v.push(self.values.b.buf);
        v.sort();
        v.dedup();
        v
    }

    /// Buffers the fused kernel writes: the result and the memory of the
    /// probabilities, where it keeps the elements of the softmax.
    pub fn writes(&self) -> Vec<BufferId> {
        vec![self.values.a.buf, self.values.c.buf]
    }
}

/// The bytes each kernel of `p` touches, where the GEMM of the values of
/// an attention also reads what its scores and softmax read, so that a
/// kernel that writes that memory stays after it.
pub fn touches(p: &KernelProgram, addr: &[u64]) -> Vec<Touch> {
    let mut t: Vec<Touch> = p.kernels.iter().map(|k| Touch::of(p, addr, k)).collect();
    for a in attentions(p) {
        for j in a.parts() {
            let part = Touch::of(p, addr, &p.kernels[j]);
            t[a.values].also_read(&part);
        }
    }
    t
}

/// `p` with each attention that can run as one kernel in place of the GEMM
/// of its values, and that attention for each kernel of the result. A GEMM
/// of the values that `launches` runs as matrix-vector products is not
/// fused, so a model that generates one token at a time keeps its kernels,
/// and neither are those of [`GemmKernel::Reference`], which add as C
/// does. The fused kernel multiplies f32 or f16 keys and values in 8x8
/// matrices, so their sizes must be multiples of 8.
pub fn fuse(
    p: &KernelProgram,
    addr: &[u64],
    launches: &[Option<Launch>],
    gemm: GemmKernel,
) -> (KernelProgram, Vec<Option<Attention>>) {
    let mut gone = vec![false; p.kernels.len()];
    let mut fused = vec![None; p.kernels.len()];
    for a in attentions(p) {
        let i = a.values;
        let of = |j: usize| match &p.kernels[j].body {
            KernelBody::Gemm(g) => g.clone(),
            KernelBody::Loop(_) => unreachable!("a GEMM of an attention"),
        };
        let KernelBody::Loop(softmax) = &p.kernels[a.softmax].body else {
            unreachable!("the softmax of an attention")
        };
        let at = Attention {
            scores: a.scores.iter().map(|&j| of(j)).collect(),
            softmax: softmax.clone(),
            values: of(i),
        };
        let fits = |b: BufferId| p.buffer(b).elems <= u32::MAX as usize;
        let ok = |g: &Gemm| {
            matches!(g.b.dtype, DType::F32 | DType::F16)
                && g.m.is_multiple_of(ROWS)
                && g.k.is_multiple_of(8)
                && [g.a.buf, g.b.buf, g.c.buf].into_iter().all(fits)
        };
        let width: usize = at.scores.iter().map(|g| g.k).sum();
        let runs = gemm != GemmKernel::Reference
            && launches[i] != Some(Launch::Gemv)
            && at.scores.iter().chain([&at.values]).all(ok)
            && at.values.n.is_multiple_of(8)
            && at.values.n <= MOST
            && width <= MOST
            && kept(p, addr, &a);
        if runs {
            for j in a.parts() {
                gone[j] = true;
            }
            fused[i] = Some(at);
        }
    }
    let kept = |i: &usize| !gone[*i];
    let kernels = (0..p.kernels.len())
        .filter(kept)
        .map(|i| p.kernels[i].clone());
    let fused = (0..p.kernels.len()).filter(kept).map(|i| fused[i].take());
    let p = KernelProgram {
        kernels: kernels.collect(),
        ..p.clone()
    };
    (p, fused.collect())
}

/// Whether no kernel between a part of `a` and the GEMM of its values,
/// other than its parts, writes memory that the part reads, so the fused
/// kernel reads the same there. The planner and [`touches`] see to it.
fn kept(p: &KernelProgram, addr: &[u64], a: &frugl_sched::Attention) -> bool {
    let range = |b: BufferId| (addr[b.index()], addr[b.index()] + p.buffer(b).bytes());
    let parts: Vec<usize> = a.parts().collect();
    parts.iter().all(|&j| {
        let reads: Vec<_> = p.kernels[j].reads().into_iter().map(range).collect();
        (j + 1..a.values)
            .filter(|k| !parts.contains(k))
            .flat_map(|k| p.kernels[k].writes())
            .map(range)
            .all(|(lo, hi)| reads.iter().all(|&(r0, r1)| hi <= r0 || r1 <= lo))
    })
}

/// The registers that `i` reads.
fn uses(i: &Inst) -> Vec<Reg> {
    match i {
        Inst::Load(a) => a.index.iter().map(|ix| ix.reg).collect(),
        Inst::Const(_) | Inst::Index(_) => Vec::new(),
        Inst::Unary(_, x) | Inst::Cast(x) => vec![*x],
        Inst::Binary(_, x, y) => vec![*x, *y],
        Inst::Select(c, x, y) => vec![*c, *x, *y],
        Inst::Random { run, step, .. } => vec![*run, *step],
    }
}
