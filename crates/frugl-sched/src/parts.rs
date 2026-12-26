//! Attention in parts, for [`Target::Cuda`](crate::Target::Cuda).
//!
//! The scores of an attention take `T * T` values for each head and each
//! sequence, which for long sequences is far more than all else that a
//! layer computes. A step needs them and their gradients only between a few
//! kernels, if it computes them again in the backward pass, and each of
//! those kernels treats every head for itself. So [`split`] runs them for
//! some of the heads at a time, and the buffers between them hold only
//! those.
//!
//! Every element is computed as before, so no bit changes.

use crate::near::gather;
use crate::schedule::{is_view, schedule_for};
use crate::{
    Access, BufKind, BufferId, Gemm, Inst, Kernel, KernelBody, KernelProgram, LoopNest, Target,
};
use frugl_ir::{Graph, Op, Phase};

/// The most bytes of a buffer between the kernels of an attention that is
/// not split. A launch takes a few microseconds, and a kernel takes far
/// longer to read this much.
pub const PART: u64 = 1 << 24;

/// The most parts of an attention.
const PARTS: usize = 64;

/// Runs the kernels between which a buffer of more than [`PART`] bytes
/// lives in parts, if each of them can do that. `p` is the program of `g`.
/// Only a training step needs that. It takes far more memory than the
/// programs that evaluate and sample in the same arena. Values that live
/// longer than the run stay for all of its parts, so the program can also
/// take more memory. Returns whether anything runs in parts.
pub fn split(p: &mut KernelProgram, g: &Graph) -> bool {
    if !g.nodes.iter().any(|n| n.origin.phase == Phase::Backward) {
        return false;
    }
    let (lives, large) = large(p);
    let splits = |run| (2..=PARTS).any(|parts| Run::of(p, &lives, run, parts).is_some());
    let largest = |p: &KernelProgram, (first, last): (usize, usize)| {
        (0..lives.len())
            .filter(|&b| lives[b].is_some_and(|l| l.0 >= first && l.1 <= last))
            .map(|b| p.buffers[b].bytes())
            .max()
            .unwrap_or(0)
    };
    let all = large.into_iter().filter(|(_, parts)| *parts);
    let mut all: Vec<(usize, usize)> = all.filter_map(|(b, _)| lives[b]).collect();
    all.sort_unstable();
    all.dedup();
    // The runs of kernels to split, in order, without overlaps. Of two that
    // overlap and do not split together, the one with the larger buffer.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for next in all {
        match runs.last_mut().filter(|run| next.0 <= run.1) {
            Some(run) => {
                let both = (run.0, run.1.max(next.1));
                if both == *run || splits(both) {
                    *run = both;
                } else if largest(p, next) > largest(p, *run) {
                    *run = next;
                }
            }
            None => runs.push(next),
        }
    }
    let mut kernels = Vec::new();
    let mut at = 0;
    for (first, last) in runs {
        let least = largest(p, (first, last)).div_ceil(PART) as usize;
        let ways = (2..=PARTS).filter_map(|n| Run::of(p, &lives, (first, last), n));
        let (few, enough): (Vec<Run>, Vec<Run>) = ways.partition(|r| r.parts < least);
        let Some(run) = enough.into_iter().next().or(few.into_iter().last()) else {
            continue;
        };
        kernels.extend_from_slice(&p.kernels[at..first]);
        for b in &run.inner {
            p.buffers[b.index()].elems /= run.parts;
        }
        for part in 0..run.parts {
            let mut own: Vec<Kernel> = (p.kernels[first..=last].iter())
                .map(|k| run.part(k, part))
                .collect();
            // A buffer for all parts would be live from the first to the last.
            for &b in run.inner.iter().filter(|_| part > 0) {
                let new = BufferId(p.buffers.len() as u32);
                p.buffers.push(p.buffer(b).clone());
                own.iter_mut().for_each(|k| k.rename(b, new));
            }
            kernels.extend(own);
        }
        at = last + 1;
    }
    kernels.extend_from_slice(&p.kernels[at..]);
    p.kernels = kernels;
    at > 0
}

/// The first and the last kernel that reads or writes each buffer. `None` for
/// an output.
type Lives = Vec<Option<(usize, usize)>>;

/// The temps of more than [`PART`] bytes and whether the kernels between
/// which each lives can run in parts.
fn large(p: &KernelProgram) -> (Lives, Vec<(usize, bool)>) {
    let mut lives: Lives = vec![None; p.buffers.len()];
    for (i, k) in p.kernels.iter().enumerate() {
        for b in k.reads().into_iter().chain(k.writes()) {
            let live = &mut lives[b.index()];
            *live = Some((live.map_or(i, |l| l.0), i));
        }
    }
    p.outputs.iter().for_each(|(_, b)| lives[b.index()] = None);
    // The first kernel from each one on that surely has no parts.
    let mut stop = vec![p.kernels.len(); p.kernels.len() + 1];
    for (i, k) in p.kernels.iter().enumerate().rev() {
        let one = match &k.body {
            KernelBody::Gemm(g) => g.batch == 1,
            KernelBody::Loop(l) => !l.parallel,
            KernelBody::Conv(_) | KernelBody::Fetch(_) | KernelBody::Attention(_) => true,
        };
        // An update writes its param in place, which its parts would not.
        let one = one || k.origin.phase == Phase::Update;
        stop[i] = if one { i } else { stop[i + 1] };
    }
    let parts = |(first, last): (usize, usize)| {
        let run = |parts| Run::of(p, &lives, (first, last), parts);
        stop[first] > last && (2..=PARTS).any(|parts| run(parts).is_some())
    };
    let large = (0..p.buffers.len())
        .filter(|&b| p.buffers[b].kind == BufKind::Temp && p.buffers[b].bytes() > PART)
        .filter_map(|b| Some((b, parts(lives[b]?))))
        .collect();
    (lives, large)
}

/// Kernels that can run in parts.
struct Run {
    parts: usize,
    /// The buffers that nothing else reads or writes. Each holds one part.
    inner: Vec<BufferId>,
}

impl Run {
    /// Kernels `first` to `last` in `parts` parts, if the same part of all
    /// of them writes and reads the same part of each buffer that one of
    /// them writes. A buffer that one of them stores for later kernels only
    /// has no such parts.
    fn of(
        p: &KernelProgram,
        lives: &[Option<(usize, usize)>],
        (first, last): (usize, usize),
        parts: usize,
    ) -> Option<Run> {
        let kernels = &p.kernels[first..=last];
        let divides = |k: &Kernel| match &k.body {
            KernelBody::Gemm(g) => g.batch.is_multiple_of(parts),
            KernelBody::Loop(l) => extents(l).iter().product::<usize>().is_multiple_of(parts),
            KernelBody::Conv(_) | KernelBody::Fetch(_) | KernelBody::Attention(_) => false,
        };
        if !kernels.iter().all(divides) {
            return None;
        }
        let mut written: Vec<BufferId> = kernels.iter().flat_map(|k| k.writes()).collect();
        written.sort_unstable();
        written.dedup();
        let inside = |b: &BufferId| lives[b.index()].is_some_and(|l| l.0 >= first && l.1 <= last);
        // What one kernel stores only for those after the run may lie anywhere,
        // as its parts store the same elements in the same order.
        let reads = |b: &BufferId| kernels.iter().any(|k| k.reads().contains(b));
        let writers = |b: &BufferId| kernels.iter().filter(|k| k.writes().contains(b)).count();
        written.retain(|b| inside(b) || reads(b) || writers(b) > 1);
        let apart = |b: BufferId, reach: Option<Reach>| {
            written.binary_search(&b).is_err()
                || reach.is_some_and(|r| {
                    let elems = p.buffer(b).elems;
                    let part = (elems / parts) as isize;
                    elems.is_multiple_of(parts) && r.first >= 0 && r.last < part && r.step == part
                })
        };
        let whole = kernels.iter().all(|k| match &k.body {
            KernelBody::Gemm(g) => {
                // One matrix may be rounded to f16, and a batch is not.
                g.batch / parts > 1
                    && g.pick.is_none()
                    && g.factors.is_none()
                    && matrices(g).into_iter().all(|(m, [rows, cols])| {
                        let each = g.batch / parts;
                        let last = m.offset + (each - 1) * m.batch_stride + (rows - 1) * m.ld;
                        let reach = Reach {
                            first: m.offset as isize,
                            last: (last + cols - 1) as isize,
                            step: (each * m.batch_stride) as isize,
                        };
                        apart(m.buf, Some(reach))
                    })
            }
            KernelBody::Loop(l) => loops(l, parts, 0).is_some_and(|own| {
                l.passes.iter().all(|pass| {
                    let mut dims: Vec<usize> = own.iter().map(|o| o.1).collect();
                    dims.extend(pass.inner.iter().skip(own.len() - l.outer.len()));
                    pass.accesses()
                        .all(|a| apart(a.buf, Reach::of(l, a, &dims, parts)))
                })
            }),
            KernelBody::Conv(_) | KernelBody::Fetch(_) | KernelBody::Attention(_) => false,
        });
        let temp = |b: &BufferId| p.buffer(*b).kind == BufKind::Temp;
        whole.then(|| Run {
            parts,
            inner: written
                .iter()
                .filter(|b| temp(b) && inside(b))
                .copied()
                .collect(),
        })
    }

    /// Part `part` of kernel `k`.
    fn part(&self, k: &Kernel, part: usize) -> Kernel {
        let mut k = k.clone();
        k.label = format!("{}, part {} of {}", k.label, part + 1, self.parts);
        let whole = |b: &BufferId| !self.inner.contains(b);
        match &mut k.body {
            KernelBody::Gemm(g) => {
                g.batch /= self.parts;
                let first = part * g.batch;
                for m in [&mut g.a, &mut g.b, &mut g.c] {
                    if whole(&m.buf) {
                        m.offset += first * m.batch_stride;
                    }
                }
            }
            KernelBody::Loop(l) => {
                let own = loops(l, self.parts, part).expect("the loops can be split");
                let inner = l.passes.iter_mut().flat_map(|pass| &mut pass.inner);
                for (n, o) in l.outer.iter_mut().chain(inner).zip(&own) {
                    *n = o.1;
                }
                for a in l.passes.iter_mut().flat_map(|pass| pass.accesses_mut()) {
                    if whole(&a.buf) {
                        a.offset += shift(a, &own);
                    }
                }
            }
            KernelBody::Conv(_) | KernelBody::Fetch(_) | KernelBody::Attention(_) => {
                unreachable!("neither is split")
            }
        }
        k
    }
}

/// The elements of a buffer that the first part of a kernel may reach and
/// how much further on those of the next part are.
struct Reach {
    first: isize,
    last: isize,
    step: isize,
}

impl Reach {
    /// What `a` in a pass of `l` reaches in loops over `dims`. `None` if an
    /// index that is read says so, or if the parts are not equally far
    /// apart.
    fn of(l: &LoopNest, a: &Access, dims: &[usize], parts: usize) -> Option<Reach> {
        if a.index.is_some() {
            return None;
        }
        let at = |part: usize| shift(a, &loops(l, parts, part).expect("the loops can be split"));
        let step = at(1);
        if (0..parts).any(|part| at(part) != part as isize * step) {
            return None;
        }
        let far = |n: usize, s: isize| (n as isize - 1) * s;
        let ends = dims.iter().zip(&a.strides).map(|(&n, &s)| far(n, s));
        let (low, high) = ends.fold((0, 0), |(l, h), e| (l + e.min(0), h + e.max(0)));
        Some(Reach {
            first: a.offset + low,
            last: a.offset + high,
            step,
        })
    }
}

/// The loops of `l` that its parts may divide: the outer ones, and the inner
/// ones too if it has one pass that only computes elements. Such a kernel
/// runs one thread per element over all of them.
fn extents(l: &LoopNest) -> Vec<usize> {
    match &l.passes[..] {
        [pass] if pass.reductions.is_empty() && pass.limit.is_none() => {
            [&l.outer[..], &pass.inner[..]].concat()
        }
        _ => l.outer.clone(),
    }
}

/// The first iteration and the number of iterations of each of the
/// [`extents`] of `l` that part `part` of `parts` runs. `None` if the first
/// loops do not divide into so many or a kernel needs to know where it is in
/// them.
fn loops(l: &LoopNest, parts: usize, part: usize) -> Option<Vec<(usize, usize)>> {
    if !l.parallel || l.ordered > 0 {
        return None;
    }
    let all = extents(l);
    let mut own: Vec<(usize, usize)> = all.iter().map(|&n| (0, n)).collect();
    let (mut left, mut index) = (parts, part);
    for (k, &n) in all.iter().enumerate() {
        if left == 1 {
            break;
        }
        let knows = l
            .passes
            .iter()
            .flat_map(|pass| &pass.insts)
            .any(|(_, i)| match i {
                Inst::Index(at) => *at == k,
                Inst::Random { strides, .. } => strides[k] != 0,
                _ => false,
            });
        let here = if left.is_multiple_of(n) { n } else { left };
        // The CUDA backend picks the order of a sum by the last loop.
        let sums = k + 1 == l.outer.len() && l.passes.iter().any(|p| !p.reductions.is_empty());
        if !n.is_multiple_of(here) || (n > 1 && knows) || (here > 1 && sums) {
            return None;
        }
        left /= here;
        own[k] = (index / left * (n / here), n / here);
        index %= left;
    }
    (left == 1).then_some(own)
}

/// How far the first iteration of the loops `own` moves access `a`.
fn shift(a: &Access, own: &[(usize, usize)]) -> isize {
    let each = own.iter().zip(&a.strides);
    each.map(|((first, _), s)| *first as isize * s).sum()
}

/// The matrices of `g` with their rows and columns as stored.
fn matrices(g: &Gemm) -> [(&crate::Matrix, [usize; 2]); 3] {
    let way = |t: bool, [r, c]: [usize; 2]| if t { [c, r] } else { [r, c] };
    [
        (&g.a, way(g.ta, [g.m, g.k])),
        (&g.b, way(g.tb, [g.k, g.n])),
        (&g.c, [g.m, g.n]),
    ]
}

/// The nodes whose values may be held in parts only: those between the
/// matmuls of batches of matrices and the matmuls by one matrix around
/// them. None if no such value takes more than [`PART`] bytes.
pub fn in_parts(g: &Graph) -> Vec<bool> {
    let matmul = |i: usize| matches!(g.nodes[i].op, Op::MatMul { .. } | Op::MatMulAdd { .. });
    let batched = |i: usize| matmul(i) && g.ty(g.nodes[i].args[1]).shape.len() > 2;
    let ends = |i: usize| (matmul(i) && !batched(i)) || g.nodes[i].op.leaf().is_some();
    let mut inside: Vec<bool> = (0..g.nodes.len()).map(batched).collect();
    if !(0..g.nodes.len()).any(|i| inside[i] && g.nodes[i].ty.bytes() > PART) {
        return vec![false; g.nodes.len()];
    }
    loop {
        let before = inside.clone();
        for i in 0..g.nodes.len() {
            let args = &g.nodes[i].args;
            inside[i] |= !ends(i) && args.iter().any(|a| inside[a.index()]);
        }
        for i in (0..g.nodes.len()).rev().filter(|&i| !ends(i)) {
            for a in g.nodes[i].args.iter().map(|a| a.index()) {
                inside[a] |= inside[i] && !ends(a);
            }
        }
        if inside == before {
            return inside;
        }
    }
}

/// The nodes of the backward pass whose value [`split`] never holds in parts,
/// as a kernel between those that make and read it does not run in parts. It
/// lies between them in every plan of the step `g`.
pub fn never_in_parts(g: &Graph, target: Target) -> Vec<bool> {
    let mut never = vec![false; g.nodes.len()];
    let mut may = never.clone();
    let Ok(mut p) = schedule_for(g, target) else {
        return never;
    };
    // The planner tries both orders: as scheduled, and with kernels that move
    // together first. A value may run in parts in only one of them.
    for together in [false, true] {
        if together && !gather(&mut p) {
            break;
        }
        let (lives, large) = large(&p);
        for (b, parts) in large {
            let made = lives[b].map(|(first, _)| &p.kernels[first]);
            let made = made.filter(|k| k.origin.phase == Phase::Backward);
            if let Some(n) = made.and_then(|k| k.nodes.last()) {
                never[n.index()] |= !parts;
                may[n.index()] |= parts;
            }
        }
    }
    never.iter_mut().zip(may).for_each(|(n, may)| *n &= !may);
    never
}

/// The nodes to compute again in the backward pass so that it need not keep
/// scores of attention that take more than [`PART`] bytes: each softmax of
/// such scores that it reads, and the nodes that compute the scores from
/// smaller values.
pub fn scores(g: &Graph) -> Vec<bool> {
    let forward = |i: usize| g.nodes[i].origin.phase == Phase::Forward;
    let size = |i: usize| g.nodes[i].ty.elems();
    let mut later = vec![false; g.nodes.len()];
    for n in g.nodes.iter().rev() {
        let i = |a: &frugl_ir::NodeId| a.index();
        if n.origin.phase != Phase::Forward {
            n.args.iter().for_each(|a| later[i(a)] = true);
        }
    }
    for i in (0..g.nodes.len())
        .rev()
        .filter(|&i| is_view(&g.nodes[i].op))
    {
        let of = g.nodes[i].args[0].index();
        later[of] |= later[i];
    }
    let mut marked = vec![false; g.nodes.len()];
    for i in (0..g.nodes.len()).rev() {
        let n = &g.nodes[i];
        let start = n.op == Op::Softmax && forward(i) && later[i] && n.ty.bytes() > PART;
        if start && n.ty.shape.len() > 2 {
            marked[i] = true;
        }
        if !marked[i] || matches!(n.op, Op::MatMul { .. }) {
            continue;
        }
        for a in n.args.iter().map(|a| a.index()) {
            marked[a] |= forward(a) && size(a) >= size(i) && g.nodes[a].op.leaf().is_none();
        }
    }
    marked
}
