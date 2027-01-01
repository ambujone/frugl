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
use std::sync::Arc;

/// The most bytes of a buffer between the kernels of an attention that is
/// not split. A launch takes a few microseconds, and a kernel takes far
/// longer to read this much.
pub const PART: u64 = 1 << 24;

/// The most parts of an attention.
const PARTS: usize = 64;

/// The most kernels that a program has once it runs in parts. The step of an 8B
/// model on a text of 65,536 tokens would have more, and planning and compiling
/// take as long as there are kernels. So such a step gets fewer and larger parts.
const KERNELS: usize = 1 << 19;

/// Runs the kernels between which a buffer of more than [`PART`] bytes
/// lives in parts, if each of them can do that, or of more than twice that and so
/// on until the program has at most [`KERNELS`]. `p` is the program of `g`.
/// Only a training step needs that. It takes far more memory than the
/// programs that evaluate and sample in the same arena. Values that live
/// longer than the run stay for all of its parts, so the program can also
/// take more memory. Returns whether anything runs in parts.
pub fn split(p: &mut KernelProgram, g: &Graph) -> bool {
    if !g.nodes.iter().any(|n| n.origin.phase == Phase::Backward) {
        return false;
    }
    let mut most = PART;
    let runs = loop {
        let runs = runs(p, most);
        let more = |r: &(usize, usize, Run)| (r.1 - r.0 + 1) * (r.2.parts - 1);
        let all = p.kernels.len() + runs.iter().map(more).sum::<usize>();
        if all <= KERNELS || runs.is_empty() {
            break runs;
        }
        most *= 2;
    };
    let mut kernels = Vec::with_capacity(p.kernels.len());
    let mut at = 0;
    for (first, last, run) in runs {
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
            kernels.extend(own.into_iter().map(Arc::new));
        }
        at = last + 1;
    }
    kernels.extend_from_slice(&p.kernels[at..]);
    p.kernels = kernels;
    at > 0
}

/// The runs of kernels to split so that a buffer between them takes at most
/// `most` bytes, in order, without overlaps: the first and the last kernel of each
/// and its parts.
fn runs(p: &KernelProgram, most: u64) -> Vec<(usize, usize, Run)> {
    let (lives, large) = large(p, most);
    let splits = |run| Between::of(p, &lives, run).ways().next().is_some();
    // The large buffers by their first kernel. One of them is the largest in each
    // run, as one of them gave the run.
    let mut sizes: Vec<(usize, usize, u64)> = (large.iter())
        .filter_map(|&(b, _)| lives[b].map(|(first, last)| (first, last, p.buffers[b].bytes())))
        .collect();
    sizes.sort_unstable();
    let largest = |(first, last): (usize, usize)| {
        let from = sizes.partition_point(|s| s.0 < first);
        let inside = sizes[from..].iter().take_while(|s| s.0 <= last);
        let inside = inside.filter(|s| s.1 <= last);
        inside.map(|s| s.2).max().unwrap_or(0)
    };
    let all = large.into_iter().filter(|(_, parts)| *parts);
    let mut all: Vec<(usize, usize)> = all.filter_map(|(b, _)| lives[b]).collect();
    all.sort_unstable();
    all.dedup();
    // Of two that overlap and do not split together, the one with the larger
    // buffer.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for next in all {
        match runs.last_mut().filter(|run| next.0 <= run.1) {
            Some(run) => {
                let both = (run.0, run.1.max(next.1));
                if both == *run || splits(both) {
                    *run = both;
                } else if largest(next) > largest(*run) {
                    *run = next;
                }
            }
            None => runs.push(next),
        }
    }
    let parts = runs.into_iter().filter_map(|(first, last)| {
        let least = largest((first, last)).div_ceil(most) as usize;
        let between = Between::of(p, &lives, (first, last));
        let mut few = None;
        let enough = between.ways().find(|&parts| {
            few = Some(parts);
            parts >= least
        });
        let run = Run {
            parts: enough.or(few)?,
            inner: between.inner(),
        };
        Some((first, last, run))
    });
    parts.collect()
}

/// The first and the last kernel that reads or writes each buffer. `None` for
/// an output.
type Lives = Vec<Option<(usize, usize)>>;

/// The temps of more than `most` bytes and whether the kernels between
/// which each lives can run in parts.
fn large(p: &KernelProgram, most: u64) -> (Lives, Vec<(usize, bool)>) {
    let mut lives: Lives = vec![None; p.buffers.len()];
    for (i, k) in p.kernels.iter().enumerate() {
        let mut touch = |b: BufferId| {
            let live = &mut lives[b.index()];
            *live = Some((live.map_or(i, |l| l.0), i));
        };
        k.each_read(&mut touch);
        k.each_write(touch);
    }
    p.outputs.iter().for_each(|(_, b)| lives[b.index()] = None);
    // The first kernel from each one on that surely has no parts.
    let mut stop = vec![p.kernels.len(); p.kernels.len() + 1];
    for (i, k) in p.kernels.iter().enumerate().rev() {
        let one = match &k.body {
            KernelBody::Gemm(g) => g.batch == 1,
            KernelBody::Loop(l) => !l.parallel,
            KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => true,
        };
        // An update writes its param in place, which its parts would not.
        let one = one || k.origin.phase == Phase::Update;
        stop[i] = if one { i } else { stop[i + 1] };
    }
    let parts = |(first, last): (usize, usize)| {
        stop[first] > last
            && Between::of(p, &lives, (first, last))
                .ways()
                .next()
                .is_some()
    };
    let large = (0..p.buffers.len())
        .filter(|&b| p.buffers[b].kind == BufKind::Temp && p.buffers[b].bytes() > most)
        .filter_map(|b| Some((b, parts(lives[b]?))))
        .collect();
    (lives, large)
}

/// The kernels between which a buffer lives.
struct Between<'p> {
    p: &'p KernelProgram,
    lives: &'p Lives,
    first: usize,
    last: usize,
    /// The buffers that one of them writes. A part of them all has to write
    /// and read the same part of each. A buffer that one of them stores for
    /// later kernels only has no such parts.
    written: Vec<BufferId>,
    /// The number of parts divides this. `None` if one of them has no parts.
    most: Option<usize>,
}

impl<'p> Between<'p> {
    fn of(p: &'p KernelProgram, lives: &'p Lives, (first, last): (usize, usize)) -> Between<'p> {
        let kernels = &p.kernels[first..=last];
        let mut all = Between {
            p,
            lives,
            first,
            last,
            written: Vec::new(),
            most: (kernels.iter()).try_fold(0, |n, k| Some(gcd(n, iterations(k)?))),
        };
        if all.most.is_none_or(|n| n == 1) {
            return all;
        }
        // How many of the kernels write each buffer.
        let mut written: Vec<BufferId> = kernels.iter().flat_map(|k| k.writes()).collect();
        let mut read: Vec<BufferId> = kernels.iter().flat_map(|k| k.reads()).collect();
        written.sort_unstable();
        read.sort_unstable();
        // What one kernel stores only for those after the run may lie anywhere,
        // as its parts store the same elements in the same order.
        all.written = (written.chunk_by(|a, b| a == b))
            .filter(|of| of.len() > 1 || all.inside(of[0]) || read.binary_search(&of[0]).is_ok())
            .map(|of| of[0])
            .collect();
        all
    }

    /// Whether nothing else reads or writes `b`.
    fn inside(&self, b: BufferId) -> bool {
        self.lives[b.index()].is_some_and(|l| l.0 >= self.first && l.1 <= self.last)
    }

    /// The buffers that nothing else reads or writes.
    fn inner(&self) -> Vec<BufferId> {
        let temp = |b: &BufferId| self.p.buffer(*b).kind == BufKind::Temp;
        let inner = self.written.iter().copied();
        inner.filter(|b| temp(b) && self.inside(*b)).collect()
    }

    /// The numbers of parts that the kernels can run in, the smallest first.
    fn ways(&self) -> impl Iterator<Item = usize> {
        let divides = |parts: &usize| self.most.is_some_and(|n| n.is_multiple_of(*parts));
        (2..=PARTS)
            .filter(divides)
            .filter(|&parts| self.runs_in(parts))
    }

    /// Whether the same part of all of the kernels writes and reads the same
    /// part of each buffer that one of them writes.
    fn runs_in(&self, parts: usize) -> bool {
        let apart = |b: BufferId, reach: Option<Reach>| {
            self.written.binary_search(&b).is_err()
                || reach.is_some_and(|r| {
                    let elems = self.p.buffer(b).elems;
                    let part = (elems / parts) as isize;
                    elems.is_multiple_of(parts) && r.first >= 0 && r.last < part && r.step == part
                })
        };
        let kernels = &self.p.kernels[self.first..=self.last];
        kernels.iter().all(|k| match &k.body {
            KernelBody::Gemm(g) => {
                // A part of one matrix may be rounded to f16 where the
                // whole batch is not.
                g.batch / parts > 1
                    && g.pick.is_none()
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
            KernelBody::Loop(l) => digits(l, parts).is_some_and(|own| {
                l.passes.iter().all(|pass| {
                    let mut dims: Vec<usize> = own.iter().map(|d| d.own).collect();
                    dims.extend(pass.inner.iter().skip(own.len() - l.outer.len()));
                    pass.accesses()
                        .all(|a| apart(a.buf, Reach::of(a, &own, &dims)))
                })
            }),
            KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => false,
        })
    }
}

/// How many iterations the parts of `k` share. `None` if it has no parts.
fn iterations(k: &Kernel) -> Option<usize> {
    match &k.body {
        KernelBody::Gemm(g) => Some(g.batch),
        KernelBody::Loop(l) => Some(extents(l).iter().product()),
        KernelBody::Conv(_)
        | KernelBody::Fetch(_)
        | KernelBody::Attention(_)
        | KernelBody::Masked(_) => None,
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Kernels that run in parts.
struct Run {
    parts: usize,
    /// The buffers that nothing else reads or writes. Each holds one part.
    inner: Vec<BufferId>,
}

impl Run {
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
            KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => {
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
    /// What `a` reaches in the first part of the loops `own` divides, which
    /// run over `dims` there. `None` if an index that is read says so, or if
    /// the parts are not equally far apart.
    fn of(a: &Access, own: &[Digit], dims: &[usize]) -> Option<Reach> {
        if a.index.is_some() {
            return None;
        }
        // The next part of the last loop that is divided is the next part.
        let far = |(d, s): (&Digit, &isize)| d.own as isize * s;
        let divided = own.iter().zip(&a.strides).filter(|(d, _)| d.parts > 1);
        let step = divided.clone().next_back().map_or(0, far);
        if (divided.clone()).any(|x| far(x) != x.0.after as isize * step) {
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

/// How the parts of a kernel divide one of its [`extents`]. The number of a
/// part has a digit for each of them, the first one the highest.
struct Digit {
    /// Into how many parts the loop is divided.
    parts: usize,
    /// The parts that the loops after it make.
    after: usize,
    /// The iterations that each part runs.
    own: usize,
}

/// How each of the [`extents`] of `l` is divided into `parts` parts in all.
/// `None` if the first loops do not divide into so many or a kernel needs to
/// know where it is in them.
fn digits(l: &LoopNest, parts: usize) -> Option<Vec<Digit>> {
    if !l.parallel || l.ordered > 0 {
        return None;
    }
    let mut left = parts;
    let mut own = Vec::with_capacity(l.outer.len());
    for (k, &n) in extents(l).iter().enumerate() {
        if left == 1 {
            own.push(Digit {
                parts: 1,
                after: 1,
                own: n,
            });
            continue;
        }
        let knows = || {
            let mut insts = l.passes.iter().flat_map(|pass| &pass.insts);
            insts.any(|(_, i)| match i {
                Inst::Index(at) => *at == k,
                Inst::Random { strides, .. } => strides[k] != 0,
                _ => false,
            })
        };
        let here = if left.is_multiple_of(n) { n } else { left };
        // The CUDA backend picks the order of a sum by the last loop.
        let sums = k + 1 == l.outer.len() && l.passes.iter().any(|p| !p.reductions.is_empty());
        if !n.is_multiple_of(here) || (here > 1 && sums) || (n > 1 && knows()) {
            return None;
        }
        left /= here;
        own.push(Digit {
            parts: here,
            after: left,
            own: n / here,
        });
    }
    (left == 1).then_some(own)
}

/// The first iteration and the number of iterations of each of the
/// [`extents`] of `l` that part `part` of `parts` runs, as [`digits`] divides
/// them.
fn loops(l: &LoopNest, parts: usize, part: usize) -> Option<Vec<(usize, usize)>> {
    let own = digits(l, parts)?;
    let first = |d: &Digit| part / d.after % d.parts * d.own;
    Some(own.iter().map(|d| (first(d), d.own)).collect())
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
        let (lives, large) = large(&p, PART);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A limit that is twice as high gives half of the parts, which is how a step
    /// with too many kernels gets fewer of them.
    #[test]
    fn a_higher_limit_gives_fewer_parts() {
        let src = "input q: f32[1,16,2048,8]\n%q = input(q) : f32[1,16,2048,8]\n\
                   %s = matmul(%q, %q, tb) : f32[1,16,2048,2048]\n\
                   %y = matmul(%s, %q) : f32[1,16,2048,8]\noutput y = %y\n";
        let g = frugl_ir::text::parse(src).unwrap();
        let p = crate::schedule_for(&g, Target::Cuda).unwrap();
        let parts = |most| runs(&p, most).iter().map(|r| r.2.parts).collect::<Vec<_>>();
        assert_eq!(
            [1, 2, 4, 16].map(|n| parts(n * PART)),
            [vec![8], vec![8], vec![4], vec![]]
        );
    }

    /// Every nest of up to 3 loops of 1 to 4 iterations in up to 16 parts:
    /// the parts run each iteration once, and [`Reach::of`] finds exactly the
    /// accesses whose parts are equally far apart.
    #[test]
    fn parts_run_each_iteration_once() {
        let (mut split, mut equal, mut other) = (0, 0, 0);
        for outer in (0..64).map(|i| [i / 16 + 1, i / 4 % 4 + 1, i % 4 + 1]) {
            let l = LoopNest {
                outer: outer.to_vec(),
                parallel: true,
                ordered: 0,
                regs: Vec::new(),
                passes: Vec::new(),
            };
            for parts in 2..=16 {
                let Some(own) = digits(&l, parts) else {
                    continue;
                };
                split += 1;
                let all: Vec<_> = (0..parts).map(|p| loops(&l, parts, p).unwrap()).collect();
                let mut runs = vec![0; outer.iter().product()];
                for part in &all {
                    let [a, b, c] = [0, 1, 2].map(|k| part[k].0..part[k].0 + part[k].1);
                    for (i, j) in a.flat_map(|i| b.clone().map(move |j| (i, j))) {
                        c.clone()
                            .for_each(|k| runs[(i * outer[1] + j) * outer[2] + k] += 1);
                    }
                }
                assert!(runs.iter().all(|&n| n == 1), "{outer:?} in {parts}");
                let dims: Vec<usize> = own.iter().map(|d| d.own).collect();
                for s in 0..13 * 13 * 13 {
                    let a = Access {
                        buf: BufferId(0),
                        offset: 0,
                        strides: [s / 169, s / 13 % 13, s % 13].map(|s| s - 4).to_vec(),
                        index: None,
                    };
                    let at = |p: usize| shift(&a, &all[p]);
                    let step = (0..parts).all(|p| at(p) == p as isize * at(1));
                    let found = Reach::of(&a, &own, &dims).map(|r| r.step);
                    assert_eq!(found, step.then(|| at(1)), "{outer:?} in {parts}: {a:?}");
                    *if step { &mut equal } else { &mut other } += 1;
                }
            }
        }
        assert!(split > 100 && equal > 1000 && other > 1000);
    }
}
