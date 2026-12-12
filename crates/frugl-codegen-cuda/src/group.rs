//! Grouping of small kernels that follow each other into one kernel that
//! one block runs, so that a step launches fewer kernels. The Metal backend
//! groups the same way.
//!
//! When a model decodes one token at a time, most kernels between its
//! matrix-vector products touch a few hundred elements: a residual add,
//! the sum of squares of a norm, its reciprocal square root and the scaling
//! by it. Each is a launch that takes longer than its work. They can
//! instead be the passes of one kernel with one outer iteration, whose
//! threads run them in order and wait for each other between passes, so
//! that each pass sees what the passes before it stored. A kernel's outer
//! loops become inner loops of each of its passes. That keeps what it
//! computes if it has one outer iteration, or if its outer iterations are
//! independent, as a parallel kernel's are, and it has no reductions, whose
//! results would then span iterations. A kernel without reductions joins
//! only if it has at most [`SMALL`] iterations.
//!
//! A kernel joins the last group before it that it can join, which need
//! not be the kernel just before it: it may run before the kernels in
//! between if it touches nothing that they write and writes nothing that
//! they read. So the two halves of a layer's rotated keys are one kernel,
//! though the write of the first half into the cache comes between. A
//! kernel that checks a runtime index stays as it is, and no kernel that
//! writes params or state moves to before it, so a step still stops
//! writing them after a bad index. A group runs only as a row kernel (see
//! [`launch`]), and with the threads of each row kernel with reductions in
//! it, so that reductions add in the same order and every element gets the
//! same bits.

use crate::merge::renumber;
use crate::{BLOCK, Launch, gemv, kernel, launch};
use frugl_sched::{BufferId, Kernel, KernelBody, KernelProgram, LoopNest, Pass};

/// Most iterations of a kernel without reductions in a group. One block
/// runs them in a few rounds, in less time than a launch.
const SMALL: usize = 8 * BLOCK;

/// How many kernels back a kernel looks for the kernel it runs after.
const BACK: usize = 16;

/// The arena bytes that a kernel reads and writes.
struct Touch {
    reads: Vec<(u64, u64)>,
    writes: Vec<(u64, u64)>,
}

impl Touch {
    fn of(p: &KernelProgram, addr: &[u64], k: &Kernel) -> Touch {
        let range = |b: BufferId| (addr[b.index()], addr[b.index()] + p.buffer(b).bytes());
        Touch {
            reads: k.reads().into_iter().map(range).collect(),
            writes: k.writes().into_iter().map(range).collect(),
        }
    }

    /// True if a kernel that touches `self` must run after one that
    /// touches `before`: it reads or writes bytes that `before` writes, or
    /// writes bytes that `before` reads.
    fn after(&self, before: &Touch) -> bool {
        let hits = |a: &[(u64, u64)], b: &[(u64, u64)]| {
            a.iter()
                .any(|&(alo, ahi)| b.iter().any(|&(blo, bhi)| alo < bhi && blo < ahi))
        };
        hits(&before.writes, &self.reads)
            || hits(&before.writes, &self.writes)
            || hits(&before.reads, &self.writes)
    }
}

/// A kernel of the grouped program.
struct Out<'k> {
    /// The kernel as it was, while it is a group of one.
    kernel: &'k Kernel,
    touch: Touch,
    /// True for a GEMM that the host starts in cuBLAS, which nothing moves
    /// to before.
    host: bool,
    /// True for a kernel that checks a runtime index.
    indexed: bool,
    /// The kernel as a group, with the threads its reductions need, if
    /// kernels can join it.
    group: Option<(Kernel, Option<usize>)>,
    /// How many kernels the group holds.
    count: usize,
}

/// `p` with each run of kernels that can be grouped as one kernel.
pub fn group(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    let mut out: Vec<Out> = Vec::new();
    for k in &p.kernels {
        let touch = Touch::of(p, addr, k);
        let part = single(p, addr, k);
        let persistent = (k.writes().iter()).any(|&b| p.buffer(b).kind.is_persistent());
        // The group that `k` joins: the last one that it can, unless `k`
        // has to stay behind a kernel after that group.
        let mut joined = None;
        for (i, o) in out.iter().enumerate().rev().take(BACK) {
            if o.host || part.is_none() {
                break;
            }
            let both = (o.group.as_ref()).and_then(|g| join(p, addr, g, part.as_ref().unwrap()));
            if let Some(both) = both {
                joined = Some((i, both));
                break;
            }
            if touch.after(&o.touch) || (o.indexed && persistent) {
                break;
            }
        }
        if let Some((i, both)) = joined {
            let o = &mut out[i];
            o.touch = Touch::of(p, addr, &both.0);
            o.group = Some(both);
            o.count += 1;
            continue;
        }
        let (host, indexed) = match &k.body {
            KernelBody::Loop(l) => (false, kernel::indexed(l)),
            KernelBody::Gemm(g) => (!gemv::fits(g), false),
        };
        out.push(Out {
            kernel: k,
            touch,
            host,
            indexed,
            group: part,
            count: 1,
        });
    }
    let kernels = out.into_iter().map(|o| match (o.count, o.group) {
        (1, _) => o.kernel.clone(),
        (_, Some((k, _))) => k,
        (_, None) => unreachable!("a group of kernels is joined"),
    });
    KernelProgram {
        kernels: kernels.collect(),
        ..p.clone()
    }
}

/// `k` as a kernel with one outer iteration, and the threads of its block
/// if it has reductions, if it can join a group.
fn single(p: &KernelProgram, addr: &[u64], k: &Kernel) -> Option<(Kernel, Option<usize>)> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    if kernel::indexed(l) {
        return None;
    }
    let rows: usize = l.outer.iter().product();
    let reduces = l.passes.iter().any(|pass| !pass.reductions.is_empty());
    let widest = l
        .passes
        .iter()
        .map(|pass| pass.inner.iter().product())
        .max();
    let threads = match launch(p, addr, l) {
        Launch::Rows { threads } if reduces && rows == 1 => Some(threads),
        Launch::Elementwise | Launch::Rows { .. } | Launch::Threads
            if !reduces && (l.parallel || rows == 1) && rows * widest.unwrap_or(1) <= SMALL =>
        {
            None
        }
        _ => return None,
    };
    let passes = l.passes.iter().map(|pass| Pass {
        inner: [&l.outer[..], &pass.inner[..]].concat(),
        ..pass.clone()
    });
    let body = LoopNest {
        outer: Vec::new(),
        parallel: true,
        regs: l.regs.clone(),
        passes: passes.collect(),
    };
    let k = Kernel {
        body: KernelBody::Loop(body),
        ..k.clone()
    };
    Some((k, threads))
}

/// Group `g` followed by `part`, if they run as one row kernel with the
/// threads both need.
fn join(
    p: &KernelProgram,
    addr: &[u64],
    (g, gt): &(Kernel, Option<usize>),
    (part, pt): &(Kernel, Option<usize>),
) -> Option<(Kernel, Option<usize>)> {
    let (KernelBody::Loop(gl), KernelBody::Loop(pl)) = (&g.body, &part.body) else {
        unreachable!("groups are loop kernels")
    };
    let mut l = gl.clone();
    let base = l.regs.len() as u32;
    l.passes
        .extend(pl.passes.iter().map(|pass| renumber(pass, base)));
    l.regs.extend(&pl.regs);
    let Launch::Rows { threads } = launch(p, addr, &l) else {
        return None;
    };
    if [gt, pt].into_iter().flatten().any(|&t| t != threads) {
        return None;
    }
    let k = Kernel {
        body: KernelBody::Loop(l),
        nodes: [&g.nodes[..], &part.nodes[..]].concat(),
        label: format!("{} + {}", g.label, part.label),
        origin: g.origin.clone(),
    };
    Some((k, gt.or(*pt)))
}
