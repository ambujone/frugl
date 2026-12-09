//! Grouping of small kernels that follow each other into one kernel that
//! one threadgroup runs, so that a step dispatches fewer kernels.
//!
//! When a model decodes one token at a time, most kernels between its
//! matrix-vector products touch a few hundred elements: a residual add,
//! the sum of squares of a norm, its reciprocal square root and the scaling
//! by it. Each is a dispatch that waits for the one before, which takes
//! longer than its work. They can instead be the passes of one kernel with
//! one outer iteration, whose threads run them in order and wait for each
//! other between passes, so that each pass sees what the passes before it
//! stored. A kernel's outer loops become inner loops of each of its
//! passes. That keeps what it computes if it has one outer iteration, or
//! if its outer iterations are independent, as a parallel kernel's are,
//! and it has no reductions, whose results would then span iterations. A
//! kernel without reductions joins only if it has at most [`SMALL`]
//! iterations. A kernel joins only a group that it would wait for, since
//! kernels that do not wait for each other already run at the same time.
//! A group runs only as a row kernel (see `launch`), and with the threads
//! of each row kernel with reductions in it, so that reductions add in the
//! same order and every element gets the same bits.

use crate::merge::renumber;
use crate::order::Touch;
use crate::{GROUP, GemmKernel, Launch, launch};
use frugl_sched::{Kernel, KernelBody, KernelProgram, LoopNest, Pass};

/// Most iterations of a kernel without reductions in a group. One
/// threadgroup runs them in a few rounds, in less time than a dispatch.
const SMALL: usize = 8 * GROUP;

/// `p` with each run of kernels that can be grouped as one kernel.
pub fn group(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    let mut kernels = Vec::new();
    // The kernels of the open group, the group as one kernel and the
    // threads its reductions need.
    let mut open: Vec<&Kernel> = Vec::new();
    let mut joined: Option<(Kernel, Option<usize>)> = None;
    for k in &p.kernels {
        let Some(part) = single(p, addr, k) else {
            close(&mut kernels, &mut open, &mut joined);
            kernels.push(k.clone());
            continue;
        };
        let next = joined
            .as_ref()
            .filter(|(g, _)| Touch::of(p, addr, k).after(&Touch::of(p, addr, g)))
            .and_then(|g| join(p, addr, g, &part));
        if let Some(both) = next {
            joined = Some(both);
        } else {
            close(&mut kernels, &mut open, &mut joined);
            joined = Some(part);
        }
        open.push(k);
    }
    close(&mut kernels, &mut open, &mut joined);
    KernelProgram {
        kernels,
        ..p.clone()
    }
}

/// Ends the open group: a group of one stays the kernel it was.
fn close(
    kernels: &mut Vec<Kernel>,
    open: &mut Vec<&Kernel>,
    joined: &mut Option<(Kernel, Option<usize>)>,
) {
    match (open.len(), joined.take()) {
        (0, _) => {}
        (1, _) => kernels.push(open[0].clone()),
        (_, Some((k, _))) => kernels.push(k),
        (_, None) => unreachable!("a group of kernels is joined"),
    }
    open.clear();
}

/// `k` as a kernel with one outer iteration, and the threads of its row if
/// it has reductions, if it can join a group.
fn single(p: &KernelProgram, addr: &[u64], k: &Kernel) -> Option<(Kernel, Option<usize>)> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let rows: usize = l.outer.iter().product();
    let reduces = l.passes.iter().any(|pass| !pass.reductions.is_empty());
    let widest = l
        .passes
        .iter()
        .map(|pass| pass.inner.iter().product())
        .max();
    let threads = match launch(p, addr, k, GemmKernel::Tiled)? {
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
    let k = Kernel {
        body: KernelBody::Loop(l),
        nodes: [&g.nodes[..], &part.nodes[..]].concat(),
        label: format!("{} + {}", g.label, part.label),
        origin: g.origin.clone(),
    };
    let Some(Launch::Rows { threads }) = launch(p, addr, &k, GemmKernel::Tiled) else {
        return None;
    };
    if [gt, pt].into_iter().flatten().any(|&t| t != threads) {
        return None;
    }
    Some((k, gt.or(*pt)))
}
