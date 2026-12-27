//! Kernels over the same values next to each other, for
//! [`Target::Cuda`](crate::Target::Cuda).
//!
//! [`crate::merge`] makes one kernel of consecutive kernels that run one
//! thread per element, which then loads a value that several of them read
//! once. The two halves of a rotary embedding read the same queries, and
//! the gradients of the two factors of a SwiGLU read the same three values,
//! but matmuls lie between them. [`gather`] moves the later kernel up to the
//! earlier one. The kernels between them neither make what it reads nor
//! touch what it stores, so no bit changes.

use crate::{BufKind, BufferId, Kernel, KernelBody, KernelProgram};
use frugl_ir::Phase;
use std::sync::Arc;

/// How many kernels a kernel moves past at most. What it stores then takes
/// memory for so much longer.
const FAR: usize = 16;

/// How many nodes of the graph lie between what a kernel computes and what
/// the kernel that it moves to does, at most. The planner's lower bound
/// counts on it.
pub const REACH: usize = 64;

/// Moves each kernel that runs one thread per element up to the last one
/// before it over the same loops that reads some of the same temps. What it
/// stores then takes memory for longer. Returns whether a kernel moved.
pub fn gather(p: &mut KernelProgram) -> bool {
    let mut kernels: Vec<Placed> = Vec::with_capacity(p.kernels.len());
    let mut moved = false;
    for kernel in std::mem::take(&mut p.kernels) {
        let mut k = Placed {
            uses: Uses::of(&kernel),
            node: kernel.nodes.iter().map(|n| n.index()).max(),
            kernel,
        };
        let temp = |b: &&BufferId| p.buffers[b.index()].kind == BufKind::Temp;
        let mut to = kernels.len();
        if let Some(loops) = &k.uses.loops {
            for (at, before) in kernels.iter().enumerate().rev().take(FAR) {
                // What it stores would stay for the rest of the forward pass.
                let forward = [before, &k].map(|k| k.kernel.origin.phase == Phase::Forward);
                if forward[0] != forward[1] {
                    break;
                }
                if before.uses.loops.as_ref() == Some(loops) {
                    let near = [&before.uses.reads[..], &before.uses.writes[..]].concat();
                    let close = k.node.zip(before.node).is_some_and(|(k, b)| k <= b + REACH);
                    if close && k.uses.reads.iter().filter(temp).any(|b| near.contains(b)) {
                        to = at + 1;
                    }
                    break;
                }
                let (reads, writes) = (&before.uses.reads, &before.uses.writes);
                let made = k.uses.reads.iter().any(|b| writes.contains(b));
                let touched = |b| writes.contains(b) || reads.contains(b);
                if made || k.uses.writes.iter().any(touched) {
                    break;
                }
            }
        }
        if to < kernels.len() {
            k.node = kernels[to - 1].node;
            moved = true;
        }
        kernels.insert(to, k);
    }
    p.kernels = kernels.into_iter().map(|k| k.kernel).collect();
    moved
}

/// A kernel in its new place.
struct Placed {
    kernel: Arc<Kernel>,
    uses: Uses,
    /// The last node that it computes, or that the kernel does which it
    /// moved to.
    node: Option<usize>,
}

/// What a kernel reads and writes.
struct Uses {
    /// The extents of its loops if it may run one thread per element.
    loops: Option<Vec<usize>>,
    reads: Vec<BufferId>,
    writes: Vec<BufferId>,
}

impl Uses {
    fn of(k: &Kernel) -> Uses {
        let loops = match &k.body {
            KernelBody::Loop(l) if k.origin.phase != Phase::Update => match &l.passes[..] {
                [pass] if l.parallel && l.ordered == 0 && pass.reductions.is_empty() => {
                    Some([&l.outer[..], &pass.inner[..]].concat())
                }
                _ => None,
            },
            _ => None,
        };
        Uses {
            loops,
            reads: k.reads(),
            writes: k.writes(),
        }
    }
}
