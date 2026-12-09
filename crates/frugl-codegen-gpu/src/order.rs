//! Ordering of the GPU kernels of a step by dependency, so that fewer of
//! them wait for the kernels before them.
//!
//! A kernel waits for the kernels before it if it touches memory that one of
//! them writes, or writes memory that one of them reads, back to the last
//! kernel that waited (see `metal::barriers`). In the order the scheduler
//! gives, kernels that do not depend on each other often alternate with
//! ones that do, as the projections of a layer's queries, keys and values
//! alternate with their rotations, and nearly every kernel waits. So each
//! run of kernels that the GPU runs in a row is sorted by level: the level
//! of a kernel is one more than the highest level of the kernels before it
//! that it depends on, or 0. Kernels of a level do not depend on each
//! other, so at most the first kernel of each level waits. Within a level,
//! elementwise kernels over the same loops are put next to each other, so
//! that `merge.rs` can merge them. Each kernel still runs after every
//! kernel it depends on, and computes the same bits.

use crate::merge::elementwise;
use frugl_sched::{BufferId, Kernel, KernelProgram};

/// The arena bytes that a kernel reads and writes.
pub(crate) struct Touch {
    reads: Vec<(u64, u64)>,
    writes: Vec<(u64, u64)>,
}

impl Touch {
    pub(crate) fn of(p: &KernelProgram, addr: &[u64], k: &Kernel) -> Touch {
        let range = |b: BufferId| (addr[b.index()], addr[b.index()] + p.buffer(b).bytes());
        Touch {
            reads: k.reads().into_iter().map(range).collect(),
            writes: k.writes().into_iter().map(range).collect(),
        }
    }

    /// True if a kernel that touches `self` must run after one that
    /// touches `before`: it reads or writes bytes that `before` writes, or
    /// writes bytes that `before` reads.
    pub(crate) fn after(&self, before: &Touch) -> bool {
        let hits = |a: &[(u64, u64)], b: &[(u64, u64)]| {
            a.iter()
                .any(|&(alo, ahi)| b.iter().any(|&(blo, bhi)| alo < bhi && blo < ahi))
        };
        hits(&before.writes, &self.reads)
            || hits(&before.writes, &self.writes)
            || hits(&before.reads, &self.writes)
    }
}

/// `p` with each run of kernels where `gpu` is true sorted by level.
pub fn order(p: &KernelProgram, addr: &[u64], gpu: &[bool]) -> KernelProgram {
    let mut kernels = Vec::with_capacity(p.kernels.len());
    let mut i = 0;
    while i < p.kernels.len() {
        if !gpu[i] {
            kernels.push(p.kernels[i].clone());
            i += 1;
            continue;
        }
        let end = (i..p.kernels.len())
            .find(|&j| !gpu[j])
            .unwrap_or(p.kernels.len());
        let run = &p.kernels[i..end];
        let touch: Vec<_> = run.iter().map(|k| Touch::of(p, addr, k)).collect();
        let mut level = vec![0; run.len()];
        for b in 0..run.len() {
            level[b] = (0..b)
                .filter(|&a| touch[b].after(&touch[a]))
                .map(|a| level[a] + 1)
                .max()
                .unwrap_or(0);
        }
        // The first kernel of the same level over the same loops, if
        // elementwise, else the kernel itself.
        let ext: Vec<_> = run
            .iter()
            .map(|k| elementwise(p, addr, k).map(|(ext, _)| ext))
            .collect();
        let group: Vec<usize> = (0..run.len())
            .map(|b| {
                (0..b)
                    .find(|&a| level[a] == level[b] && ext[b].is_some() && ext[a] == ext[b])
                    .unwrap_or(b)
            })
            .collect();
        let mut sorted: Vec<usize> = (0..run.len()).collect();
        sorted.sort_by_key(|&b| (level[b], group[b], b));
        kernels.extend(sorted.into_iter().map(|b| run[b].clone()));
        i = end;
    }
    KernelProgram {
        kernels,
        ..p.clone()
    }
}
