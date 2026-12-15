//! Offset assignment for transient buffers.

use crate::live::{Interval, Liveness, aligned, liveness};
use frugl_sched::{Arena, BufferId, KernelProgram, Layout, Target, attentions};

/// A layout and the liveness it was planned from.
#[derive(Clone, PartialEq, Debug)]
pub struct Plan {
    pub layout: Layout,
    pub liveness: Liveness,
}

/// Plans `p`'s memory. Persistent buffers are placed as by
/// [`Layout::no_reuse`]. A buffer that takes over another's memory (see
/// [`Liveness::takes`]) joins it and a chain of them is placed as one
/// buffer live over all their intervals. Transient buffers are taken
/// largest first (ties by first use, then buffer order) and each goes into
/// the smallest gap that fits it among the already placed buffers whose
/// live intervals overlap its own, or after the last of them if no gap
/// fits. Every size is rounded up to [`frugl_sched::ALIGN`], so every
/// offset stays aligned. Transient buffers that nothing accesses are placed
/// at offset 0.
pub fn plan(p: &KernelProgram) -> Plan {
    plan_for(p, Target::Cpu)
}

/// Most bytes of a transient buffer that keeps its memory [`GPU_GAP`]
/// kernels past its last use on a GPU.
pub const GPU_SMALL: u64 = 64 << 10;

/// Kernels past its last use for which a small transient buffer keeps its
/// memory on a GPU.
pub const GPU_GAP: usize = 8;

/// Plans `p`'s memory as [`plan`] does, for `target`. On a GPU, a kernel
/// waits for the kernels before it that touch the same bytes, even when it
/// only reuses memory that one of them is done with, and the GPU then
/// cannot run them at the same time. So there a transient buffer of at
/// most [`GPU_SMALL`] bytes keeps its memory for [`GPU_GAP`] more kernels
/// after its last use. Small buffers are those of a model that decodes one
/// token at a time, whose kernels are short and mostly wait for each other,
/// and the memory this keeps is a few KiB. A GPU may also run an attention
/// as one kernel at the place of its GEMM of the values (see
/// [`frugl_sched::Attention`]), so what its scores and softmax read keeps
/// its memory until then.
pub fn plan_for(p: &KernelProgram, target: Target) -> Plan {
    let liveness = liveness(p);
    let mut layout = Layout::no_reuse(p);
    let root = |mut b: usize| {
        while let Some(a) = liveness.takes[b] {
            b = a.index();
        }
        b
    };
    let mut span: Vec<Option<Interval>> = vec![None; p.buffers.len()];
    for (b, iv) in liveness.live.iter().enumerate() {
        if let Some(iv) = iv {
            let r = &mut span[root(b)];
            *r = Some(match *r {
                None => *iv,
                Some(x) => Interval {
                    first: x.first.min(iv.first),
                    last: x.last.max(iv.last),
                },
            });
        }
    }
    if target == Target::Gpu {
        for a in attentions(p) {
            for b in a.parts().flat_map(|j| p.kernels[j].reads()) {
                if let Some(iv) = &mut span[root(b.index())] {
                    iv.last = iv.last.max(a.values + 1);
                }
            }
        }
        for (b, iv) in span.iter_mut().enumerate() {
            if let Some(iv) = iv
                && aligned(p.buffers[b].bytes()) <= GPU_SMALL
            {
                iv.last += GPU_GAP;
            }
        }
    }
    let mut order: Vec<(u64, Interval, BufferId)> = p
        .buffers
        .iter()
        .zip(&span)
        .enumerate()
        .filter_map(|(i, (b, iv))| iv.map(|iv| (aligned(b.bytes()), iv, BufferId(i as u32))))
        .collect();
    order.sort_by_key(|&(size, iv, b)| (std::cmp::Reverse(size), iv.first, b));

    let mut top = 0;
    for (b, buf) in p.buffers.iter().enumerate() {
        if !buf.kind.is_persistent() {
            layout.place[b] = (Arena::Transient, 0);
            top = top.max(aligned(buf.bytes()));
        }
    }
    // (offset, end, live interval) of each placed buffer, by offset and end.
    let mut placed: Vec<(u64, u64, Interval)> = Vec::with_capacity(order.len());
    for (size, iv, b) in order {
        let (mut best, mut best_gap, mut prev) = (None, u64::MAX, 0);
        for &(off, end, _) in placed.iter().filter(|x| x.2.overlaps(iv)) {
            if off >= prev + size && off - prev < best_gap {
                (best, best_gap) = (Some(prev), off - prev);
            }
            prev = prev.max(end);
        }
        let off = best.unwrap_or(prev);
        layout.place[b.index()] = (Arena::Transient, off);
        let at = placed.partition_point(|x| (x.0, x.1) <= (off, off + size));
        placed.insert(at, (off, off + size, iv));
        top = top.max(off + size);
    }
    for b in 0..p.buffers.len() {
        let r = root(b);
        if r != b {
            layout.place[b] = layout.place[r];
        }
    }
    layout.transient_bytes = top;
    Plan { layout, liveness }
}
