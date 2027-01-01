//! Offset assignment for transient buffers.

use crate::live::{Interval, Liveness, liveness};
use frugl_sched::{Arena, BufferId, KernelProgram, Layout, Target};
use std::collections::BTreeMap;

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
/// and the memory this keeps is a few KiB.
///
/// A chip has little memory and no wide loads, so there a size is rounded up
/// to 4 bytes only.
pub fn plan_for(p: &KernelProgram, target: Target) -> Plan {
    let buffers = Unplaced::of(p, target);
    Plan {
        layout: buffers.layout(p),
        liveness: buffers.liveness,
    }
}

/// The buffers of a program before each has its offset.
pub(crate) struct Unplaced {
    pub(crate) liveness: Liveness,
    /// The size, the time and the buffer of each chain, in the order in which
    /// they are placed.
    order: Vec<(u64, Interval, BufferId)>,
    /// Bytes for the largest transient buffer, which one that nothing accesses
    /// takes too.
    largest: u64,
}

impl Unplaced {
    pub(crate) fn of(p: &KernelProgram, target: Target) -> Unplaced {
        let aligned = |n: u64| n.next_multiple_of(target.align());
        let liveness = liveness(p);
        let mut span: Vec<Option<Interval>> = vec![None; p.buffers.len()];
        for (b, iv) in liveness.live.iter().enumerate() {
            if let Some(iv) = iv {
                let r = &mut span[root(&liveness, b)];
                *r = Some(match *r {
                    None => *iv,
                    Some(x) => Interval {
                        first: x.first.min(iv.first),
                        last: x.last.max(iv.last),
                    },
                });
            }
        }
        if target.gpu() && target != Target::Chip {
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
        let on_gpu = |i: usize| !p.host.contains(&BufferId(i as u32));
        let temps = p.buffers.iter().enumerate();
        let temps = temps.filter(|&(i, b)| !b.kind.is_persistent() && on_gpu(i));
        let temps = temps.map(|x| x.1);
        Unplaced {
            liveness,
            order,
            largest: temps.map(|b| aligned(b.bytes())).max().unwrap_or(0),
        }
    }

    /// The most bytes that are taken at once. No layout has fewer transient
    /// bytes than that.
    pub(crate) fn least(&self) -> u64 {
        let mut change = vec![0i128; self.liveness.exit + 2 + GPU_GAP];
        for &(size, iv, _) in &self.order {
            change[iv.first] += size as i128;
            change[iv.last + 1] -= size as i128;
        }
        let sums = change.iter().scan(0, |sum, c| {
            *sum += c;
            Some(*sum)
        });
        let most = sums.max().unwrap_or(0);
        u64::try_from(most).unwrap_or(u64::MAX).max(self.largest)
    }

    /// The layout of `p`, the program that this is of.
    pub(crate) fn layout(&self, p: &KernelProgram) -> Layout {
        let mut layout = Layout::no_reuse(p);
        for place in &mut layout.place {
            if place.0 == Arena::Transient {
                place.1 = 0;
            }
        }
        let mut top = self.largest;
        let mut taken = Taken::new(self.liveness.exit + 1 + GPU_GAP);
        for &(size, iv, b) in &self.order {
            let off = taken.best(size, iv);
            taken.add(off, off + size, iv);
            layout.place[b.index()] = (Arena::Transient, off);
            top = top.max(off + size);
        }
        for b in 0..p.buffers.len() {
            let r = root(&self.liveness, b);
            if r != b {
                layout.place[b] = layout.place[r];
            }
        }
        debug_assert!(self.least() <= top, "more is live than the layout takes");
        layout.transient_bytes = top;
        layout
    }
}

/// The first buffer of the chain that takes over memory down to `b`.
fn root(liveness: &Liveness, mut b: usize) -> usize {
    while let Some(a) = liveness.takes[b] {
        b = a.index();
    }
    b
}

/// The times of one [`Block`].
const BLOCK: usize = 128;

/// The memory that the placed buffers take, by the time that they take it.
/// Most buffers live for a few kernels, so where one fits depends only on the
/// blocks of time that it lives in.
struct Taken {
    blocks: Vec<Block>,
    /// The end and the times of each buffer, by its offset and how many were
    /// placed before it.
    all: BTreeMap<(u64, usize), (u64, Interval)>,
}

/// What the placed buffers take during [`BLOCK`] times.
#[derive(Clone, Default)]
struct Block {
    /// The memory that is taken all that time, in order. No two of these touch.
    whole: Vec<(u64, u64)>,
    /// The buffers that take memory for only some of it.
    some: Vec<(u64, u64, Interval)>,
}

impl Taken {
    fn new(times: usize) -> Taken {
        Taken {
            blocks: vec![Block::default(); times.div_ceil(BLOCK)],
            all: BTreeMap::new(),
        }
    }

    /// The start of the smallest gap of at least `size` bytes, the first of
    /// several, that is free at all times of `iv`, or the end of what is
    /// taken then.
    fn best(&self, size: u64, iv: Interval) -> u64 {
        let (first, last) = (iv.first / BLOCK, iv.last / BLOCK);
        // Many blocks hold a long buffer many times.
        if last - first > 3.max(self.blocks.len() / 16) {
            let all = self.all.iter().filter(|x| x.1.1.overlaps(iv));
            return smallest_gap(size, all.map(|x| (x.0.0, x.1.0)));
        }
        let mut taken: Vec<(u64, u64)> = Vec::new();
        for block in &self.blocks[first..=last] {
            taken.extend(&block.whole);
            let some = block.some.iter().filter(|x| x.2.overlaps(iv));
            taken.extend(some.map(|x| (x.0, x.1)));
        }
        taken.sort_unstable();
        smallest_gap(size, taken.into_iter())
    }

    fn add(&mut self, off: u64, end: u64, iv: Interval) {
        self.all.insert((off, self.all.len()), (end, iv));
        let (first, last) = (iv.first / BLOCK, iv.last / BLOCK);
        for (b, block) in (first..).zip(&mut self.blocks[first..=last]) {
            if iv.first > b * BLOCK || iv.last < (b + 1) * BLOCK - 1 {
                block.some.push((off, end, iv));
                continue;
            }
            // Those that touch it become one with it.
            let whole = &mut block.whole;
            let from = whole.partition_point(|x| x.1 < off);
            let to = whole.partition_point(|x| x.0 <= end);
            let touch = &whole[from..to];
            let off = touch.first().map_or(off, |x| x.0.min(off));
            let end = touch.last().map_or(end, |x| x.1.max(end));
            whole.splice(from..to, [(off, end)]);
        }
    }
}

/// The start of the smallest gap of at least `size` bytes between `taken`,
/// which come by offset, the first of several, or the end of them all.
fn smallest_gap(size: u64, taken: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut best, mut best_gap, mut prev) = (None, u64::MAX, 0);
    for (off, end) in taken {
        if off >= prev + size && off - prev < best_gap {
            (best, best_gap) = (Some(prev), off - prev);
            // No other gap is smaller.
            if best_gap == size {
                break;
            }
        }
        prev = prev.max(end);
    }
    best.unwrap_or(prev)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The blocks of time only save work: each buffer goes where a look at
    /// every buffer placed before it puts it.
    #[test]
    fn blocks_of_time_change_no_offset() {
        let mut seed = 1u64;
        let mut random = |below: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % below
        };
        for times in [BLOCK / 2, 3 * BLOCK, 20 * BLOCK + 7] {
            let mut taken = Taken::new(times);
            for i in 0..1500 {
                let long = if i % 5 == 0 { times } else { 40 };
                let first = random(times);
                let last = (first + random(long)).min(times - 1);
                let iv = Interval { first, last };
                let size = 16 * (1 + random(if i % 3 == 0 { 400 } else { 9 })) as u64;
                let all = taken.all.iter().filter(|x| x.1.1.overlaps(iv));
                let off = smallest_gap(size, all.map(|x| (x.0.0, x.1.0)));
                assert_eq!(taken.best(size, iv), off, "buffer {i} of {times} times");
                taken.add(off, off + size, iv);
            }
        }
    }
}
