//! The few plans of a step that a person may want to choose between.
//!
//! A smaller plan takes more time, so there is no best one. [`worth`] keeps of
//! many plans those that differ enough to be a choice. It compares their times
//! by [`Fit::time`], which counts the work of each kernel. The count knows no
//! computer, so only the ratio of two plans of one step means something.

use super::{Allow, F32, Fit, FitError, Planner, Recompute, make};
use crate::host;
use frugl_ir::UnaryOp;
use frugl_sched::{BufKind, Inst, KernelBody, KernelProgram, LoopNest, Target};

/// What a processor or a GPU gets through in a second.
struct Speed {
    /// The operations of products.
    products: f64,
    /// The bytes that a product reads and writes.
    product_bytes: f64,
    /// The instructions of loops.
    loops: f64,
    /// The bytes that loops read and write.
    loop_bytes: f64,
}

/// Fitted to the kernels of LoRAs and full steps of SmolLM2-135M on a Xeon with
/// four cores. With half or twice the speed of its products the ratio of two
/// plans moves by 3%.
const CPU: Speed = Speed {
    products: 600e9,
    product_bytes: 40e9,
    loops: 80e9,
    loop_bytes: 120e9,
};

/// The products of [`host::GPU`] and the memory of a Tesla T4.
const GPU: Speed = Speed {
    products: host::GPU,
    product_bytes: 250e9,
    loops: 2e12,
    loop_bytes: 250e9,
};

/// How many instructions of a loop an `exp` or a `tanh` takes the time of.
const HEAVY: usize = 16;

impl Speed {
    fn seconds(&self, p: &KernelProgram) -> f64 {
        p.kernels.iter().map(|k| self.of(p, &k.body)).sum()
    }

    fn of(&self, p: &KernelProgram, k: &KernelBody) -> f64 {
        let product = |work: usize, bytes: u64| {
            2.0 * work as f64 / self.products + bytes as f64 / self.product_bytes
        };
        match k {
            KernelBody::Loop(l) => self.of_loop(p, l),
            KernelBody::Gemm(g) => {
                let [a, b, c] = [(&g.a, g.m * g.k), (&g.b, g.n * g.k), (&g.c, g.m * g.n)]
                    .map(|(m, elems)| m.dtype.bytes(elems) * g.batch as u64);
                product(g.work(), a + b + c)
            }
            KernelBody::Conv(c) => product(c.work(), 4 * c.elems().iter().sum::<usize>() as u64),
            KernelBody::Attention(a) => {
                let k: usize = a.parts.iter().map(|p| p.2).sum();
                product(a.batch * a.m * a.keys * (k + a.n), 0)
            }
            KernelBody::Masked(a) => product(a.batch * a.m * a.keys * (a.k + a.n), 0),
            // They run next to the other kernels, see [`crate::waits`].
            KernelBody::Fetch(_) => 0.0,
        }
    }

    fn of_loop(&self, p: &KernelProgram, l: &LoopNest) -> f64 {
        let outer: usize = l.outer.iter().product();
        let of = |pass: &frugl_sched::Pass| {
            let ops = |i: &Inst| match i {
                Inst::Unary(op, _) if !matches!(op, UnaryOp::Neg | UnaryOp::Abs) => HEAVY,
                _ => 1,
            };
            let ops: usize = pass.insts.iter().map(|i| ops(&i.1)).sum();
            let loads = pass.insts.iter().filter_map(|i| match &i.1 {
                Inst::Load(a) => Some(a),
                _ => None,
            });
            // What stays the same in the inner loop is read once.
            let moves = loads
                .chain(pass.stores.iter().map(|s| &s.access))
                .filter(|a| a.strides.last().is_none_or(|s| *s != 0));
            let bytes: f64 = moves
                .map(|a| p.buffer(a.buf).dtype)
                .map(|d| d.bytes(d.block()) as f64 / d.block() as f64)
                .sum();
            let times = (outer * pass.inner.iter().product::<usize>()) as f64;
            times * (ops as f64 / self.loops + bytes / self.loop_bytes)
        };
        l.passes.iter().map(of).sum()
    }
}

/// What a plan costs in each kind of memory and in time.
#[derive(Copy, Clone, PartialEq, Debug, Default)]
pub struct Cost {
    /// The bytes of the GPU, or of the computer for a step on its processor.
    pub memory: u64,
    /// The bytes that wait in the memory of the computer for the GPU.
    pub host: u64,
    pub disk: u64,
    /// By [`Fit::time`].
    pub time: f64,
}

impl Cost {
    fn bytes(&self) -> [u64; 3] {
        [self.memory, self.host, self.disk]
    }

    /// Whether this is no worse than `other` in anything.
    fn beats(&self, other: &Cost) -> bool {
        let less = self.bytes().into_iter().zip(other.bytes());
        self.time <= other.time && less.into_iter().all(|(a, b)| a <= b)
    }

    /// Whether this takes at least 10% less of a kind of memory than `other`.
    fn smaller(&self, other: &Cost) -> bool {
        let mut less = self.bytes().into_iter().zip(other.bytes());
        less.any(|(a, b)| a as f64 <= 0.9 * b as f64 && b > 0)
    }
}

/// A plan that takes less than this many times the time of another is as fast.
const AS_FAST: f64 = 1.05;

/// The places in `all` of the plans that are a choice, the fastest first and at
/// most `most` of them. Each is at least 5% slower than the one before it and
/// at least 10% smaller in one kind of memory. After the fastest it takes the
/// smallest of those that are as fast. The smallest of all is the last resort
/// of a person, so it stays, even if it is as fast as the fastest and nothing
/// else is left. Of too many it leaves out those that save the least.
pub fn worth(all: &[Cost], most: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_by(|&a, &b| {
        let by_time = all[a].time.total_cmp(&all[b].time);
        by_time.then(all[a].memory.cmp(&all[b].memory))
    });
    // Of two that are the same the first stays.
    let mut best: Vec<usize> = Vec::new();
    for a in order {
        if !best.iter().any(|&b| all[b].beats(&all[a])) {
            best.push(a);
        }
    }
    let Some(&smallest) = best.iter().min_by_key(|&&a| all[a].memory) else {
        return Vec::new();
    };
    let mut kept = vec![best[0]];
    loop {
        let old = &all[kept[kept.len() - 1]];
        let next = |a: &usize| all[*a].time >= AS_FAST * old.time && all[*a].smaller(old);
        let mut next = best.iter().copied().filter(next);
        let Some(first) = next.next() else {
            break;
        };
        let as_fast = next.take_while(|&a| all[a].time < AS_FAST * all[first].time);
        kept.push(as_fast.fold(
            first,
            |s, a| if all[a].memory < all[s].memory { a } else { s },
        ));
    }
    let last = kept[kept.len() - 1];
    if all[smallest].time > all[last].time {
        match kept.len() {
            1 if all[smallest].smaller(&all[last]) => kept.push(smallest),
            1 => {}
            n => kept[n - 1] = smallest,
        }
    }
    while kept.len() > most.max(2) {
        // The one whose neighbors are the closest in memory goes.
        let near = |i: &usize| {
            let [a, b] = [kept[i - 1], kept[i + 1]].map(|k| all[k].memory.max(1) as f64);
            (a / b).ln().abs()
        };
        let least = (1..kept.len() - 1).min_by(|a, b| near(a).total_cmp(&near(b)));
        kept.remove(least.expect("there are more than two"));
    }
    kept
}

impl Fit {
    /// What a step takes in seconds of a computer that nobody has. Divide the
    /// times of two plans of one step to compare them.
    pub fn time(&self) -> f64 {
        let speed = match self.target {
            Target::Cpu => &CPU,
            _ => &GPU,
        };
        let waits = self.hosted.as_ref().map_or(0.0, |h| match self.target {
            Target::Cpu => h.read as f64 / host::DISK,
            _ => h.waits,
        });
        speed.seconds(&self.program) + waits
    }

    /// The bytes of frozen weights, which may wait in host memory.
    pub fn frozen_bytes(&self) -> u64 {
        let params = host::may_wait(&self.program).into_iter();
        let params = params.map(|b| self.program.buffer(b));
        let params = params.filter(|b| b.kind == BufKind::Param);
        params.map(|b| b.bytes()).sum()
    }
}

impl Planner<'_> {
    /// The plan that computes every layer again, without a search for one. It
    /// is nearly the smallest.
    pub fn leanest(&self) -> Result<Fit, FitError> {
        let groups = self.layers();
        let all = Recompute {
            cheap: groups.clone(),
            all: groups,
            ..Recompute::default()
        };
        let pieces = self.cut.is_some();
        let known = self.known(pieces, &all);
        let mut fit = make(self.step(pieces).0, &known, F32, self.target)?;
        fit.outside = self.outside.as_ref().map_or(0, |f| f(&fit.program));
        fit.outside = fit.outside.max(self.room);
        fit.others = self.others;
        fit.checked()
    }

    /// The bytes of the smallest plan that recomputes whole layers, and of
    /// that plan with all that may wait in host memory there.
    pub fn smallest_bytes(&mut self, allow: Allow) -> Result<(u64, Option<u64>), FitError> {
        let small = match self.search(Some(0), allow)? {
            Ok(fit) | Err((_, fit)) => fit,
        };
        let names = match self.target.cuda() && !self.on_gpu {
            true => host::names(&small.program, &small.graph),
            false => Vec::new(),
        };
        let bytes = small.total_bytes();
        let waiting = (!names.is_empty())
            .then(|| small.try_waiting(&names, self.others_waiting).total_bytes());
        Ok((bytes, waiting.filter(|w| *w < bytes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cost(memory: u64, host: u64, time: f64) -> Cost {
        Cost {
            memory,
            host,
            disk: 0,
            time,
        }
    }

    #[test]
    fn a_choice_is_smaller_and_slower_than_the_one_before() {
        let all = [
            cost(100, 0, 1.0),
            // As fast as the first, which is what no option gives.
            cost(80, 0, 1.02),
            cost(60, 0, 1.1),
            // As fast as the one before and smaller.
            cost(50, 0, 1.12),
            // Hardly smaller.
            cost(47, 0, 1.2),
            cost(40, 0, 1.3),
            // Worse than the one before in everything.
            cost(41, 1, 1.4),
            cost(20, 30, 1.5),
        ];
        assert_eq!(worth(&all, 6), [0, 3, 5, 7]);
        assert_eq!(worth(&all, 3), [0, 5, 7]);
        // Nothing else is left to choose.
        assert_eq!(worth(&all[..2], 6), [0, 1]);
        assert_eq!(worth(&all[4..5], 6), [0]);
        assert_eq!(worth(&[], 6), []);
    }

    /// It decides whether a computer can train the step at all.
    #[test]
    fn the_smallest_plan_is_the_last_choice() {
        let all = [
            cost(100, 0, 1.0),
            cost(30, 0, 1.3),
            cost(20, 0, 1.31),
            cost(19, 0, 1.37),
        ];
        assert_eq!(worth(&all, 6), [0, 3]);
    }

    /// Less of the computer's memory for more time is a choice too.
    #[test]
    fn another_kind_of_memory_is_a_choice() {
        let all = [cost(14, 17, 1.0), cost(14, 7, 1.3)];
        assert_eq!(worth(&all, 6), [0, 1]);
    }

    #[test]
    fn the_same_plan_twice_is_one_choice() {
        let all = [cost(14, 0, 1.0), cost(14, 0, 1.0)];
        assert_eq!(worth(&all, 6), [0]);
    }
}
