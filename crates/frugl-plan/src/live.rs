//! Live intervals of transient buffers and the peak of live bytes.

use frugl_sched::{ALIGN, BufferId, KernelProgram};

/// A closed range of step times. Time 0 is the step's entry, where the
/// caller's inputs and scalars are copied in. Kernel `i` runs at time
/// `i + 1`. Time `kernels.len() + 1` is the step's exit, where the caller
/// reads the outputs.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Interval {
    pub first: usize,
    pub last: usize,
}

impl Interval {
    pub fn overlaps(self, o: Interval) -> bool {
        self.first <= o.last && o.first <= self.last
    }

    fn cover(iv: Option<Interval>, t: usize) -> Interval {
        match iv {
            None => Interval { first: t, last: t },
            Some(iv) => Interval {
                first: iv.first.min(t),
                last: iv.last.max(t),
            },
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Liveness {
    /// Live interval of each buffer, by buffer index. `None` for persistent
    /// buffers, which are always live, and for transient buffers that
    /// nothing reads or writes.
    pub live: Vec<Option<Interval>>,
    /// The exit time, `kernels.len() + 1`.
    pub exit: usize,
}

/// Computes the live interval of every transient buffer of `p`.
pub fn liveness(p: &KernelProgram) -> Liveness {
    let exit = p.kernels.len() + 1;
    let mut live = vec![None; p.buffers.len()];
    let mut touch = |b: BufferId, t: usize| {
        if !p.buffer(b).kind.is_persistent() {
            live[b.index()] = Some(Interval::cover(live[b.index()], t));
        }
    };
    for &b in p.inputs.iter().chain(&p.scalars) {
        touch(b, 0);
    }
    for (i, k) in p.kernels.iter().enumerate() {
        for b in k.reads().into_iter().chain(k.writes()) {
            touch(b, i + 1);
        }
    }
    for (_, b) in &p.outputs {
        touch(*b, exit);
    }
    Liveness { live, exit }
}

impl Liveness {
    /// The time with the most live transient bytes. Each buffer counts with
    /// its size rounded up to [`ALIGN`], since that is the least it can
    /// occupy in a layout with aligned offsets, so no layout's transient
    /// arena is smaller than the peak.
    pub fn peak(&self, p: &KernelProgram) -> Peak {
        let mut delta = vec![0isize; self.exit + 2];
        for (b, iv) in p.buffers.iter().zip(&self.live) {
            if let Some(iv) = iv {
                let n = aligned(b.bytes()) as isize;
                delta[iv.first] += n;
                delta[iv.last + 1] -= n;
            }
        }
        let (mut time, mut bytes, mut cur) = (0, 0, 0isize);
        for (t, d) in delta.iter().enumerate().take(self.exit + 1) {
            cur += d;
            if cur as usize > bytes {
                (time, bytes) = (t, cur as usize);
            }
        }
        let mut live: Vec<BufferId> = self
            .live
            .iter()
            .enumerate()
            .filter(|(_, iv)| iv.is_some_and(|iv| iv.first <= time && time <= iv.last))
            .map(|(i, _)| BufferId(i as u32))
            .collect();
        live.sort_by_key(|&b| (std::cmp::Reverse(p.buffer(b).bytes()), b));
        Peak { time, bytes, live }
    }

    /// Describes step time `t`: `entry`, `exit` or the kernel's name, `k<i>`.
    pub fn time_name(&self, t: usize) -> String {
        match t {
            0 => "entry".into(),
            t if t == self.exit => "exit".into(),
            t => format!("k{}", t - 1),
        }
    }
}

/// The time with the most live transient bytes.
#[derive(Clone, PartialEq, Debug)]
pub struct Peak {
    pub time: usize,
    /// Live transient bytes at `time`, each buffer rounded up to [`ALIGN`].
    pub bytes: usize,
    /// Buffers live at `time`, largest first.
    pub live: Vec<BufferId>,
}

pub(crate) fn aligned(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}
