//! Live intervals of transient buffers and the peak of live bytes.

use crate::inplace::contiguous;
use frugl_ir::Phase;
use frugl_sched::span;
use frugl_sched::{ALIGN, Access, BufKind, BufferId, Inst, KernelBody, KernelProgram, Pass};
use std::cmp::Ordering;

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
    /// buffers, which are always live, for those in host memory and for
    /// transient buffers that nothing reads or writes.
    pub live: Vec<Option<Interval>>,
    /// The exit time, `kernels.len() + 1`.
    pub exit: usize,
    /// For each buffer, the buffer whose memory it may take over at its
    /// first time, if any. See [`liveness`].
    pub takes: Vec<Option<BufferId>>,
}

/// Computes the live interval of every transient buffer of `p`.
pub fn liveness(p: &KernelProgram) -> Liveness {
    let exit = p.kernels.len() + 1;
    let mut live = vec![None; p.buffers.len()];
    let mut on_gpu = vec![true; p.buffers.len()];
    p.host.iter().for_each(|b| on_gpu[b.index()] = false);
    let mut touch = |b: BufferId, t: usize| {
        if !p.buffer(b).kind.is_persistent() && on_gpu[b.index()] {
            live[b.index()] = Some(Interval::cover(live[b.index()], t));
        }
    };
    for &b in p.inputs.iter().chain(&p.scalars) {
        touch(b, 0);
    }
    for (i, k) in p.kernels.iter().enumerate() {
        k.each_read(|b| touch(b, i + 1));
        k.each_write(|b| touch(b, i + 1));
    }
    for (_, b) in &p.outputs {
        touch(*b, exit);
    }
    let takes = takes_over(p, &live);
    Liveness { live, exit, takes }
}

/// Buffers that may share memory with an input of the kernel that first
/// writes them, as in `c = a + b` when nothing reads `a` later. Buffer `b`
/// may take over buffer `a` when:
///
/// - both are temps of the same dtype and size, `b` is first written and
///   `a` last read by the same loop kernel, which does not write `a`,
/// - the kernel has more than one pass or reduces nothing,
/// - both have one row per outer iteration and each iteration loads from
///   its row of `a` and stores to its row of `b` (see [`in_row`]), without
///   accumulating,
/// - the first pass that stores to `b` stores once to each element it
///   reaches and loads `a` only at the element it then stores,
/// - no pass after that one loads `a`.
///
/// Each outer iteration then reads its row of `a` before writing over it
/// and no other iteration reads that row, so the results do not change. A
/// softmax, for example, reads its scores in its first two passes and
/// stores to its output from the second on. The gradient of a cross entropy
/// reads its logits in three passes, the first at the index of the target,
/// and stores over them from the third on. A buffer is taken over at most
/// once.
fn takes_over(p: &KernelProgram, live: &[Option<Interval>]) -> Vec<Option<BufferId>> {
    let mut takes = vec![None; p.buffers.len()];
    let mut taken = vec![false; p.buffers.len()];
    let temp = |b: BufferId| p.buffer(b).kind == BufKind::Temp;
    for (i, k) in p.kernels.iter().enumerate() {
        let t = i + 1;
        let KernelBody::Loop(l) = &k.body else {
            continue;
        };
        if let [pass] = &l.passes[..]
            && !pass.reductions.is_empty()
        {
            continue;
        }
        let loads = |pass: &Pass| -> Vec<Access> {
            let load = |(_, inst): &(_, Inst)| match inst {
                Inst::Load(a) => Some(a.clone()),
                _ => None,
            };
            pass.insts.iter().filter_map(load).collect()
        };
        let loads: Vec<Vec<Access>> = l.passes.iter().map(loads).collect();
        let stores = |b: BufferId| {
            (l.passes.iter().enumerate())
                .flat_map(|(j, pass)| pass.stores.iter().map(move |s| (j, s)))
                .filter(move |(_, s)| s.access.buf == b)
        };
        for (j, st) in (l.passes.iter().enumerate())
            .flat_map(|(j, pass)| pass.stores.iter().map(move |s| (j, s)))
        {
            let (b, acc, inner) = (st.access.buf, &st.access, &l.passes[j].inner);
            let in_row = |q: usize, x: &Access| {
                in_row(x, &l.outer, &l.passes[q].inner, p.buffer(x.buf).elems)
            };
            let one_row = inner_access(acc, l.outer.len());
            let ok = temp(b)
                && live[b.index()].is_some_and(|iv| iv.first == t)
                && stores(b).next().is_some_and(|(q, _)| q == j)
                && stores(b).filter(|(q, _)| *q == j).count() == 1
                && stores(b).all(|(q, s)| {
                    !s.accumulate && s.access.index.is_none() && in_row(q, &s.access)
                })
                && contiguous(&one_row, inner, inner.iter().product());
            if !ok {
                continue;
            }
            // Whether a load of a buffer like `b` in pass `q` comes before
            // the store that writes over the element.
            let before = |q: usize, x: &Access| match q.cmp(&j) {
                Ordering::Less => in_row(q, x),
                Ordering::Equal => {
                    x.index.is_none() && (x.offset, &x.strides) == (acc.offset, &acc.strides)
                }
                Ordering::Greater => false,
            };
            let fits = |a: BufferId| {
                let (x, y) = (p.buffer(a), p.buffer(b));
                a != b
                    && temp(a)
                    && !taken[a.index()]
                    && x.dtype == y.dtype
                    && x.elems == y.elems
                    && live[a.index()].is_some_and(|iv| iv.first < t && iv.last == t)
                    && stores(a).next().is_none()
                    && loads.iter().enumerate().all(|(q, loads)| {
                        (loads.iter().filter(|l| l.buf == a)).all(|l| before(q, l))
                    })
            };
            if let Some(a) = loads[j].iter().map(|l| l.buf).find(|&a| fits(a)) {
                takes[b.index()] = Some(a);
                taken[a.index()] = true;
            }
        }
    }
    takes
}

/// True if a buffer of `elems` elements has one row for each iteration of
/// the loops `outer`, in their order, and `a` reaches only the row of its
/// own iteration. `inner` are the loops of its pass. A runtime index may
/// have any value below its bound.
fn in_row(a: &Access, outer: &[usize], inner: &[usize], elems: usize) -> bool {
    let rows: usize = outer.iter().product();
    if rows == 0 || !elems.is_multiple_of(rows) {
        return false;
    }
    let row = (elems / rows) as isize;
    let mut want = row;
    for (&n, &s) in outer.iter().zip(&a.strides).rev() {
        if n > 1 && s != want {
            return false;
        }
        want *= n as isize;
    }
    // The index counts as one more loop.
    let mut at = inner_access(a, outer.len());
    let mut extents = inner.to_vec();
    if let Some(ix) = at.index.take() {
        at.strides.push(ix.stride);
        extents.push(ix.bound);
    }
    let (lo, hi) = span(&at, &extents, elems);
    0 <= lo && hi <= row
}

/// `a` in the first iteration of the `outer` outer loops.
fn inner_access(a: &Access, outer: usize) -> Access {
    Access {
        strides: a.strides[outer..].to_vec(),
        ..a.clone()
    }
}

impl Liveness {
    /// The time with the most live transient bytes. Each buffer counts with
    /// its size rounded up to [`ALIGN`], since that is the least it can
    /// occupy in a layout with aligned offsets, so no layout's transient
    /// arena is smaller than the peak. A buffer that takes over another's
    /// memory counts from the time after.
    pub fn peak(&self, p: &KernelProgram) -> Peak {
        let (time, bytes) = self.most(p, |_| true);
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

    /// The most live bytes of the buffers that no update and no other kernel
    /// with optimizer state reads or writes.
    pub(crate) fn beside_updates(&self, p: &KernelProgram) -> u64 {
        let mut counts = vec![true; p.buffers.len()];
        for k in &p.kernels {
            let used: Vec<BufferId> = k.reads().into_iter().chain(k.writes()).collect();
            let state = |b: &BufferId| p.buffer(*b).kind == BufKind::State;
            if k.origin.phase == Phase::Update || used.iter().any(state) {
                used.iter().for_each(|b| counts[b.index()] = false);
            }
        }
        self.most(p, |i| counts[i]).1
    }

    /// The first time with the most live bytes of the buffers that `counts`
    /// says count, and those bytes.
    fn most(&self, p: &KernelProgram, counts: impl Fn(usize) -> bool) -> (usize, u64) {
        let mut delta = vec![0i64; self.exit + 2];
        for (i, (b, iv)) in p.buffers.iter().zip(&self.live).enumerate() {
            if let Some(iv) = iv.filter(|_| counts(i)) {
                let n = aligned(b.bytes()) as i64;
                delta[iv.first + self.takes[i].is_some() as usize] += n;
                delta[iv.last + 1] -= n;
            }
        }
        let (mut time, mut bytes, mut cur) = (0, 0, 0i64);
        for (t, d) in delta.iter().enumerate().take(self.exit + 1) {
            cur += d;
            if cur as u64 > bytes {
                (time, bytes) = (t, cur as u64);
            }
        }
        (time, bytes)
    }

    /// The live transient bytes at each time, counted as for the peak.
    pub(crate) fn bytes(&self, p: &KernelProgram) -> Vec<u64> {
        let mut delta = vec![0i64; self.exit + 2];
        for (i, (b, iv)) in p.buffers.iter().zip(&self.live).enumerate() {
            if let Some(iv) = iv {
                let n = aligned(b.bytes()) as i64;
                delta[iv.first + self.takes[i].is_some() as usize] += n;
                delta[iv.last + 1] -= n;
            }
        }
        let mut cur = 0i64;
        (delta[..=self.exit].iter())
            .map(|d| {
                cur += d;
                cur as u64
            })
            .collect()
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
    pub bytes: u64,
    /// Buffers live at `time`, largest first.
    pub live: Vec<BufferId>,
}

pub(crate) fn aligned(n: u64) -> u64 {
    n.div_ceil(ALIGN) * ALIGN
}
