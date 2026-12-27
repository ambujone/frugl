//! Frozen weights that wait in host memory while a step runs.
//!
//! The host holds every param from the start, since it reads the weights file
//! there. So a frozen weight need not be on the GPU for the whole step: a
//! [`Fetch`] copies the part that a kernel reads, such as one layer of a
//! stack, before that kernel, and nothing is ever copied back.
//!
//! The order of the reads is known before the run. So a copy starts as soon
//! as the plan has memory for it and goes on while earlier kernels run. Of an
//! embedding only the rows that the batch picks are copied.

use crate::fit::Fit;
use crate::inplace::{span, spans};
use crate::live::{aligned, liveness};
use crate::report::fmt_bytes;
use frugl_ir::{CROSS, DType, QBLOCK};
use frugl_sched::{
    Access, BufKind, Buffer, BufferId, Fetch, Inst, Kernel, KernelBody, KernelProgram, LoopNest,
    Pass, Rows, Table,
};
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// What waits in host memory in a planned step.
#[derive(Clone, PartialEq, Debug)]
pub struct Hosted {
    /// The names of the params, in the order of the program.
    pub names: Vec<String>,
    pub bytes: u64,
    /// The bytes that a step copies to the GPU.
    pub copied: u64,
    /// The bytes that it would copy if each embedding came whole.
    pub whole: u64,
    /// The seconds that the GPU waits for them (see [`waits`]).
    pub waits: f64,
}

/// Bytes a second that a GPU copies from pinned host memory over PCIe 3 x16
/// or PCIe 4 x8.
const BUS: f64 = 12e9;

/// Operations a second of the matmuls. A Tesla T4 runs a whole LoRA step at
/// about this rate.
const GPU: f64 = 8e12;

impl Hosted {
    pub(crate) fn of(p: &KernelProgram) -> Hosted {
        let copied = p.kernels.iter().map(|k| match &k.body {
            KernelBody::Fetch(f) => p.buffer(f.to).bytes(),
            _ => 0,
        });
        // A kernel that reads all of an embedding, such as the head of the
        // model, leaves it there for the others.
        let all_of = |b: BufferId| {
            p.kernels.iter().any(|k| {
                matches!(&k.body, KernelBody::Fetch(f) if f.from == b
                    && f.rows.is_none()
                    && p.buffer(f.to).elems == p.buffer(b).elems)
            })
        };
        let whole = p.kernels.iter().map(|k| match &k.body {
            KernelBody::Fetch(f) if f.rows.is_none() => p.buffer(f.to).bytes(),
            KernelBody::Fetch(f) if !all_of(f.from) => p.buffer(f.from).bytes(),
            _ => 0,
        });
        Hosted {
            names: p.host.iter().map(|&b| p.buffer(b).name.clone()).collect(),
            bytes: p.host.iter().map(|&b| p.buffer(b).bytes()).sum(),
            copied: copied.sum(),
            whole: whole.sum(),
            waits: waits(p, BUS, GPU),
        }
    }

    /// The seconds that the copies would take one after another with each
    /// embedding whole. Two GPUs choose by this whether they split a step,
    /// as that is what was measured on two.
    pub fn seconds(&self) -> f64 {
        self.whole as f64 / BUS
    }
}

impl fmt::Display for Hosted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "frozen weights in host memory: {} of {}\n  \
             {} copied to the GPU per step. At 12 GB/s that takes {:.0} ms and the GPU waits for {:.1} ms of it",
            fmt_bytes(self.bytes),
            self.names.join(", "),
            fmt_bytes(self.copied),
            self.copied as f64 / BUS * 1e3,
            self.waits * 1e3
        )
    }
}

/// The seconds that the kernels of `p` wait for copies from host memory at
/// `bus` bytes a second. The copies run one after another. A matmul takes its
/// operations at `gpu` a second. Any other kernel counts as no time, so a real
/// step gives the copies more time than this.
pub fn waits(p: &KernelProgram, bus: f64, gpu: f64) -> f64 {
    let (mut now, mut free, mut waited) = (0.0f64, 0.0f64, 0.0);
    let mut arrives: HashMap<BufferId, f64> = HashMap::new();
    for k in &p.kernels {
        if let KernelBody::Fetch(f) = &k.body {
            free = free.max(now) + p.buffer(f.to).bytes() as f64 / bus;
            arrives.insert(f.to, free);
            continue;
        }
        for b in k.reads() {
            let late = arrives.remove(&b).map_or(0.0, |at| (at - now).max(0.0));
            (now, waited) = (now + late, waited + late);
        }
        now += operations(k) / gpu;
    }
    waited
}

/// The operations of a matmul and 0 for any other kernel.
fn operations(k: &Kernel) -> f64 {
    match &k.body {
        KernelBody::Gemm(g) => 2.0 * g.work() as f64,
        _ => 0.0,
    }
}

/// The names of the params of `p` that may wait in host memory.
pub(crate) fn names(p: &KernelProgram) -> Vec<String> {
    let name = |b: BufferId| p.buffer(b).name.clone();
    may_wait(p).into_iter().map(name).collect()
}

/// The names of the params that wait in `every`, with the least copied for
/// what it frees first and then the smallest first. A param frees its size
/// less its window at the peak.
pub(crate) fn by_cost(every: &Fit) -> Vec<String> {
    let p = &every.program;
    let live = every.plan.liveness.peak(p).live;
    let mut all: Vec<_> = (p.host.iter())
        .map(|&b| {
            let (mut frees, mut copied) = (p.buffer(b).bytes(), 0);
            for k in &p.kernels {
                if let KernelBody::Fetch(f) = &k.body
                    && f.from == b
                {
                    let window = p.buffer(f.to).bytes();
                    copied += window;
                    frees -= if live.contains(&f.to) { window } else { 0 };
                }
            }
            (p.buffer(b).name.clone(), frees, copied)
        })
        .collect();
    all.sort_by(|a, b| {
        let cost = |x: &(String, u64, u64)| x.2 as f64 / x.1.max(1) as f64;
        cost(a).total_cmp(&cost(b)).then(a.1.cmp(&b.1))
    });
    all.into_iter().map(|x| x.0).collect()
}

/// The params of `p` that may wait in host memory: those stored in bf16, f16,
/// q8 or q4. No step writes them and an output that is a param is a copy.
pub(crate) fn may_wait(p: &KernelProgram) -> Vec<BufferId> {
    let ok = |b: &BufferId| {
        let buf = p.buffer(*b);
        buf.kind == BufKind::Param
            && (matches!(buf.dtype, DType::BF16 | DType::F16) || buf.dtype.is_quantized())
    };
    p.persistent.iter().copied().filter(ok).collect()
}

/// Lets the params `names` of `p` wait in host memory. Each has one window on
/// the GPU at a time, a temp with the elements that a kernel reads. Kernels
/// that read the same elements one after another share it. Each copy comes
/// just before the first of them. [`start_early`] moves it up.
pub(crate) fn wait_on_host(p: &mut KernelProgram, names: &[String]) {
    let mut host = may_wait(p);
    host.retain(|&b| names.contains(&p.buffer(b).name));
    // The elements or the rows in the window of each param and the temp that
    // holds them.
    type Window = (Range<usize>, Option<Rows>, BufferId);
    let mut windows: Vec<Option<Window>> = vec![None; host.len()];
    for mut k in std::mem::take(&mut p.kernels) {
        let reads = k.reads();
        for (&b, window) in host.iter().zip(&mut windows) {
            if !reads.contains(&b) {
                continue;
            }
            let rows = picked(p, &k, b);
            let read = match rows {
                Some(r) => 0..p.buffer(b).elems / r.bound * p.buffer(r.at).elems,
                None => elems(p, &k, b),
            };
            let holds =
                |(w, r, _): &Window| *r == rows && w.start <= read.start && read.end <= w.end;
            if !window.as_ref().is_some_and(holds) {
                let to = BufferId(p.buffers.len() as u32);
                let from = &p.buffers[b.index()];
                p.buffers.push(Buffer {
                    kind: BufKind::Temp,
                    init: None,
                    elems: read.len(),
                    origin: k.origin.clone(),
                    ..from.clone()
                });
                p.kernels.push(Arc::new(Kernel {
                    label: format!("fetch {}", p.buffers[b.index()].name),
                    body: KernelBody::Fetch(Fetch {
                        from: b,
                        first: read.start,
                        to,
                        rows,
                    }),
                    origin: k.origin.clone(),
                    nodes: Vec::new(),
                }));
                *window = Some((read, rows, to));
            }
            let (w, _, to) = window.as_ref().unwrap();
            let k = Arc::make_mut(&mut k);
            match (&mut k.body, rows) {
                (KernelBody::Loop(l), Some(r)) => read_in_order(l, b, r.at),
                _ => shift(k, b, w.start),
            }
            k.rename(b, *to);
        }
        p.kernels.push(k);
    }
    p.host = host;
}

/// The tables of `p` that may wait in host memory while the GPU caches some
/// matrices of each: those with as many matrices as the largest one.
pub fn tables(p: &KernelProgram) -> Vec<Table> {
    let all: Vec<_> = (may_wait(p).into_iter())
        .filter_map(|b| p.table(b))
        .collect();
    let largest = all.iter().max_by_key(|t| p.buffer(t.buf).bytes());
    let count = largest.map(|t| t.count);
    all.into_iter().filter(|t| Some(t.count) == count).collect()
}

/// Moves each copy of whole elements up until the matmuls after it take
/// `lead` times as long as the copy at [`BUS`] and [`GPU`], as long as `p` has
/// at most `room` transient bytes live with the memory of the copy. The
/// copies keep their order, so none waits for one that is needed later.
pub(crate) fn start_early(p: &KernelProgram, room: u64, lead: f64) -> KernelProgram {
    let mut live = liveness(p).bytes(p);
    // The copies that start before each kernel.
    let mut starts: Vec<Vec<usize>> = vec![Vec::new(); p.kernels.len()];
    let mut earliest = 0;
    for (i, k) in p.kernels.iter().enumerate() {
        let mut at = i;
        if let KernelBody::Fetch(Fetch { to, rows: None, .. }) = k.body {
            let bytes = aligned(p.buffer(to).bytes());
            let mut left = lead * bytes as f64 / BUS * GPU;
            // Kernel `at` runs at time `at + 1`.
            while left > 0.0 && at > earliest && live[at] + bytes <= room {
                at -= 1;
                left -= operations(&p.kernels[at]);
                live[at + 1] += bytes;
            }
            earliest = at;
        }
        starts[at].push(i);
    }
    let order = starts.into_iter().enumerate().flat_map(|(i, mut s)| {
        // The kernel itself comes after the copies that start before it.
        s.sort_by_key(|&k| (k == i, k));
        s
    });
    KernelProgram {
        kernels: order.map(|k| p.kernels[k].clone()).collect(),
        ..p.clone()
    }
}

/// The rows of `b` that `k` reads if it reads nothing else of it: those that
/// the elements of one input pick, if they are fewer than all.
fn picked(p: &KernelProgram, k: &Kernel, b: BufferId) -> Option<Rows> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let mut rows = None;
    for pass in &l.passes {
        let inner = [&l.outer[..], &pass.inner[..]].concat();
        for a in pass.accesses().filter(|a| a.buf == b) {
            let ix = a.index.as_ref()?;
            let at = index_load(pass, a)?;
            let input = p.buffer(at.buf);
            let stays = Access {
                index: None,
                ..a.clone()
            };
            let (lo, hi) = span(&stays, &inner, 0);
            // The host does not hold a value that another card passes.
            let ok = p.inputs.contains(&at.buf)
                && !input.name.starts_with(CROSS)
                && ix.stride as usize * ix.bound == p.buffer(b).elems
                && (ix.stride as usize).is_multiple_of(QBLOCK)
                && (0 <= lo && hi <= ix.stride)
                && input.elems < ix.bound;
            let this = Rows {
                at: at.buf,
                bound: ix.bound,
            };
            if !ok || rows.is_some_and(|r| r != this) {
                return None;
            }
            rows = Some(this);
        }
    }
    rows
}

/// The load of the index of `a` in its pass, unless it has an index too.
fn index_load<'a>(pass: &'a Pass, a: &Access) -> Option<&'a Access> {
    let reg = a.index.as_ref()?.reg;
    pass.insts.iter().find_map(|(r, i)| match i {
        Inst::Load(at) if *r == reg && at.index.is_none() => Some(at),
        _ => None,
    })
}

/// Makes `l` read row `i` of `b` where it read the row that element `i` of
/// the input `at` picks.
fn read_in_order(l: &mut LoopNest, b: BufferId, at: BufferId) {
    for pass in &mut l.passes {
        let old = pass.clone();
        for a in pass.accesses_mut().filter(|a| a.buf == b) {
            let from = index_load(&old, a).expect("`picked` found it");
            debug_assert_eq!(from.buf, at);
            let row = a.index.take().expect("`picked` found it").stride;
            a.offset += from.offset * row;
            for (s, i) in a.strides.iter_mut().zip(&from.strides) {
                *s += i * row;
            }
        }
    }
}

/// The elements of param `b` that `k` reads, up to whole blocks of
/// quantized values.
fn elems(p: &KernelProgram, k: &Kernel, b: BufferId) -> Range<usize> {
    let spans = || spans(p, k).into_iter().filter(|s| s.0 == b).map(|s| s.1);
    let first = spans().map(|s| s.0).min().unwrap_or(0) as usize;
    let end = spans().map(|s| s.1).max().unwrap_or(0) as usize;
    let all = p.buffer(b).elems;
    first / QBLOCK * QBLOCK..end.next_multiple_of(QBLOCK).min(all)
}

/// Makes `k` read element `i` of `b` at `i - by`.
fn shift(k: &mut Kernel, b: BufferId, by: usize) {
    match &mut k.body {
        KernelBody::Loop(l) => {
            let accesses = l.passes.iter_mut().flat_map(Pass::accesses_mut);
            for a in accesses.filter(|a| a.buf == b) {
                a.offset -= by as isize;
            }
        }
        KernelBody::Gemm(g) => {
            for m in [&mut g.a, &mut g.b].into_iter().filter(|m| m.buf == b) {
                m.offset -= by;
            }
        }
        KernelBody::Conv(_) | KernelBody::Fetch(_) | KernelBody::Attention(_) => {}
    }
}
