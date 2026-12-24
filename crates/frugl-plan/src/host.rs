//! Frozen weights that wait in host memory while a step runs.
//!
//! The host holds every param from the start, since it reads the weights file
//! there. So a frozen weight need not be on the GPU for the whole step: a
//! [`Fetch`] copies the part that a kernel reads, such as one layer of a
//! stack, just before that kernel, and nothing is ever copied back.

use crate::fit::Fit;
use crate::inplace::spans;
use crate::report::fmt_bytes;
use frugl_ir::{DType, QBLOCK};
use frugl_sched::{BufKind, Buffer, BufferId, Fetch, Kernel, KernelBody, KernelProgram, Pass};
use std::fmt;
use std::ops::Range;

/// What waits in host memory in a planned step.
#[derive(Clone, PartialEq, Debug)]
pub struct Hosted {
    /// The names of the params, in the order of the program.
    pub names: Vec<String>,
    pub bytes: u64,
    /// The bytes that a step copies to the GPU.
    pub copied: u64,
}

impl Hosted {
    pub(crate) fn of(p: &KernelProgram) -> Hosted {
        let copied = p.kernels.iter().map(|k| match &k.body {
            KernelBody::Fetch(f) => p.buffer(f.to).bytes(),
            _ => 0,
        });
        Hosted {
            names: p.host.iter().map(|&b| p.buffer(b).name.clone()).collect(),
            bytes: p.host.iter().map(|&b| p.buffer(b).bytes()).sum(),
            copied: copied.sum(),
        }
    }

    /// The seconds that the copies of a step take at 12 GB/s, which PCIe 3.0
    /// x16 gives a GPU.
    pub fn seconds(&self) -> f64 {
        self.copied as f64 / 12e9
    }
}

impl fmt::Display for Hosted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "frozen weights in host memory: {} of {}\n  \
             {} copied to the GPU per step, which takes {:.2} s at 12 GB/s",
            fmt_bytes(self.bytes),
            self.names.join(", "),
            fmt_bytes(self.copied),
            self.seconds()
        )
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
/// that read the same elements one after another share it.
pub(crate) fn wait_on_host(p: &mut KernelProgram, names: &[String]) {
    let mut host = may_wait(p);
    host.retain(|&b| names.contains(&p.buffer(b).name));
    // The elements in the window of each param and the temp that holds them.
    let mut windows: Vec<Option<(Range<usize>, BufferId)>> = vec![None; host.len()];
    for mut k in std::mem::take(&mut p.kernels) {
        let reads = k.reads();
        for (&b, window) in host.iter().zip(&mut windows) {
            if !reads.contains(&b) {
                continue;
            }
            let read = elems(p, &k, b);
            let holds =
                |(w, _): &(Range<usize>, BufferId)| w.start <= read.start && read.end <= w.end;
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
                p.kernels.push(Kernel {
                    label: format!("fetch {}", p.buffers[b.index()].name),
                    body: KernelBody::Fetch(Fetch {
                        from: b,
                        first: read.start,
                        to,
                    }),
                    origin: k.origin.clone(),
                    nodes: Vec::new(),
                });
                *window = Some((read, to));
            }
            let (w, to) = window.as_ref().unwrap();
            shift(&mut k, b, w.start);
            k.rename(b, *to);
        }
        p.kernels.push(k);
    }
    p.host = host;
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
        KernelBody::Conv(_) | KernelBody::Fetch(_) => {}
    }
}
