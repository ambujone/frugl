//! Frozen weights, optimizer states and gradients that wait in host memory
//! while a step runs.
//!
//! The host holds every param from the start, since it reads the weights file
//! there. So a frozen weight need not be on the GPU for the whole step: a
//! [`Fetch`] copies the part that a kernel reads, such as one layer of a
//! stack, before that kernel, and nothing is ever copied back.
//!
//! The order of the reads is known before the run. So a copy starts as soon
//! as the plan has memory for it and goes on while earlier kernels run. Of an
//! embedding only the rows that the batch picks are copied.
//!
//! An optimizer state is on the GPU only while its param is updated. A copy
//! brings it before the update and another one takes the new values back. If
//! states wait, so does the gradient of a param that the model reads again
//! much earlier, as one that runs its layers in a loop does: it waits for the
//! rest of its sum. The copies back run next to the kernels and to the copies
//! to the GPU, and keep their memory until they have landed.
//!
//! The values of the forward pass that the backward pass reads much later, such
//! as the input of each layer, can wait in the same way (see [`VALUES`]). A step
//! on a long text keeps more of them than a GPU holds.

use crate::fit::Fit;
use crate::inplace::{span, spans};
use crate::live::{aligned, liveness};
use crate::report::fmt_bytes;
use frugl_ir::{CROSS, DType, Graph, Origin, Phase, QBLOCK};
use frugl_sched::{
    Access, BufKind, Buffer, BufferId, Fetch, Inst, Kernel, KernelBody, KernelProgram, LoopNest,
    Pass, Rows, Table, Way,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// What waits in host memory in a planned step.
#[derive(Clone, PartialEq, Debug)]
pub struct Hosted {
    /// The names of the params and states, in the order of the program.
    pub names: Vec<String>,
    pub bytes: u64,
    /// The part of `bytes` that is frozen weights.
    pub frozen: u64,
    /// The part of `bytes` that is values of the forward pass.
    pub values: u64,
    /// The bytes that a step copies to the GPU.
    pub copied: u64,
    /// The bytes that a step copies back.
    pub back: u64,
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

/// What stands in the names of what waits for all values that the step does not
/// use for [`LONG`] kernels. No param or state has a name with a space.
pub(crate) const VALUES: &str = "kept values";

impl Hosted {
    pub(crate) fn of(p: &KernelProgram) -> Hosted {
        let sum = |way: Way| -> u64 {
            let copies = p.kernels.iter().filter_map(|k| copied(k));
            copies
                .filter(|c| c.0 == way)
                .map(|c| p.buffer(c.1).bytes())
                .sum()
        };
        // A kernel that reads all of an embedding, such as the head of the
        // model, leaves it there for the others.
        let all_of = |b: BufferId| {
            p.kernels.iter().any(|k| {
                matches!(&k.body, KernelBody::Fetch(f) if f.from == b
                    && f.way == Way::ToGpu
                    && f.rows.is_none()
                    && p.buffer(f.to).elems == p.buffer(b).elems)
            })
        };
        let whole = p.kernels.iter().map(|k| match &k.body {
            KernelBody::Fetch(f) if f.way != Way::ToGpu => 0,
            KernelBody::Fetch(f) if f.rows.is_none() => p.buffer(f.to).bytes(),
            KernelBody::Fetch(f) if !all_of(f.from) => p.buffer(f.from).bytes(),
            _ => 0,
        });
        let bytes = |of: &dyn Fn(&Buffer) -> bool| -> u64 {
            let host = p.host.iter().map(|&b| p.buffer(b));
            host.filter(|b| of(b)).map(Buffer::bytes).sum()
        };
        Hosted {
            names: waiting(p),
            bytes: bytes(&|_| true),
            frozen: bytes(&|b| b.kind == BufKind::Param),
            values: bytes(&is_value),
            copied: sum(Way::ToGpu),
            back: sum(Way::ToHost),
            whole: whole.sum(),
            waits: waits(p, BUS, GPU),
        }
    }

    /// The names of the params and states.
    fn weights(&self) -> String {
        let names = self.names.iter().filter(|n| *n != VALUES);
        names.map(String::as_str).collect::<Vec<_>>().join(", ")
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
        let rest = self.bytes - self.frozen - self.values;
        if self.values > 0 {
            writeln!(
                f,
                "values for the backward pass in host memory: {}",
                fmt_bytes(self.values)
            )?;
        }
        match rest {
            0 if self.frozen == 0 => write!(
                f,
                "  {} copied to the GPU and {} back",
                fmt_bytes(self.copied),
                fmt_bytes(self.back)
            )?,
            0 if self.values > 0 => write!(
                f,
                "frozen weights in host memory: {} of {}\n  {} copied to the GPU and {} back",
                fmt_bytes(self.frozen),
                self.weights(),
                fmt_bytes(self.copied),
                fmt_bytes(self.back)
            )?,
            0 => write!(
                f,
                "frozen weights in host memory: {} of {}\n  {} copied to the GPU",
                fmt_bytes(self.bytes),
                self.weights(),
                fmt_bytes(self.copied)
            )?,
            rest => write!(
                f,
                "optimizer states and gradients in host memory: {} beside {} of frozen weights\n  \
                 {} copied to the GPU and {} back",
                fmt_bytes(rest),
                fmt_bytes(self.frozen),
                fmt_bytes(self.copied),
                fmt_bytes(self.back)
            )?,
        }
        write!(
            f,
            " per step. At 12 GB/s that takes {:.0} ms and the GPU waits for {:.1} ms of it",
            self.copied.max(self.back) as f64 / BUS * 1e3,
            self.waits * 1e3
        )
    }
}

/// The names of the params and states of `p` that wait in host memory, and
/// one for all values of the forward pass if they do.
pub fn waiting(p: &KernelProgram) -> Vec<String> {
    let host = p.host.iter().map(|&b| p.buffer(b));
    let values = host.clone().any(is_value).then(|| VALUES.to_string());
    let kept = host.filter(|b| b.kind.is_persistent());
    values
        .into_iter()
        .chain(kept.map(|b| b.name.clone()))
        .collect()
}

/// Whether `b` holds a value of the forward pass or a copy of one.
fn is_value(b: &Buffer) -> bool {
    b.kind == BufKind::Temp && b.origin.phase == Phase::Forward
}

/// The way of the copy that `k` starts, if it does, and its buffer on the GPU.
fn copied(k: &Kernel) -> Option<(Way, BufferId)> {
    match &k.body {
        KernelBody::Fetch(f) if f.way == Way::ToGpu => Some((f.way, f.to)),
        KernelBody::Fetch(f) if f.way == Way::ToHost => Some((f.way, f.from)),
        _ => None,
    }
}

/// The seconds that the kernels of `p` wait for copies from and to host memory
/// at `bus` bytes a second. The copies of each way run one after another and
/// next to those of the other way. A matmul takes its
/// operations at `gpu` a second. Any other kernel counts as no time, so a real
/// step gives the copies more time than this.
pub fn waits(p: &KernelProgram, bus: f64, gpu: f64) -> f64 {
    let (mut now, mut waited) = (0.0f64, 0.0);
    let mut free = [0.0f64; 2];
    let mut arrives: HashMap<BufferId, f64> = HashMap::new();
    for k in &p.kernels {
        if let Some((way, b)) = copied(k) {
            let free = &mut free[(way == Way::ToHost) as usize];
            *free = free.max(now) + p.buffer(b).bytes() as f64 / bus;
            arrives.insert(b, *free);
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

/// The names of the params and states of `p`, the program of `g`, that may wait
/// in host memory. A state of no param, such as a sum over batches, which
/// several GPUs exchange, stays.
pub(crate) fn names(p: &KernelProgram, g: &Graph) -> Vec<String> {
    let name = |b: BufferId| p.buffer(b).name.clone();
    let of_param: HashSet<&str> = (g.states.iter())
        .filter(|s| s.param.is_some())
        .map(|s| &*s.name)
        .collect();
    let states = states(p).into_iter().map(name);
    let states = states.filter(|n| of_param.contains(&**n));
    may_wait(p).into_iter().map(name).chain(states).collect()
}

/// The names of the params and states that wait in `every`, with the least
/// copied for what it frees first and then the smallest first. Each frees its
/// size less its window at the peak.
pub(crate) fn by_cost(every: &Fit) -> Vec<String> {
    let p = &every.program;
    let live = every.plan.liveness.peak(p).live;
    // The bytes of the windows of each at the peak, and of all its copies.
    let mut windows: HashMap<BufferId, (u64, u64)> = HashMap::new();
    for k in &p.kernels {
        if let KernelBody::Fetch(f) = &k.body
            && let Some((way, window)) = copied(k)
        {
            let of = windows.entry(if way == Way::ToGpu { f.from } else { f.to });
            let (at_peak, all) = of.or_default();
            let bytes = p.buffer(window).bytes();
            *all += bytes;
            *at_peak += if way == Way::ToGpu && live.contains(&window) {
                bytes
            } else {
                0
            };
        }
    }
    let mut all: Vec<_> = (p.host.iter())
        .filter(|&&b| p.buffer(b).kind.is_persistent())
        .map(|b| {
            let (at_peak, copied) = windows.get(b).copied().unwrap_or_default();
            let b = p.buffer(*b);
            (b.name.clone(), b.bytes().saturating_sub(at_peak), copied)
        })
        .collect();
    all.sort_by(|a, b| {
        let cost = |x: &(String, u64, u64)| x.2 as f64 / x.1.max(1) as f64;
        cost(a).total_cmp(&cost(b)).then(a.1.cmp(&b.1))
    });
    all.into_iter().map(|x| x.0).collect()
}

/// The params of `p` that may wait in host memory: those stored in bf16, f16,
/// q8 or q4 that the step does not write. An output that is a param is a copy.
pub(crate) fn may_wait(p: &KernelProgram) -> Vec<BufferId> {
    let written: HashSet<BufferId> = p.kernels.iter().flat_map(|k| k.writes()).collect();
    let ok = |b: &BufferId| {
        let buf = p.buffer(*b);
        buf.kind == BufKind::Param
            && !written.contains(b)
            && (matches!(buf.dtype, DType::BF16 | DType::F16) || buf.dtype.is_quantized())
    };
    p.persistent.iter().copied().filter(ok).collect()
}

/// The states of `p` that may wait in host memory: those that only kernels of
/// the updates use.
fn states(p: &KernelProgram) -> Vec<BufferId> {
    let mut other = HashSet::new();
    for k in p.kernels.iter().filter(|k| k.origin.phase != Phase::Update) {
        other.extend(k.reads());
        other.extend(k.writes());
    }
    let state = |b: &BufferId| p.buffer(*b).kind == BufKind::State && !other.contains(b);
    p.persistent.iter().copied().filter(state).collect()
}

/// Lets the params and states `names` of `p` wait in host memory, the values of
/// the forward pass if [`VALUES`] is one of them and, with any state, the
/// gradients that [`put_back`] finds. Each param has one window on
/// the GPU at a time, a temp with the elements that a kernel reads. Kernels
/// that read the same elements one after another share it. Each copy comes
/// just before the first of them. [`start_early`] moves it up.
pub(crate) fn wait_on_host(p: &mut KernelProgram, names: &[String]) {
    // They come first, so that weights may follow in another call.
    if names.iter().any(|n| n == VALUES) {
        let mut read = vec![false; p.buffers.len()];
        for k in p
            .kernels
            .iter()
            .filter(|k| k.origin.phase != Phase::Forward)
        {
            k.reads().iter().for_each(|b| read[b.index()] = true);
        }
        put_back(p, &[], |i, b| read[i] && is_value(b) && b.bytes() >= LARGE);
    }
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
                let copy = fetch(p, Way::ToGpu, (b, read.start, to), rows, &k.origin);
                p.kernels.push(Arc::new(copy));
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
    p.host.extend(host);
    let mut states = states(p);
    states.retain(|&b| names.contains(&p.buffer(b).name));
    if !states.is_empty() {
        put_back(p, &states, |_, b| {
            b.kind == BufKind::Temp && b.origin.phase == Phase::Backward && b.bytes() >= SMALL
        });
    }
}

/// The most kernels between two uses of a state for which it stays on the GPU.
const PAUSE: usize = 16;

/// The same for a gradient and a value. The layers that run between the parts
/// of a sum have more kernels than this, and the ops of one gradient fewer.
const LONG: usize = 256;

/// The least bytes of a gradient that waits.
const SMALL: u64 = 1 << 10;

/// The least bytes of a value that waits.
const LARGE: u64 = 1 << 20;

/// Lets `states` wait in host memory, and each temp that `may` gives while more
/// than [`LONG`] kernels do not use it. Each run of kernels that use one gets a
/// window with what they use, a copy to it before the first kernel and, if
/// they write it, one back after the last.
fn put_back(p: &mut KernelProgram, states: &[BufferId], may: impl Fn(usize, &Buffer) -> bool) {
    let buffers = p.buffers.iter().enumerate();
    let mut waits: Vec<bool> = buffers.map(|(i, b)| may(i, b)).collect();
    p.outputs.iter().for_each(|o| waits[o.1.index()] = false);
    // What an earlier call copies stays where it is.
    for k in &p.kernels {
        if let KernelBody::Fetch(f) = &k.body {
            (waits[f.from.index()], waits[f.to.index()]) = (false, false);
        }
    }
    states.iter().for_each(|b| waits[b.index()] = true);
    // The kernels that use each and the elements that they use.
    let mut uses: Vec<Vec<(usize, Range<usize>)>> = vec![Vec::new(); p.buffers.len()];
    for (i, k) in p.kernels.iter().enumerate() {
        let mut used = k.reads();
        used.extend(k.writes());
        used.sort_unstable();
        used.dedup();
        for b in used.into_iter().filter(|b| waits[b.index()]) {
            let all = match p.buffer(b).kind {
                BufKind::State => elems(p, k, b),
                _ => 0..p.buffer(b).elems,
            };
            uses[b.index()].push((i, all));
        }
    }
    p.host.extend(states);
    let mut before = vec![Vec::new(); p.kernels.len()];
    let mut after = before.clone();
    for (b, uses) in uses.into_iter().enumerate() {
        let b = BufferId(b as u32);
        let grad = p.buffer(b).kind == BufKind::Temp;
        let most = if grad { LONG } else { PAUSE };
        let runs: Vec<_> = uses.chunk_by(|x, y| y.0 - x.0 <= most).collect();
        if grad && runs.len() < 2 {
            continue;
        }
        let home = if grad { like(p, b, uses[0].1.end) } else { b };
        for (i, run) in runs.iter().enumerate() {
            let (first, last) = (run[0].0, run[run.len() - 1].0);
            let start = run.iter().map(|u| u.1.start).min().unwrap_or(0);
            let end = run.iter().map(|u| u.1.end).max().unwrap_or(0);
            let made_here = grad && i == 0;
            let window = if made_here {
                b
            } else {
                like(p, b, end - start)
            };
            let written = run.iter().any(|u| p.kernels[u.0].writes_to(b));
            for &(k, _) in run.iter() {
                let k = Arc::make_mut(&mut p.kernels[k]);
                shift(k, b, start);
                k.rename(b, window);
            }
            let origin = |k: usize| &p.kernels[k].origin;
            if !made_here {
                let copy = (home, start, window);
                before[first].push(Arc::new(fetch(p, Way::ToGpu, copy, None, origin(first))));
            }
            if written && !(grad && i + 1 == runs.len()) {
                let copy = (window, start, home);
                let ways = [Way::ToHost, Way::Landed];
                after[last]
                    .extend(ways.map(|way| Arc::new(fetch(p, way, copy, None, origin(last)))));
            }
        }
        if grad {
            p.host.push(home);
        }
    }
    let kernels = std::mem::take(&mut p.kernels).into_iter();
    let all = before.into_iter().zip(kernels).zip(after);
    p.kernels = all
        .flat_map(|((before, k), after)| before.into_iter().chain([k]).chain(after))
        .collect();
}

/// A new temp of `elems` elements with the rest of `b`.
fn like(p: &mut KernelProgram, b: BufferId, elems: usize) -> BufferId {
    p.buffers.push(Buffer {
        kind: BufKind::Temp,
        elems,
        ..p.buffer(b).clone()
    });
    BufferId(p.buffers.len() as u32 - 1)
}

/// A copy that `way` tells of, `(from, first, to)`.
fn fetch(
    p: &KernelProgram,
    way: Way,
    (from, first, to): (BufferId, usize, BufferId),
    rows: Option<Rows>,
    origin: &Origin,
) -> Kernel {
    let (what, b) = match way {
        Way::ToGpu => ("fetch", from),
        Way::ToHost => ("put back", to),
        Way::Landed => ("landed", to),
    };
    Kernel {
        label: format!("{what} {}", p.buffer(b).name),
        body: KernelBody::Fetch(Fetch {
            way,
            from,
            first,
            to,
            rows,
        }),
        origin: origin.clone(),
        nodes: Vec::new(),
    }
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
/// copies keep their order, so none waits for one that is needed later. None
/// starts before what it copies has landed in host memory.
pub(crate) fn start_early(p: &KernelProgram, room: u64, lead: f64) -> KernelProgram {
    let mut live = liveness(p).bytes(p);
    // The copies that start before each kernel.
    let mut starts: Vec<Vec<usize>> = vec![Vec::new(); p.kernels.len()];
    let mut earliest = 0;
    let mut landed: HashMap<BufferId, usize> = HashMap::new();
    for (i, k) in p.kernels.iter().enumerate() {
        let mut at = i;
        if let KernelBody::Fetch(Fetch {
            way: Way::Landed,
            to,
            ..
        }) = k.body
        {
            landed.insert(to, i + 1);
        }
        if let KernelBody::Fetch(Fetch {
            way: Way::ToGpu,
            from,
            to,
            rows: None,
            ..
        }) = k.body
        {
            earliest = earliest.max(landed.get(&from).copied().unwrap_or(0));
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

/// Moves each [`Way::Landed`] down to where the matmuls after its copy have
/// taken as long as the copies back at [`BUS`] and [`GPU`], as long as `p` has
/// at most `room` transient bytes live with the memory of the copy.
pub(crate) fn land_late(p: &KernelProgram, room: u64) -> KernelProgram {
    let live = liveness(p).bytes(p);
    let (mut now, mut free, mut held) = (0.0f64, 0.0f64, 0);
    // The copies on their way: when each ends, its memory, the host's and
    // the kernel.
    let mut away: VecDeque<(f64, u64, BufferId, &Arc<Kernel>)> = VecDeque::new();
    let mut kernels = Vec::with_capacity(p.kernels.len());
    for (i, k) in p.kernels.iter().enumerate() {
        if let KernelBody::Fetch(f) = &k.body
            && f.way == Way::Landed
        {
            let bytes = aligned(p.buffer(f.from).bytes());
            away.push_back((free, bytes, f.to, k));
            held += bytes;
            continue;
        }
        let needs = |to: BufferId| matches!(&k.body, KernelBody::Fetch(f) if f.from == to);
        while let Some(&(end, bytes, ..)) = away.front()
            && (end <= now || live[i + 1] + held > room || away.iter().any(|a| needs(a.2)))
        {
            (now, held) = (now.max(end), held - bytes);
            kernels.extend(away.pop_front().map(|a| a.3.clone()));
        }
        if let Some((Way::ToHost, b)) = copied(k) {
            free = free.max(now) + p.buffer(b).bytes() as f64 / BUS;
        }
        now += operations(k) / GPU;
        kernels.push(k.clone());
    }
    kernels.extend(away.into_iter().map(|a| a.3.clone()));
    KernelProgram {
        kernels,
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

/// The elements of `b` that `k` uses, up to whole blocks of
/// quantized values.
fn elems(p: &KernelProgram, k: &Kernel, b: BufferId) -> Range<usize> {
    let spans = || spans(p, k).into_iter().filter(|s| s.0 == b).map(|s| s.1);
    let first = spans().map(|s| s.0).min().unwrap_or(0) as usize;
    let end = spans().map(|s| s.1).max().unwrap_or(0) as usize;
    let all = p.buffer(b).elems;
    first / QBLOCK * QBLOCK..end.next_multiple_of(QBLOCK).min(all)
}

/// Makes `k` use element `i` of `b` at `i - by`.
fn shift(k: &mut Kernel, b: BufferId, by: usize) {
    match &mut k.body {
        KernelBody::Loop(l) => {
            let accesses = l.passes.iter_mut().flat_map(Pass::accesses_mut);
            for a in accesses.filter(|a| a.buf == b) {
                a.offset -= by as isize;
            }
        }
        KernelBody::Gemm(g) => {
            let all = [&mut g.a, &mut g.b, &mut g.c];
            for m in all.into_iter().filter(|m| m.buf == b) {
                m.offset -= by;
            }
        }
        KernelBody::Conv(_)
        | KernelBody::Fetch(_)
        | KernelBody::Attention(_)
        | KernelBody::Masked(_) => {}
    }
}
