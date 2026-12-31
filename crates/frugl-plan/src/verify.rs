//! A check of any layout against its program that shares no code with the
//! planner, so that a mistake there does not hide itself here.

use frugl_sched::{
    Access, Arena, BufferId, Inst, Kernel, KernelBody, KernelProgram, Layout, LoopNest, Pass,
    Target, Way,
};
use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, PartialEq, Debug)]
pub struct VerifyError(pub String);

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for VerifyError {}

/// Checks that `layout` is safe for `p`:
///
/// - every buffer has a place, those that wait in host memory in the host
///   arena, other persistent buffers in the persistent arena and all others
///   in the transient arena.
/// - every offset is a multiple of [`Target::align`] and every buffer fits in its
///   arena.
/// - no two buffers of the persistent or the host arena share a byte.
/// - every kernel that reads a transient buffer runs after one that wrote it
///   and before another buffer is written over it. This replays the step: the
///   caller writes the inputs and scalars, each kernel reads and writes its
///   buffers in order and the caller reads the outputs. A write takes its
///   bytes from the buffers that held them and nothing may use a buffer
///   after it lost bytes.
/// - a kernel that writes over a buffer it reads loads each element before
///   it stores there.
/// - only copies from and to the GPU use the host arena, each within its
///   buffer, or if the GPU caches matrices of it, only GEMMs that pick those,
///   and the cache holds all that one of them picks. Without any copy, as on
///   a CPU, kernels may read there what lies on the disk.
/// - until a copy to the host has landed no kernel writes what it reads and no
///   copy reads what it writes, and every one lands before the step ends. None
///   writes what a copy to the GPU may still read.
///
/// It takes the kernels of the program and their order as they are.
/// [`verify_order`](crate::verify_order) checks those.
///
/// Returns the first problem found.
pub fn verify(p: &KernelProgram, layout: &Layout) -> Result<(), VerifyError> {
    verify_for(p, layout, Target::Cpu)
}

/// As [`verify`], for a layout that [`plan_for`](crate::plan_for) made for
/// `target`: on a chip a multiple of 4 is aligned.
pub fn verify_for(p: &KernelProgram, layout: &Layout, target: Target) -> Result<(), VerifyError> {
    let err = |m: String| Err(VerifyError(m));
    if layout.place.len() != p.buffers.len() {
        return err(format!(
            "layout places {} buffers, the program has {}",
            layout.place.len(),
            p.buffers.len()
        ));
    }
    let mut step = Step {
        p,
        layout,
        holders: BTreeMap::new(),
        state: vec![State::Unwritten; p.buffers.len()],
        to_host: Vec::new(),
        to_gpu: Vec::new(),
        in_place: p.disk == p.host.len()
            && !p
                .kernels
                .iter()
                .any(|k| matches!(k.body, KernelBody::Fetch(_))),
    };
    let mut persistent = Vec::new();
    for (b, buf) in p.buffers.iter().enumerate() {
        let (arena, off) = layout.place[b];
        let (want, size) = if p.host.contains(&BufferId(b as u32)) {
            (Arena::Host, layout.host_bytes)
        } else if buf.kind.is_persistent() {
            (Arena::Persistent, layout.persistent_bytes)
        } else {
            (Arena::Transient, layout.transient_bytes)
        };
        let name = || step.name(b);
        if arena != want {
            return err(format!("{} is in the {arena:?} arena", name()));
        }
        if off % target.align() != 0 {
            return err(format!("{} is at offset {off}, not aligned", name()));
        }
        let (count, elems) = p.held(BufferId(b as u32));
        let end = off + buf.dtype.bytes(count * elems);
        if end > size {
            return err(format!(
                "{} ends at {end}, past the end of the {arena:?} arena ({size} bytes)",
                name()
            ));
        }
        if want != Arena::Transient && end > off {
            persistent.push((arena == Arena::Host, off, end, b));
        }
    }
    persistent.sort_unstable();
    if let Some(w) = persistent
        .windows(2)
        .find(|w| w[1].0 == w[0].0 && w[1].1 < w[0].2)
    {
        let [a, b] = [w[0].3, w[1].3].map(|b| step.place(b));
        return err(format!("{a} overlaps {b}"));
    }

    if p.cache > 0 {
        let tables: Option<Vec<_>> = p.host.iter().map(|&b| p.table(b)).collect();
        let tables = tables.unwrap_or_default();
        let count = tables.first().map_or(0, |t| t.count);
        if count == 0 || tables.iter().any(|t| t.count != count) {
            return err("the params in host memory are no tables of as many matrices".into());
        }
        let picks = tables.iter().map(|t| t.picks).max().unwrap_or(0);
        if !(picks..=count).contains(&p.cache) {
            return err(format!(
                "the cache holds {} of {count} matrices and a GEMM picks {picks}",
                p.cache
            ));
        }
    }

    for b in p.inputs.iter().chain(&p.scalars) {
        step.write(b.index(), "the caller");
    }
    for (i, k) in p.kernels.iter().enumerate() {
        step.run(k, &format!("k{i}"))?;
    }
    if let Some((from, _)) = step.to_host.first() {
        let from = step.name(from.index());
        return err(format!("the step ends before {from} has landed"));
    }
    for (_, b) in &p.outputs {
        step.uses(b.index(), "the caller", false)?;
    }
    Ok(())
}

/// What a transient buffer holds at some point of the step.
#[derive(Clone)]
enum State {
    Unwritten,
    Held,
    /// The named writer stored another buffer over it.
    Lost(String, usize),
}

struct Step<'p> {
    p: &'p KernelProgram,
    layout: &'p Layout,
    /// The end and the buffer of each range of the transient arena that
    /// holds a buffer, by its start. No two of them overlap.
    holders: BTreeMap<u64, (u64, usize)>,
    state: Vec<State>,
    /// The copies to the host that have not landed.
    to_host: Vec<(BufferId, BufferId)>,
    /// The copies to the GPU that no kernel has waited for.
    to_gpu: Vec<(BufferId, BufferId)>,
    /// Whether kernels read the host arena where it is.
    in_place: bool,
}

impl Step<'_> {
    fn name(&self, b: usize) -> String {
        format!("{} `{}`", BufferId(b as u32), self.p.buffers[b].name)
    }

    fn range(&self, b: usize) -> (u64, u64) {
        let off = self.layout.place[b].1;
        (off, off + self.p.buffers[b].bytes())
    }

    fn place(&self, b: usize) -> String {
        let (off, end) = self.range(b);
        format!("{} at [{off}, {end})", self.name(b))
    }

    fn transient(&self, b: usize) -> bool {
        self.layout.place[b].0 == Arena::Transient
    }

    /// Checks that `by` finds in `b` what was written there. Only a kernel
    /// that `fills` it may find nothing.
    fn uses(&self, b: usize, by: &str, fills: bool) -> Result<(), VerifyError> {
        Err(VerifyError(match &self.state[b] {
            State::Unwritten if !self.p.buffers[b].kind.is_persistent() && !fills => {
                format!("{by} reads {} before any kernel writes it", self.name(b))
            }
            State::Lost(writer, over) => format!(
                "{} overlaps {}, which {writer} writes before {by} uses {}",
                self.place(b),
                self.place(*over),
                self.name(b)
            ),
            _ => return Ok(()),
        }))
    }

    fn write(&mut self, b: usize, by: &str) {
        let (off, end) = self.range(b);
        let held = matches!(self.state[b], State::Held);
        self.state[b] = State::Held;
        if held || !self.transient(b) || off == end {
            return;
        }
        while let Some((&at, &(until, old))) = self.holders.range(..end).next_back()
            && until > off
        {
            self.holders.remove(&at);
            self.state[old] = State::Lost(by.to_string(), b);
        }
        self.holders.insert(off, (end, b));
    }

    /// Runs the kernel `k`, called `by`.
    fn run(&mut self, k: &Kernel, by: &str) -> Result<(), VerifyError> {
        let (reads, writes) = touched(k);
        let waits = |b: &&BufferId| self.layout.place[b.index()].0 == Arena::Host;
        (self.to_gpu).retain(|c| !reads.contains(&c.1) && !writes.contains(&c.1));
        if let KernelBody::Fetch(f) = &k.body {
            let [from, to] = [f.from, f.to].map(|b| self.p.buffer(b).elems);
            let there = self.to_host.iter().position(|c| *c == (f.from, f.to));
            let bad = match f.way {
                Way::ToGpu => self.to_host.iter().any(|c| c.1 == f.from),
                Way::ToHost => {
                    let read = self.to_gpu.iter().any(|c| c.0 == f.to);
                    read || !waits(&&f.to) || waits(&&f.from) || f.first + from > to
                }
                Way::Landed => there.is_none(),
            };
            if bad {
                let [from, to] = [f.from, f.to].map(|b| self.name(b.index()));
                return Err(VerifyError(format!(
                    "{by} copies {from} to {to}, which is not ready"
                )));
            }
            match f.way {
                Way::ToGpu => self.to_gpu.push((f.from, f.to)),
                Way::ToHost => self.to_host.push((f.from, f.to)),
                Way::Landed => drop(self.to_host.remove(there.unwrap())),
            }
            // The host checks what the input holds when the step runs.
            let fits = match f.rows {
                Some(r) => {
                    let picks = self.p.buffer(r.at).elems;
                    self.p.inputs.contains(&r.at) && f.first == 0 && from / r.bound * picks == to
                }
                None => f.first + to <= from,
            };
            if f.way == Way::ToGpu && (!waits(&&f.from) || !fits) {
                let b = self.name(f.from.index());
                return Err(VerifyError(format!("{by} copies what {b} does not hold")));
            }
        } else if let Some(b) = reads
            .iter()
            .find(waits)
            .filter(|_| !self.in_place)
            .or(writes.iter().find(waits))
            && self.p.cache == 0
        {
            let b = self.name(b.index());
            return Err(VerifyError(format!(
                "{by} uses {b}, which waits on the host"
            )));
        }
        if let Some(c) = self.to_host.iter().find(|c| writes.contains(&c.0)) {
            let b = self.name(c.0.index());
            return Err(VerifyError(format!("{by} writes {b} before it has landed")));
        }
        for b in reads.iter().chain(&writes) {
            self.uses(b.index(), by, !reads.contains(b) || fills(k, *b))?;
        }
        for w in writes.iter().filter(|w| self.transient(w.index())) {
            let (off, end) = self.range(w.index());
            for x in reads.iter().chain(&writes) {
                let (from, to) = self.range(x.index());
                let shared = x != w && self.transient(x.index()) && from < end && off < to;
                if shared && (writes.contains(x) || !self.loads_first(k, *x, *w)) {
                    let [x, w] = [x, w].map(|b| self.place(b.index()));
                    return Err(VerifyError(format!("{x} overlaps {w} in {by}")));
                }
            }
        }
        for w in &writes {
            self.write(w.index(), by);
        }
        Ok(())
    }

    /// True if the kernel `k` loads every element of `a` before it stores to
    /// `b` over it. Its outer iterations may run in any order, so none may
    /// store where another one loads. Within one, a pass before the store
    /// may load anything and the pass of the store only the element that the
    /// same iteration stores.
    fn loads_first(&self, k: &Kernel, a: BufferId, b: BufferId) -> bool {
        let KernelBody::Loop(l) = &k.body else {
            return false;
        };
        l.passes.iter().enumerate().all(|(i, pass)| {
            let mut loads = pass.insts.iter().filter_map(|(_, inst)| match inst {
                Inst::Load(x) if x.buf == a => Some(self.reach(l, pass, x)),
                _ => None,
            });
            pass.limit.is_none_or(|limit| limit.buf != a)
                && loads.all(|x| {
                    (l.passes.iter().enumerate()).all(|(j, pass)| {
                        let mut stores = pass.stores.iter().filter(|s| s.access.buf == b);
                        stores.all(|s| {
                            let y = self.reach(l, pass, &s.access);
                            let row = x.end.max(y.end) - x.start.min(y.start);
                            x.outer == y.outer
                                && apart(&y.outer, row)
                                && (i < j
                                    || i == j && x == y && !y.indexed && apart(&y.inner, y.size))
                        })
                    })
                })
        })
    }

    /// The bytes that access `a` of a pass of `l` reaches.
    fn reach(&self, l: &LoopNest, pass: &Pass, a: &Access) -> Reach {
        let size = self.p.buffer(a.buf).dtype.size() as i64;
        let at = self.range(a.buf.index()).0 as i64 + a.offset as i64 * size;
        let (outer, inner) = a.strides.split_at(l.outer.len());
        let loops = |strides: &[isize], extents: &[usize]| -> Vec<(i64, i64)> {
            let loops = strides.iter().zip(extents);
            let loops = loops.map(|(&s, &n)| (s as i64 * size, n as i64));
            loops.filter(|&(_, n)| n > 1).collect()
        };
        let mut inner = loops(inner, &pass.inner);
        // A runtime index may have any value below its bound.
        let index = a.index.as_ref().map(|ix| (ix.stride, ix.bound));
        inner.extend(index.iter().flat_map(|&(s, n)| loops(&[s], &[n])));
        let far = |to: fn(i64) -> i64| inner.iter().map(|&(s, n)| to(s * (n - 1))).sum::<i64>();
        Reach {
            size,
            start: at + far(|s| s.min(0)),
            end: at + size + far(|s| s.max(0)),
            outer: loops(outer, &l.outer),
            indexed: index.is_some(),
            inner,
        }
    }
}

/// What an access reaches: the bytes from `start` to `end` in the first
/// outer iteration, elements of `size` bytes, and the bytes from one
/// iteration of each loop to the next with the number of its iterations.
#[derive(PartialEq)]
struct Reach {
    size: i64,
    start: i64,
    end: i64,
    outer: Vec<(i64, i64)>,
    inner: Vec<(i64, i64)>,
    indexed: bool,
}

/// True if ranges of `width` bytes, one for each iteration of `loops`, do not
/// overlap.
fn apart(loops: &[(i64, i64)], width: i64) -> bool {
    let mut loops: Vec<(i64, i64)> = loops.iter().map(|&(s, n)| (s.abs(), n)).collect();
    loops.sort_unstable();
    let mut taken = width;
    loops.iter().all(|&(s, n)| {
        let ok = s >= taken;
        taken += s * (n - 1);
        ok
    })
}

/// True if the kernel `k` stores new values in `b` itself, as a scan does in
/// the state that it then reads.
fn fills(k: &Kernel, b: BufferId) -> bool {
    let KernelBody::Loop(l) = &k.body else {
        return false;
    };
    let mut stores = l.passes.iter().flat_map(|pass| &pass.stores);
    stores.any(|s| s.access.buf == b && !s.accumulate)
}

/// The buffers that `k` reads and those that it writes, each once.
fn touched(k: &Kernel) -> (Vec<BufferId>, Vec<BufferId>) {
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    match &k.body {
        KernelBody::Loop(l) => {
            for pass in &l.passes {
                reads.extend(pass.limit.map(|l| l.buf));
                reads.extend(pass.insts.iter().filter_map(|(_, inst)| match inst {
                    Inst::Load(a) => Some(a.buf),
                    _ => None,
                }));
                let sums = pass.stores.iter().filter(|s| s.accumulate);
                reads.extend(sums.map(|s| s.access.buf));
                writes.extend(pass.stores.iter().map(|s| s.access.buf));
            }
        }
        KernelBody::Gemm(g) => {
            reads.extend([g.a.buf, g.b.buf]);
            reads.extend((g.beta != 0.0).then_some(g.c.buf));
            reads.extend([g.n_limit, g.k_limit].into_iter().flatten().map(|l| l.buf));
            reads.extend(g.pick.map(|i| i.buf));
            reads.extend(g.factors);
            writes.push(g.c.buf);
        }
        KernelBody::Conv(c) => {
            reads.extend(c.args.map(|a| a.0));
            writes.push(c.out);
            writes.extend(c.room);
        }
        KernelBody::Fetch(f) => {
            reads.push(f.from);
            writes.extend((f.way != Way::Landed).then_some(f.to));
        }
        KernelBody::Attention(a) => {
            reads.extend(a.parts.iter().flat_map(|(q, k, _)| [q.buf, k.buf]));
            reads.extend(a.masks.iter().map(|m| m.buf));
            reads.extend([a.v.buf, a.limit.buf]);
            writes.push(a.c.buf);
        }
        KernelBody::Masked(a) => {
            reads.extend(a.reads.iter().map(|m| m.buf));
            reads.extend(a.writes.iter().filter(|w| w.1).map(|w| w.0.buf));
            writes.extend(a.writes.iter().map(|w| w.0.buf));
        }
    }
    for v in [&mut reads, &mut writes] {
        v.sort_unstable();
        v.dedup();
    }
    (reads, writes)
}
