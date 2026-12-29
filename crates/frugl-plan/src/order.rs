//! A check of the kernels of a program against the schedule that it was made
//! from. As [`verify`](crate::verify) it shares no code with the planner but
//! [`each`], which runs the two halves of the check at the same time.

use crate::VerifyError;
use crate::each;
use frugl_sched::{
    Access, Attention, BufKind, BufferId, Conv, Fetch, Gemm, Indexed, Inst, Kernel, KernelBody,
    KernelProgram, Limit, LoopNest, Masked, Matrix, Pass, Reduction, Rows, Store, Way, one_to_one,
};
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

/// Checks that `p` computes what the schedule `from` does, where `p` is
/// `from` after passes that move kernels, write updates in place or let
/// weights wait in host memory: every output, param and state ends with the
/// same value. So each kernel that matters reads a buffer after the writes
/// that it needs and before the next one.
///
/// This runs both programs on names in place of numbers. The name of what a
/// kernel stores is a hash of its code and of the names of all that it reads,
/// and a plain copy keeps the name. A load of what an earlier pass of the same
/// kernel stored has the number of that store as its name. The order in `from`
/// is taken as right, and so is that every buffer has its own memory, which
/// [`verify`](crate::verify) checks.
///
/// Returns the first kernel that reads another value than in `from`.
pub fn verify_order(p: &KernelProgram, from: &KernelProgram) -> Result<(), VerifyError> {
    let both = each(&[from, p], |p| Names::of(p));
    let [want, got] = &both[..] else {
        unreachable!("two programs have the names of two")
    };
    if want.results(from) == got.results(p) {
        return Ok(());
    }
    let known: HashSet<u64> = want.kernels.iter().copied().collect();
    let other = got.kernels.iter().position(|k| !known.contains(k));
    Err(VerifyError(match other {
        Some(i) => format!(
            "k{i} `{}` reads other values than in the schedule",
            p.kernels[i].label
        ),
        None => "a result is not the one of the schedule".into(),
    }))
}

/// Elements `start..end` of a buffer that hold a part of the value `name`,
/// whose first element is or would be at `origin`.
#[derive(Copy, Clone)]
struct Part {
    start: isize,
    end: isize,
    origin: isize,
    name: u64,
}

/// What the buffers of a program hold.
struct Names {
    /// The parts of each buffer, in order and with no gap.
    buffers: Vec<Vec<Part>>,
    /// The name of what each kernel computes.
    kernels: Vec<u64>,
    /// The temps that hold rows of a param, one after another, with the param
    /// and what picks the rows.
    rows: HashMap<BufferId, (BufferId, Rows)>,
}

impl Names {
    /// After the last kernel of `p`.
    fn of(p: &KernelProgram) -> Names {
        let buffers = p.buffers.iter().map(|b| {
            // Nothing tells one unwritten temp from another.
            let name = (b.kind != BufKind::Temp).then_some(&b.name);
            vec![Part {
                start: 0,
                end: b.elems as isize,
                origin: 0,
                name: hash(&(b.kind, name)),
            }]
        });
        let mut names = Names {
            buffers: buffers.collect(),
            kernels: Vec::with_capacity(p.kernels.len()),
            rows: HashMap::new(),
        };
        for k in &p.kernels {
            names.run(p, k);
        }
        names
    }

    /// The outputs, params and states, in the order of `p`.
    fn results<'p>(&self, p: &'p KernelProgram) -> Vec<(&'p str, u64)> {
        let kept = p
            .buffers
            .iter()
            .zip(0..)
            .filter(|b| b.0.kind.is_persistent());
        (p.outputs.iter().map(|(name, b)| (name.as_str(), *b)))
            .chain(kept.map(|(b, i)| (b.name.as_str(), BufferId(i))))
            .map(|(name, b)| (name, self.read(b, 0, p.buffer(b).elems as isize)))
            .collect()
    }

    /// The parts of `start..end` of `b`, as seen from `start`.
    fn parts(&self, b: BufferId, start: isize, end: isize) -> impl Iterator<Item = Part> {
        let parts = &self.buffers[b.index()];
        let first = parts.partition_point(|x| x.end <= start);
        let parts = parts[first..].iter().take_while(move |x| x.start < end);
        parts.map(move |x| Part {
            start: x.start.max(start) - start,
            end: x.end.min(end) - start,
            origin: x.origin - start,
            name: x.name,
        })
    }

    /// The name of what `start..end` of `b` holds.
    fn read(&self, b: BufferId, start: isize, end: isize) -> u64 {
        let mut h = DefaultHasher::new();
        for x in self.parts(b, start, end) {
            (x.start, x.end, x.origin, x.name).hash(&mut h);
        }
        h.finish()
    }

    /// Puts `new`, parts as seen from `start`, in the place of `start..end`
    /// of `b`.
    fn write(&mut self, b: BufferId, start: isize, end: isize, new: Vec<Part>) {
        if start >= end {
            return;
        }
        let parts = &mut self.buffers[b.index()];
        let first = parts.partition_point(|x| x.end <= start);
        let last = parts.partition_point(|x| x.start < end);
        let before = parts[first..last].first().copied();
        let after = parts[first..last].last().copied();
        let before = before.filter(|x| x.start < start);
        let after = after.filter(|x| x.end > end);
        let new = new.into_iter().map(|x| Part {
            start: x.start + start,
            end: x.end + start,
            origin: x.origin + start,
            name: x.name,
        });
        let new = (before.map(|x| Part { end: start, ..x }).into_iter())
            .chain(new)
            .chain(after.map(|x| Part { start: end, ..x }));
        let new: Vec<Part> = new.collect();
        parts.splice(first..last, new);
    }

    /// The name of the rows of `from` that `rows` picks, as both are now.
    fn picked(&self, p: &KernelProgram, from: BufferId, rows: Rows) -> u64 {
        let all = |b: BufferId| self.read(b, 0, p.buffer(b).elems as isize);
        hash(&("rows", from, all(from), rows, all(rows.at)))
    }

    /// `l` with each read of rows that a copy put one after another as the
    /// read of the param that it stands for. Element `j * row + r` of such a
    /// temp is element `r` of the row that element `j` of the input picks. So
    /// a read of it is one of the param if the same pass loads element `j` and
    /// `r` stays inside the row. Any other read stays as it is.
    fn of_params(&self, p: &KernelProgram, l: &LoopNest) -> LoopNest {
        let mut l = l.clone();
        for pass in &mut l.passes {
            let extents = [&l.outer[..], &pass.inner[..]].concat();
            let loads = pass.insts.clone();
            for (_, inst) in &mut pass.insts {
                let Inst::Load(a) = inst else { continue };
                let Some(&(from, rows)) = self.rows.get(&a.buf) else {
                    continue;
                };
                // Neither the temp nor what it was made from has changed.
                let same = match &self.buffers[a.buf.index()][..] {
                    [all] => all.name == self.picked(p, from, rows),
                    _ => false,
                };
                if !same || a.index.is_some() {
                    continue;
                }
                let row = (p.buffer(from).elems / rows.bound) as isize;
                let read = loads.iter().find_map(|(reg, inst)| {
                    let Inst::Load(at) = inst else { return None };
                    if at.buf != rows.at || at.index.is_some() {
                        return None;
                    }
                    let strides = a.strides.iter().zip(&at.strides);
                    let strides: Vec<isize> = strides.map(|(s, i)| s - i * row).collect();
                    let offset = a.offset - at.offset * row;
                    let r = Range::new(from, offset, &strides, &extents);
                    (0 <= r.start && r.end <= row).then_some((*reg, offset, strides))
                });
                if let Some((reg, offset, strides)) = read {
                    let index = Indexed {
                        reg,
                        stride: row,
                        bound: rows.bound,
                    };
                    *a = Access {
                        buf: from,
                        offset,
                        strides,
                        index: Some(index),
                    };
                }
            }
        }
        l
    }

    fn run(&mut self, p: &KernelProgram, k: &Kernel) {
        if let KernelBody::Fetch(Fetch {
            way: Way::Landed, ..
        }) = k.body
        {
            return self.kernels.push(0);
        }
        if let KernelBody::Fetch(Fetch {
            from,
            to,
            rows: Some(rows),
            ..
        }) = k.body
        {
            let name = self.picked(p, from, rows);
            self.kernels.push(name);
            self.rows.insert(to, (from, rows));
            let end = p.buffer(to).elems as isize;
            let all = Part {
                start: 0,
                end,
                origin: 0,
                name,
            };
            return self.write(to, 0, end, vec![all]);
        }
        let plain;
        let k = match &k.body {
            KernelBody::Loop(l) if !self.rows.is_empty() => {
                plain = Kernel {
                    body: KernelBody::Loop(self.of_params(p, l)),
                    ..k.clone()
                };
                &plain
            }
            _ => k,
        };
        if let Some((a, b)) = copy(p, k) {
            let new = self.parts(a.buf, a.start, a.end).collect();
            self.kernels.push(self.read(a.buf, a.start, a.end));
            return self.write(b.buf, b.start, b.end, new);
        }
        let Touched {
            reads,
            writes,
            code: mut h,
        } = Touched::of(&k.body);
        for r in &reads {
            // The stores of the kernel that reach what it loads here.
            let shared = writes.iter().enumerate().filter(|(_, w)| {
                // The iteration that stores an element may load it first.
                let same =
                    w.whole && w.pass.is_some() && r.pass == w.pass && r.strides == w.strides;
                r.meets(w) && !(same && r.start == w.start && !r.indexed)
            });
            let shared: Vec<usize> = shared.map(|(i, _)| i).collect();
            // What an earlier pass has stored there, as the exps of a softmax
            // are. The buffer then holds nothing else that it could load.
            let own = (writes.iter().enumerate().rev())
                .find(|(_, w)| w.pass < r.pass && r.meets(w))
                .filter(|(_, w)| w.whole && w.start <= r.start && r.end <= w.end)
                .map(|(i, w)| (i, r.start - w.start, r.end - w.start));
            let name = own.is_none().then(|| self.read(r.buf, r.start, r.end));
            (p.buffer(r.buf).dtype, own, name, shared).hash(&mut h);
        }
        for (i, w) in writes.iter().enumerate() {
            // The earlier stores that it may overwrite, or be overwritten by
            // in a later iteration.
            let shared = (0..i).filter(|&j| w.meets(&writes[j]));
            (p.buffer(w.buf).dtype, shared.collect::<Vec<_>>()).hash(&mut h);
        }
        let name = h.finish();
        self.kernels.push(name);
        for (i, w) in writes.iter().enumerate() {
            // What the kernel leaves as it was is a part of the new value.
            let old = (!w.whole).then(|| self.read(w.buf, w.start, w.end));
            let new = Part {
                start: 0,
                end: w.end - w.start,
                origin: 0,
                name: hash(&(name, i, old)),
            };
            self.write(w.buf, w.start, w.end, vec![new]);
        }
    }
}

fn hash(x: &impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    x.hash(&mut h);
    h.finish()
}

/// The elements from `start` to `end` of a buffer, which an access reaches.
#[derive(Clone)]
struct Range {
    buf: BufferId,
    start: isize,
    end: isize,
    strides: Vec<isize>,
    /// Whether it reaches each of them once.
    whole: bool,
    indexed: bool,
    /// The pass of a loop kernel that makes the access.
    pass: Option<usize>,
}

impl Range {
    /// What `offset + sum(i[k] * strides[k])` reaches over loops of `extents`.
    fn new(buf: BufferId, offset: isize, strides: &[isize], extents: &[usize]) -> Range {
        let far = strides.iter().zip(extents);
        let far = far.map(|(&s, &n)| s * (n as isize - 1));
        let (down, up) = far.fold((0, 0), |(d, u), x| (d + x.min(0), u + x.max(0)));
        let count: usize = extents.iter().product();
        let (start, end) = match count {
            0 => (offset, offset),
            _ => (offset + down, offset + up + 1),
        };
        Range {
            buf,
            start,
            end,
            whole: end - start == count as isize && one_to_one(strides, extents),
            strides: strides.to_vec(),
            indexed: false,
            pass: None,
        }
    }

    fn meets(&self, w: &Range) -> bool {
        self.buf == w.buf && self.start < w.end && w.start < self.end
    }
}

/// What a kernel reads and what it writes, in the order of its code.
#[derive(Default)]
struct Touched {
    reads: Vec<Range>,
    writes: Vec<Range>,
    /// A hash of the code, without the buffers and offsets of its operands.
    code: DefaultHasher,
}

impl Touched {
    /// The patterns name every field, so that none is left out of the hash.
    fn of(body: &KernelBody) -> Touched {
        let mut t = Touched::default();
        std::mem::discriminant(body).hash(&mut t.code);
        match body {
            KernelBody::Loop(l) => t.nest(l),
            KernelBody::Gemm(g) => t.gemm(g),
            KernelBody::Conv(c) => {
                let Conv {
                    of,
                    x,
                    w,
                    stride,
                    args,
                    out,
                    room,
                } = c;
                (*of as u8, x, w, stride, room.is_some()).hash(&mut t.code);
                let [a, b, n] = c.elems();
                for (&(buf, at), n) in args.iter().zip([a, b]) {
                    t.reads.push(Range::new(buf, at as isize, &[1], &[n]));
                }
                t.writes.push(Range::new(*out, 0, &[1], &[n]));
                let room = room.map(|b| Range::new(b, 0, &[1], &[c.room_elems()]));
                t.writes.extend(room);
            }
            // [`copy`] takes these.
            KernelBody::Fetch(_) => {}
            KernelBody::Attention(a) => t.attention(a),
            KernelBody::Masked(a) => t.masked(a),
        }
        t
    }

    fn nest(&mut self, l: &LoopNest) {
        let LoopNest {
            outer,
            parallel,
            ordered,
            regs,
            passes,
        } = l;
        (outer, parallel, ordered, regs, passes.len()).hash(&mut self.code);
        for (i, pass) in passes.iter().enumerate() {
            let Pass {
                inner,
                limit,
                insts,
                reductions,
                stores,
                finite,
            } = pass;
            let sizes = (insts.len(), reductions.len(), stores.len());
            (inner, limit.is_some(), sizes, finite).hash(&mut self.code);
            self.reads.extend(limit.as_ref().map(at));
            let extents = [&outer[..], &inner[..]].concat();
            for (r, inst) in insts {
                (r, std::mem::discriminant(inst)).hash(&mut self.code);
                match inst {
                    Inst::Load(a) => {
                        let range = self.access(a, i, &extents);
                        self.reads.push(range);
                    }
                    Inst::Const(c) => c.to_bits().hash(&mut self.code),
                    Inst::Index(k) => k.hash(&mut self.code),
                    Inst::Unary(op, x) => (op, x).hash(&mut self.code),
                    Inst::Binary(op, x, y) => (op, x, y).hash(&mut self.code),
                    Inst::Select(c, x, y) => (c, x, y).hash(&mut self.code),
                    Inst::Cast(x) => x.hash(&mut self.code),
                    Inst::Random {
                        seed,
                        run,
                        step,
                        strides,
                    } => (seed, run, step, strides).hash(&mut self.code),
                }
            }
            for r in reductions {
                let Reduction {
                    acc,
                    op,
                    value,
                    wide,
                } = r;
                (acc, op, value, wide).hash(&mut self.code);
            }
            for s in stores {
                let Store {
                    access,
                    value,
                    accumulate,
                    checked,
                } = s;
                (value, accumulate, checked).hash(&mut self.code);
                let range = self.access(access, i, &extents);
                self.reads.extend(accumulate.then(|| range.clone()));
                self.writes.push(range);
            }
        }
    }

    /// What access `a` of pass `pass` over loops of `extents` reaches.
    fn access(&mut self, a: &Access, pass: usize, extents: &[usize]) -> Range {
        let Access {
            buf,
            offset,
            strides,
            index,
        } = a;
        strides.hash(&mut self.code);
        let index = index.as_ref().map(|ix| (ix.reg, ix.stride, ix.bound));
        index.hash(&mut self.code);
        let range = match index {
            None => Range::new(*buf, *offset, strides, extents),
            // A runtime index may have any value below its bound.
            Some((_, stride, bound)) => {
                let strides = [&strides[..], &[stride]].concat();
                let extents = [extents, &[bound]].concat();
                Range {
                    whole: false,
                    indexed: true,
                    ..Range::new(*buf, *offset, &strides, &extents)
                }
            }
        };
        Range {
            pass: Some(pass),
            ..range
        }
    }

    fn gemm(&mut self, g: &Gemm) {
        let Gemm {
            batch,
            m,
            n,
            k,
            ta,
            tb,
            a,
            b,
            c,
            alpha,
            beta,
            n_limit,
            k_limit,
            pick,
            factors,
        } = g;
        (batch, m, n, k, ta, tb).hash(&mut self.code);
        (alpha.to_bits(), beta.to_bits()).hash(&mut self.code);
        let picked = pick.map(|i| (i.stride, i.bound));
        let limits = (n_limit.is_some(), k_limit.is_some());
        (limits, picked, factors.is_some()).hash(&mut self.code);
        let turned = |(rows, cols), t| if t { (cols, rows) } else { (rows, cols) };
        // A batch of a GEMM with a pick may read any matrix of B.
        let picks = pick.map_or(*batch, |i| i.bound);
        let a = self.matrix(a, *batch, turned((*m, *k), *ta));
        let b = self.matrix(b, picks, turned((*k, *n), *tb));
        let c = self.matrix(c, *batch, (*m, *n));
        self.reads.extend([a, b]);
        self.reads.extend((*beta != 0.0).then(|| c.clone()));
        self.writes.push(c);
        self.reads.extend(n_limit.iter().chain(k_limit).map(at));
        let pick = pick.map(|i| (i, [i.stride as isize]));
        let pick = pick.map(|(i, s)| Range::new(i.buf, i.offset as isize, &s, &[*batch]));
        self.reads.extend(pick);
        self.reads
            .extend(factors.map(|f| Range::new(f, 0, &[1], &[2])));
    }

    fn attention(&mut self, a: &Attention) {
        let Attention {
            batch,
            m,
            n,
            keys,
            parts,
            scale,
            v,
            c,
            rows,
            masks,
            limit,
        } = a;
        (batch, m, n, keys, rows, scale.to_bits()).hash(&mut self.code);
        for (q, key, k) in parts {
            let q = self.matrix(q, *batch, (*m, *k));
            let key = self.matrix(key, *batch, (*keys, *k));
            self.reads.extend([q, key]);
        }
        let v = self.matrix(v, *batch, (*keys, *n));
        for mask in masks {
            let mask = self.access(mask, 0, &[&rows[..], &[*keys]].concat());
            self.reads.push(Range { pass: None, ..mask });
        }
        self.reads.extend([v, at(limit)]);
        let c = self.matrix(c, *batch, (*m, *n));
        self.writes.push(c);
    }

    fn masked(&mut self, a: &Masked) {
        let Masked {
            part,
            batch,
            m,
            keys,
            k,
            n,
            scale,
            batches,
            reads,
            writes,
        } = a;
        (part, batch, m, keys, k, n, scale.to_bits(), batches).hash(&mut self.code);
        let (of_reads, of_writes) = a.shapes();
        for (m, [n, rows, cols]) in reads.iter().zip(of_reads) {
            let read = self.matrix(m, n, (rows, cols));
            self.reads.push(read);
        }
        for ((m, adds), [n, rows, cols]) in writes.iter().zip(of_writes) {
            adds.hash(&mut self.code);
            let written = self.matrix(m, n, (rows, cols));
            self.reads.extend(adds.then(|| written.clone()));
            self.writes.push(written);
        }
    }

    fn matrix(&mut self, m: &Matrix, batch: usize, (rows, cols): (usize, usize)) -> Range {
        let Matrix {
            buf,
            dtype,
            offset,
            ld,
            batch_stride,
        } = m;
        (dtype, ld, batch_stride).hash(&mut self.code);
        let strides = [*batch_stride as isize, *ld as isize, 1];
        Range::new(*buf, *offset as isize, &strides, &[batch, rows, cols])
    }
}

/// The element that holds a limit.
fn at(l: &Limit) -> Range {
    Range::new(l.buf, l.offset as isize, &[], &[])
}

/// What `k` reads and writes if all that it does is to copy elements to
/// others of the same dtype in the same order.
fn copy(p: &KernelProgram, k: &Kernel) -> Option<(Range, Range)> {
    let (a, b) = match &k.body {
        KernelBody::Fetch(f) => {
            if f.way == Way::ToHost {
                let n = p.buffer(f.from).elems;
                let to = Range::new(f.to, f.first as isize, &[1], &[n]);
                return Some((Range::new(f.from, 0, &[1], &[n]), to));
            }
            let n = p.buffer(f.to).elems;
            let from = Range::new(f.from, f.first as isize, &[1], &[n]);
            (from, Range::new(f.to, 0, &[1], &[n]))
        }
        KernelBody::Loop(l) => {
            let [pass] = &l.passes[..] else { return None };
            let ([(r, Inst::Load(a))], [s]) = (&pass.insts[..], &pass.stores[..]) else {
                return None;
            };
            let b = &s.access;
            let plain = a.index.is_none() && b.index.is_none() && pass.limit.is_none();
            if s.value != *r || s.accumulate || !plain {
                return None;
            }
            let extents = [&l.outer[..], &pass.inner[..]].concat();
            let range = |a: &Access| Range::new(a.buf, a.offset, &a.strides, &extents);
            (range(a), range(b))
        }
        _ => return None,
    };
    let same = p.buffer(a.buf).dtype == p.buffer(b.buf).dtype && a.strides == b.strides;
    // An update of a state to its old value copies it to itself.
    let apart = a.buf != b.buf || a.start == b.start;
    (same && a.whole && b.whole && apart).then_some((a, b))
}
