//! Loop kernels. A loop runs its instructions one after the other, each on
//! a chunk of up to [`WIDTH`] iterations, so the time to pick an
//! instruction is shared by the elements of a chunk and the loop inside
//! each instruction, which is compiled with frugl, uses SIMD.
//!
//! The last loop of a pass is its row. A long row is cut into chunks. A
//! chunk holds several short rows, those of the next iterations of the last
//! outer loop, if these do not depend on each other. A value that is the
//! same on a whole chunk is computed once for it, and one that never changes
//! once for the kernel.

use crate::value::{Loads, Mem, max, min, tanh};
use frugl_interp::Float;
use frugl_ir::{BinaryOp, DType, ReduceOp, UnaryOp, dropout};
use frugl_sched::{Access, Inst, KernelProgram, LoopNest, Pass};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// The most iterations of a chunk. Its values fit in the first cache.
const WIDTH: usize = 1024;

/// Elements that an instruction reads before it writes. SIMD code then
/// needs no check that it does not write what it reads next.
const BLOCK: usize = 8;

/// An element of a buffer, or a number, that moves with the loops.
#[derive(Clone)]
struct Walk {
    offset: isize,
    /// What one iteration of each loop adds. The last one is the row's.
    strides: Vec<isize>,
}

/// What a walk adds from one element of a row to the next and from one row of
/// a chunk to the next.
#[derive(Copy, Clone)]
struct Steps {
    step: isize,
    jump: isize,
}

/// The rows of a chunk and the elements of each one in it.
#[derive(Copy, Clone)]
struct Shape {
    rows: usize,
    len: usize,
    /// The rows have one element each and are taken as one row.
    flat: bool,
}

impl Shape {
    /// The places that a walk visits, as calls of `f` with each lane and its
    /// place.
    #[inline(always)]
    fn each(self, first: isize, steps: Steps, mut f: impl FnMut(usize, isize)) {
        let Steps { step, jump } = self.steps(steps);
        for r in 0..self.rows {
            for i in 0..self.len {
                f(
                    r * self.len + i,
                    first + r as isize * jump + i as isize * step,
                );
            }
        }
    }

    #[inline(always)]
    fn steps(self, s: Steps) -> Steps {
        match self.flat {
            true => Steps {
                step: s.jump,
                jump: 0,
            },
            false => s,
        }
    }
}

/// A buffer of the arena that a walk goes through.
#[derive(Clone)]
struct Place {
    walk: usize,
    steps: Steps,
    /// Whether the elements of a chunk lie next to each other.
    whole: bool,
    dtype: DType,
    /// The byte offsets of the buffer and of its scales.
    data: u64,
    scales: u64,
    index: Option<Index>,
}

/// A runtime index, which a register has.
#[derive(Copy, Clone)]
struct Index {
    reg: usize,
    stride: isize,
    bound: i32,
    /// Whether it is the same on each row.
    by_row: bool,
}

impl Index {
    /// What the index in lane `i` of its register `x` adds to a place. An
    /// index out of range reads element 0 and sets `bad`.
    ///
    /// # Safety
    ///
    /// `x` has a value in lane `i`.
    #[inline(always)]
    unsafe fn moves(&self, x: *const u32, i: usize, bad: &AtomicBool) -> isize {
        // SAFETY: the caller gives a lane with a value.
        let k = unsafe { *x.add(i) } as i32;
        if k < 0 || k >= self.bound {
            bad.store(true, Ordering::Relaxed);
            return 0;
        }
        k as isize * self.stride
    }
}

impl Place {
    /// Notes whether the index is the same on each row, given how often each
    /// register changes.
    fn fix(&mut self, class: &[Class]) {
        if let Some(x) = &mut self.index {
            x.by_row = class[x.reg] != Class::Element;
        }
    }

    /// The memory of the buffer.
    ///
    /// # Safety
    ///
    /// The buffer lies in the arena at `arena`.
    #[inline(always)]
    unsafe fn mem(&self, arena: *mut u8) -> Mem {
        // SAFETY: the caller gives the arena.
        unsafe {
            Mem {
                dtype: self.dtype,
                data: arena.add(self.data as usize),
                scales: arena.add(self.scales as usize).cast(),
            }
        }
    }
}

enum Code {
    /// The accumulator with this number of an earlier pass.
    Sum(usize),
    Const(u32),
    /// The number that a walk is at, as i32, and the steps of the walk.
    Number(usize, Steps),
    Load(Place),
    Unary(UnaryOp),
    /// An operation on f32, or on i32 when `int` is true.
    Binary(BinaryOp, bool),
    Select,
    Cast(DType, DType),
    /// The seed, the walk of the element and its steps.
    Random(u32, usize, Steps),
}

struct Op {
    code: Code,
    to: usize,
    args: [usize; 3],
}

struct Fold {
    max: bool,
    wide: bool,
    value: usize,
}

struct Write {
    place: Place,
    value: usize,
    accumulate: bool,
}

/// A pass.
struct Body {
    /// The loops around the row inside the pass.
    around: Vec<usize>,
    len: usize,
    /// The elements of a row in a chunk: 1 if an iteration reads what an
    /// earlier one of the row stores.
    width: usize,
    /// The walks of the instructions that have one, with their numbers.
    walks: Vec<(usize, Walk)>,
    /// Run once for each row, or for each chunk of several rows.
    once: Vec<Op>,
    /// Run for each chunk.
    ops: Vec<Op>,
    /// Registers that are read or written right in the buffer.
    direct: Vec<(usize, Place)>,
    /// The reductions and the number of the first one.
    folds: Vec<Fold>,
    first_fold: usize,
    writes: Vec<Write>,
}

/// A loop kernel, ready to run.
pub struct Loops {
    outer: Vec<usize>,
    /// The independent parts that threads may split, if there is enough
    /// work, and the iterations of the first loop in each.
    pub parts: Option<usize>,
    unit: usize,
    /// The iterations of the last outer loop that share a chunk.
    rows: usize,
    consts: Vec<Op>,
    passes: Vec<Body>,
    folds: usize,
    /// Where the values of each register are in a thread's memory, and the
    /// chunks that this memory holds.
    slots: Vec<usize>,
    chunks: usize,
    /// The elements between the slots.
    width: usize,
}

/// Where a register's value changes.
#[derive(Copy, Clone, PartialEq, PartialOrd)]
enum Class {
    Never,
    /// From one chunk, or from one row that is longer than a chunk, to the
    /// next.
    Chunk,
    /// From one row of a chunk to the next.
    Row,
    Element,
}

/// Merges loops next to each other in `dims` that every one of `walks`
/// goes through as one longer loop, and drops those of one iteration. The
/// walks have strides for more loops before `dims`.
fn merge(dims: &[usize], walks: &mut [Walk]) -> Vec<usize> {
    let lead = walks.first().map_or(0, |w| w.strides.len() - dims.len());
    let mut out: Vec<usize> = Vec::new();
    let mut kept: Vec<Vec<isize>> = (walks.iter()).map(|w| w.strides[..lead].to_vec()).collect();
    for (k, &n) in dims.iter().enumerate().filter(|(_, n)| **n != 1) {
        let at = lead + k;
        let whole = !out.is_empty()
            && (walks.iter().zip(&kept)).all(|(w, s)| s[s.len() - 1] == w.strides[at] * n as isize);
        for (w, s) in walks.iter().zip(&mut kept) {
            if whole {
                s.pop();
            }
            s.push(w.strides[at]);
        }
        match out.last_mut().filter(|_| whole) {
            Some(last) => *last *= n,
            None => out.push(n),
        }
    }
    for (w, s) in walks.iter_mut().zip(kept) {
        w.strides = s;
    }
    out
}

/// The bytes from the first to the last that walks reach.
fn span(start: isize, strides: &[isize], dims: &[usize], size: isize) -> (isize, isize) {
    let (mut lo, mut hi) = (start, start + size);
    for (&s, &n) in strides.iter().zip(dims) {
        let far = s * size * (n as isize - 1);
        lo += far.min(0);
        hi += far.max(0);
    }
    (lo, hi)
}

/// The place of an access whose walk has the number `walk`, in chunks of
/// `rows` rows of `len` elements.
fn place(
    p: &KernelProgram,
    addr: &[u64],
    a: &Access,
    walk: usize,
    steps: Steps,
    [len, rows]: [usize; 2],
) -> Place {
    let (b, data) = (p.buffer(a.buf), addr[a.buf.index()]);
    let codes = match b.dtype.is_quantized() {
        true => b.dtype.code_bytes(b.elems),
        false => 0,
    };
    let next = |s: isize, n: usize, by: usize| n == 1 || s == by as isize;
    Place {
        walk,
        steps,
        whole: a.index.is_none() && next(steps.step, len, 1) && next(steps.jump, rows, len),
        dtype: b.dtype,
        data,
        scales: data + codes,
        index: (a.index.as_ref()).map(|x| Index {
            reg: x.reg.index(),
            stride: x.stride,
            bound: x.bound.min(i32::MAX as usize) as i32,
            by_row: false,
        }),
    }
}

/// How the accesses of the iterations that share a chunk overlap. `dims` are
/// the loops, of which the last `inside` run inside a chunk or a row that is
/// cut into them, and `ends` are the ends of the buffers.
fn overlap(
    a: (&Place, &Walk),
    b: (&Place, &Walk),
    ends: [u64; 2],
    dims: &[usize],
    inside: usize,
) -> Overlap {
    // No size per element: such a buffer counts as a whole.
    let loose = |p: &Place| p.index.is_some() || p.dtype.is_quantized();
    let bytes = |(p, w): (&Place, &Walk), end: u64| {
        if loose(p) {
            return (p.data as isize, end as isize);
        }
        let size = p.dtype.size() as isize;
        span(p.data as isize + w.offset * size, &w.strides, dims, size)
    };
    let clear = |(alo, ahi): (isize, isize), (blo, bhi): (isize, isize)| ahi <= blo || bhi <= alo;
    if clear(bytes(a, ends[0]), bytes(b, ends[1])) {
        return Overlap::None;
    }
    if loose(a.0) || loose(b.0) || a.0.dtype.size() != b.0.dtype.size() {
        return Overlap::Mixed;
    }
    if a.1.strides != b.1.strides {
        return Overlap::Mixed;
    }
    let size = a.0.dtype.size() as isize;
    let start = |(p, w): (&Place, &Walk)| p.data as isize + w.offset * size;
    let around = dims.len() - inside;
    let (strides, dims) = (&a.1.strides[around..], &dims[around..]);
    if start(a) == start(b) && apart(strides, dims) {
        return Overlap::Same;
    }
    let part = |start| span(start, strides, dims, size);
    match clear(part(start(a)), part(start(b))) {
        true => Overlap::None,
        false => Overlap::Mixed,
    }
}

/// Whether the loops over `dims` reach an element of its own each time with
/// `strides`, as far as steps that each clear all smaller ones show it.
fn apart(strides: &[isize], dims: &[usize]) -> bool {
    let mut steps: Vec<(usize, usize)> = (strides.iter().zip(dims))
        .filter(|&(_, &n)| n > 1)
        .map(|(s, &n)| (s.unsigned_abs(), n - 1))
        .collect();
    steps.sort();
    let mut reach = 0;
    steps.iter().all(|&(s, n)| {
        let clears = s > reach;
        reach += s * n;
        clears
    })
}

#[derive(Copy, Clone, PartialEq)]
enum Overlap {
    None,
    /// Each iteration reaches the same element with both.
    Same,
    /// An iteration may reach an element of another one.
    Mixed,
}

/// A function of f32 as one of their bits.
macro_rules! float {
    (|$x:ident| $e:expr) => {
        #[inline(always)]
        |x: u32| {
            let $x = f32::from_bits(x);
            f32::to_bits($e)
        }
    };
    (|$x:ident, $y:ident| $e:expr) => {
        #[inline(always)]
        |x: u32, y: u32| {
            let ($x, $y) = (f32::from_bits(x), f32::from_bits(y));
            f32::to_bits($e)
        }
    };
}

/// The registers that an instruction reads.
fn args(i: &Inst) -> Vec<usize> {
    match i {
        Inst::Load(a) => a.index.iter().map(|x| x.reg.index()).collect(),
        Inst::Const(_) | Inst::Index(_) => vec![],
        Inst::Unary(_, x) | Inst::Cast(x) => vec![x.index()],
        Inst::Binary(_, x, y)
        | Inst::Random {
            run: x, step: y, ..
        } => vec![x.index(), y.index()],
        Inst::Select(c, x, y) => vec![c.index(), x.index(), y.index()],
    }
}

/// The bits of the constant `v` in a register of type `d`: exact for i32, as
/// f32 does not hold every number above 2^24.
fn constant(v: f64, d: DType) -> u32 {
    let f = v as f32;
    match d {
        DType::F32 => f.to_bits(),
        DType::I32 => v as i32 as u32,
        _ => (f != 0.0) as u32,
    }
}

impl Loops {
    /// The loops of the kernel `l`, to run one after the other. Passes that
    /// share no value get loops of their own if the iterations of the outer
    /// loops are independent.
    pub fn of(p: &KernelProgram, addr: &[u64], l: &LoopNest, min_work: usize) -> Vec<Loops> {
        let free = l.outer.is_empty() || l.parallel && l.ordered == 0;
        if !free || l.passes.iter().any(|p| !p.reductions.is_empty()) {
            return vec![Loops::new(p, addr, l, min_work)];
        }
        (l.passes.iter())
            .map(|pass| {
                let one = LoopNest {
                    passes: vec![pass.clone()],
                    ..l.clone()
                };
                Loops::new(p, addr, &one, min_work)
            })
            .collect()
    }

    /// Prepares `l` of `p`, whose buffers are at the arena offsets `addr`.
    /// Threads may split it from `min_work` iterations on.
    fn new(p: &KernelProgram, addr: &[u64], l: &LoopNest, min_work: usize) -> Loops {
        let work = l.outer.iter().product::<usize>()
            * (l.passes.iter())
                .map(|p| p.inner.iter().product::<usize>())
                .sum::<usize>();
        let first = l.outer.first().copied().unwrap_or(1);
        let split = l.parallel && first > 1 && work >= min_work;
        // Without values that later passes read, the loops around a single
        // pass are like its own.
        let single = l.passes.len() == 1 && l.passes[0].reductions.is_empty();
        let build = |rows: usize| {
            let mut b = Build {
                p,
                addr,
                l,
                rows,
                class: vec![Class::Never; l.regs.len()],
                sums: Vec::new(),
                consts: Vec::new(),
                crossed: false,
            };
            let (outer, passes) = match single {
                true => {
                    let (outer, body) = b.single(&l.passes[0]);
                    (outer, vec![body])
                }
                false => (
                    l.outer.clone(),
                    l.passes.iter().map(|p| b.pass(p)).collect(),
                ),
            };
            (b, outer, passes)
        };
        let (mut b, mut outer, mut passes) = build(1);
        // Several rows fit in a chunk if they are short and independent.
        let longest = passes.iter().map(|b| b.len).max().unwrap_or(1);
        let next = outer.last().copied().unwrap_or(1);
        let flat = passes.iter().all(|b| b.around.is_empty());
        let rows = (WIDTH / longest.max(1)).min(next);
        if rows > 1 && flat && (single || l.parallel && l.ordered == 0) {
            let more = build(rows);
            if !more.0.crossed {
                (b, outer, passes) = more;
            }
        }
        let head = match outer.first() {
            Some(&n) => n,
            None if single => passes[0].len,
            None => 1,
        };
        let mut loops = Loops {
            unit: if split { head / first } else { head },
            parts: split.then_some(first),
            outer,
            rows: b.rows,
            folds: b.sums.len(),
            consts: b.consts,
            slots: vec![usize::MAX; l.regs.len()],
            chunks: 0,
            width: b.rows * passes.iter().map(|r| r.width).max().unwrap_or(1),
            passes,
        };
        loops.place();
        loops
    }

    /// Gives each register a slot. Those of a chunk give theirs back after
    /// their last use. A sum keeps its slot, since several passes may read it.
    fn place(&mut self) {
        let mut next = 0;
        let mut fresh = || {
            next += 1;
            next - 1
        };
        for op in &self.consts {
            self.slots[op.to] = fresh();
        }
        let mut free: Vec<usize> = Vec::new();
        for pass in &self.passes {
            let (sums, once): (Vec<&Op>, Vec<&Op>) =
                (pass.once.iter()).partition(|op| matches!(op.code, Code::Sum(_)));
            for op in sums {
                if self.slots[op.to] == usize::MAX {
                    self.slots[op.to] = fresh();
                }
            }
            let held: Vec<usize> = (once.iter())
                .map(|op| {
                    let slot = free.pop().unwrap_or_else(&mut fresh);
                    self.slots[op.to] = slot;
                    slot
                })
                .collect();
            // The last instruction that reads each register of a chunk.
            let mut last = vec![0; self.slots.len()];
            for (k, op) in pass.ops.iter().enumerate() {
                op.args.iter().for_each(|&a| last[a] = k);
                last[op.to] = k;
            }
            let ends = (pass.folds.iter().map(|f| f.value))
                .chain(pass.writes.iter().map(|w| w.value))
                .chain((pass.writes.iter()).filter_map(|w| w.place.index.map(|x| x.reg)));
            ends.for_each(|r| last[r] = usize::MAX);
            let of_chunk: Vec<usize> = pass.ops.iter().map(|op| op.to).collect();
            let direct = |r: usize| pass.direct.iter().any(|d| d.0 == r);
            for (k, op) in pass.ops.iter().enumerate() {
                let mut done = op.args.to_vec();
                done.sort();
                done.dedup();
                for a in done {
                    if last[a] == k && a != op.to && of_chunk.contains(&a) {
                        free.push(self.slots[a]);
                    }
                }
                if !direct(op.to) {
                    self.slots[op.to] = free.pop().unwrap_or_else(&mut fresh);
                    if last[op.to] == k {
                        free.push(self.slots[op.to]);
                    }
                }
            }
            let kept = (of_chunk.iter()).filter(|&&r| last[r] == usize::MAX && !direct(r));
            free.extend(kept.map(|&r| self.slots[r]));
            free.extend(held);
        }
        self.chunks = next;
    }
}

struct Build<'a> {
    p: &'a KernelProgram,
    addr: &'a [u64],
    l: &'a LoopNest,
    /// The rows of a chunk.
    rows: usize,
    class: Vec<Class>,
    /// The accumulators of the passes so far.
    sums: Vec<usize>,
    consts: Vec<Op>,
    /// Whether a row reads what another one of its chunk stores.
    crossed: bool,
}

impl Build<'_> {
    /// A pass whose outer loops become its own: the loops around its row
    /// and the row.
    fn single(&mut self, pass: &Pass) -> (Vec<usize>, Body) {
        let dims = [&self.l.outer[..], &pass.inner[..]].concat();
        let mut walks = self.walks(pass, dims.len());
        let mut dims = merge(&dims, &mut walks);
        if dims.is_empty() {
            dims.push(1);
            walks.iter_mut().for_each(|w| w.strides.push(0));
        }
        // The rows of the longest loop fill a chunk best. The first loop
        // stays, since threads split it.
        let last = dims.len().saturating_sub(2);
        if let Some(far) = (1..last).rev().max_by_key(|&k| dims[k])
            && dims[far] > dims[last]
            && self.any_order(pass, &walks, &dims)
        {
            dims.swap(far, last);
            walks.iter_mut().for_each(|w| w.strides.swap(far, last));
        }
        let body = self.body(pass, walks, &dims, Vec::new());
        dims.pop();
        (dims, body)
    }

    /// Whether the iterations of all loops of `pass` may run in any order:
    /// each stores to a place of its own that no other one uses.
    fn any_order(&self, pass: &Pass, walks: &[Walk], dims: &[usize]) -> bool {
        let first = pass.insts.len();
        let accesses = (pass.insts.iter().enumerate())
            .filter_map(|(k, (_, i))| match i {
                Inst::Load(a) => Some((k, a)),
                _ => None,
            })
            .chain((pass.stores.iter().enumerate()).map(|(k, s)| (first + k, &s.access)));
        let accesses: Vec<(usize, &Access)> = accesses.collect();
        let end = |a: &Access| self.addr[a.buf.index()] + self.p.buffer(a.buf).bytes();
        let still = Steps { step: 0, jump: 0 };
        let place = |k: usize, a: &Access| place(self.p, self.addr, a, k, still, [1, 1]);
        let alone = |k: usize, a: &Access| {
            a.index.is_none()
                && apart(&walks[k].strides, dims)
                && accesses.iter().all(|&(o, b)| {
                    let (x, y) = (place(k, a), place(o, b));
                    let ends = [end(a), end(b)];
                    let how = overlap((&x, &walks[k]), (&y, &walks[o]), ends, dims, dims.len());
                    o == k || how != Overlap::Mixed
                })
        };
        (pass.stores.iter().enumerate()).all(|(k, s)| !s.accumulate && alone(first + k, &s.access))
    }

    fn pass(&mut self, pass: &Pass) -> Body {
        let mut walks = self.walks(pass, self.l.outer.len() + pass.inner.len());
        let mut inner = merge(&pass.inner, &mut walks);
        if inner.is_empty() {
            inner.push(1);
            walks.iter_mut().for_each(|w| w.strides.push(0));
        }
        let dims = [&self.l.outer[..], &inner[..]].concat();
        inner.pop();
        self.body(pass, walks, &dims, inner)
    }

    /// The walks of the instructions of `pass` and then of its stores.
    fn walks(&self, pass: &Pass, loops: usize) -> Vec<Walk> {
        let walk = |offset, strides: &[isize]| Walk {
            offset,
            strides: strides.to_vec(),
        };
        let of = |a: &Access| walk(a.offset, &a.strides);
        let insts = pass.insts.iter().map(|(_, i)| match i {
            Inst::Load(a) => of(a),
            Inst::Random { strides, .. } => walk(0, strides),
            Inst::Index(k) => {
                let mut one = vec![0; loops];
                one[*k] = 1;
                walk(0, &one)
            }
            _ => walk(0, &vec![0; loops]),
        });
        insts
            .chain(pass.stores.iter().map(|s| of(&s.access)))
            .collect()
    }

    /// The pass over the loops `dims`, of which `around` and the row are its
    /// own.
    fn body(&mut self, pass: &Pass, walks: Vec<Walk>, dims: &[usize], around: Vec<usize>) -> Body {
        let (len, rows) = (dims[dims.len() - 1], self.rows);
        let steps: Vec<Steps> = (walks.iter())
            .map(|w| match w.strides[..] {
                [.., jump, step] if rows > 1 => Steps { step, jump },
                [.., step] => Steps { step, jump: 0 },
                [] => unreachable!("each pass has a row"),
            })
            .collect();
        let (p, addr) = (self.p, self.addr);
        let place = |a: &Access, walk: usize| place(p, addr, a, walk, steps[walk], [len, rows]);
        let end = |a: &Access| self.addr[a.buf.index()] + self.p.buffer(a.buf).bytes();
        let stores: Vec<(Place, u64)> = (pass.stores.iter().enumerate())
            .map(|(k, s)| (place(&s.access, pass.insts.len() + k), end(&s.access)))
            .collect();
        // How an access overlaps each of some stores, in one row and in the
        // rows of a chunk.
        let mut over = vec![false; pass.insts.len()];
        let (mut mixed, mut crossed) = (false, false);
        let mut with = |a: &Place, e: u64, (s, end): &(Place, u64)| {
            let (a, s) = ((a, &walks[a.walk]), (s, &walks[s.walk]));
            let how = overlap(a, s, [e, *end], dims, 1);
            mixed |= how == Overlap::Mixed;
            crossed |= rows > 1 && overlap(a, s, [e, *end], dims, 2) == Overlap::Mixed;
            how != Overlap::None
        };
        for (k, (a, e)) in stores.iter().enumerate() {
            stores[..k].iter().for_each(|s| {
                with(a, *e, s);
            });
        }
        for (k, (_, i)) in pass.insts.iter().enumerate() {
            if let Inst::Load(a) = i {
                for s in &stores {
                    over[k] |= with(&place(a, k), end(a), s);
                }
            }
        }
        // A chunk stores blocks of columns, so its rows must not overlap.
        let near = |s: &Steps| s.step == 1 && s.jump != 0 && s.jump.unsigned_abs() < len;
        crossed |= rows > 1 && steps[pass.insts.len()..].iter().any(near);
        self.crossed |= crossed || mixed && rows > 1;
        let mut body = Body {
            around,
            len,
            width: if mixed { 1 } else { len.min(WIDTH) },
            walks: Vec::new(),
            once: Vec::new(),
            ops: Vec::new(),
            direct: Vec::new(),
            folds: (pass.reductions.iter())
                .map(|r| Fold {
                    max: r.op == ReduceOp::Max,
                    wide: r.wide,
                    value: r.value.index(),
                })
                .collect(),
            first_fold: self.sums.len(),
            writes: Vec::new(),
        };
        // The accumulators that the pass reads have one value for each row.
        let mut read: Vec<usize> = (pass.insts.iter().flat_map(|(_, i)| args(i)))
            .chain(pass.stores.iter().map(|s| s.value.index()))
            .chain(pass.reductions.iter().map(|r| r.value.index()))
            .collect();
        read.extend(
            (pass.stores.iter()).filter_map(|s| Some(s.access.index.as_ref()?.reg.index())),
        );
        for (k, &acc) in self.sums.iter().enumerate() {
            if read.contains(&acc) {
                body.once.push(Op {
                    code: Code::Sum(k),
                    to: acc,
                    args: [acc; 3],
                });
            }
        }
        // Registers that are read after a store may have changed memory.
        let late = |r: usize| {
            body.folds.iter().any(|f| f.value == r)
                || pass.stores.iter().any(|s| {
                    s.value.index() == r
                        || s.access.index.as_ref().is_some_and(|x| x.reg.index() == r)
                })
        };
        let word = |d: DType| matches!(d, DType::F32 | DType::I32);
        for (k, (r, i)) in pass.insts.iter().enumerate() {
            let r = r.index();
            let read = args(i);
            let changes = match i {
                Inst::Load(_) | Inst::Index(_) | Inst::Random { .. } => {
                    let Steps { step, jump } = steps[k];
                    match () {
                        _ if step != 0 && len > 1 || mixed => Class::Element,
                        _ if jump != 0 => Class::Row,
                        _ => Class::Chunk,
                    }
                }
                _ => Class::Never,
            };
            let class = (read.iter().map(|&a| self.class[a]))
                .fold(changes, |x, y| if y > x { y } else { x });
            self.class[r] = class;
            let ty = |r: usize| self.l.regs[r];
            let code = match i {
                Inst::Load(a) => {
                    let mut a = place(a, k);
                    a.fix(&self.class);
                    if a.whole && word(a.dtype) && class > Class::Chunk && !(over[k] && late(r)) {
                        body.direct.push((r, a));
                        continue;
                    }
                    Code::Load(a)
                }
                Inst::Const(v) => Code::Const(constant(*v, ty(r))),
                Inst::Index(_) => Code::Number(k, steps[k]),
                Inst::Unary(op, _) => Code::Unary(*op),
                Inst::Binary(op, x, _) => Code::Binary(*op, ty(x.index()) == DType::I32),
                Inst::Select(..) => Code::Select,
                Inst::Cast(x) => Code::Cast(ty(x.index()), ty(r)),
                Inst::Random { seed, .. } => Code::Random(*seed, k, steps[k]),
            };
            let mut op = Op {
                code,
                to: r,
                args: [r; 3],
            };
            op.args[..read.len()].copy_from_slice(&read);
            match class {
                Class::Never => self.consts.push(op),
                Class::Chunk => body.once.push(op),
                Class::Row | Class::Element => body.ops.push(op),
            }
        }
        for r in &pass.reductions {
            self.sums.push(r.acc.index());
            self.class[r.acc.index()] = match rows {
                1 => Class::Chunk,
                _ => Class::Row,
            };
        }
        // The last instruction may write its value where a store puts it.
        let mut writes = (pass.stores.iter().zip(stores))
            .map(|(s, (mut place, _))| {
                place.fix(&self.class);
                Write {
                    place,
                    value: s.value.index(),
                    accumulate: s.accumulate,
                }
            })
            .collect::<Vec<_>>();
        if let ([w], Some(op)) = (&writes[..], body.ops.last())
            && op.to == w.value
            && !w.accumulate
            && w.place.whole
            && word(w.place.dtype)
        {
            body.direct.push((w.value, w.place.clone()));
            writes.clear();
        }
        body.writes = writes;
        let moves = |k: usize| {
            (pass.insts.get(k)).is_none_or(|(_, i)| {
                matches!(i, Inst::Load(_) | Inst::Index(_) | Inst::Random { .. })
            })
        };
        body.walks = (walks.into_iter().enumerate())
            .filter(|(k, _)| moves(*k))
            .collect();
        body
    }
}

/// Memory of a thread that holds its chunks, aligned for SIMD.
#[derive(Copy, Clone)]
#[repr(align(64))]
struct Line(#[allow(dead_code)] [u32; 16]);

thread_local! {
    static ROOM: Cell<Vec<Line>> = const { Cell::new(Vec::new()) };
}

/// Moves `at` to the next iteration of loops over `dims`.
#[inline(always)]
fn next(at: &mut [usize], dims: &[usize]) {
    for (i, &n) in at.iter_mut().zip(dims).rev() {
        *i += 1;
        if *i < n {
            return;
        }
        *i = 0;
    }
}

/// What the instructions of a chunk read besides registers.
struct Now<'a> {
    arena: *mut u8,
    /// Where the walks of the pass are at the start of the row.
    places: &'a [isize],
    /// The elements of the row before the chunk.
    done: usize,
    shape: Shape,
    /// The accumulators, each with a value for every row of a chunk, and the
    /// most rows.
    sums: &'a [f64],
    rows: usize,
    bad: &'a AtomicBool,
}

impl Now<'_> {
    fn first(&self, walk: usize, s: Steps) -> isize {
        self.places[walk] + self.done as isize * s.step
    }
}

impl Loops {
    /// Runs the parts from `lo` to `hi`, of [`Loops::parts`] or of 1. Sets
    /// `bad` if a runtime index is out of range.
    ///
    /// # Safety
    ///
    /// The buffers of the program lie in the arena at `arena` and hold
    /// values of their dtypes. No other thread writes what these parts use
    /// or uses what they write.
    pub unsafe fn run(&self, arena: *mut u8, lo: usize, hi: usize, bad: &AtomicBool) {
        // SAFETY: the caller keeps the rules of `parts`. The CPU has the
        // features of the version that runs.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                return self.parts_avx2(arena, lo, hi, bad);
            }
            self.parts(arena, lo, hi, bad);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn parts_avx2(&self, arena: *mut u8, lo: usize, hi: usize, bad: &AtomicBool) {
        // SAFETY: the caller keeps the rules of `parts`.
        unsafe { self.parts(arena, lo, hi, bad) }
    }

    #[inline(always)]
    unsafe fn parts(&self, arena: *mut u8, lo: usize, hi: usize, bad: &AtomicBool) {
        let line = self.width.next_multiple_of(16);
        let mut room = ROOM.take();
        if room.len() < self.chunks * line / 16 {
            room.resize(self.chunks * line / 16, Line([0; 16]));
        }
        let first = room.as_mut_ptr().cast::<u32>();
        // Registers without a slot get their address before each chunk.
        let mut at: Vec<*mut u32> = (self.slots.iter())
            .map(|&s| match s {
                usize::MAX => std::ptr::null_mut(),
                s => first.wrapping_add(s * line),
            })
            .collect();
        let walks = self.passes.iter().flat_map(|b| &b.walks);
        let mut places = vec![0isize; walks.map(|w| w.0 + 1).max().unwrap_or(0)];
        let mut sums = vec![0f64; self.folds * self.rows];
        for op in &self.consts {
            if let Code::Const(v) = op.code {
                // SAFETY: each slot has room for `width` values.
                unsafe { fill(at[op.to], v, self.width) };
            }
        }
        let all = Shape {
            rows: 1,
            len: self.width,
            flat: false,
        };
        // The part of each loop: the first one runs from `lo` to `hi`, and
        // the last one in steps of `rows`. Without outer loops the part is
        // one of the row.
        let (lo, hi) = (lo * self.unit, hi * self.unit);
        let outer = self.outer.len();
        let row = (outer == 0 && self.passes.len() == 1).then_some((lo, hi));
        let mut dims = self.outer.clone();
        if let Some(n) = dims.first_mut() {
            *n = hi - lo;
        }
        let end = dims.last().copied().unwrap_or(1);
        if let Some(n) = dims.last_mut() {
            *n = n.div_ceil(self.rows);
        }
        let mut index = vec![0; outer];
        let deepest = (self.passes.iter()).map(|b| b.around.len()).max();
        let mut around = vec![0; deepest.unwrap_or(0)];
        // SAFETY: the slots have room for the values of a chunk. The caller
        // vouches for the arena, and `Build` made the instructions from a
        // program whose accesses stay in their buffers.
        unsafe {
            for op in self
                .consts
                .iter()
                .filter(|op| !matches!(op.code, Code::Const(_)))
            {
                let now = Now {
                    arena,
                    places: &places,
                    done: 0,
                    shape: all,
                    sums: &sums,
                    rows: self.rows,
                    bad,
                };
                op.run(&at, &now);
            }
            // These are loops and not closures: a closure would be compiled
            // for any CPU, not for the one of this version.
            for _ in 0..dims.iter().product() {
                let done = index.last().map_or(0, |i| i * self.rows);
                let rows = self.rows.min(end - done);
                for pass in &self.passes {
                    let first = pass.first_fold * self.rows;
                    for (k, f) in pass.folds.iter().enumerate() {
                        let none = if f.max { f64::NEG_INFINITY } else { 0.0 };
                        sums[first + k * self.rows..][..self.rows].fill(none);
                    }
                    let (from, to) = row.unwrap_or((0, pass.len));
                    let around = &mut around[..pass.around.len()];
                    for _ in 0..pass.around.iter().product() {
                        for (at, w) in &pass.walks {
                            let mut s = w.offset;
                            for (k, i) in index.iter().enumerate() {
                                let i = if k + 1 == outer { done } else { *i };
                                let i = if k == 0 { i + lo } else { i };
                                s += i as isize * w.strides[k];
                            }
                            for (i, stride) in around.iter().zip(&w.strides[outer..]) {
                                s += *i as isize * stride;
                            }
                            places[*at] = s;
                        }
                        let row = (from, to, rows);
                        pass.run(&mut at, &places, arena, row, &mut sums, self.rows, bad);
                        next(around, &pass.around);
                    }
                }
                next(&mut index, &dims);
            }
        }
        ROOM.set(room);
    }
}

/// `to[i] = f(i)` for `n` values, in blocks so that a short row is vector
/// code too.
#[inline(always)]
unsafe fn make(to: *mut u32, n: usize, f: impl Fn(usize) -> u32) {
    // SAFETY: the caller has room for `n` values at `to`.
    unsafe {
        for b in 0..n / BLOCK {
            let mut r = [0; BLOCK];
            for (k, r) in r.iter_mut().enumerate() {
                *r = f(b * BLOCK + k);
            }
            *to.add(b * BLOCK).cast::<[u32; BLOCK]>() = r;
        }
        for i in n / BLOCK * BLOCK..n {
            *to.add(i) = f(i);
        }
    }
}

/// `to[r * next + i] = f(r, i)` for `rows` rows of `len` values. Goes along
/// the longer side, which leaves fewer loops to start.
#[inline(always)]
unsafe fn make_rows(
    to: *mut u32,
    next: isize,
    rows: usize,
    len: usize,
    f: impl Fn(usize, usize) -> u32,
) {
    let blocks = len / BLOCK;
    // SAFETY: the caller has room for each row.
    unsafe {
        if rows <= blocks {
            for r in 0..rows {
                make(to.offset(r as isize * next), len, |i| f(r, i));
            }
            return;
        }
        for b in 0..blocks {
            for r in 0..rows {
                let mut v = [0; BLOCK];
                for (k, v) in v.iter_mut().enumerate() {
                    *v = f(r, b * BLOCK + k);
                }
                let to = to.offset(r as isize * next).add(b * BLOCK);
                *to.cast::<[u32; BLOCK]>() = v;
            }
        }
        for i in blocks * BLOCK..len {
            for r in 0..rows {
                *to.offset(r as isize * next).add(i) = f(r, i);
            }
        }
    }
}

#[inline(always)]
unsafe fn fill(to: *mut u32, v: u32, n: usize) {
    // SAFETY: the caller has room for `n` values at `to`.
    unsafe { make(to, n, |_| v) }
}

impl Body {
    /// Runs `rows` rows from element `from` to `to` each, with the walks at
    /// `places`. `most` is the rows that `sums` has room for.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn run(
        &self,
        at: &mut [*mut u32],
        places: &[isize],
        arena: *mut u8,
        (from, to, rows): (usize, usize, usize),
        sums: &mut [f64],
        most: usize,
        bad: &AtomicBool,
    ) {
        let flat = self.len == 1;
        let shape = |len: usize| match flat {
            true => Shape {
                rows: 1,
                len: rows,
                flat,
            },
            false => Shape { rows, len, flat },
        };
        let mut done = from;
        // SAFETY: the caller keeps the rules of `Loops::run`. A chunk has at
        // most `width` elements of each row, for which each slot has room.
        unsafe {
            while done < to {
                let n = self.width.min(to - done);
                let now = Now {
                    arena,
                    places,
                    done,
                    shape: shape(n),
                    sums,
                    rows: most,
                    bad,
                };
                if done == from {
                    for op in &self.once {
                        op.run(at, &now);
                    }
                }
                for (r, p) in &self.direct {
                    at[*r] = (arena.add(p.data as usize).cast::<u32>())
                        .offset(now.first(p.walk, p.steps));
                }
                for op in &self.ops {
                    op.run(at, &now);
                }
                for (k, f) in self.folds.iter().enumerate() {
                    let sums = &mut sums[(self.first_fold + k) * most..][..rows];
                    for (r, sum) in sums.iter_mut().enumerate() {
                        let x = at[f.value].cast::<f32>().add(r * n);
                        *sum = f.add(*sum, std::slice::from_raw_parts(x, n));
                    }
                }
                let now = Now {
                    arena,
                    places,
                    done,
                    shape: shape(n),
                    sums,
                    rows: most,
                    bad,
                };
                for w in &self.writes {
                    w.run(at, &now);
                }
                done += n;
            }
        }
    }
}

impl Fold {
    /// Adds the values `x` in order, or takes the maximum.
    #[inline(always)]
    fn add(&self, sum: f64, x: &[f32]) -> f64 {
        if self.max {
            // A maximum does not depend on the order.
            let mut most = [f32::NEG_INFINITY; BLOCK];
            let (blocks, rest) = x.as_chunks::<BLOCK>();
            for b in blocks {
                for (m, &v) in most.iter_mut().zip(b) {
                    *m = max(*m, v);
                }
            }
            let mut half = [f32::NEG_INFINITY; BLOCK / 2];
            for (i, h) in half.iter_mut().enumerate() {
                *h = max(most[i], most[i + BLOCK / 2]);
            }
            return (half.iter().chain(rest)).fold(sum as f32, |m, &v| max(m, v)) as f64;
        }
        match self.wide {
            true => x.iter().fold(sum, |s, &v| s + v as f64),
            false => x.iter().fold(sum as f32, |s, &v| s + v) as f64,
        }
    }
}

/// Loads the elements of a chunk.
struct Fill<'a> {
    first: isize,
    steps: Steps,
    shape: Shape,
    index: Option<(Index, *const u32)>,
    to: *mut u32,
    bad: &'a AtomicBool,
}

impl Loads for Fill<'_> {
    #[inline(always)]
    unsafe fn run(self, at: impl Fn(isize) -> u32) {
        let Fill { shape, to, bad, .. } = self;
        let Steps { step, jump } = shape.steps(self.steps);
        // SAFETY: the caller of `Mem::loads` vouches for the elements, for
        // the index of each one and for the room at `to`.
        unsafe {
            if let Some((index, x)) = self.index.filter(|(i, _)| shape.flat || !i.by_row) {
                shape.each(self.first, self.steps, |lane, p| {
                    *to.add(lane) = at(p + index.moves(x, lane, bad));
                });
                return;
            }
            let Shape { rows, len, .. } = shape;
            let first = |r: usize| {
                let moved = self.index.map_or(0, |(i, x)| i.moves(x, r * len, bad));
                self.first + r as isize * jump + moved
            };
            if self.index.is_some() || step == 0 {
                for r in 0..rows {
                    let (to, first) = (to.add(r * len), first(r));
                    match step {
                        0 => fill(to, at(first), len),
                        _ => make(to, len, |i| at(first + i as isize * step)),
                    }
                }
                return;
            }
            let first = |r: usize| self.first + r as isize * jump;
            match step {
                1 => make_rows(
                    to,
                    len as isize,
                    rows,
                    len,
                    |r, i| at(first(r) + i as isize),
                ),
                _ => make_rows(to, len as isize, rows, len, |r, i| {
                    at(first(r) + i as isize * step)
                }),
            }
        }
    }
}

impl Write {
    /// Stores the values of a chunk.
    #[inline(always)]
    unsafe fn run(&self, at: &[*mut u32], now: &Now) {
        let (v, p, shape) = (at[self.value].cast_const(), &self.place, now.shape);
        let first = now.first(p.walk, p.steps);
        // SAFETY: as in `Body::run`. An index is checked before its use.
        unsafe {
            let mem = p.mem(now.arena);
            let floats = mem.data.cast::<f32>();
            if let Some(index) = p.index.filter(|i| shape.flat || !i.by_row) {
                let x = at[index.reg].cast_const();
                shape.each(first, p.steps, |lane, e| {
                    let e = e + index.moves(x, lane, now.bad);
                    match self.accumulate {
                        true => *floats.offset(e) += f32::from_bits(*v.add(lane)),
                        false => mem.store(e, *v.add(lane)),
                    }
                });
                return;
            }
            let Steps { step, jump } = shape.steps(p.steps);
            let Shape { rows, len, .. } = shape;
            let word = matches!(p.dtype, DType::F32 | DType::I32);
            if word && step == 1 && p.index.is_none() {
                let to = floats.offset(first).cast::<u32>();
                match self.accumulate {
                    true => make_rows(to, jump, rows, len, |r, i| {
                        let sum = value(to.offset(r as isize * jump), i);
                        (sum + value(v, r * len + i)).to_bits()
                    }),
                    false => make_rows(to, jump, rows, len, |r, i| *v.add(r * len + i)),
                }
                return;
            }
            for r in 0..shape.rows {
                let row = r * shape.len;
                let moved = (p.index).map_or(0, |i| i.moves(at[i.reg], row, now.bad));
                let (v, first) = (v.add(row), first + r as isize * jump + moved);
                match (self.accumulate, step) {
                    (true, 1) => {
                        let to = floats.offset(first).cast();
                        map2(to, v, to, shape.len, float!(|x, y| x + y));
                    }
                    (true, _) => {
                        for i in 0..shape.len {
                            *floats.offset(first + i as isize * step) += f32::from_bits(*v.add(i));
                        }
                    }
                    (false, 1) => {
                        for i in 0..shape.len {
                            mem.store(first + i as isize, *v.add(i));
                        }
                    }
                    (false, _) => {
                        for i in 0..shape.len {
                            mem.store(first + i as isize * step, *v.add(i));
                        }
                    }
                }
            }
        }
    }
}

/// `to[i] = f(i)` for `n` values and a function with branches, one at a time.
#[inline(always)]
unsafe fn calls(to: *mut u32, n: usize, f: impl Fn(usize) -> f32) {
    for i in 0..n {
        // SAFETY: the caller has room for `n` values at `to`.
        unsafe { *to.add(i) = f(i).to_bits() };
    }
}

#[inline(always)]
unsafe fn value(x: *const u32, i: usize) -> f32 {
    // SAFETY: the caller has a value there.
    f32::from_bits(unsafe { *x.add(i) })
}

/// `to[i] = f(x[i])` for `n` values. `to` is `x` or apart from it.
#[inline(always)]
unsafe fn map1(x: *const u32, to: *mut u32, n: usize, f: impl Fn(u32) -> u32) {
    // SAFETY: the caller has `n` values at each pointer.
    unsafe { make(to, n, |i| f(*x.add(i))) }
}

/// `to[i] = f(x[i], y[i])`, with the rules of [`map1`].
#[inline(always)]
unsafe fn map2(x: *const u32, y: *const u32, to: *mut u32, n: usize, f: impl Fn(u32, u32) -> u32) {
    // SAFETY: the caller has `n` values at each pointer.
    unsafe { make(to, n, |i| f(*x.add(i), *y.add(i))) }
}

impl Op {
    /// Computes the values of a chunk.
    #[inline(always)]
    unsafe fn run(&self, at: &[*mut u32], now: &Now) {
        let (to, shape) = (at[self.to], now.shape);
        let n = shape.rows * shape.len;
        let [x, y, z] = self.args.map(|a| at[a].cast_const());
        // SAFETY: as in `Body::run`.
        unsafe {
            match &self.code {
                Code::Const(v) => fill(to, *v, n),
                Code::Sum(k) => {
                    let sums = &now.sums[k * now.rows..];
                    if shape.flat {
                        for (i, s) in sums[..n].iter().enumerate() {
                            *to.add(i) = (*s as f32).to_bits();
                        }
                    } else {
                        for (r, s) in sums[..shape.rows].iter().enumerate() {
                            fill(to.add(r * shape.len), (*s as f32).to_bits(), shape.len);
                        }
                    }
                }
                Code::Unary(op) => match op {
                    UnaryOp::Neg => map1(x, to, n, float!(|x| -x)),
                    UnaryOp::Abs => map1(x, to, n, float!(|x| x.abs())),
                    UnaryOp::Exp => map1(x, to, n, float!(|x| Float::exp(x))),
                    UnaryOp::Log => map1(x, to, n, float!(|x| Float::ln(x))),
                    UnaryOp::Sqrt => map1(x, to, n, float!(|x| x.sqrt())),
                    UnaryOp::Rsqrt => map1(x, to, n, float!(|x| 1.0 / x.sqrt())),
                    UnaryOp::Recip => map1(x, to, n, float!(|x| 1.0 / x)),
                    UnaryOp::Tanh => map1(x, to, n, float!(|x| tanh(x))),
                    UnaryOp::Sin => calls(to, n, |i| Float::sin(value(x, i))),
                    UnaryOp::Cos => calls(to, n, |i| Float::cos(value(x, i))),
                },
                Code::Binary(op, int) => {
                    macro_rules! compare {
                        ($op:tt) => {
                            match int {
                                true => map2(x, y, to, n, |x, y| ((x as i32) $op (y as i32)) as u32),
                                false => map2(x, y, to, n, |x, y| {
                                    (f32::from_bits(x) $op f32::from_bits(y)) as u32
                                }),
                            }
                        };
                    }
                    match op {
                        BinaryOp::Add if *int => {
                            map2(x, y, to, n, |x, y| (x as i32).wrapping_add(y as i32) as u32)
                        }
                        BinaryOp::Add => map2(x, y, to, n, float!(|x, y| x + y)),
                        BinaryOp::Sub if *int => {
                            map2(x, y, to, n, |x, y| (x as i32).wrapping_sub(y as i32) as u32)
                        }
                        BinaryOp::Sub => map2(x, y, to, n, float!(|x, y| x - y)),
                        BinaryOp::Mul if *int => {
                            map2(x, y, to, n, |x, y| (x as i32).wrapping_mul(y as i32) as u32)
                        }
                        BinaryOp::Mul => map2(x, y, to, n, float!(|x, y| x * y)),
                        BinaryOp::Div => map2(x, y, to, n, float!(|x, y| x / y)),
                        BinaryOp::Max => map2(x, y, to, n, float!(|x, y| max(x, y))),
                        BinaryOp::Min => map2(x, y, to, n, float!(|x, y| min(x, y))),
                        BinaryOp::Pow => calls(to, n, |i| Float::powf(value(x, i), value(y, i))),
                        BinaryOp::Eq => compare!(==),
                        BinaryOp::Ne => compare!(!=),
                        BinaryOp::Lt => compare!(<),
                        BinaryOp::Le => compare!(<=),
                        BinaryOp::Gt => compare!(>),
                        BinaryOp::Ge => compare!(>=),
                    }
                }
                Code::Select => {
                    make(to, n, |i| {
                        let (y, z) = (*y.add(i), *z.add(i));
                        if *x.add(i) != 0 { y } else { z }
                    });
                }
                Code::Cast(from, d) => match (from, d) {
                    (DType::F32, DType::I32) => map1(x, to, n, |x| f32::from_bits(x) as i32 as u32),
                    (DType::F32, DType::Bool) => {
                        map1(x, to, n, |x| (f32::from_bits(x) != 0.0) as u32)
                    }
                    (DType::I32, DType::Bool) => map1(x, to, n, |x| (x != 0) as u32),
                    (DType::I32 | DType::Bool, DType::F32) => {
                        map1(x, to, n, |x| (x as i32 as f32).to_bits())
                    }
                    _ => map1(x, to, n, |x| x),
                },
                Code::Number(walk, steps) => {
                    let all = Fill {
                        first: now.first(*walk, *steps),
                        steps: *steps,
                        shape,
                        index: None,
                        to,
                        bad: now.bad,
                    };
                    all.run(|v| v as u32);
                }
                Code::Random(seed, walk, steps) => {
                    shape.each(now.first(*walk, *steps), *steps, |i, v| {
                        let (run, step) = (*x.add(i) as i32, *y.add(i) as i32);
                        *to.add(i) = dropout::bits(*seed, run, step, v as u32);
                    });
                }
                Code::Load(p) => p.mem(now.arena).loads(Fill {
                    first: now.first(p.walk, p.steps),
                    steps: p.steps,
                    shape,
                    index: p.index.map(|i| (i, x)),
                    to,
                    bad: now.bad,
                }),
            }
        }
    }
}
