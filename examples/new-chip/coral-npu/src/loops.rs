//! The code of loop kernels: values of `ir`, registers for them and loops.

use crate::asm::*;
use crate::ir::{Bin, Ir, Op, Ty, Un, Val};
use crate::nest::{Group, Mode, Part, groups, range};
use frugl_ir::{DType, ReduceOp};
use frugl_sched::{Access, Inst, KernelProgram, LoopNest, Reg};
use std::collections::HashMap;

/// The data memory of the chip, which is free. Register `BASE` points into it.
pub const DATA: i32 = 0x0010_0000;
pub const BASE: R = 1;
/// Where spilled vectors start.
const VECTORS: i32 = DATA + 4096;
/// Scratch registers of single instructions.
const T0: R = 2;
const T1: R = 3;

/// An address or index that each loop moves on: its start and its stride for
/// each loop, outer ones first, in bytes for an address.
struct Iv {
    part: usize,
    start: i64,
    strides: Vec<i64>,
}

enum Root {
    Check(Val),
    Store {
        addr: Val,
        off: i32,
        stride: Option<Val>,
        val: Val,
        add: bool,
        span: (i64, i64),
    },
    Reduce {
        acc: usize,
        op: ReduceOp,
        val: Val,
        start: Val,
    },
}

/// What the block of a level does, in order.
#[derive(Copy, Clone)]
enum Item {
    Value(Val),
    Root(usize),
}

struct Lowered {
    ir: Ir,
    roots: Vec<Root>,
    /// The code of each level.
    blocks: Vec<Vec<Item>>,
    /// The values that a later block or the registers of the whole group hold.
    globals: HashMap<Val, usize>,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum Class {
    X,
    F,
    V,
    M,
}

#[derive(Copy, Clone, Debug)]
enum Place {
    Reg(R),
    /// A word at this distance from `BASE`.
    Slot(i32),
    /// A vector at this address.
    Far(i32),
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum Key {
    Const(Op),
    Iv(usize),
    Acc(usize),
    Value(usize, Val),
}

struct Global {
    key: Key,
    class: Class,
    weight: f64,
    place: Place,
}

struct Acc {
    vec: bool,
}

/// How the vector loop of a part runs.
#[derive(Copy, Clone)]
struct Strip {
    /// The elements that a group of registers holds.
    full: usize,
    /// The full vectors and the elements after them.
    times: usize,
    rest: usize,
    lmul: usize,
}

impl Strip {
    fn new(n: usize, lmul: usize) -> Strip {
        let full = 4 * lmul;
        Strip {
            full,
            times: n / full,
            rest: n % full,
            lmul,
        }
    }

    fn single(&self) -> bool {
        self.times + usize::from(self.rest > 0) == 1
    }

    fn most(&self) -> usize {
        if self.times > 0 { self.full } else { self.rest }
    }
}

pub fn loops(p: &KernelProgram, addr: &[u64], l: &LoopNest, asm: &mut Asm) -> Result<(), String> {
    for (g, mode) in groups(p, addr, l) {
        let start = asm.code.len();
        let plain = Mode::Inner(vec![false; g.parts.len()]);
        let done = group(p, addr, l, &g, &mode, asm);
        // A few rare loads have no vector form.
        if done.is_err() && mode != plain {
            asm.code.truncate(start);
            asm.vt = None;
            group(p, addr, l, &g, &plain, asm)?;
        } else {
            done?;
        }
    }
    Ok(())
}

/// Tries the largest groups of vector registers first and halves them for the
/// parts that need more registers.
fn group(
    p: &KernelProgram,
    addr: &[u64],
    l: &LoopNest,
    g: &Group,
    mode: &Mode,
    asm: &mut Asm,
) -> Result<(), String> {
    let fit = |n: usize| [1, 2, 4].into_iter().find(|m| 4 * m >= n).unwrap_or(8);
    let mut lmul: Vec<usize> = (g.parts.iter())
        .map(|q| match mode {
            Mode::Outer => fit(*g.outer.last().unwrap()),
            Mode::Inner(_) => fit(q.inner.last().copied().unwrap_or(1)),
        })
        .collect();
    let (start, vt) = (asm.code.len(), asm.vt);
    loop {
        let mut e = Emit::new(p, addr, l, g, mode, &lmul, std::mem::take(asm));
        let done = e.lower().and_then(|()| {
            e.assign();
            e.emit()
        });
        *asm = std::mem::take(&mut e.asm);
        let mut again = false;
        for (m, spills) in lmul.iter_mut().zip(&e.spills) {
            if *spills > 0 && *m > 1 {
                *m /= 2;
                again = true;
            }
        }
        if !again {
            return done;
        }
        if *mode == Mode::Outer {
            let least = *lmul.iter().min().unwrap();
            lmul.fill(least);
        }
        asm.code.truncate(start);
        asm.vt = vt;
    }
}

struct Emit<'a> {
    p: &'a KernelProgram,
    addr: &'a [u64],
    l: &'a LoopNest,
    g: &'a Group,
    mode: &'a Mode,
    strips: Vec<Option<Strip>>,
    asm: Asm,
    ivs: Vec<Iv>,
    accs: Vec<Acc>,
    acc_of: HashMap<Reg, usize>,
    parts: Vec<Lowered>,
    globals: Vec<Global>,
    global_of: HashMap<Key, usize>,
    /// The registers that blocks use as they need them.
    local: HashMap<Class, Vec<R>>,
    counters: Vec<R>,
    slots: i32,
    far: i32,
    /// How far each of `ivs` is from its place at the start of the iteration.
    moved: Vec<i64>,
    spills: Vec<usize>,
}

fn class(ty: Ty, vec: bool) -> Class {
    match (ty, vec) {
        (Ty::F, false) => Class::F,
        (_, false) => Class::X,
        (Ty::B, true) => Class::M,
        (_, true) => Class::V,
    }
}

impl<'a> Emit<'a> {
    fn new(
        p: &'a KernelProgram,
        addr: &'a [u64],
        l: &'a LoopNest,
        g: &'a Group,
        mode: &'a Mode,
        lmul: &[usize],
        asm: Asm,
    ) -> Emit<'a> {
        let strips = (g.parts.iter().enumerate())
            .map(|(i, q)| match mode {
                Mode::Outer => Some(Strip::new(*g.outer.last().unwrap(), lmul[i])),
                Mode::Inner(v) => v[i].then(|| Strip::new(*q.inner.last().unwrap(), lmul[i])),
            })
            .collect();
        Emit {
            p,
            addr,
            l,
            g,
            mode,
            strips,
            asm,
            ivs: vec![],
            accs: vec![],
            acc_of: HashMap::new(),
            parts: vec![],
            globals: vec![],
            global_of: HashMap::new(),
            local: HashMap::new(),
            counters: vec![],
            slots: 0,
            far: 0,
            moved: vec![],
            spills: vec![0; g.parts.len()],
        }
    }

    // ---- Passes to values ----

    fn lower(&mut self) -> Result<(), String> {
        for at in 0..self.g.parts.len() {
            let part = Lower::run(self, at, &self.g.parts[at])?;
            self.parts.push(part);
        }
        Ok(())
    }

    /// The loop that is a vector in part `at`, counted from the first outer one.
    fn vector_loop(&self, at: usize) -> Option<usize> {
        let k = self.g.outer.len();
        match self.mode {
            Mode::Outer => Some(k - 1),
            Mode::Inner(v) => v[at].then(|| k + self.g.parts[at].inner.len() - 1),
        }
    }

    // ---- Registers for the whole group ----

    fn global(&mut self, key: Key, class: Class, weight: f64) -> usize {
        let g = *self.global_of.entry(key).or_insert_with(|| {
            self.globals.push(Global {
                key,
                class,
                weight: 0.0,
                place: Place::Reg(0),
            });
            self.globals.len() - 1
        });
        self.globals[g].weight += weight;
        g
    }

    fn slot(&mut self) -> i32 {
        self.slots += 1;
        assert!(self.slots <= 1024, "no room for spilled words");
        (self.slots - 1) * 4 - 2048
    }

    fn far(&mut self) -> i32 {
        self.far += 1;
        VECTORS + (self.far - 1) * 128
    }

    fn assign(&mut self) {
        let k = self.g.outer.len();
        let mut runs = vec![1.0; self.parts.len()];
        let mut locals = [3, 2];
        for at in 0..self.parts.len() {
            let mut loops = [&self.g.outer[..], &self.g.parts[at].inner].concat();
            if let (Some(v), Some(s)) = (self.vector_loop(at), self.strips[at]) {
                loops[v] = loops[v].div_ceil(s.full);
            }
            let outer = loops[..k].iter().product::<usize>() as f64;
            let mut to = vec![outer];
            for n in &loops[k..] {
                to.push(to.last().unwrap() * *n as f64);
            }
            runs[at] = *to.last().unwrap();
            let q = &self.parts[at];
            let depth = q.ir.depth;
            // How often each value is read, by the level of the reader.
            let mut uses: Vec<(Val, usize)> = Vec::new();
            let mut own = [0, 0];
            for (level, items) in q.blocks.iter().enumerate() {
                for item in items {
                    let args = match item {
                        Item::Value(v) => {
                            let n = &q.ir.nodes[*v];
                            match class(n.ty, n.vec) {
                                Class::X => own[0] += 1,
                                Class::F => own[1] += 1,
                                _ => {}
                            }
                            n.op.args()
                        }
                        Item::Root(r) => q.roots[*r].args(),
                    };
                    uses.extend(args.into_iter().map(|a| (a, level)));
                }
            }
            locals = [locals[0].max(own[0].min(6)), locals[1].max(own[1].min(10))];
            let mut found = Vec::new();
            for (v, level) in uses {
                let n = &q.ir.nodes[v];
                let key = match n.op {
                    Op::ConstI(0) => continue,
                    Op::ConstF(_) | Op::ConstI(_) => Key::Const(n.op),
                    Op::Iv(i) => Key::Iv(i),
                    Op::Acc(i) => Key::Acc(i),
                    _ if n.level < level => Key::Value(at, v),
                    _ => continue,
                };
                found.push((v, key, class(n.ty, n.vec), to[level.min(depth)]));
            }
            for (v, key, class, weight) in found {
                let g = self.global(key, class, weight);
                self.parts[at].globals.insert(v, g);
            }
        }
        for i in 0..self.ivs.len() {
            let weight = runs[self.ivs[i].part];
            self.global(Key::Iv(i), Class::X, weight);
        }
        for i in 0..self.accs.len() {
            let class = if self.accs[i].vec { Class::V } else { Class::F };
            self.global(Key::Acc(i), class, 1e9);
        }
        // The counters of the loops get the last registers.
        let depth = k + self
            .g
            .parts
            .iter()
            .map(|q| q.inner.len())
            .max()
            .unwrap_or(0);
        assert!(depth <= 12, "{depth} loops");
        let mut x: Vec<R> = (4..32).collect();
        self.counters = x.split_off(x.len() - depth);
        let mut f: Vec<R> = (0..32).collect();
        let locals_x = x.split_off(x.len() - locals[0]);
        let locals_f = f.split_off(f.len() - locals[1]);
        self.local.insert(Class::X, locals_x);
        self.local.insert(Class::F, locals_f);
        let lmul = self
            .strips
            .iter()
            .flatten()
            .map(|s| s.lmul)
            .max()
            .unwrap_or(1);
        let mut v: Vec<R> = (lmul as R..32).step_by(lmul).collect();
        let mut order: Vec<usize> = (0..self.globals.len()).collect();
        let weight = |g: &usize| self.globals[*g].weight;
        order.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
        for g in order {
            let reg = match self.globals[g].class {
                Class::X => x.pop(),
                Class::F => f.pop(),
                _ if v.len() > 2 => v.pop(),
                _ => None,
            };
            self.globals[g].place = match (reg, self.globals[g].class) {
                (Some(r), _) => Place::Reg(r),
                (None, Class::X | Class::F) => Place::Slot(self.slot()),
                _ => {
                    self.spills.iter_mut().for_each(|s| *s += 1);
                    Place::Far(self.far())
                }
            };
        }
        self.local.insert(Class::V, v);
        self.local.insert(Class::M, vec![]);
    }

    // ---- Loops ----

    fn emit(&mut self) -> Result<(), String> {
        self.moved = vec![0; self.ivs.len()];
        for g in 0..self.globals.len() {
            let Global {
                key, class, place, ..
            } = self.globals[g];
            let v = match key {
                Key::Const(Op::ConstF(b)) => b as i32,
                Key::Const(Op::ConstI(c)) => c,
                Key::Iv(i) => self.ivs[i].start as i32,
                _ => continue,
            };
            match (place, class) {
                (Place::Reg(r), Class::F) => {
                    if v != 0 {
                        self.asm.li(T0, v);
                    }
                    self.asm.fmv_w_x(r, if v == 0 { 0 } else { T0 });
                }
                (Place::Reg(r), _) => self.asm.li(r, v),
                (Place::Slot(s), _) => {
                    self.asm.li(T0, v);
                    self.asm.sw(T0, BASE, s);
                }
                _ => unreachable!(),
            }
        }
        self.outer(0)
    }

    fn outer(&mut self, l: usize) -> Result<(), String> {
        let k = self.g.outer.len();
        if l == k {
            return (0..self.parts.len()).try_for_each(|at| self.part(at, None));
        }
        if *self.mode == Mode::Outer && l == k - 1 {
            let strip = self.strips[0].unwrap();
            return self.strip(l, None, strip, &mut |e, vl| {
                (0..e.parts.len()).try_for_each(|at| e.part(at, Some(vl)))
            });
        }
        self.repeat(l, None, self.g.outer[l], 1, &mut |e| e.outer(l + 1))
    }

    /// The full vectors of a loop, then the rest.
    fn strip(
        &mut self,
        l: usize,
        at: Option<usize>,
        s: Strip,
        body: &mut dyn FnMut(&mut Self, usize) -> Result<(), String>,
    ) -> Result<(), String> {
        if s.times > 1 {
            self.asm.vset(Vtype::e32(s.full, s.lmul), T0);
            self.repeat(l, at, s.times, s.full, &mut |e| body(e, s.full))?;
        } else if s.times == 1 {
            body(self, s.full)?;
            if s.rest > 0 {
                let from = vec![0; self.ivs.len()];
                self.advance(l, at, s.full, &from);
            }
        }
        if s.rest > 0 {
            body(self, s.rest)?;
        }
        Ok(())
    }

    /// Moves the indices on by `step` iterations of loop `l`, counted from
    /// where they were when `moved` was `from`.
    fn advance(&mut self, l: usize, at: Option<usize>, step: usize, from: &[i64]) {
        for i in 0..self.ivs.len() {
            if at.is_some_and(|at| at != self.ivs[i].part) {
                continue;
            }
            let to = from[i] + self.ivs[i].strides[l] * step as i64;
            let by = to - self.moved[i];
            self.moved[i] = to;
            if by == 0 {
                continue;
            }
            match self.globals[self.global_of[&Key::Iv(i)]].place {
                Place::Reg(r) => self.asm.add_imm(r, r, by, T0),
                Place::Slot(s) => {
                    self.asm.lw(T1, BASE, s);
                    self.asm.add_imm(T1, T1, by, T0);
                    self.asm.sw(T1, BASE, s);
                }
                Place::Far(_) => unreachable!(),
            }
        }
    }

    /// Runs `body` `n` times, with `step` iterations of loop `l` in each.
    fn repeat(
        &mut self,
        l: usize,
        at: Option<usize>,
        n: usize,
        step: usize,
        body: &mut dyn FnMut(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        let counter = self.counters[l];
        self.asm.li(counter, n as i32);
        let before = self.moved.clone();
        // The vector state at the top must be that at the end. The first try
        // is the state from before the loop, the second that from its end and
        // the last one no known state.
        let (base, first) = (self.asm.code.len(), self.asm.vt);
        for last in [false, false, true] {
            let (start, entry) = (self.asm.code.len(), self.asm.vt);
            let (slots, far, spills) = (self.slots, self.far, self.spills.clone());
            self.moved.fill(0);
            body(self)?;
            self.advance(l, at, step, &vec![0; self.ivs.len()]);
            if last || self.asm.vt == entry {
                self.asm.addi(counter, counter, -1);
                self.asm.loop_back(counter, start);
                break;
            }
            let end = self.asm.vt;
            self.asm.code.truncate(base);
            (self.slots, self.far, self.spills) = (slots, far, spills);
            self.asm.vt = first;
            match end {
                Some(end) if base == start => self.asm.vset(end, T0),
                _ => self.asm.vt = None,
            }
        }
        for i in 0..self.ivs.len() {
            let ours = at.is_none_or(|at| at == self.ivs[i].part);
            let far = if ours {
                self.ivs[i].strides[l] * (n * step) as i64
            } else {
                0
            };
            self.moved[i] = before[i] + far;
        }
        Ok(())
    }

    /// One part, for `vl` iterations of the last outer loop if that is a vector.
    fn part(&mut self, at: usize, vl: Option<usize>) -> Result<(), String> {
        let depth = self.parts[at].ir.depth;
        let strip = self.strips[at];
        let whole = strip.map(|s| Vtype::e32(vl.unwrap_or(s.most()), s.lmul));
        // The reductions that start before the loops.
        let mut open = Vec::new();
        for r in &self.parts[at].roots {
            if let Root::Reduce { acc, op, start, .. } = r {
                open.push((*acc, *op, *start));
            }
        }
        let inner = strip.filter(|_| vl.is_none());
        let direct = depth == 0 || depth == 1 && inner.is_some_and(|s| s.single());
        let long = inner.is_some() && !direct;
        // Where a sum of vectors is while its loops run.
        let mut sums: HashMap<usize, Place> = HashMap::new();
        let mut lent = Vec::new();
        if !direct {
            for &(acc, _, start) in &open {
                let to = self.globals[self.global_of[&Key::Acc(acc)]].place;
                let from = self.scalar_global(at, start);
                if long || vl.is_some() {
                    let to = if long {
                        let pool = self.local.get_mut(&Class::V).unwrap();
                        if pool.len() > 2 {
                            let r = pool.remove(0);
                            lent.push(r);
                            Place::Reg(r)
                        } else {
                            self.spills[at] += 1;
                            Place::Far(self.far())
                        }
                    } else {
                        to
                    };
                    self.asm.vset(whole.unwrap(), T0);
                    // Group 0 is free outside of blocks.
                    let r = if let Place::Reg(r) = to { r } else { 0 };
                    self.asm.splat(true, r, from);
                    self.store_place(to, r, Class::V);
                    sums.insert(acc, to);
                } else {
                    match to {
                        Place::Reg(r) => self.asm.fmv(r, from),
                        _ => self.store_place(to, from, Class::F),
                    }
                }
            }
        }
        self.level(at, 0, vl, direct, &sums)?;
        if long {
            for &(acc, op, _) in &open {
                self.asm.vset(whole.unwrap(), T0);
                let from = match sums[&acc] {
                    Place::Reg(r) => r,
                    place => {
                        self.load_place(place, 0, Class::V);
                        0
                    }
                };
                self.fold(op, from, acc);
            }
        }
        let pool = self.local.get_mut(&Class::V).unwrap();
        lent.into_iter().rev().for_each(|r| pool.insert(0, r));
        Ok(())
    }

    /// Adds up the elements of a vector to a reduction.
    fn fold(&mut self, op: ReduceOp, from: R, acc: usize) {
        // The first register is never one of a value here.
        match op {
            ReduceOp::Sum => {
                self.asm.vzero_s(0);
                self.asm.v(VFREDUSUM, 0, from, V::V(0));
            }
            ReduceOp::Max => self.asm.v(VFREDMAX, 0, from, V::V(from)),
        }
        match self.globals[self.global_of[&Key::Acc(acc)]].place {
            Place::Reg(r) => self.asm.vfmv_f_s(r, 0),
            place => {
                let r = *self.local[&Class::F].last().unwrap();
                self.asm.vfmv_f_s(r, 0);
                self.store_place(place, r, Class::F);
            }
        }
    }

    /// A constant or other scalar float of the group in a register.
    fn scalar_global(&mut self, at: usize, v: Val) -> R {
        match self.globals[self.parts[at].globals[&v]].place {
            Place::Reg(r) => r,
            place => {
                let r = *self.local[&Class::F].last().unwrap();
                self.load_place(place, r, Class::F);
                r
            }
        }
    }

    fn load_place(&mut self, place: Place, r: R, class: Class) {
        match (place, class) {
            (Place::Reg(_), _) => {}
            (Place::Slot(s), Class::X) => self.asm.lw(r, BASE, s),
            (Place::Slot(s), _) => self.asm.flw(r, BASE, s),
            (Place::Far(a), _) => {
                self.asm.li(T0, a);
                self.asm.vmem(false, 4, r, T0, None);
            }
        }
    }

    fn store_place(&mut self, place: Place, r: R, class: Class) {
        match (place, class) {
            (Place::Reg(_), _) => {}
            (Place::Slot(s), Class::X) => self.asm.sw(r, BASE, s),
            (Place::Slot(s), _) => self.asm.fsw(r, BASE, s),
            (Place::Far(a), _) => {
                self.asm.li(T0, a);
                self.asm.vmem(true, 4, r, T0, None);
            }
        }
    }

    fn level(
        &mut self,
        at: usize,
        level: usize,
        vl: Option<usize>,
        direct: bool,
        sums: &HashMap<usize, Place>,
    ) -> Result<(), String> {
        let depth = self.parts[at].ir.depth;
        Block::run(self, at, level, vl, direct, sums)?;
        if level == depth {
            return Ok(());
        }
        let l = self.g.outer.len() + level;
        match self.strips[at] {
            Some(s) if vl.is_none() && level == depth - 1 => {
                self.strip(l, Some(at), s, &mut |e, vl| {
                    Block::run(e, at, depth, Some(vl), direct, sums)
                })
            }
            _ => {
                let n = self.g.parts[at].inner[level];
                self.repeat(l, Some(at), n, 1, &mut |e| {
                    e.level(at, level + 1, vl, direct, sums)
                })
            }
        }
    }
}

impl Root {
    fn args(&self) -> Vec<Val> {
        match *self {
            Root::Check(v) => vec![v],
            Root::Store {
                addr, stride, val, ..
            } => [addr, val].into_iter().chain(stride).collect(),
            Root::Reduce { val, start, .. } => vec![val, start],
        }
    }
}

/// Turns one pass into values.
struct Lower<'e, 'a> {
    e: &'e mut Emit<'a>,
    at: usize,
    q: &'a Part,
    loops: Vec<usize>,
    vector: Option<usize>,
    ir: Ir,
    regs: HashMap<Reg, Val>,
    roots: Vec<Root>,
    /// The bytes that each load can reach.
    spans: HashMap<Val, (i64, i64)>,
    stored: Vec<(i64, i64)>,
}

impl<'e, 'a> Lower<'e, 'a> {
    fn run(e: &'e mut Emit<'a>, at: usize, q: &'a Part) -> Result<Lowered, String> {
        let loops = [&e.g.outer[..], &q.inner].concat();
        let vector = e.vector_loop(at);
        let ir = Ir {
            depth: q.inner.len(),
            ..Ir::default()
        };
        let spans = HashMap::new();
        let mut l = Lower {
            e,
            at,
            q,
            loops,
            vector,
            ir,
            regs: HashMap::new(),
            roots: vec![],
            spans,
            stored: vec![],
        };
        l.pass()?;
        let blocks = l.blocks();
        Ok(Lowered {
            ir: l.ir,
            roots: l.roots,
            blocks,
            globals: HashMap::new(),
        })
    }

    fn reg(&mut self, r: Reg) -> Result<Val, String> {
        if let Some(&v) = self.regs.get(&r) {
            return Ok(v);
        }
        let acc = *self
            .e
            .acc_of
            .get(&r)
            .ok_or_else(|| format!("no value for r{}", r.0))?;
        let vec = self.e.accs[acc].vec;
        let level = if vec { self.ir.depth } else { 0 };
        let v = self.ir.leaf(Op::Acc(acc), Ty::F, vec, level);
        self.regs.insert(r, v);
        Ok(v)
    }

    /// The value `start + sum(strides * indices)`, without the part of the
    /// vector loop inside of a vector. With `near` it can be another one, and
    /// the second result is the distance to it.
    fn iv(&mut self, start: i64, strides: &[i64], near: bool) -> (Val, i32) {
        // A vector loop that runs once does not move.
        let mut strides = strides.to_vec();
        if let (Some(v), Some(s)) = (self.vector, self.e.strips[self.at])
            && s.single()
        {
            strides[v] = 0;
        }
        if strides.iter().all(|s| *s == 0) {
            return (self.ir.i(start as i32), 0);
        }
        let at = self.at;
        let found = self.e.ivs.iter().position(|i| {
            let far = (start - i.start).abs();
            i.part == at && i.strides == strides && (far == 0 || near && far < 2048)
        });
        let i = found.unwrap_or_else(|| {
            self.e.ivs.push(Iv {
                part: at,
                start,
                strides: strides.clone(),
            });
            self.e.ivs.len() - 1
        });
        let k = self.e.g.outer.len();
        let level = strides[k..]
            .iter()
            .rposition(|s| *s != 0)
            .map_or(0, |l| l + 1);
        let v = self.ir.leaf(Op::Iv(i), Ty::I, false, level);
        (v, (start - self.e.ivs[i].start) as i32)
    }

    /// A sum of loop indices.
    fn index(&mut self, strides: &[isize]) -> Val {
        let strides: Vec<i64> = strides.iter().map(|s| *s as i64).collect();
        let (base, _) = self.iv(0, &strides, false);
        match self.vector.map(|v| strides[v]) {
            None | Some(0) => base,
            Some(s) => {
                let id = self.ir.leaf(Op::Vid, Ty::I, true, self.ir.depth);
                let s = self.ir.i(s as i32);
                let steps = self.ir.bin(Bin::IMul, id, s);
                self.ir.bin(Bin::IAdd, steps, base)
            }
        }
    }

    /// The address of an access: a value, a distance from it, the byte stride
    /// of a vector, and the byte offsets if it reads a vector of indices.
    fn address(&mut self, a: &Access) -> Result<(Val, i32, Option<i64>, Option<Val>), String> {
        let (start, strides) = self.e.p.affine(self.e.addr, a);
        let strides: Vec<i64> = strides.iter().map(|s| *s as i64).collect();
        let step = self.vector.map(|v| strides[v]);
        let index = match &a.index {
            None => None,
            Some(x) => {
                let r = self.reg(x.reg)?;
                let bound = self.ir.i(x.bound as i32);
                let level = self.ir.nodes[r].level;
                let vec = self.ir.vec(r);
                let check = self.ir.leaf(Op::Check(r, bound), Ty::I, vec, level);
                self.roots.push(Root::Check(check));
                let size = self.e.p.buffer(a.buf).dtype.size() as i64;
                let scale = self.ir.i((x.stride as i64 * size) as i32);
                Some(self.ir.bin(Bin::IMul, r, scale))
            }
        };
        let near = step.is_none_or(|s| s == 0) && index.is_none();
        let (base, off) = self.iv(start as i64, &strides, near);
        match index {
            None => Ok((base, off, step, None)),
            Some(i) if self.ir.vec(i) => {
                let step = step.unwrap_or(0);
                let mut i = i;
                if step != 0 {
                    let id = self.ir.leaf(Op::Vid, Ty::I, true, self.ir.depth);
                    let s = self.ir.i(step as i32);
                    let steps = self.ir.bin(Bin::IMul, id, s);
                    i = self.ir.bin(Bin::IAdd, i, steps);
                }
                Ok((base, 0, None, Some(i)))
            }
            Some(i) => Ok((self.ir.bin(Bin::IAdd, base, i), 0, step, None)),
        }
    }

    fn dtype(&self, a: &Access) -> Result<(Ty, bool), String> {
        match self.e.p.buffer(a.buf).dtype {
            DType::F32 => Ok((Ty::F, false)),
            DType::I32 => Ok((Ty::I, false)),
            DType::Bool => Ok((Ty::B, true)),
            d => Err(format!("no code for a buffer of {d:?}")),
        }
    }

    fn load(&mut self, a: &Access) -> Result<Val, String> {
        let (ty, byte) = self.dtype(a)?;
        let span = range(self.e.p, self.e.addr, a, &self.loops);
        let (addr, off, step, idx) = self.address(a)?;
        let depth = self.ir.depth;
        let v = if let Some(idx) = idx {
            if byte {
                return Err("no code for a vector of picked bools".into());
            }
            self.ir.leaf(Op::LoadX { base: addr, idx }, ty, true, depth)
        } else {
            let vec = step.is_some_and(|s| s != 0);
            let size = if byte { 1 } else { 4 };
            let stride = step
                .filter(|s| vec && *s != size)
                .map(|s| self.ir.i(s as i32));
            // A value that the pass can change is not read ahead of its loops.
            let late = vec || self.stored.iter().any(|s| s.0 < span.1 && span.0 < s.1);
            let level = if late {
                depth
            } else {
                self.ir.nodes[addr].level
            };
            self.ir.leaf(
                Op::Load {
                    addr,
                    off,
                    stride,
                    byte,
                },
                ty,
                vec,
                level,
            )
        };
        self.spans.insert(v, span);
        Ok(v)
    }

    fn pass(&mut self) -> Result<(), String> {
        let pass = &self.q.pass;
        let ty = |d: DType| match d {
            DType::F32 => Ok(Ty::F),
            DType::I32 => Ok(Ty::I),
            DType::Bool => Ok(Ty::B),
            d => Err(format!("no code for registers of {d:?}")),
        };
        for s in &pass.stores {
            let span = range(self.e.p, self.e.addr, &s.access, &self.loops);
            self.stored.push(span);
        }
        // Products that only a sum reads become one instruction with it.
        let mut reads: HashMap<Reg, usize> = HashMap::new();
        for (_, i) in &pass.insts {
            let mut read = |r: &Reg| *reads.entry(*r).or_default() += 1;
            match i {
                Inst::Unary(_, a) | Inst::Cast(a) => read(a),
                Inst::Binary(_, a, b) => [a, b].into_iter().for_each(read),
                Inst::Select(a, b, c) => [a, b, c].into_iter().for_each(read),
                _ => {}
            }
        }
        (pass.stores.iter().map(|s| &s.value))
            .chain(pass.reductions.iter().map(|r| &r.value))
            .for_each(|r| *reads.entry(*r).or_default() += 1);
        for (r, inst) in &pass.insts {
            let want = ty(self.e.l.regs[r.index()])?;
            let v = match inst {
                Inst::Load(a) => self.load(a)?,
                Inst::Const(c) => match want {
                    Ty::F => self.ir.f(*c as f32),
                    Ty::I => self.ir.i(*c as i64 as i32),
                    Ty::B => {
                        let (c, zero) = (self.ir.i(i32::from(*c != 0.0)), self.ir.i(0));
                        self.ir.bin(Bin::INe, c, zero)
                    }
                },
                Inst::Index(k) => self.index(&self.q.lins[*k]),
                Inst::Unary(op, a) => {
                    let a = self.reg(*a)?;
                    self.ir.unary(*op, a)
                }
                Inst::Binary(op, a, b) => {
                    let once = [reads[a] == 1, reads[b] == 1];
                    let (a, b) = (self.reg(*a)?, self.reg(*b)?);
                    match self.fused(*op, a, b, once) {
                        Some(v) => v,
                        None => self.ir.binary(*op, a, b)?,
                    }
                }
                Inst::Select(c, a, b) => {
                    let (c, a, b) = (self.reg(*c)?, self.reg(*a)?, self.reg(*b)?);
                    self.ir.sel(c, a, b)
                }
                Inst::Cast(a) => {
                    let a = self.reg(*a)?;
                    self.ir.cast(a, want)
                }
                Inst::Random {
                    seed,
                    run,
                    step,
                    strides,
                } => {
                    let (run, step) = (self.reg(*run)?, self.reg(*step)?);
                    let element = self.index(strides);
                    self.ir.random(*seed, run, step, element)
                }
            };
            let v = self.ir.cast(v, want);
            self.regs.insert(*r, v);
        }
        for r in &pass.reductions {
            let mut val = self.reg(r.value)?;
            // A vector over an inner loop ends as one number.
            let outer = *self.e.mode == Mode::Outer;
            if self.vector.is_some() {
                val = self.ir.wide(val);
            }
            let start = match r.op {
                ReduceOp::Sum => 0.0,
                ReduceOp::Max => f32::NEG_INFINITY,
            };
            let start = self.ir.f(start);
            let acc = self.e.accs.len();
            self.e.accs.push(Acc { vec: outer });
            self.e.acc_of.insert(r.acc, acc);
            self.roots.push(Root::Reduce {
                acc,
                op: r.op,
                val,
                start,
            });
        }
        for (s, &span) in pass.stores.iter().zip(&self.stored.clone()) {
            let (want, byte) = self.dtype(&s.access)?;
            let val = self.reg(s.value)?;
            let mut val = self.ir.cast(val, want);
            let (addr, off, step, idx) = self.address(&s.access)?;
            if idx.is_some() || self.vector.is_some() && step == Some(0) {
                return Err("no code for a vector of stores to picked places".into());
            }
            if self.vector.is_some() {
                val = self.ir.wide(val);
            }
            let size = if byte { 1 } else { 4 };
            let stride = step.filter(|s| *s != size).map(|s| self.ir.i(s as i32));
            self.roots.push(Root::Store {
                addr,
                off,
                stride,
                val,
                add: s.accumulate,
                span,
            });
        }
        Ok(())
    }

    /// `a op b` as one instruction, if one of them is a product that nothing
    /// else reads.
    fn fused(&mut self, op: frugl_ir::BinaryOp, a: Val, b: Val, once: [bool; 2]) -> Option<Val> {
        use frugl_ir::BinaryOp::{Add, Sub};
        let product = |v: Val, once: bool| match self.ir.nodes[v].op {
            Op::Bin(Bin::FMul, x, y) if once => Some((x, y)),
            _ => None,
        };
        let (neg, (x, y), c) = match op {
            Add if let Some(p) = product(b, once[1]) => (false, p, a),
            Add if let Some(p) = product(a, once[0]) => (false, p, b),
            Sub if let Some(p) = product(b, once[1]) => (true, p, a),
            _ => return None,
        };
        let varies = self.ir.vec(x) || self.ir.vec(y);
        (varies == self.ir.vec(c)).then(|| self.ir.fma(neg, x, y, c))
    }

    /// The values and roots of each level in an order that needs few
    /// registers: each value right before what reads it.
    fn blocks(&self) -> Vec<Vec<Item>> {
        let mut weight = vec![0usize; self.ir.nodes.len()];
        for (v, n) in self.ir.nodes.iter().enumerate() {
            weight[v] = 1 + n.op.args().iter().map(|&a| weight[a]).max().unwrap_or(0);
        }
        let mut blocks = vec![Vec::new(); self.ir.depth + 1];
        let mut done = vec![false; self.ir.nodes.len()];
        fn visit(ir: &Ir, v: Val, weight: &[usize], done: &mut [bool], blocks: &mut [Vec<Item>]) {
            if std::mem::replace(&mut done[v], true) {
                return;
            }
            let n = &ir.nodes[v];
            let mut args = n.op.args();
            args.sort_by_key(|&a| std::cmp::Reverse(weight[a]));
            args.into_iter()
                .for_each(|a| visit(ir, a, weight, done, blocks));
            if !matches!(n.op, Op::ConstF(_) | Op::ConstI(_) | Op::Acc(_) | Op::Iv(_)) {
                blocks[n.level].push(Item::Value(v));
            }
        }
        // The loads that the roots need.
        let mut need = vec![false; self.ir.nodes.len()];
        let mut open: Vec<Val> = self.roots.iter().flat_map(Root::args).collect();
        while let Some(v) = open.pop() {
            if !std::mem::replace(&mut need[v], true) {
                open.extend(self.ir.nodes[v].op.args());
            }
        }
        let mut loads: Vec<(&Val, &(i64, i64))> =
            self.spans.iter().filter(|(v, _)| need[**v]).collect();
        loads.sort();
        for (r, root) in self.roots.iter().enumerate() {
            if let Root::Store { span, .. } = root {
                // All loads of an iteration come before its stores.
                for &(&v, s) in &loads {
                    if s.0 < span.1 && span.0 < s.1 {
                        visit(&self.ir, v, &weight, &mut done, &mut blocks);
                    }
                }
            }
            let mut args = root.args();
            args.sort_by_key(|&a| std::cmp::Reverse(weight[a]));
            args.into_iter()
                .for_each(|a| visit(&self.ir, a, &weight, &mut done, &mut blocks));
            if !matches!(root, Root::Check(_)) {
                blocks[self.ir.depth].push(Item::Root(r));
            }
        }
        blocks
    }
}

/// The code of one level of a part. Values get registers one after another. If
/// there are none left, the one that is read last goes to memory.
struct Block<'e, 'a> {
    e: &'e mut Emit<'a>,
    at: usize,
    vt: Option<Vtype>,
    items: Vec<Item>,
    /// Where each value is read, last one first.
    uses: HashMap<Val, Vec<usize>>,
    here: HashMap<Val, R>,
    /// The values in memory.
    saved: HashMap<Val, Place>,
    /// Each register that is not a value of the whole group and what it holds.
    files: HashMap<Class, Vec<(R, Held)>>,
    now: usize,
}

#[derive(Copy, Clone, PartialEq, Debug)]
enum Held {
    Free,
    /// A value, and whether the instruction at hand needs it.
    Value(Val, bool),
    /// Scratch of the instruction at hand.
    Temp,
}

impl<'e, 'a> Block<'e, 'a> {
    fn run(
        e: &'e mut Emit<'a>,
        at: usize,
        level: usize,
        vl: Option<usize>,
        direct: bool,
        sums: &HashMap<usize, Place>,
    ) -> Result<(), String> {
        let items = e.parts[at].blocks[level].clone();
        if items.is_empty() {
            return Ok(());
        }
        let strip = e.strips[at];
        let vt = vl.zip(strip).map(|(vl, s)| Vtype::e32(vl, s.lmul));
        let mut uses: HashMap<Val, Vec<usize>> = HashMap::new();
        for (i, item) in items.iter().enumerate().rev() {
            for a in e.parts[at].args(*item) {
                uses.entry(a).or_default().push(i);
            }
        }
        let mut files: HashMap<Class, Vec<(R, Held)>> = (e.local.iter())
            .map(|(c, r)| (*c, r.iter().map(|r| (*r, Held::Free)).collect()))
            .collect();
        // The largest groups of the kernel set the first registers apart. The
        // group of the mask register has room for more masks.
        let most = e.strips.iter().flatten().map(|s| s.lmul).max().unwrap_or(1) as R;
        files.insert(Class::M, (1..most).map(|r| (r, Held::Free)).collect());
        if let Some(s) = strip
            && (s.lmul as R) < most
        {
            // Smaller groups fit more often into the same registers.
            let v = &files[&Class::V];
            let split = v
                .iter()
                .flat_map(|(r, h)| (*r..*r + most).step_by(s.lmul).map(move |r| (r, *h)));
            let split = split.collect();
            files.insert(Class::V, split);
        }
        let mut b = Block {
            e,
            at,
            vt,
            items,
            uses,
            here: HashMap::new(),
            saved: HashMap::new(),
            files,
            now: 0,
        };
        for i in 0..b.items.len() {
            b.now = i;
            b.item(b.items[i], direct, sums)?;
            b.finish();
        }
        Ok(())
    }

    fn node(&self, v: Val) -> &crate::ir::Node {
        &self.e.parts[self.at].ir.nodes[v]
    }

    fn class(&self, v: Val) -> Class {
        let n = self.node(v);
        class(n.ty, n.vec)
    }

    /// The place of a value of the whole group.
    fn home(&self, v: Val) -> Option<Place> {
        let g = self.e.parts[self.at].globals.get(&v)?;
        Some(self.e.globals[*g].place)
    }

    fn next(&self, v: Val, from: usize) -> usize {
        let uses = self.uses.get(&v).map_or(&[][..], |u| u);
        uses.iter()
            .rev()
            .copied()
            .find(|&u| u >= from)
            .unwrap_or(usize::MAX)
    }

    /// Whether nothing in this block after the instruction at hand reads `v`
    /// and its register is free then.
    fn dies(&self, v: Val) -> bool {
        self.next(v, self.now + 1) == usize::MAX && !matches!(self.home(v), Some(Place::Reg(_)))
    }

    fn vset(&mut self) {
        if let Some(vt) = self.vt {
            self.e.asm.vset(vt, T0);
        }
    }

    fn hold(&mut self, class: Class, r: R, held: Held) {
        let files = self.files.get_mut(&class).unwrap();
        if let Some(f) = files.iter_mut().find(|f| f.0 == r) {
            f.1 = held;
        } else if class == Class::M {
            self.hold(Class::V, r, held);
        }
    }

    /// A free register, which may take one from another value.
    fn alloc(&mut self, class: Class, held: Held) -> Result<R, String> {
        let free = |f: &&mut (R, Held)| f.1 == Held::Free;
        if let Some(f) = self.files.get_mut(&class).unwrap().iter_mut().find(free) {
            f.1 = held;
            return Ok(f.0);
        }
        if class == Class::M {
            return self.alloc(Class::V, held);
        }
        let victim = (self.files[&class].iter())
            .filter_map(|(r, h)| match h {
                Held::Value(v, false) if self.class(*v) == class => {
                    Some((self.next(*v, self.now), *r, *v))
                }
                _ => None,
            })
            .max();
        let Some((_, r, v)) = victim else {
            self.e.spills[self.at] += 1;
            return Err("a kernel needs more registers than there are".into());
        };
        if !self.saved.contains_key(&v) && self.home(v).is_none() {
            let place = match class {
                Class::V => {
                    self.vset();
                    Place::Far(self.e.far())
                }
                _ => Place::Slot(self.e.slot()),
            };
            self.e.store_place(place, r, class);
            self.saved.insert(v, place);
        }
        if class == Class::V {
            self.e.spills[self.at] += 1;
        }
        self.here.remove(&v);
        self.hold(class, r, held);
        Ok(r)
    }

    /// The register of a value that the instruction at hand reads.
    fn get(&mut self, v: Val) -> Result<R, String> {
        if self.node(v).op == Op::ConstI(0) {
            return Ok(0);
        }
        let home = self.home(v);
        if let Some(Place::Reg(r)) = home {
            return Ok(r);
        }
        let class = self.class(v);
        if let Some(&r) = self.here.get(&v) {
            self.hold(class, r, Held::Value(v, true));
            return Ok(r);
        }
        let place = home.or(self.saved.get(&v).copied());
        let place = place.ok_or("a value is read before it is there")?;
        let r = self.alloc(class, Held::Value(v, true))?;
        if class == Class::V {
            self.vset();
        }
        self.e.load_place(place, r, class);
        self.here.insert(v, r);
        Ok(r)
    }

    /// Frees the registers of the values that `args` reads last.
    fn free(&mut self, args: &[Val]) {
        for &a in args {
            if self.dies(a)
                && let Some(r) = self.here.remove(&a)
            {
                self.hold(self.class(a), r, Held::Free);
            }
        }
    }

    /// The register for a new value.
    fn def(&mut self, v: Val) -> Result<R, String> {
        if let Some(Place::Reg(r)) = self.home(v) {
            return Ok(r);
        }
        let class = self.class(v);
        // A mask that only the next merge reads goes to its register.
        if class == Class::M && self.uses.get(&v).is_some_and(|u| u.len() == 1) {
            let last = self.uses[&v][0];
            let merges = |i: &Item| match i {
                Item::Value(v) => matches!(self.node(*v).op, Op::Sel(..)) && self.node(*v).vec,
                Item::Root(_) => true,
            };
            let other = self
                .here
                .iter()
                .any(|(v, r)| *r == 0 && self.class(*v) == Class::M);
            if !other
                && merges(&self.items[last])
                && !self.items[self.now + 1..last].iter().any(merges)
            {
                self.here.insert(v, 0);
                return Ok(0);
            }
        }
        let r = self.alloc(class, Held::Value(v, true))?;
        self.here.insert(v, r);
        Ok(r)
    }

    fn temp(&mut self, class: Class) -> Result<R, String> {
        self.alloc(class, Held::Temp)
    }

    /// After an instruction: its scratch and all values read last are free.
    fn finish(&mut self) {
        let (now, uses) = (self.now, &self.uses);
        let mut dead = Vec::new();
        for f in self.files.values_mut().flatten() {
            match f.1 {
                Held::Temp => f.1 = Held::Free,
                Held::Value(v, _) => {
                    let later = uses.get(&v).is_some_and(|u| u[0] > now);
                    f.1 = if later {
                        Held::Value(v, false)
                    } else {
                        Held::Free
                    };
                    if !later {
                        dead.push(v);
                    }
                }
                Held::Free => {}
            }
        }
        for v in dead {
            self.here.remove(&v);
        }
        // The mask register is in no file.
        self.here
            .retain(|v, r| *r != 0 || uses.get(v).is_some_and(|u| u[0] > now));
    }

    fn operand(&mut self, v: Val) -> Result<V, String> {
        let r = self.get(v)?;
        Ok(if self.node(v).vec { V::V(r) } else { V::S(r) })
    }

    fn item(
        &mut self,
        item: Item,
        direct: bool,
        sums: &HashMap<usize, Place>,
    ) -> Result<(), String> {
        match item {
            Item::Value(v) => {
                if self.node(v).vec {
                    self.vset();
                    self.vector(v)?;
                } else {
                    self.scalar(v)?;
                }
                // A value of the whole group that has no register.
                if let Some(place @ (Place::Slot(_) | Place::Far(_))) = self.home(v)
                    && let Some(&r) = self.here.get(&v)
                {
                    self.e.store_place(place, r, self.class(v));
                }
                Ok(())
            }
            Item::Root(r) => {
                self.vset();
                match self.e.parts[self.at].roots[r] {
                    Root::Check(_) => Ok(()),
                    Root::Store {
                        addr,
                        off,
                        stride,
                        val,
                        add,
                        ..
                    } => self.store(addr, off, stride, val, add),
                    Root::Reduce {
                        acc,
                        op,
                        val,
                        start,
                    } => self.reduce(acc, op, val, start, direct, sums),
                }
            }
        }
    }

    fn store(
        &mut self,
        addr: Val,
        off: i32,
        stride: Option<Val>,
        val: Val,
        add: bool,
    ) -> Result<(), String> {
        let (a, v) = (self.get(addr)?, self.get(val)?);
        let n = self.node(val).clone();
        if !n.vec {
            match n.ty {
                Ty::B => self.e.asm.sb(v, a, off),
                Ty::I => self.e.asm.sw(v, a, off),
                Ty::F => {
                    let mut v = v;
                    if add {
                        let t = self.temp(Class::F)?;
                        self.e.asm.flw(t, a, off);
                        self.e.asm.fpu(0, 7, t, t, v);
                        v = t;
                    }
                    self.e.asm.fsw(v, a, off);
                }
            }
            return Ok(());
        }
        let s = stride.map(|s| self.get(s)).transpose()?;
        if n.ty == Ty::B {
            let t = self.temp(Class::V)?;
            if v != 0 {
                self.e.asm.vmv1r(0, v);
            }
            let vt = self.vt.unwrap();
            self.e.asm.vset(
                Vtype {
                    sew: 8,
                    lmul8: vt.lmul8 / 4,
                    ..vt
                },
                T0,
            );
            self.e.asm.splat(false, t, 0);
            self.e.asm.vmerge1(t, t);
            self.e.asm.vmem(true, 1, t, a, s);
            return Ok(());
        }
        let mut v = v;
        if add {
            let t = self.temp(Class::V)?;
            self.e.asm.vmem(false, 4, t, a, s);
            self.e.asm.v(VFADD, t, t, V::V(v));
            v = t;
        }
        self.e.asm.vmem(true, 4, v, a, s);
        Ok(())
    }

    fn reduce(
        &mut self,
        acc: usize,
        op: ReduceOp,
        val: Val,
        start: Val,
        direct: bool,
        sums: &HashMap<usize, Place>,
    ) -> Result<(), String> {
        let v = self.get(val)?;
        let home = self.e.globals[self.e.global_of[&Key::Acc(acc)]].place;
        let whole = self.e.accs[acc].vec;
        let vop = if op == ReduceOp::Sum { VFADD } else { VFMAX };
        if self.node(val).vec && !whole && direct {
            // No mask is live in the mask register at a root.
            self.e.fold(op, v, acc);
            return Ok(());
        }
        if self.node(val).vec {
            let place = if whole { home } else { sums[&acc] };
            let r = match place {
                Place::Reg(r) => r,
                _ => self.temp(Class::V)?,
            };
            if direct {
                let s = self.get(start)?;
                self.e.asm.v(vop, r, v, V::S(s));
            } else {
                self.e.load_place(place, r, Class::V);
                self.e.asm.v(vop, r, r, V::V(v));
            }
            self.e.store_place(place, r, Class::V);
            return Ok(());
        }
        let r = match home {
            Place::Reg(r) => r,
            _ => self.temp(Class::F)?,
        };
        let from = if direct {
            self.get(start)?
        } else {
            self.e.load_place(home, r, Class::F);
            r
        };
        match op {
            ReduceOp::Sum => self.e.asm.fpu(0, 7, r, v, from),
            ReduceOp::Max => self.e.asm.fpu(0x14, 1, r, v, from),
        }
        self.e.store_place(home, r, Class::F);
        Ok(())
    }

    fn scalar(&mut self, v: Val) -> Result<(), String> {
        let n = self.node(v).clone();
        let args = n.op.args();
        let r: Vec<R> = args
            .iter()
            .map(|&a| self.get(a))
            .collect::<Result<_, _>>()?;
        if let Op::Check(..) = n.op {
            self.e.asm.check(r[0], r[1]);
            return Ok(());
        }
        // A choice writes its result before it reads the second value.
        let early = matches!(n.op, Op::Sel(..));
        if !early {
            self.free(&args);
        }
        let d = self.def(v)?;
        let asm = &mut self.e.asm;
        match n.op {
            Op::Load {
                off, byte: true, ..
            } => asm.lbu(d, r[0], off),
            Op::Load { off, .. } if n.ty == Ty::F => asm.flw(d, r[0], off),
            Op::Load { off, .. } => asm.lw(d, r[0], off),
            Op::Bin(k, ..) => {
                let (a, b) = (r[0], r[1]);
                match k {
                    Bin::FAdd => asm.fpu(0x00, 7, d, a, b),
                    Bin::FSub => asm.fpu(0x04, 7, d, a, b),
                    Bin::FMul => asm.fpu(0x08, 7, d, a, b),
                    Bin::FDiv => asm.fpu(0x0C, 7, d, a, b),
                    Bin::FMin => asm.fpu(0x14, 0, d, a, b),
                    Bin::FMax => asm.fpu(0x14, 1, d, a, b),
                    Bin::FEq => asm.fpu(0x50, 2, d, a, b),
                    Bin::FLt => asm.fpu(0x50, 1, d, a, b),
                    Bin::FLe => asm.fpu(0x50, 0, d, a, b),
                    Bin::FNe => {
                        asm.fpu(0x50, 2, d, a, b);
                        asm.xori(d, d, 1);
                    }
                    Bin::IAdd => asm.add(d, a, b),
                    Bin::ISub => asm.alu(0x20, 0, d, a, b),
                    Bin::IMul => asm.mul(d, a, b),
                    Bin::IMulhu => asm.alu(1, 3, d, a, b),
                    Bin::IAnd | Bin::BAnd => asm.alu(0, 7, d, a, b),
                    Bin::BOr => asm.alu(0, 6, d, a, b),
                    Bin::IXor => asm.alu(0, 4, d, a, b),
                    Bin::IMin => asm.alu(5, 4, d, a, b),
                    Bin::IMax => asm.alu(5, 6, d, a, b),
                    Bin::ILt => asm.alu(0, 2, d, a, b),
                    Bin::ILe => {
                        asm.alu(0, 2, d, b, a);
                        asm.xori(d, d, 1);
                    }
                    Bin::IEq => {
                        asm.alu(0, 4, d, a, b);
                        asm.sltiu(d, d, 1);
                    }
                    Bin::INe => {
                        asm.alu(0, 4, d, a, b);
                        asm.alu(0, 3, d, 0, d);
                    }
                }
            }
            Op::Fma(neg, ..) => asm.fma(neg, d, r[0], r[1], r[2]),
            Op::Un(k, _) => match k {
                Un::Sqrt => asm.fpu(0x2C, 7, d, r[0], 0),
                Un::Abs => asm.fpu(0x10, 2, d, r[0], r[0]),
                Un::Neg => asm.fpu(0x10, 1, d, r[0], r[0]),
                Un::Trunc => asm.fpu(0x60, 1, d, r[0], 0),
                Un::ToF => asm.fpu(0x68, 7, d, r[0], 0),
                Un::BitsF => asm.fmv_w_x(d, r[0]),
                Un::BitsI => asm.fpu(0x70, 0, d, r[0], 0),
                Un::Not => asm.xori(d, r[0], 1),
                Un::Shl(n) => asm.slli(d, r[0], n),
                Un::Shr(n) => asm.srli(d, r[0], n),
                Un::Sra(n) => asm.srai(d, r[0], n),
            },
            Op::Sel(swap, ..) => {
                let (a, b) = if swap { (r[2], r[1]) } else { (r[1], r[2]) };
                let mv = |asm: &mut Asm, s| match n.ty {
                    Ty::F => asm.fmv(d, s),
                    _ => asm.mv(d, s),
                };
                mv(asm, a);
                asm.branch(1, r[0], 0, 8);
                mv(asm, b);
            }
            _ => unreachable!("{:?} is no scalar", n.op),
        }
        Ok(())
    }

    fn vector(&mut self, v: Val) -> Result<(), String> {
        let n = self.node(v).clone();
        let args = n.op.args();
        match n.op {
            Op::Fma(neg, a, b, c) => return self.product(v, neg, a, b, c),
            Op::Splat(a) if n.ty == Ty::B => {
                let r = self.get(a)?;
                let t = self.temp(Class::V)?;
                let d = self.def(v)?;
                self.e.asm.splat(false, t, r);
                self.e.asm.vi(VMSNE, d, t, 0);
                return Ok(());
            }
            Op::Load {
                addr,
                stride,
                byte: true,
                ..
            } => {
                let a = self.get(addr)?;
                let s = stride.map(|s| self.get(s)).transpose()?;
                let (t, wide) = (self.temp(Class::V)?, self.temp(Class::V)?);
                let d = self.def(v)?;
                self.e.asm.vmem(false, 1, t, a, s);
                self.e.asm.vzext4(wide, t);
                self.e.asm.vi(VMSNE, d, wide, 0);
                return Ok(());
            }
            Op::Check(idx, bound) => {
                let (i, b) = (self.get(idx)?, self.get(bound)?);
                let m = self.temp(Class::M)?;
                // An index equal to the bound is wrong too.
                self.e.asm.v(VMSLTU, m, i, V::S(b));
                self.e.asm.v(VMNAND, m, m, V::V(m));
                self.e.asm.vcpop(T0, m);
                self.e.asm.branch(0, T0, 0, 8);
                self.e.asm.w(0x0010_0073);
                return Ok(());
            }
            _ => {}
        }
        let ops: Vec<V> = args
            .iter()
            .map(|&a| self.operand(a))
            .collect::<Result<_, _>>()?;
        let reg = |o: V| match o {
            V::V(r) | V::S(r) => r,
        };
        // The same bits under another name.
        if let Op::Un(Un::BitsF | Un::BitsI, a) = n.op
            && self.dies(a)
            && let Some(r) = self.here.remove(&a)
        {
            self.hold(Class::V, r, Held::Value(v, true));
            self.here.insert(v, r);
            return Ok(());
        }
        // A mask must not share registers with what it compares.
        if n.ty != Ty::B {
            self.free(&args);
        }
        let d = self.def(v)?;
        let asm = &mut self.e.asm;
        match n.op {
            Op::Vid => asm.vid(d),
            Op::Load { stride, .. } => {
                asm.vmem(false, 4, d, reg(ops[0]), stride.map(|_| reg(ops[1])))
            }
            Op::LoadX { .. } => asm.vluxei32(d, reg(ops[0]), reg(ops[1])),
            Op::Splat(_) => asm.splat(n.ty == Ty::F, d, reg(ops[0])),
            Op::Bin(k, ..) => {
                let (a, b) = (ops[0], ops[1]);
                // With a scalar first operand, the operands change places.
                let swapped = matches!(a, V::S(_));
                let op = match (k, swapped) {
                    (Bin::FAdd, _) => VFADD,
                    (Bin::FSub, false) => VFSUB,
                    (Bin::FSub, true) => VFRSUB,
                    (Bin::FMul, _) => VFMUL,
                    (Bin::FDiv, false) => VFDIV,
                    (Bin::FDiv, true) => VFRDIV,
                    (Bin::FMax, _) => VFMAX,
                    (Bin::FMin, _) => VFMIN,
                    (Bin::FEq, _) => VMFEQ,
                    (Bin::FNe, _) => VMFNE,
                    (Bin::FLt, false) => VMFLT,
                    (Bin::FLt, true) => VMFGT,
                    (Bin::FLe, false) => VMFLE,
                    (Bin::FLe, true) => VMFGE,
                    (Bin::IAdd, _) => VADD,
                    (Bin::ISub, false) => VSUB,
                    (Bin::ISub, true) => VRSUB,
                    (Bin::IMul, _) => VMUL,
                    (Bin::IMulhu, _) => VMULHU,
                    (Bin::IAnd, _) => VAND,
                    (Bin::IXor, _) => VXOR,
                    (Bin::IMax, _) => VMAX,
                    (Bin::IMin, _) => VMIN,
                    (Bin::IEq, _) => VMSEQ,
                    (Bin::INe, _) => VMSNE,
                    (Bin::ILt, false) => VMSLT,
                    (Bin::ILt, true) => VMSGT,
                    (Bin::ILe, _) => VMSLE,
                    (Bin::BAnd, _) => VMAND,
                    (Bin::BOr, _) => VMOR,
                };
                if swapped {
                    asm.v(op, d, reg(b), a);
                } else {
                    asm.v(op, d, reg(a), b);
                }
            }
            Op::Un(k, _) => {
                let a = reg(ops[0]);
                match k {
                    Un::Sqrt => asm.vfunary(0b010011, 0, d, a),
                    Un::Abs => asm.v(VFSGNJX, d, a, V::V(a)),
                    Un::Neg => asm.v(VFSGNJN, d, a, V::V(a)),
                    Un::Trunc => asm.vfunary(0b010010, 7, d, a),
                    Un::ToF => asm.vfunary(0b010010, 3, d, a),
                    Un::BitsF | Un::BitsI => asm.vmv(d, a),
                    Un::Not => asm.v(VMNAND, d, a, V::V(a)),
                    Un::Shl(n) => asm.vi(VSLL, d, a, n as i32),
                    Un::Shr(n) => asm.vi(VSRL, d, a, n as i32),
                    Un::Sra(n) => asm.vi(VSRA, d, a, n as i32),
                }
            }
            Op::Sel(swap, ..) => {
                let m = reg(ops[0]);
                if swap {
                    asm.v(VMNAND, 0, m, V::V(m));
                } else if m != 0 {
                    asm.vmv1r(0, m);
                }
                // The mask picks the first of the two operands in both forms.
                asm.vmerge(n.ty == Ty::F, d, reg(ops[2]), ops[1]);
            }
            _ => unreachable!("{:?} is no vector", n.op),
        }
        Ok(())
    }

    /// `a * b + c` or `c - a * b`, which writes over one of its operands. Only
    /// `a` can be a scalar.
    fn product(&mut self, v: Val, neg: bool, a: Val, b: Val, c: Val) -> Result<(), String> {
        let (x, y, z) = (self.operand(a)?, self.get(b)?, self.get(c)?);
        let (last_b, last_c) = (
            self.dies(b) && b != c && a != b,
            self.dies(c) && c != a && c != b,
        );
        if !last_c && last_b {
            self.free(&[b]);
            self.take(v, y)?;
            self.e.asm.v(if neg { VFNMSUB } else { VFMADD }, y, z, x);
            return Ok(());
        }
        let d = if last_c {
            self.free(&[c]);
            self.take(v, z)?;
            z
        } else {
            let d = self.def(v)?;
            self.e.asm.vmv(d, z);
            d
        };
        self.e.asm.v(if neg { VFNMSAC } else { VFMACC }, d, y, x);
        Ok(())
    }

    /// Gives the free register `r` to `v`.
    fn take(&mut self, v: Val, r: R) -> Result<(), String> {
        self.hold(Class::V, r, Held::Value(v, true));
        self.here.insert(v, r);
        Ok(())
    }
}

impl Lowered {
    fn args(&self, item: Item) -> Vec<Val> {
        match item {
            Item::Value(v) => self.ir.nodes[v].op.args(),
            Item::Root(r) => self.roots[r].args(),
        }
    }
}
