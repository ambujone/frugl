//! Runs a graph and its kernels on numbers that nobody knows and compares
//! what they leave behind. The kernels run in the memory of a layout, so a
//! value that another one overwrites too early is found too.

use crate::TRIALS;
use crate::term::{
    Rules, Sym, Trial, binary, cast, junk, konst, leaf, names, narrow, part, pick, random, select,
    unary, value, wide,
};
use frugl_interp::{Float, Tensor, compute};
use frugl_ir::{DType, Graph, Leaf, Op, ParamSource, Persistent, ReduceOp, TensorType};
use frugl_sched::{
    Access, Arena, Attention, BufKind, BufferId, Conv, ConvOf, Fetch, Gemm, Inst, Kernel,
    KernelBody, KernelProgram, Layout, Limit, LoopNest, Masked, Matrix, Part, Pass, SIDE, Way,
};
use std::collections::HashMap;

/// Values of leaves that are known, by name.
pub type Known<'a> = &'a [(String, Vec<f64>)];

/// The values of the leaves, by name. A narrow one is rounded already and a
/// bool is 0 or 1.
pub fn given(name: &str, ty: &TensorType, known: Known) -> Vec<Sym> {
    if let Some((_, v)) = known.iter().find(|k| k.0 == name) {
        assert_eq!(v.len(), ty.elems(), "{name}");
        return v.iter().map(|&v| konst(v)).collect();
    }
    let one = |i| match ty.dtype {
        DType::I32 => leaf(name, i),
        // Only whole blocks are rounded, so what is stored is taken as it is.
        d if d.is_quantized() => leaf(name, i),
        d => cast(DType::F32, d, leaf(name, i)),
    };
    (0..ty.elems()).map(one).collect()
}

/// What a step leaves behind: each output, then each param and state.
pub type After = Vec<(String, Vec<Sym>)>;

/// The step of the interpreter.
pub fn eval(g: &Graph, known: Known) -> Result<After, String> {
    eval_on(g, &|name, ty| given(name, ty, known))
}

/// As [`eval`], with the values that `given` gives the leaves.
pub fn eval_on(g: &Graph, given: &dyn Fn(&str, &TensorType) -> Vec<Sym>) -> Result<After, String> {
    let mut held: HashMap<Persistent, Vec<Sym>> = frugl_interp::persistents(g)
        .map(|(p, ty, _)| (p, given(name(g, p), ty)))
        .collect();
    let mut vals: Vec<Tensor<Sym>> = Vec::with_capacity(g.nodes.len());
    for (i, n) in g.nodes.iter().enumerate() {
        let args: Vec<&Tensor<Sym>> = n.args.iter().map(|a| &vals[a.index()]).collect();
        let data = match (n.op.leaf(), &n.op) {
            (Some(Leaf::Param(p)), _) => {
                let (root, at) = root(g, p);
                held[&Persistent::Param(root)][at..at + n.ty.elems()].to_vec()
            }
            (Some(Leaf::State(s)), _) => held[&Persistent::State(s)].clone(),
            (Some(l), _) => given(g.leaf_name(l).unwrap(), &n.ty),
            (None, Op::Cast) => {
                let from = g.ty(n.args[0]).dtype;
                let to = |&x: &Sym| cast(from, n.ty.dtype, x);
                args[0].data.iter().map(to).collect()
            }
            (None, _) => {
                let v = Sym::eval_op(&n.op, &args, &n.ty).map_err(|e| format!("%{i}: {e}"))?;
                let to = |x: Sym| match n.ty.dtype {
                    DType::BF16 | DType::F16 => cast(DType::F32, n.ty.dtype, x),
                    _ => x,
                };
                v.data.into_iter().map(to).collect()
            }
        };
        vals.push(Tensor::new(&n.ty.shape[..], data));
    }
    for u in &g.updates {
        let new = &vals[u.value.index()].data;
        let (target, at) = match u.target {
            Persistent::Param(p) => {
                let (p, at) = root(g, p);
                (Persistent::Param(p), at)
            }
            s => (s, 0),
        };
        held.get_mut(&target).unwrap()[at..at + new.len()].copy_from_slice(new);
    }
    let outputs = (g.outputs.iter()).map(|o| (o.name.clone(), vals[o.node.index()].data.clone()));
    let kept = frugl_interp::persistents(g).map(|(p, ..)| (name(g, p).into(), held[&p].clone()));
    Ok(outputs.chain(kept).collect())
}

/// The param that holds the elements of param `p`, and from where on.
fn root(g: &Graph, p: u32) -> (u32, usize) {
    match &g.params[p as usize].source {
        ParamSource::Init(_) => (p, 0),
        ParamSource::Slice { parent, index } => (*parent, index * g.params[p as usize].ty.elems()),
    }
}

fn name(g: &Graph, p: Persistent) -> &str {
    match p {
        Persistent::Param(i) => &g.params[i as usize].name,
        Persistent::State(i) => &g.states[i as usize].name,
    }
}

/// The step of the kernels. They stop at their limits, which they may also
/// ignore, if there are values that are known.
pub fn run(g: &Graph, p: &KernelProgram, layout: &Layout, known: Known) -> Result<After, String> {
    let mut m = Machine::new(p, layout, !known.is_empty());
    let inputs = g.inputs.iter().map(|i| (&i.name, i.ty.clone()));
    let scalars = (g.scalars.iter()).map(|s| (&s.name, TensorType::new(DType::F32, vec![])));
    for ((name, ty), &b) in inputs.chain(scalars).zip(p.inputs.iter().chain(&p.scalars)) {
        m.fill(b, given(name, &ty, known));
    }
    for ((q, ty, _), &b) in frugl_interp::persistents(g).zip(&p.persistent) {
        // A param in fewer bits than the graph says holds other values.
        let ty = TensorType::new(p.buffer(b).dtype, &ty.shape[..]);
        m.fill(b, given(name(g, q), &ty, known));
    }
    for k in p.refresh.iter().chain(&p.kernels) {
        m.kernel(k).map_err(|e| format!("`{}`: {e}", k.label))?;
    }
    if !m.on_way.is_empty() {
        return Err("nothing waits for a copy to host memory".into());
    }
    let outputs = p.outputs.iter().map(|(n, b)| (n.clone(), *b));
    let kept = frugl_interp::persistents(g).zip(&p.persistent);
    let all = outputs.chain(kept.map(|((q, ..), b)| (name(g, q).to_string(), *b)));
    let all = all.map(|(name, b)| (name, m.all(b))).collect();
    // The copies of params that stay for the next step are those that it
    // would make of the new values.
    let copies: Vec<BufferId> = (0..p.buffers.len() as u32)
        .map(BufferId)
        .filter(|&b| p.buffer(b).kind == BufKind::Copy)
        .collect();
    let left: Vec<Vec<Sym>> = copies.iter().map(|&b| m.all(b)).collect();
    for k in &p.refresh {
        m.kernel(k).map_err(|e| format!("`{}`: {e}", k.label))?;
    }
    for (&b, left) in copies.iter().zip(left) {
        if let Some(i) = m.all(b).iter().zip(&left).position(|(x, y)| x != y) {
            let name = &p.buffer(b).name;
            return Err(format!("`{name}`[{i}] is not a copy of the new value"));
        }
    }
    Ok(all)
}

/// Fails with the first number that differs, in its bits or, as `rules` says,
/// in one of a few readings of real numbers (see [`Trial`]). `ints` says
/// below what the values of an i32 leaf are.
pub fn same(
    want: &After,
    got: &After,
    rules: Rules,
    ints: &dyn Fn(&str) -> Option<u64>,
) -> Result<(), String> {
    if want.len() != got.len() {
        return Err(format!("{} results, not {}", got.len(), want.len()));
    }
    let trials = if rules == Rules::Real { TRIALS } else { 0 };
    let trials: Vec<Trial> = (0..trials).map(|seed| Trial::new(seed, ints)).collect();
    for ((name, a), (other, b)) in want.iter().zip(got) {
        if name != other || a.len() != b.len() {
            return Err(format!("{other}[{}], not {name}[{}]", b.len(), a.len()));
        }
        for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
            let real = !trials.is_empty() && trials.iter().all(|t| t.same(a, b));
            if a != b && !real {
                let (a, b) = part(a, b);
                return Err(format!("{name}[{i}] has\n  {b}\nand not\n  {a}"));
            }
        }
    }
    Ok(())
}

/// Finds iterations that touch a byte that another one writes.
#[derive(Default)]
struct Races {
    on: bool,
    me: usize,
    wrote: HashMap<u64, usize>,
    /// The iteration that read a byte, or `usize::MAX` for several.
    read: HashMap<u64, usize>,
}

impl Races {
    fn start(&mut self, on: bool) {
        *self = Races {
            on,
            ..Races::default()
        };
    }

    fn touch(&mut self, at: u64, size: u64, writes: bool) -> Result<(), String> {
        for b in (at..at + size).filter(|_| self.on) {
            let me = self.me;
            let other = |x: Option<&usize>| x.is_some_and(|&x| x != me);
            if other(self.wrote.get(&b)) || writes && other(self.read.get(&b)) {
                return Err(format!("two iterations that run at once share byte {b}"));
            }
            if writes {
                self.wrote.insert(b, me);
            } else {
                let r = self.read.entry(b).or_insert(me);
                *r = if *r == me { me } else { usize::MAX };
            }
        }
        Ok(())
    }
}

struct Machine<'a> {
    p: &'a KernelProgram,
    /// The address of each buffer, with one arena after another.
    addr: Vec<u64>,
    /// The value that starts at a byte and its size.
    bytes: Vec<Option<(Sym, u8)>>,
    /// Params in q8 or q4, which no step writes.
    blocks: HashMap<BufferId, Vec<Sym>>,
    limits: bool,
    outer: Races,
    inner: Races,
    /// The copies back to host memory that go on, `(from, to)`.
    on_way: Vec<(BufferId, BufferId)>,
}

/// Every index over `extents`, the last one fastest.
fn each(extents: &[usize]) -> impl Iterator<Item = Vec<usize>> + '_ {
    let n: usize = extents.iter().product();
    (0..n).map(move |mut f| {
        let mut at = vec![0; extents.len()];
        for (i, &e) in at.iter_mut().zip(extents).rev() {
            *i = f % e;
            f /= e;
        }
        at
    })
}

fn dot(at: &[usize], strides: &[isize]) -> isize {
    at.iter().zip(strides).map(|(&i, &s)| i as isize * s).sum()
}

impl<'a> Machine<'a> {
    fn new(p: &'a KernelProgram, layout: &Layout, limits: bool) -> Machine<'a> {
        let transient = layout.persistent_bytes;
        let host = transient + layout.transient_bytes;
        let addr = (layout.place.iter())
            .map(|&(arena, at)| match arena {
                Arena::Persistent => at,
                Arena::Transient => transient + at,
                Arena::Host => host + at,
            })
            .collect();
        Machine {
            p,
            addr,
            bytes: vec![None; (host + layout.host_bytes) as usize],
            blocks: HashMap::new(),
            limits,
            outer: Races::default(),
            inner: Races::default(),
            on_way: Vec::new(),
        }
    }

    fn fill(&mut self, b: BufferId, v: Vec<Sym>) {
        if self.p.buffer(b).dtype.is_quantized() {
            self.blocks.insert(b, v);
            return;
        }
        for (i, v) in v.into_iter().enumerate() {
            self.write(b, i as isize, v).unwrap();
        }
    }

    fn all(&mut self, b: BufferId) -> Vec<Sym> {
        let n = self.p.buffer(b).elems as isize;
        (0..n).map(|i| self.read(b, i).unwrap()).collect()
    }

    fn at(&self, b: BufferId, i: isize) -> Result<(u64, u64), String> {
        let buf = self.p.buffer(b);
        if i < 0 || i as usize >= buf.elems {
            return Err(format!("element {i} of {}[{}]", buf.name, buf.elems));
        }
        let size = buf.dtype.size() as u64;
        Ok((self.addr[b.index()] + i as u64 * size, size))
    }

    /// Element `i` of `b` in the dtype of `b`.
    fn read(&mut self, b: BufferId, i: isize) -> Result<Sym, String> {
        if let Some(v) = self.blocks.get(&b) {
            return Ok(v[i as usize]);
        }
        let (at, size) = self.at(b, i)?;
        self.outer.touch(at, size, false)?;
        self.inner.touch(at, size, false)?;
        Ok(match self.bytes[at as usize] {
            Some((v, s)) if s as u64 == size => v,
            _ => junk(),
        })
    }

    fn write(&mut self, b: BufferId, i: isize, v: Sym) -> Result<(), String> {
        let (at, size) = self.at(b, i)?;
        self.outer.touch(at, size, true)?;
        self.inner.touch(at, size, true)?;
        // The values that share a byte with it are gone.
        for x in at.saturating_sub(3)..at + size {
            if let Some((_, s)) = self.bytes[x as usize]
                && x + s as u64 > at
            {
                self.bytes[x as usize] = None;
            }
        }
        self.bytes[at as usize] = Some((v, size as u8));
        Ok(())
    }

    fn f32(&mut self, b: BufferId, i: usize) -> Result<Sym, String> {
        let v = self.read(b, i as isize)?;
        Ok(cast(self.p.buffer(b).dtype, DType::F32, v))
    }

    /// The iterations of a loop of `n` before `limit`.
    fn stop(&mut self, limit: Option<Limit>, n: usize) -> Result<usize, String> {
        let Some(l) = limit.filter(|_| self.limits) else {
            return Ok(n);
        };
        let v = self.read(l.buf, l.offset as isize)?;
        let v = value(v).ok_or("a limit that nobody knows")? + 1.0;
        Ok(v.clamp(0.0, n as f64) as usize)
    }

    /// Whether two buffers share memory.
    fn shares(&self, a: BufferId, b: BufferId) -> bool {
        let end = |x: BufferId| self.addr[x.index()] + self.p.buffer(x).bytes();
        self.addr[a.index()] < end(b) && self.addr[b.index()] < end(a)
    }

    fn kernel(&mut self, k: &Kernel) -> Result<(), String> {
        for &(from, to) in &self.on_way {
            let (reads, writes) = (k.reads(), k.writes());
            let touches = |of: &[BufferId], b| of.iter().any(|&x| self.shares(x, b));
            let lands = matches!(&k.body, KernelBody::Fetch(f) if f.way == Way::Landed);
            if !lands && (touches(&writes, from) || touches(&reads, to) || touches(&writes, to)) {
                return Err("uses what a copy to host memory still moves".into());
            }
        }
        match &k.body {
            KernelBody::Loop(l) => self.nest(l),
            KernelBody::Gemm(g) => self.gemm(g),
            KernelBody::Conv(c) => self.conv(c),
            KernelBody::Fetch(f) => self.fetch(f),
            KernelBody::Attention(a) => self.attention(a),
            KernelBody::Masked(a) => self.masked(a),
        }
    }

    fn nest(&mut self, l: &LoopNest) -> Result<(), String> {
        let own = self.p.private(l);
        let lead = l.outer.len() - l.ordered;
        let ordered: usize = l.outer[lead..].iter().product();
        // On a GPU the iterations of a pass can run at once too.
        let splits = l.ordered == 0 && self.p.splits(&self.addr, l, true);
        self.outer.start(l.parallel && l.ordered == 0);
        for (o, at) in each(&l.outer).enumerate() {
            self.outer.me = o / ordered;
            if o % ordered == 0 {
                // Each thread has its own.
                for &(b, _) in &own {
                    let n = self.p.buffer(b).elems;
                    (0..n).try_for_each(|i| self.write(b, i as isize, junk()))?;
                }
            }
            let mut regs = vec![None; l.regs.len()];
            for pass in &l.passes {
                self.inner.start(splits);
                self.pass(l, pass, &at, &mut regs)?;
            }
        }
        self.outer.start(false);
        self.inner.start(false);
        Ok(())
    }

    fn pass(
        &mut self,
        l: &LoopNest,
        pass: &Pass,
        outer: &[usize],
        regs: &mut [Option<Sym>],
    ) -> Result<(), String> {
        let last = pass.inner.last().copied().unwrap_or(1);
        let stop = self.stop(pass.limit, last)?;
        let mut accs: Vec<Sym> = (pass.reductions.iter())
            .map(|r| match r.op {
                ReduceOp::Sum => Sym::ZERO,
                ReduceOp::Max => -Sym::INFINITY,
            })
            .collect();
        for (i, inner) in each(&pass.inner).enumerate() {
            self.inner.me = i;
            let at = [outer, &inner].concat();
            if inner.last().is_some_and(|&i| i >= stop) {
                for s in &pass.stores {
                    if s.access.index.is_some() || s.accumulate {
                        return Err("a store past a limit that is no zero".into());
                    }
                    let e = s.access.offset + dot(&at, &s.access.strides);
                    self.write(s.access.buf, e, Sym::ZERO)?;
                }
                continue;
            }
            for (r, inst) in &pass.insts {
                let reg = |x: &frugl_sched::Reg| regs[x.index()].ok_or("a register with no value");
                let to = l.regs[r.index()];
                let v = match inst {
                    Inst::Load(a) => {
                        let v = self.load(a, &at, regs)?;
                        cast(self.p.buffer(a.buf).dtype, to, v)
                    }
                    Inst::Const(c) => konst(to.round(*c)),
                    Inst::Index(k) => konst(at[*k] as f64),
                    Inst::Unary(u, x) => unary(*u, reg(x)?),
                    Inst::Binary(b, x, y) => binary(*b, reg(x)?, reg(y)?),
                    Inst::Select(c, x, y) => select(reg(c)?, reg(x)?, reg(y)?),
                    Inst::Cast(x) => cast(l.regs[x.index()], to, reg(x)?),
                    Inst::Random {
                        seed,
                        run,
                        step,
                        strides,
                    } => random(*seed, reg(run)?, reg(step)?, dot(&at, strides) as usize),
                };
                regs[r.index()] = Some(v);
            }
            for (acc, r) in accs.iter_mut().zip(&pass.reductions) {
                let v = regs[r.value.index()].ok_or("a sum of no value")?;
                *acc = match (r.op, r.wide) {
                    (ReduceOp::Sum, false) => *acc + v,
                    (ReduceOp::Sum, true) => wide(*acc, v),
                    (ReduceOp::Max, _) => Float::max(*acc, v),
                };
            }
            for s in &pass.stores {
                let v = regs[s.value.index()].ok_or("a store of no value")?;
                let from = l.regs[s.value.index()];
                self.store(&s.access, &at, regs, (from, v), s.accumulate)?;
            }
        }
        for (acc, r) in accs.iter().zip(&pass.reductions) {
            regs[r.acc.index()] = Some(if r.wide { narrow(*acc) } else { *acc });
        }
        Ok(())
    }

    fn load(&mut self, a: &Access, at: &[usize], regs: &[Option<Sym>]) -> Result<Sym, String> {
        let base = a.offset + dot(at, &a.strides);
        let Some(ix) = &a.index else {
            return self.read(a.buf, base);
        };
        let i = regs[ix.reg.index()].ok_or("an index with no value")?;
        if let Some(i) = value(i) {
            return self.read(a.buf, base + i as isize * ix.stride);
        }
        let all = (0..ix.bound as isize).map(|k| self.read(a.buf, base + k * ix.stride));
        Ok(pick(i, &all.collect::<Result<Vec<_>, _>>()?))
    }

    fn store(
        &mut self,
        a: &Access,
        at: &[usize],
        regs: &[Option<Sym>],
        (from, v): (DType, Sym),
        accumulate: bool,
    ) -> Result<(), String> {
        let to = self.p.buffer(a.buf).dtype;
        let base = a.offset + dot(at, &a.strides);
        let put = |m: &mut Self, e: isize, there: Sym| {
            if value(there) == Some(0.0) {
                return Ok(());
            }
            let old = m.read(a.buf, e)?;
            let new = match accumulate {
                true => cast(DType::F32, to, cast(to, DType::F32, old) + v),
                false => cast(from, to, v),
            };
            m.write(a.buf, e, select(there, new, old))
        };
        let Some(ix) = &a.index else {
            // A plain store does not read the old value.
            return match accumulate {
                true => put(self, base, Sym::ONE),
                false => self.write(a.buf, base, cast(from, to, v)),
            };
        };
        let i = regs[ix.reg.index()].ok_or("an index with no value")?;
        (0..ix.bound).try_for_each(|k| put(self, base + k as isize * ix.stride, names(i, k)))
    }

    fn matrix(&mut self, m: &Matrix, p: usize, r: usize, c: usize) -> Result<Sym, String> {
        self.f32(m.buf, m.offset + p * m.batch_stride + r * m.ld + c)
    }

    fn gemm(&mut self, g: &Gemm) -> Result<(), String> {
        let (mut alpha, mut beta) = (konst(g.alpha as f64), konst(g.beta as f64));
        if let Some(f) = g.factors {
            alpha = self.f32(f, 0)?;
            if beta != Sym::ZERO {
                beta = self.f32(f, 1)?;
            }
        }
        let n = self.stop(g.n_limit, g.n)?;
        let k = self.stop(g.k_limit, g.k)?;
        for p in 0..g.batch {
            let mut out = Vec::new();
            for (i, j) in (0..g.m).flat_map(|i| (0..n).map(move |j| (i, j))) {
                let mut sum = match beta {
                    Sym::ZERO => Sym::ZERO,
                    Sym::ONE => self.matrix(&g.c, p, i, j)?,
                    b => b * self.matrix(&g.c, p, i, j)?,
                };
                for l in 0..k {
                    let (r, c) = if g.ta { (l, i) } else { (i, l) };
                    let mut x = self.matrix(&g.a, p, r, c)?;
                    if alpha != Sym::ONE {
                        x = alpha * x;
                    }
                    let (r, c) = if g.tb { (j, l) } else { (l, j) };
                    let y = match g.pick {
                        None => self.matrix(&g.b, p, r, c)?,
                        Some(ix) => {
                            let at = self.read(ix.buf, (ix.offset + p * ix.stride) as isize)?;
                            let all = (0..ix.bound).map(|q| self.matrix(&g.b, q, r, c));
                            pick(at, &all.collect::<Result<Vec<_>, _>>()?)
                        }
                    };
                    sum = sum + x * y;
                }
                out.push(sum);
            }
            // C is no operand, so when it is written does not count, unless
            // the memory is shared. Then a product reads what this wrote.
            for (at, v) in out.into_iter().enumerate() {
                let e = g.c.offset + p * g.c.batch_stride + at / n * g.c.ld + at % n;
                self.write(g.c.buf, e as isize, v)?;
            }
            // Nothing may depend on the columns past the limit.
            for (i, j) in (0..g.m).flat_map(|i| (n..g.n).map(move |j| (i, j))) {
                let e = g.c.offset + p * g.c.batch_stride + i * g.c.ld + j;
                self.write(g.c.buf, e as isize, junk())?;
            }
        }
        if [g.a.buf, g.b.buf].iter().any(|&x| self.shares(x, g.c.buf)) {
            return Err("C shares memory with an operand".into());
        }
        Ok(())
    }

    fn conv(&mut self, c: &Conv) -> Result<(), String> {
        let (op, shapes, out) = match c.of {
            ConvOf::Output => (Op::Conv2d { stride: c.stride }, [c.x, c.w], c.y()),
            ConvOf::Input => (Op::Conv2dInputBwd { stride: c.stride }, [c.y(), c.w], c.x),
            ConvOf::Weight => (Op::Conv2dWeightBwd { stride: c.stride }, [c.y(), c.x], c.w),
        };
        let mut args = Vec::new();
        for (shape, (b, from)) in shapes.iter().zip(c.args) {
            let n: usize = shape.iter().product();
            let data: Result<Vec<Sym>, String> = (0..n).map(|i| self.f32(b, from + i)).collect();
            args.push(Tensor::new(&shape[..], data?));
        }
        let ty = TensorType::new(DType::F32, &out[..]);
        let v = compute(&op, &[&args[0], &args[1]], &ty)?;
        if let Some(room) = c.room {
            for i in 0..self.p.buffer(room).elems {
                self.write(room, i as isize, junk())?;
            }
        }
        for (i, v) in v.data.into_iter().enumerate() {
            self.write(c.out, i as isize, v)?;
        }
        Ok(())
    }

    fn fetch(&mut self, f: &Fetch) -> Result<(), String> {
        match f.way {
            Way::ToGpu => {}
            Way::ToHost => {
                self.on_way.push((f.from, f.to));
                for i in 0..self.p.buffer(f.from).elems {
                    let v = self.read(f.from, i as isize)?;
                    self.write(f.to, (f.first + i) as isize, v)?;
                }
                return Ok(());
            }
            Way::Landed => {
                let n = self.on_way.len();
                self.on_way.retain(|&c| c != (f.from, f.to));
                return match self.on_way.len() < n {
                    true => Ok(()),
                    false => Err("no such copy is on its way".into()),
                };
            }
        }
        let n = self.p.buffer(f.to).elems;
        let Some(rows) = f.rows else {
            for i in 0..n {
                let v = self.read(f.from, (f.first + i) as isize)?;
                self.write(f.to, i as isize, v)?;
            }
            return Ok(());
        };
        let width = self.p.buffer(f.from).elems / rows.bound;
        for i in 0..n {
            let at = self.read(rows.at, (i / width) as isize)?;
            let all = (0..rows.bound).map(|r| self.read(f.from, (r * width + i % width) as isize));
            let v = pick(at, &all.collect::<Result<Vec<_>, _>>()?);
            self.write(f.to, i as isize, v)?;
        }
        Ok(())
    }

    fn attention(&mut self, a: &Attention) -> Result<(), String> {
        let stop = self.stop(Some(a.limit), a.keys)?;
        let rows: Vec<Vec<usize>> = each(&a.rows).collect();
        for (p, i) in (0..a.batch).flat_map(|p| (0..a.m).map(move |i| (p, i))) {
            let mut scores = Vec::new();
            for key in 0..a.keys {
                let mut sum = Sym::ZERO;
                for (q, k, n) in &a.parts {
                    for l in 0..*n {
                        sum = sum + self.matrix(q, p, i, l)? * self.matrix(k, p, key, l)?;
                    }
                }
                let at = [&rows[p * a.m + i][..], &[key]].concat();
                let mut score = sum * konst(a.scale as f64);
                for mask in a.masks.iter().rev() {
                    let on = self.load(mask, &at, &[])?;
                    let masked = if key < stop { on } else { Sym::ZERO };
                    score = select(masked, score, -Sym::INFINITY);
                }
                scores.push(score);
            }
            let ty = TensorType::new(DType::F32, [a.keys]);
            let weights = compute(&Op::Softmax, &[&Tensor::new([a.keys], scores)], &ty)?;
            for j in 0..a.n {
                let mut sum = Sym::ZERO;
                for (key, &w) in weights.data.iter().enumerate() {
                    sum = sum + w * self.matrix(&a.v, p, key, j)?;
                }
                let e = a.c.offset + p * a.c.batch_stride + i * a.c.ld + j;
                self.write(a.c.buf, e as isize, sum)?;
            }
        }
        Ok(())
    }

    /// One of the kernels of an attention by tiles. A formula has no `exp`
    /// of a difference, so a kernel that computes the weights again from the
    /// logs takes the softmax and checks that the logs are of its scores.
    fn masked(&mut self, a: &Masked) -> Result<(), String> {
        let all = |n: usize, f: &mut dyn FnMut(usize) -> Result<Sym, String>| {
            (0..n).map(f).collect::<Result<Vec<Sym>, String>>()
        };
        let dot =
            |x: &[Sym], y: &[Sym]| (x.iter().zip(y)).fold(Sym::ZERO, |sum, (&x, &y)| sum + x * y);
        let loops: Vec<usize> = a.batches.iter().map(|b| b.0).collect();
        for (p, at) in each(&loops).enumerate() {
            let which = at.iter().zip(&a.batches).map(|(i, b)| i * b.1).sum();
            let r = &a.reads;
            let mut k = Vec::new();
            let mut v = Vec::new();
            for key in 0..a.keys {
                k.push(all(a.k, &mut |j| self.matrix(&r[3], p, key, j))?);
                v.push(all(a.n, &mut |j| self.matrix(&r[4], p, key, j))?);
            }
            let mut keys = vec![vec![Sym::ZERO; a.k]; a.keys];
            let mut values = vec![vec![Sym::ZERO; a.n]; a.keys];
            for i in 0..a.m {
                let q = all(a.k, &mut |j| self.matrix(&r[2], p, i, j))?;
                let scores = all(a.keys, &mut |key| {
                    let tile = self.matrix(&r[1], which, i / SIDE, key / SIDE)?;
                    if value(tile).ok_or("a tile that nobody knows")? == 0.0 {
                        return Ok(-Sym::INFINITY);
                    }
                    let e = r[0].offset + which * r[0].batch_stride + i * r[0].ld + key;
                    let score = dot(&q, &k[key]) * konst(a.scale as f64);
                    Ok(select(
                        self.read(r[0].buf, e as isize)?,
                        score,
                        -Sym::INFINITY,
                    ))
                })?;
                let log = (scores.iter())
                    .fold(Sym::ZERO, |sum, &s| sum + Float::exp(s))
                    .ln();
                let ty = TensorType::new(DType::F32, [a.keys]);
                let weights = compute(&Op::Softmax, &[&Tensor::new([a.keys], scores)], &ty)?.data;
                let column = |of: &[Vec<Sym>], j| of.iter().map(|x| x[j]).collect::<Vec<_>>();
                if a.part == Part::Values {
                    let o = (0..a.n).map(|j| dot(&weights, &column(&v, j))).collect();
                    self.put(&a.writes[0], p, i, o)?;
                    self.put(&a.writes[1], p, i, vec![log])?;
                    continue;
                }
                if self.matrix(&r[5], p, i, 0)? != log {
                    return Err("the logs are of other scores".into());
                }
                let g = all(a.n, &mut |j| self.matrix(&r[7], p, i, j))?;
                let mean = match a.part {
                    Part::Queries => {
                        let o = all(a.n, &mut |j| self.matrix(&r[6], p, i, j))?;
                        dot(&g, &o)
                    }
                    _ => self.matrix(&r[6], p, i, 0)?,
                };
                let slopes: Vec<Sym> = (weights.iter().zip(&v))
                    .map(|(&w, v)| w * (dot(&g, v) - mean) * konst(a.scale as f64))
                    .collect();
                if a.part == Part::Queries {
                    let dq = (0..a.k).map(|j| dot(&slopes, &column(&k, j))).collect();
                    self.put(&a.writes[0], p, i, dq)?;
                    // The scale of the gradient in f16.
                    self.put(&a.writes[1], p, i, vec![mean, konst(1.0)])?;
                    continue;
                }
                for key in 0..a.keys {
                    for (sum, &q) in keys[key].iter_mut().zip(&q) {
                        *sum = *sum + slopes[key] * q;
                    }
                    for (sum, &g) in values[key].iter_mut().zip(&g) {
                        *sum = *sum + weights[key] * g;
                    }
                }
            }
            if a.part == Part::Keys {
                for (key, (dk, dv)) in keys.into_iter().zip(values).enumerate() {
                    self.put(&a.writes[0], p, key, dk)?;
                    self.put(&a.writes[1], p, key, dv)?;
                }
            }
        }
        Ok(())
    }

    /// Writes a row of a matrix or adds it to what is there.
    fn put(
        &mut self,
        (m, adds): &(Matrix, bool),
        p: usize,
        row: usize,
        of: Vec<Sym>,
    ) -> Result<(), String> {
        for (j, mut x) in of.into_iter().enumerate() {
            if *adds {
                x = self.matrix(m, p, row, j)? + x;
            }
            let e = m.offset + p * m.batch_stride + row * m.ld + j;
            self.write(m.buf, e as isize, x)?;
        }
        Ok(())
    }
}
