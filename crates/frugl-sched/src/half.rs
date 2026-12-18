//! The f16 operands of the attention matmuls of a training step for
//! [`Target::Cuda`](crate::Target::Cuda).
//!
//! A GPU with tensor cores multiplies two f16 matrices several times as
//! fast as two in f32. The backend already rounds the activations that
//! frozen weights stored in f16, bf16 or q4 multiply. [`halve`] goes on
//! with the matmuls of two activations in such a step: the scores of an
//! attention, their product with the values and the gradients of both. The
//! sums stay in f32.
//!
//! No value is converted in a pass of its own. The loop kernel that makes an
//! operand stores it in f16, so the operand is never in memory in f32. One
//! stored value serves every GEMM that reads it, forward and backward, and
//! takes half the memory until the last one has.
//!
//! f16 holds magnitudes up to 65504 and keeps 11 bits down to 2^-14, so each
//! value is stored times a scale. The kernel needs the scale before it has
//! computed any element. So the scale comes from a bound on them all, which
//! [`Bound`] derives from the instructions of the kernel:
//!
//! - A softmax is at most 1. Its scale is a constant.
//! - Any other value must be at most a constant times the largest magnitude
//!   of one f32 temp, its source. A copy is at most that, the halves that
//!   RoPE turns are at most twice that and the gradient of a softmax is at
//!   most about the length of a row times that. Two kernels find the largest
//!   magnitude of the source when the step runs and one more small one
//!   computes the factors of each GEMM.
//!
//! The scale takes the bound to between half of [`TOP`] and [`TOP`]. A value
//! keeps its 11 bits unless it is 2^28 times smaller than its bound. Values
//! below that are off by at most 2^-39 of the bound. A value whose bound is
//! not known stays in f32 and so do the GEMMs that read it.
//!
//! The scores themselves are sums, in f32. So the -inf of a mask, which the
//! softmax puts in their place, is never stored.

use crate::schedule::{Lb, access};
use crate::{
    BufKind, Buffer, BufferId, Gemm, Inst, Kernel, KernelBody, KernelProgram, LoopNest, Pass, Reg,
    Store,
};
use frugl_ir::{BinaryOp, DType, Graph, Op, Origin, Phase, ReduceOp, UnaryOp};

/// The most rows of C of a GEMM that the CUDA backend runs as matrix-vector
/// products, which read both operands in f32.
pub const GEMV_ROWS: usize = 8;

/// The largest magnitude that a scaled value is stored as. f16 holds twice
/// as much, so the rounding of a few f32 ops makes no value overflow.
const TOP: f64 = 32768.0;

/// The least magnitude that the largest of a source counts as, 2^-85, so
/// that its scale and the inverse of it are finite.
const LEAST: f64 = 2.584939414228211e-26;

/// The largest exponent of the power of two that scales a value next to the
/// scale of its source.
const EXPONENT: f64 = 30.0;

/// The most values of a source whose largest one block finds.
const ROW: usize = 4096;

/// Stores the operands of the matmuls of two activations of `p`, which
/// `g` was scheduled to, in f16 and lets those GEMMs read them, if the
/// step trains with frozen weights in f16, bf16 or q4. With other weights
/// it computes in f32 only and so does a program without a backward pass.
pub(crate) fn halve(g: &Graph, p: &mut KernelProgram) {
    if !rounds(p) {
        return;
    }
    let uses = Uses::of(p);
    let values = values(g, p, &uses);
    // The kernels to run after each one.
    let mut after: Vec<Vec<Kernel>> = vec![Vec::new(); p.kernels.len()];
    let mut scales: Vec<Option<BufferId>> = vec![None; p.buffers.len()];
    for v in values.iter().flatten() {
        if let Some(b) = v.source
            && scales[b.index()].is_none()
        {
            let origin = p.kernels[v.maker].origin.clone();
            let (scale, kernels) = scale_of(p, b, &origin);
            scales[b.index()] = Some(scale);
            after[last(&uses, b)].extend(kernels);
        }
    }
    let scale = |v: &Value| v.source.and_then(|b| scales[b.index()]);
    factors(p, &uses, &values, &scale, &mut after);
    for v in values.iter().flatten() {
        p.kernels[v.maker].body = KernelBody::Loop(v.nest.clone());
    }
    for k in &mut p.kernels {
        if let KernelBody::Loop(l) = &mut k.body {
            load_scaled(l, &values);
        }
    }
    for (x, v) in values.iter().enumerate() {
        if let Some(v) = v
            && let KernelBody::Loop(l) = &mut p.kernels[v.maker].body
        {
            store_scaled(l, BufferId(x as u32), v.up, scale(v));
            p.buffers[x].dtype = DType::F16;
        }
    }
    let kernels = std::mem::take(&mut p.kernels);
    for (k, then) in kernels.into_iter().zip(after) {
        p.kernels.push(k);
        p.kernels.extend(then);
    }
}

/// The last kernel that writes `b`.
fn last(uses: &Uses, b: BufferId) -> usize {
    *uses.writers[b.index()].last().expect("a kernel makes it")
}

/// An f32 temp of `elems` elements for the scales of other buffers.
fn temp(p: &mut KernelProgram, name: String, elems: usize, origin: &Origin) -> BufferId {
    p.buffers.push(Buffer {
        name,
        dtype: DType::F32,
        elems,
        kind: BufKind::Temp,
        init: None,
        origin: origin.clone(),
    });
    BufferId(p.buffers.len() as u32 - 1)
}

/// A kernel of the pass, which computes no value of the graph.
fn kernel(lb: Lb, outer: Vec<usize>, label: String, origin: &Origin) -> Kernel {
    Kernel {
        body: KernelBody::Loop(lb.finish(outer, true)),
        label,
        origin: origin.clone(),
        nodes: Vec::new(),
    }
}

/// A buffer with the scale that takes the largest magnitude of `b` to
/// [`TOP`] and then the inverse of that scale, with the kernels that compute
/// them. If `b` holds an infinity, both are 1.
fn scale_of(p: &mut KernelProgram, b: BufferId, origin: &Origin) -> (BufferId, Vec<Kernel>) {
    let Buffer { name, elems, .. } = p.buffer(b).clone();
    let row = (1..=ROW).rev().find(|r| elems.is_multiple_of(*r));
    let row = row.expect("1 divides it");
    let rows = elems / row;
    let tops = temp(p, format!("largest of the rows of {name}"), rows, origin);
    let scale = temp(p, format!("scale of {name}"), 2, origin);

    let mut lb = Lb::default();
    lb.pass(vec![row]);
    let x = lb.def(DType::F32, Inst::Load(access(b, 0, vec![row as isize, 1])));
    let x = lb.un(UnaryOp::Abs, x);
    let top = lb.reduce(ReduceOp::Max, x);
    lb.pass(vec![]);
    lb.store(access(tops, 0, vec![1]), top, false);
    let find = kernel(
        lb,
        vec![rows],
        format!("largest of the rows of {name}"),
        origin,
    );

    let mut lb = Lb::default();
    lb.pass(vec![rows]);
    let x = lb.def(DType::F32, Inst::Load(access(tops, 0, vec![1])));
    let top = lb.reduce(ReduceOp::Max, x);
    lb.pass(vec![]);
    let [least, most, one, inf] =
        [LEAST, TOP, 1.0, f64::INFINITY].map(|c| lb.def(DType::F32, Inst::Const(c)));
    let finite = lb.bin(BinaryOp::Lt, top, inf);
    let top = lb.bin(BinaryOp::Max, top, least);
    let pair = [(most, top), (top, most)];
    for (i, (x, y)) in pair.into_iter().enumerate() {
        let r = lb.bin(BinaryOp::Div, x, y);
        let r = lb.def(DType::F32, Inst::Select(finite, r, one));
        lb.store(access(scale, i as isize, vec![]), r, false);
    }
    let store = kernel(lb, vec![], format!("scale of {name}"), origin);
    (scale, vec![find, store])
}

/// Makes the GEMMs of two f16 `values` read them, each with a buffer of
/// factors that makes up for their scales. GEMMs with the same factors share
/// one. Its kernel goes to `after`, once both scales are there.
fn factors(
    p: &mut KernelProgram,
    uses: &Uses,
    values: &[Option<Value>],
    scale: &impl Fn(&Value) -> Option<BufferId>,
    after: &mut [Vec<Kernel>],
) {
    let mut made: Vec<([Option<BufferId>; 2], [f32; 2], BufferId)> = Vec::new();
    for i in 0..p.kernels.len() {
        let origin = p.kernels[i].origin.clone();
        let KernelBody::Gemm(g) = &p.kernels[i].body else {
            continue;
        };
        let of = [&g.a, &g.b].map(|m| values[m.buf.index()].as_ref());
        let [Some(a), Some(b)] = of else {
            continue;
        };
        let scales = [scale(a), scale(b)];
        let consts = [(g.alpha as f64 / a.up / b.up) as f32, g.beta];
        let same = made.iter().find(|m| (m.0, m.1) == (scales, consts));
        let f = match same {
            Some(m) => m.2,
            None => {
                let f = temp(p, format!("factors of kernel {i}"), 2, &origin);
                let mut lb = Lb::default();
                lb.pass(vec![]);
                let [mut alpha, beta] = consts.map(|c| lb.def(DType::F32, Inst::Const(c as f64)));
                for s in scales.into_iter().flatten() {
                    let s = lb.def(DType::F32, Inst::Load(access(s, 1, vec![])));
                    alpha = lb.bin(BinaryOp::Mul, alpha, s);
                }
                lb.store(access(f, 0, vec![]), alpha, false);
                lb.store(access(f, 1, vec![]), beta, false);
                let sources = [a, b].into_iter().filter_map(|v| v.source);
                let at = sources.map(|b| last(uses, b)).max().unwrap_or(i - 1);
                after[at].push(kernel(lb, vec![], "factors of a matmul".into(), &origin));
                made.push((scales, consts, f));
                f
            }
        };
        let KernelBody::Gemm(g) = &mut p.kernels[i].body else {
            unreachable!("kernel {i} is a GEMM")
        };
        (g.a.dtype, g.b.dtype, g.factors) = (DType::F16, DType::F16, Some(f));
    }
}

/// Makes `l` store `x` times `up` and times the first element of `scale`.
fn store_scaled(l: &mut LoopNest, x: BufferId, up: f64, scale: Option<BufferId>) {
    for pass in &mut l.passes {
        let loops = l.outer.len() + pass.inner.len();
        let mut def = |inst| {
            l.regs.push(DType::F32);
            let r = Reg(l.regs.len() as u32 - 1);
            pass.insts.push((r, inst));
            r
        };
        for s in pass.stores.iter_mut().filter(|s| s.access.buf == x) {
            if let Some(b) = scale {
                let by = def(Inst::Load(access(b, 0, vec![0; loops])));
                s.value = def(Inst::Binary(BinaryOp::Mul, s.value, by));
            }
            if up != 1.0 {
                let by = def(Inst::Const(up));
                s.value = def(Inst::Binary(BinaryOp::Mul, s.value, by));
            }
        }
    }
}

/// Makes each load of `l` from one of the `values`, whose scales are
/// constant, undo the scale.
fn load_scaled(l: &mut LoopNest, values: &[Option<Value>]) {
    for pass in &mut l.passes {
        for (r, inst) in std::mem::take(&mut pass.insts) {
            let up = match &inst {
                Inst::Load(a) => values[a.buf.index()].as_ref().map(|v| v.up),
                _ => None,
            };
            let Some(up) = up else {
                pass.insts.push((r, inst));
                continue;
            };
            let [stored, by] = [0, 1].map(|i| Reg((l.regs.len() + i) as u32));
            l.regs.extend([DType::F32; 2]);
            let product = Inst::Binary(BinaryOp::Mul, stored, by);
            pass.insts
                .extend([(stored, inst), (by, Inst::Const(1.0 / up)), (r, product)]);
        }
    }
}

/// What is known of the magnitude of a value before the step runs.
#[derive(Copy, Clone, PartialEq, Debug)]
enum Bound {
    /// At most this.
    Const(f64),
    /// At most this many times the largest magnitude in an f32 temp.
    Of(BufferId, f64),
}

impl Bound {
    /// The bound of a sum or difference of values with these bounds.
    fn add(self, other: Bound) -> Option<Bound> {
        self.both(other, |x, y| x + y)
    }

    /// The bound of a value that is one of two with these bounds.
    fn either(self, other: Bound) -> Option<Bound> {
        self.both(other, f64::max)
    }

    fn both(self, other: Bound, f: impl Fn(f64, f64) -> f64) -> Option<Bound> {
        match (self, other) {
            (Bound::Const(x), Bound::Const(y)) => Some(Bound::Const(f(x, y))),
            (Bound::Of(b, x), Bound::Of(c, y)) if b == c => Some(Bound::Of(b, f(x, y))),
            (Bound::Of(b, x), Bound::Const(0.0)) | (Bound::Const(0.0), Bound::Of(b, x)) => {
                Some(Bound::Of(b, x))
            }
            _ => None,
        }
    }

    fn mul(self, other: Bound) -> Option<Bound> {
        match (self, other) {
            (Bound::Const(x), Bound::Const(y)) => Some(Bound::Const(x * y)),
            (Bound::Of(b, x), Bound::Const(y)) | (Bound::Const(y), Bound::Of(b, x)) => {
                Some(Bound::Of(b, x * y))
            }
            _ => None,
        }
    }

    /// The bound, unless it is infinite, as where a mask puts -inf.
    fn finite(self) -> Option<Bound> {
        let (Bound::Const(x) | Bound::Of(_, x)) = self;
        x.is_finite().then_some(self)
    }
}

/// The bound of the one register that `l` stores to `x`. `known` holds the
/// constant bounds of the buffers made before.
fn bound_of(p: &KernelProgram, l: &LoopNest, x: BufferId, known: &[Option<f64>]) -> Option<Bound> {
    let mut regs: Vec<Option<Bound>> = vec![None; l.regs.len()];
    for pass in &l.passes {
        for (r, inst) in &pass.insts {
            let of = |r: &Reg| regs[r.index()];
            let bound = match inst {
                _ if l.regs[r.index()] != DType::F32 => None,
                Inst::Load(a) => match (known[a.buf.index()], p.buffer(a.buf)) {
                    (Some(c), _) => Some(Bound::Const(c)),
                    (None, b) if (b.kind, b.dtype) == (BufKind::Temp, DType::F32) => {
                        Some(Bound::Of(a.buf, 1.0))
                    }
                    _ => None,
                },
                Inst::Const(c) => Some(Bound::Const(c.abs())),
                Inst::Unary(UnaryOp::Neg | UnaryOp::Abs, v) => of(v),
                Inst::Unary(UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Tanh, _) => {
                    Some(Bound::Const(1.0))
                }
                Inst::Binary(op, v, w) => match (of(v), of(w)) {
                    (Some(v), Some(w)) => match op {
                        BinaryOp::Add | BinaryOp::Sub => v.add(w),
                        BinaryOp::Mul => v.mul(w),
                        BinaryOp::Max | BinaryOp::Min => v.either(w),
                        _ => None,
                    },
                    _ => None,
                },
                Inst::Select(_, v, w) => match (of(v), of(w)) {
                    (Some(v), Some(w)) => v.either(w),
                    _ => None,
                },
                _ => None,
            };
            regs[r.index()] = bound.and_then(Bound::finite);
        }
        let n: usize = pass.inner.iter().product();
        for red in &pass.reductions {
            let times = match red.op {
                ReduceOp::Sum => n as f64,
                ReduceOp::Max => 1.0,
            };
            regs[red.acc.index()] = regs[red.value.index()]
                .filter(|_| n > 0)
                .and_then(|v| v.mul(Bound::Const(times)));
        }
    }
    let mut stores = l.passes.iter().flat_map(|pass| &pass.stores);
    let value = stores.find(|s| s.access.buf == x)?.value;
    regs[value.index()]
}

/// `l` with one store to `x` and no load of it. A softmax stores the
/// exponentials of a row and then divides them by their sum. In f16 they
/// would be rounded twice, so the last pass computes them again instead of
/// loading them. `None` if that does not leave one plain store.
fn stored_once(l: &LoopNest, x: BufferId) -> Option<LoopNest> {
    let mut l = l.clone();
    let of_x = |i: &Inst| matches!(i, Inst::Load(a) if a.buf == x);
    let loads = |pass: &Pass| pass.insts.iter().any(|(_, i)| of_x(i));
    if let Some(at) = l.passes.iter().position(loads) {
        let stores = |pass: &Pass| pass.stores.iter().position(|s| s.access.buf == x);
        let (from, s) = (0..at).find_map(|q| Some((q, stores(&l.passes[q])?)))?;
        let store = l.passes[from].stores.remove(s);
        let (first, last) = (&l.passes[from], &l.passes[at]);
        let same = |i: &Inst| !of_x(i) || *i == Inst::Load(store.access.clone());
        if store.accumulate || first.inner != last.inner || !last.insts.iter().all(|i| same(&i.1)) {
            return None;
        }
        // The instructions of the first pass get registers of their own.
        let base = l.regs.len() as u32;
        let fresh = |r: Reg| match first.insts.iter().any(|(d, _)| *d == r) {
            true => Reg(r.0 + base),
            false => r,
        };
        let loaded = |r: Reg| last.insts.iter().any(|(d, i)| *d == r && of_x(i));
        let mut insts = first.renamed(fresh).insts;
        let mut last = last.renamed(|r| if loaded(r) { fresh(store.value) } else { r });
        insts.extend(last.insts.into_iter().filter(|(_, i)| !of_x(i)));
        last.insts = insts;
        l.passes[at] = last;
        l.regs.extend_from_within(..);
    }
    let stores = l.passes.iter().flat_map(|pass| &pass.stores);
    let stores: Vec<&Store> = stores.filter(|s| s.access.buf == x).collect();
    let once = matches!(stores[..], [s] if !s.accumulate && s.access.index.is_none());
    (once && !l.passes.iter().any(loads)).then_some(l)
}

/// A value that GEMMs can read in f16.
struct Value {
    /// The kernel that makes it, with one store of it.
    maker: usize,
    nest: LoopNest,
    /// The temp whose largest magnitude bounds it, if that is not constant.
    source: Option<BufferId>,
    /// The power of two that scales it, next to the scale of `source`.
    up: f64,
}

/// The kernels that read or write each buffer, in order.
struct Uses {
    readers: Vec<Vec<usize>>,
    writers: Vec<Vec<usize>>,
}

impl Uses {
    fn of(p: &KernelProgram) -> Uses {
        let mut uses = Uses {
            readers: vec![Vec::new(); p.buffers.len()],
            writers: vec![Vec::new(); p.buffers.len()],
        };
        for (i, k) in p.kernels.iter().enumerate() {
            for b in k.reads() {
                uses.readers[b.index()].push(i);
            }
            for b in k.writes() {
                uses.writers[b.index()].push(i);
            }
        }
        uses
    }
}

/// The GEMM of kernel `k` if it can read both operands in f16.
fn candidate(k: &Kernel) -> Option<&Gemm> {
    match &k.body {
        KernelBody::Gemm(g) => {
            let full = g.pick.is_none() && g.limits().next().is_none();
            (full && g.m > GEMV_ROWS).then_some(g)
        }
        KernelBody::Loop(_) => None,
    }
}

/// True if `p` trains with frozen weights in f16, bf16 or q4: a GEMM of the
/// backward pass multiplies by them, for which the backend rounds its
/// activations to f16.
fn rounds(p: &KernelProgram) -> bool {
    p.kernels.iter().any(|k| {
        k.origin.phase == Phase::Backward
            && candidate(k).is_some_and(|g| {
                p.buffer(g.b.buf).kind == BufKind::Param
                    && matches!(g.b.dtype, DType::F16 | DType::BF16 | DType::Q4)
            })
    })
}

/// The values of `p` that only f16 GEMMs read, or also loops if their bound
/// is constant, by buffer.
fn values(g: &Graph, p: &KernelProgram, uses: &Uses) -> Vec<Option<Value>> {
    let mut known = vec![None; p.buffers.len()];
    let mut values: Vec<Option<Value>> = p.buffers.iter().map(|_| None).collect();
    for (i, k) in p.kernels.iter().enumerate() {
        let KernelBody::Loop(l) = &k.body else {
            continue;
        };
        let &[x] = &k.writes()[..] else {
            continue;
        };
        let b = p.buffer(x);
        if (b.kind, b.dtype) != (BufKind::Temp, DType::F32) || uses.writers[x.index()] != [i] {
            continue;
        }
        let Some(nest) = stored_once(l, x) else {
            continue;
        };
        let softmax = k.nodes.iter().any(|&n| g.node(n).op == Op::Softmax);
        let bound = match softmax {
            true => Some(Bound::Const(1.0)),
            false => bound_of(p, &nest, x, &known),
        };
        let (source, gain) = match bound {
            Some(Bound::Const(c)) => {
                known[x.index()] = Some(c);
                (None, c / TOP)
            }
            Some(Bound::Of(b, gain)) => (Some(b), gain),
            None => continue,
        };
        // Loops undo a constant scale only.
        let read = source.is_none()
            || (uses.readers[x.index()].iter()).all(|&r| candidate(&p.kernels[r]).is_some());
        let before = source.is_none_or(|b| uses.writers[b.index()].iter().all(|&w| w < i));
        let up = -gain.log2().ceil();
        if read
            && before
            && up.abs() <= EXPONENT
            && l.ordered == 0
            && l.passes.iter().all(|pass| pass.limit.is_none())
            && p.outputs.iter().all(|(_, o)| *o != x)
        {
            values[x.index()] = Some(Value {
                maker: i,
                nest,
                source,
                up: up.exp2(),
            });
        }
    }
    // A GEMM needs both operands in f16 and a value all its GEMMs.
    let mut read = vec![false; p.buffers.len()];
    loop {
        let mut gone = false;
        for k in &p.kernels {
            let KernelBody::Gemm(g) = &k.body else {
                continue;
            };
            let both = [g.a.buf.index(), g.b.buf.index()];
            if candidate(k).is_some() && both.iter().all(|&b| values[b].is_some()) {
                both.iter().for_each(|&b| read[b] = true);
            } else {
                for b in both {
                    gone |= values[b].take().is_some();
                }
            }
        }
        if !gone {
            break;
        }
    }
    for (v, read) in values.iter_mut().zip(read) {
        v.take_if(|_| !read);
    }
    values
}
