//! The f16 operands of the large matmuls of a training step for
//! [`Target::CudaF16`](crate::Target::CudaF16).
//!
//! A GPU with tensor cores multiplies two f16 matrices several times as
//! fast as two in f32. Rounding them for each GEMM takes about as long as
//! that saves in a small model, since a step reads most operands in two
//! GEMMs. So [`halve`] gives each operand one f16 value in the arena that
//! all its GEMMs read. The sums of the GEMMs stay in f32.
//!
//! - A forward value is stored as it is. If only such GEMMs read it, the
//!   kernel that makes it stores f16 in place of f32.
//! - The weights that GEMMs read have a copy as they are, which stays from
//!   step to step. The kernel that computes the new weights stores it too.
//! - Any other value, such as the gradient of an activation, stays in f32
//!   and has a copy times a scale. The kernel that makes the value also
//!   finds the largest magnitude of each row. Two more kernels bring the
//!   scale down from those and store the copy.
//!
//! f16 holds magnitudes up to 65504 and keeps 11 bits down to 2^-14. The
//! scale takes the largest magnitude of a value to [`TOP`], so none
//! overflows and one keeps its 11 bits unless it is 2^29 times smaller than
//! the largest. No scale of the loss is needed. A value stored as it is may
//! be too large, which fails a step before it writes params or state (see
//! [`Store::checked`]). So only values that the step makes before its first
//! update are stored that way.

use crate::schedule::{Lb, access};
use crate::{
    Access, BufKind, Buffer, BufferId, Gemm, Inst, Kernel, KernelBody, KernelProgram, LoopNest,
    Matrix, Pass, Reduction, Reg, Store,
};
use frugl_ir::{BinaryOp, DType, Origin, Phase, ReduceOp, UnaryOp};
use std::collections::HashSet;
use std::sync::Arc;

/// The products of a GEMM, m times n times k, from which on a T4 gains more
/// from f16 than rounding A and B for it alone costs. With 2^26 products
/// f16 saves about 16 us and rounding takes about 25, and with 2^28 it is
/// about 65 against 50. The GEMMs of the gradients of a matmul have as many
/// products as the matmul, so all three run the same way.
pub const F16_PRODUCTS: usize = 1 << 27;

/// The most rows of C of a GEMM that the CUDA backend may run as
/// matrix-vector products, which read both operands in f32.
pub(crate) const GEMV_ROWS: usize = 8;

/// The largest magnitude that a scaled value is stored as. f16 holds twice
/// as much, so rounding makes no value overflow.
const TOP: f64 = 32768.0;

/// The least magnitude that the largest of a value counts as, 2^-85, so
/// that its scale and the inverse of it are finite.
const LEAST: f64 = 2.584939414228211e-26;

/// The largest magnitude that a value with an infinity counts as, 2^128, so
/// that every finite one fits.
const MOST: f64 = 3.402823669209385e38;

/// The most values that one block finds the largest of.
const ROW: usize = 4096;

/// What a GEMM multiplies by to make up for the scales of its operands.
type Factors = ([Option<BufferId>; 2], [f32; 2]);

/// The buffer of an operand, with the offset, the row length, the rows and
/// the columns of its matrix if that has a copy of its own.
type Place = (BufferId, Option<[usize; 4]>);

/// An operand in f16.
#[derive(Clone)]
struct Half {
    buf: BufferId,
    /// The offset and the row length of the matrix in `buf`, if they are
    /// not those that the GEMM had.
    place: Option<(usize, usize)>,
    /// The buffer of its scale, if it has one.
    scale: Option<BufferId>,
}

/// Stores the operands of the GEMMs of `p` of at least `least` products in
/// f16 and lets the GEMMs read them.
pub(crate) fn halve(p: &mut KernelProgram, least: usize) {
    let mut h = Halver::of(p, least);
    let gemms: Vec<(usize, [Matrix; 2])> = (p.kernels.iter().enumerate())
        .filter(|(i, _)| h.large[*i])
        .filter_map(|(i, k)| match &k.body {
            KernelBody::Gemm(g) => Some((i, [g.a.clone(), g.b.clone()])),
            KernelBody::Loop(_)
            | KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => None,
        })
        .collect();
    let mut made: Vec<(Place, Half)> = Vec::new();
    let mut factors: Vec<(Factors, BufferId)> = Vec::new();
    for (i, operands) in gemms {
        let halves = [0, 1].map(|o| {
            let m = &operands[o];
            let param = p.buffer(m.buf).kind == BufKind::Param;
            let KernelBody::Gemm(g) = &p.kernels[i].body else {
                unreachable!("kernel {i} is a GEMM")
            };
            let [rows, cols] = stored(g)[o];
            let kept = param && h.kept(p, m.buf).is_some();
            let key = (
                m.buf,
                (param && !kept).then_some([m.offset, m.ld, rows, cols]),
            );
            if let Some((_, half)) = made.iter().find(|(k, _)| *k == key) {
                return half.clone();
            }
            let half = match param {
                true if kept => h.keep(p, m.buf),
                true => h.weights(p, i, m, [rows, cols]),
                false => h.value(p, m.buf),
            };
            made.push((key, half.clone()));
            half
        });
        let KernelBody::Gemm(g) = &mut p.kernel_mut(i).body else {
            unreachable!("kernel {i} is a GEMM")
        };
        for (m, half) in [&mut g.a, &mut g.b].into_iter().zip(&halves) {
            (m.offset, m.ld) = half.place.unwrap_or((m.offset, m.ld));
            (m.buf, m.dtype) = (half.buf, DType::F16);
        }
        let key = (halves.map(|half| half.scale), [g.alpha, g.beta]);
        let known = factors.iter().find(|(k, _)| *k == key).map(|f| f.1);
        let f = known.unwrap_or_else(|| {
            let f = h.factors(p, i, key);
            factors.push((key, f));
            f
        });
        let KernelBody::Gemm(g) = &mut p.kernel_mut(i).body else {
            unreachable!("kernel {i} is a GEMM")
        };
        g.factors = Some(f);
    }
    let kernels = std::mem::take(&mut p.kernels);
    for (k, before) in kernels.into_iter().zip(h.before) {
        p.kernels.extend(before.into_iter().map(Arc::new));
        p.kernels.push(k);
    }
}

/// Where the operands in f16 come from and go.
struct Halver {
    /// The kernels that read each buffer, in order.
    readers: Vec<Vec<usize>>,
    /// The GEMMs that multiply by each buffer, in order. One that adds to a
    /// buffer reads it too but not as an operand.
    operands: Vec<Vec<usize>>,
    writers: Vec<Vec<usize>>,
    /// The first kernel that writes params or state, or the new values of
    /// some: the planner lets it store those in place.
    update: usize,
    /// Whether each kernel is a GEMM that reads f16.
    large: Vec<bool>,
    /// The kernels to run before each one.
    before: Vec<Vec<Kernel>>,
}

/// The rows and columns of A and of B as `g` stores them.
pub(crate) fn stored(g: &Gemm) -> [[usize; 2]; 2] {
    let way = |t: bool, [rows, cols]: [usize; 2]| if t { [cols, rows] } else { [rows, cols] };
    [way(g.ta, [g.m, g.k]), way(g.tb, [g.k, g.n])]
}

impl Halver {
    fn of(p: &KernelProgram, least: usize) -> Halver {
        let mut h = Halver {
            readers: vec![Vec::new(); p.buffers.len()],
            operands: vec![Vec::new(); p.buffers.len()],
            writers: vec![Vec::new(); p.buffers.len()],
            update: p.kernels.len(),
            large: Vec::new(),
            before: vec![Vec::new(); p.kernels.len()],
        };
        let kept = |b: &BufferId| p.buffer(*b).kind.is_persistent();
        let updates = p.kernels.iter().filter(|k| k.writes().iter().any(kept));
        let new: HashSet<BufferId> = updates.flat_map(|k| k.reads()).collect();
        for (i, k) in p.kernels.iter().enumerate() {
            let writes = k.writes();
            if (writes.iter()).any(|b| kept(b) || new.contains(b)) {
                h.update = h.update.min(i);
            }
            for b in k.reads() {
                h.readers[b.index()].push(i);
            }
            for b in writes {
                h.writers[b.index()].push(i);
            }
            if let KernelBody::Gemm(g) = &k.body {
                h.operands[g.a.buf.index()].push(i);
                h.operands[g.b.buf.index()].push(i);
            }
            h.large.push(match &k.body {
                KernelBody::Gemm(g) => {
                    (g.batch == 1 && g.m > GEMV_ROWS && g.work() >= least)
                        && (g.pick.is_none() && g.limits().next().is_none())
                        && [&g.a, &g.b].iter().all(|m| m.dtype == DType::F32)
                }
                KernelBody::Loop(_)
                | KernelBody::Conv(_)
                | KernelBody::Fetch(_)
                | KernelBody::Attention(_)
                | KernelBody::Masked(_) => false,
            });
        }
        // Whether a GEMM can read a param depends on the GEMMs before it
        // that do.
        while let Some(i) = (0..p.kernels.len()).find(|&i| h.large[i] && !h.fits(p, i)) {
            h.large[i] = false;
        }
        h
    }

    /// The first GEMM that reads `b` in f16.
    fn first(&self, b: BufferId) -> usize {
        let mut of = self.operands[b.index()].iter().copied();
        of.find(|&r| self.large[r]).expect("a large GEMM reads it")
    }

    /// True if both operands of GEMM `i` can be in f16: no kernel writes
    /// them after the first GEMM that reads them so. The weights have to be
    /// read before the first update, or else a weight too large for f16
    /// would be found too late.
    fn fits(&self, p: &KernelProgram, i: usize) -> bool {
        let KernelBody::Gemm(g) = &p.kernels[i].body else {
            return false;
        };
        [g.a.buf, g.b.buf].iter().all(|&b| {
            let (first, writers) = (self.first(b), &self.writers[b.index()]);
            match p.buffer(b).kind {
                BufKind::Param => first < self.update && writers.iter().all(|&w| w > i),
                BufKind::State => false,
                _ => b != g.c.buf && writers.iter().all(|&w| w < first),
            }
        })
    }

    /// The stores of the new values of param `b`, as a kernel and a store
    /// that writes an f16 copy of the param in the place of the value that
    /// the kernel computes. `None` if the copy would change before its last
    /// read or if a new value comes from no loop that stores it once.
    fn kept(&self, p: &KernelProgram, b: BufferId) -> Option<Vec<(usize, BufferId, isize)>> {
        // The GEMMs that read the copy and the elements that each reads.
        let mut reads: Vec<(usize, [usize; 2])> = Vec::new();
        for &i in self.operands[b.index()].iter().filter(|&&i| self.large[i]) {
            if let KernelBody::Gemm(g) = &p.kernels[i].body {
                for (m, [rows, cols]) in [&g.a, &g.b].into_iter().zip(stored(g)) {
                    if m.buf == b {
                        let end = m.offset + (rows - 1) * m.ld + cols;
                        reads.push((i, [m.offset, end]));
                    }
                }
            }
        }
        let new = self.writers[b.index()].iter().map(|&w| {
            let KernelBody::Loop(l) = &p.kernels[w].body else {
                return None;
            };
            let [pass] = &l.passes[..] else { return None };
            let ([(r, Inst::Load(from))], [to]) = (&pass.insts[..], &pass.stores[..]) else {
                return None;
            };
            let whole = (from.offset, &from.index, &to.access.index) == (0, &None, &None)
                && from.strides == to.access.strides
                && (to.value, to.accumulate) == (*r, false);
            let &[maker] = &self.writers[from.buf.index()][..] else {
                return None;
            };
            let KernelBody::Loop(l) = &p.kernels[maker].body else {
                return None;
            };
            let mut stores = l.passes.iter().flat_map(|pass| &pass.stores);
            let once = stores
                .all(|s| s.access.buf != from.buf || !s.accumulate && s.access.index.is_none());
            // The elements from `start` to `end` get their new values.
            let start = to.access.offset as usize;
            let end = start + p.buffer(from.buf).elems;
            let read = |&(i, [s, e]): &(usize, [usize; 2])| i > maker && s < end && start < e;
            (whole && once && !reads.iter().any(read)).then_some((
                maker,
                from.buf,
                to.access.offset,
            ))
        });
        new.collect()
    }

    /// The f16 copy of param `b` that stays from step to step.
    fn keep(&mut self, p: &mut KernelProgram, b: BufferId) -> Half {
        let new = self.kept(p, b).expect("the param can have a copy");
        let Buffer {
            name,
            elems,
            origin,
            ..
        } = p.buffer(b).clone();
        let buf = kept_copy(p, b, &name, elems, &origin);
        for (maker, from, offset) in new {
            let KernelBody::Loop(l) = &mut p.kernel_mut(maker).body else {
                unreachable!("kernel {maker} is a loop")
            };
            for pass in &mut l.passes {
                let mut more: Vec<Store> = pass.stores.clone();
                more.retain(|s| s.access.buf == from);
                for s in &mut more {
                    (s.access.buf, s.checked) = (buf, true);
                    s.access.offset += offset;
                }
                pass.stores.extend(more);
            }
        }
        Half {
            buf,
            place: None,
            scale: None,
        }
    }

    /// The copy of the matrix `m` of a param for this step, which GEMM `i`
    /// reads before any other does.
    fn weights(
        &mut self,
        p: &mut KernelProgram,
        i: usize,
        m: &Matrix,
        [rows, cols]: [usize; 2],
    ) -> Half {
        let origin = p.kernels[i].origin.clone();
        let name = format!("{} in f16", p.buffer(m.buf).name);
        let buf = temp(p, name, DType::F16, rows * cols, &origin);
        let mut lb = Lb::default();
        lb.pass(vec![]);
        let from = access(m.buf, m.offset as isize, vec![m.ld as isize, 1]);
        let x = lb.def(DType::F32, Inst::Load(from));
        fit(&mut lb, access(buf, 0, vec![cols as isize, 1]), x);
        let label = format!("copy f32[{rows},{cols}] in f16");
        self.before[i].push(kernel(lb, vec![rows, cols], label, &origin));
        Half {
            buf,
            place: Some((0, cols)),
            scale: None,
        }
    }

    /// The f16 value of buffer `b`, which is no param.
    fn value(&mut self, p: &mut KernelProgram, b: BufferId) -> Half {
        let first = self.first(b);
        let writers = self.writers[b.index()].clone();
        let plain = first < self.update
            && !writers.is_empty()
            && (writers.iter()).all(|&w| p.kernels[w].origin.phase == Phase::Forward);
        let half = |buf, scale| Half {
            buf,
            place: None,
            scale,
        };
        // The loop that makes the whole value, if one does.
        let maker = match writers[..] {
            [w] if p.kernels[w].reads().binary_search(&b).is_err() => Some(w),
            _ => None,
        };
        let maker = maker.filter(|&w| match &p.kernels[w].body {
            KernelBody::Loop(l) => {
                let mut stores = l.passes.iter().flat_map(|pass| &pass.stores);
                stores.all(|s| s.access.buf != b || !s.accumulate && s.access.index.is_none())
            }
            KernelBody::Gemm(_)
            | KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => false,
        });
        let Buffer { name, elems, .. } = p.buffer(b).clone();
        let halves = |r: &usize| self.large[*r] && self.operands[b.index()].contains(r);
        let only =
            self.readers[b.index()].iter().all(halves) && p.outputs.iter().all(|(_, o)| *o != b);
        if let Some(w) = maker.filter(|_| plain && only) {
            p.buffers[b.index()].dtype = DType::F16;
            for s in stores(p, w).filter(|s| s.access.buf == b) {
                s.checked = true;
            }
            return half(b, None);
        }
        // The copy is made right after the value.
        let at = writers.last().map_or(first, |w| w + 1);
        let origin = p.kernels[writers.last().copied().unwrap_or(first)]
            .origin
            .clone();
        let buf = temp(p, format!("{name} in f16"), DType::F16, elems, &origin);
        if let Some(w) = maker.filter(|_| plain) {
            let KernelBody::Loop(l) = &mut p.kernel_mut(w).body else {
                unreachable!("kernel {w} is a loop")
            };
            for pass in &mut l.passes {
                let mut more: Vec<Store> = pass.stores.clone();
                more.retain(|s| s.access.buf == b);
                for s in &mut more {
                    (s.access.buf, s.checked) = (buf, true);
                }
                pass.stores.extend(more);
            }
            return half(buf, None);
        }
        let (scale, kernels) = copy(p, b, buf, (!plain).then_some(maker), &origin);
        self.before[at].extend(kernels);
        half(buf, scale)
    }

    /// The [`factors`] of GEMM `i`.
    fn factors(&mut self, p: &mut KernelProgram, i: usize, key: Factors) -> BufferId {
        let origin = p.kernels[i].origin.clone();
        let (f, store) = factors(p, format!("factors of kernel {i}"), key, &origin);
        self.before[i].push(store);
        f
    }
}

/// The kernels that store the f32 value `b` in the f16 buffer `to`. With
/// `scaled` they store it times a scale, whose buffer is returned too, and it
/// holds the loop that makes the whole value, if one does.
pub(crate) fn copy(
    p: &mut KernelProgram,
    b: BufferId,
    to: BufferId,
    scaled: Option<Option<usize>>,
    origin: &Origin,
) -> (Option<BufferId>, Vec<Kernel>) {
    let Buffer { name, elems, .. } = p.buffer(b).clone();
    let mut kernels = Vec::new();
    let scale = scaled.map(|maker| {
        let tops = maker.and_then(|w| tops_in(p, w, b, &name));
        let tops = tops.unwrap_or_else(|| {
            let (tops, find) = tops_of(p, b, &name, origin);
            kernels.push(find);
            tops
        });
        let (scale, store) = scale_of(p, tops, &name, origin);
        kernels.push(store);
        scale
    });
    let mut lb = Lb::default();
    lb.pass(vec![]);
    let mut x = lb.def(DType::F32, Inst::Load(access(b, 0, vec![1])));
    if let Some(s) = scale {
        let s = lb.def(DType::F32, Inst::Load(access(s, 0, vec![0])));
        x = lb.bin(BinaryOp::Mul, x, s);
    }
    fit(&mut lb, access(to, 0, vec![1]), x);
    let label = format!("copy f32[{elems}] in f16");
    kernels.push(kernel(lb, vec![elems], label, origin));
    (scale, kernels)
}

/// Lets kernel `k`, which only copies a value to `b` in another order, store it
/// in f16 times the scale of [`copy`]. That is known before the kernel runs,
/// from the value that it reads. So nothing goes over `b` again to round it, and
/// it keeps the same bits. Returns the buffer of the scale and the kernels to
/// run before `k`, or `None` if `k` is no such copy.
pub(crate) fn copy_scaled(
    p: &mut KernelProgram,
    k: usize,
    b: BufferId,
    origin: &Origin,
) -> Option<(BufferId, Vec<Kernel>)> {
    let KernelBody::Loop(l) = &p.kernels[k].body else {
        return None;
    };
    let [pass] = &l.passes[..] else { return None };
    let ([(r, Inst::Load(from))], [to]) = (&pass.insts[..], &pass.stores[..]) else {
        return None;
    };
    // Each element of both buffers has one iteration.
    let dims: Vec<usize> = l.outer.iter().chain(&pass.inner).copied().collect();
    let all = |a: &Access| {
        let mut steps: Vec<(isize, usize)> = a.strides.iter().copied().zip(dims.clone()).collect();
        steps.retain(|(_, n)| *n > 1);
        steps.sort_unstable();
        let mut next = 1;
        let dense = steps.iter().all(|&(stride, n)| {
            let fits = stride == next;
            next *= n as isize;
            fits
        });
        dense && (a.offset, &a.index) == (0, &None) && p.buffer(a.buf).elems == next as usize
    };
    let whole = all(from) && all(&to.access) && pass.reductions.is_empty();
    let plain = to.value == *r && !to.accumulate && pass.limit.is_none();
    if !whole || !plain || to.access.buf != b || p.buffer(from.buf).dtype != DType::F32 {
        return None;
    }
    let (x, from, rank) = (*r, from.buf, dims.len());
    let name = p.buffer(b).name.clone();
    let (scale, find) = scale_by(p, from, &name, origin);
    p.buffers[b.index()].dtype = DType::F16;
    let KernelBody::Loop(l) = &mut p.kernel_mut(k).body else {
        unreachable!("kernel {k} is a loop")
    };
    let [s, scaled] = [(); 2].map(|_| new_reg(l));
    let pass = &mut l.passes[0];
    pass.insts.extend([
        (s, Inst::Load(access(scale, 0, vec![0; rank]))),
        (scaled, Inst::Binary(BinaryOp::Mul, x, s)),
    ]);
    pass.stores[0].value = scaled;
    Some((scale, find))
}

/// A buffer of the alpha and the beta of a GEMM, where alpha makes up for
/// the scales of its operands, and the kernel that stores both.
pub(crate) fn factors(
    p: &mut KernelProgram,
    name: String,
    (scales, by): Factors,
    origin: &Origin,
) -> (BufferId, Kernel) {
    let f = temp(p, name, DType::F32, 2, origin);
    let mut lb = Lb::default();
    lb.pass(vec![]);
    let [mut alpha, beta] = by.map(|c| lb.def(DType::F32, Inst::Const(c as f64)));
    for s in scales.into_iter().flatten() {
        let s = lb.def(DType::F32, Inst::Load(access(s, 1, vec![])));
        alpha = lb.bin(BinaryOp::Mul, alpha, s);
    }
    for (k, x) in [alpha, beta].into_iter().enumerate() {
        lb.store(access(f, k as isize, vec![]), x, false);
    }
    (f, kernel(lb, vec![], "factors of a matmul".into(), origin))
}

/// The kernel that stores the f16 values of `x` in `to` in f32.
pub(crate) fn widen(x: BufferId, to: BufferId, elems: usize, origin: &Origin) -> Kernel {
    let mut lb = Lb::default();
    lb.pass(vec![]);
    let v = lb.def(DType::F32, Inst::Load(access(x, 0, vec![1])));
    lb.store(access(to, 0, vec![1]), v, false);
    kernel(lb, vec![elems], format!("copy f16[{elems}] in f32"), origin)
}

/// Fails the step if kernel `k` stores a value in `b` that f16 does not hold.
pub(crate) fn check(k: &mut Arc<Kernel>, b: BufferId) {
    if let KernelBody::Loop(l) = &mut Arc::make_mut(k).body {
        let stores = l.passes.iter_mut().flat_map(|pass| &mut pass.stores);
        stores
            .filter(|s| s.access.buf == b)
            .for_each(|s| s.checked = true);
    }
}

/// The stores of loop kernel `k`.
fn stores(p: &mut KernelProgram, k: usize) -> impl Iterator<Item = &mut Store> {
    let passes = match &mut p.kernel_mut(k).body {
        KernelBody::Loop(l) => &mut l.passes[..],
        KernelBody::Gemm(_)
        | KernelBody::Conv(_)
        | KernelBody::Fetch(_)
        | KernelBody::Attention(_)
        | KernelBody::Masked(_) => &mut [],
    };
    passes.iter_mut().flat_map(|pass| &mut pass.stores)
}

pub(crate) fn temp(
    p: &mut KernelProgram,
    name: String,
    dtype: DType,
    elems: usize,
    origin: &Origin,
) -> BufferId {
    p.buffers.push(Buffer {
        name,
        dtype,
        elems,
        kind: BufKind::Temp,
        init: None,
        origin: origin.clone(),
    });
    BufferId(p.buffers.len() as u32 - 1)
}

/// Stores `x` in f16 and checks that it fits.
fn fit(lb: &mut Lb, to: Access, x: Reg) {
    lb.cur().stores.push(Store {
        access: to,
        value: x,
        accumulate: false,
        checked: true,
    });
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

/// Makes loop kernel `w` also store the largest magnitude that each of its
/// outer iterations stores to `b`, in the buffer returned. `None` if its
/// loops do not allow that or it runs one thread per element: the threads
/// of a row would have to wait for each other, which took the gradient of a
/// gelu from 0.07 to 0.45 ms on a T4. A launch of its own takes less.
fn tops_in(p: &mut KernelProgram, w: usize, b: BufferId, name: &str) -> Option<BufferId> {
    let KernelBody::Loop(l) = &p.kernels[w].body else {
        return None;
    };
    let mut l = l.clone();
    if !l.parallel || l.ordered > 0 || l.passes.iter().any(|pass| pass.limit.is_some()) {
        return None;
    }
    if let [pass] = &l.passes[..]
        && pass.reductions.is_empty()
    {
        return None;
    }
    let of_b = |s: &Store| s.access.buf == b;
    if (l.passes.iter()).any(|pass| pass.inner.is_empty() && pass.stores.iter().any(of_b)) {
        return None;
    }
    let mut accs = Vec::new();
    for at in 0..l.passes.len() {
        let values: Vec<Reg> = (l.passes[at].stores.iter().filter(|s| of_b(s)))
            .map(|s| s.value)
            .collect();
        for value in values {
            let [size, acc] = [(); 2].map(|_| new_reg(&mut l));
            l.passes[at]
                .insts
                .push((size, Inst::Unary(UnaryOp::Abs, value)));
            l.passes[at].reductions.push(Reduction {
                acc,
                op: ReduceOp::Max,
                value: size,
                wide: false,
            });
            accs.push(acc);
        }
    }
    let mut insts = Vec::new();
    let mut top = *accs.first()?;
    for &acc in &accs[1..] {
        let r = new_reg(&mut l);
        insts.push((r, Inst::Binary(BinaryOp::Max, top, acc)));
        top = r;
    }
    let origin = p.kernels[w].origin.clone();
    let rows = l.outer.iter().product();
    let tops = temp(p, tops_name(name), DType::F32, rows, &origin);
    let strides = frugl_ir::contiguous_strides(&l.outer);
    let strides = strides.into_iter().map(|s| s as isize).collect();
    l.passes.push(Pass {
        insts,
        stores: vec![Store {
            access: access(tops, 0, strides),
            value: top,
            accumulate: false,
            checked: false,
        }],
        ..Pass::default()
    });
    p.kernel_mut(w).body = KernelBody::Loop(l);
    Some(tops)
}

/// Gives the weights that the large GEMMs of `p` unpack a copy in f16, a
/// matrix at a time and as many as fit in `room` bytes. The weights stay in
/// their dtype too. A model that writes text runs for one token after another,
/// so it unpacks them once and not for every token. Returns the bytes taken,
/// each copy starting at a multiple of `align`.
///
/// If a LoRA update adapts the matrix, the copy holds the weights with the
/// update added and the two GEMMs of the update go away. They have few
/// products but take a GPU as long to start as any other.
///
/// The program has to run with [`Target::Cuda`](crate::Target::Cuda) and GEMMs
/// that round their operands to f16. A copy without an update holds what such
/// a GEMM unpacks, so it changes no result. One with an update rounds the sum,
/// where the GEMMs of the update were in f32.
pub fn unpack(p: &mut KernelProgram, room: u64, align: u64) -> u64 {
    type Weights = (BufferId, [usize; 2], bool, Option<Update>);
    let mut copies: Vec<(Weights, Option<BufferId>)> = Vec::new();
    let mut gone = Vec::new();
    let mut taken = 0;
    let uses = Uses::new(p);
    for i in 0..p.kernels.len() {
        let KernelBody::Gemm(g) = &p.kernels[i].body else {
            continue;
        };
        let b = p.buffer(g.b.buf);
        let narrow = b.dtype.is_quantized() || b.dtype == DType::BF16;
        let on_gpu = b.kind == BufKind::Param && !p.host.contains(&g.b.buf);
        if !(narrow && on_gpu && g.m > GEMV_ROWS && g.batch == 1 && g.pick.is_none()) {
            continue;
        }
        let g = g.clone();
        let update = uses.update(p, i);
        let (update, pair) = (update.as_ref().map(|u| u.0.clone()), update.map(|u| u.1));
        let key = (g.b.buf, [g.b.offset, g.b.ld], g.tb, update);
        let known = copies.iter().find(|c| c.0 == key).map(|c| c.1);
        let copy = known.unwrap_or_else(|| {
            let bytes = DType::F16.bytes(g.n * g.k).next_multiple_of(align);
            let copy = (taken + bytes <= room).then(|| {
                taken += bytes;
                unpacked(p, &g, key.3.as_ref())
            });
            copies.push((key, copy));
            copy
        });
        if let Some(copy) = copy
            && let KernelBody::Gemm(g) = &mut p.kernel_mut(i).body
        {
            (g.b.buf, g.b.dtype) = (copy, DType::F16);
            (g.b.offset, g.b.ld) = (0, if g.tb { g.k } else { g.n });
            gone.extend(pair.into_iter().flatten());
        }
    }
    let mut at = 0..;
    p.kernels.retain(|_| !gone.contains(&at.next().unwrap()));
    taken
}

/// What a LoRA update adds to a weight matrix: `scale` times the product of
/// two params, each with whether its GEMM transposes it.
#[derive(Clone, PartialEq)]
struct Update {
    /// The part that the inputs are multiplied by first.
    down: (Matrix, bool),
    up: (Matrix, bool),
    rank: usize,
    scale: f32,
}

/// The kernels that read and write each buffer.
struct Uses {
    readers: Vec<Vec<usize>>,
    writers: Vec<Vec<usize>>,
}

impl Uses {
    fn new(p: &KernelProgram) -> Uses {
        let mut u = Uses {
            readers: vec![Vec::new(); p.buffers.len()],
            writers: vec![Vec::new(); p.buffers.len()],
        };
        for (i, k) in p.kernels.iter().enumerate() {
            k.reads().iter().for_each(|b| u.readers[b.index()].push(i));
            k.writes().iter().for_each(|b| u.writers[b.index()].push(i));
        }
        u
    }

    /// The LoRA update of the matrix that GEMM `i` multiplies `x` by and the
    /// two GEMMs that compute it: `t = x @ down` and `c += scale * t @ up`,
    /// where `c` is what GEMM `i` computes and only they use `t`.
    fn update(&self, p: &KernelProgram, i: usize) -> Option<(Update, [usize; 2])> {
        let gemm = |k: usize| match &p.kernels[k].body {
            KernelBody::Gemm(g) => Some(g),
            _ => None,
        };
        let plain = |g: &Gemm| {
            g.batch == 1 && g.pick.is_none() && g.factors.is_none() && g.limits().next().is_none()
        };
        let param = |m: &Matrix| {
            let kept = p.buffer(m.buf).kind == BufKind::Param && !p.host.contains(&m.buf);
            kept && m.dtype == DType::F32 && self.writers[m.buf.index()].is_empty()
        };
        // A single matrix has no use for its stride from batch to batch.
        let at = |m: &Matrix| (m.buf, m.dtype, m.offset, m.ld);
        let g = gemm(i).filter(|g| plain(g) && g.alpha == 1.0)?;
        // The next kernel that touches `c` has to be the one that adds to it.
        let touch = self.readers[g.c.buf.index()].iter();
        let touch = touch.chain(&self.writers[g.c.buf.index()]);
        let add = *touch.filter(|&&k| k > i).min()?;
        let up = gemm(add)
            .filter(|u| plain(u) && at(&u.c) == at(&g.c) && u.beta == 1.0 && param(&u.b))?;
        let t = up.a.buf;
        let (&[make], &[_]) = (&self.writers[t.index()][..], &self.readers[t.index()][..]) else {
            return None;
        };
        let down = gemm(make).filter(|d| plain(d) && d.beta == 0.0 && param(&d.b))?;
        let same_x = (at(&down.a), down.ta, down.m, down.k) == (at(&g.a), g.ta, g.m, g.k);
        let sizes = (up.ta, up.m, up.n, up.k) == (false, g.m, g.n, down.n);
        let whole = sizes && at(&up.a) == at(&down.c);
        let between = i.min(make)..i.max(make);
        let x_stays = !(self.writers[g.a.buf.index()].iter()).any(|w| between.contains(w));
        let only_here = p.buffer(t).kind == BufKind::Temp && p.outputs.iter().all(|o| o.1 != t);
        (same_x && whole && x_stays && only_here).then(|| {
            let update = Update {
                down: (down.b.clone(), down.tb),
                up: (up.b.clone(), up.tb),
                rank: up.k,
                scale: down.alpha * up.alpha,
            };
            (update, [make, add])
        })
    }
}

/// A copy in f16 of the B of `g` with `update` added, stored in the order that
/// `g` reads it in, and the kernel that makes it again.
fn unpacked(p: &mut KernelProgram, g: &Gemm, update: Option<&Update>) -> BufferId {
    let [_, [rows, cols]] = stored(g);
    let Buffer { name, origin, .. } = p.buffer(g.b.buf).clone();
    let buf = temp(
        p,
        format!("{name} in f16"),
        DType::F16,
        rows * cols,
        &origin,
    );
    p.buffers[buf.index()].kind = BufKind::Copy;
    let mut lb = Lb::default();
    let sum = update.map(|u| {
        // Element (k, r) of `down` and (r, n) of `up`, where (row, col) of B as
        // stored is (n, k) if `g` transposes it.
        lb.pass(vec![u.rank]);
        let mut load = |(m, t): &(Matrix, bool), first: bool| {
            let (outer, inner) = match first != *t {
                true => (m.ld as isize, 1),
                false => (1, m.ld as isize),
            };
            // `outer` steps along k for `down` and along n for `up`.
            let strides = match first == g.tb {
                true => vec![0, outer, inner],
                false => vec![outer, 0, inner],
            };
            lb.def(
                DType::F32,
                Inst::Load(access(m.buf, m.offset as isize, strides)),
            )
        };
        let (a, b) = (load(&u.down, true), load(&u.up, false));
        let product = lb.bin(BinaryOp::Mul, a, b);
        (lb.reduce(ReduceOp::Sum, product), u.scale)
    });
    lb.pass(vec![]);
    let from = access(g.b.buf, g.b.offset as isize, vec![g.b.ld as isize, 1]);
    let mut x = lb.def(DType::F32, Inst::Load(from));
    if let Some((sum, scale)) = sum {
        let scale = lb.def(DType::F32, Inst::Const(scale as f64));
        let more = lb.bin(BinaryOp::Mul, scale, sum);
        x = lb.bin(BinaryOp::Add, x, more);
    }
    fit(&mut lb, access(buf, 0, vec![cols as isize, 1]), x);
    let label = format!("copy f32[{rows},{cols}] in f16");
    p.refresh
        .push(kernel(lb, vec![rows, cols], label, &origin).into());
    buf
}

/// A copy of param `b` in f16 and the kernel that makes it again.
fn kept_copy(
    p: &mut KernelProgram,
    b: BufferId,
    name: &str,
    elems: usize,
    origin: &Origin,
) -> BufferId {
    let buf = temp(p, format!("{name} in f16"), DType::F16, elems, origin);
    p.buffers[buf.index()].kind = BufKind::Copy;
    let mut lb = Lb::default();
    lb.pass(vec![]);
    let x = lb.def(DType::F32, Inst::Load(access(b, 0, vec![1])));
    fit(&mut lb, access(buf, 0, vec![1]), x);
    let label = format!("copy f32[{elems}] in f16");
    let k = kernel(lb, vec![elems], label, origin);
    p.refresh.push(k.into());
    buf
}

pub(crate) fn new_reg(l: &mut LoopNest) -> Reg {
    l.regs.push(DType::F32);
    Reg(l.regs.len() as u32 - 1)
}

fn tops_name(name: &str) -> String {
    format!("largest of the rows of {name}")
}

/// A buffer of the largest magnitudes of the rows of `b` and the kernel
/// that finds them.
fn tops_of(p: &mut KernelProgram, b: BufferId, name: &str, origin: &Origin) -> (BufferId, Kernel) {
    let elems = p.buffer(b).elems;
    let row = (1..=ROW).rev().find(|r| elems.is_multiple_of(*r));
    let row = row.expect("1 divides it");
    let tops = temp(p, tops_name(name), DType::F32, elems / row, origin);
    let mut lb = Lb::default();
    lb.pass(vec![row]);
    let x = lb.def(DType::F32, Inst::Load(access(b, 0, vec![row as isize, 1])));
    let x = lb.un(UnaryOp::Abs, x);
    let top = lb.reduce(ReduceOp::Max, x);
    lb.pass(vec![]);
    lb.store(access(tops, 0, vec![1]), top, false);
    (tops, kernel(lb, vec![elems / row], tops_name(name), origin))
}

/// The scale that takes the largest magnitude in `b` to [`TOP`], in the
/// buffer returned, and the kernels that compute it.
pub(crate) fn scale_by(
    p: &mut KernelProgram,
    b: BufferId,
    name: &str,
    origin: &Origin,
) -> (BufferId, Vec<Kernel>) {
    let (tops, find) = tops_of(p, b, name, origin);
    let (scale, store) = scale_of(p, tops, name, origin);
    (scale, vec![find, store])
}

/// A buffer of the scale that takes the largest of `tops` to [`TOP`] and of
/// the inverse of that scale, and the kernel that computes both. The scale
/// of a value with an infinity takes the largest f32 value there.
fn scale_of(
    p: &mut KernelProgram,
    tops: BufferId,
    name: &str,
    origin: &Origin,
) -> (BufferId, Kernel) {
    let rows = p.buffer(tops).elems;
    let scale = temp(p, format!("scale of {name}"), DType::F32, 2, origin);
    let mut lb = Lb::default();
    lb.pass(vec![rows]);
    let x = lb.def(DType::F32, Inst::Load(access(tops, 0, vec![1])));
    let top = lb.reduce(ReduceOp::Max, x);
    lb.pass(vec![]);
    // 2^-113 and 2^113 are the scale and its inverse for 2^128, which f32
    // does not hold.
    let consts = [LEAST, TOP, TOP / MOST, MOST / TOP, f64::INFINITY];
    let [least, most, down, up, inf] = consts.map(|c| lb.def(DType::F32, Inst::Const(c)));
    let finite = lb.bin(BinaryOp::Lt, top, inf);
    let top = lb.bin(BinaryOp::Max, top, least);
    for (i, (x, y, or)) in [(most, top, down), (top, most, up)].into_iter().enumerate() {
        let r = lb.bin(BinaryOp::Div, x, y);
        let r = lb.def(DType::F32, Inst::Select(finite, r, or));
        lb.store(access(scale, i as isize, vec![]), r, false);
    }
    let label = format!("scale of {name}");
    (scale, kernel(lb, vec![], label, origin))
}
