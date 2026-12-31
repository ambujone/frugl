//! Kernel IR: an ordered list of kernels over flat buffers.
//!
//! A [`KernelProgram`] is what the memory planner places and what a backend
//! emits. Kernels run in order, each one completely before the next. Most are
//! of three kinds:
//!
//! - [`LoopNest`]: an outer loop nest, optionally parallel, whose body runs a
//!   sequence of passes. Each pass is an inner loop nest that computes scalar
//!   registers from loads, reduces some of them into accumulators and stores
//!   results. Accumulators of a pass are visible to later passes of the same
//!   outer iteration, which is how row kernels such as softmax are written.
//! - [`Gemm`]: a batched row-major single-precision matrix product.
//! - [`Conv`]: a convolution or one of its gradients, for the C backend.
//!
//! Memory is addressed through affine [`Access`]es: an element offset plus one
//! stride per loop index, with stride 0 for broadcast dimensions. An access
//! can add a runtime index read from a register, which is how gather and
//! scatter are expressed. Nothing here refers to C, so another backend can
//! consume the same program.

use crate::{Attention, Masked};
use frugl_ir::{BinaryOp, CROSS, DType, Init, NodeId, Origin, ReduceOp, UnaryOp};
use std::fmt;
use std::sync::Arc;

/// Index of a buffer in [`KernelProgram::buffers`].
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct BufferId(pub u32);

impl BufferId {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for BufferId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "b{}", self.0)
    }
}

/// What a buffer holds, which decides its arena and its lifetime.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum BufKind {
    /// A root parameter. Persistent, with an initializer.
    Param,
    /// Optimizer state. Persistent, with an initializer.
    State,
    /// An f16 copy of a param, which the kernel that updates the param
    /// keeps up to date. Persistent and made by [`KernelProgram::refresh`].
    Copy,
    /// A batch input, written by the caller before each step.
    Input,
    /// A runtime f32 scalar, written by the caller before each step.
    Scalar,
    /// A value computed during the step.
    Temp,
}

impl BufKind {
    pub fn is_persistent(self) -> bool {
        matches!(self, BufKind::Param | BufKind::State | BufKind::Copy)
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Buffer {
    pub name: String,
    /// Storage dtype.
    pub dtype: DType,
    pub elems: usize,
    pub kind: BufKind,
    /// Initial value, for params and states.
    pub init: Option<Init>,
    pub origin: Origin,
}

impl Buffer {
    pub fn bytes(&self) -> u64 {
        self.dtype.bytes(self.elems)
    }
}

/// A scalar register of a loop kernel. Each register is defined once.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Reg(pub u32);

impl Reg {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// An element address: `offset + sum(i[k] * strides[k])` over the loop
/// indices in scope (the outer indices, then those of the current pass), plus
/// `index.reg * index.stride` if `index` is set.
#[derive(Clone, PartialEq, Debug)]
pub struct Access {
    pub buf: BufferId,
    pub offset: isize,
    pub strides: Vec<isize>,
    pub index: Option<Indexed>,
}

/// A runtime index into one axis. The value must lie in `0..bound`. A backend
/// reports an out-of-range value as a step error and must not access memory
/// outside the buffer.
#[derive(Clone, PartialEq, Debug)]
pub struct Indexed {
    pub reg: Reg,
    pub stride: isize,
    pub bound: usize,
}

/// A register definition. Register dtypes are compute types: `F32`, `I32` or
/// `Bool`.
#[derive(Clone, PartialEq, Debug)]
pub enum Inst {
    /// Loads and converts to the register's compute type.
    Load(Access),
    /// A constant, rounded to the register's dtype.
    Const(f64),
    /// The value of loop index `k` (outer indices first), as `I32`.
    Index(usize),
    Unary(UnaryOp, Reg),
    Binary(BinaryOp, Reg, Reg),
    /// `cond ? a : b`.
    Select(Reg, Reg, Reg),
    /// Converts with the rules of `Op::Cast` to the register's dtype.
    Cast(Reg),
    /// 24 random bits, as `I32`, for one element of a dropout:
    /// `frugl_ir::dropout::bits(seed, run, step, element)`, where `run` and
    /// `step` are `I32` registers and `element` is `sum(i[k] * strides[k])`
    /// over the loop indices in scope. It reads no memory.
    Random {
        seed: u32,
        run: Reg,
        step: Reg,
        strides: Vec<isize>,
    },
}

/// `acc = op(acc, value)` on every inner iteration, starting from the
/// identity of `op`. `acc` is an `F32` register available to later passes.
/// A `wide` sum adds the values to an f64 accumulator and rounds the total
/// to `acc` once, after the pass.
#[derive(Clone, PartialEq, Debug)]
pub struct Reduction {
    pub acc: Reg,
    pub op: ReduceOp,
    pub value: Reg,
    pub wide: bool,
}

/// Stores a register, converting it to the buffer's dtype. With `accumulate`
/// the value is added to the element instead (float buffers only).
#[derive(Clone, PartialEq, Debug)]
pub struct Store {
    pub access: Access,
    pub value: Reg,
    pub accumulate: bool,
    /// Whether a finite value that the f16 buffer holds as an infinity
    /// fails the step, before any later kernel writes params or state. In a
    /// [`BufKind::Copy`], which a step writes with its params, it fails the
    /// next one. Only the CUDA backend runs such a store.
    pub checked: bool,
}

/// One inner loop nest of a loop kernel. Per iteration, `insts` run in
/// order, then `reductions`, then `stores`. Instructions may read registers
/// defined earlier in the same pass and accumulators of earlier passes.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Pass {
    pub inner: Vec<usize>,
    /// From this limit on, the iterations of the last inner loop change no
    /// reduction and store zeros, as those of a softmax do past the filled
    /// part of a KV cache. A backend may ignore it, or skip them if it
    /// stores the zeros. Then a NaN before the limit no longer makes the
    /// elements past it NaN.
    pub limit: Option<Limit>,
    pub insts: Vec<(Reg, Inst)>,
    pub reductions: Vec<Reduction>,
    pub stores: Vec<Store>,
    /// Loaded values that fail the step if one is infinite or NaN. A GEMM
    /// does not tell if its C in f16 overflows, so the loops that read it do.
    pub finite: Vec<Reg>,
}

impl Pass {
    /// Every access of its loads and stores.
    pub fn accesses(&self) -> impl Iterator<Item = &Access> {
        let loads = self.insts.iter().filter_map(|(_, i)| match i {
            Inst::Load(a) => Some(a),
            _ => None,
        });
        loads.chain(self.stores.iter().map(|s| &s.access))
    }

    /// As [`Pass::accesses`], to change them.
    pub fn accesses_mut(&mut self) -> impl Iterator<Item = &mut Access> {
        let loads = self.insts.iter_mut().filter_map(|(_, i)| match i {
            Inst::Load(a) => Some(a),
            _ => None,
        });
        loads.chain(self.stores.iter_mut().map(|s| &mut s.access))
    }

    /// The pass with `base` added to each of its registers.
    pub fn renumbered(&self, base: u32) -> Pass {
        self.mapped(|r| Reg(r.0 + base))
    }

    /// The pass with each register `r` replaced by `f(r)`.
    pub fn mapped(&self, f: impl Fn(Reg) -> Reg) -> Pass {
        let r = |reg: &Reg| f(*reg);
        let access = |a: &Access| {
            let mut a = a.clone();
            if let Some(ix) = &mut a.index {
                ix.reg = r(&ix.reg);
            }
            a
        };
        let insts = self.insts.iter().map(|(reg, i)| {
            let i = match i {
                Inst::Load(a) => Inst::Load(access(a)),
                Inst::Const(c) => Inst::Const(*c),
                Inst::Index(k) => Inst::Index(*k),
                Inst::Unary(op, x) => Inst::Unary(*op, r(x)),
                Inst::Binary(op, x, y) => Inst::Binary(*op, r(x), r(y)),
                Inst::Select(c, x, y) => Inst::Select(r(c), r(x), r(y)),
                Inst::Cast(x) => Inst::Cast(r(x)),
                Inst::Random {
                    seed,
                    run,
                    step,
                    strides,
                } => Inst::Random {
                    seed: *seed,
                    run: r(run),
                    step: r(step),
                    strides: strides.clone(),
                },
            };
            (r(reg), i)
        });
        let reductions = self.reductions.iter().map(|red| Reduction {
            acc: r(&red.acc),
            value: r(&red.value),
            ..red.clone()
        });
        let stores = self.stores.iter().map(|s| Store {
            access: access(&s.access),
            value: r(&s.value),
            accumulate: s.accumulate,
            checked: s.checked,
        });
        Pass {
            inner: self.inner.clone(),
            limit: self.limit,
            insts: insts.collect(),
            reductions: reductions.collect(),
            stores: stores.collect(),
            finite: self.finite.iter().map(r).collect(),
        }
    }
}

/// `for outer indices { for pass in passes { for inner indices { .. } } }`,
/// with every loop running from 0 upward.
#[derive(Clone, PartialEq, Debug)]
pub struct LoopNest {
    pub outer: Vec<usize>,
    /// True if outer iterations are independent and may run in parallel.
    /// Each iteration still runs its passes and inner loops in order.
    pub parallel: bool,
    /// The number of last outer loops that are scans: their iterations run
    /// in order, since each reads what the ones before it stored. Only the
    /// outer loops before them are independent if `parallel` is set.
    pub ordered: usize,
    /// Compute dtype of each register.
    pub regs: Vec<DType>,
    pub passes: Vec<Pass>,
}

impl LoopNest {
    /// About how many instructions it runs, or `usize::MAX` if there are more.
    pub fn work(&self) -> usize {
        let pass = |p: &Pass| p.inner.iter().product::<usize>() * (p.insts.len() + p.stores.len());
        let all = self.passes.iter().map(pass).sum();
        self.outer.iter().product::<usize>().saturating_mul(all)
    }
}

/// A row-major matrix operand: element `(r, c)` of batch `p` is at
/// `offset + p * batch_stride + r * ld + c`, in elements of `dtype`.
/// `batch_stride` is 0 for an operand shared across the batch. For the `B`
/// of a GEMM with a [`Pick`], `p` is the index the batch picks. A quantized
/// operand's `offset`, `ld` and `batch_stride` are multiples of
/// [`DType::block`], so each row as stored starts a block.
#[derive(Clone, PartialEq, Debug)]
pub struct Matrix {
    pub buf: BufferId,
    /// The dtype of the buffer's elements: f32, or bf16, q8 or q4 for a `B`
    /// that is a param stored so. Its elements widen to f32 as loads do. With
    /// [`Gemm::factors`] one or both operands are f16.
    pub dtype: DType,
    pub offset: usize,
    pub ld: usize,
    pub batch_stride: usize,
}

/// For each batch `p`: `C = alpha * op(A) * op(B) + beta * C`, where `op(A)`
/// is `[m, k]` and `op(B)` is `[k, n]`. With `ta`, `A` is stored as `[k, m]`,
/// and with `tb`, `B` is stored as `[n, k]`. Operands are f32, except that
/// `B` may be bf16, q8 or q4. The products and sums are f32.
///
/// With `factors`, one or both operands are f16 and hold values times scales
/// that kernels compute when the step runs. A kernel before the GEMM stores
/// `factors` and makes up for the scales there.
///
/// `C` is f32, or f16 for CUDA, with sums in f32 all the same. The backend
/// then rounds an operand in f32 to f16 for the GEMM.
///
/// With `pick`, `B` holds a table of matrices and each batch reads the one
/// its index picks, as the experts of a mixture-of-experts layer are read.
///
/// The limits come from attention over a KV cache that is filled up to a
/// position read at run time. A backend may stop at them or ignore them.
#[derive(Clone, PartialEq, Debug)]
pub struct Gemm {
    pub batch: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub ta: bool,
    pub tb: bool,
    pub a: Matrix,
    pub b: Matrix,
    pub c: Matrix,
    pub alpha: f32,
    pub beta: f32,
    /// No result depends on the columns of C from this limit on, so they
    /// need not be computed.
    pub n_limit: Option<Limit>,
    /// The elements of op(A) from this limit on along k are zeros, so their
    /// products need not be added. That changes no sum, except that a sum
    /// of negative zeros can stay -0 where adding +0 would give +0, and a
    /// NaN or infinity in B past the limit is left out instead of making
    /// the sum NaN.
    pub k_limit: Option<Limit>,
    /// The matrix of `B` that each batch reads, if not its own.
    pub pick: Option<Pick>,
    /// An f32 temp of two elements that the GEMM reads in place of `alpha`
    /// and `beta` when it runs. The second one is `beta` too, so a GEMM with
    /// a `beta` of 0 still does not read `C`.
    pub factors: Option<BufferId>,
}

impl Gemm {
    /// The multiply-adds of the product, or `usize::MAX` if there are more.
    /// Matrices that fit in memory can need more than 2^64.
    pub fn work(&self) -> usize {
        (self.batch * self.m * self.n).saturating_mul(self.k)
    }
}

/// An index read for each batch when the kernel runs: batch `p` reads the
/// i32 element at `offset + p * stride` of `buf`. The value must lie in
/// `0..bound`. A backend reports an out-of-range value as a step error and
/// must not access memory outside the buffer.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Pick {
    pub buf: BufferId,
    pub offset: usize,
    pub stride: usize,
    pub bound: usize,
    /// The matrices to pick from. It is `bound`, unless the index is that of
    /// a slot in a cache of them.
    pub among: usize,
}

/// A loop bound read when the kernel runs: one more than the i32 element
/// at `offset` of `buf`, clamped to `0..=n` for a loop of `n` iterations.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Limit {
    pub buf: BufferId,
    pub offset: usize,
}

impl Gemm {
    /// The limits that are set.
    pub fn limits(&self) -> impl Iterator<Item = &Limit> {
        self.n_limit.iter().chain(&self.k_limit)
    }
}

/// What a [`Conv`] computes.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ConvOf {
    /// `Op::Conv2d`, from its input and its filters.
    Output,
    /// `Op::Conv2dInputBwd`, from the gradient of the output and the filters.
    Input,
    /// `Op::Conv2dWeightBwd`, from the gradient of the output and the input.
    Weight,
}

/// A convolution or one of its gradients, on f32 elements. A CPU runs it with
/// a kernel of its own or as GEMMs of blocks, which one [`Gemm`] cannot say.
/// Other targets than [`crate::Target::Cpu`] get loops instead.
#[derive(Clone, PartialEq, Debug)]
pub struct Conv {
    pub of: ConvOf,
    /// The shape of the input, `[N, C, H, W]`.
    pub x: [usize; 4],
    /// The shape of the filters, `[O, C, KH, KW]`.
    pub w: [usize; 4],
    pub stride: usize,
    /// The buffers of the args of the op, each with the offset from which
    /// its elements lie in order.
    pub args: [(BufferId, usize); 2],
    pub out: BufferId,
    /// Room for a copy of the filters in the order in which a CPU reads them,
    /// of [`Conv::room_elems`] elements. A gradient of the filters needs none.
    pub room: Option<BufferId>,
}

impl Conv {
    /// The shape of the output, `[N, O, OH, OW]`.
    pub fn y(&self) -> [usize; 4] {
        let places = |k: usize| (self.x[k] - self.w[k]) / self.stride + 1;
        [self.x[0], self.w[0], places(2), places(3)]
    }

    /// The elements of each arg and of the result, in this order.
    pub fn elems(&self) -> [usize; 3] {
        let [x, w, y] = [self.x, self.w, self.y()].map(|s| s.iter().product());
        match self.of {
            ConvOf::Output => [x, w, y],
            ConvOf::Input => [y, w, x],
            ConvOf::Weight => [y, x, w],
        }
    }

    /// The elements of `room`: those of the filters, with the channels that
    /// share a vector rounded up to the 16 of the widest one.
    pub fn room_elems(&self) -> usize {
        let [o, c, kh, kw] = self.w;
        match self.of {
            ConvOf::Output => o.next_multiple_of(16) * c * kh * kw,
            ConvOf::Input => o * c.next_multiple_of(16) * kh * kw,
            ConvOf::Weight => 0,
        }
    }

    /// The multiply-adds, or `usize::MAX` if there are more.
    pub fn work(&self) -> usize {
        let filter: usize = self.w[1..].iter().product();
        (self.y().iter().product::<usize>()).saturating_mul(filter)
    }

    /// The buffers it uses.
    pub fn buffers(&mut self) -> impl Iterator<Item = &mut BufferId> {
        let args = self.args.iter_mut().map(|a| &mut a.0);
        args.chain([&mut self.out]).chain(&mut self.room)
    }
}

/// Copies elements of a buffer that waits in host memory (see
/// [`KernelProgram::host`]) to the GPU, in the dtype they are stored in: as
/// many as `to` has, from element `first` of `from` on. The copy starts at
/// the place of the kernel in the step and ends before the first kernel that
/// reads `to`, so kernels between the two run while it goes on. `way` tells
/// of copies back to the host.
#[derive(Clone, PartialEq, Debug)]
pub struct Fetch {
    pub way: Way,
    pub from: BufferId,
    pub first: usize,
    pub to: BufferId,
    /// If set, `to` gets the rows of `from` that an input picks, one after
    /// another, and `first` is 0.
    pub rows: Option<Rows>,
}

/// Where a [`Fetch`] copies.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Way {
    ToGpu,
    /// From all of `from` on the GPU to the elements of `to` in host memory
    /// from `first` on. Kernels run while it goes on, so nothing may write
    /// `from` or read `to` before its [`Way::Landed`].
    ToHost,
    /// Copies nothing: it waits for the end of the copy to the host with the
    /// same `from` and `to`.
    Landed,
}

/// The rows of a param that the elements of the i32 input `at` pick, such as
/// the tokens of a batch those of an embedding. `from` has `bound` rows. The
/// host reads the input where the caller has it. A backend reports an
/// element outside `0..bound` as a step error.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Rows {
    pub at: BufferId,
    pub bound: usize,
}

#[derive(Clone, PartialEq, Debug)]
pub enum KernelBody {
    Loop(LoopNest),
    Gemm(Gemm),
    Conv(Conv),
    /// Only in steps for CUDA and in those of a page that reads its disk.
    Fetch(Fetch),
    /// Only after [`crate::fuse_attention`], which runs for CUDA.
    Attention(Attention),
    /// Only for [`crate::Target::CudaF16`].
    Masked(Masked),
}

#[derive(Clone, PartialEq, Debug)]
pub struct Kernel {
    pub body: KernelBody,
    /// Short description, for example `add f32[2,4]` or `copy for output y`.
    pub label: String,
    pub origin: Origin,
    /// Graph nodes this kernel computes.
    pub nodes: Vec<NodeId>,
}

impl Kernel {
    /// The loop of a loop kernel with one pass and that pass.
    pub fn one_pass(&self) -> Option<(&LoopNest, &Pass)> {
        match &self.body {
            KernelBody::Loop(l) => match &l.passes[..] {
                [pass] => Some((l, pass)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Makes the kernel use buffer `new` wherever it uses `old`.
    pub fn rename(&mut self, old: BufferId, new: BufferId) {
        let set = |b: &mut BufferId| {
            if *b == old {
                *b = new;
            }
        };
        match &mut self.body {
            KernelBody::Loop(l) => {
                for pass in &mut l.passes {
                    pass.limit.iter_mut().for_each(|l| set(&mut l.buf));
                    pass.accesses_mut().for_each(|a| set(&mut a.buf));
                }
            }
            KernelBody::Gemm(g) => {
                for m in [&mut g.a, &mut g.b, &mut g.c] {
                    set(&mut m.buf);
                }
                let limits = g.n_limit.iter_mut().chain(&mut g.k_limit);
                limits.for_each(|l| set(&mut l.buf));
                g.pick.iter_mut().for_each(|i| set(&mut i.buf));
                g.factors.iter_mut().for_each(set);
            }
            KernelBody::Conv(c) => c.buffers().for_each(set),
            KernelBody::Fetch(f) => [&mut f.from, &mut f.to].into_iter().for_each(set),
            KernelBody::Attention(a) => a.buffers().for_each(set),
            KernelBody::Masked(a) => {
                let writes = a.writes.iter_mut().map(|(m, _)| m);
                (a.reads.iter_mut().chain(writes)).for_each(|m| set(&mut m.buf));
            }
        }
    }

    /// Calls `f` with each buffer that the kernel reads, in the order of its
    /// code, once for each read.
    pub fn each_read(&self, mut f: impl FnMut(BufferId)) {
        match &self.body {
            KernelBody::Loop(l) => {
                for p in &l.passes {
                    p.limit.iter().for_each(|l| f(l.buf));
                    for (_, i) in &p.insts {
                        if let Inst::Load(a) = i {
                            f(a.buf);
                        }
                    }
                    let added = p.stores.iter().filter(|s| s.accumulate);
                    added.for_each(|s| f(s.access.buf));
                }
            }
            KernelBody::Gemm(g) => {
                f(g.a.buf);
                f(g.b.buf);
                if g.beta != 0.0 {
                    f(g.c.buf);
                }
                g.limits().for_each(|l| f(l.buf));
                g.pick.iter().for_each(|i| f(i.buf));
                g.factors.into_iter().for_each(f);
            }
            KernelBody::Conv(c) => c.args.iter().for_each(|a| f(a.0)),
            KernelBody::Fetch(x) => f(x.from),
            KernelBody::Attention(a) => {
                let parts = a.parts.iter().flat_map(|(q, k, _)| [q.buf, k.buf]);
                let masks = a.masks.iter().map(|m| m.buf);
                (parts.chain(masks).chain([a.v.buf, a.limit.buf])).for_each(f);
            }
            KernelBody::Masked(a) => {
                let added = a.writes.iter().filter(|(_, adds)| *adds);
                (a.reads.iter().chain(added.map(|(m, _)| m))).for_each(|m| f(m.buf));
            }
        }
    }

    /// As [`Kernel::each_read`], for the buffers that the kernel writes.
    pub fn each_write(&self, mut f: impl FnMut(BufferId)) {
        match &self.body {
            KernelBody::Loop(l) => {
                let stores = l.passes.iter().flat_map(|p| &p.stores);
                stores.for_each(|s| f(s.access.buf));
            }
            KernelBody::Gemm(g) => f(g.c.buf),
            KernelBody::Conv(c) => [c.out].into_iter().chain(c.room).for_each(f),
            KernelBody::Fetch(x) if x.way == Way::Landed => {}
            KernelBody::Fetch(x) => f(x.to),
            KernelBody::Attention(a) => f(a.c.buf),
            KernelBody::Masked(a) => a.writes.iter().for_each(|(m, _)| f(m.buf)),
        }
    }

    /// Buffers the kernel reads, sorted and without duplicates.
    pub fn reads(&self) -> Vec<BufferId> {
        let mut v = Vec::new();
        self.each_read(|b| v.push(b));
        v.sort();
        v.dedup();
        v
    }

    /// Buffers the kernel writes, sorted and without duplicates.
    pub fn writes(&self) -> Vec<BufferId> {
        let mut v = Vec::new();
        self.each_write(|b| v.push(b));
        v.sort();
        v.dedup();
        v
    }

    /// Whether the kernel reads `b`, without a list of all that it reads, since
    /// some passes ask each kernel about each value.
    pub fn reads_from(&self, b: BufferId) -> bool {
        let mut found = false;
        self.each_read(|x| found |= x == b);
        found
    }

    /// Whether the kernel writes `b`.
    pub fn writes_to(&self, b: BufferId) -> bool {
        let mut found = false;
        self.each_write(|x| found |= x == b);
        found
    }
}

/// A scheduled training step.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct KernelProgram {
    pub buffers: Vec<Buffer>,
    /// Shared, so that a copy of a program copies no kernel. A pass that
    /// changes one of them copies that one ([`KernelProgram::kernel_mut`]).
    pub kernels: Vec<Arc<Kernel>>,
    /// Buffer of each graph input, in declaration order.
    pub inputs: Vec<BufferId>,
    /// Buffer of each runtime scalar, in declaration order.
    pub scalars: Vec<BufferId>,
    /// Each graph output with the buffer that holds it, whole and contiguous,
    /// after the last kernel.
    pub outputs: Vec<(String, BufferId)>,
    /// Root params then states, in declaration order. Split params live in
    /// their parent's buffer. Copies of params are not in it, since a step
    /// can make them again.
    pub persistent: Vec<BufferId>,
    /// The kernels that make each [`BufKind::Copy`] from its param. A step
    /// runs them before its kernels if anything but its own updates wrote a
    /// persistent buffer since the last one. None in steps for other
    /// backends than CUDA.
    pub refresh: Vec<Arc<Kernel>>,
    /// The params, the optimizer states and, as temps, the gradients that
    /// wait in host memory and have no place on the GPU. Only a [`Fetch`]
    /// reads or writes them, or with a `cache` only GEMMs that pick matrices
    /// of them. In a step for the CPU all of them lie on the disk and its
    /// kernels read them there (see [`parts_on_disk`](crate::parts_on_disk)).
    /// None in steps for other backends than those two.
    pub host: Vec<BufferId>,
    /// How many of `host`, the last of them, lie on the disk of the computer.
    /// They are params that the step does not write. A copy of a part of one
    /// to the GPU reads it from the disk first.
    pub disk: usize,
    /// How many bytes at the start of `host` stay in memory although they are
    /// part of what lies on the disk, in a step for the CPU: a multiple of
    /// [`DISK_ALIGN`](crate::DISK_ALIGN).
    pub kept: u64,
    /// How many matrices of each table in `host` the GPU holds, those used
    /// last. Matrix `i` of every table comes and goes together, as the
    /// weights of one expert do. 0 if no GEMM reads `host`. In a program for
    /// the CPU the memory holds them and the rest stays in the files of the
    /// model (see [`KernelProgram::keeps_experts`]).
    pub cache: usize,
}

/// A param in host memory that is a table of `count` matrices, one after
/// another, from which GEMMs pick their B.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Table {
    pub buf: BufferId,
    pub count: usize,
    /// The elements of a matrix.
    pub elems: usize,
    /// The most matrices that one GEMM picks at once.
    pub picks: usize,
}

/// A value that a step on one of two cards passes to the other, or takes from
/// it (see [`CROSS`]).
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Crossing {
    /// The kernel before which it happens, or the number of kernels.
    pub at: usize,
    pub takes: bool,
    pub id: usize,
    pub buf: BufferId,
}

impl KernelProgram {
    /// `b` as a table of matrices, if every kernel that reads it is a GEMM
    /// that picks its B from it and reads nothing else of it. A quantized one
    /// has whole blocks in each matrix.
    pub fn table(&self, b: BufferId) -> Option<Table> {
        let all = self.buffer(b).elems;
        let dtype = self.buffer(b).dtype;
        let mut table: Option<Table> = None;
        for k in self.kernels.iter().filter(|k| k.reads_from(b)) {
            let KernelBody::Gemm(g) = &k.body else {
                return None;
            };
            let elems = g.b.batch_stride;
            let (rows, cols) = if g.tb { (g.n, g.k) } else { (g.k, g.n) };
            let i = g.pick?;
            let ok = (g.b.buf == b && g.a.buf != b && g.c.buf != b)
                && (elems > 0 && all.is_multiple_of(elems))
                && (!dtype.is_quantized() || elems.is_multiple_of(dtype.block()))
                && g.b.offset % elems + (rows - 1) * g.b.ld + cols <= elems
                && g.b.offset / elems + i.bound <= all / elems
                && table.is_none_or(|t| t.elems == elems);
            if !ok {
                return None;
            }
            let picks = g.batch.min(i.bound);
            table = Some(Table {
                buf: b,
                count: all / elems,
                elems,
                picks: table.map_or(picks, |t| t.picks.max(picks)),
            });
        }
        table
    }

    /// The most batches of a GEMM that picks from `host`.
    pub fn picks_at_once(&self) -> usize {
        let batches = self.kernels.iter().filter_map(|k| match &k.body {
            KernelBody::Gemm(g) if self.host.contains(&g.b.buf) => Some(g.batch),
            _ => None,
        });
        batches.max().unwrap_or(0)
    }

    /// Kernel `i` to change. Other programs that share it keep it as it is.
    pub fn kernel_mut(&mut self, i: usize) -> &mut Kernel {
        Arc::make_mut(&mut self.kernels[i])
    }

    pub fn buffer(&self, id: BufferId) -> &Buffer {
        &self.buffers[id.index()]
    }

    /// The values that cross between two cards, in the order in which the
    /// step passes them: each right after the last kernel that writes it, and
    /// each that it takes right before the first kernel that reads it.
    pub fn crossings(&self) -> Vec<Crossing> {
        let id = |name: &str| name.strip_prefix(CROSS)?.parse().ok();
        let mut all: Vec<Crossing> = Vec::new();
        for &buf in &self.inputs {
            if let Some(id) = id(&self.buffer(buf).name) {
                let reads = |k: &Arc<Kernel>| k.reads_from(buf);
                let at = self.kernels.iter().position(reads);
                all.push(Crossing {
                    at: at.unwrap_or(self.kernels.len()),
                    takes: true,
                    id,
                    buf,
                });
            }
        }
        for (name, buf) in &self.outputs {
            if let Some(id) = id(name) {
                let writes = |k: &Arc<Kernel>| k.writes_to(*buf);
                all.push(Crossing {
                    at: self.kernels.iter().rposition(writes).map_or(0, |k| k + 1),
                    takes: false,
                    id,
                    buf: *buf,
                });
            }
        }
        all.sort_unstable();
        all
    }

    /// The temps that hold the state of the scan `l` and the number of
    /// elements that each parallel iteration has in one. Nothing else reads
    /// them, so a backend can keep the elements of an iteration in the
    /// memory of the thread that runs it. An access reaches the element
    /// that the index of its pass's one loop gives.
    pub fn private(&self, l: &LoopNest) -> Vec<(BufferId, usize)> {
        let lead = l.outer.len() - l.ordered;
        let mut own: Vec<(&Access, usize)> = Vec::new();
        for pass in &l.passes {
            for a in pass.accesses() {
                let row = (a.index.is_none()
                    && a.strides[lead..l.outer.len()] == vec![0; l.ordered])
                .then(|| pass.inner.iter().product())
                .filter(|_| a.strides[l.outer.len()..] == [1]);
                if l.ordered > 0 && self.buffer(a.buf).kind == BufKind::Temp {
                    match (own.iter().position(|(b, _)| b.buf == a.buf), row) {
                        (None, Some(n)) => own.push((a, n)),
                        (Some(i), Some(n)) if own[i] == (a, n) => {}
                        // Not private: 0 elements never match a later access.
                        (Some(i), _) => own[i].1 = 0,
                        (None, None) => own.push((a, 0)),
                    }
                }
            }
        }
        own.retain(|o| o.1 > 0);
        // A step has a hundred thousand kernels, so this goes through them
        // once and only for a scan.
        for k in &self.kernels {
            if own.is_empty() {
                break;
            }
            match &k.body {
                KernelBody::Loop(o) => {
                    let uses = |b| (o.passes.iter().flat_map(Pass::accesses)).any(|a| a.buf == b);
                    own.retain(|(a, _)| !uses(a.buf) || o == l);
                }
                KernelBody::Gemm(g) => {
                    own.retain(|(a, _)| [&g.a, &g.b, &g.c].iter().all(|m| m.buf != a.buf))
                }
                KernelBody::Conv(_)
                | KernelBody::Fetch(_)
                | KernelBody::Attention(_)
                | KernelBody::Masked(_) => {
                    own.retain(|(a, _)| !k.reads_from(a.buf) && !k.writes_to(a.buf))
                }
            }
        }
        own.iter().map(|(a, n)| (a.buf, *n)).collect()
    }

    /// The byte address of the element `a` reaches, with buffers at the
    /// arena offsets `addr`, as an offset and a stride per loop index.
    pub fn affine(&self, addr: &[u64], a: &Access) -> (isize, Vec<isize>) {
        let size = self.buffer(a.buf).dtype.size() as isize;
        let base = addr[a.buf.index()] as isize + a.offset * size;
        (base, a.strides.iter().map(|s| s * size).collect())
    }

    /// True if the buffers of `a` and `b` share bytes, with buffers at the
    /// arena offsets `addr`.
    pub fn overlap(&self, addr: &[u64], a: &Access, b: &Access) -> bool {
        let range = |a: &Access| {
            let lo = addr[a.buf.index()];
            (lo, lo + self.buffer(a.buf).bytes())
        };
        let ((alo, ahi), (blo, bhi)) = (range(a), range(b));
        alo < bhi && blo < ahi
    }

    /// True if GPU threads may split both the outer iterations of `l` and
    /// the inner iterations of each of its passes, with buffers at the arena
    /// offsets `addr`.
    ///
    /// Threads may split outer iterations if they are independent, which a
    /// parallel kernel promises and a kernel with one outer iteration is.
    /// They may split the inner iterations of a pass only if each store of
    /// the pass reaches a different element on every iteration, without a
    /// runtime index or accumulation, and a load of memory that the same
    /// pass stores reads the element its own iteration writes. Threads of an
    /// outer iteration wait for each other between passes, so a pass may
    /// read anything earlier passes stored and store over anything they
    /// read. That holds for a load through a runtime index too, but one must
    /// not read memory that its own pass stores.
    ///
    /// With `uniform` a store may have a runtime index that is the same on
    /// every iteration, as the write of a KV cache's slot has: it reaches
    /// different elements on different iterations if its strides do. No
    /// pass may then load memory that it stores.
    pub fn splits(&self, addr: &[u64], l: &LoopNest, uniform: bool) -> bool {
        let stores: Vec<(usize, &Access)> = l
            .passes
            .iter()
            .enumerate()
            .flat_map(|(i, pass)| pass.stores.iter().map(move |s| (i, &s.access)))
            .collect();
        let fixed = |pass: &Pass, a: &Access| {
            a.index.as_ref().is_none_or(|ix| {
                uniform
                    && pass.insts.iter().any(|(r, i)| match i {
                        Inst::Load(b) => {
                            *r == ix.reg && b.index.is_none() && b.strides.iter().all(|&s| s == 0)
                        }
                        _ => false,
                    })
            })
        };
        (l.parallel || l.outer.iter().product::<usize>() == 1)
            && l.passes.iter().enumerate().all(|(i, pass)| {
                let extents = [&l.outer[..], &pass.inner[..]].concat();
                pass.stores.iter().all(|s| {
                    !s.accumulate
                        && fixed(pass, &s.access)
                        && one_to_one(&s.access.strides, &extents)
                }) && pass.insts.iter().all(|(_, inst)| {
                    let Inst::Load(a) = inst else { return true };
                    stores.iter().all(|&(j, s)| {
                        !self.overlap(addr, a, s)
                            || s.index.is_none()
                                && (j != i
                                    || a.index.is_none()
                                        && self.affine(addr, a) == self.affine(addr, s))
                    })
                })
            })
    }
}

/// True if no two iterations over `extents` reach the same element with
/// `strides`.
pub fn one_to_one(strides: &[isize], extents: &[usize]) -> bool {
    let mut dims: Vec<(usize, usize)> = strides
        .iter()
        .zip(extents)
        .filter(|(_, e)| **e > 1)
        .map(|(s, e)| (s.unsigned_abs(), *e))
        .collect();
    dims.sort();
    let mut span = 0;
    dims.iter().all(|&(s, e)| {
        let ok = s > span;
        span += s * (e - 1);
        ok
    })
}

/// The arena bytes that a kernel reads and writes.
pub struct Touch {
    reads: Vec<(u64, u64)>,
    writes: Vec<(u64, u64)>,
}

impl Touch {
    /// The bytes `k` touches, with the buffers of `p` at the arena offsets
    /// `addr`.
    pub fn of(p: &KernelProgram, addr: &[u64], k: &Kernel) -> Touch {
        let range = |b: BufferId| (addr[b.index()], addr[b.index()] + p.buffer(b).bytes());
        Touch {
            reads: k.reads().into_iter().map(range).collect(),
            writes: k.writes().into_iter().map(range).collect(),
        }
    }

    /// True if a kernel that touches `self` must run after one that
    /// touches `before`: it reads or writes bytes that `before` writes, or
    /// writes bytes that `before` reads.
    pub fn after(&self, before: &Touch) -> bool {
        let hits = |a: &[(u64, u64)], b: &[(u64, u64)]| {
            a.iter()
                .any(|&(alo, ahi)| b.iter().any(|&(blo, bhi)| alo < bhi && blo < ahi))
        };
        hits(&before.writes, &self.reads)
            || hits(&before.writes, &self.writes)
            || hits(&before.reads, &self.writes)
    }
}
