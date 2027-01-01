//! The scheduler: one kernel per computing op, with elementwise ops fused
//! into the one kernel that reads them and views folded into strides.

use crate::copies::drop_copies;
use crate::half::{check, halve};
use crate::join::{Group, Joins, Role, joins};
use crate::kir::{
    Access, BufKind, Buffer, BufferId, Conv, ConvOf, Gemm, Indexed, Inst, Kernel, KernelBody,
    KernelProgram, Limit, LoopNest, Matrix, Pass, Pick, Reduction, Reg, Store,
};
use crate::masked::fuse_masked;
use crate::shared::{by_frozen, losses, may_be_f16, numbers, read_halves, share, store_halves};
use frugl_ir::{
    BinaryOp, DType, Graph, Node, NodeId, Op, Origin, ParamSource, Persistent, Phase, ReduceOp,
    TINY, TensorType, UnaryOp, Update, contiguous_strides, dropout,
};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

#[derive(Clone, PartialEq, Debug)]
pub struct SchedError(pub String);

impl fmt::Display for SchedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SchedError {}

/// The register type used to compute on values stored as `d`. Values
/// stored as bf16, f16, i8, q8, q4 or ternary are computed in f32: a load widens
/// them exactly and a store converts with the rules of `Op::Cast`.
pub fn compute_dtype(d: DType) -> Option<DType> {
    match d {
        DType::F32 | DType::I32 | DType::Bool => Some(d),
        DType::BF16 | DType::F16 | DType::I8 => Some(DType::F32),
        DType::Q8 | DType::Q4 | DType::Ternary => Some(DType::F32),
    }
}

/// True if values of dtype `d` are stored in another type than they are
/// computed in, so that a store rounds them.
fn narrow(d: DType) -> bool {
    compute_dtype(d) != Some(d)
}

fn cdt(d: DType) -> DType {
    compute_dtype(d).expect("dtypes are checked before scheduling")
}

fn contiguous(shape: &[usize]) -> Vec<isize> {
    contiguous_strides(shape)
        .into_iter()
        .map(|s| s as isize)
        .collect()
}

/// A strided view of a buffer, in elements.
#[derive(Clone, Debug)]
struct View {
    buf: BufferId,
    offset: isize,
    shape: Vec<usize>,
    strides: Vec<isize>,
}

impl View {
    fn whole(buf: BufferId, shape: &[usize]) -> View {
        View {
            buf,
            offset: 0,
            shape: shape.to_vec(),
            strides: contiguous(shape),
        }
    }

    /// Row-major contiguous, ignoring strides of size-1 dims.
    fn is_contiguous(&self) -> bool {
        let c = contiguous(&self.shape);
        (0..self.shape.len()).all(|k| self.shape[k] == 1 || self.strides[k] == c[k])
    }

    /// The same elements in the same order as `shape`, if strides can say
    /// so: each run of dims that the reshape joins or splits must walk the
    /// buffer with one stride. The columns of a wider matrix with their
    /// leading dims folded into rows are such a view.
    fn reshaped(&self, shape: &[usize]) -> Option<View> {
        let old: Vec<(usize, isize)> = (self.shape.iter().copied())
            .zip(self.strides.iter().copied())
            .filter(|d| d.0 > 1)
            .collect();
        let mut strides = vec![1; shape.len()];
        let (mut o, mut n) = (0, 0);
        while o < old.len() {
            // The shortest runs of old and new dims from here on with
            // the same number of elements.
            let (o0, n0) = (o, n);
            let (mut olds, mut news) = (old[o].0, shape[n]);
            (o, n) = (o + 1, n + 1);
            while olds != news {
                if olds < news {
                    olds *= old[o].0;
                    o += 1;
                } else {
                    news *= shape[n];
                    n += 1;
                }
            }
            if (old[o0..o].windows(2)).any(|w| w[0].1 != w[1].1 * w[1].0 as isize) {
                return None;
            }
            strides[n - 1] = old[o - 1].1;
            for k in (n0..n - 1).rev() {
                strides[k] = strides[k + 1] * shape[k + 1] as isize;
            }
        }
        Some(View {
            buf: self.buf,
            offset: self.offset,
            shape: shape.to_vec(),
            strides,
        })
    }
}

/// The value of a node: a view of a buffer, a constant that is folded into
/// its consumers, an elementwise op that its only consumer computes in
/// its own loop, or matrices picked from a table that the matmuls reading
/// them read in place.
#[derive(Clone, Debug)]
enum Val {
    View(View),
    Const(f64),
    Fused(Rc<Fused>),
    Picked(Rc<Picked>),
}

/// A gather of the matrices of `table`, `[E, rows, cols]`, that `idx`
/// picks, read where it is the B of a matmul instead of being stored in
/// a buffer.
#[derive(Debug)]
struct Picked {
    table: View,
    idx: View,
}

/// An elementwise op over values of the same shape, or a pad, computed
/// where it is loaded instead of being stored in a buffer.
#[derive(Debug)]
struct Fused {
    op: EwOp,
    /// Each argument and its storage dtype.
    args: Vec<(Val, DType)>,
    /// Compute dtype of the result.
    out: DType,
    /// The node computed.
    id: NodeId,
}

impl Fused {
    /// The nodes computed, this one last. Each argument's come before it.
    fn nodes(&self) -> Vec<NodeId> {
        let (mut nodes, mut seen) = (Vec::new(), HashSet::from([self.id]));
        // The ops around the next node, each with its arguments still to do.
        let mut around = vec![(self, self.args.iter())];
        while let Some((f, args)) = around.last_mut() {
            match args.next() {
                Some((Val::Fused(a), _)) => {
                    if seen.insert(a.id) {
                        around.push((a, a.args.iter()));
                    }
                }
                Some(_) => {}
                None => {
                    nodes.push(f.id);
                    around.pop();
                }
            }
        }
        nodes
    }
}

#[derive(Clone, Debug)]
enum EwOp {
    Unary(UnaryOp),
    Binary(BinaryOp),
    Where,
    Cast,
    /// The argument inside the box from `start` to `end` and zeros around
    /// it. A kernel that reads a pad is cut into boxes that each lie inside
    /// or outside of it (see [`boxed`]), so it is never loaded as such.
    Pad {
        start: Vec<usize>,
        end: Vec<usize>,
    },
    /// The sum of the arguments in order: a reduction over a few elements.
    Sum,
    /// The argument in the causal window and `fill` elsewhere. The loops
    /// over the rows and columns of a mask are loops `row` and `row + 1`.
    Mask {
        row: usize,
        fill: f64,
        window: Option<usize>,
    },
    /// The gradient of a softmax. A pass before the one that loads it sums
    /// the products of its arguments over each row (see [`Lb::dots`]).
    SoftmaxBwd,
}

pub(crate) fn access(buf: BufferId, offset: isize, strides: Vec<isize>) -> Access {
    Access {
        buf,
        offset,
        strides,
        index: None,
    }
}

/// Builds a [`LoopNest`] pass by pass.
#[derive(Default)]
pub(crate) struct Lb {
    regs: Vec<DType>,
    passes: Vec<Pass>,
    /// The sum over the row that each [`EwOp::SoftmaxBwd`] subtracts.
    dots: Vec<(*const Fused, Reg)>,
}

impl Lb {
    pub(crate) fn pass(&mut self, inner: Vec<usize>) {
        self.passes.push(Pass {
            inner,
            ..Pass::default()
        });
    }

    pub(crate) fn cur(&mut self) -> &mut Pass {
        self.passes.last_mut().expect("a pass is open")
    }

    fn new_reg(&mut self, dt: DType) -> Reg {
        self.regs.push(dt);
        Reg(self.regs.len() as u32 - 1)
    }

    pub(crate) fn def(&mut self, dt: DType, inst: Inst) -> Reg {
        let r = self.new_reg(dt);
        self.cur().insts.push((r, inst));
        r
    }

    pub(crate) fn un(&mut self, u: UnaryOp, x: Reg) -> Reg {
        self.def(DType::F32, Inst::Unary(u, x))
    }

    pub(crate) fn bin(&mut self, b: BinaryOp, x: Reg, y: Reg) -> Reg {
        let dt = if b.is_comparison() {
            DType::Bool
        } else {
            DType::F32
        };
        self.def(dt, Inst::Binary(b, x, y))
    }

    pub(crate) fn reduce(&mut self, op: ReduceOp, value: Reg) -> Reg {
        self.reduction(op, value, false)
    }

    /// A sum with an f64 accumulator, for the long sums of softmax.
    fn wide_sum(&mut self, value: Reg) -> Reg {
        self.reduction(ReduceOp::Sum, value, true)
    }

    fn reduction(&mut self, op: ReduceOp, value: Reg, wide: bool) -> Reg {
        let acc = self.new_reg(DType::F32);
        self.cur().reductions.push(Reduction {
            acc,
            op,
            value,
            wide,
        });
        acc
    }

    pub(crate) fn store(&mut self, access: Access, value: Reg, accumulate: bool) {
        self.cur().stores.push(Store {
            access,
            value,
            accumulate,
            checked: false,
        });
    }

    /// Loads `v`, stored as `dtype`, with the loop strides chosen by
    /// `strides`. Constants become [`Inst::Const`] and a fused op loads its
    /// arguments with the same strides and computes its value. A fused op
    /// that `v` reads more than once is computed once.
    fn load(&mut self, v: &Val, dtype: DType, strides: impl Fn(&View) -> Vec<isize>) -> Reg {
        self.load_with(v, dtype, &strides, &mut HashMap::new())
    }

    /// As [`Lb::load`]. `done` holds the register of each fused op computed
    /// so far.
    fn load_with(
        &mut self,
        v: &Val,
        dtype: DType,
        strides: &dyn Fn(&View) -> Vec<isize>,
        done: &mut HashMap<*const Fused, Reg>,
    ) -> Reg {
        let ct = cdt(dtype);
        match v {
            Val::Const(c) => self.def(ct, Inst::Const(*c)),
            Val::View(w) => self.def(ct, Inst::Load(access(w.buf, w.offset, strides(w)))),
            Val::Fused(f) => {
                if let Some(&r) = done.get(&Rc::as_ptr(f)) {
                    return r;
                }
                if let EwOp::Mask { row, fill, window } = f.op {
                    let (x, d) = &f.args[0];
                    let r = self.masked(row, fill, window, f.out, |lb| {
                        lb.load_with(x, *d, strides, done)
                    });
                    done.insert(Rc::as_ptr(f), r);
                    return r;
                }
                let args: Vec<Reg> = f
                    .args
                    .iter()
                    .map(|(a, d)| self.load_with(a, *d, strides, done))
                    .collect();
                let r = match f.op {
                    EwOp::Unary(u) => self.un(u, args[0]),
                    EwOp::Binary(b) => self.bin(b, args[0], args[1]),
                    EwOp::Where => self.def(f.out, Inst::Select(args[0], args[1], args[2])),
                    EwOp::Cast if self.regs[args[0].index()] == f.out => args[0],
                    EwOp::Cast => self.def(f.out, Inst::Cast(args[0])),
                    EwOp::Pad { .. } => unreachable!("pads are cut into boxes before loading"),
                    EwOp::Mask { .. } => unreachable!("masks are loaded above"),
                    EwOp::Sum => {
                        let zero = self.def(f.out, Inst::Const(0.0));
                        args.iter()
                            .fold(zero, |s, &x| self.bin(BinaryOp::Add, s, x))
                    }
                    EwOp::SoftmaxBwd => {
                        let dot = self.dots.iter().find(|d| d.0 == Rc::as_ptr(f));
                        let &(_, dot) = dot.expect("a pass before this one sums the row");
                        let t = self.bin(BinaryOp::Sub, args[1], dot);
                        self.bin(BinaryOp::Mul, args[0], t)
                    }
                };
                done.insert(Rc::as_ptr(f), r);
                r
            }
            Val::Picked(_) => unreachable!("{PICKED_READERS}"),
        }
    }

    /// Loads `v` in a loop whose indices are the dims of `v`.
    fn load_same(&mut self, v: &Val, dtype: DType) -> Reg {
        self.load(v, dtype, |w| w.strides.clone())
    }

    /// The value of `x` in the causal window of loops `row` and `row + 1`
    /// and `fill` elsewhere.
    fn masked(
        &mut self,
        row: usize,
        fill: f64,
        window: Option<usize>,
        out: DType,
        x: impl FnOnce(&mut Lb) -> Reg,
    ) -> Reg {
        let i = self.def(DType::I32, Inst::Index(row));
        let j = self.def(DType::I32, Inst::Index(row + 1));
        let keep = self.bin(BinaryOp::Le, j, i);
        let mut v = x(self);
        let f = self.def(out, Inst::Const(fill));
        if let Some(w) = window {
            let d = self.def(DType::I32, Inst::Binary(BinaryOp::Sub, i, j));
            let w = self.def(DType::I32, Inst::Const(w as f64));
            let near = self.bin(BinaryOp::Lt, d, w);
            v = self.def(out, Inst::Select(near, v, f));
        }
        self.def(out, Inst::Select(keep, v, f))
    }

    /// The element `s` of the state of a scan times the decay `d`, or 0 if
    /// that is below [`TINY`] or at the first iteration of the loop `time`.
    fn decayed(&mut self, s: Access, d: Reg, time: usize) -> Reg {
        let s = self.def(DType::F32, Inst::Load(s));
        let s = self.bin(BinaryOp::Mul, s, d);
        let t = self.def(DType::I32, Inst::Index(time));
        let first = self.def(DType::I32, Inst::Const(0.0));
        let first = self.bin(BinaryOp::Eq, t, first);
        let zero = self.def(DType::F32, Inst::Const(0.0));
        let s = self.no_tiny(s);
        self.def(DType::F32, Inst::Select(first, zero, s))
    }

    /// `x`, or 0 where it is closer to 0 than [`TINY`].
    fn no_tiny(&mut self, x: Reg) -> Reg {
        let zero = self.def(DType::F32, Inst::Const(0.0));
        let size = self.un(UnaryOp::Abs, x);
        let least = self.def(DType::F32, Inst::Const(TINY as f64));
        let tiny = self.bin(BinaryOp::Lt, size, least);
        self.def(DType::F32, Inst::Select(tiny, zero, x))
    }

    /// Calls `f` on the access of every load and store.
    fn accesses(&mut self, mut f: impl FnMut(&mut Access)) {
        for pass in &mut self.passes {
            for (_, inst) in &mut pass.insts {
                if let Inst::Load(a) = inst {
                    f(a);
                }
            }
            pass.stores.iter_mut().for_each(|s| f(&mut s.access));
        }
    }

    pub(crate) fn finish(self, outer: Vec<usize>, parallel: bool) -> LoopNest {
        LoopNest {
            outer,
            parallel,
            ordered: 0,
            regs: self.regs,
            passes: self.passes,
        }
    }
}

/// The passes of one step of [`Sched::decay`], whose loops are the axes
/// `outer` of the result of type `ty`, the last of them time.
fn scan_rows(
    outer: &[usize],
    args: &[Val],
    solve: bool,
    state: &View,
    out: BufferId,
    ty: &TensorType,
) -> Lb {
    let (dt, time) = (ty.dtype, ty.rank() - 2);
    let [k, v] = state.shape[outer.len() - 1..] else {
        unreachable!("the state of a step is a matrix")
    };
    // Accesses with the strides `s` over the outer loops and `inner`
    // over those of the pass.
    let strides = |s: &[isize], inner: &[isize]| -> Vec<isize> {
        let outer = outer.iter().map(|&a| s[a]);
        outer.chain(inner.iter().copied()).collect()
    };
    let at = [&state.strides[..outer.len() - 1], &[0, v as isize, 1]].concat();
    let state = || access(state.buf, 0, at.clone());
    let os = contiguous(&ty.shape);
    let y = |inner: &[isize]| access(out, 0, strides(&os, inner));
    let [a, b, x, g] = args else {
        unreachable!("a decay op has 4 args")
    };
    let column = |w: &View| strides(&w.strides, &[w.strides[time + 1], 0]);

    let mut lb = Lb::default();
    // A reduction over one iteration hands the decay to later passes.
    lb.pass(vec![]);
    let g = lb.load(g, dt, |w| strides(&w.strides, &[]));
    let d = lb.un(UnaryOp::Exp, g);
    let d = lb.no_tiny(d);
    let d = lb.reduce(ReduceOp::Sum, d);

    lb.pass(vec![v]);
    let zero = lb.def(DType::F32, Inst::Const(0.0));
    lb.store(y(&[1]), zero, false);

    lb.pass(vec![k, v]);
    let mut s = lb.decayed(state(), d, outer.len() - 1);
    if !solve {
        let x = lb.load(x, dt, |w| strides(&w.strides, &[0, w.strides[time + 1]]));
        let b = lb.load(b, dt, column);
        let bx = lb.bin(BinaryOp::Mul, b, x);
        s = lb.bin(BinaryOp::Add, s, bx);
    }
    lb.store(state(), s, false);
    let a = lb.load(a, dt, column);
    let read = lb.bin(BinaryOp::Mul, a, s);
    lb.store(y(&[0, 1]), read, true);

    if solve {
        lb.pass(vec![v]);
        let x = lb.load(x, dt, |w| strides(&w.strides, &[w.strides[time + 1]]));
        let read = lb.def(DType::F32, Inst::Load(y(&[1])));
        let e = lb.bin(BinaryOp::Sub, x, read);
        lb.store(y(&[1]), e, false);

        lb.pass(vec![k, v]);
        let b = lb.load(b, dt, column);
        let e = lb.def(DType::F32, Inst::Load(y(&[0, 1])));
        let be = lb.bin(BinaryOp::Mul, b, e);
        lb.store(state(), be, true);
    }
    lb
}

/// As [`scan_rows`] for one column: the axis of the columns is
/// one of the `outer` axes too. It adds the same values in the same
/// order.
fn scan_column(
    outer: &[usize],
    args: &[Val],
    solve: bool,
    state: &View,
    out: BufferId,
    ty: &TensorType,
) -> Lb {
    let (dt, time) = (ty.dtype, ty.rank() - 2);
    let k = state.shape[outer.len() - 1];
    let at = [&state.strides[..outer.len() - 1], &[0, 1]].concat();
    let state = || access(state.buf, 0, at.clone());
    let [a, b, x, g] = args else {
        unreachable!("a decay op has 4 args")
    };
    // `a` and `b` have the rows of the state where `x` has its columns.
    let of_row = |w: &View| -> Vec<isize> {
        let outer = outer
            .iter()
            .map(|&a| if a > time { 0 } else { w.strides[a] });
        outer.chain([w.strides[time + 1]]).collect()
    };
    let of_step = |w: &View| -> Vec<isize> { outer.iter().map(|&a| w.strides[a]).collect() };
    let y = access(out, 0, of_step(&View::whole(out, &ty.shape)));

    let mut lb = Lb::default();
    // Reductions over one iteration hand values to later passes.
    lb.pass(vec![]);
    let g = lb.load(g, dt, |w| {
        let stride = |&a: &usize| if a > time { 0 } else { w.strides[a] };
        outer.iter().map(stride).collect()
    });
    let d = lb.un(UnaryOp::Exp, g);
    let d = lb.no_tiny(d);
    let d = lb.reduce(ReduceOp::Sum, d);
    let kept = (!solve).then(|| {
        let x = lb.load(x, dt, of_step);
        lb.reduce(ReduceOp::Sum, x)
    });

    lb.pass(vec![k]);
    let mut s = lb.decayed(state(), d, outer.len() - 1);
    if let Some(x) = kept {
        let b = lb.load(b, dt, of_row);
        let bx = lb.bin(BinaryOp::Mul, b, x);
        s = lb.bin(BinaryOp::Add, s, bx);
    }
    lb.store(state(), s, false);
    let a = lb.load(a, dt, of_row);
    let read = lb.bin(BinaryOp::Mul, a, s);
    let read = lb.reduce(ReduceOp::Sum, read);

    lb.pass(vec![]);
    if !solve {
        lb.store(y, read, false);
        return lb;
    }
    // Not through a reduction, whose sum from 0 makes a -0 a 0.
    let x = lb.load(x, dt, of_step);
    let e = lb.bin(BinaryOp::Sub, x, read);
    lb.store(y, e, false);
    let e = lb.reduce(ReduceOp::Sum, e);

    lb.pass(vec![k]);
    let b = lb.load(b, dt, of_row);
    let be = lb.bin(BinaryOp::Mul, b, e);
    lb.store(state(), be, true);
    lb
}

/// True if the dim of `x` with the smallest stride is kept by a reduction
/// over `axes`, so that a loop over the reduced axes inside the kept ones
/// would stride through memory. A value of elementwise ops fused into the
/// reduction, as the gradient of a norm's weight is, does so if one of the
/// values it loads does. Among these loads one that lies along only the
/// kept or only the reduced axes, as the mean of each row does, is read in
/// order either way and has no say. If all loads are like that, the last
/// axis of the shape decides.
fn walks_kept(x: &Val, shape: &[usize], axes: &[usize]) -> bool {
    let kept = |w: &View| {
        (0..shape.len())
            .filter(|&k| shape[k] > 1 && w.strides[k] != 0)
            .min_by_key(|&k| w.strides[k].abs())
            .is_some_and(|k| !axes.contains(&k))
    };
    match x {
        Val::View(w) => kept(w),
        Val::Fused(_) if elementwise(x, &mut HashSet::new()) => {
            let mut views = Vec::new();
            loads(x, &mut views, &mut HashSet::new());
            let moves = |w: &View, k: usize| shape[k] > 1 && w.strides[k] != 0;
            let both = |w: &&View| {
                let along =
                    |reduced| (0..shape.len()).any(|k| axes.contains(&k) == reduced && moves(w, k));
                along(true) && along(false)
            };
            views.retain(both);
            if views.is_empty() {
                let last = (0..shape.len()).rfind(|&k| shape[k] > 1);
                return last.is_some_and(|k| !axes.contains(&k));
            }
            views.into_iter().any(kept)
        }
        _ => false,
    }
}

/// The views that the elementwise value `x` loads. `seen` holds the fused
/// ops already visited.
fn loads<'a>(x: &'a Val, out: &mut Vec<&'a View>, seen: &mut HashSet<*const Fused>) {
    match x {
        Val::View(w) => out.push(w),
        Val::Fused(f) => {
            if seen.insert(Rc::as_ptr(f)) {
                (f.args.iter()).for_each(|(a, _)| loads(a, out, seen));
            }
        }
        Val::Const(_) | Val::Picked(_) => {}
    }
}

/// True if `x` is a view, a constant or elementwise ops on such values,
/// whose loads follow the loops of a kernel in any order. `seen` holds the
/// fused ops already visited.
fn elementwise(x: &Val, seen: &mut HashSet<*const Fused>) -> bool {
    match x {
        Val::View(_) | Val::Const(_) => true,
        Val::Fused(f) => {
            // One that is not elementwise ends the walk.
            !seen.insert(Rc::as_ptr(f))
                || matches!(
                    f.op,
                    EwOp::Unary(_) | EwOp::Binary(_) | EwOp::Where | EwOp::Cast
                ) && f.args.iter().all(|(a, _)| elementwise(a, seen))
        }
        Val::Picked(_) => false,
    }
}

/// Splits `shape` into the outer (parallel) loop and the inner loops of an
/// elementwise kernel: the first dim is outer.
fn ew_split(shape: &[usize]) -> (Vec<usize>, Vec<usize>) {
    match shape.split_first() {
        Some((&d, rest)) => (vec![d], rest.to_vec()),
        None => (vec![], vec![]),
    }
}

/// Where a kernel comes from: the origin and nodes it is reported under.
#[derive(Clone)]
struct Src {
    origin: Origin,
    nodes: Vec<NodeId>,
}

/// The kind of machine a program is scheduled for, where that changes how
/// kernels are written. The results are the same bits either way, apart
/// from the sums and scaled products that the GEMMs of [`Target::Cuda`]
/// compute (see [`sums`] and [`scales`]).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum Target {
    /// Loops that read memory in order, run by a few threads that each
    /// take whole outer iterations.
    #[default]
    Cpu,
    /// Many threads, which need outer iterations that do not write the same
    /// memory. Sums over leading axes become reductions, scatter_add loops
    /// over every output axis but the indexed one, and pad over every axis
    /// it copies whole. Convolutions are loops instead of a [`Conv`]. Masks,
    /// the gradients of softmaxes and short sums are computed where they are
    /// read (see [`fusable`]) and copies that another kernel can stand in for
    /// are dropped, which keeps every bit.
    Gpu,
    /// As [`Target::Gpu`], for cuBLAS. A GEMM also adds its products to a
    /// sum of matmuls and multiplies them by a constant of its operands.
    /// A LoRA step on a T4 took 182 ms that way against 190 ms. Metal
    /// keeps the GEMMs of [`Target::Gpu`]: its step was not timed with
    /// them, and its tensor matmul for q8 and q4 weights takes neither a sum
    /// nor a factor.
    Cuda,
    /// As [`Target::Cuda`], for a training step whose GEMMs of at least
    /// `least` products read both operands in f16. The kernels that make
    /// the operands store them so and every GEMM that reads one shares it
    /// (see `half.rs`). Sums, params, optimizer states and gradients stay
    /// in f32.
    CudaF16 { least: usize },
    /// As [`Target::Gpu`], with attention that has a mask of its own fused
    /// into kernels that store no scores (see [`crate::Masked`]), in a
    /// training step and in a forward pass alone. The queries, keys and values stay in f32.
    /// [`Target::Gpu`] leaves that attention dense, so Vulkan keeps its
    /// plans.
    Metal,
    /// One slow core with little memory, such as a microcontroller. Its
    /// kernels are those of [`Target::Gpu`]: loops that add in registers and
    /// compute masks where they are read. A convolution reads its input
    /// through any view, also as i8, so nothing is copied for it.
    Chip,
}

impl Target {
    /// True for a target with many threads and for [`Target::Chip`], whose
    /// kernels are written the same way: any but [`Target::Cpu`].
    pub fn gpu(self) -> bool {
        self != Target::Cpu
    }

    /// What every place in the memory of a step is a multiple of, in bytes.
    pub fn align(self) -> u64 {
        match self {
            Target::Chip => 4,
            _ => crate::ALIGN,
        }
    }

    /// True for an NVIDIA GPU, with matmuls in f32 or in f16.
    pub fn cuda(self) -> bool {
        matches!(self, Target::Cuda | Target::CudaF16 { .. })
    }
}

/// The buffers of a join (see [`joins`]), each made by the first kernel
/// that reads or writes it.
#[derive(Copy, Clone, Default)]
struct Joined {
    /// The matrices, one below the other.
    matrices: Option<BufferId>,
    /// The products `x @ a.T`, side by side.
    down: Option<BufferId>,
    /// The gradients of those products, side by side.
    grads: Option<BufferId>,
    /// The gradients of the matrices, one below the other.
    weight: Option<BufferId>,
}

struct Sched<'g> {
    g: &'g Graph,
    target: Target,
    p: KernelProgram,
    vals: Vec<Val>,
    /// Whether each node is fused into its only consumer.
    fuse: Vec<bool>,
    /// What [`picked`] finds for each node.
    picked: Vec<bool>,
    /// What [`filled`] finds for each node.
    filled: Vec<Option<NodeId>>,
    /// What [`puts_in_place`] finds for each node.
    in_place: Vec<bool>,
    /// What [`joins`] finds, for [`Target::Cuda`].
    joins: Joins,
    /// What [`Joins::passed`] finds for each node.
    passed: Vec<Option<NodeId>>,
    /// The buffers of each join that are made so far.
    joined: Vec<Joined>,
    /// What [`sums`] finds for each node, for [`Target::Cuda`].
    sums: Vec<Option<Sum>>,
    /// Whether each node is the product of a sum, or that times its scale.
    summed: Vec<bool>,
    /// What [`scales`] finds for each node, for [`Target::Cuda`].
    scales: Vec<Option<Scaled>>,
    /// What [`factors`] finds for each node.
    factors: Vec<f32>,
    /// What [`losses`] finds for each node, for a target with CUDA.
    losses: Vec<Option<NodeId>>,
    /// The values that a step for CUDA may store in f16 after all its kernels
    /// are made (see [`share`]).
    half: HashSet<usize>,
    /// Whether this is a step for CUDA that multiplies by frozen weights in
    /// f16. Its GEMMs read values in f16 where they lie (see [`read_halves`])
    /// and it fails if a value of its forward pass is too large for f16.
    lora: bool,
    /// The buffer with the row maxima and sums of exps that each of
    /// `losses` leaves for its gradient.
    row_sums: HashMap<NodeId, BufferId>,
    /// Uses of each node, as [`Graph::use_counts`] counts them.
    uses: Vec<usize>,
    /// The number of buffers before each node was scheduled, so node `i`
    /// made buffers `made[i]..made[i + 1]`.
    made: Vec<u32>,
    /// Buffer of each root param.
    param_buf: Vec<Option<BufferId>>,
    state_buf: Vec<BufferId>,
}

/// Lowers a validated graph to a kernel program with one kernel per
/// computing op, apart from fused elementwise ops. Fails if the graph uses a storage dtype the backend does not
/// support yet: bf16, f16 or i8 anywhere but in casts and views, and as
/// the type of a declaration other than an i8 state or a bf16 param that
/// no update writes.
pub fn schedule(g: &Graph) -> Result<KernelProgram, SchedError> {
    schedule_for(g, Target::Cpu)
}

/// As [`schedule`], with kernels written for `target`.
pub fn schedule_for(g: &Graph, target: Target) -> Result<KernelProgram, SchedError> {
    let mut p = in_one(g, target)?;
    if let Target::CudaF16 { least } = target {
        fuse_masked(&mut p, true);
        halve(&mut p, least);
    }
    if target == Target::Metal {
        fuse_masked(&mut p, false);
    }
    p.check_size().map_err(SchedError)?;
    Ok(p)
}

/// The program before its large matmuls share operands in f16.
fn in_one(g: &Graph, target: Target) -> Result<KernelProgram, SchedError> {
    let target = if target.cuda() {
        Target::Cuda
    } else if target == Target::Metal {
        Target::Gpu
    } else {
        target
    };
    check_dtypes(g, target)?;
    if target == Target::Gpu && g.nodes.iter().any(|n| matches!(n.op, Op::Conv2d { .. })) {
        // Its kernels are plain loops, but no one has run them on Metal or Vulkan.
        return Err(SchedError(
            "`conv2d` does not run on Metal and Vulkan yet: use `--backend c`".into(),
        ));
    }
    let Gemms {
        joins,
        passed,
        sums,
        scales,
    } = Gemms::of(g, target);
    let backward = g.nodes.iter().any(|n| n.origin.phase == Phase::Backward);
    // Only CUDA needs them, for two passes.
    let numbers = target.cuda().then(|| numbers(g));
    let mut s = Sched {
        g,
        target,
        p: KernelProgram::default(),
        vals: Vec::with_capacity(g.nodes.len()),
        fuse: fusable(g, &sums, &scales, &passed, target),
        joined: vec![Joined::default(); joins.joins.len()],
        joins,
        passed,
        summed: summed(&sums),
        factors: factors(g, &scales),
        sums,
        scales,
        picked: picked(g),
        filled: filled(g),
        in_place: puts_in_place(g),
        losses: match &numbers {
            Some(numbers) => losses(g, numbers),
            None => vec![None; g.nodes.len()],
        },
        half: match target.cuda() && backward {
            true => may_be_f16(g).collect(),
            false => HashSet::new(),
        },
        lora: target.cuda() && backward && by_frozen(g).next().is_some(),
        row_sums: HashMap::new(),
        uses: g.use_counts(),
        made: Vec::with_capacity(g.nodes.len() + 1),
        param_buf: Vec::new(),
        state_buf: Vec::new(),
    };
    s.declare();
    let own = cfg!(debug_assertions).then(|| own_buffers(g, target));
    for (i, n) in g.nodes.iter().enumerate() {
        s.made.push(s.p.buffers.len() as u32);
        let v = s.node(NodeId(i as u32), n);
        if let Some(own) = &own
            && own[i]
        {
            let b = s.whole_temp(&v, n.ty.dtype);
            assert!(
                b.is_some_and(|b| b.0 >= s.made[i]),
                "n{i} has no buffer of its own"
            );
        }
        s.vals.push(v);
    }
    s.outputs();
    s.updates();
    if target.gpu() {
        drop_copies(&mut s.p);
    }
    s.p.check_size().map_err(SchedError)?;
    if let Some(numbers) = numbers {
        share(&mut s.p, g, numbers);
    }
    if s.lora {
        read_halves(&mut s.p);
        store_halves(&mut s.p);
    }
    Ok(s.p)
}

/// Most elements of a sum that [`fusable`] computes where it is read. As
/// many are added by one thread per sum in a kernel of their own.
const SHORT_SUM: usize = 8;

const PICKED_READERS: &str = "picked matrices are read only by matmuls, as B";

const FUSED_READERS: &str = "fused values are read only by elementwise ops, reductions, \
     softmaxes, masks, dropouts, concats and pads";

/// Elementwise nodes whose every use ends up in one kernel, and that are
/// neither outputs nor updates: each reader is an elementwise op, a
/// reduction, a softmax, a causal mask, a dropout, a concat or a pad, and
/// is that kernel's node or is itself fused into it. The kernel computes
/// them where it reads them, once per element in each of its loops that
/// do, so they get no kernel and no buffer. A softmax reads its input in
/// two loops. Each element is computed by the same ops in the same order
/// as before. A bf16, f16 or i8 value is never fused: storing it is what
/// rounds it. The nodes of `sums` and `scales` are no such readers: GEMMs
/// compute them. Nor are the adds of `passed`, which are one of their
/// operands as it is stored.
///
/// Pads are fused the same way into the kernel of an elementwise op. Such
/// an op adds the gradients of the slices of a value, as of the two halves
/// that RoPE turns. Its kernel has a pass for each box in which every pad
/// it reads is its argument or zeros. Each element gets the same ops on
/// the same values as before, zeros included. The kernel of an update
/// keeps its pads: only a kernel with one pass over the whole update can
/// write it in place.
///
/// A GPU ([`Target::gpu`]) fuses three more ops, of which the attention of a
/// training step stores the values only to read them once. A causal mask is
/// computed in the softmax or the elementwise kernel that reads it. The
/// gradient of a softmax is computed in the elementwise kernel that reads
/// it, which gets a pass before that sums over each row. Neither goes into
/// a kernel with pads, whose passes do not cover whole rows. And a sum over
/// at most [`SHORT_SUM`] stored elements, such as that of the gradients of
/// a key head over its query heads, is added up where an elementwise kernel
/// reads it. Each sum adds the same values in the same order.
fn fusable(
    g: &Graph,
    sums: &[Option<Sum>],
    scales: &[Option<Scaled>],
    passed: &[Option<NodeId>],
    target: Target,
) -> Vec<bool> {
    let gpu = target.gpu();
    let ew = |i: usize| {
        let op = &g.nodes[i].op;
        matches!(op, Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast)
            && sums[i].is_none()
            && scales[i].is_none()
            && passed[i].is_none()
    };
    let n = g.nodes.len();
    let mut kept = vec![false; n];
    for o in &g.outputs {
        kept[o.node.index()] = true;
    }
    let mut update = vec![false; n];
    for u in &g.updates {
        kept[u.value.index()] = true;
        update[u.value.index()] = true;
    }
    // The node whose kernel computes each fused node, found for a node's
    // readers before the node itself. `Some(None)` is a node without
    // readers, and `None` one whose readers disagree or cannot fuse it.
    let mut sink: Vec<Option<Option<usize>>> = vec![Some(None); n];
    let mut fuse = vec![false; n];
    // The kernels that pads are fused into, and those that ops over whole
    // rows are.
    let (mut padded, mut by_row) = (vec![false; n], vec![false; n]);
    // A sum over a few elements that its argument is stored for anyway.
    let short = |i: usize| {
        let node = &g.nodes[i];
        let Op::Reduce { op, axes, .. } = &node.op else {
            return false;
        };
        let x = node.args[0].index();
        let computed = matches!(
            g.nodes[x].op,
            Op::Pad { .. } | Op::CausalMask { .. } | Op::SoftmaxBwd | Op::Reduce { .. }
        );
        *op == ReduceOp::Sum
            && g.nodes[x].ty.dtype == DType::F32
            && !ew(x)
            && !computed
            && axes
                .iter()
                .map(|&a| g.nodes[x].ty.shape[a])
                .product::<usize>()
                <= SHORT_SUM
    };
    for (i, node) in g.nodes.iter().enumerate().rev() {
        fuse[i] = !kept[i]
            && !narrow(node.ty.dtype)
            && match (&node.op, sink[i].flatten()) {
                (_, None) => false,
                // A pad without axes is its argument and cuts no loop into
                // boxes, so it is copied as any other pad.
                (Op::Pad { .. }, Some(s)) => {
                    ew(s) && !update[s] && !by_row[s] && node.ty.rank() > 0
                }
                (Op::CausalMask { .. }, Some(s)) => {
                    gpu && !padded[s] && (ew(s) || g.nodes[s].op == Op::Softmax)
                }
                (Op::SoftmaxBwd, Some(s)) => {
                    let mask = matches!(g.nodes[s].op, Op::CausalMask { .. });
                    gpu && !padded[s] && !update[s] && (ew(s) || mask)
                }
                (Op::Reduce { .. }, Some(s)) => gpu && ew(s) && short(i),
                // A view of such a sum with other dims of size 1.
                (Op::Reshape, Some(s)) => {
                    let x = node.args[0].index();
                    let dims = |i: usize| g.nodes[i].ty.shape.iter().filter(|d| **d != 1);
                    gpu && ew(s) && short(x) && dims(i).eq(dims(x))
                }
                _ => ew(i),
            };
        if let (true, Some(s)) = (fuse[i], sink[i].flatten()) {
            padded[s] |= matches!(node.op, Op::Pad { .. });
            by_row[s] |= matches!(node.op, Op::CausalMask { .. } | Op::SoftmaxBwd);
        }
        let reads = match node.op {
            Op::Reshape => fuse[i],
            Op::Reduce { .. } => !fuse[i],
            _ => {
                reads_fused(&node.op)
                    && sums[i].is_none()
                    && scales[i].is_none()
                    && passed[i].is_none()
            }
        };
        let to = match (reads, fuse[i]) {
            (false, _) => None,
            (true, true) => sink[i].flatten(),
            (true, false) => Some(i),
        };
        for a in &node.args {
            let a = a.index();
            sink[a] = match (sink[a], to) {
                (Some(None), Some(to)) => Some(Some(to)),
                (Some(Some(s)), Some(to)) if s == to => sink[a],
                _ => None,
            };
        }
    }
    fuse
}

/// Ops whose kernel computes the elementwise ops fused into their operands.
/// A reduction that [`fusable`] itself fuses has no such operand.
fn reads_fused(op: &Op) -> bool {
    matches!(
        op,
        Op::Unary(_)
            | Op::Binary(_)
            | Op::Where
            | Op::Cast
            | Op::Reduce { .. }
            | Op::Softmax
            | Op::CausalMask { .. }
            | Op::Dropout { .. }
            | Op::Concat { .. }
            | Op::Pad { .. }
    )
}

/// The nodes for which, on every target, an elementwise op that only they
/// read gets no kernel and no buffer (see [`fusable`]).
pub fn fusing_readers(g: &Graph) -> Vec<bool> {
    let of = Gemms::of(g, Target::Cuda);
    let stored =
        |i: usize| of.sums[i].is_some() || of.scales[i].is_some() || of.passed[i].is_some();
    (g.nodes.iter().enumerate())
        .map(|(i, n)| reads_fused(&n.op) && !stored(i))
        .collect()
}

/// Gathers of matrices from a table, `table[idx]` with `table` of shape
/// `[E, rows, cols]`, that every reader reads as the B of a matmul, and
/// that are neither outputs nor updates. Each batch of such a matmul has
/// its own index, so its GEMM reads the matrix that the index picks from
/// the table where it is, and the gather gets no kernel and no buffer. A
/// mixture-of-experts layer reads the weights of the experts it chose
/// that way, without copying them.
fn picked(g: &Graph) -> Vec<bool> {
    let mut ok: Vec<bool> = (g.nodes.iter())
        .map(|n| {
            matches!(n.op, Op::Gather { axis: 0 })
                && g.ty(n.args[0]).rank() == 3
                && g.ty(n.args[1]).rank() >= 1
        })
        .collect();
    let mut read = vec![false; g.nodes.len()];
    for n in &g.nodes {
        for (k, a) in n.args.iter().enumerate() {
            let as_b = matches!(n.op, Op::MatMul { .. }) && k == 1 && n.args[0] != *a;
            ok[a.index()] &= as_b;
            read[a.index()] = true;
        }
    }
    for kept in (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value)) {
        ok[kept.index()] = false;
    }
    ok.iter().zip(read).map(|(&ok, read)| ok && read).collect()
}

/// The node `p`, an i32 of one element, and the masked value if node `n`
/// is `where(iota <= broadcast(p), x, fill)` over the last axis, where the
/// iota may be a broadcast of a smaller one: the mask of attention over a
/// KV cache filled up to position `p`, which keeps only the first `p + 1`
/// elements of `x` along that axis. Also gives `fill`.
fn cache_mask(g: &Graph, n: NodeId) -> Option<(NodeId, NodeId, NodeId)> {
    let node = g.node(n);
    let (Op::Where, &[c, x, fill]) = (&node.op, &node.args[..]) else {
        return None;
    };
    let c = g.node(c);
    let (Op::Binary(BinaryOp::Le), &[i, b]) = (&c.op, &c.args[..]) else {
        return None;
    };
    let last = node.ty.rank().checked_sub(1)?;
    if !counts_along(g, i, last) || g.node(b).op != Op::Broadcast {
        return None;
    }
    let p = g.node(b).args[0];
    let pty = g.ty(p);
    (pty.dtype == DType::I32 && pty.elems() == 1).then_some((p, x, fill))
}

/// Whether each element of node `i` holds its index along `axis`, its
/// last: `i` is an iota along it, or a broadcast of an iota along its own
/// last axis of the same size.
fn counts_along(g: &Graph, i: NodeId, axis: usize) -> bool {
    let node = g.node(i);
    let i = match node.op {
        Op::Broadcast => node.args[0],
        _ => i,
    };
    let ty = g.ty(i);
    let Some(last) = ty.rank().checked_sub(1) else {
        return false;
    };
    g.node(i).op == (Op::Iota { axis: last }) && ty.shape.last() == node.ty.shape.get(axis)
}

/// The node `p` if node `n` is a softmax of a [`cache_mask`] that fills
/// with -inf, so that its elements past `p` along the last axis are zeros.
fn masked_softmax(g: &Graph, n: NodeId) -> Option<NodeId> {
    let node = g.node(n);
    if node.op != Op::Softmax {
        return None;
    }
    let (p, _, fill) = cache_mask(g, node.args[0])?;
    (g.node(fill).op == Op::Const(f64::NEG_INFINITY)).then_some(p)
}

/// For each node, the node `p` of a [`cache_mask`] if only the first
/// `p + 1` elements of the node along its last axis reach any result:
/// each of its readers is such a mask that masks it, or an elementwise op
/// of which the same holds. Elementwise ops read values of their own shape.
fn filled(g: &Graph) -> Vec<Option<NodeId>> {
    #[derive(Copy, Clone, PartialEq)]
    enum Need {
        Unread,
        Upto(NodeId),
        All,
    }
    let mut need = vec![Need::Unread; g.nodes.len()];
    for o in &g.outputs {
        need[o.node.index()] = Need::All;
    }
    for u in &g.updates {
        need[u.value.index()] = Need::All;
    }
    for (i, node) in g.nodes.iter().enumerate().rev() {
        let mask = cache_mask(g, NodeId(i as u32));
        let ew = matches!(node.op, Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast);
        for (k, a) in node.args.iter().enumerate() {
            let n = match mask {
                Some((p, _, _)) if k == 1 => Need::Upto(p),
                _ if ew => need[i],
                _ => Need::All,
            };
            let a = &mut need[a.index()];
            *a = match (*a, n) {
                (Need::Unread, n) | (n, Need::Unread) => n,
                (x, y) if x == y => x,
                _ => Need::All,
            };
        }
    }
    need.iter()
        .map(|n| match n {
            Need::Upto(p) => Some(*p),
            _ => None,
        })
        .collect()
}

/// Whether each node is a matmul whose GEMM has neither limits nor picked
/// matrices.
pub(crate) fn plain(g: &Graph) -> Vec<bool> {
    let picked = picked(g);
    let filled = filled(g);
    let plain = |(i, node): (usize, &Node)| {
        let Op::MatMul { ta, .. } = node.op else {
            return false;
        };
        !picked[node.args[1].index()]
            && filled[i].is_none()
            && (ta || masked_softmax(g, node.args[0]).is_none())
    };
    g.nodes.iter().enumerate().map(plain).collect()
}

/// An add that a GEMM computes for [`Target::Cuda`]: `acc + scale * product`, where
/// `product` is a matmul and `scaled` its product with the constant
/// `scale`, if the add reads that.
#[derive(Copy, Clone, PartialEq, Debug)]
struct Sum {
    acc: NodeId,
    product: NodeId,
    scaled: Option<NodeId>,
    scale: f32,
}

/// The value of node `n` if it is a constant or a view of one.
fn constant(g: &Graph, n: NodeId) -> Option<f64> {
    let node = g.node(n);
    match node.op {
        Op::Const(c) => Some(c),
        Op::Reshape | Op::Broadcast => constant(g, node.args[0]),
        _ => None,
    }
}

/// For each node, the [`Sum`] it is if it adds a matmul, or a matmul times
/// a constant, to a value that a GEMM stored: another matmul or such an
/// add. Nothing else reads the two operands. The GEMM of the matmul then
/// adds its products to that value where it lies, so the product gets no
/// buffer and the add no kernel. A LoRA layer adds its low-rank product
/// to the product with the frozen weights that way, and the gradient of a
/// value that several matmuls read is summed that way.
///
/// A GEMM adds each product to the sum, where the add rounds the whole
/// product first, so the last bits differ. Only [`Target::Cuda`], whose
/// GEMMs round in their own way already, is scheduled so.
///
/// Of the matmuls of `joins` only the last product `dy @ a` of a join has
/// a GEMM that stores what a sum can add or add to. An add of `passed` is
/// no sum: it is its operand, to which a later sum adds if nothing else
/// reads it.
fn sums(g: &Graph, plain: &[bool], joins: &Joins, passed: &[Option<NodeId>]) -> Vec<Option<Sum>> {
    let uses = g.use_counts();
    let once = |n: NodeId| uses[n.index()] == 1;
    let plain = |n: NodeId| plain[n.index()] && !joins.shared(n);
    // The value that `n` is, through the adds of `passed`, if only they
    // read it on the way.
    let stored = |mut n: NodeId| {
        while let Some(other) = passed[n.index()] {
            if !once(other) {
                return None;
            }
            n = other;
        }
        Some(n)
    };
    let product = |n: NodeId| -> Option<(NodeId, Option<NodeId>, f32)> {
        let node = g.node(n);
        if plain(n) {
            return Some((n, None, 1.0));
        }
        let (Op::Binary(BinaryOp::Mul), &[x, y]) = (&node.op, &node.args[..]) else {
            return None;
        };
        [(x, y), (y, x)].into_iter().find_map(|(m, c)| {
            let c = constant(g, c)?;
            let exact = c.is_finite() && c as f32 as f64 == c;
            (exact && plain(m) && once(m) && g.ty(m) == &node.ty).then_some((m, Some(n), c as f32))
        })
    };
    let mut sums: Vec<Option<Sum>> = vec![None; g.nodes.len()];
    for (i, node) in g.nodes.iter().enumerate() {
        let (Op::Binary(BinaryOp::Add), &[x, y]) = (&node.op, &node.args[..]) else {
            continue;
        };
        if node.ty.dtype != DType::F32 || x == y || passed[i].is_some() {
            continue;
        }
        sums[i] = [(x, y), (y, x)].into_iter().find_map(|(acc, p)| {
            let stored = stored(acc).is_some_and(|n| {
                let matmul = matches!(g.node(n).op, Op::MatMul { .. }) && !joins.shared(n);
                matmul || sums[n.index()].is_some()
            });
            let same = g.ty(acc) == &node.ty && g.ty(p) == &node.ty;
            let (product, scaled, scale) = product(p).filter(|_| stored && same)?;
            (once(acc) && once(p)).then_some(Sum {
                acc,
                product,
                scaled,
                scale,
            })
        });
    }
    sums
}

/// The value and the constant whose product a node is (see [`scales`]).
pub(crate) type Scaled = (NodeId, f32);

/// For each node, its other operand and the constant if it is a value
/// times a constant that only matmuls read, as it is or through views. For
/// [`Target::Cuda`] each of their GEMMs then reads the value itself and multiplies
/// its products by the constant, so the scaled value gets no kernel and no
/// buffer. The gradient of a LoRA layer, the layer's scale times that of
/// its output, is read that way by the two matmuls of the layer's
/// gradients. As for [`sums`], the last bits differ from those of the
/// product stored.
pub(crate) fn scales(g: &Graph) -> Vec<Option<Scaled>> {
    // Whether only matmuls read each node, found for a node's readers
    // before the node itself.
    let mut matmuls = vec![true; g.nodes.len()];
    for kept in (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value)) {
        matmuls[kept.index()] = false;
    }
    for (i, node) in g.nodes.iter().enumerate().rev() {
        let reads = match node.op {
            Op::MatMul { .. } => true,
            _ => is_view(&node.op) && matmuls[i],
        };
        for a in &node.args {
            matmuls[a.index()] &= reads;
        }
    }
    let uses = g.use_counts();
    let scale = |(i, node): (usize, &Node)| {
        let (Op::Binary(BinaryOp::Mul), &[x, y]) = (&node.op, &node.args[..]) else {
            return None;
        };
        if node.ty.dtype != DType::F32 || uses[i] == 0 || !matmuls[i] {
            return None;
        }
        [(x, y), (y, x)].into_iter().find_map(|(v, c)| {
            let c = constant(g, c).filter(|c| c.is_finite() && *c as f32 as f64 == *c)?;
            (g.ty(v) == &node.ty && constant(g, v).is_none()).then_some((v, c as f32))
        })
    };
    g.nodes.iter().enumerate().map(scale).collect()
}

/// What the GEMMs of [`Target::Cuda`] compute besides their own matmul. For
/// other targets it is nothing.
struct Gemms {
    joins: Joins,
    /// What [`Joins::passed`] finds for each node.
    passed: Vec<Option<NodeId>>,
    sums: Vec<Option<Sum>>,
    scales: Vec<Option<Scaled>>,
}

impl Gemms {
    fn of(g: &Graph, target: Target) -> Gemms {
        let n = g.nodes.len();
        if !target.cuda() {
            return Gemms {
                joins: Joins::none(n),
                passed: vec![None; n],
                sums: vec![None; n],
                scales: vec![None; n],
            };
        }
        let plain = plain(g);
        let joins = joins(g, &plain);
        let passed = joins.passed(g);
        Gemms {
            sums: sums(g, &plain, &joins, &passed),
            scales: scales(g),
            joins,
            passed,
        }
    }
}

/// What a GEMM that reads each node multiplies its products by: the
/// constant of a node of `scales` or of a view of one, and else 1.
fn factors(g: &Graph, scales: &[Option<Scaled>]) -> Vec<f32> {
    let mut by = vec![1.0; g.nodes.len()];
    for (i, node) in g.nodes.iter().enumerate() {
        by[i] = match scales[i] {
            Some((_, c)) => c,
            None if is_view(&node.op) => by[node.args[0].index()],
            None => 1.0,
        };
    }
    by
}

/// True for ops that only describe a view of their argument, so their
/// value takes no memory of its own.
pub fn is_view(op: &Op) -> bool {
    matches!(
        op,
        Op::Reshape | Op::Permute(_) | Op::Broadcast | Op::Slice { .. }
    )
}

/// Whether each node is the product of one of `sums`, or that times its
/// scale.
fn summed(sums: &[Option<Sum>]) -> Vec<bool> {
    let mut summed = vec![false; sums.len()];
    for s in sums.iter().flatten() {
        summed[s.product.index()] = true;
        if let Some(scaled) = s.scaled {
            summed[scaled.index()] = true;
        }
    }
    summed
}

/// For each node, whether it is a put into a state that it updates and
/// that nothing else reads, so that it can write the state in place. A KV
/// cache takes the keys and values of new positions this way.
fn puts_in_place(g: &Graph) -> Vec<bool> {
    let uses = g.use_counts();
    let put = |(n, node): (usize, &Node)| {
        let (Op::PutAlongAxis { .. }, &[arr, ..]) = (&node.op, &node.args[..]) else {
            return false;
        };
        let Op::State(state) = g.node(arr).op else {
            return false;
        };
        let only = |m: &Node| m.op != Op::State(state) || std::ptr::eq(m, g.node(arr));
        uses[arr.index()] == 1
            && g.nodes.iter().all(only)
            && (g.updates.iter())
                .any(|u| u.target == Persistent::State(state) && u.value.index() == n)
    };
    g.nodes.iter().enumerate().map(put).collect()
}

/// The views of `a` and `b` of a matmul as one with the groups folded into
/// the rows of A, if `b` is broadcast over the batch dims just before its
/// matrix dims and the rows of `a` follow each other through them with one
/// stride. Grouped-query attention reads each key/value head for a group of
/// query heads that way, so B need not be copied for each of them. A gets
/// the shape `[.., groups * m, k]` and B loses the group dims. Each element
/// of C is still the product of the same row of A and column of B.
fn grouped(a: &Val, aty: &TensorType, b: &Val, bty: &TensorType, ta: bool) -> Option<(View, View)> {
    let (Val::View(a), Val::View(b)) = (a, b) else {
        return None;
    };
    let r = aty.rank();
    if ta || r < 3 || bty.rank() != r || a.shape[..r - 2] != b.shape[..r - 2] {
        return None;
    }
    let mut j = r - 2;
    while j > 0 && b.strides[j - 1] == 0 {
        j -= 1;
    }
    let groups: usize = b.shape[j..r - 2].iter().product();
    if groups == 1 {
        return None;
    }
    let dims: Vec<(usize, isize)> = (j..r - 1)
        .filter(|&d| a.shape[d] > 1)
        .map(|d| (a.shape[d], a.strides[d]))
        .collect();
    if dims.windows(2).any(|w| w[0].1 != w[1].1 * w[1].0 as isize) {
        return None;
    }
    let rows = View {
        shape: [&a.shape[..j], &[groups * a.shape[r - 2], a.shape[r - 1]]].concat(),
        strides: [&a.strides[..j], &[dims.last()?.1, a.strides[r - 1]]].concat(),
        ..a.clone()
    };
    let shared = View {
        shape: [&b.shape[..j], &b.shape[r - 2..]].concat(),
        strides: [&b.strides[..j], &b.strides[r - 2..]].concat(),
        ..b.clone()
    };
    Some((rows, shared))
}

/// The nodes whose value [`schedule_for`] writes for `target` into a new
/// temp buffer of the value's type, in a kernel it makes while it
/// schedules the node. Fused ops and picked matrices get no buffer. Views
/// and casts of stored bf16, f16 or i8 values to f32 share their argument's
/// buffer, a scatter-add may add into its accumulator's and a put may write
/// into its array's. The adds and products of [`sums`] and the values of
/// [`scales`] have none for [`Target::Cuda`]. There the matmuls of
/// [`joins`] share buffers and the adds that are one of their operands have
/// none.
fn own_buffers(g: &Graph, target: Target) -> Vec<bool> {
    values(g, target).own
}

/// Where [`schedule_for`] computes and keeps the value of each node.
pub struct Values {
    /// Those with a new buffer (see [`own_buffers`]).
    pub own: Vec<bool>,
    /// Those that the kernel of the node that reads them computes, so that
    /// it reads what they read.
    pub fused: Vec<bool>,
    /// For each add that a GEMM computes in the buffer of one of its operands
    /// for [`Target::Cuda`], that operand (see [`sums`]).
    pub added_to: Vec<Option<NodeId>>,
}

/// The [`Values`] of `g`, found without a schedule.
pub fn values(g: &Graph, target: Target) -> Values {
    let Gemms {
        joins,
        passed,
        sums,
        scales,
    } = Gemms::of(g, target);
    let fuse = fusable(g, &sums, &scales, &passed, target);
    let in_sum = summed(&sums);
    let cast_back = |n: &Node| narrow(g.ty(n.args[0]).dtype) && n.ty.dtype == DType::F32;
    // The GEMMs of a LoRA step may store their products in the buffer of a
    // cast to f16 that alone reads them (see [`store_halves`]).
    let mut into_cast = vec![false; g.nodes.len()];
    if target.cuda() && by_frozen(g).next().is_some() {
        let uses = g.use_counts();
        for n in (g.nodes.iter()).filter(|n| n.op == Op::Cast && n.ty.dtype == DType::F16) {
            let mut a = n.args[0].index();
            while let Some(s) = &sums[a] {
                a = s.acc.index();
            }
            let product = matches!(g.nodes[a].op, Op::MatMul { .. });
            into_cast[a] |= product && uses[n.args[0].index()] == 1;
        }
    }
    let own =
        (g.nodes.iter())
            .zip(&fuse)
            .zip(picked(g))
            .enumerate()
            .map(|(i, ((n, &fused), picked))| match n.op {
                _ if sums[i].is_some() || in_sum[i] || scales[i].is_some() => false,
                _ if into_cast[i] => false,
                _ if joins.place[i].is_some() || passed[i].is_some() => false,
                Op::Cast => !fused && !cast_back(n),
                Op::Unary(_)
                | Op::Binary(_)
                | Op::Where
                | Op::Pad { .. }
                | Op::Reduce { .. }
                | Op::SoftmaxBwd
                | Op::CausalMask { .. } => !fused,
                Op::Gather { .. } => !picked,
                Op::Iota { .. }
                | Op::Random { .. }
                | Op::Concat { .. }
                | Op::MatMul { .. }
                | Op::DecayMul { .. }
                | Op::DecaySolve { .. }
                | Op::Conv2d { .. }
                | Op::Conv2dInputBwd { .. }
                | Op::Conv2dWeightBwd { .. }
                | Op::Softmax
                | Op::SoftmaxXent { .. }
                | Op::SoftmaxXentBwd { .. }
                | Op::Dropout { .. } => true,
                _ => false,
            });
    Values {
        own: own.collect(),
        added_to: sums.iter().map(|s| s.map(|s| s.acc)).collect(),
        fused: fuse,
    }
}

fn check_dtypes(g: &Graph, target: Target) -> Result<(), SchedError> {
    let unsupported = |what: String, ty: &TensorType| {
        Err(SchedError(format!(
            "{what} has type {ty}: {} storage is not supported by the scheduler yet",
            ty.dtype
        )))
    };
    let decls = g.inputs.iter().map(|i| (&i.name, &i.ty));
    for (name, ty) in decls {
        // A sensor may give a chip its readings as bytes.
        let bytes = target == Target::Chip && ty.dtype == DType::I8;
        if narrow(ty.dtype) && !bytes {
            return unsupported(format!("`{name}`"), ty);
        }
    }
    // Params may be stored in bf16, f16, q8 or q4 for a model that only
    // reads them, such as one that samples, and in bf16 for one that trains
    // them.
    for (i, p) in g.params.iter().enumerate() {
        let updated = g
            .updates
            .iter()
            .any(|u| u.target == Persistent::Param(i as u32));
        let read_only = matches!(p.ty.dtype, DType::BF16 | DType::F16) || p.ty.dtype.is_quantized();
        if narrow(p.ty.dtype) && (!read_only || updated && p.ty.dtype != DType::BF16) {
            return unsupported(format!("`{}`", p.name), &p.ty);
        }
    }
    // Optimizer state may be stored in i8, as codes the step reads back, and
    // the rest of a param in bf16 and a KV cache in f16.
    for s in &g.states {
        if narrow(s.ty.dtype) && !matches!(s.ty.dtype, DType::I8 | DType::F16) {
            return unsupported(format!("`{}`", s.name), &s.ty);
        }
    }
    // bf16, f16 and i8 values are kept in memory, not computed on: they may
    // only be made by casts and views, read from params and state, or
    // written into an array by a put.
    let stores = |op: &Op| {
        matches!(
            op,
            Op::Cast
                | Op::Reshape
                | Op::Permute(_)
                | Op::Broadcast
                | Op::Slice { .. }
                | Op::Param(_)
                | Op::State(_)
                | Op::Input(_)
                | Op::PutAlongAxis { .. }
        )
    };
    for (i, n) in g.nodes.iter().enumerate() {
        if narrow(n.ty.dtype) && !stores(&n.op) {
            return unsupported(format!("node %{i} ({})", n.op.name()), &n.ty);
        }
    }
    Ok(())
}

impl Sched<'_> {
    fn add_buffer(&mut self, b: Buffer) -> BufferId {
        self.p.buffers.push(b);
        BufferId(self.p.buffers.len() as u32 - 1)
    }

    fn declare(&mut self) {
        let g = self.g;
        for p in &g.params {
            let id = match &p.source {
                ParamSource::Init(init) => Some(self.add_buffer(Buffer {
                    name: p.name.clone(),
                    dtype: p.ty.dtype,
                    elems: p.ty.elems(),
                    kind: BufKind::Param,
                    init: Some(init.clone()),
                    origin: Origin::default(),
                })),
                ParamSource::Slice { .. } => None,
            };
            self.param_buf.push(id);
            self.p.persistent.extend(id);
        }
        for s in &g.states {
            let id = self.add_buffer(Buffer {
                name: s.name.clone(),
                dtype: s.ty.dtype,
                elems: s.ty.elems(),
                kind: BufKind::State,
                init: Some(s.init.clone()),
                origin: Origin::default(),
            });
            self.state_buf.push(id);
            self.p.persistent.push(id);
        }
        for i in &g.inputs {
            let id = self.add_buffer(Buffer {
                name: i.name.clone(),
                dtype: i.ty.dtype,
                elems: i.ty.elems(),
                kind: BufKind::Input,
                init: None,
                origin: Origin::default(),
            });
            self.p.inputs.push(id);
        }
        for s in &g.scalars {
            let id = self.add_buffer(Buffer {
                name: s.name.clone(),
                dtype: DType::F32,
                elems: 1,
                kind: BufKind::Scalar,
                init: None,
                origin: Origin::default(),
            });
            self.p.scalars.push(id);
        }
    }

    /// The view of a persistent buffer that a param or state reads and
    /// updates.
    fn persistent_view(&self, target: Persistent) -> View {
        match target {
            Persistent::Param(i) => {
                let info = &self.g.params[i as usize];
                match info.source {
                    ParamSource::Init(_) => {
                        View::whole(self.param_buf[i as usize].unwrap(), &info.ty.shape)
                    }
                    ParamSource::Slice { parent, index } => View {
                        offset: (index * info.ty.elems()) as isize,
                        ..View::whole(self.param_buf[parent as usize].unwrap(), &info.ty.shape)
                    },
                }
            }
            Persistent::State(i) => View::whole(
                self.state_buf[i as usize],
                &self.g.states[i as usize].ty.shape,
            ),
        }
    }

    fn temp(&mut self, name: String, ty: &TensorType, origin: &Origin) -> BufferId {
        self.add_buffer(Buffer {
            name,
            dtype: ty.dtype,
            elems: ty.elems(),
            kind: BufKind::Temp,
            init: None,
            origin: origin.clone(),
        })
    }

    fn push(&mut self, src: &Src, label: String, body: KernelBody) {
        let k = Kernel {
            body,
            label,
            origin: src.origin.clone(),
            nodes: src.nodes.clone(),
        };
        self.p.kernels.push(k.into());
    }

    /// An elementwise kernel over `ty.shape`: `body` computes the value of
    /// each element from loads whose loop indices are the output dims.
    fn ew(
        &mut self,
        src: &Src,
        label: String,
        name: String,
        ty: &TensorType,
        body: impl FnOnce(&mut Lb) -> Reg,
    ) -> BufferId {
        let (outer, inner) = ew_split(&ty.shape);
        let mut lb = Lb::default();
        lb.pass(inner);
        let r = body(&mut lb);
        let out = self.temp(name, ty, &src.origin);
        lb.store(access(out, 0, contiguous(&ty.shape)), r, false);
        self.push(src, label, KernelBody::Loop(lb.finish(outer, true)));
        out
    }

    /// Computes the fused op `v` of type `ty` into a new buffer, in one
    /// kernel with the ops fused into it. If pads are fused into it, the
    /// kernel has a pass for each box between their edges.
    fn compute(
        &mut self,
        v: &Val,
        ty: &TensorType,
        src: &Src,
        label: String,
        name: String,
    ) -> BufferId {
        let Val::Fused(f) = v else {
            unreachable!("only fused ops are computed")
        };
        let mut label = label;
        let nodes = f.nodes();
        if nodes.len() > 1 {
            let ops: Vec<&str> = nodes.iter().map(|&n| self.g.node(n).op.name()).collect();
            label = format!("{} {ty}", ops.join("+"));
        }
        let src = Src {
            origin: src.origin.clone(),
            nodes,
        };
        let mut dots = Vec::new();
        softmax_grads(v, &mut dots, &mut HashSet::new());
        if !dots.is_empty() {
            // A row kernel sums up what the gradients of softmaxes subtract
            // and then computes the elements.
            let (outer, n) = rows(&ty.shape);
            let out = self.temp(name, ty, &src.origin);
            let mut lb = Lb::default();
            lb.pass(vec![n]);
            for f in dots {
                let [y, dy] = [0, 1].map(|k| lb.load_same(&f.args[k].0, f.args[k].1));
                let d = lb.bin(BinaryOp::Mul, y, dy);
                let dot = lb.reduce(ReduceOp::Sum, d);
                lb.dots.push((Rc::as_ptr(&f), dot));
            }
            lb.pass(vec![n]);
            let r = lb.load_same(v, ty.dtype);
            lb.store(access(out, 0, contiguous(&ty.shape)), r, false);
            self.push(&src, label, KernelBody::Loop(lb.finish(outer, true)));
            return out;
        }
        let mut cuts: Vec<Vec<usize>> = ty.shape.iter().map(|&d| vec![0, d]).collect();
        cut(v, &vec![0; ty.rank()], &mut cuts, &mut HashSet::new());
        if cuts.iter().all(|c| c.len() == 2) {
            return self.ew(&src, label, name, ty, |lb| lb.load_same(v, ty.dtype));
        }
        // The boxes between the cuts, one pass each, with the part of `v`
        // in each.
        let spans: Vec<Vec<(usize, usize)>> = (cuts.iter_mut())
            .map(|c| {
                c.sort_unstable();
                c.dedup();
                c.windows(2).map(|w| (w[0], w[1] - w[0])).collect()
            })
            .collect();
        let mut boxes: Vec<(Vec<usize>, TensorType)> = vec![(Vec::new(), ty.clone())];
        for (k, span) in spans.iter().enumerate() {
            boxes = (boxes.iter())
                .flat_map(|(at, bty)| {
                    span.iter().map(move |&(a, len)| {
                        let mut bty = bty.clone();
                        bty.shape[k] = len;
                        ([&at[..], &[a]].concat(), bty)
                    })
                })
                .collect();
        }
        let parts: Vec<(Val, &TensorType, Vec<usize>)> = (boxes.iter())
            .map(|(at, bty)| {
                (
                    boxed(v, at, &bty.shape, &mut HashMap::new()),
                    bty,
                    at.clone(),
                )
            })
            .collect();
        self.place(&src, label, name, ty, false, &parts)
    }

    /// Copies `v` (of type `ty`) into a new contiguous buffer.
    fn materialize(&mut self, v: &Val, ty: &TensorType, src: &Src, why: &str) -> BufferId {
        let v = v.clone();
        // A copy of what a LoRA step stores in f16 holds the same values in f16.
        let half = |w: &View| {
            let b = self.p.buffer(w.buf);
            self.lora && b.dtype == DType::F16 && b.kind == BufKind::Temp
        };
        let ty = &match &v {
            Val::View(w) if half(w) => ty.with_dtype(DType::F16),
            _ => ty.clone(),
        };
        let label = match v {
            Val::View(_) => format!("copy {ty} for {why}"),
            Val::Const(c) => format!("fill {ty} with {c:?} for {why}"),
            Val::Fused(_) => unreachable!("{FUSED_READERS}"),
            Val::Picked(_) => unreachable!("{PICKED_READERS}"),
        };
        self.ew(src, label, format!("copy.{why}"), ty, |lb| {
            lb.load_same(&v, ty.dtype)
        })
    }

    /// A new buffer of type `ty` that holds each value of `parts`, of its
    /// type, at its start, in one kernel with a pass for each part. With
    /// `zero` the buffer is first filled with zeros, for the elements no
    /// part covers.
    fn place(
        &mut self,
        src: &Src,
        label: String,
        name: String,
        ty: &TensorType,
        zero: bool,
        parts: &[(Val, &TensorType, Vec<usize>)],
    ) -> BufferId {
        let out = self.temp(name, ty, &src.origin);
        let os = contiguous(&ty.shape);
        // Axes that every part copies whole give independent rows, as the
        // first axis does in the gradient of a slice of the last axis. A
        // CPU loops over the first axis outside if it is copied whole, and
        // a GPU over all of them.
        let whole = |a: &usize| {
            parts
                .iter()
                .all(|(_, xty, start)| start[*a] == 0 && xty.shape[*a] == ty.shape[*a])
        };
        let outer: Vec<usize> = match self.target {
            Target::Cpu => (0..1.min(ty.rank())).filter(whole).collect(),
            _ => (0..ty.rank()).filter(whole).collect(),
        };
        let order: Vec<usize> = outer
            .iter()
            .copied()
            .chain((0..ty.rank()).filter(|a| !outer.contains(a)))
            .collect();
        let pick = |v: &[usize]| order[outer.len()..].iter().map(|&a| v[a]).collect();
        let st: Vec<isize> = order.iter().map(|&a| os[a]).collect();
        let mut lb = Lb::default();
        if zero {
            lb.pass(pick(&ty.shape));
            let z = lb.def(cdt(ty.dtype), Inst::Const(0.0));
            lb.store(access(out, 0, st.clone()), z, false);
        }
        for (x, xty, start) in parts {
            lb.pass(pick(&xty.shape));
            let v = lb.load(x, xty.dtype, |w| {
                order.iter().map(|&a| w.strides[a]).collect()
            });
            let off = start.iter().zip(&os).map(|(&s, &st)| s as isize * st).sum();
            lb.store(access(out, off, st.clone()), v, false);
        }
        let shape = outer.iter().map(|&a| ty.shape[a]).collect();
        let nest = lb.finish(shape, !outer.is_empty());
        self.push(src, label, KernelBody::Loop(nest));
        out
    }

    /// Puts the values of node `n` into its array (see
    /// [`Op::PutAlongAxis`]) and gives the result's view: in place into a
    /// state that [`puts_in_place`] allows, into the array's buffer if
    /// nothing else reads it, or else into a copy. Each outer iteration
    /// stores one value.
    fn put(&mut self, id: NodeId, n: &Node, axis: usize, src: &Src, label: String) -> View {
        let ty = &n.ty;
        let arr = self.vals[n.args[0].index()].clone();
        let out = match (self.in_place[id.index()], self.dying_temp(n.args[0], &arr)) {
            (true, _) => self.view_of(&arr, ty, src, "put"),
            (false, Some(b)) => View::whole(b, &ty.shape),
            (false, None) => View::whole(self.materialize(&arr, ty, src, "put"), &ty.shape),
        };
        let vty = self.g.ty(n.args[2]);
        let mut lb = Lb::default();
        lb.pass(Vec::new());
        let v = lb.load_same(&self.vals[n.args[2].index()], vty.dtype);
        let at = lb.load_same(&self.vals[n.args[1].index()], DType::I32);
        let mut strides = out.strides.clone();
        strides[axis] = 0;
        let store = Access {
            index: Some(Indexed {
                reg: at,
                stride: out.strides[axis],
                bound: ty.shape[axis],
            }),
            ..access(out.buf, out.offset, strides)
        };
        lb.store(store, v, false);
        let nest = lb.finish(vty.shape.clone(), true);
        self.push(src, label, KernelBody::Loop(nest));
        out
    }

    /// The scan of a [`Op::DecayMul`] or [`Op::DecaySolve`] `n`: time is an
    /// ordered loop and each index of the axes before it has a state of its
    /// own. A reversed scan goes through time from the end.
    ///
    /// A column of the state, and of `x` and the result, never reads
    /// another one. The loops of a GPU go over the columns too, so that each
    /// thread scans one column. Those of a CPU go through all columns at
    /// each step, along which the C compiler vectorizes.
    fn decay(
        &mut self,
        n: &Node,
        args: &[Val],
        src: &Src,
        label: String,
        name: String,
    ) -> BufferId {
        let ty = &n.ty;
        let (solve, reverse) = match n.op {
            Op::DecaySolve { reverse } => (true, reverse),
            Op::DecayMul { reverse } => (false, reverse),
            _ => unreachable!("not a scan"),
        };
        let time = ty.rank() - 2;
        let mut axes: Vec<usize> = (0..time).filter(|&a| ty.shape[a] > 1).collect();
        let columns = self.target.gpu();
        if columns {
            axes.push(time + 1);
        }
        let mut outer: Vec<usize> = axes.iter().map(|&a| ty.shape[a]).collect();
        let parallel = outer.iter().any(|&n| n > 1);
        let mut state = [&outer[..], &[self.g.ty(n.args[0]).shape[time + 1]]].concat();
        if !columns {
            state.push(ty.shape[time + 1]);
        }
        let sty = ty.with_shape(state);
        let state = self.temp(format!("{name}.state"), &sty, &src.origin);
        let state = View::whole(state, &sty.shape);
        let out = self.temp(name, ty, &src.origin);
        axes.push(time);
        outer.push(ty.shape[time]);

        let mut lb = match columns {
            true => scan_column(&axes, args, solve, &state, out, ty),
            false => scan_rows(&axes, args, solve, &state, out, ty),
        };
        if reverse {
            // Iteration `i` is at time `T - 1 - i`. The state has no time.
            let (at, last) = (axes.len() - 1, ty.shape[time] as isize - 1);
            lb.accesses(|a| {
                a.offset += a.strides[at] * last;
                a.strides[at] = -a.strides[at];
            });
        }
        let nest = LoopNest {
            ordered: 1,
            ..lb.finish(outer, parallel)
        };
        self.push(src, label, KernelBody::Loop(nest));
        out
    }

    /// The kernel of a [`Op::Conv2d`] or of one of its gradients `n` for a
    /// CPU, whose backend runs it as GEMMs.
    fn conv(&mut self, n: &Node, args: &[Val], src: &Src, label: String, name: String) -> BufferId {
        let shape = |k: usize| self.g.ty(n.args[k]).shape[..].try_into();
        let out = n.ty.shape[..].try_into();
        let (of, stride, x, w) = match n.op {
            Op::Conv2d { stride } => (ConvOf::Output, stride, shape(0), shape(1)),
            Op::Conv2dInputBwd { stride } => (ConvOf::Input, stride, out, shape(1)),
            Op::Conv2dWeightBwd { stride } => (ConvOf::Weight, stride, shape(1), out),
            _ => unreachable!("not a convolution"),
        };
        let (x, w) = (
            x.expect("images have 4 axes"),
            w.expect("filters have 4 axes"),
        );
        let args = [0, 1].map(|k| {
            let ty = self.g.ty(n.args[k]);
            match &args[k] {
                Val::View(v)
                    if self.p.buffer(v.buf).dtype == DType::F32
                        && v.is_contiguous()
                        && v.offset >= 0 =>
                {
                    (v.buf, v.offset as usize)
                }
                v => (self.materialize(v, ty, src, "conv2d"), 0),
            }
        });
        let mut conv = Conv {
            of,
            x,
            w,
            stride,
            args,
            out: self.temp(name.clone(), &n.ty, &src.origin),
            room: None,
        };
        let out = conv.out;
        if of != ConvOf::Weight {
            let ty = TensorType::new(DType::F32, [conv.room_elems()]);
            conv.room = Some(self.temp(format!("{name}.filters"), &ty, &src.origin));
        }
        self.push(src, label, KernelBody::Conv(conv));
        out
    }

    /// The loops of a [`Op::Conv2d`] or of one of its gradients `n` for a
    /// GPU. All three visit the same products, one for each row `r` of the
    /// batch, channels `o` and `c`, place `p, q` in the filter and place
    /// `i, j` in the result. The place in the input is a sum of the last two,
    /// so every access is affine.
    ///
    /// Each element of a result and of a gradient of the filter has a thread
    /// that adds it up in a register. A gradient of the input has a thread
    /// for each channel, which adds into memory.
    fn conv2d(
        &mut self,
        n: &Node,
        args: &[Val],
        src: &Src,
        label: String,
        name: String,
    ) -> BufferId {
        let [r, o, c, p, q, i, j] = [0, 1, 2, 3, 4, 5, 6];
        // The strides over the seven loops of a value with strides `s`.
        let of_x = |s: &[isize], by: usize| {
            let by = by as isize;
            [s[0], 0, s[1], s[2], s[3], s[2] * by, s[3] * by]
        };
        let of_w = |s: &[isize], _| [0, s[0], s[1], s[2], s[3], 0, 0];
        let of_y = |s: &[isize], _| [s[0], s[1], 0, 0, 0, s[2], s[3]];
        type Strides<'a> = &'a dyn Fn(&[isize], usize) -> [isize; 7];
        let (ty, aty) = (&n.ty, [0, 1].map(|k| self.g.ty(n.args[k])));
        let (stride, y, w, of): (_, _, _, [Strides; 3]) = match n.op {
            Op::Conv2d { stride } => (stride, ty, aty[1], [&of_x, &of_w, &of_y]),
            Op::Conv2dInputBwd { stride } => (stride, aty[0], aty[1], [&of_y, &of_w, &of_x]),
            Op::Conv2dWeightBwd { stride } => (stride, aty[0], ty, [&of_y, &of_x, &of_w]),
            _ => unreachable!("not a convolution"),
        };
        let (y, w) = (&y.shape, &w.shape);
        let sizes = [y[0], w[0], w[1], w[2], w[3], y[2], y[3]];
        let (outer, inner, in_register): (&[usize], &[usize], bool) = match n.op {
            Op::Conv2d { .. } => (&[r, o, i, j], &[c, p, q], true),
            Op::Conv2dInputBwd { .. } => (&[r, c], &[o, p, q, i, j], false),
            _ => (&[o, c, p, q], &[r, i, j], true),
        };
        let pick = |s: [isize; 7]| outer.iter().chain(inner).map(|&l| s[l]).collect();
        let size = |loops: &[usize]| loops.iter().map(|&l| sizes[l]).collect::<Vec<_>>();

        let out = self.temp(name, ty, &src.origin);
        let os = contiguous(&ty.shape);
        let mut lb = Lb::default();
        if !in_register {
            lb.pass(ty.shape[2..].to_vec());
            let zero = lb.def(DType::F32, Inst::Const(0.0));
            lb.store(access(out, 0, os.clone()), zero, false);
        }
        lb.pass(size(inner));
        let [a, b] =
            [0, 1].map(|k| lb.load(&args[k], aty[k].dtype, |v| pick(of[k](&v.strides, stride))));
        let ab = lb.bin(BinaryOp::Mul, a, b);
        if in_register {
            let sum = lb.reduce(ReduceOp::Sum, ab);
            lb.pass(vec![]);
            lb.store(access(out, 0, os), sum, false);
        } else {
            lb.store(access(out, 0, pick(of[2](&os, stride))), ab, true);
        }
        self.push(src, label, KernelBody::Loop(lb.finish(size(outer), true)));
        out
    }

    /// The view of node `n`, a param or a reshape of one. It needs no
    /// kernel, so it can be read before the node is scheduled.
    fn param(&self, n: NodeId) -> View {
        let node = self.g.node(n);
        match node.op {
            Op::Param(i) => self.persistent_view(Persistent::Param(i)),
            Op::Reshape => View {
                shape: node.ty.shape.clone(),
                strides: contiguous(&node.ty.shape),
                ..self.param(node.args[0])
            },
            _ => unreachable!("the matrices of a join are params"),
        }
    }

    /// The buffer `slot` of join `j`, of type `ty`, made if it is not yet.
    fn joint(
        &mut self,
        j: usize,
        slot: fn(&mut Joined) -> &mut Option<BufferId>,
        name: &str,
        ty: &TensorType,
        src: &Src,
    ) -> BufferId {
        if let Some(b) = *slot(&mut self.joined[j]) {
            return b;
        }
        let b = self.temp(format!("join{j}.{name}"), ty, &src.origin);
        *slot(&mut self.joined[j]) = Some(b);
        b
    }

    /// Where the GEMM of matmul `id`, of type `ty`, stores its products,
    /// and the columns of the matrix that holds them: a new buffer, or for
    /// a gradient `dy` of a join its columns among those of the join.
    fn product(&mut self, id: NodeId, ty: &TensorType, src: &Src) -> (View, usize) {
        let Some((j, Role::Grad, i)) = self.joins.place[id.index()] else {
            let out = self.temp(format!("n{}", id.0), ty, &src.origin);
            return (View::whole(out, &ty.shape), ty.shape[ty.rank() - 1]);
        };
        let grads = &self.joins.joins[j].weight;
        let (at, cols) = (grads.at[i], grads.size);
        let all = wide(ty, cols);
        let buf = self.joint(j, |b| &mut b.grads, "grads", &all, src);
        (columns(buf, &all, at, ty), cols)
    }

    /// A copy of the matrices of `down`, the products `x @ a.T` of join
    /// `j`, one below the other, each with `cols` columns. One kernel
    /// copies those next to each other that have as many rows, in the order
    /// their elements are stored.
    fn stacked(&mut self, down: &Group, j: usize, cols: usize, src: &Src) -> BufferId {
        let g = self.g;
        let ty = TensorType::new(DType::F32, [down.size, cols]);
        let out = self.temp(format!("join{j}.matrices"), &ty, &src.origin);
        let matrices: Vec<(NodeId, usize)> = (down.nodes.iter().zip(&down.at))
            .map(|(&n, &at)| (g.node(n).args[1], at))
            .collect();
        for same in matrices.chunk_by(|a, b| g.ty(a.0) == g.ty(b.0)) {
            let ty = g.ty(same[0].0);
            let (outer, inner) = ew_split(&ty.shape);
            let mut lb = Lb::default();
            lb.pass(inner);
            for &(a, at) in same {
                let v = lb.load_same(&Val::View(self.param(a)), ty.dtype);
                let to = access(out, (at * cols) as isize, contiguous(&ty.shape));
                lb.store(to, v, false);
            }
            let all = ty.with_shape([same.len() * ty.shape[0], cols]);
            let label = format!("copy {all} for matmul");
            self.push(src, label, KernelBody::Loop(lb.finish(outer, true)));
        }
        out
    }

    /// The value of matmul `id`, a product `x @ a.T` or `dy.T @ x` of a
    /// join (see [`joins`]): its part of the result of one GEMM. The first
    /// product `x @ a.T` runs the GEMM of them all, after the kernels that
    /// copy the matrices one below the other. The last product
    /// `dy.T @ x` runs the GEMM of those. Both multiply by the scale of
    /// `x`, if it has one (see [`scales`]).
    fn joined(&mut self, id: NodeId, n: &Node, src: &Src) -> View {
        let g = self.g;
        let (j, role, i) = self.joins.place[id.index()].expect("a matmul of a join");
        let join = self.joins.joins[j].clone();
        let group = match role {
            Role::Down => &join.down,
            _ => &join.weight,
        };
        let (at, rows) = (group.at[i], group.size);
        let ty = &n.ty;
        let r = ty.rank();
        let (batch, m) = (ty.shape[..r - 2].iter().product(), ty.shape[r - 2]);
        let label = |ty: &TensorType| format!("{} {ty}", n.op.name());
        let of = |nodes: &[NodeId]| Src {
            origin: src.origin.clone(),
            nodes: nodes.to_vec(),
        };
        let arg = |k: usize| (self.vals[n.args[k].index()].clone(), g.ty(n.args[k]));
        let (first, second) = (arg(0), arg(1));
        match role {
            Role::Down => {
                let all = wide(ty, rows);
                let out = self.joint(j, |b| &mut b.down, "down", &all, src);
                if i == 0 {
                    let src = &of(&join.down.nodes);
                    let (x, xty) = first;
                    let cols = xty.shape[r - 1];
                    let matrices = self.stacked(&join.down, j, cols, src);
                    self.joined[j].matrices = Some(matrices);
                    let a = self.matrix(&x, xty, false, false, src);
                    let b = (whole(matrices, cols), true);
                    let mut gemm = Gemm {
                        alpha: self.factors[n.args[0].index()],
                        ..gemm([batch, m, rows, cols], a, b, whole(out, rows))
                    };
                    fold_batch(&mut gemm);
                    self.push(src, label(&all), KernelBody::Gemm(gemm));
                }
                columns(out, &all, at, ty)
            }
            Role::Weight => {
                let cols = ty.shape[1];
                let all = TensorType::new(DType::F32, [rows, cols]);
                let out = self.joint(j, |b| &mut b.weight, "weight", &all, src);
                if join.weight.nodes.iter().max() == Some(&id) {
                    let src = &of(&join.weight.nodes);
                    let (x, xty) = second;
                    let b = self.matrix(&x, xty, false, true, src);
                    let dy = self.joined[j]
                        .grads
                        .expect("gradients come before their products");
                    let a = (whole(dy, rows), true);
                    let gemm = Gemm {
                        alpha: self.factors[n.args[1].index()],
                        ..gemm([1, rows, cols, xty.shape[0]], a, b, whole(out, cols))
                    };
                    self.push(src, label(&all), KernelBody::Gemm(gemm));
                }
                View {
                    offset: (at * cols) as isize,
                    ..View::whole(out, &ty.shape)
                }
            }
            Role::Grad | Role::Input => unreachable!("it has a GEMM of its own"),
        }
    }

    /// The GEMM of the products `dy @ a` of join `j`, scheduled at the
    /// last of them, matmul `n`, node `id`, and its result: the sum of
    /// them all, in a new buffer or added to that of `sum` as for
    /// [`Sched::matmul`].
    fn input(
        &mut self,
        j: usize,
        id: NodeId,
        n: &Node,
        src: &Src,
        sum: Option<(BufferId, f32)>,
    ) -> View {
        let join = &self.joins.joins[j];
        let rows = join.weight.size;
        let mut nodes = [&join.input[..], &src.nodes[..]].concat();
        nodes.sort();
        nodes.dedup();
        let src = &Src {
            origin: src.origin.clone(),
            nodes,
        };
        let joined = self.joined[j];
        let dy = joined.grads.expect("gradients come before their products");
        let matrices = joined.matrices.expect("a join copies its matrices first");
        let ty = &n.ty;
        let r = ty.rank();
        let (batch, m, cols) = (
            ty.shape[..r - 2].iter().product(),
            ty.shape[r - 2],
            ty.shape[r - 1],
        );
        let all = wide(ty, rows);
        let dy = Val::View(View::whole(dy, &all.shape));
        let a = self.matrix(&dy, &all, false, false, src);
        let (out, alpha, beta) = match sum {
            Some((acc, scale)) => (acc, scale, 1.0),
            None => (self.temp(format!("n{}", id.0), ty, &src.origin), 1.0, 0.0),
        };
        let b = (whole(matrices, cols), false);
        let mut gemm = Gemm {
            alpha,
            beta,
            ..gemm([batch, m, cols, rows], a, b, whole(out, cols))
        };
        fold_batch(&mut gemm);
        let label = format!("{} {ty}", n.op.name());
        self.push(src, label, KernelBody::Gemm(gemm));
        View::whole(out, &ty.shape)
    }

    /// The GEMM of matmul `n`, node `id`, and its result. The GEMM stores
    /// it in a new buffer or, for a gradient `dy` of a join, in its
    /// columns among those of the join. With `sum` it adds its products,
    /// times the scale that follows, to the values of the buffer that
    /// `sum` names. The last product `dy @ a` of a join is that of them
    /// all (see [`Sched::input`]).
    fn matmul(&mut self, id: NodeId, n: &Node, src: &Src, sum: Option<(BufferId, f32)>) -> View {
        if let Some((j, Role::Input, _)) = self.joins.place[id.index()] {
            return self.input(j, id, n, src, sum);
        }
        let g = self.g;
        let (Op::MatMul { ta, tb } | Op::MatMulAdd { ta, tb }) = &n.op else {
            unreachable!("only matmuls have a GEMM")
        };
        let ty = &n.ty;
        let arg = |k: usize| self.vals[n.args[k].index()].clone();
        let aty = |k: usize| g.ty(n.args[k]);
        let (aty_, bty) = (aty(0), aty(1));
        let r = ty.rank();
        let (m, nn) = (ty.shape[r - 2], ty.shape[r - 1]);
        let ra = aty_.rank();
        let k = if *ta {
            aty_.shape[ra - 2]
        } else {
            aty_.shape[ra - 1]
        };
        let k_limit = match *ta {
            false => masked_softmax(g, n.args[0]),
            true => None,
        };
        let picked = match arg(1) {
            Val::Picked(p) => Some(p),
            _ => None,
        };
        let (mut a, b) = (arg(0), arg(1));
        let mut groups = match picked {
            Some(_) => None,
            None => grouped(&a, aty_, &b, bty, *ta),
        };
        // The rows of a copy of A follow each other through its groups. So
        // if A is copied, B need not be copied for each group.
        if self.target.gpu() && picked.is_none() && groups.is_none() {
            let copy = Val::View(View::whole(BufferId(0), &aty_.shape));
            if grouped(&copy, aty_, &b, bty, *ta).is_some()
                && self.stored(&a, aty_, *ta, false).is_none()
            {
                let buf = self.materialize(&a, aty_, src, "matmul");
                a = Val::View(View::whole(buf, &aty_.shape));
                groups = grouped(&a, aty_, &b, bty, *ta);
            }
        }
        let (a, b, batch, m) = match groups {
            Some((a, b)) => {
                let rows = a.shape[a.shape.len() - 2];
                let batch = a.shape[..a.shape.len() - 2].iter().product();
                let a = (Val::View(a.clone()), aty_.with_shape(a.shape));
                let b = (Val::View(b.clone()), bty.with_shape(b.shape));
                (a, b, batch, rows)
            }
            None => {
                let batch = ty.shape[..r - 2].iter().product();
                ((a, aty_.clone()), (b, bty.clone()), batch, m)
            }
        };
        let (a, ta) = self.matrix(&a.0, &a.1, *ta, false, src);
        // Picked matrices are read from their table, whose batch
        // stride is that between its matrices.
        let (b, tb, pick) = match &picked {
            Some(p) => {
                let gather = g.node(n.args[1]);
                let tty = g.ty(gather.args[0]);
                let table = Val::View(p.table.clone());
                let (b, tb) = self.matrix(&table, tty, *tb, true, src);
                let pick = self.pick(&p.idx, g.ty(gather.args[1]), tty.shape[0], src);
                (b, tb, Some(pick))
            }
            None => {
                let (b, tb) = self.matrix(&b.0, &b.1, *tb, true, src);
                (b, tb, None)
            }
        };
        let (out, ld, scale, beta) = match sum {
            Some((acc, scale)) => (View::whole(acc, &ty.shape), nn, scale, 1.0),
            None => {
                let (out, ld) = self.product(id, ty, src);
                (out, ld, 1.0, 0.0)
            }
        };
        let alpha = (n.args.iter()).fold(scale, |alpha, a| alpha * self.factors[a.index()]);
        let mut gemm = Gemm {
            batch,
            m,
            n: nn,
            k,
            ta,
            tb,
            a,
            b,
            c: Matrix {
                buf: out.buf,
                dtype: DType::F32,
                offset: out.offset as usize,
                ld,
                batch_stride: m * ld,
            },
            alpha,
            beta,
            n_limit: self.filled[id.index()].and_then(|p| self.limit(p, id)),
            k_limit: k_limit.and_then(|p| self.limit(p, id)),
            pick,
            factors: None,
        };
        fold_batch(&mut gemm);
        self.push(src, format!("{} {ty}", n.op.name()), KernelBody::Gemm(gemm));
        out
    }

    /// Adds the rows of `x` to those of `out` that `idx` names with a matmul
    /// of a table of zeros and ones, if `out` has few rows, as the gradient
    /// of a small token table does and that of a weight with a matrix for each
    /// expert, whose rows here are whole matrices. `beta` is 0 for a new `out`
    /// and 1 for one that holds what the sums start from. The matmul takes a fraction of
    /// the time of adding the rows one after another.
    fn sum_by_matmul(
        &mut self,
        x: &Val,
        (idx, ity): (&Val, &TensorType),
        (out, ty, beta): (BufferId, &TensorType, f32),
        src: &Src,
        label: String,
    ) -> bool {
        const ROWS: usize = 256;
        let (rows, n) = (ty.shape[0], ity.elems());
        let cols = ty.shape[1..].iter().product();
        let Val::View(w) = x else { return false };
        let plain = w.is_contiguous() && self.p.buffer(w.buf).dtype == DType::F32;
        if !plain || ty.dtype != DType::F32 || rows > ROWS || n < rows {
            return false;
        }
        // The row of each token has a one at its index.
        let oty = ty.with_shape([&ity.shape[..], &[rows]].concat());
        let name = format!("{}.ones", self.p.buffer(out).name);
        let ones = self.temp(name, &oty, &src.origin);
        let mut at = contiguous(&oty.shape);
        let mut lb = Lb::default();
        lb.pass(vec![rows]);
        let zero = lb.def(DType::F32, Inst::Const(0.0));
        lb.store(access(ones, 0, at.clone()), zero, false);
        lb.pass(Vec::new());
        let one = lb.def(DType::F32, Inst::Const(1.0));
        let index = Some(Indexed {
            reg: lb.load(idx, DType::I32, |w| w.strides.clone()),
            stride: 1,
            bound: rows,
        });
        at.pop();
        let one_at = Access {
            index,
            ..access(ones, 0, at)
        };
        lb.store(one_at, one, false);
        let nest = lb.finish(ity.shape.clone(), true);
        self.push(src, format!("{label} (ones)"), KernelBody::Loop(nest));
        let matrix = |buf: BufferId, offset: isize, ld: usize| Matrix {
            buf,
            dtype: DType::F32,
            offset: offset as usize,
            ld,
            batch_stride: 0,
        };
        let gemm = Gemm {
            batch: 1,
            m: rows,
            n: cols,
            k: n,
            ta: true,
            tb: false,
            a: matrix(ones, 0, rows),
            b: matrix(w.buf, w.offset, cols),
            c: matrix(out, 0, cols),
            alpha: 1.0,
            beta,
            n_limit: None,
            k_limit: None,
            pick: None,
            factors: None,
        };
        self.push(src, label, KernelBody::Gemm(gemm));
        true
    }

    /// The limit at the value of node `p`, a stored i32 of one element, if
    /// node `id`, which is scheduled now, can read it.
    fn limit(&self, p: NodeId, id: NodeId) -> Option<Limit> {
        if p >= id {
            return None;
        }
        match &self.vals[p.index()] {
            Val::View(w) if self.p.buffer(w.buf).dtype == DType::I32 => Some(Limit {
                buf: w.buf,
                offset: usize::try_from(w.offset).ok()?,
            }),
            _ => None,
        }
    }

    /// `v` as a view, materializing a constant.
    fn view_of(&mut self, v: &Val, ty: &TensorType, src: &Src, why: &str) -> View {
        match v {
            Val::View(w) => w.clone(),
            Val::Const(_) => View::whole(self.materialize(v, ty, src, why), &ty.shape),
            Val::Fused(_) => unreachable!("{FUSED_READERS}"),
            Val::Picked(_) => unreachable!("{PICKED_READERS}"),
        }
    }

    /// The buffer that holds the value `v` of node `a`, if `a` made it as a
    /// whole contiguous temp and the node being scheduled is the last reader
    /// of `a`. That node may then write over it. A `matmul_add` may have made
    /// it by adding to a buffer that died there.
    fn dying_temp(&self, a: NodeId, v: &Val) -> Option<BufferId> {
        let b = self.whole_temp(v, self.g.ty(a).dtype)?;
        let made = |a: NodeId| (self.made[a.index()]..self.made[a.index() + 1]).contains(&b.0);
        let mut first = a;
        while !made(first) && matches!(self.g.node(first).op, Op::MatMulAdd { .. }) {
            first = self.g.node(first).args[2];
        }
        (made(first) && self.last_read(a)).then_some(b)
    }

    /// Whether only the node being scheduled still reads `a`: every other
    /// reader is a matmul that has its kernel. Any other op may be fused
    /// into a later kernel or be a view of `a`. A matmul that reads `a` in f16
    /// reads a copy that is made once `a` does not change any more.
    fn last_read(&self, a: NodeId) -> bool {
        let others = self.uses[a.index()] - 1;
        let done = |i: usize| {
            matches!(self.g.nodes[i].op, Op::MatMul { .. })
                && !self.summed[i]
                && self.joins.place[i].is_none()
        };
        let reads = |i: usize| self.g.nodes[i].args.iter().filter(|&&n| n == a).count();
        let all = || (0..self.vals.len()).filter(|&i| done(i)).map(reads).sum();
        others == 0 || !self.half.contains(&a.index()) && others == all()
    }

    /// The buffer of `v` if it is a whole contiguous temp buffer of
    /// `dtype`.
    fn whole_temp(&self, v: &Val, dtype: DType) -> Option<BufferId> {
        match v {
            Val::View(w)
                if w.offset == 0
                    && w.is_contiguous()
                    && self.p.buffer(w.buf).kind == BufKind::Temp
                    && self.p.buffer(w.buf).dtype == dtype
                    && self.p.buffer(w.buf).elems == w.shape.iter().product::<usize>() =>
            {
                Some(w.buf)
            }
            _ => None,
        }
    }

    fn node(&mut self, id: NodeId, n: &Node) -> Val {
        let g = self.g;
        let src = Src {
            origin: n.origin.clone(),
            nodes: vec![id],
        };
        let ty = &n.ty;
        let args: Vec<Val> = n
            .args
            .iter()
            .map(|a| self.vals[a.index()].clone())
            .collect();
        let arg = |k: usize| args[k].clone();
        let aty = |k: usize| g.ty(n.args[k]);
        let label = || format!("{} {ty}", n.op.name());
        let name = || format!("n{}", id.0);
        let out_dt = cdt(ty.dtype);
        let ew_view = |b: BufferId| Val::View(View::whole(b, &ty.shape));
        match &n.op {
            Op::Param(i) => Val::View(self.persistent_view(Persistent::Param(*i))),
            Op::State(i) => Val::View(self.persistent_view(Persistent::State(*i))),
            Op::Input(i) => Val::View(View::whole(self.p.inputs[*i as usize], &ty.shape)),
            Op::Scalar(i) => Val::View(View::whole(self.p.scalars[*i as usize], &[])),
            Op::Const(v) => Val::Const(*v),
            Op::Iota { axis } => {
                let axis = *axis;
                ew_view(self.ew(&src, label(), name(), ty, |lb| {
                    let i = lb.def(DType::I32, Inst::Index(axis));
                    if out_dt == DType::I32 {
                        i
                    } else {
                        lb.def(out_dt, Inst::Cast(i))
                    }
                }))
            }
            // Every load widens a bf16, f16 or i8 element to f32 exactly,
            // so a cast from a stored narrow value to f32 is that value.
            Op::Cast if narrow(aty(0).dtype) && ty.dtype == DType::F32 => match arg(0) {
                Val::View(w) => Val::View(w),
                _ => unreachable!("bf16, f16 and i8 values are stored"),
            },
            // Its GEMM runs where a sum adds it.
            _ if self.summed[id.index()] => Val::Const(f64::NAN),
            // The last product of its join holds the sum of them all.
            _ if self.joins.zero(id) => Val::Const(0.0),
            _ if self.passed[id.index()].is_some() => {
                self.vals[self.passed[id.index()].unwrap().index()].clone()
            }
            // The GEMMs that read it scale their products.
            _ if self.scales[id.index()].is_some() => {
                let (v, _) = self.scales[id.index()].unwrap();
                self.vals[v.index()].clone()
            }
            Op::Binary(BinaryOp::Add) if self.sums[id.index()].is_some() => {
                let sum = self.sums[id.index()].unwrap();
                let acc = self.vals[sum.acc.index()].clone();
                let acc = (self.whole_temp(&acc, DType::F32))
                    .expect("a GEMM stores its products in a buffer of their own");
                let product = g.node(sum.product);
                let src = Src {
                    origin: product.origin.clone(),
                    nodes: (sum.product.0..=id.0)
                        .map(NodeId)
                        .filter(|&n| n == sum.product || Some(n) == sum.scaled || n == id)
                        .collect(),
                };
                Val::View(self.matmul(sum.product, product, &src, Some((acc, sum.scale))))
            }
            // A GPU may fuse a mask, as an elementwise op. For a CPU it
            // has a kernel of its own.
            Op::CausalMask { fill, window } if !self.target.gpu() => {
                let (x, xd, r) = (arg(0), aty(0).dtype, ty.rank());
                ew_view(self.ew(&src, label(), name(), ty, |lb| {
                    lb.masked(r - 2, *fill, *window, out_dt, |lb| lb.load_same(&x, xd))
                }))
            }
            Op::Unary(_)
            | Op::Binary(_)
            | Op::Where
            | Op::Cast
            | Op::SoftmaxBwd
            | Op::CausalMask { .. } => {
                let op = match n.op {
                    Op::Unary(u) => EwOp::Unary(u),
                    Op::Binary(b) => EwOp::Binary(b),
                    Op::Where => EwOp::Where,
                    Op::SoftmaxBwd => EwOp::SoftmaxBwd,
                    Op::CausalMask { fill, window } => EwOp::Mask {
                        row: ty.rank() - 2,
                        fill,
                        window,
                    },
                    _ => EwOp::Cast,
                };
                let f = fused(op, &args, &n.args, g, out_dt, id);
                if self.fuse[id.index()] {
                    return f;
                }
                let b = self.compute(&f, ty, &src, label(), name());
                // A value computed again was checked the first time.
                let first = matches!(n.origin.phase, Phase::Forward | Phase::Backward);
                if self.lora && ty.dtype == DType::F16 && first {
                    check(self.p.kernels.last_mut().expect("just pushed"), b);
                }
                ew_view(b)
            }
            Op::StopGradient => {
                unreachable!("autodiff and `eval_mode` make each stop_gradient a reshape")
            }
            Op::Reshape => match arg(0) {
                Val::Const(c) => Val::Const(c),
                Val::Fused(f) => {
                    let args = f.args.iter().map(|(a, d)| (squeezed(a, &ty.shape), *d));
                    Val::Fused(Rc::new(Fused {
                        op: f.op.clone(),
                        args: args.collect(),
                        out: f.out,
                        id: f.id,
                    }))
                }
                Val::View(w) if w.is_contiguous() => Val::View(View {
                    shape: ty.shape.clone(),
                    strides: contiguous(&ty.shape),
                    ..w
                }),
                v => {
                    // CUDA has such views that are worth keeping, the
                    // columns of joined matmuls, and a chip has no room for
                    // a copy. Other targets copy as before, so their plans
                    // stay as they are.
                    let view = match &v {
                        Val::View(w) if self.target.cuda() || self.target == Target::Chip => {
                            w.reshaped(&ty.shape)
                        }
                        _ => None,
                    };
                    match view {
                        Some(w) => Val::View(w),
                        None => ew_view(self.materialize(&v, aty(0), &src, "reshape")),
                    }
                }
            },
            Op::Permute(perm) => match arg(0) {
                Val::Const(c) => Val::Const(c),
                Val::Fused(_) => unreachable!("{FUSED_READERS}"),
                Val::Picked(_) => unreachable!("{PICKED_READERS}"),
                Val::View(w) => Val::View(View {
                    shape: perm.iter().map(|&p| w.shape[p]).collect(),
                    strides: perm.iter().map(|&p| w.strides[p]).collect(),
                    ..w
                }),
            },
            Op::Broadcast => match arg(0) {
                Val::Const(c) => Val::Const(c),
                Val::Fused(_) => unreachable!("{FUSED_READERS}"),
                Val::Picked(_) => unreachable!("{PICKED_READERS}"),
                Val::View(w) => {
                    let (r, xr) = (ty.rank(), w.shape.len());
                    let strides = (0..r)
                        .map(|k| match k.checked_sub(r - xr) {
                            Some(xk) if w.shape[xk] == ty.shape[k] => w.strides[xk],
                            _ => 0,
                        })
                        .collect();
                    Val::View(View {
                        shape: ty.shape.clone(),
                        strides,
                        ..w
                    })
                }
            },
            Op::Slice { start, .. } => match arg(0) {
                Val::Const(c) => Val::Const(c),
                Val::Fused(_) => unreachable!("{FUSED_READERS}"),
                Val::Picked(_) => unreachable!("{PICKED_READERS}"),
                Val::View(w) => Val::View(View {
                    offset: w.offset
                        + start
                            .iter()
                            .zip(&w.strides)
                            .map(|(&s, &st)| s as isize * st)
                            .sum::<isize>(),
                    shape: ty.shape.clone(),
                    ..w
                }),
            },
            Op::Pad { start } if self.fuse[id.index()] => {
                let end = start.iter().zip(&aty(0).shape).map(|(s, d)| s + d);
                let op = EwOp::Pad {
                    start: start.clone(),
                    end: end.collect(),
                };
                fused(op, &args, &n.args, g, out_dt, id)
            }
            Op::Pad { start } => {
                let parts = [(arg(0), aty(0), start.clone())];
                ew_view(self.place(&src, label(), name(), ty, true, &parts))
            }
            Op::Concat { axis } => {
                let mut at = 0;
                let mut parts = Vec::new();
                for (k, v) in args.iter().enumerate() {
                    let mut start = vec![0; ty.rank()];
                    start[*axis] = at;
                    at += aty(k).shape[*axis];
                    parts.push((v.clone(), aty(k), start));
                }
                ew_view(self.place(&src, label(), name(), ty, false, &parts))
            }
            Op::Reduce { axes, keep, .. } if self.fuse[id.index()] => Val::Fused(Rc::new(Fused {
                op: EwOp::Sum,
                args: (terms(&arg(0), &aty(0).shape, axes, *keep).into_iter())
                    .map(|x| (x, aty(0).dtype))
                    .collect(),
                out: out_dt,
                id,
            })),
            Op::Reduce { op, axes, .. } => {
                let (x, xty) = (arg(0), aty(0));
                let kept: Vec<usize> = (0..xty.rank()).filter(|k| !axes.contains(k)).collect();
                let outer: Vec<usize> = kept.iter().map(|&k| xty.shape[k]).collect();
                let inner: Vec<usize> = axes.iter().map(|&k| xty.shape[k]).collect();
                let out = self.temp(name(), ty, &src.origin);
                let mut lb = Lb::default();
                if *op == ReduceOp::Sum
                    && xty.dtype == DType::F32
                    && self.target == Target::Cpu
                    && (outer.len() == 1 || matches!(x, Val::View(_)))
                    && walks_kept(&x, &xty.shape, axes)
                {
                    // Summing over leading axes, such as a bias gradient over
                    // the batch. Reading `x` in memory order and adding each
                    // element into its output keeps the order of additions
                    // of every output, so the results do not change. A GPU
                    // reads in order across threads instead and keeps the
                    // reduction. So does a fused value with several kept
                    // axes: the C backend computes many of its sums side by
                    // side and on all threads.
                    let os = contiguous(&outer);
                    lb.pass(outer.clone());
                    let z = lb.def(DType::F32, Inst::Const(0.0));
                    lb.store(access(out, 0, os.clone()), z, false);
                    lb.pass(inner.iter().chain(&outer).copied().collect());
                    let v = lb.load(&x, xty.dtype, |w| {
                        axes.iter().chain(&kept).map(|&k| w.strides[k]).collect()
                    });
                    let mut st = vec![0; axes.len()];
                    st.extend(os);
                    lb.store(access(out, 0, st), v, true);
                    self.push(&src, label(), KernelBody::Loop(lb.finish(vec![], false)));
                    return ew_view(out);
                }
                lb.pass(inner);
                let v = lb.load(&x, xty.dtype, |w| {
                    kept.iter().chain(axes).map(|&k| w.strides[k]).collect()
                });
                let acc = lb.reduce(*op, v);
                lb.pass(vec![]);
                lb.store(access(out, 0, contiguous(&outer)), acc, false);
                self.push(&src, label(), KernelBody::Loop(lb.finish(outer, true)));
                ew_view(out)
            }
            // The sums go on in the accumulator's buffer, or in a copy of it
            // if something else may still read it.
            Op::MatMulAdd { .. } => {
                let acc = (self.dying_temp(n.args[2], &args[2]))
                    .unwrap_or_else(|| self.materialize(&args[2], ty, &src, "matmul_add"));
                Val::View(self.matmul(id, n, &src, Some((acc, 1.0))))
            }
            Op::MatMul { .. } => Val::View(match self.joins.place[id.index()] {
                Some((_, Role::Down | Role::Weight, _)) => self.joined(id, n, &src),
                _ => self.matmul(id, n, &src, None),
            }),
            Op::DecayMul { .. } | Op::DecaySolve { .. } => {
                ew_view(self.decay(n, &args, &src, label(), name()))
            }
            Op::Conv2d { .. } | Op::Conv2dInputBwd { .. } | Op::Conv2dWeightBwd { .. } => {
                ew_view(match self.target {
                    Target::Cpu => self.conv(n, &args, &src, label(), name()),
                    _ => self.conv2d(n, &args, &src, label(), name()),
                })
            }
            Op::Gather { .. } if self.picked[id.index()] => {
                let table = self.view_of(&arg(0), aty(0), &src, "gather");
                let idx = self.view_of(&arg(1), aty(1), &src, "gather");
                Val::Picked(Rc::new(Picked { table, idx }))
            }
            Op::Gather { axis } => {
                let axis = *axis;
                let (tty, ity) = (aty(0), aty(1));
                let t = self.view_of(&arg(0), tty, &src, "gather");
                let idx = arg(1);
                let (q, suffix) = (ity.rank(), tty.rank() - axis - 1);
                ew_view(self.ew(&src, label(), name(), ty, |lb| {
                    let i = lb.load(&idx, DType::I32, |w| {
                        let mut s = vec![0; axis];
                        s.extend(&w.strides);
                        s.extend(vec![0; suffix]);
                        s
                    });
                    let mut strides = t.strides[..axis].to_vec();
                    strides.extend(vec![0; q]);
                    strides.extend(&t.strides[axis + 1..]);
                    let index = Some(Indexed {
                        reg: i,
                        stride: t.strides[axis],
                        bound: t.shape[axis],
                    });
                    let acc = Access {
                        index,
                        ..access(t.buf, t.offset, strides)
                    };
                    lb.def(out_dt, Inst::Load(acc))
                }))
            }
            Op::PutAlongAxis { axis } => Val::View(self.put(id, n, *axis, &src, label())),
            Op::ScatterAdd { axis, acc: has_acc } => {
                let axis = *axis;
                let (sty, ity) = (aty(0), aty(1));
                let (x, idx) = (arg(0), arg(1));
                let (q, suffix) = (ity.rank(), ty.rank() - axis - 1);
                // The sum starts from 0 or from the accumulator, which it
                // adds to in place when nothing else reads it.
                let (out, init) = match *has_acc {
                    false => (self.temp(name(), ty, &src.origin), Some(Val::Const(0.0))),
                    true => match self.dying_temp(n.args[2], &args[2]) {
                        Some(b) => (b, None),
                        None => (self.temp(name(), ty, &src.origin), Some(arg(2))),
                    },
                };
                let beta = match &init {
                    None => Some(1.0),
                    Some(Val::Const(_)) if !has_acc => Some(0.0),
                    Some(_) => None,
                };
                if let Some(beta) = beta
                    && self.target.cuda()
                    && axis == 0
                    && suffix > 0
                    && self.sum_by_matmul(&x, (&idx, ity), (out, ty, beta), &src, label())
                {
                    return ew_view(out);
                }
                let os = contiguous(&ty.shape);
                let mut lb = Lb::default();
                if self.target.gpu() {
                    // Each outer iteration owns one position on the axes
                    // around the indexed one and adds the rows of `x` to
                    // it in order, so the results do not change.
                    let around: Vec<usize> = (0..axis).chain(axis + q..axis + q + suffix).collect();
                    let outer: Vec<usize> = around.iter().map(|&k| sty.shape[k]).collect();
                    let mut ost = os[..axis].to_vec();
                    ost.extend(&os[axis + 1..]);
                    if let Some(init) = &init {
                        lb.pass(vec![ty.shape[axis]]);
                        let z = lb.load(init, ty.dtype, |w| {
                            let mut s = w.strides[..axis].to_vec();
                            s.extend(&w.strides[axis + 1..]);
                            s.push(w.strides[axis]);
                            s
                        });
                        let mut st = ost.clone();
                        st.push(os[axis]);
                        lb.store(access(out, 0, st), z, false);
                    }
                    lb.pass(ity.shape.clone());
                    let order: Vec<usize> = around.iter().copied().chain(axis..axis + q).collect();
                    let v = lb.load(&x, sty.dtype, |w| {
                        order.iter().map(|&k| w.strides[k]).collect()
                    });
                    let i = lb.load(&idx, DType::I32, |w| {
                        let mut s = vec![0; around.len()];
                        s.extend(&w.strides);
                        s
                    });
                    let mut st = ost;
                    st.extend(vec![0; q]);
                    let index = Some(Indexed {
                        reg: i,
                        stride: os[axis],
                        bound: ty.shape[axis],
                    });
                    let acc = Access {
                        index,
                        ..access(out, 0, st)
                    };
                    lb.store(acc, v, true);
                    self.push(&src, label(), KernelBody::Loop(lb.finish(outer, true)));
                    return ew_view(out);
                }
                if let Some(init) = &init {
                    lb.pass(ty.shape.clone());
                    let z = lb.load_same(init, ty.dtype);
                    lb.store(access(out, 0, os.clone()), z, false);
                }
                lb.pass(sty.shape.clone());
                let v = lb.load_same(&x, sty.dtype);
                let i = lb.load(&idx, DType::I32, |w| {
                    let mut s = vec![0; axis];
                    s.extend(&w.strides);
                    s.extend(vec![0; suffix]);
                    s
                });
                let mut strides = os[..axis].to_vec();
                strides.extend(vec![0; q]);
                strides.extend(&os[axis + 1..]);
                let index = Some(Indexed {
                    reg: i,
                    stride: os[axis],
                    bound: ty.shape[axis],
                });
                let acc = Access {
                    index,
                    ..access(out, 0, strides)
                };
                lb.store(acc, v, true);
                self.push(&src, label(), KernelBody::Loop(lb.finish(vec![], false)));
                ew_view(out)
            }
            Op::Softmax => {
                let (x, xd) = (arg(0), aty(0).dtype);
                let (outer, n_) = rows(&ty.shape);
                let out = self.temp(name(), ty, &src.origin);
                let os = contiguous(&ty.shape);
                let limit = masked_softmax(g, id).and_then(|p| self.limit(p, id));
                let mut lb = Lb::default();
                lb.pass(vec![n_]);
                let v = lb.load_same(&x, xd);
                let m = lb.reduce(ReduceOp::Max, v);
                lb.pass(vec![n_]);
                let v = lb.load_same(&x, xd);
                let d = lb.bin(BinaryOp::Sub, v, m);
                let e = lb.un(UnaryOp::Exp, d);
                let s = lb.wide_sum(e);
                lb.store(access(out, 0, os.clone()), e, false);
                lb.pass(vec![n_]);
                let e = lb.def(out_dt, Inst::Load(access(out, 0, os.clone())));
                let y = lb.bin(BinaryOp::Div, e, s);
                lb.store(access(out, 0, os), y, false);
                for pass in &mut lb.passes {
                    pass.limit = limit;
                }
                self.push(&src, label(), KernelBody::Loop(lb.finish(outer, true)));
                ew_view(out)
            }
            Op::SoftmaxXent { classes } => {
                let (lty, tg) = (aty(0), arg(1));
                let lg = self.view_of(&arg(0), lty, &src, "softmax_xent");
                let (outer, rs, sv) = row_view(&lg);
                let c = *classes;
                let out = self.temp(name(), ty, &src.origin);
                let mut lb = Lb::default();
                let (m, s, _) = max_sum_exp(&mut lb, &lg, lty.dtype, c);
                lb.pass(vec![]);
                let t = lb.load_same(&tg, DType::I32);
                let xt = lb.def(
                    out_dt,
                    Inst::Load(Access {
                        index: Some(Indexed {
                            reg: t,
                            stride: sv,
                            bound: c,
                        }),
                        ..access(lg.buf, lg.offset, rs)
                    }),
                );
                let ls = lb.un(UnaryOp::Log, s);
                let a = lb.bin(BinaryOp::Add, m, ls);
                let o = lb.bin(BinaryOp::Sub, a, xt);
                lb.store(access(out, 0, contiguous(&outer)), o, false);
                // On a GPU with CUDA the gradient reads the maximum and the
                // sum of each row here and needs no pass of its own for them.
                // Reading the logits is all the time that it takes there.
                if self.losses.contains(&Some(id)) {
                    let two = TensorType::new(out_dt, [&outer[..], &[2]].concat());
                    let sums = self.temp(format!("sums of {}", name()), &two, &src.origin);
                    let (_, strides, _) = row_view(&View::whole(sums, &two.shape));
                    lb.store(access(sums, 0, strides.clone()), m, false);
                    lb.store(access(sums, 1, strides), s, false);
                    self.row_sums.insert(id, sums);
                }
                self.push(&src, label(), KernelBody::Loop(lb.finish(outer, true)));
                ew_view(out)
            }
            Op::SoftmaxXentBwd { classes } => {
                let (lty, tg, dl) = (aty(0), arg(1), arg(2));
                let lg = self.view_of(&arg(0), lty, &src, "softmax_xent_bwd");
                let (outer, rs, sv) = row_view(&lg);
                let (c, v) = (*classes, *ty.shape.last().unwrap());
                let out = self.temp(name(), ty, &src.origin);
                let os = contiguous(&ty.shape);
                let with_zero = |w: &View| {
                    let mut s = w.strides.clone();
                    s.push(0);
                    s
                };
                let mut lb = Lb::default();
                // Range check of the targets, as an indexed load.
                lb.pass(vec![]);
                let t = lb.load_same(&tg, DType::I32);
                let chk = Access {
                    index: Some(Indexed {
                        reg: t,
                        stride: sv,
                        bound: c,
                    }),
                    ..access(lg.buf, lg.offset, rs)
                };
                lb.def(out_dt, Inst::Load(chk));
                let known = self.losses[id.index()].map(|l| {
                    let two = [&outer[..], &[2]].concat();
                    let (_, strides, _) = row_view(&View::whole(self.row_sums[&l], &two));
                    let [m, s] = [0, 1].map(|at| {
                        let at = access(self.row_sums[&l], at, strides.clone());
                        lb.def(out_dt, Inst::Load(at))
                    });
                    let by = lb.load_same(&dl, lty.dtype);
                    // Sums of one value, which the next pass can read.
                    [m, s, by].map(|r| lb.reduce(ReduceOp::Sum, r))
                });
                // As a softmax, the pass that sums the exps keeps them in
                // the output and the next pass divides them. Computing
                // them again there is slow for a large vocabulary. The
                // output is f32, since `check_dtypes` lets only casts and
                // views make a narrow value, so no exp is rounded there.
                let p = match known {
                    Some([m, s, _]) => {
                        lb.pass(vec![c]);
                        let x = lb.load_same(&Val::View(lg), lty.dtype);
                        let d = lb.bin(BinaryOp::Sub, x, m);
                        let e = lb.un(UnaryOp::Exp, d);
                        lb.bin(BinaryOp::Div, e, s)
                    }
                    None => {
                        let (_, s, e) = max_sum_exp(&mut lb, &lg, lty.dtype, c);
                        lb.store(access(out, 0, os.clone()), e, false);
                        lb.pass(vec![c]);
                        let e = lb.def(out_dt, Inst::Load(access(out, 0, os.clone())));
                        lb.bin(BinaryOp::Div, e, s)
                    }
                };
                let t = lb.load(&tg, DType::I32, with_zero);
                let j = lb.def(DType::I32, Inst::Index(outer.len()));
                let hit = lb.bin(BinaryOp::Eq, j, t);
                let one = lb.def(out_dt, Inst::Const(1.0));
                let pm = lb.bin(BinaryOp::Sub, p, one);
                let q = lb.def(out_dt, Inst::Select(hit, pm, p));
                let dd = match known {
                    Some([.., by]) => by,
                    None => lb.load(&dl, lty.dtype, with_zero),
                };
                let o = lb.bin(BinaryOp::Mul, q, dd);
                lb.store(access(out, 0, os.clone()), o, false);
                if v > c {
                    lb.pass(vec![v - c]);
                    let z = lb.def(out_dt, Inst::Const(0.0));
                    lb.store(access(out, c as isize, os), z, false);
                }
                self.push(&src, label(), KernelBody::Loop(lb.finish(outer, true)));
                ew_view(out)
            }
            Op::Random { seed } => {
                let (step, run, seed, rank) = (arg(0), arg(1), *seed, ty.rank());
                let strides = contiguous(&ty.shape);
                ew_view(self.ew(&src, label(), name(), ty, |lb| {
                    let mut int = |v: &Val| {
                        let f = lb.load(v, DType::F32, |_| vec![0; rank]);
                        lb.def(DType::I32, Inst::Cast(f))
                    };
                    let (step, run) = (int(&step), int(&run));
                    let bits = lb.def(
                        DType::I32,
                        Inst::Random {
                            seed,
                            run,
                            step,
                            strides,
                        },
                    );
                    let f = lb.def(out_dt, Inst::Cast(bits));
                    let unit = lb.def(out_dt, Inst::Const(1.0 / (1u32 << 24) as f64));
                    lb.bin(BinaryOp::Mul, f, unit)
                }))
            }
            Op::Dropout { p, seed } => {
                let (x, xd, step, run) = (arg(0), aty(0).dtype, arg(1), arg(2));
                let (p, seed, rank) = (*p, *seed, ty.rank());
                let strides = contiguous(&ty.shape);
                // The mask comes from the element's index, not from memory,
                // so the kernel has no mask buffer.
                ew_view(self.ew(&src, label(), name(), ty, |lb| {
                    let mut int = |v: &Val| {
                        let f = lb.load(v, DType::F32, |_| vec![0; rank]);
                        lb.def(DType::I32, Inst::Cast(f))
                    };
                    let (step, run) = (int(&step), int(&run));
                    let bits = lb.def(
                        DType::I32,
                        Inst::Random {
                            seed,
                            run,
                            step,
                            strides,
                        },
                    );
                    let min = lb.def(DType::I32, Inst::Const(dropout::threshold(p) as f64));
                    let keep = lb.bin(BinaryOp::Ge, bits, min);
                    let v = lb.load_same(&x, xd);
                    let s = lb.def(out_dt, Inst::Const(dropout::scale(p)));
                    let scaled = lb.bin(BinaryOp::Mul, v, s);
                    let zero = lb.def(out_dt, Inst::Const(0.0));
                    lb.def(out_dt, Inst::Select(keep, scaled, zero))
                }))
            }
        }
    }

    /// The indices `idx`, of type `ity`, that pick among the `bound`
    /// matrices of a table, as a GEMM reads them: one for each batch, a
    /// fixed number of elements apart. Indices that are not stored that
    /// way are copied.
    fn pick(&mut self, idx: &View, ity: &TensorType, bound: usize, src: &Src) -> Pick {
        let stored = self.p.buffer(idx.buf).dtype == DType::I32;
        let at = (batch_stride(&idx.shape, &idx.strides)).zip(usize::try_from(idx.offset).ok());
        let (buf, offset, stride) = match at {
            Some((stride, offset)) if stored => (idx.buf, offset, stride),
            _ => {
                let buf = self.materialize(&Val::View(idx.clone()), ity, src, "matmul");
                (buf, 0, 1)
            }
        };
        Pick {
            buf,
            offset,
            stride,
            bound,
            among: bound,
        }
    }

    /// A GEMM operand for `v` of type `ty` (`[..batch, rows, cols]`), stored
    /// transposed if `trans`: where it lies if a GEMM can read it there (see
    /// [`Sched::stored`]) and else a copy. Returns the matrix and the
    /// transpose flag to use.
    fn matrix(
        &mut self,
        v: &Val,
        ty: &TensorType,
        trans: bool,
        is_b: bool,
        src: &Src,
    ) -> (Matrix, bool) {
        if let Some(m) = self.stored(v, ty, trans, is_b) {
            return m;
        }
        let r = ty.rank();
        let (rows, cols) = (ty.shape[r - 2], ty.shape[r - 1]);
        let buf = self.materialize(v, ty, src, "matmul");
        let m = Matrix {
            buf,
            dtype: self.p.buffer(buf).dtype,
            offset: 0,
            ld: cols,
            batch_stride: if r > 2 { rows * cols } else { 0 },
        };
        (m, trans)
    }

    /// The operand of [`Sched::matrix`] where it lies, if a GEMM can read it
    /// there: a strided view that is a row-major matrix or its transpose
    /// with one batch stride. A view of a bf16 or f16 buffer is not, unless
    /// it is `B` (`is_b`) and a param stored in bf16, q8 or q4, which the
    /// GEMM reads as it is, or a temp in f16 of a LoRA step for CUDA. A quantized B must start each row as stored, and
    /// each batch, at a block.
    fn stored(&self, v: &Val, ty: &TensorType, trans: bool, is_b: bool) -> Option<(Matrix, bool)> {
        let r = ty.rank();
        let (rows, cols) = (ty.shape[r - 2], ty.shape[r - 1]);
        // A GEMM reads a bf16, q8 or q4 weight as it is, and on a GPU an
        // f16 B, such as a KV cache.
        let readable = |b: &Buffer| {
            let narrow = b.dtype == DType::BF16 || b.dtype.is_quantized();
            let f16 = b.dtype == DType::F16 && self.target.gpu();
            let half = b.dtype == DType::F16 && self.lora && b.kind == BufKind::Temp;
            b.dtype == ty.dtype || half || (is_b && (b.kind == BufKind::Param && narrow || f16))
        };
        if let Val::View(w) = v
            && readable(self.p.buffer(w.buf))
        {
            let dtype = self.p.buffer(w.buf).dtype;
            let (mut sr, mut sc) = (w.strides[r - 2], w.strides[r - 1]);
            if cols == 1 {
                sc = 1;
            }
            if rows == 1 {
                sr = cols as isize;
            }
            let bs = batch_stride(&w.shape[..r - 2], &w.strides[..r - 2]);
            if let (Some(bs), Ok(offset)) = (bs, usize::try_from(w.offset)) {
                let m = |ld: isize| Matrix {
                    buf: w.buf,
                    dtype,
                    offset,
                    ld: ld as usize,
                    batch_stride: bs,
                };
                let at_blocks = |ld: isize| {
                    let q = dtype.block() as isize;
                    !dtype.is_quantized()
                        || (offset as isize % q == 0 && ld % q == 0 && bs as isize % q == 0)
                };
                if sc == 1 && sr >= cols as isize && at_blocks(sr) {
                    return Some((m(sr), trans));
                }
                if sr == 1 && sc >= rows as isize && at_blocks(sc) {
                    return Some((m(sc), !trans));
                }
            }
        }
        None
    }

    fn outputs(&mut self) {
        let g = self.g;
        for o in &g.outputs {
            let v = self.vals[o.node.index()].clone();
            let buf = match self.whole_temp(&v, g.ty(o.node).dtype) {
                Some(b) => b,
                None => {
                    let src = Src {
                        origin: g.node(o.node).origin.clone(),
                        nodes: vec![o.node],
                    };
                    let why = format!("output {}", o.name);
                    self.materialize(&v, g.ty(o.node), &src, &why)
                }
            };
            self.p.outputs.push((o.name.clone(), buf));
        }
    }

    /// Updates take effect after every node has read the old values: each
    /// new value is first made a whole temp buffer, then all are copied into
    /// the persistent buffers at the end of the step.
    fn updates(&mut self) {
        let g = self.g;
        // A put in place already wrote its state, but no other one that gets
        // the same value.
        let written = |u: &Update| {
            let put = g.node(u.value);
            let state = |i| u.target == Persistent::State(i);
            self.in_place[u.value.index()]
                && matches!(g.node(put.args[0]).op, Op::State(i) if state(i))
        };
        let updates: Vec<_> = g.updates.iter().filter(|u| !written(u)).collect();
        let srcs: Vec<(BufferId, Src, String)> = updates
            .iter()
            .map(|u| {
                let name = match u.target {
                    Persistent::Param(i) => &g.params[i as usize].name,
                    Persistent::State(i) => &g.states[i as usize].name,
                };
                let src = Src {
                    origin: g.node(u.value).origin.clone(),
                    nodes: vec![u.value],
                };
                let v = self.vals[u.value.index()].clone();
                let buf = match self.whole_temp(&v, g.ty(u.value).dtype) {
                    Some(b) => b,
                    None => {
                        let why = format!("update {name}");
                        self.materialize(&v, g.ty(u.value), &src, &why)
                    }
                };
                (buf, src, name.clone())
            })
            .collect();
        for (u, (buf, src, name)) in updates.into_iter().zip(srcs) {
            let ty = g.ty(u.value);
            let dst = self.persistent_view(u.target);
            let (outer, inner) = ew_split(&ty.shape);
            let mut lb = Lb::default();
            lb.pass(inner);
            let v = lb.load_same(&Val::View(View::whole(buf, &ty.shape)), ty.dtype);
            lb.store(access(dst.buf, dst.offset, dst.strides), v, false);
            let label = format!("update {name}");
            self.push(&src, label, KernelBody::Loop(lb.finish(outer, true)));
        }
    }
}

/// The fused op `op` of node `id` over `args`, the values of the nodes
/// `ids`, with a result of compute dtype `out`.
fn fused(op: EwOp, args: &[Val], ids: &[NodeId], g: &Graph, out: DType, id: NodeId) -> Val {
    Val::Fused(Rc::new(Fused {
        op,
        args: (args.iter().zip(ids))
            .map(|(a, &i)| (a.clone(), g.ty(i).dtype))
            .collect(),
        out,
        id,
    }))
}

/// The bounds of the boxes that the pads fused into `v`, a value at `at`
/// of a kernel's loops, cut those loops into: for each axis, the starts
/// and ends of the pads on it, added to `cuts`. `seen` holds the fused ops
/// already visited and where.
fn cut(
    v: &Val,
    at: &[usize],
    cuts: &mut [Vec<usize>],
    seen: &mut HashSet<(*const Fused, Vec<usize>)>,
) {
    let Val::Fused(f) = v else { return };
    if !seen.insert((Rc::as_ptr(f), at.to_vec())) {
        return;
    }
    match &f.op {
        EwOp::Pad { start, end } => {
            for (k, c) in cuts.iter_mut().enumerate() {
                c.extend([at[k] + start[k], at[k] + end[k]]);
            }
            let inner: Vec<usize> = at.iter().zip(start).map(|(a, s)| a + s).collect();
            cut(&f.args[0].0, &inner, cuts, seen);
        }
        _ => f.args.iter().for_each(|(a, _)| cut(a, at, cuts, seen)),
    }
}

/// The part of `v` in the box of `shape` at `at` of its loops, a box that
/// lies inside or outside of each pad that `v` reads. A pad is its
/// argument inside and zeros outside. `done` holds the parts of fused ops
/// already made for the box and where they start.
fn boxed(
    v: &Val,
    at: &[usize],
    shape: &[usize],
    done: &mut HashMap<(*const Fused, Vec<usize>), Val>,
) -> Val {
    match v {
        Val::Const(c) => Val::Const(*c),
        Val::View(w) => Val::View(View {
            offset: w.offset
                + (at.iter().zip(&w.strides))
                    .map(|(&a, &st)| a as isize * st)
                    .sum::<isize>(),
            shape: shape.to_vec(),
            ..w.clone()
        }),
        Val::Fused(f) => {
            let key = (Rc::as_ptr(f), at.to_vec());
            if let Some(v) = done.get(&key) {
                return v.clone();
            }
            let part = match &f.op {
                EwOp::Pad { start, end } => {
                    let r = 0..at.len();
                    let inside = r
                        .clone()
                        .all(|k| start[k] <= at[k] && at[k] + shape[k] <= end[k]);
                    let outside = r
                        .into_iter()
                        .any(|k| at[k] + shape[k] <= start[k] || end[k] <= at[k]);
                    debug_assert!(inside != outside, "a box lies across the edge of a pad");
                    if inside {
                        let inner: Vec<usize> = at.iter().zip(start).map(|(a, s)| a - s).collect();
                        boxed(&f.args[0].0, &inner, shape, done)
                    } else {
                        Val::Const(0.0)
                    }
                }
                op => Val::Fused(Rc::new(Fused {
                    op: op.clone(),
                    args: (f.args.iter())
                        .map(|(a, d)| (boxed(a, at, shape, done), *d))
                        .collect(),
                    out: f.out,
                    id: f.id,
                })),
            };
            done.insert(key, part.clone());
            part
        }
        Val::Picked(_) => unreachable!("{PICKED_READERS}"),
    }
}

/// The gradients of softmaxes fused into `v`, each once, added to `found`.
/// `seen` holds the fused ops already visited.
fn softmax_grads(v: &Val, found: &mut Vec<Rc<Fused>>, seen: &mut HashSet<*const Fused>) {
    let Val::Fused(f) = v else { return };
    if !seen.insert(Rc::as_ptr(f)) {
        return;
    }
    if matches!(f.op, EwOp::SoftmaxBwd) {
        found.push(f.clone());
    }
    (f.args.iter()).for_each(|(a, _)| softmax_grads(a, found, seen));
}

/// What a reduction of `x`, stored with `shape`, over `axes` adds up, in
/// order: one view of the shape of the result for each element.
fn terms(x: &Val, shape: &[usize], axes: &[usize], keep: bool) -> Vec<Val> {
    let sizes: Vec<usize> = axes.iter().map(|&a| shape[a]).collect();
    let n: usize = sizes.iter().product();
    let w = match x {
        Val::View(w) => w,
        Val::Const(c) => return vec![Val::Const(*c); n],
        Val::Fused(_) => unreachable!("{FUSED_READERS}"),
        Val::Picked(_) => unreachable!("{PICKED_READERS}"),
    };
    let dims = || (0..shape.len()).filter(|k| keep || !axes.contains(k));
    let of = |k: usize| match axes.contains(&k) {
        true => (1, 0),
        false => (shape[k], w.strides[k]),
    };
    let steps = contiguous_strides(&sizes);
    let term = |i: usize| {
        let at = (axes.iter().zip(&sizes).zip(&steps))
            .map(|((&a, n), step)| (i / step % n) as isize * w.strides[a]);
        Val::View(View {
            buf: w.buf,
            offset: w.offset + at.sum::<isize>(),
            shape: dims().map(|k| of(k).0).collect(),
            strides: dims().map(|k| of(k).1).collect(),
        })
    };
    (0..n).map(term).collect()
}

/// `v` as a value of `shape`, which has the dims of `v` apart from those of
/// size 1.
fn squeezed(v: &Val, shape: &[usize]) -> Val {
    let Val::View(w) = v else { return v.clone() };
    let mut kept = (w.shape.iter().zip(&w.strides)).filter(|(d, _)| **d != 1);
    let stride = |&d: &usize| match d {
        1 => 0,
        _ => *kept.next().expect("the same dims").1,
    };
    Val::View(View {
        strides: shape.iter().map(stride).collect(),
        shape: shape.to_vec(),
        ..w.clone()
    })
}

/// The matrix that fills `buf`, with `ld` columns.
fn whole(buf: BufferId, ld: usize) -> Matrix {
    Matrix {
        buf,
        dtype: DType::F32,
        offset: 0,
        ld,
        batch_stride: 0,
    }
}

/// The GEMM `c = op(a) @ op(b)` over `[batch, m, n, k]`, where each
/// operand comes with its transpose flag and `c` holds the rows of every
/// batch one after another.
fn gemm([batch, m, n, k]: [usize; 4], a: (Matrix, bool), b: (Matrix, bool), c: Matrix) -> Gemm {
    Gemm {
        batch,
        m,
        n,
        k,
        ta: a.1,
        tb: b.1,
        a: a.0,
        b: b.0,
        c: Matrix {
            batch_stride: m * c.ld,
            ..c
        },
        alpha: 1.0,
        beta: 0.0,
        n_limit: None,
        k_limit: None,
        pick: None,
        factors: None,
    }
}

/// `ty` with `cols` columns.
fn wide(ty: &TensorType, cols: usize) -> TensorType {
    let mut shape = ty.shape.clone();
    shape[ty.rank() - 1] = cols;
    ty.with_shape(shape)
}

/// The columns from `at` on of `buf`, a buffer of type `all`, that hold a
/// value of type `ty`, which has fewer columns.
fn columns(buf: BufferId, all: &TensorType, at: usize, ty: &TensorType) -> View {
    View {
        buf,
        offset: at as isize,
        shape: ty.shape.clone(),
        strides: contiguous(&all.shape),
    }
}

/// Outer dims and row length of a row kernel over the last axis.
fn rows(shape: &[usize]) -> (Vec<usize>, usize) {
    let (n, outer) = shape.split_last().expect("rank >= 1");
    (outer.to_vec(), *n)
}

/// Outer dims, outer strides and last-axis stride of a row view.
fn row_view(w: &View) -> (Vec<usize>, Vec<isize>, isize) {
    let r = w.shape.len();
    (
        w.shape[..r - 1].to_vec(),
        w.strides[..r - 1].to_vec(),
        w.strides[r - 1],
    )
}

/// Two passes over the first `c` columns of each row of `lg`: the row max
/// `m`, then `s = sum(exp(x - m))`. Returns `(m, s, e)`, where `e` is
/// `exp(x - m)` of the element that the second pass is at.
fn max_sum_exp(lb: &mut Lb, lg: &View, dtype: DType, c: usize) -> (Reg, Reg, Reg) {
    let lg = Val::View(lg.clone());
    lb.pass(vec![c]);
    let x = lb.load_same(&lg, dtype);
    let m = lb.reduce(ReduceOp::Max, x);
    lb.pass(vec![c]);
    let x = lb.load_same(&lg, dtype);
    let d = lb.bin(BinaryOp::Sub, x, m);
    let e = lb.un(UnaryOp::Exp, d);
    let s = lb.wide_sum(e);
    (m, s, e)
}

/// Folds the batch of a GEMM into its rows when the batches of `A` and `C`
/// follow each other row by row and `B` is shared, as in `x @ w.T` with `x`
/// of shape `[B, T, C]`. One larger product runs faster and each element
/// of `C` is still the product of the same row of `A` and column of `B`.
fn fold_batch(g: &mut Gemm) {
    if g.batch > 1
        && !g.ta
        && g.pick.is_none()
        && g.b.batch_stride == 0
        && g.a.batch_stride == g.m * g.a.ld
        && g.c.batch_stride == g.m * g.c.ld
    {
        g.m *= g.batch;
        g.batch = 1;
        g.a.batch_stride = 0;
        g.c.batch_stride = 0;
    }
}

/// The single stride that walks the flattened batch dims, if there is one.
/// Size-1 dims are ignored and an operand without batch dims (or with only
/// size-1 ones) has stride 0.
fn batch_stride(shape: &[usize], strides: &[isize]) -> Option<usize> {
    let dims: Vec<(usize, isize)> = shape
        .iter()
        .zip(strides)
        .filter(|(d, _)| **d > 1)
        .map(|(&d, &s)| (d, s))
        .collect();
    for w in dims.windows(2) {
        if w[0].1 != w[1].1 * w[1].0 as isize {
            return None;
        }
    }
    match dims.last() {
        None => Some(0),
        Some(&(_, s)) => usize::try_from(s).ok(),
    }
}
