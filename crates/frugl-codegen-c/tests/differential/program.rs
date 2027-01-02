//! A seeded generator of small valid programs in Graph IR.
//!
//! The generator computes every node in f64 while it builds the program. It
//! keeps a node only if its values are finite and not large, so that most
//! programs compare numbers and not NaN with NaN. A few programs are wild:
//! they keep every value.

use super::support::Rng;
use frugl_interp::{Env, Tensor, eval_op, round_to};
use frugl_ir::{
    BinaryOp, DType, Graph, Init, Leaf, NodeId, Op, Origin, ParamSource, Persistent, ReduceOp,
    TensorType, UnaryOp,
};
use std::collections::HashMap;

/// The values of every input at one step, by name.
pub type Feed = HashMap<String, Vec<f64>>;

/// Steps each program runs.
pub const STEPS: usize = 3;

#[derive(Clone)]
pub struct Program {
    pub seed: u64,
    pub graph: Graph,
    pub feeds: Vec<Feed>,
    /// Whether the graph has the scalar output `loss` to train on.
    pub trains: bool,
    /// Whether all values are small integers and small multiples of 1/8,
    /// which f32 adds without rounding in any order.
    pub exact: bool,
    /// Values of runtime scalars that a program of `.frugl` source names,
    /// such as its learning rate.
    pub scalars: Vec<(String, f64)>,
}

/// Random choices on top of the generator the other tests use.
impl Rng {
    pub fn seeded(seed: u64) -> Rng {
        let mut r = Rng(seed.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        (0..4).for_each(|_| _ = r.next());
        r
    }

    /// Uniform in `0..n`.
    pub fn pick(&mut self, n: usize) -> usize {
        ((self.next() >> 32) as usize) % n
    }

    /// True once in `n` times.
    pub fn one_in(&mut self, n: usize) -> bool {
        self.pick(n) == 0
    }

    pub fn of<T: Clone>(&mut self, xs: &[T]) -> T {
        xs[self.pick(xs.len())].clone()
    }
}

/// The largest magnitude of a value in a program that is not wild.
const LARGE: f64 = 1e3;

pub fn generate(seed: u64) -> Program {
    let mut rng = Rng::seeded(seed);
    let exact = rng.one_in(6);
    let mut b = Gen {
        wild: !exact && rng.one_in(10),
        most: if rng.one_in(25) { 40_000 } else { 1_500 },
        exact,
        seed,
        rng,
        g: Graph::default(),
        vals: Vec::new(),
        slopes: Vec::new(),
        pool: Vec::new(),
        feeds: vec![Feed::new(); STEPS],
        layer: None,
    };
    let trains = b.build();
    Program {
        seed,
        graph: b.g,
        feeds: b.feeds,
        trains,
        exact,
        scalars: Vec::new(),
    }
}

struct Gen {
    seed: u64,
    rng: Rng,
    g: Graph,
    /// The value of each node at the first step.
    vals: Vec<Tensor<f64>>,
    /// Whether each node carries a gradient.
    slopes: Vec<bool>,
    /// The nodes that later nodes may read.
    pool: Vec<NodeId>,
    feeds: Vec<Feed>,
    wild: bool,
    exact: bool,
    /// The most elements of a value.
    most: usize,
    layer: Option<u16>,
}

fn f32s(shape: &[usize]) -> TensorType {
    TensorType::new(DType::F32, shape)
}

impl Gen {
    fn ty(&self, x: NodeId) -> TensorType {
        self.g.ty(x).clone()
    }

    fn shape(&self, x: NodeId) -> Vec<usize> {
        self.g.ty(x).shape.clone()
    }

    /// Appends a node, or returns `None` if a value of it is too large.
    /// A node of the wrong type is a bug of the generator.
    fn push(&mut self, op: Op, args: &[NodeId], ty: Option<TensorType>) -> Option<NodeId> {
        let any = self.wild || matches!(op, Op::CausalMask { .. });
        let origin = Origin {
            layer: self.layer,
            ..Origin::default()
        };
        let name = op.name();
        let id = self
            .g
            .push(op.clone(), args, ty, origin)
            .unwrap_or_else(|e| panic!("the generator built a bad {name}: {e}"));
        let ty = self.ty(id);
        let val = match op.leaf() {
            Some(Leaf::Param(_)) => {
                let env = Env::<f64>::new(&self.g, self.seed);
                env.get(&self.g, op.leaf().unwrap()).unwrap()
            }
            Some(Leaf::State(s)) => {
                let init = &self.g.states[s as usize].init;
                frugl_interp::init_tensor(&ty, init, 0)
            }
            Some(Leaf::Input(i)) => {
                let name = &self.g.inputs[i as usize].name;
                Tensor::from_f64(ty.shape.clone(), &self.feeds[0][name])
            }
            Some(Leaf::Scalar(_)) => Tensor::from_f64([], &[1.0]),
            None => {
                let a: Vec<&Tensor<f64>> = args.iter().map(|a| &self.vals[a.index()]).collect();
                let mut v = eval_op(&op, &a, &ty)
                    .unwrap_or_else(|e| panic!("the generator built a bad {name}: {e}"));
                if matches!(ty.dtype, DType::BF16 | DType::F16) {
                    v.data.iter_mut().for_each(|x| *x = round_to(ty.dtype, *x));
                }
                v
            }
        };
        let large = |v: &f64| !v.is_finite() || v.abs() > LARGE;
        // The gradient has no value where a slope is infinite. An infinite
        // slope times a zero is NaN there, as in other frameworks. So is the
        // slope of a power of a negative number in the exponent.
        let at = |i: usize| self.vals[args[i].index()].data.iter().copied();
        let steep = match op {
            Op::Unary(UnaryOp::Sqrt) => at(0).any(|x| x == 0.0),
            Op::Binary(BinaryOp::Pow) => {
                let moves = self.slopes[args[1].index()];
                (at(0).zip(at(1))).any(|(x, z)| x == 0.0 && z != 0.0 && z < 1.0 || x < 0.0 && moves)
            }
            _ => false,
        };
        if steep
            || ty.elems() > self.most
            || !any && ty.dtype.is_float() && val.data.iter().any(large)
        {
            self.g.nodes.pop();
            return None;
        }
        let slope = ty.dtype.is_float()
            && (matches!(op, Op::Param(_)) && ty.dtype == DType::F32
                || args
                    .iter()
                    .any(|a| self.slopes[a.index()] && self.g.ty(*a).dtype.is_float()));
        self.vals.push(val);
        self.slopes.push(slope);
        Some(id)
    }

    fn op(&mut self, op: Op, args: &[NodeId]) -> Option<NodeId> {
        self.push(op, args, None)
    }

    fn typed(&mut self, op: Op, args: &[NodeId], ty: TensorType) -> Option<NodeId> {
        self.push(op, args, Some(ty))
    }

    fn un(&mut self, u: UnaryOp, x: NodeId) -> Option<NodeId> {
        self.op(Op::Unary(u), &[x])
    }

    fn bin(&mut self, b: BinaryOp, x: NodeId, y: NodeId) -> Option<NodeId> {
        self.op(Op::Binary(b), &[x, y])
    }

    fn konst(&mut self, v: f64, shape: &[usize]) -> Option<NodeId> {
        self.typed(Op::Const(v), &[], f32s(shape))
    }

    fn broadcast(&mut self, x: NodeId, shape: &[usize]) -> Option<NodeId> {
        if self.shape(x) == shape {
            return Some(x);
        }
        let ty = self.g.ty(x).with_shape(shape);
        self.typed(Op::Broadcast, &[x], ty)
    }

    fn reshape(&mut self, x: NodeId, shape: &[usize]) -> Option<NodeId> {
        let ty = self.g.ty(x).with_shape(shape);
        self.typed(Op::Reshape, &[x], ty)
    }

    fn cast(&mut self, x: NodeId, d: DType) -> Option<NodeId> {
        let ty = self.g.ty(x).with_dtype(d);
        self.typed(Op::Cast, &[x], ty)
    }

    fn sum(&mut self, op: ReduceOp, x: NodeId, axes: Vec<usize>, keep: bool) -> Option<NodeId> {
        self.op(Op::Reduce { op, axes, keep }, &[x])
    }

    /// `x` times the constant `c`.
    fn scale(&mut self, x: NodeId, c: f64) -> Option<NodeId> {
        let shape = self.shape(x);
        let c = self.konst(c, &shape)?;
        self.bin(BinaryOp::Mul, x, c)
    }

    fn dim(&mut self) -> usize {
        let big = self.most > 1_500 || self.exact;
        match self.rng.pick(if big { 30 } else { 60 }) {
            0 => 33,
            1 => 17,
            2 => self.rng.of(&[70, 64, 9, 128]),
            n => [1, 1, 2, 2, 3, 3, 4, 5, 6, 8][n % 10],
        }
    }

    fn dims(&mut self, rank: usize) -> Vec<usize> {
        loop {
            let s: Vec<usize> = (0..rank).map(|_| self.dim()).collect();
            if s.iter().product::<usize>() <= self.most.min(4_000) {
                return s;
            }
        }
    }

    /// One value of a leaf.
    fn value(&mut self) -> f64 {
        match self.exact {
            true => self.rng.pick(7) as f64 - 3.0,
            false => self.rng.uniform() * 1.5,
        }
    }

    fn values(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.value()).collect()
    }

    fn param(&mut self, shape: &[usize]) -> Option<NodeId> {
        let n: usize = shape.iter().product();
        let init = match self.rng.pick(8) {
            // No draw of its own, so that each seed keeps its program.
            0 => Init::Fill([1.0, -3.0, 0.5][n % 3]),
            1 if !self.exact => Init::Zeros,
            2 if !self.exact => Init::Uniform {
                most: self.rng.of(&[0.02, 0.5, 1.0]),
            },
            3..=5 if !self.exact => Init::Normal {
                std: self.rng.of(&[0.02, 0.5, 1.0]),
            },
            _ => Init::Values(self.values(n)),
        };
        let quantizes = shape.last().is_some_and(|d| d % 32 == 0);
        let dtype = match self.rng.pick(12) {
            0 => DType::BF16,
            1 => DType::F16,
            2 | 3 if quantizes => self.rng.of(&[DType::Q8, DType::Q4, DType::Fp4]),
            4 | 5 if shape.last().is_some_and(|d| d % 128 == 0) => DType::Ternary,
            _ => DType::F32,
        };
        self.declare(TensorType::new(dtype, shape), init)
    }

    /// Declares a param and reads it in f32.
    fn declare(&mut self, ty: TensorType, init: Init) -> Option<NodeId> {
        let name = format!("p{}", self.g.params.len());
        let (dtype, elems) = (ty.dtype, ty.elems());
        if elems > self.most {
            return None;
        }
        let p = self.g.add_param(&name, ty, init);
        let x = self
            .op(Op::Param(p), &[])
            .expect("the values of a param are small");
        if dtype == DType::F32 {
            self.pool.push(x);
            return Some(x);
        }
        let x = self.cast(x, DType::F32)?;
        self.pool.push(x);
        Some(x)
    }

    fn input(&mut self, shape: &[usize]) -> Option<NodeId> {
        let n = shape.iter().product();
        if n > self.most {
            return None;
        }
        let vals = (0..STEPS).map(|_| self.values(n)).collect();
        self.feed(f32s(shape), vals)
    }

    /// An i32 value of `shape` with elements in `0..bound`.
    fn index(&mut self, shape: &[usize], bound: usize) -> Option<NodeId> {
        let n = shape.iter().product();
        if n > self.most {
            return None;
        }
        let i32s = TensorType::new(DType::I32, shape);
        match self.rng.pick(8) {
            0 => {
                let v = self.rng.pick(bound) as f64;
                self.typed(Op::Const(v), &[], i32s)
            }
            1 if shape.last().is_some_and(|&d| d <= bound) => {
                let axis = shape.len() - 1;
                self.typed(Op::Iota { axis }, &[], i32s)
            }
            _ => {
                let mut draw = || (0..n).map(|_| self.rng.pick(bound) as f64).collect();
                let vals = (0..STEPS).map(|_| draw()).collect();
                self.feed(i32s, vals)
            }
        }
    }

    fn feed(&mut self, ty: TensorType, vals: Vec<Vec<f64>>) -> Option<NodeId> {
        let name = format!("x{}", self.g.inputs.len());
        for (f, v) in self.feeds.iter_mut().zip(vals) {
            f.insert(name.clone(), v);
        }
        let i = self.g.add_input(&name, ty);
        let x = self.op(Op::Input(i), &[])?;
        self.pool.push(x);
        Some(x)
    }

    fn scalar(&mut self, name: &str) -> Option<NodeId> {
        let s = match self.g.lookup(name) {
            Some(Leaf::Scalar(s)) => s,
            _ => self.g.add_scalar(name),
        };
        self.op(Op::Scalar(s), &[])
    }

    /// A node of the pool that `ok` accepts, more often a late one.
    fn find(&mut self, ok: impl Fn(&TensorType) -> bool) -> Option<NodeId> {
        let hits: Vec<NodeId> = (self.pool.iter().copied())
            .filter(|&x| ok(self.g.ty(x)))
            .collect();
        if hits.is_empty() {
            return None;
        }
        let n = hits.len();
        let from = if self.rng.one_in(3) {
            0
        } else {
            n - n.div_ceil(3)
        };
        Some(hits[from + self.rng.pick(n - from)])
    }

    fn float(&mut self, rank: usize) -> Option<NodeId> {
        self.find(|t| t.dtype == DType::F32 && t.rank() >= rank)
    }

    /// A value of `shape`: one there is, one broadcast to it or a new leaf.
    fn like(&mut self, shape: &[usize]) -> Option<NodeId> {
        let fits = |t: &TensorType| {
            let lead = shape.len().checked_sub(t.rank());
            t.dtype == DType::F32
                && lead.is_some_and(|l| {
                    (t.shape.iter().zip(&shape[l..])).all(|(&d, &o)| d == 1 || d == o)
                })
        };
        match self.rng.pick(8) {
            0..=2 => match self.find(|t| t.dtype == DType::F32 && t.shape == shape) {
                Some(x) => Some(x),
                None => self.input(shape),
            },
            3 | 4 => {
                let x = self.find(fits)?;
                self.broadcast(x, shape)
            }
            5 => {
                // A leaf that broadcasts along random axes.
                let lead = self.rng.pick(shape.len() + 1);
                let small: Vec<usize> = (shape[lead..].iter())
                    .map(|&d| if self.rng.one_in(2) { 1 } else { d })
                    .collect();
                let x = self.param(&small)?;
                self.broadcast(x, shape)
            }
            6 => {
                let c = match self.exact {
                    true => self.rng.of(&[1.0, 2.0, -1.0, 0.5]),
                    false => self.rng.of(&[0.5, 1.0, -0.7, 3.0, 0.1, 0.0]),
                };
                self.konst(c, shape)
            }
            _ => self.param(shape),
        }
    }

    fn build(&mut self) -> bool {
        for _ in 0..1 + self.rng.pick(3) {
            let rank = self.rng.of(&[1, 2, 2, 3, 3, 4]);
            let shape = self.dims(rank);
            self.param(&shape);
        }
        let rank = self.rng.pick(4);
        let shape = self.dims(rank);
        self.input(&shape);
        let ops = 3 + self.rng.pick(22);
        let layered = self.rng.one_in(3);
        for i in 0..ops {
            if layered {
                self.layer = (i >= 2).then_some((i / 5) as u16);
            }
            if let Some(x) = self.step() {
                self.pool.push(x);
            }
        }
        self.layer = None;
        self.states();
        let trains = !self.rng.one_in(8) && self.loss().is_some();
        for k in 0..self.rng.pick(3) + !trains as usize {
            let x = self.rng.of(&self.pool.clone());
            self.g.add_output(&format!("o{k}"), x);
        }
        trains
    }

    /// Adds one op, or a few that belong together.
    fn step(&mut self) -> Option<NodeId> {
        if self.exact {
            return match self.rng.pick(15) {
                0 => self.arithmetic(),
                1 => self.reduce(),
                2 => self.view(),
                3 => self.view(),
                4 => self.concat(),
                5 => self.pad(),
                6 => self.gather(),
                7 => self.stacked(),
                8 => self.conv(),
                _ => self.matmul(),
            };
        }
        match self.rng.pick(43) {
            0..=2 => self.unary(),
            3..=7 => self.arithmetic(),
            8 | 9 => self.select(),
            10..=12 => self.narrow(),
            13..=15 => self.reduce(),
            16..=19 => self.view(),
            20 => self.pad(),
            21 => self.concat(),
            22 | 23 => self.gather(),
            24 => self.scatter(),
            25 => self.put(),
            26..=28 => self.matmul(),
            29 => self.softmax(),
            30 => self.masked(),
            31 => self.attention(),
            32 | 33 => self.norm(),
            34 => self.cross_entropy(),
            35 => self.dropout(),
            36 => self.scan(),
            37 => self.gate(),
            38 => self.stacked(),
            39..=41 => self.conv(),
            _ => self.lora(),
        }
    }

    fn unary(&mut self) -> Option<NodeId> {
        let mut x = self.float(0)?;
        let u = self.rng.of(&UnaryOp::ALL);
        let positive = matches!(
            u,
            UnaryOp::Log | UnaryOp::Sqrt | UnaryOp::Rsqrt | UnaryOp::Recip
        );
        if positive && !self.rng.one_in(4) {
            let shape = self.shape(x);
            x = self.bin(BinaryOp::Mul, x, x)?;
            let c = self.rng.of(&[0.1, 1.0, 1e-5]);
            let c = self.konst(c, &shape)?;
            x = self.bin(BinaryOp::Add, x, c)?;
        }
        self.un(u, x)
    }

    fn arithmetic(&mut self) -> Option<NodeId> {
        let x = self.float(0)?;
        let shape = self.shape(x);
        let y = self.like(&shape)?;
        let (x, y) = if self.rng.one_in(3) { (y, x) } else { (x, y) };
        use BinaryOp::*;
        let b = match self.exact {
            true => self.rng.of(&[Add, Sub, Mul]),
            false => self
                .rng
                .of(&[Add, Add, Sub, Sub, Mul, Mul, Mul, Div, Max, Min, Pow]),
        };
        self.bin(b, x, y)
    }

    fn compare(&mut self, x: NodeId, y: NodeId) -> Option<NodeId> {
        use BinaryOp::*;
        let b = self.rng.of(&[Eq, Ne, Lt, Le, Gt, Ge]);
        self.bin(b, x, y)
    }

    fn select(&mut self) -> Option<NodeId> {
        if self.rng.one_in(4) {
            // On integers.
            let x = self.find(|t| t.dtype == DType::I32)?;
            let shape = self.shape(x);
            let ty = self.ty(x);
            let v = self.rng.pick(4) as f64;
            let y = self.typed(Op::Const(v), &[], ty)?;
            let c = self.compare(x, y)?;
            self.pool.push(c);
            let (a, b) = (self.like(&shape)?, self.like(&shape)?);
            return self.op(Op::Where, &[c, a, b]);
        }
        let x = self.float(0)?;
        let shape = self.shape(x);
        let y = self.like(&shape)?;
        let c = self.compare(x, y)?;
        self.pool.push(c);
        let (a, b) = (self.like(&shape)?, self.like(&shape)?);
        self.op(Op::Where, &[c, a, b])
    }

    /// A cast to another dtype and back, with a view of the narrow value.
    fn narrow(&mut self) -> Option<NodeId> {
        let x = match self.rng.one_in(5) {
            true => self.find(|t| matches!(t.dtype, DType::Bool | DType::I32))?,
            false => self.float(0)?,
        };
        let d = self.rng.of(&[
            DType::BF16,
            DType::BF16,
            DType::F16,
            DType::F16,
            DType::I8,
            DType::I32,
            DType::Bool,
        ]);
        let mut y = self.cast(x, d)?;
        // The backends store narrow values and do not add them, so a step
        // cannot hold the gradient of a slice, a broadcast or two readers of
        // one.
        let slope = self.slopes[y.index()];
        if self.rng.one_in(2) {
            y = match slope {
                true => self.permuted(y)?,
                false => self.view_of(y)?,
            };
        }
        if !slope && self.rng.one_in(4) {
            self.pool.push(y);
        }
        self.cast(y, DType::F32)
    }

    fn reduce(&mut self) -> Option<NodeId> {
        let x = self.float(1)?;
        let shape = self.shape(x);
        let mut axes: Vec<usize> = (0..shape.len()).filter(|_| self.rng.one_in(2)).collect();
        if axes.is_empty() {
            axes.push(self.rng.pick(shape.len()));
        }
        let n: usize = axes.iter().map(|&a| shape[a]).product();
        let keep = self.rng.one_in(2);
        if !self.exact && self.rng.one_in(3) {
            return self.sum(ReduceOp::Max, x, axes, keep);
        }
        let s = self.sum(ReduceOp::Sum, x, axes, keep)?;
        match self.rng.one_in(2) && !self.exact {
            true => self.scale(s, 1.0 / n as f64),
            false => Some(s),
        }
    }

    fn view(&mut self) -> Option<NodeId> {
        let x = match self.rng.one_in(8) {
            true => self.find(|t| matches!(t.dtype, DType::Bool | DType::I32))?,
            false => self.float(0)?,
        };
        let mut x = self.view_of(x)?;
        for _ in 0..self.rng.pick(3) {
            x = self.view_of(x)?;
        }
        Some(x)
    }

    fn view_of(&mut self, x: NodeId) -> Option<NodeId> {
        let shape = self.shape(x);
        match self.rng.pick(4) {
            0 => {
                let shape = self.refactor(shape.iter().product());
                self.reshape(x, &shape)
            }
            1 => self.permuted(x),
            2 => {
                let start: Vec<usize> = shape
                    .iter()
                    .map(|&d| {
                        if self.rng.one_in(2) {
                            0
                        } else {
                            self.rng.pick(d)
                        }
                    })
                    .collect();
                let end = (start.iter().zip(&shape))
                    .map(|(&s, &d)| {
                        if self.rng.one_in(2) {
                            d
                        } else {
                            s + 1 + self.rng.pick(d - s)
                        }
                    })
                    .collect();
                self.op(Op::Slice { start, end }, &[x])
            }
            _ => {
                let mut to: Vec<usize> = shape
                    .iter()
                    .map(|&d| if d == 1 { self.dim() } else { d })
                    .collect();
                for _ in 0..self.rng.pick(3).min(5 - shape.len().min(5)) {
                    to.insert(0, self.dim());
                }
                self.broadcast(x, &to)
            }
        }
    }

    fn permuted(&mut self, x: NodeId) -> Option<NodeId> {
        let mut perm: Vec<usize> = (0..self.shape(x).len()).collect();
        for i in (1..perm.len()).rev() {
            perm.swap(i, self.rng.pick(i + 1));
        }
        self.op(Op::Permute(perm), &[x])
    }

    /// A random shape of `n` elements.
    fn refactor(&mut self, mut n: usize) -> Vec<usize> {
        let mut shape = Vec::new();
        while n > 1 && shape.len() < 4 {
            let ds: Vec<usize> = (1..=n).filter(|d| n.is_multiple_of(*d)).collect();
            let d = self.rng.of(&ds);
            shape.push(d);
            n /= d;
        }
        if n > 1 || self.rng.one_in(5) {
            shape.push(n);
        }
        shape
    }

    fn pad(&mut self) -> Option<NodeId> {
        let x = self.float(1)?;
        let (mut start, mut to) = (Vec::new(), Vec::new());
        for d in self.shape(x) {
            let (lo, hi) = (self.rng.of(&[0, 0, 1, 2]), self.rng.of(&[0, 0, 1, 3]));
            start.push(lo);
            to.push(lo + d + hi);
        }
        self.typed(Op::Pad { start }, &[x], f32s(&to))
    }

    fn concat(&mut self) -> Option<NodeId> {
        let x = self.float(1)?;
        let shape = self.shape(x);
        let axis = self.rng.pick(shape.len());
        let mut args = vec![x];
        for _ in 0..1 + self.rng.pick(3) {
            let mut s = shape.clone();
            if self.rng.one_in(2) {
                s[axis] = self.dim();
            }
            args.push(self.like(&s)?);
        }
        let k = self.rng.pick(args.len());
        args.swap(0, k);
        self.op(Op::Concat { axis }, &args)
    }

    fn gather(&mut self) -> Option<NodeId> {
        let x = self.float(1)?;
        let shape = self.shape(x);
        let axis = self.rng.pick(shape.len());
        let rank = self.rng.pick(3);
        let idx = self.dims(rank);
        let idx = self.index(&idx, shape[axis])?;
        self.op(Op::Gather { axis }, &[x, idx])
    }

    fn scatter(&mut self) -> Option<NodeId> {
        let x = self.float(1)?;
        let shape = self.shape(x);
        let axis = self.rng.pick(shape.len());
        // The source has one axis for the indices, `axis`.
        let mut to = shape.clone();
        to[axis] = self.dim();
        let idx = self.index(&[shape[axis]], to[axis])?;
        if self.rng.one_in(2) {
            let acc = self.like(&to)?;
            let op = Op::ScatterAdd { axis, acc: true };
            return self.typed(op, &[x, idx, acc], f32s(&to));
        }
        self.typed(Op::ScatterAdd { axis, acc: false }, &[x, idx], f32s(&to))
    }

    /// A put has no gradient and says nothing about an index that repeats
    /// along its axis, so the values have none and the indices are a shifted
    /// `iota`.
    fn put(&mut self) -> Option<NodeId> {
        let hits: Vec<NodeId> = (self.pool.iter().copied())
            .filter(|x| !self.slopes[x.index()])
            .filter(|&x| self.g.ty(x).dtype == DType::F32 && self.g.ty(x).rank() > 0)
            .collect();
        if hits.is_empty() {
            return None;
        }
        let x = self.rng.of(&hits);
        let shape = self.shape(x);
        let axis = self.rng.pick(shape.len());
        let mut part = shape.clone();
        part[axis] = 1 + self.rng.pick(shape[axis]);
        let at = self.rng.pick(shape[axis] - part[axis] + 1);
        let i = self.typed(Op::Iota { axis }, &[], f32s(&part))?;
        let at = self.konst(at as f64, &part)?;
        let i = self.bin(BinaryOp::Add, i, at)?;
        let i = self.cast(i, DType::I32)?;
        let v = self.input(&part)?;
        self.op(Op::PutAlongAxis { axis }, &[x, i, v])
    }

    /// A convolution of a value of four axes, or of one that has as many
    /// elements after a reshape. A loss adds its two gradients.
    fn conv(&mut self) -> Option<NodeId> {
        let x = match self.rng.one_in(2) {
            true => self.float(4).filter(|&x| self.shape(x).len() == 4)?,
            false => {
                let shape = self.dims(4);
                self.like(&shape)?
            }
        };
        let [_, c, h, w] = self.shape(x)[..] else {
            return None;
        };
        let (kh, kw) = (1 + self.rng.pick(h.min(7)), 1 + self.rng.pick(w.min(7)));
        let filters = [self.dim(), c, kh, kw];
        let filters = self.like(&filters)?;
        let stride = self.rng.of(&[1, 1, 2, 3]);
        self.op(Op::Conv2d { stride }, &[x, filters])
    }

    fn matmul(&mut self) -> Option<NodeId> {
        let x = self.float(2)?;
        let shape = self.shape(x);
        let r = shape.len();
        let (ta, tb) = (self.rng.one_in(3), self.rng.one_in(2));
        let k = shape[if ta { r - 2 } else { r - 1 }];
        let n = self.dim();
        let mut other = match self.rng.one_in(2) {
            true => vec![],
            false => shape[..r - 2].to_vec(),
        };
        other.extend(if tb { [n, k] } else { [k, n] });
        let y = match self.rng.one_in(8) && other == shape {
            true => x,
            false => self.like(&other)?,
        };
        let y = match self.rng.one_in(4) {
            // The same matrix from a transposed view.
            true => {
                let r = other.len();
                let mut perm: Vec<usize> = (0..r).collect();
                perm.swap(r - 1, r - 2);
                let t = self.op(Op::Permute(perm), &[y])?;
                let op = Op::MatMul { ta, tb: !tb };
                return self.op(op, &[x, t]);
            }
            false => y,
        };
        if self.rng.one_in(4) {
            // `(x y)^T = y^T x^T`.
            return self.op(Op::MatMul { ta: !tb, tb: !ta }, &[y, x]);
        }
        let xy = self.op(Op::MatMul { ta, tb }, &[x, y])?;
        if self.slopes[xy.index()] || self.rng.one_in(2) {
            return Some(xy);
        }
        // The sums go on from another product, which nothing else or only a
        // matmul may read, or from any value. This op has no gradient.
        let acc = match self.rng.one_in(2) {
            true => xy,
            false => self.input(&self.shape(xy))?,
        };
        if self.rng.one_in(2) {
            let read = Op::MatMul {
                ta: true,
                tb: false,
            };
            self.op(read, &[acc, xy])?;
        }
        self.op(Op::MatMulAdd { ta, tb }, &[x, y, acc])
    }

    fn softmax(&mut self) -> Option<NodeId> {
        let x = self.float(1)?;
        self.op(Op::Softmax, &[x])
    }

    fn mask(&mut self, x: NodeId, fill: f64) -> Option<NodeId> {
        let window = self.rng.one_in(3).then(|| 1 + self.rng.pick(4));
        self.op(Op::CausalMask { fill, window }, &[x])
    }

    fn masked(&mut self) -> Option<NodeId> {
        let (t, lead) = (self.dim().min(9), self.rng.pick(2));
        let mut shape = self.dims(lead);
        shape.extend([t, t]);
        let x = self.like(&shape)?;
        if self.rng.one_in(3) {
            let fill = self.rng.of(&[0.0, -2.5]);
            return self.mask(x, fill);
        }
        let x = self.mask(x, f64::NEG_INFINITY)?;
        self.op(Op::Softmax, &[x])
    }

    fn attention(&mut self) -> Option<NodeId> {
        let (b, t) = (self.rng.of(&[1, 2, 3]), self.rng.of(&[1, 2, 4, 5]));
        let (h, d) = (self.rng.of(&[1, 2, 3]), self.rng.of(&[1, 2, 4]));
        let x = self.like(&[b, t, h * d])?;
        let mut heads = Vec::new();
        for _ in 0..3 {
            let w = self.param(&[h * d, h * d])?;
            let y = self.op(
                Op::MatMul {
                    ta: false,
                    tb: true,
                },
                &[x, w],
            )?;
            let y = self.reshape(y, &[b, t, h, d])?;
            heads.push(self.op(Op::Permute(vec![0, 2, 1, 3]), &[y])?);
        }
        let s = self.op(
            Op::MatMul {
                ta: false,
                tb: true,
            },
            &heads[..2],
        )?;
        let s = self.scale(s, 1.0 / (d as f64).sqrt())?;
        let s = self.mask(s, f64::NEG_INFINITY)?;
        let mut p = self.op(Op::Softmax, &[s])?;
        if self.rng.one_in(3) {
            p = self.drop_some(p)?;
        }
        let y = self.op(
            Op::MatMul {
                ta: false,
                tb: false,
            },
            &[p, heads[2]],
        )?;
        let y = self.op(Op::Permute(vec![0, 2, 1, 3]), &[y])?;
        let y = self.reshape(y, &[b, t, h * d])?;
        match self.rng.one_in(2) {
            true => self.bin(BinaryOp::Add, x, y),
            false => Some(y),
        }
    }

    /// A layernorm, or an RMS norm, over the last axis.
    fn norm(&mut self) -> Option<NodeId> {
        let x = self.float(1)?;
        let shape = self.shape(x);
        let last = shape.len() - 1;
        let n = shape[last] as f64;
        let mut c = x;
        if self.rng.one_in(2) {
            let s = self.sum(ReduceOp::Sum, x, vec![last], true)?;
            let mean = self.scale(s, 1.0 / n)?;
            let mean = self.broadcast(mean, &shape)?;
            c = self.bin(BinaryOp::Sub, x, mean)?;
        }
        let sq = self.bin(BinaryOp::Mul, c, c)?;
        let s = self.sum(ReduceOp::Sum, sq, vec![last], true)?;
        let var = self.scale(s, 1.0 / n)?;
        let kept = self.shape(var);
        let eps = self.konst(1e-2, &kept)?;
        let var = self.bin(BinaryOp::Add, var, eps)?;
        let r = self.un(UnaryOp::Rsqrt, var)?;
        let r = self.broadcast(r, &shape)?;
        let y = self.bin(BinaryOp::Mul, c, r)?;
        let w = self.param(&shape[last..])?;
        let w = self.broadcast(w, &shape)?;
        self.bin(BinaryOp::Mul, y, w)
    }

    fn cross_entropy(&mut self) -> Option<NodeId> {
        let x = self.float(1)?;
        let shape = self.shape(x);
        let (v, lead) = shape.split_last().unwrap();
        let classes = 1 + self.rng.pick(*v);
        let tgt = self.index(lead, classes)?;
        self.op(Op::SoftmaxXent { classes }, &[x, tgt])
    }

    fn dropout(&mut self) -> Option<NodeId> {
        let x = self.float(0)?;
        self.drop_some(x)
    }

    fn drop_some(&mut self, x: NodeId) -> Option<NodeId> {
        let (t, run) = (self.scalar("t")?, self.scalar("run")?);
        let op = Op::Dropout {
            p: self.rng.of(&[0.0, 0.1, 0.5, 0.9]),
            seed: self.rng.next() as u32,
        };
        self.op(op, &[x, t, run])
    }

    /// One of the two scans with a decay of at most 1.
    fn scan(&mut self) -> Option<NodeId> {
        let lead = self.rng.pick(2);
        let mut lead = self.dims(lead);
        lead.push(self.rng.of(&[1, 2, 3, 5]));
        let (k, v) = (self.rng.of(&[1, 2, 3]), self.rng.of(&[1, 2, 4]));
        let wide = |n: usize| [&lead[..], &[n]].concat();
        let (a, b) = (self.like(&wide(k))?, self.like(&wide(k))?);
        let x = self.like(&wide(v))?;
        let g = self.like(&lead)?;
        let g = self.bin(BinaryOp::Mul, g, g)?;
        let g = self.un(UnaryOp::Neg, g)?;
        let reverse = self.rng.one_in(2);
        let op = match self.rng.one_in(2) {
            true => Op::DecayMul { reverse },
            false => Op::DecaySolve { reverse },
        };
        self.op(op, &[a, b, x, g])
    }

    /// `z * sigmoid(z)`, written with `tanh`, or a GELU.
    fn gate(&mut self) -> Option<NodeId> {
        let z = self.float(0)?;
        let shape = self.shape(z);
        let half = self.konst(0.5, &shape)?;
        let zh = match self.rng.one_in(2) {
            true => self.bin(BinaryOp::Mul, z, half)?,
            false => {
                let s = self.bin(BinaryOp::Mul, z, z)?;
                let s = self.bin(BinaryOp::Mul, s, z)?;
                let s = self.scale(s, 0.044715)?;
                self.bin(BinaryOp::Add, z, s)?
            }
        };
        let t = self.un(UnaryOp::Tanh, zh)?;
        let t = self.bin(BinaryOp::Mul, t, half)?;
        let s = self.bin(BinaryOp::Add, t, half)?;
        self.bin(BinaryOp::Mul, z, s)
    }

    /// The layers of a stacked param, which param split makes params.
    fn stacked(&mut self) -> Option<NodeId> {
        let x = self.float(2)?;
        let shape = self.shape(x);
        let (l, d) = (self.rng.of(&[1, 2, 3]), shape[shape.len() - 1]);
        let init = Init::Values(self.values(l * d * d));
        let w = self.declare(f32s(&[l, d, d]), init)?;
        self.pool.retain(|&y| y != w);
        let mut y = x;
        for i in 0..l {
            let (start, end) = (vec![i, 0, 0], vec![i + 1, d, d]);
            let s = self.op(Op::Slice { start, end }, &[w])?;
            let s = self.reshape(s, &[d, d])?;
            let tb = self.rng.one_in(2);
            y = self.op(Op::MatMul { ta: false, tb }, &[y, s])?;
        }
        Some(y)
    }

    /// Several small products of one value, whose gradients read it again.
    fn lora(&mut self) -> Option<NodeId> {
        let x = self.float(2)?;
        let d = *self.shape(x).last().unwrap();
        let (r, n) = (self.rng.of(&[1, 2]), self.dim());
        let mm = Op::MatMul {
            ta: false,
            tb: true,
        };
        let w = self.param(&[n, d])?;
        let mut y = self.op(mm.clone(), &[x, w])?;
        for _ in 0..1 + self.rng.pick(2) {
            let (a, b) = (self.param(&[r, d])?, self.param(&[n, r])?);
            let z = self.op(mm.clone(), &[x, a])?;
            let z = self.op(mm.clone(), &[z, b])?;
            let z = self.scale(z, 2.0)?;
            y = self.bin(BinaryOp::Add, y, z)?;
        }
        Some(y)
    }

    /// States that a step reads and writes: running values, a copy of
    /// another node, a softmax, which loads what it stored, and two states
    /// that change places.
    fn states(&mut self) {
        if self.exact || !self.rng.one_in(4) {
            return;
        }
        let Some(x) = self.float(1) else { return };
        let shape = self.shape(x);
        let n = shape.iter().product();
        let mut read = Vec::new();
        for name in ["s0", "s1"] {
            let init = Init::Values(self.values(n));
            let s = self.g.add_state(name, f32s(&shape), init, None);
            read.extend(self.op(Op::State(s), &[]));
        }
        let [a, b] = read[..] else { return };
        let to_a = match self.rng.pick(3) {
            0 => Some(b),
            1 => self.bin(BinaryOp::Add, a, x),
            _ => self.shifted(a),
        };
        let to_b = match self.rng.pick(4) {
            0 => Some(a),
            1 => Some(x),
            2 => self.op(Op::Softmax, &[x]),
            _ => self.bin(BinaryOp::Mul, a, b),
        };
        if let (Some(to_a), Some(to_b)) = (to_a, to_b) {
            self.g.add_update(Persistent::State(0), to_a);
            self.g.add_update(Persistent::State(1), to_b);
        }
        self.pool.extend([a, b]);
    }

    /// `x` moved by one along its first axis, with a zero row at the front.
    fn shifted(&mut self, x: NodeId) -> Option<NodeId> {
        let shape = self.shape(x);
        if shape[0] == 1 {
            return Some(x);
        }
        let (start, mut end) = (vec![0; shape.len()], shape.clone());
        end[0] -= 1;
        let kept = self.op(Op::Slice { start, end }, &[x])?;
        let mut start = vec![0; shape.len()];
        start[0] = 1;
        self.typed(Op::Pad { start }, &[kept], f32s(&shape))
    }

    /// Adds up the last values that depend on a param.
    fn loss(&mut self) -> Option<NodeId> {
        let uses = self.g.use_counts();
        let mut ends: Vec<NodeId> = (self.pool.iter().copied())
            .filter(|x| self.slopes[x.index()])
            .collect();
        ends.dedup();
        let last = *ends.last()?;
        ends.retain(|&x| uses[x.index()] == 0 || x == last);
        let mut loss = None;
        for x in ends.into_iter().rev().take(4) {
            let n = self.g.ty(x).elems();
            let mut y = x;
            if !self.exact && self.rng.one_in(3) {
                y = self.bin(BinaryOp::Mul, x, x).unwrap_or(x);
            }
            if self.g.ty(y).rank() > 0 {
                let axes = (0..self.g.ty(y).rank()).collect();
                let Some(s) = self.sum(ReduceOp::Sum, y, axes, false) else {
                    continue;
                };
                y = match self.exact {
                    true => s,
                    false => self.scale(s, 1.0 / n as f64)?,
                };
            }
            loss = match loss {
                None => Some(y),
                Some(l) => self.bin(BinaryOp::Add, l, y).or(Some(l)),
            };
        }
        self.g.add_output("loss", loss?);
        loss
    }
}

/// `p` without the nodes that nothing reads and the declarations that no
/// node reads.
pub fn without_unused(p: &Program) -> Program {
    let g = &p.graph;
    let mut live = vec![false; g.nodes.len()];
    for x in (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value)) {
        live[x.index()] = true;
    }
    for i in (0..g.nodes.len()).rev() {
        if live[i] {
            g.nodes[i].args.iter().for_each(|a| live[a.index()] = true);
        }
    }
    let read = |leaf: Leaf| {
        (g.nodes.iter().zip(&live)).any(|(n, &l)| l && n.op.leaf() == Some(leaf))
            || g.updates.iter().any(|u| match u.target {
                Persistent::Param(i) => leaf == Leaf::Param(i),
                Persistent::State(i) => leaf == Leaf::State(i),
            })
    };
    let mut out = Graph::default();
    let mut leaves = HashMap::new();
    for (i, q) in g.params.iter().enumerate() {
        let i = i as u32;
        let ParamSource::Init(init) = &q.source else {
            panic!("the generator splits no params")
        };
        if read(Leaf::Param(i)) {
            let new = out.add_param(&q.name, q.ty.clone(), init.clone());
            leaves.insert(Leaf::Param(i), Op::Param(new));
        }
    }
    for (i, s) in g.states.iter().enumerate() {
        if read(Leaf::State(i as u32)) {
            let new = out.add_state(&s.name, s.ty.clone(), s.init.clone(), None);
            leaves.insert(Leaf::State(i as u32), Op::State(new));
        }
    }
    for (i, x) in g.inputs.iter().enumerate() {
        if read(Leaf::Input(i as u32)) {
            let new = out.add_input(&x.name, x.ty.clone());
            leaves.insert(Leaf::Input(i as u32), Op::Input(new));
        }
    }
    for (i, s) in g.scalars.iter().enumerate() {
        if read(Leaf::Scalar(i as u32)) {
            leaves.insert(Leaf::Scalar(i as u32), Op::Scalar(out.add_scalar(&s.name)));
        }
    }
    let mut map = vec![None; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate().filter(|(i, _)| live[*i]) {
        let mut n = n.clone();
        if let Some(l) = n.op.leaf() {
            n.op = leaves[&l].clone();
        }
        n.args.iter_mut().for_each(|a| *a = map[a.index()].unwrap());
        out.nodes.push(n);
        map[i] = Some(NodeId(out.nodes.len() as u32 - 1));
    }
    for o in &g.outputs {
        out.add_output(&o.name, map[o.node.index()].unwrap());
    }
    for u in &g.updates {
        let target = match u.target {
            Persistent::Param(i) => leaves.get(&Leaf::Param(i)),
            Persistent::State(i) => leaves.get(&Leaf::State(i)),
        };
        let target = match target {
            Some(&Op::Param(i)) => Persistent::Param(i),
            Some(&Op::State(i)) => Persistent::State(i),
            _ => unreachable!("an updated leaf is kept"),
        };
        out.add_update(target, map[u.value.index()].unwrap());
    }
    Program {
        graph: out,
        ..p.clone()
    }
}
