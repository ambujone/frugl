//! Graph IR: SSA tensor operations in topological order.
//!
//! Conventions that hold for every op:
//!
//! - Shapes are static. Every dimension is at least 1.
//! - Axes are absolute, non-negative indices (`0..rank`). The front end
//!   resolves negative axes before building the graph.
//! - Elementwise ops do not broadcast. Operands have identical types and a
//!   broadcast is an explicit [`Op::Broadcast`] node.
//! - There is no implicit dtype promotion. Float arithmetic is computed in f32
//!   and the result is rounded to the node's dtype.
//! - The result type of every node is stored in [`Node::ty`]. For most ops it
//!   follows from the arguments. For ops marked "declared" below (const, iota,
//!   cast, reshape, broadcast, pad, scatter_add and the gradients of conv2d)
//!   the node type supplies the
//!   information the op itself does not carry.

use crate::types::{DType, Origin, TensorType};
use std::fmt;

/// Index of a node in [`Graph::nodes`].
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NodeId(pub u32);

impl NodeId {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

/// Elementwise operations of one float operand. Results have the operand's
/// type.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum UnaryOp {
    Neg,
    Abs,
    Exp,
    /// Natural logarithm.
    Log,
    Sqrt,
    /// `1 / sqrt(x)`.
    Rsqrt,
    /// `1 / x`.
    Recip,
    Tanh,
    Sin,
    Cos,
}

impl UnaryOp {
    pub const ALL: [UnaryOp; 10] = [
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Sqrt,
        UnaryOp::Rsqrt,
        UnaryOp::Recip,
        UnaryOp::Tanh,
        UnaryOp::Sin,
        UnaryOp::Cos,
    ];

    pub fn name(self) -> &'static str {
        match self {
            UnaryOp::Neg => "neg",
            UnaryOp::Abs => "abs",
            UnaryOp::Exp => "exp",
            UnaryOp::Log => "log",
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Rsqrt => "rsqrt",
            UnaryOp::Recip => "recip",
            UnaryOp::Tanh => "tanh",
            UnaryOp::Sin => "sin",
            UnaryOp::Cos => "cos",
        }
    }

    pub fn from_name(s: &str) -> Option<UnaryOp> {
        UnaryOp::ALL.into_iter().find(|o| o.name() == s)
    }
}

/// Elementwise operations of two operands with identical types.
///
/// Arithmetic ops (`add` to `pow`) take float operands and return the operand
/// type. `add`, `sub` and `mul` also take `i32` operands. Those three wrap
/// modulo 2^32. `div`, `max`, `min` and `pow` stay float. Comparisons take
/// any non-bool dtype and return `bool` with the operand shape.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    /// IEEE 754-2019 maximumNumber: if exactly one operand is NaN, the
    /// other is returned, and -0 is below +0.
    Max,
    /// IEEE 754-2019 minimumNumber, as for `Max`.
    Min,
    /// `a` raised to the power `b`: `a * a` for a `b` of 2, `a` for one of
    /// 1, `1 / a` for one of -1 and else [`crate::math::powf`].
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl BinaryOp {
    pub const ALL: [BinaryOp; 13] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Max,
        BinaryOp::Min,
        BinaryOp::Pow,
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
    ];

    pub fn name(self) -> &'static str {
        match self {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Div => "div",
            BinaryOp::Max => "max",
            BinaryOp::Min => "min",
            BinaryOp::Pow => "pow",
            BinaryOp::Eq => "eq",
            BinaryOp::Ne => "ne",
            BinaryOp::Lt => "lt",
            BinaryOp::Le => "le",
            BinaryOp::Gt => "gt",
            BinaryOp::Ge => "ge",
        }
    }

    pub fn from_name(s: &str) -> Option<BinaryOp> {
        BinaryOp::ALL.into_iter().find(|o| o.name() == s)
    }

    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        )
    }
}

/// Reduction operator, shared by Graph IR and Kernel IR. Identities: 0 for
/// `Sum`, negative infinity for `Max`. `Max` follows the NaN and zero
/// rules of [`BinaryOp::Max`].
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum ReduceOp {
    Sum,
    Max,
}

impl ReduceOp {
    pub fn name(self) -> &'static str {
        match self {
            ReduceOp::Sum => "sum",
            ReduceOp::Max => "max",
        }
    }

    pub fn from_name(s: &str) -> Option<ReduceOp> {
        match s {
            "sum" => Some(ReduceOp::Sum),
            "max" => Some(ReduceOp::Max),
            _ => None,
        }
    }
}

/// A Graph IR operation. "args" lists the operands in order and `x[i, j]`
/// denotes element access with a multi-index.
#[derive(Clone, PartialEq, Debug)]
pub enum Op {
    /// The value of parameter `p` at the start of the step. No args. Type is
    /// `params[p].ty`. A parameter that has split children may not be read.
    Param(u32),
    /// The value of optimizer state `s` at the start of the step. No args.
    State(u32),
    /// Batch input `i`, supplied by the caller each step. No args.
    Input(u32),
    /// Runtime scalar `s` (for example the learning rate or the step count).
    /// No args. Type is `f32[]`.
    Scalar(u32),
    /// Declared. Every element equals `value`. The value must be exactly
    /// representable in the dtype for integer and bool types (bool: 0 or 1).
    /// Float types round it to nearest even.
    Const(f64),
    /// Declared. `out[i] = i[axis]`. Dtype `i32` or `f32`, rank at least 1.
    Iota { axis: usize },
    /// Elementwise, one float operand.
    Unary(UnaryOp),
    /// Elementwise, two operands of identical type.
    Binary(BinaryOp),
    /// Args `(cond, a, b)`: `out[i] = cond[i] ? a[i] : b[i]`. `cond` is bool
    /// with the shape of `a`, and `a` and `b` have identical types.
    Where,
    /// Declared. Converts to the node's dtype with the shape unchanged. Float to
    /// float rounds to nearest even. Float to integer truncates toward zero
    /// and saturates to the target range, with NaN becoming 0 (Rust `as`
    /// semantics). Bool converts to 0 or 1, and anything to bool is `x != 0`.
    Cast,
    /// Declared. Reinterprets the row-major element sequence with the node's
    /// shape. Element count and dtype are unchanged.
    Reshape,
    /// `out.shape[i] = in.shape[perm[i]]`, `out[i] = in[j]` where
    /// `j[perm[k]] = i[k]` (NumPy `transpose`). `perm` is a permutation of
    /// `0..rank`.
    Permute(Vec<usize>),
    /// Declared. NumPy `broadcast_to`: shapes are aligned from the right, the
    /// input has rank at most the output rank and each input dim is 1 or
    /// equal to the output dim. Missing leading dims are broadcast.
    Broadcast,
    /// `out[i] = in[i + start]`, `out.shape = end - start`, with
    /// `start[k] < end[k] <= in.shape[k]` on every axis. Unit stride.
    Slice { start: Vec<usize>, end: Vec<usize> },
    /// Declared. The adjoint of `Slice`: `out[i + start] = in[i]`, zero (or
    /// false) elsewhere. Requires `start[k] + in.shape[k] <= out.shape[k]`.
    Pad { start: Vec<usize> },
    /// Two or more args of one dtype whose shapes are equal except on
    /// `axis`, joined along it in order (NumPy `concatenate`).
    /// `out.shape[axis]` is the sum of theirs and arg `k` fills the
    /// indices of `axis` that follow those of the args before it.
    Concat { axis: usize },
    /// Reduces float input over `axes`, which are strictly increasing and in
    /// range, and not empty. With `keep`, reduced dims become 1, otherwise
    /// they are removed. Summation order is not specified, but is fixed for a
    /// given compiled program.
    Reduce {
        op: ReduceOp,
        axes: Vec<usize>,
        keep: bool,
    },
    /// Args `(a, b)`, float, same dtype, each of rank at least 2. With the
    /// flags applied, `op(a)` is `[..batch, M, K]` and `op(b)` is
    /// `[..batch, K, N]`, where `ta` means `a` is stored as `[..batch, K, M]`
    /// and `tb` means `b` is stored as `[..batch, N, K]`. Result is
    /// `[..batch, M, N]`. Both operands have the same batch dims, except that
    /// an operand of rank 2 is shared across the other operand's batch.
    /// Accumulation is in f32, in an order fixed as for `Reduce`.
    MatMul { ta: bool, tb: bool },
    /// Args `(a, b, acc)`: the sums of [`Op::MatMul`] on `(a, b)`, each
    /// started from the element of `acc`, which has the type of the result,
    /// instead of 0. A matmul over some of the `K` followed by such ops over
    /// the rest in order thus gives the bits of one matmul over all of them,
    /// which an add of the products does not.
    MatMulAdd { ta: bool, tb: bool },
    /// Args `(a, b, x, g)`, float, same dtype, with `a` and `b` of type
    /// `[..N, T, K]`, `x` `[..N, T, V]` and `g` `[..N, T]`. Result is
    /// `[..N, T, V]`: the product `M x` with the lower triangular matrix
    /// `M[t, i] = exp(g[i+1] + .. + g[t]) * dot(a[t], b[i])` for `i <= t`.
    /// `g` is the log of the decay of each step, at most 0, and `g[0]` has
    /// no effect. It is computed as a scan over `t` with a `[K, V]` state
    /// `s`, which starts from 0:
    /// `s = exp(g[t]) * s + b[t] x[t]^T` and then `out[t] = a[t] s`.
    /// Here `exp(g[t])` and an element of its product with `s` are 0 if they
    /// are closer to 0 than [`TINY`].
    /// Linear attention and state space layers are such products.
    ///
    /// With `reverse` the scan runs from the last `t` to the first, so it is
    /// the op on args reversed along `T` with its result reversed. The sums
    /// in `M` are then over `i >= t` and `exp(g[t] + .. + g[i-1])`. The
    /// gradients of both scans are such scans.
    DecayMul { reverse: bool },
    /// Args as for `DecayMul`. The `e` that solves `x = e + M' e`, with
    /// `M'` the `M` of `DecayMul` without its diagonal. As a scan:
    /// `s = exp(g[t]) * s`, `out[t] = x[t] - a[t] s` and then
    /// `s = s + b[t] out[t]^T`. The delta rule writes such values.
    DecaySolve { reverse: bool },
    /// Args `(x, w)`, float, same dtype, with `x` of type `[N, C, H, W]` and
    /// `w` `[O, C, KH, KW]`. Result is `[N, O, OH, OW]` with
    /// `OH = (H - KH) / stride + 1`, rounded down, and `OW` alike:
    /// `out[n, o, i, j] = sum(x[n, c, i*stride + p, j*stride + q] * w[o, c, p, q])`
    /// over `c`, `p` and `q`, added in that order from 0. It does not pad:
    /// a [`Op::Pad`] before it does.
    Conv2d { stride: usize },
    /// Declared. Args `(dy, w)`: the gradient of [`Op::Conv2d`] with respect
    /// to `x`, whose type is the node type. It adds `dy[n, o, i, j] *
    /// w[o, c, p, q]` to `out[n, c, i*stride + p, j*stride + q]` in the order
    /// of `o`, `p` and `q`. Elements that no window covers are 0.
    Conv2dInputBwd { stride: usize },
    /// Declared. Args `(dy, x)`: the gradient of [`Op::Conv2d`] with respect
    /// to `w`, whose type is the node type. `out[o, c, p, q]` is the sum of
    /// `dy[n, o, i, j] * x[n, c, i*stride + p, j*stride + q]` in the order of
    /// `n`, `i` and `j`.
    Conv2dWeightBwd { stride: usize },
    /// Args `(table, idx)` with i32 `idx`. NumPy `take`:
    /// `out.shape = table.shape[..axis] ++ idx.shape ++ table.shape[axis+1..]`
    /// and `out[p, j, s] = table[p, idx[j], s]`. Indices must lie in
    /// `0..table.shape[axis]`.
    Gather { axis: usize },
    /// Declared. The adjoint of `Gather`. Args `(src, idx)`, or with `acc`
    /// `(src, idx, acc)`. The node type is the table type `T`, which `acc`
    /// must have, and `src.shape` must equal
    /// `T.shape[..axis] ++ idx.shape ++ T.shape[axis+1..]`.
    /// `out[p, r, s]` starts from `acc[p, r, s]`, or 0 without `acc`, and
    /// adds `src[p, j, s]` for every `j` with `idx[j] == r`, in increasing
    /// order of `j`. Float only.
    ScatterAdd { axis: usize, acc: bool },
    /// Args `(arr, idx, values)` with i32 `idx` of the shape of `values`,
    /// which is that of `arr` except along `axis`. NumPy `put_along_axis`:
    /// the result is `arr` with `out[p, idx[p, j, s], s] = values[p, j, s]`
    /// for every element of `values`, converted to the dtype of `arr` as by
    /// `Cast`. `values` is float if `arr` is and otherwise has its dtype.
    /// Indices must lie in `0..arr.shape[axis]`. Which value stays where
    /// two are put at the same place is not specified.
    PutAlongAxis { axis: usize },
    /// Softmax over the last axis:
    /// `out = exp(x - max(x)) / sum(exp(x - max(x)))`. Float, rank >= 1.
    /// The sum adds the terms in order in f64 and is rounded once, here and
    /// in `SoftmaxXent` and `SoftmaxXentBwd`.
    Softmax,
    /// Args `(y, dy)` where `y = softmax(x)`, identical types. Returns the
    /// gradient with respect to `x`: `y * (dy - sum(dy * y, last axis))`.
    SoftmaxBwd,
    /// Rank >= 2 with equal last two dims `[.., T, T]`:
    /// `out[.., i, j] = x[.., i, j]` if `j <= i`, else `fill`. With a
    /// `window` of `w >= 1`, also `fill` where `i - j >= w`, so each row
    /// keeps its last `w` columns up to its own: a sliding window. The
    /// forward pass uses `fill = -inf`, its adjoint `fill = 0`.
    CausalMask { fill: f64, window: Option<usize> },
    /// Args `(logits, targets)`: logits `[..N, V]` float, targets `[..N]` i32
    /// with values in `0..classes`, `1 <= classes <= V`. Only the first
    /// `classes` columns take part (the rest is vocabulary padding). Result
    /// `[..N]` with the logits dtype:
    /// `logsumexp(logits[.., :classes]) - logits[.., target]`.
    SoftmaxXent { classes: usize },
    /// Args `(logits, targets, dloss)` with `dloss: [..N]` of the logits
    /// dtype. Result has the logits type: `(softmax(logits[.., :classes]) -
    /// onehot(target)) * dloss` in the first `classes` columns and 0 in the
    /// padding columns.
    SoftmaxXentBwd { classes: usize },
    /// Args `(x, step, run)`: float `x`, the step number `step: f32[]` and
    /// the run's seed `run: f32[]`, both converted to i32 as by `Cast`.
    /// Inverted dropout with drop probability `p` in `[0, 1)`:
    /// `out[i] = x[i] * (1 / (1 - p))` if element `i` is kept and 0 if it
    /// is dropped. Element `i`, counted in row-major order, is kept when
    /// [`dropout::bits`](crate::dropout::bits)`(seed, run, step, i)` is at
    /// least [`dropout::threshold`](crate::dropout::threshold)`(p)`. The
    /// mask depends on nothing else, so every backend makes the same one,
    /// and a node with the same `seed`, `step` and `run` makes it again.
    /// The backward pass is such a node, so no mask is stored. `x` has at
    /// most 2^32 elements. [`Graph::eval_mode`] removes the op for
    /// evaluation.
    Dropout { p: f64, seed: u32 },
    /// Declared, f32. Args `(step, run)` as for [`Op::Dropout`]. Uniform
    /// random numbers in `[0, 1)`: element `i`, counted in row-major order,
    /// is [`dropout::bits`](crate::dropout::bits)`(seed, run, step, i)`
    /// times `2^-24`. Every backend makes the same numbers. The op has no
    /// gradient.
    Random { seed: u32 },
    /// The value of its argument, whose gradient it holds at 0: autodiff
    /// sends nothing back through it.
    StopGradient,
}

impl Op {
    /// Mnemonic used in the text format.
    pub fn name(&self) -> &'static str {
        match self {
            Op::Param(_) => "param",
            Op::State(_) => "state",
            Op::Input(_) => "input",
            Op::Scalar(_) => "scalar",
            Op::Const(_) => "const",
            Op::Iota { .. } => "iota",
            Op::Unary(u) => u.name(),
            Op::Binary(b) => b.name(),
            Op::Where => "where",
            Op::Cast => "cast",
            Op::Reshape => "reshape",
            Op::Permute(_) => "permute",
            Op::Broadcast => "broadcast",
            Op::Slice { .. } => "slice",
            Op::Pad { .. } => "pad",
            Op::Concat { .. } => "concat",
            Op::Reduce {
                op: ReduceOp::Sum, ..
            } => "reduce_sum",
            Op::Reduce {
                op: ReduceOp::Max, ..
            } => "reduce_max",
            Op::MatMul { .. } => "matmul",
            Op::MatMulAdd { .. } => "matmul_add",
            Op::DecayMul { .. } => "decay_mul",
            Op::DecaySolve { .. } => "decay_solve",
            Op::Conv2d { .. } => "conv2d",
            Op::Conv2dInputBwd { .. } => "conv2d_input_bwd",
            Op::Conv2dWeightBwd { .. } => "conv2d_weight_bwd",
            Op::Gather { .. } => "gather",
            Op::ScatterAdd { .. } => "scatter_add",
            Op::PutAlongAxis { .. } => "put_along_axis",
            Op::Softmax => "softmax",
            Op::SoftmaxBwd => "softmax_bwd",
            Op::CausalMask { .. } => "causal_mask",
            Op::SoftmaxXent { .. } => "softmax_xent",
            Op::SoftmaxXentBwd { .. } => "softmax_xent_bwd",
            Op::Dropout { .. } => "dropout",
            Op::Random { .. } => "random",
            Op::StopGradient => "stop_gradient",
        }
    }

    /// Number of operands the op takes, or the fewest for `Concat`, which
    /// takes any number from 2.
    pub fn arity(&self) -> usize {
        match self {
            Op::Param(_)
            | Op::State(_)
            | Op::Input(_)
            | Op::Scalar(_)
            | Op::Const(_)
            | Op::Iota { .. } => 0,
            Op::Unary(_)
            | Op::Cast
            | Op::Reshape
            | Op::Permute(_)
            | Op::Broadcast
            | Op::Slice { .. }
            | Op::Pad { .. }
            | Op::Reduce { .. }
            | Op::Softmax
            | Op::CausalMask { .. }
            | Op::StopGradient => 1,
            Op::Binary(_)
            | Op::MatMul { .. }
            | Op::Conv2d { .. }
            | Op::Conv2dInputBwd { .. }
            | Op::Conv2dWeightBwd { .. }
            | Op::Concat { .. }
            | Op::Gather { .. }
            | Op::ScatterAdd { acc: false, .. }
            | Op::SoftmaxBwd
            | Op::SoftmaxXent { .. }
            | Op::Random { .. } => 2,
            Op::Where
            | Op::MatMulAdd { .. }
            | Op::ScatterAdd { acc: true, .. }
            | Op::PutAlongAxis { .. }
            | Op::SoftmaxXentBwd { .. }
            | Op::Dropout { .. } => 3,
            Op::DecayMul { .. } | Op::DecaySolve { .. } => 4,
        }
    }

    /// True for ops whose result type is not determined by their operands, so
    /// the node type must be given when the node is built.
    pub fn is_declared(&self) -> bool {
        matches!(
            self,
            Op::Const(_)
                | Op::Iota { .. }
                | Op::Cast
                | Op::Reshape
                | Op::Broadcast
                | Op::Pad { .. }
                | Op::ScatterAdd { .. }
                | Op::Conv2dInputBwd { .. }
                | Op::Conv2dWeightBwd { .. }
                | Op::Random { .. }
        )
    }

    /// The graph input this op reads, if it is a leaf.
    pub fn leaf(&self) -> Option<Leaf> {
        match *self {
            Op::Param(i) => Some(Leaf::Param(i)),
            Op::State(i) => Some(Leaf::State(i)),
            Op::Input(i) => Some(Leaf::Input(i)),
            Op::Scalar(i) => Some(Leaf::Scalar(i)),
            _ => None,
        }
    }
}

/// A value supplied to the graph from outside: a parameter, optimizer state,
/// batch input or runtime scalar.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Leaf {
    Param(u32),
    State(u32),
    Input(u32),
    Scalar(u32),
}

/// A buffer that persists across training steps and can be updated.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Persistent {
    Param(u32),
    State(u32),
}

#[derive(Clone, PartialEq, Debug)]
pub struct Node {
    pub op: Op,
    pub args: Vec<NodeId>,
    pub ty: TensorType,
    pub origin: Origin,
}

/// Initial value of a parameter or state when training starts from scratch.
#[derive(Clone, PartialEq, Debug)]
pub enum Init {
    Zeros,
    /// Every value is this number.
    Fill(f64),
    /// Independent samples from N(0, std^2). The generator is chosen by the
    /// runtime. Only the distribution is part of the IR.
    Normal {
        std: f64,
    },
    /// Independent samples from `-most` to `most`, each as likely.
    Uniform {
        most: f64,
    },
    /// Explicit row-major values, one per element. Used for small fixed
    /// tables and hand-written test graphs.
    Values(Vec<f64>),
}

/// How a parameter gets its storage.
#[derive(Clone, PartialEq, Debug)]
pub enum ParamSource {
    /// A root parameter with its own storage and initializer.
    Init(Init),
    /// A view of `params[parent][index]` along axis 0, produced by param
    /// split. The parent is a root parameter of shape `[n, ..s]` with
    /// `index < n`. This parameter has type `[..s]` and the same dtype.
    /// Once a parameter has split children it is storage only: no
    /// [`Op::Param`] node reads it and no update targets it.
    Slice { parent: u32, index: usize },
}

#[derive(Clone, PartialEq, Debug)]
pub struct ParamInfo {
    pub name: String,
    pub ty: TensorType,
    pub source: ParamSource,
    /// What the param is stored in, if the program says it: bf16 for one that
    /// `store q4 for frozen except` names, where others are quantized, or the
    /// q8, fp4 or f32 of `, q8 for wte, fp4 for up_w, f32 for *_norm`.
    pub stored: Option<DType>,
}

/// Optimizer state, one tensor per (state variable, parameter) pair.
#[derive(Clone, PartialEq, Debug)]
pub struct StateInfo {
    pub name: String,
    pub ty: TensorType,
    pub init: Init,
    /// The parameter this state belongs to, if any.
    pub param: Option<u32>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct InputInfo {
    pub name: String,
    pub ty: TensorType,
}

/// A runtime f32 scalar such as the learning rate or the step number.
#[derive(Clone, PartialEq, Debug)]
pub struct ScalarInfo {
    pub name: String,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Output {
    pub name: String,
    pub node: NodeId,
}

/// At the end of the step, `target` takes the value of node `value`. All
/// nodes see the values from the start of the step.
#[derive(Clone, PartialEq, Debug)]
pub struct Update {
    pub target: Persistent,
    pub value: NodeId,
}

/// The name of the state in which a step that accumulates gradients sums
/// those of param `param` over its batches.
pub fn grad_sum(param: &str) -> String {
    format!("accumulate.grad.{param}")
}

/// A whole program in Graph IR.
///
/// Invariants (checked by [`Graph::validate`]):
/// - `nodes` is topologically ordered: every arg of node `i` is less than `i`.
/// - Every node's type follows the op's rule in [`Op`].
/// - Declaration names are unique across params, states, inputs and scalars,
///   and output names are unique among outputs.
/// - Each persistent buffer is updated at most once, with a value of its type.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Graph {
    pub params: Vec<ParamInfo>,
    pub states: Vec<StateInfo>,
    pub inputs: Vec<InputInfo>,
    pub scalars: Vec<ScalarInfo>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<Output>,
    pub updates: Vec<Update>,
}

impl Graph {
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.index()]
    }

    pub fn ty(&self, id: NodeId) -> &TensorType {
        &self.nodes[id.index()].ty
    }

    /// Type of a leaf as declared, or `None` if the index is out of range.
    pub fn leaf_type(&self, leaf: Leaf) -> Option<TensorType> {
        match leaf {
            Leaf::Param(i) => self.params.get(i as usize).map(|p| p.ty.clone()),
            Leaf::State(i) => self.states.get(i as usize).map(|s| s.ty.clone()),
            Leaf::Input(i) => self.inputs.get(i as usize).map(|s| s.ty.clone()),
            Leaf::Scalar(i) => self
                .scalars
                .get(i as usize)
                .map(|_| TensorType::scalar(DType::F32)),
        }
    }

    pub fn leaf_name(&self, leaf: Leaf) -> Option<&str> {
        match leaf {
            Leaf::Param(i) => self.params.get(i as usize).map(|p| p.name.as_str()),
            Leaf::State(i) => self.states.get(i as usize).map(|s| s.name.as_str()),
            Leaf::Input(i) => self.inputs.get(i as usize).map(|s| s.name.as_str()),
            Leaf::Scalar(i) => self.scalars.get(i as usize).map(|s| s.name.as_str()),
        }
    }

    /// Finds a declaration by name.
    pub fn lookup(&self, name: &str) -> Option<Leaf> {
        fn find<'a>(mut names: impl Iterator<Item = &'a String>, name: &str) -> Option<u32> {
            names.position(|n| n == name).map(|i| i as u32)
        }
        find(self.params.iter().map(|p| &p.name), name)
            .map(Leaf::Param)
            .or_else(|| find(self.states.iter().map(|s| &s.name), name).map(Leaf::State))
            .or_else(|| find(self.inputs.iter().map(|i| &i.name), name).map(Leaf::Input))
            .or_else(|| find(self.scalars.iter().map(|s| &s.name), name).map(Leaf::Scalar))
    }

    pub fn output(&self, name: &str) -> Option<NodeId> {
        self.outputs.iter().find(|o| o.name == name).map(|o| o.node)
    }

    /// Whether the graph trains param `p`: it updates `p` or the state
    /// [`grad_sum`] of `p`. The part of a step that only sums the
    /// gradients of a batch does the latter, and its update runs apart.
    pub fn trains(&self, p: u32) -> bool {
        let sum = grad_sum(&self.params[p as usize].name);
        self.updates.iter().any(|u| match u.target {
            Persistent::Param(q) => q == p,
            Persistent::State(s) => {
                let s = &self.states[s as usize];
                s.param.is_none() && s.name == sum
            }
        })
    }

    /// Number of uses of each node by other nodes, outputs and updates.
    pub fn use_counts(&self) -> Vec<usize> {
        let mut uses = vec![0; self.nodes.len()];
        for n in &self.nodes {
            for a in &n.args {
                uses[a.index()] += 1;
            }
        }
        for o in &self.outputs {
            uses[o.node.index()] += 1;
        }
        for u in &self.updates {
            uses[u.value.index()] += 1;
        }
        uses
    }
}
