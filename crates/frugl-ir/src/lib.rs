//! The frugl intermediate representation.
//!
//! [`Graph`] is the Graph IR: SSA tensor operations in topological order,
//! produced by the front end and transformed by autodiff, simplification and
//! fusion. Each [`Op`] documents its exact semantics. [`text`] defines the
//! `.fgir` text format and [`Graph::validate`] checks all invariants.

mod builder;
mod chain;
pub mod dropout;
mod eval;
mod graph;
pub mod math;
mod round;
pub mod text;
mod types;
mod validate;

pub use chain::chain;
pub use graph::{
    BinaryOp, Graph, Init, InputInfo, Leaf, Node, NodeId, Op, Output, ParamInfo, ParamSource,
    Persistent, ReduceOp, ScalarInfo, StateInfo, UnaryOp, Update, grad_sum,
};
pub use round::{bf16_bits, f16_round};
pub use types::{
    DType, FP4, Origin, Phase, QBLOCK, Span, TINY, TensorType, contiguous_strides, fp4_code,
    sum_bytes,
};
pub use validate::{IrError, infer_type, take_shape};

/// How the names start of the outputs that one card of a split graph gives to
/// the other and of the inputs that take them there. The number of the value
/// comes after it.
pub const CROSS: &str = "cross.";

/// The runtime scalar that multiplies the gradient of the loss in a step that
/// keeps its gradients in f16, a power of two. The step divides the gradients
/// of the params by it. No name in a program has a dot.
pub const SCALE: &str = "gradient.scale";
