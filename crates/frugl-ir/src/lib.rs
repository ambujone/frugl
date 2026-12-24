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
pub mod text;
mod types;
mod validate;
mod zero;

pub use chain::chain;
pub use graph::{
    BinaryOp, Graph, Init, InputInfo, Leaf, Node, NodeId, Op, Output, ParamInfo, ParamSource,
    Persistent, ReduceOp, ScalarInfo, StateInfo, UnaryOp, Update, grad_sum,
};
pub use types::{DType, Origin, Phase, QBLOCK, Span, TensorType, contiguous_strides, sum_bytes};
pub use validate::{IrError, infer_type, take_shape};
pub use zero::zero_with;
