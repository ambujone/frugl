//! Reverse-mode automatic differentiation on frugl Graph IR.
//!
//! The pass is source to source: [`vjp`] and [`grad`] append the backward
//! pass to the graph as ordinary nodes, so later passes see one joint graph.
//!
//! Every node the pass adds carries an [`Origin`](frugl_ir::Origin) with
//! [`Phase::Backward`](frugl_ir::Phase) and a scope derived from the
//! forward node it belongs to, for example `fwd/l0/mlp` becomes `bwd/l0/mlp`.

mod emit;
mod rules;
mod sweep;

pub use sweep::{grad, vjp};

use frugl_ir::NodeId;
use std::fmt;

/// A graph that cannot be differentiated as asked. `node` is set when the
/// problem is local to one node.
#[derive(Clone, PartialEq, Debug)]
pub struct AdError {
    pub node: Option<NodeId>,
    pub message: String,
}

impl AdError {
    fn new(node: Option<NodeId>, message: impl Into<String>) -> AdError {
        AdError {
            node,
            message: message.into(),
        }
    }
}

impl fmt::Display for AdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.node {
            Some(n) => write!(f, "{n}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for AdError {}
