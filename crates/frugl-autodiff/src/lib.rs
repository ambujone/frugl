//! Reverse-mode automatic differentiation on frugl Graph IR.
//!
//! The pass is source to source: [`vjp`] and [`grad`] append the backward
//! pass to the graph as ordinary nodes, so later passes see one joint graph.
//! Those nodes can be differentiated again: [`hvp`] gives the product of the
//! Hessian of a loss with a vector.
//! [`build_step`] turns a forward graph into a training step graph: param
//! split ([`split_params`]), the gradient of the loss with respect to every
//! parameter, and one optimizer update per parameter. The update is either
//! a built-in [`Optimizer`], for `.fgir` graphs, which have no optimizer of
//! their own, or a program's optimizer step instantiated for every
//! parameter by [`build_template_step`].
//!
//! Every node the pass adds carries an [`Origin`](frugl_ir::Origin) with
//! [`Phase::Backward`](frugl_ir::Phase) (or `Phase::Update` for optimizer
//! nodes) and a scope derived from the forward node it belongs to, for
//! example `fwd/l0/mlp` becomes `bwd/l0/mlp`.

mod cards;
mod emit;
mod gather;
mod optim;
mod rules;
mod split;
mod sweep;
mod template;

pub use cards::{Cards, Held, cut};
pub use gather::{
    ACCUM, LOSS_SUM, MICRO, StepOptions, count_of_batch, is_sum, sums_of_batch, sums_targets,
    targets_of_loss, update_of_sums,
};
pub use optim::{Optimizer, Step, build_step};
pub use split::split_params;
pub use sweep::{grad, hvp, vjp};
pub use template::{Template, build_template_step, build_template_step_with};

use frugl_ir::NodeId;

/// A graph that cannot be differentiated as asked. `node` is set when the
/// problem is local to one node.
pub use frugl_ir::IrError as AdError;

fn error(node: Option<NodeId>, message: impl Into<String>) -> AdError {
    let message = message.into();
    AdError { node, message }
}
