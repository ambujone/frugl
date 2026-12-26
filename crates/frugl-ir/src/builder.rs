//! Construction helpers. Nodes are type-checked as they are added.
//! Declarations, outputs and updates are only checked by [`Graph::validate`].

use crate::graph::{
    BinaryOp, Graph, Init, InputInfo, Node, NodeId, Op, Output, ParamInfo, ParamSource, Persistent,
    ScalarInfo, StateInfo, UnaryOp, Update,
};
use crate::types::{Origin, TensorType};

impl Graph {
    pub fn add_param(&mut self, name: &str, ty: TensorType, init: Init) -> u32 {
        self.params.push(ParamInfo {
            name: name.into(),
            ty,
            source: ParamSource::Init(init),
            exact: false,
        });
        self.params.len() as u32 - 1
    }

    pub fn add_state(&mut self, name: &str, ty: TensorType, init: Init, param: Option<u32>) -> u32 {
        self.states.push(StateInfo {
            name: name.into(),
            ty,
            init,
            param,
        });
        self.states.len() as u32 - 1
    }

    pub fn add_input(&mut self, name: &str, ty: TensorType) -> u32 {
        self.inputs.push(InputInfo {
            name: name.into(),
            ty,
        });
        self.inputs.len() as u32 - 1
    }

    pub fn add_scalar(&mut self, name: &str) -> u32 {
        self.scalars.push(ScalarInfo { name: name.into() });
        self.scalars.len() as u32 - 1
    }

    /// Appends a node after checking its type. `declared` is required for ops
    /// where [`Op::is_declared`] holds and optional otherwise.
    pub fn push(
        &mut self,
        op: Op,
        args: &[NodeId],
        declared: Option<TensorType>,
        origin: Origin,
    ) -> Result<NodeId, String> {
        if let Some(a) = args.iter().find(|a| a.index() >= self.nodes.len()) {
            return Err(format!("operand {a} does not exist"));
        }
        let ty = self.node_type(&op, args, declared.as_ref())?;
        self.nodes.push(Node {
            op,
            args: args.to_vec(),
            ty,
            origin,
        });
        Ok(NodeId(self.nodes.len() as u32 - 1))
    }

    /// Appends a node whose type follows from its operands, panicking on a
    /// type error. Intended for tests and passes that construct known-good
    /// graphs.
    pub fn op(&mut self, op: Op, args: &[NodeId]) -> NodeId {
        let name = op.name();
        self.push(op, args, None, Origin::default())
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// As [`Graph::op`], for declared ops.
    pub fn op_typed(&mut self, op: Op, args: &[NodeId], ty: TensorType) -> NodeId {
        let name = op.name();
        self.push(op, args, Some(ty), Origin::default())
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    pub fn unary(&mut self, u: UnaryOp, x: NodeId) -> NodeId {
        self.op(Op::Unary(u), &[x])
    }

    pub fn binary(&mut self, b: BinaryOp, x: NodeId, y: NodeId) -> NodeId {
        self.op(Op::Binary(b), &[x, y])
    }

    pub fn add_output(&mut self, name: &str, node: NodeId) {
        self.outputs.push(Output {
            name: name.into(),
            node,
        });
    }

    pub fn add_update(&mut self, target: Persistent, value: NodeId) {
        self.updates.push(Update { target, value });
    }
}
