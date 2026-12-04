//! Node construction for generated code. Every node gets the same origin.

use frugl_ir::{BinaryOp, Graph, NodeId, Op, Origin, ReduceOp, TensorType, UnaryOp};

pub(crate) struct Emit<'g> {
    pub g: &'g mut Graph,
    pub origin: Origin,
}

impl Emit<'_> {
    /// Appends a node. Generated nodes are well typed by construction, so a
    /// type error is a bug in this crate.
    pub fn push(&mut self, op: Op, args: &[NodeId], ty: Option<&TensorType>) -> NodeId {
        let name = op.name();
        self.g
            .push(op, args, ty.cloned(), self.origin.clone())
            .unwrap_or_else(|e| panic!("autodiff built an ill-typed {name}: {e}"))
    }

    pub fn op(&mut self, op: Op, args: &[NodeId]) -> NodeId {
        self.push(op, args, None)
    }

    pub fn typed(&mut self, op: Op, args: &[NodeId], ty: &TensorType) -> NodeId {
        self.push(op, args, Some(ty))
    }

    pub fn ty(&self, id: NodeId) -> TensorType {
        self.g.ty(id).clone()
    }

    pub fn konst(&mut self, v: f64, ty: &TensorType) -> NodeId {
        self.typed(Op::Const(v), &[], ty)
    }

    /// A constant with the type of `like`.
    pub fn konst_like(&mut self, v: f64, like: NodeId) -> NodeId {
        let ty = self.ty(like);
        self.konst(v, &ty)
    }

    pub fn un(&mut self, u: UnaryOp, x: NodeId) -> NodeId {
        self.op(Op::Unary(u), &[x])
    }

    pub fn bin(&mut self, b: BinaryOp, x: NodeId, y: NodeId) -> NodeId {
        self.op(Op::Binary(b), &[x, y])
    }

    pub fn add(&mut self, x: NodeId, y: NodeId) -> NodeId {
        self.bin(BinaryOp::Add, x, y)
    }

    pub fn sub(&mut self, x: NodeId, y: NodeId) -> NodeId {
        self.bin(BinaryOp::Sub, x, y)
    }

    pub fn mul(&mut self, x: NodeId, y: NodeId) -> NodeId {
        self.bin(BinaryOp::Mul, x, y)
    }

    pub fn div(&mut self, x: NodeId, y: NodeId) -> NodeId {
        self.bin(BinaryOp::Div, x, y)
    }

    pub fn neg(&mut self, x: NodeId) -> NodeId {
        self.un(UnaryOp::Neg, x)
    }

    pub fn select(&mut self, cond: NodeId, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Where, &[cond, a, b])
    }

    /// `x` with the type `ty` by reshape, or `x` itself if it already has it.
    pub fn reshape(&mut self, x: NodeId, ty: &TensorType) -> NodeId {
        if *self.g.ty(x) == *ty {
            x
        } else {
            self.typed(Op::Reshape, &[x], ty)
        }
    }

    /// `x` broadcast to `ty`, or `x` itself if it already has that type.
    pub fn broadcast(&mut self, x: NodeId, ty: &TensorType) -> NodeId {
        if *self.g.ty(x) == *ty {
            x
        } else {
            self.typed(Op::Broadcast, &[x], ty)
        }
    }

    pub fn sum(&mut self, x: NodeId, axes: Vec<usize>, keep: bool) -> NodeId {
        self.op(
            Op::Reduce {
                op: ReduceOp::Sum,
                axes,
                keep,
            },
            &[x],
        )
    }
}
