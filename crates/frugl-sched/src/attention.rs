//! Causal attention in a graph, which [`Target::Cuda`] runs as one kernel
//! and its gradients as another.
//!
//! The graph has them as five nodes, `softmax(causal_mask((q @ k.T) *
//! scale)) @ v`, and seven for the gradients. As kernels of their own they
//! read and write the scores and the probabilities of every query and key,
//! half of which the mask hides. One kernel computes them a tile at a time
//! and stores none, and the gradients compute the probabilities again.
//!
//! [`Target::Cuda`]: crate::Target::Cuda

use crate::schedule::{constant, is_view};
use frugl_ir::{BinaryOp, DType, Graph, NodeId, Op};

/// Most columns of the queries, keys and values that a kernel takes.
const COLUMNS: usize = 1024;

/// The nodes of an attention that one kernel computes.
#[derive(Clone, PartialEq, Debug)]
pub struct Found {
    pub q: NodeId,
    pub k: NodeId,
    pub v: NodeId,
    pub y: NodeId,
    pub scale: f32,
    /// The nodes between these, which get no buffer.
    inner: Vec<NodeId>,
    pub grad: Option<Grad>,
}

/// The gradients of an attention that another kernel computes.
#[derive(Copy, Clone, PartialEq, Debug)]
pub struct Grad {
    pub dy: NodeId,
    pub dq: NodeId,
    pub dk: NodeId,
    pub dv: NodeId,
}

/// What a node is to the attention of that index.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Part {
    Inner,
    Y(usize),
    Grad(usize),
}

/// The attentions of a graph.
pub struct Attentions {
    pub found: Vec<Found>,
    /// What each node is to one, if anything.
    pub part: Vec<Option<Part>>,
    /// Whether each node is a reshape between the matmul that made the
    /// queries, keys and values and an attention. The kernels read them
    /// where they lie, so it is worth to keep as a view.
    pub view: Vec<bool>,
}

/// Finds the attentions of `g`. If anything else reads the probabilities,
/// or only some of the gradients are there, the nodes keep their kernels.
pub fn attentions(g: &Graph) -> Attentions {
    let mut readers: Vec<Vec<NodeId>> = vec![Vec::new(); g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        for a in &n.args {
            readers[a.index()].push(NodeId(i as u32));
        }
    }
    let mut kept = vec![false; g.nodes.len()];
    for n in (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value)) {
        kept[n.index()] = true;
    }
    let find = Find { g, readers, kept };
    let mut all = Attentions {
        found: Vec::new(),
        part: vec![None; g.nodes.len()],
        view: vec![false; g.nodes.len()],
    };
    for i in 0..g.nodes.len() {
        let Some(f) = find.at(NodeId(i as u32)) else {
            continue;
        };
        let at = all.found.len();
        all.part[i] = Some(Part::Y(at));
        for n in &f.inner {
            all.part[n.index()] = Some(Part::Inner);
        }
        for n in f.grad.iter().flat_map(|d| [d.dq, d.dk, d.dv]) {
            all.part[n.index()] = Some(Part::Grad(at));
        }
        for mut n in [f.q, f.k, f.v] {
            while is_view(&g.node(n).op) {
                all.view[n.index()] = g.node(n).op == Op::Reshape;
                n = g.node(n).args[0];
            }
        }
        all.found.push(f);
    }
    all
}

struct Find<'g> {
    g: &'g Graph,
    readers: Vec<Vec<NodeId>>,
    /// The outputs and updates.
    kept: Vec<bool>,
}

const SCORES: Op = Op::MatMul {
    ta: false,
    tb: true,
};
const ROWS: Op = Op::MatMul {
    ta: false,
    tb: false,
};
const COLUMN_SUMS: Op = Op::MatMul {
    ta: true,
    tb: false,
};

impl Find<'_> {
    /// The attention whose result is node `y`.
    fn at(&self, y: NodeId) -> Option<Found> {
        let g = self.g;
        let &[p, v] = self.args(y, &ROWS)? else {
            return None;
        };
        let &[masked] = self.args(p, &Op::Softmax)? else {
            return None;
        };
        let fill = Op::CausalMask {
            fill: f64::NEG_INFINITY,
            window: None,
        };
        let &[scaled] = self.args(masked, &fill)? else {
            return None;
        };
        let (scores, scale) = self.scaled(scaled);
        let &[q, k] = self.args(scores, &SCORES)? else {
            return None;
        };
        let (ty, kty, r) = (g.ty(q), g.ty(k), g.ty(q).rank());
        let fits = ty == kty
            && r >= 2
            && g.ty(v).shape[..] == g.ty(y).shape[..]
            && ty.shape[..r - 1] == g.ty(v).shape[..g.ty(v).rank() - 1]
            && [q, v, y].iter().all(|&n| g.ty(n).dtype == DType::F32)
            && (g.ty(v).shape.iter().chain(&ty.shape)).all(|&d| d > 0)
            && ty.shape[r - 1].max(g.ty(v).shape[r - 1]) <= COLUMNS;
        let mut inner = vec![scores, masked, p];
        if scaled != scores {
            inner.push(scaled);
        }
        let once = |&n: &NodeId| self.readers(n).len() == 1;
        if !fits || !inner.iter().filter(|&&n| n != p).all(once) || self.kept[p.index()] {
            return None;
        }
        let found = |inner, grad| Found {
            q,
            k,
            v,
            y,
            scale,
            inner,
            grad,
        };
        if once(&p) {
            return Some(found(inner, None));
        }
        let (grad, more) = self.grad(p, y, [q, k, v], scale)?;
        inner.extend(more);
        Some(found(inner, Some(grad)))
    }

    /// The gradients of the attention with the probabilities `p`, which
    /// `y` and they read, and the nodes between them.
    fn grad(
        &self,
        p: NodeId,
        y: NodeId,
        [q, k, v]: [NodeId; 3],
        scale: f32,
    ) -> Option<(Grad, Vec<NodeId>)> {
        let others = self.readers(p).iter().copied().filter(|&n| n != y);
        let [a, b] = others.collect::<Vec<_>>()[..] else {
            return None;
        };
        let (dv, soft) = match self.g.node(a).op {
            Op::SoftmaxBwd => (b, a),
            _ => (a, b),
        };
        let &[x, dy] = self.args(dv, &COLUMN_SUMS)? else {
            return None;
        };
        let &[z, dp] = self.args(soft, &Op::SoftmaxBwd)? else {
            return None;
        };
        let same = self.args(dp, &SCORES)? == [dy, v] && self.only(dp, soft);
        let &[masked] = self.readers(soft) else {
            return None;
        };
        let zeros = Op::CausalMask {
            fill: 0.0,
            window: None,
        };
        self.args(masked, &zeros)?;
        let mut inner = vec![dp, soft, masked];
        let mut ds = masked;
        if let &[n] = self.readers(masked)
            && self.scaled(n) == (masked, scale)
        {
            inner.push(n);
            ds = n;
        }
        let &[a, b] = self.readers(ds) else {
            return None;
        };
        let (dq, dk) = if self.g.node(a).op == ROWS {
            (a, b)
        } else {
            (b, a)
        };
        let ok = same
            && (x, z) == (p, p)
            && (ds != masked || scale == 1.0)
            && self.args(dq, &ROWS)? == [ds, k]
            && self.args(dk, &COLUMN_SUMS)? == [ds, q]
            && [dy, dq, dk, dv].iter().all(|&n| self.g.ty(n).dtype == DType::F32)
            && !inner.iter().any(|n| self.kept[n.index()])
            // The kernel of the gradients runs where the first of them is.
            && [q, k, v, y, dy].iter().all(|&n| n < dq.min(dk).min(dv));
        ok.then_some((Grad { dy, dq, dk, dv }, inner))
    }

    /// The arguments of node `n` if it is `op`.
    fn args(&self, n: NodeId, op: &Op) -> Option<&[NodeId]> {
        let node = self.g.node(n);
        (node.op == *op).then_some(&node.args[..])
    }

    fn readers(&self, n: NodeId) -> &[NodeId] {
        &self.readers[n.index()]
    }

    fn only(&self, n: NodeId, reader: NodeId) -> bool {
        self.readers(n) == [reader]
    }

    /// The value and the constant if node `n` is their product, and else
    /// `n` and 1.
    fn scaled(&self, n: NodeId) -> (NodeId, f32) {
        let product = || {
            let &[x, y] = self.args(n, &Op::Binary(BinaryOp::Mul))? else {
                return None;
            };
            [(x, y), (y, x)].into_iter().find_map(|(v, c)| {
                let c = constant(self.g, c)? as f32;
                (c.is_finite() && constant(self.g, v).is_none()).then_some((v, c))
            })
        };
        product().unwrap_or((n, 1.0))
    }
}
