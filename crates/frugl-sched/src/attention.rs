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

/// Most columns of a query and a value together that a kernel takes. The
/// gradients keep tiles of both kinds in shared memory.
const COLUMNS: usize = 1024;

/// Most positions. On a T4 these kernels are faster than the matmuls up to
/// 128 and as fast at 256, where they still need less memory. With more, the
/// large matmuls come close to the speed of the GPU and win, although they
/// also compute and store what the mask hides.
const POSITIONS: usize = 256;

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
    /// The queries, keys and values, which the backward pass may have
    /// computed again.
    pub q: NodeId,
    pub k: NodeId,
    pub v: NodeId,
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
        let again = f.grad.iter().flat_map(|d| [d.q, d.k, d.v]);
        for mut n in [f.q, f.k, f.v].into_iter().chain(again) {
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

/// What the probabilities of an attention are computed from.
struct Probabilities {
    q: NodeId,
    k: NodeId,
    scale: f32,
    /// The nodes between these, with the probabilities.
    inner: Vec<NodeId>,
}

impl Find<'_> {
    /// The attention whose result is node `y`.
    fn at(&self, y: NodeId) -> Option<Found> {
        let g = self.g;
        let &[p, v] = self.args(y, &ROWS)? else {
            return None;
        };
        let x = self.probabilities(p)?;
        let (ty, kty, r) = (g.ty(x.q), g.ty(x.k), g.ty(x.q).rank());
        let fits = ty == kty
            && r >= 2
            && g.ty(v).shape[..] == g.ty(y).shape[..]
            && ty.shape[..r - 1] == g.ty(v).shape[..g.ty(v).rank() - 1]
            && [x.q, v, y].iter().all(|&n| g.ty(n).dtype == DType::F32)
            && (g.ty(v).shape.iter().chain(&ty.shape)).all(|&d| d > 0)
            && ty.shape[r - 1] + g.ty(v).shape[r - 1] <= COLUMNS
            && ty.shape[r - 2] <= POSITIONS;
        if !fits {
            return None;
        }
        // A budget can have the backward pass compute the probabilities
        // again, so they may be other nodes there.
        let grad = (0..g.nodes.len() as u32).map(NodeId).find_map(|soft| {
            let &[z, _] = self.args(soft, &Op::SoftmaxBwd)? else {
                return None;
            };
            let (grad, more) = self
                .same(z, p, 0)
                .then(|| self.grad(z, soft, y, [x.q, x.k, v]))??;
            let inner = [&x.inner[..], &more].concat();
            self.closed(&inner, &[y, grad.dq, grad.dk, grad.dv])
                .then_some((Some(grad), inner))
        });
        let alone = || self.closed(&x.inner, &[y]).then(|| (None, x.inner.clone()));
        let (grad, inner) = grad.or_else(alone)?;
        Some(Found {
            q: x.q,
            k: x.k,
            v,
            y,
            scale: x.scale,
            inner,
            grad,
        })
    }

    fn probabilities(&self, p: NodeId) -> Option<Probabilities> {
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
        let mut inner = vec![scores, masked, p];
        if scaled != scores {
            inner.push(scaled);
        }
        Some(Probabilities { q, k, scale, inner })
    }

    /// The gradients that the gradient `soft` of the softmax is for, of the
    /// attention that has the result `y` and reads `from`, and the nodes
    /// between them and the probabilities `p`.
    fn grad(
        &self,
        p: NodeId,
        soft: NodeId,
        y: NodeId,
        from: [NodeId; 3],
    ) -> Option<(Grad, Vec<NodeId>)> {
        let x = self.probabilities(p)?;
        let others = self.readers(p).iter().copied();
        let [dv] = others.filter(|&n| n != y && n != soft).collect::<Vec<_>>()[..] else {
            return None;
        };
        let &[of, dy] = self.args(dv, &COLUMN_SUMS)? else {
            return None;
        };
        let &[_, dp] = self.args(soft, &Op::SoftmaxBwd)? else {
            return None;
        };
        let &[d, v] = self.args(dp, &SCORES)? else {
            return None;
        };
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
            && self.scaled(n) == (masked, x.scale)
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
        let (&[ds1, k], &[ds2, q]) = (self.args(dq, &ROWS)?, self.args(dk, &COLUMN_SUMS)?) else {
            return None;
        };
        // The kernel runs where the first of the gradients is. What the
        // backward pass computes again only after that, it reads from the
        // forward pass.
        let first = dq.min(dk).min(dv);
        let before = |n: NodeId, f: NodeId| if n < first { n } else { f };
        let ok = of == p
            && d == dy
            && (ds1, ds2) == (ds, ds)
            && (ds != masked || x.scale == 1.0)
            && [q, k, v].iter().zip(from).all(|(&n, f)| self.same(n, f, 0))
            && [dy, dq, dk, dv]
                .iter()
                .all(|&n| self.g.ty(n).dtype == DType::F32)
            && y.max(dy) < first;
        inner.extend(x.inner);
        let grad = Grad {
            q: before(q, from[0]),
            k: before(k, from[1]),
            v: before(v, from[2]),
            dy,
            dq,
            dk,
            dv,
        };
        ok.then_some((grad, inner))
    }

    /// True if nothing but `inner` and `ends` reads the nodes `inner`.
    fn closed(&self, inner: &[NodeId], ends: &[NodeId]) -> bool {
        inner.iter().all(|&n| {
            let mut readers = self.readers(n).iter();
            !self.kept[n.index()] && readers.all(|r| inner.contains(r) || ends.contains(r))
        })
    }

    /// True if the nodes are the same or the same ops on the same values, as
    /// a value is that the backward pass computes again. `depth` ops after
    /// the first two it gives up.
    fn same(&self, a: NodeId, b: NodeId, depth: usize) -> bool {
        let (x, y) = (self.g.node(a), self.g.node(b));
        a == b
            || depth < 16
                && x.op == y.op
                && x.ty == y.ty
                && x.args.len() == y.args.len()
                && (x.args.iter().zip(&y.args)).all(|(&a, &b)| self.same(a, b, depth + 1))
    }

    /// The arguments of node `n` if it is `op`.
    fn args(&self, n: NodeId, op: &Op) -> Option<&[NodeId]> {
        let node = self.g.node(n);
        (node.op == *op).then_some(&node.args[..])
    }

    fn readers(&self, n: NodeId) -> &[NodeId] {
        &self.readers[n.index()]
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
