//! Joined matmuls: the products of one value with several small matrices
//! that a step trains, and the products of their gradients, as one GEMM
//! each.
//!
//! The adapters of a LoRA model that read the same value `x`, such as
//! those of the query, key and value layers of a block, each compute
//!
//! ```text
//! y = x @ a.T          the product with the matrix `a`, `[r, k]`
//! ```
//!
//! and the backward pass computes for each, from the gradient `dy` of `y`,
//!
//! ```text
//! da = dy.T @ x        the gradient of `a`
//! dx = dy @ a          its part of the gradient of `x`, if `x` has one
//! ```
//!
//! These products are short and a GPU spends most of their time starting
//! them. So they are joined in three ways, each on its own terms:
//!
//! - With the matrices stored one below the other in `A`, the values `y`
//!   are the columns of `x @ A.T`. The matrices stay where they are
//!   stored and are copied into `A` in every step.
//! - With the gradients `dy` stored side by side in `D`, the gradients
//!   `da` are the rows of `D.T @ x`. Each `dy` must be a matmul, whose
//!   GEMM then stores it in its columns of `D`.
//! - If `D` holds the gradients in the order in which `A` holds their
//!   matrices and adds are the only readers of the parts `dx`, up to the
//!   sum of them all, that sum is `D @ A`.
//!
//! Each element of `y` and `da` is the sum of the same products as before.
//! The sum of the parts `dx` is one sum of all their products, where each
//! part was rounded before it was added.
//!
//! The gradients `da` are joined only if nothing reads one of them before
//! the last is computed. The planner moves the update of each matrix up to
//! its gradient, so it asks [`joined_gradients`] what to wait for.

use crate::schedule::plain;
use frugl_ir::{BinaryOp, DType, Graph, Node, NodeId, Op};
use std::collections::BTreeMap;

/// Matmuls whose results are parts of one matrix.
#[derive(Clone, PartialEq, Debug, Default)]
pub(crate) struct Group {
    pub nodes: Vec<NodeId>,
    /// The first row of each result in the matrix, or for the gradients
    /// `dy` its first column.
    pub at: Vec<usize>,
    /// The rows, or columns, of them all.
    pub size: usize,
}

impl Group {
    /// The group of `nodes`, which come with the rows or columns of their
    /// results, in their order.
    fn of(nodes: impl IntoIterator<Item = (NodeId, usize)>) -> Group {
        let mut group = Group::default();
        for (n, size) in nodes {
            group.nodes.push(n);
            group.at.push(group.size);
            group.size += size;
        }
        group
    }
}

/// The joined matmuls of one value `x`. Either group may be empty.
#[derive(Clone, PartialEq, Debug, Default)]
pub(crate) struct Join {
    /// The products `x @ a.T`.
    pub down: Group,
    /// The products `dy.T @ x`. The gradient `dy` of each has the place
    /// of its product with [`Role::Grad`].
    pub weight: Group,
    /// The products `dy @ a` that are one GEMM, if any: one for each
    /// matrix of `down` and each gradient of `weight`, in their order.
    pub input: Vec<NodeId>,
}

/// What a matmul of a [`Join`] computes.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// `x @ a.T`.
    Down,
    /// `dy`.
    Grad,
    /// `dy.T @ x`.
    Weight,
    /// `dy @ a`.
    Input,
}

/// A matmul's place in a join: the index of the join in
/// [`Joins::joins`], what the matmul computes and its index in its group.
pub(crate) type Place = (usize, Role, usize);

#[derive(Clone, PartialEq, Debug, Default)]
pub(crate) struct Joins {
    pub joins: Vec<Join>,
    /// The place of each node that is a matmul of a join.
    pub place: Vec<Option<Place>>,
}

impl Joins {
    /// No joins in a graph of `nodes` nodes.
    pub fn none(nodes: usize) -> Joins {
        Joins {
            joins: Vec::new(),
            place: vec![None; nodes],
        }
    }

    /// True if node `n` is the product `dy @ a` of a join and not the last
    /// of them. It adds nothing to the sum of them: the last one holds it.
    pub fn zero(&self, n: NodeId) -> bool {
        match self.place[n.index()] {
            Some((j, Role::Input, _)) => self.joins[j].input.iter().max() != Some(&n),
            _ => false,
        }
    }

    /// True if the GEMM of matmul `n` stores its products among those of
    /// others, or `n` has none of its own: any matmul of a join but the
    /// last product `dy @ a`.
    pub fn shared(&self, n: NodeId) -> bool {
        self.zero(n) || self.place[n.index()].is_some_and(|p| p.1 != Role::Input)
    }

    /// For each node, its other operand if it adds a product that is
    /// [`Joins::zero`] to a value of its own type. Its value is then that
    /// operand.
    pub fn passed(&self, g: &Graph) -> Vec<Option<NodeId>> {
        let pass = |n: &Node| {
            let (Op::Binary(BinaryOp::Add), &[x, y]) = (&n.op, &n.args[..]) else {
                return None;
            };
            [(x, y), (y, x)].into_iter().find_map(|(zero, other)| {
                (self.zero(zero) && *g.ty(other) == n.ty).then_some(other)
            })
        };
        g.nodes.iter().map(pass).collect()
    }
}

/// The node that `n` is a reshape of, or `n`.
fn source(g: &Graph, mut n: NodeId) -> NodeId {
    while g.node(n).op == Op::Reshape {
        n = g.node(n).args[0];
    }
    n
}

struct Finder<'g> {
    g: &'g Graph,
    /// Whether each node is a matmul whose GEMM has no limits and reads
    /// its matrices where they are stored.
    plain: &'g [bool],
    uses: Vec<usize>,
    /// The nodes that read each node.
    readers: Vec<Vec<NodeId>>,
    /// The places given so far.
    place: Vec<Option<Place>>,
}

impl Finder<'_> {
    /// True if `n` is `of` or `of` with its leading dims folded into the
    /// rows of a matrix.
    fn folds(&self, n: NodeId, of: NodeId) -> bool {
        let (ty, all) = (self.g.ty(n), self.g.ty(of));
        let cols = all.shape[all.rank() - 1];
        source(self.g, n) == of && ty.shape == [all.elems() / cols, cols]
    }

    /// The rows of the matrix of `down`, a product `x @ a.T`, if `a` is
    /// an f32 param that the step trains, or one index of a split one. A
    /// step that only sums the gradients of a batch makes the same joins as
    /// the step with the update, so their GEMMs give the same bits.
    fn trained(&self, down: NodeId) -> Option<usize> {
        let g = self.g;
        let node = g.node(down);
        let [x, a] = node.args[..] else { return None };
        let (xty, aty) = (g.ty(x), g.ty(a));
        let Op::Param(p) = g.node(source(g, a)).op else {
            return None;
        };
        let f32s = [xty, aty, &node.ty].iter().all(|t| t.dtype == DType::F32);
        let fits = self.plain[down.index()] && g.trains(p) && f32s;
        (fits && aty.rank() == 2 && xty.rank() >= 2).then_some(aty.shape[0])
    }

    /// The gradient `dy` and its columns if `weight` is a product
    /// `dy.T @ x`, where `dy` is a matmul with the leading dims of `x`.
    /// The product reads both as they are or with those dims folded into
    /// rows.
    fn gradient(&self, weight: NodeId, x: NodeId) -> Option<(NodeId, usize)> {
        let g = self.g;
        let [d, x2] = g.node(weight).args[..] else {
            return None;
        };
        let dy = source(g, d);
        let (ty, xty) = (g.ty(dy), g.ty(x));
        if ty.rank() != xty.rank() || ty.rank() < 2 {
            return None;
        }
        let lead = ty.rank() - 1;
        let fits = self.plain[dy.index()]
            && self.plain[weight.index()]
            && ty.dtype == DType::F32
            && xty.dtype == DType::F32
            && ty.shape[..lead] == xty.shape[..lead]
            && self.folds(d, dy)
            && self.folds(x2, x);
        fits.then_some((dy, ty.shape[lead]))
    }

    /// True if every reader of `n` comes after node `last`, where the
    /// readers of a reshape of `n` count as its own: a reshape of a
    /// result that is stored row after row is a view.
    fn read_after(&self, n: NodeId, last: NodeId) -> bool {
        self.readers[n.index()]
            .iter()
            .all(|&r| match self.g.node(r).op {
                Op::Reshape => self.read_after(r, last),
                _ => r > last,
            })
    }

    /// The adds that sum node `n` with other values, as long as nothing
    /// else reads it or their sum so far.
    fn chain(&self, mut n: NodeId) -> Vec<NodeId> {
        let mut adds = Vec::new();
        while let (1, [r]) = (self.uses[n.index()], &self.readers[n.index()][..]) {
            let add = self.g.node(*r);
            if add.op != Op::Binary(BinaryOp::Add) || add.ty != *self.g.ty(n) {
                break;
            }
            adds.push(*r);
            n = *r;
        }
        adds
    }

    /// The group of `nodes`, which come with the rows or columns of their
    /// results: the smallest first, as long as they have together no more
    /// than `most`, in the order of the nodes in the graph. No group has
    /// one node or a node that has a place.
    fn group(&self, mut nodes: Vec<(NodeId, usize)>, most: usize) -> Group {
        nodes.retain(|n| self.place[n.0.index()].is_none());
        nodes.sort_by_key(|n| n.1);
        let mut size = 0;
        nodes.retain(|n| {
            size += n.1;
            size <= most
        });
        nodes.sort();
        match nodes.len() {
            0 | 1 => Group::default(),
            _ => Group::of(nodes),
        }
    }

    /// The products `dy @ a` of the matrices of `down`, one for each
    /// gradient of `grads`, in the order of `down`, if they can be one
    /// GEMM where the last of them is in the graph: each is the only
    /// product of its matrix and gradient, each meets the last one in a
    /// sum that only adds lead to, and that one comes after the first of
    /// `down`, whose kernels copy the matrices.
    fn inputs(&self, down: &Group, grads: &[NodeId], x: NodeId) -> Option<Vec<NodeId>> {
        let g = self.g;
        let part = |&d: &NodeId| {
            let a = g.node(d).args[1];
            let is = |n: &NodeId| {
                let node = g.node(*n);
                node.op
                    == (Op::MatMul {
                        ta: false,
                        tb: false,
                    })
                    && self.plain[n.index()]
                    && node.args[1] == a
                    && node.ty == *g.ty(x)
            };
            let mut parts = self.readers[a.index()].iter().copied().filter(is);
            let (part, None) = (parts.next()?, parts.next()) else {
                return None;
            };
            let free = self.place[part.index()].is_none() && !grads.contains(&part);
            (free && grads.contains(&g.node(part).args[0])).then_some(part)
        };
        let parts: Vec<NodeId> = down.nodes.iter().map(part).collect::<Option<_>>()?;
        let mut read: Vec<NodeId> = parts.iter().map(|&p| g.node(p).args[0]).collect();
        read.sort();
        read.dedup();
        let last = *parts.iter().max()?;
        let sum = self.chain(last);
        let summed = (parts.iter().filter(|p| **p != last))
            .all(|&p| self.chain(p).iter().any(|add| sum.contains(add)));
        (read.len() == grads.len() && summed && down.nodes[0] < last).then_some(parts)
    }

    /// The join of `x`, which the products `downs` and `weights` read.
    fn join(&self, x: NodeId, downs: &[NodeId], weights: &[NodeId]) -> Join {
        let g = self.g;
        let cols = g.ty(x).shape.last().copied().unwrap_or(0);
        let trained = |&d: &NodeId| Some((d, self.trained(d)?));
        let down = self.group(downs.iter().filter_map(trained).collect(), cols);
        // A gradient that two products read has one place.
        let found: Vec<(NodeId, NodeId, usize)> = (weights.iter())
            .filter_map(|&w| self.gradient(w, x).map(|(dy, cols)| (w, dy, cols)))
            .collect();
        let own = |f: &&(NodeId, NodeId, usize)| {
            self.place[f.1.index()].is_none()
                && !down.nodes.contains(&f.1)
                && found.iter().filter(|o| o.1 == f.1).count() == 1
        };
        let sized = found.iter().filter(own).map(|f| (f.0, f.2)).collect();
        let mut weight = self.group(sized, cols);
        let last = weight.nodes.iter().max().copied();
        let late = |w: &NodeId| last.is_some_and(|last| *w == last || self.read_after(*w, last));
        if !weight.nodes.iter().all(late) {
            weight = Group::default();
        }
        let grad = |w: &NodeId| found.iter().find(|f| f.0 == *w).unwrap().1;
        let grads: Vec<NodeId> = weight.nodes.iter().map(grad).collect();
        let input = match down.nodes.len() == grads.len() && !grads.is_empty() {
            true => self.inputs(&down, &grads, x).unwrap_or_default(),
            false => Vec::new(),
        };
        // The gradients in the order of their matrices.
        if !input.is_empty() {
            let read = |i: &NodeId| {
                let f = found.iter().find(|f| f.1 == g.node(*i).args[0]).unwrap();
                (f.0, f.2)
            };
            weight = Group::of(input.iter().map(read));
        }
        Join {
            down,
            weight,
            input,
        }
    }
}

/// The joins of `g`: one for each value `x` whose products `x @ a.T` or
/// `dy.T @ x` make a group (see [`Finder::group`]). Only matmuls of
/// `plain`, whose GEMMs have no limits and read their matrices where they
/// are stored, are joined. A group has no more
/// rows together than `x` has columns, so the joined matrix is no larger
/// than a square one and copying it costs little next to the products, as
/// it is for low-rank adapters.
pub(crate) fn joins(g: &Graph, plain: &[bool]) -> Joins {
    let mut readers = vec![Vec::new(); g.nodes.len()];
    let mut read: BTreeMap<NodeId, [Vec<NodeId>; 2]> = BTreeMap::new();
    for (i, n) in g.nodes.iter().enumerate() {
        let id = NodeId(i as u32);
        for a in &n.args {
            readers[a.index()].push(id);
        }
        match n.op {
            Op::MatMul {
                ta: false,
                tb: true,
            } => read.entry(n.args[0]).or_default()[0].push(id),
            Op::MatMul {
                ta: true,
                tb: false,
            } => read.entry(source(g, n.args[1])).or_default()[1].push(id),
            _ => {}
        }
    }
    let mut f = Finder {
        g,
        plain,
        uses: g.use_counts(),
        readers,
        place: vec![None; g.nodes.len()],
    };
    let mut joins = Vec::new();
    for (x, [downs, weights]) in read {
        let join = f.join(x, &downs, &weights);
        if join.down.nodes.is_empty() && join.weight.nodes.is_empty() {
            continue;
        }
        let grads = join
            .weight
            .nodes
            .iter()
            .map(|w| source(g, g.node(*w).args[0]));
        let roles = [
            (Role::Down, join.down.nodes.clone()),
            (Role::Grad, grads.collect()),
            (Role::Weight, join.weight.nodes.clone()),
            (Role::Input, join.input.clone()),
        ];
        for (role, nodes) in roles {
            for (i, n) in nodes.into_iter().enumerate() {
                f.place[n.index()] = Some((joins.len(), role, i));
            }
        }
        joins.push(join);
    }
    Joins {
        joins,
        place: f.place,
    }
}

/// For each join that [`schedule_for`](crate::schedule_for) makes of the
/// backward pass of `g` for [`Target::Cuda`](crate::Target::Cuda), the
/// matmuls that compute the gradients of its matrices and those that compute
/// the parts of the gradient of its value. They stay joined only if nothing
/// reads one of the gradients before the last of them is computed.
pub fn joined_gradients(g: &Graph) -> Vec<Vec<NodeId>> {
    (joins(g, &plain(g)).joins.into_iter())
        .filter(|join| !join.weight.nodes.is_empty())
        .map(|join| [join.weight.nodes, join.input].concat())
        .collect()
}
