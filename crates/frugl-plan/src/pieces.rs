//! The LM head and the cross entropy over a few rows of tokens at a time.

use crate::remat::node_flops;
use crate::report::fmt_bytes;
use frugl_ir::{DType, Graph, Node, NodeId, Op, Origin, Phase, TensorType};
use std::fmt;

/// The most pieces that the rows of the logits are cut into. The logits then
/// take about as much as what a layer holds for a row, even for a vocabulary
/// of 150,000 tokens.
const PIECES: usize = 16;

/// The least rows of a piece. Each piece reads the whole head and writes its
/// whole gradient, which takes long next to the products of fewer rows.
const ROWS: usize = 128;

/// Reading the head and writing its gradient once more takes about as long
/// as the products of this many rows.
const READ: u64 = 64;

/// The least bytes of logits worth cutting. Each piece adds about five
/// kernels to the step.
const LEAST: u64 = 16 << 20;

/// How [`pieces`] cut the logits of a step.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Pieces {
    pub count: usize,
    /// Bytes of the whole logits.
    pub logits: u64,
    /// Bytes of the logits of the largest piece.
    pub piece: u64,
    /// The FLOPs that take about as long as what the pieces add to the
    /// products of the head.
    pub slower: u64,
}

impl fmt::Display for Pieces {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the head and the loss in {} pieces, with {} of logits at a time in place of {}",
            self.count,
            fmt_bytes(self.piece),
            fmt_bytes(self.logits)
        )
    }
}

/// `g` with its largest logits, the losses that read them and the gradients
/// that come from them computed for a few rows of tokens after another, so
/// that the logits are never whole. `g` is a training step or a forward
/// graph. The result has the same outputs and updates, bit for bit where a
/// GEMM adds in the order of `k`, as the portable one does.
///
/// Going back from the logits, the cut covers the matmuls that make them and
/// the elementwise ops after those. Going on from there it covers the losses
/// and the gradients that are as wide as the vocabulary, up to the matmuls
/// that make them narrow:
///
/// - One over the vocabulary, such as the gradient of the hidden states,
///   keeps the rows of tokens. Its pieces are joined.
/// - One over the rows of tokens, such as the gradient of the head's weights,
///   is a sum that each piece goes on with ([`Op::MatMulAdd`]).
///
/// Gives `None` if the logits are small, something else reads them or the
/// gradient of the losses depends on their values, as in DPO.
pub fn pieces(g: &Graph) -> Option<(Graph, Pieces)> {
    pieces_of(g, LEAST, |rows| rows.div_ceil(PIECES).max(ROWS))
}

/// As [`pieces`], for logits of at least `least` bytes and with the rows of a
/// piece that `step` gives for all rows.
pub(crate) fn pieces_of(
    g: &Graph,
    least: u64,
    step: impl Fn(usize) -> usize,
) -> Option<(Graph, Pieces)> {
    let is_loss = |n: &&Node| matches!(n.op, Op::SoftmaxXent { .. } | Op::SoftmaxXentBwd { .. });
    let bytes = |n: NodeId| g.ty(n).bytes();
    let logits = (g.nodes.iter().filter(is_loss).map(|n| n.args[0]))
        .reduce(|a, b| if bytes(b) > bytes(a) { b } else { a })
        .filter(|&n| bytes(n) >= least)?;
    let wide = *g.ty(logits).shape.last()?;
    let rows = g.ty(logits).elems() / wide;
    let step = step(rows);
    if rows <= step {
        return None;
    }
    let mut cut = Cut {
        g,
        rows,
        wide,
        part: vec![Part::Whole; g.nodes.len()],
    };
    cut.back(logits)?;
    cut.on()?;
    let at = cut.place()?;
    let row = bytes(logits) / rows as u64;
    let info = Pieces {
        count: rows.div_ceil(step),
        logits: bytes(logits),
        piece: row * step as u64,
        slower: (cut.products() as u128 * READ as u128 / step as u128) as u64,
    };
    Some((cut.build(at, step)?, info))
}

/// What the cut does with a node.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Part {
    /// It is computed as before.
    Whole,
    /// It has a row of the vocabulary for each token and each piece computes
    /// its rows.
    Wide,
    /// Each piece computes its rows, which are joined.
    Rows,
    /// Each piece adds the products of its rows.
    Sum,
}

struct Cut<'g> {
    g: &'g Graph,
    /// Rows of tokens of the logits.
    rows: usize,
    /// Columns of the logits.
    wide: usize,
    part: Vec<Part>,
}

impl Cut<'_> {
    /// Whether values of type `ty` have the rows of the logits.
    fn by_row(&self, ty: &TensorType) -> bool {
        let last = ty.shape.last().copied().unwrap_or(1);
        ty.rank() > 1 && ty.elems() == self.rows * last
    }

    fn is_wide(&self, n: NodeId) -> bool {
        let ty = self.g.ty(n);
        self.by_row(ty) && ty.shape.last() == Some(&self.wide)
    }

    /// Cuts node `n`, which is as wide as the logits, and all such nodes that
    /// it is made of.
    fn back(&mut self, n: NodeId) -> Option<()> {
        if self.part[n.index()] == Part::Wide {
            return Some(());
        }
        let node = self.g.node(n);
        let ok = match &node.op {
            Op::Const(_) => true,
            // The same row for each token.
            Op::Broadcast => {
                let from = &self.g.ty(node.args[0]).shape;
                from.iter().rev().skip(1).all(|&d| d == 1)
            }
            Op::MatMul { ta: false, .. } => {
                self.g.ty(node.args[1]).rank() == 2 && self.by_row(self.g.ty(node.args[0]))
            }
            Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast | Op::Reshape => {
                for &a in &node.args {
                    self.back(a)?;
                }
                true
            }
            _ => false,
        };
        self.part[n.index()] = Part::Wide;
        (ok && self.is_wide(n)).then_some(())
    }

    /// Whether node `n` is cut and has a value of its own. Constants and
    /// broadcasts take no memory, so others may read them whole.
    fn is_cut(&self, n: NodeId) -> bool {
        let free = matches!(self.g.node(n).op, Op::Const(_) | Op::Broadcast);
        self.part[n.index()] == Part::Wide && !free
    }

    /// Cuts every node that reads a wide one. Fails if one of them needs all
    /// rows at once.
    fn on(&mut self) -> Option<()> {
        let g = self.g;
        for (i, node) in g.nodes.iter().enumerate() {
            let id = NodeId(i as u32);
            let reads = node.args.iter().any(|&a| self.is_cut(a));
            if !reads || self.part[i] != Part::Whole {
                continue;
            }
            self.part[i] = match &node.op {
                Op::SoftmaxXent { .. } => Part::Rows,
                Op::SoftmaxXentBwd { .. } if !self.is_cut(node.args[2]) => Part::Wide,
                Op::MatMul { ta: false, .. }
                    if !self.is_cut(node.args[1]) && g.ty(node.args[1]).rank() == 2 =>
                {
                    Part::Rows
                }
                Op::MatMul {
                    ta: true,
                    tb: false,
                } if (node.args.iter())
                    .all(|&a| g.ty(a).rank() == 2 && (self.is_cut(a) || self.by_row(g.ty(a)))) =>
                {
                    // Narrower sums would be rounded after each piece.
                    if node.ty.dtype != DType::F32 {
                        return None;
                    }
                    Part::Sum
                }
                _ => {
                    self.back(id)?;
                    Part::Wide
                }
            };
        }
        // A node before one that was cut later may read it too.
        let whole =
            |(n, p): (&Node, &Part)| *p != Part::Whole || !n.args.iter().any(|&a| self.is_cut(a));
        let kept = (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value));
        (g.nodes.iter().zip(&self.part).all(whole) && !kept.into_iter().any(|n| self.is_cut(n)))
            .then_some(())
    }

    /// The first node that the pieces can come before: they follow all that
    /// they read. Fails if they read what depends on them.
    fn place(&self) -> Option<usize> {
        let mut after = vec![false; self.g.nodes.len()];
        let mut at = 0;
        for (i, node) in self.g.nodes.iter().enumerate() {
            if self.part[i] == Part::Whole {
                after[i] = (node.args.iter()).any(|a| {
                    after[a.index()] || self.part[a.index()] != Part::Whole && !self.free(*a)
                });
                continue;
            }
            for a in &node.args {
                match self.part[a.index()] {
                    Part::Wide => {}
                    Part::Whole if !after[a.index()] => at = at.max(a.index() + 1),
                    _ => return None,
                }
            }
        }
        Some(at)
    }

    /// The FLOPs of the products that are cut.
    fn products(&self) -> u64 {
        let nodes = self.g.nodes.iter().zip(&self.part);
        nodes
            .filter(|(n, p)| **p != Part::Whole && matches!(n.op, Op::MatMul { .. }))
            .fold(0, |sum, (n, _)| sum.saturating_add(node_flops(self.g, n)))
    }

    /// Whether `n` is cut and also still there for others.
    fn free(&self, n: NodeId) -> bool {
        self.part[n.index()] == Part::Wide && !self.is_cut(n)
    }

    /// The graph with the pieces of `step` rows before node `at`.
    fn build(&self, at: usize, step: usize) -> Option<Graph> {
        let g = self.g;
        let mut out = Graph {
            params: g.params.clone(),
            states: g.states.clone(),
            inputs: g.inputs.clone(),
            scalars: g.scalars.clone(),
            ..Graph::default()
        };
        let mut map: Vec<Option<NodeId>> = vec![None; g.nodes.len()];
        let copy = |out: &mut Graph, map: &mut Vec<Option<NodeId>>, i: usize| {
            let n = &g.nodes[i];
            // None if the node reads the result of a piece.
            let args: Option<Vec<NodeId>> = n.args.iter().map(|a| map[a.index()]).collect();
            if let Some(args) = args {
                out.nodes.push(Node { args, ..n.clone() });
                map[i] = Some(NodeId(out.nodes.len() as u32 - 1));
            }
        };
        let kept = |i: usize| self.part[i] == Part::Whole || self.free(NodeId(i as u32));
        for i in (0..at).filter(|&i| kept(i)) {
            copy(&mut out, &mut map, i);
        }
        self.pieces(&mut out, &mut map, step).ok()?;
        for i in 0..g.nodes.len() {
            if kept(i) && map[i].is_none() {
                copy(&mut out, &mut map, i);
            }
        }
        for o in &g.outputs {
            out.add_output(&o.name, map[o.node.index()]?);
        }
        for u in &g.updates {
            out.add_update(u.target, map[u.value.index()]?);
        }
        Some(out)
    }

    /// Adds the pieces to `out` and the results of the cut nodes to `map`.
    ///
    /// They belong to the backward pass, the logits too, so that the planner
    /// keeps them in this order and recomputes none of them.
    fn pieces(
        &self,
        out: &mut Graph,
        map: &mut [Option<NodeId>],
        step: usize,
    ) -> Result<(), String> {
        let g = self.g;
        let cut: Vec<usize> = (0..g.nodes.len())
            .filter(|&i| self.part[i] != Part::Whole)
            .collect();
        let origin = |i: usize| Origin {
            phase: Phase::Backward,
            ..g.nodes[i].origin.clone()
        };
        // The values that the pieces read rows of, as `[rows, ..]`.
        let mut flat: Vec<Option<NodeId>> = vec![None; g.nodes.len()];
        let mut joined: Vec<Vec<NodeId>> = vec![Vec::new(); g.nodes.len()];
        for from in (0..self.rows).step_by(step) {
            let to = (from + step).min(self.rows);
            let mut piece: Vec<Option<NodeId>> = vec![None; g.nodes.len()];
            for &i in &cut {
                let node = &g.nodes[i];
                let mut args = Vec::with_capacity(node.args.len() + 1);
                for (k, a) in node.args.iter().enumerate() {
                    let a = a.index();
                    let shared = match node.op {
                        Op::MatMul { ta, .. } => k == 1 && !ta,
                        Op::Broadcast => true,
                        _ => false,
                    };
                    if let (false, Some(part)) = (shared, piece[a]) {
                        args.push(part);
                        continue;
                    }
                    let whole = map[a].ok_or("a piece reads a later value")?;
                    let ty = &g.nodes[a].ty;
                    if shared {
                        // A broadcast to `[rows, wide]` takes at most two dims.
                        let short = &ty.shape[ty.rank().saturating_sub(1)..];
                        args.push(match (&node.op, ty.rank() > 1) {
                            (Op::Broadcast, true) => {
                                let ty = ty.with_shape(short);
                                out.push(Op::Reshape, &[whole], Some(ty), origin(i))?
                            }
                            _ => whole,
                        });
                        continue;
                    }
                    // The targets and the gradients of the losses are one
                    // number for each token, other values a row.
                    let row = match node.op {
                        Op::SoftmaxXent { .. } | Op::SoftmaxXentBwd { .. } => &[],
                        _ => &ty.shape[ty.rank() - 1..],
                    };
                    let all = match flat[a] {
                        Some(all) => all,
                        None => {
                            let ty = ty.with_shape([&[self.rows], row].concat());
                            out.push(Op::Reshape, &[whole], Some(ty), origin(i))?
                        }
                    };
                    flat[a] = Some(all);
                    let slice = Op::Slice {
                        start: [&[from][..], &vec![0; row.len()]].concat(),
                        end: [&[to], row].concat(),
                    };
                    let part = out.push(slice, &[all], None, origin(i))?;
                    piece[a] = Some(part);
                    args.push(part);
                }
                let (op, ty) = match (&node.op, joined[i].last()) {
                    (&Op::MatMul { ta, tb }, Some(&sum)) if self.part[i] == Part::Sum => {
                        args.push(sum);
                        (Op::MatMulAdd { ta, tb }, None)
                    }
                    (op, _) if op.is_declared() => {
                        (op.clone(), Some(node.ty.with_shape([to - from, self.wide])))
                    }
                    (op, _) => (op.clone(), None),
                };
                let id = out.push(op, &args, ty, origin(i))?;
                match self.part[i] {
                    Part::Wide => piece[i] = Some(id),
                    _ => joined[i].push(id),
                }
            }
        }
        for &i in &cut {
            let ty = &g.nodes[i].ty;
            map[i] = match self.part[i] {
                Part::Rows => {
                    let all = out.push(Op::Concat { axis: 0 }, &joined[i], None, origin(i))?;
                    Some(match out.ty(all) == ty {
                        true => all,
                        false => out.push(Op::Reshape, &[all], Some(ty.clone()), origin(i))?,
                    })
                }
                Part::Sum => joined[i].last().copied(),
                _ => map[i],
            };
        }
        Ok(())
    }
}
