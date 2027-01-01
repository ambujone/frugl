//! The widest values of a layer over a few rows of tokens at a time.

use crate::report::fmt_bytes;
use crate::rows::{Rows, SCORES, rows_of, rows_with};
use crate::runs::{Build, Run, readers};
use frugl_ir::{DType, Graph, NodeId, Op, Phase, TensorType};
use std::collections::BTreeMap;
use std::fmt;

/// The most bytes of one value that a piece computes at once.
const BYTES: u64 = 1 << 28;

/// The rows of a piece are a multiple of this.
const ROWS: usize = 64;

/// How [`tokens`] cut the layers of a step.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Tokens {
    /// The most pieces of one layer.
    pub count: usize,
    /// The layers that are cut.
    pub cut: usize,
    /// Bytes of the widest value, whole and in one piece.
    pub whole: u64,
    pub piece: u64,
}

impl fmt::Display for Tokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the widest values of {} layer{} in {} pieces, with {} at a time in place of {}",
            self.cut,
            if self.cut == 1 { "" } else { "s" },
            self.count,
            fmt_bytes(self.piece),
            fmt_bytes(self.whole)
        )
    }
}

/// `g` with the widest values of each layer, those of its MLP, computed for
/// some rows of tokens after another, forward and backward, so that they are
/// never whole. The result has the same outputs and updates, bit for bit where a
/// GEMM adds in the order of `k`, as the portable one does.
///
/// An MLP treats each token alone. So the cut starts from the widest product of
/// a layer with a weight and covers all values as wide that it is made of or
/// that are made of it, up to the matmuls that make them narrow. It goes on with
/// what only these values give and with what only they read. What anything else
/// reads is joined. The gradients of weights are sums over the rows, which each
/// piece goes on with ([`Op::MatMulAdd`]).
///
/// A piece of the backward pass reads the same piece of the forward pass. So
/// when the planner recomputes a layer it computes each piece right before its
/// gradients, and no piece a third time.
///
/// Gives `None` if no layer has such a value or if a piece would need all rows of
/// one before it, as in a layer whose attention is as wide as its MLP.
pub fn tokens(g: &Graph) -> Option<(Graph, Tokens)> {
    tokens_of(g, |rows, bytes| {
        let pieces = bytes.div_ceil(BYTES) as usize;
        rows.div_ceil(pieces).next_multiple_of(ROWS)
    })
}

/// `g` as [`tokens`] and then [`rows`](crate::rows) cut it, but with half of the
/// scores in a piece, for a text on which larger pieces do not fit.
pub fn narrow(g: &Graph) -> Option<(Graph, Tokens, Rows)> {
    let (g, tokens) = tokens(g)?;
    let (g, rows) = rows_of(&g, |_, keys| rows_with(SCORES / 2, keys))?;
    Some((g, tokens, rows))
}

/// As [`tokens`], with the rows of a piece that `step` gives for all rows and
/// the bytes of the widest value.
pub fn tokens_of(g: &Graph, step: impl Fn(usize, u64) -> usize) -> Option<(Graph, Tokens)> {
    let readers = readers(g);
    let mut widest: BTreeMap<u16, usize> = BTreeMap::new();
    for (i, n) in g.nodes.iter().enumerate() {
        let by_weight = matches!(n.op, Op::MatMul { ta: false, .. })
            && g.ty(n.args[1]).rank() == 2
            && n.origin.phase == Phase::Forward;
        if let Some(l) = n.origin.layer.filter(|_| by_weight) {
            let w = widest.entry(l).or_insert(i);
            if n.ty.bytes() > g.nodes[*w].ty.bytes() {
                *w = i;
            }
        }
    }
    let cuts: Vec<Cut> = (widest.into_values())
        .filter_map(|i| Cut::of(g, i, &readers, &step))
        .collect();
    let largest = cuts.iter().max_by_key(|c| c.bytes)?;
    let info = Tokens {
        count: cuts.iter().map(|c| c.rows.div_ceil(c.step)).max()?,
        cut: cuts.len(),
        whole: largest.bytes,
        piece: largest.bytes / largest.rows as u64 * largest.step as u64,
    };
    let mut parts: Vec<Vec<BTreeMap<usize, NodeId>>> = (cuts.iter())
        .map(|c| vec![BTreeMap::new(); c.rows.div_ceil(c.step)])
        .collect();
    let runs = cuts.iter().enumerate().flat_map(|(k, c)| {
        let nodes: Vec<usize> = c.part.keys().copied().collect();
        Run::both_ways(g, k, &nodes)
    });
    let out = Build::all(g, runs.collect(), |b, run| {
        b.layer(&cuts[run.cut], &run.nodes, &mut parts[run.cut], &readers)
    });
    Some((out?, info))
}

/// What the cut does with a node.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Part {
    /// Each piece computes its rows.
    Rows,
    /// Each piece adds the products of its rows.
    Sum,
}

/// The cut of one layer.
struct Cut<'g> {
    g: &'g Graph,
    /// The tokens, and those of a piece.
    rows: usize,
    step: usize,
    bytes: u64,
    /// The nodes that are cut, in order.
    part: BTreeMap<usize, Part>,
}

impl<'g> Cut<'g> {
    /// The cut from node `i`, the widest product of its layer.
    fn of(
        g: &'g Graph,
        i: usize,
        readers: &[Vec<usize>],
        step: impl Fn(usize, u64) -> usize,
    ) -> Option<Cut<'g>> {
        let ty = &g.nodes[i].ty;
        let wide = *ty.shape.last()?;
        let rows = ty.elems() / wide;
        let step = step(rows, ty.bytes());
        if rows <= step {
            return None;
        }
        let mut cut = Cut {
            g,
            rows,
            step,
            bytes: ty.bytes(),
            part: BTreeMap::new(),
        };
        let layer = g.nodes[i].origin.layer;
        let is_wide = |j: usize| g.nodes[j].ty.shape.last() == Some(&wide);
        let mut next = vec![i];
        while let Some(i) = next.pop() {
            if cut.part.contains_key(&i) || cut.free(i) {
                continue;
            }
            let part = cut.kind(i).filter(|_| g.nodes[i].origin.layer == layer)?;
            cut.part.insert(i, part);
            if part == Part::Sum || !is_wide(i) || !cut.by_row(&g.nodes[i].ty) {
                continue;
            }
            next.extend(&readers[i]);
            if !matches!(g.nodes[i].op, Op::MatMul { .. }) {
                let args = g.nodes[i].args.iter().map(|a| a.index());
                next.extend(args.filter(|&a| is_wide(a)));
            }
            if next.contains(&usize::MAX) {
                return None;
            }
        }
        cut.grow(readers);
        let whole = |&i: &usize| readers[i].iter().any(|&r| cut.is_weight(i, r));
        (!cut.part.keys().any(whole)).then_some(cut)
    }

    /// Whether node `r` multiplies rows by node `i`, of which each piece reads all.
    fn is_weight(&self, i: usize, r: usize) -> bool {
        self.g
            .nodes
            .get(r)
            .is_some_and(|n| matches!(n.op, Op::MatMul { ta: false, .. }) && n.args[1].index() == i)
    }

    /// Adds what only cut values give and what only cut nodes read, until
    /// nothing is new.
    fn grow(&mut self, readers: &[Vec<usize>]) {
        let g = self.g;
        let layer = g.nodes[*self.part.keys().next().expect("a cut has nodes")]
            .origin
            .layer;
        loop {
            let mut new = Vec::new();
            let near: Vec<(usize, Part)> = self.part.iter().map(|(&i, &p)| (i, p)).collect();
            for (i, part) in near {
                for &r in &readers[i] {
                    if r == usize::MAX || part == Part::Sum || self.part.contains_key(&r) {
                        continue;
                    }
                    let n = &g.nodes[r];
                    let rows = |a: &NodeId| self.part.get(&a.index()) == Some(&Part::Rows);
                    let ok = match (self.kind(r), &n.op) {
                        (Some(Part::Sum), _) => true,
                        (Some(_), Op::MatMul { .. }) => rows(&n.args[0]),
                        (Some(_), _) => n.args.iter().all(|a| rows(a) || self.free(a.index())),
                        (None, _) => false,
                    };
                    if ok && n.origin.layer == layer {
                        new.push(r);
                    }
                }
                for a in g.nodes[i].args.iter().map(|a| a.index()) {
                    let only = readers[a].iter().all(|r| self.part.contains_key(r));
                    let ok = !self.part.contains_key(&a) && !self.free(a) && only;
                    let ok = ok && !readers[a].iter().any(|&r| self.is_weight(a, r));
                    if ok && g.nodes[a].origin.layer == layer && self.kind(a) == Some(Part::Rows) {
                        new.push(a);
                    }
                }
            }
            if new.is_empty() {
                return;
            }
            for i in new {
                let part = self.kind(i).expect("it has one");
                self.part.insert(i, part);
            }
        }
    }

    /// Whether values of type `ty` have a row for each token.
    fn by_row(&self, ty: &TensorType) -> bool {
        let last = ty.shape.last().copied().unwrap_or(1);
        ty.rank() > 1 && ty.elems() == self.rows * last
    }

    /// Whether node `i` has the same row for each token and no value of its own.
    fn free(&self, i: usize) -> bool {
        let n = &self.g.nodes[i];
        match n.op {
            Op::Const(_) => self.by_row(&n.ty),
            Op::Broadcast => {
                let from = &self.g.ty(n.args[0]).shape;
                self.by_row(&n.ty) && from.iter().rev().skip(1).all(|&d| d == 1)
            }
            _ => false,
        }
    }

    /// What a cut does with node `i`, if it treats each token alone.
    fn kind(&self, i: usize) -> Option<Part> {
        let g = self.g;
        let n = g.nodes.get(i)?;
        let by_row = |k: usize| self.by_row(g.ty(n.args[k]));
        match &n.op {
            Op::MatMul {
                ta: true,
                tb: false,
            } => {
                // Narrower sums would be rounded after each piece.
                let flat = n.args.iter().all(|&a| g.ty(a).rank() == 2);
                (flat && by_row(0) && by_row(1) && n.ty.dtype == DType::F32).then_some(Part::Sum)
            }
            _ if !self.by_row(&n.ty) => None,
            Op::MatMul { ta: false, .. } => {
                (g.ty(n.args[1]).rank() == 2 && by_row(0)).then_some(Part::Rows)
            }
            Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast => Some(Part::Rows),
            Op::Reshape => {
                let same = g.ty(n.args[0]).shape.last() == n.ty.shape.last();
                (by_row(0) && same).then_some(Part::Rows)
            }
            _ => None,
        }
    }
}

impl Build<'_> {
    /// Adds the pieces of `nodes`, those of `cut` in one pass, one piece after
    /// another, and what others read of them. `parts` holds the values of the
    /// pieces.
    fn layer(
        &mut self,
        cut: &Cut,
        nodes: &[usize],
        parts: &mut [BTreeMap<usize, NodeId>],
        read: &[Vec<usize>],
    ) -> Result<(), String> {
        let g = self.g;
        let mut joined: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
        let mut flat: BTreeMap<usize, NodeId> = BTreeMap::new();
        for (k, part) in parts.iter_mut().enumerate() {
            let (from, to) = (k * cut.step, ((k + 1) * cut.step).min(cut.rows));
            // What this piece reads of whole values.
            let mut slices: BTreeMap<usize, NodeId> = BTreeMap::new();
            for &i in nodes {
                let node = &g.nodes[i];
                let mut args = Vec::with_capacity(node.args.len() + 1);
                for (k, &a) in node.args.iter().enumerate() {
                    let at = a.index();
                    if k == 1 && matches!(node.op, Op::MatMul { ta: false, .. }) {
                        args.push(self.whole(a)?);
                        continue;
                    }
                    if let Some(&x) = part.get(&at).or(slices.get(&at)) {
                        args.push(x);
                        continue;
                    }
                    let last = *g.nodes[at].ty.shape.last().expect("it has rows");
                    let ty = g.nodes[at].ty.with_shape([to - from, last]);
                    let x = match (&g.nodes[at].op, cut.free(at)) {
                        (op @ Op::Const(_), true) => self.push(op.clone(), &[], Some(ty), i)?,
                        (_, true) => {
                            let x = self.whole(g.nodes[at].args[0])?;
                            let last = self.out.ty(x).shape.last().copied().unwrap_or(1);
                            let x = self.reshape(x, &[1, last], i)?;
                            self.push(Op::Broadcast, &[x], Some(ty), i)?
                        }
                        _ => {
                            let all = match flat.get(&at) {
                                Some(&all) => all,
                                None => {
                                    let x = self.whole(a)?;
                                    self.reshape(x, &[cut.rows, last], i)?
                                }
                            };
                            flat.insert(at, all);
                            let slice = Op::Slice {
                                start: vec![from, 0],
                                end: vec![to, last],
                            };
                            self.push(slice, &[all], None, i)?
                        }
                    };
                    slices.insert(at, x);
                    args.push(x);
                }
                if cut.part[&i] == Part::Sum {
                    let Op::MatMul { ta, tb } = node.op else {
                        unreachable!("only matmuls add up")
                    };
                    let sum = joined.get(&i).map(|s| s[0]);
                    args.extend(sum);
                    let op = match sum {
                        Some(_) => Op::MatMulAdd { ta, tb },
                        None => node.op.clone(),
                    };
                    let id = self.push(op, &args, None, i)?;
                    joined.insert(i, vec![id]);
                    continue;
                }
                let last = *node.ty.shape.last().expect("it has rows");
                let ty = node.ty.with_shape([to - from, last]);
                let id = match &node.op {
                    // The rows are flat already.
                    Op::Reshape => args[0],
                    op => {
                        let ty = op.is_declared().then_some(ty);
                        self.push(op.clone(), &args, ty, i)?
                    }
                };
                part.insert(i, id);
                if read[i].iter().any(|r| !cut.part.contains_key(r)) {
                    joined.entry(i).or_default().push(id);
                }
            }
        }
        for (i, parts) in joined {
            self.map[i] = Some(match cut.part[&i] {
                Part::Sum => parts[0],
                Part::Rows => {
                    let all = self.push(Op::Concat { axis: 0 }, &parts, None, i)?;
                    self.reshape(all, &g.nodes[i].ty.shape, i)?
                }
            });
        }
        Ok(())
    }
}
