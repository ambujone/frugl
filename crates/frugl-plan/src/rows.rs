//! Attention over a few rows of queries at a time.

use crate::report::fmt_bytes;
use frugl_ir::{BinaryOp, DType, Graph, Node, NodeId, Op, Phase, TensorType};
use std::collections::BTreeMap;
use std::fmt;

/// The most scores of one head that a piece computes at once. At 32,768 tokens
/// a piece has 1,024 rows, enough for a GEMM to run at full speed.
const SCORES: usize = 1 << 25;

/// The rows of a piece are a multiple of this.
const ROWS: usize = 64;

/// Into how many ranges the keys are cut under a causal mask. A piece reads the
/// ranges up to its last row, so with 8 of them it computes 9/16 of the scores.
/// Each range takes a GEMM of its own in the gradients of the keys and values.
const RANGES: usize = 8;

/// How [`rows`] cut the attention of a step.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Rows {
    /// The most pieces of one attention.
    pub count: usize,
    /// The attentions that are cut.
    pub cut: usize,
    /// Bytes of the largest scores, whole and in one piece.
    pub scores: u64,
    pub piece: u64,
}

impl fmt::Display for Rows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the scores of {} attention{} in {} pieces, with {} at a time in place of {}",
            self.cut,
            if self.cut == 1 { "" } else { "s" },
            self.count,
            fmt_bytes(self.piece),
            fmt_bytes(self.scores)
        )
    }
}

/// `g` with each large attention computed for some rows of queries after
/// another, forward and backward, so that its scores are never whole. The
/// result has the same outputs and updates in real numbers. Where a GEMM adds in
/// the order of `k`, as the portable one does, they have the same bits too,
/// unless a sum is -0 or a value is not finite: a piece leaves out products
/// with weights of exactly 0.
///
/// The cut starts from a softmax over `[.., T, S]` scores and covers all values
/// of that shape that it is made of or that are made of it, up to the matmuls:
///
/// - The products of the scores and the values, and the gradient of the
///   queries, keep the rows. Their pieces are joined.
/// - The gradients of the keys and the values are sums over the rows, which each
///   piece goes on with ([`Op::MatMulAdd`]).
///
/// Under a causal mask a piece leaves out the keys after its last row, whose
/// weights are 0, and with a window also those before its first one.
///
/// Gives `None` if there is no large attention or something else reads the
/// scores of each.
pub fn rows(g: &Graph) -> Option<(Graph, Rows)> {
    rows_of(g, |_, keys| {
        (SCORES / keys).next_multiple_of(ROWS).max(ROWS)
    })
}

/// As [`rows`], with the rows of a piece that `step` gives for all rows and
/// keys.
pub fn rows_of(g: &Graph, step: impl Fn(usize, usize) -> usize) -> Option<(Graph, Rows)> {
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        n.args.iter().for_each(|a| readers[a.index()].push(i));
    }
    let kept = (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value));
    // No node has this number, so nothing that reads an output is cut.
    kept.for_each(|n| readers[n.index()].push(usize::MAX));
    let mut cuts: Vec<Cut> = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        let taken = cuts.iter().any(|c| c.part.contains_key(&i));
        if n.op != Op::Softmax || n.ty.rank() < 3 || taken {
            continue;
        }
        let new = Cut::of(g, i, &readers, &step);
        let apart = |c: &Cut| {
            !cuts
                .iter()
                .any(|o| o.part.keys().any(|k| c.part.contains_key(k)))
        };
        cuts.extend(new.filter(apart));
    }
    let largest = cuts.iter().max_by_key(|c| g.ty(c.softmax).bytes())?;
    let scores = g.ty(largest.softmax).bytes();
    let info = Rows {
        count: cuts.iter().map(|c| c.rows.div_ceil(c.step)).max()?,
        cut: cuts.len(),
        scores,
        piece: scores / largest.rows as u64 * largest.step as u64,
    };
    Some((Build::all(g, cuts)?, info))
}

/// What the cut does with a node.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Part {
    /// It has the shape of the scores and each piece computes its rows.
    Wide,
    /// Each piece computes its rows, which are joined.
    Rows,
    /// Each piece adds the products of its rows.
    Sum,
}

/// One attention.
struct Cut<'g> {
    g: &'g Graph,
    softmax: NodeId,
    /// The rows and the keys of the scores, and the rows of a piece.
    rows: usize,
    keys: usize,
    step: usize,
    /// The keys of a range and, under a causal mask, its window.
    range: usize,
    causal: Option<Option<usize>>,
    /// The nodes that are cut, in order.
    part: BTreeMap<usize, Part>,
}

impl<'g> Cut<'g> {
    /// The cut of the attention of softmax `i`, if it can be cut.
    fn of(
        g: &'g Graph,
        i: usize,
        readers: &[Vec<usize>],
        step: impl Fn(usize, usize) -> usize,
    ) -> Option<Cut<'g>> {
        let shape = &g.nodes[i].ty.shape;
        let (rows, keys) = (shape[shape.len() - 2], shape[shape.len() - 1]);
        let step = step(rows, keys);
        if rows <= step {
            return None;
        }
        let mut cut = Cut {
            g,
            softmax: NodeId(i as u32),
            rows,
            keys,
            step,
            range: keys,
            causal: None,
            part: BTreeMap::new(),
        };
        cut.back(i)?;
        // Each reader of a cut node, until none is new.
        let mut next: Vec<usize> = cut.part.keys().copied().collect();
        while let Some(i) = next.pop() {
            if cut.part[&i] != Part::Wide {
                continue;
            }
            for &r in &readers[i] {
                if cut.part.contains_key(&r) {
                    continue;
                }
                let node = g.nodes.get(r)?;
                let other = |k: usize| !cut.part.contains_key(&node.args[k].index());
                match node.op {
                    Op::MatMul { ta: false, .. } if other(1) => {
                        cut.part.insert(r, Part::Rows);
                    }
                    // Narrower sums would be rounded after each piece.
                    Op::MatMul {
                        ta: true,
                        tb: false,
                    } if other(1) && node.ty.dtype == DType::F32 => {
                        cut.part.insert(r, Part::Sum);
                    }
                    _ => {
                        let before: Vec<usize> = cut.part.keys().copied().collect();
                        cut.back(r)?;
                        let new = cut.part.keys().filter(|k| !before.contains(k));
                        next.extend(new);
                    }
                }
            }
        }
        cut.mask();
        Some(cut)
    }

    /// Cuts node `i`, which has the shape of the scores, and all such nodes that
    /// it is made of. What a kernel makes from its place alone stays whole, and
    /// so does what another layer or a leaf gives.
    fn back(&mut self, i: usize) -> Option<()> {
        if self.part.contains_key(&i) {
            return Some(());
        }
        let g = self.g;
        let (node, softmax) = (&g.nodes[i], g.node(self.softmax));
        let ok = node.ty.shape == softmax.ty.shape
            && match &node.op {
                Op::MatMul { ta: false, .. } => true,
                Op::Softmax
                | Op::SoftmaxBwd
                | Op::CausalMask { .. }
                | Op::Unary(_)
                | Op::Binary(_)
                | Op::Where
                | Op::Cast => {
                    for a in &node.args {
                        let of = g.node(*a);
                        let made = matches!(
                            of.op,
                            Op::MatMul { ta: false, .. }
                                | Op::Softmax
                                | Op::SoftmaxBwd
                                | Op::CausalMask { .. }
                                | Op::Unary(_)
                                | Op::Binary(_)
                                | Op::Where
                                | Op::Cast
                        );
                        if made && of.origin.layer == softmax.origin.layer {
                            self.back(a.index())?;
                        }
                    }
                    true
                }
                _ => false,
            };
        self.part.insert(i, Part::Wide);
        ok.then_some(())
    }

    /// Finds the causal mask of the scores. The keys that it hides may be left
    /// out if the matmuls only read values that are 0 there.
    fn mask(&mut self) {
        let g = self.g;
        let masked = |i: usize| match g.node(g.nodes[i].args[0]).op {
            Op::CausalMask { fill, window } if fill == f64::NEG_INFINITY => Some(window),
            _ => None,
        };
        let mut zero: BTreeMap<usize, bool> = BTreeMap::new();
        let mut all = true;
        for (&i, part) in &self.part {
            let node = &g.nodes[i];
            let is = |k: usize| zero.get(&node.args[k].index()) == Some(&true);
            let is = match (part, &node.op) {
                (Part::Rows | Part::Sum, _) => {
                    all &= is(0);
                    continue;
                }
                (_, Op::Softmax) => {
                    masked(i).is_some() && masked(i) == masked(self.softmax.index())
                }
                (_, Op::SoftmaxBwd | Op::Cast) => is(0),
                (_, Op::Binary(BinaryOp::Mul)) => is(0) || is(1),
                (_, Op::CausalMask { fill, .. }) => *fill == 0.0 && is(0),
                _ => false,
            };
            zero.insert(i, is);
        }
        if all {
            self.causal = masked(self.softmax.index());
        }
        if self.causal.is_some() {
            self.range = (self.keys.div_ceil(RANGES)).next_multiple_of(self.step);
        }
    }

    /// The keys that the piece of rows `from..to` reads, whole ranges of them.
    fn seen(&self, from: usize, to: usize) -> (usize, usize) {
        match self.causal {
            None => (0, self.keys),
            Some(window) => {
                let first = window.map_or(0, |w| (from + 1).saturating_sub(w));
                let end = to.next_multiple_of(self.range).min(self.keys);
                (first / self.range * self.range, end)
            }
        }
    }
}

/// The new graph while it is made.
struct Build<'g> {
    g: &'g Graph,
    out: Graph,
    /// The new node of each node that is there whole.
    map: Vec<Option<NodeId>>,
}

/// The rows `from..to` and the keys `first..end` of a piece.
#[derive(Copy, Clone)]
struct Piece {
    from: usize,
    to: usize,
    first: usize,
    end: usize,
}

impl<'g> Build<'g> {
    /// `g` with the pieces of `cuts`. Those of the forward pass come as soon as
    /// all that they read is there, and so do those of the backward pass. Each
    /// node keeps its phase and its layer, so the planner recomputes a piece as
    /// it does any other value.
    fn all(g: &'g Graph, cuts: Vec<Cut<'g>>) -> Option<Graph> {
        let mut build = Build {
            g,
            out: Graph {
                params: g.params.clone(),
                states: g.states.clone(),
                inputs: g.inputs.clone(),
                scalars: g.scalars.clone(),
                ..Graph::default()
            },
            map: vec![None; g.nodes.len()],
        };
        // The nodes of each cut in one pass, the first node that they may come
        // before and the cut.
        let mut runs: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        let mut is_cut = vec![false; g.nodes.len()];
        for (k, cut) in cuts.iter().enumerate() {
            let mut at = 0;
            for forward in [true, false] {
                let of = |i: &&usize| (g.nodes[**i].origin.phase == Phase::Forward) == forward;
                let nodes: Vec<usize> = cut.part.keys().filter(of).copied().collect();
                let args = nodes.iter().flat_map(|&i| &g.nodes[i].args);
                let whole = args
                    .map(|a| a.index())
                    .filter(|a| !cut.part.contains_key(a));
                at = whole.map(|a| a + 1).fold(at, usize::max);
                nodes.iter().for_each(|&i| is_cut[i] = true);
                if !nodes.is_empty() {
                    runs.push((at, k, nodes));
                }
            }
        }
        runs.sort_by_key(|r| r.0);
        let mut parts: Vec<Vec<BTreeMap<usize, NodeId>>> = (cuts.iter())
            .map(|c| vec![BTreeMap::new(); c.rows.div_ceil(c.step)])
            .collect();
        let mut runs = runs.into_iter().peekable();
        // The nodes that read what a later run gives.
        let mut wait: Vec<usize> = Vec::new();
        // After the last node come the runs that read it.
        for (i, is_cut) in is_cut.into_iter().chain([true]).enumerate() {
            while let Some((_, k, nodes)) = runs.next_if(|r| r.0 <= i) {
                let made = build.run(&cuts[k], &nodes, &mut parts[k]);
                debug_assert!(made.is_ok(), "{made:?}");
                made.ok()?;
                wait.retain(|&i| !build.copy(i));
            }
            if !is_cut && !build.copy(i) {
                wait.push(i);
            }
        }
        for o in &g.outputs {
            build.out.add_output(&o.name, build.map[o.node.index()]?);
        }
        for u in &g.updates {
            build.out.add_update(u.target, build.map[u.value.index()]?);
        }
        Some(build.out)
    }

    /// Adds node `i` as it is. False if what it reads is not there yet.
    fn copy(&mut self, i: usize) -> bool {
        let n = &self.g.nodes[i];
        let args: Option<Vec<NodeId>> = n.args.iter().map(|a| self.map[a.index()]).collect();
        if let Some(args) = args {
            self.out.nodes.push(Node { args, ..n.clone() });
            self.map[i] = Some(NodeId(self.out.nodes.len() as u32 - 1));
        }
        self.map[i].is_some()
    }

    fn push(
        &mut self,
        op: Op,
        args: &[NodeId],
        ty: Option<TensorType>,
        of: usize,
    ) -> Result<NodeId, String> {
        (self.out).push(op, args, ty, self.g.nodes[of].origin.clone())
    }

    /// Elements `from..to` of `x` along its axis `back` from the last, for node
    /// `of`.
    fn slice(
        &mut self,
        x: NodeId,
        back: usize,
        (from, to): (usize, usize),
        of: usize,
    ) -> Result<NodeId, String> {
        let mut end = self.out.ty(x).shape.clone();
        let axis = end.len() - 1 - back;
        if (from, to) == (0, end[axis]) {
            return Ok(x);
        }
        let mut start = vec![0; end.len()];
        (start[axis], end[axis]) = (from, to);
        self.push(Op::Slice { start, end }, &[x], None, of)
    }

    /// The value of node `a`, which no piece computes.
    fn whole(&self, a: NodeId) -> Result<NodeId, String> {
        self.map[a.index()].ok_or_else(|| "a piece reads a later value".to_string())
    }

    /// Adds the pieces of `nodes`, those of `cut` in one pass, one piece after
    /// another, and their joined results. `parts` holds the values of the
    /// pieces.
    fn run(
        &mut self,
        cut: &Cut,
        nodes: &[usize],
        parts: &mut [BTreeMap<usize, NodeId>],
    ) -> Result<(), String> {
        let g = self.g;
        // The pieces of each value that has the rows, or its sums so far for
        // each range of keys.
        let mut joined: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
        for (k, part) in parts.iter_mut().enumerate() {
            let (from, to) = (k * cut.step, ((k + 1) * cut.step).min(cut.rows));
            let (first, end) = cut.seen(from, to);
            let p = Piece {
                from,
                to,
                first,
                end,
            };
            for &i in nodes {
                let node = &g.nodes[i];
                let of = |k: usize| part.get(&node.args[k].index()).copied();
                match (cut.part[&i], &node.op) {
                    (Part::Wide, Op::MatMul { tb, .. }) => {
                        let (a, b) = (self.whole(node.args[0])?, self.whole(node.args[1])?);
                        let a = self.slice(a, 1, (from, to), i)?;
                        let b = self.slice(b, *tb as usize, (first, end), i)?;
                        part.insert(i, self.push(node.op.clone(), &[a, b], None, i)?);
                    }
                    (Part::Wide, _) => {
                        let mut args = Vec::with_capacity(node.args.len());
                        for (k, &a) in node.args.iter().enumerate() {
                            args.push(match of(k) {
                                Some(a) => a,
                                None => self.wide(a, p, i)?,
                            });
                        }
                        let id = match node.op {
                            Op::CausalMask { fill, window } => {
                                self.hide(args[0], p, (fill, window), i)?
                            }
                            ref op => {
                                let ty = self.out.ty(args[0]).shape.clone();
                                let ty = op.is_declared().then(|| node.ty.with_shape(ty));
                                self.push(op.clone(), &args, ty, i)?
                            }
                        };
                        part.insert(i, id);
                    }
                    (Part::Rows, Op::MatMul { tb, .. }) => {
                        let a = of(0).ok_or("a piece reads a later one")?;
                        let b = self.whole(node.args[1])?;
                        let b = self.slice(b, 1 - *tb as usize, (first, end), i)?;
                        let id = self.push(node.op.clone(), &[a, b], None, i)?;
                        joined.entry(i).or_default().push(id);
                    }
                    (_, &Op::MatMul { ta, tb }) => {
                        let a = of(0).ok_or("a piece reads a later one")?;
                        let b = self.whole(node.args[1])?;
                        let b = self.slice(b, 1, (from, to), i)?;
                        let sums = joined.entry(i).or_default();
                        for from in (first..end).step_by(cut.range) {
                            let to = (from + cut.range).min(end);
                            let a = self.slice(a, 0, (from - first, to - first), i)?;
                            // The ranges start one after another.
                            let id = match sums.get_mut(from / cut.range) {
                                Some(sum) => {
                                    let op = Op::MatMulAdd { ta, tb };
                                    *sum = self.push(op, &[a, b, *sum], None, i)?;
                                    continue;
                                }
                                None => self.push(node.op.clone(), &[a, b], None, i)?,
                            };
                            sums.push(id);
                        }
                    }
                    _ => unreachable!("only matmuls make other values"),
                }
            }
        }
        for (i, parts) in joined {
            let axis = g.nodes[i].ty.rank() - 2;
            self.map[i] = Some(match &parts[..] {
                [one] => *one,
                _ => self.push(Op::Concat { axis }, &parts, None, i)?,
            });
        }
        Ok(())
    }

    /// The rows and keys of piece `p` of node `a`, which has the shape of the
    /// scores and is there whole, for node `of`.
    fn wide(&mut self, a: NodeId, p: Piece, of: usize) -> Result<NodeId, String> {
        let node = self.g.node(a);
        if let Op::Const(_) = node.op {
            let mut shape = node.ty.shape.clone();
            let r = shape.len();
            (shape[r - 2], shape[r - 1]) = (p.to - p.from, p.end - p.first);
            return self.push(node.op.clone(), &[], Some(node.ty.with_shape(shape)), of);
        }
        let x = self.whole(a)?;
        let x = self.slice(x, 1, (p.from, p.to), of)?;
        self.slice(x, 0, (p.first, p.end), of)
    }

    /// The [`Op::CausalMask`] of node `of` on piece `p` of its rows and keys.
    fn hide(
        &mut self,
        x: NodeId,
        p: Piece,
        (fill, window): (f64, Option<usize>),
        of: usize,
    ) -> Result<NodeId, String> {
        let ty = self.out.ty(x).clone();
        let r = ty.rank();
        // An f32 holds each place of a text exactly. The places of the rows and
        // of the keys take a few KiB each.
        let place = |axis: usize| {
            let mut shape = vec![1; r];
            shape[axis] = ty.shape[axis];
            TensorType::new(DType::F32, shape)
        };
        let all = |b: &mut Self, x: NodeId| {
            let all = TensorType::new(DType::F32, ty.shape.clone());
            b.push(Op::Broadcast, &[x], Some(all), of)
        };
        let row = self.push(Op::Iota { axis: r - 2 }, &[], Some(place(r - 2)), of)?;
        let key = self.push(Op::Iota { axis: r - 1 }, &[], Some(place(r - 1)), of)?;
        let key = all(self, key)?;
        let fill = self.push(Op::Const(fill), &[], Some(ty.clone()), of)?;
        // Key `first + j` hides from row `from + i` if it is later, or if it is
        // `window` or more before it.
        let far = p.from as f64 - p.first as f64;
        let mut hidden = vec![(BinaryOp::Gt, far)];
        hidden.extend(window.map(|w| (BinaryOp::Le, far - w as f64)));
        let mut x = x;
        for (op, by) in hidden {
            let by = self.push(Op::Const(by), &[], Some(place(r - 2)), of)?;
            let at = self.push(Op::Binary(BinaryOp::Add), &[row, by], None, of)?;
            let at = all(self, at)?;
            let hides = self.push(Op::Binary(op), &[key, at], None, of)?;
            x = self.push(Op::Where, &[hides, fill, x], None, of)?;
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_ir::text;

    /// The step of one head over 12 tokens, with `mask` between its scores and
    /// its softmax.
    fn step(mask: &str, back: &str) -> Graph {
        text::parse(&format!(
            "input q: f32[1,2,12,4]\ninput k: f32[1,2,12,4]\ninput v: f32[1,2,12,4]\n\
             input d: f32[1,2,12,4]\n\
             %q = input(q) : f32[1,2,12,4]\n%k = input(k) : f32[1,2,12,4]\n\
             %v = input(v) : f32[1,2,12,4]\n%d = input(d) : f32[1,2,12,4]\n\
             %s = matmul(%q, %k, tb) : f32[1,2,12,12]\n\
             %m = {mask} : f32[1,2,12,12]\n%p = softmax(%m) : f32[1,2,12,12]\n\
             %y = matmul(%p, %v) : f32[1,2,12,4]\n\
             %dp = matmul(%d, %v, tb) : f32[1,2,12,12]\n\
             %dv = matmul(%p, %d, ta) : f32[1,2,12,4]\n\
             %b = softmax_bwd(%p, %dp) : f32[1,2,12,12]\n%ds = {back} : f32[1,2,12,12]\n\
             %dq = matmul(%ds, %k) : f32[1,2,12,4]\n\
             %dk = matmul(%ds, %q, ta) : f32[1,2,12,4]\n\
             output y = %y\noutput dv = %dv\noutput dq = %dq\noutput dk = %dk\n"
        ))
        .unwrap()
    }

    /// The scores that the matmuls of `g` compute.
    fn scores(g: &Graph) -> usize {
        let of = |n: &&Node| {
            matches!(
                n.op,
                Op::MatMul {
                    ta: false,
                    tb: true
                }
            )
        };
        g.nodes.iter().filter(of).map(|n| n.ty.elems()).sum()
    }

    #[test]
    fn a_causal_mask_leaves_out_the_keys_that_no_row_of_a_piece_sees() {
        let g = step("causal_mask(%s, fill=-inf)", "causal_mask(%b, fill=0.0)");
        let (cut, info) = rows_of(&g, |_, _| 2).unwrap();
        assert_eq!((info.count, info.cut), (6, 1));
        // 2 + 4 + .. + 12 keys for 2 rows of 2 heads, forward and backward.
        assert_eq!(scores(&cut), 42 * 2 * 2 * 2);
        assert_eq!(scores(&g), 12 * 12 * 2 * 2);
    }

    #[test]
    fn a_window_leaves_out_the_keys_before_it() {
        let g = step(
            "causal_mask(%s, fill=-inf, window=3)",
            "causal_mask(%b, fill=0.0, window=3)",
        );
        let (cut, _) = rows_of(&g, |_, _| 2).unwrap();
        // Rows 4 and 5 see the keys 2 to 5.
        assert_eq!(scores(&cut), (2 + 5 * 4) * 2 * 2 * 2);
    }

    #[test]
    fn without_a_causal_mask_each_piece_reads_all_keys() {
        let g = step("neg(%s)", "neg(%b)");
        let (cut, _) = rows_of(&g, |_, _| 5).unwrap();
        assert_eq!(scores(&cut), scores(&g));
    }

    #[test]
    fn scores_that_something_else_reads_stay_whole() {
        let mut g = step("causal_mask(%s, fill=-inf)", "causal_mask(%b, fill=0.0)");
        let p = g.nodes.iter().position(|n| n.op == Op::Softmax).unwrap();
        g.add_output("p", NodeId(p as u32));
        assert!(rows_of(&g, |_, _| 2).is_none());
        assert!(rows_of(&step("neg(%s)", "neg(%b)"), |rows, _| rows).is_none());
    }
}
