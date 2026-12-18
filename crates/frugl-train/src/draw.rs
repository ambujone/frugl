//! The token that a step graph draws from its logits, as
//! [`Draw::pick_at`](crate::Draw::pick_at) draws it on the host, so that a run of steps at a temperature above 0
//! needs nothing from the host between tokens (see [`crate::kv`]).
//!
//! From every token, the draw takes the first token at which the running
//! sum of the probabilities passes it. Sums over groups of [`BRANCH`]
//! tokens, over groups of those groups and so on find it from the top: the
//! group where the running sum passes the draw, then the group in it, down
//! to the token.
//!
//! With `top_k` from 1 to [`TOP_K`] the draw goes through the tokens in
//! the order of their logits, the largest first and the lower token first
//! among equal ones. That takes the `TOP_K` first logits in that order,
//! which comparing each value with every other one finds without a sort.
//! A group whose maximum, the first of them if there are several, is not
//! among the `TOP_K` first maxima of its level holds none of the `TOP_K`
//! first logits, since the maximum of each group before it comes before
//! them all. So the `TOP_K` first maxima of the top groups come first, then
//! those of the groups in them, down to the logits. Each level compares
//! `TOP_K x BRANCH` values with each other.
//!
//! The probabilities are f32 where the host's are f64. So a draw that
//! lands within rounding of the end of a token's share can take the token
//! next to it.

use frugl_ir::{BinaryOp, DType, Graph, NodeId, Op, ReduceOp, TensorType, UnaryOp};

/// The largest `top_k` that a step draws with.
pub const TOP_K: usize = 64;

/// The values that each group of a level holds.
const BRANCH: usize = 32;

/// Adds to `g` the token, an `i32[1]`, that
/// [`Draw::pick_at`](crate::Draw::pick_at) draws with
/// the draw in `u`, an `f32[1]` in `[0, 1)`, from the first `classes` of
/// the f32 values of node `logits`, at most `2^24`. `classes` is an
/// `i32[1]` from 1 to their number. `draw` is an `f32[4]` with the
/// temperature, above 0, `top_k`, from 0 to [`TOP_K`], `top_p` and
/// `min_p`. With `top_k` 0 it draws from every token, as the host does
/// with `top_p` 1 and `min_p` 0, whatever they are.
pub(crate) fn drawn(
    g: &mut Graph,
    logits: NodeId,
    classes: NodeId,
    draw: NodeId,
    u: NodeId,
) -> NodeId {
    drawn_with(g, logits, classes, draw, u, TOP_K, BRANCH)
}

/// As [`drawn`], with a largest `top_k` of `top` and groups of `branch`.
fn drawn_with(
    g: &mut Graph,
    logits: NodeId,
    classes: NodeId,
    draw: NodeId,
    u: NodeId,
    top: usize,
    branch: usize,
) -> NodeId {
    let v = g.ty(logits).elems();
    let mut d = Nodes { g };
    let top = top.min(v);
    // The levels below the top one, which has at least `top` groups.
    let size = |levels: usize| branch.pow(levels as u32);
    let mut levels = 0;
    while v.div_ceil(size(levels + 1)) >= top {
        levels += 1;
    }
    let groups = |level: usize| v.div_ceil(size(levels)) * size(level);
    let n = groups(levels);

    // The logits, and -inf past `classes` and in the padding.
    let x = d.shape(logits, &[v]);
    let x = match n > v {
        true => d.g.op_typed(Op::Pad { start: vec![0] }, &[x], f32s(&[n])),
        false => x,
    };
    let i =
        d.g.op_typed(Op::Iota { axis: 0 }, &[], TensorType::new(DType::I32, [n]));
    let c = d.wide(classes, &[n]);
    let inside = d.g.binary(BinaryOp::Lt, i, c);
    let low = d.konst(f64::NEG_INFINITY, &[n]);
    let x = d.g.op(Op::Where, &[inside, x, low]);
    let [t, k, top_p, min_p] = [0, 1, 2, 3].map(|i| d.at(draw, i));

    // `maxima[l]` and `sums[l]` have a value for each group of level `l`,
    // with the logits and the probabilities as the last level.
    let mut maxima = vec![x];
    for l in (0..levels).rev() {
        let m = d.shape(maxima[0], &[groups(l), branch]);
        maxima.insert(0, d.fold(ReduceOp::Max, m));
    }
    let max = d.total(ReduceOp::Max, maxima[0]);
    let p = d.probabilities(x, max, t);
    let mut sums = vec![p];
    for l in (0..levels).rev() {
        let s = d.shape(sums[0], &[groups(l), branch]);
        sums.insert(0, d.fold(ReduceOp::Sum, s));
    }

    // From every token.
    let all = d.total(ReduceOp::Sum, sums[0]);
    let target = d.g.binary(BinaryOp::Mul, u, all);
    let zero = d.konst(0.0, &[1]);
    let (mut every, mut before) = d.descend(sums[0], zero, target);
    for (l, &sums) in sums.iter().enumerate().skip(1) {
        let kids = d.kids(sums, every, branch, groups(l - 1));
        let (c, b) = d.descend(kids, before, target);
        every = d.child(every, c, branch);
        before = b;
    }

    // With `top_k`.
    let ids = d.iota(&[groups(0)], 0);
    let (mut largest, mut ids) = d.first(maxima[0], ids, top);
    for (l, &maxima) in maxima.iter().enumerate().skip(1) {
        let kids = d.kids(maxima, ids, branch, groups(l - 1));
        let first = d.shape(ids, &[top, 1]);
        let first = d.wide(first, &[top, branch]);
        let at = d.iota(&[top, branch], 1);
        let kid_ids = d.child(first, at, branch);
        let kid_ids = d.shape(kid_ids, &[top * branch]);
        (largest, ids) = d.first(kids, kid_ids, top);
    }
    let filtered = d.filtered(largest, ids, [t, k, top_p, min_p], u);

    let none = d.konst(0.0, &[1]);
    let every_token = d.g.binary(BinaryOp::Eq, k, none);
    let token = d.g.op(Op::Where, &[every_token, every, filtered]);
    d.cast(token, DType::I32)
}

fn f32s(shape: &[usize]) -> TensorType {
    TensorType::new(DType::F32, shape)
}

/// The nodes that drawing adds to a graph.
struct Nodes<'g> {
    g: &'g mut Graph,
}

impl Nodes<'_> {
    fn konst(&mut self, value: f64, shape: &[usize]) -> NodeId {
        self.g.op_typed(Op::Const(value), &[], f32s(shape))
    }

    /// Each f32 index along `axis`.
    fn iota(&mut self, shape: &[usize], axis: usize) -> NodeId {
        self.g.op_typed(Op::Iota { axis }, &[], f32s(shape))
    }

    fn cast(&mut self, x: NodeId, dtype: DType) -> NodeId {
        let shape = self.g.ty(x).shape.clone();
        self.g
            .op_typed(Op::Cast, &[x], TensorType::new(dtype, shape))
    }

    fn shape(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        let dtype = self.g.ty(x).dtype;
        self.g
            .op_typed(Op::Reshape, &[x], TensorType::new(dtype, shape))
    }

    /// `x` broadcast to `shape`, its axes aligned with the last ones.
    fn wide(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        let dtype = self.g.ty(x).dtype;
        self.g
            .op_typed(Op::Broadcast, &[x], TensorType::new(dtype, shape))
    }

    /// Value `i` of the vector `x`, as an `f32[1]`.
    fn at(&mut self, x: NodeId, i: usize) -> NodeId {
        let slice = Op::Slice {
            start: vec![i],
            end: vec![i + 1],
        };
        self.g.op(slice, &[x])
    }

    /// 1 where `a op b` holds and 0 elsewhere.
    fn test(&mut self, op: BinaryOp, a: NodeId, b: NodeId) -> NodeId {
        let holds = self.g.binary(op, a, b);
        self.cast(holds, DType::F32)
    }

    /// `x` reduced over its last axis.
    fn fold(&mut self, op: ReduceOp, x: NodeId) -> NodeId {
        let last = self.g.ty(x).shape.len() - 1;
        let reduce = Op::Reduce {
            op,
            axes: vec![last],
            keep: false,
        };
        self.g.op(reduce, &[x])
    }

    /// The vector `x` reduced to an `f32[1]`.
    fn total(&mut self, op: ReduceOp, x: NodeId) -> NodeId {
        let n = self.g.ty(x).elems();
        let row = self.shape(x, &[1, n]);
        self.fold(op, row)
    }

    /// The sum of the values of the vector `x` where the vector `mask` is
    /// 1, as an `f32[1]`.
    fn sum_where(&mut self, mask: NodeId, x: NodeId) -> NodeId {
        let kept = self.g.binary(BinaryOp::Mul, mask, x);
        self.total(ReduceOp::Sum, kept)
    }

    /// The value of the vector `x` at index `i`, an `f32[1]`.
    fn pick(&mut self, x: NodeId, i: NodeId) -> NodeId {
        let n = self.g.ty(x).elems();
        let all = self.iota(&[n], 0);
        let i = self.wide(i, &[n]);
        let here = self.test(BinaryOp::Eq, all, i);
        self.sum_where(here, x)
    }

    /// `exp((x - max) / t)` for the vector `x`, with `f32[1]` `max` and `t`.
    fn probabilities(&mut self, x: NodeId, max: NodeId, t: NodeId) -> NodeId {
        let shape = self.g.ty(x).shape.clone();
        let max = self.wide(max, &shape);
        let t = self.wide(t, &shape);
        let x = self.g.binary(BinaryOp::Sub, x, max);
        let x = self.g.binary(BinaryOp::Div, x, t);
        self.g.unary(UnaryOp::Exp, x)
    }

    /// The running sums of the vector `x`: value `j` adds those up to `j`.
    fn running(&mut self, x: NodeId) -> NodeId {
        let n = self.g.ty(x).elems();
        let to = self.iota(&[n, n], 0);
        let from = self.iota(&[n, n], 1);
        let upto = self.g.binary(BinaryOp::Le, from, to);
        let x = self.wide(x, &[n, n]);
        let zero = self.konst(0.0, &[n, n]);
        let x = self.g.op(Op::Where, &[upto, x, zero]);
        self.fold(ReduceOp::Sum, x)
    }

    /// The values of `level` in the groups `at` of the level above it,
    /// which has `groups` groups of `branch` each: those of the first
    /// group in `at`, then those of the next one.
    fn kids(&mut self, level: NodeId, at: NodeId, branch: usize, groups: usize) -> NodeId {
        let table = self.shape(level, &[groups, branch]);
        let at = self.cast(at, DType::I32);
        let kids = self.g.op(Op::Gather { axis: 0 }, &[table, at]);
        let n = self.g.ty(at).elems();
        self.shape(kids, &[n * branch])
    }

    /// The index of child `c` of group `at`, with `branch` children each.
    fn child(&mut self, at: NodeId, c: NodeId, branch: usize) -> NodeId {
        let shape = self.g.ty(at).shape.clone();
        let b = self.konst(branch as f64, &shape);
        let first = self.g.binary(BinaryOp::Mul, at, b);
        self.g.binary(BinaryOp::Add, first, c)
    }

    /// The first of the shares `s`, after the sum `before` of those before
    /// them, at whose end the running sum passes `target`, and the sum of
    /// the shares before it added to `before`. Past the last share that is
    /// not 0, as rounding can take it, it is that share.
    fn descend(&mut self, s: NodeId, before: NodeId, target: NodeId) -> (NodeId, NodeId) {
        let n = self.g.ty(s).elems();
        let ends = self.running(s);
        let before_n = self.wide(before, &[n]);
        let ends = self.g.binary(BinaryOp::Add, before_n, ends);
        let target = self.wide(target, &[n]);
        let passed = self.test(BinaryOp::Le, ends, target);
        let passed = self.total(ReduceOp::Sum, passed);
        let j = self.iota(&[n], 0);
        let zero = self.konst(0.0, &[n]);
        let some = self.g.binary(BinaryOp::Gt, s, zero);
        let last = self.g.op(Op::Where, &[some, j, zero]);
        let last = self.total(ReduceOp::Max, last);
        let c = self.g.binary(BinaryOp::Min, passed, last);
        let c_n = self.wide(c, &[n]);
        let earlier = self.test(BinaryOp::Lt, j, c_n);
        let skipped = self.sum_where(earlier, s);
        (c, self.g.binary(BinaryOp::Add, before, skipped))
    }

    /// The first `top` of the vector `x` in order, the largest first and
    /// among equal values the one whose id in the vector `ids` is lower,
    /// and their ids. The ids differ from each other.
    fn first(&mut self, x: NodeId, ids: NodeId, top: usize) -> (NodeId, NodeId) {
        let n = self.g.ty(x).elems();
        // `[a, b]` compares value `b` with value `a`, which ranks after it
        // if `b` comes first.
        let other = self.wide(x, &[n, n]);
        let this = self.shape(x, &[n, 1]);
        let this = self.wide(this, &[n, n]);
        let other_id = self.wide(ids, &[n, n]);
        let this_id = self.shape(ids, &[n, 1]);
        let this_id = self.wide(this_id, &[n, n]);
        let larger = self.test(BinaryOp::Gt, other, this);
        let equal = self.test(BinaryOp::Eq, other, this);
        let lower = self.test(BinaryOp::Lt, other_id, this_id);
        let tie = self.g.binary(BinaryOp::Mul, equal, lower);
        let ahead = self.g.binary(BinaryOp::Add, larger, tie);
        let rank = self.fold(ReduceOp::Sum, ahead);

        let rank = self.wide(rank, &[top, n]);
        let slot = self.iota(&[top, n], 0);
        let here = self.g.binary(BinaryOp::Eq, rank, slot);
        let low = self.konst(f64::NEG_INFINITY, &[top, n]);
        let x = self.wide(x, &[top, n]);
        let x = self.g.op(Op::Where, &[here, x, low]);
        let x = self.fold(ReduceOp::Max, x);
        let none = self.konst(0.0, &[top, n]);
        let ids = self.wide(ids, &[top, n]);
        let ids = self.g.op(Op::Where, &[here, ids, none]);
        (x, self.fold(ReduceOp::Max, ids))
    }

    /// The token that the host draws with `top_k` from 1 from the first
    /// logits `largest` in order and their tokens `ids`, with the
    /// temperature, `top_k`, `top_p` and `min_p` in `params`.
    fn filtered(&mut self, largest: NodeId, ids: NodeId, params: [NodeId; 4], u: NodeId) -> NodeId {
        let [t, k, top_p, min_p] = params;
        let n = self.g.ty(largest).elems();
        let max = self.at(largest, 0);
        let p = self.probabilities(largest, max, t);
        // The tokens that `top_k` and `min_p` keep, the first ones.
        let j = self.iota(&[n], 0);
        let k = self.wide(k, &[n]);
        let min_p = self.wide(min_p, &[n]);
        let first_k = self.test(BinaryOp::Lt, j, k);
        let likely = self.test(BinaryOp::Ge, p, min_p);
        let kept = self.g.binary(BinaryOp::Mul, first_k, likely);
        let p = self.g.binary(BinaryOp::Mul, p, kept);
        let ends = self.running(p);
        // `top_p` keeps them up to the first whose running sum reaches it.
        let all = self.at(ends, n - 1);
        let cut = self.g.binary(BinaryOp::Mul, top_p, all);
        let cut = self.wide(cut, &[n]);
        let short = self.test(BinaryOp::Lt, ends, cut);
        let last = self.total(ReduceOp::Sum, short);
        let sum = self.pick(ends, last);
        let target = self.g.binary(BinaryOp::Mul, u, sum);
        let target = self.wide(target, &[n]);
        let passed = self.test(BinaryOp::Le, ends, target);
        let passed = self.total(ReduceOp::Sum, passed);
        let slot = self.g.binary(BinaryOp::Min, passed, last);
        self.pick(ids, slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Draw, Rng};
    use frugl_interp::{Env, Tensor, eval_graph};

    /// A graph that draws from the logits `x` of `v` values with the
    /// inputs `n`, `draw` and `u`.
    fn graph(v: usize, top: usize, branch: usize) -> Graph {
        let mut g = Graph::default();
        let input = |g: &mut Graph, name: &str, ty: TensorType| {
            let i = g.add_input(name, ty);
            g.op(Op::Input(i), &[])
        };
        let x = input(&mut g, "x", f32s(&[1, 1, v]));
        let n = input(&mut g, "n", TensorType::new(DType::I32, [1]));
        let draw = input(&mut g, "draw", f32s(&[4]));
        let u = input(&mut g, "u", f32s(&[1]));
        let token = drawn_with(&mut g, x, n, draw, u, top, branch);
        g.add_output("token", token);
        g.validate().unwrap();
        g
    }

    /// The graph draws the token that the host draws, for logits with
    /// many ties, infinities and fewer classes than logits, with from 0 to
    /// 7 levels of groups below the top one.
    #[test]
    fn draws_what_the_host_draws() {
        for (v, top, branch) in [(5, 8, 4), (37, 4, 3), (200, 4, 4), (300, 3, 2)] {
            draws_on(v, top, branch);
        }
    }

    fn draws_on(v: usize, top: usize, branch: usize) {
        let g = graph(v, top, branch);
        let mut rng = Rng(7);
        // Values that f32 holds exactly, as the host's.
        let draws = [
            Draw::new(0.75, 1),
            Draw::new(1.25, 1),
            Draw {
                top_k: 1,
                ..Draw::new(0.5, 1)
            },
            Draw {
                top_k: top,
                ..Draw::new(1.0, 1)
            },
            Draw {
                top_k: top.min(3),
                top_p: 0.75,
                ..Draw::new(0.625, 1)
            },
            Draw {
                top_k: top,
                top_p: 0.5,
                min_p: 0.25,
                ..Draw::new(2.0, 1)
            },
            Draw {
                top_k: 2,
                min_p: 0.875,
                ..Draw::new(0.375, 1)
            },
        ];
        let mut drawn = std::collections::HashSet::new();
        for round in 0..60 {
            // Few values in most rows, so that they have ties.
            let spread = [2.0, 6.0, 40.0][round % 3];
            let mut row: Vec<f32> = (0..v)
                .map(|_| (rng.uniform() * spread).floor() as f32 - 3.0)
                .collect();
            if round % 5 == 0 {
                row[rng.below(v)] = f32::NEG_INFINITY;
                row[rng.below(v)] = 1e30;
            }
            for draw in &draws {
                let classes = 1 + rng.below(v);
                // A draw that the f32 graph takes exactly.
                let u = (rng.uniform() * (1 << 24) as f64).floor() / (1 << 24) as f64;
                let mut env = Env::<f32>::new(&g, 0);
                let params = [draw.temperature, draw.top_k as f64, draw.top_p, draw.min_p];
                env.inputs = vec![
                    Some(Tensor::new(vec![1, 1, v], row.clone())),
                    Some(Tensor::new(vec![1], vec![classes as f32])),
                    Some(Tensor::new(vec![4], params.map(|p| p as f32).to_vec())),
                    Some(Tensor::new(vec![1], vec![u as f32])),
                ];
                let got = eval_graph(&g, &mut env).unwrap()[0].data[0];
                let wide: Vec<f64> = row[..classes].iter().map(|&x| x as f64).collect();
                let want = draw.pick_at(&wide, u);
                assert_eq!(
                    got as usize, want,
                    "{draw:?} with u {u}, {classes} classes of {row:?}"
                );
                drawn.insert(want);
            }
        }
        // Most tokens were drawn, not only the most likely ones.
        assert!(drawn.len() > v.min(40) / 2, "{drawn:?}");
    }
}
