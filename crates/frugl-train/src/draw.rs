//! The token that a step graph draws from its logits, as [`Draw::pick_at`]
//! draws it on the host, so that a run of steps at a temperature above 0
//! needs nothing from the host between tokens (see [`crate::kv`]).
//!
//! From every token, the draw takes the first token at which the running
//! sum of the probabilities passes it. The sums of groups of about the
//! square root of the number of tokens find the group where that happens,
//! and the running sums in it the token.
//!
//! With `top_k` from 1 to [`TOP_K`] the draw goes through the tokens in
//! the order of their logits, the largest first and the lower token first
//! among equal ones. That takes the `TOP_K` first logits in that order,
//! which comparing each value with every other one finds without a sort.
//! A group whose maximum, the first of them if there are several, is not
//! among the `TOP_K` first maxima of its level holds none of the `TOP_K`
//! first logits, since the maximum of each group before it comes before
//! them all. So with groups of [`BRANCH`] values, groups of those groups
//! and so on, the `TOP_K` first maxima of the top groups come first, then
//! those of the groups in them, down to the logits. Each level compares
//! `TOP_K x BRANCH` values with each other.
//!
//! With `top_p` or `min_p` but no `top_k` the draw goes through the tokens
//! in the same order, any number of them. It has a graph of its own, so
//! that the other draws do not run its kernels. The sum of the shares of
//! the logits from a value up falls as the value rises. So the last token
//! that `top_p` keeps has the largest logit at which that sum reaches
//! `top_p` of the sum of all shares, and the drawn token the largest at
//! which it passes the draw. A search by levels finds each of these logits
//! with sums over the vocabulary (see [`Nodes::crossing`]). Among the
//! tokens with that logit, the lower token first, the running sums of the
//! shares give the token, as they do from every token.
//!
//! The probabilities are f32 where the host's are f64. So a draw that
//! lands within rounding of the end of a token's share can take the token
//! next to it.

use crate::Draw;
use frugl_ir::{BinaryOp, DType, Graph, NodeId, Op, ReduceOp, TensorType, UnaryOp};

/// The largest `top_k` that a step draws with.
pub const TOP_K: usize = 64;

/// The values that each group of a level holds.
const BRANCH: usize = 16;

/// The tokens whose shares [`sorted`] adds first.
const WIDE: usize = 256;

/// The values that each level of [`Nodes::crossing`] tests.
const SPLIT: usize = 32;

/// The levels of [`Nodes::crossing`] that split in the log of the
/// magnitude, which take 2 x (128 + 160) to 0.57 or less.
const LOG_LEVELS: usize = 2;

/// The levels of [`Nodes::crossing`] that split in value, which take 2^23
/// floats to 1.
const LEVELS: usize = 5;

/// Whether the step graph of [`drawn`] draws as `draw` does: from every
/// token, or with `top_k` from 1 to [`TOP_K`].
pub(crate) fn makes(draw: &Draw) -> bool {
    draw.top_k <= TOP_K && (draw.top_k > 0 || every(draw))
}

/// Whether the step graph of [`sorted`] draws as `draw` does: with `top_p`
/// or `min_p` but no `top_k`.
pub(crate) fn sorts(draw: &Draw) -> bool {
    draw.top_k == 0 && !every(draw)
}

/// Whether the host draws from every token as `draw` does.
fn every(draw: &Draw) -> bool {
    draw.top_p >= 1.0 && draw.min_p == 0.0
}

/// The temperature, `top_k`, `top_p` and `min_p` of `draw`, which a step
/// graph [`makes`] or [`sorts`], as [`drawn`] and [`sorted`] read them.
pub(crate) fn params(draw: &Draw) -> [f32; 4] {
    let p = [draw.temperature, draw.top_k as f64, draw.top_p, draw.min_p];
    p.map(|p| p as f32)
}

/// A value `u` of [`crate::Rng::uniform`] as an f32, rounded down to a
/// multiple of `2^-24`, so that it stays below 1.
pub(crate) fn below_one(u: f64) -> f32 {
    ((u * (1 << 24) as f64).floor() / (1 << 24) as f64) as f32
}

/// Adds to `g` the token, an `i32[1]`, that [`Draw::pick_at`] draws with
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
    let mut d = Nodes {
        g,
        iotas: Vec::new(),
    };
    let top = top.min(v);
    // The levels below the top one, which has at least `top` groups.
    let size = |levels: usize| branch.pow(levels as u32);
    // The one token of a vocabulary of 1 needs none below it.
    let mut levels = 0;
    while v > 1 && v.div_ceil(size(levels + 1)) >= top {
        levels += 1;
    }
    let groups = |level: usize| v.div_ceil(size(levels)) * size(level);
    let n = groups(levels);

    let x = d.logits_in(logits, classes, n);
    let [t, k, top_p, min_p] = [0, 1, 2, 3].map(|i| d.at(draw, i));

    // `maxima[l]` has the maximum of each group of level `l`, and the
    // logits are the last level.
    let mut maxima = vec![x];
    for l in (0..levels).rev() {
        let m = d.shape(maxima[0], &[groups(l), branch]);
        maxima.insert(0, d.fold(ReduceOp::Max, m));
    }
    let max = d.total(ReduceOp::Max, maxima[0]);

    let wide = (0..=n.ilog2())
        .map(|b| 1 << b)
        .filter(|&b| n % b == 0 && b * b <= n)
        .max()
        .unwrap();
    let (every, _) = d.every(x, max, t, u, wide);

    // With `top_k`. Only the last level needs the values that it picks.
    let ids = d.iota(&[groups(0)], 0);
    let mut ids = d.first(maxima[0], ids, top, levels == 0);
    for (l, &maxima) in maxima.iter().enumerate().skip(1) {
        let kids = d.kids(maxima, ids.1, branch, groups(l - 1));
        let first = d.shape(ids.1, &[top, 1]);
        let first = d.wide(first, &[top, branch]);
        let at = d.iota(&[top, branch], 1);
        let kid_ids = d.child(first, at, branch);
        let kid_ids = d.shape(kid_ids, &[top * branch]);
        ids = d.first(kids, kid_ids, top, l == levels);
    }
    let (largest, ids) = ids;
    let largest = largest.expect("the last level gives its values");
    let filtered = d.filtered(largest, ids, [t, k, top_p, min_p], u);

    let none = d.konst(0.0, &[1]);
    let every_token = d.g.binary(BinaryOp::Eq, k, none);
    let token = d.g.op(Op::Where, &[every_token, every, filtered]);
    d.cast(token, DType::I32)
}

/// Adds to `g` the token that [`Draw::pick_at`] draws with `top_p` or
/// `min_p` but no `top_k`, with the inputs of [`drawn`], whose `top_k` it
/// does not read.
pub(crate) fn sorted(
    g: &mut Graph,
    logits: NodeId,
    classes: NodeId,
    draw: NodeId,
    u: NodeId,
) -> NodeId {
    sorted_with(g, logits, classes, draw, u, WIDE)
}

/// As [`sorted`], with sums over groups of `wide` first.
fn sorted_with(
    g: &mut Graph,
    logits: NodeId,
    classes: NodeId,
    draw: NodeId,
    u: NodeId,
    wide: usize,
) -> NodeId {
    let n = g.ty(logits).elems().div_ceil(wide) * wide;
    let mut d = Nodes {
        g,
        iotas: Vec::new(),
    };
    let x = d.logits_in(logits, classes, n);
    let [t, top_p, min_p] = [0, 2, 3].map(|i| d.at(draw, i));
    let max = d.grouped(ReduceOp::Max, x, wide);
    let token = d.sorted(x, max, [t, top_p, min_p], u, wide);
    d.cast(token, DType::I32)
}

/// The input of the graph of [`drawing`], an `f32[2]`: the draw in `[0, 1)`
/// and the temperature, above 0.
pub(crate) const DRAW: &str = "draw";

/// The output of the graph of [`drawing`] that holds the token.
pub(crate) const TOKEN: &str = "token";

/// The step graph `step` of one row with one more input, [`DRAW`], and one
/// more output, [`TOKEN`]: an `i32[1]`, the token that [`crate::sample::pick_at`]
/// draws from the first `classes` logits, or -1 if one of them is NaN. The
/// logits stay an output.
pub(crate) fn drawing(step: &Graph, classes: usize) -> Result<Graph, String> {
    let mut g = step.clone();
    let logits = g.output(crate::LOGITS).ok_or("no logits")?;
    let v = g.ty(logits).elems();
    if g.ty(logits).dtype != DType::F32 || v > 1 << 24 {
        return Err("the logits are not f32 or too many".into());
    }
    let input = g.add_input(DRAW, f32s(&[2]));
    let draw = g.op(Op::Input(input), &[]);
    let mut d = Nodes {
        g: &mut g,
        iotas: Vec::new(),
    };
    // Groups of a power of two of tokens, about as many as a group has.
    let wide = 1 << v.ilog2().div_ceil(2);
    let n = v.next_multiple_of(wide);
    let classes = d.konst(classes as f64, &[1]);
    let classes = d.cast(classes, DType::I32);
    let x = d.logits_in(logits, classes, n);
    let [u, t] = [0, 1].map(|i| d.at(draw, i));
    let max = d.grouped(ReduceOp::Max, x, wide);
    let (token, all) = d.every(x, max, t, u, wide);
    // The sum of the shares is NaN if a logit is, and else above 0.
    let zero = d.konst(0.0, &[1]);
    let none = d.konst(-1.0, &[1]);
    let numbers = d.g.binary(BinaryOp::Lt, zero, all);
    let token = d.g.op(Op::Where, &[numbers, token, none]);
    let token = d.cast(token, DType::I32);
    g.add_output(TOKEN, token);
    Ok(g)
}

fn f32s(shape: &[usize]) -> TensorType {
    TensorType::new(DType::F32, shape)
}

/// The nodes that drawing adds to a graph.
struct Nodes<'g> {
    g: &'g mut Graph,
    /// The iota of each length that the nodes have.
    iotas: Vec<(usize, NodeId)>,
}

impl Nodes<'_> {
    /// The `n` logits of node `logits`, and -inf past `classes` and in the
    /// padding, which reads the last logit again.
    fn logits_in(&mut self, logits: NodeId, classes: NodeId, n: usize) -> NodeId {
        let v = self.g.ty(logits).elems();
        let x = self.shape(logits, &[v]);
        let i = self.iota(&[n], 0);
        let x = match n > v {
            true => {
                let last = self.konst((v - 1) as f64, &[n]);
                let at = self.g.binary(BinaryOp::Min, i, last);
                let at = self.cast(at, DType::I32);
                self.g.op(Op::Gather { axis: 0 }, &[x, at])
            }
            false => x,
        };
        let c = self.cast(classes, DType::F32);
        let c = self.wide(c, &[n]);
        let inside = self.g.binary(BinaryOp::Lt, i, c);
        let low = self.konst(f64::NEG_INFINITY, &[n]);
        self.g.op(Op::Where, &[inside, x, low])
    }

    fn konst(&mut self, value: f64, shape: &[usize]) -> NodeId {
        self.g.op_typed(Op::Const(value), &[], f32s(shape))
    }

    /// Each f32 index along `axis`.
    ///
    /// A step computes and stores each iota, so the nodes keep one of each
    /// length, and broadcasts give those of a matrix.
    fn iota(&mut self, shape: &[usize], axis: usize) -> NodeId {
        let n = shape[axis];
        let at = match self.iotas.iter().find(|i| i.0 == n) {
            Some(&(_, at)) => at,
            None => {
                let at = self.g.op_typed(Op::Iota { axis: 0 }, &[], f32s(&[n]));
                self.iotas.push((n, at));
                at
            }
        };
        match (shape.len(), axis) {
            (1, _) => at,
            (2, 0) => {
                let at = self.shape(at, &[n, 1]);
                self.wide(at, shape)
            }
            _ => self.wide(at, shape),
        }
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

    /// The token drawn from all of the logits `x`, of which `max` is the
    /// largest, at temperature `t` with the draw `u`, and the sum of the
    /// shares: the group of `wide` tokens where the running sum passes the
    /// draw, then the token in it. The sums of the groups are the only reader
    /// of the probabilities, so those of the group are computed again.
    fn every(
        &mut self,
        x: NodeId,
        max: NodeId,
        t: NodeId,
        u: NodeId,
        wide: usize,
    ) -> (NodeId, NodeId) {
        let groups = self.g.ty(x).elems() / wide;
        let p = self.probabilities(x, max, t);
        let p = self.shape(p, &[groups, wide]);
        let sums = self.fold(ReduceOp::Sum, p);
        let all = self.total(ReduceOp::Sum, sums);
        let target = self.g.binary(BinaryOp::Mul, u, all);
        let zero = self.konst(0.0, &[1]);
        let (group, before) = self.descend(sums, zero, target);
        let p = self.kids(x, group, wide, groups);
        let p = self.probabilities(p, max, t);
        let (c, _) = self.descend(p, before, target);
        (self.child(group, c, wide), all)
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

    /// The ids of the first `top` of the vector `x` in order, the largest
    /// first and among equal values the one whose id in the vector `ids`
    /// is lower, and with `values` their values. The ids differ from each
    /// other.
    fn first(
        &mut self,
        x: NodeId,
        ids: NodeId,
        top: usize,
        values: bool,
    ) -> (Option<NodeId>, NodeId) {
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

        // Value `j` is the one of rank `j`. Each sum compares the ranks
        // itself, so that the comparisons are not stored.
        let mut slot = |x: NodeId, none: f64| {
            let rank = self.wide(rank, &[top, n]);
            let slot = self.iota(&[top, n], 0);
            let here = self.g.binary(BinaryOp::Eq, rank, slot);
            let none = self.konst(none, &[top, n]);
            let x = self.wide(x, &[top, n]);
            let x = self.g.op(Op::Where, &[here, x, none]);
            self.fold(ReduceOp::Max, x)
        };
        let x = values.then(|| slot(x, f64::NEG_INFINITY));
        (x, slot(ids, 0.0))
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

    /// The token that the host draws without `top_k` from the logits `x`,
    /// of which `max` is the largest, with the temperature, `top_p` and
    /// `min_p` in `params`. The sums add groups of `wide` tokens first.
    fn sorted(
        &mut self,
        x: NodeId,
        max: NodeId,
        params: [NodeId; 3],
        u: NodeId,
        wide: usize,
    ) -> NodeId {
        let [t, top_p, min_p] = params;
        let n = self.g.ty(x).elems();
        // The shares of the tokens that `min_p` keeps.
        let p = self.probabilities(x, max, t);
        let min_p = self.wide(min_p, &[n]);
        let likely = self.test(BinaryOp::Ge, p, min_p);
        let q = self.g.binary(BinaryOp::Mul, p, likely);
        // `top_p` keeps the tokens up to the first whose running sum
        // reaches `top_p` of the sum of the shares.
        let all = self.grouped(ReduceOp::Sum, q, wide);
        let cut = self.g.binary(BinaryOp::Mul, top_p, all);
        let rows = [n / wide, wide];
        let (xs, qs) = (self.shape(x, &rows), self.shape(q, &rows));
        let zero = self.konst(0.0, &rows);
        let some = self.g.binary(BinaryOp::Gt, qs, zero);
        let minus = self.g.unary(UnaryOp::Neg, xs);
        let low = self.konst(f64::NEG_INFINITY, &rows);
        let lowest = self.g.op(Op::Where, &[some, minus, low]);
        let lowest = self.fold(ReduceOp::Max, lowest);
        let lowest = self.total(ReduceOp::Max, lowest);
        let lowest = self.g.unary(UnaryOp::Neg, lowest);
        let last = self.crossing(x, q, [lowest, max], cut, BinaryOp::Ge, wide);
        let (last_id, kept) = self.among(x, q, last, cut, BinaryOp::Lt, wide);
        // The draw passes the running sum of the kept shares at `u` of
        // their sum.
        let target = self.g.binary(BinaryOp::Mul, u, kept);
        let drawn = self.crossing(x, q, [last, max], target, BinaryOp::Gt, wide);
        let (id, _) = self.among(x, q, drawn, target, BinaryOp::Le, wide);
        let at_last = self.g.binary(BinaryOp::Eq, drawn, last);
        let before_last = self.g.binary(BinaryOp::Min, id, last_id);
        self.g.op(Op::Where, &[at_last, before_last, id])
    }

    /// The sum or maximum of the vector `v`, by groups of `wide` first.
    fn grouped(&mut self, op: ReduceOp, v: NodeId, wide: usize) -> NodeId {
        let n = self.g.ty(v).elems();
        let v = self.shape(v, &[n / wide, wide]);
        let v = self.fold(op, v);
        self.total(op, v)
    }

    /// The largest of the logits `x` at which the sum of the shares `q`
    /// of the logits from it up is `op` `target`, an `f32[1]`, of the
    /// logits in `[lo, hi]`, at whose low end the sum is. The share of a
    /// logit below `lo` is 0.
    ///
    /// Each level tests [`SPLIT`] values from `lo` up to `hi` and keeps
    /// those around the step, which is exact whatever the values are
    /// since only the tests compare logits. The first levels split
    /// `[lo, hi]` evenly in the log of the magnitude, so that it no longer
    /// has two signs or a magnitude more than 2^0.57 times another. The
    /// floats in it are then evenly spaced up to a factor of 2, at most
    /// 2^23 of them, and the other levels split it evenly in value until
    /// each float in it is tested.
    fn crossing(
        &mut self,
        x: NodeId,
        q: NodeId,
        bounds: [NodeId; 2],
        target: NodeId,
        op: BinaryOp,
        wide: usize,
    ) -> NodeId {
        // `[lo, -hi]`, so that both narrow by a maximum.
        let [lo, hi] = bounds;
        let hi = self.g.unary(UnaryOp::Neg, hi);
        let mut b = self.g.op(Op::Concat { axis: 0 }, &[lo, hi]);
        for level in 0..LOG_LEVELS + LEVELS {
            let log = level < LOG_LEVELS;
            let at = self.tested(b, log);
            let sums = self.sums_from(x, q, at, wide);
            b = self.narrowed(b, at, sums, target, op);
        }
        self.at(b, 0)
    }

    /// The values that a level of [`Nodes::crossing`] tests in `b`, and
    /// one past them: `lo` plus `(k + 1) / SPLIT` of the way to `hi` for
    /// each `k` up to [`SPLIT`], with `log` in the log of the magnitude.
    fn tested(&mut self, b: NodeId, log: bool) -> NodeId {
        let n = SPLIT + 1;
        // Each op on the values that are tested, so that one kernel
        // computes them all.
        let lo = self.at(b, 0);
        let lo = self.wide(lo, &[n]);
        let hi = self.at(b, 1);
        let hi = self.wide(hi, &[n]);
        let hi = self.g.unary(UnaryOp::Neg, hi);
        let [lo, hi] = match log {
            true => [lo, hi].map(|v| self.log_scale(v)),
            false => [lo, hi],
        };
        let step = self.iota(&[n], 0);
        let one = self.konst(1.0, &[n]);
        let step = self.g.binary(BinaryOp::Add, step, one);
        let parts = self.konst(SPLIT as f64, &[n]);
        let step = self.g.binary(BinaryOp::Div, step, parts);
        let width = self.g.binary(BinaryOp::Sub, hi, lo);
        let width = self.g.binary(BinaryOp::Mul, width, step);
        let at = self.g.binary(BinaryOp::Add, lo, width);
        match log {
            true => self.exp_scale(at),
            false => at,
        }
    }

    /// The sums of the shares `q` of the logits `x` from each of the
    /// values `at` up, by groups of `wide` first.
    fn sums_from(&mut self, x: NodeId, q: NodeId, at: NodeId, wide: usize) -> NodeId {
        let n = self.g.ty(x).elems();
        let k = self.g.ty(at).elems();
        let shape = [k, n / wide, wide];
        let x = self.shape(x, &[n / wide, wide]);
        let x = self.wide(x, &shape);
        let q = self.shape(q, &[n / wide, wide]);
        let q = self.wide(q, &shape);
        let from = self.shape(at, &[k, 1, 1]);
        let from = self.wide(from, &shape);
        let up = self.g.binary(BinaryOp::Ge, x, from);
        let zero = self.konst(0.0, &shape);
        let q = self.g.op(Op::Where, &[up, q, zero]);
        let sums = self.fold(ReduceOp::Sum, q);
        self.fold(ReduceOp::Sum, sums)
    }

    /// `b`, `[lo, -hi]`, narrowed to the largest of the values `at` whose
    /// sum in `sums` is `op` `target` and minus the smallest of those
    /// whose sum is not, as [`Nodes::crossing`] does. The last value is
    /// not one of them.
    fn narrowed(
        &mut self,
        b: NodeId,
        at: NodeId,
        sums: NodeId,
        target: NodeId,
        op: BinaryOp,
    ) -> NodeId {
        let n = self.g.ty(at).elems();
        let shape = [2, n];
        let sums = self.wide(sums, &shape);
        let target = self.wide(target, &shape);
        let passes = self.g.binary(op, sums, target);
        let at = self.wide(at, &shape);
        let minus = self.g.unary(UnaryOp::Neg, at);
        let none = self.konst(f64::NEG_INFINITY, &shape);
        let low = self.g.op(Op::Where, &[passes, at, none]);
        let high = self.g.op(Op::Where, &[passes, none, minus]);
        let row = self.iota(&shape, 0);
        let zero = self.konst(0.0, &shape);
        let first = self.g.binary(BinaryOp::Eq, row, zero);
        let both = self.g.op(Op::Where, &[first, low, high]);
        // The last column keeps `b`.
        let column = self.iota(&shape, 1);
        let last = self.konst((n - 1) as f64, &shape);
        let last = self.g.binary(BinaryOp::Eq, column, last);
        let b = self.shape(b, &[2, 1]);
        let b = self.wide(b, &shape);
        let both = self.g.op(Op::Where, &[last, b, both]);
        self.fold(ReduceOp::Max, both)
    }

    /// For `v` of any sign, its sign times the log2 of its magnitude plus
    /// 160, which is at least 11 for every float but 0, or 0.
    fn log_scale(&mut self, v: NodeId) -> NodeId {
        let shape = self.g.ty(v).shape.clone();
        let size = self.g.unary(UnaryOp::Abs, v);
        let log = self.g.unary(UnaryOp::Log, size);
        let base = self.konst(std::f64::consts::LOG2_E, &shape);
        let log = self.g.binary(BinaryOp::Mul, log, base);
        let shift = self.konst(160.0, &shape);
        let log = self.g.binary(BinaryOp::Add, log, shift);
        let zero = self.konst(0.0, &shape);
        let log = self.g.binary(BinaryOp::Max, log, zero);
        self.signed(v, log)
    }

    /// The inverse of [`Nodes::log_scale`].
    fn exp_scale(&mut self, v: NodeId) -> NodeId {
        let shape = self.g.ty(v).shape.clone();
        let size = self.g.unary(UnaryOp::Abs, v);
        let shift = self.konst(160.0, &shape);
        let size = self.g.binary(BinaryOp::Sub, size, shift);
        let base = self.konst(std::f64::consts::LN_2, &shape);
        let size = self.g.binary(BinaryOp::Mul, size, base);
        let size = self.g.unary(UnaryOp::Exp, size);
        self.signed(v, size)
    }

    /// `size` with the sign of `v`.
    fn signed(&mut self, v: NodeId, size: NodeId) -> NodeId {
        let shape = self.g.ty(v).shape.clone();
        let zero = self.konst(0.0, &shape);
        let negative = self.g.binary(BinaryOp::Lt, v, zero);
        let minus = self.g.unary(UnaryOp::Neg, size);
        self.g.op(Op::Where, &[negative, minus, size])
    }

    /// The first of the logits `x` equal to `v`, in the order of the
    /// tokens, at whose end the running sum of the shares `q`, after those
    /// of the larger logits, is not `op` `target`, as for
    /// [`Nodes::descend_to`], and that running sum.
    fn among(
        &mut self,
        x: NodeId,
        q: NodeId,
        v: NodeId,
        target: NodeId,
        op: BinaryOp,
        wide: usize,
    ) -> (NodeId, NodeId) {
        let n = self.g.ty(x).elems();
        let rows = [n / wide, wide];
        let (xs, qs) = (self.shape(x, &rows), self.shape(q, &rows));
        let v = self.wide(v, &rows);
        let zero = self.konst(0.0, &rows);
        let larger = self.g.binary(BinaryOp::Gt, xs, v);
        let larger = self.g.op(Op::Where, &[larger, qs, zero]);
        let larger = self.fold(ReduceOp::Sum, larger);
        let before = self.total(ReduceOp::Sum, larger);
        let equal = self.g.binary(BinaryOp::Eq, xs, v);
        let s = self.g.op(Op::Where, &[equal, qs, zero]);
        let sums = self.fold(ReduceOp::Sum, s);
        let (group, before) = self.descend_to(sums, before, target, op);
        let s = self.kids(s, group, wide, n / wide);
        let (c, before) = self.descend_to(s, before, target, op);
        let j = self.iota(&[1, wide], 1);
        let s = self.shape(s, &[1, wide]);
        let c_wide = self.wide(c, &[1, wide]);
        let here = self.g.binary(BinaryOp::Eq, j, c_wide);
        let zero = self.konst(0.0, &[1, wide]);
        let end = self.g.op(Op::Where, &[here, s, zero]);
        let end = self.fold(ReduceOp::Sum, end);
        let end = self.g.binary(BinaryOp::Add, before, end);
        (self.child(group, c, wide), end)
    }

    /// As [`Nodes::descend`], to the first share at whose end the running
    /// sum is not `op` `target`: [`BinaryOp::Le`] passes it and
    /// [`BinaryOp::Lt`] reaches it. Each test is made where it is summed,
    /// so that no kernel stores the tests.
    fn descend_to(
        &mut self,
        s: NodeId,
        before: NodeId,
        target: NodeId,
        op: BinaryOp,
    ) -> (NodeId, NodeId) {
        let n = self.g.ty(s).elems();
        let shape = [1, n];
        let ends = self.running(s);
        let ends = self.shape(ends, &shape);
        let before_n = self.wide(before, &shape);
        let ends = self.g.binary(BinaryOp::Add, before_n, ends);
        let target = self.wide(target, &shape);
        let passed = self.test(op, ends, target);
        let passed = self.fold(ReduceOp::Sum, passed);
        let j = self.iota(&shape, 1);
        let s = self.shape(s, &shape);
        let zero = self.konst(0.0, &shape);
        let some = self.g.binary(BinaryOp::Gt, s, zero);
        let last = self.g.op(Op::Where, &[some, j, zero]);
        let last = self.fold(ReduceOp::Max, last);
        let c = self.g.binary(BinaryOp::Min, passed, last);
        let c_n = self.wide(c, &shape);
        let earlier = self.g.binary(BinaryOp::Lt, j, c_n);
        let skipped = self.g.op(Op::Where, &[earlier, s, zero]);
        let skipped = self.fold(ReduceOp::Sum, skipped);
        (c, self.g.binary(BinaryOp::Add, before, skipped))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;
    use frugl_interp::{Env, Tensor, eval_graph};

    /// A graph that draws with `draws` from the logits `x` of `v` values
    /// with the inputs `n`, `draw` and `u`.
    fn graph(v: usize, draws: impl FnOnce(&mut Graph, [NodeId; 4]) -> NodeId) -> Graph {
        let mut g = Graph::default();
        let input = |g: &mut Graph, name: &str, ty: TensorType| {
            let i = g.add_input(name, ty);
            g.op(Op::Input(i), &[])
        };
        let x = input(&mut g, "x", f32s(&[1, 1, v]));
        let n = input(&mut g, "n", TensorType::new(DType::I32, [1]));
        let draw = input(&mut g, "draw", f32s(&[4]));
        let u = input(&mut g, "u", f32s(&[1]));
        let token = draws(&mut g, [x, n, draw, u]);
        g.add_output("token", token);
        g.validate().unwrap();
        g
    }

    /// The graphs draw the token that the host draws, for logits with
    /// many ties, infinities and fewer classes than logits, with from 0 to
    /// 7 levels of groups below the top one.
    #[test]
    fn draws_what_the_host_draws() {
        for (v, top, branch) in [(5, 8, 4), (37, 4, 3), (200, 4, 4), (300, 3, 2)] {
            draws_on(v, top, branch);
        }
    }

    /// The step graph that draws gives each row the token that the host draws
    /// from its logits at its own temperature, and -1 for logits with a NaN.
    #[test]
    fn rows_draw_what_the_host_draws() {
        const ROWS: usize = 6;
        for (v, classes) in [(1, 1), (37, 30), (300, 300)] {
            let mut g = Graph::default();
            let i = g.add_input("x", f32s(&[1, 1, v]));
            let x = g.op(Op::Input(i), &[]);
            g.add_output(crate::LOGITS, x);
            let g = crate::rows::rows(&drawing(&g, classes).unwrap(), ROWS, 1).unwrap();
            let mut rng = Rng(5);
            for round in 0..40 {
                let mut x: Vec<f32> = (0..ROWS * v)
                    .map(|_| (rng.uniform() * 12.0).floor() as f32 - 3.0)
                    .collect();
                // The last row has a NaN among the tokens or after them.
                let nan = rng.below(v);
                x[(ROWS - 1) * v + nan] = f32::NAN;
                let draws: Vec<[f32; 2]> = (0..ROWS)
                    .map(|r| [below_one(rng.uniform()), 0.25 * (1 + r) as f32])
                    .collect();
                let mut env = Env::<f32>::new(&g, 0);
                env.inputs = vec![
                    Some(Tensor::new(vec![ROWS, 1, 1, v], x.clone())),
                    Some(Tensor::new(vec![ROWS, 2], draws.concat())),
                ];
                let out = eval_graph(&g, &mut env).unwrap();
                for (r, (&got, [u, t])) in out[1].data.iter().zip(draws).enumerate() {
                    let row: Vec<f64> = x[r * v..][..classes].iter().map(|&x| x as f64).collect();
                    let want = match row.iter().any(|x| x.is_nan()) {
                        true => -1.0,
                        false => crate::sample::pick_at(&row, t as f64, u as f64) as f32,
                    };
                    assert_eq!(got, want, "row {r} of round {round} with {v} logits");
                }
            }
        }
    }

    /// A model with a last layer of width 1 has one token to draw.
    #[test]
    fn draws_the_only_token() {
        for draw in [
            Draw::new(1.0, 1),
            Draw {
                top_k: 1,
                ..Draw::new(1.0, 1)
            },
            Draw {
                top_p: 0.5,
                ..Draw::new(1.0, 1)
            },
        ] {
            let g = graph(1, |g, [x, n, d, u]| match sorts(&draw) {
                true => super::sorted(g, x, n, d, u),
                false => drawn(g, x, n, d, u),
            });
            let mut env = Env::<f32>::new(&g, 0);
            env.inputs = vec![
                Some(Tensor::new(vec![1, 1, 1], vec![-3.0])),
                Some(Tensor::new(vec![1], vec![1.0])),
                Some(Tensor::new(vec![4], params(&draw).to_vec())),
                Some(Tensor::new(vec![1], vec![0.75])),
            ];
            assert_eq!(eval_graph(&g, &mut env).unwrap()[0].data, [0.0]);
        }
    }

    fn draws_on(v: usize, top: usize, branch: usize) {
        let top_k = graph(v, |g, [x, n, draw, u]| {
            drawn_with(g, x, n, draw, u, top, branch)
        });
        let sorted = graph(v, |g, [x, n, draw, u]| {
            sorted_with(g, x, n, draw, u, branch)
        });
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
            Draw {
                top_p: 0.75,
                ..Draw::new(0.625, 1)
            },
            Draw {
                top_p: 0.875,
                ..Draw::new(3.0, 1)
            },
            Draw {
                min_p: 0.25,
                ..Draw::new(1.5, 1)
            },
            Draw {
                top_p: 0.5,
                min_p: 0.125,
                ..Draw::new(2.0, 1)
            },
        ];
        let mut drawn = std::collections::HashSet::new();
        for round in 0..60 {
            // Few values in most rows, so that they have ties.
            let spread = [2.0, 6.0, 40.0][round % 3];
            let mut row: Vec<f32> = (0..v)
                .map(|_| (rng.uniform() * spread).floor() as f32 - 3.0)
                .collect();
            if round % 4 == 3 {
                // Logits of both signs from 2^-20 to 2^4, some of them
                // next to another one. The host's f64 probabilities tell
                // them apart.
                row = (0..v)
                    .map(|_| {
                        let size = (2.0f32).powf((rng.uniform() * 24.0 - 20.0) as f32);
                        if rng.below(2) == 0 { size } else { -size }
                    })
                    .collect();
                for _ in 0..v / 3 {
                    let near = row[rng.below(v)];
                    let up = if rng.below(2) == 0 { 1 } else { -1i32 };
                    row[rng.below(v)] = f32::from_bits((near.to_bits() as i32 + up) as u32);
                }
            }
            if round % 5 == 0 {
                // Not the first, as the host draws with a filter only if
                // some logit is finite.
                row[1 + rng.below(v - 1)] = f32::NEG_INFINITY;
                row[rng.below(v)] = 1e30;
            }
            for draw in &draws {
                let classes = 1 + rng.below(v);
                // A draw that the f32 graph takes exactly.
                let u = below_one(rng.uniform()) as f64;
                let g = if sorts(draw) { &sorted } else { &top_k };
                let mut env = Env::<f32>::new(g, 0);
                env.inputs = vec![
                    Some(Tensor::new(vec![1, 1, v], row.clone())),
                    Some(Tensor::new(vec![1], vec![classes as f32])),
                    Some(Tensor::new(vec![4], params(draw).to_vec())),
                    Some(Tensor::new(vec![1], vec![u as f32])),
                ];
                let got = eval_graph(g, &mut env).unwrap()[0].data[0];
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
