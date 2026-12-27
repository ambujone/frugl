//! Graphs that generate text one token at a time.
//!
//! The forward graph computes the logits at every position of a `[B, T]`
//! batch, but sampling needs only those after one position of one row.
//! [`Kv::new`] derives two graphs from it that compute row 0 only:
//!
//! - `step` reads one token, `idx: i32[1, 1]`, at position `pos: i32[1]`,
//!   and returns the logits after it. The keys and values of the positions
//!   before it come from states, the KV cache, and it writes those of `pos`
//!   into them.
//! - `prefill` does the same for a chunk of `W` tokens, `idx: i32[1, W]`,
//!   at the positions from `max(pos + 1 - W, 0)`, and returns the logits
//!   after the token at `pos`. Tokens after `pos` are read, but no logits
//!   depend on them. Its attention scores are `W x T`, not `T x T`, so its
//!   memory grows linearly with `T`. [`Kv::reads`] splits a prompt into
//!   the calls that read it. Values at `pos` that the chunk computes for
//!   the cache are taken from it, and the rest, such as the LM head, are
//!   computed at `pos` only.
//!
//! - `short` is a prefill of [`SHORT`] tokens, for a prompt or the end of
//!   one that would fill little of a chunk of `W`. Each call of a prefill
//!   computes all `W` rows, so a prompt of 40 tokens costs as much as one
//!   of `W`.
//!
//! - `greedy` is `step` feeding itself: it reads its token and position
//!   from states instead of inputs, takes the first most likely token and
//!   writes it and the next position back, so a run of steps needs nothing
//!   from the host in between (see [`greedy`]).
//! - `draw` is `step` feeding itself as `greedy` does, with a token drawn as
//!   sampling at a temperature above 0 draws it (see [`draw`]).
//!
//! If the forward graph reads pictures, its inputs `image` and `at` (see
//! [`crate::pictures`]), `step` and `prefill` have them too, with the values
//! of the tokens that `idx` holds. There is no greedy or draw graph then,
//! since it could not know the positions of its tokens.
//!
//! [`Kv::rows`] makes `prefill` and `step` run several rows at once, each
//! with its own cache and position, for sampling several texts together.
//!
//! A scan over the positions, [`Op::DecayMul`] or [`Op::DecaySolve`], and a
//! value moved along them, as a causal convolution reads it, need no cache
//! of every position. A step keeps the state of the scan, or the last rows
//! of the value, and both start from 0 at position 0. Such a state cannot go
//! back to an earlier position, so these models are [`Kv::recurrent`]. A
//! chunk of their prefill starts at the first token that was not read,
//! `from: i32[1]`, and no token is read twice. The tokens after `pos` fill
//! the chunk. They add 0 to the state of a scan and do not decay it. There
//! is no greedy or draw graph, which would run ahead of the host. A scan may
//! take `M` steps for each token, on an axis of `T * M` steps that a reshape
//! folds from the tokens and their steps. Then a row is `M` steps.
//!
//! A layer whose causal mask has a sliding window reads only its last keys,
//! so its cache keeps no others: position `p` is in slot `p % n` of `n`
//! slots, one for each key of the window, each token of a chunk and a few to
//! go back by (see [`BACK`]). The window comes from the mask itself: the
//! attention that sums the values asks for the last ones only, and the
//! request goes through its softmax, mask and scores to the keys. If it
//! meets an op that cannot give them, or if something else reads a cached
//! value whole, every cache holds all positions. So does one that would not
//! be shorter than the context. Once positions go around, the sums of such
//! an attention add the same values in another order, so its logits differ
//! from the forward graph's by their rounding.
//!
//! The graphs have the forward graph's params and the same cache states,
//! in the same order. Each value is computed by the same ops on the same
//! operands as in the forward graph, so with a GEMM whose sums do not
//! depend on the matrix sizes, such as the portable one, the logits are the
//! same bits. A cache in f16 holds half the bytes. Each cached value is
//! then rounded to f16 where it is written, and every read of it, at its
//! own position too, gets the rounded value, so the logits differ from
//! the forward graph's within that rounding.
//!
//! A value may come from the cache only if no position reads a later one.
//! An analysis checks this on the forward graph: it follows the row and
//! position axes of `idx` through every op, and lets a sum run over
//! positions only as the keys of an attention whose scores are causally
//! masked before their softmax. The softmax may take more columns after the
//! masked scores, such as an attention sink, if a slice drops them again. A
//! graph that does anything else gets no [`Kv`] and sampling runs the whole
//! forward graph instead.

use crate::LOGITS;
use crate::rows::Replies;
use crate::{grams, pictures};
use frugl_ir::{
    BinaryOp, DType, Graph, Init, Leaf, NodeId, Op, Origin, Persistent, ReduceOp, TensorType,
    UnaryOp,
};
use std::collections::HashMap;

/// The prefill and step graphs of a forward graph.
#[derive(Clone, Debug)]
pub struct Kv {
    pub prefill: Graph,
    pub step: Graph,
    /// The step graph that feeds itself, if it can be made (see
    /// [`greedy`]).
    pub greedy: Option<Graph>,
    /// The step graph that feeds itself and draws its tokens at a
    /// temperature above 0, if it can be made (see [`draw`]).
    pub draw: Option<Graph>,
    /// As `draw`, for draws with `top_p` or `min_p` but no `top_k`.
    pub sorted: Option<Graph>,
    /// The prefill that reads [`SHORT`] tokens at once, if `prefill` reads
    /// at least twice as many.
    pub short: Option<Graph>,
    /// The tokens that `prefill` reads at once, its `W`.
    pub chunk: usize,
    /// Whether a state holds a sum over the tokens read so far. Then each
    /// call must read the token after those read before, or start again at
    /// position 0.
    pub recurrent: bool,
    /// Whether the cache holds only the last positions of some values, those
    /// that every attention over them reads through a sliding window. Then
    /// it can go back at most [`BACK`] tokens, or to position 0.
    pub window: bool,
}

/// A state that holds a value at every position, or at the last ones: how
/// its bytes lie.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Cache {
    /// The name of the state in the graphs.
    pub name: String,
    /// The blocks of positions that follow each other, such as one for
    /// each head.
    pub blocks: usize,
    /// The positions of a block: the context, or the slots of a window.
    pub positions: usize,
    /// The bytes of the values at one position of a block.
    pub bytes: usize,
    /// Whether it holds only the last positions, in slots that they take in
    /// turn (see [`Kv::window`]).
    pub window: bool,
}

impl Cache {
    /// How many of the `positions` of a block a copy of the first `n` tokens
    /// needs, after the model read `top`.
    pub fn held(&self, n: usize, top: usize) -> usize {
        let n = if self.window { top } else { n };
        n.min(self.positions)
    }
}

/// The tokens that the short prefill reads at once: one tile of rows of
/// the Metal backend's GEMM.
pub const SHORT: usize = 64;

/// What the names of the states of a [`Kv::recurrent`] model start with
/// that hold no value for every position.
pub const RECURRENT: &str = "recurrent";

/// What the names of the states start with that hold the last positions of
/// a value that attention reads through a sliding window.
pub const WINDOW: &str = "window";

/// How many tokens a cache with [`WINDOW`] states can go back without
/// reading earlier ones again.
pub const BACK: usize = 64;

/// The largest context whose cache keeps only the last positions of a
/// value: up to here the slot of a position is exact in f32.
const FAR: usize = 1 << 20;

/// Whether [`crate::Predict::save`] copies the state `name`: one that does
/// not hold a value of every position, so that a cache cannot go back in it.
pub(crate) fn saved(name: &str) -> bool {
    name.starts_with(RECURRENT) || name.starts_with(WINDOW)
}

/// The state of the greedy and draw graphs that holds how many of the
/// first tokens they pick from.
pub const CLASSES: &str = "kv_classes";
/// The state of the greedy and draw graphs that holds the token they
/// picked at each position.
pub const PICKED: &str = "kv_picked";
/// The state of the draw graph that holds the temperature, `top_k`,
/// `top_p` and `min_p` it draws with.
pub const DRAW: &str = "kv_draw";
/// The state of the sorted draw graph that holds what [`DRAW`] holds.
pub const SORTED: &str = "kv_sorted";
/// The state of the draw graph that holds the draw, a value in `[0, 1)`,
/// of the token that it draws at each position.
pub const UNIFORM: &str = "kv_uniform";

/// The attention scores of one head that a prefill computes at once, a
/// chunk by the context: 16 MiB in f32.
pub const SCORES: usize = 1 << 22;

/// The tokens a prefill reads at once with a context of `t`: as many as
/// keep one head's scores within [`SCORES`], at least 256, and at most
/// `t`. Each chunk reads the weights again, so longer chunks are faster,
/// and a context of up to 2048 is read in one.
pub fn prefill_chunk(t: usize) -> usize {
    (SCORES / t.max(1)).max(256).min(t)
}

impl Kv {
    /// Derives the graphs from `fwd`, whose node `logits` holds the
    /// `[B, T, V]` logits of its input `idx: i32[B, T]`, with a prefill
    /// that reads `chunk` tokens at once, or `T` if that is less, and the
    /// cache stored as `cache`: f32 or f16.
    pub fn new(fwd: &Graph, logits: NodeId, chunk: usize, cache: DType) -> Result<Kv, String> {
        if !matches!(cache, DType::F32 | DType::F16) {
            return Err(format!("a KV cache in {cache} is not supported"));
        }
        let why = |(n, e): (NodeId, String)| format!("{n} ({}) {e}", fwd.node(n).op.name());
        let axes = axes(fwd, logits).map_err(why)?;
        if let Some(n) = axes.iter().position(|a| a.contains(&Ax::Folded)) {
            return Err(why((
                NodeId(n as u32),
                "merges a row and a position axis".into(),
            )));
        }
        if !axes[logits.index()].contains(&Ax::Pos) {
            return Err(why((logits, NOT_ONE_ROW.into())));
        }
        let t = crate::sample::context(fwd)[1];
        // Beside the window a cache of the last positions has slots for a
        // chunk, whose first query reads the window before it, for going
        // back and for the steps that a GPU runs ahead of the host.
        let spare = chunk.clamp(1, t) + BACK + crate::native::AHEAD;
        let build = |mode, step, spare| build(fwd, &axes, logits, mode, step, spare, cache);
        let last = (t <= FAR).then(|| build(Mode::Step, None, Some(spare)).ok());
        // A value that is also read whole, or through another window, is
        // cached once.
        let last = (last.flatten()).filter(|step| {
            let node = |h: &Held| match h {
                Held::Cache(p) => Some(p.0),
                _ => None,
            };
            let cached: Vec<NodeId> = step.1.iter().filter_map(node).collect();
            (cached.iter().enumerate()).all(|(i, n)| !cached[..i].contains(n))
        });
        let (step, spare) = match last {
            Some(step) => (step, Some(spare)),
            None => (build(Mode::Step, None, None)?, None),
        };
        let build = |mode| build(mode, Some(&step), spare);
        let recurrent = step.1.iter().any(|h| !matches!(h, Held::Cache(_)));
        let window = (step.0.states.iter()).any(|s| s.name.starts_with(WINDOW));
        let prefill = build(Mode::Prefill(chunk))?;
        let chunk = prefill.0.inputs[0].ty.shape[1];
        let short = match chunk >= 2 * SHORT {
            true => Some(build(Mode::Prefill(SHORT))?.0),
            false => None,
        };
        Ok(Kv {
            prefill: prefill.0,
            greedy: match recurrent {
                true => None,
                false => greedy(&step.0, t).ok(),
            },
            draw: match recurrent {
                true => None,
                false => draw(&step.0, t, false).ok(),
            },
            sorted: match recurrent {
                true => None,
                false => draw(&step.0, t, true).ok(),
            },
            short,
            step: step.0,
            chunk,
            recurrent,
            window,
        })
    }

    /// The states of the graphs of one row that hold a value at every
    /// position, or at the last ones: those that a step writes at its
    /// position or its slot.
    pub fn caches(&self) -> Vec<Cache> {
        let cache = |u: &frugl_ir::Update| {
            let (Persistent::State(s), Op::PutAlongAxis { axis }) =
                (u.target, &self.step.node(u.value).op)
            else {
                return None;
            };
            let state = &self.step.states[s as usize];
            let (before, after) = state.ty.shape.split_at(*axis);
            Some(Cache {
                name: state.name.clone(),
                window: state.name.starts_with(WINDOW),
                blocks: before.iter().product(),
                positions: after[0],
                bytes: after[1..].iter().product::<usize>() * state.ty.dtype.size(),
            })
        };
        self.step.updates.iter().filter_map(cache).collect()
    }

    /// Whether a cache of which [`Kv::window`] holds, and that has read `top`
    /// tokens, can go back to the first `n`.
    pub fn goes_back(top: usize, n: usize) -> bool {
        top <= n + BACK
    }

    /// The calls of a prefill of `w` tokens that read the tokens from
    /// position `from` to `n`, after a cache that holds the first `from`:
    /// the tokens that each call reads at once, the first position it reads
    /// from and its `pos`, the last token's position. The last call gives the
    /// logits after them all and may read some cached tokens again.
    ///
    /// A model may also have a prefill of `short` tokens. Chunks of `w` come
    /// first. The short prefill reads the rest if its calls read at most
    /// half of `w` tokens in all. Past that, one more chunk of `w` is as
    /// fast: with SmolLM2-135M on the Metal GPU of an M4, a call that reads
    /// 64 tokens took half as long as one that reads 256, since few tiles
    /// of a GEMM keep less of the GPU busy.
    ///
    /// A recurrent model with a context of `recurrent` tokens reads no token
    /// twice, so each call starts where the one before it ended. Where a
    /// chunk would go past the context, the short prefill reads on, and then
    /// the step, which reads 1 token.
    pub fn reads(
        w: usize,
        short: Option<usize>,
        recurrent: Option<usize>,
        from: usize,
        n: usize,
    ) -> Vec<(usize, usize, usize)> {
        let mut calls = Vec::new();
        let mut at = from;
        while at < n {
            let fits = |w: usize| recurrent.is_none_or(|t| at + w <= t);
            let width = match short {
                Some(s) if (n - at).div_ceil(s) * s * 2 <= w || !fits(w) => s,
                _ => w,
            };
            let width = if fits(width) { width } else { 1 };
            let pos = (at + width).min(n) - 1;
            let start = match recurrent {
                Some(_) => at,
                None => (pos + 1).saturating_sub(width),
            };
            calls.push((width, start, pos));
            at = pos + 1;
        }
        calls
    }

    /// The graphs on `rows` independent rows at once, each with its own
    /// cache and its own position (see [`crate::rows`]): `idx` is
    /// `i32[rows, 1, n]`, `pos` is `i32[rows, 1]`, each state has the rows
    /// as its first axis and so do the logits. Each row's values are those
    /// that the graphs of one row compute. There is no greedy graph and no
    /// draw graph on rows. Fails for a recurrent model, since rows whose
    /// prompts have different lengths read some tokens twice.
    ///
    /// With several replies to each prompt, the prefills have a row of
    /// `idx`, `pos` and the logits for each prompt, and fill the caches of
    /// all of its replies.
    pub fn rows(&self, rows: impl Into<Replies>) -> Result<Kv, String> {
        let r: Replies = rows.into();
        if self.recurrent {
            return Err("its recurrent state takes one row for now".into());
        }
        if pictures::channels(&self.step).is_some() {
            return Err("it reads pictures, which take one row for now".into());
        }
        if grams::reads(&self.step) {
            return Err("it reads n-gram embeddings, which take one row for now".into());
        }
        Ok(Kv {
            prefill: crate::rows::rows(&self.prefill, r.prompts, r.each)?,
            step: crate::rows::rows(&self.step, r.rows(), 1)?,
            greedy: None,
            draw: None,
            sorted: None,
            short: (self.short.as_ref())
                .map(|g| crate::rows::rows(g, r.prompts, r.each))
                .transpose()?,
            chunk: self.chunk,
            recurrent: false,
            window: self.window,
        })
    }
}

/// The step graph `step` of a model with a context of `t` tokens, made to
/// feed itself and to pick the first of the largest logits among the
/// first [`CLASSES`] tokens, an `i32[1]` state, or token 0 if none of them
/// equals the maximum, as when all are NaN. That is the token that
/// sampling at temperature 0 takes from the same logits (see [`feeding`]).
fn greedy(step: &Graph, t: usize) -> Result<Graph, String> {
    feeding(step, t, |g, logits, _| {
        let classes = g.add_state(CLASSES, TensorType::new(DType::I32, [1]), Init::Zeros, None);
        let n = push(g, Op::State(classes), &[], None)?;
        first_largest(g, logits, n)
    })
}

/// The step graph `step` of a model with a context of `t` tokens, made to
/// feed itself and to draw its token as sampling at a temperature above 0
/// does (see [`crate::draw`] and [`feeding`]). It draws from the first
/// [`CLASSES`] tokens, an `i32[1]` state, with the draw at its position
/// in the state [`UNIFORM`], an `f32[t]`, and the temperature, `top_k`,
/// `top_p` and `min_p` in the state [`DRAW`], an `f32[4]`. With `sorted`
/// it draws as [`crate::draw::sorted`] does and the state is [`SORTED`].
fn draw(step: &Graph, t: usize, sorted: bool) -> Result<Graph, String> {
    feeding(step, t, |g, logits, pos| {
        let mut state = |name: &str, ty: TensorType| {
            let s = g.add_state(name, ty, Init::Zeros, None);
            push(g, Op::State(s), &[], None)
        };
        let classes = state(CLASSES, TensorType::new(DType::I32, [1]))?;
        let name = if sorted { SORTED } else { DRAW };
        let draw = state(name, TensorType::new(DType::F32, [4]))?;
        let uniform = state(UNIFORM, TensorType::new(DType::F32, [t]))?;
        let u = push(g, Op::Gather { axis: 0 }, &[uniform, pos], None)?;
        Ok(match sorted {
            true => crate::draw::sorted(g, logits, classes, draw, u),
            false => crate::draw::drawn(g, logits, classes, draw, u),
        })
    })
}

/// The step graph `step` of a model with a context of `t` tokens, made to
/// feed itself. Its inputs `idx` and `pos` are states of the same names
/// and types, after the cache states. Each step also
///
/// - picks a token, an `i32[1]`, that `pick` adds to the graph from the
///   logits and the position, with the states it reads,
/// - writes the token into `idx` and `pos + 1` into `pos`, so the next
///   step reads the token at the next position,
/// - writes the token into slot `pos` of the state [`PICKED`], an
///   `i32[t]`, where a caller finds it even after later steps ran.
///
/// The logits stay an output. Fails for logits that are not f32 or too
/// many to number exactly in f32 and for a step that reads pictures or
/// n-gram embeddings, which the host fills.
fn feeding(
    step: &Graph,
    t: usize,
    pick: impl FnOnce(&mut Graph, NodeId, NodeId) -> Result<NodeId, String>,
) -> Result<Graph, String> {
    let mut g = step.clone();
    let logits = g.output(LOGITS).ok_or("no logits")?;
    let v = g.ty(logits).elems();
    if g.ty(logits).dtype != DType::F32 || v > 1 << 24 {
        return Err("the logits are not f32 or too many".into());
    }
    if pictures::channels(&g).is_some() {
        return Err("it reads pictures".into());
    }
    if grams::reads(&g) {
        return Err("it reads n-gram embeddings".into());
    }
    let inputs = std::mem::take(&mut g.inputs);
    let states: Vec<u32> = (inputs.iter())
        .map(|i| g.add_state(&i.name, i.ty.clone(), Init::Zeros, None))
        .collect();
    let mut leaf = vec![None; inputs.len()];
    for (k, n) in g.nodes.iter_mut().enumerate() {
        if let Op::Input(i) = n.op {
            n.op = Op::State(states[i as usize]);
            leaf[i as usize] = Some(NodeId(k as u32));
        }
    }
    let at = |name: &str| inputs.iter().position(|i| i.name == name);
    let f32_ = |n: usize| Some(TensorType::new(DType::F32, [n]));
    let i32_ = |n: usize| Some(TensorType::new(DType::I32, [n]));
    let (Some(idx), Some(pos)) = (at("idx"), at("pos")) else {
        return Err("no `idx` and `pos`".into());
    };
    let pos_node = leaf[pos].ok_or("`pos` is not read")?;
    let token = pick(&mut g, logits, pos_node)?;
    let picked = g.add_state(PICKED, TensorType::new(DType::I32, [t]), Init::Zeros, None);

    let fed = push(&mut g, Op::Reshape, &[token], Some(inputs[idx].ty.clone()))?;
    g.add_update(Persistent::State(states[idx]), fed);
    // Arithmetic is on floats, which hold a position exactly.
    let at = push(&mut g, Op::Cast, &[pos_node], f32_(1))?;
    let one = push(&mut g, Op::Const(1.0), &[], f32_(1))?;
    let after = push(&mut g, Op::Binary(BinaryOp::Add), &[at, one], None)?;
    let after = push(&mut g, Op::Cast, &[after], i32_(1))?;
    g.add_update(Persistent::State(states[pos]), after);
    let old = push(&mut g, Op::State(picked), &[], None)?;
    let new = push(
        &mut g,
        Op::PutAlongAxis { axis: 0 },
        &[old, pos_node, token],
        None,
    )?;
    g.add_update(Persistent::State(picked), new);
    g.validate().map_err(|e| {
        let e: Vec<String> = e.iter().map(|e| e.to_string()).collect();
        e.join("; ")
    })?;
    Ok(g)
}

fn push(g: &mut Graph, op: Op, args: &[NodeId], ty: Option<TensorType>) -> Result<NodeId, String> {
    g.push(op, args, ty, Origin::default())
}

/// Adds to `g` the index, an `i32[1]`, of the first of the largest values
/// among the first `classes` of the f32 values of node `logits`, where
/// node `classes` is an `i32[1]`. The largest is the maximum without the
/// NaNs. The index is 0 if no value equals it, as when all are NaN.
/// Sampling at temperature 0 takes the same index from the same values.
fn first_largest(g: &mut Graph, logits: NodeId, classes: NodeId) -> Result<NodeId, String> {
    let v = g.ty(logits).elems();
    let f32_ = |n: usize| Some(TensorType::new(DType::F32, [n]));
    let i32_ = |n: usize| Some(TensorType::new(DType::I32, [n]));
    let max = Op::Reduce {
        op: ReduceOp::Max,
        axes: vec![0],
        keep: true,
    };
    // The values to pick from, and -inf for the others.
    let x = push(g, Op::Reshape, &[logits], f32_(v))?;
    let i = push(g, Op::Iota { axis: 0 }, &[], i32_(v))?;
    let n = push(g, Op::Broadcast, &[classes], i32_(v))?;
    let inside = push(g, Op::Binary(BinaryOp::Lt), &[i, n], None)?;
    let low = push(g, Op::Const(f64::NEG_INFINITY), &[], f32_(v))?;
    let x = push(g, Op::Where, &[inside, x, low], None)?;
    let m = push(g, max.clone(), &[x], None)?;
    let m = push(g, Op::Broadcast, &[m], f32_(v))?;
    let hit = push(g, Op::Binary(BinaryOp::Eq), &[x, m], None)?;
    // `v - i` where value `i` is the largest and 0 elsewhere, so the
    // maximum is at the first of them.
    let i = push(g, Op::Iota { axis: 0 }, &[], f32_(v))?;
    let all = push(g, Op::Const(v as f64), &[], f32_(v))?;
    let rank = push(g, Op::Binary(BinaryOp::Sub), &[all, i], None)?;
    let zero = push(g, Op::Const(0.0), &[], f32_(v))?;
    let rank = push(g, Op::Where, &[inside, rank, zero], None)?;
    let rank = push(g, Op::Where, &[hit, rank, zero], None)?;
    let best = push(g, max, &[rank], None)?;
    let all = push(g, Op::Const(v as f64), &[], f32_(1))?;
    let zero = push(g, Op::Const(0.0), &[], f32_(1))?;
    let first = push(g, Op::Binary(BinaryOp::Sub), &[all, best], None)?;
    let none = push(g, Op::Binary(BinaryOp::Eq), &[best, zero], None)?;
    let first = push(g, Op::Where, &[none, zero, first], None)?;
    push(g, Op::Cast, &[first], i32_(1))
}

/// What an axis of a forward value stands for.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Ax {
    Free,
    /// The batch row.
    Row,
    /// The position of the token, as in `idx`.
    Pos,
    /// The positions but the last ones, which only the pad of a
    /// [`shifted`] value may read.
    Cut,
    /// Rows and positions in one axis, as `reshape(B * T, C)` gives them.
    Folded,
    /// Positions with the given number of steps of a scan for each, in one
    /// axis, as `reshape(.., T * M, ..)` gives them.
    Steps(usize),
    /// The position of a key that a query position reads.
    Key(Key),
}

/// What a key axis holds after the query's position.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Key {
    /// Values computed from later tokens.
    Raw,
    /// `-inf`, from a causal mask. If the mask has a sliding window, so do
    /// the keys before the last ones that it lets the query read.
    Masked(Option<usize>),
    /// Exact zeros, from a softmax of masked values.
    Zero(Option<usize>),
    /// The given number of keys, masked or zero, before columns that are no
    /// keys, such as the score of an attention sink.
    With(usize, Option<usize>, Rest),
}

/// What the keys after the query's position hold in [`Key::With`].
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Rest {
    Masked,
    Zero,
}

/// The nodes that the nodes `outs` depend on, and those nodes.
pub(crate) fn needed(g: &Graph, outs: impl IntoIterator<Item = NodeId>) -> Vec<bool> {
    let mut need = vec![false; g.nodes.len()];
    for out in outs {
        need[out.index()] = true;
    }
    for i in (0..g.nodes.len()).rev() {
        if need[i] {
            for a in &g.nodes[i].args {
                need[a.index()] = true;
            }
        }
    }
    need
}

/// The axis of `to` that holds the same index as axis `k` of `from` when a
/// row-major tensor of shape `from` is reshaped to `to`: one with the same
/// length and the same number of elements after it.
pub(crate) fn reshape_axis(from: &[usize], to: &[usize], k: usize) -> Option<usize> {
    let inner = |s: &[usize], k: usize| s[k + 1..].iter().product::<usize>();
    (0..to.len()).find(|&j| to[j] == from[k] && inner(to, j) == inner(from, k))
}

/// The axis `j` of `one` that holds axes `k` and `k + 1` of `two` when a
/// row-major tensor is reshaped from one shape to the other.
fn folded(two: &[usize], k: usize, one: &[usize]) -> Option<usize> {
    let inner = |s: &[usize], k: usize| s[k + 1..].iter().product::<usize>();
    let n = two.get(k + 1)? * two[k];
    (0..one.len()).find(|&j| one[j] == n && inner(one, j) == inner(two, k + 1))
}

/// The axis `k` of `two` that is, with the one after it, axis `j` of `one`.
fn unfolded(one: &[usize], j: usize, two: &[usize]) -> Option<usize> {
    (0..two.len()).find(|&k| folded(two, k, one) == Some(j))
}

/// Why a graph with [`Sel::Last`] fails. Then every position is cached.
const ONLY_CACHED: &str = "is read at the last positions but not cached";

const NOT_ONE_ROW: &str = "gives logits that are not one row per position";

/// After an elementwise op, masked or zero keys are just values.
fn raw(x: Ax) -> Ax {
    match x {
        Ax::Key(_) => Ax::Key(Key::Raw),
        x => x,
    }
}

fn join(x: Ax, y: Ax) -> Option<Ax> {
    match (x, y) {
        (Ax::Free, a) | (a, Ax::Free) => Some(raw(a)),
        (Ax::Key(_), Ax::Key(_)) => Some(Ax::Key(Key::Raw)),
        (a, b) => (a == b).then_some(a),
    }
}

/// The value that node `n` moves toward the end of one axis, that axis and
/// the number of places, if `n` is such a move: a pad that puts zeros
/// before a slice without the last elements.
fn shifted(g: &Graph, n: NodeId) -> Option<(NodeId, usize, usize)> {
    let node = g.node(n);
    let Op::Pad { start } = &node.op else {
        return None;
    };
    let slice = g.node(node.args[0]);
    let Op::Slice { start: from, .. } = &slice.op else {
        return None;
    };
    let x = slice.args[0];
    let axis = start.iter().position(|&s| s > 0)?;
    let moved = slice.ty.shape[axis] + start[axis] == node.ty.shape[axis];
    let only = (0..start.len()).all(|k| from[k] == 0 && (k == axis || start[k] == 0));
    (moved && only && *g.ty(x) == node.ty).then_some((x, axis, start[axis]))
}

/// Whether the input `name` holds values of each token, which the host
/// fills: those of pictures or of n-grams.
fn of_tokens(name: &str) -> bool {
    pictures::INPUTS.contains(&name) || name == grams::INPUT
}

/// The axes of every node that `logits` depends on. Fails at the first node
/// where a position may read a later one other than through a masked
/// attention, and says why.
fn axes(g: &Graph, logits: NodeId) -> Result<Vec<Vec<Ax>>, (NodeId, String)> {
    let need = needed(g, [logits]);
    let context = (g.inputs.iter().find(|i| i.name == "idx")).map(|i| i.ty.shape[1]);
    let mut ax: Vec<Vec<Ax>> = Vec::with_capacity(g.nodes.len());
    for (i, n) in g.nodes.iter().enumerate() {
        let rank = n.ty.rank();
        let free = vec![Ax::Free; rank];
        if !need[i] {
            ax.push(free);
            continue;
        }
        let a = |k: usize| &ax[n.args[k].index()];
        let fail = |what: &str| Err((NodeId(i as u32), what.to_string()));
        let mut out = match &n.op {
            Op::Input(k) => {
                let name = g.inputs[*k as usize].name.as_str();
                if !(name == "idx" && rank == 2 || of_tokens(name)) {
                    return fail("is not the token input `idx: i32[B, T]`");
                }
                let mut out = free;
                (out[0], out[1]) = (Ax::Row, Ax::Pos);
                out
            }
            Op::Param(_) | Op::Const(_) | Op::Iota { .. } => free,
            Op::Unary(_) | Op::Cast => a(0).iter().map(|&x| raw(x)).collect(),
            Op::Binary(_) | Op::Where => {
                let mut out = free;
                for k in 0..n.args.len() {
                    for (o, &x) in out.iter_mut().zip(a(k)) {
                        match join(*o, x) {
                            Some(j) => *o = j,
                            None => return fail("mixes rows, positions or keys"),
                        }
                    }
                }
                out
            }
            Op::Reshape => {
                let (from, to) = (&g.ty(n.args[0]).shape, &n.ty.shape);
                let mut out = free;
                for (k, &x) in a(0).iter().enumerate() {
                    if x == Ax::Free || x == Ax::Pos && k > 0 && out.contains(&Ax::Folded) {
                        continue;
                    }
                    if let Some(j) = reshape_axis(from, to, k) {
                        out[j] = x;
                    } else {
                        match (x, a(0).get(k + 1), folded(from, k, to)) {
                            (Ax::Row, Some(Ax::Pos), Some(j)) => out[j] = Ax::Folded,
                            (Ax::Pos, Some(Ax::Free), Some(j)) => out[j] = Ax::Steps(from[k + 1]),
                            _ => match (x, unfolded(from, k, to)) {
                                (Ax::Folded, Some(j)) if Some(to[j + 1]) == context => {
                                    (out[j], out[j + 1]) = (Ax::Row, Ax::Pos)
                                }
                                (Ax::Steps(m), Some(j)) if to[j + 1] == m => out[j] = Ax::Pos,
                                _ => return fail("merges or splits a row or position axis"),
                            },
                        }
                    }
                }
                out
            }
            Op::Permute(p) => p.iter().map(|&k| a(0)[k]).collect(),
            Op::Broadcast => {
                let from = &g.ty(n.args[0]).shape;
                let off = rank - from.len();
                let mut out = free;
                for (k, &x) in a(0).iter().enumerate() {
                    if from[k] == n.ty.shape[k + off] {
                        out[k + off] = x;
                    }
                }
                out
            }
            Op::Slice { start, end } => {
                let from = &g.ty(n.args[0]).shape;
                for (k, &x) in a(0).iter().enumerate() {
                    let keys = matches!(x, Ax::Key(Key::With(n, _, Rest::Zero)) if n == end[k]);
                    if x != Ax::Free && x != Ax::Pos && end[k] != from[k] && !keys
                        || x != Ax::Free && start[k] != 0
                    {
                        return fail("slices a row or position axis");
                    }
                }
                let cut = |(k, &x): (usize, &Ax)| match x {
                    Ax::Pos if end[k] != from[k] => Ax::Cut,
                    Ax::Key(Key::With(n, window, _)) if n == end[k] => Ax::Key(Key::Zero(window)),
                    x => x,
                };
                a(0).iter().enumerate().map(cut).collect()
            }
            Op::Pad { .. } if a(0).contains(&Ax::Cut) => match shifted(g, NodeId(i as u32)) {
                // The zeros in front are no part of a mask, whose keys are
                // `-inf`. They are fine for weights.
                Some((x, _, _)) => {
                    // They move a window along, so it is one no more.
                    let masked = |&x: &Ax| match x {
                        Ax::Key(Key::Masked(_)) => raw(x),
                        Ax::Key(Key::Zero(_)) => Ax::Key(Key::Zero(None)),
                        Ax::Key(Key::With(..)) => raw(x),
                        x => x,
                    };
                    ax[x.index()].iter().map(masked).collect()
                }
                None => return fail("reads later positions"),
            },
            // Zeros along other axes than those of rows, positions and keys.
            Op::Pad { start }
                if (a(0).iter().enumerate()).all(|(k, &x)| {
                    let same = g.ty(n.args[0]).shape[k] == n.ty.shape[k];
                    x == Ax::Free || start[k] == 0 && same
                }) =>
            {
                a(0).iter().map(|&x| raw(x)).collect()
            }
            Op::DecayMul { reverse: true } | Op::DecaySolve { reverse: true } => {
                return fail("reads later positions");
            }
            Op::DecayMul { .. } | Op::DecaySolve { .. } => {
                let mut out = free;
                for k in 0..4 {
                    // The log decay `g` has no last axis.
                    if k < 3 && a(k)[rank - 1] != Ax::Free {
                        return fail("sums over rows or positions");
                    }
                    for (o, &x) in out[..rank - 1].iter_mut().zip(a(k)) {
                        match join(*o, x) {
                            Some(j) => *o = j,
                            None => return fail("mixes rows, positions or keys"),
                        }
                    }
                }
                let time = out[rank - 2];
                if !matches!(time, Ax::Pos | Ax::Steps(_)) && out.iter().any(|&x| x != Ax::Free) {
                    return fail("scans something other than positions");
                }
                out
            }
            Op::Concat { axis } => {
                let mut out = free;
                let mut keys = None;
                for k in 0..n.args.len() {
                    match a(k)[*axis] {
                        Ax::Free => {}
                        Ax::Key(Key::Masked(window)) if k == 0 => {
                            let n = g.ty(n.args[0]).shape[*axis];
                            keys = Some(Ax::Key(Key::With(n, window, Rest::Masked)));
                        }
                        _ => return fail("joins along rows, positions or keys"),
                    }
                    for (o, &x) in out.iter_mut().zip(a(k)) {
                        match join(*o, x) {
                            Some(j) => *o = j,
                            None => return fail("mixes rows, positions or keys"),
                        }
                    }
                }
                if let Some(keys) = keys {
                    out[*axis] = keys;
                }
                out
            }
            Op::Reduce { axes, keep, .. } => {
                if axes.iter().any(|&k| a(0)[k] != Ax::Free) {
                    return fail("sums over rows or positions");
                }
                let kept = a(0).iter().enumerate();
                match keep {
                    true => kept
                        .map(|(k, &x)| if axes.contains(&k) { Ax::Free } else { x })
                        .collect(),
                    false => kept
                        .filter(|(k, _)| !axes.contains(k))
                        .map(|x| *x.1)
                        .collect(),
                }
            }
            Op::MatMul { ta, tb } => {
                let (ra, rb) = (g.ty(n.args[0]).rank(), g.ty(n.args[1]).rank());
                let (am, ak) = if *ta {
                    (ra - 1, ra - 2)
                } else {
                    (ra - 2, ra - 1)
                };
                let (bk, bn) = if *tb {
                    (rb - 1, rb - 2)
                } else {
                    (rb - 2, rb - 1)
                };
                let mut out = free;
                for (k, o) in out[..rank - 2].iter_mut().enumerate() {
                    let x = if ra > 2 { a(0)[k] } else { Ax::Free };
                    let y = if rb > 2 { a(1)[k] } else { Ax::Free };
                    match join(x, y) {
                        Some(j) => *o = j,
                        None => return fail("mixes rows, positions or keys"),
                    }
                }
                out[rank - 2] = raw(a(0)[am]);
                out[rank - 1] = match a(1)[bn] {
                    Ax::Free => Ax::Free,
                    Ax::Pos => Ax::Key(Key::Raw),
                    _ => return fail("has rows or keys as columns"),
                };
                match (a(0)[ak], a(1)[bk]) {
                    (Ax::Free, Ax::Free) | (Ax::Key(Key::Zero(_)), Ax::Pos) => {}
                    _ => return fail("sums over rows, positions or unmasked keys"),
                }
                out
            }
            Op::Gather { axis } => {
                if a(0)[*axis] != Ax::Free {
                    return fail("looks up rows or positions");
                }
                let mut out = a(0)[..*axis].to_vec();
                out.extend(a(1));
                out.extend(&a(0)[axis + 1..]);
                out
            }
            Op::Softmax => {
                let mut out: Vec<Ax> = a(0).iter().map(|&x| raw(x)).collect();
                out[rank - 1] = match a(0)[rank - 1] {
                    Ax::Free => Ax::Free,
                    Ax::Key(Key::Masked(window)) => Ax::Key(Key::Zero(window)),
                    Ax::Key(Key::With(n, window, Rest::Masked)) => {
                        Ax::Key(Key::With(n, window, Rest::Zero))
                    }
                    _ => return fail("normalizes over rows, positions or unmasked keys"),
                };
                out
            }
            Op::CausalMask { fill, window } => {
                let mut out: Vec<Ax> = a(0).iter().map(|&x| raw(x)).collect();
                match (a(0)[rank - 2], a(0)[rank - 1]) {
                    (Ax::Free, Ax::Free) => {}
                    (Ax::Pos, Ax::Key(_)) if *fill == f64::NEG_INFINITY => {
                        out[rank - 1] = Ax::Key(Key::Masked(*window))
                    }
                    _ => return fail("masks something other than query and key positions"),
                }
                out
            }
            _ => {
                if n.args
                    .iter()
                    .any(|x| ax[x.index()].iter().any(|&x| x != Ax::Free))
                {
                    return fail("is not supported on rows or positions");
                }
                free
            }
        };
        // An axis of length 1 has one row and one position.
        for (x, &d) in out.iter_mut().zip(&n.ty.shape) {
            if d == 1 {
                *x = Ax::Free;
            }
        }
        let places = |x: &&Ax| matches!(x, Ax::Pos | Ax::Folded | Ax::Steps(_));
        if out.iter().filter(places).count() > 1 {
            return fail("has two position axes");
        }
        ax.push(out);
    }
    let out = &ax[logits.index()];
    // A context of one token has no positions to tell apart.
    let places = out.contains(&Ax::Pos) || context == Some(1);
    if out.contains(&Ax::Key(Key::Raw)) || out.contains(&Ax::Cut) || !places {
        return Err((logits, NOT_ONE_ROW.into()));
    }
    Ok(ax)
}

/// Fails unless each place `[b, t]` of `logits: [B, T, V]` provably reads only
/// the tokens of `idx` in its row up to its own. Gives the first node that
/// [`axes`] cannot follow and why. An infinite value still gets through, see [`finite`].
pub(crate) fn causal(g: &Graph, logits: NodeId) -> Result<(), (NodeId, String)> {
    match axes(g, logits)?[logits.index()][..] {
        [Ax::Row | Ax::Free, Ax::Pos, Ax::Free] => Ok(()),
        [Ax::Row | Ax::Free, Ax::Free, Ax::Free] if g.ty(logits).shape[1] == 1 => Ok(()),
        _ => Err((logits, "mixes rows, positions and classes".into())),
    }
}

/// `g` with the values that its masked attention reads held to finite
/// numbers. A masked weight is 0 and 0 times infinity is NaN, so without
/// this a later place could show through a NaN. A finite value of at most
/// [`LARGEST`] keeps its bits. Fails unless [`causal`] holds for `logits`.
pub(crate) fn finite(g: &Graph, logits: NodeId) -> Result<Graph, String> {
    let ax = axes(g, logits).map_err(|(_, e)| e)?;
    with_args(g, |out, n, args| {
        if matches!(n.op, Op::MatMul { .. })
            && ax[n.args[0].index()]
                .iter()
                .any(|x| matches!(x, Ax::Key(Key::Zero(_))))
        {
            // `max` and `min` of a NaN and a number are the number.
            for (op, k) in [(BinaryOp::Max, -LARGEST), (BinaryOp::Min, LARGEST)] {
                let ty = Some(g.ty(n.args[1]).clone());
                let k = push(out, Op::Const(k), &[], ty)?;
                args[1] = push(out, Op::Binary(op), &[args[1], k], None)?;
            }
        }
        Ok(())
    })
}

/// `g` with logits beyond [`EXACT`] moved to 0 before each cross entropy. It
/// adds the largest logit to a log, which a logit such as 1e12 swallows.
pub(crate) fn exact(g: &Graph) -> Result<Graph, String> {
    with_args(g, |out, n, args| {
        if let Op::SoftmaxXent { classes } = n.op {
            args[0] = near_zero(out, args[0], classes)?;
        }
        Ok(())
    })
}

/// `g` with what `change` makes of the arguments of each node.
fn with_args(
    g: &Graph,
    mut change: impl FnMut(&mut Graph, &frugl_ir::Node, &mut [NodeId]) -> Result<(), String>,
) -> Result<Graph, String> {
    let mut out = Graph {
        nodes: Vec::with_capacity(g.nodes.len()),
        ..g.clone()
    };
    let mut at: Vec<NodeId> = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let mut args: Vec<NodeId> = n.args.iter().map(|a| at[a.index()]).collect();
        change(&mut out, n, &mut args)?;
        at.push(NodeId(out.nodes.len() as u32));
        out.nodes.push(frugl_ir::Node { args, ..n.clone() });
    }
    for o in &mut out.outputs {
        o.node = at[o.node.index()];
    }
    Ok(out)
}

/// `x` less the largest of the first `classes` values of each row of its last
/// axis, where one of them is beyond [`EXACT`]. The loss reads no others.
fn near_zero(g: &mut Graph, x: NodeId, classes: usize) -> Result<NodeId, String> {
    let max = || Op::Reduce {
        op: ReduceOp::Max,
        axes: vec![g.ty(x).rank() - 1],
        keep: true,
    };
    let (of_x, of_size) = (max(), max());
    let ty = g.ty(x).clone();
    let mut end = ty.shape.clone();
    *end.last_mut().unwrap() = classes;
    let start = vec![0; end.len()];
    let read = push(g, Op::Slice { start, end }, &[x], None)?;
    let size = push(g, Op::Unary(UnaryOp::Abs), &[read], None)?;
    let size = push(g, of_size, &[size], None)?;
    let row = Some(g.ty(size).clone());
    let exact = push(g, Op::Const(EXACT), &[], row.clone())?;
    let zero = push(g, Op::Const(0.0), &[], row)?;
    let large = push(g, Op::Binary(BinaryOp::Gt), &[size, exact], None)?;
    let most = push(g, of_x, &[read], None)?;
    let by = push(g, Op::Where, &[large, most, zero], None)?;
    let by = push(g, Op::Broadcast, &[by], Some(ty))?;
    push(g, Op::Binary(BinaryOp::Sub), &[x, by], None)
}

/// The largest logit that the cross entropy adds to a log with an error below
/// 0.0001.
const EXACT: f64 = 1024.0;

/// The largest value that [`finite`] keeps. bf16 holds it too.
const LARGEST: f64 = 1e38;

/// Which part of an axis a derived graph computes.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum Sel {
    All,
    /// The index given.
    At(usize),
    /// The index `pos`.
    Pos,
    /// The `W` indices of the prefill's chunk.
    Chunk,
    /// The given number of steps of a scan for each token that the graph
    /// reads: that at `pos` in a step and the chunk's in a prefill.
    Steps(usize),
    /// The last positions, in a cache of the given number of slots, where
    /// position `p` is in slot `p % slots` (see [`Lazy::Slots`]).
    Last(usize),
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Mode {
    /// A prefill that reads the given number of tokens at once, or `T`.
    Prefill(usize),
    Step,
}

/// A node of the forward graph and the part of it that is computed.
type Part = (NodeId, Vec<Sel>);

/// The args `b`, `x` and `g` of a scan and the part of it that is computed.
type Scan = ([NodeId; 3], Vec<Sel>);

/// What a state of the step holds, by the part that the step computes of it.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Held {
    /// A value at every position.
    Cache(Part),
    /// The `[K, V]` state of a scan.
    Scan(Scan),
    /// The last rows of a [`shifted`] value along the axis given.
    Tail(usize, Part),
}

impl Held {
    /// The forward nodes whose rows make the state.
    fn nodes(&self) -> &[NodeId] {
        match self {
            Held::Cache(p) | Held::Tail(_, p) => std::slice::from_ref(&p.0),
            Held::Scan((args, _)) => args,
        }
    }
}

/// A scan of a prefill: what a [`Op::DecayMul`] that reads the same state
/// needs of it.
#[derive(Copy, Clone)]
struct Chunk {
    /// The state before the chunk.
    old: NodeId,
    /// How much of `old` is left at each row, `[.., W, 1]`.
    left: NodeId,
    /// The args `b` and `g`, which are 0 after `pos`.
    b: NodeId,
    g: NodeId,
}

struct Build<'a> {
    g: &'a Graph,
    axes: &'a [Vec<Ax>],
    mode: Mode,
    out: Graph,
    memo: HashMap<Part, NodeId>,
    /// What each state holds.
    held: Vec<Held>,
    idx: NodeId,
    pos: NodeId,
    /// The position of the first token of the chunk of a recurrent model.
    from: Option<NodeId>,
    /// The input of this graph for each input [`of_tokens`] that the
    /// forward graph reads, by its number there.
    values: HashMap<u32, NodeId>,
    /// The tokens `idx` holds, `W`: 1 for a step.
    width: usize,
    /// The forward graph's `T`.
    context: usize,
    /// The slots that a cache of the last positions has beside the window,
    /// or `None` to cache every position.
    spare: Option<usize>,
    /// The dtype that the cache stores its f32 values in.
    cache: DType,
    /// The states of each scan of a step after each row that it reads.
    scans: HashMap<Scan, Vec<NodeId>>,
    /// The scans of a prefill.
    chunks: HashMap<Scan, Chunk>,
    /// The rows that a step or a prefill reads of each [`shifted`] value:
    /// those its state holds and then those it computes.
    tails: HashMap<(usize, Part), NodeId>,
    /// Nodes of a prefill that it makes when it first needs them.
    lazy: HashMap<Lazy, NodeId>,
    /// The forward nodes that a prefill computes on its chunk for the
    /// states: the values these hold and what they depend on.
    chunked: Vec<bool>,
}

/// The nodes of a prefill or a step that depend on `pos` alone.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum Lazy {
    /// `f32[1]`: `pos`.
    Pos,
    /// `f32[1]`: the position of the chunk's first token.
    Start,
    /// `i32[1]`: the index of `pos` in the chunk.
    Offset,
    /// `i32[W]`: the positions of the chunk.
    Positions,
    /// `i32[1]`: the slot of `pos` in a cache of the given number of slots.
    Slot(usize),
    /// `i32[W]`: the slots of the chunk in such a cache.
    Slots(usize),
    /// `i32[n]`: `0..n`, each key's position in a cache of every position.
    Keys(usize),
    /// `i32[slots]`: the position in each slot of a cache of the last ones,
    /// the last at `pos`. It is below 0 in a slot that is not filled.
    Held(usize),
    /// `bool[W, n]`: whether each query of the chunk sees each of `n` keys,
    /// the causal mask that every layer and head of the chunk shares, or
    /// that of a sliding window of the given keys. With `true` the keys are
    /// those of [`Lazy::Held`].
    Keep(usize, bool, Option<usize>),
    /// `bool[W]`: whether each token of the chunk is at most at `pos`.
    Given,
    /// `i32[1]`: `pos` less the given keys of a sliding window, the last
    /// key it leaves out.
    Since(usize),
}

/// Builds the graph of `mode` with a cache stored as `cache`. A prefill
/// graph writes the states of the step graph `step`.
fn build(
    g: &Graph,
    axes: &[Vec<Ax>],
    logits: NodeId,
    mode: Mode,
    step: Option<&(Graph, Vec<Held>)>,
    spare: Option<usize>,
    cache: DType,
) -> Result<(Graph, Vec<Held>), String> {
    let held = step.map_or(&[][..], |s| &s.1);
    let mut out = Graph {
        params: g.params.clone(),
        states: step.map_or(Vec::new(), |s| s.0.states.clone()),
        ..Graph::default()
    };
    let Some(Leaf::Input(i)) = g.lookup("idx") else {
        return Err("the forward graph has no input `idx`".into());
    };
    let t = g.inputs[i as usize].ty.shape[1];
    let width = match mode {
        Mode::Step => 1,
        Mode::Prefill(chunk) => chunk.clamp(1, t),
    };
    let i32_ = |shape: &[usize]| TensorType::new(DType::I32, shape);
    let idx = out.add_input("idx", i32_(&[1, width]));
    let pos = out.add_input("pos", i32_(&[1]));
    let idx = out.push(Op::Input(idx), &[], None, Origin::default())?;
    let pos = out.push(Op::Input(pos), &[], None, Origin::default())?;
    let from = match held.iter().all(|h| matches!(h, Held::Cache(_))) {
        true => None,
        false => {
            let from = out.add_input("from", i32_(&[1]));
            Some(out.push(Op::Input(from), &[], None, Origin::default())?)
        }
    };
    let mut values = HashMap::new();
    for (k, i) in g.inputs.iter().enumerate() {
        if of_tokens(&i.name) {
            let ty = i.ty.with_shape([&[1, width], &i.ty.shape[2..]].concat());
            let input = out.add_input(&i.name, ty);
            let node = out.push(Op::Input(input), &[], None, Origin::default())?;
            values.insert(k as u32, node);
        }
    }
    let scans = (0..g.nodes.len()).map(|n| NodeId(n as u32)).filter(|&n| {
        matches!(g.node(n).op, Op::DecayMul { .. } | Op::DecaySolve { .. })
            || shifted(g, n).is_some()
            // And so does what reads a scan of several steps.
            || g.node(n).args.iter().any(|a| {
                axes[a.index()].iter().any(|x| matches!(x, Ax::Steps(_)))
            })
    });
    let mut b = Build {
        g,
        axes,
        mode,
        out,
        memo: HashMap::new(),
        held: held.to_vec(),
        idx,
        pos,
        from,
        values,
        width,
        context: t,
        spare,
        cache,
        scans: HashMap::new(),
        chunks: HashMap::new(),
        tails: HashMap::new(),
        lazy: HashMap::new(),
        chunked: match mode {
            Mode::Prefill(_) => {
                let held = held.iter().flat_map(|h| h.nodes().iter().copied());
                // The prefill computes a scan and a shift on its chunk too.
                needed(g, held.chain(scans.filter(|_| from.is_some())))
            }
            Mode::Step => vec![false; g.nodes.len()],
        },
    };
    let sel = axes[logits.index()]
        .iter()
        .map(|x| match x {
            Ax::Row => Sel::At(0),
            Ax::Pos => Sel::Pos,
            _ => Sel::All,
        })
        .collect();
    let l = b.emit(logits, sel)?;
    b.out.add_output(LOGITS, l);
    if b.out.updates.len() != b.out.states.len() {
        return Err("internal error: the prefill graph does not fill the cache".into());
    }
    b.out.validate().map_err(|e| {
        let e: Vec<String> = e.iter().map(|e| e.to_string()).collect();
        format!("internal error: bad {mode:?} graph: {}", e.join("; "))
    })?;
    Ok((b.out, b.held))
}

/// `ty` with the selected axes of length 1, or `width` for a chunk.
fn restrict(ty: &TensorType, sel: &[Sel], width: usize) -> TensorType {
    let shape: Vec<usize> = ty
        .shape
        .iter()
        .zip(sel)
        .map(|(&d, s)| match s {
            Sel::All => d,
            Sel::Chunk => width,
            Sel::Steps(m) => m * width,
            Sel::Last(slots) => *slots,
            _ => 1,
        })
        .collect();
    ty.with_shape(shape)
}

impl Build<'_> {
    fn push(
        &mut self,
        op: Op,
        args: &[NodeId],
        ty: Option<TensorType>,
        o: &Origin,
    ) -> Result<NodeId, String> {
        self.out.push(op, args, ty, o.clone())
    }

    /// The part `sel` of forward node `n`.
    fn emit(&mut self, n: NodeId, mut sel: Vec<Sel>) -> Result<NodeId, String> {
        let ty = self.g.ty(n);
        for (s, &d) in sel.iter_mut().zip(&ty.shape) {
            if d == 1 {
                *s = Sel::All;
            }
        }
        let key = (n, sel);
        if let Some(&v) = self.memo.get(&key) {
            return Ok(v);
        }
        let sel = &key.1;
        let pos_axis = (0..sel.len()).find(|&k| {
            self.axes[n.index()][k] == Ax::Pos && matches!(sel[k], Sel::All | Sel::Last(_))
        });
        // A broadcast of a cached value is computed from the cache, so
        // the cache holds the keys and values of grouped-query attention
        // once for each key/value head, not once for each query head.
        let expands = matches!(self.g.node(n).op, Op::Broadcast);
        // A prefill takes a value at `pos` that it computes on its chunk
        // anyway from there, instead of computing it again.
        let in_chunk = (0..sel.len()).find(|&k| sel[k] == Sel::Pos && self.chunked[n.index()]);
        let v = match (pos_axis, in_chunk) {
            (Some(k), _) if !expands => self.cached(n, sel, k)?,
            (_, Some(k)) => {
                let mut chunk = sel.to_vec();
                chunk[k] = Sel::Chunk;
                let x = self.emit(n, chunk)?;
                let at = self.lazy(Lazy::Offset)?;
                let o = self.g.node(n).origin.clone();
                self.push(Op::Gather { axis: k }, &[x, at], None, &o)?
            }
            _ => self.compute(n, sel)?,
        };
        self.memo.insert(key, v);
        Ok(v)
    }

    /// Forward node `n` at every position from the cache, or at the last
    /// ones, with position `pos`, or the prefill's chunk, computed now and
    /// written into it. `k` is the position axis. A cache in f16 is read as f32.
    fn cached(&mut self, n: NodeId, sel: &[Sel], k: usize) -> Result<NodeId, String> {
        let o = self.g.node(n).origin.clone();
        let stored = restrict(self.g.ty(n), sel, self.width).with_dtype(self.cache);
        let (name, slots) = match sel[k] {
            Sel::Last(slots) => (WINDOW, Some(slots)),
            _ => ("kv", None),
        };
        let s = self.state(name, Held::Cache((n, sel.to_vec())), stored)?;
        let mut row = sel.to_vec();
        row[k] = self.new_rows();
        let row = self.emit(n, row)?;
        let ity = self.out.ty(row).with_dtype(DType::I32);
        let at = match self.mode {
            Mode::Step => match slots {
                Some(slots) => self.lazy(Lazy::Slot(slots))?,
                None => self.pos,
            },
            Mode::Prefill(_) => {
                let at = self.lazy(slots.map_or(Lazy::Positions, Lazy::Slots))?;
                let mut shape = vec![1; ity.rank()];
                shape[k] = self.width;
                self.push(Op::Reshape, &[at], Some(ity.with_shape(shape)), &o)?
            }
        };
        // Only the rows of the new positions are written, in place.
        let at = self.push(Op::Broadcast, &[at], Some(ity), &o)?;
        let old = self.push(Op::State(s), &[], None, &o)?;
        let new = self.push(Op::PutAlongAxis { axis: k }, &[old, at, row], None, &o)?;
        self.out.add_update(Persistent::State(s), new);
        self.widened(new, &o)
    }

    /// The state that holds `what`, of type `ty`. A step adds it, with
    /// `name` and its number as the name, and a prefill finds it there.
    fn state(&mut self, name: &str, what: Held, ty: TensorType) -> Result<u32, String> {
        if self.mode == Mode::Step {
            let name = format!("{name}{}", self.held.len());
            self.held.push(what);
            return Ok(self.out.add_state(&name, ty, Init::Zeros, None));
        }
        let at = self.held.iter().position(|h| *h == what);
        at.map(|s| s as u32).ok_or_else(|| {
            format!(
                "internal error: the prefill reads {what:?}, which the step graph does not keep"
            )
        })
    }

    /// The node `x` of the cache's dtype as f32.
    fn widened(&mut self, x: NodeId, o: &Origin) -> Result<NodeId, String> {
        match self.cache {
            DType::F32 => Ok(x),
            _ => {
                let ty = self.out.ty(x).with_dtype(DType::F32);
                self.push(Op::Cast, &[x], Some(ty), o)
            }
        }
    }

    /// The node `what` of a prefill or a step, made the first time it is
    /// needed. Positions are added and clamped in f32, which holds them
    /// exactly, since the IR has no integer arithmetic.
    fn lazy(&mut self, what: Lazy) -> Result<NodeId, String> {
        if let Some(&v) = self.lazy.get(&what) {
            return Ok(v);
        }
        let o = &Origin::default();
        let (w, pos) = (self.width, self.pos);
        let ty = |d, n: usize| TensorType::new(d, [n]);
        let num = |b: &mut Self, v: usize, n: usize| {
            b.push(Op::Const(v as f64), &[], Some(ty(DType::F32, n)), o)
        };
        let bin = |b: &mut Self, op, x, y| b.push(Op::Binary(op), &[x, y], None, o);
        let int = |b: &mut Self, x, n| b.push(Op::Cast, &[x], Some(ty(DType::I32, n)), o);
        // The positions `0..n` after the chunk's start, in f32.
        let from_start = |b: &mut Self, n: usize| {
            let iota = b.push(Op::Iota { axis: 0 }, &[], Some(ty(DType::F32, n)), o)?;
            let start = b.lazy(Lazy::Start)?;
            let start = b.push(Op::Broadcast, &[start], Some(ty(DType::F32, n)), o)?;
            Ok::<_, String>((iota, start))
        };
        let v = match what {
            Lazy::Pos => self.push(Op::Cast, &[pos], Some(ty(DType::F32, 1)), o)?,
            Lazy::Start if self.from.is_some() => {
                let from = self.from.expect("checked");
                self.push(Op::Cast, &[from], Some(ty(DType::F32, 1)), o)?
            }
            Lazy::Start => {
                let pos = self.lazy(Lazy::Pos)?;
                let back = num(self, w - 1, 1)?;
                let zero = num(self, 0, 1)?;
                let start = bin(self, BinaryOp::Sub, pos, back)?;
                bin(self, BinaryOp::Max, start, zero)?
            }
            Lazy::Offset => {
                let pos = self.lazy(Lazy::Pos)?;
                let start = self.lazy(Lazy::Start)?;
                let at = bin(self, BinaryOp::Sub, pos, start)?;
                int(self, at, 1)?
            }
            Lazy::Positions => {
                let (iota, start) = from_start(self, w)?;
                let at = bin(self, BinaryOp::Add, iota, start)?;
                int(self, at, w)?
            }
            Lazy::Slot(slots) => {
                let at = self.lazy(Lazy::Pos)?;
                let at = self.modulo(at, slots)?;
                int(self, at, 1)?
            }
            Lazy::Slots(slots) => {
                let (iota, start) = from_start(self, w)?;
                let at = bin(self, BinaryOp::Add, iota, start)?;
                let at = self.modulo(at, slots)?;
                int(self, at, w)?
            }
            Lazy::Keys(n) => self.push(Op::Iota { axis: 0 }, &[], Some(ty(DType::I32, n)), o)?,
            Lazy::Held(slots) => {
                // Slots up to that of `pos` hold positions of the same turn
                // around the cache, and the others those of the turn before.
                let at = self.lazy(Lazy::Pos)?;
                let slot = self.modulo(at, slots)?;
                let turn = bin(self, BinaryOp::Sub, at, slot)?;
                let fty = Some(ty(DType::F32, slots));
                let [turn, slot] =
                    [turn, slot].map(|x| self.push(Op::Broadcast, &[x], fty.clone(), o));
                let (turn, slot) = (turn?, slot?);
                let iota = self.push(Op::Iota { axis: 0 }, &[], fty, o)?;
                let this = bin(self, BinaryOp::Add, turn, iota)?;
                let n = num(self, slots, slots)?;
                let before = bin(self, BinaryOp::Sub, this, n)?;
                let filled = bin(self, BinaryOp::Le, iota, slot)?;
                let held = self.push(Op::Where, &[filled, this, before], None, o)?;
                int(self, held, slots)?
            }
            Lazy::Keep(n, last, window) => {
                let mask = TensorType::new(DType::I32, [w, n]);
                let keys = self.lazy(if last { Lazy::Held(n) } else { Lazy::Keys(n) })?;
                let keys = self.push(Op::Broadcast, &[keys], Some(mask.clone()), o)?;
                // Each query's row of the mask holds the query's `x`.
                let rows = |b: &mut Self, x| {
                    let column = TensorType::new(DType::I32, [w, 1]);
                    let x = b.push(Op::Reshape, &[x], Some(column), o)?;
                    b.push(Op::Broadcast, &[x], Some(mask.clone()), o)
                };
                let at = self.lazy(Lazy::Positions)?;
                let at = rows(self, at)?;
                let keep = bin(self, BinaryOp::Le, keys, at)?;
                match window {
                    None => keep,
                    Some(n) => {
                        // The window leaves out the keys `n` or more
                        // before the query. A query after `pos` takes the
                        // window of `pos`, so that its row keeps a key:
                        // no logit needs it, but a row of only fill would
                        // give NaN, and later layers multiply its values
                        // by 0.
                        let (iota, start) = from_start(self, w)?;
                        let at = bin(self, BinaryOp::Add, iota, start)?;
                        let pos = self.lazy(Lazy::Pos)?;
                        let pos = self.push(Op::Broadcast, &[pos], Some(ty(DType::F32, w)), o)?;
                        let at = bin(self, BinaryOp::Min, at, pos)?;
                        let n = num(self, n, w)?;
                        let since = bin(self, BinaryOp::Sub, at, n)?;
                        let since = int(self, since, w)?;
                        let since = rows(self, since)?;
                        let near = bin(self, BinaryOp::Lt, since, keys)?;
                        let no = Some(mask.with_dtype(DType::Bool));
                        let no = self.push(Op::Const(0.0), &[], no, o)?;
                        self.push(Op::Where, &[near, keep, no], None, o)?
                    }
                }
            }
            Lazy::Given => {
                let iota = self.push(Op::Iota { axis: 0 }, &[], Some(ty(DType::I32, w)), o)?;
                let last = self.lazy(Lazy::Offset)?;
                let last = self.push(Op::Broadcast, &[last], Some(ty(DType::I32, w)), o)?;
                bin(self, BinaryOp::Le, iota, last)?
            }
            Lazy::Since(n) => {
                let pos = self.lazy(Lazy::Pos)?;
                let n = num(self, n, 1)?;
                let since = bin(self, BinaryOp::Sub, pos, n)?;
                int(self, since, 1)?
            }
        };
        self.lazy.insert(what, v);
        Ok(v)
    }

    /// `x % n` for positions `x`, an f32 vector. A quotient that is rounded
    /// down past a whole number would give `n`, so a half is added first,
    /// which is far more than a division rounds off up to [`FAR`].
    fn modulo(&mut self, x: NodeId, n: usize) -> Result<NodeId, String> {
        let o = &Origin::default();
        let ty = self.out.ty(x).clone();
        let num = |b: &mut Self, v: f64| b.push(Op::Const(v), &[], Some(ty.clone()), o);
        let (half, by) = (num(self, 0.5)?, num(self, n as f64)?);
        let turns = self.push(Op::Binary(BinaryOp::Add), &[x, half], None, o)?;
        let turns = self.push(Op::Binary(BinaryOp::Div), &[turns, by], None, o)?;
        let whole = Some(ty.with_dtype(DType::I32));
        let turns = self.push(Op::Cast, &[turns], whole, o)?;
        let turns = self.push(Op::Cast, &[turns], Some(ty.clone()), o)?;
        let turns = self.push(Op::Binary(BinaryOp::Mul), &[turns, by], None, o)?;
        self.push(Op::Binary(BinaryOp::Sub), &[x, turns], None, o)
    }

    /// Selects `sel` of `x`, a node of the new graph whose selected axes
    /// are whole: a slice for a given index and a gather for `pos`.
    fn select(&mut self, mut x: NodeId, sel: &[Sel], o: &Origin) -> Result<NodeId, String> {
        for (k, s) in sel.iter().enumerate() {
            x = match *s {
                Sel::All => x,
                Sel::At(i) => {
                    let shape = &self.out.ty(x).shape;
                    let mut start = vec![0; shape.len()];
                    let mut end = shape.clone();
                    start[k] = i;
                    end[k] = i + 1;
                    self.push(Op::Slice { start, end }, &[x], None, o)?
                }
                Sel::Pos => self.push(Op::Gather { axis: k }, &[x, self.pos], None, o)?,
                Sel::Chunk => {
                    let at = self.lazy(Lazy::Positions)?;
                    self.push(Op::Gather { axis: k }, &[x, at], None, o)?
                }
                Sel::Steps(_) => return Err("a value has rows for each step of a scan".into()),
                Sel::Last(_) => return Err(ONLY_CACHED.into()),
            };
        }
        Ok(x)
    }

    /// The positions of the prefill's chunk along `axis` of a value of
    /// type `ty`, which is `i32` or a float.
    fn chunk_positions(
        &mut self,
        axis: usize,
        ty: &TensorType,
        o: &Origin,
    ) -> Result<NodeId, String> {
        let fty = ty.with_dtype(DType::F32);
        let iota = self.push(Op::Iota { axis }, &[], Some(fty.clone()), o)?;
        let start = self.lazy(Lazy::Start)?;
        let start = self.push(Op::Broadcast, &[start], Some(fty.clone()), o)?;
        let at = self.push(Op::Binary(BinaryOp::Add), &[iota, start], None, o)?;
        match ty.dtype {
            DType::F32 => Ok(at),
            _ => self.push(Op::Cast, &[at], Some(ty.clone()), o),
        }
    }

    fn compute(&mut self, n: NodeId, sel: &[Sel]) -> Result<NodeId, String> {
        let g = self.g;
        let node = g.node(n);
        let o = &node.origin;
        let ty = restrict(&node.ty, sel, self.width);
        let all = vec![Sel::All; node.ty.rank()];
        let arg = |k: usize| node.args[k];
        let aty = |k: usize| g.ty(node.args[k]);
        let unsupported = || {
            Err(format!(
                "%{} ({}) cannot be computed at one position",
                n.0,
                node.op.name()
            ))
        };
        Ok(match &node.op {
            Op::Input(k) => {
                let x = *self.values.get(k).unwrap_or(&self.idx);
                match (self.mode, sel[1]) {
                    (Mode::Step, Sel::Pos) | (Mode::Prefill(_), Sel::Chunk) => x,
                    (Mode::Prefill(_), Sel::Pos) => {
                        let at = self.lazy(Lazy::Offset)?;
                        self.push(Op::Gather { axis: 1 }, &[x, at], None, o)?
                    }
                    _ => return unsupported(),
                }
            }
            Op::Param(_) => {
                let p = if *sel == all[..] {
                    self.push(node.op.clone(), &[], None, o)?
                } else {
                    self.emit(n, all)?
                };
                self.select(p, sel, o)?
            }
            Op::Const(_) => self.push(node.op.clone(), &[], Some(ty), o)?,
            Op::Iota { axis } => match sel[*axis] {
                Sel::All => self.push(node.op.clone(), &[], Some(ty), o)?,
                Sel::At(i) => self.push(Op::Const(i as f64), &[], Some(ty), o)?,
                Sel::Pos => {
                    let ity = ty.with_dtype(DType::I32);
                    let p = self.push(Op::Broadcast, &[self.pos], Some(ity), o)?;
                    match ty.dtype {
                        DType::I32 => p,
                        _ => self.push(Op::Cast, &[p], Some(ty), o)?,
                    }
                }
                Sel::Chunk => self.chunk_positions(*axis, &ty, o)?,
                Sel::Steps(_) => return unsupported(),
                Sel::Last(_) => return Err(ONLY_CACHED.into()),
            },
            Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast => {
                let mut args = Vec::new();
                for k in 0..node.args.len() {
                    args.push(self.emit(arg(k), sel.to_vec())?);
                }
                let declared = (node.op == Op::Cast).then_some(ty);
                self.push(node.op.clone(), &args, declared, o)?
            }
            Op::Reshape => {
                let from = &aty(0).shape;
                let mut s = vec![Sel::All; from.len()];
                for (k, &x) in sel.iter().enumerate() {
                    if x != Sel::All {
                        let to = &node.ty.shape;
                        let (j, x) = match (reshape_axis(to, from, k), x) {
                            (Some(j), x) => (Some(j), x),
                            (None, Sel::Steps(_)) => (unfolded(to, k, from), self.new_rows()),
                            (None, x) if x == self.new_rows() => {
                                (folded(to, k, from), Sel::Steps(to[k + 1]))
                            }
                            _ => return unsupported(),
                        };
                        match j {
                            Some(j) => s[j] = x,
                            None => return unsupported(),
                        }
                    }
                }
                let x = self.emit(arg(0), s)?;
                self.push(Op::Reshape, &[x], Some(ty), o)?
            }
            Op::Permute(p) => {
                let mut s = vec![Sel::All; p.len()];
                for (k, &j) in p.iter().enumerate() {
                    s[j] = sel[k];
                }
                let x = self.emit(arg(0), s)?;
                self.push(node.op.clone(), &[x], None, o)?
            }
            Op::Broadcast => {
                let from = &aty(0).shape;
                let off = sel.len() - from.len();
                let s = (0..from.len())
                    .map(|k| match from[k] == node.ty.shape[k + off] {
                        true => sel[k + off],
                        false => Sel::All,
                    })
                    .collect();
                let x = self.emit(arg(0), s)?;
                self.push(Op::Broadcast, &[x], Some(ty), o)?
            }
            Op::Slice { start, end } => {
                // Position `pos` of a slice that does not start at 0 is
                // gathered after slicing.
                let s: Vec<Sel> = sel
                    .iter()
                    .zip(start)
                    .map(|(&x, &st)| match x {
                        Sel::At(i) => Sel::At(i + st),
                        Sel::Pos | Sel::Chunk if st != 0 => Sel::All,
                        x => x,
                    })
                    .collect();
                let x = self.emit(arg(0), s.clone())?;
                let (mut start, mut end) = (start.clone(), end.clone());
                for k in 0..s.len() {
                    match s[k] {
                        Sel::All => {}
                        Sel::Chunk => (start[k], end[k]) = (0, self.width),
                        // A sink after the keys goes only where the slice cuts it.
                        Sel::Last(_) if end[k] == aty(0).shape[k] => {
                            end[k] = self.out.ty(x).shape[k];
                        }
                        Sel::Last(slots) => (start[k], end[k]) = (0, slots),
                        _ => (start[k], end[k]) = (0, 1),
                    }
                }
                let x = if self.out.ty(x).shape == end && start.iter().all(|&st| st == 0) {
                    x
                } else {
                    self.push(Op::Slice { start, end }, &[x], None, o)?
                };
                let after: Vec<Sel> = sel
                    .iter()
                    .zip(&s)
                    .map(|(&x, &y)| match (x, y) {
                        (Sel::Pos | Sel::Chunk, Sel::All) => x,
                        _ => Sel::All,
                    })
                    .collect();
                self.select(x, &after, o)?
            }
            Op::Concat { axis } if matches!(sel[*axis], Sel::All | Sel::Last(_)) => {
                let mut args = Vec::new();
                let mut sel = sel.to_vec();
                for k in 0..node.args.len() {
                    args.push(self.emit(arg(k), sel.clone())?);
                    // Only the first can hold keys, see [`Key::With`].
                    sel[*axis] = Sel::All;
                }
                self.push(node.op.clone(), &args, None, o)?
            }
            Op::Reduce { axes, keep, .. } => {
                let rank = aty(0).rank();
                let mut s = vec![Sel::All; rank];
                let kept = (0..rank).filter(|k| !axes.contains(k));
                for (j, k) in kept.enumerate() {
                    s[k] = sel[if *keep { k } else { j }];
                }
                let x = self.emit(arg(0), s)?;
                self.push(node.op.clone(), &[x], None, o)?
            }
            Op::MatMul { ta, tb } => {
                let (ra, rb, r) = (aty(0).rank(), aty(1).rank(), sel.len());
                let am = if *ta { ra - 1 } else { ra - 2 };
                let bn = if *tb { rb - 2 } else { rb - 1 };
                let mut sa = vec![Sel::All; ra];
                let mut sb = vec![Sel::All; rb];
                if ra > 2 {
                    sa[..r - 2].copy_from_slice(&sel[..r - 2]);
                }
                if rb > 2 {
                    sb[..r - 2].copy_from_slice(&sel[..r - 2]);
                }
                let ak = 2 * ra - 3 - am;
                if let (Ax::Key(Key::Zero(Some(window))), Some(spare)) =
                    (self.axes[arg(0).index()][ak], self.spare)
                    && window + spare < self.context
                {
                    // The sum is over the keys, and those before the window
                    // add 0. So the weights, and through them the scores and
                    // the keys, and the values need only the last ones.
                    sa[ak] = Sel::Last(window + spare);
                    sb[2 * rb - 3 - bn] = sa[ak];
                }
                sa[am] = sel[r - 2];
                sb[bn] = sel[r - 1];
                let a = self.emit(arg(0), sa)?;
                let b = self.emit(arg(1), sb)?;
                self.push(node.op.clone(), &[a, b], None, o)?
            }
            Op::Gather { axis } => {
                let (rt, q) = (aty(0).rank(), aty(1).rank());
                let mut st = vec![Sel::All; rt];
                st[..*axis].copy_from_slice(&sel[..*axis]);
                st[axis + 1..].copy_from_slice(&sel[axis + q..]);
                let si = sel[*axis..axis + q].to_vec();
                let t = self.emit(arg(0), st)?;
                let i = self.emit(arg(1), si)?;
                self.push(node.op.clone(), &[t, i], None, o)?
            }
            Op::Softmax if matches!(sel[sel.len() - 1], Sel::All | Sel::Last(_)) => {
                let x = self.emit(arg(0), sel.to_vec())?;
                self.push(Op::Softmax, &[x], None, o)?
            }
            Op::CausalMask { fill, window }
                if matches!(sel[sel.len() - 1], Sel::All | Sel::Last(_)) =>
            {
                let r = sel.len();
                let last = matches!(sel[r - 1], Sel::Last(_));
                let keys = ty.shape[r - 1];
                let mut x = self.emit(arg(0), sel.to_vec())?;
                let ity = ty.with_dtype(DType::I32);
                let row = match sel[r - 2] {
                    Sel::All if !last => return self.push(node.op.clone(), &[x], None, o),
                    Sel::All | Sel::Last(_) => return unsupported(),
                    Sel::At(i) => self.push(Op::Const(i as f64), &[], Some(ity.clone()), o)?,
                    Sel::Pos => self.push(Op::Broadcast, &[self.pos], Some(ity.clone()), o)?,
                    Sel::Steps(_) => return unsupported(),
                    Sel::Chunk => {
                        if ty.shape[r - 2] != self.width || !last && keys != self.context {
                            return Err("internal error: a chunk's scores are not W by T".into());
                        }
                        // Each query keeps the keys up to its own position,
                        // and with a window only its last keys.
                        let keep = self.lazy(Lazy::Keep(keys, last, *window))?;
                        let bty = ty.with_dtype(DType::Bool);
                        let keep = self.push(Op::Broadcast, &[keep], Some(bty), o)?;
                        let fill = self.push(Op::Const(*fill), &[], Some(ty.clone()), o)?;
                        x = self.push(Op::Where, &[keep, x, fill], None, o)?;
                        // No query needs a key after `pos`. Masking those
                        // as a step does lets attention stop at `pos`.
                        self.push(Op::Broadcast, &[self.pos], Some(ity.clone()), o)?
                    }
                };
                // Keys after the query's position get the fill. A chunk
                // broadcasts one small iota of the keys instead of making
                // one as large as its scores.
                let col = match sel[r - 2] {
                    Sel::Chunk => {
                        let keys = self.lazy(Lazy::Keys(keys))?;
                        self.push(Op::Broadcast, &[keys], Some(ity.clone()), o)?
                    }
                    _ => self.push(Op::Iota { axis: r - 1 }, &[], Some(ity.clone()), o)?,
                };
                // A step's window keeps the keys less than its width before
                // the query. The causal mask stays the outer one, which lets
                // attention stop at `pos`.
                let since = match (window, sel[r - 2]) {
                    (Some(n), Sel::At(i)) => {
                        let since = Op::Const(i as f64 - *n as f64);
                        Some(self.push(since, &[], Some(ity.clone()), o)?)
                    }
                    (Some(n), Sel::Pos) => {
                        let since = self.lazy(Lazy::Since(*n))?;
                        Some(self.push(Op::Broadcast, &[since], Some(ity.clone()), o)?)
                    }
                    _ => None,
                };
                if let Some(since) = since {
                    let at = match last {
                        true => {
                            let held = self.lazy(Lazy::Held(keys))?;
                            self.push(Op::Broadcast, &[held], Some(ity.clone()), o)?
                        }
                        false => col,
                    };
                    let near = self.push(Op::Binary(BinaryOp::Lt), &[since, at], None, o)?;
                    let fill = self.push(Op::Const(*fill), &[], Some(ty.clone()), o)?;
                    x = self.push(Op::Where, &[near, x, fill], None, o)?;
                }
                let keep = self.push(Op::Binary(BinaryOp::Le), &[col, row], None, o)?;
                let fill = self.push(Op::Const(*fill), &[], Some(ty), o)?;
                self.push(Op::Where, &[keep, x, fill], None, o)?
            }
            op if *sel == all[..] && op.leaf().is_none() => {
                let mut args = Vec::new();
                for k in 0..node.args.len() {
                    let a = vec![Sel::All; aty(k).rank()];
                    args.push(self.emit(arg(k), a)?);
                }
                let declared = op.is_declared().then_some(ty);
                self.push(op.clone(), &args, declared, o)?
            }
            Op::Pad { .. } => match shifted(g, n) {
                Some((x, axis, by)) if sel[axis] == self.new_rows() => {
                    self.tail(x, axis, by, sel)?
                }
                _ => return unsupported(),
            },
            Op::DecayMul { .. } | Op::DecaySolve { .. }
                if (sel[sel.len() - 2] == self.new_rows()
                    || matches!(sel[sel.len() - 2], Sel::Steps(_)))
                    && sel[sel.len() - 1] == Sel::All =>
            {
                match self.mode {
                    Mode::Step => self.scan(n, sel)?,
                    Mode::Prefill(_) => self.chunk_scan(n, sel)?,
                }
            }
            _ => return unsupported(),
        })
    }

    /// The positions whose rows a graph of this mode computes.
    fn new_rows(&self) -> Sel {
        match self.mode {
            Mode::Step => Sel::Pos,
            Mode::Prefill(_) => Sel::Chunk,
        }
    }

    /// `sel` as the step graph has it.
    fn of_step(sel: &[Sel]) -> Vec<Sel> {
        let of = |&s: &Sel| if s == Sel::Chunk { Sel::Pos } else { s };
        sel.iter().map(of).collect()
    }

    /// The state that holds `what`, of type `ty`, before the first token
    /// read, which is 0 at position 0 whatever it held, and what updates it.
    fn recurrent(
        &mut self,
        what: Held,
        ty: &TensorType,
        o: &Origin,
    ) -> Result<(NodeId, Persistent), String> {
        let s = self.state(RECURRENT, what, ty.clone())?;
        let old = self.push(Op::State(s), &[], None, o)?;
        let ity = ty.with_dtype(DType::I32);
        let start = self.from.unwrap_or(self.pos);
        let start = self.push(Op::Broadcast, &[start], Some(ity.clone()), o)?;
        let zero = self.push(Op::Const(0.0), &[], Some(ity), o)?;
        let later = self.push(Op::Binary(BinaryOp::Gt), &[start, zero], None, o)?;
        let zero = self.push(Op::Const(0.0), &[], Some(ty.clone()), o)?;
        let old = self.push(Op::Where, &[later, old, zero], None, o)?;
        Ok((old, Persistent::State(s)))
    }

    /// Forward value `x` at `by` positions before those of `sel`, along
    /// `axis`. A state keeps as many rows as the longest shift of `x` needs.
    fn tail(&mut self, x: NodeId, axis: usize, by: usize, sel: &[Sel]) -> Result<NodeId, String> {
        let g = self.g;
        let o = &g.node(x).origin;
        let key = (axis, (x, Self::of_step(sel)));
        let rows = (0..g.nodes.len())
            .filter_map(|n| shifted(g, NodeId(n as u32)))
            .filter(|s| (s.0, s.1) == (x, axis))
            .map(|s| s.2)
            .max()
            .unwrap_or(by);
        let all = match self.tails.get(&key) {
            Some(&all) => all,
            None => {
                let new = self.emit(x, sel.to_vec())?;
                let mut shape = self.out.ty(new).shape.clone();
                shape[axis] = rows;
                let ty = g.ty(x).with_shape(shape);
                let (old, state) = self.recurrent(Held::Tail(axis, key.1.clone()), &ty, o)?;
                let all = self.push(Op::Concat { axis }, &[old, new], None, o)?;
                let kept = match self.mode {
                    Mode::Step => self.rows_of(all, axis, 1, rows, o)?,
                    Mode::Prefill(_) => {
                        // The rows up to that of `pos`.
                        let fty = TensorType::new(DType::F32, [rows]);
                        let ity = fty.with_dtype(DType::I32);
                        let last = self.lazy(Lazy::Offset)?;
                        let last = self.push(Op::Broadcast, &[last], Some(ity.clone()), o)?;
                        let last = self.push(Op::Cast, &[last], Some(fty.clone()), o)?;
                        let iota = self.push(Op::Iota { axis: 0 }, &[], Some(fty.clone()), o)?;
                        let one = self.push(Op::Const(1.0), &[], Some(fty), o)?;
                        let at = self.push(Op::Binary(BinaryOp::Add), &[last, one], None, o)?;
                        let at = self.push(Op::Binary(BinaryOp::Add), &[at, iota], None, o)?;
                        let at = self.push(Op::Cast, &[at], Some(ity), o)?;
                        self.push(Op::Gather { axis }, &[all, at], None, o)?
                    }
                };
                self.out.add_update(state, kept);
                self.tails.insert(key, all);
                all
            }
        };
        self.rows_of(all, axis, rows - by, self.width, o)
    }

    /// The `n` rows of `x` from row `at` along `axis`.
    fn rows_of(
        &mut self,
        x: NodeId,
        axis: usize,
        at: usize,
        n: usize,
        o: &Origin,
    ) -> Result<NodeId, String> {
        let mut end = self.out.ty(x).shape.clone();
        let mut start = vec![0; end.len()];
        (start[axis], end[axis]) = (at, at + n);
        self.push(Op::Slice { start, end }, &[x], None, o)
    }

    /// Scan `n` at position `pos`, from its `[K, V]` state, one row after
    /// another if the token has several. A [`Op::DecayMul`] that adds the
    /// values a [`Op::DecaySolve`] wrote, with the same `b` and decay, reads
    /// the states of that scan.
    fn scan(&mut self, n: NodeId, sel: &[Sel]) -> Result<NodeId, String> {
        let g = self.g;
        let node = g.node(n);
        let o = &node.origin;
        let &[a, b, x, d] = &node.args[..] else {
            return Err("internal error: a scan has 4 args".into());
        };
        let solve = matches!(node.op, Op::DecaySolve { .. });
        let time = sel.len() - 2;
        let a = self.rows(a, sel, time)?;
        let x_rows = self.rows(x, sel, time)?;
        let key = ([b, if solve { n } else { x }, d], sel.to_vec());
        let times = |s: &mut Self, x, y, ta| s.push(Op::MatMul { ta, tb: false }, &[x, y], None, o);
        let mut out = Vec::with_capacity(a.len());
        if let (false, Some(states)) = (solve, self.scans.get(&key).cloned()) {
            for (&a, new) in a.iter().zip(states) {
                out.push(times(self, a, new, false)?);
            }
            return self.joined(out, time, o);
        }
        let b = self.rows(b, sel, time)?;
        let d = self.rows(d, &sel[..=time], time)?;
        let mut ty = self.out.ty(x_rows[0]).clone();
        ty.shape[time] = self.out.ty(b[0]).shape[time + 1];
        let (mut old, state) = self.recurrent(Held::Scan(key.clone()), &ty, o)?;
        let mut states = Vec::with_capacity(a.len());
        for (((a, b), v), d) in a.into_iter().zip(b).zip(x_rows).zip(d) {
            let d = self.push(Op::Unary(UnaryOp::Exp), &[d], None, o)?;
            let column = [self.out.ty(d).shape.as_slice(), &[1]].concat();
            let d = self.push(Op::Reshape, &[d], Some(ty.with_shape(column)), o)?;
            let d = self.push(Op::Broadcast, &[d], Some(ty.clone()), o)?;
            let left = self.push(Op::Binary(BinaryOp::Mul), &[old, d], None, o)?;
            let v = match solve {
                true => {
                    let read = times(self, a, left, false)?;
                    self.push(Op::Binary(BinaryOp::Sub), &[v, read], None, o)?
                }
                false => v,
            };
            let add = times(self, b, v, true)?;
            old = self.push(Op::Binary(BinaryOp::Add), &[left, add], None, o)?;
            states.push(old);
            out.push(match solve {
                true => v,
                false => times(self, a, old, false)?,
            });
        }
        self.out.add_update(state, old);
        self.scans.insert(key, states);
        self.joined(out, time, o)
    }

    /// The rows along `axis` that a step computes of forward value `n`: one,
    /// or one for each step of a scan.
    fn rows(&mut self, n: NodeId, sel: &[Sel], axis: usize) -> Result<Vec<NodeId>, String> {
        let x = self.emit(n, sel.to_vec())?;
        let o = &self.g.node(n).origin;
        match self.out.ty(x).shape[axis] {
            1 => Ok(vec![x]),
            m => (0..m).map(|j| self.rows_of(x, axis, j, 1, o)).collect(),
        }
    }

    /// The rows `rows` one after another along `axis`.
    fn joined(&mut self, rows: Vec<NodeId>, axis: usize, o: &Origin) -> Result<NodeId, String> {
        match rows[..] {
            [x] => Ok(x),
            _ => self.push(Op::Concat { axis }, &rows, None, o),
        }
    }

    /// Scan `n` at the positions of the chunk: the scan of the chunk alone,
    /// and what `a` reads of the state before it, as far as that is left.
    /// The tokens after `pos` add nothing to the state, since `b` is 0
    /// there, and do not decay it, since `g` is.
    fn chunk_scan(&mut self, n: NodeId, sel: &[Sel]) -> Result<NodeId, String> {
        let g = self.g;
        let node = g.node(n);
        let o = &node.origin;
        let &[a, b, x, d] = &node.args[..] else {
            return Err("internal error: a scan has 4 args".into());
        };
        let solve = matches!(node.op, Op::DecaySolve { .. });
        let a = self.emit(a, sel.to_vec())?;
        let x_node = self.emit(x, sel.to_vec())?;
        let key = ([b, if solve { n } else { x }, d], Self::of_step(sel));
        let known = self.chunks.get(&key).copied().filter(|_| !solve);
        let (c, state) = match known {
            Some(c) => (c, None),
            None => {
                let time = sel.len() - 2;
                let b = self.emit(b, sel.to_vec())?;
                let b = self.given(b, time, o)?;
                let d = self.emit(d, sel[..=time].to_vec())?;
                let d = self.given(d, time, o)?;
                let mut ty = self.out.ty(x_node).clone();
                ty.shape[time] = self.out.ty(b).shape[time + 1];
                let (old, state) = self.recurrent(Held::Scan(key.clone()), &ty, o)?;
                let sum = self.sum(d, false, o)?;
                let left = self.push(Op::Unary(UnaryOp::Exp), &[sum], None, o)?;
                (Chunk { old, left, b, g: d }, Some(state))
            }
        };
        let ty = self.out.ty(x_node).clone();
        let read = self.push(
            Op::MatMul {
                ta: false,
                tb: false,
            },
            &[a, c.old],
            None,
            o,
        )?;
        let left = self.push(Op::Broadcast, &[c.left], Some(ty), o)?;
        let read = self.push(Op::Binary(BinaryOp::Mul), &[read, left], None, o)?;
        let y = match solve {
            true => {
                let x = self.push(Op::Binary(BinaryOp::Sub), &[x_node, read], None, o)?;
                self.push(
                    Op::DecaySolve { reverse: false },
                    &[a, c.b, x, c.g],
                    None,
                    o,
                )?
            }
            false => {
                let y = Op::DecayMul { reverse: false };
                let y = self.push(y, &[a, c.b, x_node, c.g], None, o)?;
                self.push(Op::Binary(BinaryOp::Add), &[y, read], None, o)?
            }
        };
        if let Some(state) = state {
            let new = self.after(c, if solve { y } else { x_node }, o)?;
            self.out.add_update(state, new);
            self.chunks.insert(key, c);
        }
        Ok(y)
    }

    /// The state of the scan `c` after the chunk, whose rows add `x`: what is
    /// left of the state before it and of what each row adds.
    fn after(&mut self, c: Chunk, x: NodeId, o: &Origin) -> Result<NodeId, String> {
        let time = self.out.ty(c.g).rank() - 1;
        let rows = self.out.ty(c.g).shape[time];
        // Row `t` decays by the `g` of the rows after it. They are added from
        // the last, so that those near the end lose no digits.
        let zero = self.out.ty(c.g).clone();
        let mut shape = zero.shape.clone();
        shape[time] = 1;
        let zero = self.push(Op::Const(0.0), &[], Some(zero.with_shape(shape)), o)?;
        let after = match rows {
            1 => zero,
            _ => {
                let after = self.rows_of(c.g, time, 1, rows - 1, o)?;
                self.push(Op::Concat { axis: time }, &[after, zero], None, o)?
            }
        };
        let after = self.sum(after, true, o)?;
        let after = self.push(Op::Unary(UnaryOp::Exp), &[after], None, o)?;
        let bty = self.out.ty(c.b).clone();
        let after = self.push(Op::Broadcast, &[after], Some(bty), o)?;
        let b = self.push(Op::Binary(BinaryOp::Mul), &[c.b, after], None, o)?;
        let add = self.push(
            Op::MatMul {
                ta: true,
                tb: false,
            },
            &[b, x],
            None,
            o,
        )?;
        let left = self.rows_of(c.left, time, rows - 1, 1, o)?;
        let ty = self.out.ty(c.old).clone();
        let left = self.push(Op::Broadcast, &[left], Some(ty), o)?;
        let old = self.push(Op::Binary(BinaryOp::Mul), &[c.old, left], None, o)?;
        self.push(Op::Binary(BinaryOp::Add), &[old, add], None, o)
    }

    /// `x`, or 0 at the rows along `axis` of the tokens after `pos`.
    fn given(&mut self, x: NodeId, axis: usize, o: &Origin) -> Result<NodeId, String> {
        let ty = self.out.ty(x).clone();
        let mut shape = vec![1; ty.rank()];
        shape[axis] = ty.shape[axis];
        let bty = ty.with_dtype(DType::Bool);
        let mut given = self.lazy(Lazy::Given)?;
        if ty.shape[axis] != self.width {
            // Each token has several rows.
            let each = [self.width, ty.shape[axis] / self.width];
            let column = Some(bty.with_shape([self.width, 1]));
            given = self.push(Op::Reshape, &[given], column, o)?;
            given = self.push(Op::Broadcast, &[given], Some(bty.with_shape(each)), o)?;
        }
        let given = self.push(Op::Reshape, &[given], Some(bty.with_shape(shape)), o)?;
        let given = self.push(Op::Broadcast, &[given], Some(bty), o)?;
        let zero = self.push(Op::Const(0.0), &[], Some(ty), o)?;
        self.push(Op::Where, &[given, x, zero], None, o)
    }

    /// The sums of `x: [.., W]` up to each row, or from each row to the last
    /// if `reverse`, as `[.., W, 1]`: a scan that does not decay.
    fn sum(&mut self, x: NodeId, reverse: bool, o: &Origin) -> Result<NodeId, String> {
        let ty = self.out.ty(x).clone();
        let column = ty.with_shape([ty.shape.as_slice(), &[1]].concat());
        let x = self.push(Op::Reshape, &[x], Some(column.clone()), o)?;
        let one = self.push(Op::Const(1.0), &[], Some(column), o)?;
        let zero = self.push(Op::Const(0.0), &[], Some(ty), o)?;
        self.push(Op::DecayMul { reverse }, &[one, one, x, zero], None, o)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;
    use crate::sample::pick;
    use frugl_interp::{Env, Tensor, eval_graph};

    /// Chunks of the long prefill come first, and the short one reads an
    /// end of up to half a chunk. Without it every call reads a chunk.
    #[test]
    fn the_short_prefill_reads_the_end_of_a_prompt() {
        let reads = |from, n| Kv::reads(256, Some(64), None, from, n);
        assert_eq!(reads(0, 1), [(64, 0, 0)]);
        assert_eq!(reads(4, 47), [(64, 0, 46)]);
        assert_eq!(reads(100, 164), [(64, 100, 163)]);
        assert_eq!(reads(100, 165), [(64, 100, 163), (64, 101, 164)]);
        assert_eq!(reads(0, 128), [(64, 0, 63), (64, 64, 127)]);
        assert_eq!(reads(0, 129), [(256, 0, 128)]);
        let long = [
            (256, 4, 259),
            (256, 260, 515),
            (64, 516, 579),
            (64, 524, 587),
        ];
        assert_eq!(reads(4, 588), long);
        assert_eq!(
            reads(4, 660),
            [(256, 4, 259), (256, 260, 515), (256, 404, 659)]
        );
        assert_eq!(Kv::reads(1024, Some(64), None, 0, 512).len(), 8);
        let long = |w, from, n| Kv::reads(w, None, None, from, n);
        assert_eq!(long(256, 0, 1), [(256, 0, 0)]);
        assert_eq!(long(3, 2, 9), [(3, 2, 4), (3, 5, 7), (3, 6, 8)]);
        assert_eq!(long(16, 0, 16), [(16, 0, 15)]);
    }

    /// The graph picks the token that sampling at temperature 0 picks from
    /// the same logits: with ties, NaNs, infinities, zeros of both signs
    /// and fewer classes than logits.
    #[test]
    fn first_largest_is_the_pick_at_temperature_zero() {
        const V: usize = 12;
        let mut g = Graph::default();
        let x = g.add_input("x", TensorType::new(DType::F32, [1, 1, V]));
        let n = g.add_input("n", TensorType::new(DType::I32, [1]));
        let x = push(&mut g, Op::Input(x), &[], None).unwrap();
        let n = push(&mut g, Op::Input(n), &[], None).unwrap();
        let token = first_largest(&mut g, x, n).unwrap();
        g.add_output("token", token);
        g.validate().unwrap();

        let (nan, inf) = (f32::NAN, f32::INFINITY);
        let mut rows = vec![
            vec![0.0; V],
            vec![nan; V],
            vec![-inf; V],
            vec![inf; V],
            [1.0, 3.0, 3.0, 2.0].repeat(3),
            [nan, -1.0, nan, -1.0, -2.0, nan].repeat(2),
            [-0.0, 0.0, -1.0].repeat(4),
            [0.0, -0.0, -1.0].repeat(4),
            [nan, nan, nan, -inf, nan, nan].repeat(2),
            [-inf, nan, 5.0, inf, inf, nan].repeat(2),
        ];
        let mut rng = Rng(9);
        for _ in 0..40 {
            // A few values each, so that most rows have ties.
            rows.push(
                (0..V)
                    .map(|_| (rng.uniform() * 4.0).floor() as f32)
                    .collect(),
            );
        }
        for row in &rows {
            for classes in 0..=V + 2 {
                let mut env = Env::<f32>::new(&g, 0);
                env.inputs = vec![
                    Some(Tensor::new(vec![1, 1, V], row.clone())),
                    Some(Tensor::new(vec![1], vec![classes as f32])),
                ];
                let got = eval_graph(&g, &mut env).unwrap()[0].data[0];
                let wide: Vec<f64> = row.iter().map(|&x| x as f64).collect();
                let want = pick(&wide[..classes.min(V)], 0.0, &mut Rng(0));
                assert_eq!(got, want as f32, "{row:?}, {classes} classes");
            }
        }
    }
}
