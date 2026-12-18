//! The LM head, the cross entropy and their gradients in chunks of rows.

use crate::remat::finish;
use frugl_ir::{Graph, Node, NodeId, Op, Origin, TensorType};

/// The least rows of a chunk in most plans. The two GEMMs of a chunk read
/// the whole head however few rows it has. With `n` rows they do `2 n`
/// FLOPs for each weight they read. In the time that a Tesla T4 reads a
/// weight in f16 it does about 400 at most (65 TFLOP/s and 320 GB/s), so
/// chunks of less than about 200 rows wait for the memory.
const ROWS: usize = 256;

/// The least rows of a chunk in a plan that has to be as small as possible.
/// cuBLAS splits a product into tiles of 32, 64 or 128 rows, so fewer would
/// leave part of each tile idle.
const FEW: usize = 64;

/// A chunk has as many times its least rows as rows of the logits fit in
/// these bytes, so 256 rows take at most 160 MiB unless a row is longer.
const ROW: u64 = 640 << 10;

/// The most rows of a chunk when a row of the logits takes `row` bytes.
pub fn chunk_rows(row: u64) -> usize {
    ROWS * (ROW / row).max(1) as usize
}

/// [`chunk_rows`] for the smallest plans. Their smaller chunks take longer.
pub(crate) fn few_rows(row: u64) -> usize {
    FEW * (ROW / row).max(1) as usize
}

/// A loss that a step computes in chunks.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Chunked {
    /// The rows of its logits.
    pub rows: usize,
    /// The rows of a chunk. The last one may have fewer.
    pub at_once: usize,
}

/// The nodes of a loss that can run in chunks: `logits = h @ w`, its cross
/// entropy, the gradient of that and `grad @ w`, the gradient of `h`. Both
/// cross entropies read the same targets.
struct Loss {
    logits: usize,
    xent: usize,
    grad: usize,
    back: usize,
}

/// Computes the losses of step `g` in chunks of at most `rows(row)` rows,
/// where a row of the logits takes `row` bytes. Returns the new step, which
/// computes the same values, and the losses that it splits.
///
/// Each row of the logits gives the loss of that row, the gradient of that
/// row of the logits and the same row of the gradient of the hidden state.
/// A chunk computes these four for its rows before the next one starts, so
/// only the logits of one chunk and their gradient are in memory. Then the
/// losses of all rows are joined, and so are the gradients of the hidden
/// state. A sum over the losses adds them in the same order as before.
///
/// A loss stays whole if it has no more rows than a chunk, or when:
///
/// - something else reads the logits or their gradient. Of these the
///   gradient of a head that trains is a sum over all rows, which chunks
///   would add up in another order or in a second buffer of its size,
/// - what the gradient of the logits is scaled by depends on a loss, so
///   that no gradient can start before the last loss is there,
/// - the logits are not the product of rows with one matrix, such as those
///   of a head with a bias.
///
/// This runs after [`crate::rewrite`], which puts the whole forward pass
/// before the rest.
pub fn chunk_loss(g: &Graph, rows: impl Fn(u64) -> usize) -> (Graph, Vec<Chunked>) {
    let losses = losses(g, rows);
    let chunked = losses.iter().map(|l| l.1).collect();
    if losses.is_empty() {
        return (g.clone(), chunked);
    }
    let mut b = Builder {
        g,
        nodes: Vec::with_capacity(g.nodes.len()),
        map: vec![None; g.nodes.len()],
    };
    for i in 0..g.nodes.len() {
        match losses.iter().find(|l| [l.0.logits, l.0.grad].contains(&i)) {
            Some((loss, c)) if loss.logits == i => b.chunks(loss, *c),
            // The chunks have it, and nothing needs it whole.
            Some(_) => {}
            None => b.node(i),
        }
    }
    let Builder { nodes, map, .. } = b;
    let order: Vec<usize> = (0..nodes.len()).collect();
    (finish(g, nodes, &order, |i| map[i].unwrap()), chunked)
}

/// `recompute` without the logits of the losses that [`chunk_loss`] splits
/// into chunks of `rows`.
/// In chunks they are gone before the backward pass, so computing them
/// twice gains nothing.
pub(crate) fn keep_logits(g: &Graph, recompute: &[bool], rows: impl Fn(u64) -> usize) -> Vec<bool> {
    let mut marks = recompute.to_vec();
    for (loss, _) in losses(g, rows) {
        marks[loss.logits] = false;
    }
    marks
}

/// The losses of `g` that [`chunk_loss`] splits.
fn losses(g: &Graph, rows: impl Fn(u64) -> usize) -> Vec<(Loss, Chunked)> {
    let uses = g.use_counts();
    // The nodes that need a cross entropy or its gradient.
    let mut after = vec![false; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        after[i] = matches!(n.op, Op::SoftmaxXent { .. } | Op::SoftmaxXentBwd { .. })
            || n.args.iter().any(|a| after[a.index()]);
    }
    // The first node with `x` as its first argument for which `is` holds.
    let reader = |x: usize, is: &dyn Fn(&Node) -> bool| {
        let reads = |n: &Node| n.args.first().is_some_and(|a| a.index() == x);
        g.nodes.iter().position(|n| reads(n) && is(n))
    };
    // A product of rows with one matrix.
    let by_row =
        |n: &Node| matches!(n.op, Op::MatMul { ta: false, .. } if g.ty(n.args[1]).rank() == 2);
    let find = |(grad, node): (usize, &Node)| {
        let Op::SoftmaxXentBwd { .. } = node.op else {
            return None;
        };
        let logits = node.args[0].index();
        let loss = Loss {
            logits,
            xent: reader(logits, &|n| {
                matches!(n.op, Op::SoftmaxXent { .. }) && n.args[1] == node.args[1]
            })?,
            grad,
            back: reader(grad, &by_row)?,
        };
        let only = uses[logits] == 2 && uses[grad] == 1 && by_row(&g.nodes[logits]);
        let mut reads = node.args[1..].iter().chain(&g.nodes[loss.back].args[1..]);
        let ready = reads.all(|a| !after[a.index()]);
        let ty = &g.nodes[logits].ty;
        let all: usize = ty.shape[..ty.rank() - 1].iter().product();
        let at_once = rows(ty.bytes() / all as u64);
        (only && ready && all > at_once).then_some((loss, Chunked { rows: all, at_once }))
    };
    g.nodes.iter().enumerate().filter_map(find).collect()
}

struct Builder<'g> {
    g: &'g Graph,
    /// The new nodes, with arguments that index this list.
    nodes: Vec<Node>,
    /// The new node with the value of each node of `g` made so far.
    map: Vec<Option<NodeId>>,
}

impl Builder<'_> {
    fn push(&mut self, op: Op, args: Vec<NodeId>, ty: TensorType, origin: &Origin) -> NodeId {
        self.nodes.push(Node {
            op,
            args,
            ty,
            origin: origin.clone(),
        });
        NodeId(self.nodes.len() as u32 - 1)
    }

    /// Makes node `i` of `g` if it is not there yet.
    fn node(&mut self, i: usize) {
        if self.map[i].is_none() {
            let n = &self.g.nodes[i];
            let args = n.args.iter().map(|a| self.map[a.index()].unwrap());
            let args = args.collect();
            self.map[i] = Some(self.push(n.op.clone(), args, n.ty.clone(), &n.origin));
        }
    }

    /// Makes the nodes of `loss` in chunks, after everything they read.
    fn chunks(&mut self, loss: &Loss, c: Chunked) {
        let g = self.g;
        // The gradient also reads values that come after the logits.
        let mut needed = vec![false; loss.back];
        for i in (0..=loss.back).rev() {
            let args = &g.nodes[i].args;
            let read = match i {
                _ if i == loss.grad || i == loss.back => &args[1..],
                _ if needed[i] => &args[..],
                _ => &[],
            };
            for a in read {
                needed[a.index()] = true;
            }
        }
        for i in (0..loss.back).filter(|&i| needed[i]) {
            self.node(i);
        }

        let [logits, xent, grad, back] =
            [loss.logits, loss.xent, loss.grad, loss.back].map(|i| &g.nodes[i]);
        // The type of `rows` rows of a value of type `[..N, ..]`, where
        // `N` are the batch dims of the logits.
        let batch = logits.ty.rank() - 1;
        let of =
            |ty: &TensorType, rows: usize| ty.with_shape([&[rows], &ty.shape[batch..]].concat());
        // Argument `k` of `n` with one dim for all rows.
        let flat = |b: &mut Self, n: &Node, k: usize| {
            let (x, ty) = (b.map[n.args[k].index()].unwrap(), g.ty(n.args[k]));
            match batch {
                1 => x,
                _ => b.push(Op::Reshape, vec![x], of(ty, c.rows), &n.origin),
            }
        };
        let x = flat(self, logits, 0);
        let [t, d] = [1, 2].map(|k| flat(self, grad, k));
        let [w, v] = [logits, back].map(|n| self.map[n.args[1].index()].unwrap());
        let (mut losses, mut backs) = (Vec::new(), Vec::new());
        for at in (0..c.rows).step_by(c.at_once) {
            let rows = c.at_once.min(c.rows - at);
            // The rows of this chunk of `x`, which `n` reads.
            let slice = |b: &mut Self, n: &Node, x: NodeId| {
                let ty = b.nodes[x.index()].ty.clone();
                let mut start = vec![0; ty.rank()];
                start[0] = at;
                let mut end = ty.shape.clone();
                end[0] = at + rows;
                let part = ty.with_shape([&[rows], &ty.shape[1..]].concat());
                b.push(Op::Slice { start, end }, vec![x], part, &n.origin)
            };
            let part = |b: &mut Self, n: &Node, args: Vec<NodeId>| {
                b.push(n.op.clone(), args, of(&n.ty, rows), &n.origin)
            };
            let x = slice(self, logits, x);
            let y = part(self, logits, vec![x, w]);
            let [t, d] = [t, d].map(|x| slice(self, grad, x));
            losses.push(part(self, xent, vec![y, t]));
            let dy = part(self, grad, vec![y, t, d]);
            backs.push(part(self, back, vec![dy, v]));
        }
        for (i, parts) in [(loss.xent, losses), (loss.back, backs)] {
            let n = &g.nodes[i];
            let mut x = self.push(Op::Concat { axis: 0 }, parts, of(&n.ty, c.rows), &n.origin);
            if batch > 1 {
                x = self.push(Op::Reshape, vec![x], n.ty.clone(), &n.origin);
            }
            self.map[i] = Some(x);
        }
    }
}
