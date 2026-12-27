//! Which token each row of the logits belongs to.
//!
//! Sampling without a KV cache runs the whole forward graph and needs the
//! row of the last token. The logits are usually `[B, T, V]`, but a program
//! may compute with the positions first or put the rows of all tokens on one
//! axis, in either order. [`stride`] finds the order: it follows a row back
//! through the graph to the tokens of `idx` that it comes from.

use frugl_ir::{Graph, NodeId, Op};
use std::collections::BTreeSet;

/// How many rows of `logits`, which have one for each token of `idx`, lie
/// between those of two tokens that follow each other in the first text of
/// the batch: 1 for `[B, T, V]` and `B` for `[T, B, V]`. An order that the
/// graph does not show counts as the first. `None` for any other order.
/// A row reads the tokens up to `back` before its own: 1 for guesses of
/// each token, which read the token before it.
pub(crate) fn stride(g: &Graph, logits: NodeId, [b, t]: [usize; 2], back: usize) -> Option<usize> {
    let rows = [1, b, t, b * t - 1].map(|row| row.min(b * t - 1));
    let Some(places) = (rows.iter())
        .map(|&row| Some((row, place(g, logits, row)?)))
        .collect::<Option<Vec<_>>>()
    else {
        return Some(1);
    };
    if places
        .iter()
        .all(|&(row, p)| p == [(row % t).saturating_sub(back), row / t])
    {
        return Some(1);
    }
    if places
        .iter()
        .all(|&(row, p)| p == [(row / b).saturating_sub(back), row % b])
    {
        return Some(b);
    }
    // Rows that share a token, as after a mean over all of them, do not
    // show an order.
    let tokens: BTreeSet<_> = places.iter().map(|x| x.1).collect();
    let rows: BTreeSet<_> = rows.into_iter().collect();
    (tokens.len() < rows.len()).then_some(1)
}

/// The position and the text of the last token that row `row` of `logits`
/// comes from. An op that sums along an axis counts as reading its first
/// index: this never gives a later token than the row's own, which the
/// queries of an attention and the residual connections lead to.
fn place(g: &Graph, logits: NodeId, row: usize) -> Option<[usize; 2]> {
    let mut found = None;
    // The elements of each node that the row comes from.
    let mut from: Vec<BTreeSet<Vec<usize>>> = vec![BTreeSet::new(); g.nodes.len()];
    let shape = &g.ty(logits).shape;
    from[logits.index()].insert(unravel(row * shape.last()?, shape));
    for i in (0..=logits.index()).rev() {
        let n = &g.nodes[i];
        for at in std::mem::take(&mut from[i]) {
            let shape = |k: usize| &g.ty(n.args[k]).shape;
            let mut read = |k: usize, at: Vec<usize>| {
                from[n.args[k].index()].insert(at);
            };
            match &n.op {
                Op::Input(_) if g.lookup("idx") == n.op.leaf() => {
                    found = found.max(Some([at[1], at[0]]));
                }
                Op::Reshape => read(0, unravel(ravel(&at, &n.ty.shape), shape(0))),
                Op::Permute(p) => {
                    let mut x = vec![0; at.len()];
                    p.iter().zip(&at).for_each(|(&k, &i)| x[k] = i);
                    read(0, x);
                }
                Op::Slice { start, .. } => {
                    read(0, at.iter().zip(start).map(|(i, s)| i + s).collect());
                }
                Op::Pad { start } => {
                    let x = (at.iter().zip(start)).map(|(i, s)| i.checked_sub(*s));
                    let x = x.collect::<Option<Vec<_>>>();
                    if let Some(x) = x.filter(|x| x.iter().zip(shape(0)).all(|(i, d)| i < d)) {
                        read(0, x);
                    }
                }
                Op::Concat { axis } => {
                    let (mut k, mut x) = (0, at);
                    while x[*axis] >= shape(k)[*axis] {
                        x[*axis] -= shape(k)[*axis];
                        k += 1;
                    }
                    read(k, x);
                }
                Op::Reduce { axes, keep, .. } => {
                    let mut kept = at.into_iter();
                    let x = (0..shape(0).len()).map(|k| match axes.contains(&k) {
                        true if *keep => kept.next().map(|_| 0),
                        true => Some(0),
                        false => kept.next(),
                    });
                    read(0, x.collect::<Option<_>>()?);
                }
                Op::MatMul { ta, tb } => {
                    let (batch, end) = at.split_at(at.len() - 2);
                    for (k, turned, mut x) in [(0, *ta, [end[0], 0]), (1, !*tb, [end[1], 0])] {
                        // `[M, K]` of the first and `[N, K]` of the second.
                        if turned {
                            x.reverse();
                        }
                        let batch = &batch[..(shape(k).len() - 2).min(batch.len())];
                        read(k, [batch, &x].concat());
                    }
                }
                Op::Gather { axis } => {
                    read(1, at[*axis..axis + shape(1).len()].to_vec());
                }
                // Elementwise ops, broadcasts and those along the last axes:
                // the same index, or 0 along an axis that the arg has not.
                _ => {
                    for k in 0..n.args.len() {
                        let dims = shape(k);
                        let skip = match n.op {
                            Op::DecayMul { .. } | Op::DecaySolve { .. } => 0,
                            _ => at.len().saturating_sub(dims.len()),
                        };
                        let x = at[skip..].iter().zip(dims);
                        read(k, x.map(|(i, d)| if i < d { *i } else { 0 }).collect());
                    }
                }
            }
        }
    }
    found
}

/// The place of the element at index `at` of a tensor of shape `shape`.
fn ravel(at: &[usize], shape: &[usize]) -> usize {
    at.iter().zip(shape).fold(0, |n, (i, d)| n * d + i)
}

/// The index of element `n` of a tensor of shape `shape`.
fn unravel(mut n: usize, shape: &[usize]) -> Vec<usize> {
    let mut at = vec![0; shape.len()];
    for (i, d) in at.iter_mut().zip(shape).rev() {
        (*i, n) = (n % d, n / d);
    }
    at
}
