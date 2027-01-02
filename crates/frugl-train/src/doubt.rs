//! Trainings that run without an error and cannot learn what they should.
//!
//! Each check is a fact about the graph that holds for all weights and all
//! data. What a right program can also do gets no check.

use crate::kv;
use frugl_front::{Diagnostic, Module, Span};
use frugl_ir::{BinaryOp, Graph, Node, NodeId, Op, ReduceOp};

/// The warnings for the program `m`.
pub fn doubts(m: &Module) -> Vec<Diagnostic> {
    let g = &m.graph;
    let (Some(loss), Some(train)) = (g.output("loss"), &m.train) else {
        return Vec::new();
    };
    let look = Look {
        g,
        need: kv::needed(g, [loss]),
    };
    let mut found = look.pairs();
    found.extend(look.twice());
    // A new head on a frozen model may guess the token after the next.
    if train.frozen.is_empty() {
        // The proof in `kv` knows no dropout.
        let g = &m.graph.eval_mode();
        if let Some(loss) = g.output("loss") {
            let need = kv::needed(g, [loss]);
            found.extend(Look { g, need }.skips());
        }
    }
    found
}

/// A graph and the nodes that its loss reads.
struct Look<'a> {
    g: &'a Graph,
    need: Vec<bool>,
}

impl Look<'_> {
    fn nodes(&self) -> impl Iterator<Item = (NodeId, &Node)> {
        (self.g.nodes.iter().enumerate())
            .filter(|(i, _)| self.need[*i])
            .map(|(i, n)| (NodeId(i as u32), n))
    }

    fn warn(&self, n: NodeId, what: String, fix: &str) -> Diagnostic {
        let at = self.g.node(n).origin.span;
        let span = at.map_or(Span::default(), |s| Span { lo: s.lo, hi: s.hi });
        Diagnostic::new(span, what).with_note(None, fix)
    }

    /// The mean of `(guess - answer) ** 2` over all pairs of `[B, 1]` and
    /// `[B]`, which is that of the guesses and the mean answer but for a number.
    fn pairs(&self) -> Vec<Diagnostic> {
        let g = self.g;
        let users = |n: NodeId| self.nodes().filter(move |(_, x)| x.args.contains(&n));
        let square = |n: NodeId, x: &Node| match x.op {
            Op::Binary(BinaryOp::Mul) => x.args == [n, n],
            Op::Binary(BinaryOp::Pow) => x.args[0] == n && g.node(x.args[1]).op == Op::Const(2.0),
            _ => false,
        };
        let sum = |x: &Node| matches!(&x.op, Op::Reduce { op: ReduceOp::Sum, axes, .. } if axes.len() == 2);
        let plain = |n: NodeId| match g.node(n).op {
            Op::Broadcast => g.node(n).args[0],
            _ => n,
        };
        let mut out = Vec::new();
        for (n, node) in self.nodes() {
            let (Op::Binary(BinaryOp::Sub), &[b, c]) = (&node.op, &node.ty.shape[..]) else {
                continue;
            };
            let (x, y) = (plain(node.args[0]), plain(node.args[1]));
            let (one, two) = (&g.ty(x).shape[..], &g.ty(y).shape[..]);
            let apart = one == [b, 1] && two == [c] || one == [c] && two == [b, 1];
            if b < 2 || c < 2 || !apart || self.answer(x) == self.answer(y) {
                continue;
            }
            let squares = |(k, s): (NodeId, &Node)| square(n, s) && users(k).all(|u| sum(u.1));
            if users(n).all(squares) {
                let what = format!(
                    "{} minus {} gives {}: every guess is compared with the answers of all rows, \
                     so the model learns to say their mean",
                    g.ty(x),
                    g.ty(y),
                    node.ty
                );
                let fix = "give both the same shape, as `reshape(guess, B)` does";
                out.push(self.warn(n, what, fix));
            }
        }
        out
    }

    /// Whether `n` only moves the numbers of the batch.
    fn answer(&self, mut n: NodeId) -> bool {
        while let Op::Reshape | Op::Permute(_) | Op::Slice { .. } | Op::Cast = self.g.node(n).op {
            n = self.g.node(n).args[0];
        }
        matches!(self.g.node(n).op, Op::Input(_))
    }

    /// A softmax over the classes before `cross_entropy`, which does its own.
    fn twice(&self) -> Vec<Diagnostic> {
        let g = self.g;
        let made = |n: &Node| {
            let mut x = n.args[0];
            loop {
                let node = g.node(x);
                match &node.op {
                    Op::Softmax => return Some(x),
                    Op::Reshape if node.ty.shape.last() == g.ty(node.args[0]).shape.last() => {}
                    Op::Permute(p) if p.last() == Some(&(p.len() - 1)) => {}
                    _ => return None,
                }
                x = node.args[0];
            }
        };
        let all = (self.nodes()).filter(|(_, n)| matches!(n.op, Op::SoftmaxXent { .. }));
        all.filter_map(|(_, n)| made(n))
            .map(|x| {
                let what = "`cross_entropy` does this softmax itself, so with both the loss can \
                            never come near 0 and the model learns slowly";
                self.warn(
                    x,
                    what.into(),
                    "give `cross_entropy` the numbers before the softmax",
                )
            })
            .collect()
    }

    /// `batch.tgt` shifted by one more token in every cross entropy of a model
    /// that reads `batch.idx` only up to its place.
    fn skips(&self) -> Option<Diagnostic> {
        let g = self.g;
        let shifted = |n: &Node| {
            let (x, y) = (g.node(n.args[0]), g.node(n.args[1]));
            let (Op::Slice { start: a, end }, Op::Slice { start: b, .. }) = (&x.op, &y.op) else {
                return false;
            };
            let Op::Input(i) = g.node(y.args[0]).op else {
                return false;
            };
            let long = &g.ty(x.args[0]).shape;
            g.inputs[i as usize].name == "tgt"
                && (a[..] == [0, 0, 0] && b[..] == [0, 1])
                && end[1] + 1 == long[1]
                && kv::causal(g, x.args[0]).is_ok()
        };
        let mut all = (self.nodes()).filter(|(_, n)| matches!(n.op, Op::SoftmaxXent { .. }));
        let (first, n) = all.next()?;
        if !shifted(n) || !all.all(|(_, n)| shifted(n)) {
            return None;
        }
        let what = "`batch.tgt` is one token ahead already, so this loss teaches the token after \
                    the next and the text will have gaps";
        let fix = "write `cross_entropy(forward(model, batch.idx), batch.tgt)`";
        Some(self.warn(first, what.into(), fix))
    }
}
