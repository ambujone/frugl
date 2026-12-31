//! Whether a model can see the tokens that it has to guess.
//!
//! The target of a guess is the token after the ones that the model may
//! read (see `batch.tgt` in the language reference). Attention without a
//! causal mask also reads the tokens after them. Such a model trains to a
//! low loss and writes nonsense, since nobody gives it the next token then.
//!
//! The proof that the KV cache needs settles every usual model (see
//! [`kv::causal`]). It also refuses some that read no later token, such as
//! one that writes its own mask. So [`leak`] then runs the model in the
//! interpreter with random weights, changes a token and looks whether a guess
//! moves that must not.

use crate::kv;
use frugl_front::{
    ClauseKind, Diagnostic, ExprKind, Item, Module, Span, StmtKind, compile_program, parse,
};
use frugl_interp::{Tensor, eval_op};
use frugl_ir::{Graph, Node, NodeId, Op, TensorType};
use std::rc::Rc;

/// The most multiplications of one text that [`leak`] runs. All of its texts
/// take under a second then on a laptop.
const MOST: usize = 250_000_000;

/// The batches and contexts to run a program with that is too large, each
/// with its own limit. 7 and not 8, so that a reshape that mixes up places
/// and rows shows.
const SMALL: [([i64; 2], usize); 2] = [([2, 7], MOST), ([1, 2], 700_000_000)];

/// A warning if the model of `m`, compiled from `src`, sees a token that it
/// has to guess. Every data source gives the next token as the target, so
/// this holds for text, token files, conversations and the prompts of GRPO.
/// Columns have no next token to guess.
/// Gives nothing if the model is too large to run or its run fails.
pub fn peek(m: &Module, src: &str) -> Option<Diagnostic> {
    let g = m.graph.eval_mode();
    let train = m.train.as_ref()?;
    if !train.columns.is_empty() {
        return None;
    }
    unproven(&g)?;
    let small = (SMALL.iter()).filter_map(|&(size, most)| Some((resized(m, src, size)?, most)));
    let mut runs = std::iter::once((g, MOST)).chain(small);
    let (g, _) = runs.find(|(g, most)| work(g) <= *most)?;
    let token = match train.data.iter().all(|(_, file)| file.ends_with(".txt")) {
        true => "letter",
        false => "token",
    };
    Some(warning(&g, leak(&g)??, token))
}

/// Fails unless the proof settles that no guess of the model of `m` reads a
/// later token or another row, for a run whose score has to hold. A run of
/// the model with random weights shows less: weights can open the way to a
/// later token only after the last step. The proof covers finite values, see
/// [`Trainer::score_finite`](crate::Trainer::score_finite).
pub fn peek_proof(m: &Module) -> Result<(), Diagnostic> {
    let g = m.graph.eval_mode();
    let Some((n, why)) = unproven(&g) else {
        return Ok(());
    };
    let what = format!(
        "this step {why}, so frugl cannot prove that each guess reads only the tokens before it \
         in its row"
    );
    let fix = "write attention as `softmax(causal_mask(scores), -1) @ v` with the scale inside \
               the scores, read earlier places with `shift` or `decay_mul` and keep `B`, `T` \
               and the heads in axes of their own or fold `B` and `T` into `B * T`";
    Err(Diagnostic::new(place(&g, n), what).with_note(None, fix))
}

/// The first node of `g` where the proof ends that no guess reads a later
/// token, if it does, and why.
fn unproven(g: &Graph) -> Option<(NodeId, String)> {
    let need = kv::needed(g, [g.output("loss")?]);
    let mut guesses = (g.nodes.iter().zip(&need))
        .filter(|(n, need)| **need && matches!(n.op, Op::SoftmaxXent { .. }));
    guesses.find_map(|(n, _)| match input(g, n.args[1]) {
        Some("tgt") => kv::causal(g, n.args[0]).err(),
        _ => Some((n.args[1], "gives answers that are not `batch.tgt`".into())),
    })
}

/// Where node `n` of `g` is in the program.
fn place(g: &Graph, n: NodeId) -> Span {
    (g.node(n).origin.span).map_or(Span::default(), |s| Span { lo: s.lo, hi: s.hi })
}

/// The warning for a leak through node `n`: the cross entropy that asks for
/// a token the model has seen, or the softmax that shows it.
fn warning(g: &Graph, n: NodeId, token: &str) -> Diagnostic {
    let node = g.node(n);
    let span = place(g, n);
    let reads = |n: NodeId, name: &str| {
        let need = kv::needed(g, [n]);
        (0..need.len()).any(|k| need[k] && input(g, NodeId(k as u32)) == Some(name))
    };
    let loss = matches!(node.op, Op::SoftmaxXent { .. });
    if loss && (reads(node.args[0], "tgt") || reads(node.args[1], "idx")) {
        let what = format!(
            "this loss asks for a {token} that your model has already read, so it learns to \
             repeat and the text will be nonsense"
        );
        let fix = "write `cross_entropy(forward(model, batch.idx), batch.tgt)`";
        return Diagnostic::new(span, what).with_note(None, fix);
    }
    let what = format!(
        "your model can see the {token}s it has to guess, so the loss will look good and the \
         text will be nonsense"
    );
    let fix = match loss {
        true => format!(
            "some step of the model reads later {token}s too. Read only the ones up to each \
             place, as `softmax(causal_mask(...), -1)`, `shift` and `decay_mul` do"
        ),
        false => "write `softmax(causal_mask(...), -1)`, with the mask inside the softmax".into(),
    };
    Diagnostic::new(span, what).with_note(None, fix)
}

/// The name of the input that node `n` is.
fn input(g: &Graph, n: NodeId) -> Option<&str> {
    match g.node(n).op {
        Op::Input(i) => Some(&g.inputs[i as usize].name),
        _ => None,
    }
}

/// The graph of program `src` with another batch and context and with two
/// layers, as far as constants hold them. An `if` has to pick the same block
/// in each call and layer as in `m`. So a program with one keeps its layers,
/// and also its context or its batch where they change what an `if` picks.
fn resized(m: &Module, src: &str, size: [i64; 2]) -> Option<Graph> {
    let prog = parse(src).ok()?;
    let choices = !m.choices.is_empty();
    let mut sizes = Vec::new();
    for item in &prog.items {
        if let Item::Fn(f) = item {
            sizes.extend(f.body.stmts.iter().filter_map(|s| match &s.kind {
                StmtKind::For { hi, .. } if !choices => Some((&hi.kind, 2)),
                _ => None,
            }));
        }
        let Item::Train(train) = item else { continue };
        for clause in &train.clauses {
            if let ClauseKind::Data(sources) = &clause.kind
                && let ExprKind::Call(_, args) = &sources[0].1.kind
            {
                sizes.extend(args[1..].iter().map(|a| &a.value.kind).zip(size));
            }
        }
    }
    let small = |sizes: &[(&ExprKind, i64)]| {
        let mut small = prog.clone();
        for item in &mut small.items {
            if let Item::Const(c) = item {
                let name = ExprKind::Name(c.name.name.clone());
                if let Some((_, n)) = sizes.iter().find(|(e, _)| **e == name) {
                    c.value.kind = ExprKind::Int(*n);
                }
            }
        }
        let small = compile_program(src, small).ok()?;
        (small.choices == m.choices).then(|| small.graph.eval_mode())
    };
    small(&sizes).or_else(|| {
        // `sizes` holds the batch and the context of each `data` line.
        (0..2).filter(|_| choices).find_map(|k| {
            let one: Vec<_> = sizes.iter().skip(k).step_by(2).copied().collect();
            small(&one)
        })
    })
}

/// About how many multiplications a run of `g` takes, with the random
/// numbers for its weights.
fn work(g: &Graph) -> usize {
    let of = |n: &Node| {
        let x = n.args.first().map(|&x| &g.ty(x).shape);
        n.ty.elems()
            * match (&n.op, x) {
                (Op::MatMul { ta, .. }, Some(x)) => x[x.len() - 1 - *ta as usize],
                (Op::DecayMul { .. } | Op::DecaySolve { .. }, Some(x)) => x[x.len() - 1],
                (Op::Conv2d { .. }, _) => g.ty(n.args[1]).shape[1..].iter().product(),
                _ => 1,
            }
    };
    g.nodes.iter().map(of).sum()
}

/// The place where the model of `g` sees a token that it has to guess: the
/// first softmax that gives weight to a later place, or else the cross
/// entropy. `Some(None)` if it sees none and `None` if the run fails.
///
/// Every node has a value for each text: the text as it is, the text with
/// other tokens in its first row from a place on, for each place in
/// `changed`, and the text as it is with another loss for each guess that saw
/// too much. The last one tells whether such a guess counts.
///
/// The other tokens are none that the text has. So the largest number of a
/// text moves too, which a single token or one that is there already may leave
/// as it is.
fn leak(g: &Graph) -> Option<Option<NodeId>> {
    let loss = g.output("loss")?;
    let need = kv::needed(g, [loss]);
    let nodes = || g.nodes.iter().enumerate().filter(|(i, _)| need[*i]);
    let [b, t] = g.inputs.iter().find(|i| i.name == "tgt")?.ty.shape[..] else {
        return None;
    };
    let classes = nodes().filter_map(|(_, n)| match n.op {
        Op::SoftmaxXent { classes } => Some(classes),
        _ => None,
    });
    let half = (classes.min()? / 2).max(1);
    let mut changed = vec![t / 2, t - 1, t];
    changed.dedup();
    let texts = changed.len() + 2;
    let mut last = vec![0; need.len()];
    nodes().for_each(|(i, n)| n.args.iter().for_each(|a| last[a.index()] = i));

    let mut vals: Vec<Vec<Rc<Tensor<f32>>>> = vec![Vec::new(); need.len()];
    let (mut softmax, mut guess) = (None, None);
    // A param or a scalar, such as the step number, is the same for every
    // text.
    let fixed = |n: &Node| matches!(n.op, Op::Param(_) | Op::Scalar(_));
    for (i, n) in nodes().filter(|(_, n)| !fixed(n)) {
        let id = NodeId(i as u32);
        for &a in &n.args {
            if vals[a.index()].is_empty() {
                let same = Rc::new(weights(&g.node(a).ty, a.0));
                vals[a.index()] = vec![same; texts];
            }
        }
        let mut out: Vec<Rc<Tensor<f32>>> = Vec::new();
        for k in 0..texts {
            let args: Vec<_> = n.args.iter().map(|a| &vals[a.index()]).collect();
            if k > 0 && !args.is_empty() && args.iter().all(|a| Rc::ptr_eq(&a[0], &a[k])) {
                out.push(out[0].clone());
                continue;
            }
            let v = match input(g, id) {
                Some("mask" | "adv" | "reward" | crate::grams::INPUT) => {
                    Tensor::full(&n.ty.shape[..], 1.0)
                }
                Some(_) => {
                    let at = changed.get(k.wrapping_sub(1));
                    let other = |p| p <= t && at.is_some_and(|&at| p >= at);
                    let token = |p| (p * 7 + 3) % half + other(p) as usize * half;
                    let tokens = places(g, id, t)?.into_iter().map(|p| token(p) as f32);
                    Tensor::new([b, t], tokens.collect())
                }
                None => {
                    let args: Vec<_> = args.iter().map(|a| &*a[k]).collect();
                    eval_op(&n.op, &args, &n.ty).ok()?
                }
            };
            let same = out.first().filter(|first| first.data == v.data).cloned();
            out.push(same.unwrap_or_else(|| Rc::new(v)));
        }
        if matches!(n.op, Op::Softmax) && softmax.is_none() && n.ty.shape.ends_with(&[t, t]) {
            let later = |(k, w): (usize, &f32)| k % t > k / t % t && *w > 1e-6;
            let mut weights = out[0].data.iter().enumerate();
            softmax = weights.any(later).then_some(id);
        }
        if matches!(n.op, Op::SoftmaxXent { .. }) {
            let (logits, targets) = (&vals[n.args[0].index()], places(g, n.args[1], t)?);
            let width = logits[0].data.len() / targets.len();
            let mut other = (*out[0]).clone();
            for (at, text) in changed.iter().zip(&logits[1..]) {
                let rows = (logits[0].data.chunks(width)).zip(text.data.chunks(width));
                for (k, (x, y)) in rows.enumerate() {
                    if targets[k] <= *at && differ(x, y) {
                        other.data[k] += 1e6;
                        guess = guess.or(Some(id));
                    }
                }
            }
            out[texts - 1] = Rc::new(other);
        }
        vals[i] = out;
        for a in n.args.iter().filter(|a| last[a.index()] == i) {
            vals[a.index()] = Vec::new();
        }
    }
    let out = &vals[loss.index()];
    if !differ(&out[0].data, &out[texts - 1].data) {
        return Some(None);
    }
    Some(Some(softmax.or(guess)?))
}

/// Whether the numbers differ by more than rounding does. Numbers far below
/// 1 are what it leaves of a 0.
fn differ(x: &[f32], y: &[f32]) -> bool {
    let most = x.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    x.iter().zip(y).any(|(x, y)| (x - y).abs() > 1e-4 * most)
}

/// Random weights of type `ty`. Their size keeps that of what they multiply
/// about the same.
fn weights(ty: &TensorType, seed: u32) -> Tensor<f32> {
    let width = ty.shape.last().filter(|_| ty.rank() > 1).map_or(1, |&n| n);
    let scale = (3.0 / width as f32).sqrt() / (1u32 << 31) as f32;
    let mut x = seed.wrapping_mul(0x9E37_79B9) | 1;
    let next = |_| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x as i32 as f32 * scale
    };
    Tensor::new(&ty.shape[..], (0..ty.elems()).map(next).collect())
}

/// The place in the text of each target of node `n`, which only moves the
/// inputs. The rows of the text with `t + 1` tokens follow one another.
fn places(g: &Graph, n: NodeId, t: usize) -> Option<Vec<usize>> {
    let node = g.node(n);
    if let Some(name) = input(g, n) {
        let from = match name {
            "idx" => 0,
            "tgt" => 1,
            _ => return None,
        };
        let place = |k| k / t * (t + 1) + k % t + from;
        return Some((0..node.ty.elems()).map(place).collect());
    }
    let (Op::Reshape | Op::Permute(_) | Op::Slice { .. }) = node.op else {
        return None;
    };
    let x = places(g, node.args[0], t)?;
    let x = x.iter().map(|&p| p as f32).collect();
    let x = Tensor::new(&g.ty(node.args[0]).shape[..], x);
    let out = eval_op(&node.op, &[&x], &node.ty).ok()?;
    Some(out.data.iter().map(|&p| p as usize).collect())
}
