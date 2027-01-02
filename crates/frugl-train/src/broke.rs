//! The place in the program where a training step broke.
//!
//! The steps of a run give the same bits when they run again, so a run keeps
//! nothing for this and costs nothing while its loss stays finite. It ends
//! after the first step whose loss is not. The caller then runs the steps
//! before that one again, from where the run started, and gives
//! [`Trainer::explain`] the params and optimizer state of two steps before
//! it. `explain` runs the last two steps in the interpreter until a loss, a
//! param or an optimizer state is not finite. From there it walks back through
//! the values that are not finite to the one that was computed from finite
//! ones. An infinity that harms nothing, such as one in a mask, is never on
//! that way. The step before the broken loss is checked too, since its loss
//! can be finite while its gradients are not.

use crate::data::Rng;
use crate::encoder::Values;
use crate::{Batches, Inputs, Source, Trainer};
use frugl_front::{Diagnostic, Span};
use frugl_interp::{Env, Float, Tensor, eval_while};
use frugl_ir::{BinaryOp, DType, Graph, Init, NodeId, Op, ParamSource, Persistent, Phase, UnaryOp};
use std::time::Duration;

/// The largest f32.
const F32_MAX: f64 = 3.4028234663852886e38;

/// The gain of a matmul by a param above which [`Trainer::explain`] blames
/// the param's size for an overflow in step 1. A layer of gain `g` makes
/// values `g` times larger, so a few such layers in a row overflow.
const GAIN: f64 = 4.0;

/// How much the loss has to have grown before an overflow for
/// [`Trainer::explain`] to blame the size of the optimizer's steps.
const GROWN: f64 = 1000.0;

/// How much larger a value of the data has to be than those of the other rows
/// of its batch for [`Trainer::explain`] to blame its row.
const OUTLIER: f64 = 1e6;

/// The floating-point operations a second that [`Trainer::explain_cost`]
/// counts with, as measured for the interpreter on one core of a Xeon.
const RATE: f64 = 0.9e9;

/// The value of a step that broke its loss or an update.
struct Broken {
    step: u64,
    node: NodeId,
    /// The element that is not finite.
    at: usize,
    /// What the element is, NaN or infinite.
    what: &'static str,
}

impl Trainer {
    /// Finds where step `k` of a run with `seed` broke, whose loss or whose
    /// params are not finite. `env` holds the params and optimizer state after step `from`,
    /// which is `k - 2` or the step the run started after if that is later.
    /// `losses` are those of the steps of the run up to `k`, the last one
    /// that of `k`. `src` is the program. The diagnostic names the first
    /// value that broke, or the line that made it break if that is another
    /// one, says which row of data it came from and what to write. `go` is
    /// asked after each value and ends the search with its error.
    #[allow(clippy::too_many_arguments)]
    pub fn explain<F: Float>(
        &self,
        env: &mut Env<F>,
        seed: u64,
        from: u64,
        k: u64,
        losses: &[f64],
        src: &str,
        go: &dyn Fn() -> Result<(), String>,
    ) -> Result<Diagnostic, String> {
        self.set_values(env, seed)?;
        let mut at = self.batches(seed, from);
        for step in from + 1..=k {
            for j in 1..=self.accumulate {
                let before = at.clone();
                let batch = self.next_batch(&mut at);
                let rows = (&before, &at, &batch);
                let checked = |g: &Graph, env: &mut Env<F>| {
                    self.checked(g, env, step, rows, (losses, k), src, go)
                };
                if self.when.runs(step) {
                    let g = self.bind(env, seed, step, (j, j as f64), &batch)?;
                    if let Some(found) = checked(g, env)? {
                        return Ok(found);
                    }
                }
                if j < self.accumulate {
                    continue;
                }
                for p in self.parts.iter().filter(|p| p.runs(step)) {
                    if let Some(found) =
                        self.on_part(p, env, (step, seed), Some(&batch), checked)?
                    {
                        return Ok(found);
                    }
                }
            }
        }
        Err(format!(
            "frugl ran steps {} to {k} again in its interpreter and the loss and the params \
             stayed finite. If they break only in the compiled step, whose sums of products add in another \
             order, train with --backend interp to find the value that breaks there",
            from + 1
        ))
    }

    /// Runs `g`, a graph of step `step`, on `env` and gives the diagnostic of
    /// the first value of it that breaks.
    #[allow(clippy::too_many_arguments)]
    fn checked<F: Float>(
        &self,
        g: &Graph,
        env: &mut Env<F>,
        step: u64,
        rows: (&Batches, &Batches, &Inputs),
        (losses, k): (&[f64], u64),
        src: &str,
        go: &dyn Fn() -> Result<(), String>,
    ) -> Result<Option<Diagnostic>, String> {
        let ends = ends(g);
        let mut found = None;
        let vals = eval_while(g, env, |vals| {
            go()?;
            let i = vals.len() - 1;
            if let Op::Param(p) = g.nodes[i].op
                && !vals[i].data.iter().all(finite)
            {
                return Err(format!(
                    "`{}` was NaN or infinite before step {step}, so an earlier step broke \
                             it",
                    g.params[p as usize].name
                ));
            }
            // A state may hold an infinity on purpose from its start.
            let kept = |s: Option<NodeId>| {
                (s.and_then(|s| vals.get(s.index()))).is_some_and(|v| !v.data.iter().all(finite))
            };
            let breaks = ends[i].is_some_and(|before| !kept(before));
            if breaks {
                found = vals[i].data.iter().position(|x| !finite(x));
            }
            Ok(found.is_none())
        })
        .map_err(|e| e.0)?;
        if let Some(at_) = found {
            let batch_at = batch_axes(g, self.shape[0]);
            let end = NodeId(vals.len() as u32 - 1);
            let (node, at_) = origin(g, &vals, &batch_at, end, at_);
            let what = match vals[node.index()].data[at_].to_f64().is_nan() {
                true => "NaN",
                false => "infinite",
            };
            let b = Broken {
                step,
                node,
                at: at_,
                what,
            };
            return Ok(Some(self.report(g, &vals, &b, rows, losses, k, src)));
        }
        for u in &g.updates {
            let name = match u.target {
                Persistent::Param(i) => &g.params[i as usize].name,
                Persistent::State(i) => &g.states[i as usize].name,
            };
            let v = vals[u.value.index()].clone();
            env.set(g, name, v).map_err(|e| e.0)?;
        }
        Ok(None)
    }

    /// About how long [`Trainer::explain`] takes for the steps after `from`
    /// up to `k` and how many bytes of values it holds at once.
    pub fn explain_cost<F: Float>(&self, from: u64, k: u64) -> (Duration, u64) {
        let batches = (k - from).saturating_mul(self.accumulate as u64);
        let more = self
            .parts
            .iter()
            .map(|p| frugl_plan::flops(&p.graph))
            .sum::<u64>();
        let flops =
            frugl_plan::flops(&self.step) as f64 * batches as f64 + more as f64 * (k - from) as f64;
        let elems = (self.step.nodes.iter()).fold(0u64, |sum, n| {
            sum.saturating_add(
                n.ty.shape
                    .iter()
                    .fold(1, |a, &d| a.saturating_mul(d as u64)),
            )
        });
        // Longer than any run, and short enough for a `Duration`.
        let time = Duration::from_secs_f64((flops / RATE).min(1e12));
        (time, elems.saturating_mul(size_of::<F>() as u64))
    }

    /// What the losses and the data say about a run with `seed` whose loss
    /// broke at step `k`, without running a step again. `losses` are those
    /// of [`Trainer::explain`].
    pub fn seen(&self, seed: u64, k: u64, losses: &[f64]) -> Vec<String> {
        let mut seen = Vec::new();
        if let Some(grown) = grown(losses, k) {
            let lr = self.values.iter().find(|v| v.0 == "lr");
            let lr = lr.map_or(String::new(), |(_, lr)| {
                format!(", such as `lr = {}`", num(lr / 10.0))
            });
            let mut c = grown.chars();
            let first = c.next().map(|c| c.to_ascii_uppercase());
            seen.push(format!(
                "{}{} before that. Try smaller steps of the optimizer{lr}",
                first.unwrap_or_default(),
                c.as_str()
            ));
        }
        let (name, Source::Columns(all)) = &self.sources[0] else {
            return seen;
        };
        let rows = self.shape[0];
        let mut at = self.batches(seed, k - 1);
        for _ in 0..self.accumulate {
            let batch = self.next_batch(&mut at);
            let odd = (0..rows).find_map(|r| self.outlier(&batch, r).map(|o| (r, o)));
            if let Some((r, (column, own, others))) = odd {
                let i = (at.drawn as usize - 1) % all.len().div_ceil(rows);
                seen.push(format!(
                    "Row {} of `{name}`, counted from 0, holds {} in `{column}`, while the other \
                     rows of its batch hold at most {}",
                    at.order[i * rows + r],
                    num(own),
                    num(others)
                ));
                break;
            }
        }
        seen
    }

    /// The diagnostic for the value `b` of `g`, whose values are `vals`, as
    /// [`Trainer::explain`] gives it.
    #[allow(clippy::too_many_arguments)]
    fn report<F: Float>(
        &self,
        g: &Graph,
        vals: &[Tensor<F>],
        b: &Broken,
        rows: (&Batches, &Batches, &Inputs),
        losses: &[f64],
        k: u64,
        src: &str,
    ) -> Diagnostic {
        let node = g.node(b.node);
        let span = place(g, b.node);
        let arg = |i: usize| vals[node.args[i].index()].data[b.at].to_f64();
        // What the program wrote for the argument of a call such as
        // `log(1.0 - p)`, and for the two sides of `/`.
        let code = (!span.in_part() && span.hi as usize <= src.len()).then(|| span.text(src));
        let inner = code
            .and_then(|c| Some(c[c.find('(')? + 1..c.strip_suffix(')')?.len()].trim()))
            .unwrap_or("x");
        let (num_, den) = code.and_then(divided).unwrap_or(("x", "y"));
        let at = format!("step {}: ", b.step);
        let data = node.args.iter().find_map(|&a| match g.node(a).op {
            Op::Input(i) if !vals[a.index()].data.iter().all(finite) => Some(i),
            _ => None,
        });
        let (what, fix): (String, String) = match &node.op {
            _ if data.is_some() => (
                format!(
                    "`batch.{}` holds a value that is NaN or infinite",
                    data.map_or("", |i| &g.inputs[i as usize].name)
                ),
                "fix or drop that row".into(),
            ),
            Op::Unary(UnaryOp::Log) => (
                format!(
                    "`log` of {} is {}",
                    num(arg(0)),
                    num(vals[b.node.index()].data[b.at].to_f64())
                ),
                format!("write `log(max({inner}, 1e-12))`"),
            ),
            // The gradient of `log` divides by its argument.
            Op::Binary(BinaryOp::Div)
                if arg(1) == 0.0
                    && node.origin.phase == Phase::Backward
                    && code.is_some_and(|c| c.starts_with("log(")) =>
            {
                (
                    "the gradient of `log` at 0 divides by 0".into(),
                    format!("write `log(max({inner}, 1e-12))`"),
                )
            }
            Op::Binary(BinaryOp::Div) if arg(1) == 0.0 => (
                format!("`/` divides {} by 0", num(arg(0))),
                format!("write `{num_} / max({den}, 1e-12)`"),
            ),
            Op::Unary(UnaryOp::Recip) if arg(0) == 0.0 => (
                "`recip` of 0 is infinite".into(),
                format!("write `recip(max({inner}, 1e-12))`"),
            ),
            Op::Unary(op @ (UnaryOp::Rsqrt | UnaryOp::Sqrt)) => {
                let name = if *op == UnaryOp::Rsqrt {
                    "rsqrt"
                } else {
                    "sqrt"
                };
                (
                    format!("`{name}` of {} is {}", num(arg(0)), b.what),
                    format!("add a small number, as in `{name}({inner} + 1e-5)`"),
                )
            }
            Op::Cast if node.ty.dtype != DType::F32 => (
                format!(
                    "{} does not fit in {}, whose largest number is {}",
                    num(arg(0)),
                    node.ty.dtype,
                    num(largest(node.ty.dtype))
                ),
                format!(
                    "keep it in f32 or make it smaller before `as {}`",
                    node.ty.dtype
                ),
            ),
            Op::Softmax => (
                "every place of a row is -inf, so `softmax` divides 0 by 0".into(),
                "give the places a row must not see a large negative number such as -1e9 in place \
                 of -inf, or leave rows that see nothing out"
                    .into(),
            ),
            Op::Unary(UnaryOp::Exp) => (
                format!("`exp` of {} is larger than the largest f32", num(arg(0))),
                "subtract the largest value of a row first, as `softmax` and `cross_entropy` do"
                    .into(),
            ),
            op => (
                format!(
                    "`{}` gives {} from {}",
                    op.name(),
                    b.what,
                    match node.args.len() {
                        0 => "nothing".into(),
                        _ => largest_of(node.args.iter().map(|a| &vals[a.index()])),
                    }
                ),
                "make the values smaller before they reach this place".into(),
            ),
        };
        // A sum of finite values is NaN only if some of its terms overflowed.
        let sums = matches!(
            node.op,
            Op::MatMul { .. } | Op::MatMulAdd { .. } | Op::Reduce { .. }
        );
        let all_finite = || (node.args.iter()).all(|a| vals[a.index()].data.iter().all(finite));
        let overflow = match b.what {
            "infinite" => {
                sums || matches!(
                    node.op,
                    Op::Binary(BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Pow)
                        | Op::Unary(UnaryOp::Exp)
                )
            }
            _ => sums && all_finite(),
        };
        let row = self.row_of(g, b, rows);
        let mut d = Diagnostic::new(span, format!("{at}{what}"));
        if overflow
            && let Some(row) = &row
            && let Some((column, own, others)) = self.outlier(rows.2, row.r)
        {
            return d
                .with_note(
                    None,
                    format!(
                        "it comes from {}, whose `{column}` holds {}, while the other rows of the \
                         batch hold at most {}",
                        row.what,
                        num(own),
                        num(others)
                    ),
                )
                .with_note(None, "fix or drop that row");
        }
        if overflow
            && b.step == 1
            && let Some((p, gain)) = self.too_large(g, vals, b.node)
        {
            let decl = self.declared(&p).unwrap_or(span);
            let fix = match self.std_of(&p) {
                Some(std) => format!(
                    "write `normal({})`, which is {gain:.0} times smaller",
                    num(std / gain)
                ),
                None => format!("start it {gain:.0} times smaller"),
            };
            return Diagnostic::new(
                decl,
                format!(
                    "step 1: each matmul by `{p}` makes the values about {gain:.0} times larger, \
                     until they pass the largest f32"
                ),
            )
            .with_note(Some(span), format!("the first value that broke: {what}"))
            .with_note(None, fix);
        }
        if overflow && let Some(grown) = grown(losses, k) {
            let lr = self.values.iter().find(|v| v.0 == "lr");
            let fix = match lr {
                Some((_, lr)) => format!("try `lr = {}`", num(lr / 10.0)),
                None => "make the steps of the optimizer smaller".into(),
            };
            let grown = format!("{grown} and then broke, so the optimizer's steps are too large");
            let note = format!("the first value that broke: {what}");
            return match self.optimizer_at {
                Some(s) => Diagnostic::new(Span { lo: s.lo, hi: s.hi }, format!("{at}{grown}"))
                    .with_note(Some(span), note)
                    .with_note(None, fix),
                None => d.with_note(None, grown).with_note(None, fix),
            };
        }
        if let Some(row) = row {
            d = d.with_note(None, format!("it comes from {}", row.what));
        }
        d.with_note(None, fix)
    }

    /// Where the batch row of the element of `b` came from in the data, if
    /// the element was computed from one row only.
    fn row_of(
        &self,
        g: &Graph,
        b: &Broken,
        (before, after, _): (&Batches, &Batches, &Inputs),
    ) -> Option<Row> {
        if g.node(b.node).origin.phase != Phase::Forward {
            return None;
        }
        let rows = self.shape[0];
        let r = batch_axes(g, rows)[b.node.index()].row(g, b.node, b.at)?;
        let (name, source) = &self.sources[0];
        let what = match source {
            Source::Columns(all) => {
                let i = (after.drawn as usize - 1) % all.len().div_ceil(rows);
                format!(
                    "row {} of `{name}`, counted from 0",
                    after.order[i * rows + r]
                )
            }
            Source::Tokens(all) => {
                let t = self.shape[1];
                let mut rng = Rng(before.rng.0);
                let starts: Vec<usize> = (0..=r).map(|_| rng.below(all.len() - t)).collect();
                let (from, to) = (starts[r], starts[r] + t);
                let text = (self.vocab.as_ref())
                    .map(|v| v.decode(&(from..to).map(|i| all.get(i)).collect::<Vec<_>>()));
                match text {
                    Some(text) => format!("the tokens {from} to {to} of `{name}`, {text:?}"),
                    None => format!("the tokens {from} to {to} of `{name}`"),
                }
            }
            _ => return None,
        };
        Some(Row { r, what })
    }

    /// The column of `batch` that holds a value in row `row` that is
    /// [`OUTLIER`] times larger than any of the other rows, with the largest
    /// value of the row and that of the others.
    fn outlier(&self, batch: &Inputs, row: usize) -> Option<(&str, f64, f64)> {
        let Inputs::Columns(values) = batch else {
            return None;
        };
        for ((name, _), v) in self.columns.iter().zip(values) {
            let Values::F32(v) = v else { continue };
            let per = v.len() / self.shape[0];
            let most =
                |r: usize| (v[r * per..][..per].iter()).fold(0f64, |m, x| m.max(x.abs() as f64));
            let own = most(row);
            let others = (0..self.shape[0])
                .filter(|&r| r != row)
                .map(most)
                .fold(0f64, f64::max);
            if own > OUTLIER * others.max(1e-30) {
                return Some((name, own, others));
            }
        }
        None
    }

    /// The param that a matmul before node `n` multiplies by with the largest
    /// gain, its size times the square root of the length of the sum, if
    /// that is above [`GAIN`].
    fn too_large<F: Float>(
        &self,
        g: &Graph,
        vals: &[Tensor<F>],
        n: NodeId,
    ) -> Option<(String, f64)> {
        let mut seen = vec![false; g.nodes.len()];
        let mut todo = vec![n];
        let mut best: Option<(String, f64)> = None;
        while let Some(m) = todo.pop() {
            if std::mem::replace(&mut seen[m.index()], true) {
                continue;
            }
            let node = g.node(m);
            todo.extend(&node.args);
            let (Op::MatMul { ta, tb } | Op::MatMulAdd { ta, tb }) = node.op else {
                continue;
            };
            for (i, flip) in [(0, !ta), (1, tb)] {
                let Some(p) = param_under(g, node.args[i]) else {
                    continue;
                };
                let shape = &g.node(node.args[i]).ty.shape;
                let k = match flip {
                    true => shape[shape.len() - 1],
                    false => shape[shape.len() - 2],
                };
                let gain = std_of(vals_of(g, vals, &p)) * (k as f64).sqrt();
                if gain > GAIN && best.as_ref().is_none_or(|b| gain > b.1) {
                    best = Some((p, gain));
                }
            }
        }
        best.map(|(p, gain)| (root(&p).to_string(), gain))
    }

    /// Where the model declares param `p`.
    fn declared(&self, p: &str) -> Option<Span> {
        let i = self.fwd.params.iter().position(|x| x.name == p)?;
        let n = (self.fwd.nodes.iter()).position(|n| n.op == Op::Param(i as u32))?;
        Some(place(&self.fwd, NodeId(n as u32)))
    }

    /// The size of the values that param `p` starts from, if it is drawn
    /// from a normal distribution.
    fn std_of(&self, p: &str) -> Option<f64> {
        match self.fwd.params.iter().find(|x| x.name == p)?.source {
            ParamSource::Init(Init::Normal { std }) => Some(std),
            ParamSource::Init(Init::Uniform { most }) => Some(most),
            _ => None,
        }
    }
}

/// A row of a batch and where it came from in the data.
struct Row {
    r: usize,
    what: String,
}

fn finite<F: Float>(x: &F) -> bool {
    x.to_f64().is_finite()
}

/// For each node of `g` that is the loss or the new value of a param or
/// state, the node of that state's old value if there is one.
fn ends(g: &Graph) -> Vec<Option<Option<NodeId>>> {
    let mut ends = vec![None; g.nodes.len()];
    for o in g.outputs.iter().filter(|o| o.name == "loss") {
        ends[o.node.index()] = Some(None);
    }
    for u in &g.updates {
        let old = match u.target {
            Persistent::Param(i) => Op::Param(i),
            Persistent::State(i) => Op::State(i),
        };
        let old = g.nodes.iter().position(|n| n.op == old);
        ends[u.value.index()] = Some(old.map(|i| NodeId(i as u32)));
    }
    ends
}

/// The value that made element `at` of node `n` of `g` not finite, and its
/// element: the last one on the way back that no other value explains. That
/// is the first one that reads the data if the data is not finite.
/// `rows` are the [`batch_axes`] of `g`.
fn origin<F: Float>(
    g: &Graph,
    vals: &[Tensor<F>],
    rows: &[Rows],
    mut n: NodeId,
    mut at: usize,
) -> (NodeId, usize) {
    let meant = meant(g, &vals[..=n.index()]);
    loop {
        let node = g.node(n);
        let v = |a: NodeId, i: usize| vals[a.index()].data[i].to_f64();
        // The elements of an arg that element `at` was computed from.
        let same = matches!(
            node.op,
            Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast | Op::Reshape | Op::Dropout { .. }
        );
        let row = rows[n.index()].row(g, n, at);
        let picked = (node.op == Op::Where).then(|| match v(node.args[0], at) {
            0.0 => node.args[2],
            _ => node.args[1],
        });
        let last = *node.ty.shape.last().unwrap_or(&1);
        let bad = |a: NodeId, is: &dyn Fn(f64) -> bool| -> Option<usize> {
            let data = &vals[a.index()].data;
            if picked.is_some_and(|p| p != a) {
                return None;
            }
            match node.op {
                // A step number or a mask with fewer elements stands for all.
                _ if same && data.len() == node.ty.elems() => is(v(a, at)).then_some(at),
                Op::Gather { axis } if a == node.args[0] => {
                    let i = gathered(g, n, axis, at, |j| v(node.args[1], j) as usize);
                    is(v(a, i)).then_some(i)
                }
                Op::Softmax => {
                    let from = at / last * last;
                    (from..from + last).find(|&i| is(v(a, i)))
                }
                _ => (0..data.len()).find(|&i| {
                    let of = || rows[a.index()].row(g, a, i);
                    is(data[i].to_f64()) && (row.is_none() || of().is_none_or(|r| Some(r) == row))
                }),
            }
        };
        // A row of only -inf breaks the softmax itself.
        let only_nan_or_inf = node.op == Op::Softmax;
        let next = |is: &dyn Fn(f64) -> bool| {
            (node.args.iter())
                .filter(|a| !meant[a.index()] && !matches!(g.node(**a).op, Op::Input(_)))
                .find_map(|&a| Some((a, bad(a, is)?)))
        };
        let next = next(&|x| x.is_nan())
            .or_else(|| next(&|x| x == f64::INFINITY))
            .or_else(|| next(&|x| x == f64::NEG_INFINITY && !only_nan_or_inf));
        match next {
            Some(next) => (n, at) = next,
            None => return (n, at),
        }
    }
}

/// The element of the table that element `at` of the gather `n` over `axis`
/// read, where `index` gives the elements of its indices.
fn gathered(g: &Graph, n: NodeId, axis: usize, at: usize, index: impl Fn(usize) -> usize) -> usize {
    let [table, idx] = [0, 1].map(|i| g.ty(g.node(n).args[i]));
    let after: usize = table.shape[axis + 1..].iter().product();
    let (outer, each) = (at / after, idx.elems());
    (outer / each * table.shape[axis] + index(outer % each)) * after + at % after
}

/// Whether each of the first nodes of `g`, with the values `vals`, is
/// infinite only where the program says so, as in a mask of -inf.
fn meant<F: Float>(g: &Graph, vals: &[Tensor<F>]) -> Vec<bool> {
    let mut meant: Vec<bool> = Vec::with_capacity(vals.len());
    let mut fine: Vec<bool> = Vec::with_capacity(vals.len());
    for (n, v) in g.nodes.iter().zip(vals) {
        let ok = v.data.iter().all(finite);
        let nan = || v.data.iter().any(|x| x.to_f64().is_nan());
        let mut broken = n.args.iter().filter(|a| !fine[a.index()]).peekable();
        let from = broken.peek().is_some();
        let on_purpose = (n.op.leaf().is_some() && !matches!(n.op, Op::Input(_)))
            || matches!(n.op, Op::Const(_) | Op::CausalMask { .. })
            || from;
        meant.push(!ok && on_purpose && broken.all(|a| meant[a.index()]) && !nan());
        fine.push(ok);
    }
    meant
}

/// Where the rows of the batch are in the value of a node.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Rows {
    /// The value does not depend on the batch.
    None,
    /// The element at index `i` of `axis` was computed from row
    /// `i / inner % rows` only.
    On {
        axis: usize,
        inner: usize,
        rows: usize,
    },
    /// An element was computed from more than one row, or nobody knows.
    Mixed,
}

impl Rows {
    /// The row that element `at` of node `n` of `g` was computed from.
    fn row(self, g: &Graph, n: NodeId, at: usize) -> Option<usize> {
        let Rows::On { axis, inner, rows } = self else {
            return None;
        };
        let after: usize = g.node(n).ty.shape[axis + 1..].iter().product();
        Some(at / after / inner % rows)
    }

    /// The same rows on the axis that `f` gives for theirs.
    fn moved(self, f: impl Fn(usize) -> Option<usize>) -> Rows {
        match self {
            Rows::On { axis, inner, rows } => {
                f(axis).map_or(Rows::Mixed, |axis| Rows::On { axis, inner, rows })
            }
            other => other,
        }
    }

    /// The rows of a value whose elements read `self` and `other`.
    fn and(self, other: Rows) -> Rows {
        match (self, other) {
            (Rows::None, x) | (x, Rows::None) => x,
            (a, b) if a == b => a,
            _ => Rows::Mixed,
        }
    }
}

/// The [`Rows`] of each node of `g`, whose inputs have the `rows` rows of the
/// batch on their first axis.
fn batch_axes(g: &Graph, rows: usize) -> Vec<Rows> {
    let mut all: Vec<Rows> = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let of = |i: usize| all[n.args[i].index()];
        let shape = |i: usize| &g.node(n.args[i]).ty.shape;
        let out = &n.ty.shape;
        let each = || (0..n.args.len()).fold(Rows::None, |s, i| s.and(of(i)));
        let r = match &n.op {
            Op::Input(_) if out.first() == Some(&rows) => Rows::On {
                axis: 0,
                inner: 1,
                rows,
            },
            Op::Input(_) => Rows::Mixed,
            _ if n.args.iter().all(|a| all[a.index()] == Rows::None) => Rows::None,
            Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast => each(),
            Op::Dropout { .. } => of(0),
            Op::CausalMask { .. } | Op::Softmax => {
                of(0).moved(|a| (a + 1 < out.len()).then_some(a))
            }
            Op::Reshape => reshaped(of(0), shape(0), out),
            Op::Permute(perm) => of(0).moved(|a| perm.iter().position(|&p| p == a)),
            Op::Broadcast => of(0).moved(|a| Some(a + out.len() - shape(0).len())),
            Op::Slice { .. } | Op::Pad { .. } => {
                of(0).moved(|a| (shape(0)[a] == out[a]).then_some(a))
            }
            Op::Concat { axis } => each().moved(|a| (a != *axis).then_some(a)),
            Op::Reduce { axes, keep, .. } => of(0).moved(|a| {
                let gone = axes.iter().filter(|&&x| x < a).count();
                let to = if *keep { a } else { a - gone };
                (!axes.contains(&a)).then_some(to)
            }),
            Op::MatMul { ta, tb } | Op::MatMulAdd { ta, tb } => {
                let side = |i: usize, flip: bool, to: usize| {
                    let rank = shape(i).len();
                    // The axis of the arg that the result keeps.
                    let kept = if flip { rank - 1 } else { rank - 2 };
                    of(i).moved(|a| match a {
                        a if a + 2 < rank => Some(a),
                        a if a == kept => Some(to),
                        _ => None,
                    })
                };
                let mut r = side(0, *ta, out.len() - 2).and(side(1, !*tb, out.len() - 1));
                if n.args.len() > 2 {
                    r = r.and(of(2));
                }
                r
            }
            Op::DecayMul { .. } | Op::DecaySolve { .. } => {
                each().moved(|a| (a + 2 < out.len()).then_some(a))
            }
            Op::Gather { axis } => {
                let table = of(0).moved(|a| match a {
                    a if a < *axis => Some(a),
                    a if a > *axis => Some(a - 1 + shape(1).len()),
                    _ => None,
                });
                table.and(of(1).moved(|a| Some(axis + a)))
            }
            Op::SoftmaxXent { .. } => each().moved(|a| (a < out.len()).then_some(a)),
            _ => Rows::Mixed,
        };
        all.push(r);
    }
    all
}

/// The rows `r` of a value of shape `from` after a reshape to `to`.
fn reshaped(r: Rows, from: &[usize], to: &[usize]) -> Rows {
    let Rows::On { axis, inner, rows } = r else {
        return r;
    };
    // How many elements in order have the same row.
    let same = inner * from[axis + 1..].iter().product::<usize>();
    let mut after = 1;
    for (axis, d) in to.iter().enumerate().rev() {
        if same.is_multiple_of(after) && (after * d).is_multiple_of(same * rows) {
            return Rows::On {
                axis,
                inner: same / after,
                rows,
            };
        }
        after *= d;
    }
    Rows::Mixed
}

/// The param that node `n` reads through views only.
fn param_under(g: &Graph, mut n: NodeId) -> Option<String> {
    loop {
        let node = g.node(n);
        match node.op {
            Op::Param(i) => return Some(g.params[i as usize].name.clone()),
            Op::Reshape | Op::Permute(_) | Op::Broadcast | Op::Slice { .. } | Op::Cast => {
                n = node.args[0]
            }
            _ => return None,
        }
    }
}

/// The values of param `p` of `g`.
fn vals_of<'v, F: Float>(g: &Graph, vals: &'v [Tensor<F>], p: &str) -> &'v [F] {
    let i = g.params.iter().position(|x| x.name == p);
    let n = i.and_then(|i| (g.nodes.iter()).position(|n| n.op == Op::Param(i as u32)));
    n.map_or(&[], |n| &vals[n].data)
}

/// The root mean square of `v`.
fn std_of<F: Float>(v: &[F]) -> f64 {
    let sum: f64 = v.iter().map(|x| x.to_f64() * x.to_f64()).sum();
    (sum / v.len().max(1) as f64).sqrt()
}

/// The name of the model's param that `p` is a layer of after the step split
/// it, as `hid` for `hid.3`.
fn root(p: &str) -> &str {
    match p.rsplit_once('.') {
        Some((root, i)) if i.parse::<usize>().is_ok() => root,
        _ => p,
    }
}

/// How the loss grew before step `k` if it grew [`GROWN`] times from its
/// smallest value and past the one it started from. A loss that is not
/// above 0 has no such scale. `losses` end with that of step `k`.
fn grown(losses: &[f64], k: u64) -> Option<String> {
    let first = k + 1 - losses.len() as u64;
    let finite = || (losses.iter().enumerate()).filter(|(_, l)| l.is_finite());
    let (low, l) = finite().min_by(|a, b| a.1.total_cmp(b.1))?;
    let (high, h) = finite()
        .filter(|(i, _)| *i > low)
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let start = finite().next()?.1;
    (*l > 0.0 && *h > GROWN * l && h > start).then(|| {
        format!(
            "the loss grew from {} at step {} to {} at step {}",
            num(*l),
            first + low as u64,
            num(*h),
            first + high as u64
        )
    })
}

/// The largest absolute value of `vals`.
fn largest_of<'v, F: Float + 'v>(vals: impl Iterator<Item = &'v Tensor<F>>) -> String {
    let most = vals
        .flat_map(|t| t.data.iter())
        .map(|x| x.to_f64().abs())
        .filter(|x| x.is_finite())
        .fold(0f64, f64::max);
    format!("values up to {}", num(most))
}

/// The largest finite number of `dtype`.
fn largest(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => 65504.0,
        DType::BF16 => 3.3895313892515355e38,
        _ => F32_MAX,
    }
}

/// `x` as short as it reads well.
fn num(x: f64) -> String {
    match x.abs() {
        a if !a.is_finite() => format!("{x}"),
        a if a != 0.0 && !(1e-3..1e6).contains(&a) => format!("{x:.1e}"),
        a if a >= 1000.0 => format!("{x:.0}"),
        _ => format!("{}", (x * 1e4).round() / 1e4),
    }
}

/// Where node `n` of `g` is in the program.
fn place(g: &Graph, n: NodeId) -> Span {
    (g.node(n).origin.span).map_or(Span::default(), |s| Span { lo: s.lo, hi: s.hi })
}

/// The two sides of the last `/` of `code` outside parentheses, as `a` and
/// `sum(b)` for `a / sum(b)`.
fn divided(code: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut at = None;
    for (i, c) in code.char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            '/' if depth == 0 => at = Some(i),
            _ => {}
        }
    }
    let at = at?;
    let (a, b) = (code[..at].trim(), code[at + 1..].trim());
    (!a.is_empty() && !b.is_empty()).then_some((a, b))
}

#[cfg(test)]
mod tests {
    use super::{Rows, grown, reshaped};

    /// Only a loss above 0 that passed the one it started from has grown.
    #[test]
    fn a_loss_grows_from_a_value_above_0() {
        let nan = f64::NAN;
        assert!(grown(&[2.0, 1.0, 5000.0, nan], 4).is_some());
        assert!(grown(&[2.0, -1.0, 1.5, nan], 4).is_none());
        assert!(grown(&[2.0, 0.0, 1.5, nan], 4).is_none());
        assert!(grown(&[2.0, 1e-9, 1e-3, nan], 4).is_none());
        assert!(grown(&[nan], 1).is_none());
    }

    #[test]
    fn a_reshape_keeps_the_rows_apart() {
        let on = |axis, inner| Rows::On {
            axis,
            inner,
            rows: 4,
        };
        assert_eq!(reshaped(on(0, 1), &[4, 3, 2], &[12, 2]), on(0, 3));
        assert_eq!(reshaped(on(0, 3), &[12, 2], &[4, 3, 2]), on(0, 1));
        assert_eq!(reshaped(on(1, 1), &[3, 4], &[12]), on(0, 1));
        assert_eq!(reshaped(on(0, 1), &[4, 3], &[2, 6]), Rows::Mixed);
    }
}
