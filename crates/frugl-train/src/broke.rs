//! The place in the program where a training step broke.
//!
//! The steps of a run give the same bits when they run again, so a run keeps
//! nothing for this and costs nothing while its loss stays finite. It ends
//! after the first step whose loss is not. The caller then runs the steps
//! before that one again, from where the run started, and gives
//! [`Trainer::explain`] the params and optimizer state of two steps before
//! it. `explain` runs the last two steps in the interpreter, checks every
//! value they compute and names the first one that is not a number or
//! infinite while the values it was computed from are finite. The step before
//! the broken loss is checked too, since its loss can be finite while its
//! gradients are not.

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

/// The first value of a step that broke.
struct Broken {
    step: u64,
    node: NodeId,
    /// The first element that is not finite.
    at: usize,
    /// What the element is, NaN or infinite.
    what: &'static str,
}

impl Trainer {
    /// Finds where step `k` of a run with `seed` broke, whose loss is not
    /// finite. `env` holds the params and optimizer state after step `from`,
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
                let g = self.bind(env, seed, step, j, &batch)?;
                // Whether each value holds a NaN and whether it holds an
                // infinity.
                let mut has = Vec::with_capacity(g.nodes.len());
                let mut found = None;
                let vals = eval_while(g, env, |vals| {
                    go()?;
                    found = broken(g, vals, &mut has);
                    Ok(found.is_none())
                })
                .map_err(|e| e.0)?;
                if let Some((node, at_, what)) = found {
                    let b = Broken {
                        step,
                        node,
                        at: at_,
                        what,
                    };
                    let rows = (&before, &at, &batch);
                    return Ok(self.report(g, &vals, &b, rows, losses, k, src));
                }
                let early = (g.nodes.iter().zip(&has)).find_map(|(n, h)| match n.op {
                    Op::Param(i) if h.0 || h.1 => Some(&g.params[i as usize].name),
                    _ => None,
                });
                if let Some(p) = early {
                    return Err(format!(
                        "`{p}` was NaN or infinite before step {step}, so an earlier step broke it"
                    ));
                }
                for u in &g.updates {
                    let name = match u.target {
                        Persistent::Param(i) => &g.params[i as usize].name,
                        Persistent::State(i) => &g.states[i as usize].name,
                    };
                    let v = vals[u.value.index()].clone();
                    env.set(g, name, v).map_err(|e| e.0)?;
                }
            }
        }
        Err(format!(
            "frugl ran steps {} to {k} again in its interpreter and every value stayed finite. \
             If the loss breaks only in the compiled step, whose sums of products add in another \
             order, train with --backend interp to find the value that breaks there",
            from + 1
        ))
    }

    /// About how long [`Trainer::explain`] takes for the steps after `from`
    /// up to `k` and how many bytes of values it holds at once.
    pub fn explain_cost<F: Float>(&self, from: u64, k: u64) -> (Duration, u64) {
        let batches = (k - from).saturating_mul(self.accumulate as u64);
        let flops = frugl_plan::flops(&self.step) as f64 * batches as f64;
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
        let (what, fix): (String, String) = match &node.op {
            Op::Unary(UnaryOp::Log) => (
                format!(
                    "`log` of {} is {}",
                    num(arg(0)),
                    num(vals[b.node.index()].data[b.at].to_f64())
                ),
                format!("write `log(max({inner}, 1e-12))`"),
            ),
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
        let overflow = b.what == "infinite"
            && matches!(
                node.op,
                Op::Binary(BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Pow)
                    | Op::MatMul { .. }
                    | Op::MatMulAdd { .. }
                    | Op::Reduce { .. }
                    | Op::Unary(UnaryOp::Exp)
            );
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

    /// Where batch row of the element of `b` came from in the data, if the
    /// value has a row of the batch on its first axis.
    fn row_of(
        &self,
        g: &Graph,
        b: &Broken,
        (before, after, _): (&Batches, &Batches, &Inputs),
    ) -> Option<Row> {
        let ty = &g.node(b.node).ty;
        let rows = self.shape[0];
        if ty.shape.first() != Some(&rows)
            || g.node(b.node).origin.phase != Phase::Forward
            || !reads_input(g, b.node)
        {
            return None;
        }
        let r = b.at / (ty.elems() / rows);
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
            _ => None,
        }
    }
}

/// A row of a batch and where it came from in the data.
struct Row {
    r: usize,
    what: String,
}

/// Whether the last of `vals`, the values of the first nodes of `g`, is NaN
/// while the values it was computed from are not, or infinite while they are
/// finite, with its first such element and what it is. `has` says for each
/// value before it if it holds a NaN and if it holds an infinity, and gets
/// the answer for this one. A causal mask makes -inf on purpose.
fn broken<F: Float>(
    g: &Graph,
    vals: &[Tensor<F>],
    has: &mut Vec<(bool, bool)>,
) -> Option<(NodeId, usize, &'static str)> {
    let i = has.len();
    let (n, v) = (&g.nodes[i], &vals[i]);
    let nan = v.data.iter().position(|x| x.to_f64().is_nan());
    let inf = v.data.iter().position(|x| x.to_f64().is_infinite());
    has.push((nan.is_some(), inf.is_some()));
    if n.op.leaf().is_some() || matches!(n.op, Op::Const(_) | Op::CausalMask { .. }) {
        return None;
    }
    let (arg_nan, arg_inf) = (n.args.iter())
        .map(|a| has[a.index()])
        .fold((false, false), |s, h| (s.0 || h.0, s.1 || h.1));
    let node = NodeId(i as u32);
    let nan = nan.filter(|_| !arg_nan).map(|at| (node, at, "NaN"));
    let inf = inf.filter(|_| !arg_nan && !arg_inf);
    nan.or(inf.map(|at| (node, at, "infinite")))
}

/// Whether node `n` of `g` was computed from the batch.
fn reads_input(g: &Graph, n: NodeId) -> bool {
    let mut seen = vec![false; g.nodes.len()];
    let mut todo = vec![n];
    while let Some(m) = todo.pop() {
        if std::mem::replace(&mut seen[m.index()], true) {
            continue;
        }
        let node = g.node(m);
        if matches!(node.op, Op::Input(_)) {
            return true;
        }
        todo.extend(&node.args);
    }
    false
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
/// smallest value. `losses` end with that of step `k`.
fn grown(losses: &[f64], k: u64) -> Option<String> {
    let first = k + 1 - losses.len() as u64;
    let finite = || (losses.iter().enumerate()).filter(|(_, l)| l.is_finite());
    let (low, l) = finite().min_by(|a, b| a.1.total_cmp(b.1))?;
    let (high, h) = finite()
        .filter(|(i, _)| *i > low)
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    (*h > GROWN * l.max(1e-30)).then(|| {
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
        a if a.is_nan() || a.is_infinite() => match x {
            x if x.is_nan() => "NaN".into(),
            x if x > 0.0 => "inf".into(),
            _ => "-inf".into(),
        },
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
