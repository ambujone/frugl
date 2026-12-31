//! Lowering of `train` blocks and optimizers, and the compiled [`Module`].

use crate::ast::*;
use crate::check::{init, names_in};
use crate::diag::{Diagnostic, Span};
use crate::k4;
use crate::kept;
use crate::lower::{Binding, Ctx, Lowerer, Model, Val, Which};
use crate::near::did_you_mean;
use crate::num::Num;
use crate::parse::example;
use frugl_ir::{
    BinaryOp, DType, Graph, Init, NodeId, Op, ParamInfo, Persistent, Phase, TensorType,
};
use std::collections::HashMap;
use std::fmt;

/// The result of compiling a program.
#[derive(Clone, Debug, Default)]
pub struct Module {
    /// The forward graph of the `train` block: the model's params in
    /// declaration order, the batch inputs `idx` and `tgt`, and the output
    /// `loss`, a float scalar. Empty if the program has no `train` block.
    pub graph: Graph,
    pub train: Option<Train>,
    /// The optimizer update the `train` block selects, if any.
    pub step: Option<Step>,
    /// Params of the model that do not reach the loss and arguments of the
    /// optimizer that do not count.
    pub warnings: Vec<Diagnostic>,
    /// Where the `budget` clause is, if there is one.
    pub budget_at: Option<Span>,
    /// Where the `optimizer` clause is, if there is one.
    pub optimizer_at: Option<Span>,
    /// What runs after the update of the params: the `update` clauses, or the
    /// part of them that `graph` does not update itself. It reads no batch.
    pub after: Option<Graph>,
    /// What a new run does before its first step: it sets each copy of the
    /// params, `state teacher = model`, to the params it starts from.
    pub start: Option<Graph>,
    /// The `step` blocks after the first one, which `graph`, `step` and
    /// `after` hold. All graphs have the same params and the same first
    /// states.
    pub more: Vec<Part>,
    /// What each condition of an `if` in `graph` was, with the place where it
    /// starts, in the order of the calls and the turns of the loops.
    pub choices: Vec<(u32, bool)>,
}

/// A `step` block of the `train` block after the first one.
#[derive(Clone, Debug)]
pub struct Part {
    pub when: When,
    /// As [`Module::graph`]. Without a `loss` clause it has no output `loss`.
    pub graph: Graph,
    /// As [`Module::step`], for a block with a loss.
    pub step: Option<Step>,
    pub clip_grad_norm: Option<f64>,
    /// The groups of params that `clip_grad_norm ... for PARAMS` clips by the
    /// norm of their own gradients. `clip_grad_norm` is for the others.
    pub clips: Vec<(f64, Vec<String>)>,
    /// The output that a `log grad_norm` asks for: the norm of all gradients
    /// before they are clipped.
    pub grad_norm: Option<String>,
    /// As [`Train::kept`].
    pub kept: Vec<String>,
    /// As [`Module::after`].
    pub after: Option<Graph>,
}

/// The name of a `step` block and the steps of a run that it is in: each
/// `every`th one that starts at step `from`.
#[derive(Clone, PartialEq, Debug)]
pub struct When {
    /// Empty for a `train` block without `step` blocks.
    pub name: String,
    pub every: u64,
    pub from: u64,
}

impl When {
    const ALWAYS: When = When {
        name: String::new(),
        every: 1,
        from: 1,
    };

    /// Whether the block runs in step `k`, counted from 1.
    pub fn runs(&self, k: u64) -> bool {
        k >= self.from && (k - self.from).is_multiple_of(self.every)
    }
}

/// The start of the names of the outputs that the log prints, which a `log`
/// clause names.
pub const LOG: &str = "log.";

impl Module {
    /// Whether a training step is `graph` with `step` alone, with nothing in
    /// `after`, `start` and `more`. A program with an `update` always has a graph
    /// in `after`, which is empty if `graph` computes the new values.
    pub fn one_graph(&self) -> bool {
        self.after.is_none() && self.start.is_none() && self.more.is_empty()
    }

    /// The program for weights that no run of it changed, which can be ternary
    /// also where the program trains them. Params that no file gives, such as
    /// those of a LoRA, stay in f32.
    pub fn untrained(mut self) -> Module {
        if let Some(train) = &self.train
            && train.frozen_dtype == Some(DType::Ternary)
        {
            let given = |name: &String| train.tensors.iter().any(|(p, _)| p == name);
            let params = self.graph.params.iter_mut();
            (params.filter(|p| p.stored == Some(DType::F32) && !train.frozen.contains(&p.name)))
                .filter(|p| given(&p.name))
                .for_each(|p| p.stored = None);
        }
        self
    }
}

/// Settings of the `train` block that are not part of the graph.
#[derive(Clone, PartialEq, Debug)]
pub struct Train {
    pub name: String,
    pub model: String,
    /// Checkpoint to start from (`model GPT2 from "file"`).
    pub checkpoint: Option<String>,
    /// The params of the model that name their tensor in a model file, as
    /// `(param, name)`. With `{}` in the name, the file has one tensor for
    /// each index of the param's first axis, with `{}` replaced by it.
    /// Each further `{}` is the index of the next axis (see
    /// [`crate::tensor_names`]).
    pub tensors: Vec<(String, String)>,
    /// Token files by data source name. Every source yields batches of
    /// shape `[B, T]`, the shape of the `idx` and `tgt` inputs.
    pub data: Vec<(String, String)>,
    /// The text between a question and its answer (`lines("pairs.txt", B, T,
    /// answer_after = " > ")`). Every line of the data is then one example
    /// and only its answer counts in the loss. `None` for `tokens(...)`.
    pub answer_after: Option<String>,
    /// The token that ends a text in the n-grams of `batch.grams`
    /// (`tokens("file", B, T, grams = P, eos = TOKEN)`). `None` for data
    /// without n-gram embeddings.
    pub eos: Option<u32>,
    /// The columns that a batch takes from the data files, with their types
    /// (`batch x: f32[B, 8], y: f32[B]`). The first axis of each is the
    /// batch and `x` is the graph's input `batch.x`. Empty for data of
    /// `tokens` or `lines`.
    pub columns: Vec<(String, TensorType)>,
    /// The params that keep their values (`freeze wte, *_w`), in
    /// declaration order. They get no gradient and no optimizer state.
    pub frozen: Vec<String>,
    /// The params that the optimizer leaves as they are and another `step`
    /// block may train: those that `optimizer ... for PARAMS` does not name.
    pub kept: Vec<String>,
    /// When the first `step` block runs.
    pub when: When,
    /// The largest global norm of the gradients (`clip_grad_norm 1.0`).
    /// Larger gradients are scaled down to it before the optimizer step.
    pub clip_grad_norm: Option<f64>,
    /// The groups of params that `clip_grad_norm ... for PARAMS` clips by the
    /// norm of their own gradients. `clip_grad_norm` is for the others.
    pub clips: Vec<(f64, Vec<String>)>,
    /// The output that a `log grad_norm` asks for: the norm of all gradients
    /// before they are clipped.
    pub grad_norm: Option<String>,
    /// The batches whose gradients go into one optimizer step
    /// (`accumulate 4`). 1 without the clause.
    pub accumulate: u64,
    /// The number of optimizer steps.
    pub steps: Option<u64>,
    pub eval: Option<Eval>,
    /// Memory budget in bytes. `None` means no budget.
    pub budget: Option<u64>,
    /// Lower-precision storage the planner may use, by class of buffer.
    pub allow: Vec<(DType, String)>,
    /// The dtype the frozen params are stored in (`store q4 for frozen`):
    /// bf16, f16, f32, q8 or q4. `None` without the clause.
    pub frozen_dtype: Option<DType>,
    /// Every param is stored in bf16 (`store bf16 for params`), and for each
    /// that trains the step also keeps what bf16 rounds off.
    pub params_bf16: bool,
    /// How GRPO trains, if the block has `reward` and `sample` clauses.
    pub grpo: Option<Grpo>,
    /// The tokens of a block that the model guesses at once (`draft 16`).
    /// Its loss then reads a second set of logits, against `batch.idx`,
    /// whose row of each token guesses that token from the tokens before
    /// its block. Sampling keeps the guesses that the next-token logits
    /// agree with. `None` without the clause.
    pub draft: Option<u64>,
}

/// How GRPO trains, from the `reward` and `sample` clauses.
#[derive(Clone, PartialEq, Debug)]
pub struct Grpo {
    /// The command that scores the replies.
    pub reward: String,
    /// The command of the agent whose runs are trained on, if the block has
    /// an `agent` clause. Without one the replies to the prompts are.
    pub agent: Option<String>,
    /// The replies drawn for each prompt.
    pub group: u64,
    /// The most tokens of a reply.
    pub tokens: u64,
    /// The temperature of drawing replies.
    pub temperature: f64,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Eval {
    pub every: u64,
    pub on: String,
    pub batches: u64,
}

/// An optimizer's `step` for a single parameter, as a Graph IR template in
/// which every value is an `f32[]` scalar. Because `step` is elementwise,
/// the template applies to a parameter of any shape: replace each scalar
/// node with the same op at the parameter's shape and broadcast the
/// runtime scalars.
///
/// - `params[0]` is the parameter and `inputs[0]` its gradient.
/// - `states` holds one entry per `state` declaration, in order, each with
///   `param: Some(0)`.
/// - `scalars[0]` is the step number, then come the hyperparameters that
///   have no default, in declaration order. Hyperparameters with a default
///   are folded into constants.
/// - `updates` gives the new value of the parameter and of every state the
///   body assigns.
#[derive(Clone, Debug)]
pub struct Step {
    pub optimizer: String,
    pub graph: Graph,
    /// For a step that declares its param's type, as in `step[R, C](p:
    /// f32[R, C], g, t)`: the step lowered at each type that its params may
    /// have, and `graph` is one of them. Empty for an elementwise step.
    pub at: Vec<Graph>,
    /// Values the `train` block gives to the runtime hyperparameters, such as
    /// `lr = 1e-4`, with those of the groups.
    pub values: Vec<(String, f64)>,
    /// The groups of params that use other values, as in `with wd = 0 for
    /// ln*, *_b`. The params of no group use `graph`.
    pub groups: Vec<Group>,
}

/// Params whose `step` uses other values of the hyperparameters, or
/// another optimizer.
#[derive(Clone, Debug)]
pub struct Group {
    /// The optimizer of the group: that of the train block or the one it
    /// names, as in `with Muon(lr = 0.02) for qkv_w`.
    pub optimizer: String,
    /// The model's params in the group, as declared, in declaration order.
    pub params: Vec<String>,
    /// The step with the group's values, as [`Step::graph`]. A runtime
    /// hyperparameter that the group gives a value is the runtime scalar
    /// `NAME.K`, for group `K` counted from 1. Every runtime hyperparameter
    /// of a group with its own optimizer is named so.
    pub graph: Graph,
    /// The step at each type of its params, as [`Step::at`].
    pub at: Vec<Graph>,
}

impl Train {
    /// A note for a program that names held-out data and never evaluates on
    /// it, with the line to add. The first source is the one trained on.
    pub fn unused_data(&self) -> Option<String> {
        if self.eval.is_some() {
            return None;
        }
        let (name, _) = self.data.get(1)?;
        let every = self.steps.map_or(100, |s| s.div_ceil(10));
        Some(format!(
            "nothing tests your model on `{name}`, add `eval every {every} on {name} batches 4;` to see how it does"
        ))
    }
}

type R<T> = Result<T, Diagnostic>;

fn err<T>(span: Span, msg: impl Into<String>) -> R<T> {
    Err(Diagnostic::new(span, msg))
}

/// Lowers optimizer `o`. With the `train` block's arguments, as in
/// `AdamW(lr = 1e-4)` at `site`, they override defaults and every
/// hyperparameter without a default needs a value. Without, only the types
/// are checked.
///
/// With `group`, its number `K` and arguments, those override the call's.
/// A runtime hyperparameter that the group gives a value becomes the
/// runtime scalar `NAME.K` and only such values are returned.
///
/// `how` says at which param type to lower a step that declares it and how
/// to name the runtime scalars of the optimizer of a group.
pub(crate) fn lower_step(
    cx: &Ctx,
    o: &OptDecl,
    call: Option<(&[Arg], Span)>,
    group: Option<(usize, &[Arg])>,
    how: &How,
) -> R<Step> {
    let args = call.map(|c| c.0);
    let name = &o.name.name;
    let mut lw = Lowerer::new(cx, &format!("update/{name}"), Phase::Update);
    lw.elementwise = o.param_ty.is_none();
    lw.part_at = call.map(|c| c.1);
    let in_group = |p: &str| group.and_then(|(_, a)| named_arg(a, p));
    let given = |p: &str| in_group(p).or_else(|| args.and_then(|a| named_arg(a, p)));
    // The call's arguments are checked when it is lowered without a group.
    let checked = group.map_or(args.unwrap_or_default(), |g| g.1);
    for a in checked {
        match &a.name {
            Some(n) if o.params.iter().any(|p| p.name.name == n.name) => {}
            Some(n) => {
                return err(
                    n.span,
                    format!(
                        "optimizer `{name}` has no parameter `{}`{}",
                        n.name,
                        meant(&n.name, &o.params)
                    ),
                );
            }
            None if match &a.value.kind {
                ExprKind::Name(n) => !cx.consts.contains_key(n.as_str()),
                e => matches!(e, ExprKind::Method(..)),
            } =>
            {
                return err(
                    a.value.span,
                    "the optimizer gets the params of the model by itself, leave this out",
                );
            }
            None => {
                return err(
                    a.value.span,
                    "optimizer arguments must be named, as in `lr = 1e-4`",
                );
            }
        }
    }
    let [p, g, t] = &o.step_params[..] else {
        unreachable!("checked by check_optimizer")
    };
    let scalar = TensorType::scalar(DType::F32);
    let ty = match (&how.ty, o.param_ty.is_some()) {
        (Some(ty), true) => ty.clone(),
        (None, false) => scalar.clone(),
        _ => unreachable!("a typed step is lowered at a param's type"),
    };
    let pid = lw.g.add_param(&p.name, ty.clone(), Init::Zeros);
    let pn = lw.leaf(Op::Param(pid), p.span);
    if let Some(sig) = o.signature() {
        lw.bind_shapes(&sig, vec![(Val::Tensor(pn), p.span)])?;
    }
    lw.bind(&p.name, Val::Tensor(pn), Binding::Weight);
    let mut states = Vec::new();
    for s in &o.states {
        let init = init(&mut lw, &s.init)?;
        let sid = lw.g.add_state(&s.name.name, ty.clone(), init, Some(pid));
        let n = lw.leaf(Op::State(sid), s.name.span);
        lw.bind(&s.name.name, Val::Tensor(n), Binding::Weight);
        states.push((sid, n));
    }
    let gn = lw.input(&g.name, ty.clone(), g.span)?;
    lw.bind(&g.name, Val::Tensor(gn), Binding::Gradient);
    let tn = lw.scalar(how.t.unwrap_or(&t.name), t.span)?;
    // A value of the optimizer reads the step number as `batch.step`.
    // Only `batch.step` is there, and `dropout` and `rand` cannot be, so
    // the seed of the run is never read.
    lw.step = Some([tn, tn]);
    let count = how
        .when
        .map_or(Ok(tn), |w| counted(&mut lw, tn, w, t.span))?;
    lw.bind("batch", Val::Batch(Vec::new()), Binding::Train);
    let mut values = Vec::new();
    for hp in &o.params {
        let v = match (&hp.default, given(&hp.name.name)) {
            (Some(d), a) => match setting(&mut lw, how.lets, a.map_or(d, |a| &a.value), &t.name)? {
                Val::Num(n) => Val::Num(Num::Float(n.to_f64())),
                v => v,
            },
            (None, a) => {
                let mut scalar = hp.name.name.clone();
                if let Some(k) = how.own {
                    scalar = format!("{scalar}.{k}");
                }
                let value = match (in_group(&hp.name.name), a, group) {
                    (Some(a), _, Some((k, _))) => {
                        scalar = format!("{scalar}.{k}");
                        Some(setting(&mut lw, how.lets, &a.value, &t.name)?)
                    }
                    (_, Some(a), None) => Some(setting(&mut lw, how.lets, &a.value, &t.name)?),
                    // The call's value: a schedule is computed again, a
                    // number is the scalar that the step without a group
                    // fills.
                    (_, Some(a), Some(_)) => match setting(&mut lw, how.lets, &a.value, &t.name)? {
                        v @ Val::Tensor(_) => Some(v),
                        _ => None,
                    },
                    (_, None, _) => {
                        if let Some((_, site)) = call {
                            return err(
                                site,
                                format!(
                                    "optimizer `{name}` needs a value for `{0}`, as in \
                                     `{name}({0} = 1e-3)`",
                                    hp.name.name
                                ),
                            );
                        }
                        None
                    }
                };
                match value {
                    // A schedule is computed in the step.
                    Some(Val::Tensor(n)) => Val::Tensor(n),
                    Some(Val::Num(n)) => {
                        values.push((scalar.clone(), n.to_f64()));
                        Val::Tensor(lw.scalar(&scalar, hp.name.span)?)
                    }
                    _ => Val::Tensor(lw.scalar(&scalar, hp.name.span)?),
                }
            }
        };
        lw.bind(&hp.name.name, v, Binding::Hyper);
    }
    lw.unbind("batch");
    lw.bind(&t.name, Val::Tensor(count), Binding::StepNumber);
    lw.stmts(&o.body.stmts)?;
    let updated = |lw: &Lowerer, name: &str, leaf| match lw.local(name) {
        Some(Val::Tensor(n)) if *n != leaf => Some(*n),
        _ => None,
    };
    if let Some(n) = updated(&lw, &p.name, pn) {
        lw.g.add_update(Persistent::Param(pid), n);
    }
    for (s, (sid, leaf)) in o.states.iter().zip(states) {
        if let Some(n) = updated(&lw, &s.name.name, leaf) {
            lw.g.add_update(Persistent::State(sid), n);
        }
    }
    valid(lw.g, o.name.span).map(|graph| Step {
        optimizer: name.clone(),
        graph,
        at: Vec::new(),
        values,
        groups: Vec::new(),
    })
}

/// How often a `step` block that runs as `w` says has run in step `n`: the
/// step number that its optimizer reads.
fn counted(lw: &mut Lowerer, n: NodeId, w: &When, span: Span) -> R<NodeId> {
    let mut number = |v: u64| {
        let v = Num::Float(v as f64);
        lw.constant(v, TensorType::scalar(DType::F32), span)
    };
    if w.every == 1 && w.from == 1 {
        return Ok(n);
    }
    let (from, every, one) = (number(w.from)?, number(w.every)?, number(1)?);
    let mut op = |op, args: [NodeId; 2]| match lw.op(Op::Binary(op), &args, span)? {
        Val::Tensor(n) => Ok(n),
        _ => unreachable!("an op on tensors"),
    };
    let since = op(BinaryOp::Sub, [n, from])?;
    let before = match w.every {
        1 => since,
        _ => op(BinaryOp::Div, [since, every])?,
    };
    op(BinaryOp::Add, [before, one])
}

/// The value that an optimizer gets for `e`: a number, or a number for
/// each step that `e` computes from `batch.step`. `t` is the name of the
/// step number in its `step` and `lets` are the `let` lines that it may read.
fn setting(lw: &mut Lowerer, lets: &[&Stmt], e: &Expr, t: &str) -> R<Val> {
    let mark = lw.bound();
    let mut read = Vec::new();
    names_in(e, &mut read);
    let mut needed = Vec::new();
    for s in lets.iter().rev() {
        let StmtKind::Let {
            name, more, value, ..
        } = &s.kind
        else {
            continue;
        };
        let given = |n: &str| std::iter::once(name).chain(more).any(|m| m.name == n);
        if let Some(&(name, at)) = read.iter().find(|(n, _)| given(n)) {
            needed.push((*s, name, at));
            read.retain(|(n, _)| !given(n));
            names_in(value, &mut read);
        }
    }
    for (s, name, at) in needed.into_iter().rev() {
        lw.stmts(std::slice::from_ref(s)).map_err(|d| {
            let msg = format!(
                "an optimizer value can read `batch.step` and constants, `{name}` reads more"
            );
            Diagnostic::new(at, msg).with_note(Some(d.span), "here")
        })?;
    }
    let v = lw.expr(e);
    lw.unbound(mark);
    let v = v.map_err(|d| {
        let mut used = Vec::new();
        names_in(e, &mut used);
        match used.into_iter().find(|(n, _)| *n == t) {
            Some((_, span)) => Diagnostic::new(
                span,
                format!(
                    "`{t}` is the step number only in `step`, here write `batch.step`, as in \
                     `lr = 1e-3 * where(batch.step < 100, batch.step / 100, 1.0)`"
                ),
            ),
            None => d,
        }
    })?;
    match v {
        Val::Num(_) => Ok(v),
        Val::Tensor(n) if lw.ty(n).shape.is_empty() => Ok(v),
        v => err(
            e.span,
            format!("an optimizer value is one number, got {}", lw.describe(&v)),
        ),
    }
}

/// Whether the `step` of `o`, which declares its param's type, takes a
/// param of type `ty`: the error that binding its shape variables gives,
/// if any.
fn takes(cx: &Ctx, o: &OptDecl, ty: &TensorType) -> R<()> {
    let sig = o.signature().expect("a typed step");
    let mut lw = Lowerer::new(cx, "update", Phase::Update);
    let p = &sig.params[0].name;
    let pid = lw.g.add_param(&p.name, ty.clone(), Init::Zeros);
    let pn = lw.leaf(Op::Param(pid), p.span);
    lw.bind_shapes(&sig, vec![(Val::Tensor(pn), p.span)])
}

/// How [`lower_step`] lowers a step.
#[derive(Default)]
pub(crate) struct How<'a> {
    /// The type of the param, for a step that declares it.
    pub ty: Option<TensorType>,
    /// The number `K` of the group whose own optimizer this is. Its runtime
    /// hyperparameters are then the runtime scalars `NAME.K`, so that they
    /// do not take the values of the train block's optimizer.
    pub own: Option<usize>,
    /// The name of the step number, if not the optimizer's own: a group's
    /// optimizer reads that of the train block's optimizer.
    pub t: Option<&'a str>,
    /// When the `step` block of the optimizer runs.
    pub when: Option<&'a When>,
    /// The `let` lines of the block, which its values may read.
    pub lets: &'a [&'a Stmt],
}

/// What an optimizer's unknown argument `word` was meant to be: one of its
/// `params` under the name it has in other frameworks, or a near one, or
/// any of them.
fn meant(word: &str, params: &[OptParam]) -> String {
    let known = || params.iter().map(|p| p.name.name.as_str());
    let usual = match word {
        "learning_rate" => "lr",
        "weight_decay" => "wd",
        "beta1" => "b1",
        "beta2" => "b2",
        _ => "",
    };
    let hint = match known().find(|k| *k == usual) {
        // PyTorch takes the two as a tuple.
        _ if word == "betas" && ["b1", "b2"].iter().all(|b| known().any(|k| k == *b)) => {
            ", write `b1` and `b2`".into()
        }
        Some(k) => format!(", did you mean `{k}`?"),
        None => did_you_mean(word, known()),
    };
    if !hint.is_empty() || params.is_empty() {
        return hint;
    }
    let names: Vec<String> = known().map(|k| format!("`{k}`")).collect();
    match names.split_last() {
        Some((last, rest)) if !rest.is_empty() => {
            format!(", it has {} and {last}", rest.join(", "))
        }
        _ => format!(", it has {}", names.join("")),
    }
}

pub(crate) fn valid(g: Graph, span: Span) -> R<Graph> {
    match g.validate() {
        Ok(()) => Ok(g),
        Err(e) => {
            let msgs: Vec<String> = e.iter().map(|e| e.to_string()).collect();
            err(
                span,
                format!(
                    "internal error: the lowered graph is invalid: {}",
                    msgs.join(", ")
                ),
            )
        }
    }
}

/// What the `train` block gives every one of its updates.
struct Scene<'t> {
    t: &'t TrainDecl,
    /// The index of the model and its `model` clause.
    mi: usize,
    model: &'t Ident,
    /// The params that a `freeze` clause names.
    frozen: Vec<bool>,
    sums: bool,
}

impl<'t> Scene<'t> {
    fn find(&self, kind: &str) -> Option<&'t Clause> {
        find(&self.t.clauses, kind)
    }

    /// A graph with the params, the batch and the states of the block, and
    /// the names that its updates read.
    fn lowerer<'c>(&self, cx: &'c Ctx<'c>, data: Span) -> R<(Lowerer<'c>, Read)> {
        let (t, mi) = (self.t, self.mi);
        let mut lw = Lowerer::new(cx, "fwd", Phase::Forward);
        lw.declare_model(mi)?;
        lw.frozen = self.frozen.clone();
        let mut sources: Vec<(&Ident, &Expr)> = Vec::new();
        for c in &t.clauses {
            let ClauseKind::Data(line) = &c.kind else {
                continue;
            };
            for (name, e) in line {
                if let Some((first, _)) = sources.iter().find(|(n, _)| n.name == name.name) {
                    return Err(Diagnostic::new(
                        name.span,
                        format!("there are two data sources `{}`", name.name),
                    )
                    .with_note(Some(first.span), "first given here"));
                }
                sources.push((name, e));
            }
        }
        let table = sources.iter().any(|(_, e)| is_columns(e));
        let read = match (table, self.find("batch")) {
            (true, clause) => read_columns(&mut lw, &sources, clause)?,
            (false, None) => {
                lw.rewards = self.find("reward").is_some();
                read_tokens(&mut lw, &sources, data)?
            }
            (false, Some(c)) => {
                return err(
                    c.span,
                    "a `batch` clause names the columns of `columns(\"file.safetensors\")` data, and \
                     `tokens` and `lines` make a batch without it",
                );
            }
        };
        lw.bind("model", Val::Model(mi, Which::Now), Binding::Train);
        kept::declare(&mut lw, t, mi)?;
        Ok((lw, read))
    }
}

fn find<'c>(clauses: impl IntoIterator<Item = &'c Clause>, kind: &str) -> Option<&'c Clause> {
    clauses.into_iter().find(|c| clause_name(&c.kind) == kind)
}

/// The clauses that each update of a step has for itself.
const OF_A_STEP: [&str; 6] = [
    "let",
    "loss",
    "optimizer",
    "clip_grad_norm",
    "log",
    "update",
];

/// Checks which clauses are in the block and which in its `step` blocks.
pub(crate) fn placed(t: &TrainDecl) -> R<()> {
    unique(&t.clauses)?;
    let steps = t.updates();
    let Some((Some(first), _)) = steps.first() else {
        return Ok(());
    };
    for c in &t.clauses {
        let kind = clause_name(&c.kind);
        if OF_A_STEP.contains(&kind) {
            let msg = format!(
                "this block has `step` blocks, so move this line into one of them, such as `{}`",
                first.name.name
            );
            return err(c.span, msg);
        }
    }
    let mut names: Vec<&Ident> = Vec::new();
    for s in steps.iter().filter_map(|(s, _)| *s) {
        if let Some(n) = names.iter().find(|n| n.name == s.name.name) {
            let msg = format!("there are two steps `{}`", s.name.name);
            return Err(
                Diagnostic::new(s.name.span, msg).with_note(Some(n.span), "first given here")
            );
        }
        names.push(&s.name);
        unique(&s.clauses)?;
        for c in &s.clauses {
            let kind = clause_name(&c.kind);
            if !OF_A_STEP.contains(&kind) {
                let msg = format!("`{kind}` is for the whole run, move it out of the `step` block");
                return err(c.span, msg);
            }
        }
    }
    if names.len() > MOST_STEPS {
        let msg = format!("a `train` block has at most {MOST_STEPS} `step` blocks");
        return err(names[MOST_STEPS].span, msg);
    }
    Ok(())
}

/// The most `step` blocks of a program.
pub const MOST_STEPS: usize = 8;

/// An error for a clause that comes twice and may not.
fn unique(clauses: &[Clause]) -> R<()> {
    let mut seen: Vec<(&str, Span)> = Vec::new();
    for c in clauses {
        let kind = clause_name(&c.kind);
        // More than one `data` line makes one list.
        if matches!(
            kind,
            "data" | "state" | "let" | "log" | "update" | "step" | "clip_grad_norm"
        ) {
            continue;
        }
        if let Some((_, first)) = seen.iter().find(|(k, _)| *k == kind) {
            let one = match kind {
                "allow" => {
                    ", write one, as in `allow store bf16 for activations, store int8 for optimizer;`"
                }
                "freeze" => ", write one, as in `freeze wte, ln*;`",
                _ => ", keep one of the two",
            };
            return Err(
                Diagnostic::new(c.span, format!("duplicate `{kind}` clause{one}"))
                    .with_note(Some(*first), "first given here"),
            );
        }
        seen.push((kind, c.span));
    }
    Ok(())
}

/// An update of a step, lowered.
struct Update<'c, 't> {
    lw: Lowerer<'c>,
    when: When,
    step: Option<Step>,
    clip_grad_norm: Option<f64>,
    clips: Vec<(f64, Vec<String>)>,
    grad_norm: Option<String>,
    /// Whether the optimizer leaves each param to another step.
    kept: Vec<bool>,
    after: Option<Graph>,
    optimizer: Option<&'t Clause>,
}

/// Lowers an update: its `let`s, its loss, what it logs, its optimizer and its
/// `update` clauses. `decl` is its `step` block and `nth` its place among them.
fn update<'c, 't>(
    cx: &'c Ctx<'c>,
    scene: &Scene<'t>,
    (mut lw, read): (Lowerer<'c>, &Read),
    (nth, decl, clauses): (usize, Option<&'t StepDecl>, &[&'t Clause]),
) -> R<Update<'c, 't>> {
    let (t, mi, model) = (scene.t, scene.mi, scene.model);
    let find = |kind: &str| find(clauses.iter().copied(), kind);
    let named = match decl {
        Some(s) => (s.name.span, format!("step `{}`", s.name.name)),
        None => (t.name.span, format!("train block `{}`", t.name.name)),
    };
    let when = match decl {
        None => When::ALWAYS,
        Some(s) => {
            let mut count = |e: &Option<Expr>, what: &str| match e {
                Some(e) => positive(lw.num(e)?, e.span, what).map(Some),
                None => Ok(None),
            };
            let every = count(&s.every, "`every`")?.unwrap_or(1);
            let from = count(&s.from, "`from`")?.unwrap_or(every);
            let name = s.name.name.clone();
            if nth == 0 && from > 1 {
                let msg = format!(
                    "the first `step` runs in step 1, as the log prints its loss: write another \
                     one first or `step {name} every {every} from 1`"
                );
                return err(s.name.span, msg);
            }
            When { name, every, from }
        }
    };
    // Each step draws random numbers of its own.
    lw.dropouts = (nth as u32) << 20;
    // A dropout in the loss reads the step number under the name the
    // optimizer gives it.
    lw.step_name = find("optimizer").and_then(|c| match &c.kind {
        ClauseKind::Optimizer { name, .. } => {
            let o = cx.opts.get(name.name.as_str())?;
            Some(o.step_params.get(2)?.name.clone())
        }
        _ => None,
    });
    for c in clauses {
        if let ClauseKind::Let(s) = &c.kind {
            lw.stmts(std::slice::from_ref(s))?;
            if lw.local(GRAD_NORM).is_some() {
                let msg = format!(
                    "`{GRAD_NORM}` is the norm of all gradients in the log, give this `let` another name"
                );
                return err(s.span, msg);
            }
        }
    }
    match find("loss").map(|c| &c.kind) {
        Some(ClauseKind::Loss(e)) => loss(&mut lw, e, read)?,
        _ if nth > 0 && find("optimizer").is_none() && find("update").is_some() => {}
        _ => return Err(needs(cx, "loss", named.0, &named.1)),
    }
    let mut grad_norm = None;
    for c in clauses {
        if let ClauseKind::Log(names) = &c.kind {
            for n in names {
                let of = match &*when.name {
                    "" => String::new(),
                    step => format!("{step}."),
                };
                let output = format!("{LOG}{of}{}", n.name);
                if n.name == GRAD_NORM && find("loss").is_some() {
                    grad_norm = Some(output);
                } else {
                    log(&mut lw, n, &output)?;
                }
            }
        }
    }
    let params: Vec<&Ident> = cx.models[mi].decl.params.iter().map(|p| &p.name).collect();
    let (mut clip_grad_norm, mut clips) = (None, Vec::<(f64, Vec<String>)>::new());
    let mut clipped = Vec::new();
    for c in clauses {
        let ClauseKind::ClipGradNorm(e, only) = &c.kind else {
            continue;
        };
        if find("loss").is_none() {
            return err(
                c.span,
                "this step has no loss, so it has no gradients to clip",
            );
        }
        let v = lw.num(e)?.to_f64();
        if !(v > 0.0 && v.is_finite()) {
            return err(e.span, "`clip_grad_norm` must be a positive number");
        }
        if only.is_empty() {
            if clip_grad_norm.replace(v).is_some() {
                let msg =
                    "a second `clip_grad_norm` names its params, as in `clip_grad_norm 1.0 for w;`";
                return err(c.span, msg);
            }
            continue;
        }
        let mut own = Vec::new();
        for pat in only {
            for i in params_matching(&params, pat, &model.name)? {
                let name = &params[i].name;
                if clips.iter().any(|c| c.1.contains(name)) {
                    let msg = format!("another `clip_grad_norm` has param `{name}` already");
                    return err(pat.span, msg);
                }
                own.push(name.clone());
            }
        }
        clipped.push(c.span);
        clips.push((v, own));
    }
    let (mut kept, mut step) = (vec![false; params.len()], None);
    let lets: Vec<&Stmt> = (clauses.iter())
        .filter_map(|c| match &c.kind {
            ClauseKind::Let(s) => Some(s),
            _ => None,
        })
        .collect();
    if find("loss").is_some() {
        step = Some(optimizer(
            cx,
            scene,
            find("optimizer"),
            &when,
            &lets,
            named,
            &mut kept,
        )?);
    }
    let trains = |name: &String| {
        let i = params.iter().position(|p| p.name == *name);
        i.is_some_and(|i| !kept[i] && !scene.frozen[i])
    };
    for (c, span) in clips.iter().zip(clipped) {
        if !c.1.iter().any(trains) {
            let msg = "this `clip_grad_norm` names no param that the step trains";
            return err(span, msg);
        }
    }
    let name = match &*when.name {
        "" => &t.name.name,
        name => name,
    };
    let after = kept::after(&mut lw, clauses, mi, name, scene.sums)?;
    Ok(Update {
        lw,
        when,
        step,
        clip_grad_norm,
        clips,
        grad_norm,
        kept,
        after,
        optimizer: find("optimizer"),
    })
}

/// Lowers the loss `e` as the output `loss`.
fn loss(lw: &mut Lowerer, e: &Expr, read: &Read) -> R<()> {
    let loss = match read.answer_after {
        Some(_) => answer_loss(lw, e, &read.shape)?,
        None => lw.tensor(e)?,
    };
    let ty = lw.ty(loss);
    if ty.rank() != 0 || !ty.dtype.is_float() {
        let hint = match ty.dtype.is_float() && (!read.columns.is_empty() || ty.shape == read.shape)
        {
            true => "take its `mean`",
            false if !read.columns.is_empty() => "reduce it as in `mean((guess - batch.y) ** 2)`",
            false => "reduce it as in `mean(cross_entropy(logits, batch.tgt))`",
        };
        let msg = format!("the loss must be a float scalar, got {ty}, {hint}");
        return err(e.span, msg);
    }
    lw.g.add_output("loss", loss);

    Ok(())
}

/// What a `log` calls the norm of all gradients before they are clipped.
const GRAD_NORM: &str = "grad_norm";

/// Adds the value `n` to what the log prints, as the output `name`.
fn log(lw: &mut Lowerer, n: &Ident, name: &str) -> R<()> {
    let value = match lw.local(&n.name) {
        Some(Val::Tensor(v)) => *v,
        Some(Val::Num(_)) => return err(n.span, format!("`{}` is the same in every step", n.name)),
        Some(v) => {
            let msg = format!("the log prints numbers, `{}` is {}", n.name, lw.describe(v));
            return err(n.span, msg);
        }
        None => {
            let msg = match &*n.name {
                "loss" => "the log has the loss already, leave it out".to_string(),
                n => format!(
                    "`log` prints the value of a `let`, write `let {n} = ...;` in the block"
                ),
            };
            return err(n.span, msg);
        }
    };
    let ty = lw.ty(value).clone();
    if ty.rank() != 0 || !ty.dtype.is_float() {
        let hint = match ty.dtype.is_float() {
            true => "take its `mean`",
            false => "write it `as f32`",
        };
        let msg = format!("the log prints one float, `{}` is {ty}, {hint}", n.name);
        return err(n.span, msg);
    }
    if lw.g.output(name).is_some() {
        return err(n.span, format!("the log has `{}` already", n.name));
    }
    lw.g.add_output(name, value);
    Ok(())
}

/// The error for the clause `kind` that `what` at `span` does not have.
fn needs(cx: &Ctx, kind: &str, span: Span, what: &str) -> Diagnostic {
    let mut such = example(kind).unwrap_or_default().to_string();
    if let ("model", Some(m)) = (kind, cx.models.first()) {
        such = format!("model {};", m.decl.name.name);
    }
    let a = match kind.starts_with(['a', 'e', 'i', 'o', 'u']) {
        true => "an",
        false => "a",
    };
    Diagnostic::new(
        span,
        format!("{what} needs {a} `{kind}` clause, such as `{such}`"),
    )
}

/// Lowers the step of the `optimizer` clause `clause` of the update that `when`
/// and `named` name. Marks the params in `kept` that it leaves to others.
fn optimizer(
    cx: &Ctx,
    scene: &Scene,
    clause: Option<&Clause>,
    when: &When,
    lets: &[&Stmt],
    (at, what): (Span, String),
    kept: &mut [bool],
) -> R<Step> {
    let (mi, model) = (scene.mi, scene.model);
    let defined_here = "`AdamW` comes with frugl, write any other optimizer in the program";
    let ClauseKind::Optimizer {
        name,
        args,
        only,
        groups,
    } = &clause
        .ok_or_else(|| needs(cx, "optimizer", at, &what).with_note(None, defined_here))?
        .kind
    else {
        unreachable!()
    };
    let Some(o) = cx.opts.get(name.name.as_str()) else {
        let hint = did_you_mean(&name.name, cx.opts.keys().copied());
        let d = Diagnostic::new(
            name.span,
            format!("unknown optimizer `{}`{hint}", name.name),
        );
        return Err(match hint.is_empty() {
            true => d.with_note(None, defined_here),
            false => d,
        });
    };
    let declared: Vec<&Ident> = cx.models[mi].decl.params.iter().map(|p| &p.name).collect();
    let matching = |pat: &Ident| params_matching(&declared, pat, &model.name);
    if !only.is_empty() {
        kept.fill(true);
        for pat in only {
            matching(pat)?.into_iter().for_each(|i| kept[i] = false);
        }
    }
    // The group of each param and the pattern that put it there.
    let mut owner: Vec<Option<(usize, Span)>> = vec![None; declared.len()];
    let mut members = Vec::new();
    for (k, g) in groups.iter().enumerate() {
        let mut params = Vec::new();
        for pat in &g.params {
            for i in matching(pat)? {
                match owner[i] {
                    Some((other, first)) if other != k => {
                        return Err(Diagnostic::new(
                            pat.span,
                            format!("param `{}` is already in another group", declared[i].name),
                        )
                        .with_note(Some(first), "first given here"));
                    }
                    Some(_) => {}
                    None => {
                        owner[i] = Some((k, pat.span));
                        params.push(i);
                    }
                }
            }
        }
        params.sort();
        members.push(params);
    }
    if let Some((i, (_, span))) = (owner.iter().enumerate())
        .filter(|(i, _)| kept[*i])
        .find_map(|(i, o)| Some((i, (*o)?)))
    {
        return err(
            span,
            format!(
                "this optimizer does not train param `{}`, add it to the `for` after `{}(...)`",
                declared[i].name, name.name
            ),
        );
    }
    let frozen = &scene.frozen;
    if let Some(c) = scene.find("freeze")
        && let ClauseKind::Freeze(pats) = &c.kind
    {
        for pat in pats {
            for i in matching(pat)? {
                if let Some((_, first)) = owner[i] {
                    return Err(Diagnostic::new(
                        pat.span,
                        format!(
                            "param `{}` is frozen, so it cannot be in an optimizer group",
                            declared[i].name
                        ),
                    )
                    .with_note(Some(first), "put in a group here"));
                }
            }
        }
        if frozen.iter().all(|&f| f) {
            return err(
                c.span,
                format!(
                    "every param of `{}` is frozen, so nothing would train",
                    model.name
                ),
            );
        }
    }
    if !only.is_empty() && (0..declared.len()).all(|i| frozen[i] || kept[i]) {
        return err(
            only[0].span,
            "these params are frozen, so nothing would train",
        );
    }
    let rest: Vec<(usize, Span)> = (0..declared.len())
        .filter(|&i| owner[i].is_none() && !frozen[i] && !kept[i])
        .map(|i| (i, name.span))
        .collect();
    let trained = &cx.models[mi];
    let call = Some((&args[..], name.span));
    let how = || How {
        when: Some(when),
        lets,
        ..How::default()
    };
    let mut step = lower_for(cx, o, call, None, how(), &rest, trained)?;
    let t_name = &o.step_params[2].name;
    for (k, (g, params)) in groups.iter().zip(&members).enumerate() {
        let spans = |i: &usize| (*i, owner[*i].expect("in the group").1);
        let params: Vec<(usize, Span)> = params.iter().map(spans).collect();
        let s = match &g.optimizer {
            None => {
                let group = Some((k + 1, &g.args[..]));
                lower_for(cx, o, call, group, how(), &params, trained)?
            }
            Some(other) => {
                let Some(go) = cx.opts.get(other.name.as_str()) else {
                    return Err(Diagnostic::new(
                        other.span,
                        format!("unknown optimizer `{}`", other.name),
                    )
                    .with_note(None, defined_here));
                };
                let how = How {
                    own: Some(k + 1),
                    t: Some(t_name),
                    ..how()
                };
                let call = Some((&g.args[..], other.span));
                lower_for(cx, go, call, None, how, &params, trained)?
            }
        };
        step.values.extend(s.values);
        step.groups.push(Group {
            optimizer: s.optimizer,
            params: params
                .iter()
                .map(|&(i, _)| declared[i].name.clone())
                .collect(),
            graph: s.graph,
            at: s.at,
        });
    }
    // The training step finds these numbers by name among the params.
    let graphs = (std::iter::once((&step.graph, &step.at)))
        .chain(step.groups.iter().map(|g| (&g.graph, &g.at)));
    for g in graphs.flat_map(|(g, at)| std::iter::once(g).chain(at)) {
        let args = || g.nodes.iter().flat_map(|n| &n.args);
        let read = args().filter_map(|&a| match g.node(a).op {
            Op::Scalar(s) => Some(&g.scalars[s as usize].name),
            _ => None,
        });
        for name in read {
            if let Some(p) = declared.iter().find(|p| p.name == *name) {
                return err(
                    p.span,
                    format!("the optimizer reads a number `{name}`, give the param another name"),
                );
            }
            let states = scene.t.clauses.iter().filter_map(|c| match &c.kind {
                ClauseKind::State(k) => Some(&k.name),
                _ => None,
            });
            if let Some(s) = states.into_iter().find(|s| s.name == *name) {
                return err(
                    s.span,
                    format!("the optimizer reads a number `{name}`, give the state another name"),
                );
            }
        }
    }
    Ok(step)
}

/// Builds the forward graph of a `train` block and reads its settings.
pub(crate) fn lower_train<'c>(cx: &'c Ctx<'c>, t: &TrainDecl) -> R<Module> {
    placed(t)?;
    let find = |kind: &str| find(&t.clauses, kind);
    let need = |kind: &str| {
        let what = format!("train block `{}`", t.name.name);
        find(kind).ok_or_else(|| needs(cx, kind, t.name.span, &what))
    };
    let ClauseKind::Model { name: model, from } = &need("model")?.kind else {
        unreachable!()
    };
    let Some(mi) = cx
        .models
        .iter()
        .position(|m| m.decl.name.name == model.name)
    else {
        let hint = did_you_mean(&model.name, cx.models.iter().map(|m| &*m.decl.name.name));
        let hint = match cx.models.first() {
            _ if !hint.is_empty() => hint,
            Some(m) => format!(", the program has `{}`", m.decl.name.name),
            None => format!(
                ", write `model {} {{ ... }}` with its params above",
                model.name
            ),
        };
        return err(model.span, format!("unknown model `{}`{hint}", model.name));
    };
    let declared: Vec<&Ident> = cx.models[mi].decl.params.iter().map(|p| &p.name).collect();
    let matching = |pat: &Ident| params_matching(&declared, pat, &model.name);
    let freezes: &[Ident] = match find("freeze").map(|c| &c.kind) {
        Some(ClauseKind::Freeze(pats)) => pats,
        _ => &[],
    };
    let scene = Scene {
        t,
        mi,
        model,
        frozen: (declared.iter())
            .map(|d| freezes.iter().any(|p| glob(&p.name, &d.name)))
            .collect(),
        sums: find("accumulate").is_some(),
    };
    let data = need("data")?;
    let (lw, read) = scene.lowerer(cx, data.span)?;
    let blocks = t.updates();
    let (decl, clauses) = &blocks[0];
    let Update {
        mut lw,
        when,
        step,
        clip_grad_norm,
        clips,
        grad_norm,
        kept,
        after,
        optimizer,
    } = update(cx, &scene, (lw, &read), (0, *decl, clauses))?;
    let start = kept::start(&lw, t.name.span)?;
    let mut others = Vec::new();
    for (k, (decl, clauses)) in blocks.iter().enumerate().skip(1) {
        let (lw, read) = scene.lowerer(cx, data.span)?;
        others.push(update(cx, &scene, (lw, &read), (k, *decl, clauses))?);
    }
    if !others.is_empty() {
        for kind in ["accumulate", "reward", "draft"] {
            if let Some(c) = find(kind) {
                return err(c.span, format!("`{kind}` needs a program with one `step`"));
            }
        }
    }
    let table = !read.columns.is_empty();
    let Read {
        files,
        answer_after,
        eos,
        columns,
        ..
    } = read;
    let names = |which: &[bool]| -> Vec<String> {
        (declared.iter().zip(which))
            .filter(|x| *x.1)
            .map(|x| x.0.name.clone())
            .collect()
    };
    let mut frozen = names(&scene.frozen);

    let mut count = |e: &Expr, what: &str| -> R<u64> { positive(lw.num(e)?, e.span, what) };
    let accumulate = match find("accumulate").map(|c| &c.kind) {
        Some(ClauseKind::Accumulate(e)) => count(e, "`accumulate`")?,
        _ => 1,
    };
    let draft = match find("draft").map(|c| &c.kind) {
        Some(ClauseKind::Draft(e)) => match count(e, "`draft`")? {
            1 => {
                return err(
                    e.span,
                    "`draft` guesses at least 2 tokens at once, as in `draft 16;`",
                );
            }
            _ if table => {
                return err(
                    e.span,
                    "`draft` guesses tokens, so its data is text, not `columns`",
                );
            }
            n => Some(n),
        },
        _ => None,
    };
    let steps = match find("steps").map(|c| &c.kind) {
        Some(ClauseKind::Steps(e)) => Some(count(e, "`steps`")?),
        _ => None,
    };
    let eval = match find("eval").map(|c| &c.kind) {
        Some(ClauseKind::Eval { every, on, batches }) => {
            if !files.iter().any(|(n, _)| *n == on.name) {
                let known: Vec<_> = files.iter().map(|(n, _)| format!("`{n}`")).collect();
                return err(
                    on.span,
                    format!(
                        "unknown data source `{}`, the data has {}",
                        on.name,
                        known.join(" and ")
                    ),
                );
            }
            Some(Eval {
                every: count(every, "`every`")?,
                on: on.name.clone(),
                batches: count(batches, "`batches`")?,
            })
        }
        _ => None,
    };
    let agent = match find("agent").map(|c| (c.span, &c.kind)) {
        Some((span, ClauseKind::Agent(command))) => {
            if command.trim().is_empty() {
                return err(span, "the `agent` command is empty");
            }
            if find("reward").is_none() {
                return err(
                    span,
                    "an `agent` clause needs a `reward` clause that scores what the agent \
                     prints, such as `reward \"python3 reward.py\";`",
                );
            }
            // A run has any number of calls, so a step has any number of
            // batches, whose gradients only a step that accumulates adds up.
            if accumulate < 2 {
                return err(
                    span,
                    "an `agent` clause needs `accumulate 2;` or more, the prompts of each step",
                );
            }
            Some(command.clone())
        }
        _ => None,
    };
    let grpo = match (find("reward"), find("sample")) {
        (None, None) => None,
        (Some(c), None) => {
            return err(
                c.span,
                "a `reward` clause needs a `sample` clause, such as \
                 `sample group 8, tokens 200, temperature 1.0;`",
            );
        }
        (None, Some(c)) => {
            return err(
                c.span,
                "`sample` draws replies for a `reward` command, so it needs a `reward` clause",
            );
        }
        (Some(r), Some(_)) if table => {
            return err(
                r.span,
                "a `reward` command scores replies to the prompts of `tokens(\"file.jsonl\", B, T)`, \
                 not `columns`",
            );
        }
        (Some(r), Some(s)) => {
            let ClauseKind::Reward(command) = &r.kind else {
                unreachable!("found by name")
            };
            if command.trim().is_empty() {
                return err(r.span, "the `reward` command is empty");
            }
            let ClauseKind::Sample(items) = &s.kind else {
                unreachable!("found by name")
            };
            let (mut group, mut tokens, mut temperature) = (None, None, None);
            for (name, e) in items {
                let slot = match name.name.as_str() {
                    "group" => &mut group,
                    "tokens" => &mut tokens,
                    "temperature" => &mut temperature,
                    _ => {
                        return err(
                            name.span,
                            format!(
                                "unknown `sample` setting `{}`, expected `group`, `tokens` or \
                                 `temperature`",
                                name.name
                            ),
                        );
                    }
                };
                if slot.is_some() {
                    return err(name.span, format!("`{}` is given twice", name.name));
                }
                *slot = Some((name, e));
            }
            let need = |n: &str| {
                Diagnostic::new(
                    s.span,
                    format!(
                        "`sample` needs `{n}`, as in `sample group 8, tokens 200, temperature 1.0;`"
                    ),
                )
            };
            let group = group.ok_or_else(|| need("group"))?.1;
            let tokens = tokens.ok_or_else(|| need("tokens"))?.1;
            let temperature = temperature.ok_or_else(|| need("temperature"))?.1;
            let (group, tokens) = (count(group, "`group`")?, count(tokens, "`tokens`")?);
            let t = lw.num(temperature)?.to_f64();
            if !(t >= 0.0 && t.is_finite()) {
                return err(
                    temperature.span,
                    "`temperature` must be a number of at least 0",
                );
            }
            Some(Grpo {
                reward: command.clone(),
                agent,
                group,
                tokens,
                temperature: t,
            })
        }
    };
    let budget = match find("budget").map(|c| &c.kind) {
        Some(ClauseKind::Budget(Some((n, unit)))) => {
            let scale = size_unit(&unit.name).or_else(|e| err(unit.span, e.to_string()))?;
            let v = lw.num(n)?.to_f64();
            Some(size_bytes(v, scale).or_else(|e| err(n.span, e))?)
        }
        _ => None,
    };
    let allow = match find("allow").map(|c| &c.kind) {
        Some(ClauseKind::Allow(items)) => items.iter().map(storage).collect::<R<_>>()?,
        _ => Vec::new(),
    };
    let stored = match find("store").map(|c| &c.kind) {
        Some(ClauseKind::Store(a, exact, own)) => {
            let kind = |d: &Ident| match &*d.name {
                "f32" => DType::F32,
                "fp4" => DType::Fp4,
                _ => DType::Q8,
            };
            let own = own.iter().map(|(d, p)| (p, kind(d)));
            let all: Vec<_> = std::iter::once((exact, DType::BF16)).chain(own).collect();
            for (pat, d) in all.iter().flat_map(|(p, d)| p.iter().map(move |p| (p, *d))) {
                for i in matching(pat)? {
                    let mut params = lw.g.params.iter_mut();
                    let param = params.find(|p| p.name == declared[i].name);
                    param.expect("a declared param").stored = Some(d);
                }
            }
            let dtype = storage_of(a)?;
            let wide = all.iter().find(|(_, d)| *d == DType::Q8);
            if let (Some((names, _)), false) = (wide, dtype == DType::Q4) {
                return err(
                    names[0].span,
                    "`q8 for` takes params out of 4 bits, write it after `store k4 for frozen` or \
                     `store q4 for frozen`",
                );
            }
            if let (Some((names, _)), "params") =
                (all.iter().find(|(_, d)| *d == DType::F32), &*a.class.name)
            {
                return err(
                    names[0].span,
                    "`f32 for` takes frozen params out of the others, write it after `store bf16 for \
                     frozen`",
                );
            }
            if let (Some((names, _)), "params") =
                (all.iter().find(|(_, d)| *d == DType::Fp4), &*a.class.name)
            {
                return err(
                    names[0].span,
                    "`fp4 for` takes frozen params out of the others, write it after `store q4 for \
                     frozen`",
                );
            }
            if a.dtype.name == K4 {
                if let (Some(c), _) | (_, Some(c)) = (find("step"), find("state")) {
                    return err(
                        c.span,
                        "a program with this line stores its frozen params in q4, not in k4",
                    );
                }
                let keeps = |p: &ParamInfo| p.stored.is_none() && frozen.contains(&p.name);
                let known = lw.g.params.len();
                lw.g = k4::split(std::mem::take(&mut lw.g), keeps);
                frozen.extend(lw.g.params[known..].iter().map(|p| p.name.clone()));
            }
            if dtype == DType::Ternary {
                // What trains leaves its three values, also where the trained model
                // stores all params in this type. `Module::untrained` takes it back.
                let params = lw.g.params.iter_mut();
                (params.filter(|p| p.stored.is_none() && !frozen.contains(&p.name)))
                    .for_each(|p| p.stored = Some(DType::F32));
            }
            let src = lw.cx.src;
            let told = |last: &Ident| {
                let rest = src.get(last.span.hi as usize..).unwrap_or("");
                (rest.lines().next()).is_some_and(|l| l.contains(EXCEPT_NOTE))
            };
            // The params that `except` names are in bf16, unless the clause
            // stores all in another type that does not quantize.
            if let ([first, .., last] | [first @ last], DType::F16 | DType::F32) =
                (&exact[..], dtype)
                && !told(last)
            {
                let names: Vec<&str> = exact.iter().map(|p| &*p.name).collect();
                let (d, names) = (dtype.name(), names.join(", "));
                let what = format!(
                    "`except` keeps params out of q8, q4 and ternary only, so these are stored in {d} too"
                );
                let fix = format!(
                    "write `store {d} for frozen;`, or `store q4 for frozen except {names};` to \
                     store the others in 4 bits. With `--weights q8` or `q4` the names count"
                );
                let at = first.span.to(last.span);
                (lw.warnings).push(Diagnostic::new(at, what).with_note(None, fix));
            }
            Some((dtype, a.class.name == "params"))
        }
        _ => None,
    };
    let mut warnings = std::mem::take(&mut lw.warnings);
    // The params that learn nothing in any step.
    let mut idle = unused(&lw.g, &declared, &scene.frozen);
    let mut left = kept.clone();
    for u in &others {
        let here = unused(&u.lw.g, &declared, &scene.frozen);
        idle = (idle.iter().zip(here)).map(|(a, b)| *a && b).collect();
        if u.step.is_some() {
            left = (left.iter().zip(&u.kept)).map(|(a, b)| *a && *b).collect();
        }
    }
    for (i, p) in declared.iter().enumerate() {
        if left[i] && !idle[i] && !scene.frozen[i] {
            let msg = format!(
                "no optimizer trains param `{0}`, so it keeps its start value: add it to the `for` of \
                 one or write `freeze {0};`",
                p.name
            );
            warnings.push(Diagnostic::new(p.span, msg));
        }
    }
    warnings.extend((declared.iter().zip(idle)).filter(|p| p.1).map(|(p, _)| {
        let msg = format!(
            "the loss does not use param `{}`, so it learns nothing",
            p.name
        );
        Diagnostic::new(p.span, msg)
    }));
    for c in &t.clauses {
        if let ClauseKind::State(k) = &c.kind
            && k.ty.is_some()
            && !t.all().any(
                |c| matches!(&c.kind, ClauseKind::Update { name, .. } if name.name == k.name.name),
            )
        {
            let msg = format!(
                "no `update` changes `{}`, so it keeps its start value",
                k.name.name
            );
            warnings.push(Diagnostic::new(k.name.span, msg));
        }
    }
    for c in std::iter::once(optimizer).chain(others.iter().map(|u| u.optimizer)) {
        if let Some(ClauseKind::Optimizer { args, groups, .. }) = c.map(|c| &c.kind) {
            for args in std::iter::once(args).chain(groups.iter().map(|g| &g.args)) {
                warnings.extend(given_twice(args));
            }
        }
    }
    if let Some(step) = &step {
        for c in &t.clauses {
            let ClauseKind::State(k) = &c.kind else {
                continue;
            };
            let mut states = (step.graph.states.iter())
                .chain(step.groups.iter().flat_map(|g| &g.graph.states))
                .map(|s| &s.name);
            if k.ty.is_none() && states.any(|s| *s == k.name.name) {
                let msg = format!(
                    "`{}` is a state of the optimizer, give this one another name",
                    k.name.name
                );
                return err(k.name.span, msg);
            }
        }
    }
    let one = others.is_empty() && after.is_none() && start.is_none();
    if let Some(c) = find("allow").filter(|_| !one && allow.iter().any(|a| a.0 == DType::I8)) {
        let msg = "`store int8 for optimizer` works in a program without copies of the model, \
                   updates after the step and `step` blocks: take it out";
        return err(c.span, msg);
    }
    // Every graph stores a param in the same way.
    let params = lw.g.params.clone();
    let same = |g: Graph| {
        let params = params.clone();
        valid(Graph { params, ..g }, t.name.span)
    };
    let mut more = Vec::new();
    for u in others {
        warnings.extend(u.lw.warnings);
        more.push(Part {
            when: u.when,
            graph: same(u.lw.g)?,
            step: u.step,
            clip_grad_norm: u.clip_grad_norm,
            clips: u.clips,
            grad_norm: u.grad_norm,
            kept: names(&u.kept),
            after: u.after.map(same).transpose()?,
        });
    }
    Ok(Module {
        warnings,
        budget_at: find("budget").map(|c| c.span),
        optimizer_at: optimizer.map(|c| c.span),
        choices: lw.choices,
        graph: valid(lw.g, t.name.span)?,
        after: after.map(same).transpose()?,
        start: start.map(same).transpose()?,
        more,
        train: Some(Train {
            name: t.name.name.clone(),
            model: model.name.clone(),
            checkpoint: from.clone(),
            tensors: named_tensors(cx.models[mi].decl),
            data: files,
            answer_after,
            eos,
            columns,
            frozen,
            kept: names(&kept),
            when,
            clip_grad_norm,
            clips,
            grad_norm,
            accumulate,
            steps,
            eval,
            budget,
            allow,
            frozen_dtype: stored.map(|s| s.0),
            params_bf16: stored.is_some_and(|s| s.1),
            grpo,
            draft,
        }),
        step,
    })
}

/// Whether each param of `declared` learns nothing from the loss of `g`: the
/// loss does not depend on it. A
/// `frozen` param does not train anyway, so it is not idle.
fn unused(g: &Graph, declared: &[&Ident], frozen: &[bool]) -> Vec<bool> {
    let mut read = vec![false; g.nodes.len()];
    if let Some(loss) = g.output("loss") {
        read[loss.index()] = true;
    }
    let mut used = Vec::new();
    // The args of a node come before it.
    for (i, node) in g.nodes.iter().enumerate().rev() {
        if read[i] {
            node.args.iter().for_each(|a| read[a.index()] = true);
            if let Op::Param(p) = node.op {
                used.push(g.params[p as usize].name.as_str());
            }
        }
    }
    (declared.iter().zip(frozen))
        .map(|(p, frozen)| !frozen && !used.contains(&p.name.as_str()))
        .collect()
}

/// Lowers the step of `o` for the model's `params`, given by their index
/// and the span that chose them. An elementwise step is lowered once. A
/// step that declares its param's type is lowered at each type a param may
/// have: its own and, for a stacked param that is read one layer at a time,
/// that of one layer. A param that fits none of them is an error.
fn lower_for(
    cx: &Ctx,
    o: &OptDecl,
    call: Option<(&[Arg], Span)>,
    group: Option<(usize, &[Arg])>,
    how: How,
    params: &[(usize, Span)],
    model: &Model,
) -> R<Step> {
    let types = &model.params;
    let name = |i: usize| &model.decl.params[i].name.name;
    if o.param_ty.is_none() {
        return lower_step(cx, o, call, group, &how);
    }
    let candidates = |i: usize| {
        let ty = &types[i].0;
        let layer = (ty.rank() > 0).then(|| ty.with_shape(&ty.shape[1..]));
        std::iter::once(ty.clone()).chain(layer)
    };
    if types.is_empty() {
        return Err(Diagnostic::new(
            model.decl.name.span,
            format!(
                "model `{}` has no params, but optimizer `{}` needs the type of one",
                model.decl.name.name, o.name.name
            ),
        )
        .with_note(
            None,
            "declare one, such as `param w: f32[2, 3] = normal(0.02);`",
        ));
    }
    // A step with no params left to update still gives the values of its
    // hyperparameters, at the type of any param.
    let wanted: Vec<(usize, Span)> = match params {
        [] => (0..types.len()).map(|i| (i, o.name.span)).collect(),
        _ => params.to_vec(),
    };
    let mut tried: Vec<(TensorType, R<Step>)> = Vec::new();
    // Each type tried, with the step at it or why the step does not take
    // a param of that type. An error in a step that takes the type is the
    // program's error.
    let lower = |tried: &mut Vec<(TensorType, R<Step>)>, ty: TensorType| -> R<bool> {
        if let Some((_, r)) = tried.iter().find(|(t, _)| *t == ty) {
            return Ok(r.is_ok());
        }
        if let Err(d) = takes(cx, o, &ty) {
            tried.push((ty, Err(d)));
            return Ok(false);
        }
        let how = How {
            ty: Some(ty.clone()),
            own: how.own,
            t: how.t,
            when: how.when,
            lets: how.lets,
        };
        tried.push((ty, Ok(lower_step(cx, o, call, group, &how)?)));
        Ok(true)
    };
    let mut first_err = None;
    for &(i, span) in &wanted {
        let mut fits = false;
        for ty in candidates(i) {
            fits |= lower(&mut tried, ty)?;
        }
        if fits || first_err.is_some() {
            continue;
        }
        let ty = &types[i].0;
        let Some((_, Err(d))) = tried.iter().find(|(t, _)| t == ty) else {
            unreachable!("lowered above")
        };
        let mut e = Diagnostic::new(
            span,
            format!(
                "optimizer `{}` cannot update param `{}` of type {ty}: {}",
                o.name.name,
                name(i),
                d.message
            ),
        );
        // Binding the param explains itself with a note on its type.
        match d.notes.is_empty() {
            true => e = e.with_note(Some(d.span), "in this step"),
            false => e.notes.extend(d.notes.iter().cloned()),
        }
        let hint = format!(
            "leave `{}` out of the params of `{}` to update it with another optimizer",
            name(i),
            o.name.name
        );
        first_err = Some(e.with_note(None, hint));
    }
    let mut at = Vec::new();
    let mut first = None;
    for (_, r) in tried {
        if let Ok(s) = r {
            at.push(s.graph.clone());
            first.get_or_insert(s);
        }
    }
    match (first, first_err) {
        (Some(s), None) => Ok(Step { at, ..s }),
        (Some(s), Some(_)) if params.is_empty() => Ok(Step { at, ..s }),
        (_, e) => Err(e.expect("a model has params")),
    }
}

/// The params of `model` that name their tensor, and the names.
pub(crate) fn named_tensors(model: &ModelDecl) -> Vec<(String, String)> {
    let named = |p: &ParamDecl| Some((p.name.name.clone(), p.from.as_ref()?.0.clone()));
    model.params.iter().filter_map(named).collect()
}

/// The indices of the params in `declared` whose names match `pat`, in
/// declaration order. No match is an error.
pub(crate) fn params_matching(declared: &[&Ident], pat: &Ident, model: &str) -> R<Vec<usize>> {
    let found: Vec<usize> = (declared.iter().enumerate())
        .filter(|(_, p)| glob(&pat.name, &p.name))
        .map(|(i, _)| i)
        .collect();
    if found.is_empty() {
        return err(
            pat.span,
            format!(
                "no param of `{model}` matches `{}`{}",
                pat.name,
                did_you_mean(&pat.name, declared.iter().map(|p| &*p.name))
            ),
        );
    }
    Ok(found)
}

/// The start of the comment that `frugl new` puts after an `except`. It says
/// what the names are for, so such a line gets no warning.
pub const EXCEPT_NOTE: &str = "// q8 and q4 round";

/// The dtype q4 with the lowest value of each block next to it, which a
/// `store` clause names.
const K4: &str = "k4";

/// The buffers that `allow store` can name.
const CLASSES: [&str; 4] = ["activations", "optimizer", "params", "grads"];

/// The storage that `allow store DTYPE for CLASS` allows.
fn storage(a: &AllowItem) -> R<(DType, String)> {
    let d = match a.dtype.name.as_str() {
        "bf16" => DType::BF16,
        "f16" => DType::F16,
        "i8" | "int8" => DType::I8,
        d => {
            return err(
                a.dtype.span,
                format!("cannot store in `{d}`, use bf16, f16 or int8"),
            );
        }
    };
    let class = a.class.name.as_str();
    if !CLASSES.contains(&class) {
        return err(
            a.class.span,
            format!("unknown class `{class}`, use activations, optimizer, params or grads"),
        );
    }
    Ok((d, class.to_string()))
}

/// The dtype of the frozen params in `store DTYPE for frozen`, or of every
/// param in `store bf16 for params`.
fn storage_of(a: &AllowItem) -> R<DType> {
    if a.class.name == "params" {
        return match a.dtype.name.as_str() {
            "bf16" => Ok(DType::BF16),
            other => err(
                a.dtype.span,
                format!("cannot train params stored in `{other}`, write `store bf16 for params;`"),
            ),
        };
    }
    if a.class.name != "frozen" {
        return err(
            a.class.span,
            match CLASSES.contains(&a.class.name.as_str())
                && matches!(a.dtype.name.as_str(), "bf16" | "f16")
            {
                true => format!(
                    "`store` is for the frozen params, write `allow store {} for {};`",
                    a.dtype.name, a.class.name
                ),
                false => format!("unknown class `{}`, use frozen or params", a.class.name),
            },
        );
    }
    if a.dtype.name == K4 {
        return Ok(DType::Q4);
    }
    match DType::from_name(&a.dtype.name) {
        Some(
            d @ (DType::BF16 | DType::F16 | DType::F32 | DType::Q8 | DType::Q4 | DType::Ternary),
        ) => Ok(d),
        Some(DType::Fp4) => err(
            a.dtype.span,
            "fp4 is exact only for weights that were released in MXFP4, so name those: write \
             `store q4 for frozen, fp4 for NAMES;`",
        ),
        _ => err(
            a.dtype.span,
            format!(
                "cannot store frozen params in `{}`, use bf16, f16, f32, q8, q4, k4 or ternary",
                a.dtype.name
            ),
        ),
    }
}

/// Reads a memory size such as `1.5GiB`, `64 MiB` or `2GB` exactly as a
/// `budget` clause does: a positive number, which may be an expression,
/// and a unit, with or without a space between them.
pub fn parse_size(text: &str) -> Result<u64, String> {
    let (n, unit) = crate::parse::size(text).map_err(|d| d.message)?;
    let cx = Ctx {
        src: text,
        ..Ctx::default()
    };
    let v = Lowerer::new(&cx, "const", Phase::Forward)
        .num(&n)
        .map_err(|d| d.message)?
        .to_f64();
    let Some(unit) = unit else {
        if v == 0.0 {
            return Err("the budget must be positive".into());
        }
        return Err(format!(
            "a size needs a unit, such as {}GiB",
            n.span.text(text)
        ));
    };
    size_bytes(v, size_unit(&unit.name).map_err(|e| e.to_string())?)
}

/// Reads a budget given outside the program, as `--budget` is: `none`, a
/// whole number of bytes such as `594304`, as the plan report prints it,
/// or a size that [`parse_size`] reads.
pub fn parse_budget(text: &str) -> Result<Option<u64>, String> {
    let text = text.trim();
    if text == "none" {
        return Ok(None);
    }
    if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) {
        return match text.parse() {
            Ok(0) => Err("the budget must be positive".into()),
            Ok(bytes) => Ok(Some(bytes)),
            Err(_) => Err("the number of bytes is too large".into()),
        };
    }
    match parse_size(text) {
        Ok(bytes) => Ok(Some(bytes)),
        // The parser's message is about the number or the unit.
        Err(e) if text.starts_with(|c: char| c.is_ascii_digit()) => Err(e),
        Err(_) => {
            Err("expected a size such as 1.5GiB or 64MiB, a byte count like 594304 or none".into())
        }
    }
}

/// `v` units of `scale` bytes, rounded to whole bytes.
fn size_bytes(v: f64, scale: u64) -> Result<u64, String> {
    if !(v > 0.0 && v.is_finite()) {
        return Err("the budget must be positive".into());
    }
    Ok((v * scale as f64).round() as u64)
}

/// The count `n`, which `what` takes.
fn positive(n: Num, span: Span, what: &str) -> R<u64> {
    n.positive_int().ok_or_else(|| {
        let end = match n {
            Num::Float(v) if (1.0..1e15).contains(&v) && v.fract() == 0.0 => {
                format!("write `{v}` for {n}")
            }
            _ => format!("got {n}"),
        };
        Diagnostic::new(span, format!("{what} must be a positive integer, {end}"))
    })
}

/// The bytes in one `unit` of a memory size: `B`, the SI units `KB`, `MB`
/// and `GB`, or the binary units `KiB`, `MiB` and `GiB`. A bare `K`, `M` or
/// `G` could mean either, so it is an error. Case does not matter.
pub(crate) fn size_unit(unit: &str) -> Result<u64, BadUnit> {
    Ok(match unit.to_ascii_lowercase().as_str() {
        "b" => 1,
        "kb" => 1_000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        "kib" => 1 << 10,
        "mib" => 1 << 20,
        "gib" => 1 << 30,
        "k" | "m" | "g" => return Err(BadUnit::Ambiguous(unit.to_string())),
        _ => return Err(BadUnit::Unknown(unit.to_string())),
    })
}

/// A word that [`size_unit`] does not take as a unit.
pub(crate) enum BadUnit {
    /// `K`, `M` or `G`, which could be binary or SI.
    Ambiguous(String),
    /// Any other word.
    Unknown(String),
}

impl fmt::Display for BadUnit {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            BadUnit::Ambiguous(unit) => {
                let u = unit.to_ascii_uppercase();
                write!(
                    f,
                    "unit `{unit}` is ambiguous, use {u}iB (binary) or {u}B (SI)"
                )
            }
            BadUnit::Unknown(unit) => {
                write!(
                    f,
                    "unknown unit `{unit}`, use B, KB, MB, GB, KiB, MiB or GiB"
                )
            }
        }
    }
}

/// The argument named `p` in `a`.
fn named_arg<'a>(a: &'a [Arg], p: &str) -> Option<&'a Arg> {
    a.iter()
        .find(|a| a.name.as_ref().is_some_and(|n| n.name == p))
}

/// A warning for each argument of an optimizer that is there before under
/// the same name. It is no error, as such programs always compiled.
fn given_twice(args: &[Arg]) -> impl Iterator<Item = Diagnostic> {
    args.iter().filter_map(|a| {
        let n = a.name.as_ref()?;
        let what = format!(
            "`{0}` is given twice and only the first counts, remove one",
            n.name
        );
        let first = named_arg(args, &n.name)?;
        (!std::ptr::eq(first, a)).then(|| Diagnostic::new(n.span, what))
    })
}

/// Whether `name` matches `pattern`, in which `*` matches any run of
/// characters.
pub(crate) fn glob(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((head, rest)) => {
            let Some(name) = name.strip_prefix(head) else {
                return false;
            };
            let rest = rest.trim_start_matches('*');
            (0..=name.len()).any(|i| name.is_char_boundary(i) && glob(rest, &name[i..]))
        }
    }
}

fn clause_name(c: &ClauseKind) -> &'static str {
    match c {
        ClauseKind::Model { .. } => "model",
        ClauseKind::Data(_) => "data",
        ClauseKind::Batch(_) => "batch",
        ClauseKind::Loss(_) => "loss",
        ClauseKind::Optimizer { .. } => "optimizer",
        ClauseKind::Freeze(_) => "freeze",
        ClauseKind::ClipGradNorm(..) => "clip_grad_norm",
        ClauseKind::Accumulate(_) => "accumulate",
        ClauseKind::Draft(_) => "draft",
        ClauseKind::Steps(_) => "steps",
        ClauseKind::Eval { .. } => "eval",
        ClauseKind::Budget(_) => "budget",
        ClauseKind::Allow(_) => "allow",
        ClauseKind::Store(..) => "store",
        ClauseKind::Reward(_) => "reward",
        ClauseKind::Agent(_) => "agent",
        ClauseKind::Sample(_) => "sample",
        ClauseKind::State(_) => "state",
        ClauseKind::Let(_) => "let",
        ClauseKind::Log(_) => "log",
        ClauseKind::Update { .. } => "update",
        ClauseKind::Step(_) => "step",
    }
}

/// `X` if `e` is `mean(X)`, which on `lines` counts only the answers.
pub(crate) fn mean_of(e: &Expr) -> Option<&Expr> {
    match &e.kind {
        ExprKind::Call(f, args) if f.name == "mean" => match &args[..] {
            [Arg { name: None, value }] => Some(value),
            _ => None,
        },
        _ => None,
    }
}

/// The loss `e` on `lines`, where only the answers count. `mean(X)` with a
/// value of `X` for each target of the batch `bt` is the mean over the
/// targets that count: `sum(X * batch.mask) / sum(batch.mask)`. Any other
/// loss has to read `batch.mask` itself, or it would count the questions
/// and the empty places after short lines.
fn answer_loss(lw: &mut Lowerer, e: &Expr, bt: &[usize]) -> R<NodeId> {
    let bad = || {
        Err(Diagnostic::new(
            e.span,
            "with `lines` only the answers count, so the loss must be the `mean` of a value for \
             each target, as in `mean(cross_entropy(forward(model, batch.idx), batch.tgt))`",
        )
        .with_note(
            None,
            "for another loss write `sum(X * batch.mask) / sum(batch.mask)`, where `X` has a value for \
             each target. If `X` reads only some places, take the same places of `batch.mask`",
        ))
    };
    let Some(each) = mean_of(e) else {
        let loss = lw.tensor(e)?;
        return match lw.g.inputs.iter().any(|i| i.name == "mask") {
            true => Ok(loss),
            false => bad(),
        };
    };
    let x = lw.tensor(each)?;
    if lw.ty(x).shape != bt {
        return bad();
    }
    // A name that no program can write.
    lw.bind("each target", Val::Tensor(x), Binding::Train);
    let ident = |name: &str| Ident {
        name: name.into(),
        span: e.span,
    };
    let expr = |kind| Expr { kind, span: e.span };
    let name = |n: &str| Box::new(expr(ExprKind::Name(n.into())));
    let mask = || Box::new(expr(ExprKind::Field(name("batch"), ident("mask"))));
    let sum = |value| {
        let args = vec![Arg { name: None, value }];
        Box::new(expr(ExprKind::Call(ident("sum"), args)))
    };
    let counted = expr(ExprKind::Binary(BinOp::Mul, name("each target"), mask()));
    let mean = ExprKind::Binary(BinOp::Div, sum(counted), sum(*mask()));
    lw.tensor(&expr(mean))
}

/// What the data sources of a `train` block give.
struct Read {
    /// The name and the file of each source.
    files: Vec<(String, String)>,
    /// The shape of a batch of tokens, `[B, T]`, or `[B]` for columns.
    shape: Vec<usize>,
    answer_after: Option<String>,
    eos: Option<u32>,
    columns: Vec<(String, TensorType)>,
}

/// Declares the batch of `sources`, which are all `tokens` or all `lines`.
fn read_tokens(lw: &mut Lowerer, sources: &[(&Ident, &Expr)], span: Span) -> R<Read> {
    // The batch sizes as the first source writes them.
    let sizes: Vec<&Expr> = match &sources[0].1.kind {
        ExprKind::Call(_, args) => args.iter().skip(1).map(|a| &a.value).collect(),
        _ => Vec::new(),
    };
    let mut files = Vec::new();
    let mut shape: Option<(Vec<usize>, Span)> = None;
    let mut answers: Option<(Option<String>, Span)> = None;
    let mut seen = None;
    for (name, e) in sources {
        let (path, s, after, grams) = source(lw, e)?;
        if let Some((first, fspan)) = &answers
            && *first != after
        {
            return Err(Diagnostic::new(
                e.span,
                "data sources must all be `tokens` or all be `lines` with the same `answer_after`",
            )
            .with_note(Some(*fspan), "first source"));
        }
        answers.get_or_insert((after, e.span));
        if let Some((first, fspan)) = &shape
            && *first != s
        {
            return Err(Diagnostic::new(
                e.span,
                format!(
                    "data sources must have the same batch shape: {s:?} here, {first:?} before"
                ),
            )
            .with_note(Some(*fspan), "first source"));
        }
        shape.get_or_insert((s, e.span));
        if *seen.get_or_insert(grams) != grams {
            return err(
                e.span,
                "data sources must all have the same `grams` and `eos`",
            );
        }
        files.push((name.name.clone(), path));
    }
    let grams = seen.flatten();
    lw.grams = grams.map(|g| g.0);
    let answer_after = answers.unwrap().0;
    let shape = shape.unwrap().0;
    let bt = shape[..2].to_vec();
    lw.image = shape.get(2).copied();
    let idx = lw.input("idx", TensorType::new(DType::I32, bt.clone()), span)?;
    let tgt = lw.input("tgt", TensorType::new(DType::I32, bt.clone()), span)?;
    for n in [idx, tgt] {
        lw.write_sizes(n, 0, &sizes[..2]);
    }
    lw.bind(
        "batch",
        Val::Batch(vec![("idx".into(), idx), ("tgt".into(), tgt)]),
        Binding::Train,
    );
    Ok(Read {
        files,
        shape: bt,
        answer_after,
        eos: grams.map(|g| g.1),
        columns: Vec::new(),
    })
}

/// Whether the data source `e` is a call of `columns`.
fn is_columns(e: &Expr) -> bool {
    matches!(&e.kind, ExprKind::Call(f, _) if f.name == "columns")
}

/// Declares the batch of `sources`, which are all `columns("file")`, with
/// the columns that `clause`, the `batch` clause, names.
fn read_columns(lw: &mut Lowerer, sources: &[(&Ident, &Expr)], clause: Option<&Clause>) -> R<Read> {
    let mut files = Vec::new();
    for (name, e) in sources {
        if !is_columns(e) {
            return err(e.span, "data sources must all be `columns` or none of them");
        }
        let ExprKind::Call(_, args) = &e.kind else {
            unreachable!("a call of `columns`")
        };
        let [
            Arg {
                name: None,
                value:
                    Expr {
                        kind: ExprKind::Str(path),
                        ..
                    },
            },
        ] = &args[..]
        else {
            return err(
                e.span,
                "`columns` takes only its file, as in `columns(\"train.safetensors\")`, and the \
                 `batch` clause gives the shapes",
            );
        };
        files.push((name.name.clone(), path.clone()));
    }
    let Some(Clause {
        kind: ClauseKind::Batch(list),
        ..
    }) = clause
    else {
        return err(
            sources[0].1.span,
            "`columns` needs a `batch` clause that names the columns to read, as in \
             `batch x: f32[B, 8], y: f32[B];`",
        );
    };
    let mut columns: Vec<(String, TensorType)> = Vec::new();
    let mut fields = Vec::new();
    for (name, t) in list {
        if columns.iter().any(|c| c.0 == name.name) {
            return err(name.span, format!("column `{}` is given twice", name.name));
        }
        let ty = lw.eval_type(t, &HashMap::new())?;
        if !matches!(ty.dtype, DType::F32 | DType::I32) {
            return err(
                t.span,
                format!("a column is f32 or i32, not {}", ty.dtype.name()),
            );
        }
        let Some(&rows) = ty.shape.first() else {
            return err(
                t.span,
                format!(
                    "the first size of a column is the batch, as in `{}: {}[B]`",
                    name.name,
                    ty.dtype.name()
                ),
            );
        };
        if let Some((first, of)) = columns.first().filter(|c| c.1.shape[0] != rows) {
            return err(
                t.span,
                format!(
                    "every column has the batch as its first size: {rows} here, {} in `{first}`",
                    of.shape[0]
                ),
            );
        }
        // The dot keeps the input apart from a param of the same name.
        let n = lw.input(&format!("batch.{}", name.name), ty.clone(), name.span)?;
        lw.write_type(n, t);
        fields.push((name.name.clone(), n));
        columns.push((name.name.clone(), ty));
    }
    lw.columns = true;
    lw.bind("batch", Val::Batch(fields), Binding::Train);
    Ok(Read {
        files,
        shape: vec![columns[0].1.shape[0]],
        answer_after: None,
        eos: None,
        columns,
    })
}

/// A data source: `tokens("file.bin", B, T)` or
/// `lines("file.txt", B, T, answer_after = " > ")`. Returns the path, the
/// batch shape, with the channels of `image = C` after it for data with
/// pictures, the text that `answer_after` gives and the numbers of
/// `grams = P, eos = TOKEN`.
#[allow(clippy::type_complexity)]
fn source(
    lw: &mut Lowerer,
    e: &Expr,
) -> R<(String, Vec<usize>, Option<String>, Option<(usize, u32)>)> {
    let bad = || {
        err(
            e.span,
            "a data source must be `tokens(\"file\", B, T)`, \
             `lines(\"file.txt\", B, T, answer_after = \" > \")` or \
             `columns(\"file.safetensors\")`",
        )
    };
    let ExprKind::Call(f, args) = &e.kind else {
        return bad();
    };
    let (args, after) = match f.name.as_str() {
        "lines" => {
            let (args, after) = answer_after(args, e.span)?;
            (args, Some(after))
        }
        _ => (&args[..], None),
    };
    let [path, dims @ ..] = args else {
        return bad();
    };
    let is = |a: &Arg, name: &str| a.name.as_ref().is_some_and(|n| n.name == name);
    let (dims, grams) = match dims {
        [dims @ .., p, eos] if f.name == "tokens" && is(p, "grams") && is(eos, "eos") => {
            let Some(p) = lw.num(&p.value)?.positive_int() else {
                return err(p.value.span, "`grams` must be a positive integer");
            };
            let token = lw.num(&eos.value)?;
            let token = match token.positive_int() {
                Some(n) => u32::try_from(n).ok(),
                None => (token.to_f64() == 0.0).then_some(0),
            };
            let Some(token) = token else {
                return err(eos.value.span, "`eos` must be the number of a token");
            };
            (dims, Some((p as usize, token)))
        }
        [.., a] if f.name == "tokens" && (is(a, "grams") || is(a, "eos")) => {
            return err(
                a.value.span,
                "`grams` and `eos` go together at the end, as in \
                 `tokens(\"file\", B, T, grams = P, eos = TOKEN)`",
            );
        }
        _ => (dims, None),
    };
    let named: Vec<_> = (dims.iter())
        .map(|a| a.name.as_ref().map(|n| n.name.as_str()))
        .collect();
    let known = match f.name.as_str() {
        "tokens" => matches!(named[..], [None, None] | [None, None, Some("image")]),
        "lines" => matches!(named[..], [None, None]),
        _ => false,
    };
    if path.name.is_some() || !known {
        return bad();
    }
    let at = path.value.span;
    let ExprKind::Str(path) = &path.value.kind else {
        return bad();
    };
    // `"C:\new.txt"` has one.
    if path.contains('\n') {
        return err(
            at,
            "`\\n` in a file name is a line break, write `/` or `\\\\` between folders",
        );
    }
    let mut shape = Vec::new();
    for d in dims {
        let what = match d.name {
            Some(_) => "`image`",
            None => "each size of the batch",
        };
        shape.push(positive(lw.num(&d.value)?, d.value.span, what)? as usize);
    }
    Ok((path.clone(), shape, after, grams))
}

/// The arguments of `lines(...)` before its last one, `answer_after`, and
/// the text that this one gives.
fn answer_after(args: &[Arg], span: Span) -> R<(&[Arg], String)> {
    let last = args
        .split_last()
        .filter(|(a, _)| a.name.as_ref().is_some_and(|n| n.name == "answer_after"));
    let Some((after, rest)) = last else {
        return err(
            span,
            "`lines` needs the text between a question and its answer, as in \
             `lines(\"pairs.txt\", B, T, answer_after = \" > \")`",
        );
    };
    match &after.value.kind {
        ExprKind::Str(s) if !s.trim_matches(' ').is_empty() && !s.contains(['\n', '\r']) => {
            Ok((rest, s.clone()))
        }
        _ => err(
            after.value.span,
            "`answer_after` must be the text between a question and its answer in quotes, \
             such as \" > \"",
        ),
    }
}
