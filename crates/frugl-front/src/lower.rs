//! Type checking and lowering of expressions and function bodies.
//!
//! Lowering evaluates the program with concrete shapes. Every call is
//! monomorphised by binding its shape variables from the argument types and
//! is inlined into the graph. Static `for` loops are unrolled. Each check
//! happens on the concrete types of one instantiation, so a shape error
//! names real dims and a note names the call that bound them.

mod pool;
mod topk;

use crate::ast::*;
use crate::axes::{self, Written};
use crate::check::{STEP, names_in, no_argument};
use crate::diag::{Diagnostic, Span};
use crate::near::did_you_mean;
use crate::num::{Num, cast, fold_binary, fold_unary, math_fn};
use crate::print;
use frugl_ir::{
    BinaryOp, DType, Graph, Init, NodeId, Op, Origin, Phase, ReduceOp, TensorType, UnaryOp, dropout,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Program-wide tables, built once by [`crate::check`].
#[derive(Default)]
pub(crate) struct Ctx<'a> {
    pub src: &'a str,
    pub consts: HashMap<&'a str, Num>,
    pub fns: HashMap<&'a str, &'a FnDecl>,
    pub models: Vec<Model<'a>>,
    pub opts: HashMap<&'a str, &'a OptDecl>,
    /// Set for a program that is open in an editor.
    pub watch: Option<Watch>,
}

/// The value of an expression, a `let`, a parameter or a loop's variable.
#[derive(Clone, PartialEq, Debug)]
pub enum Value {
    /// A number, or a condition as `true` or `false`.
    Number(String),
    Tensor {
        ty: TensorType,
        /// The size of each axis as the program writes it, such as `3*C`.
        names: Vec<Option<String>>,
    },
}

/// Notes the values of a program while it is lowered.
#[derive(Default)]
pub(crate) struct Watch {
    /// The values at each place, without repeats. A place in a function has
    /// a value for each call and one in a loop for each time around.
    pub values: RefCell<HashMap<Span, Vec<Value>>>,
    /// How many more expressions to lower. A number that is half typed can
    /// make a loop far too long.
    fuel: Cell<u32>,
    /// When the part has to be done.
    until: Cell<Option<Instant>>,
}

impl Watch {
    /// Enough for the largest models, which have some 100,000 nodes.
    const FUEL: u32 = 2_000_000;

    /// How long an editor waits for a part. An expression over large lists
    /// takes much longer than others.
    const TIME: Duration = Duration::from_secs(3);

    /// The most values kept for a place.
    const MOST: usize = 16;
}

/// A model declaration with its param types and initializers evaluated.
pub(crate) struct Model<'a> {
    pub decl: &'a ModelDecl,
    pub params: Vec<(TensorType, Init)>,
}

impl Ctx<'_> {
    /// Lowers `f`, a part of the program on its own. `None` if the program is
    /// open in an editor and lowering takes too long.
    pub fn part<T>(&self, f: impl FnOnce() -> R<T>) -> Option<R<T>> {
        if let Some(w) = &self.watch {
            w.fuel.set(Watch::FUEL);
            // A web page has no such clock.
            let clock = !cfg!(target_family = "wasm");
            w.until.set(clock.then(|| Instant::now() + Watch::TIME));
        }
        let r = f();
        let spent = self.watch.as_ref().is_some_and(|w| w.fuel.get() == 0);
        (!spent).then_some(r)
    }

    pub fn text(&self, span: Span) -> &str {
        span.text(self.src)
    }
}

/// A value during lowering.
#[derive(Clone, Debug)]
pub(crate) enum Val {
    Num(Num),
    /// A compile-time condition, such as `l % 2 == 0`.
    Bool(bool),
    Tensor(NodeId),
    /// The params of `models[i]`, as the second says.
    Model(usize, Which),
    /// A training batch: named i32 inputs.
    Batch(Vec<(String, NodeId)>),
    /// The values of a function that returns more than one.
    Many(Vec<Val>),
}

/// Which values of the params of a model are read.
#[derive(Copy, Clone, PartialEq, Debug)]
pub(crate) enum Which {
    /// Those from before the update.
    Now,
    /// Those from after it, as an `update` of the `train` block reads them.
    After,
    /// Those of [`Lowerer::copies`], by its index.
    Copy(usize),
}

/// A `state NAME = model;` of the `train` block.
pub(crate) struct Copied {
    pub name: String,
    /// The state of each param of the model that the copy has.
    pub states: Vec<Option<u32>>,
}

struct Local {
    name: String,
    val: Val,
    kind: Binding,
}

/// What introduced a local, which decides whether it can be assigned and
/// what an error says when it cannot.
#[derive(Copy, Clone, PartialEq, Debug)]
pub(crate) enum Binding {
    /// `var`: assignable.
    Var,
    /// An optimizer's param or a state: assignable at the param's type.
    Weight,
    Let,
    Param,
    Loop,
    Shape,
    Gradient,
    StepNumber,
    Hyper,
    /// `model` and `batch` in the loss.
    Train,
}

/// A call argument with its receiver folded in: `x.f(a)` has args `x, a`.
#[derive(Copy, Clone)]
struct CallArg<'e> {
    name: Option<&'e Ident>,
    value: &'e Expr,
}

impl<'e> From<&'e Arg> for CallArg<'e> {
    fn from(a: &'e Arg) -> CallArg<'e> {
        CallArg {
            name: a.name.as_ref(),
            value: &a.value,
        }
    }
}

/// The arguments without a name.
fn positional<'e>(args: &[CallArg<'e>]) -> Vec<&'e Expr> {
    let args = args.iter().filter(|a| a.name.is_none());
    args.map(|a| a.value).collect()
}

type R<T> = Result<T, Diagnostic>;

/// The most levels that [`Lowerer::expr`] and [`Lowerer::block`] go down,
/// which [`crate::STACK`] holds.
const MAX_DEPTH: usize = 40_000;

/// The most rounds that the loops of a program have together, and the most
/// operations before another round. Each round is written out.
const MAX_ROUNDS: usize = 1 << 18;
const MAX_OPS: usize = 1 << 20;

pub(crate) struct Lowerer<'a> {
    pub cx: &'a Ctx<'a>,
    pub g: Graph,
    locals: Vec<Local>,
    /// Functions being inlined, innermost last, to reject recursion.
    calls: Vec<String>,
    /// How many expressions and blocks the one being lowered is in, also
    /// through the functions being inlined.
    depth: usize,
    /// The rounds of loops so far.
    rounds: usize,
    /// Where the program calls the part that comes with frugl that is being
    /// lowered. Its nodes belong to that line, which is one the user wrote.
    pub part_at: Option<Span>,
    /// Scope path below the root: function names and loop iterations.
    scope: Vec<String>,
    root: String,
    phase: Phase,
    layer: Option<u16>,
    /// The smallest layer number not yet used by an outermost loop.
    next_layer: u16,
    /// Graph param of each declared model param, keyed by (model, param).
    model_params: HashMap<(usize, usize), u32>,
    param_nodes: HashMap<u32, NodeId>,
    /// The params as an `update` reads them, and the states.
    pub after_nodes: HashMap<u32, NodeId>,
    state_nodes: HashMap<u32, NodeId>,
    /// The copies of the model that the `train` block keeps.
    pub copies: Vec<Copied>,
    /// The params of the model that never train.
    pub frozen: Vec<bool>,
    /// The `..` packs of the function being inlined, for `let` annotations.
    packs: HashMap<String, Vec<usize>>,
    /// The name of the runtime scalar that holds the step number, which is
    /// the optimizer's name for it. `None` when no optimizer is known.
    pub step_name: Option<String>,
    /// The reads of the step number and of the run's seed, once a dropout
    /// has needed them.
    pub(crate) step: Option<[NodeId; 2]>,
    /// Dropouts emitted so far. Each gets the next number as its seed.
    pub dropouts: u32,
    /// The inputs of [`LAZY_FIELDS`] that the loss has read.
    lazy: Vec<(&'static str, NodeId)>,
    /// The channels of `batch.image`, if the batch has pictures.
    pub image: Option<usize>,
    /// The channels of `batch.grams`, if the batch has n-gram embeddings.
    pub grams: Option<usize>,
    /// Whether a `reward` command scores the rows of the batch.
    pub rewards: bool,
    /// Whether the batch has the columns of a `batch` clause and no others.
    pub columns: bool,
    /// The sizes that name the axes of values in errors.
    written: Written,
    pub warnings: Vec<Diagnostic>,
    /// See [`crate::Module::choices`].
    pub choices: Vec<(u32, bool)>,
    /// Whether this is an elementwise `step`, lowered on one element, so
    /// that a reduction would see a single number.
    pub elementwise: bool,
    /// Whether these are the expressions that a builtin writes for itself,
    /// which an editor does not show.
    builtins_only: bool,
    /// The picks of each `topk(x, k)`, as `(x, k, picks)`.
    topk_picks: Vec<(NodeId, usize, NodeId)>,
}

/// The f32 fields of a batch that are inputs only once the loss reads
/// them, so that the steps of other programs keep their two inputs:
/// `batch.mask`, 1 where a target counts in the loss, `batch.adv`, the
/// weight of each target, such as the advantage of a reply, and `batch.reward`,
/// the reward of the reply that it is in.
///
/// A batch with pictures also has `batch.image`, for each token the vector
/// that a picture puts in its place, and `batch.at`, the token's three
/// positions: its time, height and width.
///
/// A batch with n-gram embeddings also has `batch.grams`, for each token the
/// rows of the model file's table that it and the tokens before it pick.
const LAZY_FIELDS: [&str; 6] = ["mask", "adv", "reward", "image", "at", "grams"];

fn err<T>(span: Span, msg: impl Into<String>) -> R<T> {
    Err(Diagnostic::new(span, msg))
}

/// The advice for the weights of all layers outside a loop over them.
const LAYER: &str = ", put the number of its layer in `[]` for one layer";

impl<'a> Lowerer<'a> {
    pub fn new(cx: &'a Ctx<'a>, root: &str, phase: Phase) -> Lowerer<'a> {
        Lowerer {
            cx,
            g: Graph::default(),
            locals: Vec::new(),
            calls: Vec::new(),
            depth: 0,
            rounds: 0,
            part_at: None,
            scope: Vec::new(),
            root: root.into(),
            phase,
            layer: None,
            next_layer: 0,
            model_params: HashMap::new(),
            param_nodes: HashMap::new(),
            after_nodes: HashMap::new(),
            state_nodes: HashMap::new(),
            copies: Vec::new(),
            frozen: Vec::new(),
            packs: HashMap::new(),
            step_name: None,
            step: None,
            dropouts: 0,
            lazy: Vec::new(),
            image: None,
            grams: None,
            rewards: false,
            columns: false,
            written: Written::new(),
            warnings: Vec::new(),
            choices: Vec::new(),
            elementwise: false,
            builtins_only: false,
            topk_picks: Vec::new(),
        }
    }

    /// Notes the sizes `dims` that the program writes for the axes of `n`
    /// from axis `first` on. Those made of constants name their axis.
    pub fn write_sizes(&mut self, n: NodeId, first: usize, dims: &[&Expr]) {
        let mut sizes = vec![None; self.ty(n).rank()];
        for (size, e) in sizes[first..].iter_mut().zip(dims) {
            *size = self.constants_in(e);
        }
        self.written.insert(n, sizes);
    }

    /// As [`Lowerer::write_sizes`], for a value declared with type `ty`.
    pub fn write_type(&mut self, n: NodeId, ty: &TypeExpr) {
        if let TypeKind::Tensor { dims, .. } = &ty.kind {
            let dims: Option<Vec<&Expr>> = (dims.iter())
                .map(|d| match d {
                    Dim::Expr(e) => Some(e),
                    Dim::Pack(_) => None,
                })
                .collect();
            self.write_sizes(n, 0, &dims.unwrap_or_default());
        }
    }

    /// The text of `e` if it is an expression of the program's constants.
    fn constants_in(&self, e: &Expr) -> Option<String> {
        let mut names = Vec::new();
        names_in(e, &mut names);
        let constant = |&(n, span): &(&str, Span)| {
            self.local(n).is_none() && self.constant_named(n, span).is_some()
        };
        (!names.is_empty() && names.iter().all(constant)).then(|| print::expr(e).replace(' ', ""))
    }

    /// The size of an axis with its name, such as `C = 32`.
    fn size(&self, n: NodeId, axis: usize) -> String {
        axes::size(&self.g, &self.written, n, axis)
    }

    /// Where shapes of `a` and `b` that do not broadcast differ: at `axis`
    /// of the result. Shapes align from the right, so between two ranks the
    /// axis counts from there.
    fn differ(&self, a: NodeId, b: NodeId, axis: usize) -> String {
        let (ra, rb) = (self.ty(a).rank(), self.ty(b).rank());
        let r = ra.max(rb);
        let at = match ra == rb {
            true => axis as i64,
            false => axis as i64 - r as i64,
        };
        let (p, q) = (self.size(a, axis + ra - r), self.size(b, axis + rb - r));
        format!("differ at axis {at} ({p} vs {q})")
    }

    /// Where `n` differs from type `want` if that is one axis with a name:
    /// `, axis 2 is Vp = 32`.
    fn one_axis(&self, n: NodeId, want: &TensorType) -> String {
        let (got, want) = (&self.ty(n).shape, &want.shape);
        let differs: Vec<usize> = (0..got.len().min(want.len()))
            .filter(|&k| got[k] != want[k])
            .collect();
        match differs[..] {
            [k] if got.len() == want.len()
                && axes::name(&self.g, &self.written, n, k).is_some() =>
            {
                format!(", axis {k} is {}", self.size(n, k))
            }
            _ => String::new(),
        }
    }

    /// If `x` comes from a reduction without `keep` and would broadcast with
    /// `other` with it: `, write ...` with the `keep`.
    fn keep_hint(&self, x: NodeId, other: NodeId) -> Option<String> {
        let mut n = x;
        let (node, axes) = loop {
            let node = self.g.node(n);
            let number = |a: &NodeId| matches!(self.g.node(*a).op, Op::Const(_));
            match &node.op {
                Op::Reduce {
                    axes, keep: false, ..
                } => break (node, axes),
                Op::Unary(_) | Op::Cast => n = node.args[0],
                Op::Binary(_) if number(&node.args[0]) => n = node.args[1],
                Op::Binary(_) if number(&node.args[1]) => n = node.args[0],
                _ => return None,
            }
        };
        let mut kept = self.ty(x).shape.clone();
        axes.iter().for_each(|&a| kept.insert(a, 1));
        broadcast_shapes(&kept, &self.ty(other).shape).ok()?;
        let span = node.origin.span?;
        let call = self.cx.text(Span {
            lo: span.lo,
            hi: span.hi,
        });
        let call = call.strip_suffix(')')?.trim_end();
        let call = call.strip_suffix(',').unwrap_or(call);
        Some(format!(", write `{call}, keep)`"))
    }

    /// If `x`, written at `span`, ends in a `.T` and would broadcast with
    /// `other` without it: `, write ...` without the `.T`.
    fn transpose_hint(&self, x: NodeId, span: Span, other: NodeId) -> Option<String> {
        let node = self.g.node(x);
        let Op::Permute(_) = node.op else { return None };
        let plain = self.cx.text(span).strip_suffix(".T")?;
        broadcast_shapes(&self.ty(node.args[0]).shape, &self.ty(other).shape).ok()?;
        Some(format!(", write `{plain}`"))
    }

    fn origin(&self, span: Span, scoped: bool) -> Origin {
        let span = self.part_at.filter(|_| span.in_part()).unwrap_or(span);
        let mut scope = self.root.clone();
        if scoped {
            for s in &self.scope {
                scope.push('/');
                scope.push_str(s);
            }
        }
        Origin {
            span: Some(frugl_ir::Span {
                file: 0,
                lo: span.lo,
                hi: span.hi,
            }),
            scope,
            layer: if scoped { self.layer } else { None },
            phase: self.phase,
        }
    }

    fn emit(
        &mut self,
        op: Op,
        args: &[NodeId],
        declared: Option<TensorType>,
        span: Span,
    ) -> R<NodeId> {
        let origin = self.origin(span, true);
        self.g
            .push(op, args, declared, origin)
            .map_err(|m| Diagnostic::new(span, m))
    }

    /// The value of an op that gives its own type.
    pub fn op(&mut self, op: Op, args: &[NodeId], span: Span) -> R<Val> {
        self.emit(op, args, None, span).map(Val::Tensor)
    }

    /// A leaf node, tagged with its declaration rather than its first use.
    pub fn leaf(&mut self, op: Op, span: Span) -> NodeId {
        let origin = self.origin(span, false);
        self.g.push(op, &[], None, origin).unwrap()
    }

    pub fn ty(&self, n: NodeId) -> &TensorType {
        self.g.ty(n)
    }

    fn declared(&self, name: &str, span: Span) -> R<()> {
        if self.g.lookup(name).is_some() {
            return err(
                span,
                format!("`{name}` is the name of a model's param too, give the param another one"),
            );
        }
        Ok(())
    }

    /// Declares the params of `models[m]` in the graph, in declaration order.
    pub fn declare_model(&mut self, m: usize) -> R<()> {
        let model = &self.cx.models[m];
        for (i, (p, (ty, init))) in model.decl.params.iter().zip(&model.params).enumerate() {
            if self.model_params.contains_key(&(m, i)) {
                continue;
            }
            let models = &self.cx.models;
            if let Some(&(other, _)) = self
                .model_params
                .keys()
                .find(|&&(o, j)| models[o].decl.params[j].name.name == p.name.name)
            {
                return err(
                    p.name.span,
                    format!(
                        "models `{}` and `{}` both have a param `{}`, rename one to use both in one function",
                        models[other].decl.name.name, model.decl.name.name, p.name.name
                    ),
                );
            }
            self.declared(&p.name.name, p.name.span)?;
            let id = self.g.add_param(&p.name.name, ty.clone(), init.clone());
            self.model_params.insert((m, i), id);
        }
        Ok(())
    }

    pub fn input(&mut self, name: &str, ty: TensorType, span: Span) -> R<NodeId> {
        self.declared(name, span)?;
        let i = self.g.add_input(name, ty);
        Ok(self.leaf(Op::Input(i), span))
    }

    pub fn scalar(&mut self, name: &str, span: Span) -> R<NodeId> {
        self.declared(name, span)?;
        let i = self.g.add_scalar(name);
        Ok(self.leaf(Op::Scalar(i), span))
    }

    /// Takes away the last binding of `name`.
    pub(crate) fn unbind(&mut self, name: &str) {
        if let Some(i) = self.locals.iter().rposition(|l| l.name == name) {
            self.locals.remove(i);
        }
    }

    pub fn bind(&mut self, name: &str, val: Val, kind: Binding) {
        self.locals.push(Local {
            name: name.into(),
            val,
            kind,
        });
    }

    /// How many locals are bound.
    pub fn bound(&self) -> usize {
        self.locals.len()
    }

    /// Drops all locals after the first `n`.
    pub fn unbound(&mut self, n: usize) {
        self.locals.truncate(n);
    }

    /// The current value of a local, if bound.
    pub fn local(&self, name: &str) -> Option<&Val> {
        self.locals
            .iter()
            .rev()
            .find(|l| l.name == name)
            .map(|l| &l.val)
    }

    /// Where the update phase is: an optimizer value of the train block,
    /// which sees `batch`, or the `step` of an optimizer.
    fn update(&self) -> &'static str {
        match self.local("batch") {
            Some(_) => "an optimizer value",
            None => "`step`",
        }
    }

    pub(crate) fn describe(&self, v: &Val) -> String {
        match v {
            Val::Num(n) => format!("the number {n}"),
            Val::Bool(b) => format!("the condition {b}"),
            Val::Tensor(t) => self.ty(*t).to_string(),
            Val::Model(_, Which::Copy(k)) => {
                let name = &self.copies[*k].name;
                format!("`{name}`, a copy of the model, write one of its params, as in `{name}.w`")
            }
            Val::Model(m, _) => format!("model `{}`", self.cx.models[*m].decl.name.name),
            Val::Batch(fields) => format!(
                "a batch, write one of its tensors, as in `batch.{}`",
                fields.first().map_or("step", |f| &f.0)
            ),
            // Outside a function, as in the loss, `let` cannot be written.
            Val::Many(vs) if self.calls.is_empty() => format!(
                "{} values, name each with `let {} = ...;` in a function of your own and call it here",
                vs.len(),
                names(vs.len())
            ),
            Val::Many(vs) => format!(
                "{} values, name each, as in `let {} = ...;`",
                vs.len(),
                names(vs.len())
            ),
        }
    }

    // ---- Expressions ----

    pub fn expr(&mut self, e: &Expr) -> R<Val> {
        self.burn(e.span)?;
        self.deeper(e.span)?;
        let v = self.eval(e);
        self.depth -= 1;
        let v = v?;
        self.note(e.span, &v);
        Ok(v)
    }

    /// Goes a level deeper, unless the stack may not hold it. The parser
    /// bounds the depth of a function but not that of its calls.
    fn deeper(&mut self, span: Span) -> R<()> {
        if self.depth == MAX_DEPTH {
            return err(
                span,
                "this is too deep together with the functions that it calls, compute a \
                 part with `let` before",
            );
        }
        self.depth += 1;
        Ok(())
    }

    /// Counts a round of the loop whose variable is at `span`.
    fn round(&mut self, span: Span) -> R<()> {
        self.rounds += 1;
        let what = match (self.rounds > MAX_ROUNDS, self.g.nodes.len() > MAX_OPS) {
            (true, _) => format!("{MAX_ROUNDS} rounds"),
            (_, true) => format!("{MAX_OPS} operations"),
            _ => return Ok(()),
        };
        err(
            span,
            format!(
                "the loops of this program write out more than {what}, give them fewer rounds, \
                 as in `for l in 0..12`"
            ),
        )
    }

    /// Counts a step of the work on a program that is open in an editor.
    fn burn(&self, span: Span) -> R<()> {
        let Some(w) = &self.cx.watch else {
            return Ok(());
        };
        let late = || w.until.get().is_some_and(|t| Instant::now() > t);
        if late() {
            w.fuel.set(0);
        }
        match w.fuel.get() {
            0 => err(span, "the program is too large"),
            n => {
                w.fuel.set(n - 1);
                Ok(())
            }
        }
    }

    /// Notes the value at `span` for an editor. An elementwise `step` sees
    /// one element, whose shape says nothing.
    pub fn note(&self, span: Span, v: &Val) {
        // The steps that a builtin such as `topk` writes for itself all have
        // the span of its call, so they are not shown.
        let Some(w) = (self.cx.watch.as_ref()).filter(|_| !self.elementwise && !self.builtins_only)
        else {
            return;
        };
        let mut values = w.values.borrow_mut();
        let seen = values.entry(span).or_default();
        let value = match v {
            Val::Num(n) => Value::Number(n.to_string()),
            Val::Bool(b) => Value::Number(b.to_string()),
            Val::Tensor(t) => {
                let ty = self.ty(*t);
                let same = |v: &Value| matches!(v, Value::Tensor { ty: t, .. } if t == ty);
                if seen.iter().any(same) {
                    return;
                }
                let name = |k| axes::name(&self.g, &self.written, *t, k);
                Value::Tensor {
                    ty: ty.clone(),
                    names: (0..ty.rank()).map(name).collect(),
                }
            }
            Val::Model(..) | Val::Batch(_) | Val::Many(_) => return,
        };
        // A kind of value that comes late still counts: whether all are
        // integers says how PyTorch divides them.
        let kind = |v: &Value| match v {
            Value::Number(n) => n.parse::<i64>().is_ok() as u8,
            Value::Tensor { .. } => 2,
        };
        let room = seen.len() < Watch::MOST || seen.iter().all(|v| kind(v) != kind(&value));
        if room && !seen.contains(&value) {
            seen.push(value);
        }
    }

    fn eval(&mut self, e: &Expr) -> R<Val> {
        match &e.kind {
            ExprKind::Int(v) => Ok(Val::Num(Num::Int(*v))),
            ExprKind::Float(v) => Ok(Val::Num(Num::Float(*v))),
            ExprKind::Str(s) => err(e.span, no_string(s)),
            ExprKind::Name(n) => self.lookup(n, e.span),
            ExprKind::Neg(x) => match self.expr(x)? {
                Val::Num(n) => Ok(Val::Num(fold_unary(UnaryOp::Neg, n))),
                v => {
                    let t = self.want_float(v, x.span, "`-`")?;
                    self.op(Op::Unary(UnaryOp::Neg), &[t], e.span)
                }
            },
            ExprKind::Not(x) => match self.expr(x)? {
                Val::Bool(b) => Ok(Val::Bool(!b)),
                v => self.negate_bool(v, x.span, e.span),
            },
            // Like Python, the right side of a compile-time `and` or `or` is
            // not evaluated when the left decides, so `n > 0 and 8 % n == 0`
            // is false for `n = 0`. A tensor `and` or `or` reads both sides.
            ExprKind::Binary(op @ (BinOp::And | BinOp::Or), l, r) => {
                let a = self.expr(l)?;
                match a {
                    Val::Bool(left) => {
                        let stop = matches!((op, left), (BinOp::And, false) | (BinOp::Or, true));
                        if stop {
                            Ok(Val::Bool(left))
                        } else {
                            match self.expr(r)? {
                                Val::Bool(right) => Ok(Val::Bool(match op {
                                    BinOp::And => left && right,
                                    _ => left || right,
                                })),
                                b => self.join_bool(
                                    *op,
                                    (Val::Bool(left), l.span),
                                    (b, r.span),
                                    e.span,
                                ),
                            }
                        }
                    }
                    a => {
                        let b = self.expr(r)?;
                        self.join_bool(*op, (a, l.span), (b, r.span), e.span)
                    }
                }
            }
            ExprKind::Binary(BinOp::MatMul, l, r) => self.matmul(l, r, e.span),
            ExprKind::Binary(op, l, r) => {
                let (a, b) = (self.expr(l)?, self.expr(r)?);
                self.binary(*op, (a, l.span), (b, r.span), e.span)
            }
            ExprKind::Cast(x, d) => match self.expr(x)? {
                Val::Num(n) if *d == DType::Bool => Ok(Val::Bool(cast(n, *d) == Num::Int(1))),
                Val::Num(n) => Ok(Val::Num(cast(n, *d))),
                Val::Bool(b) if *d == DType::Bool => Ok(Val::Bool(b)),
                Val::Bool(b) => Ok(Val::Num(cast(Num::Int(b.into()), *d))),
                v => {
                    let t = self.want_tensor(v, x.span)?;
                    if self.ty(t).dtype == *d {
                        return Ok(Val::Tensor(t));
                    }
                    let ty = self.ty(t).with_dtype(*d);
                    self.emit(Op::Cast, &[t], Some(ty), e.span).map(Val::Tensor)
                }
            },
            ExprKind::Call(..) | ExprKind::Method(..) => {
                let (f, args) = topk::call_of(e).expect("a call");
                self.call(f, &args, e.span)
            }
            ExprKind::Field(recv, name) => {
                if let Some((f, args)) = topk::call_of(recv).filter(|c| c.0.name == "topk") {
                    return self.topk(f, &args, name, recv.span);
                }
                let v = self.expr(recv)?;
                self.field(v, recv.span, name, e.span)
            }
            ExprKind::Index(recv, items) => {
                let v = self.expr(recv)?;
                let t = self.want_tensor(v, recv.span)?;
                self.index(t, items, e.span)
            }
        }
    }

    fn lookup(&self, name: &str, span: Span) -> R<Val> {
        if let Some(v) = self.local(name) {
            return Ok(v.clone());
        }
        if let Some(n) = self.constant_named(name, span) {
            return Ok(Val::Num(n));
        }
        match name {
            "pi" => return Ok(Val::Num(Num::Float(std::f64::consts::PI))),
            "true" | "false" => return Ok(Val::Bool(name == "true")),
            _ => {}
        }
        if self.cx.fns.contains_key(name) {
            return err(span, format!("`{name}` is a function, not a value"));
        }
        let hint = match did_you_mean(name, self.cx.consts.keys().copied()) {
            _ if name == "step" => STEP.into(),
            none if none.is_empty() => {
                format!(", write `const {name} = ...;` outside of the braces to give it a value")
            }
            hint => hint,
        };
        err(span, format!("unknown name `{name}`{hint}"))
    }

    /// The program's constant `name`, read at `span`. The parts that come
    /// with frugl do not see it.
    fn constant_named(&self, name: &str, span: Span) -> Option<Num> {
        self.cx
            .consts
            .get(name)
            .copied()
            .filter(|_| !span.in_part())
    }

    fn want_tensor(&self, v: Val, span: Span) -> R<NodeId> {
        match v {
            Val::Tensor(t) => Ok(t),
            v => err(
                span,
                format!("expected a tensor, got {}", self.describe(&v)),
            ),
        }
    }

    fn want_float(&self, v: Val, span: Span, what: &str) -> R<NodeId> {
        let t = self.want_tensor(v, span)?;
        if !self.ty(t).dtype.is_float() {
            return err(
                span,
                format!(
                    "{what} needs a float tensor, got {}, convert it with `as f32`{}",
                    self.ty(t),
                    // Token ids up to 2^24 come back exactly.
                    match (what, self.ty(t).dtype) {
                        ("`shift`", DType::I32) => " and back with `as i32`",
                        _ => "",
                    }
                ),
            );
        }
        Ok(t)
    }

    /// The compile-time condition `e`, an operand of `word`.
    fn condition(&mut self, e: &Expr, word: &str) -> R<bool> {
        match self.expr(e)? {
            Val::Bool(b) => Ok(b),
            Val::Tensor(t) if self.ty(t).dtype == DType::Bool => err(
                e.span,
                format!(
                    "`if` picks its block before training, so its condition can use numbers such as the layer `l` but not the values of a tensor such as this {}, choose between tensors with `where(c, a, b)`",
                    self.ty(t)
                ),
            ),
            v => err(
                e.span,
                format!(
                    "`{word}` takes a condition on numbers known before training, such as `l % 2 == 0`, got {}",
                    self.describe(&v)
                ),
            ),
        }
    }

    /// A tensor with every element `v`, of dtype bool.
    fn truth(&mut self, v: bool, span: Span) -> R<NodeId> {
        let ty = TensorType::new(DType::Bool, vec![]);
        self.emit(Op::Const(if v { 1.0 } else { 0.0 }), &[], Some(ty), span)
    }

    /// The bool tensor `v`, an operand of `word`. A compile-time condition
    /// becomes a tensor of that value.
    fn want_bool(&mut self, v: Val, span: Span, word: &str) -> R<NodeId> {
        match v {
            Val::Bool(b) => self.truth(b, span),
            Val::Tensor(t) if self.ty(t).dtype == DType::Bool => Ok(t),
            v => err(
                span,
                format!(
                    "`{word}` takes a bool tensor or a condition on numbers known before training, such as `l % 2 == 0`, got {}",
                    self.describe(&v)
                ),
            ),
        }
    }

    /// `where(c, a, b)` of three bool tensors of one shape.
    fn choose_bool(&mut self, c: NodeId, a: NodeId, b: NodeId, span: Span) -> R<Val> {
        let shape = self.ty(c).shape.clone();
        let a = self.broadcast_to(a, &shape, span)?;
        let b = self.broadcast_to(b, &shape, span)?;
        self.op(Op::Where, &[c, a, b], span)
    }

    /// `not a` of a bool tensor, as `where(a, false, true)`.
    fn negate_bool(&mut self, v: Val, span: Span, at: Span) -> R<Val> {
        let a = self.want_bool(v, span, "not")?;
        let no = self.truth(false, at)?;
        let yes = self.truth(true, at)?;
        let no = self.broadcast_to(no, &self.ty(a).shape.clone(), at)?;
        let yes = self.broadcast_to(yes, &self.ty(a).shape.clone(), at)?;
        self.choose_bool(a, no, yes, at)
    }

    /// `a and b` or `a or b` of bool tensors, as `where(a, b, false)` or
    /// `where(a, true, b)`.
    fn join_bool(
        &mut self,
        op: BinOp,
        (a, sa): (Val, Span),
        (b, sb): (Val, Span),
        span: Span,
    ) -> R<Val> {
        let word = op.symbol();
        let a = self.want_bool(a, sa, word)?;
        let b = self.want_bool(b, sb, word)?;
        let (ta, tb) = (self.ty(a).clone(), self.ty(b).clone());
        let shape = broadcast_shapes(&ta.shape, &tb.shape).map_err(|(axis, ..)| {
            Diagnostic::new(
                span,
                format!(
                    "shape mismatch in `{word}`: {ta} and {tb} {}",
                    self.differ(a, b, axis)
                ),
            )
        })?;
        let a = self.broadcast_to(a, &shape, span)?;
        let b = self.broadcast_to(b, &shape, span)?;
        match op {
            BinOp::And => {
                let no = self.truth(false, span)?;
                self.choose_bool(a, b, no, span)
            }
            _ => {
                let yes = self.truth(true, span)?;
                self.choose_bool(a, yes, b, span)
            }
        }
    }

    pub fn tensor(&mut self, e: &Expr) -> R<NodeId> {
        let v = self.expr(e)?;
        self.want_tensor(v, e.span)
    }

    pub fn num(&mut self, e: &Expr) -> R<Num> {
        match self.expr(e)? {
            Val::Num(n) => Ok(n),
            v => err(
                e.span,
                format!("expected a compile-time number, got {}", self.describe(&v)),
            ),
        }
    }

    pub fn int(&mut self, e: &Expr) -> R<i64> {
        match self.num(e)? {
            Num::Int(v) => Ok(v),
            // A cast to a float such as `N as f32` gives one, too.
            n if n.to_f64().fract() == 0.0 && n.to_f64().abs() <= i32::MAX as f64 => {
                let whole = print::prec(e, print::CAST);
                err(
                    e.span,
                    format!("expected an integer, got {n}, write `{whole} as i32`"),
                )
            }
            n => err(e.span, format!("expected an integer, got {n}")),
        }
    }

    /// A dimension: an integer of at least 1.
    fn dim(&mut self, e: &Expr) -> R<usize> {
        match self.int(e)? {
            v if v >= 1 => Ok(v as usize),
            v => err(
                e.span,
                format!(
                    "dimension `{}` is {v}, must be at least 1",
                    self.cx.text(e.span)
                ),
            ),
        }
    }

    /// A tensor with every element `n`, of type `ty`.
    pub fn constant(&mut self, n: Num, ty: TensorType, span: Span) -> R<NodeId> {
        let v = n.to_f64();
        if ty.dtype == DType::Bool || (ty.dtype.is_int() && v.fract() != 0.0) {
            return err(
                span,
                format!(
                    "the number {n} cannot be used as {}, convert the tensor with `as f32`",
                    ty.dtype
                ),
            );
        }
        self.emit(Op::Const(v), &[], Some(ty), span)
    }

    fn broadcast_to(&mut self, x: NodeId, shape: &[usize], span: Span) -> R<NodeId> {
        if self.ty(x).shape == shape {
            return Ok(x);
        }
        let ty = self.ty(x).with_shape(shape);
        self.emit(Op::Broadcast, &[x], Some(ty), span)
    }

    fn binary(
        &mut self,
        op: BinOp,
        (a, sa): (Val, Span),
        (b, sb): (Val, Span),
        span: Span,
    ) -> R<Val> {
        if let (Val::Num(x), Val::Num(y), true) = (&a, &b, op.is_comparison()) {
            return Ok(Val::Bool(compare(op, *x, *y)));
        }
        if let (Val::Num(x), Val::Num(y)) = (&a, &b) {
            let (l, r) = (self.cx.text(sa), self.cx.text(sb));
            return fold_binary(op, *x, *y, l, r)
                .map(Val::Num)
                .map_err(|m| Diagnostic::new(span, m));
        }
        let ir = match op {
            BinOp::Add => BinaryOp::Add,
            BinOp::Sub => BinaryOp::Sub,
            BinOp::Mul => BinaryOp::Mul,
            BinOp::Div => BinaryOp::Div,
            BinOp::Pow => BinaryOp::Pow,
            BinOp::Eq => BinaryOp::Eq,
            BinOp::Ne => BinaryOp::Ne,
            BinOp::Lt => BinaryOp::Lt,
            BinOp::Le => BinaryOp::Le,
            BinOp::Gt => BinaryOp::Gt,
            BinOp::Ge => BinaryOp::Ge,
            BinOp::Rem => {
                let msg = "`%` takes compile-time integers such as a loop index, not a tensor";
                return err(span, msg);
            }
            BinOp::MatMul | BinOp::And | BinOp::Or => {
                unreachable!("lowered in `Lowerer::expr`")
            }
        };
        self.elementwise(ir, op.symbol(), (a, sa), (b, sb), span)
    }

    /// An elementwise binary op on tensors, or on a tensor and a number,
    /// with broadcasting. `sym` names the op in messages.
    fn elementwise(
        &mut self,
        op: BinaryOp,
        sym: &str,
        (a, sa): (Val, Span),
        (b, sb): (Val, Span),
        span: Span,
    ) -> R<Val> {
        let (x, y) = match (a, b) {
            (Val::Tensor(x), Val::Num(n)) => (x, self.constant(n, self.ty(x).clone(), sb)?),
            (Val::Num(n), Val::Tensor(y)) => (self.constant(n, self.ty(y).clone(), sa)?, y),
            (Val::Tensor(x), Val::Tensor(y)) => (x, y),
            (a, b) => {
                let bad = if matches!(
                    a,
                    Val::Model(..) | Val::Batch(_) | Val::Bool(_) | Val::Many(_)
                ) {
                    a
                } else {
                    b
                };
                return err(span, format!("`{sym}` cannot take {}", self.describe(&bad)));
            }
        };
        let (tx, ty) = (self.ty(x).clone(), self.ty(y).clone());
        if tx.dtype != ty.dtype {
            return err(
                span,
                format!("dtype mismatch in `{sym}`: {tx} and {ty}, convert one side with `as`"),
            );
        }
        if op.is_comparison() && tx.dtype == DType::Bool {
            return err(span, format!("`{sym}` cannot compare bool tensors"));
        }
        if !op.is_comparison() && !tx.dtype.is_float() {
            let i32_arith = tx.dtype == DType::I32
                && matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul);
            if !i32_arith {
                let need = if tx.dtype == DType::I32 {
                    "float tensors"
                } else {
                    "float or i32 tensors"
                };
                return err(
                    span,
                    format!("`{sym}` needs {need}, got {tx}, convert with `as f32`"),
                );
            }
        }
        let shape = broadcast_shapes(&tx.shape, &ty.shape).map_err(|(axis, ..)| {
            let differ = self.differ(x, y, axis);
            let hint = (self.keep_hint(x, y))
                .or_else(|| self.keep_hint(y, x))
                .or_else(
                    || match (self.transpose_hint(x, sa, y), self.transpose_hint(y, sb, x)) {
                        (Some(_), Some(_)) => None,
                        (a, b) => a.or(b),
                    },
                )
                .unwrap_or_default();
            Diagnostic::new(
                span,
                format!("shape mismatch in `{sym}`: {tx} and {ty} {differ}{hint}"),
            )
        })?;
        let x = self.broadcast_to(x, &shape, span)?;
        let y = self.broadcast_to(y, &shape, span)?;
        self.op(Op::Binary(op), &[x, y], span)
    }

    /// `a @ b`. A `.T` operand becomes a transpose flag instead of a permute.
    /// A rank-1 left operand is a row and a rank-1 right operand is a column,
    /// then the extra axis of size 1 drops, as in NumPy.
    fn matmul(&mut self, l: &Expr, r: &Expr, span: Span) -> R<Val> {
        let mut side = |e: &Expr| -> R<(NodeId, bool)> {
            let (inner, t) = match &e.kind {
                ExprKind::Field(x, f) if f.name == "T" => (&**x, true),
                _ => (e, false),
            };
            let v = self.expr(inner)?;
            let n = match v {
                Val::Tensor(n) => n,
                v => {
                    return err(
                        e.span,
                        format!("`@` needs tensors, got {}", self.describe(&v)),
                    );
                }
            };
            let ty = self.ty(n);
            if self.elementwise {
                return err(
                    e.span,
                    "`@` cannot be used in this `step`: it runs once per element, give its param a type to see the whole matrix, as in `step[R, C](p: f32[R, C], g, t)`",
                );
            }
            if t && ty.rank() < 2 {
                return err(e.span, format!("`.T` needs rank 2 or more, got {ty}"));
            }
            if !ty.dtype.is_float() || ty.rank() < 1 {
                return err(
                    e.span,
                    format!("`@` needs float tensors of rank 1 or more, got {ty}"),
                );
            }
            Ok((n, t))
        };
        let (mut a, ta) = side(l)?;
        let (mut b, tb) = side(r)?;
        let left_vec = self.ty(a).rank() == 1;
        let right_vec = self.ty(b).rank() == 1;
        if left_vec {
            let n = self.ty(a).shape[0];
            let ty = self.ty(a).with_shape(vec![1, n]);
            a = self.emit(Op::Reshape, &[a], Some(ty), l.span)?;
        }
        if right_vec {
            let n = self.ty(b).shape[0];
            let ty = self.ty(b).with_shape(vec![n, 1]);
            b = self.emit(Op::Reshape, &[b], Some(ty), r.span)?;
        }
        let (sa, sb) = (self.ty(a).clone(), self.ty(b).clone());
        if sa.dtype != sb.dtype {
            return err(span, format!("dtype mismatch in `@`: {sa} and {sb}"));
        }
        let (ra, rb) = (sa.rank(), sb.rank());
        // The size that `@` sums over, the last of `a` and the one before the
        // last of `b`, and the size it would be with a `.T` more or less.
        let (mut ka, mut kb) = (
            [sa.shape[ra - 1], sa.shape[ra - 2]],
            [sb.shape[rb - 2], sb.shape[rb - 1]],
        );
        if ta {
            ka.reverse();
        }
        if tb {
            kb.reverse();
        }
        if ka[0] != kb[0] {
            let t = |b: bool| if b { ".T" } else { "" };
            let fix = match () {
                _ if ka[0] == kb[1] && !right_vec => format!(", write `{}`", flipped(r)),
                _ if ka[1] == kb[0] && !left_vec => format!(", write `{}`", flipped(l)),
                _ => String::new(),
            };
            return err(
                span,
                format!(
                    "sizes do not match in `@`: {sa}{} has {} where {sb}{} has {}{fix}",
                    t(ta),
                    self.size(a, ra - 1 - usize::from(ta)),
                    t(tb),
                    self.size(b, rb - 2 + usize::from(tb))
                ),
            );
        }
        self.square(l, r, (a, ta), (b, tb), span);
        let (ba, bb) = (&sa.shape[..ra - 2], &sb.shape[..rb - 2]);
        let (a, b) = if ba == bb || ba.is_empty() || bb.is_empty() {
            (a, b)
        } else {
            let batch = broadcast_shapes(ba, bb).map_err(|(axis, ..)| {
                let differ = self.differ(a, b, axis);
                let msg = format!(
                    "the axes before the last two do not broadcast in `@`: {sa} and {sb} {differ}"
                );
                Diagnostic::new(span, msg)
            })?;
            let full = |s: &[usize]| [batch.as_slice(), &s[s.len() - 2..]].concat();
            (
                self.broadcast_to(a, &full(&sa.shape), span)?,
                self.broadcast_to(b, &full(&sb.shape), span)?,
            )
        };
        let Val::Tensor(y) = self.op(Op::MatMul { ta, tb }, &[a, b], span)? else {
            unreachable!("`@` gives a tensor");
        };
        if !left_vec && !right_vec {
            return Ok(Val::Tensor(y));
        }
        let mut shape = self.ty(y).shape.clone();
        if left_vec {
            shape.remove(shape.len() - 2);
        }
        if right_vec {
            shape.pop();
        }
        let ty = self.ty(y).with_shape(shape);
        self.emit(Op::Reshape, &[y], Some(ty), span)
            .map(Val::Tensor)
    }

    /// Warns of a `.T` that is missing or too many in `l @ r` where a square
    /// matrix hides it from the check of the sizes. The names of the axes
    /// show it: `@` sums over two names, and with the `.T` over one.
    fn square(&mut self, l: &Expr, r: &Expr, a: (NodeId, bool), b: (NodeId, bool), span: Span) {
        let rank = |n: NodeId| self.ty(n).rank();
        let (la, lb) = (rank(a.0) - 1, rank(b.0) - 1);
        let (ka, kb) = (la - usize::from(a.1), lb - usize::from(!b.1));
        // The other of the last two axes.
        let (oa, ob) = (2 * la - 1 - ka, 2 * lb - 1 - kb);
        let square = |n: NodeId, k: usize| {
            let s = &self.ty(n).shape;
            s[k] == s[k - 1]
        };
        let (sa, sb) = (square(a.0, la), square(b.0, lb));
        if !sa && !sb {
            return;
        }
        let name = |n: NodeId, k: usize| axes::name(&self.g, &self.written, n, k);
        let (Some(p), Some(q)) = (name(a.0, ka), name(b.0, kb)) else {
            return;
        };
        if p == q {
            return;
        }
        let write = match () {
            _ if sb && name(b.0, ob).as_ref() == Some(&p) => flipped(r),
            _ if sa && name(a.0, oa).as_ref() == Some(&q) => flipped(l),
            _ => return,
        };
        let size = self.ty(a.0).shape[ka];
        let msg = format!(
            "`@` sums over `{p}` and `{q}`, which are both {size}, did you mean `{write}`?"
        );
        let d = Diagnostic::new(span, msg);
        // A loop or a second call lowers the same `@` again.
        if !self.warnings.contains(&d) {
            self.warnings.push(d);
        }
    }

    /// Param `i` of `models[m]`, or the copy of it. One that is frozen has no
    /// copy, as it never changes.
    pub fn param(&mut self, m: usize, i: usize, which: Which, span: Span) -> R<NodeId> {
        let id = self.model_params[&(m, i)];
        let decl = &self.cx.models[m].decl.params[i];
        let (op, nodes) = match which {
            Which::Now => (Op::Param(id), &self.param_nodes),
            Which::After => (Op::Param(id), &self.after_nodes),
            Which::Copy(k) => match self.copies[k].states[i] {
                Some(s) => (Op::State(s), &self.state_nodes),
                None if self.frozen[i] => return self.param(m, i, Which::Now, span),
                None => {
                    let (copy, name) = (&self.copies[k].name, &decl.name.name);
                    return err(
                        span,
                        format!(
                            "`{copy}` has no copy of `{name}`, add `{name}` to the `for` of its \
                             `state` line, or read `model.{name}`"
                        ),
                    );
                }
            },
        };
        let key = match op {
            Op::State(s) => s,
            _ => id,
        };
        if let Some(n) = nodes.get(&key) {
            return Ok(*n);
        }
        let n = self.leaf(op, decl.name.span);
        match which {
            Which::Now => self.param_nodes.insert(key, n),
            Which::After => self.after_nodes.insert(key, n),
            Which::Copy(_) => self.state_nodes.insert(key, n),
        };
        self.write_type(n, &decl.ty);
        Ok(n)
    }

    fn field(&mut self, v: Val, vspan: Span, name: &Ident, span: Span) -> R<Val> {
        match v {
            Val::Model(m, which) => {
                let cx = self.cx;
                let model = &cx.models[m];
                let params = &model.decl.params;
                let Some(i) = params.iter().position(|p| p.name.name == name.name) else {
                    return Err(no_param(model.decl, name));
                };
                Ok(Val::Tensor(self.param(m, i, which, name.span)?))
            }
            Val::Batch(_) if self.phase == Phase::Update && name.name != "step" => err(
                name.span,
                format!(
                    "an optimizer value reads only `batch.step` of the batch, leave `batch.{}` out",
                    name.name
                ),
            ),
            Val::Batch(_) if name.name == "step" => {
                let [step, _] = self.step_number(name.span)?;
                Ok(Val::Tensor(step))
            }
            Val::Batch(fields) => match fields.iter().find(|(f, _)| *f == name.name) {
                Some((_, n)) => Ok(Val::Tensor(*n)),
                None if self.columns => {
                    let names: Vec<String> = fields.iter().map(|f| format!("`{}`", f.0)).collect();
                    err(
                        name.span,
                        format!(
                            "the `batch` clause has no column `{0}`, only {1}. To read it from the \
                             file, add it as in `{0}: f32[B]`",
                            name.name,
                            names.join(", ")
                        ),
                    )
                }
                None => match LAZY_FIELDS.into_iter().find(|&f| f == name.name) {
                    Some(field) => {
                        if let Some(&(_, n)) = self.lazy.iter().find(|l| l.0 == field) {
                            return Ok(Val::Tensor(n));
                        }
                        let mut shape = self.ty(fields[0].1).shape.clone();
                        match (field, self.image) {
                            ("mask" | "adv", _) => {}
                            ("reward", _) if self.rewards => {}
                            ("reward", _) => {
                                return err(
                                    name.span,
                                    "`batch.reward` needs a `reward` clause, such as `reward \"python3 reward.py\";`",
                                );
                            }
                            ("grams", _) => match self.grams {
                                Some(channels) => shape.push(channels),
                                None => {
                                    return err(
                                        name.span,
                                        "`batch.grams` needs data with n-gram embeddings, as in `tokens(\"file\", B, T, grams = P, eos = TOKEN)` for P channels and the token that ends a text",
                                    );
                                }
                            },
                            ("at", Some(_)) => shape.push(3),
                            (_, Some(channels)) => shape.push(channels),
                            (_, None) => {
                                return err(
                                    name.span,
                                    format!(
                                        "`batch.{field}` needs data with pictures, as in `tokens(\"file\", B, T, image = C)` for vectors of C channels"
                                    ),
                                );
                            }
                        }
                        let ty = TensorType::new(DType::F32, shape);
                        let n = self.input(field, ty, name.span)?;
                        if let Some(sizes) = self.written.get(&fields[0].1) {
                            let mut sizes = sizes.clone();
                            sizes.resize(self.ty(n).rank(), None);
                            self.written.insert(n, sizes);
                        }
                        self.lazy.push((field, n));
                        Ok(Val::Tensor(n))
                    }
                    None => {
                        let hint = match name.name.as_str() {
                            "x" | "input" | "inputs" | "input_ids" | "ids" | "tokens" => {
                                "did you mean `idx`, the input tokens?"
                            }
                            "y" | "label" | "labels" | "target" | "targets" => {
                                "did you mean `tgt`, the token after each input token?"
                            }
                            _ => {
                                "it has idx (the input tokens), tgt (the token after each), mask (1 where a target counts in the loss), adv (the weight of each target) and reward (that of its reply)"
                            }
                        };
                        let msg = format!("a batch has no field `{}`, {hint}", name.name);
                        err(name.span, msg)
                    }
                },
            },
            Val::Tensor(t) if name.name == "T" => {
                let r = self.ty(t).rank();
                if r < 2 {
                    return err(
                        span,
                        format!("`.T` needs rank 2 or more, got {}", self.ty(t)),
                    );
                }
                let mut perm: Vec<usize> = (0..r).collect();
                perm.swap(r - 2, r - 1);
                self.op(Op::Permute(perm), &[t], span)
            }
            v => {
                let hint = match (&v, name.name.as_str()) {
                    (Val::Tensor(_), "shape") => ", every size is a constant, write it by its name",
                    (Val::Tensor(_), "weight" | "data") => {
                        ", it is the tensor itself, leave this out"
                    }
                    (Val::Tensor(_), "mT" | "H" | "mH") => ", write `.T`",
                    (Val::Tensor(_), "grad") => ", the `step` of an optimizer gets the gradient",
                    (Val::Tensor(_), _) => ", only `.T`",
                    _ => "",
                };
                err(
                    vspan.to(name.span),
                    format!("{} has no field `{}`{hint}", self.describe(&v), name.name),
                )
            }
        }
    }

    /// `x[i, a:b, :]` is a slice followed by a reshape that drops the
    /// integer-indexed axes. One i32 tensor index is a gather on that axis.
    fn index(&mut self, x: NodeId, items: &[IndexItem], span: Span) -> R<Val> {
        let mut at = Vec::new();
        for item in items {
            at.push(match item {
                IndexItem::Expr(e) => Some((self.expr(e)?, e.span)),
                IndexItem::Range(..) => None,
            });
        }
        // An i32 scalar constant, such as a loop index passed to an `i32`
        // parameter, indexes like the number it holds. A gather there
        // would hide that only one slice of a stacked param is used.
        for (v, _) in at.iter_mut().flatten() {
            if let Val::Tensor(t) = *v
                && let Op::Const(c) = self.g.node(t).op
                && *self.ty(t) == TensorType::scalar(DType::I32)
            {
                *v = Val::Num(Num::Int(c as i64));
            }
        }
        let tensors: Vec<(usize, NodeId, Span)> = at
            .iter()
            .enumerate()
            .filter_map(|(k, v)| match v {
                Some((Val::Tensor(t), s)) => Some((k, *t, *s)),
                _ => None,
            })
            .collect();
        if let [(axis, idx, ispan)] = tensors[..] {
            if self.ty(idx).dtype != DType::I32 {
                let hint = match self.g.node(idx).op {
                    _ if self.ty(idx).dtype == DType::Bool => {
                        "a mask with the shape of `x` picks values with `where(mask, x, 0.0)`"
                    }
                    Op::Input(_) => "declare it as i32",
                    _ => "convert it with `as i32`",
                };
                return err(
                    ispan,
                    format!("index tensor must be i32, got {}, {hint}", self.ty(idx)),
                );
            }
            // `x[idx]` still gathers axis 0, even when `x` is a scalar.
            if items.len() > 1 && items.len() > self.ty(x).rank() {
                return err(span, format!("{} indices for {}", items.len(), self.ty(x)));
            }
            if items.len() > 1 {
                for (k, item) in items.iter().enumerate() {
                    if k == axis {
                        continue;
                    }
                    if !matches!(item, IndexItem::Range(None, None)) {
                        let at = match item {
                            IndexItem::Expr(e) => e.span,
                            IndexItem::Range(..) => span,
                        };
                        return err(
                            at,
                            "a tensor index keeps the other axes whole, write `:` for each of them",
                        );
                    }
                }
            }
            return self.op(Op::Gather { axis }, &[x, idx], span);
        }
        if let [.., (_, _, ispan)] = tensors[..] {
            return err(
                ispan,
                "an index takes one tensor, keep the other axes whole as in `x[:, idx]`",
            );
        }
        let shape = self.ty(x).shape.clone();
        if items.len() > shape.len() {
            return err(span, format!("{} indices for {}", items.len(), self.ty(x)));
        }
        let (mut start, mut end) = (vec![0; shape.len()], shape.clone());
        // The sizes of the slices from 0, such as `T` for `0:T`.
        let mut ends = vec![None; shape.len()];
        let mut keep = Vec::new();
        for (k, &n) in shape.iter().enumerate() {
            match (items.get(k), at.get(k)) {
                (None, _) => keep.push(n),
                (_, Some(Some((v, ispan)))) => {
                    let i = match v {
                        Val::Num(Num::Int(i)) => *i,
                        v => {
                            return err(
                                *ispan,
                                format!("index must be an integer, got {}", self.describe(v)),
                            );
                        }
                    };
                    let j = if i < 0 { i + n as i64 } else { i };
                    if j < 0 || j as usize >= n {
                        return err(
                            *ispan,
                            format!("index {i} is out of bounds for axis {k} of size {n}"),
                        );
                    }
                    (start[k], end[k]) = (j as usize, j as usize + 1);
                }
                (Some(IndexItem::Range(lo, hi)), _) => {
                    // A negative bound counts from the end, as in Python.
                    let mut bound = |e: &Option<Expr>, none: i64| -> R<(i64, i64)> {
                        let v = match e {
                            Some(e) => self.int(e)?,
                            None => none,
                        };
                        Ok((v, if v < 0 { v + n as i64 } else { v }))
                    };
                    let ((sa, a), (sb, b)) = (bound(lo, 0)?, bound(hi, n as i64)?);
                    let at = |lo: &Option<Expr>, hi: &Option<Expr>| match (lo, hi) {
                        (Some(a), Some(b)) => a.span.to(b.span),
                        (Some(e), None) | (None, Some(e)) => e.span,
                        (None, None) => span,
                    };
                    if a < 0 || b < 0 || a.max(b) > n as i64 {
                        let size = self.size(x, k);
                        return err(
                            at(lo, hi),
                            format!("slice {sa}:{sb} is out of bounds for axis {k} of size {size}"),
                        );
                    }
                    if a >= b {
                        return err(
                            at(lo, hi),
                            format!(
                                "slice {sa}:{sb} is empty, `a:b` takes the elements from a to b - 1"
                            ),
                        );
                    }
                    if a == 0
                        && let Some(e) = hi
                    {
                        ends[k] = self.constants_in(e);
                    }
                    (start[k], end[k]) = (a as usize, b as usize);
                    keep.push((b - a) as usize);
                }
                _ => unreachable!(),
            }
        }
        let mut x = x;
        if start.iter().any(|&s| s != 0) || end != shape {
            x = self.emit(Op::Slice { start, end }, &[x], None, span)?;
            self.written.insert(x, ends);
        }
        if keep.len() != shape.len() {
            let ty = self.ty(x).with_shape(keep);
            x = self.emit(Op::Reshape, &[x], Some(ty), span)?;
        }
        Ok(Val::Tensor(x))
    }

    // ---- Calls ----

    fn call(&mut self, f: &Ident, args: &[CallArg], span: Span) -> R<Val> {
        let cx = self.cx;
        if let Some(decl) = cx.fns.get(f.name.as_str()) {
            // The part `linear` takes `x` and `w`. A third argument is a
            // bias, and `call_fn` says to write `linear(x, w) + b`.
            if decl.name.name == "linear"
                && decl.name.span.in_part()
                && args.len() == 3
                && args.iter().all(|a| a.name.is_none())
            {
                let mut vals = Vec::new();
                for a in args {
                    vals.push(Some((self.expr(a.value)?, a.value.span)));
                }
                return self.call_fn(decl, vals, span);
            }
            let given: Vec<_> = args
                .iter()
                .map(|a| (a.name, a.name.map_or(a.value.span, |n| n.span)))
                .collect();
            let order = filled(decl, &given, span)?;
            let mut vals: Vec<Option<(Val, Span)>> = (0..args.len()).map(|_| None).collect();
            for (i, a) in args.iter().enumerate() {
                vals[i] = Some((self.expr(a.value)?, a.value.span));
            }
            let vals = order.into_iter().map(|i| vals[i?].take()).collect();
            return self.call_fn(decl, vals, span);
        }
        self.builtin(f, args, span)
    }

    /// Checks that `args` has between `min` and `max` positional arguments
    /// and no named ones other than `named`.
    fn arity(&self, f: &Ident, args: &[CallArg], min: usize, max: usize, named: &[&str]) -> R<()> {
        let names: Vec<&Ident> = args.iter().filter_map(|a| a.name).collect();
        for a in args {
            if let Some(n) = a.name
                && !named.contains(&n.name.as_str())
            {
                let value = self.cx.text(a.value.span);
                return err(n.span, no_argument(&f.name, &n.name, value, named));
            }
        }
        for (i, n) in names.iter().enumerate() {
            if names[..i].iter().any(|m| m.name == n.name) {
                return err(
                    n.span,
                    format!("`{}` is given twice in this call to `{}`", n.name, f.name),
                );
            }
        }
        let n = args.iter().filter(|a| a.name.is_none()).count();
        if n < min || n > max {
            let want = if min == max {
                format!("{min}")
            } else if max == usize::MAX {
                format!("at least {min}")
            } else {
                format!("{min} to {max}")
            };
            let s = if want == "1" { "" } else { "s" };
            return err(
                f.span,
                format!(
                    "`{}` takes {want} argument{s}, got {n}, write `{}`",
                    f.name,
                    match math_fn(&f.name) {
                        Some(_) => format!("{}(x)", f.name),
                        None => crate::check::usage(&f.name).into(),
                    }
                ),
            );
        }
        Ok(())
    }

    fn float_tensor(&mut self, e: &Expr, what: &str) -> R<NodeId> {
        let v = self.expr(e)?;
        self.want_float(v, e.span, what)
    }

    /// A signed axis of a rank-`rank` tensor, resolved to `0..rank`.
    fn axis(&mut self, e: &Expr, ty: &TensorType) -> R<usize> {
        let a = self.int(e)?;
        let r = ty.rank() as i64;
        let k = if a < 0 { a + r } else { a };
        if k < 0 || k >= r {
            let hint = match r {
                0 => ", a scalar has no axes".into(),
                1 => ", it has only axis 0".into(),
                _ => format!(", its axes are 0 to {}", r - 1),
            };
            return err(e.span, format!("axis {a} is out of range for {ty}{hint}"));
        }
        Ok(k as usize)
    }

    /// `floor(x)` of a compile-time number. `floor(a / b)` of two integers
    /// is their quotient rounded down, as `a // b` in Python.
    fn floor(&mut self, x: &Expr) -> R<Val> {
        let n = match &x.kind {
            ExprKind::Binary(BinOp::Div, a, b) => match (self.expr(a)?, self.expr(b)?) {
                (Val::Num(Num::Int(_)), Val::Num(Num::Int(0))) => {
                    return err(x.span, "`floor` divides by zero");
                }
                (Val::Num(Num::Int(a)), Val::Num(Num::Int(b))) => {
                    let Some(q) = a.checked_div(b) else {
                        return err(x.span, "`floor` overflows");
                    };
                    let down = a % b != 0 && (a < 0) != (b < 0);
                    return Ok(Val::Num(Num::Int(q - down as i64)));
                }
                (l, r) => self.binary(BinOp::Div, (l, a.span), (r, b.span), x.span)?,
            },
            _ => self.expr(x)?,
        };
        match n {
            Val::Num(Num::Int(i)) => Ok(Val::Num(Num::Int(i))),
            Val::Num(Num::Float(f)) => match f.floor() {
                // 2^63, which a float holds exactly.
                d if (i64::MIN as f64..-(i64::MIN as f64)).contains(&d) => {
                    Ok(Val::Num(Num::Int(d as i64)))
                }
                _ => err(
                    x.span,
                    format!("`floor` takes a number between -2^63 and 2^63, got {f:e}"),
                ),
            },
            v => err(
                x.span,
                format!(
                    "`floor` takes compile-time numbers such as the layer `l`, got {}, as in `floor(l / 2)`",
                    self.describe(&v)
                ),
            ),
        }
    }

    fn builtin(&mut self, f: &Ident, args: &[CallArg], span: Span) -> R<Val> {
        let name = f.name.as_str();
        let pos = positional(args);
        if let Some(u) = math_fn(name) {
            self.arity(f, args, 1, 1, &[])?;
            return match self.expr(pos[0])? {
                Val::Num(n) => Ok(Val::Num(fold_unary(u, n))),
                v => {
                    let t = self.want_float(v, pos[0].span, &format!("`{name}`"))?;
                    self.op(Op::Unary(u), &[t], span)
                }
            };
        }
        match name {
            "dropout" | "shift" | "decay_mul" | "decay_solve" | "conv2d" | "concat" | "stack"
            | "rand" | "randn" | "max_pool2d" | "avg_pool2d"
                if self.phase == Phase::Update =>
            {
                let msg = format!("`{name}` cannot be used in {}", self.update());
                err(f.span, msg)
            }
            "floor" => {
                self.arity(f, args, 1, 1, &[])?;
                self.floor(pos[0])
            }
            "max" | "min" if pos.get(1).is_some_and(|e| !self.is_keep(e)) => {
                self.arity(f, args, 2, usize::MAX, &[])?;
                let (a, b) = (self.expr(pos[0])?, self.expr(pos[1])?);
                let max = name == "max";
                if let (Val::Tensor(_), Val::Num(Num::Int(n))) = (&a, &b) {
                    if pos.len() == 3 && self.is_keep(pos[2]) {
                        let write = format!("axis = {n}");
                        let msg = format!("`{name}` takes its axis as `{write}`");
                        return Err(Diagnostic::new(pos[1].span, msg).with_fix(pos[1].span, write));
                    }
                    if pos.len() > 2 {
                        let msg = format!("`{name}` reduces one axis, write `axis = {n}`");
                        return err(pos[2].span, msg);
                    }
                }
                self.arity(f, args, 2, 2, &[])?;
                match (a, b) {
                    (Val::Num(x), Val::Num(y)) => Ok(Val::Num(match (x, y) {
                        (Num::Int(x), Num::Int(y)) => {
                            Num::Int(if max { x.max(y) } else { x.min(y) })
                        }
                        _ => {
                            let (x, y) = (x.to_f64(), y.to_f64());
                            Num::Float(if max { x.max(y) } else { x.min(y) })
                        }
                    })),
                    (_, Val::Num(Num::Int(n))) => err(
                        pos[1].span,
                        format!(
                            "`{name}` with an integer is ambiguous: write `{n}.0` for an elementwise {name}, or `axis = {n}` to reduce over an axis"
                        ),
                    ),
                    (a, b) => {
                        let op = if max { BinaryOp::Max } else { BinaryOp::Min };
                        self.elementwise(op, name, (a, pos[0].span), (b, pos[1].span), span)
                    }
                }
            }
            "sum" | "mean" | "max" | "min" => self.reduce(f, args, span),
            "softmax" => {
                self.arity(f, args, 1, 2, &[])?;
                let x = self.float_tensor(pos[0], "`softmax`")?;
                let ty = self.ty(x).clone();
                if ty.rank() == 0 {
                    return err(pos[0].span, "`softmax` needs rank 1 or more");
                }
                let last = ty.rank() - 1;
                let axis = match pos.get(1) {
                    Some(a) => self.axis(a, &ty)?,
                    None => last,
                };
                // Graph IR softmax is over the last axis. Any other axis moves
                // there and back, as a program that writes those permutes.
                if axis == last {
                    return self.op(Op::Softmax, &[x], span);
                }
                let rank = ty.rank();
                let mut to_last: Vec<usize> = (0..rank).filter(|&a| a != axis).collect();
                to_last.push(axis);
                let mut back = vec![0; rank];
                for (i, &a) in to_last.iter().enumerate() {
                    back[a] = i;
                }
                let moved = self.emit(Op::Permute(to_last), &[x], None, span)?;
                let soft = self.emit(Op::Softmax, &[moved], None, span)?;
                Ok(Val::Tensor(self.emit(
                    Op::Permute(back),
                    &[soft],
                    None,
                    span,
                )?))
            }
            "causal_mask" => {
                self.arity(f, args, 1, 1, &["window"])?;
                let x = self.float_tensor(pos[0], "`causal_mask`")?;
                let ty = self.ty(x);
                let r = ty.rank();
                if r < 2 || ty.shape[r - 1] != ty.shape[r - 2] {
                    return err(
                        pos[0].span,
                        format!("`causal_mask` needs [.., T, T], got {ty}"),
                    );
                }
                let t = ty.shape[r - 1];
                // A window of T or more keeps every earlier column anyway.
                let window = match args.iter().find(|a| a.name.is_some()) {
                    Some(a) => match self.int(a.value)? {
                        w if w < 1 => {
                            return err(a.value.span, format!("window = {w} must be at least 1"));
                        }
                        w => Some(w as usize).filter(|&w| w < t),
                    },
                    None => None,
                };
                let fill = f64::NEG_INFINITY;
                self.op(Op::CausalMask { fill, window }, &[x], span)
            }
            "dropout" => {
                self.arity(f, args, 2, 2, &[])?;
                let x = self.float_tensor(pos[0], "`dropout`")?;
                let p = match self.expr(pos[1])? {
                    Val::Num(n) => n.to_f64(),
                    v => {
                        return err(
                            pos[1].span,
                            format!(
                                "the drop probability of `dropout` must be a compile-time number, got {}",
                                self.describe(&v)
                            ),
                        );
                    }
                };
                if !(0.0..1.0).contains(&p) {
                    return err(
                        pos[1].span,
                        format!(
                            "the drop probability of `dropout` must be at least 0 and below 1, got {p}"
                        ),
                    );
                }
                if p == 0.0 {
                    return Ok(Val::Tensor(x));
                }
                let [step, run] = self.step_number(f.span)?;
                let seed = self.dropouts;
                self.dropouts += 1;
                self.op(Op::Dropout { p, seed }, &[x, step, run], span)
            }
            "cross_entropy" => {
                self.arity(f, args, 2, 2, &["classes"])?;
                let logits = self.tensor(pos[0])?;
                let tgt = self.tensor(pos[1])?;
                let (lt, tt) = (self.ty(logits).clone(), self.ty(tgt).clone());
                let r = lt.rank();
                if !lt.dtype.is_float() && tt.dtype.is_float() {
                    return err(
                        span,
                        "`cross_entropy` takes the logits first, write `cross_entropy(logits, targets)`",
                    );
                }
                self.want_float(Val::Tensor(logits), pos[0].span, "`cross_entropy`")?;
                if r == 0 || tt.dtype != DType::I32 || tt.shape != lt.shape[..r - 1] {
                    let classes_last =
                        |s: &[usize]| r >= 2 && [&s[..r - 2], &s[r - 1..]].concat() == tt.shape;
                    let reshaped = |n: NodeId| matches!(self.g.node(n).op, Op::Reshape);
                    let hint = if tt.dtype != DType::I32 {
                        ""
                    } else if classes_last(&lt.shape) {
                        ", the axis of V must be the last"
                    } else if (reshaped(logits) || reshaped(tgt))
                        && r > 0
                        && lt.elems() / lt.shape[r - 1] == tt.elems()
                    {
                        ", leave out the reshape"
                    } else {
                        ""
                    };
                    return err(
                        span,
                        format!(
                            "`cross_entropy` needs logits [..N, V] and i32 targets [..N], got {lt} and {tt}{hint}"
                        ),
                    );
                }
                let v = lt.shape[r - 1];
                let classes = match args.iter().find(|a| a.name.is_some()) {
                    Some(a) => {
                        let c = self.int(a.value)?;
                        if c < 1 || c as usize > v {
                            return err(a.value.span, format!("classes = {c} must be in 1..={v}"));
                        }
                        c as usize
                    }
                    None => v,
                };
                self.op(Op::SoftmaxXent { classes }, &[logits, tgt], span)
            }
            "where" => {
                self.arity(f, args, 3, 3, &[])?;
                // `l > 0 and x > 0.0` is a condition on numbers at `l = 0`.
                let c = match self.expr(pos[0])? {
                    Val::Bool(b) => self.truth(b, pos[0].span)?,
                    v => self.want_tensor(v, pos[0].span)?,
                };
                if self.ty(c).dtype != DType::Bool {
                    let zero = if self.ty(c).dtype.is_float() {
                        "0.0"
                    } else {
                        "0"
                    };
                    return err(
                        pos[0].span,
                        format!(
                            "`where` needs a bool condition, got {}, write `{} != {zero}`",
                            self.ty(c),
                            self.cx.text(pos[0].span)
                        ),
                    );
                }
                let (a, b) = (self.expr(pos[1])?, self.expr(pos[2])?);
                let dtype = match (&a, &b) {
                    (Val::Tensor(t), _) | (_, Val::Tensor(t)) => self.ty(*t).dtype,
                    _ => DType::F32,
                };
                let mut shape = self.ty(c).shape.clone();
                for (v, e) in [(&a, pos[1]), (&b, pos[2])] {
                    match v {
                        Val::Tensor(t) => {
                            let ty = self.ty(*t);
                            if ty.dtype != dtype {
                                return err(
                                    span,
                                    format!(
                                        "`where` branches differ in dtype: {dtype} and {}",
                                        ty.dtype
                                    ),
                                );
                            }
                            shape = broadcast_shapes(&shape, &ty.shape).map_err(|(axis, p, q)| {
                                Diagnostic::new(e.span, format!("shape mismatch in `where`: {ty} differs at axis {axis} ({p} vs {q})"))
                            })?;
                        }
                        Val::Num(_) => {}
                        v => {
                            return err(
                                e.span,
                                format!("`where` cannot take {}", self.describe(v)),
                            );
                        }
                    }
                }
                let mut ops = Vec::new();
                for (v, e) in [(a, pos[1]), (b, pos[2])] {
                    ops.push(match v {
                        Val::Num(n) => {
                            self.constant(n, TensorType::new(dtype, shape.clone()), e.span)?
                        }
                        Val::Tensor(t) => self.broadcast_to(t, &shape, span)?,
                        _ => unreachable!(),
                    });
                }
                let c = self.broadcast_to(c, &shape, span)?;
                self.op(Op::Where, &[c, ops[0], ops[1]], span)
            }
            "reshape" => {
                self.arity(f, args, 1, usize::MAX, &[])?;
                let x = self.tensor(pos[0])?;
                let ty = self.ty(x).clone();
                let mut shape = Vec::new();
                let mut infer = None;
                for (k, e) in pos[1..].iter().enumerate() {
                    if self.int(e)? == -1 {
                        if infer.is_some() {
                            return err(e.span, "`reshape` takes at most one -1");
                        }
                        infer = Some(k);
                        shape.push(1);
                    } else {
                        shape.push(self.dim(e)?);
                    }
                }
                if let Some(k) = infer {
                    let rest = shape
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i != k)
                        .try_fold(1u64, |n, (_, &d)| n.checked_mul(d as u64));
                    let n = ty.elems() as u64;
                    match rest {
                        Some(rest) if rest > 0 && n.is_multiple_of(rest) => {
                            shape[k] = (n / rest) as usize;
                        }
                        Some(rest) => {
                            return err(
                                pos[1 + k].span,
                                format!(
                                    "cannot infer -1 in `reshape`: {n} is not a multiple of {rest}"
                                ),
                            );
                        }
                        None => {
                            return err(
                                pos[1 + k].span,
                                "cannot infer -1 in `reshape`: the other dims overflow",
                            );
                        }
                    }
                }
                if shape == ty.shape {
                    return Ok(Val::Tensor(x));
                }
                let to = ty.with_shape(shape);
                to.check_size().map_err(|m| Diagnostic::new(span, m))?;
                let (n, shape) = (to.elems(), &to.shape);
                if n != ty.elems() {
                    return err(
                        span,
                        format!(
                            "cannot reshape {ty} ({} elements) to {shape:?} ({n} elements)",
                            ty.elems()
                        ),
                    );
                }
                let x = self.emit(Op::Reshape, &[x], Some(to), span)?;
                self.write_sizes(x, 0, &pos[1..]);
                // `-1` is not a size, and an expression that equals -1 is not
                // the name of the axis that reshape fills in.
                if let Some(k) = infer
                    && let Some(sizes) = self.written.get_mut(&x)
                {
                    sizes[k] = None;
                }
                Ok(Val::Tensor(x))
            }
            "permute" => {
                self.arity(f, args, 1, usize::MAX, &[])?;
                let x = self.tensor(pos[0])?;
                let ty = self.ty(x).clone();
                let mut perm = Vec::new();
                for e in &pos[1..] {
                    perm.push(self.axis(e, &ty)?);
                }
                let mut sorted = perm.clone();
                sorted.sort();
                if sorted != (0..ty.rank()).collect::<Vec<_>>() {
                    return err(
                        span,
                        format!(
                            "{perm:?} is not a permutation of the axes of {ty}, name each of its {} axes once",
                            ty.rank()
                        ),
                    );
                }
                if perm == sorted {
                    return Ok(Val::Tensor(x));
                }
                self.op(Op::Permute(perm), &[x], span)
            }
            "concat" => self.concat(f, args, span),
            "stack" => self.stack(f, args, span),
            "shift" => {
                self.arity(f, args, 2, 3, &["axis"])?;
                let x = self.float_tensor(pos[0], "`shift`")?;
                let by = match self.int(pos[1])? {
                    by if by >= 0 => by as usize,
                    by => return err(pos[1].span, format!("the shift {by} is negative")),
                };
                let named = args.iter().find(|a| a.name.is_some()).map(|a| a.value);
                let axis = match (named, pos.get(2)) {
                    (Some(_), Some(a)) => return err(a.span, "the axis is given twice"),
                    (Some(a), None) | (None, Some(&a)) => a,
                    (None, None) => {
                        let last = args.last().map_or(span, |a| a.value.span);
                        let call = self
                            .cx
                            .text(Span {
                                hi: last.hi,
                                ..span
                            })
                            .to_string();
                        return err(
                            span,
                            format!(
                                "`shift` needs an axis, write `{call}, axis = 1)` to move along the \
                                 places of a text in `[B, T, C]`"
                            ),
                        );
                    }
                };
                let ty = self.ty(x).clone();
                let k = self.axis(axis, &ty)?;
                if by == 0 {
                    return Ok(Val::Tensor(x));
                }
                if by >= ty.shape[k] {
                    return self.constant(Num::Float(0.0), ty, span).map(Val::Tensor);
                }
                let (mut start, mut end) = (vec![0; ty.rank()], ty.shape.clone());
                end[k] -= by;
                let kept = Op::Slice {
                    start: start.clone(),
                    end,
                };
                let kept = self.emit(kept, &[x], None, span)?;
                start[k] = by;
                self.emit(Op::Pad { start }, &[kept], Some(ty), span)
                    .map(Val::Tensor)
            }
            "decay_mul" | "decay_solve" => {
                self.arity(f, args, 4, 4, &[])?;
                let mut xs = Vec::with_capacity(4);
                for e in &pos {
                    xs.push(self.float_tensor(e, &format!("`{name}`"))?);
                }
                // The axes before time broadcast, as the batch dims of `@`
                // do.
                let mut batch = Vec::new();
                for (k, (&x, e)) in xs.iter().zip(&pos).enumerate() {
                    let (ty, own) = (self.ty(x), if k == 3 { 1 } else { 2 });
                    let Some(n) = ty.rank().checked_sub(own) else {
                        return err(
                            e.span,
                            format!(
                                "`{name}` needs a, b and x of rank 2 or more and g of rank 1 or more, got {ty}"
                            ),
                        );
                    };
                    batch = broadcast_shapes(&batch, &ty.shape[..n]).map_err(|(axis, p, q)| {
                        Diagnostic::new(
                            e.span,
                            format!("the axes before time of `{name}` do not broadcast: {ty} differs at axis {axis} ({p} vs {q})"),
                        )
                    })?;
                }
                for (k, x) in xs.iter_mut().enumerate() {
                    let shape = &self.ty(*x).shape;
                    let own = shape.len() - if k == 3 { 1 } else { 2 };
                    let full = [&batch, &shape[own..]].concat();
                    *x = self.broadcast_to(*x, &full, span)?;
                }
                let op = match name {
                    "decay_mul" => Op::DecayMul { reverse: false },
                    _ => Op::DecaySolve { reverse: false },
                };
                self.op(op, &xs, span)
            }
            "conv2d" => self.conv2d(f, args, span),
            "max_pool2d" => self.pool(f, args, span, true),
            "avg_pool2d" => self.pool(f, args, span, false),
            "arange" => {
                if let [from, to] = pos[..]
                    && args.len() == 2
                {
                    let n = self.cx.text(to.span);
                    let (write, shown) = match crate::idiom::int(from) {
                        Some(0) => (format!("arange({n})"), format!("arange({n})")),
                        _ => {
                            let from = crate::idiom::receiver(from);
                            let sum = format!("arange({n} - {from}) + {from}");
                            (sum.clone(), format!("({sum})"))
                        }
                    };
                    let msg = format!(
                        "`arange` takes the number of values and starts at 0, write `{shown}`"
                    );
                    return Err(Diagnostic::new(f.span, msg).with_fix(span, write));
                }
                self.arity(f, args, 1, 1, &[])?;
                let n = self.dim(pos[0])?;
                let ty = TensorType::new(DType::F32, vec![n]);
                self.emit(Op::Iota { axis: 0 }, &[], Some(ty), span)
                    .map(Val::Tensor)
            }
            "zeros" | "ones" if !args.is_empty() => {
                self.arity(f, args, 1, usize::MAX, &[])?;
                let shape = pos.iter().map(|e| self.dim(e)).collect::<R<Vec<_>>>()?;
                let v = if name == "ones" { 1 } else { 0 };
                let ty = TensorType::new(DType::F32, shape);
                self.constant(Num::Int(v), ty, span).map(Val::Tensor)
            }
            "stop_gradient" => {
                if self.phase == Phase::Update {
                    let msg = format!(
                        "{} takes no gradient, leave `stop_gradient` out",
                        self.update()
                    );
                    return err(f.span, msg);
                }
                self.arity(f, args, 1, 1, &[])?;
                match self.expr(pos[0])? {
                    Val::Num(n) => Ok(Val::Num(n)),
                    v => {
                        let x = self.want_float(v, pos[0].span, "`stop_gradient`")?;
                        self.op(Op::StopGradient, &[x], span)
                    }
                }
            }
            "rand" | "randn" => {
                self.arity(f, args, 1, usize::MAX, &[])?;
                let shape = pos.iter().map(|e| self.dim(e)).collect::<R<Vec<_>>>()?;
                let ty = TensorType::new(DType::F32, shape);
                let u = self.uniform(&ty, f.span, span)?;
                if name == "rand" {
                    return Ok(Val::Tensor(u));
                }
                // Box and Muller: two uniform numbers give a normal one.
                // `1 - u` is above 0, so its log is finite.
                let v = self.uniform(&ty, f.span, span)?;
                let one = self.constant(Num::Int(1), ty.clone(), span)?;
                let above = self.emit(Op::Binary(BinaryOp::Sub), &[one, u], None, span)?;
                let log = self.emit(Op::Unary(UnaryOp::Log), &[above], None, span)?;
                let m2 = self.constant(Num::Int(-2), ty.clone(), span)?;
                let r2 = self.emit(Op::Binary(BinaryOp::Mul), &[m2, log], None, span)?;
                let r = self.emit(Op::Unary(UnaryOp::Sqrt), &[r2], None, span)?;
                let turn = self.constant(Num::Float(2.0 * std::f64::consts::PI), ty, span)?;
                let angle = self.emit(Op::Binary(BinaryOp::Mul), &[turn, v], None, span)?;
                let cos = self.emit(Op::Unary(UnaryOp::Cos), &[angle], None, span)?;
                self.op(Op::Binary(BinaryOp::Mul), &[r, cos], span)
            }
            "normal" | "uniform" | "zeros" | "ones" => err(
                f.span,
                match name {
                    "normal" => "`normal` is only allowed as an initializer".to_string(),
                    "uniform" => "`uniform` is only allowed as an initializer, write `rand(B, T)` \
                                  for numbers from 0 to 1"
                        .to_string(),
                    _ => format!("`{name}` needs the sizes of its axes, as in `{name}(B, T)`"),
                },
            ),
            "topk" => err(
                f.span,
                "`topk` gives two tensors, write `topk(x, k).values` for the k largest values \
                 of the last axis and `topk(x, k).indices` for their places",
            ),
            "tokens" => err(f.span, "`tokens` is only allowed in a `data` clause"),
            _ => {
                let args: Vec<_> = (args.iter())
                    .map(|a| (a.name.map(|n| n.name.as_str()), a.value))
                    .collect();
                let known = self.cx.fns.keys().copied();
                Err(crate::check::unknown_fn(f, span, &args, known))
            }
        }
    }

    /// `conv2d(x, w, b, stride = S, padding = P, groups = G)`. The bias `b`
    /// and the three numbers are optional. The padding is a pad of its own,
    /// so the op itself has none, and the bias is an add. `groups = G` is
    /// `G` convolutions of `C/G` channels, joined on the channel axis.
    fn conv2d(&mut self, f: &Ident, args: &[CallArg], span: Span) -> R<Val> {
        self.arity(f, args, 2, 3, &["stride", "padding", "groups"])?;
        let pos = positional(args);
        let mut x = self.float_tensor(pos[0], "`conv2d`")?;
        let w = self.float_tensor(pos[1], "`conv2d`")?;
        let (xt, wt) = (self.ty(x).clone(), self.ty(w).clone());
        let [n, c, h, width] = xt.shape[..] else {
            let hint = match xt.shape[..] {
                [n, h, w] => format!(": for one channel write `reshape(x, {n}, 1, {h}, {w})`"),
                _ => String::new(),
            };
            return err(
                pos[0].span,
                format!("`conv2d` needs images of shape [N, C, H, W], got {xt}{hint}"),
            );
        };
        let [o, wc, kh, kw] = wt.shape[..] else {
            return err(
                pos[1].span,
                format!("`conv2d` needs a weight of shape [O, C, KH, KW], got {wt}"),
            );
        };
        if wt.dtype != xt.dtype {
            return err(
                pos[1].span,
                format!("dtype mismatch in `conv2d`: {xt} and {wt}, convert one with `as`"),
            );
        }
        let mut number = |name: &str, least: i64| {
            let given = args.iter().find(|a| a.name.is_some_and(|n| n.name == name));
            let Some(a) = given else {
                return Ok((least as usize, None));
            };
            match self.int(a.value)? {
                v if v >= least => Ok((v as usize, Some(a.value.span))),
                v => err(
                    a.value.span,
                    format!("{name} = {v} must be at least {least}"),
                ),
            }
        };
        let (stride, _) = number("stride", 1)?;
        let (pad, _) = number("padding", 0)?;
        let (groups, gspan) = number("groups", 1)?;
        let gspan = gspan.unwrap_or(span);
        if c % groups != 0 {
            return err(
                gspan,
                format!("groups = {groups} must divide the {c} channels of the images"),
            );
        }
        if o % groups != 0 {
            return err(
                gspan,
                format!("groups = {groups} must divide the {o} output channels"),
            );
        }
        let cg = c / groups;
        if wc != cg {
            let hint = match (groups, xt.shape[3] == wc) {
                (1, true) => {
                    ". If the channels of the images come last, write `permute(x, 0, 3, 1, 2)`"
                        .into()
                }
                (1, false) => format!(": a weight for these images is [{o}, {c}, {kh}, {kw}]"),
                _ => format!(
                    ": a weight for these images with groups = {groups} is [{o}, {cg}, {kh}, {kw}]"
                ),
            };
            let of = match groups {
                1 => format!("{c} channels"),
                g => format!("{c} channels in {g} groups"),
            };
            return err(
                pos[1].span,
                format!("the images {xt} have {of} and the weight {wt} reads {wc}{hint}"),
            );
        }
        let both = pad.saturating_mul(2);
        let padded = [n, c, h.saturating_add(both), width.saturating_add(both)];
        let short = (kh.saturating_sub(h)).max(kw.saturating_sub(width));
        if short > both {
            return err(
                span,
                format!(
                    "the filter of {kh} x {kw} is larger than the image of {h} x {width} with padding = {pad}: use a smaller filter or padding = {}",
                    short.div_ceil(2)
                ),
            );
        }
        if pad > 0 {
            let start = vec![0, 0, pad, pad];
            x = self.emit(Op::Pad { start }, &[x], Some(xt.with_shape(padded)), span)?;
        }
        let y = match groups {
            1 => self.emit(Op::Conv2d { stride }, &[x, w], None, span)?,
            g => {
                let og = o / g;
                let [n, _, hp, wp] = self.ty(x).shape[..] else {
                    unreachable!("padded images keep 4 axes")
                };
                let mut parts = Vec::with_capacity(g);
                for i in 0..g {
                    let xs = self.emit(
                        Op::Slice {
                            start: vec![0, i * cg, 0, 0],
                            end: vec![n, (i + 1) * cg, hp, wp],
                        },
                        &[x],
                        None,
                        span,
                    )?;
                    let ws = self.emit(
                        Op::Slice {
                            start: vec![i * og, 0, 0, 0],
                            end: vec![(i + 1) * og, cg, kh, kw],
                        },
                        &[w],
                        None,
                        span,
                    )?;
                    parts.push(self.emit(Op::Conv2d { stride }, &[xs, ws], None, span)?);
                }
                self.emit(Op::Concat { axis: 1 }, &parts, None, span)?
            }
        };
        let Some(e) = pos.get(2) else {
            return Ok(Val::Tensor(y));
        };
        let b = self.float_tensor(e, "`conv2d`")?;
        let (yt, bt) = (self.ty(y).clone(), self.ty(b).clone());
        if bt != yt.with_shape([o]) {
            return err(
                e.span,
                format!(
                    "the bias of `conv2d` has one number for each of the {o} output channels, {}, got {bt}",
                    yt.with_shape([o])
                ),
            );
        }
        let b = self.emit(Op::Reshape, &[b], Some(yt.with_shape([o, 1, 1])), span)?;
        let b = self.broadcast_to(b, &yt.shape, span)?;
        self.op(Op::Binary(BinaryOp::Add), &[y, b], span)
    }

    /// `concat(a, b, ..., axis)` joins two or more tensors along one axis.
    /// The axis may be written `axis = n` and it is required.
    fn concat(&mut self, f: &Ident, args: &[CallArg], span: Span) -> R<Val> {
        self.arity(f, args, 1, usize::MAX, &["axis"])?;
        let mut pos = positional(args);
        let mut vals = Vec::new();
        for e in &pos {
            vals.push(self.expr(e)?);
        }
        let named = args.iter().find(|a| a.name.is_some()).map(|a| a.value);
        let last = matches!(vals.last(), Some(Val::Num(Num::Int(_))));
        let axis = match (named, last) {
            (Some(_), true) => return err(pos[pos.len() - 1].span, "the axis is given twice"),
            (Some(a), false) => a,
            (None, true) => {
                vals.pop();
                pos.pop().unwrap()
            }
            (None, false) => {
                return err(
                    span,
                    "`concat` needs an axis, as in `concat(a, b, axis = -1)`",
                );
            }
        };
        let mut xs = Vec::new();
        for (v, e) in vals.into_iter().zip(&pos) {
            match v {
                Val::Tensor(t) => xs.push(t),
                v => {
                    return err(
                        e.span,
                        format!("`concat` joins tensors, got {}", self.describe(&v)),
                    );
                }
            }
        }
        if xs.len() < 2 {
            return err(
                f.span,
                format!("`concat` needs at least 2 tensors, got {}", xs.len()),
            );
        }
        let t0 = self.ty(xs[0]).clone();
        if t0.rank() == 0 {
            return err(
                pos[0].span,
                format!("`concat` needs tensors of rank 1 or more, got {t0}"),
            );
        }
        let k = self.axis(axis, &t0)?;
        for (&x, e) in xs.iter().zip(&pos).skip(1) {
            let t = self.ty(x);
            if t.dtype != t0.dtype {
                return err(
                    e.span,
                    format!("dtype mismatch in `concat`: {t0} and {t}, convert one with `as`"),
                );
            }
            if t.rank() != t0.rank() {
                return err(e.span, format!("rank mismatch in `concat`: {t0} and {t}"));
            }
            if let Some(a) = (0..t.rank()).find(|&a| a != k && t.shape[a] != t0.shape[a]) {
                return err(
                    e.span,
                    format!(
                        "shape mismatch in `concat`: {t0} and {t} differ at axis {a} ({} vs {}) and only axis {k} may differ",
                        t0.shape[a], t.shape[a]
                    ),
                );
            }
        }
        self.op(Op::Concat { axis: k }, &xs, span)
    }

    /// A signed axis at which `stack` inserts a new axis, resolved to `0..=rank`.
    fn stack_axis(&mut self, e: &Expr, ty: &TensorType) -> R<usize> {
        let a = self.int(e)?;
        let r = ty.rank() as i64;
        let k = if a < 0 { a + r + 1 } else { a };
        if k < 0 || k > r {
            let hint = match r {
                0 => ", a scalar takes axis 0 or -1".into(),
                _ => format!(", the new axis is 0 to {r}"),
            };
            return err(e.span, format!("axis {a} is out of range for {ty}{hint}"));
        }
        Ok(k as usize)
    }

    /// `stack(a, b, ..., axis)` inserts a new axis and joins two or more
    /// tensors of one shape and dtype along it. The axis may be written
    /// `axis = n` and it is required. Each tensor is reshaped with a size of
    /// 1 on that axis and the results are joined with `concat`.
    fn stack(&mut self, f: &Ident, args: &[CallArg], span: Span) -> R<Val> {
        self.arity(f, args, 1, usize::MAX, &["axis"])?;
        let mut pos = positional(args);
        let mut vals = Vec::new();
        for e in &pos {
            vals.push(self.expr(e)?);
        }
        let named = args.iter().find(|a| a.name.is_some()).map(|a| a.value);
        let last = matches!(vals.last(), Some(Val::Num(Num::Int(_))));
        let axis = match (named, last) {
            (Some(_), true) => return err(pos[pos.len() - 1].span, "the axis is given twice"),
            (Some(a), false) => a,
            (None, true) => {
                vals.pop();
                pos.pop().unwrap()
            }
            (None, false) => {
                return err(span, "`stack` needs an axis, as in `stack(a, b, axis = 0)`");
            }
        };
        let mut xs = Vec::new();
        for (v, e) in vals.into_iter().zip(&pos) {
            match v {
                Val::Tensor(t) => xs.push(t),
                v => {
                    return err(
                        e.span,
                        format!("`stack` joins tensors, got {}", self.describe(&v)),
                    );
                }
            }
        }
        if xs.len() < 2 {
            return err(
                f.span,
                format!("`stack` needs at least 2 tensors, got {}", xs.len()),
            );
        }
        let t0 = self.ty(xs[0]).clone();
        let k = self.stack_axis(axis, &t0)?;
        for (&x, e) in xs.iter().zip(&pos).skip(1) {
            let t = self.ty(x);
            if t.dtype != t0.dtype {
                return err(
                    e.span,
                    format!("dtype mismatch in `stack`: {t0} and {t}, convert one with `as`"),
                );
            }
            if t.shape != t0.shape {
                return err(e.span, format!("shape mismatch in `stack`: {t0} and {t}"));
            }
        }
        let mut wide = t0.shape.clone();
        wide.insert(k, 1);
        let lifted = t0.with_shape(wide);
        let mut parts = Vec::with_capacity(xs.len());
        for &x in &xs {
            parts.push(self.emit(Op::Reshape, &[x], Some(lifted.clone()), span)?);
        }
        self.op(Op::Concat { axis: k }, &parts, span)
    }

    /// The step number and the run's seed, which a dropout reads. The
    /// forward graph declares the step number under the optimizer's name
    /// for it, so the training step, which shares runtime scalars by name,
    /// has one step number. The seed is the scalar [`dropout::SEED`], which
    /// the run sets from `--seed`.
    fn step_number(&mut self, span: Span) -> R<[NodeId; 2]> {
        if let Some(n) = self.step {
            return Ok(n);
        }
        let name = match &self.step_name {
            Some(n) if self.g.lookup(n).is_some() => {
                return err(
                    span,
                    format!(
                        "`{}` reads the step number, which the optimizer names `{n}`, but `{n}` is already a param or an input: rename one of them",
                        self.cx.text(span)
                    ),
                );
            }
            Some(n) => n.clone(),
            // A function checked on its own, or a loss with no optimizer:
            // any free name will do.
            None => {
                let mut n = String::from("t");
                while self.g.lookup(&n).is_some() {
                    n.push('_');
                }
                n
            }
        };
        let n = [self.scalar(&name, span)?, self.scalar(dropout::SEED, span)?];
        self.step = Some(n);
        Ok(n)
    }

    /// Uniform random numbers in `[0, 1)` of type `ty`, other ones at each
    /// call, each step and with each seed of the run. They share the seeds
    /// of `dropout`, so no two of them make the same numbers.
    fn uniform(&mut self, ty: &TensorType, at: Span, span: Span) -> R<NodeId> {
        let [step, run] = self.step_number(at)?;
        let seed = self.dropouts;
        self.dropouts += 1;
        self.emit(Op::Random { seed }, &[step, run], Some(ty.clone()), span)
    }

    /// Whether `e` is the `keep` flag of a reduction, rather than a value
    /// that a local or a constant named `keep` holds.
    fn is_keep(&self, e: &Expr) -> bool {
        matches!(&e.kind, ExprKind::Name(k) if k == "keep")
            && self.local("keep").is_none()
            && self.constant_named("keep", e.span).is_none()
    }

    /// `sum` or `mean` over every axis, one axis or several, written
    /// `sum(x, 1)`, `sum(x, 0, 1)` or `sum(x, axis = 1)`. `max` and `min`
    /// take one axis only, as `axis = n`, since `max(x, 0)` reads as an
    /// elementwise max. A final `keep` keeps the reduced axes with size 1.
    /// Several axes become one `Reduce` with those axes in increasing order.
    fn reduce(&mut self, f: &Ident, args: &[CallArg], span: Span) -> R<Val> {
        let name = f.name.as_str();
        // An elementwise `step` is lowered on one element, so a reduction
        // there would see a single number and silently do nothing.
        if self.elementwise && self.local("batch").is_some() {
            let msg = format!("`{name}` cannot be used in an optimizer value, which is one number");
            return err(f.span, msg);
        }
        if self.elementwise {
            return err(
                f.span,
                format!(
                    "`{name}` cannot be used in this `step`: it runs once per element, so there is nothing to reduce (give its param a type to see the whole tensor, as in `step[R, C](p: f32[R, C], g, t)`, or to clip by the global norm add `clip_grad_norm 1.0;` to the train block)"
                ),
            );
        }
        let several = matches!(name, "sum" | "mean");
        if several {
            self.arity(f, args, 1, usize::MAX, &["axis"])?;
        } else {
            self.arity(f, args, 1, 2, &["axis"])?;
        }
        let pos = positional(args);
        let x = self.float_tensor(pos[0], &format!("`{name}`"))?;
        let ty = self.ty(x).clone();
        let mut rest = &pos[1..];
        let keep = rest.last().is_some_and(|e| self.is_keep(e));
        if keep {
            rest = &rest[..rest.len() - 1];
        }
        let named = args.iter().find(|a| a.name.is_some()).map(|a| a.value);
        if named.is_some() && !rest.is_empty() {
            return err(rest[0].span, "the axis is given twice");
        }
        if !several && rest.len() > 1 {
            let msg = format!("`{name}` reduces one axis, write `axis = n`");
            return err(rest[1].span, msg);
        }
        let axes: Vec<usize> = if let Some(a) = named {
            vec![self.axis(a, &ty)?]
        } else if rest.is_empty() {
            (0..ty.rank()).collect()
        } else {
            let mut axes = Vec::new();
            for a in rest {
                let k = self.axis(a, &ty)?;
                if axes.contains(&k) {
                    return err(a.span, format!("axis {k} is given twice"));
                }
                axes.push(k);
            }
            axes.sort_unstable();
            axes
        };
        if axes.is_empty() {
            return Ok(Val::Tensor(x));
        }
        let n: usize = axes.iter().map(|&a| ty.shape[a]).product();
        // `min` is `-max(-x)`: negation is exact, so the result is too.
        let (op, src) = match name {
            "max" => (ReduceOp::Max, x),
            "min" => (
                ReduceOp::Max,
                self.emit(Op::Unary(UnaryOp::Neg), &[x], None, span)?,
            ),
            _ => (ReduceOp::Sum, x),
        };
        let r = self.emit(Op::Reduce { op, axes, keep }, &[src], None, span)?;
        match name {
            "mean" => {
                let c = self.constant(Num::Int(n as i64), self.ty(r).clone(), span)?;
                self.emit(Op::Binary(BinaryOp::Div), &[r, c], None, span)
            }
            "min" => self.emit(Op::Unary(UnaryOp::Neg), &[r], None, span),
            _ => Ok(r),
        }
        .map(Val::Tensor)
    }

    /// Inlines a call of `f`: binds its shape variables from the argument
    /// types, lowers the body and checks the result against the signature.
    /// A parameter without an argument has its default.
    fn call_fn(&mut self, f: &FnDecl, args: Vec<Option<(Val, Span)>>, span: Span) -> R<Val> {
        let name = &f.name.name;
        if name == "linear"
            && f.name.span.in_part()
            && let [Some(x), Some(w), Some(b)] = &args[..]
        {
            let [x, w, b] = [x, w, b].map(|a| self.cx.text(a.1));
            let write = format!("linear({x}, {w}) + {b}");
            let msg = format!("`linear` has no bias, write `{write}`");
            return Err(Diagnostic::new(span, msg).with_fix(span, write));
        }
        if args.len() != f.params.len() {
            return err(span, wrong_count(f, args.len()));
        }
        if self.calls.contains(name) {
            return err(
                span,
                format!("recursive call to `{name}`, recursion is not supported"),
            );
        }
        let number = |l: &&Local| {
            matches!(l.kind, Binding::Loop | Binding::Param) && matches!(l.val, Val::Num(_))
        };
        // With several numbers, such as a layer and a count of heads, the
        // wrong one could pass the check.
        let mut numbers = self.locals.iter().filter(number);
        let layer = numbers.next().filter(|_| numbers.next().is_none());
        let layer = layer.map(|l| l.name.clone());
        let saved = std::mem::take(&mut self.locals);
        self.calls.push(name.clone());
        self.scope.push(name.clone());
        let part_at = self.part_at;
        if !span.in_part() {
            self.part_at = Some(span);
        }
        let result = self.inline(f, args, Some((span, layer)));
        self.part_at = part_at;
        self.scope.pop();
        self.calls.pop();
        self.locals = saved;
        result
    }

    /// Lowers the body of `f` on its own, without a call. The caller binds
    /// the parameters to graph leaves.
    pub fn lower_fn(&mut self, f: &FnDecl, args: Vec<(Val, Span)>) -> R<Val> {
        self.calls.push(f.name.name.clone());
        self.scope.push(f.name.name.clone());
        self.inline(f, args.into_iter().map(Some).collect(), None)
    }

    /// Binds the shape variables of `f` from the types of `args`, as a call
    /// does, without lowering its body. They stay bound in the current
    /// scope.
    pub fn bind_shapes(&mut self, f: &FnDecl, args: Vec<(Val, Span)>) -> R<()> {
        let mut packs = HashMap::new();
        for (p, (v, vspan)) in f.params.iter().zip(args) {
            self.match_param(f, p, v, vspan, &mut packs, None)?;
        }
        self.packs = packs;
        Ok(())
    }

    /// Binds the arguments and lowers the body. With a call `site`, errors
    /// get a note naming the call and the shape variables it bound. The site
    /// has the name of the layer number there, such as `l`, if there is one.
    fn inline(
        &mut self,
        f: &FnDecl,
        args: Vec<Option<(Val, Span)>>,
        site: Option<(Span, Option<String>)>,
    ) -> R<Val> {
        let (site, layer) = site.map_or((None, None), |(s, l)| (Some(s), l));
        let packs = self.match_params(f, &args, layer.as_deref());
        let packs = packs.map_err(|mut d| {
            // An argument with the weights of all layers fits a `..N`.
            let mut each = f.params.iter().zip(&args);
            let pack = |p: &FnParam| match &p.ty.kind {
                TypeKind::Tensor { dims, .. } => matches!(dims.first(), Some(Dim::Pack(_))),
                _ => false,
            };
            let stacked = f.params.iter().any(pack)
                && each.any(|(p, a)| match (&p.ty.kind, a) {
                    (TypeKind::Tensor { dims, .. }, Some((Val::Tensor(t), _))) => {
                        self.all_layers(*t, dims)
                    }
                    _ => false,
                });
            if !stacked && let Some((a, b)) = self.swapped(f, args) {
                let what = d.message.trim_end_matches(LAYER);
                d.message = format!("{what}, did you swap `{a}` and `{b}`?");
            }
            d
        })?;
        let bindings = self.describe_bindings(f, &packs);
        let in_call = |d: Diagnostic| {
            let Some(site) = site else { return d };
            let what = if bindings.is_empty() {
                format!("in this call to `{}`", f.name.name)
            } else {
                format!("in this call to `{}` with {bindings}", f.name.name)
            };
            // The reader wrote the call and not the part, so the error
            // points to the call.
            if d.span.in_part() && !site.in_part() {
                let name = &f.name.name;
                let see = format!("inside `{name}`, `frugl parts {name}` prints all of it");
                let mut at_call = Diagnostic::new(site, format!("{}, {what}", d.message))
                    .with_note(Some(d.span), see);
                at_call.notes.extend(d.notes);
                return at_call;
            }
            d.with_note(Some(site), what)
        };
        let outer = std::mem::replace(&mut self.packs, packs.clone());
        let body = self.block(&f.body.stmts);
        self.packs = outer;
        let Some((v, vspan)) = body.map_err(in_call)? else {
            return err(
                f.name.span,
                format!("`{}` does not return a value", f.name.name),
            );
        };
        let (vals, spans) = match (v, f.ret.len()) {
            (v, 0) => return Ok(v),
            (Val::Many(vs), n) if vs.len() == n => (vs, vec![vspan; n]),
            (v, 1) => (vec![v], vec![vspan]),
            (v, n) => {
                let got = match &v {
                    Val::Many(vs) => format!("{} values", vs.len()),
                    v => self.describe(v),
                };
                let msg = format!("`{}` returns {got}, expected {n} values", f.name.name);
                return Err(in_call(Diagnostic::new(vspan, msg)));
            }
        };
        let mut out = Vec::new();
        for ((ret, v), vspan) in f.ret.iter().zip(vals).zip(spans) {
            let want = self.eval_type(ret, &packs).map_err(in_call)?;
            let got = match v {
                Val::Num(n) if want.rank() == 0 => {
                    self.constant(n, want.clone(), vspan).map_err(in_call)?
                }
                Val::Tensor(t) => t,
                v => {
                    // A function that gives a condition has no return type.
                    let fix = match v {
                        Val::Bool(_) => format!(", leave out `-> {}`", print::ty(ret)),
                        _ => String::new(),
                    };
                    return Err(in_call(Diagnostic::new(
                        vspan,
                        format!(
                            "`{}` returns {}, expected {want}{fix}",
                            f.name.name,
                            self.describe(&v)
                        ),
                    )));
                }
            };
            if *self.ty(got) != want {
                return Err(in_call(Diagnostic::new(
                    vspan,
                    format!(
                        "`{}` returns {} but its signature says {}{}",
                        f.name.name,
                        self.ty(got),
                        says(ret, &want),
                        self.one_axis(got, &want)
                    ),
                )));
            }
            out.push(Val::Tensor(got));
        }
        Ok(match out.len() {
            1 => out.remove(0),
            _ => Val::Many(out),
        })
    }

    /// Checks the arguments of a call of `f` and binds its parameters.
    /// Returns the leading dims that each `..` pack stands for.
    fn match_params(
        &mut self,
        f: &FnDecl,
        args: &[Option<(Val, Span)>],
        layer: Option<&str>,
    ) -> R<HashMap<String, Vec<usize>>> {
        let mut packs = HashMap::new();
        for (p, arg) in f.params.iter().zip(args) {
            let (v, vspan) = match (arg, &p.default) {
                (Some(a), _) => a.clone(),
                (None, Some(d)) => (Val::Num(self.num(d)?), d.span),
                (None, None) => unreachable!("`filled` checked the call"),
            };
            let v = self.match_param(f, p, v, vspan, &mut packs, layer)?;
            self.note(p.name.span, &v);
            self.bind(&p.name.name, v, Binding::Param);
        }
        Ok(packs)
    }

    /// Whether `t` is a param with one axis more than `dims`, which often
    /// holds the weights of all layers.
    fn all_layers(&self, t: NodeId, dims: &[Dim]) -> bool {
        !matches!(dims.first(), Some(Dim::Pack(_)))
            && self.ty(t).rank() == dims.len() + 1
            && matches!(self.g.node(t).op, Op::Param(_))
    }

    /// The two parameters of `f` whose arguments fit when they change
    /// places, if there is one such pair. Only for an error, as it leaves
    /// the parameters bound.
    fn swapped<'f>(
        &mut self,
        f: &'f FnDecl,
        args: Vec<Option<(Val, Span)>>,
    ) -> Option<(&'f str, &'f str)> {
        let mut found = None;
        for j in 1..args.len() {
            for i in 0..j {
                // A default has no place in the call.
                if args[i].is_none() || args[j].is_none() {
                    continue;
                }
                let mut args = args.clone();
                args.swap(i, j);
                self.locals.clear();
                if self.match_params(f, &args, None).is_ok() {
                    let pair = (&*f.params[i].name.name, &*f.params[j].name.name);
                    if found.replace(pair).is_some() {
                        return None;
                    }
                }
            }
        }
        found
    }

    /// Checks argument `v` against parameter `p`, binding the shape variables
    /// that first appear in `p`'s type. Returns the value to bind `p` to.
    fn match_param(
        &mut self,
        f: &FnDecl,
        p: &FnParam,
        v: Val,
        vspan: Span,
        packs: &mut HashMap<String, Vec<usize>>,
        layer: Option<&str>,
    ) -> R<Val> {
        let sig = format!("{}: {}", p.name.name, print::ty(&p.ty));
        let mismatch = |why: String| {
            Diagnostic::new(
                vspan,
                format!("argument `{}` of `{}` {why}", p.name.name, f.name.name),
            )
            .with_note(
                Some(p.ty.span),
                format!("parameter declared here as `{sig}`"),
            )
        };
        let (dtype, dims) = match &p.ty.kind {
            TypeKind::Named(m) => {
                return match v {
                    Val::Model(i, _) if self.cx.models[i].decl.name.name == m.name => Ok(v),
                    v => Err(mismatch(format!(
                        "must be a `{}` model, got {}",
                        m.name,
                        self.describe(&v)
                    ))),
                };
            }
            TypeKind::Int => {
                return match v {
                    Val::Num(Num::Int(_)) => Ok(v),
                    v => Err(mismatch(format!(
                        "must be a compile-time integer, got {}",
                        self.describe(&v)
                    ))),
                };
            }
            TypeKind::Tensor { dtype, dims } => (*dtype, dims),
        };
        let t = match v {
            Val::Num(n) if dims.is_empty() => self.constant(n, TensorType::scalar(dtype), vspan)?,
            Val::Tensor(t) => t,
            v => {
                return Err(mismatch(format!(
                    "must be a tensor, got {}",
                    self.describe(&v)
                )));
            }
        };
        let ty = self.ty(t).clone();
        if ty.dtype != dtype {
            let cast = match (ty.dtype, dtype.is_float()) {
                (DType::Bool, true) => format!(", write `as {dtype}` after it"),
                _ => String::new(),
            };
            return Err(mismatch(format!("must be {dtype}, got {ty}{cast}")));
        }
        let (pack, fixed) = match dims.first() {
            Some(Dim::Pack(n)) => (Some(n), &dims[1..]),
            _ => (None, &dims[..]),
        };
        let lead = match pack {
            Some(_) if ty.rank() < fixed.len() => {
                return Err(mismatch(format!(
                    "must have rank at least {}, got {ty}",
                    fixed.len()
                )));
            }
            None if ty.rank() != fixed.len() => {
                // One param often holds the weights of all layers.
                let hint = match layer {
                    _ if !self.all_layers(t, dims) => String::new(),
                    Some(l) => format!(", write `{}[{l}]` for one layer", self.cx.text(vspan)),
                    None => LAYER.into(),
                };
                return Err(mismatch(format!(
                    "must have rank {}, got {ty}{hint}",
                    fixed.len()
                )));
            }
            _ => ty.rank() - fixed.len(),
        };
        if let Some(n) = pack {
            let prefix = ty.shape[..lead].to_vec();
            match packs.get(&n.name) {
                Some(b) if *b != prefix => {
                    return Err(mismatch(format!(
                        "has leading dims {prefix:?} in {ty}, but `..{}` is {b:?}",
                        n.name
                    )));
                }
                _ => {
                    packs.insert(n.name.clone(), prefix);
                }
            }
        }
        for (k, d) in fixed.iter().enumerate() {
            let Dim::Expr(e) = d else {
                unreachable!("packs are leading")
            };
            let actual = ty.shape[lead + k];
            if let ExprKind::Name(var) = &e.kind
                && f.generics.iter().any(|g| g.name.name == *var)
                && self.local(var).is_none()
            {
                self.bind(var, Val::Num(Num::Int(actual as i64)), Binding::Shape);
                continue;
            }
            let want = self.int(e)?;
            if want != actual as i64 {
                let text = self.cx.text(e.span);
                let is = if text == want.to_string() {
                    String::new()
                } else {
                    format!(" = {want}")
                };
                return Err(mismatch(format!(
                    "is {ty}: axis {} is {}, but `{text}`{is}",
                    lead + k,
                    self.size(t, lead + k)
                )));
            }
        }
        Ok(Val::Tensor(t))
    }

    /// Shape variables and `int` parameters of a call, as `D = 4, l = 2`.
    fn describe_bindings(&self, f: &FnDecl, packs: &HashMap<String, Vec<usize>>) -> String {
        let number = |n: &str| match self.local(n) {
            Some(Val::Num(v)) => Some(format!("{n} = {v}")),
            _ => None,
        };
        let sizes = f
            .generics
            .iter()
            .filter_map(|g| match (&g.name.name, g.pack) {
                (n, true) => packs.get(n).map(|p| format!("..{n} = {p:?}")),
                (n, false) => number(n),
            });
        let ints = f.params.iter().filter(|p| p.ty.kind == TypeKind::Int);
        let ints = ints.filter_map(|p| number(&p.name.name));
        sizes.chain(ints).collect::<Vec<_>>().join(", ")
    }

    /// Evaluates a tensor type whose dims may use bound shape variables.
    pub fn eval_type(
        &mut self,
        t: &TypeExpr,
        packs: &HashMap<String, Vec<usize>>,
    ) -> R<TensorType> {
        let TypeKind::Tensor { dtype, dims } = &t.kind else {
            return err(t.span, "expected a tensor type");
        };
        let mut shape = Vec::new();
        for d in dims {
            match d {
                Dim::Pack(n) => match packs.get(&n.name) {
                    Some(p) => shape.extend(p),
                    None => return err(n.span, format!("`..{}` is not bound", n.name)),
                },
                Dim::Expr(e) => shape.push(self.dim(e)?),
            }
        }
        let ty = TensorType::new(*dtype, shape);
        ty.check_size().map_err(|e| Diagnostic::new(t.span, e))?;
        Ok(ty)
    }

    // ---- Statements ----

    /// Lowers statements in a new scope. Returns the value of a `return`.
    pub fn block(&mut self, stmts: &[Stmt]) -> R<Option<(Val, Span)>> {
        let mark = self.locals.len();
        if let Some(s) = stmts.first() {
            self.deeper(s.span)?;
        }
        let r = self.stmts(stmts);
        self.depth -= usize::from(!stmts.is_empty());
        self.locals.truncate(mark);
        r
    }

    /// Lowers statements in the current scope, so their bindings stay
    /// visible afterwards.
    pub fn stmts(&mut self, stmts: &[Stmt]) -> R<Option<(Val, Span)>> {
        for s in stmts {
            match &s.kind {
                StmtKind::Let {
                    name,
                    more,
                    mutable,
                    ty,
                    value,
                } => {
                    let mut v = self.expr(value)?;
                    if let Some(ty) = ty {
                        v = self.annotated(name, ty, v, value.span)?;
                    }
                    let vals = match v {
                        Val::Many(vs) if vs.len() == more.len() + 1 => vs,
                        v if more.is_empty() && !matches!(v, Val::Many(_)) => vec![v],
                        v => {
                            let msg = match &v {
                                Val::Many(vs) => format!(
                                    "this gives {0} values, name {0} as in `let {1} = ...;`",
                                    vs.len(),
                                    names(vs.len())
                                ),
                                _ => "this gives one value, name one, as in `let a = ...;`".into(),
                            };
                            return err(value.span, msg);
                        }
                    };
                    let kind = if *mutable { Binding::Var } else { Binding::Let };
                    for (i, b) in more.iter().enumerate() {
                        let before = std::iter::once(name).chain(&more[..i]);
                        if before.into_iter().any(|a| a.name == b.name) {
                            let msg = format!(
                                "`{}` is named twice, give each value its own name",
                                b.name
                            );
                            return err(b.span, msg);
                        }
                    }
                    for (name, v) in std::iter::once(name).chain(more).zip(vals) {
                        self.note(name.span, &v);
                        self.bind(&name.name, v, kind);
                    }
                }
                StmtKind::Assign { name, value } => {
                    let v = self.expr(value)?;
                    if let Val::Many(vs) = &v {
                        let msg = format!(
                            "this gives {} values, name each with `let {} = ...;` first",
                            vs.len(),
                            names(vs.len())
                        );
                        return err(value.span, msg);
                    }
                    self.assign(name, v, value.span)?;
                }
                StmtKind::Return(es) => {
                    let mut vs = Vec::new();
                    for e in es {
                        match self.expr(e)? {
                            // A call that gives several values passes them on.
                            v @ Val::Many(_) if es.len() == 1 => vs.push(v),
                            Val::Many(_) => {
                                let msg =
                                    "this gives more than one value, name each with `let` first";
                                return err(e.span, msg);
                            }
                            v => vs.push(v),
                        }
                    }
                    let span = es[0].span.to(es[es.len() - 1].span);
                    let v = match vs.len() {
                        1 => vs.remove(0),
                        _ => Val::Many(vs),
                    };
                    return Ok(Some((v, span)));
                }
                StmtKind::For { var, lo, hi, body } => {
                    let (a, b) = (self.int(lo)?, self.int(hi)?);
                    for i in a..b {
                        self.burn(var.span)?;
                        self.round(var.span)?;
                        self.note(var.span, &Val::Num(Num::Int(i)));
                        let outer = self.layer;
                        // An outermost iteration is a layer, numbered by its
                        // index where it can be. A later loop, or one that
                        // starts below 0, continues after the numbers used,
                        // so unrelated loops never share a layer.
                        if outer.is_none() {
                            let l = u16::try_from(i)
                                .ok()
                                .filter(|&l| l >= self.next_layer)
                                .unwrap_or(self.next_layer);
                            self.layer = Some(l);
                            self.next_layer = l.saturating_add(1);
                        }
                        self.scope.push(format!("{}{i}", var.name));
                        self.bind(&var.name, Val::Num(Num::Int(i)), Binding::Loop);
                        let r = self.block(&body.stmts);
                        self.locals.pop();
                        self.scope.pop();
                        self.layer = outer;
                        r?;
                    }
                }
                StmtKind::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    let holds = self.condition(cond, "if")?;
                    self.choices.push((cond.span.lo, holds));
                    let chosen = match holds {
                        true => Some(then),
                        false => otherwise.as_ref(),
                    };
                    if let Some(b) = chosen {
                        self.block(&b.stmts)?;
                    }
                }
            }
        }
        Ok(None)
    }

    /// Checks `let name: ty = v`.
    fn annotated(&mut self, name: &Ident, ty: &TypeExpr, v: Val, vspan: Span) -> R<Val> {
        let packs = self.packs.clone();
        let want = self.eval_type(ty, &packs)?;
        let got = match v {
            Val::Num(n) if want.rank() == 0 => self.constant(n, want.clone(), vspan)?,
            Val::Tensor(t) => t,
            v => {
                return err(
                    vspan,
                    format!("`{}` is {}, expected {want}", name.name, self.describe(&v)),
                );
            }
        };
        if *self.ty(got) != want {
            return err(
                vspan,
                format!(
                    "`{}` is {} but its annotation says {}",
                    name.name,
                    self.ty(got),
                    says(ty, &want)
                ),
            );
        }
        Ok(Val::Tensor(got))
    }

    fn assign(&mut self, name: &Ident, v: Val, vspan: Span) -> R<()> {
        let Some(i) = self.locals.iter().rposition(|l| l.name == name.name) else {
            if self.cx.consts.contains_key(name.name.as_str()) {
                return err(
                    name.span,
                    format!("cannot assign to constant `{}`", name.name),
                );
            }
            return err(name.span, format!("unknown name `{}`", name.name));
        };
        let order = "`step` takes the param, its gradient and the step number, in that order";
        let why = match self.locals[i].kind {
            Binding::Var | Binding::Weight => None,
            Binding::Let => Some("it is declared with `let`, use `var` to make it mutable".into()),
            Binding::Param => {
                Some("it is a function parameter, copy it with `var` to change it".into())
            }
            Binding::Loop => Some("it is the loop variable".into()),
            Binding::Shape => Some("it is a shape variable".into()),
            Binding::Gradient => Some(format!("it is the gradient. {order}")),
            Binding::StepNumber => Some(format!("it is the step number. {order}")),
            Binding::Hyper => Some("it is a hyperparameter of the optimizer".into()),
            Binding::Train => Some("the train block provides it".into()),
        };
        if let Some(why) = why {
            return err(
                name.span,
                format!("cannot assign to `{}`: {why}", name.name),
            );
        }
        let old = self.locals[i].val.clone();
        let v = match (&old, v) {
            (Val::Tensor(old), Val::Num(n)) => {
                Val::Tensor(self.constant(n, self.ty(*old).clone(), vspan)?)
            }
            (Val::Tensor(old), Val::Tensor(new)) if self.ty(*old) != self.ty(new) => {
                // Whether the `var` is from before the loop that assigns it.
                let turns = (self.locals.iter())
                    .rposition(|l| l.kind == Binding::Loop)
                    .is_some_and(|k| k > i);
                let fix = match (self.locals[i].kind, turns) {
                    (Binding::Weight, _) => "the param and its states keep the param's type, \
                                             give a value of another type a new name with `let`"
                        .to_string(),
                    (_, true) => "a `var` from before a loop keeps its type in the loop, write \
                                  the steps out with a `let` for each new type"
                        .to_string(),
                    _ => format!(
                        "write `let {} = ...;` for a value of the new type",
                        name.name
                    ),
                };
                return err(
                    vspan,
                    format!(
                        "assignment changes the type of `{}` from {} to {}, {fix}",
                        name.name,
                        self.ty(*old),
                        self.ty(new)
                    ),
                );
            }
            (_, v) => v,
        };
        self.locals[i].val = v;
        Ok(())
    }
}

/// `a op b` for a comparison `op`. Integers compare exactly and an integer
/// equals the float of the same value, as in Python.
fn compare(op: BinOp, a: Num, b: Num) -> bool {
    let order = match (a, b) {
        (Num::Int(x), Num::Int(y)) => Some(x.cmp(&y)),
        (Num::Int(x), Num::Float(y)) => exact(x, y),
        (Num::Float(x), Num::Int(y)) => exact(y, x).map(|o| o.reverse()),
        (Num::Float(x), Num::Float(y)) => x.partial_cmp(&y),
    };
    use std::cmp::Ordering::*;
    match (op, order) {
        (BinOp::Ne, o) => o != Some(Equal),
        (_, None) => false,
        (BinOp::Eq, Some(o)) => o == Equal,
        (BinOp::Lt, Some(o)) => o == Less,
        (BinOp::Le, Some(o)) => o != Greater,
        (BinOp::Gt, Some(o)) => o == Greater,
        (BinOp::Ge, Some(o)) => o != Less,
        _ => unreachable!("not a comparison"),
    }
}

/// How integer `i` compares with float `f`, exactly as in Python, also
/// where `i` has no float of its own.
fn exact(i: i64, f: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering::*;
    if f.is_nan() {
        return None;
    }
    // Every float at or beyond 2^63 is beyond every `i64`.
    if f >= -(i64::MIN as f64) {
        return Some(Less);
    }
    if f < i64::MIN as f64 {
        return Some(Greater);
    }
    let down = f.floor() as i64;
    Some(match i.cmp(&down) {
        Equal if f > f.floor() => Less,
        o => o,
    })
}

/// How many arguments a call of `f` must give: those without a default.
fn least(f: &FnDecl) -> usize {
    f.params.iter().take_while(|p| p.default.is_none()).count()
}

/// The error for a call of `f` with `got` arguments.
pub(crate) fn wrong_count(f: &FnDecl, got: usize) -> String {
    let (name, min, max) = (&f.name.name, least(f), f.params.len());
    let write = signature(f);
    if min == max {
        let s = if max == 1 { "" } else { "s" };
        format!("`{name}` takes {max} argument{s}, got {got}, write `{write}`")
    } else {
        format!("`{name}` takes {min} to {max} arguments, got {got}, write `{write}`")
    }
}

/// The error for `name`, which `model` does not have.
pub(crate) fn no_param(model: &ModelDecl, name: &Ident) -> Diagnostic {
    let params = model.params.iter().map(|p| p.name.name.as_str());
    let hint = did_you_mean(&name.name, params);
    let (model, param) = (&model.name.name, &name.name);
    let msg = format!("model `{model}` has no param `{param}`{hint}");
    Diagnostic::new(name.span, msg)
}

/// A call of `f` with the names of its parameters: `linear(x, w)`.
pub(crate) fn signature(f: &FnDecl) -> String {
    let params: Vec<&str> = f.params.iter().map(|p| p.name.name.as_str()).collect();
    format!("{}({})", f.name.name, params.join(", "))
}

/// The argument that fills each parameter of `f`. A method call puts the
/// receiver first as a positional argument. Positional arguments come first
/// and each parameter is filled once. `None` is for a parameter that has its
/// default.
pub(crate) fn filled(
    f: &FnDecl,
    args: &[(Option<&Ident>, Span)],
    call: Span,
) -> Result<Vec<Option<usize>>, Diagnostic> {
    let n = f.params.len();
    let mut slot: Vec<Option<usize>> = vec![None; n];
    let mut next = 0;
    let mut named = false;
    for (i, (name, span)) in args.iter().enumerate() {
        match name {
            None => {
                if named {
                    let msg = format!(
                        "a positional argument comes after a named one in this call to `{}`",
                        f.name.name
                    );
                    return Err(Diagnostic::new(*span, msg));
                }
                if next >= n {
                    return Err(Diagnostic::new(call, wrong_count(f, args.len())));
                }
                slot[next] = Some(i);
                next += 1;
            }
            Some(id) => {
                named = true;
                let Some(k) = f.params.iter().position(|p| p.name.name == id.name) else {
                    let names = f.params.iter().map(|p| p.name.name.as_str());
                    let hint = did_you_mean(&id.name, names);
                    let msg = format!(
                        "`{}` has no argument named `{}`{hint}",
                        f.name.name, id.name
                    );
                    return Err(Diagnostic::new(id.span, msg));
                };
                if slot[k].is_some() {
                    let msg = format!(
                        "`{}` is given twice in this call to `{}`",
                        id.name, f.name.name
                    );
                    return Err(Diagnostic::new(id.span, msg));
                }
                slot[k] = Some(i);
            }
        }
    }
    let missing = |(s, p): (&Option<usize>, &FnParam)| s.is_none() && p.default.is_none();
    if let Some(k) = slot.iter().zip(&f.params).position(missing) {
        if !named {
            return Err(Diagnostic::new(call, wrong_count(f, args.len())));
        }
        let write = signature(f);
        let msg = format!(
            "`{}` is missing argument `{}`, write `{write}`",
            f.name.name, f.params[k].name.name
        );
        return Err(Diagnostic::new(call, msg));
    }
    Ok(slot)
}

/// The source of operand `e` of `@` with a `.T` more, or without the one it
/// has.
fn flipped(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Field(x, f) if f.name == "T" => print::expr(x),
        _ => print::expr(&Expr {
            kind: ExprKind::Field(
                Box::new(e.clone()),
                Ident {
                    name: "T".into(),
                    span: e.span,
                },
            ),
            span: e.span,
        }),
    }
}

/// A type as written, followed by its value when that reads differently:
/// `f32[B, T] = f32[2,3]`, but just `f32[4]`.
fn says(t: &TypeExpr, want: &TensorType) -> String {
    let written = print::ty(t);
    if written.replace(' ', "") == want.to_string() {
        written
    } else {
        format!("{written} = {want}")
    }
}

/// NumPy broadcasting of two shapes, aligned from the right. On failure
/// returns the result axis and the two dims that conflict.
pub(crate) fn broadcast_shapes(
    a: &[usize],
    b: &[usize],
) -> Result<Vec<usize>, (usize, usize, usize)> {
    let r = a.len().max(b.len());
    let get = |s: &[usize], k: usize| (k + s.len()).checked_sub(r).map_or(1, |i| s[i]);
    (0..r)
        .map(|k| match (get(a, k), get(b, k)) {
            (p, q) if p == q || q == 1 => Ok(p),
            (1, q) => Ok(q),
            (p, q) => Err((k, p, q)),
        })
        .collect()
}

/// The error for the string `s` where a value belongs.
fn no_string(s: &str) -> String {
    match s.parse::<f64>() {
        Ok(_) => format!("a number has no quotes, write `{s}`"),
        Err(_) => "a string is not a value, it only names a file in `train`, as in \
                   `tokens(\"file\", B, T)`"
            .into(),
    }
}

/// Names for `n` values in a message, as in `a, b, c`.
fn names(n: usize) -> String {
    let names = (0..n).map(|i| match i < 26 {
        true => char::from(b'a' + i as u8).to_string(),
        false => format!("v{i}"),
    });
    names.collect::<Vec<_>>().join(", ")
}
