//! Whole-program checks and the driver behind [`crate::compile`].
//!
//! Before lowering, every item is checked without shapes: duplicate
//! definitions, unknown names and functions, the placement of `return`,
//! and the rules for shape variables in signatures. These checks cover
//! generic functions that no call instantiates. Shape and dtype checks then
//! happen while lowering: every non-generic function is lowered on its own,
//! every optimizer once and the `train` block builds the forward graph.

use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use crate::idiom;
use crate::lower::{Ctx, Lowerer, Model, Val, Value, Watch, Which};
use crate::near::did_you_mean;
use crate::num::{MATH, Num, math_fn};
use crate::train::{self, Module};
use frugl_ir::{Graph, Init, Phase, TensorType};
use std::collections::{HashMap, HashSet};
use std::ptr;

/// Builtin functions. User items may not reuse these names.
const BUILTINS: [(&str, &str); 29] = [
    ("sum", "sum(x, -1)"),
    ("mean", "mean(x, -1)"),
    ("max", "max(x, 0.0)"),
    ("min", "min(x, 0.0)"),
    ("softmax", "softmax(x)"),
    ("causal_mask", "causal_mask(scores)"),
    ("dropout", "dropout(x, 0.1)"),
    ("rand", "rand(B, T)"),
    ("randn", "randn(B, T)"),
    ("stop_gradient", "stop_gradient(x)"),
    ("cross_entropy", "cross_entropy(logits, targets)"),
    ("where", "where(x > 0.0, a, b)"),
    ("floor", "floor(a / b)"),
    ("reshape", "reshape(x, B, T, C)"),
    ("permute", "permute(x, 0, 2, 1)"),
    ("concat", "concat(a, b, axis = 1)"),
    ("stack", "stack(a, b, axis = 0)"),
    ("shift", "shift(x, 1, axis = 1)"),
    ("decay_mul", "decay_mul(a, b, x, g)"),
    ("decay_solve", "decay_solve(a, b, x, g)"),
    ("conv2d", "conv2d(x, w, b)"),
    ("max_pool2d", "max_pool2d(x, 2)"),
    ("avg_pool2d", "avg_pool2d(x, 2)"),
    ("arange", "arange(n)"),
    ("normal", "normal(0.02)"),
    ("uniform", "uniform(0.1)"),
    ("zeros", "zeros(B, T)"),
    ("ones", "ones(B, T)"),
    ("topk", "topk(x, k).values"),
];

fn is_builtin(name: &str) -> bool {
    BUILTINS.iter().any(|b| b.0 == name) || math_fn(name).is_some() || name == "tokens"
}

/// A function of a program, compiled on its own.
#[derive(Clone, Debug)]
pub struct Function {
    /// The params of the models it takes, its tensor parameters as inputs
    /// of their names and its result as an output of its own name.
    pub graph: Graph,
    /// The params that name their tensor in a model file, as
    /// [`crate::Train::tensors`].
    pub tensors: Vec<(String, String)>,
}

/// Compiles a parsed program.
pub fn compile(src: &str, prog: &Program) -> Result<Module, Vec<Diagnostic>> {
    checked(src, prog).map(|(_, module)| module)
}

/// Compiles function `name` of a parsed program, which must have no shape
/// variables and no `int` parameters.
pub fn compile_fn(src: &str, prog: &Program, name: &str) -> Result<Function, Vec<Diagnostic>> {
    let (cx, _) = checked(src, prog)?;
    let Some(f) = cx.fns.get(name) else {
        let msg = format!("the program has no function `{name}`");
        return Err(vec![Diagnostic::new(Span::default(), msg)]);
    };
    if !is_whole(f) {
        let msg = format!("`{name}` has no shapes of its own, only those of a call");
        return Err(vec![Diagnostic::new(f.name.span, msg)]);
    }
    let graph = lower_fn(&cx, f)
        .and_then(|g| train::valid(g, f.name.span))
        .map_err(|d| vec![d])?;
    if graph.outputs.is_empty() {
        let msg = format!("`{name}` does not return a tensor");
        return Err(vec![Diagnostic::new(f.name.span, msg)]);
    }
    let tensors = (f.params.iter())
        .filter_map(|p| match &p.ty.kind {
            TypeKind::Named(m) => cx.models.iter().find(|x| x.decl.name.name == m.name),
            _ => None,
        })
        .flat_map(|m| train::named_tensors(m.decl))
        .collect();
    Ok(Function { graph, tensors })
}

/// Checks a parsed program and compiles its `train` block, if it has one.
fn checked<'a>(src: &'a str, prog: &'a Program) -> Result<(Ctx<'a>, Module), Vec<Diagnostic>> {
    match lowered(src, prog, None) {
        (cx, Ok(module)) => Ok((cx, module)),
        (_, Err(errs)) => Err(errs),
    }
}

/// What an editor shows of a program that is still being typed.
pub struct Analysis {
    /// What parses of the program, with the [`crate::PARTS`] that it uses.
    pub program: Program,
    pub errors: Vec<Diagnostic>,
    pub warnings: Vec<Diagnostic>,
    values: HashMap<Span, Vec<Value>>,
}

impl Analysis {
    /// The values of the expression or the name at `span`: one for each
    /// type that it has in the calls of its function. Empty if no call
    /// reaches it or an error comes first.
    pub fn values(&self, span: Span) -> &[Value] {
        self.values.get(&span).map_or(&[], Vec::as_slice)
    }

    /// The smallest expression or name around byte `at` that has a value.
    pub fn around(&self, at: usize) -> Option<Span> {
        let at = at as u32;
        let around = self.values.keys().filter(|s| s.lo <= at && at <= s.hi);
        around.min_by_key(|s| (s.hi - s.lo, s.lo)).copied()
    }
}

/// Checks a program that has the errors `syntax` in its text and lowers as
/// much of it as has a shape.
pub fn analyze(src: &str, program: Program, syntax: Vec<Diagnostic>) -> Analysis {
    let (cx, result) = lowered(src, &program, Some(Watch::default()));
    let values = cx.watch.map(|w| w.values.into_inner()).unwrap_or_default();
    let (errors, warnings) = match result {
        // The rest of the errors can come from the lines left out.
        _ if !syntax.is_empty() => (syntax, Vec::new()),
        Ok(m) => (Vec::new(), m.warnings),
        Err(errs) => (errs, Vec::new()),
    };
    Analysis {
        program,
        errors,
        warnings,
        values,
    }
}

/// Checks and lowers a parsed program. With `watch` it goes on after errors,
/// to note the values that they leave.
fn lowered<'a>(
    src: &'a str,
    prog: &'a Program,
    watch: Option<Watch>,
) -> (Ctx<'a>, Result<Module, Vec<Diagnostic>>) {
    let mut errs = Vec::new();
    let (mut cx, failed) = tables(src, prog, watch, &mut errs);
    let watched = cx.watch.is_some();
    let failed = failed.map(|d| errs.push(d)).is_some();
    if failed && !watched {
        return (cx, Err(errs));
    }
    let found = errs.len();
    // The items with an error that lowering does not expect.
    let mut unsound = Vec::new();
    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                if !check_fn(&cx, f, "fn", &mut errs) {
                    unsound.push(&f.name.name);
                }
            }
            Item::Optimizer(o) => {
                let before = errs.len();
                check_optimizer(&cx, o, &mut errs);
                if errs.len() > before {
                    unsound.push(&o.name.name);
                }
            }
            Item::Train(t) => {
                let mut names = ["model", "batch"].map(String::from).to_vec();
                let model = trained(&cx, t);
                let mut models: Vec<_> = model.map(|m| (0, m)).into_iter().collect();
                for c in &t.clauses {
                    if let ClauseKind::State(k) = &c.kind {
                        if k.ty.is_none() {
                            models.extend(model.map(|m| (names.len(), m)));
                        }
                        names.push(k.name.name.clone());
                    }
                }
                if let Err(d) = crate::train::placed(t) {
                    errs.push(d);
                    continue;
                }
                for (_, clauses) in t.updates() {
                    let mut r = Resolver::new(&cx, names.clone(), Vec::new());
                    r.models = models.clone();
                    r.loss = Some(t.columns().map(|(n, _)| n.name.as_str()).collect());
                    r.train(&clauses, &mut errs);
                }
            }
            _ => {}
        }
    }
    let trains: Vec<&TrainDecl> = prog
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Train(t) => Some(t),
            _ => None,
        })
        .collect();
    if let Some(t) = trains.get(1) {
        errs.push(Diagnostic::new(
            t.name.span,
            "only one `train` block is supported",
        ));
    }
    if failed {
        // These come from the constant or the model that is missing.
        errs.truncate(found);
    }
    let checked = errs.len();
    if checked > 0 && !watched {
        return (cx, Err(errs));
    }
    for name in unsound {
        cx.fns.remove(name.as_str());
        cx.opts.remove(name.as_str());
    }
    let cx = cx;

    // Lowering: standalone functions and optimizers first, for errors in
    // code the train block does not reach.
    let push = |errs: &mut Vec<Diagnostic>, d: Diagnostic| {
        if !errs
            .iter()
            .any(|e| e.span == d.span && e.message == d.message)
        {
            errs.push(d);
        }
    };
    for item in &prog.items {
        let r = cx.part(|| match item {
            // One that is defined twice has an error and is there once.
            Item::Fn(f) if !cx.fns.get(&*f.name.name).is_some_and(|g| ptr::eq(*g, f)) => Ok(()),
            Item::Optimizer(o) if !cx.opts.contains_key(&*o.name.name) => Ok(()),
            Item::Fn(f) if is_whole(f) => lower_fn(&cx, f).map(|_| ()),
            // A step with a typed param is lowered at the types of the
            // params it updates, as a generic function is at each call.
            Item::Optimizer(o) if o.param_ty.is_none() => {
                train::lower_step(&cx, o, None, None, &train::How::default()).map(|_| ())
            }
            _ => Ok(()),
        });
        if let Some(Err(d)) = r {
            push(&mut errs, d);
        }
    }
    let mut module = Module::default();
    if let Some(t) = trains.first() {
        match cx.part(|| train::lower_train(&cx, t)) {
            Some(Ok(m)) => module = m,
            Some(Err(d)) => push(&mut errs, d),
            None => {}
        }
    }
    if checked > 0 {
        // Lowering finds the same mistakes again, in other words.
        errs.truncate(checked);
    }
    match errs.is_empty() {
        true => (cx, Ok(module)),
        false => (cx, Err(errs)),
    }
}

/// The model that `t` trains.
fn trained<'a>(cx: &Ctx<'a>, t: &TrainDecl) -> Option<&'a ModelDecl> {
    let name = &t.model()?.name;
    let model = cx.models.iter().find(|m| m.decl.name.name == *name)?;
    Some(model.decl)
}

/// Whether the signature of `f` gives every shape, so that it can be
/// lowered without a call.
pub(crate) fn is_whole(f: &FnDecl) -> bool {
    f.generics.is_empty() && !f.params.iter().any(is_int)
}

/// Lowers a function that [`is_whole`] on its own, with its tensor
/// parameters as graph inputs and its result as an output of its name.
fn lower_fn(cx: &Ctx, f: &FnDecl) -> Result<Graph, Diagnostic> {
    let mut lw = Lowerer::new(cx, "fwd", Phase::Forward);
    let model = |p: &FnParam| match &p.ty.kind {
        TypeKind::Named(m) => cx.models.iter().position(|x| x.decl.name.name == m.name),
        _ => None,
    };
    for i in f.params.iter().filter_map(model) {
        lw.declare_model(i)?;
    }
    let mut args = Vec::new();
    for p in &f.params {
        let v = match &p.ty.kind {
            TypeKind::Named(_) => Val::Model(model(p).unwrap(), Which::Now),
            TypeKind::Tensor { .. } => {
                let ty = lw.eval_type(&p.ty, &HashMap::new())?;
                // `m.w` and an argument `w` are not the same.
                let mut name = p.name.name.clone();
                while lw.g.lookup(&name).is_some() {
                    name.push('_');
                }
                let n = lw.input(&name, ty, p.name.span)?;
                lw.write_type(n, &p.ty);
                Val::Tensor(n)
            }
            TypeKind::Int => unreachable!("checked per call"),
        };
        args.push((v, p.name.span));
    }
    if let Val::Tensor(out) = lw.lower_fn(f, args)? {
        lw.g.add_output(&f.name.name, out);
    }
    Ok(lw.g)
}

fn is_int(p: &FnParam) -> bool {
    p.ty.kind == TypeKind::Int
}

/// The names of the tensors that `from`, the tensor name of a param of
/// shape `shape`, stands for, in the order of the param's values, and the
/// shape of each. Each `{}` is the index of one of the param's first axes,
/// in order. A list in the braces, such as `{0..3,4..7}`, gives the index
/// in the name for each index of the axis.
pub fn tensor_names(from: &str, shape: &[usize]) -> Result<(Vec<String>, Vec<usize>), String> {
    let (parts, rest) = name_parts(from, shape)?;
    let mut names = vec![String::new()];
    let n = parts.len();
    for (part, runs) in parts {
        let indices: Vec<usize> = runs.into_iter().flatten().collect();
        names = (names.iter())
            .flat_map(|name| indices.iter().map(move |i| format!("{name}{part}{i}")))
            .collect();
    }
    for name in &mut names {
        name.push_str(rest);
    }
    Ok((names, shape[n..].to_vec()))
}

/// The indices in the name of a tensor along one axis.
type Runs = Vec<std::ops::Range<usize>>;

/// The text before each `{}` of a tensor name with the indices that it
/// stands for and the text after the last one.
type Parts<'n> = (Vec<(&'n str, Runs)>, &'n str);

/// The parts of the tensor name `from`. A size that is half typed can stand
/// for billions of names, which this does not write out.
fn name_parts<'n>(from: &'n str, shape: &[usize]) -> Result<Parts<'n>, String> {
    let bad = || {
        "a tensor name is not empty and has no brace but those of `{}` and of lists of indices, \
         such as `{0..3,4..7}`"
            .to_string()
    };
    let (n, rank) = (from.matches('{').count(), shape.len());
    if from.is_empty() || n != from.matches('}').count() {
        return Err(bad());
    }
    if n > rank {
        let axes = if rank == 1 { "axis" } else { "axes" };
        return Err(format!(
            "each `{{}}` is the index of one of the first axes and this param has {rank} {axes}"
        ));
    }
    let mut parts = Vec::new();
    let mut rest = from;
    for (axis, &d) in shape[..n].iter().enumerate() {
        let (part, after) = rest.split_once('{').ok_or_else(bad)?;
        let (list, after) = after.split_once('}').ok_or_else(bad)?;
        if part.contains('}') {
            return Err(bad());
        }
        let all = format!("0..{d}");
        let runs = indices(if list.is_empty() { &all } else { list }).ok_or_else(bad)?;
        let listed = runs.iter().fold(0, |n: usize, r| n.saturating_add(r.len()));
        if listed != d {
            return Err(format!(
                "`{{{list}}}` lists {listed} indices and axis {axis} of this param has {d}"
            ));
        }
        parts.push((part, runs));
        rest = after;
    }
    match rest.contains(['{', '}']) {
        true => Err(bad()),
        false => Ok((parts, rest)),
    }
}

/// The runs of indices of a list such as `0..3,5`, or `None` if it is not
/// one.
fn indices(list: &str) -> Option<Runs> {
    let run = |item: &str| match item.split_once("..") {
        Some((a, b)) => Some(a.parse().ok()?..b.parse().ok()?),
        None => item.parse().ok().map(|i: usize| i..i + 1),
    };
    list.split(',').map(run).collect()
}

/// Collects items, evaluates constants and model params. Returns the first
/// error of a constant or a model, which is then left out.
fn tables<'a>(
    src: &'a str,
    prog: &'a Program,
    watch: Option<Watch>,
    errs: &mut Vec<Diagnostic>,
) -> (Ctx<'a>, Option<Diagnostic>) {
    let mut seen: HashMap<&str, Span> = HashMap::new();
    let mut cx = Ctx {
        src,
        watch,
        ..Ctx::default()
    };
    for item in &prog.items {
        let id = item.name();
        // Nothing refers to a train block by name, so it may share one.
        if let Item::Train(_) = item {
            continue;
        }
        if let Some(first) = seen.insert(&id.name, id.span) {
            errs.push(
                Diagnostic::new(id.span, format!("`{}` is defined twice", id.name))
                    .with_note(Some(first), "first defined here"),
            );
        }
        if !matches!(item, Item::Model(_) | Item::Optimizer(_)) && is_builtin(&id.name) {
            errs.push(Diagnostic::new(
                id.span,
                format!(
                    "`{}` is the name of a builtin function, give this one another name",
                    id.name
                ),
            ));
        }
        match item {
            Item::Fn(f) => {
                cx.fns.insert(&f.name.name, f);
            }
            Item::Optimizer(o) => {
                cx.opts.insert(&o.name.name, o);
            }
            _ => {}
        }
    }
    let mut failed = None;
    for item in &prog.items {
        let Item::Const(c) = item else { continue };
        let value = || {
            in_order(prog, &cx, &c.value)?;
            let mut lw = Lowerer::new(&cx, "const", Phase::Forward);
            let v = lw.num(&c.value)?;
            lw.note(c.name.span, &Val::Num(v));
            Ok(v)
        };
        match cx.part(value) {
            Some(Ok(v)) => {
                cx.consts.insert(&c.name.name, v);
            }
            Some(Err(d)) => _ = failed.get_or_insert(d),
            None => {}
        }
    }
    for item in &prog.items {
        let Item::Model(m) = item else { continue };
        match cx.part(|| model(&cx, m)) {
            Some(Ok(params)) => cx.models.push(Model { decl: m, params }),
            Some(Err(d)) => _ = failed.get_or_insert(d),
            None => {}
        }
    }
    (cx, failed)
}

/// Evaluates the types and the initializers of the params of model `m`.
fn model(cx: &Ctx, m: &ModelDecl) -> Result<Vec<(TensorType, Init)>, Diagnostic> {
    let mut names = HashSet::new();
    let mut params = Vec::new();
    for p in &m.params {
        if !names.insert(&p.name.name) {
            return Err(Diagnostic::new(
                p.name.span,
                format!(
                    "model `{}` has two params named `{}`",
                    m.name.name, p.name.name
                ),
            ));
        }
        let mut lw = Lowerer::new(cx, "const", Phase::Forward);
        if let TypeKind::Tensor { dims, .. } = &p.ty.kind
            && let Some(Dim::Pack(n)) = dims.iter().find(|d| matches!(d, Dim::Pack(_)))
        {
            return Err(Diagnostic::new(
                n.span,
                "`..` packs are only allowed in function signatures",
            ));
        }
        let ty = lw.eval_type(&p.ty, &HashMap::new())?;
        if ty.dtype != frugl_ir::DType::F32 {
            return Err(Diagnostic::new(
                p.ty.span,
                format!("params must be f32, got {ty}"),
            ));
        }
        if cx.watch.is_some() {
            let n = lw.input(&p.name.name, ty.clone(), p.name.span)?;
            lw.write_type(n, &p.ty);
            lw.note(p.name.span, &Val::Tensor(n));
        }
        if let Some((from, span)) = &p.from {
            name_parts(from, &ty.shape).map_err(|e| Diagnostic::new(*span, e))?;
        }
        if let ExprKind::Call(f, args) = &p.init.kind
            && f.name == "normal"
        {
            args.iter().try_for_each(|a| resolved(cx, &a.value))?;
        }
        params.push((ty, init(&mut lw, &p.init)?));
    }
    Ok(params)
}

/// Checks that the constants that `e`, the value of a constant, reads are
/// defined above it.
fn in_order(prog: &Program, cx: &Ctx, e: &Expr) -> Result<(), Diagnostic> {
    let mut used = Vec::new();
    names_in(e, &mut used);
    for (name, span) in used {
        let later = |i: &&Item| matches!(i, Item::Const(c) if c.name.name == name && c.name.span.lo > span.hi);
        if !cx.consts.contains_key(name)
            && let Some(c) = prog.items.iter().find(later)
        {
            let msg = format!("`{name}` is defined below, move this line after it");
            return Err(Diagnostic::new(span, msg).with_note(Some(c.name().span), "defined here"));
        }
    }
    resolved(cx, e)
}

/// Checks that every name and function in `e`, which is outside of any
/// function, is defined.
fn resolved(cx: &Ctx, e: &Expr) -> Result<(), Diagnostic> {
    let mut errs = Vec::new();
    Resolver::new(cx, Vec::new(), Vec::new()).expr(e, &mut errs);
    errs.into_iter().next().map_or(Ok(()), Err)
}

/// Evaluates an initializer: `zeros`, `ones`, a number or `normal(std)`.
pub(crate) fn init(lw: &mut Lowerer, e: &Expr) -> Result<Init, Diagnostic> {
    match &e.kind {
        ExprKind::Name(n) if n == "zeros" => Ok(Init::Zeros),
        ExprKind::Name(n) if n == "ones" => Ok(Init::Fill(1.0)),
        ExprKind::Call(f, args)
            if f.name == "normal" && args.len() == 1 && args[0].name.is_none() =>
        {
            let std = lw.num(&args[0].value)?.to_f64();
            if !(std.is_finite() && std >= 0.0) {
                return Err(Diagnostic::new(
                    args[0].value.span,
                    format!("standard deviation must be finite and not negative, got {std}"),
                ));
            }
            Ok(Init::Normal { std })
        }
        ExprKind::Call(f, args)
            if f.name == "uniform" && args.len() == 1 && args[0].name.is_none() =>
        {
            let most = lw.num(&args[0].value)?.to_f64();
            if !(most.is_finite() && most >= 0.0) {
                let msg =
                    format!("`uniform(a)` draws from -a to a, so a is not negative, got {most}");
                return Err(Diagnostic::new(args[0].value.span, msg));
            }
            Ok(Init::Uniform { most })
        }
        ExprKind::Call(f, _) if matches!(f.name.as_str(), "zeros" | "ones") => {
            Err(Diagnostic::new(
                e.span,
                format!("write `{}` alone, the shape is already known", f.name),
            ))
        }
        ExprKind::Call(f, _) if f.name == "uniform" => Err(Diagnostic::new(
            e.span,
            "`uniform` takes the largest value alone, as in `uniform(0.1)` for values from -0.1 to 0.1",
        )),
        ExprKind::Call(f, _) if f.name == "normal" => Err(Diagnostic::new(
            e.span,
            "`normal` takes the standard deviation alone, as in `normal(0.02)`, the mean is 0",
        )),
        _ => {
            let hint = start_hint(e);
            match lw.num(e).map(|v| v.to_f64()) {
                Ok(0.0) => return Ok(Init::Zeros),
                Ok(v) if (v as f32).is_finite() => return Ok(Init::Fill(v)),
                Ok(v) => {
                    let msg = format!("a param starts at a number that f32 can hold, got {v:e}");
                    return Err(Diagnostic::new(e.span, msg));
                }
                // What is wrong inside a number, as in `log(1.0 / HAET)`.
                Err(d)
                    if hint.is_empty()
                        && (matches!(e.kind, ExprKind::Binary(..) | ExprKind::Neg(_))
                            || d.span.lo > e.span.lo) =>
                {
                    return Err(d);
                }
                Err(_) => {}
            }
            let msg = format!(
                "expected an initializer: `zeros`, `ones`, a number, `normal(std)` or `uniform(a)`{hint}"
            );
            let d = Diagnostic::new(e.span, msg);
            Err(match idiom::written(&hint) {
                Some(text) if hint.starts_with(", write") => d.with_fix(e.span, text),
                _ => d,
            })
        }
    }
}

/// What to write for the initializer `e` of another framework.
fn start_hint(e: &Expr) -> String {
    let (name, value, std) = match &e.kind {
        ExprKind::Name(n) => (n.as_str(), None, None),
        // `full(shape, c)` ends with the value. The deviation is the one named
        // `std` or a lone float, as other numbers are a shape or a mean. With a
        // mean that is not 0 there is no `normal(std)` to write.
        ExprKind::Call(f, a) | ExprKind::Method(_, f, a) => {
            let named_std = |a: &&Arg| a.name.as_ref().is_some_and(|n| n.name == "std");
            let zero = |a: &Arg| match &a.value.kind {
                ExprKind::Int(v) => *v == 0,
                ExprKind::Float(v) => *v == 0.0,
                ExprKind::Neg(_) => false,
                _ => a.name.is_none(),
            };
            let std = match &a[..] {
                [a @ Arg { name: None, .. }] if matches!(a.value.kind, ExprKind::Float(_)) => {
                    Some(a)
                }
                _ => (a.iter().find(named_std))
                    .filter(|_| a.iter().all(|a| named_std(&a) || zero(a))),
            }
            .map(|a| &a.value);
            (f.name.as_str(), a.last().map(|a| &a.value), std)
        }
        _ => return String::new(),
    };
    let number = |v: Option<&Expr>| {
        v.and_then(|v| match &v.kind {
            ExprKind::Int(v) => Some(*v as f64),
            ExprKind::Float(v) => Some(*v),
            _ => None,
        })
    };
    match name {
        "zeros_like" | "zeros_" | "zero" => ", write `zeros`".into(),
        "ones_like" | "ones_" | "one" => ", write `ones`".into(),
        "full" | "constant" | "constant_" | "fill" | "const" => match (number(value), value) {
            (Some(0.0), _) => ", write `zeros`".into(),
            (Some(1.0), _) => ", write `ones`".into(),
            (_, Some(v)) => format!(", write `{}`", crate::print::expr(v)),
            _ => String::new(),
        },
        "randn" | "gaussian" | "normal_" => match number(std) {
            Some(std) if std > 0.0 => format!(", write `normal({std:?})`"),
            _ => ", the random one is `normal(std)`, as in `normal(0.02)`".into(),
        },
        "trunc_normal" | "truncated_normal" => {
            ", the random one is `normal(std)`, as in `normal(0.02)`".into()
        }
        "uniform" | "uniform_" | "rand" => {
            ", write `uniform(0.1)` for values from -0.1 to 0.1".into()
        }
        _ => String::new(),
    }
}

/// Checks a function signature's shape variables and resolves its body.
///
/// Shape variables are bound left to right from the parameter types. The
/// first occurrence of a variable must be a whole dim, as in `[I]`. Later
/// occurrences, including inside expressions like `3*I`, are checked
/// against the bound value. A pack `..N` must be the first dim.
///
/// `kw` is how the signature starts, `fn` or, for an optimizer's step,
/// `step`.
///
/// Returns whether the signature has no error.
fn check_fn(cx: &Ctx, f: &FnDecl, kw: &str, errs: &mut Vec<Diagnostic>) -> bool {
    let before = errs.len();
    let generic = |n: &str| f.generics.iter().find(|g| g.name.name == n);
    let mut names = HashSet::new();
    let mut packs = Vec::new();
    for g in &f.generics {
        if !names.insert(&g.name.name) {
            errs.push(Diagnostic::new(
                g.name.span,
                format!("shape variable `{}` is declared twice", g.name.name),
            ));
        }
        if g.pack {
            packs.push(g.name.name.clone());
            if packs.len() == 2 {
                errs.push(Diagnostic::new(
                    g.name.span,
                    "a function may have only one `..` pack",
                ));
            }
        }
    }
    // Names in the signature that are neither shape variables nor
    // constants, for a hint that declares them all.
    let mut unknown: Vec<&str> = Vec::new();
    for ty in f.params.iter().map(|p| &p.ty).chain(&f.ret) {
        if let TypeKind::Tensor { dims, .. } = &ty.kind {
            for d in dims {
                let mut used = Vec::new();
                if let Dim::Expr(e) = d {
                    names_in(e, &mut used);
                }
                for (v, _) in used {
                    let int = f.params.iter().any(|p| is_int(p) && p.name.name == v);
                    if generic(v).is_none()
                        && !int
                        && !cx.consts.contains_key(v)
                        && !unknown.contains(&v)
                    {
                        unknown.push(v);
                    }
                }
            }
        }
    }
    let declare = {
        let all: Vec<String> = f
            .generics
            .iter()
            .map(|g| format!("{}{}", if g.pack { ".." } else { "" }, g.name.name))
            .chain(unknown.iter().map(|v| v.to_string()))
            .collect();
        match kw {
            "fn" => format!("fn {}[{}](...)", f.name.name, all.join(", ")),
            _ => format!("{kw}[{}](...)", all.join(", ")),
        }
    };
    let mut bound: HashSet<String> = HashSet::new();
    // Names already reported, so each gets one error.
    let mut reported: HashSet<String> = HashSet::new();
    let check_dims = |ty: &TypeExpr,
                      is_ret: bool,
                      bound: &mut HashSet<String>,
                      reported: &mut HashSet<String>,
                      errs: &mut Vec<Diagnostic>| {
        let dims = match &ty.kind {
            TypeKind::Tensor { dims, .. } => dims,
            TypeKind::Int => {
                if is_ret {
                    errs.push(Diagnostic::new(ty.span, "a function cannot return `int`"));
                }
                return;
            }
            TypeKind::Named(m) => {
                if is_ret || !cx.models.iter().any(|x| x.decl.name.name == m.name) {
                    errs.push(Diagnostic::new(m.span, unknown_type(cx, &m.name, is_ret)));
                }
                return;
            }
        };
        for (k, d) in dims.iter().enumerate() {
            match d {
                Dim::Pack(n) => {
                    match generic(&n.name) {
                        Some(g) if g.pack => {}
                        Some(_) => errs.push(Diagnostic::new(
                            n.span,
                            format!("`{0}` is not a pack, declare it as `..{0}`", n.name),
                        )),
                        None => errs.push(Diagnostic::new(
                            n.span,
                            format!("unknown shape pack `..{}`", n.name),
                        )),
                    }
                    if k != 0 {
                        errs.push(Diagnostic::new(n.span, "a `..` pack must be the first dim"));
                    }
                    if !is_ret {
                        bound.insert(n.name.clone());
                    }
                }
                Dim::Expr(e) => {
                    if let ExprKind::Name(v) = &e.kind
                        && generic(v).is_some_and(|g| !g.pack)
                        && !is_ret
                    {
                        bound.insert(v.clone());
                        continue;
                    }
                    let mut used = Vec::new();
                    names_in(e, &mut used);
                    for (v, sp) in used {
                        if reported.contains(v) {
                            continue;
                        }
                        match generic(v) {
                            Some(g) if g.pack => errs.push(Diagnostic::new(
                                sp,
                                format!("`{v}` is a pack, write `..{v}` as the first dim"),
                            )),
                            Some(_) if !bound.contains(v) => {
                                reported.insert(v.to_string());
                                errs.push(Diagnostic::new(
                                    sp,
                                    format!(
                                        "shape variable `{v}` must first appear alone, as in `[{v}]`, before it is used in `{}`",
                                        cx.text(e.span)
                                    ),
                                ));
                            }
                            Some(_) => {}
                            None if cx.consts.contains_key(v) || bound.contains(v) => {}
                            None if f.params.iter().any(|p| is_int(p) && p.name.name == v) => {
                                reported.insert(v.to_string());
                                errs.push(Diagnostic::new(
                                    sp,
                                    format!("`{v}` is used before it is declared, put the `{v}: int` parameter first"),
                                ))
                            }
                            None => {
                                reported.insert(v.to_string());
                                let consts = cx.consts.keys().copied();
                                let shapes = f.generics.iter().map(|g| g.name.name.as_str());
                                errs.push(Diagnostic::new(
                                    sp,
                                    match &did_you_mean(v, consts.chain(shapes))[..] {
                                        "" => format!(
                                            "unknown name `{v}`, declare shape variables in brackets: `{declare}`"
                                        ),
                                        near => format!("unknown name `{v}`{near}"),
                                    },
                                ));
                            }
                        }
                    }
                }
            }
        }
    };
    let mut params = HashSet::new();
    for p in &f.params {
        if !params.insert(&p.name.name) || generic(&p.name.name).is_some() {
            errs.push(Diagnostic::new(
                p.name.span,
                format!("`{}` is declared twice", p.name.name),
            ));
        }
        check_dims(&p.ty, false, &mut bound, &mut reported, errs);
        // An `int` parameter can size the parameters after it.
        if is_int(p) {
            bound.insert(p.name.name.clone());
        }
    }
    let mut had_default = false;
    for p in &f.params {
        match &p.default {
            Some(d) => {
                had_default = true;
                if let Some(Err(e)) = cx.part(|| default(cx, f, p, d)) {
                    errs.push(e);
                }
            }
            None if had_default => errs.push(Diagnostic::new(
                p.name.span,
                format!(
                    "`{}` has no default, but a parameter before it has one",
                    p.name.name
                ),
            )),
            None => {}
        }
    }
    for g in &f.generics {
        if !bound.contains(g.name.name.as_str()) && !reported.contains(&g.name.name) {
            errs.push(Diagnostic::new(
                g.name.span,
                format!(
                    "shape variable `{}` is not bound by any parameter",
                    g.name.name
                ),
            ));
        }
    }
    for r in &f.ret {
        check_dims(r, true, &mut bound, &mut reported, errs);
    }
    let sound = errs.len() == before;
    let mut scope: Vec<String> = f
        .generics
        .iter()
        .filter(|g| !g.pack)
        .map(|g| g.name.name.clone())
        .collect();
    let first = scope.len();
    scope.extend(f.params.iter().map(|p| p.name.name.clone()));
    let mut r = Resolver::new(cx, scope, packs);
    r.fixed
        .extend((0..first).map(|i| (i, "it is a shape variable")));
    let param = "it is a function parameter, copy it with `var` to change it";
    r.fixed
        .extend((first..first + f.params.len()).map(|i| (i, param)));
    for (i, p) in f.params.iter().enumerate() {
        if let TypeKind::Named(m) = &p.ty.kind
            && let Some(model) = cx.models.iter().find(|x| x.decl.name.name == m.name)
        {
            r.models.push((first + i, model.decl));
        }
    }
    r.block(&f.body.stmts, errs);
    match f.body.stmts.last() {
        Some(Stmt {
            kind: StmtKind::Return(values),
            span,
        }) => {
            let (n, want) = (values.len(), f.ret.len());
            // A call may give the values itself: lowering checks it.
            let given = n > 1 || want > 1 && !matches!(values[0].kind, ExprKind::Call(..));
            if n != want && given {
                let (name, s) = (&f.name.name, if n == 1 { "" } else { "s" });
                let tys = vec!["f32[B]"; n].join(", ");
                let msg = match want {
                    0 => format!("`{name}` returns {n} values, say their types, as in `-> {tys}`"),
                    _ => format!("`{name}` returns {n} value{s} but its signature says {want}"),
                };
                errs.push(Diagnostic::new(*span, msg));
            }
        }
        _ => errs.push(Diagnostic::new(
            f.name.span,
            format!("`{}` must end with `return`", f.name.name),
        )),
    }
    let body = &f.body.stmts;
    returns(&body[..body.len().saturating_sub(1)], false, errs);
    sound
}

/// Reports every `return` in `stmts`, including nested loop bodies and
/// the blocks of an `if`, which `in_if` says they are.
fn returns(stmts: &[Stmt], in_if: bool, errs: &mut Vec<Diagnostic>) {
    for s in stmts {
        match &s.kind {
            StmtKind::Return(_) => {
                let hint = match in_if {
                    true => ", assign a `var` in the `if` and return it at the end",
                    false => "",
                };
                errs.push(Diagnostic::new(
                    s.span,
                    format!("`return` is only allowed as the last statement of a function{hint}"),
                ))
            }
            StmtKind::For { body, .. } => returns(&body.stmts, in_if, errs),
            StmtKind::If {
                then, otherwise, ..
            } => {
                for b in std::iter::once(then).chain(otherwise) {
                    returns(&b.stmts, true, errs);
                }
            }
            _ => {}
        }
    }
}

/// Reports every `let` and `var` in the `step` of an optimizer that takes the
/// name of its param or of a state. The update of a param or a state is the
/// last value under its name, so the new value would be stored.
fn hidden(stmts: &[Stmt], kept: &[(&str, &Ident)], errs: &mut Vec<Diagnostic>) {
    for s in stmts {
        match &s.kind {
            StmtKind::Let { name, more, .. } => {
                for name in std::iter::once(name).chain(more) {
                    if let Some((what, _)) = kept.iter().find(|(_, k)| k.name == name.name) {
                        let n = &name.name;
                        errs.push(Diagnostic::new(
                            name.span,
                            format!(
                                "`{n}` is a {what}, write `{n} = ...` to change it or pick another name"
                            ),
                        ));
                    }
                }
            }
            StmtKind::For { body, .. } => hidden(&body.stmts, kept, errs),
            StmtKind::If {
                then, otherwise, ..
            } => {
                for b in std::iter::once(then).chain(otherwise) {
                    hidden(&b.stmts, kept, errs);
                }
            }
            _ => {}
        }
    }
}

fn check_optimizer(cx: &Ctx, o: &OptDecl, errs: &mut Vec<Diagnostic>) {
    let mut names = HashSet::new();
    let decls = o
        .params
        .iter()
        .map(|p| &p.name)
        .chain(o.states.iter().map(|s| &s.name))
        .chain(&o.step_params);
    for id in decls {
        if !names.insert(&id.name) {
            errs.push(Diagnostic::new(
                id.span,
                format!(
                    "`{}` is declared twice in optimizer `{}`",
                    id.name, o.name.name
                ),
            ));
        }
    }
    for p in &o.params {
        if !matches!(&p.ty.kind, TypeKind::Tensor { dtype: frugl_ir::DType::F32, dims } if dims.is_empty())
        {
            errs.push(Diagnostic::new(
                p.ty.span,
                "optimizer parameters must have type `f32`",
            ));
        }
        if let Some(d) = &p.default {
            Resolver::new(cx, Vec::new(), Vec::new()).expr(d, errs);
        }
    }
    if o.step_params.len() != 3 {
        errs.push(Diagnostic::new(
            o.step_span,
            "`step` takes the parameter, its gradient and the step number, as in `step(p, g, t)`",
        ));
    }
    let mut scope: Vec<String> = names.into_iter().cloned().collect();
    let mut packs = Vec::new();
    match o.signature() {
        Some(sig) => {
            if !matches!(&sig.params[0].ty.kind, TypeKind::Tensor { dtype: frugl_ir::DType::F32, .. }) {
                errs.push(Diagnostic::new(
                    sig.params[0].ty.span,
                    "the param of `step` must have an `f32` type, as in `p: f32[R, C]`",
                ));
            }
            check_fn(cx, &sig, "step", errs);
            for g in &o.generics {
                match g.pack {
                    true => packs.push(g.name.name.clone()),
                    false => scope.push(g.name.name.clone()),
                }
            }
        }
        None if !o.generics.is_empty() => errs.push(Diagnostic::new(
            o.generics[0].name.span,
            "the shape variables of `step` need the type of its param, as in `step[R, C](p: f32[R, C], g, t)`",
        )),
        None => {}
    }
    let mut r = Resolver::new(cx, scope, packs);
    r.step = true;
    r.block(&o.body.stmts, errs);
    let param = o.step_params.first().map(|p| ("param", p));
    let states = o.states.iter().map(|s| ("state", &s.name));
    let kept: Vec<_> = param.into_iter().chain(states).collect();
    hidden(&o.body.stmts, &kept, errs);
    returns(&o.body.stmts, false, errs);
}

/// The error for the `call` of an unknown function `f`, with a hint for
/// common functions from other frameworks.
///
/// The hint is about the call as it is written if its `args` allow it.
pub(crate) fn unknown_fn<'a>(
    f: &Ident,
    call: Span,
    args: &idiom::Args,
    known: impl Iterator<Item = &'a str>,
) -> Diagnostic {
    let name = f.name.as_str();
    // The hint in the words of the call, so it can take the place of it.
    let exact = |msg: String| {
        let text = idiom::written(&msg).map(String::from);
        let d = Diagnostic::new(f.span, msg);
        match text {
            Some(text) => d.with_fix(call, text),
            None => d,
        }
    };
    let named = |arg: &str| args.iter().any(|a| a.0 == Some(arg));
    if let Some(write) = idiom::call(name, args) {
        return exact(format!("unknown function `{name}`, {write}"));
    }
    if matches!(name, "f32" | "bf16" | "f16" | "i32") {
        return match idiom::fill(&format!("x as {name}"), args) {
            Some(write) => exact(format!("`{name}` is a type, {write} to convert")),
            None => Diagnostic::new(f.span, cast(name)),
        };
    }
    let hint = match name {
        "relu" => ", write `max(x, 0.0)`",
        // The gradient of `1.0 / (1.0 + exp(-x))` is NaN for an x below -88,
        // where `exp(-x)` is infinite.
        "sigmoid" => ", write `1.0 / (1.0 + exp(min(-x, 80.0)))`",
        "swish" => ", write `silu(x)`",
        "transpose" | "t" | "swapaxes" => ", use `x.T` to swap the last two axes, or `permute`",
        "matmul" | "bmm" | "mm" | "dot" | "einsum" => ", write `a @ b`",
        "view" | "flatten" | "squeeze" | "unsqueeze" => ", write `reshape(x, ...)` with every size",
        "expand" | "repeat" | "expand_as" => ", sizes of 1 broadcast on their own",
        "split" | "chunk" => ", slice each part, as in `x[:, 0:n]`",
        "size" | "len" | "numel" => ", every size is a constant, write it by its name",
        "clone" | "copy" => ", a value is never changed in place, use `x` itself",
        "pow" => ", write `x ** n`",
        "clamp" | "clip" => ", write `min(max(x, lo), hi)`",
        "embedding" => ", write `table[idx]`",
        "tril" | "triu" | "masked_fill" => {
            ", `causal_mask(scores)` hides the later tokens, `where` does any other mask"
        }
        "square" => ", write `x ** 2`",
        // `log(1.0 + exp(x))` is infinite for an x above 88.
        "softplus" => ", write `max(x, 0.0) + log(1.0 + exp(-abs(x)))`",
        "argmax" => ", write `topk(x, 1).indices`, which keeps the last axis with size 1",
        "detach" | "no_grad" => ", write `stop_gradient(x)`",
        "to" => ", write `x as f32` to convert, `--backend` picks where the program runs",
        "float" | "type" => ", write `x as f32`",
        "long" | "int" => ", write `x as i32`",
        "zeros_like" => ", write the number `0.0`, it broadcasts",
        "ones_like" => ", write the number `1.0`, it broadcasts",
        "log_softmax" => ", `cross_entropy` takes logits, or write `log(softmax(x, -1))`",
        "cat" | "concatenate" => ", write `concat(a, b, axis = n)`",
        "roll" => ", write `shift(x, n, axis = k)`, which moves in zeros",
        "maximum" => ", write `max(a, b)`",
        "tan" => ", write `sin(x) / cos(x)`",
        "sinh" => ", write `(exp(x) - exp(-x)) / 2.0`",
        "cosh" => ", write `(exp(x) + exp(-x)) / 2.0`",
        "log2" => ", write `log(x) / log(2.0)`",
        "log10" => ", write `log(x) / log(10.0)`",
        "log1p" => ", write `log(1.0 + x)`",
        "exp2" => ", write `2.0 ** x`",
        "expm1" => ", write `exp(x) - 1.0`",
        "sign" => ", write `where(x > 0.0, 1.0, 0.0) - where(x < 0.0, 1.0, 0.0)`",
        "std" => {
            ", write `sqrt(mean((x - mean(x, -1, keep)) ** 2, -1, keep))` for the last axis, which \
             divides by n and not by n - 1"
        }
        "var" => {
            ", write `mean((x - mean(x, -1, keep)) ** 2, -1, keep)` for the last axis, which \
             divides by n and not by n - 1"
        }
        "sort" => ", write `topk(x, n).values`, largest first",
        "argsort" => ", write `topk(x, n).indices`, largest first",
        "rand_like" | "uniform" => ", write `rand(4, 4)` with your sizes",
        "randn_like" | "normal_like" => ", write `randn(4, 4)` with your sizes",
        "randint" => {
            ", write `(rand(4, 4) * n) as i32` with your sizes for whole numbers from 0 to n - 1"
        }
        "lerp" => ", write `a + (b - a) * w`",
        "leaky_relu" => ", write `where(x > 0.0, x, 0.01 * x)` for a slope of 0.01",
        // `min(x, 0.0)` has the slope 0.5 at 0.
        "elu" => {
            ", write `where(x > 0.0, x, exp(where(x > 0.0, 0.0, x)) - 1.0)` for an `alpha` of 1"
        }
        "mish" => ", write `x * tanh(max(x, 0.0) + log(1.0 + exp(-abs(x))))`",
        "glu" => ", slice each half as in `x[:, 0:n]` and write `a / (1.0 + exp(min(-b, 80.0)))`",
        "erf" => ", `gelu(x)` comes with frugl and uses `tanh`",
        "layer_norm" | "rms_norm" | "LayerNorm" | "RMSNorm" => {
            ", `layernorm(x, scale, bias)` and `norm(x, scale)`, which is RMSNorm, come with frugl"
        }
        "scaled_dot_product_attention" | "MultiheadAttention" => {
            ", `attention(query, key, value, heads)` takes [B, T, C] and always hides the later \
             tokens, write `softmax(q @ k.T / sqrt(D), -1) @ v` to see all of them"
        }
        "one_hot" => ", take the rows of a table by the ids, as in `table[idx]`",
        "gather" | "index_select" | "take" => ", write `table[idx]` for rows of the first axis",
        "mse_loss" | "MSELoss" => ", write `mean((x - y) ** 2)`",
        "l1_loss" | "L1Loss" => ", write `mean(abs(x - y))`",
        "nll_loss" | "NLLLoss" | "CrossEntropyLoss" => {
            ", write `mean(cross_entropy(logits, targets))`"
        }
        "binary_cross_entropy_with_logits" | "BCEWithLogitsLoss" => {
            ", write `mean(max(x, 0.0) - x * y + log(1.0 + exp(-abs(x))))`"
        }
        "binary_cross_entropy" | "BCELoss" => {
            ", write `-mean(y * log(p) + (1.0 - y) * log(1.0 - p))`"
        }
        "adaptive_avg_pool2d" => {
            ", give each window its own axes with `reshape` and take their `max` or `mean`"
        }
        "conv1d" => ", write `conv2d` with a height of 1",
        "full" | "full_like" => ", write the number, it broadcasts",
        "linspace" => ", write `a + (b - a) * arange(n) / (n - 1.0)`",
        "range" => ", a `for` counts, as in `for l in 0..L { ... }`",
        "outer" => ", write `reshape(a, n, 1) * b`",
        "ceil" => {
            ", write `-floor(-n)` for a compile-time number and \
             `(x as i32 as f32) + where(x > (x as i32 as f32), 1.0, 0.0)` for a tensor"
        }
        "round" => {
            ", write `floor(n + 0.5)` for a compile-time number and \
             `where(x < 0.0, x - 0.5, x + 0.5) as i32 as f32` for a tensor, \
             PyTorch rounds a half to the even number"
        }
        "logsumexp" => ", write `log(sum(exp(x), -1))` for the last axis",
        "cuda" | "cpu" => ", leave it out, `--backend` picks where the program runs",
        "contiguous" | "item" | "requires_grad_" | "numpy" | "tolist" => ", leave it out",
        "checkpoint" => ", leave it out, frugl fits the memory to the `budget` in `train`",
        "Linear" => {
            ", write `param w: f32[O, I] = normal(0.02);` in the model and `linear(x, m.w)` here"
        }
        "Embedding" => {
            ", write `param wte: f32[V, D] = normal(0.02);` in the model and `m.wte[idx]` here"
        }
        "Parameter" => ", write `param w: f32[2, 3] = normal(0.02);` in the model",
        "Dropout" => ", write `dropout(x, 0.1)`",
        "GELU" => &format!(", {GELU}"),
        "ReLU" => ", write `max(x, 0.0)`",
        "Sequential" | "ModuleList" => {
            ", call one function after the other, in `for l in 0..L { ... }` for layers"
        }
        // PyTorch scales the second one and rounds the quotient.
        "add" if named("alpha") => ", write `a + alpha * b`",
        "sub" | "subtract" if named("alpha") => ", write `a - alpha * b`",
        "div" | "divide" if named("rounding_mode") => {
            ", write `a / b` and round it, as in `(a / b) as i32 as f32` towards zero"
        }
        "add" => ", write `a + b`",
        "sub" | "subtract" => ", write `a - b`",
        "mul" | "multiply" => ", write `a * b`",
        "div" | "divide" | "true_divide" => ", write `a / b`",
        "neg" | "negative" => ", write `-x`",
        "relu6" => ", write `min(max(x, 0.0), 6.0)`",
        // No near name means the same.
        "selu" | "celu" | "logit" | "expit" | "eye" | "prod" | "cumsum" | "cumprod" | "any"
        | "all" | "isnan" | "asin" | "acos" | "atan" | "atan2" | "asinh" | "acosh" | "atanh" => {
            &format!(", write it as `fn {name}(...) -> ... {{ ... }}`")
        }
        "minimum" => ", write `min(a, b)`",
        _ => match &did_you_mean(name, known.chain(BUILTINS.map(|b| b.0)).chain(MATH))[..] {
            "" => &format!(", write it as `fn {name}(...) -> ... {{ ... }}`"),
            near => {
                return Diagnostic::new(f.span, format!("unknown function `{name}`{near}"));
            }
        },
    };
    // The pattern of the hint with the arguments of this call in it.
    let args: &idiom::Args = match name {
        // `argmax` drops the axis that `topk` keeps, so `argmax(x, -1) == y`
        // would compare each row with every label.
        "argmax"
        // The second argument is an axis or a count and not the `n` or `b` of
        // the pattern.
        | "sort" | "argsort" | "glu" | "linspace" | "outer"
        // Without an axis some libraries reduce all of them.
        | "logsumexp"
        // Numbers and tensors have different code.
        | "ceil" | "round"
        // The arguments of a layer are its settings and not a tensor.
        | "Dropout" | "GELU" | "ReLU" => &[],
        _ => args,
    };
    if let Some((before, rest)) = hint.split_once("write `")
        && let Some((template, after)) = rest.split_once('`')
        && let Some(write) = idiom::fill(template, args)
    {
        return exact(format!("unknown function `{name}`{before}{write}{after}"));
    }
    Diagnostic::new(f.span, format!("unknown function `{name}`{hint}"))
}

/// The message for a call of the dtype `d`, as in `f32(x)`.
fn cast(d: &str) -> String {
    format!("`{d}` is a type, write `x as {d}` to convert")
}

/// How to call the builtin `f`, for a call with a wrong number of arguments.
pub(crate) fn usage(f: &str) -> &'static str {
    let of = BUILTINS.iter().find(|b| b.0 == f);
    of.expect("a builtin of math").1
}

/// The message for the argument `name = value` of the builtin `f`, which
/// takes the arguments `named` by name.
pub(crate) fn no_argument(f: &str, name: &str, value: &str, named: &[&str]) -> String {
    let hint = match (f, name) {
        ("sum" | "mean" | "max" | "min", "keepdim" | "keepdims" | "keep") => {
            ", write `keep` as the last argument".into()
        }
        (_, "dim" | "dims") if named.contains(&"axis") => format!(", write `axis = {value}`"),
        ("softmax", "dim" | "axis") | ("dropout", "p") | ("topk", "k") => {
            format!(", write `{f}(x, {value})`")
        }
        ("topk", "largest") => {
            ", it picks the largest, write `-topk(-x, k).values` for the smallest".into()
        }
        ("topk", "sorted") => ", its values come largest first".into(),
        ("cross_entropy", "reduction") => {
            ", it gives the loss of each target, write `mean(...)` or `sum(...)` around it".into()
        }
        ("cross_entropy", "ignore_index") => {
            ", write `sum(loss * batch.mask) / sum(batch.mask)` to count only some targets".into()
        }
        _ => did_you_mean(name, named.iter().copied()),
    };
    format!("`{f}` has no argument named `{name}`{hint}")
}

/// The expressions directly in `e`.
pub(crate) fn parts_of(e: &Expr) -> Vec<&Expr> {
    match &e.kind {
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Name(_) => vec![],
        ExprKind::Neg(x) | ExprKind::Not(x) | ExprKind::Cast(x, _) | ExprKind::Field(x, _) => {
            vec![x]
        }
        ExprKind::Binary(_, l, r) => vec![l, r],
        ExprKind::Call(_, args) => args.iter().map(|a| &a.value).collect(),
        ExprKind::Method(x, _, args) => std::iter::once(&**x)
            .chain(args.iter().map(|a| &a.value))
            .collect(),
        ExprKind::Index(x, items) => std::iter::once(&**x)
            .chain(items.iter().flat_map(|i| match i {
                IndexItem::Expr(e) => vec![e],
                IndexItem::Range(a, b) => a.iter().chain(b).collect(),
            }))
            .collect(),
    }
}

/// Checks `e`, the default of parameter `p` of `f`. It is a number that is the
/// same in every call.
fn default(cx: &Ctx, f: &FnDecl, p: &FnParam, e: &Expr) -> Result<(), Diagnostic> {
    let name = &p.name.name;
    let scalar = match &p.ty.kind {
        TypeKind::Tensor { dims, .. } => dims.is_empty(),
        TypeKind::Int => true,
        TypeKind::Named(_) => false,
    };
    if !scalar {
        let msg =
            format!("`{name}` has a default, so its type must be `int` or a scalar such as `f32`");
        return Err(Diagnostic::new(p.ty.span, msg));
    }
    let mut names = Vec::new();
    names_in(e, &mut names);
    let own = |n: &str| {
        f.params.iter().any(|q| q.name.name == n) || f.generics.iter().any(|g| g.name.name == n)
    };
    let own = names.into_iter().find(|n| own(n.0));
    if let Some((n, span)) = own.or_else(|| own_function(cx, e)) {
        let msg = format!(
            "the default of `{name}` cannot use `{n}`, write a number or a constant of the program"
        );
        return Err(Diagnostic::new(span, msg));
    }
    resolved(cx, e)?;
    let mut lw = Lowerer::new(cx, "default", Phase::Forward);
    match (lw.num(e)?, &p.ty.kind) {
        (v @ Num::Float(_), TypeKind::Int) => Err(Diagnostic::new(
            e.span,
            format!("`{name}` is an `int`, so its default cannot be {v}"),
        )),
        (v, TypeKind::Tensor { dtype, .. }) => lw
            .constant(v, TensorType::scalar(*dtype), e.span)
            .map(|_| ()),
        _ => Ok(()),
    }
}

/// The first function of the program that `e` calls.
fn own_function<'e>(cx: &Ctx, e: &'e Expr) -> Option<(&'e str, Span)> {
    let of = match &e.kind {
        ExprKind::Call(f, _) | ExprKind::Method(_, f, _) => Some((&*f.name, f.span)),
        _ => None,
    };
    of.filter(|f| cx.fns.contains_key(f.0))
        .or_else(|| parts_of(e).into_iter().find_map(|x| own_function(cx, x)))
}

/// Names in `e`, with their spans, in source order.
pub(crate) fn names_in<'e>(e: &'e Expr, out: &mut Vec<(&'e str, Span)>) {
    if let ExprKind::Name(n) = &e.kind {
        out.push((n, e.span));
    }
    parts_of(e).into_iter().for_each(|x| names_in(x, out));
}

/// Checks that every name and function in a body is defined.
struct Resolver<'c, 'a> {
    cx: &'c Ctx<'a>,
    scope: Vec<String>,
    packs: Vec<String>,
    /// Whether the body is the `step` of an optimizer.
    step: bool,
    /// The unknown names already reported, so that each gets one error.
    reported: HashSet<String>,
    /// How many `if` blocks are open. Lowering skips the block that is not
    /// built, so the checks of the params of a model, of the arguments of a
    /// call and of an assignment run here too.
    choices: usize,
    /// The places in `scope` of the parameters that are a model.
    models: Vec<(usize, &'a ModelDecl)>,
    /// Whether this is the loss of a `train` block, which reads `model` and
    /// `batch` and the columns that a `batch` clause names.
    loss: Option<Vec<&'a str>>,
    /// The places in `scope` of the names that cannot be assigned, with why:
    /// a `let`, a parameter, a shape or a loop variable.
    fixed: Vec<(usize, &'static str)>,
    /// The `if` and `for` blocks that are open, innermost last.
    open: Vec<&'static str>,
    /// The names that a closed `if` or `for` block declared, with its word.
    ended: Vec<(String, &'static str)>,
}

/// The dtype that other languages call `name`.
pub(crate) fn dtype_for(name: &str) -> Option<&'static str> {
    Some(match name {
        "float" | "float32" | "f64" | "float64" | "double" | "Tensor" | "tensor"
        | "FloatTensor" => "f32",
        "bfloat16" => "bf16",
        "half" | "float16" => "f16",
        "long" | "int64" | "i64" | "int32" | "int" | "LongTensor" => "i32",
        _ => return None,
    })
}

/// The message for the type `name` of a parameter or, with `is_ret`, of a
/// result.
fn unknown_type(cx: &Ctx, name: &str, is_ret: bool) -> String {
    let models = || cx.models.iter().map(|m| m.decl.name.name.as_str());
    let near = did_you_mean(name, models());
    if is_ret && models().any(|m| m == name) {
        return format!("a function returns a tensor and not the model `{name}`");
    }
    let hint = match dtype_for(name) {
        Some(d) => format!(", a tensor has its sizes as in `{d}[B, T]` and a number is `{d}`"),
        None if !near.is_empty() => near,
        None if is_ret => ", a function returns a tensor, as in `-> f32[B, T]`".into(),
        None => {
            let model = models().next().map(|m| format!(", a model such as `{m}`"));
            format!(
                ", write a tensor such as `f32[B, T]`{} or `int`",
                model.unwrap_or_default()
            )
        }
    };
    format!("unknown type `{name}`{hint}")
}

/// What to write for an infinity, which a program needs for a mask.
const INF: &str = ", write `-1e9` for the scores that a mask hides from `softmax`";

/// What to write for the number of the step where no value has the name `step`.
pub(crate) const STEP: &str = ", the number of the step is `batch.step` in the loss and the train \
    block and the `t` of `step(p, g, t)` in an optimizer";

/// What to know about `gelu` in the place of PyTorch's.
const GELU: &str = "`gelu(x)` is the \"tanh\" form of PyTorch's and differs from its default by up \
    to 0.0005, the exact one to copy is at \
    https://github.com/ambujone/frugl/blob/main/docs/language.md#parts-that-come-with-frugl";

/// Whether an argument asks PyTorch's `gelu` for the form that frugl's has.
fn is_tanh((name, form): &(Option<&str>, &Expr)) -> bool {
    *name == Some("approximate") && matches!(&form.kind, ExprKind::Str(s) if s == "tanh")
}

/// Names that a PyTorch program calls functions on.
const LIBRARIES: [&str; 9] = [
    "F", "torch", "nn", "np", "numpy", "math", "jnp", "jax", "lax",
];

/// The name that `e` is a field of, such as `torch` of `torch.nn.functional`.
fn root(e: &Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Name(n) => Some(n),
        ExprKind::Field(x, _) => root(x),
        _ => None,
    }
}

impl<'c, 'a> Resolver<'c, 'a> {
    fn new(cx: &'c Ctx<'a>, scope: Vec<String>, packs: Vec<String>) -> Self {
        Resolver {
            cx,
            scope,
            packs,
            step: false,
            reported: HashSet::new(),
            choices: 0,
            models: Vec::new(),
            loss: None,
            fixed: Vec::new(),
            open: Vec::new(),
            ended: Vec::new(),
        }
    }

    /// Checks the names of the clauses of an update of a `train` block. Each
    /// `let` comes first, in the order of the program.
    fn train(&mut self, clauses: &[&Clause], errs: &mut Vec<Diagnostic>) {
        for c in clauses {
            if let ClauseKind::Let(Stmt {
                kind: StmtKind::Let {
                    name, more, value, ..
                },
                ..
            }) = &c.kind
            {
                self.expr(value, errs);
                let all = std::iter::once(name).chain(more);
                let taken = all.clone().find(|n| n.name == "batch");
                errs.extend(taken.map(|n| {
                    Diagnostic::new(n.span, "`batch` is the data of the step, pick another name")
                }));
                self.scope.extend(all.map(|n| n.name.clone()));
            }
        }
        for c in clauses {
            if let ClauseKind::Loss(e) | ClauseKind::Update { value: e, .. } = &c.kind {
                self.expr(e, errs);
            }
        }
    }

    fn block(&mut self, stmts: &[Stmt], errs: &mut Vec<Diagnostic>) {
        let mark = self.scope.len();
        for s in stmts {
            match &s.kind {
                StmtKind::Let {
                    name,
                    more,
                    mutable,
                    value,
                    ..
                } => {
                    self.expr(value, errs);
                    for name in std::iter::once(name).chain(more) {
                        if !mutable {
                            let why = "it is declared with `let`, use `var` to make it mutable";
                            self.fixed.push((self.scope.len(), why));
                        }
                        self.scope.push(name.name.clone());
                    }
                }
                StmtKind::Assign { name, value } => {
                    self.assigned(name, errs);
                    let at = self.scope.iter().rposition(|n| *n == name.name);
                    let why = at.and_then(|i| self.fixed.iter().find(|f| f.0 == i));
                    if self.choices > 0
                        && let Some((_, why)) = why
                    {
                        let msg = format!("cannot assign to `{}`: {why}", name.name);
                        errs.push(Diagnostic::new(name.span, msg));
                    } else if self.choices > 0
                        && at.is_none()
                        && self.cx.consts.contains_key(name.name.as_str())
                    {
                        let msg = format!("cannot assign to constant `{}`", name.name);
                        errs.push(Diagnostic::new(name.span, msg));
                    }
                    self.expr(value, errs);
                }
                StmtKind::Return(es) => es.iter().for_each(|e| self.expr(e, errs)),
                StmtKind::For { var, lo, hi, body } => {
                    self.expr(lo, errs);
                    self.expr(hi, errs);
                    self.fixed
                        .push((self.scope.len(), "it is the loop variable"));
                    self.scope.push(var.name.clone());
                    self.open.push("for");
                    self.block(&body.stmts, errs);
                    self.open.pop();
                    self.scope.pop();
                    self.fixed.retain(|&(i, _)| i < self.scope.len());
                }
                // Both blocks, though lowering builds only one.
                StmtKind::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    self.expr(cond, errs);
                    self.choices += 1;
                    self.open.push("if");
                    for b in std::iter::once(then).chain(otherwise) {
                        self.block(&b.stmts, errs);
                    }
                    self.open.pop();
                    self.choices -= 1;
                }
            }
        }
        if let Some(&word) = self.open.last() {
            let gone = self.scope[mark..].iter().map(|n| (n.clone(), word));
            self.ended.extend(gone);
        }
        self.scope.truncate(mark);
        self.fixed.retain(|&(i, _)| i < mark);
    }

    /// Checks a call of a function of the program in an `if` block, with
    /// `args` after the `before` that a method call has.
    fn own_call(
        &self,
        f: &Ident,
        before: usize,
        args: &[Arg],
        span: Span,
        errs: &mut Vec<Diagnostic>,
    ) {
        let Some(decl) = self
            .cx
            .fns
            .get(f.name.as_str())
            .filter(|_| self.choices > 0)
        else {
            return;
        };
        let mut given = Vec::new();
        if before == 1 {
            given.push((None, span));
        }
        given.extend(args.iter().map(|a| {
            (
                a.name.as_ref(),
                a.name.as_ref().map_or(a.value.span, |n| n.span),
            )
        }));
        if let Err(d) = crate::lower::filled(decl, &given, span) {
            errs.push(d);
        }
    }

    /// Checks `m.name` in an `if` block, where `m` is a model.
    fn model_param(&self, x: &Expr, name: &Ident, errs: &mut Vec<Diagnostic>) {
        let ExprKind::Name(m) = &x.kind else { return };
        let at = self.scope.iter().rposition(|n| n == m);
        let model = self.models.iter().find(|(i, _)| Some(*i) == at);
        let Some((_, model)) = model.filter(|_| self.choices > 0) else {
            return;
        };
        if !model.params.iter().any(|p| p.name.name == name.name) {
            errs.push(crate::lower::no_param(model, name));
        }
    }

    /// Reports `m.f(x)` where `f` is a param of the model `m`, which a PyTorch
    /// program calls as a layer.
    fn called_param(&self, m: &Expr, f: &Ident, errs: &mut Vec<Diagnostic>) -> bool {
        let ExprKind::Name(m) = &m.kind else {
            return false;
        };
        let at = self.scope.iter().rposition(|n| n == m);
        let model = self.models.iter().find(|(i, _)| Some(*i) == at);
        let called = model.is_some_and(|(_, d)| d.params.iter().any(|p| p.name.name == f.name))
            && !self.cx.fns.contains_key(f.name.as_str())
            && !is_builtin(&f.name);
        if called {
            let msg = format!(
                "`{m}.{0}` is a tensor and not a function, write `{m}.{0}[idx]` for its rows or \
                 `x @ {m}.{0}.T` for a layer",
                f.name
            );
            errs.push(Diagnostic::new(f.span, msg));
        }
        called
    }

    fn known(&self, n: &str) -> bool {
        self.scope.iter().any(|s| s == n)
            || self.cx.consts.contains_key(n)
            || matches!(n, "pi" | "true" | "false")
    }

    /// Checks the name that `name = ...;` assigns. A Python program declares
    /// a name this way.
    fn assigned(&mut self, name: &Ident, errs: &mut Vec<Diagnostic>) {
        let n = &name.name;
        // A name that differs from another one in its number, as `h2` from
        // `h`, is a new one.
        let word = |s: &str| s.trim_end_matches(|c: char| c.is_ascii_digit()).to_string();
        let other = |s: &&str| word(s) != word(n);
        let near = did_you_mean(n, self.scope.iter().map(String::as_str).filter(other));
        if self.known(n) || !near.is_empty() {
            return self.name(n, name.span, errs);
        }
        if self.ended.iter().any(|(e, _)| e == n) {
            return self.name(n, name.span, errs);
        }
        if self.reported.insert(n.clone()) {
            let write = match self.step {
                true => {
                    format!("`state {n} = zeros;` above `step` to keep it, or `let {n} = ...;`")
                }
                false => format!("`let {n} = ...;`, or `var` to assign it again later"),
            };
            let msg = format!("`{n}` is not declared, write {write}");
            errs.push(Diagnostic::new(name.span, msg));
        }
    }

    fn name(&mut self, n: &str, span: Span, errs: &mut Vec<Diagnostic>) {
        if self.known(n) || !self.reported.insert(n.to_string()) {
            return;
        }
        let msg = if self.packs.iter().any(|p| p == n) {
            format!("`{n}` is a shape pack, not a value")
        } else if self.cx.fns.contains_key(n) || is_builtin(n) {
            format!("`{n}` is a function, not a value")
        } else if let Some((_, word)) = self.ended.iter().rev().find(|(e, _)| e == n) {
            format!(
                "`{n}` ends with the `{word}` block that declares it, write `var {n} = ...;` \
                 before the `{word}` and `{n} = ...;` in it"
            )
        } else {
            let near = || Some(did_you_mean(n, self.names())).filter(|h| !h.is_empty());
            let hint = match n {
                "None" => ", `reshape` adds an axis of size 1".into(),
                "True" | "False" => format!(", write `{}`", n.to_lowercase()),
                "keep" => ", `keep` comes last, as in `mean(x, -1, keep)`".into(),
                "not" => ", write `not (...)` around a condition that starts with `-`, as in \
                          `not (-1 < l)`"
                    .into(),
                "inf" => INF.into(),
                "step" => STEP.into(),
                _ => (self.elsewhere(n).or_else(near)).unwrap_or_else(|| match n {
                    "self" => ", a function takes the model as an argument, as in `m: GPT`".into(),
                    "device" => ", `--backend` picks where the program runs".into(),
                    _ if self.scope.is_empty() => {
                        format!(", write `const {n} = ...;` above to give it a value")
                    }
                    _ => format!(", write `let {n} = ...;` above to give it a value"),
                }),
            };
            format!("unknown name `{n}`{hint}")
        };
        errs.push(Diagnostic::new(span, msg));
    }

    /// Where the unknown name `n` can be read from: a param from its model or
    /// a tensor from the batch.
    fn elsewhere(&self, n: &str) -> Option<String> {
        let holds = |m: &ModelDecl| m.params.iter().any(|p| p.name.name == n);
        if let Some((at, _)) = self.models.iter().find(|(_, m)| holds(m)) {
            return Some(format!(", write `{}.{n}`", self.scope[*at]));
        }
        let model = self.cx.models.iter().find(|m| m.decl.name.name == n);
        if let Some(columns) = &self.loss {
            let field = match n {
                "grad_norm" => {
                    return Some(
                        ", it goes only in `log grad_norm;`, as the gradients come after the loss"
                            .into(),
                    );
                }
                _ if columns.contains(&n) => n,
                _ if !columns.is_empty() => "",
                "idx" | "x" | "input" | "inputs" | "input_ids" | "ids" | "tokens" => "idx",
                "tgt" | "y" | "label" | "labels" | "target" | "targets" => "tgt",
                "mask" => "mask",
                _ => "",
            };
            return match (field, model, n) {
                ("", None, "m" | "self" | "net" | "gpt") | (_, Some(_), _) => {
                    Some(", the loss calls the model `model`".into())
                }
                ("", ..) if did_you_mean(n, self.names()).is_empty() => Some(
                    ", the loss reads `model`, `batch`, constants and each `let` of the block, \
                     as in `forward(model, batch.idx)`"
                        .into(),
                ),
                ("", ..) => None,
                (field, ..) => Some(format!(", write `batch.{field}`")),
            };
        }
        if let Some((at, _)) = self.models.first()
            && (model.is_some() || matches!(n, "self" | "model"))
        {
            return Some(format!(
                ", write `{}`, the model of this function",
                self.scope[*at]
            ));
        }
        let m = &self
            .cx
            .models
            .iter()
            .find(|m| holds(m.decl))?
            .decl
            .name
            .name;
        Some(format!(
            ", it is a param of `{m}`, take the model as an argument `m: {m}` and write `m.{n}`"
        ))
    }

    /// The names that can be read here.
    fn names(&self) -> impl Iterator<Item = &str> {
        let consts = self.cx.consts.keys().copied();
        self.scope.iter().map(String::as_str).chain(consts)
    }

    /// Reports a call of an unknown function. `x` is the receiver of a method.
    fn callee(
        &self,
        f: &Ident,
        call: Span,
        x: Option<&Expr>,
        args: &[Arg],
        errs: &mut Vec<Diagnostic>,
    ) {
        if !self.cx.fns.contains_key(f.name.as_str()) && !is_builtin(&f.name) {
            let msg = match f.name.as_str() {
                "model" if self.known("model") => {
                    "`model` is not a function, pass it to one, as in `forward(model, batch.idx)`"
                        .into()
                }
                n if self.known(n) => format!("`{n}` is a value, not a function"),
                _ => {
                    let given = args.iter().map(|a| {
                        let name = a.name.as_ref().map(|n| n.name.as_str());
                        (name, &a.value)
                    });
                    let args: Vec<_> = x.map(|x| (None, x)).into_iter().chain(given).collect();
                    errs.push(unknown_fn(f, call, &args, self.cx.fns.keys().copied()));
                    return;
                }
            };
            errs.push(Diagnostic::new(f.span, msg));
        }
    }

    fn args(&mut self, f: &Ident, args: &[Arg], errs: &mut Vec<Diagnostic>) {
        let reduce = matches!(f.name.as_str(), "sum" | "mean" | "max" | "min");
        // The `keep` flag is the last positional argument.
        let last = args.iter().rposition(|a| a.name.is_none());
        for (i, a) in args.iter().enumerate() {
            // Its value is `True`, which would be an unknown name.
            if let Some(n) = &a.name
                && match f.name.as_str() {
                    "topk" => matches!(n.name.as_str(), "largest" | "sorted"),
                    _ => reduce && matches!(n.name.as_str(), "keepdim" | "keepdims" | "keep"),
                }
            {
                let d = Diagnostic::new(n.span, no_argument(&f.name, &n.name, "", &["axis"]));
                let on = matches!(&a.value.kind, ExprKind::Name(v) if v == "True" || v == "true");
                errs.push(match reduce && on && i + 1 == args.len() {
                    true => d.with_fix(n.span.to(a.value.span), "keep"),
                    false => d,
                });
                continue;
            }
            let flag = matches!(&a.value.kind, ExprKind::Name(k) if k == "keep");
            if !(reduce && flag && Some(i) == last) {
                self.expr(&a.value, errs);
            }
        }
    }

    /// The error for the `call` of `lib.f(args)` in PyTorch's words if frugl's
    /// function of that name gives other numbers.
    fn other_in_pytorch(
        &self,
        lib: &Expr,
        f: &Ident,
        call: Span,
        args: &[Arg],
    ) -> Option<Diagnostic> {
        let shown = crate::print::expr(lib);
        // `nn.gelu` and `nn.softmax` are Flax's, which compute what frugl's do.
        if !(shown == "F" || shown == "torch" || shown.ends_with("functional")) {
            return None;
        }
        // The program's own function takes the place of a part.
        if (self.cx.fns.get(f.name.as_str())).is_some_and(|own| !own.name.span.in_part()) {
            return None;
        }
        // The tensors, by PyTorch's names for them or by their place.
        let given: Vec<_> = (args.iter())
            .map(|a| (a.name.as_ref().map(|n| n.name.as_str()), &a.value))
            .collect();
        let tensor = |i: usize, name: &str| {
            let named = given.iter().find(|a| a.0 == Some(name));
            named.or_else(|| given.get(i).filter(|a| a.0.is_none()))
        };
        let fill = |template: &str, tensors: &[&(Option<&str>, &Expr)]| {
            let args: Vec<_> = tensors.iter().map(|a| (None, a.1)).collect();
            idiom::fill(template, &args)
        };
        let error =
            |hint: &str| Diagnostic::new(lib.span, format!("there is no `{shown}`, {hint}"));
        // A line that is too long to repeat is not repaired.
        let exact = |write: Option<String>, short: &str| {
            let d = error(write.as_deref().unwrap_or(short));
            let text = write.and_then(|w| idiom::written(&w).map(String::from));
            match text {
                Some(text) => d.with_fix(call, text),
                None => d,
            }
        };
        match (f.name.as_str(), &given[..]) {
            ("gelu", [_, _]) if given.iter().any(is_tanh) => {
                exact(fill("gelu(x)", &[tensor(0, "input")?]), "write `gelu(x)`").into()
            }
            ("gelu", _) => Some(error(GELU)),
            ("softmax", [_]) => Some(error(
                "write `softmax(x, -1)` for the last axis, without `dim` PyTorch takes the first \
                 of 3 axes",
            )),
            ("cross_entropy", [_, _]) => {
                let tensors = [tensor(0, "input")?, tensor(1, "target")?];
                let mean = "mean(cross_entropy(a, b))";
                exact(fill(mean, &tensors), "write `mean(cross_entropy(a, b))`").into()
            }
            _ => None,
        }
    }

    fn expr(&mut self, e: &Expr, errs: &mut Vec<Diagnostic>) {
        match &e.kind {
            ExprKind::Name(n) => self.name(n, e.span, errs),
            ExprKind::Field(x, name) => {
                if let Some(lib) = root(x).filter(|n| LIBRARIES.contains(n) && !self.known(n)) {
                    let hint = match name.name.as_str() {
                        "pi" => ", write `pi`".into(),
                        "inf" | "infty" => INF.into(),
                        "newaxis" => ", `reshape` adds an axis of size 1".into(),
                        d => match dtype_for(d) {
                            Some(d) => format!(", write `x as {d}` to convert"),
                            None => ", frugl has its own functions and imports none".into(),
                        },
                    };
                    let msg = format!("there is no `{lib}`{hint}");
                    errs.push(Diagnostic::new(e.span, msg));
                    return;
                }
                self.expr(x, errs);
                self.model_param(x, name, errs);
            }
            ExprKind::Call(f, args) => {
                self.callee(f, e.span, None, args, errs);
                self.own_call(f, 0, args, e.span, errs);
                self.args(f, args, errs);
            }
            ExprKind::Method(x, f, args) => {
                let library = root(x).filter(|n| LIBRARIES.contains(n) && !self.known(n));
                if library.is_none() {
                    self.expr(x, errs);
                } else if self.cx.fns.contains_key(f.name.as_str()) || is_builtin(&f.name) {
                    if let Some(other) = self.other_in_pytorch(x, f, e.span, args) {
                        errs.push(other);
                        args.iter().for_each(|a| self.expr(&a.value, errs));
                        return;
                    }
                    let (lib, f_span, f) = (crate::print::expr(x), f.span, &f.name);
                    let whole = Span {
                        hi: f_span.hi,
                        ..x.span
                    };
                    let part =
                        (self.cx.fns.get(f.as_str())).is_some_and(|own| own.name.span.in_part());
                    errs.push(if f == "norm" && part {
                        let msg = format!(
                            "there is no `{lib}`, write `sqrt(sum(x * x))` for the length of \
                             `x` or `sqrt(sum(x * x, -1))` for that of each row, the `norm` of \
                             frugl is RMSNorm"
                        );
                        Diagnostic::new(x.span, msg)
                    } else {
                        let msg = format!("there is no `{lib}`, write `{f}(...)`");
                        Diagnostic::new(x.span, msg).with_fix(whole, f)
                    });
                }
                if !self.called_param(x, f, errs) {
                    let x = library.is_none().then_some(&**x);
                    self.callee(f, e.span, x, args, errs);
                }
                self.own_call(f, 1, args, e.span, errs);
                self.args(f, args, errs);
            }
            _ => parts_of(e).into_iter().for_each(|x| self.expr(x, errs)),
        }
    }
}
