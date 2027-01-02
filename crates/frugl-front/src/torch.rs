//! The PyTorch writer behind `frugl export --torch`.
//!
//! It walks the checked program and not the graph, in which calls are inlined
//! and loops unrolled. So a function stays a function, a loop stays a loop
//! and names and comments stay too. The types that lowering noted say
//! what an expression is where Python needs to know: `/` of two integers is
//! `//` there, and `sqrt` of a number is `math.sqrt`.
//!
//! The constants that size a batch, `B` and `T` in `tokens("a.bin", B, T)`, and
//! those that depend on them are not constants of the file. A function reads
//! them from the shapes of its arguments or gets them from its caller, so the
//! model takes other batches than those of the program.

use crate::ast::*;
use crate::check::{Analysis, is_whole, names_in, parts_of};
use crate::diag::{Diagnostic, Span};
use crate::lower::{Value, filled};
use crate::num::math_fn;
use crate::parts;
use crate::print::{self, ADD, AND, CMP, MUL, NOT, OR, POSTFIX, POW, UNARY, level};
use crate::train::{glob, mean_of};
use frugl_ir::DType;
use std::collections::{HashMap, HashSet};

/// The longest line that is not wrapped.
const WIDTH: usize = 100;

/// The most loops in each other that every Python takes. An `if` counts too.
const BLOCKS: usize = 20;

#[rustfmt::skip]
const KEYWORDS: [&str; 35] = [
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
    "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
    "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return",
    "try", "while", "with", "yield",
];

/// The other names that `model.py` uses itself.
#[rustfmt::skip]
const OWN: [&str; 16] = [
    "NotImplementedError", "abs", "bool", "device", "float", "int", "math", "max", "min", "nn",
    "range", "self", "super", "torch", "training", "tuple",
];

/// The most expressions and brackets in each other that every Python takes.
const NESTED: usize = 1000;
const BRACKETS: usize = 200;

/// The largest size below which f32 holds every integer.
const EXACT: u64 = 1 << 24;

/// The attributes of an `nn.Module`, which a param or a method would hide.
#[rustfmt::skip]
const MODULE: [&str; 54] = [
    "T_destination", "add_module", "apply", "bfloat16", "buffers", "call_super_init", "children",
    "compile", "cpu", "cuda", "double", "dump_patches", "eval", "extra_repr", "float", "forward",
    "get_buffer", "get_extra_state", "get_parameter", "get_submodule", "half", "ipu",
    "load_state_dict", "modules", "mtia", "named_buffers", "named_children", "named_modules",
    "named_parameters", "parameters", "register_backward_hook", "register_buffer",
    "register_forward_hook", "register_forward_pre_hook", "register_full_backward_hook",
    "register_full_backward_pre_hook", "register_load_state_dict_post_hook",
    "register_load_state_dict_pre_hook", "register_module", "register_parameter",
    "register_state_dict_post_hook", "register_state_dict_pre_hook", "requires_grad_",
    "set_extra_state", "set_submodule", "share_memory", "state_dict", "to", "to_empty", "train",
    "training", "type", "xpu", "zero_grad",
];

/// The builtins that PyTorch does not have or computes in another way, as
/// functions.
const HELPERS: [(&str, &str); 12] = [
    (
        "sqrt",
        r#"def sqrt(x):
    """The square root, with the slope 0 at 0, where that of `torch.sqrt` has no end."""
    zero = x == 0
    return torch.where(zero, 0.0 * x, torch.where(zero, 1.0, x).sqrt())
"#,
    ),
    (
        "as_int",
        r#"def as_int(x):
    """`x` without its fraction. NaN gives 0 and what is too large for an i32 its largest."""
    x = x.float()
    whole = x.nan_to_num(0.0).clamp(-(2**31), 2**31 - 128).int()
    return torch.where(x >= 2**31, 2**31 - 1, whole)
"#,
    ),
    (
        "maximum",
        r#"def maximum(x, y):
    """The larger one, or the one that is not NaN. Equal ones share the gradient."""
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    return torch.fmax(x, y) / 2 + torch.fmax(y, x) / 2
"#,
    ),
    (
        "minimum",
        r#"def minimum(x, y):
    """The smaller one, or the one that is not NaN. Equal ones share the gradient."""
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    return torch.fmin(x, y) / 2 + torch.fmin(y, x) / 2
"#,
    ),
    (
        "amax",
        r#"def amax(x, axis=None, keepdim=False):
    """The largest value along `axis`, or of all. It leaves out NaN."""
    axes = tuple(range(x.ndim)) if axis is None else axis
    return torch.where(x.isnan(), -math.inf, x).amax(axes, keepdim=keepdim)
"#,
    ),
    (
        "amin",
        r#"def amin(x, axis=None, keepdim=False):
    """The smallest value along `axis`, or of all. It leaves out NaN."""
    axes = tuple(range(x.ndim)) if axis is None else axis
    return torch.where(x.isnan(), math.inf, x).amin(axes, keepdim=keepdim)
"#,
    ),
    (
        "topk",
        r#"def topk(x, k, axis=-1):
    """The `k` largest values of the last axis and their places. Of equal ones the first is first."""
    values, places = x.sort(dim=axis, descending=True, stable=True)
    return values[..., :k], places[..., :k].int()
"#,
    ),
    (
        "causal_mask",
        r#"def causal_mask(x, window=None):
    """Hides the later places, and with `window` those `window` or more places back."""
    seen = torch.ones(x.shape[-2:], dtype=torch.bool, device=x.device).tril()
    if window is not None:
        seen = seen.triu(1 - window)
    return x.masked_fill(~seen, float("-inf"))
"#,
    ),
    (
        "cross_entropy",
        r#"def cross_entropy(logits, targets, classes=None):
    """The loss of each target. With `classes` only the first `classes` logits count."""
    logits = logits[..., :classes]
    losses = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1).long(), reduction="none"
    )
    return losses.view(targets.shape)
"#,
    ),
    (
        "shift",
        r#"def shift(x, n, axis):
    """Moves `x` by `n` places along `axis` and fills the first ones with 0."""
    size = x.shape[axis]
    n = min(n, size)
    empty = torch.zeros_like(x.narrow(axis, 0, n))
    return torch.cat((empty, x.narrow(axis, 0, size - n)), axis)
"#,
    ),
    (
        "decay_mul",
        r#"def decay_mul(a, b, x, g):
    """`a[t] @ s` for each step t, where s decays by exp(g[t]) and then gains b[t] * x[t]."""
    batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2], x.shape[:-2], g.shape[:-1])
    s = x.new_zeros(*batch, a.shape[-1], x.shape[-1])
    out = []
    for t in range(x.shape[-2]):
        s = torch.exp(g[..., t, None, None]) * s + b[..., t, :, None] * x[..., t, None, :]
        out.append(a[..., t, None, :] @ s)
    return torch.cat(out, -2)
"#,
    ),
    (
        "decay_solve",
        r#"def decay_solve(a, b, x, g):
    """e[t] = x[t] - a[t] @ s for each step t, where s decays by exp(g[t]) and gains b[t] * e[t]."""
    batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2], x.shape[:-2], g.shape[:-1])
    s = x.new_zeros(*batch, a.shape[-1], x.shape[-1])
    out = []
    for t in range(x.shape[-2]):
        s = torch.exp(g[..., t, None, None]) * s
        e = x[..., t, None, :] - a[..., t, None, :] @ s
        s = s + b[..., t, :, None] * e
        out.append(e)
    return torch.cat(out, -2)
"#,
    ),
];

/// A model for PyTorch.
pub struct Torch {
    /// The text of `model.py`.
    pub text: String,
    /// The params whose names Python or `nn.Module` keeps for itself, with
    /// the names that they have in the text. All others keep theirs.
    pub renamed: Vec<(String, String)>,
}

/// Writes the program that `a` analyzed, whose source is `src`.
pub(crate) fn write(src: &str, a: &Analysis, file: &str) -> Result<Torch, Vec<Diagnostic>> {
    if !a.errors.is_empty() {
        return Err(a.errors.clone());
    }
    let missing = |span, msg: &str| vec![Diagnostic::new(span, msg)];
    let train = a.program.items.iter().find_map(|i| match i {
        Item::Train(t) => Some(t),
        _ => None,
    });
    let train = train.ok_or_else(|| missing(Span::default(), "the program has no train block"))?;
    let loss = train.clauses.iter().find_map(|c| match &c.kind {
        ClauseKind::Loss(e) => Some((e, c.span)),
        _ => None,
    });
    let (loss, clause) = loss.ok_or_else(|| missing(train.name.span, "there is no loss"))?;
    if a.values(loss.span).is_empty() {
        return Err(missing(loss.span, "the program is too large to write out"));
    }
    let mut grams = None;
    walk(loss, &mut |e| match &e.kind {
        ExprKind::Field(x, f) if f.name == "grams" => match &x.kind {
            ExprKind::Name(n) if n == "batch" => grams = Some(e.span),
            _ => {}
        },
        _ => {}
    });
    if let Some(span) = grams {
        return Err(missing(
            span,
            "PyTorch cannot get `batch.grams`, which frugl reads from a table in the model's \
             file. Run the program itself, as in `frugl chat FILE.frugl --load run.ck`",
        ));
    }
    let mut w = Writer::new(src, a, train);
    let text = w.program(loss, clause, file);
    if !w.errors.is_empty() {
        w.errors.sort_by_key(|e| (e.span.lo, e.span.hi));
        w.errors.dedup();
        return Err(w.errors);
    }
    let trained = w.trained();
    let mut renamed: Vec<_> = (w.attrs.iter())
        .filter(|((model, name), py)| Some(*model) == trained && name != py)
        .map(|((_, name), py)| (name.to_string(), py.clone()))
        .collect();
    renamed.sort_unstable();
    Ok(Torch { text, renamed })
}

/// Calls `see` with every expression in `e`, itself first.
fn walk<'e>(e: &'e Expr, see: &mut dyn FnMut(&'e Expr)) {
    see(e);
    parts_of(e).into_iter().for_each(|x| walk(x, see));
}

/// The blocks of an `if`.
fn sides<'s>(then: &'s Block, otherwise: &'s Option<Block>) -> impl Iterator<Item = &'s Block> {
    std::iter::once(then).chain(otherwise)
}

/// The function that `e` calls, if it is a call.
fn callee(e: &Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Call(f, _) | ExprKind::Method(_, f, _) => Some(&f.name),
        _ => None,
    }
}

/// The dims of a tensor type.
fn dims(t: &TypeExpr) -> &[Dim] {
    match &t.kind {
        TypeKind::Tensor { dims, .. } => dims,
        _ => &[],
    }
}

/// The model that function `f` is a method of and its place in the params.
fn receiver(f: &FnDecl) -> Option<(usize, &str)> {
    f.params
        .iter()
        .enumerate()
        .find_map(|(i, p)| match &p.ty.kind {
            TypeKind::Named(m) => Some((i, &*m.name)),
            _ => None,
        })
}

fn reserved(name: &str) -> bool {
    KEYWORDS.contains(&name) || OWN.contains(&name) || HELPERS.iter().any(|h| h.0 == name)
}

/// `name` as an attribute of an `nn.Module`, which has fields and methods such
/// as `_buffers` and `_apply`.
fn public(name: &str) -> String {
    match name.strip_prefix('_').map(|n| n.trim_start_matches('_')) {
        None => name.to_string(),
        // No name starts with a digit.
        Some(n) if n.is_empty() || n.starts_with(|c: char| c.is_ascii_digit()) => format!("p{n}"),
        Some(n) => format!("{n}_"),
    }
}

/// `text` on one line of Python. A line of frugl ends at `\n` only, one of
/// Python at `\r` too and editors know others. Some characters show a text in
/// another order than it has.
fn one_line(text: &str) -> String {
    let plain = |c: char| match c {
        '\u{2028}' | '\u{2029}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' => ' ',
        c if c.is_control() => ' ',
        c => c,
    };
    text.chars().map(plain).collect()
}

/// `name` or the first of `name_`, `name_2`, `name_3` and so on that is free.
fn free(name: &str, taken: impl Fn(&str) -> bool) -> String {
    // Python renames what starts with `__` in a class.
    let name = match name.strip_prefix("__") {
        Some(rest) => format!("_{}", rest.trim_start_matches('_')),
        None => name.to_string(),
    };
    let more = (2..).map(|n| format!("{name}_{n}"));
    let mut all = [name.clone(), format!("{name}_")].into_iter().chain(more);
    all.find(|n| !taken(n)).unwrap()
}

/// `// text` as Python writes it.
fn comment(text: &str) -> String {
    let text = one_line(text.trim().trim_start_matches('/'));
    let text = text.trim_end();
    match text.is_empty() || text.starts_with(' ') {
        true => format!("#{text}"),
        false => format!("# {text}"),
    }
}

/// What an expression is.
#[derive(Copy, Clone, PartialEq)]
enum Kind<'a> {
    /// The model of this name.
    Model(&'a str),
    /// An integer.
    Whole,
    /// Another number.
    Fraction,
    Tensor(DType),
    /// Not the same in every call or turn of a loop.
    Mixed,
}

impl<'a> Kind<'a> {
    fn is_number(self) -> bool {
        matches!(self, Kind::Whole | Kind::Fraction)
    }

    fn is_float(self) -> bool {
        matches!(self, Kind::Tensor(d) if d.is_float())
    }

    /// The kind of a parameter or a result of type `t`.
    fn of(t: &'a TypeExpr) -> Kind<'a> {
        match &t.kind {
            TypeKind::Tensor { dtype, .. } => Kind::Tensor(*dtype),
            TypeKind::Named(m) => Kind::Model(&m.name),
            TypeKind::Int => Kind::Whole,
        }
    }
}

#[derive(Clone)]
struct Local<'a> {
    name: &'a str,
    /// Its name in Python.
    py: String,
    /// How many loops are around it.
    depth: usize,
    kind: Kind<'a>,
    /// Whether it is the constant of its name, which the function computes for
    /// its batch. A parameter can have the same name.
    constant: bool,
}

/// What `name` is in the body of a function.
fn lookup<'l, 'a>(locals: &'l [Local<'a>], name: &str) -> Option<&'l Local<'a>> {
    let own = |l: &&Local| l.name == name && !l.constant;
    let last = locals.iter().rev().find(own);
    last.or_else(|| locals.iter().rfind(|l| l.name == name))
}

/// What the body of a function or the loss reads of the batch.
#[derive(Default)]
struct Reads<'a> {
    /// The constants that depend on the batch.
    needed: HashSet<&'a str>,
    /// Which of the sizes of the batch they and the functions that it calls
    /// need.
    sizes: [bool; 2],
    /// The other constants that those are computed from.
    fixed: HashSet<&'a str>,
}

/// The fields of a batch of tokens with their types, after its rows and
/// tokens.
const FIELDS: [(&str, DType, &str); 7] = [
    ("idx", DType::I32, ""),
    ("tgt", DType::I32, ""),
    ("mask", DType::F32, ""),
    ("adv", DType::F32, ""),
    ("reward", DType::F32, ""),
    ("image", DType::F32, ", C"),
    ("at", DType::F32, ", 3"),
];

/// What a function takes besides its parameters because a builtin in it, or
/// in a function that it calls, needs it.
#[derive(Copy, Clone, Default, PartialEq)]
struct Needs {
    /// Whether the model is in training, for `dropout`.
    training: bool,
    /// Where `arange` puts its tensor.
    device: bool,
    /// The rows and the tokens of the batch, if no parameter has them.
    sizes: [bool; 2],
}

struct Writer<'a> {
    src: &'a str,
    a: &'a Analysis,
    train: &'a TrainDecl,
    consts: HashMap<&'a str, &'a ConstDecl>,
    fns: HashMap<&'a str, &'a FnDecl>,
    models: HashMap<&'a str, &'a ModelDecl>,
    /// The names of the items in Python.
    globals: HashMap<&'a str, String>,
    /// The names of the params of each model in Python.
    attrs: HashMap<(&'a str, &'a str), String>,
    needs: HashMap<&'a str, Needs>,
    /// The constants that size a batch, its rows and its tokens, if the
    /// `data` clause names them.
    batch: [Option<&'a str>; 2],
    /// The constants that depend on those, with which of the two.
    varying: HashMap<&'a str, [bool; 2]>,
    /// The constants and the [`HELPERS`] that the file needs.
    used: HashSet<&'a str>,
    helpers: HashSet<&'static str>,
    /// Where the comments start that are written.
    seen: HashSet<u32>,
    // Of the function that is being written.
    locals: Vec<Local<'a>>,
    depth: usize,
    /// The statement, constant or param that is being written, and how many
    /// expressions are around the one that is.
    place: Span,
    around: usize,
    /// The constants of the file that no parameter may hide.
    fixed: HashSet<&'a str>,
    /// The function, unless it is the loss.
    function: Option<&'a FnDecl>,
    /// Whether names are those of the constants, as in the value of one and in
    /// the shape of a param.
    outside: bool,
    /// How it reads whether the model is in training and its device.
    training: String,
    device: String,
    /// Whether it has shape variables, so that sizes differ between calls.
    generic: bool,
    /// The name of the method that computes the loss.
    loss: String,
    /// The fields of `batch` in the loss.
    fields: Vec<(&'a str, String)>,
    errors: Vec<Diagnostic>,
    out: Vec<String>,
}

impl<'a> Writer<'a> {
    fn new(src: &'a str, a: &'a Analysis, train: &'a TrainDecl) -> Writer<'a> {
        let mut w = Writer {
            src,
            a,
            train,
            consts: HashMap::new(),
            fns: HashMap::new(),
            models: HashMap::new(),
            globals: HashMap::new(),
            attrs: HashMap::new(),
            needs: HashMap::new(),
            batch: [None; 2],
            varying: HashMap::new(),
            used: HashSet::new(),
            helpers: HashSet::new(),
            seen: HashSet::new(),
            locals: Vec::new(),
            depth: 0,
            place: Span::default(),
            around: 0,
            fixed: HashSet::new(),
            function: None,
            outside: false,
            training: String::new(),
            device: String::new(),
            generic: false,
            loss: String::new(),
            fields: Vec::new(),
            errors: Vec::new(),
            out: Vec::new(),
        };
        for item in &a.program.items {
            match item {
                Item::Const(c) => drop(w.consts.insert(&c.name.name, c)),
                Item::Fn(f) => drop(w.fns.insert(&f.name.name, f)),
                Item::Model(m) => drop(w.models.insert(&m.name.name, m)),
                Item::Optimizer(_) | Item::Train(_) => {}
            }
        }
        for c in &train.clauses {
            if let ClauseKind::Data(sources) = &c.kind
                && let ExprKind::Call(_, args) = &sources[0].1.kind
            {
                let size = |k: usize| match &args.get(k)?.value.kind {
                    ExprKind::Name(n) => Some(&**n),
                    _ => None,
                };
                // One name for both does not say which of them it is.
                if size(1) != size(2) {
                    w.batch = [size(1), size(2)];
                }
            }
        }
        // The first size of every column is the batch.
        if let Some((_, t)) = w.train.columns().next()
            && let Some(Dim::Expr(e)) = dims(t).first()
            && let ExprKind::Name(n) = &e.kind
        {
            w.batch = [Some(n), None];
        }
        for item in &a.program.items {
            if let Item::Const(c) = item {
                let name = &*c.name.name;
                let mut on = w.batch.map(|b| b == Some(name));
                if on == [false; 2] {
                    let mut names = Vec::new();
                    names_in(&c.value, &mut names);
                    for (n, _) in names {
                        on = either(on, w.varying.get(n).copied().unwrap_or_default());
                    }
                }
                if on != [false; 2] {
                    w.varying.insert(name, on);
                }
            }
        }
        w.name_items();
        w.find_needs();
        w
    }

    /// Picks the Python names of the items and of the params.
    fn name_items(&mut self) {
        let mut names: HashSet<String> = HashSet::new();
        for item in &self.a.program.items {
            let name = &*item.name().name;
            let method = self.fns.get(name).is_some_and(|f| receiver(f).is_some());
            if method || matches!(item, Item::Optimizer(_) | Item::Train(_)) {
                continue;
            }
            let py = free(name, |n| reserved(n) || names.contains(n));
            names.insert(py.clone());
            self.globals.insert(name, py);
        }
        let mut methods: Vec<(&str, &str)> = (self.fns.values())
            .filter_map(|f| Some((receiver(f)?.1, &*f.name.name)))
            .collect();
        methods.sort_unstable();
        let trained = self.trained();
        for (&model, m) in &self.models {
            let mut names: HashSet<String> = HashSet::new();
            for p in &m.params {
                let name = &*p.name.name;
                let py = free(&public(name), |n| {
                    KEYWORDS.contains(&n) || MODULE.contains(&n) || names.contains(n)
                });
                names.insert(py.clone());
                self.attrs.insert((model, name), py);
            }
            for &(_, name) in methods.iter().filter(|x| x.0 == model) {
                let py = free(&public(name), |n| {
                    let module = MODULE.contains(&n) && n != "forward";
                    KEYWORDS.contains(&n) || module || names.contains(n)
                });
                names.insert(py.clone());
                self.globals.insert(name, py);
            }
            if trained == Some(model) {
                self.loss = free("loss", |n| names.contains(n));
            }
        }
    }

    /// The model that the program trains.
    fn trained(&self) -> Option<&'a str> {
        self.train.model().map(|name| &*name.name)
    }

    /// Whether frugl ever builds `b`. It does not build the side of an `if`
    /// that is never chosen nor a loop without turns, so nobody knows what is
    /// in there.
    fn runs(&self, b: &Block) -> bool {
        let seen = |e: &Expr| {
            let mut any = false;
            walk(e, &mut |e| any |= !self.a.values(e.span).is_empty());
            any
        };
        b.stmts.is_empty()
            || b.stmts.iter().any(|s| match &s.kind {
                StmtKind::Let { value: e, .. }
                | StmtKind::Assign { value: e, .. }
                | StmtKind::For { hi: e, .. }
                | StmtKind::If { cond: e, .. } => seen(e),
                StmtKind::Return(es) => es.iter().any(seen),
            })
    }

    /// The expressions of the statements that run, without those inside
    /// other ones.
    fn values_of(&self, stmts: &'a [Stmt]) -> Vec<&'a Expr> {
        let mut values = Vec::new();
        for s in stmts {
            let blocks: Vec<&Block> = match &s.kind {
                StmtKind::Let { value, .. } | StmtKind::Assign { value, .. } => {
                    values.push(value);
                    continue;
                }
                StmtKind::Return(es) => {
                    values.extend(es);
                    continue;
                }
                StmtKind::For { lo, hi, body, .. } => {
                    values.extend([lo, hi]);
                    vec![body]
                }
                StmtKind::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    values.push(cond);
                    sides(then, otherwise).collect()
                }
            };
            for b in blocks.into_iter().filter(|b| self.runs(b)) {
                values.extend(self.values_of(&b.stmts));
            }
        }
        values
    }

    /// The functions that function `f` calls.
    fn calls(&self, stmts: &'a [Stmt]) -> Vec<&'a str> {
        let mut calls = Vec::new();
        for e in self.values_of(stmts) {
            walk(e, &mut |e| calls.extend(callee(e)));
        }
        calls
    }

    /// Finds the functions that get `training` or `device` as an argument.
    /// A method reads the first from its model, and a function with a tensor
    /// the second from that.
    fn find_needs(&mut self) {
        loop {
            let mut found = self.needs.clone();
            for (&name, f) in &self.fns {
                let body = self.values_of(&f.body.stmts);
                let mut needs = Needs {
                    sizes: self.reads(Some(f), &body).sizes,
                    ..Needs::default()
                };
                for c in self.calls(&f.body.stmts) {
                    let of = match self.fns.contains_key(c) {
                        true => self.needs.get(c).copied().unwrap_or_default(),
                        false => Needs {
                            training: c == "dropout",
                            device: matches!(c, "arange" | "zeros" | "ones" | "rand" | "randn"),
                            ..Needs::default()
                        },
                    };
                    needs.training |= of.training;
                    needs.device |= of.device;
                }
                if receiver(f).is_some() {
                    (needs.training, needs.device) = (false, false);
                }
                for (needed, b) in needs.sizes.iter_mut().zip(self.batch) {
                    *needed &= !b.is_some_and(|b| has_dim(f, b));
                }
                needs.device &= !f.params.iter().any(|p| !dims(&p.ty).is_empty());
                found.insert(name, needs);
            }
            if found == self.needs {
                return;
            }
            self.needs = found;
        }
    }

    // ---- The file ----

    fn program(&mut self, loss: &'a Expr, clause: Span, file: &str) -> String {
        let trained = self.trained();
        // The functions of the loss and those that take a model. Others
        // belong to the optimizer.
        let mut reached: HashSet<&str> = HashSet::new();
        let mut next: Vec<&str> = (self.fns.values())
            .filter(|f| receiver(f).is_some() && is_whole(f))
            .map(|f| &*f.name.name)
            .collect();
        walk(loss, &mut |e| next.extend(callee(e)));
        while let Some(name) = next.pop() {
            if let Some(f) = self.fns.get(name)
                && reached.insert(&f.name.name)
            {
                next.extend(self.calls(&f.body.stmts));
            }
        }
        let program = &self.a.program;
        let head = self.head();
        let mut functions = Vec::new();
        for item in &program.items {
            if let Item::Fn(f) = item
                && receiver(f).is_none()
                && reached.contains(&*f.name.name)
            {
                self.function(f, 0);
                functions.push(std::mem::take(&mut self.out));
            }
        }
        for item in &program.items {
            let Item::Model(m) = item else { continue };
            let model = &*m.name.name;
            let methods: Vec<&FnDecl> = (program.items.iter())
                .filter_map(|i| match i {
                    Item::Fn(f) if receiver(f).is_some_and(|r| r.1 == model) => Some(f),
                    _ => None,
                })
                .filter(|f| reached.contains(&*f.name.name))
                .collect();
            if methods.is_empty() && trained != Some(model) {
                continue;
            }
            self.class(m);
            for f in methods {
                self.out.push(String::new());
                self.function(f, 1);
            }
            if trained == Some(model) {
                self.out.push(String::new());
                self.loss(loss, clause);
            }
            functions.push(std::mem::take(&mut self.out));
        }
        self.locals.clear();
        self.fixed.clear();
        self.constants();
        let consts = std::mem::take(&mut self.out);
        for (name, text) in HELPERS.iter().rev() {
            if self.helpers.contains(name) {
                functions.insert(0, vec![text.trim_end().to_string()]);
            }
        }
        let mut out = self.docstring(trained.unwrap_or_default(), file);
        if !head.is_empty() {
            out.push(String::new());
            out.extend(head);
        }
        let math = |lines: &[String]| lines.iter().any(|l| l.contains("math."));
        out.push(String::new());
        if math(&consts) || functions.iter().any(|f| math(f)) {
            out.extend(["import math".to_string(), String::new()]);
        }
        out.extend(["import torch", "from torch import nn"].map(String::from));
        if !consts.is_empty() {
            out.push(String::new());
            out.extend(consts);
        }
        for f in functions {
            out.extend([String::new(), String::new()]);
            out.extend(f);
        }
        out.push(String::new());
        out.join("\n")
    }

    /// The first lines of the file, which say how to load the model.
    fn docstring(&self, model: &'a str, file: &str) -> Vec<String> {
        let class = &self.globals[model];
        let file = one_line(file).replace('\\', "\\\\").replace('"', "\\\"");
        let mut lines = vec![
            format!("\"\"\"The model of {file}, written by `frugl export --torch`."),
            String::new(),
            "    from safetensors.torch import load_file".into(),
            String::new(),
            format!("    model = {class}()"),
            "    model.load_state_dict(load_file(\"model.safetensors\"))".into(),
        ];
        let forward = self.fns.get("forward").and_then(|f| {
            let (at, of) = receiver(f)?;
            let args = f.params.iter().enumerate().filter(|(i, _)| *i != at);
            let mut args: Vec<&str> = args.map(|(_, p)| &*p.name.name).collect();
            args.extend(self.missing(f));
            (of == model).then(|| args.join(", "))
        });
        if let Some(args) = forward {
            lines.push(format!("    logits = model({args})"));
        }
        let args: Vec<&str> = self.fields.iter().map(|f| &*f.1).collect();
        lines.push(format!(
            "    loss = model.{}({})",
            self.loss,
            args.join(", ")
        ));
        lines.push("\"\"\"".into());
        lines
    }

    /// The comment at the start of the program.
    fn head(&mut self) -> Vec<String> {
        let mut at = 0;
        let mut head = Vec::new();
        for line in self.src.split_inclusive('\n') {
            let text = line.trim_start_matches('\u{feff}').trim();
            if !text.starts_with("//") {
                break;
            }
            self.seen.insert(at);
            at += line.len() as u32;
            head.push(comment(text));
        }
        head
    }

    /// The constants that the file reads, in the order of the program.
    fn constants(&mut self) {
        let consts: Vec<&ConstDecl> = (self.a.program.items.iter())
            .filter_map(|i| match i {
                Item::Const(c) => Some(c),
                _ => None,
            })
            .collect();
        // A constant reads only those above it.
        for c in consts.iter().rev() {
            if self.used.contains(&*c.name.name) {
                self.expr(&c.value);
            }
        }
        for c in consts {
            if !self.used.contains(&*c.name.name) {
                continue;
            }
            self.place = c.name.span;
            let (mut above, blank) = self.above(c.name.span);
            let start = line_start(self.src, c.name.span.lo as usize);
            let line = self.src[start..].lines().next().unwrap();
            let mut end = None;
            // The comment of a line with several constants is about all.
            if line.matches("const ").count() == 1 {
                end = self.after(c.value.span);
            } else if let Some(at) = line.find("//")
                && self.seen.insert((start + at) as u32)
            {
                above.push(comment(&line[at..]));
            }
            if blank && !self.out.is_empty() {
                self.out.push(String::new());
            }
            self.out.extend(above);
            let value = self.expr(&c.value);
            let name = &self.globals[&*c.name.name];
            self.line(0, format!("{name} = {value}"), end);
        }
    }

    fn class(&mut self, m: &'a ModelDecl) {
        let model = &*m.name.name;
        self.locals.clear();
        let (above, _) = self.above(m.name.span);
        self.out.extend(above);
        self.out
            .push(format!("class {}(nn.Module):", self.globals[model]));
        self.out.push("    def __init__(self):".into());
        self.out.push("        super().__init__()".into());
        for p in &m.params {
            self.place = p.name.span;
            let (above, blank) = self.above(p.name.span);
            if blank {
                self.out.push(String::new());
            }
            self.out
                .extend(above.iter().map(|c| format!("        {c}")));
            let end = self.after(p.from.as_ref().map_or(p.init.span, |f| f.1));
            let shape: Vec<String> = (dims(&p.ty).iter())
                .map(|d| match d {
                    Dim::Expr(e) => self.expr(e),
                    Dim::Pack(_) => unreachable!("a param has every size"),
                })
                .collect();
            // A scalar has the shape `()`.
            let shape = match shape.is_empty() {
                true => "()".into(),
                false => shape.join(", "),
            };
            let init = match &p.init.kind {
                ExprKind::Call(f, args) if f.name == "normal" => {
                    format!(
                        "torch.randn({shape}) * {}",
                        self.prec(&args[0].value, MUL + 1)
                    )
                }
                ExprKind::Call(f, args) if f.name == "uniform" => format!(
                    "(2 * torch.rand({shape}) - 1) * {}",
                    self.prec(&args[0].value, MUL + 1)
                ),
                ExprKind::Name(n) if n == "zeros" || n == "ones" => format!("torch.{n}({shape})"),
                _ => {
                    let v = self.expr(&p.init);
                    let float = match &p.init.kind {
                        ExprKind::Neg(e) => &e.kind,
                        e => e,
                    };
                    // PyTorch makes integers of a whole number.
                    let v = match float {
                        ExprKind::Float(_) => v,
                        _ => format!("float({v})"),
                    };
                    match dims(&p.ty).is_empty() {
                        true => format!("torch.full((), {v})"),
                        false => format!("torch.full(({shape},), {v})"),
                    }
                }
            };
            let name = &self.attrs[&(model, &*p.name.name)];
            let frozen = self.trained() == Some(model) && self.is_frozen(&p.name.name);
            let keeps = if frozen { ", requires_grad=False" } else { "" };
            self.line(2, format!("self.{name} = nn.Parameter({init}{keeps})"), end);
        }
        if let Some(p) = m.params.last() {
            self.below(p.from.as_ref().map_or(p.init.span, |f| f.1).hi, 2);
        }
    }

    fn function(&mut self, f: &'a FnDecl, indent: usize) {
        self.locals.clear();
        self.function = Some(f);
        self.place = f.name.span;
        self.fixed = self.reads(Some(f), &self.values_of(&f.body.stmts)).fixed;
        self.depth = 0;
        self.generic = !f.generics.is_empty();
        let method = receiver(f);
        let needs = self.needs[&*f.name.name];
        let mut args = Vec::new();
        if let Some((at, model)) = method {
            self.locals.push(Local {
                name: &f.params[at].name.name,
                py: "self".into(),
                depth: 0,
                kind: Kind::Model(model),
                constant: false,
            });
            args.push("self".to_string());
        }
        let mut types = Vec::new();
        for (i, p) in f.params.iter().enumerate() {
            if method.is_none_or(|(at, _)| at != i) {
                let py = self.bind(&p.name.name, Kind::of(&p.ty), true);
                types.push(format!("{py}: {}", print::ty(&p.ty)));
                args.push(py);
            }
        }
        for b in self.missing(f) {
            let py = self.bind_constant(b, Kind::Whole);
            types.push(format!("{py}: int"));
            args.push(py);
        }
        let tensor = f.params.iter().find(|p| !dims(&p.ty).is_empty());
        self.device = match (tensor, method) {
            (Some(p), _) => format!("{}.device", self.local(&p.name.name).unwrap().py),
            (None, Some((_, m))) => {
                let first = self.models[m].params.first();
                first.map_or("None".into(), |p| {
                    format!("self.{}.device", self.attrs[&(m, &*p.name.name)])
                })
            }
            (None, None) => "device".into(),
        };
        self.training = match method {
            Some(_) => "self.training".into(),
            None => "training".into(),
        };
        args.extend(needs.training.then(|| "training".into()));
        args.extend(needs.device.then(|| "device".into()));
        let pad = "    ".repeat(indent);
        let (above, _) = self.above(f.name.span);
        let above = above.iter().map(|c| format!("{pad}{c}"));
        self.out.extend(above.map(|c| c.trim_end().to_string()));
        let name = &self.globals[&*f.name.name];
        self.line(indent, format!("def {name}({}):", args.join(", ")), None);
        let ret = (!f.ret.is_empty()).then(|| {
            let rs: Vec<String> = f.ret.iter().map(print::ty).collect();
            rs.join(", ")
        });
        self.types(indent + 1, types, ret);
        self.sizes(indent + 1, f);
        let ret = f
            .ret
            .first()
            .filter(|t| f.ret.len() == 1 && dims(t).is_empty());
        self.block(&f.body, indent + 1, ret);
    }

    /// The method that computes the loss of a batch.
    fn loss(&mut self, loss: &'a Expr, clause: Span) {
        self.locals.clear();
        self.depth = 0;
        self.generic = false;
        self.locals.push(Local {
            name: "model",
            py: "self".into(),
            depth: 0,
            kind: Kind::Model(self.trained().unwrap_or_default()),
            constant: false,
        });
        self.function = None;
        self.place = loss.span;
        let reads = self.reads(None, &[loss]);
        self.fixed = reads.fixed;
        let mut read = HashSet::new();
        walk(loss, &mut |e| {
            if let ExprKind::Field(x, f) = &e.kind
                && matches!(&x.kind, ExprKind::Name(n) if n == "batch")
            {
                read.insert(&*f.name);
            }
        });
        let each = self.each_answer(loss);
        if each.is_some() {
            read.insert("mask");
        }
        let mut types = Vec::new();
        let columns = self.train.columns().map(|(name, t)| {
            let TypeKind::Tensor { dtype, .. } = &t.kind else {
                unreachable!("a column is a tensor")
            };
            (&*name.name, *dtype, print::ty(t))
        });
        let mut fields: Vec<_> = columns.collect();
        if fields.is_empty() {
            let of = |more| match self.batch {
                [Some(b), Some(t)] => format!("[{b}, {t}{more}]"),
                _ => String::new(),
            };
            fields.extend(
                FIELDS.map(|(name, dtype, more)| (name, dtype, format!("{dtype}{}", of(more)))),
            );
        }
        fields.retain(|f| read.contains(f.0));
        for (field, dtype, ty) in fields {
            let py = self.bind(field, Kind::Tensor(dtype), false);
            // The program calls it `batch.idx`, so `idx` is something else.
            self.locals.last_mut().unwrap().name = "";
            types.push(format!("{py}: {ty}"));
            self.fields.push((field, py));
        }
        self.device = match self.fields.first() {
            Some((_, py)) => format!("{py}.device"),
            None => "None".into(),
        };
        self.training = "self.training".into();
        let (above, _) = self.above(clause);
        let end = self.after(loss.span);
        self.out.extend(above.iter().map(|c| format!("    {c}")));
        let args: Vec<&str> = self.fields.iter().map(|f| &*f.1).collect();
        self.out
            .push(format!("    def {}(self, {}):", self.loss, args.join(", ")));
        self.types(2, types, None);
        // The sizes of the batch, as a function reads those of its arguments.
        if let Some(from) = self.fields.first().map(|f| f.1.clone()) {
            let mut read = Vec::new();
            for (k, b) in self.batch.into_iter().enumerate() {
                if let Some(b) = b.filter(|_| reads.sizes[k]) {
                    read.push((self.bind_constant(b, Kind::Whole), k));
                }
            }
            match &read[..] {
                [] => {}
                [(b, _), (t, _)] => {
                    self.out
                        .push(format!("        {b}, {t} = {from}.shape[:2]"));
                }
                [(b, k), ..] => self.out.push(format!("        {b} = {from}.shape[{k}]")),
            }
            self.derive(2, &reads.needed);
        }
        for c in self.inside(loss.span) {
            self.out.push(format!("        {c}"));
        }
        let value = self.expr(each.unwrap_or(loss));
        if each.is_none() {
            self.line(2, format!("return {value}"), end);
            return;
        }
        let each = self.bind("each", Kind::Tensor(DType::F32), false);
        let mask = self.fields.iter().find(|f| f.0 == "mask").unwrap();
        let mean = format!("return ({each} * {0}).sum() / {0}.sum()", mask.1);
        self.line(2, format!("{each} = {value}"), end);
        self.out
            .push("        # The mean over the targets in the answers.".into());
        self.line(2, mean, None);
    }

    /// The value for each target whose `mean` is the loss, if the data is
    /// `lines(...)`. That mean counts only the answers, though the program does
    /// not say so there.
    fn each_answer(&self, loss: &'a Expr) -> Option<&'a Expr> {
        let lines = self.train.clauses.iter().any(|c| match &c.kind {
            ClauseKind::Data(sources) => callee(&sources[0].1) == Some("lines"),
            _ => false,
        });
        mean_of(loss).filter(|_| lines)
    }

    /// The rows and the tokens of the batch that `f` gets from its caller.
    fn missing(&self, f: &FnDecl) -> Vec<&'a str> {
        let sizes = self.needs[&*f.name.name].sizes;
        let all = self.batch.into_iter().zip(sizes);
        all.filter_map(|(b, needed)| b.filter(|_| needed)).collect()
    }

    /// What `values`, the body of `f` or the loss, read of the batch. A
    /// constant that is a dim of `f` comes from there and needs no others.
    fn reads(&self, f: Option<&'a FnDecl>, values: &[&'a Expr]) -> Reads<'a> {
        let mut reads = Reads::default();
        let mut names = Vec::new();
        for e in values {
            let mut read = Vec::new();
            names_in(e, &mut read);
            // The body can have a name of its own there, a constant can not.
            read.retain(|(n, span)| !span.in_part() && !f.is_some_and(|f| hides(f, n)));
            read.retain(|(n, _)| self.varying.contains_key(n));
            names.extend(read);
            // A param is there for the largest batch, so reading it whole
            // reads the size of this one.
            let mut indexed = HashSet::new();
            walk(e, &mut |e| {
                reads.sizes = either(reads.sizes, self.needs_of(callee(e)).sizes);
                for d in self.defaults(e) {
                    names_in(d, &mut names);
                }
                let (x, items) = match &e.kind {
                    ExprKind::Index(x, items) => (&**x, &items[..]),
                    ExprKind::Field(..) if !indexed.contains(&e.span) => (e, &[][..]),
                    _ => return,
                };
                if let ExprKind::Field(_, param) = &x.kind {
                    indexed.insert(x.span);
                    for model in self.models.keys() {
                        for (_, dim) in self.cuts(model, &param.name, items) {
                            names_in(dim, &mut names);
                        }
                    }
                }
            });
        }
        while let Some((n, _)) = names.pop() {
            let Some(c) = self.consts.get(n) else {
                continue;
            };
            if !self.varying.contains_key(n) {
                reads.fixed.insert(n);
            } else if reads.needed.insert(n) {
                if let Some(k) = self.batch.iter().position(|b| *b == Some(n)) {
                    reads.sizes[k] = true;
                } else if !f.is_some_and(|f| has_dim(f, n)) {
                    names_in(&c.value, &mut names);
                }
            }
        }
        reads
    }

    /// The defaults that the call `e` of a function of the program takes.
    fn defaults(&self, e: &Expr) -> Vec<&'a Expr> {
        let (f, x, args) = match &e.kind {
            ExprKind::Call(f, args) => (f, None, args),
            ExprKind::Method(x, f, args) => (f, Some((None, x.span)), args),
            _ => return Vec::new(),
        };
        let Some(f) = self.fns.get(&*f.name).copied() else {
            return Vec::new();
        };
        let args = args.iter().map(|a| (a.name.as_ref(), a.value.span));
        let given: Vec<_> = x.into_iter().chain(args).collect();
        let order = filled(f, &given, e.span).unwrap_or_default();
        let unfilled = f.params.iter().zip(order).filter(|(_, i)| i.is_none());
        unfilled.filter_map(|(p, _)| p.default.as_ref()).collect()
    }

    /// What function `f` of the program needs besides its parameters.
    fn needs_of(&self, f: Option<&str>) -> Needs {
        let needs = f.and_then(|f| self.needs.get(f));
        needs.copied().unwrap_or_default()
    }

    /// Param `name` of `model`.
    fn param_of(&self, model: &str, name: &str) -> Option<&'a ParamDecl> {
        let mut params = self.models.get(model)?.params.iter();
        params.find(|p| p.name.name == name)
    }

    /// The axes of param `name` of `model`, read at `items`, that the program
    /// sizes by the batch and that the items do not bound, with their size.
    fn cuts(&self, model: &str, name: &str, items: &[IndexItem]) -> Vec<(usize, &'a Expr)> {
        let Some(p) = self.param_of(model, name) else {
            return Vec::new();
        };
        let mut cuts = Vec::new();
        for (k, d) in dims(&p.ty).iter().enumerate() {
            let Dim::Expr(e) = d else { continue };
            let mut names = Vec::new();
            names_in(e, &mut names);
            let bounded = match items.get(k) {
                None => false,
                Some(IndexItem::Expr(at)) => !self.is_negative(at),
                Some(IndexItem::Range(lo, hi)) => {
                    hi.is_some() && !lo.iter().chain(hi).any(|e| self.is_negative(e))
                }
            };
            if !bounded && names.iter().any(|n| self.varying.contains_key(n.0)) {
                cuts.push((k, e));
            }
        }
        cuts
    }

    /// Whether the index or the exponent `e` is negative.
    fn is_negative(&self, e: &Expr) -> bool {
        let negative = |v: &Value| matches!(v, Value::Number(n) if n.starts_with('-'));
        let value = match &e.kind {
            ExprKind::Name(n) if lookup(&self.locals, n).is_none() => self.consts.get(&**n),
            _ => None,
        };
        matches!(e.kind, ExprKind::Neg(_))
            || self.a.values(e.span).iter().any(negative)
            || value.is_some_and(|c| self.a.values(c.value.span).iter().any(negative))
    }

    /// Computes those of the constants `needed` that are no locals yet.
    fn derive(&mut self, indent: usize, needed: &HashSet<&str>) {
        let program = &self.a.program;
        for item in &program.items {
            if let Item::Const(c) = item
                && needed.contains(&*c.name.name)
                && self.constant(&c.name.name).is_none()
            {
                let (value, kind) = (self.constant_expr(&c.value), self.kind(&c.value));
                let py = self.bind_constant(&c.name.name, kind);
                self.line(indent, format!("{py} = {value}"), None);
            }
        }
    }

    /// Reads the sizes that the body of `f` uses from the shapes of its
    /// parameters: its shape variables and the constants that depend on the
    /// batch.
    fn sizes(&mut self, indent: usize, f: &'a FnDecl) {
        let (values, shaped) = (self.values_of(&f.body.stmts), shaped(f));
        let mut names = Vec::new();
        values.iter().for_each(|e| names_in(e, &mut names));
        let reads = self.reads(Some(f), &values);
        let batch = self.batch.into_iter().zip(reads.sizes);
        let batch = batch.filter_map(|(b, read)| b.filter(|_| read));
        let generics = f.generics.iter().filter(|g| !g.pack);
        let generics = generics.map(|g| &*g.name.name);
        let mut todo: Vec<&str> = generics
            .filter(|g| names.iter().any(|n| n.0 == *g))
            .collect();
        for n in reads.needed.iter().copied().chain(batch) {
            if !hides(f, n) && self.constant(n).is_none() && !todo.contains(&n) {
                todo.push(n);
            }
        }
        for (param, dims) in shaped {
            let pack = matches!(dims.first(), Some(Dim::Pack(_)));
            let mut found: Vec<(usize, &str)> = Vec::new();
            for (k, d) in dims.iter().enumerate() {
                if let Dim::Expr(e) = d
                    && let ExprKind::Name(n) = &e.kind
                    && let Some(at) = todo.iter().position(|t| t == n)
                {
                    found.push((k, todo.remove(at)));
                }
            }
            if found.is_empty() {
                continue;
            }
            let from = self.local(param).unwrap().py.clone();
            let py: Vec<String> = (found.iter())
                .map(|&(_, n)| match hides(f, n) {
                    true => self.bind(n, Kind::Whole, true),
                    false => self.bind_constant(n, Kind::Whole),
                })
                .collect();
            let first = found.iter().enumerate().all(|(i, f)| i == f.0);
            let n = found.len();
            let value = match found[..] {
                _ if first && !pack && n > 1 && n == dims.len() => format!("{from}.shape"),
                _ if first && !pack && n > 1 => format!("{from}.shape[:{n}]"),
                _ => {
                    let axis = |k: usize| match pack {
                        true => k as i64 - dims.len() as i64,
                        false => k as i64,
                    };
                    let each = found.iter().map(|f| format!("{from}.shape[{}]", axis(f.0)));
                    each.collect::<Vec<_>>().join(", ")
                }
            };
            self.line(indent, format!("{} = {value}", py.join(", ")), None);
        }
        self.derive(indent, &reads.needed);
    }

    // ---- Statements ----

    /// Writes the statements of `b`. `ret` is the type of the function if it
    /// returns a scalar.
    fn block(&mut self, b: &'a Block, indent: usize, ret: Option<&TypeExpr>) {
        let mark = self.locals.len();
        let pad = "    ".repeat(indent);
        for (i, s) in b.stmts.iter().enumerate() {
            self.place = s.span;
            let (above, blank) = self.above(s.span);
            if blank && i > 0 {
                self.out.push(String::new());
            }
            let above = above.iter().map(|c| format!("{pad}{c}"));
            self.out.extend(above.map(|c| c.trim_end().to_string()));
            if !matches!(s.kind, StmtKind::For { .. } | StmtKind::If { .. }) {
                let inside = self.inside(s.span);
                self.out.extend(inside.iter().map(|c| format!("{pad}{c}")));
            }
            let end = self.after(s.span);
            match &s.kind {
                StmtKind::Let {
                    name, more, value, ..
                } if !more.is_empty() => {
                    let text = self.expr(value);
                    let mut pys = Vec::new();
                    for name in std::iter::once(name).chain(more) {
                        let kind = match self.a.values(name.span) {
                            [Value::Tensor { ty, .. }] => Kind::Tensor(ty.dtype),
                            _ => Kind::Mixed,
                        };
                        pys.push(self.bind(&name.name, kind, false));
                    }
                    self.line(indent, format!("{} = {text}", pys.join(", ")), end);
                }
                StmtKind::Let {
                    name, ty, value, ..
                } => {
                    let scalar = ty.as_ref().filter(|t| dims(t).is_empty());
                    let text = self.scalar(value, scalar);
                    let kind = scalar.map_or_else(|| self.kind(value), Kind::of);
                    let shape = self.shape(name.span);
                    let py = self.bind(&name.name, kind, false);
                    self.assign(indent, format!("{py} = {text}"), end, shape);
                }
                StmtKind::Assign { name, value } => {
                    let local = self.local(&name.name).expect("frugl checked the name");
                    let (py, number) = (local.py.clone(), local.kind.is_number());
                    let shape = self.shape(value.span);
                    let text = self.expr(value);
                    let text = match self.number(value) {
                        Some(_) if !number => format!("torch.full_like({py}, {text})"),
                        _ => text,
                    };
                    self.assign(indent, format!("{py} = {text}"), end, shape);
                    let kind = self.kind(value);
                    // A number that becomes a tensor stays one.
                    if number && !kind.is_number() {
                        let of = self.locals.iter_mut().rfind(|l| l.py == py);
                        of.expect("it was just read").kind = kind;
                    }
                }
                StmtKind::If { .. } => self.choice(s, "if", indent, end, ret),
                StmtKind::Return(es) => {
                    let texts: Vec<String> = es.iter().map(|e| self.scalar(e, ret)).collect();
                    self.line(indent, format!("return {}", texts.join(", ")), end);
                }
                StmtKind::For { var, lo, hi, body } => {
                    let hi = self.expr(hi);
                    let range = match lo.kind {
                        ExprKind::Int(0) => hi,
                        _ => format!("{}, {hi}", self.expr(lo)),
                    };
                    let end = self.after(start_of(body)).or(end);
                    self.deeper(s.span);
                    let py = self.bind(&var.name, Kind::Whole, false);
                    self.line(indent, format!("for {py} in range({range}):"), end);
                    self.inner(body, indent + 1, ret);
                    self.locals.pop();
                    self.depth -= 1;
                }
            }
        }
        if let Some(last) = b.stmts.last() {
            self.below(last.span.hi, indent);
        }
        self.locals.truncate(mark);
    }

    fn too_long(&mut self, span: Span) {
        let msg = "this is too long for Python, split it with `let`";
        self.errors.push(Diagnostic::new(span, msg));
    }

    /// Goes into a loop or an `if` at `span`.
    fn deeper(&mut self, span: Span) {
        self.depth += 1;
        if self.depth == BLOCKS + 1 {
            let msg = format!(
                "Python takes at most {BLOCKS} loops in each other, move this block to a function"
            );
            self.errors.push(Diagnostic::new(span, msg));
        }
    }

    /// Writes the `if` statement `s`, which starts with `word`. A frugl name
    /// ends with its block, so each block has a depth of its own.
    fn choice(
        &mut self,
        s: &'a Stmt,
        word: &str,
        indent: usize,
        end: Option<String>,
        ret: Option<&TypeExpr>,
    ) {
        let StmtKind::If {
            cond,
            then,
            otherwise,
        } = &s.kind
        else {
            unreachable!("called for an `if`")
        };
        let pad = "    ".repeat(indent);
        let end = self.after(start_of(then)).or(end);
        self.out.extend(end.map(|c| format!("{pad}{c}")));
        let cond = self.expr(cond);
        self.out.push(format!("{pad}{word} {cond}:"));
        self.deeper(s.span);
        self.inner(then, indent + 1, ret);
        self.depth -= 1;
        let Some(b) = otherwise else { return };
        // The block of an `else if` has no brace.
        if let [s] = &b.stmts[..]
            && s.span.hi == b.span.hi
            && self.runs(b)
        {
            return self.choice(s, "elif", indent, None, ret);
        }
        self.out.push(format!("{pad}else:"));
        self.deeper(s.span);
        self.inner(b, indent + 1, ret);
        self.depth -= 1;
    }

    /// Writes the block of a loop or of an `if`. One that frugl never built
    /// raises, as in a batch of another size it could be chosen.
    fn inner(&mut self, b: &'a Block, indent: usize, ret: Option<&TypeExpr>) {
        let pad = "    ".repeat(indent);
        if !self.runs(b) {
            let (src, lo, _) = self.at(b.span);
            let line = src[..lo].matches('\n').count() + 1;
            self.out.push(format!(
                "{pad}raise NotImplementedError(\"frugl never runs the block at line {line} of the program\")"
            ));
            return;
        }
        if b.stmts.is_empty() {
            self.below(start_of(b).hi, indent);
            self.out.push(format!("{pad}pass"));
        }
        self.block(b, indent, ret);
    }

    /// Writes an assignment with the comment of the program or else the
    /// shape of the value.
    fn assign(&mut self, indent: usize, text: String, end: Option<String>, shape: Option<String>) {
        // A shape that does not fit next to the code is not worth a line.
        let fits = |s: &String| 4 * indent + text.len() + s.len() + 2 <= WIDTH;
        let end = end.or_else(|| shape.filter(fits));
        self.line(indent, text, end);
    }

    /// The shape of the value at `span` as a comment, unless it is a scalar
    /// or differs between calls.
    fn shape(&self, span: Span) -> Option<String> {
        let [Value::Tensor { ty, names }] = self.a.values(span) else {
            return None;
        };
        if names.is_empty() || self.generic {
            return None;
        }
        // A size without a name may be that of a batch, which can change.
        let sizes = names.iter().zip(&ty.shape);
        let sizes = sizes.map(|(n, &s)| n.clone().or((s == 1).then(|| "1".into())));
        Some(format!(
            "# [{}]",
            sizes.collect::<Option<Vec<_>>>()?.join(", ")
        ))
    }

    /// Declares `name` and returns its name in Python. A frugl name ends with
    /// its loop and shows the outer one again. Python has no such scopes, so
    /// a name in a loop that hides another one gets a new one.
    fn bind(&mut self, name: &'a str, kind: Kind<'a>, param: bool) -> String {
        self.declare(name, kind, param, false)
    }

    /// Declares the constant `name`, which the function computes itself.
    fn bind_constant(&mut self, name: &'a str, kind: Kind<'a>) -> String {
        self.declare(name, kind, true, true)
    }

    fn declare(&mut self, name: &'a str, kind: Kind<'a>, param: bool, constant: bool) -> String {
        let depth = self.depth;
        // The tensor whose device the function reads stays a tensor.
        let device = self.device.strip_suffix(".device");
        let taken = |n: &str| {
            // A parameter hides the constant of its name in the whole function,
            // as in frugl, and other locals only from their line on.
            let global = self.globals.iter().any(|(g, py)| {
                let method = self.fns.get(g).is_some_and(|f| receiver(f).is_some());
                py == n && !method && !(param && *g == name && !self.fixed.contains(name))
            });
            let local = |l: &Local| {
                l.py == n && !(l.depth == depth && l.name == name && l.constant == constant)
            };
            let device = kind.is_number() && device == Some(n);
            // The function's own size of that name is still to come.
            let own = constant && self.function.is_some_and(|f| hides(f, n));
            reserved(n) || global || device || own || self.locals.iter().any(local)
        };
        let py = free(name, taken);
        self.locals.push(Local {
            name,
            py: py.clone(),
            depth,
            kind,
            constant,
        });
        py
    }

    fn local(&self, name: &str) -> Option<&Local<'a>> {
        lookup(&self.locals, name)
    }

    /// The constant `name` as the function computes it for its batch.
    fn constant(&self, name: &str) -> Option<&Local<'a>> {
        self.locals.iter().find(|l| l.constant && l.name == name)
    }

    // ---- Expressions ----

    /// Whether `e` is a number and, if so, whether it is an integer.
    fn number(&mut self, e: &Expr) -> Option<bool> {
        let kind = self.kind(e);
        if kind == Kind::Mixed {
            let msg = "this is a number in one call or turn and a tensor in another, \
                       PyTorch needs one of them";
            self.errors.push(Diagnostic::new(e.span, msg));
        }
        kind.is_number().then_some(kind == Kind::Whole)
    }

    fn kind(&self, e: &Expr) -> Kind<'a> {
        let all = self.a.values(e.span);
        let whole = |v: &Value| matches!(v, Value::Number(n) if n.parse::<i64>().is_ok());
        match (all, &e.kind) {
            // A model has no value of its own.
            ([], ExprKind::Name(n)) => self.local(n).map_or(Kind::Mixed, |l| l.kind),
            ([], _) => Kind::Mixed,
            ([Value::Tensor { ty, .. }, rest @ ..], _) => {
                let same =
                    |v: &Value| matches!(v, Value::Tensor { ty: t, .. } if t.dtype == ty.dtype);
                match rest.iter().all(same) {
                    true => Kind::Tensor(ty.dtype),
                    false => Kind::Mixed,
                }
            }
            _ if all.iter().any(|v| matches!(v, Value::Tensor { .. })) => Kind::Mixed,
            _ if all.iter().all(whole) => Kind::Whole,
            _ => Kind::Fraction,
        }
    }

    /// The largest size of the number `e` if it has no fraction in any call
    /// or turn.
    fn whole_size(&self, e: &Expr) -> Option<u64> {
        let sizes = self.a.values(e.span).iter().map(|v| match v {
            Value::Number(n) => n.parse::<i64>().ok().map(i64::unsigned_abs),
            Value::Tensor { .. } => None,
        });
        sizes.collect::<Option<Vec<u64>>>()?.into_iter().max()
    }

    /// Whether the number `e` is a condition such as `l > 1`.
    fn is_condition(&self, e: &Expr) -> bool {
        let is = |v: &Value| matches!(v, Value::Number(n) if n == "true" || n == "false");
        self.a.values(e.span).iter().all(is)
    }

    /// The name of the model that `e` is.
    fn model(&self, e: &Expr) -> Option<&'a str> {
        match self.kind(e) {
            Kind::Model(m) => Some(m),
            _ => None,
        }
    }

    /// Whether the program trains param `name` not.
    fn is_frozen(&self, name: &str) -> bool {
        self.train.clauses.iter().any(|c| match &c.kind {
            ClauseKind::Freeze(all) => all.iter().any(|p| glob(&p.name, name)),
            _ => false,
        })
    }

    /// `e` as a tensor if it is a number where the program has the scalar
    /// type `ty`.
    fn scalar(&mut self, e: &'a Expr, ty: Option<&TypeExpr>) -> String {
        match ty.map(|t| &t.kind) {
            Some(TypeKind::Tensor { dtype, .. }) if self.number(e).is_some() => match dtype {
                DType::I32 => format!("torch.tensor({})", self.whole(e)),
                DType::F32 => format!("torch.tensor({})", self.float(e)),
                d => format!("torch.tensor({}).{}()", self.float(e), cast(*d)),
            },
            _ => self.expr(e),
        }
    }

    /// The number `e` as a float.
    fn float(&mut self, e: &'a Expr) -> String {
        let text = self.expr(e);
        match (self.number(e), &e.kind) {
            (Some(true), ExprKind::Int(_)) => format!("{text}.0"),
            (Some(true), _) => format!("float({text})"),
            _ => text,
        }
    }

    /// The number `e`, which has no fraction, as an integer.
    fn whole(&mut self, e: &'a Expr) -> String {
        let text = self.expr(e);
        match self.number(e) {
            Some(false) => format!("int({text})"),
            _ => text,
        }
    }

    /// `e` in the value of a constant or in the shape of a param.
    fn constant_expr(&mut self, e: &'a Expr) -> String {
        let inside = std::mem::replace(&mut self.outside, true);
        let text = self.expr(e);
        self.outside = inside;
        text
    }

    /// The local that `name` is.
    fn named(&self, name: &str) -> Option<&Local<'a>> {
        match self.outside {
            true => self.constant(name),
            false => self.local(name),
        }
    }

    fn expr(&mut self, e: &'a Expr) -> String {
        self.prec(e, OR)
    }

    /// `e` where at least precedence `min` is needed. Python's operators
    /// bind as those of frugl do.
    fn prec(&mut self, e: &'a Expr, min: u8) -> String {
        self.around += 1;
        if self.around == NESTED + 1 {
            self.too_long(self.place);
        }
        let (text, level) = self.text(e);
        self.around -= 1;
        match level < min {
            true => format!("({text})"),
            false => text,
        }
    }

    /// The value of the computed number `e` if it is infinite or no number,
    /// for which Python has an exception.
    fn not_finite(&self, e: &Expr) -> Option<(String, u8)> {
        let computed = matches!(
            e.kind,
            ExprKind::Binary(..) | ExprKind::Call(..) | ExprKind::Method(..)
        );
        let (first, rest) = self.a.values(e.span).split_first().filter(|_| computed)?;
        let Value::Number(n) = first else { return None };
        let (text, level) = match n.as_str() {
            "inf" => ("math.inf", POSTFIX),
            "-inf" => ("-math.inf", UNARY),
            "NaN" => ("math.nan", POSTFIX),
            _ => return None,
        };
        let same = |v: &Value| matches!(v, Value::Number(m) if m == n);
        rest.iter().all(same).then(|| (text.into(), level))
    }

    /// `e` and its precedence.
    fn text(&mut self, e: &'a Expr) -> (String, u8) {
        if let Some(text) = self.not_finite(e) {
            return text;
        }
        let text = match &e.kind {
            ExprKind::Int(v) => v.to_string(),
            ExprKind::Float(v) if v.is_infinite() => "math.inf".into(),
            ExprKind::Float(v) => format!("{v:?}"),
            ExprKind::Str(_) => unreachable!("strings are only in clauses"),
            ExprKind::Name(n) => match self.named(n) {
                Some(l) => l.py.clone(),
                None if self.consts.contains_key(&**n) && !e.span.in_part() => {
                    self.used.insert(n);
                    self.globals[&**n].clone()
                }
                None => match n.as_str() {
                    "true" => "True".into(),
                    "false" => "False".into(),
                    _ => "math.pi".into(),
                },
            },
            ExprKind::Neg(x) => format!("-{}", self.prec(x, UNARY)),
            ExprKind::Not(x) if self.is_mask(x) => {
                let x = self.mask(x, UNARY);
                return (format!("~{x}"), UNARY);
            }
            ExprKind::Not(x) => return (format!("not {}", self.prec(x, NOT)), NOT),
            // `&` and `|` of PyTorch join tensors and bind tighter than
            // comparisons, so those get brackets. Conditions on numbers before
            // the first tensor keep `and` or `or`. Python then skips the rest
            // where frugl does, as in `l + 1 < L and x > m.w[l + 1]`.
            ExprKind::Binary(op @ (BinOp::And | BinOp::Or), l, _) if self.is_mask(l) => {
                let (symbol, own) = match op {
                    BinOp::And => (" & ", AND),
                    _ => (" | ", OR),
                };
                let sides = chain(e);
                let first = sides.iter().position(|x| self.is_mask(x));
                let (numbers, tensors) = sides.split_at(first.expect("one side is a tensor"));
                let tensors: Vec<String> = tensors.iter().map(|&x| self.prec(x, ADD)).collect();
                let tensors = tensors.join(symbol);
                if numbers.is_empty() {
                    return (tensors, OR);
                }
                let mut all: Vec<String> = numbers.iter().map(|&x| self.prec(x, own + 1)).collect();
                all.push(format!("({tensors})"));
                return (all.join(&format!(" {} ", op.symbol())), own);
            }
            ExprKind::Binary(op, l, r) => {
                if matches!(op, BinOp::And | BinOp::Or)
                    && self.a.values(r.span).is_empty()
                    && !self.is_plain(r)
                {
                    let msg = format!(
                        "frugl never reads this side of `{}`, so PyTorch cannot get it, leave it out",
                        op.symbol()
                    );
                    self.errors.push(Diagnostic::new(r.span, msg));
                    return ("None".into(), POSTFIX);
                }
                let level = level(e);
                let (lmin, rmin) = match level {
                    CMP => (ADD, ADD),
                    POW => (POSTFIX, UNARY),
                    _ => (level, level + 1),
                };
                let whole = self.kind(l) == Kind::Whole && self.kind(r) == Kind::Whole;
                let symbol = match op {
                    BinOp::Div if whole => "//",
                    _ => op.symbol(),
                };
                // `a * b @ c` is right in Python too but hard to read.
                let lmin = match (op, &l.kind) {
                    (BinOp::MatMul, ExprKind::Binary(BinOp::Mul | BinOp::Div, ..)) => POSTFIX,
                    _ => lmin,
                };
                let (l, r) = (self.prec(l, lmin), self.prec(r, rmin));
                return (format!("{l} {symbol} {r}"), level);
            }
            ExprKind::Cast(x, d) if self.number(x).is_some() => match (self.whole_size(x), d) {
                (Some(0..=EXACT), DType::I32) => return self.text(x),
                (_, DType::Bool | DType::I32 | DType::I8) if self.is_condition(x) => {
                    let to = if *d == DType::Bool { "bool" } else { "int" };
                    format!("{to}({})", self.expr(x))
                }
                (Some(0..=EXACT), DType::F32) => format!("float({})", self.expr(x)),
                (Some(_), DType::Bool) => format!("bool({})", self.expr(x)),
                (Some(_), DType::I32) => {
                    format!("min(max({}, -(2**31)), 2**31 - 1)", self.expr(x))
                }
                (Some(_), DType::I8) => format!("min(max({}, -128), 127)", self.expr(x)),
                // A tensor holds the value that frugl gives the number. It is on
                // the CPU, since one on the device "meta" has no value.
                _ => {
                    let x = format!("torch.tensor({}, device=\"cpu\")", self.expr(x));
                    let whole = |low, high| {
                        format!("int({x}.nan_to_num(0.0).double().clamp({low}, {high}))")
                    };
                    match d {
                        DType::I32 => whole("-(2**31)", "2**31 - 1"),
                        DType::I8 => whole("-128", "127"),
                        d => format!("{x}.{}().item()", cast(*d)),
                    }
                }
            },
            // PyTorch keeps the low bits of what does not fit.
            ExprKind::Cast(x, DType::I8) if self.kind(x) != Kind::Tensor(DType::Bool) => {
                format!("{}.clamp(-128, 127).char()", self.prec(x, POSTFIX))
            }
            ExprKind::Cast(x, DType::I32) if self.kind(x).is_float() => {
                format!("{}({})", self.helper("as_int"), self.expr(x))
            }
            ExprKind::Cast(x, d) => format!("{}.{}()", self.prec(x, POSTFIX), cast(*d)),
            ExprKind::Call(f, args) => {
                let args = args.iter().map(|a| (a.name.as_ref(), &a.value));
                return self.call(f, args.collect());
            }
            ExprKind::Method(x, f, args) => {
                let args = args.iter().map(|a| (a.name.as_ref(), &a.value));
                return self.call(f, std::iter::once((None, &**x)).chain(args).collect());
            }
            ExprKind::Field(x, f) => match &x.kind {
                ExprKind::Name(n) if n == "batch" && self.local(n).is_none() => {
                    let field = self.fields.iter().find(|p| p.0 == f.name);
                    field.unwrap().1.clone()
                }
                _ if matches!(&*f.name, "values" | "indices") && self.model(x).is_none() => {
                    let part = usize::from(f.name == "indices");
                    format!("{}[{part}]", self.prec(x, POSTFIX))
                }
                _ => match self.model(x) {
                    None => format!("{}.mT", self.prec(x, POSTFIX)),
                    Some(m) => match &self.cuts(m, &f.name, &[])[..] {
                        [] => self.param(x, m, f),
                        cuts => {
                            let x = self.param(x, m, f);
                            return (self.cut(x, &[], cuts), POSTFIX);
                        }
                    },
                },
            },
            ExprKind::Index(x, items) => {
                let param = match &x.kind {
                    ExprKind::Field(m, f) => self.model(m).map(|model| (m, model, f)),
                    _ => None,
                };
                let cuts = param.map(|(_, model, f)| self.cuts(model, &f.name, items));
                let cuts = cuts.unwrap_or_default();
                // What counts from the end counts from that of this batch.
                let whole = |k: usize| match items.get(k) {
                    Some(IndexItem::Range(lo, hi)) => {
                        hi.is_none() && !lo.as_ref().is_some_and(|e| self.is_negative(e))
                    }
                    Some(IndexItem::Expr(_)) => false,
                    None => true,
                };
                if let Some((m, model, f)) = param
                    && !cuts.is_empty()
                    && cuts.iter().all(|c| whole(c.0))
                {
                    let x = self.param(m, model, f);
                    return (self.cut(x, items, &cuts), POSTFIX);
                }
                let x = self.prec(x, POSTFIX);
                format!("{x}[{}]", self.items(items).join(", "))
            }
        };
        let level = match e.kind {
            ExprKind::Neg(_) => UNARY,
            _ => POSTFIX,
        };
        (text, level)
    }

    /// Whether `e` is a bool tensor in some call or turn.
    fn is_mask(&self, e: &Expr) -> bool {
        let tensor = |v: &Value| matches!(v, Value::Tensor { .. });
        self.a.values(e.span).iter().any(tensor)
    }

    /// The condition `e` as a tensor, also where it is only about numbers.
    fn mask(&mut self, e: &'a Expr, min: u8) -> String {
        let tensor = match &e.kind {
            ExprKind::Not(_) => self.is_mask(e),
            // A number on the left can end it in a turn that frugl skips.
            _ => matches!(self.kind(e), Kind::Tensor(_)) && self.is_mask(chain(e)[0]),
        };
        match tensor {
            true => self.prec(e, min),
            false => format!("torch.as_tensor({})", self.expr(e)),
        }
    }

    /// Whether `e` can be written without knowing its type, which frugl does
    /// not tell for the side of an `and` or `or` that it never evaluates.
    fn is_plain(&self, e: &Expr) -> bool {
        let mut plain = true;
        walk(e, &mut |e| {
            plain &= match &e.kind {
                ExprKind::Name(n) => self.kind(e) != Kind::Mixed || self.consts.contains_key(&**n),
                ExprKind::Binary(op, ..) => !matches!(op, BinOp::Div | BinOp::Pow | BinOp::MatMul),
                ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Neg(_) | ExprKind::Not(_) => true,
                _ => false,
            }
        });
        plain
    }

    /// Param `f` of `m`, which is the model `model`.
    fn param(&mut self, m: &'a Expr, model: &'a str, f: &'a Ident) -> String {
        let x = self.prec(m, POSTFIX);
        format!("{x}.{}", self.attrs[&(model, &*f.name)])
    }

    /// The param `x` at `items` with the axes `cuts` as long as the batch.
    fn cut(&mut self, x: String, items: &'a [IndexItem], cuts: &[(usize, &'a Expr)]) -> String {
        let mut at = self.items(items);
        for &(k, size) in cuts {
            let size = tight(&self.constant_expr(size));
            if at.len() <= k {
                at.resize(k + 1, ":".into());
            }
            at[k].push_str(&size);
        }
        format!("{x}[{}]", at.join(", "))
    }

    fn items(&mut self, items: &'a [IndexItem]) -> Vec<String> {
        (items.iter())
            .map(|i| match i {
                IndexItem::Expr(e) => self.expr(e),
                IndexItem::Range(lo, hi) => {
                    let mut bound = |e: &'a Option<Expr>| {
                        let text = e.as_ref().map(|e| self.expr(e));
                        text.map(|t| tight(&t)).unwrap_or_default()
                    };
                    format!("{}:{}", bound(lo), bound(hi))
                }
            })
            .collect()
    }

    /// A call and its precedence. The receiver is the first argument.
    fn call(&mut self, f: &'a Ident, args: Vec<(Option<&'a Ident>, &'a Expr)>) -> (String, u8) {
        let name = &*f.name;
        let pos: Vec<&Expr> = args.iter().filter(|a| a.0.is_none()).map(|a| a.1).collect();
        if let Some(decl) = self.fns.get(name).copied() {
            let given: Vec<_> = args
                .iter()
                .map(|(n, e)| (*n, n.map_or(e.span, |i| i.span)))
                .collect();
            let order = filled(decl, &given, f.span).expect("a compiled call fills each parameter");
            let ordered: Vec<Option<&Expr>> =
                (order.into_iter()).map(|i| Some(args[i?].1)).collect();
            return (self.call_fn(decl, &ordered), POSTFIX);
        }
        let named = |n: &str| {
            let arg = args.iter().find(|a| a.0.is_some_and(|i| i.name == n));
            arg.map(|a| a.1)
        };
        if math_fn(name).is_some() {
            let number = self.number(pos[0]).is_some();
            return match (name, number) {
                ("recip", _) => (format!("1.0 / {}", self.prec(pos[0], MUL + 1)), MUL),
                ("rsqrt", true) => (format!("1.0 / math.sqrt({})", self.expr(pos[0])), MUL),
                ("sqrt", false) => (
                    format!("{}({})", self.helper(name), self.expr(pos[0])),
                    POSTFIX,
                ),
                ("abs", true) => (format!("abs({})", self.expr(pos[0])), POSTFIX),
                (_, true) => (format!("math.{name}({})", self.expr(pos[0])), POSTFIX),
                _ => (format!("torch.{name}({})", self.expr(pos[0])), POSTFIX),
            };
        }
        let text = match name {
            // frugl rounds the exact quotient of two integers, as `//` does.
            "floor" => {
                if let ExprKind::Binary(BinOp::Div, l, r) = &pos[0].kind
                    && self.kind(l) == Kind::Whole
                    && self.kind(r) == Kind::Whole
                {
                    return self.text(pos[0]);
                }
                format!("math.floor({})", self.expr(pos[0]))
            }
            "max" | "min" if pos.get(1).is_some_and(|e| !self.is_keep(e)) => {
                match (self.number(pos[0]), self.number(pos[1])) {
                    (Some(_), Some(_)) => {
                        format!("{name}({}, {})", self.expr(pos[0]), self.expr(pos[1]))
                    }
                    // `clamp` would give another gradient where both are equal.
                    (a, b) => {
                        let mut side = |e, number: Option<bool>| match number {
                            Some(_) => self.float(e),
                            None => self.expr(e),
                        };
                        let (a, b) = (side(pos[0], a), side(pos[1], b));
                        format!("{}({a}, {b})", self.helper(&format!("{name}imum")))
                    }
                }
            }
            "sum" | "mean" | "max" | "min" => {
                let keep = pos.last().is_some_and(|e| self.is_keep(e)) && pos.len() > 1;
                let rest = match keep {
                    true => &pos[1..pos.len() - 1],
                    false => &pos[1..],
                };
                let axis = named("axis").or(match rest {
                    [a] => Some(*a),
                    _ => None,
                });
                if name.starts_with('m') && name != "mean" {
                    let mut given = vec![self.expr(pos[0])];
                    given.extend(axis.map(|a| self.expr(a)));
                    given.extend(keep.then(|| "keepdim=True".into()));
                    let text =
                        format!("{}({})", self.helper(&format!("a{name}")), given.join(", "));
                    return (text, POSTFIX);
                }
                let x = self.prec(pos[0], POSTFIX);
                let mut given = Vec::new();
                match (axis, rest) {
                    (Some(a), _) => given.push(self.expr(a)),
                    (None, [a, b, more @ ..]) => {
                        let mut dims = vec![self.expr(a), self.expr(b)];
                        dims.extend(more.iter().map(|e| self.expr(e)));
                        given.push(format!("({})", dims.join(", ")));
                    }
                    (None, _) if keep => given.push(format!("tuple(range({x}.ndim))")),
                    (None, _) => {}
                }
                given.extend(keep.then(|| "keepdim=True".into()));
                format!("{x}.{name}({})", given.join(", "))
            }
            "softmax" => {
                let axis = match pos.get(1) {
                    Some(a) => self.expr(a),
                    None => "-1".into(),
                };
                format!("torch.softmax({}, {axis})", self.expr(pos[0]))
            }
            "dropout" => {
                let (x, p) = (self.expr(pos[0]), self.expr(pos[1]));
                format!("nn.functional.dropout({x}, {p}, {})", self.training)
            }
            "where" => {
                let c = self.mask(pos[0], OR);
                let of = |e: &Expr| match self.kind(e) {
                    Kind::Tensor(d) => Some(d),
                    _ => None,
                };
                let dtype = of(pos[1]).or(of(pos[2]));
                let mut branch = |e| match dtype {
                    _ if self.number(e).is_none() => self.expr(e),
                    // Two numbers give floats, also if both are integers.
                    None => self.float(e),
                    Some(d) if d.is_int() => self.whole(e),
                    Some(_) => self.expr(e),
                };
                let (a, b) = (branch(pos[1]), branch(pos[2]));
                format!("torch.where({c}, {a}, {b})")
            }
            "reshape" | "permute" => {
                let x = self.prec(pos[0], POSTFIX);
                let sizes: Vec<String> = pos[1..].iter().map(|e| self.expr(e)).collect();
                match sizes.is_empty() {
                    true => format!("{x}.{name}(())"),
                    false => format!("{x}.{name}({})", sizes.join(", ")),
                }
            }
            "concat" => {
                let (axis, xs) = match named("axis") {
                    Some(a) => (a, &pos[..]),
                    None => (pos[pos.len() - 1], &pos[..pos.len() - 1]),
                };
                let xs: Vec<String> = xs.iter().map(|e| self.expr(e)).collect();
                format!("torch.cat(({}), {})", xs.join(", "), self.expr(axis))
            }
            "stack" => {
                let (axis, xs) = match named("axis") {
                    Some(a) => (a, &pos[..]),
                    None => (pos[pos.len() - 1], &pos[..pos.len() - 1]),
                };
                let xs: Vec<String> = xs.iter().map(|e| self.expr(e)).collect();
                format!("torch.stack(({}), {})", xs.join(", "), self.expr(axis))
            }
            "conv2d" => {
                let mut given: Vec<String> = pos.iter().map(|e| self.expr(e)).collect();
                for option in ["stride", "padding", "groups"] {
                    let value = named(option).map(|e| self.expr(e));
                    given.extend(value.map(|v| format!("{option}={v}")));
                }
                format!("nn.functional.conv2d({})", given.join(", "))
            }
            "max_pool2d" | "avg_pool2d" => {
                let mut given = vec![
                    self.expr(pos[0]),
                    format!("kernel_size={}", self.expr(pos[1])),
                ];
                for option in ["stride", "padding"] {
                    let value = named(option).map(|e| self.expr(e));
                    given.extend(value.map(|v| format!("{option}={v}")));
                }
                format!("nn.functional.{name}({})", given.join(", "))
            }
            "arange" => {
                let n = self.expr(pos[0]);
                format!("torch.arange({n}, device={}).float()", self.device)
            }
            "zeros" | "ones" | "rand" | "randn" => {
                let sizes: Vec<String> = pos.iter().map(|e| self.expr(e)).collect();
                let device = &self.device;
                format!("torch.{name}({}, device={device})", sizes.join(", "))
            }
            "stop_gradient" => format!("{}.detach()", self.prec(pos[0], POSTFIX)),
            _ => {
                let helper = self.helper(name);
                let mut given = Vec::new();
                for (n, e) in args {
                    let value = self.expr(e);
                    given.push(match n {
                        Some(n) => format!("{}={value}", n.name),
                        None => value,
                    });
                }
                format!("{helper}({})", given.join(", "))
            }
        };
        (text, POSTFIX)
    }

    /// The name of a helper, which the file then has.
    fn helper(&mut self, name: &str) -> &'static str {
        let helper = HELPERS.iter().find(|h| h.0 == name);
        let helper = helper.expect("a builtin that needs no op has a helper").0;
        self.helpers.insert(helper);
        helper
    }

    /// A call of `f`. A parameter without an argument has its default, which
    /// reads the constants of the program and none of the names here.
    fn call_fn(&mut self, f: &'a FnDecl, args: &[Option<&'a Expr>]) -> String {
        let method = receiver(f);
        let mut given = Vec::new();
        for (i, (p, e)) in f.params.iter().zip(args).enumerate() {
            if method.is_none_or(|(at, _)| at != i) {
                let scalar = dims(&p.ty).is_empty().then_some(&p.ty);
                given.push(match (e, &p.default) {
                    (None, Some(d)) => {
                        let inside = std::mem::replace(&mut self.outside, true);
                        let text = self.scalar(d, scalar);
                        self.outside = inside;
                        text
                    }
                    (e, _) => self.scalar(e.expect("frugl checked the call"), scalar),
                });
            }
        }
        let needs = self.needs[&*f.name.name];
        for b in self.missing(f) {
            given.push(match self.constant(b) {
                Some(l) => l.py.clone(),
                None => {
                    self.used.insert(b);
                    self.globals[b].clone()
                }
            });
        }
        given.extend(needs.training.then(|| self.training.clone()));
        given.extend(needs.device.then(|| self.device.clone()));
        let name = self.globals[&*f.name.name].clone();
        let model = method.map(|(at, _)| args[at].expect("a model has no default"));
        let name = match model {
            // Calling the model runs its hooks too.
            Some(m) if name == "forward" => self.prec(m, POSTFIX),
            Some(m) => format!("{}.{name}", self.prec(m, POSTFIX)),
            None => name,
        };
        format!("{name}({})", given.join(", "))
    }

    /// Whether `e` is the `keep` of a reduction.
    fn is_keep(&self, e: &Expr) -> bool {
        matches!(&e.kind, ExprKind::Name(n) if n == "keep"
            && self.local(n).is_none() && !self.consts.contains_key(&**n))
    }

    // ---- Lines and comments ----

    /// Writes a line of code, wrapped if it is long. A comment that does not
    /// fit next to it goes above.
    fn line(&mut self, indent: usize, text: String, end: Option<String>) {
        let mut brackets = 0;
        scan(&text, |_, _, d| brackets = brackets.max(d));
        // `wrap` can add one.
        if brackets >= BRACKETS {
            self.too_long(self.place);
        }
        let pad = "    ".repeat(indent);
        let width = WIDTH.saturating_sub(pad.len());
        let lines = wrap(&text, width);
        match end {
            Some(c)
                if lines.len() == 1 && text.chars().count() + c.chars().count() + 2 <= width =>
            {
                self.out.push(format!("{pad}{text}  {c}"));
                return;
            }
            Some(c) => self.out.push(format!("{pad}{c}")),
            None => {}
        }
        self.out.extend(lines.iter().map(|l| format!("{pad}{l}")));
    }

    /// Writes the types of the arguments and of the result as a comment.
    fn types(&mut self, indent: usize, args: Vec<String>, ret: Option<String>) {
        let mut parts = args;
        let last = parts.len().saturating_sub(1);
        parts[..last].iter_mut().for_each(|p| p.push(','));
        parts.extend(ret.map(|t| format!("-> {t}")));
        let pad = "    ".repeat(indent);
        let mut line = format!("{pad}#");
        for part in parts {
            if line.len() + 1 + part.len() > WIDTH {
                let next = format!("{pad}#  ");
                self.out.push(std::mem::replace(&mut line, next));
            }
            line = format!("{line} {part}");
        }
        if line.trim() != "#" {
            self.out.push(line);
        }
    }

    /// The source that `span` is in and where it is there.
    fn at(&self, span: Span) -> (&'a str, usize, usize) {
        let (src, span) = parts::find(span).map_or((self.src, span), |(_, src, at)| (src, at));
        (src, span.lo as usize, span.hi as usize)
    }

    /// The comments above what starts at `span` and whether a blank line
    /// comes before them.
    fn above(&mut self, span: Span) -> (Vec<String>, bool) {
        let (src, lo, _) = self.at(span);
        let mut at = line_start(src, lo);
        let mut lines = Vec::new();
        let mut blank = false;
        // What comes second on its line has no line above it.
        if src[at..lo].contains([';', '{']) {
            return (lines, blank);
        }
        while at > 0 {
            let from = line_start(src, at - 1);
            let text = src[from..at].trim();
            let key = span.lo - (lo - from) as u32;
            blank = text.is_empty();
            if !blank && !(text.starts_with("//") && self.seen.insert(key)) {
                break;
            }
            lines.push(match blank {
                true => String::new(),
                false => comment(text),
            });
            at = from;
        }
        let blank = lines.last().is_some_and(String::is_empty);
        while lines.last().is_some_and(String::is_empty) {
            lines.pop();
        }
        let first = lines.iter().position(|l| !l.is_empty()).unwrap_or(0);
        lines.drain(..first);
        lines.reverse();
        (lines, blank)
    }

    /// The comment after what ends at `span`, on the same line.
    fn after(&mut self, span: Span) -> Option<String> {
        let (src, _, hi) = self.at(span);
        let line = src[hi..].lines().next()?;
        let text = line.trim_start_matches([';', ' ', '\t']);
        let key = span.hi + (line.len() - text.len()) as u32;
        (text.starts_with("//") && self.seen.insert(key)).then(|| comment(text))
    }

    /// Writes the comments on the lines below `end`, which nothing follows in
    /// its block.
    fn below(&mut self, end: u32, indent: usize) {
        let (src, _, hi) = self.at(Span { lo: end, hi: end });
        let mut at = hi;
        for (i, line) in src[hi..].split_inclusive('\n').enumerate() {
            let text = line.trim_start_matches([';', ' ', '\t']).trim();
            let key = end + (at - hi) as u32 + (line.len() - line.trim_start().len()) as u32;
            at += line.len();
            if !(text.is_empty() || text.starts_with("//")) {
                return;
            }
            if i > 0 && !text.is_empty() && self.seen.insert(key) {
                let pad = "    ".repeat(indent);
                self.out.push(format!("{pad}{}", comment(text)));
            }
        }
    }

    /// The comments on the lines of a statement before its last.
    fn inside(&mut self, span: Span) -> Vec<String> {
        let (src, lo, hi) = self.at(span);
        let lines = src[lo..hi].lines();
        lines
            .filter_map(|l| l.find("//").map(|at| comment(&l[at..])))
            .collect()
    }
}

/// The sides of a chain of `and` or of `or`, such as `a and b and c`, in their
/// order. Any other expression is its only side.
fn chain(e: &Expr) -> Vec<&Expr> {
    let op = match &e.kind {
        ExprKind::Binary(op @ (BinOp::And | BinOp::Or), ..) => *op,
        _ => return vec![e],
    };
    let (mut sides, mut first) = (Vec::new(), e);
    while let ExprKind::Binary(o, l, r) = &first.kind
        && *o == op
    {
        sides.push(&**r);
        first = l;
    }
    sides.push(first);
    sides.reverse();
    sides
}

/// The parameters of `f` that have a shape.
fn shaped(f: &FnDecl) -> Vec<(&str, &[Dim])> {
    let all = f.params.iter().map(|p| (&*p.name.name, dims(&p.ty)));
    all.filter(|p| !p.1.is_empty()).collect()
}

/// Whether `name` in `f` is a parameter or a shape variable and not the
/// constant of that name.
fn hides(f: &FnDecl, name: &str) -> bool {
    f.params.iter().any(|p| p.name.name == name) || f.generics.iter().any(|g| g.name.name == name)
}

/// Whether a dim of the parameters of `f` is the constant `name`.
fn has_dim(f: &FnDecl, name: &str) -> bool {
    let mut dims = f.params.iter().flat_map(|p| dims(&p.ty));
    let is = |d: &Dim| matches!(d, Dim::Expr(Expr { kind: ExprKind::Name(n), .. }) if n == name);
    !hides(f, name) && dims.any(is)
}

fn either(a: [bool; 2], b: [bool; 2]) -> [bool; 2] {
    [a[0] || b[0], a[1] || b[1]]
}

/// The brace that opens `b`.
fn start_of(b: &Block) -> Span {
    Span {
        lo: b.span.lo,
        hi: b.span.lo + 1,
    }
}

/// Where the line of byte `at` starts.
fn line_start(src: &str, at: usize) -> usize {
    src[..at].rfind('\n').map_or(0, |i| i + 1)
}

/// The method that converts a tensor to `d`.
fn cast(d: DType) -> &'static str {
    match d {
        DType::F32 => "float",
        DType::BF16 => "bfloat16",
        DType::F16 => "half",
        DType::I32 => "int",
        DType::I8 => "char",
        DType::Bool => "bool",
        _ => unreachable!("no program names the type {d}"),
    }
}

/// The bound of a slice without spaces around its operators: `2*C`.
fn tight(text: &str) -> String {
    ["//", "**", "*", "+", "-", "/"]
        .iter()
        .fold(text.to_string(), |t, op| t.replace(&format!(" {op} "), op))
}

/// Calls `see` with every character of `text`, its place and how many brackets
/// are around it.
fn scan(text: &str, mut see: impl FnMut(usize, char, usize)) {
    let mut depth = 0;
    for (i, c) in text.char_indices() {
        if matches!(c, ')' | ']') {
            depth -= 1;
        }
        see(i, c, depth);
        if matches!(c, '(' | '[') {
            depth += 1;
        }
    }
}

/// Splits code that is longer than `width` over several lines: the
/// longest bracket after each of its commas, or a sum before each operator.
fn wrap(text: &str, width: usize) -> Vec<String> {
    if text.chars().count() <= width {
        return vec![text.to_string()];
    }
    let inner = |s: &str| {
        wrap(s, width.saturating_sub(4))
            .into_iter()
            .map(|l| format!("    {l}"))
    };
    // The start of a statement stays in front of the bracket.
    let start = match text.strip_prefix("return ") {
        Some(_) => "return ".len(),
        None => {
            let mut at = 0;
            scan(text, |i, _, d| {
                if d == 0 && at == 0 && text[i..].starts_with(" = ") {
                    at = i + 3;
                }
            });
            at
        }
    };
    let (head, value) = text.split_at(start);
    let (mut open, mut best) = (0, (0, 0));
    scan(text, |i, c, d| match c {
        '(' | '[' if d == 0 => open = i,
        ')' | ']' if d == 0 && i - open > best.1 - best.0 => best = (open, i),
        _ => {}
    });
    let (open, close) = best;
    let mut terms = Vec::new();
    scan(value, |i, _, d| {
        if d == 0 && (value[i..].starts_with(" + ") || value[i..].starts_with(" - ")) {
            terms.push(i);
        }
    });
    // A sum with one long call reads best split in that call.
    let around = (open + 1).max(text.len() - close);
    if !terms.is_empty() && (close <= open + 1 || around > width / 2) {
        let mut lines = Vec::new();
        let mut from = 0;
        for at in terms.into_iter().chain([value.len()]) {
            lines.push(value[from..at].trim_start().to_string());
            from = at;
        }
        // Inside of brackets the lines need no more of them.
        if head.is_empty() {
            return lines.iter().flat_map(|l| wrap(l, width)).collect();
        }
        let mut out = vec![format!("{head}(")];
        out.extend(lines.iter().flat_map(|l| inner(l)));
        out.push(")".into());
        return out;
    }
    if close <= open + 1 {
        return vec![text.to_string()];
    }
    let body = &text[open + 1..close];
    let mut items = Vec::new();
    let mut from = 0;
    scan(body, |i, c, d| {
        if c == ',' && d == 0 {
            items.push(body[from..=i].trim());
            from = i + 1;
        }
    });
    let last = body[from..].trim();
    // A comma after a single value would make a tuple of it.
    let comma = if items.is_empty() { "" } else { "," };
    let last = format!("{last}{comma}");
    let mut out = vec![text[..=open].to_string()];
    out.extend(items.into_iter().chain([&*last]).flat_map(inner));
    out.push(text[close..].to_string());
    out
}
