//! Canonical printer. `parse(print(p))` gives back `p` up to spans and
//! printing is idempotent. Comments are not kept.

use crate::ast::*;
use std::fmt::Write;

pub fn print(p: &Program) -> String {
    let mut out = String::new();
    for (i, item) in p.items.iter().enumerate() {
        let consts = matches!(item, Item::Const(_));
        if i > 0 && !(consts && matches!(p.items[i - 1], Item::Const(_))) {
            out.push('\n');
        }
        print_item(&mut out, item);
    }
    out
}

fn print_item(out: &mut String, item: &Item) {
    match item {
        Item::Const(c) => writeln!(out, "const {} = {};", c.name.name, expr(&c.value)),
        Item::Model(m) => {
            writeln!(out, "model {} {{", m.name.name).unwrap();
            for p in &m.params {
                let (ty, init) = (ty(&p.ty), expr(&p.init));
                let from = match &p.from {
                    Some((f, _)) => format!(" from {}", string(f)),
                    None => String::new(),
                };
                writeln!(out, "  param {}: {ty} = {init}{from};", p.name.name).unwrap();
            }
            writeln!(out, "}}")
        }
        Item::Fn(f) => {
            write!(out, "fn {}{}", f.name.name, generics(&f.generics)).unwrap();
            let ps = commas(&f.params, |p| match &p.default {
                Some(d) => format!("{}: {} = {}", p.name.name, ty(&p.ty), expr(d)),
                None => format!("{}: {}", p.name.name, ty(&p.ty)),
            });
            write!(out, "({ps})").unwrap();
            if !f.ret.is_empty() {
                write!(out, " -> {}", commas(&f.ret, ty)).unwrap();
            }
            out.push(' ');
            block(out, &f.body, 0);
            writeln!(out)
        }
        Item::Optimizer(o) => {
            let ps = commas(&o.params, |p| match &p.default {
                Some(d) => format!("{}: {} = {}", p.name.name, ty(&p.ty), expr(d)),
                None => format!("{}: {}", p.name.name, ty(&p.ty)),
            });
            writeln!(out, "optimizer {}({ps}) {{", o.name.name).unwrap();
            for s in &o.states {
                writeln!(out, "  state {} = {};", s.name.name, expr(&s.init)).unwrap();
            }
            let mut sp: Vec<String> = o.step_params.iter().map(|p| p.name.clone()).collect();
            if let (Some(p), Some(t)) = (sp.first_mut(), &o.param_ty) {
                *p = format!("{p}: {}", ty(t));
            }
            let g = generics(&o.generics);
            write!(out, "  step{g}({}) ", sp.join(", ")).unwrap();
            block(out, &o.body, 1);
            writeln!(out, "\n}}")
        }
        Item::Train(t) => {
            writeln!(out, "train {} {{", t.name.name).unwrap();
            clauses(out, &t.clauses, 1);
            writeln!(out, "}}")
        }
    }
    .unwrap();
}

/// ` for PARAMS`, or nothing for all of them.
fn only_for(params: &[Ident]) -> String {
    match params {
        [] => String::new(),
        p => format!(" for {}", names(p)),
    }
}

fn clauses(out: &mut String, all: &[Clause], depth: usize) {
    let indent = "  ".repeat(depth);
    for c in all {
        match &c.kind {
            ClauseKind::Let(s) => stmt(out, s, depth),
            ClauseKind::Step(s) => {
                write!(out, "{indent}step {} ", s.name.name).unwrap();
                for (word, e) in [("every", &s.every), ("from", &s.from)] {
                    if let Some(e) = e {
                        write!(out, "{word} {} ", expr(e)).unwrap();
                    }
                }
                out.push_str("{\n");
                clauses(out, &s.clauses, depth + 1);
                writeln!(out, "{indent}}}").unwrap();
            }
            k => writeln!(out, "{indent}{};", clause(k)).unwrap(),
        }
    }
}

/// `all`, each as `f` writes it, with commas between them.
fn commas<'a, T: 'a>(all: impl IntoIterator<Item = &'a T>, f: impl Fn(&T) -> String) -> String {
    let all: Vec<String> = all.into_iter().map(f).collect();
    all.join(", ")
}

fn names(all: &[Ident]) -> String {
    commas(all, |n| n.name.clone())
}

/// Shape variables as written, `[..N, I]`, or nothing.
fn generics(gs: &[Generic]) -> String {
    if gs.is_empty() {
        return String::new();
    }
    let g = commas(gs, |g| {
        format!("{}{}", if g.pack { ".." } else { "" }, g.name.name)
    });
    format!("[{g}]")
}

fn clause(c: &ClauseKind) -> String {
    match c {
        ClauseKind::Model { name, from } => match from {
            Some(f) => format!("model {} from {}", name.name, string(f)),
            None => format!("model {}", name.name),
        },
        ClauseKind::Data(srcs) => {
            let s = commas(srcs, |(n, e)| format!("{} = {}", n.name, expr(e)));
            format!("data {s}")
        }
        ClauseKind::Batch(columns) => {
            let s = commas(columns, |(n, t)| format!("{}: {}", n.name, ty(t)));
            format!("batch {s}")
        }
        ClauseKind::Loss(e) => format!("loss {}", expr(e)),
        ClauseKind::Optimizer {
            name,
            args: a,
            only,
            groups,
        } => {
            let mut s = format!("optimizer {}{}{}", name.name, args(a), only_for(only));
            for g in groups {
                let a = args(&g.args);
                let a = match &g.optimizer {
                    Some(o) => format!("{}{a}", o.name),
                    None => a[1..a.len() - 1].to_string(),
                };
                s += &format!(" with {a} for {}", names(&g.params));
            }
            s
        }
        ClauseKind::Freeze(pats) => format!("freeze {}", names(pats)),
        ClauseKind::ClipGradNorm(e, only) => {
            format!("clip_grad_norm {}{}", expr(e), only_for(only))
        }
        ClauseKind::Accumulate(e) => format!("accumulate {}", expr(e)),
        ClauseKind::Draft(e) => format!("draft {}", expr(e)),
        ClauseKind::Steps(e) => format!("steps {}", expr(e)),
        ClauseKind::Eval { every, on, batches } => format!(
            "eval every {} on {} batches {}",
            expr(every),
            on.name,
            expr(batches)
        ),
        ClauseKind::Budget(None) => "budget none".into(),
        ClauseKind::Budget(Some((n, unit))) => format!("budget {} {}", prec(n, ADD), unit.name),
        ClauseKind::Allow(items) => {
            let one = |a: &AllowItem| format!("store {} for {}", a.dtype.name, a.class.name);
            format!("allow {}", commas(items, one))
        }
        ClauseKind::Store(a, exact, own) => {
            let list = |word: &str, p: &[Ident]| match p {
                [] => String::new(),
                p => format!("{word}{}", names(p)),
            };
            let except = list(" except ", exact);
            let own: String = (own.iter())
                .map(|(d, p)| list(&format!(", {} for ", d.name), p))
                .collect();
            format!("store {} for {}{except}{own}", a.dtype.name, a.class.name)
        }
        ClauseKind::Reward(command) => format!("reward {}", string(command)),
        ClauseKind::Agent(command) => format!("agent {}", string(command)),
        ClauseKind::Sample(items) => {
            let s = commas(items, |(n, e)| format!("{} {}", n.name, expr(e)));
            format!("sample {s}")
        }
        ClauseKind::State(k) => {
            let of =
                k.ty.as_ref()
                    .map_or(String::new(), |t| format!(": {}", ty(t)));
            let only = only_for(&k.params);
            format!("state {}{of} = {}{only}", k.name.name, expr(&k.init))
        }
        ClauseKind::Log(all) => format!("log {}", names(all)),
        ClauseKind::Update { name, value } => format!("update {} = {}", name.name, expr(value)),
        ClauseKind::Let(_) | ClauseKind::Step(_) => unreachable!("written by `clauses`"),
    }
}

fn block(out: &mut String, b: &Block, depth: usize) {
    out.push_str("{\n");
    for s in &b.stmts {
        stmt(out, s, depth + 1);
    }
    out.push_str(&"  ".repeat(depth));
    out.push('}');
}

fn stmt(out: &mut String, s: &Stmt, depth: usize) {
    out.push_str(&"  ".repeat(depth));
    match &s.kind {
        StmtKind::Let {
            name,
            more,
            mutable,
            ty: t,
            value,
        } => {
            let kw = if *mutable { "var" } else { "let" };
            let t = t
                .as_ref()
                .map(|t| format!(": {}", ty(t)))
                .unwrap_or_default();
            let names = commas(std::iter::once(name).chain(more), |n| n.name.clone());
            writeln!(out, "{kw} {names}{t} = {};", expr(value)).unwrap();
        }
        StmtKind::Assign { name, value } => {
            writeln!(out, "{} = {};", name.name, expr(value)).unwrap()
        }
        StmtKind::Return(es) => writeln!(out, "return {};", commas(es, expr)).unwrap(),
        StmtKind::For { var, lo, hi, body } => {
            write!(out, "for {} in {}..{} ", var.name, expr(lo), expr(hi)).unwrap();
            block(out, body, depth);
            out.push('\n');
        }
        StmtKind::If {
            cond,
            then,
            otherwise,
        } => {
            let mut s = (cond, then, otherwise);
            loop {
                write!(out, "if {} ", expr(s.0)).unwrap();
                block(out, s.1, depth);
                let Some(b) = s.2 else { break };
                out.push_str(" else ");
                match &b.stmts[..] {
                    [
                        Stmt {
                            kind:
                                StmtKind::If {
                                    cond,
                                    then,
                                    otherwise,
                                },
                            ..
                        },
                    ] => s = (cond, then, otherwise),
                    _ => {
                        block(out, b, depth);
                        break;
                    }
                }
            }
            out.push('\n');
        }
    }
}

pub(crate) fn ty(t: &TypeExpr) -> String {
    match &t.kind {
        TypeKind::Named(n) => n.name.clone(),
        TypeKind::Int => "int".into(),
        TypeKind::Tensor { dtype, dims } if dims.is_empty() => dtype.name().into(),
        TypeKind::Tensor { dtype, dims } => {
            let d = commas(dims, |d| match d {
                Dim::Pack(n) => format!("..{}", n.name),
                Dim::Expr(e) => expr(e),
            });
            format!("{dtype}[{d}]")
        }
    }
}

fn string(s: &str) -> String {
    let s = s.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{}\"", s.replace('\n', "\\n"))
}

fn args(a: &[Arg]) -> String {
    let s = commas(a, |a| match &a.name {
        Some(n) => format!("{} = {}", n.name, expr(&a.value)),
        None => expr(&a.value),
    });
    format!("({s})")
}

// Precedence levels, loosest first, matching the parser.
pub(crate) const OR: u8 = 1;
pub(crate) const AND: u8 = 2;
pub(crate) const NOT: u8 = 3;
pub(crate) const CMP: u8 = 4;
pub(crate) const ADD: u8 = 5;
pub(crate) const MUL: u8 = 6;
pub(crate) const CAST: u8 = 7;
pub(crate) const UNARY: u8 = 8;
pub(crate) const POW: u8 = 9;
pub(crate) const POSTFIX: u8 = 10;

pub(crate) fn level(e: &Expr) -> u8 {
    match &e.kind {
        ExprKind::Binary(op, ..) => match op {
            BinOp::Add | BinOp::Sub => ADD,
            BinOp::Mul | BinOp::Div | BinOp::Rem | BinOp::MatMul => MUL,
            BinOp::Pow => POW,
            BinOp::And => AND,
            BinOp::Or => OR,
            _ => CMP,
        },
        ExprKind::Not(_) => NOT,
        ExprKind::Cast(..) => CAST,
        ExprKind::Neg(_) => UNARY,
        _ => POSTFIX,
    }
}

pub(crate) fn expr(e: &Expr) -> String {
    prec(e, OR)
}

/// Prints `e` in a context that needs at least precedence `min`.
pub(crate) fn prec(e: &Expr, min: u8) -> String {
    let s = match &e.kind {
        ExprKind::Int(v) => v.to_string(),
        ExprKind::Float(v) => format!("{v:?}"),
        ExprKind::Str(s) => string(s),
        ExprKind::Name(n) => n.clone(),
        ExprKind::Neg(x) => format!("-{}", prec(x, UNARY)),
        ExprKind::Not(x) => match prec(x, NOT) {
            // `not -1 < l` reads `not` as a name, as in `not - 1`.
            x if x.starts_with('-') => format!("not ({x})"),
            x => format!("not {x}"),
        },
        ExprKind::Binary(op, l, r) => {
            let p = level(e);
            let (lmin, rmin) = match p {
                CMP => (ADD, ADD),
                POW => (POSTFIX, UNARY),
                _ => (p, p + 1),
            };
            format!("{} {} {}", prec(l, lmin), op.symbol(), prec(r, rmin))
        }
        ExprKind::Cast(x, d) => format!("{} as {d}", prec(x, CAST)),
        ExprKind::Call(f, a) => format!("{}{}", f.name, args(a)),
        ExprKind::Method(x, f, a) => format!("{}.{}{}", prec(x, POSTFIX), f.name, args(a)),
        ExprKind::Field(x, f) => format!("{}.{}", prec(x, POSTFIX), f.name),
        ExprKind::Index(x, items) => {
            let end = |e: &Option<Expr>| e.as_ref().map(expr).unwrap_or_default();
            let s = commas(items, |i| match i {
                IndexItem::Expr(e) => expr(e),
                IndexItem::Range(lo, hi) => format!("{}:{}", end(lo), end(hi)),
            });
            format!("{}[{s}]", prec(x, POSTFIX))
        }
    };
    if level(e) < min { format!("({s})") } else { s }
}
