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
            let ps: Vec<String> = f
                .params
                .iter()
                .map(|p| format!("{}: {}", p.name.name, ty(&p.ty)))
                .collect();
            write!(out, "({})", ps.join(", ")).unwrap();
            if !f.ret.is_empty() {
                let rs: Vec<String> = f.ret.iter().map(ty).collect();
                write!(out, " -> {}", rs.join(", ")).unwrap();
            }
            out.push(' ');
            block(out, &f.body, 0);
            writeln!(out)
        }
        Item::Optimizer(o) => {
            let ps: Vec<String> = o
                .params
                .iter()
                .map(|p| match &p.default {
                    Some(d) => format!("{}: {} = {}", p.name.name, ty(&p.ty), expr(d)),
                    None => format!("{}: {}", p.name.name, ty(&p.ty)),
                })
                .collect();
            writeln!(out, "optimizer {}({}) {{", o.name.name, ps.join(", ")).unwrap();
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
            for c in &t.clauses {
                writeln!(out, "  {};", clause(&c.kind)).unwrap();
            }
            writeln!(out, "}}")
        }
    }
    .unwrap();
}

/// Shape variables as written, `[..N, I]`, or nothing.
fn generics(gs: &[Generic]) -> String {
    if gs.is_empty() {
        return String::new();
    }
    let g: Vec<String> = (gs.iter())
        .map(|g| format!("{}{}", if g.pack { ".." } else { "" }, g.name.name))
        .collect();
    format!("[{}]", g.join(", "))
}

fn clause(c: &ClauseKind) -> String {
    match c {
        ClauseKind::Model { name, from } => match from {
            Some(f) => format!("model {} from {}", name.name, string(f)),
            None => format!("model {}", name.name),
        },
        ClauseKind::Data(srcs) => {
            let s: Vec<String> = srcs
                .iter()
                .map(|(n, e)| format!("{} = {}", n.name, expr(e)))
                .collect();
            format!("data {}", s.join(", "))
        }
        ClauseKind::Batch(columns) => {
            let s: Vec<String> = (columns.iter())
                .map(|(n, t)| format!("{}: {}", n.name, ty(t)))
                .collect();
            format!("batch {}", s.join(", "))
        }
        ClauseKind::Loss(e) => format!("loss {}", expr(e)),
        ClauseKind::Optimizer {
            name,
            args: a,
            groups,
        } => {
            let mut s = format!("optimizer {}{}", name.name, args(a));
            for g in groups {
                let a = args(&g.args);
                let a = match &g.optimizer {
                    Some(o) => format!("{}{a}", o.name),
                    None => a[1..a.len() - 1].to_string(),
                };
                let p: Vec<&str> = g.params.iter().map(|p| p.name.as_str()).collect();
                s += &format!(" with {a} for {}", p.join(", "));
            }
            s
        }
        ClauseKind::Freeze(pats) => {
            let p: Vec<&str> = pats.iter().map(|p| p.name.as_str()).collect();
            format!("freeze {}", p.join(", "))
        }
        ClauseKind::ClipGradNorm(e) => format!("clip_grad_norm {}", expr(e)),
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
            let s: Vec<String> = items
                .iter()
                .map(|a| format!("store {} for {}", a.dtype.name, a.class.name))
                .collect();
            format!("allow {}", s.join(", "))
        }
        ClauseKind::Store(a, exact) => {
            let p: Vec<&str> = exact.iter().map(|p| p.name.as_str()).collect();
            let except = if p.is_empty() { "" } else { " except " };
            let (dtype, class) = (&a.dtype.name, &a.class.name);
            format!("store {dtype} for {class}{except}{}", p.join(", "))
        }
        ClauseKind::Reward(command) => format!("reward {}", string(command)),
        ClauseKind::Agent(command) => format!("agent {}", string(command)),
        ClauseKind::Sample(items) => {
            let s: Vec<String> = (items.iter())
                .map(|(n, e)| format!("{} {}", n.name, expr(e)))
                .collect();
            format!("sample {}", s.join(", "))
        }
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
            let names: Vec<&str> = std::iter::once(name)
                .chain(more)
                .map(|n| &*n.name)
                .collect();
            writeln!(out, "{kw} {}{t} = {};", names.join(", "), expr(value)).unwrap();
        }
        StmtKind::Assign { name, value } => {
            writeln!(out, "{} = {};", name.name, expr(value)).unwrap()
        }
        StmtKind::Return(es) => {
            let es: Vec<String> = es.iter().map(expr).collect();
            writeln!(out, "return {};", es.join(", ")).unwrap()
        }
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
            let d: Vec<String> = dims
                .iter()
                .map(|d| match d {
                    Dim::Pack(n) => format!("..{}", n.name),
                    Dim::Expr(e) => expr(e),
                })
                .collect();
            format!("{dtype}[{}]", d.join(", "))
        }
    }
}

fn string(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => {
                o.push('\\');
                o.push(c);
            }
            '\n' => o.push_str("\\n"),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn args(a: &[Arg]) -> String {
    let s: Vec<String> = a
        .iter()
        .map(|a| match &a.name {
            Some(n) => format!("{} = {}", n.name, expr(&a.value)),
            None => expr(&a.value),
        })
        .collect();
    format!("({})", s.join(", "))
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
            let s: Vec<String> = items
                .iter()
                .map(|i| match i {
                    IndexItem::Expr(e) => expr(e),
                    IndexItem::Range(lo, hi) => format!(
                        "{}:{}",
                        lo.as_ref().map(expr).unwrap_or_default(),
                        hi.as_ref().map(expr).unwrap_or_default()
                    ),
                })
                .collect();
            format!("{}[{}]", prec(x, POSTFIX), s.join(", "))
        }
    };
    if level(e) < min { format!("({s})") } else { s }
}
