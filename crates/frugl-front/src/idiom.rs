//! What to write for a call from another framework, in the caller's own words.

use crate::ast::*;
use crate::parse::parse_expr;
use crate::print::{POSTFIX, expr, level};

/// The longest replacement a message quotes. A longer one is harder to read
/// than the pattern it follows.
const LONGEST: usize = 120;

/// The arguments of a call in order. The receiver of a method comes first.
pub(crate) type Args<'a> = [(Option<&'a str>, &'a Expr)];

/// What to write for the call `name(args)`, if its arguments say it.
pub(crate) fn call(name: &str, args: &Args) -> Option<String> {
    let at = |i: usize| args.get(i).map(|a| a.1);
    let x = at(0)?;
    let text = match name {
        "t" => format!("{}.T", receiver(x)),
        // All axes in their new order, as NumPy and JAX write it.
        "transpose" if args.len() > 3 => {
            let axes: Option<Vec<_>> = args[1..].iter().map(|a| int(a.1)).collect();
            let axes: Vec<_> = axes?.iter().map(i64::to_string).collect();
            format!("{}.permute({})", receiver(x), axes.join(", "))
        }
        "transpose" | "swapaxes" => return transposed(x, int(at(1)?)?, int(at(2)?)?),
        "clamp" | "clip" => clamped(args)?,
        "view" if args.len() > 1 && !args.iter().any(|a| int(a.1) == Some(-1)) => {
            let all: Vec<String> = args.iter().map(|a| expr(a.1)).collect();
            format!("reshape({})", all.join(", "))
        }
        "cat" | "concatenate" => {
            let (axis, parts) = args.split_last()?;
            if parts.len() < 2 || int(axis.1).is_none() {
                return None;
            }
            concat(parts.iter().map(|a| expr(a.1)), axis.1)
        }
        _ => return None,
    };
    short(text)
}

/// `template` with `args` in the place of its names, or nothing if it names
/// more of them than there are or leaves one out.
pub(crate) fn fill(template: &str, args: &Args) -> Option<String> {
    let words = template.split(|c: char| !c.is_alphanumeric());
    let twice = words.filter(|w| *w == "x").count() > 1;
    // The pattern knows no names and drops what it leaves out, such as an
    // axis or the `beta` of `softplus`, so the call would mean something else.
    let template = parse_expr(template)?;
    let (_, fewer) = args.split_last()?;
    if args.iter().any(|a| a.0.is_some()) || filled(&template, fewer).is_some() {
        return None;
    }
    // A string is an equation of `einsum` or a number such as "inf". A call
    // that the pattern names twice runs twice, and `dropout` draws anew.
    if (args.iter())
        .any(|a| matches!(a.1.kind, ExprKind::Str(_)) || (twice && expr(a.1).contains('(')))
    {
        return None;
    }
    short(expr(&filled(&template, args)?))
}

/// `concat` of `parts` along `axis`.
pub(crate) fn concat(parts: impl Iterator<Item = String>, axis: &Expr) -> String {
    let parts: Vec<String> = parts.collect();
    format!("concat({}, axis = {})", parts.join(", "), expr(axis))
}

/// `stack` of `parts` along a new `axis`.
pub(crate) fn stack(parts: impl Iterator<Item = String>, axis: &Expr) -> String {
    let parts: Vec<String> = parts.collect();
    format!("stack({}, axis = {})", parts.join(", "), expr(axis))
}

/// `e` as the receiver of a method or a field.
pub(crate) fn receiver(e: &Expr) -> String {
    match level(e) < POSTFIX {
        true => format!("({})", expr(e)),
        false => expr(e),
    }
}

/// The text that `message` says to write, if it names one and no choice.
pub(crate) fn written(message: &str) -> Option<&str> {
    let (_, rest) = message.split_once("write `")?;
    let (text, _) = rest.split_once('`')?;
    (!message.contains(" or ")).then_some(text)
}

fn short(text: String) -> Option<String> {
    (text.chars().count() <= LONGEST).then(|| format!("write `{text}`"))
}

/// The integer `e` is written as.
pub(crate) fn int(e: &Expr) -> Option<i64> {
    match &e.kind {
        ExprKind::Int(v) => Some(*v),
        ExprKind::Neg(x) => int(x).map(|v| -v),
        _ => None,
    }
}

/// `x` with the axes `i` and `j` swapped. Its rank is known if it comes
/// straight from a `reshape`. Otherwise both ranks people mean are named.
fn transposed(x: &Expr, i: i64, j: i64) -> Option<String> {
    let (i, j) = (i.min(j), i.max(j));
    let name = receiver(x);
    if (i, j) == (-2, -1) {
        return short(format!("{name}.T"));
    }
    if i < 0 || i == j {
        return None;
    }
    let swapped = |rank: i64| {
        let mut axes: Vec<i64> = (0..rank).collect();
        axes.swap(i as usize, j as usize);
        let axes: Vec<String> = axes.iter().map(i64::to_string).collect();
        format!("{name}.permute({})", axes.join(", "))
    };
    if let ExprKind::Method(_, f, sizes) = &x.kind
        && matches!(f.name.as_str(), "reshape" | "view")
        && sizes.len() as i64 > j
    {
        return short(swapped(sizes.len() as i64));
    }
    if (name.chars().count(), j - i) > (LONGEST / 2, 1) || j - i > 1 {
        return None;
    }
    let (small, large) = (j + 1, j + 2);
    Some(format!(
        "write `{}` for {large} axes or `{name}.T` for {small}",
        swapped(large)
    ))
}

/// `clamp(x, lo, hi)`, where either bound may be missing and `min` and `max`
/// may name them.
fn clamped(args: &Args) -> Option<String> {
    let bound = |i: usize, name: &str| {
        let named = args.iter().find(|a| a.0 == Some(name));
        let e = named.or_else(|| args.get(i).filter(|a| a.0.is_none()))?.1;
        // `None` is a bound left out.
        if matches!(&e.kind, ExprKind::Name(n) if n == "None") {
            return None;
        }
        // An integer next to a tensor would be read as an axis.
        Some(match int(e) {
            Some(v) => format!("{v}.0"),
            None => expr(e),
        })
    };
    // `a_max` of NumPy or an argument too many would be left out.
    if args.len() > 3
        || args[0].0.is_some_and(|n| n != "input")
        || args[1..]
            .iter()
            .any(|a| a.0.is_some_and(|n| n != "min" && n != "max"))
    {
        return None;
    }
    let x = expr(args[0].1);
    match (bound(1, "min"), bound(2, "max")) {
        (Some(lo), Some(hi)) => Some(format!("min(max({x}, {lo}), {hi})")),
        (Some(lo), None) => Some(format!("max({x}, {lo})")),
        (None, Some(hi)) => Some(format!("min({x}, {hi})")),
        (None, None) => None,
    }
}

/// `e` with each name that stands for an argument replaced by it.
fn filled(e: &Expr, args: &Args) -> Option<Expr> {
    // An axis has a name in the pattern and may be anywhere in the call.
    let arg = |a: &Arg| match a.name {
        Some(_) => None,
        None => Some(Arg {
            name: None,
            value: filled(&a.value, args)?,
        }),
    };
    let boxed = |e: &Expr| filled(e, args).map(Box::new);
    let kind = match &e.kind {
        ExprKind::Name(n) => {
            let i = match n.as_str() {
                "x" | "a" => 0,
                "n" | "b" => 1,
                _ => return None,
            };
            return args.get(i).map(|a| a.1.clone());
        }
        ExprKind::Neg(x) => ExprKind::Neg(boxed(x)?),
        ExprKind::Cast(x, d) => ExprKind::Cast(boxed(x)?, *d),
        ExprKind::Binary(op, l, r) => ExprKind::Binary(*op, boxed(l)?, boxed(r)?),
        ExprKind::Call(f, a) => {
            let mut a: Vec<Arg> = a.iter().map(arg).collect::<Option<_>>()?;
            // An integer next to a tensor would be read as an axis.
            if matches!(f.name.as_str(), "max" | "min") {
                for a in &mut a {
                    if let Some(v) = int(&a.value) {
                        a.value.kind = ExprKind::Float(v as f64);
                    }
                }
            }
            ExprKind::Call(f.clone(), a)
        }
        ExprKind::Field(x, f) => ExprKind::Field(boxed(x)?, f.clone()),
        ExprKind::Int(_) | ExprKind::Float(_) => e.kind.clone(),
        _ => return None,
    };
    Some(Expr { kind, span: e.span })
}
