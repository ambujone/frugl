//! The filters and tests of Jinja2 that chat templates use.

use super::methods::{float_of, int_of, len_arg, split_lines, strip};
use super::parse::unknown;
use super::text::{self, Dumps, escape, is_space, sorted, str_of};
use super::value::*;
use std::cmp::Ordering;
use std::sync::Arc;

pub const FILTERS: &[&str] = &[
    "abs",
    "attr",
    "batch",
    "capitalize",
    "count",
    "d",
    "default",
    "dictsort",
    "e",
    "escape",
    "first",
    "float",
    "format",
    "indent",
    "int",
    "items",
    "join",
    "last",
    "length",
    "list",
    "lower",
    "map",
    "max",
    "min",
    "reject",
    "rejectattr",
    "replace",
    "reverse",
    "round",
    "safe",
    "select",
    "selectattr",
    "sort",
    "string",
    "sum",
    "title",
    "tojson",
    "trim",
    "unique",
    "upper",
];

pub const TESTS: &[&str] = &[
    "!=",
    "<",
    "<=",
    "==",
    ">",
    ">=",
    "boolean",
    "callable",
    "defined",
    "divisibleby",
    "eq",
    "equalto",
    "escaped",
    "even",
    "false",
    "float",
    "ge",
    "greaterthan",
    "gt",
    "in",
    "integer",
    "iterable",
    "le",
    "lessthan",
    "lower",
    "lt",
    "mapping",
    "ne",
    "none",
    "number",
    "odd",
    "sameas",
    "sequence",
    "string",
    "true",
    "undefined",
    "upper",
];

/// The value as a text, which stays a `Markup` if it is one.
fn soft(env: &Env, v: &Val) -> Res<(Arc<str>, bool)> {
    Ok((str_of(env, v)?, matches!(v, Val::Str(_, true))))
}

/// The text of `v` after `f`.
fn mapped(env: &Env, v: &Val, f: impl Fn(&str) -> String) -> Res<Val> {
    let (s, safe) = soft(env, v)?;
    env.burn_text(s.len())?;
    Ok(Val::Str(f(&s).into(), safe))
}

pub fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    let Some(c) = chars.next() else {
        return String::new();
    };
    // Of a letter that turns into two, only the first one is large.
    let mut first = c.to_uppercase();
    let mut out: String = first.next().into_iter().collect();
    out += &first.collect::<String>().to_lowercase();
    out + &chars.as_str().to_lowercase()
}

/// Reads an attribute such as `name` or `function.name` of a value, for the
/// filters that take one.
struct Path(Vec<Val>);

impl Path {
    fn new(v: Option<Val>) -> Path {
        Path(match v {
            None | Some(Val::None) => Vec::new(),
            Some(Val::Str(s, _)) => {
                let part = |p: &str| match p.parse::<i128>() {
                    Ok(i) if p.bytes().all(|b| b.is_ascii_digit()) => Val::Int(i),
                    _ => p.into(),
                };
                s.split('.').map(part).collect()
            }
            Some(v) => vec![v],
        })
    }

    fn of(&self, env: &Env, v: &Val, default: &Option<Val>) -> Res<Val> {
        let mut v = v.clone();
        for part in &self.0 {
            v = getitem(env, &v, part)?;
            if let (Val::Undef(_), Some(d)) = (&v, default) {
                v = d.clone();
            }
        }
        Ok(v)
    }

    /// The value to sort by, where most filters ignore the case.
    fn key(&self, env: &Env, v: &Val, case: bool) -> Res<Val> {
        let v = self.of(env, v, &None)?;
        ignore_case(env, v, case)
    }
}

fn ignore_case(env: &Env, v: Val, case: bool) -> Res<Val> {
    match &v {
        Val::Str(..) if !case => mapped(env, &v, str::to_lowercase),
        _ => Ok(v),
    }
}

fn truthy(v: &Option<Val>) -> bool {
    v.as_ref().is_some_and(Val::truthy)
}

fn less(env: &Env, a: &Val, b: &Val) -> Res<bool> {
    Ok(cmp(env, a, b)? == Some(Ordering::Less))
}

/// Applies the filter `name`.
pub fn filter(env: &Env, name: &str, v: &Val, args: Args) -> Res<Val> {
    env.burn(1)?;
    match name {
        "d" | "default" => {
            let [value, boolean] = args.take(name, ["default_value", "boolean"], 0)?;
            let missing = matches!(v, Val::Undef(_)) || (truthy(&boolean) && !v.truthy());
            Ok(match missing {
                true => value.unwrap_or("".into()),
                false => v.clone(),
            })
        }
        "attr" => {
            let [attr] = args.take(name, ["name"], 1)?;
            let attr = attr.unwrap_or(Val::None);
            match (v, &attr) {
                (Val::Undef(what), _) => fail(&**what),
                // Only an attribute counts, not an item.
                (Val::Dict(_), _) => {
                    let empty = dict(env, Vec::new())?;
                    match getattr(env, &empty, attr.str()?)? {
                        Val::Method(_) => getattr(env, v, attr.str()?),
                        missing => Ok(missing),
                    }
                }
                _ => getattr(env, v, attr.str()?),
            }
        }
        "map" => map(env, v, args),
        "select" | "reject" | "selectattr" | "rejectattr" => select(env, name, v, args),
        "tojson" => tojson(env, v, args),
        "format" => {
            let (s, safe) = soft(env, v)?;
            let with = match (args.pos.is_empty(), args.named.is_empty()) {
                (false, false) => return fail("`format` takes values with names or without"),
                (true, false) => {
                    let named = args.named.into_iter();
                    dict(env, named.map(|(k, v)| (Val::Str(k, false), v)).collect())?
                }
                _ => tuple(args.pos)?,
            };
            Ok(Val::Str(text::printf(env, &s, &with, safe)?.into(), safe))
        }
        "abs" | "round" | "int" | "float" => number(env, name, v, args),
        "string" | "safe" | "e" | "escape" | "upper" | "lower" | "capitalize" | "title"
        | "trim" | "replace" | "indent" => string(env, name, v, args),
        _ if FILTERS.contains(&name) => items(env, name, v, args),
        _ => Err(unknown("filter", name)),
    }
}

fn string(env: &Env, name: &str, v: &Val, args: Args) -> Res<Val> {
    match name {
        "trim" => {
            let [chars] = args.take(name, ["chars"], 0)?;
            let (s, safe) = soft(env, v)?;
            env.burn_text(s.len())?;
            Ok(Val::Str(strip(env, &s, &chars, true, true)?.into(), safe))
        }
        "replace" => {
            let [old, new, count] = args.take(name, ["old", "new", "count"], 2)?;
            let text = |v: &Option<Val>| str_of(env, v.as_ref().unwrap_or(&Val::None));
            let (s, old, new) = (str_of(env, v)?, text(&old)?, text(&new)?);
            let s = super::methods::replace(env, &s, &old, &new, len_arg(&count)?)?;
            Ok(s.into())
        }
        "indent" => {
            let [width, first, blank] = args.take(name, ["width", "first", "blank"], 0)?;
            let (s, safe) = match v {
                Val::Str(s, safe) => (s, *safe),
                _ => return fail(format!("cannot indent a {}", v.kind())),
            };
            let indent = match width {
                Some(Val::Str(s, _)) => s,
                Some(v) => {
                    let n = usize::try_from(v.int()?.max(0)).unwrap_or(usize::MAX);
                    env.burn_text(n)?;
                    " ".repeat(n).into()
                }
                None => "    ".into(),
            };
            let s = format!("{s}\n");
            let lines = split_lines(&s, false);
            env.burn_text(s.len() + indent.len().saturating_mul(lines.len()))?;
            let mut out = String::new();
            for (i, line) in lines.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                }
                let here = match i {
                    0 => truthy(&first),
                    _ => truthy(&blank) || !line.is_empty(),
                };
                if here {
                    out += &indent;
                }
                out += line;
            }
            Ok(Val::Str(out.into(), safe))
        }
        _ => {
            let [] = args.take(name, [], 0)?;
            match name {
                "string" => soft(env, v).map(|(s, safe)| Val::Str(s, safe)),
                "safe" => Ok(Val::Str(str_of(env, v)?, true)),
                "upper" => mapped(env, v, str::to_uppercase),
                "lower" => mapped(env, v, str::to_lowercase),
                "capitalize" => mapped(env, v, capitalize),
                "title" => {
                    let (s, _) = soft(env, v)?;
                    env.burn_text(s.len())?;
                    let mut start = true;
                    let mut out = String::new();
                    for c in s.to_lowercase().chars() {
                        if start {
                            out.extend(c.to_uppercase());
                        } else {
                            out.push(c);
                        }
                        start = is_space(c) || "-({[<".contains(c);
                    }
                    Ok(out.into())
                }
                _ => match soft(env, v)? {
                    (s, true) => Ok(Val::Str(s, true)),
                    (s, false) => {
                        env.burn_text(s.len())?;
                        Ok(Val::Str(escape(&s).into(), true))
                    }
                },
            }
        }
    }
}

fn number(env: &Env, name: &str, v: &Val, args: Args) -> Res<Val> {
    if let Val::Undef(what) = v {
        return fail(&**what);
    }
    match name {
        "abs" => {
            let [] = args.take(name, [], 0)?;
            match num(v) {
                Some(Num::Int(i)) => match i.checked_abs() {
                    Some(i) => Ok(Val::Int(i)),
                    None => fail("the whole number is too large"),
                },
                Some(Num::Float(x)) => Ok(Val::Float(x.abs())),
                None => fail(format!("`abs` needs a number, not a {}", v.kind())),
            }
        }
        "int" => {
            let [default, base] = args.take(name, ["default", "base"], 0)?;
            let base = base.map_or(Ok(10), |b| b.int())?;
            Ok(int_of(v, base)?.map_or(default.unwrap_or(Val::Int(0)), Val::Int))
        }
        "float" => {
            let [default] = args.take(name, ["default"], 0)?;
            Ok(float_of(v).map_or(default.unwrap_or(Val::Float(0.0)), Val::Float))
        }
        _ => {
            let [precision, method] = args.take(name, ["precision", "method"], 0)?;
            let p = precision.map_or(Ok(0), |p| p.int())?;
            let method = method.unwrap_or("common".into());
            let Some(x) = num(v) else {
                return fail(format!("`round` needs a number, not a {}", v.kind()));
            };
            round(env, x, p, method.str()?)
        }
    }
}

fn round(env: &Env, x: Num, p: i128, method: &str) -> Res<Val> {
    match (method, x) {
        ("common", Num::Int(i)) if p >= 0 => Ok(Val::Int(i)),
        // Python rounds a tie to the even number.
        ("common", Num::Int(i)) => {
            let Some(unit) = 10i128.checked_pow(p.unsigned_abs().min(99) as u32) else {
                return Ok(Val::Int(0));
            };
            let (q, r) = (i.div_euclid(unit), i.rem_euclid(unit));
            let up = r > unit / 2 || (r == unit / 2 && q % 2 != 0);
            match (q + up as i128).checked_mul(unit) {
                Some(i) => Ok(Val::Int(i)),
                None => fail("the whole number is too large"),
            }
        }
        ("common", Num::Float(x)) => Ok(Val::Float(if !x.is_finite() || p > 330 {
            x
        } else if p >= 0 {
            let s = format!("{x:.*}", p as usize);
            s.parse().unwrap_or(x)
        } else {
            let unit = 10f64.powi(p.max(-400) as i32);
            (x * unit).round_ties_even() / unit
        })),
        ("ceil" | "floor", x) => {
            let x = match x {
                Num::Int(i) => Val::Int(i),
                Num::Float(x) => Val::Float(x),
            };
            let unit = math(env, Math::Pow, &Val::Int(10), &Val::Int(p))?;
            let x = num(&math(env, Math::Mul, &x, &unit)?).map_or(0.0, Num::float);
            if !x.is_finite() {
                return fail("cannot round what is not a finite number");
            }
            let x = if method == "ceil" {
                x.ceil()
            } else {
                x.floor()
            };
            // Python has a whole number here, which has no -0.
            math(env, Math::Div, &Val::Float(x + 0.0), &unit)
        }
        _ => fail("the method of `round` must be common, ceil or floor"),
    }
}

/// The filters that take many items.
fn items(env: &Env, name: &str, v: &Val, args: Args) -> Res<Val> {
    match name {
        "length" | "count" => {
            let [] = args.take(name, [], 0)?;
            Ok(v.len()?.into())
        }
        "list" => {
            let [] = args.take(name, [], 0)?;
            Ok(Val::List(v.items(env)?))
        }
        "items" => {
            let [] = args.take(name, [], 0)?;
            match v {
                Val::Undef(_) => iter(Vec::new()),
                Val::Dict(d) => {
                    let pair = |(k, v): &(Val, Val)| tuple(vec![k.clone(), v.clone()]);
                    iter(d.items.iter().map(pair).collect::<Res<_>>()?)
                }
                _ => fail(format!("`items` needs a dict, not a {}", v.kind())),
            }
        }
        "first" => {
            let [] = args.take(name, [], 0)?;
            let first = match v {
                Val::Iter(i) => i.items.borrow_mut().pop_front(),
                _ => v.items(env)?.items.first().cloned(),
            };
            Ok(first.unwrap_or(Val::Undef("the list has no first item".into())))
        }
        "last" => {
            let [] = args.take(name, [], 0)?;
            if let Val::Iter(_) = v {
                return fail("an iterator has no last item");
            }
            let last = v.items(env)?.items.last().cloned();
            Ok(last.unwrap_or(Val::Undef("the list has no last item".into())))
        }
        "reverse" => {
            let [] = args.take(name, [], 0)?;
            if let Val::Str(s, safe) = v {
                env.burn_text(s.len())?;
                let s: String = s.chars().rev().collect();
                return Ok(Val::Str(s.into(), *safe));
            }
            let mut items = v.items(env)?.items.to_vec();
            items.reverse();
            match v {
                Val::Iter(_) => list(items),
                _ => iter(items),
            }
        }
        "join" => {
            let [d, attribute] = args.take(name, ["d", "attribute"], 0)?;
            let path = Path::new(attribute);
            let d = d.map_or(Ok("".into()), |d| str_of(env, &d))?;
            let mut out = String::new();
            for (i, v) in v.items(env)?.items.iter().enumerate() {
                let s = str_of(env, &path.of(env, v, &None)?)?;
                env.burn_text(s.len() + d.len())?;
                if i > 0 {
                    out += &d;
                }
                out += &s;
            }
            Ok(out.into())
        }
        "sum" => {
            let [attribute, start] = args.take(name, ["attribute", "start"], 0)?;
            let path = Path::new(attribute);
            let mut sum = start.unwrap_or(Val::Int(0));
            if let Val::Str(..) = sum {
                return fail("`sum` cannot add strings");
            }
            for v in &v.items(env)?.items {
                sum = math(env, Math::Add, &sum, &path.of(env, v, &None)?)?;
            }
            Ok(sum)
        }
        "min" | "max" => {
            let [case, attribute] = args.take(name, ["case_sensitive", "attribute"], 0)?;
            let (path, case) = (Path::new(attribute), truthy(&case));
            let mut best: Option<(Val, Val)> = None;
            for v in &v.items(env)?.items {
                let key = path.key(env, v, case)?;
                let better = match &best {
                    None => true,
                    Some((b, _)) if name == "min" => less(env, &key, b)?,
                    Some((b, _)) => less(env, b, &key)?,
                };
                if better {
                    best = Some((key, v.clone()));
                }
            }
            Ok(best.map_or(Val::Undef("the list has no items".into()), |b| b.1))
        }
        "sort" => {
            let names = ["reverse", "case_sensitive", "attribute"];
            let [reverse, case, attribute] = args.take(name, names, 0)?;
            let paths: Vec<Path> = match &attribute {
                Some(Val::Str(s, _)) => s.split(',').map(|p| Path::new(Some(p.into()))).collect(),
                _ => vec![Path::new(attribute)],
            };
            let case = truthy(&case);
            let keyed = |v: &Val| {
                let keys = paths.iter().map(|p| p.key(env, v, case));
                Ok((list(keys.collect::<Res<_>>()?)?, v.clone()))
            };
            let items = v.items(env)?.items.iter().map(keyed).collect::<Res<_>>()?;
            by_key(env, items, truthy(&reverse))
        }
        "dictsort" => {
            let names = ["case_sensitive", "by", "reverse"];
            let [case, by, reverse] = args.take(name, names, 0)?;
            let by = by.unwrap_or("key".into());
            let by_value = match &**by.str()? {
                "key" => false,
                "value" => true,
                _ => return fail("`dictsort` can sort by `key` or `value`"),
            };
            let Val::Dict(d) = v else {
                return fail(format!("`dictsort` needs a dict, not a {}", v.kind()));
            };
            let keyed = |(k, v): &(Val, Val)| {
                let key = if by_value { v } else { k }.clone();
                let key = ignore_case(env, key, truthy(&case))?;
                Ok((key, tuple(vec![k.clone(), v.clone()])?))
            };
            let items = d.items.iter().map(keyed).collect::<Res<_>>()?;
            by_key(env, items, truthy(&reverse))
        }
        "unique" => {
            let [case, attribute] = args.take(name, ["case_sensitive", "attribute"], 0)?;
            let (path, case) = (Path::new(attribute), truthy(&case));
            let mut seen: Vec<Val> = Vec::new();
            let mut out = Vec::new();
            'next: for v in &v.items(env)?.items {
                let key = path.key(env, v, case)?;
                hashable(&key)?;
                for s in &seen {
                    if eq(env, s, &key)? {
                        continue 'next;
                    }
                }
                seen.push(key);
                out.push(v.clone());
            }
            iter(out)
        }
        // The one that is left is `batch`.
        _ => {
            let [count, fill] = args.take(name, ["linecount", "fill_with"], 1)?;
            let n = match usize::try_from(count.map_or(Ok(0), |n| n.int())?) {
                Ok(n) if n > 0 => n,
                _ => return fail("`batch` needs a positive number"),
            };
            let mut out = Vec::new();
            for part in v.items(env)?.items.chunks(n) {
                let mut part = part.to_vec();
                if let Some(fill) = fill.as_ref().filter(|f| !matches!(f, Val::None)) {
                    env.burn_items(n - part.len())?;
                    part.resize(n, fill.clone());
                }
                out.push(list(part)?);
            }
            iter(out)
        }
    }
}

/// The values of pairs in the order of their keys.
fn by_key(env: &Env, items: Vec<(Val, Val)>, reverse: bool) -> Res<Val> {
    let items = sorted(env, items, reverse, |a, b| less(env, &a.0, &b.0))?;
    list(items.into_iter().map(|m| m.1).collect())
}

fn map(env: &Env, v: &Val, mut args: Args) -> Res<Val> {
    if !v.truthy() {
        return iter(Vec::new());
    }
    let items = v.items(env)?;
    let mut out = Vec::new();
    if args.pos.is_empty() && args.named.iter().any(|a| &*a.0 == "attribute") {
        let [attribute, default] = args.take("map", ["attribute", "default"], 0)?;
        let default = default.filter(|d| !matches!(d, Val::None));
        let path = Path::new(attribute);
        for v in &items.items {
            out.push(path.of(env, v, &default)?);
        }
    } else {
        if args.pos.is_empty() {
            return fail("`map` needs a filter or `attribute`");
        }
        let name = args.pos.remove(0);
        for v in &items.items {
            out.push(filter(env, name.str()?, v, copy(env, &args)?)?);
        }
    }
    iter(out)
}

fn copy(env: &Env, args: &Args) -> Res<Args> {
    env.burn(args.pos.len() + args.named.len())?;
    Ok(Args {
        pos: args.pos.clone(),
        named: args.named.clone(),
    })
}

/// `select` and `reject`, by the item or by an attribute of it.
fn select(env: &Env, name: &str, v: &Val, mut args: Args) -> Res<Val> {
    if !v.truthy() {
        return iter(Vec::new());
    }
    let mut path = Path::new(None);
    if name.ends_with("attr") {
        if args.pos.is_empty() {
            return fail(format!("`{name}` needs an attribute"));
        }
        path = Path::new(Some(args.pos.remove(0)));
    }
    let by = (!args.pos.is_empty()).then(|| args.pos.remove(0));
    let mut out = Vec::new();
    for v in &v.items(env)?.items {
        let value = path.of(env, v, &None)?;
        let yes = match &by {
            Some(by) => test(env, by.str()?, &value, copy(env, &args)?)?,
            None => value.truthy(),
        };
        if yes == name.starts_with("select") {
            out.push(v.clone());
        }
    }
    iter(out)
}

/// `json.dumps` with the defaults of transformers.
fn tojson(env: &Env, v: &Val, args: Args) -> Res<Val> {
    let names = ["ensure_ascii", "indent", "separators", "sort_keys"];
    let [ascii, indent, separators, sort] = args.take("tojson", names, 0)?;
    let indent = match indent {
        None | Some(Val::None) => None,
        Some(Val::Str(s, _)) => Some(s.to_string()),
        Some(v) => {
            let n = usize::try_from(v.int()?.max(0)).unwrap_or(usize::MAX);
            env.burn_text(n)?;
            Some(" ".repeat(n))
        }
    };
    let (item, key) = match separators {
        None | Some(Val::None) => {
            let item = if indent.is_some() { "," } else { ", " };
            (item.into(), ": ".into())
        }
        Some(v) => match &v.items(env)?.items[..] {
            [item, key] => (item.str()?.clone(), key.str()?.clone()),
            _ => return fail("`separators` needs two strings"),
        },
    };
    let dumps = Dumps {
        ascii: truthy(&ascii),
        indent,
        item,
        key,
        sort: truthy(&sort),
    };
    let mut out = String::new();
    dumps.write(env, v, &mut out, 0)?;
    Ok(out.into())
}

/// Whether the value passes the test `name`.
pub fn test(env: &Env, name: &str, v: &Val, args: Args) -> Res<bool> {
    env.burn(1)?;
    let two = |args: Args| -> Res<Val> {
        let [other] = args.take(name, [""], 1)?;
        Ok(other.unwrap_or(Val::None))
    };
    let remainder = |by: Val| math(env, Math::Mod, v, &by);
    match name {
        "==" | "eq" | "equalto" => return eq(env, v, &two(args)?),
        "!=" | "ne" => return Ok(!eq(env, v, &two(args)?)?),
        "<" | "lt" | "lessthan" => return compare(env, "<", v, &two(args)?),
        "<=" | "le" => return compare(env, "<=", v, &two(args)?),
        ">" | "gt" | "greaterthan" => return compare(env, ">", v, &two(args)?),
        ">=" | "ge" => return compare(env, ">=", v, &two(args)?),
        "in" => return contains(env, &two(args)?, v),
        "sameas" => return Ok(same(v, &two(args)?)),
        "divisibleby" => return eq(env, &remainder(two(args)?)?, &Val::Int(0)),
        _ => {}
    }
    let [] = args.take(name, [], 0)?;
    let cased = |f: fn(char) -> bool, not: fn(char) -> bool| -> Res<bool> {
        let s = str_of(env, v)?;
        Ok(s.chars().any(f) && !s.chars().any(not))
    };
    Ok(match name {
        "defined" => !matches!(v, Val::Undef(_)),
        "undefined" => matches!(v, Val::Undef(_)),
        "none" => matches!(v, Val::None),
        "boolean" => matches!(v, Val::Bool(_)),
        "true" => matches!(v, Val::Bool(true)),
        "false" => matches!(v, Val::Bool(false)),
        "integer" => matches!(v, Val::Int(_)),
        "float" => matches!(v, Val::Float(_)),
        "number" => num(v).is_some(),
        "string" => matches!(v, Val::Str(..)),
        "escaped" => matches!(v, Val::Str(_, true)),
        "mapping" => matches!(v, Val::Dict(_)),
        "iterable" => v.iterable(),
        "sequence" => v.iterable() && !matches!(v, Val::Iter(_) | Val::View(..) | Val::Loop(_)),
        "callable" => matches!(
            v,
            Val::Macro(_) | Val::Method(_) | Val::Func(_) | Val::Loop(_) | Val::Undef(_)
        ),
        "odd" => eq(env, &remainder(Val::Int(2))?, &Val::Int(1))?,
        "even" => eq(env, &remainder(Val::Int(2))?, &Val::Int(0))?,
        "lower" => cased(char::is_lowercase, char::is_uppercase)?,
        "upper" => cased(char::is_uppercase, char::is_lowercase)?,
        _ => return Err(unknown("test", name)),
    })
}

/// One operator of `a < b` and the like.
pub fn compare(env: &Env, op: &str, a: &Val, b: &Val) -> Res<bool> {
    Ok(match op {
        "==" => eq(env, a, b)?,
        "!=" => !eq(env, a, b)?,
        "in" => contains(env, b, a)?,
        "not in" => !contains(env, b, a)?,
        "<" => cmp(env, a, b)?.is_some_and(Ordering::is_lt),
        "<=" => cmp(env, a, b)?.is_some_and(Ordering::is_le),
        ">" => cmp(env, a, b)?.is_some_and(Ordering::is_gt),
        _ => cmp(env, a, b)?.is_some_and(Ordering::is_ge),
    })
}
