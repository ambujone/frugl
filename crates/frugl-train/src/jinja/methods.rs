//! The methods of Python's `str`, `dict` and `list` and the functions that
//! every template has.

use super::filters::capitalize;
use super::text::{self, escape, is_space, str_of};
use super::value::*;
use std::sync::Arc;

/// The functions of a template.
pub const FUNCTIONS: [&str; 5] = [
    "dict",
    "namespace",
    "raise_exception",
    "range",
    "strftime_now",
];

pub fn function(env: &Env, name: &str, args: Args) -> Res<Val> {
    match name {
        "raise_exception" => {
            let [message] = args.take(name, ["message"], 1)?;
            fail(&*str_of(env, &message.unwrap_or(Val::None))?)
        }
        "strftime_now" => {
            let [format] = args.take(name, ["format"], 1)?;
            let Some(now) = crate::sys::local_time() else {
                return fail("the time of this system is not known");
            };
            Ok(text::strftime(format.unwrap_or(Val::None).str()?, now)?.into())
        }
        "range" => {
            let [a, b, c] = args.take(name, ["", "", ""], 1)?;
            let int = |v: Option<Val>, default| v.map_or(Ok(default), |v| v.int());
            let (start, stop) = match b {
                Some(_) => (int(a, 0)?, int(b, 0)?),
                None => (0, int(a, 0)?),
            };
            let step = int(c, 1)?;
            if step == 0 {
                return fail("the step of `range` cannot be 0");
            }
            if [start, stop, step]
                .iter()
                .any(|i| i.unsigned_abs() > 1 << 62)
            {
                return fail("a number of `range` is too large");
            }
            let range = Range { start, stop, step };
            // The sandbox of Jinja2 has this limit.
            if range.len() > 100_000 {
                return fail("`range` has more than 100000 numbers");
            }
            Ok(Val::Range(range))
        }
        _ => {
            let Args { mut pos, named } = args;
            if pos.len() > 1 {
                return fail(format!("`{name}` takes at most one value without a name"));
            }
            let mut members = match pos.pop() {
                None => Vec::new(),
                Some(Val::Dict(d)) => d.items.clone(),
                Some(Val::Undef(what)) => return fail(&*what),
                Some(v) => {
                    let mut members = Vec::new();
                    for pair in &v.items(env)?.items {
                        match &pair.items(env)?.items[..] {
                            [k, v] => members.push((k.clone(), v.clone())),
                            _ => return fail(format!("`{name}` needs pairs")),
                        }
                    }
                    members
                }
            };
            members.extend(named.into_iter().map(|(k, v)| (Val::Str(k, false), v)));
            let made = dict(env, members)?;
            let ("namespace", Val::Dict(d)) = (name, &made) else {
                return Ok(made);
            };
            let space = Scope::default();
            for (k, v) in &d.items {
                set_attr(&space, k.str()?, v.clone())?;
            }
            let space = std::rc::Rc::new(space);
            env.spaces.borrow_mut().push(space.clone());
            Ok(Val::Space(space))
        }
    }
}

/// Sets an attribute of a namespace.
pub fn set_attr(space: &Space, name: &Arc<str>, v: Val) -> Res<()> {
    if name.starts_with('_') {
        return fail(format!(
            "a namespace cannot hold `{name}`, which starts with _"
        ));
    }
    space.set(name, v);
    Ok(())
}

pub fn method(env: &Env, on: &Val, name: &'static str, args: Args) -> Res<Val> {
    match on {
        Val::Str(s, safe) => str_method(env, s, *safe, name, args),
        Val::Dict(d) => {
            let view = |kind, f: fn(&(Val, Val)) -> Res<Val>| {
                env.burn(d.items.len())?;
                let items = seq(d.items.iter().map(f).collect::<Res<_>>()?)?;
                Ok(Val::View(kind, items))
            };
            if name == "get" {
                let [key, default] = args.take(name, ["", ""], 1)?;
                let key = key.unwrap_or(Val::None);
                hashable(&key)?;
                let found = d.get(env, &key)?;
                return Ok(found.or(default).unwrap_or(Val::None));
            }
            if name == "fromkeys" {
                return fail("the method `fromkeys` is not supported");
            }
            let [] = args.take(name, [], 0)?;
            match name {
                "keys" => view("dict_keys", |m| Ok(m.0.clone())),
                "values" => view("dict_values", |m| Ok(m.1.clone())),
                "items" => view("dict_items", |m| tuple(vec![m.0.clone(), m.1.clone()])),
                _ => Ok(on.clone()),
            }
        }
        Val::Loop(l) if name == "cycle" => {
            if args.pos.is_empty() || !args.named.is_empty() {
                return fail("`cycle` needs values without names");
            }
            Ok(args.pos[l.at.get() % args.pos.len()].clone())
        }
        Val::List(_) | Val::Tuple(_) | Val::Range(_) if name == "copy" => {
            let [] = args.take(name, [], 0)?;
            Ok(on.clone())
        }
        Val::List(_) | Val::Tuple(_) | Val::Range(_) => {
            let items = on.items(env)?;
            if name == "count" {
                let [item] = args.take(name, [""], 1)?;
                let item = item.unwrap_or(Val::None);
                let mut n = 0;
                for v in &items.items {
                    n += eq(env, v, &item)? as i128;
                }
                return Ok(Val::Int(n));
            }
            let [item, start, stop] = args.take(name, ["", "", ""], 1)?;
            let item = item.unwrap_or(Val::None);
            let n = items.items.len();
            let (from, to) = (place(&start, n, 0)?, place(&stop, n, n)?);
            for (i, v) in items.items.iter().enumerate().take(to).skip(from) {
                if eq(env, v, &item)? {
                    return Ok(i.into());
                }
            }
            fail("the item is not in the list")
        }
        _ => fail(format!("the method `{name}` is not supported")),
    }
}

/// A place in `n` items, which counts from the end if negative. It can be
/// after the end.
fn place(v: &Option<Val>, n: usize, default: usize) -> Res<usize> {
    let i = match v {
        None | Some(Val::None) => return Ok(default),
        Some(v) => v.int()?,
    };
    let i = if i < 0 {
        i.saturating_add(n as i128)
    } else {
        i
    };
    Ok(usize::try_from(i.max(0)).unwrap_or(usize::MAX))
}

/// A largest count, where none and a negative one mean no limit.
pub fn len_arg(v: &Option<Val>) -> Res<Option<usize>> {
    match v {
        None | Some(Val::None) => Ok(None),
        Some(v) => Ok(usize::try_from(v.int()?).ok()),
    }
}

/// Removes white space or any of `chars` from the ends of `s`.
pub fn strip<'a>(
    env: &Env,
    s: &'a str,
    chars: &Option<Val>,
    left: bool,
    right: bool,
) -> Res<&'a str> {
    let set = match chars {
        None | Some(Val::None) => None,
        Some(v) => Some(v.str()?),
    };
    // Each character of `s` may look at all of `chars`.
    env.burn(s.len().saturating_mul(set.map_or(0, |set| set.len())) / 32)?;
    let cut = |c: char| set.map_or(is_space(c), |set| set.contains(c));
    let s = if left { s.trim_start_matches(cut) } else { s };
    Ok(if right { s.trim_end_matches(cut) } else { s })
}

pub fn replace(env: &Env, s: &str, old: &str, new: &str, count: Option<usize>) -> Res<String> {
    let count = count.unwrap_or(usize::MAX);
    let n = s.matches(old).count().min(count);
    env.burn_text(s.len().saturating_add(n.saturating_mul(new.len())))?;
    Ok(s.replacen(old, new, count))
}

/// Python's `splitlines`, which knows more line breaks than `\n`.
pub fn split_lines(s: &str, keep: bool) -> Vec<&str> {
    const BREAKS: [char; 10] = [
        '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}',
    ];
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(i) = rest.find(BREAKS) {
        let n = match rest[i..].starts_with("\r\n") {
            true => 2,
            false => rest[i..].chars().next().map_or(1, char::len_utf8),
        };
        out.push(&rest[..if keep { i + n } else { i }]);
        rest = &rest[i + n..];
    }
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

/// `split` and `rsplit`.
fn split<'a>(s: &'a str, sep: Option<&str>, max: Option<usize>, right: bool) -> Vec<&'a str> {
    let max = max.unwrap_or(usize::MAX);
    let mut out = Vec::new();
    if let Some(sep) = sep {
        let parts = max.saturating_add(1);
        if right {
            out.extend(s.rsplitn(parts, sep));
        } else {
            out.extend(s.splitn(parts, sep));
        }
    } else {
        // White space at the ends and more than one between words count
        // for nothing.
        let mut rest = s;
        loop {
            rest = match right {
                true => rest.trim_end_matches(is_space),
                false => rest.trim_start_matches(is_space),
            };
            if rest.is_empty() {
                break;
            }
            let cut = if out.len() == max {
                None
            } else if right {
                let i = rest.rfind(is_space);
                i.map(|i| i + rest[i..].chars().next().map_or(1, char::len_utf8))
            } else {
                rest.find(is_space)
            };
            let Some(i) = cut else {
                out.push(rest);
                break;
            };
            let (a, b) = rest.split_at(i);
            out.push(if right { b } else { a });
            rest = if right { a } else { b };
        }
    }
    if right {
        out.reverse();
    }
    out
}

fn str_method(env: &Env, s: &str, safe: bool, name: &'static str, args: Args) -> Res<Val> {
    env.burn_text(s.len())?;
    // The methods of a `Markup` return one.
    let made = |s: String| Ok(Val::Str(s.into(), safe));
    let part = |s: &str| Val::Str(s.into(), safe);
    match name {
        "strip" | "lstrip" | "rstrip" => {
            let [chars] = args.take(name, [""], 0)?;
            let (left, right) = (name != "rstrip", name != "lstrip");
            made(strip(env, s, &chars, left, right)?.into())
        }
        "split" | "rsplit" => {
            let [sep, max] = args.take(name, ["sep", "maxsplit"], 0)?;
            let sep = sep.filter(|s| !matches!(s, Val::None));
            let sep = sep.as_ref().map(Val::str).transpose()?;
            if sep.is_some_and(|s| s.is_empty()) {
                return fail("cannot split at an empty string");
            }
            let parts = split(s, sep.map(|s| &**s), len_arg(&max)?, name == "rsplit");
            env.burn_items(parts.len())?;
            list(parts.into_iter().map(part).collect())
        }
        "splitlines" => {
            let [keep] = args.take(name, ["keepends"], 0)?;
            let lines = split_lines(s, keep.is_some_and(|k| k.truthy()));
            env.burn_items(lines.len())?;
            list(lines.into_iter().map(part).collect())
        }
        "partition" | "rpartition" => {
            let [sep] = args.take(name, [""], 1)?;
            let sep = sep.unwrap_or(Val::None);
            let sep = sep.str()?;
            if sep.is_empty() {
                return fail("cannot split at an empty string");
            }
            let right = name == "rpartition";
            let found = match right {
                true => s.rsplit_once(&**sep),
                false => s.split_once(&**sep),
            };
            let parts = match found {
                Some((a, b)) => [a, sep, b],
                None if right => ["", "", s],
                None => [s, "", ""],
            };
            tuple(parts.into_iter().map(part).collect())
        }
        "replace" => {
            let [old, new, count] = args.take(name, ["", "", "count"], 2)?;
            let (old, new) = (old.unwrap_or(Val::None), new.unwrap_or(Val::None));
            let new = match safe && !matches!(new, Val::Str(_, true)) {
                true => escape(new.str()?).into(),
                false => new.str()?.clone(),
            };
            made(replace(env, s, old.str()?, &new, len_arg(&count)?)?)
        }
        "removeprefix" | "removesuffix" => {
            let [cut] = args.take(name, [""], 1)?;
            let cut = cut.unwrap_or(Val::None);
            let cut = &**cut.str()?;
            let rest = match name {
                "removeprefix" => s.strip_prefix(cut),
                _ => s.strip_suffix(cut),
            };
            made(rest.unwrap_or(s).into())
        }
        "join" => {
            let [items] = args.take(name, [""], 1)?;
            let mut out = String::new();
            let items = items.unwrap_or(Val::None).items(env)?;
            for (i, v) in items.items.iter().enumerate() {
                if i > 0 {
                    out += s;
                }
                let item = match v {
                    v if safe && !matches!(v, Val::Str(_, true)) => escape(&str_of(env, v)?).into(),
                    v => v.str()?.clone(),
                };
                env.burn_text(s.len() + item.len())?;
                out += &item;
            }
            made(out)
        }
        "format" => made(format(env, s, safe, args)?),
        "startswith" | "endswith" | "count" | "find" | "rfind" | "index" | "rindex" => {
            search(env, s, name, args)
        }
        "center" | "ljust" | "rjust" => {
            let [width, fill] = args.take(name, ["", ""], 1)?;
            let width = place(&width, 0, 0)?;
            let fill = fill.unwrap_or(" ".into());
            let fill = fill.str()?;
            if fill.chars().count() != 1 {
                return fail(format!("`{name}` fills with one character"));
            }
            let n = width.saturating_sub(s.chars().count());
            env.burn_text(n.saturating_mul(fill.len()))?;
            let left = match name {
                "ljust" => 0,
                "rjust" => n,
                _ => n / 2 + (n & width & 1),
            };
            made([&fill.repeat(left), s, &fill.repeat(n - left)].concat())
        }
        "zfill" => {
            let [width] = args.take(name, [""], 1)?;
            let n = place(&width, 0, 0)?.saturating_sub(s.chars().count());
            env.burn_text(n)?;
            let (sign, digits) = s.split_at(s.starts_with(['+', '-']) as usize);
            made([sign, &"0".repeat(n), digits].concat())
        }
        _ => {
            let [] = args.take(name, [], 0)?;
            let all = |f: fn(char) -> bool| Ok(Val::Bool(!s.is_empty() && s.chars().all(f)));
            let cased = |f: fn(char) -> bool, not: fn(char) -> bool| {
                Ok(Val::Bool(s.chars().any(f) && !s.chars().any(not)))
            };
            match name {
                "upper" => made(s.to_uppercase()),
                "lower" => made(s.to_lowercase()),
                "capitalize" => made(capitalize(s)),
                "title" => {
                    let mut out = String::new();
                    let mut inside = false;
                    for c in s.chars() {
                        if inside {
                            out.extend(c.to_lowercase());
                        } else {
                            out += &capitalize(c.encode_utf8(&mut [0; 4]));
                        }
                        inside = c.is_lowercase() || c.is_uppercase();
                    }
                    made(out)
                }
                "swapcase" => {
                    let mut out = String::new();
                    for c in s.chars() {
                        if c.is_uppercase() {
                            out.extend(c.to_lowercase());
                        } else {
                            out.extend(c.to_uppercase());
                        }
                    }
                    made(out)
                }
                "isdigit" | "isdecimal" if s.chars().all(|c| c.is_ascii() || !c.is_numeric()) => {
                    all(|c| c.is_ascii_digit())
                }
                "isnumeric" => all(char::is_numeric),
                "isalnum" => all(char::is_alphanumeric),
                "isalpha" => all(char::is_alphabetic),
                "isspace" => all(is_space),
                "isascii" => Ok(Val::Bool(s.is_ascii())),
                "islower" => cased(char::is_lowercase, char::is_uppercase),
                "isupper" => cased(char::is_uppercase, char::is_lowercase),
                _ => fail(format!("the method `{name}` is not supported here")),
            }
        }
    }
}

/// The methods that look for a text between two places.
fn search(env: &Env, s: &str, name: &str, args: Args) -> Res<Val> {
    let [what, start, stop] = args.take(name, ["", "", ""], 1)?;
    let what = what.unwrap_or(Val::None);
    let ends = name.ends_with("with");
    let n = s.chars().count();
    let (from, to) = (place(&start, n, 0)?, place(&stop, n, n)?.min(n));
    let byte = |i: usize| s.char_indices().nth(i).map_or(s.len(), |c| c.0);
    let part = (from <= to).then(|| &s[byte(from)..byte(to)]);
    if ends {
        let one = |v: &Val| {
            let v = v.str()?;
            Ok(part.is_some_and(|s| match name {
                "startswith" => s.starts_with(&**v),
                _ => s.ends_with(&**v),
            }))
        };
        if let Val::Tuple(all) = &what {
            for v in &all.items {
                env.burn(1)?;
                if one(v)? {
                    return Ok(Val::Bool(true));
                }
            }
            return Ok(Val::Bool(false));
        }
        return Ok(Val::Bool(one(&what)?));
    }
    let what = what.str()?;
    if name == "count" {
        return Ok(part.map_or(0, |s| s.matches(&**what).count()).into());
    }
    let found = part.and_then(|s| {
        let i = match name.starts_with('r') {
            true => s.rfind(&**what),
            false => s.find(&**what),
        };
        i.map(|i| from + s[..i].chars().count())
    });
    match found {
        Some(i) => Ok(i.into()),
        None if name.ends_with("find") => Ok(Val::Int(-1)),
        None => fail("the text was not found"),
    }
}

/// `str.format`. If `safe`, what it puts in is escaped.
fn format(env: &Env, s: &str, safe: bool, args: Args) -> Res<String> {
    let mut next = Some(0);
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find(['{', '}']) {
        out += &rest[..i];
        let brace = &rest[i..i + 1];
        rest = &rest[i + 1..];
        if let Some(r) = rest.strip_prefix(brace) {
            out += brace;
            rest = r;
            continue;
        }
        // The end of the field, after the ends of those in its format.
        let mut open = 1;
        let end = rest.find(|c| {
            open += (c == '{') as i32 - (c == '}') as i32;
            open == 0
        });
        let (Some(end), "{") = (end, brace) else {
            return fail("a single `{` or `}` in a format");
        };
        let field = &rest[..end];
        rest = &rest[end + 1..];
        let (field, spec) = field.split_once(':').unwrap_or((field, ""));
        let (field, convert) = match field.split_once('!') {
            Some((field, c)) => (field, Some(c)),
            None => (field, None),
        };
        let mut v = field_value(env, field, &args, &mut next)?;
        match convert {
            None => {}
            Some("s") => v = Val::Str(str_of(env, &v)?, false),
            Some("r") => v = text::repr(env, &v)?.into(),
            Some(c) => return fail(format!("unknown conversion `!{c}` in a format")),
        }
        // A format can take its parts from values too.
        let mut full = String::new();
        let mut spec = spec;
        while let Some((before, r)) = spec.split_once('{') {
            let Some((field, r)) = r.split_once('}') else {
                return fail("a single `{` in a format");
            };
            full += before;
            full += &str_of(env, &field_value(env, field, &args, &mut next)?)?;
            spec = r;
        }
        full += spec;
        if full.contains('}') || (safe && !full.is_empty() && matches!(v, Val::Str(_, true))) {
            return fail(format!("bad format `{full}`"));
        }
        let s = text::format_value(env, &v, &full)?;
        env.burn_text(s.len())?;
        if safe && !matches!(v, Val::Str(_, true)) {
            out += &escape(&s);
        } else {
            out += &s;
        }
    }
    Ok(out + rest)
}

/// The value of a field such as `0`, `name`, `name.attribute` or `name[0]`.
/// `next` is the place of the next field without a name, unless places are
/// given.
fn field_value(env: &Env, field: &str, args: &Args, next: &mut Option<usize>) -> Res<Val> {
    let end = field.find(['.', '[']).unwrap_or(field.len());
    let (name, mut rest) = field.split_at(end);
    let found = if name.is_empty() || name.bytes().all(|b| b.is_ascii_digit()) {
        let i = match (name.parse::<usize>(), *next) {
            (Err(_), Some(i)) if field.is_empty() => {
                *next = Some(i + 1);
                i
            }
            // Python does not let a format have both kinds.
            (Ok(i), None | Some(0)) => {
                *next = None;
                i
            }
            _ => return fail("a format has fields with and without a number"),
        };
        args.pos.get(i)
    } else {
        args.named.iter().find(|a| *a.0 == *name).map(|a| &a.1)
    };
    let Some(mut v) = found.cloned() else {
        return fail(format!("a format has no value for `{{{field}}}`"));
    };
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix('.') {
            let end = r.find(['.', '[']).unwrap_or(r.len());
            v = getattr(env, &v, &r[..end].into())?;
            rest = &r[end..];
        } else {
            let part = rest.strip_prefix('[').and_then(|r| r.split_once(']'));
            let Some((key, r)) = part else {
                return fail(format!("bad field `{field}` in a format"));
            };
            let key = match key.parse::<i128>() {
                Ok(i) if key.bytes().all(|b| b.is_ascii_digit()) => Val::Int(i),
                _ => key.into(),
            };
            v = getitem(env, &v, &key)?;
            rest = r;
        }
    }
    Ok(v)
}

/// The digits of a number without the `_` that Python allows between them.
fn plain(s: &str) -> Option<String> {
    let s = s.trim_matches(is_space);
    let b = s.as_bytes();
    let between = |(i, c): (usize, &u8)| {
        let digit = |j: Option<usize>| {
            let b = j.and_then(|j| b.get(j));
            b.is_some_and(u8::is_ascii_alphanumeric)
        };
        *c != b'_' || (digit(i.checked_sub(1)) && digit(Some(i + 1)))
    };
    b.iter()
        .enumerate()
        .all(between)
        .then(|| s.replace('_', ""))
}

/// Python's `int(v)`, or `None` if `v` is no number.
pub fn int_of(v: &Val, base: i128) -> Res<Option<i128>> {
    let whole = |x: f64| {
        if x.is_nan() {
            Ok(None)
        } else if x.abs() < 1e38 {
            Ok(Some(x as i128))
        } else {
            fail("the number is too large for a whole number")
        }
    };
    match (v, num(v)) {
        (_, Some(Num::Int(i))) => Ok(Some(i)),
        (_, Some(Num::Float(x))) => whole(x),
        (Val::Str(s, _), _) => {
            if base != 0 && !(2..=36).contains(&base) {
                return fail("the base of `int` must be 0 or from 2 to 36");
            }
            let parsed = plain(s).and_then(|s| {
                let (minus, digits) = match s.strip_prefix(['-', '+']) {
                    Some(digits) => (s.starts_with('-'), digits),
                    None => (false, &*s),
                };
                let mut base = base as u32;
                let mut digits = digits.to_ascii_lowercase();
                for (mark, b) in [("0x", 16), ("0o", 8), ("0b", 2)] {
                    if (base == b || base == 0) && digits.starts_with(mark) {
                        (base, digits) = (b, digits[2..].into());
                    }
                }
                if base == 0 {
                    base = 10;
                    if digits.starts_with('0') && digits.contains(|c| c != '0') {
                        return None;
                    }
                }
                if digits.starts_with(['-', '+']) {
                    return None;
                }
                let sign = if minus { "-" } else { "" };
                i128::from_str_radix(&format!("{sign}{digits}"), base).ok()
            });
            if parsed.is_some() {
                return Ok(parsed);
            }
            match float_of(v) {
                Some(x) if x.is_finite() => whole(x),
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// Python's `float(v)`, or `None` if `v` is no number.
pub fn float_of(v: &Val) -> Option<f64> {
    match v {
        Val::Str(s, _) => plain(s)?.parse().ok(),
        v => num(v).map(Num::float),
    }
}
