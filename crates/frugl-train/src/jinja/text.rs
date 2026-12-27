//! The texts that Python makes of values: `str`, `repr`, `json.dumps`,
//! `%` and the format specs of `str.format`.

use super::value::{Env, Num, Res, Val, cmp, fail, getitem, num};
use crate::json::{Json, quote};
use std::cmp::Ordering;
use std::sync::Arc;

/// What Python takes as white space.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// The text with `& < > ' "` as HTML entities.
pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out += "&amp;",
            '<' => out += "&lt;",
            '>' => out += "&gt;",
            '\'' => out += "&#39;",
            '"' => out += "&#34;",
            c => out.push(c),
        }
    }
    out
}

/// `repr` of a float.
fn float(x: f64) -> String {
    if x.is_finite() {
        // The JSON writer knows how Python writes floats.
        Json::Num(format!("{x:e}")).tojson()
    } else if x.is_nan() {
        "nan".into()
    } else if x > 0.0 {
        "inf".into()
    } else {
        "-inf".into()
    }
}

/// Whether `repr` writes a character as it is. The others are controls,
/// spaces, characters without a shape and those for private use.
fn printable(c: char) -> bool {
    c == ' '
        || !(c.is_control()
            || c.is_whitespace()
            || matches!(c, '\u{ad}' | '\u{600}'..='\u{605}' | '\u{61c}' | '\u{6dd}'
                | '\u{70f}' | '\u{890}'..='\u{891}' | '\u{8e2}' | '\u{180e}'
                | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}'
                | '\u{2060}'..='\u{206f}' | '\u{e000}'..='\u{f8ff}' | '\u{feff}'
                | '\u{fff0}'..='\u{fffb}' | '\u{110bd}' | '\u{110cd}'
                | '\u{13430}'..='\u{1343f}' | '\u{1bca0}'..='\u{1bca3}'
                | '\u{1d173}'..='\u{1d17a}' | '\u{e0000}'..='\u{e00ff}'
                | '\u{f0000}'..))
}

/// `repr` of a string.
fn quoted(s: &str, out: &mut String) {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for c in s.chars() {
        match c {
            '\n' => *out += "\\n",
            '\r' => *out += "\\r",
            '\t' => *out += "\\t",
            '\\' => *out += "\\\\",
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if printable(c) => out.push(c),
            c if c < '\u{100}' => *out += &format!("\\x{:02x}", c as u32),
            c if c < '\u{10000}' => *out += &format!("\\u{:04x}", c as u32),
            c => *out += &format!("\\U{:08x}", c as u32),
        }
    }
    out.push(quote);
}

/// `str(v)`.
pub fn str_of(env: &Env, v: &Val) -> Res<Arc<str>> {
    match v {
        Val::Str(s, _) => Ok(s.clone()),
        Val::Undef(_) => Ok("".into()),
        _ => Ok(repr(env, v)?.into()),
    }
}

/// `repr(v)`.
pub fn repr(env: &Env, v: &Val) -> Res<String> {
    let mut out = String::new();
    write_repr(env, v, &mut out, 0)?;
    Ok(out)
}

fn write_repr(env: &Env, v: &Val, out: &mut String, depth: usize) -> Res<()> {
    env.burn(1)?;
    // Only a namespace can hold itself.
    if depth > 200 {
        return fail("the value nests too deeply to be written");
    }
    let list = |out: &mut String, items: &[Val]| {
        for (i, v) in items.iter().enumerate() {
            if i > 0 {
                *out += ", ";
            }
            write_repr(env, v, out, depth + 1)?;
        }
        Ok(())
    };
    let members = |out: &mut String, items: &[(Val, Val)]| {
        out.push('{');
        for (i, (k, v)) in items.iter().enumerate() {
            if i > 0 {
                *out += ", ";
            }
            write_repr(env, k, out, depth + 1)?;
            *out += ": ";
            write_repr(env, v, out, depth + 1)?;
        }
        out.push('}');
        Ok(())
    };
    match v {
        Val::Undef(_) => *out += "Undefined",
        Val::None => *out += "None",
        Val::Bool(b) => *out += if *b { "True" } else { "False" },
        Val::Int(i) => *out += &i.to_string(),
        Val::Float(x) => *out += &float(*x),
        Val::Str(s, safe) => {
            env.burn_text(s.len())?;
            if *safe {
                *out += "Markup(";
            }
            quoted(s, out);
            if *safe {
                out.push(')');
            }
        }
        Val::List(s) => {
            out.push('[');
            list(out, &s.items)?;
            out.push(']');
        }
        Val::Tuple(s) => {
            out.push('(');
            list(out, &s.items)?;
            *out += if s.items.len() == 1 { ",)" } else { ")" };
        }
        Val::Dict(d) => members(out, &d.items)?,
        Val::Range(r) => {
            *out += &format!("range({}, {}", r.start, r.stop);
            if r.step != 1 {
                *out += &format!(", {}", r.step);
            }
            out.push(')');
        }
        Val::View(name, s) => {
            *out += name;
            *out += "([";
            list(out, &s.items)?;
            *out += "])";
        }
        Val::Space(s) => {
            *out += "<Namespace ";
            let vars = s.vars.borrow();
            let vars = vars
                .iter()
                .map(|(k, v)| (Val::Str(k.clone(), false), v.clone()));
            members(out, &vars.collect::<Vec<_>>())?;
            out.push('>');
        }
        Val::Macro(m) => *out += &format!("<Macro '{}'>", m.def.name),
        Val::Loop(l) => {
            let n = l.items.items.len();
            *out += &format!("<LoopContext {}/{n}>", l.at.get() + 1);
        }
        Val::Iter(_) | Val::Method(_) | Val::Func(_) => *out += &format!("<{}>", v.kind()),
    }
    Ok(())
}

/// How `json.dumps` writes a value.
pub struct Dumps {
    pub ascii: bool,
    /// What each level adds to the start of a line, if each item has one.
    pub indent: Option<String>,
    pub item: Arc<str>,
    pub key: Arc<str>,
    pub sort: bool,
}

impl Dumps {
    pub fn write(&self, env: &Env, v: &Val, out: &mut String, depth: usize) -> Res<()> {
        env.burn(1)?;
        match v {
            Val::None => *out += "null",
            Val::Bool(b) => *out += if *b { "true" } else { "false" },
            Val::Int(i) => *out += &i.to_string(),
            Val::Float(x) if x.is_nan() => *out += "NaN",
            Val::Float(x) if x.is_infinite() => {
                *out += if *x > 0.0 { "Infinity" } else { "-Infinity" }
            }
            Val::Float(x) => *out += &float(*x),
            Val::Str(s, _) => self.string(env, s, out)?,
            Val::List(s) | Val::Tuple(s) => {
                self.all(env, ['[', ']'], &s.items, out, depth, |v, out| {
                    self.write(env, v, out, depth + 1)
                })?;
            }
            Val::Dict(d) => {
                let mut items: Vec<&(Val, Val)> = d.items.iter().collect();
                if self.sort {
                    items = sorted(env, items, false, |a, b| {
                        Ok(cmp(env, &a.0, &b.0)? == Some(Ordering::Less))
                    })?;
                }
                self.all(env, ['{', '}'], &items, out, depth, |(k, v), out| {
                    match k {
                        Val::Str(k, _) => self.string(env, k, out)?,
                        Val::None | Val::Bool(_) | Val::Int(_) | Val::Float(_) => {
                            out.push('"');
                            self.write(env, k, out, depth)?;
                            out.push('"');
                        }
                        _ => return fail(format!("JSON has no {} as a key", k.kind())),
                    }
                    *out += &self.key;
                    self.write(env, v, out, depth + 1)
                })?;
            }
            _ => return fail(format!("JSON has no {}", v.kind())),
        }
        Ok(())
    }

    fn all<T>(
        &self,
        env: &Env,
        ends: [char; 2],
        items: &[T],
        out: &mut String,
        depth: usize,
        mut write: impl FnMut(&T, &mut String) -> Res<()>,
    ) -> Res<()> {
        out.push(ends[0]);
        let line = |out: &mut String, depth: usize| {
            if let Some(indent) = &self.indent {
                env.burn_text(indent.len().saturating_mul(depth))?;
                out.push('\n');
                *out += &indent.repeat(depth);
            }
            Ok(())
        };
        for (i, v) in items.iter().enumerate() {
            if i > 0 {
                env.burn_text(self.item.len() + self.key.len())?;
                *out += &self.item;
            }
            line(out, depth + 1)?;
            write(v, out)?;
        }
        if !items.is_empty() {
            line(out, depth)?;
        }
        out.push(ends[1]);
        Ok(())
    }

    fn string(&self, env: &Env, s: &str, out: &mut String) -> Res<()> {
        env.burn_text(s.len())?;
        let s = quote(s);
        if !self.ascii {
            *out += &s;
            return Ok(());
        }
        for c in s.chars() {
            if matches!(c, ' '..='~') {
                out.push(c);
            } else {
                for u in c.encode_utf16(&mut [0; 2]) {
                    *out += &format!("\\u{u:04x}");
                }
            }
        }
        Ok(())
    }
}

/// `items` in the order of `less`, where equal ones keep their order. The
/// order may fail and may make no sense, as with a NaN.
pub fn sorted<T>(
    env: &Env,
    mut items: Vec<T>,
    reverse: bool,
    less: impl Fn(&T, &T) -> Res<bool>,
) -> Res<Vec<T>> {
    let mut run = 1;
    while run < items.len() {
        env.burn(items.len())?;
        let mut out = Vec::with_capacity(items.len());
        let mut rest = items.into_iter().peekable();
        while rest.peek().is_some() {
            let a: Vec<T> = rest.by_ref().take(run).collect();
            let b: Vec<T> = rest.by_ref().take(run).collect();
            let (mut a, mut b) = (a.into_iter().peekable(), b.into_iter().peekable());
            while let (Some(x), Some(y)) = (a.peek(), b.peek()) {
                let later = if reverse { less(x, y)? } else { less(y, x)? };
                out.extend(if later { b.next() } else { a.next() });
            }
            out.extend(a);
            out.extend(b);
        }
        items = out;
        run *= 2;
    }
    Ok(items)
}

/// A format spec, `[fill][align][sign][#][0][width][,][.precision][type]`,
/// which `%` has in another order.
#[derive(Clone, Default)]
struct Spec {
    fill: Option<char>,
    align: Option<char>,
    sign: Option<char>,
    alternate: bool,
    width: usize,
    group: Option<char>,
    precision: Option<usize>,
    kind: Option<char>,
}

/// More digits than any float has and fewer than Rust's limit.
const MAX_PRECISION: usize = 1100;

impl Spec {
    /// Adds the padding to the text `s` of a value after its sign.
    fn pad(&self, env: &Env, sign: &str, s: &str, align: char) -> Res<String> {
        let n = self.width.saturating_sub(sign.len() + s.chars().count());
        env.burn_text(n.saturating_mul(4))?;
        let fill = |n: usize| self.fill.unwrap_or(' ').to_string().repeat(n);
        Ok(match self.align.unwrap_or(align) {
            '<' => format!("{sign}{s}{}", fill(n)),
            '^' => format!("{}{sign}{s}{}", fill(n / 2), fill(n - n / 2)),
            '=' => format!("{sign}{}{s}", fill(n)),
            _ => format!("{}{sign}{s}", fill(n)),
        })
    }

    fn string(&self, env: &Env, s: &str) -> Res<String> {
        let s = match self.precision {
            Some(n) => s.char_indices().nth(n).map_or(s, |(i, _)| &s[..i]),
            None => s,
        };
        self.pad(env, "", s, '<')
    }

    fn number(&self, env: &Env, x: Num) -> Res<String> {
        let kind = self.kind.unwrap_or(match x {
            Num::Int(_) => 'd',
            Num::Float(_) => 'r',
        });
        let (negative, mark, mut body) = match (x, kind) {
            (Num::Int(i), 'd' | 'x' | 'X' | 'o' | 'b') => {
                let n = i.unsigned_abs();
                let (mark, digits) = match kind {
                    'x' => ("0x", format!("{n:x}")),
                    'X' => ("0X", format!("{n:X}")),
                    'o' => ("0o", format!("{n:o}")),
                    'b' => ("0b", format!("{n:b}")),
                    _ => ("", n.to_string()),
                };
                let mark = if self.alternate { mark } else { "" };
                (i < 0, mark, digits)
            }
            (x, 'e' | 'E' | 'f' | 'F' | 'g' | 'G' | '%' | 'r') => {
                let x = x.float();
                let mut body = self.float(x.abs(), kind)?;
                if kind.is_uppercase() {
                    body = body.to_uppercase();
                }
                (x.is_sign_negative() && !x.is_nan(), "", body)
            }
            _ => return fail(format!("the format `{kind}` does not fit the number")),
        };
        if let Some(group) = self.group {
            let digits = body.bytes().take_while(u8::is_ascii_digit).count();
            for i in (1..digits).filter(|i| (digits - i) % 3 == 0).rev() {
                body.insert(i, group);
            }
        }
        let sign = match (negative, self.sign) {
            (true, _) => "-",
            (_, Some('+')) => "+",
            (_, Some(' ')) => " ",
            _ => "",
        };
        self.pad(env, &format!("{sign}{mark}"), &body, '>')
    }

    /// The text of a float that is not negative.
    fn float(&self, x: f64, kind: char) -> Res<String> {
        if self.precision.is_some_and(|p| p > MAX_PRECISION) {
            return fail("the precision of a format is too large");
        }
        if !x.is_finite() {
            return Ok(float(x) + if kind == '%' { "%" } else { "" });
        }
        let p = self.precision.unwrap_or(6);
        // Python writes at least two digits of an exponent.
        let exponent = |s: String| {
            let (digits, e) = s.split_once('e').unwrap_or((&s, "0"));
            let (sign, e) = match e.strip_prefix('-') {
                Some(e) => ('-', e),
                None => ('+', e),
            };
            format!("{digits}e{sign}{e:0>2}")
        };
        Ok(match kind {
            'f' | 'F' => format!("{x:.p$}"),
            '%' => format!("{:.p$}%", x * 100.0),
            'e' | 'E' => exponent(format!("{x:.p$e}")),
            'r' if self.precision.is_none() => float(x),
            _ => {
                // `p` digits, with an exponent if the number is too large or
                // too small for them.
                let p = p.max(1);
                let s = format!("{x:.*e}", p - 1);
                let e: i32 = s.split_once('e').map_or(0, |s| s.1.parse().unwrap_or(0));
                let limit = p as i32 - (kind == 'r') as i32;
                let small = -4 <= e && e < limit.max(1);
                let mut s = if small {
                    format!("{x:.*}", (p as i32 - 1 - e).max(0) as usize)
                } else {
                    s
                };
                if !self.alternate {
                    let (digits, e) = s.split_at(s.find('e').unwrap_or(s.len()));
                    if digits.contains('.') {
                        let digits = digits.trim_end_matches('0').trim_end_matches('.');
                        s = format!("{digits}{e}");
                    }
                }
                if !small {
                    exponent(s)
                } else if kind == 'r' && !s.contains('.') {
                    s + ".0"
                } else {
                    s
                }
            }
        })
    }
}

/// Reads a number at the start of `s`.
fn digits(s: &mut &str) -> Option<usize> {
    let n = s.bytes().take_while(u8::is_ascii_digit).count();
    let (number, rest) = s.split_at(n);
    *s = rest;
    (n > 0).then(|| number.parse().unwrap_or(usize::MAX))
}

fn take(s: &mut &str, any: &[char]) -> Option<char> {
    let c = s.chars().next().filter(|c| any.contains(c))?;
    *s = &s[c.len_utf8()..];
    Some(c)
}

/// Python's `format(v, spec)`.
pub fn format_value(env: &Env, v: &Val, spec: &str) -> Res<String> {
    if spec.is_empty() {
        return Ok(str_of(env, v)?.to_string());
    }
    const ALIGN: [char; 4] = ['<', '>', '^', '='];
    let mut f = Spec::default();
    let mut s = spec;
    let mut chars = s.chars();
    if let (Some(fill), Some(align)) = (chars.next(), chars.next())
        && ALIGN.contains(&align)
    {
        (f.fill, f.align) = (Some(fill), Some(align));
        s = chars.as_str();
    } else {
        f.align = take(&mut s, &ALIGN);
    }
    f.sign = take(&mut s, &['+', '-', ' ']);
    f.alternate = take(&mut s, &['#']).is_some();
    let number = num(v);
    if take(&mut s, &['0']).is_some() {
        f.fill = f.fill.or(Some('0'));
        if number.is_some() {
            f.align = f.align.or(Some('='));
        }
    }
    f.width = digits(&mut s).unwrap_or(0);
    f.group = take(&mut s, &[',', '_']);
    if take(&mut s, &['.']).is_some() {
        f.precision = digits(&mut s);
        if f.precision.is_none() {
            return fail(format!("bad format `{spec}`"));
        }
    }
    let mut rest = s.chars();
    f.kind = rest.next();
    if rest.next().is_some() {
        return fail(format!("bad format `{spec}`"));
    }
    match (v, number) {
        (Val::Str(s, _), _) => {
            let odd = f.sign.is_some() || f.alternate || f.group.is_some();
            if odd || f.align == Some('=') || f.kind.is_some_and(|k| k != 's') {
                return fail(format!("the format `{spec}` does not fit a string"));
            }
            f.string(env, s)
        }
        (_, Some(x)) => {
            let whole = matches!(f.kind, None | Some('d' | 'x' | 'X' | 'o' | 'b'));
            if matches!(x, Num::Int(_)) && whole && f.precision.is_some() {
                return fail("a whole number has no precision");
            }
            // Zeros that a comma would have to split are too rare to write.
            if f.group.is_some() && f.fill == Some('0') && f.align == Some('=') {
                return fail(format!("the format `{spec}` is not supported"));
            }
            f.number(env, x)
        }
        _ => fail(format!("a {} takes no format", v.kind())),
    }
}

/// `s % v`. If `safe`, what it puts in is escaped.
pub fn printf(env: &Env, s: &str, v: &Val, safe: bool) -> Res<String> {
    env.burn_text(s.len())?;
    let one = [v.clone()];
    let args = match v {
        Val::Tuple(t) => &t.items[..],
        _ => &one,
    };
    let mut args = args.iter();
    // What Python takes as a mapping may have members that are not used.
    let mapping = !matches!(v, Val::Tuple(_) | Val::Str(..))
        && (v.iterable() && !matches!(v, Val::Iter(_) | Val::View(..)));
    let mut named = false;
    let mut out = String::new();
    let mut rest = s;
    while let Some(at) = rest.find('%') {
        out += &rest[..at];
        rest = &rest[at + 1..];
        let mut arg = None;
        if let Some(r) = rest.strip_prefix('(') {
            let Some((key, r)) = r.split_once(')') else {
                return fail("a `%(` has no `)`");
            };
            if !matches!(v, Val::Dict(_)) {
                return fail("a `%(` needs a dict");
            }
            match getitem(env, v, &key.into())? {
                Val::Undef(what) => return fail(&*what),
                v => arg = Some(v),
            }
            named = true;
            rest = r;
        }
        let mut next = |arg: Option<Val>| match arg.or_else(|| args.next().cloned()) {
            Some(v) => Ok(v),
            None => fail("not enough values for the `%` of a string"),
        };
        let mut f = Spec::default();
        let mut zero = false;
        while let Some(c) = take(&mut rest, &['-', '+', ' ', '#', '0']) {
            match c {
                '-' => f.align = Some('<'),
                '+' => f.sign = Some('+'),
                ' ' => f.sign = f.sign.or(Some(' ')),
                '#' => f.alternate = true,
                _ => zero = true,
            }
        }
        let mut size = |rest: &mut &str| {
            if take(rest, &['*']).is_none() {
                return Ok(digits(rest));
            }
            let n = next(None)?.int()?;
            match usize::try_from(n) {
                Ok(n) => Ok(Some(n)),
                Err(_) => fail("a negative `*` is not supported"),
            }
        };
        f.width = size(&mut rest)?.unwrap_or(0);
        if take(&mut rest, &['.']).is_some() {
            f.precision = Some(size(&mut rest)?.unwrap_or(0));
        }
        take(&mut rest, &['h', 'l', 'L']);
        let Some(kind) = rest.chars().next() else {
            return fail("a string ends in an unfinished `%`");
        };
        rest = &rest[kind.len_utf8()..];
        if kind == '%' {
            out.push('%');
            continue;
        }
        let v = next(arg)?;
        let number = || match (num(&v), &v) {
            (Some(x), _) => Ok(x),
            (_, Val::Undef(what)) => fail(&**what),
            _ => fail(format!("`%{kind}` needs a number, not a {}", v.kind())),
        };
        let mut string = |s: &str, may_escape: bool| {
            f.align = f.align.or(Some('>'));
            match may_escape {
                true => f.string(env, &escape(s)),
                false => f.string(env, s),
            }
        };
        out += &match kind {
            's' => string(&str_of(env, &v)?, safe && !matches!(v, Val::Str(_, true)))?,
            'r' => string(&repr(env, &v)?, safe)?,
            'c' => match &v {
                Val::Str(s, _) if s.chars().count() == 1 => string(s, false)?,
                Val::Int(i) => match u32::try_from(*i).ok().and_then(char::from_u32) {
                    Some(c) => string(&c.to_string(), false)?,
                    None => return fail("`%c` needs the number of a character"),
                },
                _ => return fail("`%c` needs one character"),
            },
            'd' | 'i' | 'u' | 'x' | 'X' | 'o' | 'e' | 'E' | 'f' | 'F' | 'g' | 'G' => {
                let x = match (number()?, kind) {
                    (Num::Float(x), 'd' | 'i' | 'u') if x.is_finite() && x.abs() < 1e38 => {
                        Num::Int(x as i128)
                    }
                    (x, _) => x,
                };
                f.kind = Some(if matches!(kind, 'i' | 'u') { 'd' } else { kind });
                if let (Num::Int(_), 'd' | 'i' | 'u' | 'x' | 'X' | 'o', Some(_)) =
                    (x, kind, f.precision)
                {
                    return fail("a precision of a whole number is not supported");
                }
                if zero && f.align.is_none() {
                    (f.fill, f.align) = (Some('0'), Some('='));
                }
                f.number(env, x)?
            }
            _ => return fail(format!("unknown format `%{kind}`")),
        };
        env.burn_text(out.len() / 16)?;
    }
    if !named && !mapping && args.next().is_some() {
        return fail("too many values for the `%` of a string");
    }
    out += rest;
    Ok(out)
}

const DAYS: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// `strftime` for the year, month, day, hour, minute and second `now`.
pub fn strftime(format: &str, now: [i64; 6]) -> Res<String> {
    let [year, month, day, hour, minute, second] = now;
    // The days before the month, with a leap day once it is over.
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let before = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let month0 = (month - 1).clamp(0, 11) as usize;
    let of_year = before[month0] + day + (leap && month > 2) as i64;
    let y = year - 1;
    let weekday = (y + y / 4 - y / 100 + y / 400 + of_year).rem_euclid(7);
    let (day_name, month_name) = (DAYS[weekday as usize], MONTHS[month0]);
    let hour12 = (hour + 11) % 12 + 1;
    let half = if hour < 12 { "AM" } else { "PM" };
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let mut code = chars.next();
        // glibc writes the number without padding.
        let bare = code == Some('-');
        if bare {
            code = chars.next();
        }
        let two = |n: i64| match bare {
            true => n.to_string(),
            false => format!("{n:02}"),
        };
        out += &match code {
            Some('Y') => year.to_string(),
            Some('y') => two(year % 100),
            Some('m') => two(month),
            Some('d') => two(day),
            Some('e') if !bare => format!("{day:2}"),
            Some('H') => two(hour),
            Some('I') => two(hour12),
            Some('M') => two(minute),
            Some('S') => two(second),
            Some('p') => half.into(),
            Some('j') if bare => of_year.to_string(),
            Some('j') => format!("{of_year:03}"),
            Some('a') => day_name[..3].into(),
            Some('A') => day_name.into(),
            Some('b' | 'h') => month_name[..3].into(),
            Some('B') => month_name.into(),
            Some('w') => weekday.to_string(),
            Some('u') => ((weekday + 6) % 7 + 1).to_string(),
            Some('F') => format!("{year}-{month:02}-{day:02}"),
            Some('T' | 'X') => format!("{hour:02}:{minute:02}:{second:02}"),
            Some('R') => format!("{hour:02}:{minute:02}"),
            Some('D' | 'x') => format!("{month:02}/{day:02}/{:02}", year % 100),
            // Python's local time does not name its zone.
            Some('Z' | 'z') => String::new(),
            Some('%') => "%".into(),
            _ => return fail(format!("the date format `{format}` is not supported")),
        };
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_dates_as_python_does() {
        let now = [2025, 7, 8, 15, 4, 9];
        for (format, text) in [
            ("%d %B %Y", "08 July 2025"),
            ("%A, %a %e %b %y %-d/%-m", "Tuesday, Tue  8 Jul 25 8/7"),
            (
                "%F %T %I %p %j %w %u%Z",
                "2025-07-08 15:04:09 03 PM 189 2 2",
            ),
        ] {
            assert_eq!(strftime(format, now).unwrap(), text);
        }
        assert_eq!(
            strftime("%j %a", [2024, 12, 31, 0, 0, 0]).unwrap(),
            "366 Tue"
        );
        assert!(strftime("%Q", now).is_err());
        assert!(strftime("%", now).is_err());
    }
}
