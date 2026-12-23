//! What an editor shows of the shapes of a program.

use super::names::{Target, target};
use frugl_front::*;
use frugl_plan::fmt_bytes;

/// The shape after the name of each `let` without a type, by place.
pub fn hints(a: &Analysis) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for item in &a.program.items {
        match item {
            _ if item.name().span.in_part() => {}
            Item::Fn(f) => block(a, &f.body, &mut out),
            Item::Optimizer(o) => block(a, &o.body, &mut out),
            _ => {}
        }
    }
    out
}

fn block(a: &Analysis, b: &Block, out: &mut Vec<(usize, String)>) {
    for s in &b.stmts {
        match &s.kind {
            StmtKind::Let { name, ty: None, .. } => {
                let mut shapes = Vec::new();
                for v in a.values(name.span) {
                    let short = |size: usize, name: Option<&String>| {
                        name.cloned().unwrap_or_else(|| size.to_string())
                    };
                    if let Some(s) = shape(v, short)
                        && !shapes.contains(&s)
                    {
                        shapes.push(s);
                    }
                }
                let more = match shapes.len() {
                    0 => continue,
                    1 => String::new(),
                    n => format!(" and {} more", n - 1),
                };
                out.push((name.span.hi as usize, format!(": {}{more}", shapes[0])));
            }
            StmtKind::For { body, .. } => block(a, body, out),
            StmtKind::If {
                then, otherwise, ..
            } => {
                for b in std::iter::once(then).chain(otherwise) {
                    block(a, b, out);
                }
            }
            _ => {}
        }
    }
}

/// The type of a tensor, with `size` for each axis from its size and its
/// name in the program.
fn shape(v: &Value, size: impl Fn(usize, Option<&String>) -> String) -> Option<String> {
    let Value::Tensor { ty, names } = v else {
        return None;
    };
    let sizes: Vec<String> = (ty.shape.iter().zip(names))
        .map(|(d, n)| size(*d, n.as_ref()))
        .collect();
    Some(match sizes.is_empty() {
        true => ty.dtype.to_string(),
        false => format!("{}[{}]", ty.dtype, sizes.join(", ")),
    })
}

/// What is at byte `at`, as Markdown: the function that a name stands for,
/// the shape of the smallest expression there and the memory it takes.
pub fn hover(a: &Analysis, text: &str, at: usize) -> Option<String> {
    let mut parts = Vec::new();
    let mut place = a.around(at);
    match target(&a.program, at) {
        Some(Target::Item(Item::Model(m))) => {
            parts.push(model(a, m));
            place = None;
        }
        Some(Target::Item(i @ (Item::Fn(_) | Item::Optimizer(_)))) => parts.extend(about(i, text)),
        Some(Target::Item(Item::Const(c))) => place = Some(c.name.span),
        Some(Target::Param(p)) if place.is_none() => place = Some(p.name.span),
        _ => {}
    }
    if let Some(place) = place {
        let name = place.text(text);
        let name = match name.split_once('\n') {
            Some((first, _)) => format!("{} ...", first.trim_end()),
            None => name.to_string(),
        };
        let long = |size: usize, name: Option<&String>| match name {
            Some(n) if *n != size.to_string() => format!("{n} = {size}"),
            _ => size.to_string(),
        };
        let (mut lines, mut numbers) = (Vec::new(), Vec::new());
        for v in a.values(place) {
            match (v, shape(v, long)) {
                (Value::Tensor { ty, .. }, Some(s)) => {
                    lines.push(format!("{name}: {s}  // {}", fmt_bytes(ty.bytes())));
                }
                (Value::Number(n), _) => numbers.push(n.as_str()),
                _ => {}
            }
        }
        // A number stands for itself.
        if !numbers.is_empty() && numbers != [name.as_str()] {
            lines.push(format!("{name} = {}", numbers.join(", ")));
        }
        if !lines.is_empty() {
            parts.push(code(&lines.join("\n")));
        }
    }
    (!parts.is_empty()).then(|| parts.join("\n\n"))
}

fn code(text: &str) -> String {
    format!("```frugl\n{text}\n```")
}

/// How many numbers a model has and the memory they take.
fn model(a: &Analysis, m: &ModelDecl) -> String {
    let (mut count, mut bytes) = (0u64, 0u64);
    for p in &m.params {
        if let Some(Value::Tensor { ty, .. }) = a.values(p.name.span).first() {
            count = count.saturating_add(ty.elems() as u64);
            bytes = bytes.saturating_add(ty.bytes());
        }
    }
    let name = code(&format!("model {}", m.name.name));
    format!("{name}\n\n{count} parameters, {}", fmt_bytes(bytes))
}

/// The first line of a function or an optimizer and the comment above it.
fn about(item: &Item, text: &str) -> Option<String> {
    let name = item.name();
    let keyword = match item {
        Item::Fn(_) => "fn",
        _ => "optimizer",
    };
    let (src, at) = if name.span.in_part() {
        let (_, src) = PARTS.iter().find(|(n, _)| *n == name.name)?;
        (*src, src.find(&format!("{keyword} {}", name.name))?)
    } else {
        let before = text.get(..name.span.lo as usize)?;
        (text, before.rfind(keyword)?)
    };
    let head = src[at..].split('{').next()?.trim_end();
    let mut says: Vec<&str> = (src[..at].trim_end_matches(' ').lines().rev())
        .map_while(|l| l.trim().strip_prefix("//"))
        .map(str::trim)
        .collect();
    says.reverse();
    Some(format!("{}\n\n{}", code(head), says.join("\n")))
}
