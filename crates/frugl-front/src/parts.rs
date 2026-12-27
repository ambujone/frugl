//! The standard parts that come with frugl: functions and an optimizer that
//! a program can use without writing them.
//!
//! Each part is a file of frugl source in `parts/`. A program gets the parts
//! whose names it does not define itself, so its own function of the same
//! name wins and a program that defines all it calls never meets one.
//!
//! A part calls only builtins and does not see the constants of the program,
//! so it computes the same in every program. Programs rely on that: what a
//! part computes, its name, its arguments and its defaults never change. A
//! better version gets a new name.

use crate::ast::{Item, Program};
use crate::diag::Span;
use crate::parse::parse_at;

/// The parts by name, with their source.
pub const PARTS: [(&str, &str); 7] = [
    ("linear", include_str!("../parts/linear.frugl")),
    ("norm", include_str!("../parts/norm.frugl")),
    ("layernorm", include_str!("../parts/layernorm.frugl")),
    ("gelu", include_str!("../parts/gelu.frugl")),
    ("silu", include_str!("../parts/silu.frugl")),
    ("attention", include_str!("../parts/attention.frugl")),
    ("AdamW", include_str!("../parts/AdamW.frugl")),
];

/// Where the spans of the parts start, past the end of any program. Each
/// part has [`ROOM`] bytes.
const BASE: u32 = 1 << 31;
const ROOM: u32 = 1 << 16;

/// Adds the parts that `prog` does not define.
pub(crate) fn add(mut prog: Program) -> Program {
    let defined = |name: &str| {
        (prog.items.iter()).any(|i| !matches!(i, Item::Train(_)) && i.name().name == name)
    };
    let mut parts = Vec::new();
    for (k, (name, src)) in PARTS.iter().enumerate() {
        if !defined(name) {
            let part = parse_at(src, BASE + k as u32 * ROOM).expect("a part parses");
            parts.extend(part.items);
        }
    }
    prog.items.extend(parts);
    prog
}

/// The part that `span` is in: its name, its source and the span there.
pub(crate) fn find(span: Span) -> Option<(&'static str, &'static str, Span)> {
    let at = span.lo.checked_sub(BASE)?;
    let (name, src) = PARTS.get((at / ROOM) as usize)?;
    let lo = at % ROOM;
    let hi = lo + (span.hi - span.lo);
    Some((name, src, Span { lo, hi }))
}
