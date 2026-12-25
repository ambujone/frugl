//! Source spans and diagnostics.
//!
//! A [`Diagnostic`] has a primary span, a message and optional notes. It
//! renders like a compiler error:
//!
//! ```text
//! tiny.frugl:12:9: error: shape mismatch in `+`: f32[2,4,8] and f32[2,4,32] differ at axis 2 (8 vs 32)
//!    12 |     x = x + linear(h, m.fc_w[l], m.fc_b[l]);
//!       |         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
//! ```
//!
//! A diagnostic that knows the whole answer also shows the repaired line.

use crate::parse::parse_expr;
use crate::parts;
use crate::print::{POSTFIX, level};
use std::fmt::Write;

/// A byte range `lo..hi` in the source text, or past the end of every source
/// text in one of the [`crate::PARTS`].
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Span {
    pub lo: u32,
    pub hi: u32,
}

impl Span {
    pub fn new(lo: usize, hi: usize) -> Span {
        Span {
            lo: lo as u32,
            hi: hi as u32,
        }
    }

    /// The smallest span covering both.
    pub fn to(self, other: Span) -> Span {
        Span {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// The source text the span covers.
    pub fn text(self, src: &str) -> &str {
        let (src, span) = parts::find(self).map_or((src, self), |(_, part, at)| (part, at));
        &src[span.lo as usize..span.hi as usize]
    }

    /// Whether the span is in one of the [`crate::PARTS`].
    pub fn in_part(self) -> bool {
        parts::find(self).is_some()
    }
}

/// Extra context attached to a diagnostic, such as the call that
/// instantiated the function where an error happened.
#[derive(Clone, PartialEq, Debug)]
pub struct Note {
    pub span: Option<Span>,
    pub message: String,
}

/// A compile error, or a warning about a program that compiles.
#[derive(Clone, PartialEq, Debug)]
pub struct Diagnostic {
    pub span: Span,
    pub message: String,
    pub notes: Vec<Note>,
    /// The text that repairs the program and the span it replaces.
    pub fix: Option<(Span, String)>,
}

impl Diagnostic {
    pub fn new(span: Span, message: impl Into<String>) -> Diagnostic {
        Diagnostic {
            span,
            message: message.into(),
            notes: Vec::new(),
            fix: None,
        }
    }

    /// Offers `text` in the place of `span`.
    pub fn with_fix(mut self, span: Span, text: impl Into<String>) -> Diagnostic {
        self.fix = Some((span, text.into()));
        self
    }

    /// The line of `src` with the fix in it, if the fix is on one line.
    pub fn repaired(&self, src: &str) -> Option<String> {
        let (span, text) = self.fix.as_ref()?;
        let (lo, hi) = (span.lo as usize, span.hi as usize);
        if src.get(lo..hi)?.contains('\n') {
            return None;
        }
        let start = src[..lo].rfind('\n').map_or(0, |i| i + 1);
        let end = src[hi..].find('\n').map_or(src.len(), |i| hi + i);
        let (before, after) = (&src[start..lo], &src[hi..end]);
        // `a @ b` in the place of a call needs brackets next to an operator.
        let open = before.trim_end();
        let alone = ["(", "[", ",", "return", " ="]
            .iter()
            .any(|s| open.ends_with(s))
            && after.trim_start().starts_with([')', ']', ',', ';']);
        let loose = parse_expr(text).is_some_and(|e| level(&e) < POSTFIX);
        let line = match loose && !alone {
            true => format!("{before}({text}){after}"),
            false => format!("{before}{text}{after}"),
        };
        Some(line.trim().into())
    }

    pub fn with_note(mut self, span: Option<Span>, message: impl Into<String>) -> Diagnostic {
        self.notes.push(Note {
            span,
            message: message.into(),
        });
        self
    }

    /// Renders the diagnostic for source `src` read from `path`.
    pub fn render(&self, path: &str, src: &str) -> String {
        self.render_as("error", path, src)
    }

    /// As [`Diagnostic::render`], for a diagnostic that stops nothing.
    pub fn render_warning(&self, path: &str, src: &str) -> String {
        self.render_as("warning", path, src)
    }

    fn render_as(&self, kind: &str, path: &str, src: &str) -> String {
        let mut out = String::new();
        snippet(&mut out, path, src, self.span, kind, &self.message);
        for n in &self.notes {
            match n.span {
                Some(sp) => snippet(&mut out, path, src, sp, "note", &n.message),
                None => writeln!(out, "  = note: {}", n.message).unwrap(),
            }
        }
        if let Some(line) = self.repaired(src) {
            writeln!(out, "  = repaired line: {line}").unwrap();
        }
        out
    }
}

/// Renders every diagnostic, in order.
pub fn render_all(diags: &[Diagnostic], path: &str, src: &str) -> String {
    diags.iter().map(|d| d.render(path, src)).collect()
}

/// 1-based line and column (in characters) of byte offset `pos`.
pub fn line_col(src: &str, pos: usize) -> (usize, usize) {
    let before = &src[..pos.min(src.len())];
    let line = before.matches('\n').count() + 1;
    let start = before.rfind('\n').map_or(0, |i| i + 1);
    // The mark at the start of a file from Windows is no character of it.
    let chars = before[start..].chars().filter(|&c| c != BOM);
    (line, chars.count() + 1)
}

const BOM: char = '\u{feff}';

fn snippet(out: &mut String, path: &str, src: &str, span: Span, kind: &str, msg: &str) {
    if let Some((name, part, at)) = parts::find(span) {
        return snippet(
            out,
            &format!("{name} (comes with frugl)"),
            part,
            at,
            kind,
            msg,
        );
    }
    let lo = (span.lo as usize).min(src.len());
    let (line, col) = line_col(src, lo);
    writeln!(out, "{path}:{line}:{col}: {kind}: {msg}").unwrap();
    let start = src[..lo].rfind('\n').map_or(0, |i| i + 1);
    let end = src[lo..].find('\n').map_or(src.len(), |i| lo + i);
    let text = &src[start..end];
    let hi = (span.hi as usize).clamp(lo, end);
    let width = line.to_string().len().max(3);
    writeln!(out, "{line:>width$} | {text}").unwrap();
    // Keep tabs in the prefix so the carets line up with the source.
    let pad: String = (src[start..lo].chars())
        .filter(|&c| c != BOM)
        .map(|c| if c == '\t' { '\t' } else { ' ' })
        .collect();
    let carets = src[lo..hi].chars().count().max(1);
    writeln!(out, "{:width$} | {pad}{}", "", "^".repeat(carets)).unwrap();
}
