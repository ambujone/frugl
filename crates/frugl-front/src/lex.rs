//! Tokens of `.frugl` source.
//!
//! Keywords are lexed as identifiers and recognised by the parser, so words
//! like `model` or `step` keep working as names where the grammar allows.
//! `//` starts a comment that runs to the end of the line.

use crate::diag::{Diagnostic, Span};
use crate::train::{BadUnit, size_unit};

#[derive(Clone, PartialEq, Debug)]
pub enum Tok {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    Punct(&'static str),
    Eof,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Token {
    pub tok: Tok,
    pub span: Span,
}

/// Punctuation, longest first so that `**` wins over `*`.
const PUNCT: [&str; 26] = [
    "**", "..", "->", "==", "!=", "<=", ">=", "(", ")", "[", "]", "{", "}", ",", ";", ":", ".",
    "=", "+", "-", "*", "/", "%", "@", "<", ">",
];

pub fn lex(src: &str) -> Result<Vec<Token>, Diagnostic> {
    let b = src.as_bytes();
    let mut toks = Vec::new();
    // Notepad may write a mark at the start of a UTF-8 file.
    let mut i = if src.starts_with('\u{feff}') { 3 } else { 0 };
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if src[i..].starts_with("//") {
            i = src[i..].find('\n').map_or(b.len(), |n| i + n);
            continue;
        }
        if src[i..].starts_with("/*") || c == b'#' {
            let n = if c == b'#' { 1 } else { 2 };
            return Err(Diagnostic::new(
                Span::new(i, i + n),
                "comments start with `//` and run to the end of the line",
            ));
        }
        if c == b'&' || c == b'|' {
            return Err(Diagnostic::new(
                Span::new(i, i + 1),
                "there is no `&&` or `||`, write `and` or `or` between conditions on numbers such as `l % 2 == 0`, or for tensors nest `where`, as in `where(a, where(b, p, q), q)`",
            ));
        }
        if c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit) {
            let digits = src[i + 1..].bytes().take_while(u8::is_ascii_digit).count();
            let text = &src[i..i + 1 + digits];
            let end = i + 1 + digits;
            if src[..i].ends_with("..") {
                let msg = format!("a range has two points, write `..{}`", &text[1..]);
                return Err(Diagnostic::new(Span::new(i - 2, end), msg));
            }
            if src[..i].ends_with(|c: char| c.is_ascii_digit()) {
                let msg = format!("a number has one point, `{text}` is one too many");
                return Err(Diagnostic::new(Span::new(i, end), msg));
            }
            return Err(Diagnostic::new(
                Span::new(i, i + 1 + digits),
                format!("a float needs a digit before the point, write `0{text}`"),
            ));
        }
        let start = i;
        let tok = if c.is_ascii_alphabetic() || c == b'_' {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            Tok::Ident(src[start..i].to_string())
        } else if c.is_ascii_digit() {
            number(src, &mut i)?
        } else if c == b'"' {
            string(src, &mut i)?
        } else if let Some(p) = PUNCT.iter().find(|p| src[i..].starts_with(**p)) {
            i += p.len();
            Tok::Punct(p)
        } else {
            let ch = src[i..].chars().next().unwrap();
            return Err(Diagnostic::new(
                Span::new(i, i + ch.len_utf8()),
                format!("unexpected character {}", unexpected(ch)),
            ));
        };
        toks.push(Token {
            tok,
            span: Span::new(start, i),
        });
    }
    toks.push(Token {
        tok: Tok::Eof,
        span: Span::new(b.len(), b.len()),
    });
    Ok(toks)
}

/// An integer, or a float if a fraction or exponent follows. A `.` is only
/// part of the number when a digit follows it, so `0..L` is a range.
fn number(src: &str, i: &mut usize) -> Result<Tok, Diagnostic> {
    let b = src.as_bytes();
    let start = *i;
    let digits = |i: &mut usize| {
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
    };
    digits(i);
    let mut float = false;
    if *i + 1 < b.len() && b[*i] == b'.' && b[*i + 1].is_ascii_digit() {
        *i += 1;
        digits(i);
        float = true;
    } else if b.get(*i) == Some(&b'.')
        // `0..L` is a range and `2.sqrt()` a call.
        && !(b.get(*i + 1)).is_some_and(|c| *c == b'.' || *c == b'_' || c.is_ascii_alphabetic())
    {
        let text = &src[start..*i];
        return Err(Diagnostic::new(
            Span::new(start, *i + 1),
            format!("a float needs a digit after the point, write `{text}.0`"),
        ));
    }
    if *i < b.len() && (b[*i] == b'e' || b[*i] == b'E') {
        let mut j = *i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        if j < b.len() && b[j].is_ascii_digit() {
            *i = j;
            digits(i);
            float = true;
        }
    }
    // A memory size such as `64MiB` is a number and a unit.
    let word = src[*i..]
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .map_or(&src[*i..], |n| &src[*i..*i + n]);
    if !word.is_empty() && matches!(size_unit(word), Err(BadUnit::Unknown(_))) {
        let end = *i + word.len();
        return Err(Diagnostic::new(
            Span::new(start, end),
            format!(
                "invalid number `{}`, {}",
                &src[start..end],
                number_hint(&src[start..*i], word, float)
            ),
        ));
    }
    let text = &src[start..*i];
    let span = Span::new(start, *i);
    if float {
        Ok(Tok::Float(text.parse().unwrap()))
    } else {
        text.parse()
            .map(Tok::Int)
            .map_err(|_| Diagnostic::new(span, format!("integer `{text}` is too large")))
    }
}

/// What to write for a number `digits` with the letters `word` right after
/// it, as other languages allow.
fn number_hint(digits: &str, word: &str, float: bool) -> String {
    let radix = match word.get(..1) {
        Some("x" | "X") => 16,
        Some("o" | "O") => 8,
        Some("b" | "B") => 2,
        _ => 0,
    };
    if digits == "0"
        && radix > 0
        && let Ok(n) = i64::from_str_radix(&word[1..], radix)
    {
        return format!("write `{n}`");
    }
    let joined = word.replace('_', "");
    if word.starts_with('_') && joined.bytes().all(|b| b.is_ascii_digit()) && !joined.is_empty() {
        return format!("write `{digits}{joined}`");
    }
    match word {
        "f" | "F" | "f32" | "f64" if !float => format!("write `{digits}.0`"),
        "f" | "F" | "f32" | "f64" | "L" | "u" | "i32" | "i64" => format!("write `{digits}`"),
        // The number is a size with a wrong unit as often as a product.
        _ if word.len() > 1 => {
            "a size is in B, KB, MB, GB, KiB, MiB or GiB and a product needs its `*`".into()
        }
        _ => format!("a product needs its `*`, as in `{digits} * x`"),
    }
}

/// The character `ch` that is no part of the language, with what to write.
/// A text that was copied from a page or a paper has signs that look like
/// those of the keyboard.
fn unexpected(ch: char) -> String {
    let hint = match ch {
        '^' => "write `x ** 2` for a power",
        '!' => "write `not` before a condition, as in `not l == 0`",
        '~' => "write `not` before a condition and swap `a` and `b` in `where(c, a, b)`",
        '?' => "write `where(c, a, b)` to pick a value",
        '\'' | '`' => "a string has double quotes",
        '\\' => "a line goes on without it, up to its `;`",
        '\u{2010}'..='\u{2015}' | '\u{2212}' => "write the `-` of the keyboard",
        '×' | '·' | '⋅' | '∗' => "write `*`",
        '÷' => "write `/`",
        '“' | '”' | '„' => "write the `\"` of the keyboard",
        '‘' | '’' => "a string has double quotes, write `\"`",
        '…' => "write `..`",
        '≤' => "write `<=`",
        '≥' => "write `>=`",
        '≠' => "write `!=`",
        '→' => "write `->`",
        '²' => "write `** 2`",
        'π' => "write `pi`",
        c if c.is_whitespace() || c.is_control() || ('\u{200b}'..='\u{200f}').contains(&c) => {
            return format!(
                "U+{:04X}, which looks like a space or like nothing, write a space",
                ch as u32
            );
        }
        // The wide forms of East Asian keyboards.
        '\u{ff01}'..='\u{ff5e}' => {
            let plain = char::from_u32(ch as u32 - 0xfee0).unwrap();
            return format!("`{ch}`, write `{plain}`");
        }
        c if c.is_alphanumeric() => "a name has only the letters a to z, digits and `_`",
        _ => return format!("`{ch}`"),
    };
    format!("`{ch}`, {hint}")
}

fn string(src: &str, i: &mut usize) -> Result<Tok, Diagnostic> {
    let start = *i;
    let mut s = String::new();
    let mut chars = src[start + 1..].char_indices();
    while let Some((k, c)) = chars.next() {
        match c {
            '"' => {
                *i = start + 1 + k + 1;
                return Ok(Tok::Str(s));
            }
            '\\' => match chars.next() {
                Some((_, e @ ('"' | '\\'))) => s.push(e),
                Some((_, 'n')) => s.push('\n'),
                Some((j, e)) => {
                    let at = start + 1 + j;
                    return Err(Diagnostic::new(
                        Span::new(at - 1, at + e.len_utf8()),
                        format!("unknown escape `\\{e}`, write `\\\\` for a `\\`"),
                    ));
                }
                None => break,
            },
            '\n' => break,
            c => s.push(c),
        }
    }
    Err(Diagnostic::new(
        Span::new(start, start + 1),
        "this string has no `\"` at its end",
    ))
}
