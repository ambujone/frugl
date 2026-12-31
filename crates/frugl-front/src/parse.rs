//! Recursive descent parser for `.frugl` source.
//!
//! Expression precedence, loosest first: `or`, `and`, `not`, comparisons
//! (not chained), `+ -`, `* / % @`, `as`, unary `-`, `**` (right
//! associative), then postfix calls, methods, fields and indexing.

use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use crate::lex::{Tok, Token, lex};
use crate::near::nearest;
use frugl_ir::{DType, text};
use std::collections::HashSet;

/// Words that cannot name a constant, variable or parameter. `var` is not
/// one: it starts a statement only when a name follows, so `let var = ...`
/// works. Nor are `state` and `step`, which mean something only at the start of
/// an optimizer's body, where no other name can stand.
pub const RESERVED: [&str; 11] = [
    "const",
    "model",
    "param",
    "fn",
    "let",
    "return",
    "for",
    "in",
    "optimizer",
    "train",
    "as",
];

/// The words that start a clause of a `train` block.
const CLAUSES: [&str; 22] = [
    "model",
    "data",
    "batch",
    "loss",
    "optimizer",
    "freeze",
    "clip_grad_norm",
    "accumulate",
    "draft",
    "steps",
    "eval",
    "budget",
    "allow",
    "store",
    "reward",
    "agent",
    "sample",
    "state",
    "let",
    "log",
    "update",
    "step",
];

/// What an item starts with.
const ITEM: &str = "`const`, `model`, `fn`, `optimizer` or `train`";
const ITEMS: [&str; 5] = ["const", "model", "fn", "optimizer", "train"];

const NO_IMPORT: &str = "there is nothing to import, `frugl parts` lists what comes with frugl";
const FOR: &str = "a `for` counts through whole numbers, as in `for l in 0..L { ... }`";

/// Parses a memory size on its own, such as a `--budget` value, the same
/// way as in a `budget` clause.
pub(crate) fn size(src: &str) -> Result<(Expr, Option<Ident>), Diagnostic> {
    let mut p = Parser::new(src, lex(src)?);
    let size = p.size()?;
    if p.peek() != &Tok::Eof {
        return p.error("the end of the size");
    }
    Ok(size)
}

pub fn parse(src: &str) -> Result<Program, Diagnostic> {
    parse_at(src, 0)
}

/// Parses `src` as one expression.
pub(crate) fn parse_expr(src: &str) -> Option<Expr> {
    Parser::new(src, lex(src).ok()?).expr().ok()
}

/// Parses `src` with `at` added to every span.
pub(crate) fn parse_at(src: &str, at: u32) -> Result<Program, Diagnostic> {
    let mut toks = lex(src)?;
    for t in &mut toks {
        t.span.lo += at;
        t.span.hi += at;
    }
    Parser::new(src, toks.clone()).program().map_err(|mut d| {
        if !floor_division(src, at, &toks, &mut d)
            && let Some(brace) = braces(src, &toks)
            && brace.span.lo <= d.span.lo
        {
            return brace;
        }
        d
    })
}

/// Says what to write for the error `d` that a `//` of Python gives, as in
/// `if L // 2 == 0 {`: frugl reads the rest of the line as a comment and
/// fails at the next token or where the `;` belongs. Returns whether `d` is
/// such an error.
fn floor_division(src: &str, at: u32, toks: &[Token], d: &mut Diagnostic) -> bool {
    let text = |s: Span| &src[(s.lo - at) as usize..(s.hi - at) as usize];
    let near = toks.partition_point(|t| t.span.hi < d.span.lo);
    for i in near.saturating_sub(1)..toks.len() - 1 {
        let (a, b) = (&toks[i], &toks[i + 1]);
        if a.span.hi > d.span.lo {
            break;
        }
        if d.span.lo != a.span.hi && d.span.lo != b.span.lo {
            continue;
        }
        let gap = text(Span {
            lo: a.span.hi,
            hi: b.span.lo,
        });
        let line = gap.split('\n').next().unwrap_or("");
        let Some(slash) = line.find("//") else {
            continue;
        };
        let rest = line[slash + 2..].trim();
        let word: String = (rest.chars())
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        let value = matches!(a.tok, Tok::Ident(_) | Tok::Int(_) | Tok::Punct(")" | "]"));
        if !(value && divides(rest)) {
            continue;
        }
        let fix = match operand(toks, i) {
            Some(start) if !word.is_empty() && plain(&rest[word.len()..]) => {
                let x = text(Span {
                    lo: toks[start].span.lo,
                    hi: a.span.hi,
                });
                format!("floor({x} / {word})")
            }
            _ => "floor(a / b)".to_string(),
        };
        let lo = a.span.hi + slash as u32;
        *d = Diagnostic::new(
            Span { lo, hi: lo + 2 },
            format!("`//` starts a comment in frugl, to divide and round down write `{fix}`"),
        );
        return true;
    }
    false
}

/// A `{` that is open.
struct Open {
    span: Span,
    line: usize,
    /// The indentation of its statement, unless the lines of its block have
    /// no more than that.
    indent: Option<usize>,
}

/// Names the place of the `}` that is missing or one too many. The error that
/// this gives comes there or often lines later, at the next `fn` or at the end
/// of the file. An error before it has another reason. The indentation shows
/// the block that is not closed.
fn braces(src: &str, toks: &[Token]) -> Option<Diagnostic> {
    let count = |p| toks.iter().filter(|t| t.tok == Tok::Punct(p)).count();
    let (opened, closed) = (count("{"), count("}"));
    if opened == closed {
        return None;
    }
    let mut open: Vec<Open> = Vec::new();
    // The line, its indentation, that of its statement and how many `(` and
    // `[` are open.
    let (mut line, mut margin, mut indent, mut depth) = (0, 0, 0, 0usize);
    let mut last = Span::default();
    for t in toks {
        let gap = src.get(last.hi as usize..t.span.lo as usize).unwrap_or("");
        let first = last.hi == 0 || gap.contains('\n') || t.tok == Tok::Eof;
        let closes = t.tok == Tok::Punct("}");
        if first {
            line += 1;
            margin = match t.tok {
                Tok::Eof => 0,
                // A byte order mark is no column.
                _ => gap
                    .rsplit('\n')
                    .next()
                    .unwrap_or("")
                    .trim_start_matches('\u{feff}')
                    .len(),
            };
            if depth == 0 {
                indent = margin;
            }
        }
        // A block that starts on this line, with no more indentation than
        // the statement that it belongs to.
        if first
            && !closes
            && let Some(o) = open.last_mut()
            && o.line + 1 == line
            && o.indent.is_some_and(|i| i >= margin)
            && t.tok != Tok::Eof
        {
            o.indent = None;
        }
        let ends = match open.last() {
            Some(o) if first && depth == 0 => (o
                .indent
                .is_some_and(|i| i > margin || i == margin && !closes))
            .then_some(o),
            _ => None,
        };
        if opened > closed
            && let Some(o) = ends
        {
            let at = Span {
                lo: last.hi,
                hi: last.hi,
            };
            let msg = format!("expected `}}` here, found {}", describe(&t.tok));
            return Some(Diagnostic::new(at, msg).with_note(Some(o.span), "to close this `{`"));
        }
        match t.tok {
            Tok::Punct("(" | "[") => depth += 1,
            Tok::Punct(")" | "]") => depth = depth.saturating_sub(1),
            Tok::Punct(";") => depth = 0,
            Tok::Punct("{") => {
                depth = 0;
                open.push(Open {
                    span: t.span,
                    line,
                    indent: Some(indent),
                });
            }
            Tok::Punct("}") => {
                depth = 0;
                let o = open.pop();
                // The place of a `}` after other code of its line says nothing.
                let early = first
                    && (o.as_ref())
                        .is_some_and(|o| o.line != line && o.indent.is_some_and(|i| i < margin));
                if closed > opened && (o.is_none() || early) {
                    let one = Diagnostic::new(t.span, "there is one `}` too many, remove this one");
                    return Some(match o {
                        Some(o) => one.with_note(Some(o.span), "it closes this `{`"),
                        None => one,
                    });
                }
            }
            _ => {}
        }
        last = t.span;
    }
    None
}

/// Whether the comment `rest` after a `//` reads as the rest of a division:
/// a number, a name or a bracket and then an operator or the end, as in
/// `2 == 0 {` or `(L + 1);`, but not words such as `each layer {`.
fn divides(rest: &str) -> bool {
    let after = match rest.strip_prefix('(') {
        Some(inner) => {
            let mut depth = 1;
            let close = inner.find(|c| {
                depth += (c == '(') as i32 - (c == ')') as i32;
                depth == 0
            });
            match close {
                Some(k) => &inner[k + 1..],
                None => return false,
            }
        }
        None => {
            let word =
                rest.trim_start_matches(|c: char| c.is_alphanumeric() || c == '_' || c == '.');
            if word.len() == rest.len() {
                return false;
            }
            // A word alone could be a note, a number alone is code.
            if word.trim().is_empty() {
                return rest.parse::<f64>().is_ok();
            }
            word
        }
    };
    let next = after.trim_start();
    next.is_empty() || !next.starts_with(|c: char| c.is_alphanumeric() || c == '_' || c == '"')
}

/// Where the left operand of a `//` after `toks[end]` starts, if Python
/// divides that operand alone: `L // 2` and `(L + 1) // 2`, but not the
/// `L` of `2 * L // 2` or of `-L // 2`.
fn operand(toks: &[Token], end: usize) -> Option<usize> {
    let mut start = end;
    match &toks[end].tok {
        Tok::Ident(_) | Tok::Int(_) => {}
        Tok::Punct(")") => {
            let mut depth = 0;
            loop {
                match &toks[start].tok {
                    Tok::Punct(")") => depth += 1,
                    Tok::Punct("(") => depth -= 1,
                    _ => {}
                }
                if depth == 0 {
                    break;
                }
                start = start.checked_sub(1)?;
            }
            // `f(x) // 2` divides the call.
            if start > 0 && matches!(toks[start - 1].tok, Tok::Ident(_)) {
                return None;
            }
        }
        _ => return None,
    }
    let before = start.checked_sub(1).map(|k| &toks[k].tok);
    let tighter = matches!(
        before,
        Some(Tok::Punct("*" | "/" | "%" | "@" | "**" | "." | "-"))
    );
    let binary_minus = matches!(before, Some(Tok::Punct("-")))
        && start >= 2
        && matches!(
            toks[start - 2].tok,
            Tok::Ident(_) | Tok::Int(_) | Tok::Float(_) | Tok::Punct(")" | "]")
        );
    (!tighter || binary_minus).then_some(start)
}

/// Whether the right operand of a `//` ends after its first word, as in
/// `L // 2 == 0`, and not in `L // 2 ** 2`.
fn plain(after: &str) -> bool {
    let after = after.trim_start();
    !(after.starts_with("**") || after.starts_with(['[', '(', '.']))
}

/// The statements that give `name` the value `a` where `cond` holds and `b`
/// elsewhere, for a variable declared here when `declares`.
fn assign_in_if(name: &str, cond: &Expr, a: &Expr, b: Option<&Expr>, declares: bool) -> String {
    let [c, a] = [cond, a].map(crate::print::expr);
    let b = b.map(crate::print::expr);
    match (declares, b) {
        (true, Some(b)) => format!("`var {name} = {b};` and then `if {c} {{ {name} = {a}; }}`"),
        (true, None) => format!("`var {name} = ...;` and then `if {c} {{ {name} = {a}; }}`"),
        (false, Some(b)) => format!("`if {c} {{ {name} = {a}; }} else {{ {name} = {b}; }}`"),
        (false, None) => format!("`if {c} {{ {name} = {a}; }}`"),
    }
}

/// The tokens of a program that parses and the indices of those that take no
/// space before them where their text alone does not say so.
pub(crate) fn glued(src: &str) -> Result<(Vec<Token>, HashSet<usize>), Diagnostic> {
    let mut p = Parser::new(src, lex(src)?);
    p.bounded = true;
    p.program()?;
    Ok((p.toks, p.glued))
}

/// Parses a program that is still being typed: what parses of it and every
/// error, at most one on a line. A statement with an error is left out and
/// the rest stays, so that the rest can be checked.
pub(crate) fn recover(src: &str) -> (Program, Vec<Diagnostic>) {
    let mut errors: Vec<Diagnostic> = Vec::new();
    let mut text = src.to_string();
    let toks = loop {
        let d = match lex(&text) {
            Ok(toks) => break toks,
            Err(d) => d,
        };
        // Blank out what is no token, with all of a string that does not end
        // or of another language's comment, and read the text again.
        let (lo, mut hi) = (d.span.lo as usize, d.span.hi as usize);
        if text[lo..].starts_with(['"', '#']) || text[lo..].starts_with("/*") {
            hi = text[lo..].find('\n').map_or(text.len(), |n| lo + n);
        }
        text.replace_range(lo..hi, &" ".repeat(hi - lo));
        errors.push(d);
        if errors.len() == MAX_ERRORS {
            return (Program { items: Vec::new() }, errors);
        }
    };
    let mut p = Parser::new(&text, toks.clone());
    let unreadable = errors.len();
    p.errors = Some(errors);
    p.bounded = true;
    let program = p.program().expect("the errors are kept");
    let mut errors = p.errors.take().unwrap_or_default();
    let mut brace = braces(&text, &toks);
    for (k, d) in errors.iter_mut().enumerate() {
        // One brace gives more than one error and the others may be real.
        if !floor_division(&text, 0, &toks, d)
            && k >= unreadable
            && let Some(b) = brace.take_if(|b| b.span.lo <= d.span.lo)
        {
            *d = b;
        }
    }
    let lines: Vec<usize> = src.match_indices('\n').map(|(at, _)| at).collect();
    let line = |d: &Diagnostic| lines.partition_point(|&at| at < d.span.lo as usize);
    let mut seen = HashSet::new();
    errors.retain(|d| seen.insert(line(d)));
    errors.truncate(MAX_ERRORS);
    (program, errors)
}

/// The most errors that [`recover`] gives.
const MAX_ERRORS: usize = 50;

/// The most operands in a row, counted twice, and the most levels of
/// brackets, signs and blocks in each other. They bound how deep the tree is
/// and so the stack that it takes.
const MAX_PARTS: usize = 62_000;
const MAX_NEST: usize = 21_000;

/// The most operands and blocks for a bounded parser. The work of the editor
/// and the formatter grows with the square of them.
const BOUNDED_PARTS: usize = 10_000;
const BOUNDED_BLOCKS: usize = 200;

/// A stack that holds the work of this crate on any text. A build without
/// optimizations takes about four times as much.
pub const STACK: usize = if cfg!(debug_assertions) { 2048 } else { 512 } << 20;

#[derive(Default)]
struct Parser<'a> {
    src: &'a str,
    toks: Vec<Token>,
    pos: usize,
    /// The function whose arguments are being parsed, for messages.
    callee: Option<String>,
    /// The tokens that belong to the one before them: the bracket of a list,
    /// the operand of a unary `-` and the parts of a pattern such as `ln*`.
    glued: HashSet<usize>,
    /// The errors so far, for a parser that goes on after one.
    errors: Option<Vec<Diagnostic>>,
    /// Whether [`BOUNDED_PARTS`] and [`BOUNDED_BLOCKS`] hold.
    bounded: bool,
    parts: usize,
    blocks: usize,
    /// Whether the program has a `fn not`, once it is asked.
    declares_not: Option<bool>,
    nest: usize,
}

fn describe(t: &Tok) -> String {
    match t {
        Tok::Ident(s) => format!("`{s}`"),
        Tok::Int(v) => format!("`{v}`"),
        Tok::Float(v) => format!("`{v:?}`"),
        Tok::Str(_) => "a string".into(),
        Tok::Punct(p) => format!("`{p}`"),
        Tok::Eof => "end of file".into(),
    }
}

impl<'a> Parser<'a> {
    fn new(src: &'a str, toks: Vec<Token>) -> Parser<'a> {
        Parser {
            src,
            toks,
            ..Parser::default()
        }
    }

    fn program(&mut self) -> Result<Program, Diagnostic> {
        let mut items = Vec::new();
        while self.peek() != &Tok::Eof {
            let from = self.pos;
            self.parts = 0;
            match (self.item(), &mut self.errors) {
                (Ok(item), _) => items.push(item),
                (Err(d), None) => return Err(d),
                (Err(d), Some(errors)) => {
                    errors.push(d);
                    while self.peek() != &Tok::Eof && (self.pos == from || !self.at_item()) {
                        self.bump();
                    }
                }
            }
        }
        Ok(Program { items })
    }

    /// Whether an item starts here. A `train` block has clauses that start
    /// with `model` and `optimizer` too.
    fn at_item(&self) -> bool {
        let Tok::Ident(word) = self.peek() else {
            return false;
        };
        let next = |k: usize, p: &str| matches!(self.peek_at(k), Tok::Punct(q) if *q == p);
        let named = matches!(self.peek_at(1), Tok::Ident(_));
        named
            && match word.as_str() {
                "fn" => true,
                "const" => next(2, "="),
                "model" | "train" => next(2, "{"),
                "optimizer" => next(2, "(") && (next(3, ")") && next(4, "{") || next(4, ":")),
                _ => false,
            }
    }

    /// Whether a parser that goes on after an error is past the end of the
    /// `{ ... }` that it reads, which then has no `}`.
    fn unclosed(&mut self) -> bool {
        if self.errors.is_none() || self.peek() != &Tok::Eof && !self.at_item() {
            return false;
        }
        let d = self.error::<()>("`}`").unwrap_err();
        self.errors.as_mut().unwrap().push(d);
        true
    }

    /// The params after `for`, or none without one.
    fn only(&mut self) -> Result<Vec<Ident>, Diagnostic> {
        match self.eat_kw("for") {
            true => self.commas(Self::pattern),
            false => Ok(Vec::new()),
        }
    }

    /// What `read` reads up to the `}`, without the parts with an error.
    fn body<T>(
        &mut self,
        read: impl Fn(&mut Self) -> Result<T, Diagnostic>,
    ) -> Result<Vec<T>, Diagnostic> {
        let mut all = Vec::new();
        while !self.unclosed() && !self.eat("}") {
            let from = self.pos;
            self.parts = 0;
            match read(self) {
                Ok(v) => all.push(v),
                Err(d) => self.skip(from, d)?,
            }
        }
        Ok(all)
    }

    /// After the error `d` in what starts at token `from`, a parser that goes
    /// on skips the rest of the statement.
    fn skip(&mut self, from: usize, d: Diagnostic) -> Result<(), Diagnostic> {
        let Some(errors) = &mut self.errors else {
            return Err(d);
        };
        errors.push(d);
        let mut depth = 0;
        loop {
            let ident = matches!(self.peek_at(1), Tok::Ident(_));
            let starts = match self.peek() {
                Tok::Ident(w) => match w.as_str() {
                    "let" | "return" | "param" => true,
                    "var" => ident,
                    "for" => ident && matches!(self.peek_at(2), Tok::Ident(i) if i == "in"),
                    _ => self.at_item(),
                },
                Tok::Eof => return Ok(()),
                _ => false,
            };
            if starts && self.pos > from && depth == 0 || depth == 0 && self.is("}") {
                return Ok(());
            }
            match self.bump().tok {
                Tok::Punct("{") => depth += 1,
                Tok::Punct("}") if depth == 1 => return Ok(()),
                Tok::Punct("}") => depth -= 1,
                Tok::Punct(";") if depth == 0 => return Ok(()),
                _ => {}
            }
        }
    }

    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }

    fn peek_at(&self, k: usize) -> &Tok {
        &text::peek_at(&self.toks, self.pos, k).tok
    }

    fn span(&self) -> Span {
        self.toks[self.pos].span
    }

    /// Span of the previous token.
    fn last(&self) -> Span {
        self.toks[self.pos.saturating_sub(1)].span
    }

    fn bump(&mut self) -> Token {
        let t = self.toks[self.pos].clone();
        if t.tok != Tok::Eof {
            self.pos += 1;
        }
        t
    }

    /// The error for a part that is missing.
    fn error<T>(&self, expected: &str) -> Result<T, Diagnostic> {
        match self.line_ends() {
            true => self.missing(expected),
            false => self.unexpected(expected),
        }
    }

    /// The error for the next token, which cannot start anything here.
    fn unexpected<T>(&self, expected: &str) -> Result<T, Diagnostic> {
        let msg = format!("expected {expected}, found {}", self.found());
        Err(Diagnostic::new(self.span(), msg))
    }

    /// The error for a part that belongs right after the last token. The next
    /// one is often on another line.
    fn missing<T>(&self, expected: &str) -> Result<T, Diagnostic> {
        let end = self.last().hi;
        let msg = format!("expected {expected} here, found {}", self.found());
        Err(Diagnostic::new(Span { lo: end, hi: end }, msg))
    }

    /// The next token for a message, a number as the program writes it.
    fn found(&self) -> String {
        match self.peek() {
            Tok::Float(_) => format!("`{}`", self.text(self.span())),
            t => describe(t),
        }
    }

    fn text(&self, span: Span) -> &str {
        (self.src.get(span.lo as usize..span.hi as usize)).unwrap_or_default()
    }

    /// Whether the last token ends its line.
    fn line_ends(&self) -> bool {
        let gap = Span {
            lo: self.last().hi,
            hi: self.span().lo,
        };
        self.pos > 0 && (self.peek() == &Tok::Eof || self.text(gap).contains('\n'))
    }

    /// Whether token `k` from here starts a new line.
    fn line_ends_at(&self, k: usize) -> bool {
        let at = |k| self.toks.get(self.pos + k).map(|t: &Token| t.span);
        let (Some(a), Some(b)) = (at(k - 1), at(k)) else {
            return true;
        };
        let gap = Span { lo: a.hi, hi: b.lo };
        self.text(gap).contains('\n')
    }

    /// Whether the next token is on this line and starts a value, so that an
    /// operator or a `,` may be missing before it.
    fn value_follows(&self) -> bool {
        !self.line_ends()
            && match self.peek() {
                Tok::Ident(w) => !RESERVED.contains(&w.as_str()),
                Tok::Int(_) | Tok::Float(_) | Tok::Str(_) => true,
                _ => false,
            }
    }

    /// Reads the bracket `close` that ends what `open` starts.
    fn close(&mut self, open: Span, close: &str) -> Result<(), Diagnostic> {
        if self.eat(close) {
            return Ok(());
        }
        if self.value_follows() {
            return self.unexpected(&format!("an operator, `,` or `{close}`"));
        }
        let note = format!("to close this `{}`", self.text(open));
        self.error(&format!("`{close}`"))
            .map_err(|d: Diagnostic| d.with_note(Some(open), note))
    }

    fn is(&self, p: &str) -> bool {
        matches!(self.peek(), Tok::Punct(q) if *q == p)
    }

    fn eat(&mut self, p: &str) -> bool {
        let yes = self.is(p);
        if yes {
            self.bump();
        }
        yes
    }

    fn expect(&mut self, p: &str) -> Result<Span, Diagnostic> {
        if self.is(p) {
            Ok(self.bump().span)
        } else if p == ";" {
            match self.peek() {
                Tok::Punct(b @ (")" | "]")) => {
                    let msg = format!("there is one `{b}` too many, remove this one");
                    Err(Diagnostic::new(self.span(), msg))
                }
                // `10,000`, as people write it.
                Tok::Punct(",") if self.thousands().is_some() => {
                    let (span, plain) = self.thousands().unwrap();
                    let msg = format!("a number has no commas, write `{plain}`");
                    Err(Diagnostic::new(span, msg))
                }
                // `10K`, as people write it.
                Tok::Ident(k)
                    if matches!(k.as_str(), "k" | "K" | "m" | "M" | "g" | "G")
                        && matches!(self.toks[self.pos - 1].tok, Tok::Int(_)) =>
                {
                    let zeros = match k.as_str() {
                        "k" | "K" => "000",
                        "m" | "M" => "000000",
                        _ => "000000000",
                    };
                    let msg = format!("write `{}{zeros}`", self.text(self.last()));
                    Err(Diagnostic::new(self.last().to(self.span()), msg))
                }
                _ if self.value_follows() => self.missing("`;` or an operator"),
                _ => self.missing("`;`"),
            }
        } else {
            self.error(&format!("`{p}`"))
        }
    }

    /// The number that goes on after the `,` which comes next, such as
    /// `10,000` with the way to write it.
    fn thousands(&self) -> Option<(Span, String)> {
        let mut k = self.pos.checked_sub(1)?;
        let mut span = self.toks[k].span;
        let mut plain = self.text(span).to_string();
        let whole = |t: &Token| matches!(t.tok, Tok::Int(_));
        if !whole(&self.toks[k]) || plain.len() > 3 || plain.starts_with('0') {
            return None;
        }
        while let [comma, n, ..] = &self.toks[k + 1..]
            && comma.tok == Tok::Punct(",")
            && whole(n)
            && n.span.hi - n.span.lo == 3
            && (comma.span.lo, n.span.lo) == (span.hi, comma.span.hi)
        {
            plain.push_str(self.text(n.span));
            span = span.to(n.span);
            k += 2;
        }
        (k >= self.pos).then_some((span, plain))
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Tok::Ident(s) if s == kw)
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        let yes = self.is_kw(kw);
        if yes {
            self.bump();
        }
        yes
    }

    fn expect_kw(&mut self, kw: &str) -> Result<Span, Diagnostic> {
        if self.is_kw(kw) {
            Ok(self.bump().span)
        } else {
            self.error(&format!("`{kw}`"))
        }
    }

    fn ident(&mut self) -> Result<Ident, Diagnostic> {
        match self.peek().clone() {
            Tok::Ident(name) => Ok(Ident {
                name,
                span: self.bump().span,
            }),
            _ => self.error("a name"),
        }
    }

    /// A name that introduces a binding, so it may not be a reserved word.
    fn binder(&mut self) -> Result<Ident, Diagnostic> {
        let id = self.ident()?;
        if RESERVED.contains(&id.name.as_str()) {
            return Err(Diagnostic::new(
                id.span,
                format!("`{}` is a reserved word, pick another name", id.name),
            ));
        }
        Ok(id)
    }

    /// `every 50 on val batches 4` after `eval`.
    fn eval(&mut self) -> Result<ClauseKind, Diagnostic> {
        self.expect_kw("every")?;
        let every = self.expr()?;
        self.expect_kw("on")?;
        let on = self.ident()?;
        self.expect_kw("batches")?;
        let batches = self.expr()?;
        Ok(ClauseKind::Eval { every, on, batches })
    }

    /// The error `d` of an `eval` clause whose words begin at the token
    /// `start`, with the whole clause to write.
    fn eval_clause(&self, start: usize, mut d: Diagnostic) -> Diagnostic {
        let words = (self.toks[start..].iter())
            .take_while(|t| !matches!(t.tok, Tok::Punct(";" | "}") | Tok::Eof));
        d.message += &format!(", write `{}`", eval_words(words.collect()));
        d
    }

    /// `with wd = 0, b2 = 0.95 for ln*, *_b` after the arguments of an
    /// `optimizer` clause.
    ///
    /// `with Muon(lr = 0.02) for qkv_w, fc_w` gives the params another
    /// optimizer.
    fn opt_group(&mut self) -> Result<OptGroup, Diagnostic> {
        self.expect_kw("with")?;
        let called = matches!(self.peek_at(1), Tok::Punct("("));
        let optimizer = match self.peek() {
            Tok::Ident(_) if called => Some(self.ident()?),
            _ => None,
        };
        let args = match &optimizer {
            Some(o) => self.args(&o.name)?,
            None => self.commas(|p| {
                let name = Some(p.ident()?);
                p.expect("=")?;
                let value = p.expr()?;
                Ok(Arg { name, value })
            })?,
        };
        self.expect_kw("for")?;
        let params = self.commas(Self::pattern)?;
        Ok(OptGroup {
            optimizer,
            args,
            params,
        })
    }

    /// A param name in which `*` matches any run of characters, as in
    /// `ln*` or `*_b`: names and `*` with no space between them.
    fn pattern(&mut self) -> Result<Ident, Diagnostic> {
        let mut name = String::new();
        let mut span = self.span();
        loop {
            let next = self.span();
            if !name.is_empty() && next.lo != span.hi {
                break;
            }
            match self.peek() {
                Tok::Ident(s) => name.push_str(s),
                Tok::Punct(p @ ("*" | "**")) => name.push_str(p),
                _ if name.is_empty() => return self.error("a param name, such as `ln*` or `*_b`"),
                _ => break,
            }
            if span != next {
                self.glued.insert(self.pos);
            }
            self.bump();
            span = span.to(next);
        }
        Ok(Ident { name, span })
    }

    /// `item (, item)*`
    fn commas<T>(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<T, Diagnostic>,
    ) -> Result<Vec<T>, Diagnostic> {
        let mut v = vec![item(self)?];
        while self.eat(",") {
            v.push(item(self)?);
        }
        Ok(v)
    }

    /// `open item (sep item)* sep? close`
    fn list<T>(
        &mut self,
        open: &str,
        close: &str,
        mut item: impl FnMut(&mut Self) -> Result<T, Diagnostic>,
    ) -> Result<Vec<T>, Diagnostic> {
        self.glued.insert(self.pos);
        let open = self.expect(open)?;
        let mut v = Vec::new();
        while !self.is(close) {
            let parts = self.parts;
            v.push(item(self)?);
            if !self.bounded {
                // The next item is as deep as this one.
                self.parts = parts;
            }
            if !self.eat(",") {
                break;
            }
        }
        self.close(open, close)?;
        Ok(v)
    }

    fn item(&mut self) -> Result<Item, Diagnostic> {
        let kw = match self.peek() {
            Tok::Ident(s) => s.clone(),
            Tok::Str(_) => {
                let msg = "a text on its own does nothing, a comment starts with `//`";
                return Err(Diagnostic::new(self.span(), msg));
            }
            Tok::Punct(";") => {
                let msg = "no `;` belongs here, remove it";
                return Err(Diagnostic::new(self.span(), msg));
            }
            _ => return self.unexpected(ITEM),
        };
        if ITEMS.contains(&kw.as_str()) {
            self.bump();
        }
        match kw.as_str() {
            "const" => {
                let name = self.binder()?;
                if self.is(":") {
                    let msg = format!(
                        "a constant takes no type, write `const {} = ...;`",
                        name.name
                    );
                    return Err(Diagnostic::new(self.span(), msg));
                }
                self.expect("=")?;
                let value = self.expr()?;
                self.expect(";")?;
                Ok(Item::Const(ConstDecl { name, value }))
            }
            "model" => {
                let name = self.ident()?;
                if self.is("(") {
                    let msg = format!(
                        "a model takes nothing in `()`, write `model {} {{`",
                        name.name
                    );
                    return Err(Diagnostic::new(self.span(), msg));
                }
                self.expect("{")?;
                let params = self.body(Self::param)?;
                Ok(Item::Model(ModelDecl { name, params }))
            }
            "fn" => self.function().map(Item::Fn),
            "optimizer" => self.optimizer().map(Item::Optimizer),
            "train" => self.train().map(Item::Train),
            _ => {
                let next = self.peek_at(1);
                let hint = match (kw.as_str(), next) {
                    ("def" | "function" | "func", _) => "a function starts with `fn`".into(),
                    ("class", _) => "a model starts with `model`".into(),
                    ("import" | "from" | "use" | "include", _) => NO_IMPORT.into(),
                    ("param", _) => "a `param` goes in the braces of a `model`".into(),
                    ("let" | "var" | "int" | "float", Tok::Ident(name)) => {
                        format!("a constant starts with `const`, as in `const {name} = ...;`")
                    }
                    (_, Tok::Punct("=" | ":")) => {
                        format!("a constant starts with `const`, as in `const {kw} = ...;`")
                    }
                    ("return" | "for" | "if" | "print" | "assert" | "with", _) => {
                        format!("`{kw}` goes in the braces of a `fn`")
                    }
                    (_, Tok::Punct("[")) => {
                        format!("a function starts with `fn`, as in `fn {kw}[...](...)`")
                    }
                    (_, Tok::Punct("{")) => {
                        format!("write `model {kw} {{` for a model or `train {kw} {{` to train one")
                    }
                    (_, Tok::Ident(fun)) if fun == "fn" => {
                        format!("a function starts with `fn`, leave out `{kw}`")
                    }
                    (_, Tok::Ident(name)) => match nearest(&kw, ITEMS) {
                        Some(near) => {
                            format!("`{kw}` starts nothing, did you mean `{near} {name}`?")
                        }
                        None => return self.unexpected(ITEM),
                    },
                    _ => return self.unexpected(ITEM),
                };
                Err(Diagnostic::new(self.span(), hint))
            }
        }
    }

    fn param(&mut self) -> Result<ParamDecl, Diagnostic> {
        if let (Tok::Ident(w), false) = (self.peek(), self.is_kw("param")) {
            let msg = match (w.as_str(), self.peek_at(1)) {
                ("fn" | "def" | "const" | "state", _) => format!(
                    "a model holds only `param` lines, write the `{w}` outside of its braces"
                ),
                (_, Tok::Punct(":")) => {
                    format!("a param starts with `param`, as in `param {w}: f32[2, 3] = zeros;`")
                }
                _ => return self.unexpected("`param`"),
            };
            return Err(Diagnostic::new(self.span(), msg));
        }
        self.expect_kw("param")?;
        let name = self.binder()?;
        if self.is("=") {
            let msg = format!(
                "a param needs its type, as in `param {}: f32[2, 3] = zeros;`",
                name.name
            );
            return Err(Diagnostic::new(name.span, msg));
        }
        self.expect(":")?;
        let ty = self.ty()?;
        if self.is(";") {
            let msg = "a param needs its first values, write `= zeros`, `= ones` or \
                       `= normal(0.02)` here";
            let end = self.last().hi;
            return Err(Diagnostic::new(Span { lo: end, hi: end }, msg));
        }
        self.expect("=")?;
        let init = self.expr()?;
        let from = if self.eat_kw("from") {
            let span = self.span();
            Some((self.string()?, span))
        } else {
            None
        };
        self.expect(";")?;
        Ok(ParamDecl {
            name,
            ty,
            init,
            from,
        })
    }

    fn function(&mut self) -> Result<FnDecl, Diagnostic> {
        let name = self.binder()?;
        if self.is("<") {
            let msg = format!(
                "shape variables go in `[]`, as in `fn {}[N](x: f32[N])`",
                name.name
            );
            return Err(Diagnostic::new(self.span(), msg));
        }
        let generics = self.generics()?;
        let params = self.list("(", ")", |p| {
            let name = p.binder()?;
            if !p.eat(":") {
                let msg = format!(
                    "`{0}` needs a type, as in `{0}: f32[B, T, C]` for a tensor, `{0}: f32` for \
                     one value or `{0}: int` for a number known before training, such as a layer",
                    name.name
                );
                return Err(Diagnostic::new(name.span, msg));
            }
            let ty = p.ty()?;
            let default = if p.eat("=") { Some(p.expr()?) } else { None };
            Ok(FnParam { name, ty, default })
        })?;
        let ret = if self.eat("->") {
            if self.is("(") {
                let msg = "write the types without parentheses, as in `-> f32[B, C]` or, for \
                           two values, `-> f32[B, C], f32[]`";
                return Err(Diagnostic::new(self.span(), msg));
            }
            self.commas(Self::ty)?
        } else if self.is(":") {
            let msg = "the type of the result comes after `->`, as in `-> f32[B, C] {`";
            return Err(Diagnostic::new(self.span(), msg));
        } else {
            Vec::new()
        };
        let body = self.block()?;
        Ok(FnDecl {
            name,
            generics,
            params,
            ret,
            body,
        })
    }

    /// The shape variables `[..N, I, O]` of a function or a `step`, if any.
    fn generics(&mut self) -> Result<Vec<Generic>, Diagnostic> {
        if !self.is("[") {
            return Ok(Vec::new());
        }
        self.list("[", "]", |p| {
            let pack = p.eat("..");
            Ok(Generic {
                name: p.binder()?,
                pack,
            })
        })
    }

    fn optimizer(&mut self) -> Result<OptDecl, Diagnostic> {
        let name = self.ident()?;
        let params = self.list("(", ")", |p| {
            let name = p.binder()?;
            p.expect(":")?;
            let ty = p.ty()?;
            let default = if p.eat("=") { Some(p.expr()?) } else { None };
            Ok(OptParam { name, ty, default })
        })?;
        self.expect("{")?;
        let mut states = Vec::new();
        while self.eat_kw("state") {
            let name = self.binder()?;
            if !self.eat("=") {
                let why = match self.is(":") {
                    true => "has the shape of its param",
                    false => "needs a first value",
                };
                let msg = format!("a state {why}, write `state {} = zeros;`", name.name);
                return Err(Diagnostic::new(name.span, msg));
            }
            let init = self.expr()?;
            self.expect(";")?;
            states.push(StateDecl { name, init });
        }
        let step_span = self.expect_kw("step")?;
        let generics = self.generics()?;
        let mut param_ty = None;
        let mut first = true;
        let step_params = self.list("(", ")", |p| {
            let name = p.binder()?;
            if p.is(":") {
                if !first {
                    return Err(Diagnostic::new(
                        p.span(),
                        "only the param of `step` takes a type: its gradient has the same type and the step number is `f32`",
                    ));
                }
                p.bump();
                param_ty = Some(p.ty()?);
            }
            first = false;
            Ok(name)
        })?;
        let body = self.block()?;
        if self.is_kw("state") {
            return Err(self.late_state());
        }
        self.expect("}")?;
        Ok(OptDecl {
            name,
            params,
            states,
            step_span,
            generics,
            step_params,
            param_ty,
            body,
        })
    }

    /// The error for a `state` line in `step` or below it.
    fn late_state(&self) -> Diagnostic {
        Diagnostic::new(self.span(), "`state` lines go above `step`")
    }

    fn train(&mut self) -> Result<TrainDecl, Diagnostic> {
        let name = self.ident()?;
        self.expect("{")?;
        let clauses = self.body(Self::clause)?;
        Ok(TrainDecl { name, clauses })
    }

    /// A clause. An error in its form shows a whole one.
    fn clause(&mut self) -> Result<Clause, Diagnostic> {
        let word = match self.peek() {
            Tok::Ident(s) => s.clone(),
            _ => return self.unexpected("a train clause"),
        };
        self.clause_form(&word).map_err(|d| {
            let shown = ["as in", "write `"].iter().any(|s| d.message.contains(s))
                || !d.message.starts_with("expected ");
            match example(&word) {
                Some(e) if !shown && d.notes.is_empty() && word != "loss" => {
                    d.with_note(None, format!("write it as in `{e}`"))
                }
                _ => d,
            }
        })
    }

    fn clause_form(&mut self, kind: &str) -> Result<Clause, Diagnostic> {
        let lo = self.span();
        self.bump();
        let nameless = kind == "data"
            && (matches!(self.peek(), Tok::Str(_)) || self.peek_at(1) == &Tok::Punct("("));
        if (self.is("=") || self.is(":") || nameless) && CLAUSES.contains(&kind) {
            let msg = match kind {
                "data" => "name the data, as in `data train = tokens(\"file\", B, T);`".into(),
                "batch" => "name the columns, as in `batch x: f32[B, 8], y: f32[B];`".into(),
                _ => format!(
                    "`{kind}` takes no `{}`, its value comes right after it",
                    self.text(self.span())
                ),
            };
            return Err(Diagnostic::new(self.span(), msg));
        }
        let kind = match kind {
            "model" => {
                let name = self.ident()?;
                let from = if self.eat_kw("from") {
                    if !matches!(self.peek(), Tok::Str(_)) {
                        return self.error("a file, as in `model GPT from \"start.safetensors\";`");
                    }
                    Some(self.string()?)
                } else {
                    None
                };
                ClauseKind::Model { name, from }
            }
            "data" => {
                let v = self.commas(|p| {
                    let name = p.ident()?;
                    p.expect("=")?;
                    Ok((name, p.expr()?))
                })?;
                ClauseKind::Data(v)
            }
            "batch" => {
                let v = self.commas(|p| {
                    let name = p.ident()?;
                    p.expect(":")?;
                    Ok((name, p.ty()?))
                })?;
                ClauseKind::Batch(v)
            }
            "loss" => ClauseKind::Loss(self.expr()?),
            "optimizer" => {
                let name = self.ident()?;
                if self.is(".") {
                    let msg = "an optimizer has one name, as in `optimizer AdamW(lr = 1e-3);`";
                    return Err(Diagnostic::new(name.span, msg));
                }
                let args = self.args(&name.name)?;
                let only = self.only()?;
                let mut groups = Vec::new();
                while self.is_kw("with") {
                    groups.push(self.opt_group().map_err(|d| {
                        let whole = "optimizer AdamW(lr = 1e-3, wd = 0.1) with wd = 0 for ln*;";
                        match d.message.starts_with("expected ") && d.notes.is_empty() {
                            true => d.with_note(None, format!("write it as in `{whole}`")),
                            false => d,
                        }
                    })?);
                }
                ClauseKind::Optimizer {
                    name,
                    args,
                    only,
                    groups,
                }
            }
            "state" => {
                let name = self.binder()?;
                let ty = match self.eat(":") {
                    true => Some(self.ty()?),
                    false => None,
                };
                self.expect("=")?;
                let init = self.expr()?;
                let params = match ty {
                    None => self.only()?,
                    Some(_) => Vec::new(),
                };
                ClauseKind::State(KeptDecl {
                    name,
                    ty,
                    init,
                    params,
                })
            }
            "log" => ClauseKind::Log(self.commas(Self::ident)?),
            "update" => {
                let name = self.ident()?;
                self.expect("=")?;
                let value = self.expr()?;
                ClauseKind::Update { name, value }
            }
            "let" => {
                self.pos -= 1;
                let s = self.stmt()?;
                return Ok(Clause {
                    span: s.span,
                    kind: ClauseKind::Let(s),
                });
            }
            "step" => {
                let name = self.ident()?;
                let every = match self.eat_kw("every") {
                    true => Some(self.expr()?),
                    false => None,
                };
                let from = match self.eat_kw("from") {
                    true => Some(self.expr()?),
                    false => None,
                };
                self.expect("{")?;
                let clauses = self.body(Self::clause)?;
                return Ok(Clause {
                    kind: ClauseKind::Step(StepDecl {
                        name,
                        every,
                        from,
                        clauses,
                    }),
                    span: lo.to(self.last()),
                });
            }
            "freeze" => ClauseKind::Freeze(self.commas(Self::pattern)?),
            "clip_grad_norm" => {
                let max = self.expr()?;
                ClauseKind::ClipGradNorm(max, self.only()?)
            }
            "accumulate" => ClauseKind::Accumulate(self.expr()?),
            "draft" => ClauseKind::Draft(self.expr()?),
            "steps" => ClauseKind::Steps(self.expr()?),
            "eval" => {
                let start = self.pos;
                self.eval().map_err(|d| self.eval_clause(start, d))?
            }
            "budget" => {
                if self.eat_kw("none") {
                    ClauseKind::Budget(None)
                } else {
                    let (n, unit) = self.size()?;
                    let Some(unit) = unit else {
                        return self.error("a unit, as in `budget 64 MiB;`");
                    };
                    ClauseKind::Budget(Some((n, unit)))
                }
            }
            "allow" => {
                let v = self.commas(|p| {
                    p.expect_kw("store")?;
                    let dtype = p.ident()?;
                    p.expect_kw("for")?;
                    Ok(AllowItem {
                        dtype,
                        class: p.ident()?,
                    })
                })?;
                ClauseKind::Allow(v)
            }
            "reward" => ClauseKind::Reward(self.string()?),
            "agent" => ClauseKind::Agent(self.string()?),
            "sample" => {
                let v = self.commas(|p| {
                    let name = p.ident()?;
                    Ok((name, p.expr()?))
                })?;
                ClauseKind::Sample(v)
            }
            "store" => {
                let dtype = self.ident()?;
                self.expect_kw("for")?;
                let item = AllowItem {
                    dtype,
                    class: self.ident()?,
                };
                let mut exact = Vec::new();
                let mut own: Vec<(Ident, Vec<Ident>)> = Vec::new();
                let mut more = self.eat_kw("except");
                if more {
                    exact.push(self.pattern()?);
                }
                while self.eat(",") {
                    let name = self.pattern()?;
                    if matches!(&*name.name, "q8" | "fp4" | "f32") && self.eat_kw("for") {
                        more = false;
                        own.push((name, vec![self.pattern()?]));
                    } else if more {
                        exact.push(name);
                    } else if let Some((_, names)) = own.last_mut() {
                        names.push(name);
                    } else {
                        return Err(Diagnostic::new(
                            name.span,
                            "expected `q8 for`, `fp4 for` or `f32 for` and params, as in `store k4 \
                             for frozen, q8 for wte`",
                        ));
                    }
                }
                ClauseKind::Store(item, exact, own)
            }
            _ => {
                self.pos -= 1;
                return Err(unknown_clause(kind, lo));
            }
        };
        self.expect(";")?;
        Ok(Clause {
            kind,
            span: lo.to(self.last()),
        })
    }

    /// A memory size: a number expression and, if one follows, its unit.
    fn size(&mut self) -> Result<(Expr, Option<Ident>), Diagnostic> {
        let n = self.additive()?;
        let unit = match self.peek() {
            Tok::Ident(_) => Some(self.ident()?),
            _ => None,
        };
        Ok((n, unit))
    }

    fn string(&mut self) -> Result<String, Diagnostic> {
        match self.peek().clone() {
            Tok::Str(s) => {
                self.bump();
                Ok(s)
            }
            _ => self.error("a string"),
        }
    }

    /// `f32[..N, D]`, a bare dtype `f32`, `int`, or a model name.
    fn ty(&mut self) -> Result<TypeExpr, Diagnostic> {
        let id = self.ident()?;
        if id.name == "int" && !self.is("[") {
            return Ok(TypeExpr {
                span: id.span,
                kind: TypeKind::Int,
            });
        }
        let Some(dtype) = dtype(&id.name) else {
            if self.is("[") {
                return Err(unknown_dtype(&id));
            }
            return Ok(TypeExpr {
                span: id.span,
                kind: TypeKind::Named(id),
            });
        };
        let dims = if self.is("[") {
            self.list("[", "]", |p| {
                if p.eat("..") {
                    Ok(Dim::Pack(p.ident()?))
                } else {
                    Ok(Dim::Expr(p.expr()?))
                }
            })?
        } else {
            Vec::new()
        };
        Ok(TypeExpr {
            kind: TypeKind::Tensor { dtype, dims },
            span: id.span.to(self.last()),
        })
    }

    fn block(&mut self) -> Result<Block, Diagnostic> {
        let lo = self.expect("{")?;
        if self.bounded && self.blocks == BOUNDED_BLOCKS {
            return Err(Diagnostic::new(lo, "too many blocks in each other"));
        }
        self.blocks += 1;
        let stmts = self.body(|p| p.nested(Parser::stmt))?;
        self.blocks -= 1;
        Ok(Block {
            stmts,
            span: lo.to(self.last()),
        })
    }

    fn stmt(&mut self) -> Result<Stmt, Diagnostic> {
        let lo = self.span();
        let var = self.is_kw("var") && matches!(self.peek_at(1), Tok::Ident(_));
        let kind = if self.is_kw("let") || var {
            let mutable = self.is_kw("var");
            self.bump();
            let word = if mutable { "var" } else { "let" };
            if self.is("(") {
                return Err(Diagnostic::new(
                    self.span(),
                    format!("write the names without parentheses, as in `{word} a, b = f(x);`"),
                ));
            }
            let name = self.binder()?;
            let mut more = Vec::new();
            while self.eat(",") {
                more.push(self.binder()?);
            }
            if !more.is_empty() && self.is(":") {
                let msg = "the function says the types of its values, leave the type out here";
                return Err(Diagnostic::new(self.span(), msg));
            }
            if name.name == "mut"
                && let Tok::Ident(x) = self.peek()
            {
                let msg = format!("write `var {x} = ...;` for a value that changes");
                return Err(Diagnostic::new(name.span, msg));
            }
            if self.is(";") {
                let msg = format!(
                    "`{word}` gives a name to a value, write `{word} {} = ...;`",
                    name.name
                );
                return Err(Diagnostic::new(name.span, msg));
            }
            let walrus = self.is(":") && self.peek_at(1) == &Tok::Punct("=");
            if walrus || self.is("==") {
                let msg = format!("write `=` to give `{}` its value", name.name);
                return Err(Diagnostic::new(self.span(), msg));
            }
            let ty = if self.eat(":") {
                Some(self.ty()?)
            } else {
                None
            };
            self.expect("=")?;
            if self.is_value_if() {
                return Err(self.if_value(&name.name, None, true));
            }
            let value = self.expr()?;
            if self.is_kw("if") {
                return Err(self.if_value(&name.name, Some(&value), true));
            }
            self.expect(";")?;
            StmtKind::Let {
                name,
                more,
                mutable,
                ty,
                value,
            }
        } else if self.eat_kw("return") {
            let values = self.commas(Self::expr)?;
            if self.is_kw("if") {
                let mut d = self.if_value("out", Some(&values[0]), true);
                d.message = format!("{} and `return out;`", d.message);
                return Err(d);
            }
            self.expect(";")?;
            StmtKind::Return(values)
        } else if self.eat_kw("for") {
            if self.is("(") {
                return Err(Diagnostic::new(self.span(), FOR));
            }
            let var = self.binder()?;
            if self.is(",") || self.is("=") {
                return Err(Diagnostic::new(self.span(), FOR));
            }
            self.expect_kw("in")?;
            let lo = self.expr()?;
            if !self.is("..")
                && let ExprKind::Call(f, args) = &lo.kind
                && f.name == "range"
            {
                let ends: Vec<String> = args.iter().map(|a| crate::print::expr(&a.value)).collect();
                let write = match &ends[..] {
                    [n] => format!("0..{n}"),
                    [a, b] => format!("{a}..{b}"),
                    _ => "a..b".into(),
                };
                let msg = format!("there is no `range`, write `{write}`");
                return Err(Diagnostic::new(lo.span, msg));
            }
            if self.is("{") || self.is(":") {
                let n = crate::print::expr(&lo);
                // `0:L {`, as a slice has it, and not the end of `for l in L:`.
                let slice = !self.line_ends_at(1) && self.eat(":");
                let end = self.expr().ok().filter(|_| slice && self.is("{"));
                let msg = match (&lo.kind, end) {
                    (_, Some(end)) => format!(
                        "a range has two points, write `{n}..{}`",
                        crate::print::expr(&end)
                    ),
                    (ExprKind::Name(_) | ExprKind::Int(_), None) if !slice => {
                        format!("a `for` needs both ends of its range, write `0..{n}`")
                    }
                    _ => FOR.into(),
                };
                return Err(Diagnostic::new(lo.span, msg));
            }
            self.expect("..")?;
            if self.is("=") {
                let at = self.last().to(self.bump().span);
                let msg = match self.expr() {
                    Ok(Expr {
                        kind: ExprKind::Int(n),
                        ..
                    }) if n < i64::MAX => format!("`..` stops before its end, write `..{}`", n + 1),
                    Ok(e) => format!(
                        "`..` stops before its end, write `..{} + 1`",
                        crate::print::expr(&e)
                    ),
                    Err(_) => "`..` stops before its end, write `..` and one more".into(),
                };
                return Err(Diagnostic::new(at, msg));
            }
            let hi = self.expr()?;
            if self.is(":") {
                let msg = "a `for` takes its statements in braces, as in `for l in 0..L { ... }`";
                return Err(Diagnostic::new(self.span(), msg));
            }
            let body = self.block()?;
            StmtKind::For { var, lo, hi, body }
        } else if matches!(self.peek(), Tok::Ident(_)) && matches!(self.peek_at(1), Tok::Punct("="))
        {
            let name = self.ident()?;
            self.bump();
            if self.is_value_if() {
                return Err(self.if_value(&name.name, None, false));
            }
            let value = self.expr()?;
            if self.is_kw("if") {
                return Err(self.if_value(&name.name, Some(&value), false));
            }
            self.expect(";")?;
            StmtKind::Assign { name, value }
        } else if self.eat_kw("if") {
            self.if_rest()?
        } else if let (
            Tok::Ident(x),
            Tok::Punct(op @ ("+" | "-" | "*" | "/" | "%" | "**" | "@")),
            Tok::Punct("="),
        ) = (self.peek(), self.peek_at(1), self.peek_at(2))
        {
            let sp = self.toks[self.pos + 1]
                .span
                .to(self.toks[self.pos + 2].span);
            return Err(Diagnostic::new(
                sp,
                match *op {
                    "+" => format!("`+=` is not supported, write `{x} = {x} + ...`"),
                    op => format!("`{op}=` is not supported, write `{x} = {x} {op} (...)`"),
                },
            ));
        } else if let Some(d) = self.foreign_stmt() {
            return Err(d);
        } else {
            let want = "a statement (`let`, `var`, `return`, `for`, `if` or an assignment)";
            // A function body that ends in a bare expression usually
            // means a missing `return`.
            let start = self.pos;
            if let Ok(e) = self.expr() {
                let msg = match &e.kind {
                    _ if self.is("}") || self.is(";") => {
                        let last = self.is("}") || self.peek_at(1) == &Tok::Punct("}");
                        let e = crate::print::expr(&e);
                        Some(match last {
                            true => format!(
                                "expected a statement, found `{e}`, write `return {e};` to return it"
                            ),
                            false => format!(
                                "expected a statement, found `{e}`, write `let y = {e};` to use \
                                 its value or leave it out"
                            ),
                        })
                    }
                    ExprKind::Index(x, _) if self.is("=") => {
                        let x = crate::print::expr(x);
                        Some(format!(
                            "cannot assign to a part of `{x}`, write `{x} = ...` for all of it"
                        ))
                    }
                    ExprKind::Field(..) if self.is("=") => {
                        Some("cannot assign to a field, only the optimizer changes params".into())
                    }
                    _ => None,
                };
                if let Some(msg) = msg {
                    return Err(Diagnostic::new(self.toks[start].span.to(self.last()), msg));
                }
            }
            self.pos = start;
            return self.unexpected(want);
        };
        Ok(Stmt {
            kind,
            span: lo.to(self.last()),
        })
    }

    /// An `if` statement after its `if`.
    fn if_rest(&mut self) -> Result<StmtKind, Diagnostic> {
        let cond = self.expr()?;
        if self.is("=") {
            let at = self.bump().span;
            let rhs = self.expr()?;
            let (c, r) = (crate::print::expr(&cond), crate::print::expr(&rhs));
            let msg = format!("write `==` to compare, as in `if {c} == {r} {{`");
            return Err(Diagnostic::new(at, msg));
        }
        let not = self.is_kw("not") && matches!(self.peek_at(1), Tok::Ident(w) if w == "in");
        if not {
            self.bump();
        }
        if self.is_kw("in") {
            let at = self.bump().span;
            let c = crate::print::expr(&cond);
            let items = match self.peek() {
                Tok::Punct("[") => self.list("[", "]", Self::expr)?,
                Tok::Punct("(") => self.list("(", ")", Self::expr)?,
                _ => Vec::new(),
            };
            let (is, join) = if not { ("!=", " and ") } else { ("==", " or ") };
            let write = (items.iter())
                .map(|e| format!("{c} {is} {}", crate::print::expr(e)))
                .collect::<Vec<_>>()
                .join(join);
            let msg = match items.is_empty() {
                true => format!(
                    "there is no `in` in a condition, compare with `{is}` and join the \
                     comparisons with `{}`",
                    join.trim()
                ),
                false => format!("there is no `in` in a condition, write `{write}`"),
            };
            return Err(Diagnostic::new(at, msg));
        }
        if self.is_kw("is") {
            let at = self.bump().span;
            let is = if self.eat_kw("not") { "!=" } else { "==" };
            let c = crate::print::expr(&cond);
            let msg = match self.additive() {
                Ok(r) if self.is("{") => {
                    format!(
                        "there is no `is`, write `{c} {is} {}`",
                        crate::print::expr(&r)
                    )
                }
                _ => "there is no `is`, compare with `==`, or `!=` for `is not`".to_string(),
            };
            return Err(Diagnostic::new(at, msg));
        }
        if self.no_brace() {
            let msg = "an `if` takes its statements in braces, as in `if l % 2 == 0 { ... }`";
            return Err(Diagnostic::new(self.span(), msg));
        }
        let then = self.block()?;
        // `else = ...;` assigns a variable named `else`.
        let otherwise = if self.is_kw("else") && !matches!(self.peek_at(1), Tok::Punct("=")) {
            let lo = self.bump().span;
            if self.is_kw("if") {
                let at = self.bump().span;
                // A chain of `else if` nests as deep as blocks do.
                if self.bounded && self.blocks == BOUNDED_BLOCKS {
                    return Err(Diagnostic::new(at, "too many `else if` in a row"));
                }
                self.blocks += 1;
                let kind = self.nested(Parser::if_rest)?;
                self.blocks -= 1;
                let span = at.to(self.last());
                Some(Block {
                    stmts: vec![Stmt { kind, span }],
                    span: lo.to(span),
                })
            } else if self.no_brace() {
                let msg = "an `else` takes its statements in braces, as in `else { ... }`";
                return Err(Diagnostic::new(self.span(), msg));
            } else {
                Some(self.block()?)
            }
        } else {
            None
        };
        Ok(StmtKind::If {
            cond,
            then,
            otherwise,
        })
    }

    /// Whether a `:` or a statement stands where a block has its `{`.
    fn no_brace(&self) -> bool {
        let op = matches!(self.peek_at(1), Tok::Punct("+" | "-" | "*" | "/" | "%"));
        let assigns = self.peek_at(1 + op as usize) == &Tok::Punct("=");
        self.is(":")
            || matches!(self.peek(), Tok::Ident(_)) && assigns
            || (["let", "var", "return", "for", "if"].iter()).any(|w| self.is_kw(w))
    }

    /// Whether an `if` that a value would follow starts here, as in
    /// `let k = if l == 0 { 2.0 } else { 1.0 };`. A value named `if` is
    /// followed by an operator or the end of the statement.
    fn is_value_if(&self) -> bool {
        self.is_kw("if")
            && match self.peek_at(1) {
                // `if as f32` and `if and c` read a value named `if`.
                Tok::Ident(w) => !matches!(w.as_str(), "as" | "and" | "or"),
                Tok::Int(_) | Tok::Float(_) => true,
                // `if(x)` calls the `fn if` of a program that has one.
                Tok::Punct("(") => !self.declares("if"),
                _ => false,
            }
    }

    /// The error for `name = if c { a } else { b };`, or with `after` for
    /// `name = a if c else b;` of Python, with `let` or `var` before it when
    /// `declares`: an `if` is a statement.
    fn if_value(&mut self, name: &str, after: Option<&Expr>, declares: bool) -> Diagnostic {
        let at = self.bump().span;
        let braced = |p: &mut Self| -> Result<_, Diagnostic> {
            p.expect("{")?;
            let e = p.expr()?;
            p.expect("}")?;
            Ok(e)
        };
        let part = |p: &mut Self| -> Result<_, Diagnostic> {
            let cond = p.expr()?;
            let a = match after {
                Some(a) => a.clone(),
                None => braced(p)?,
            };
            let b = match p.eat_kw("else") {
                true if after.is_some() => Some(p.expr()?),
                true => Some(braced(p)?),
                false => None,
            };
            Ok(assign_in_if(name, &cond, &a, b.as_ref(), declares))
        };
        let is = match after {
            Some(_) => "is a statement",
            None => "does not give a value",
        };
        let msg = match part(self) {
            Ok(write) => format!("an `if` {is}, write {write}"),
            Err(_) => format!(
                "an `if` {is}, declare `var {name} = ...;` before it and assign `{name} = ...;` \
                 in its blocks"
            ),
        };
        Diagnostic::new(at, msg)
    }

    /// The error for a statement that other languages have and frugl has not.
    fn foreign_stmt(&self) -> Option<Diagnostic> {
        let Tok::Ident(word) = self.peek() else {
            return None;
        };
        let next = self.peek_at(1);
        let msg = match word.as_str() {
            "state" => return Some(self.late_state()),
            "elif" => "write `else if`",
            "else" => "an `else` comes right after the `}` of its `if`",
            "while" | "loop" => "there is no `while`, repeat with `for i in 0..N { ... }`",
            "break" | "continue" => {
                "a loop runs all its turns, write `if l < 3 { ... }` around what only some of them do"
            }
            "print" => {
                "there is no `print`, to check a shape write it down, as in `let y: f32[B, C] = x;`"
            }
            "assert" => "to check a shape write it down, as in `let y: f32[B, C] = x;`",
            "pass" => "there is no `pass`, a block may be empty",
            "with" | "try" | "raise" | "global" | "del" => {
                return Some(Diagnostic::new(
                    self.span(),
                    format!("there is no `{word}`, leave it out"),
                ));
            }
            "import" | "from" => NO_IMPORT,
            "const" => "a `const` goes outside of the function, write `let` here",
            "fn" | "def" => "a function goes outside of the braces of another one",
            "loss" | "optimizer" if next == &Tok::Punct(".") => {
                "frugl takes the gradients and the optimizer's step itself, leave this out"
            }
            _ => match (next, self.peek_at(2)) {
                // `x - -y` is a value.
                (Tok::Punct(a @ ("+" | "-")), Tok::Punct(b))
                    if a == b
                        && (self.line_ends_at(3)
                            || matches!(self.peek_at(3), Tok::Punct(";" | "}"))) =>
                {
                    let msg = format!("`{a}{a}` is not supported, write `{word} = {word} {a} 1;`");
                    return Some(Diagnostic::new(self.span(), msg));
                }
                // Two names in a row start with a word of the language.
                (Tok::Ident(name), _)
                    if !self.line_ends_at(1)
                        && !matches!(name.as_str(), "as" | "and" | "or" | "if") =>
                {
                    let near = nearest(word, ["let", "var", "return", "for", "if"])?;
                    let msg = format!("`{word}` starts nothing, did you mean `{near} {name}`?");
                    return Some(Diagnostic::new(self.span(), msg));
                }
                _ => return None,
            },
        };
        Some(Diagnostic::new(self.span(), msg))
    }

    /// `a or b`. `and`, `or` and `not` are words of the grammar only where
    /// a name cannot stand, so a program may still name a value `or`.
    fn expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut e = self.conjunction()?;
        while self.eat_kw("or") {
            e = binary(BinOp::Or, e, self.conjunction()?);
        }
        Ok(e)
    }

    fn conjunction(&mut self) -> Result<Expr, Diagnostic> {
        let mut e = self.negation()?;
        while self.eat_kw("and") {
            e = binary(BinOp::And, e, self.negation()?);
        }
        Ok(e)
    }

    /// `not c`, where a name, a number or `(` follows the `not`.
    fn negation(&mut self) -> Result<Expr, Diagnostic> {
        let operand = match self.peek_at(1) {
            // `not as f32` and `not and c` read a value named `not`.
            Tok::Ident(w) => !matches!(w.as_str(), "as" | "and" | "or" | "for" | "with" | "on"),
            Tok::Int(_) | Tok::Float(_) => true,
            // `not(c)` calls the `fn not` of a program that has one.
            Tok::Punct("(") => !self.declares_not(),
            _ => false,
        };
        if !(self.is_kw("not") && operand) {
            return self.compared();
        }
        self.part()?;
        let lo = self.bump().span;
        let e = self.nested(Parser::negation)?;
        Ok(Expr {
            span: lo.to(e.span),
            kind: ExprKind::Not(Box::new(e)),
        })
    }

    /// Whether the program has a `fn` named `name`.
    fn declares(&self, name: &str) -> bool {
        let word = |t: &Token, w: &str| matches!(&t.tok, Tok::Ident(x) if x == w);
        (self.toks.windows(2)).any(|t| word(&t[0], "fn") && word(&t[1], name))
    }

    /// As [`Parser::declares`] for `not`. Each `not` asks, so it looks once.
    fn declares_not(&mut self) -> bool {
        let known = self.declares_not.unwrap_or_else(|| self.declares("not"));
        *self.declares_not.insert(known)
    }

    fn compared(&mut self) -> Result<Expr, Diagnostic> {
        let lhs = self.additive()?;
        let Some(op) = self.comparison() else {
            return Ok(lhs);
        };
        self.bump();
        let rhs = self.additive()?;
        if let Some(op2) = self.comparison() {
            let at = self.span();
            self.bump();
            let rhs2 = self.additive()?;
            let (a, b) = (
                crate::print::expr(&binary(op, lhs, rhs.clone())),
                crate::print::expr(&binary(op2, rhs, rhs2)),
            );
            return Err(Diagnostic::new(
                at,
                format!("comparisons cannot be chained, write `{a} and {b}`"),
            ));
        }
        Ok(binary(op, lhs, rhs))
    }

    /// Which of `ops` comes next.
    fn one_of(&self, ops: &[BinOp]) -> Option<BinOp> {
        ops.iter().copied().find(|op| self.is(op.symbol()))
    }

    fn comparison(&self) -> Option<BinOp> {
        use BinOp::*;
        self.one_of(&[Eq, Ne, Lt, Le, Gt, Ge])
    }

    fn additive(&mut self) -> Result<Expr, Diagnostic> {
        let mut e = self.multiplicative()?;
        while let Some(op) = self.one_of(&[BinOp::Add, BinOp::Sub]) {
            self.bump();
            e = binary(op, e, self.multiplicative()?);
        }
        Ok(e)
    }

    fn multiplicative(&mut self) -> Result<Expr, Diagnostic> {
        use BinOp::*;
        let mut e = self.cast()?;
        while let Some(op) = self.one_of(&[Mul, Div, Rem, MatMul]) {
            self.bump();
            e = binary(op, e, self.cast()?);
        }
        Ok(e)
    }

    fn cast(&mut self) -> Result<Expr, Diagnostic> {
        let mut e = self.unary()?;
        while self.eat_kw("as") {
            self.part()?;
            let id = self.ident()?;
            let Some(d) = dtype(&id.name) else {
                return Err(unknown_dtype(&id));
            };
            e = Expr {
                span: e.span.to(id.span),
                kind: ExprKind::Cast(Box::new(e), d),
            };
        }
        Ok(e)
    }

    /// Counts a part of a statement.
    fn part(&mut self) -> Result<(), Diagnostic> {
        self.parts += 1;
        let most = if self.bounded {
            BOUNDED_PARTS
        } else {
            MAX_PARTS
        };
        match self.parts > most {
            true => Err(Diagnostic::new(
                self.span(),
                "this is too long, split it into shorter lines with `let`",
            )),
            false => Ok(()),
        }
    }

    /// Reads what is one level further in.
    fn nested<T>(
        &mut self,
        read: impl FnOnce(&mut Self) -> Result<T, Diagnostic>,
    ) -> Result<T, Diagnostic> {
        // The limits of a bounded parser are lower.
        if self.nest == MAX_NEST && !self.bounded {
            return Err(Diagnostic::new(
                self.span(),
                format!(
                    "this is more than {MAX_NEST} levels deep, give the inner part a name \
                     with `let` or `const`"
                ),
            ));
        }
        self.nest += 1;
        let r = read(self);
        self.nest -= 1;
        r
    }

    fn unary(&mut self) -> Result<Expr, Diagnostic> {
        self.part()?;
        self.nested(Parser::power)
    }

    fn power(&mut self) -> Result<Expr, Diagnostic> {
        if self.is("-") {
            let lo = self.bump().span;
            self.glued.insert(self.pos);
            let e = self.unary()?;
            return Ok(Expr {
                span: lo.to(e.span),
                kind: ExprKind::Neg(Box::new(e)),
            });
        }
        let base = self.postfix()?;
        if self.eat("**") {
            let exp = self.unary()?;
            return Ok(binary(BinOp::Pow, base, exp));
        }
        Ok(base)
    }

    fn postfix(&mut self) -> Result<Expr, Diagnostic> {
        let mut e = self.primary()?;
        loop {
            self.part()?;
            if self.is("(") {
                let ExprKind::Name(name) = &e.kind else {
                    // `nn.Linear(4, 4)(x)`, a layer of PyTorch.
                    if let ExprKind::Method(_, f, _) | ExprKind::Call(f, _) = &e.kind
                        && f.name.starts_with(|c: char| c.is_ascii_uppercase())
                    {
                        let known = std::iter::empty();
                        return Err(crate::check::unknown_fn(f, e.span, &[], known));
                    }
                    return Err(Diagnostic::new(
                        self.span(),
                        "only a function has arguments, write `x * (...)` for a product or \
                         `x[...]` for a part of a tensor",
                    ));
                };
                let callee = Ident {
                    name: name.clone(),
                    span: e.span,
                };
                let args = self.args(&callee.name)?;
                e = Expr {
                    span: e.span.to(self.last()),
                    kind: ExprKind::Call(callee, args),
                };
            } else if self.eat(".") {
                // Half a line, such as `let y = x.`, ends before the next one. A
                // column may have the name of a word, as in `batch.state`.
                let next = self.span().lo == self.last().hi;
                if !next && matches!(self.peek(), Tok::Ident(w) if RESERVED.contains(&w.as_str())) {
                    return self.error("a name");
                }
                let name = self.ident()?;
                if self.is("(") {
                    let args = self.args(&name.name)?;
                    e = Expr {
                        span: e.span.to(self.last()),
                        kind: ExprKind::Method(Box::new(e), name, args),
                    };
                } else {
                    e = Expr {
                        span: e.span.to(name.span),
                        kind: ExprKind::Field(Box::new(e), name),
                    };
                }
            } else if self.is("[") {
                if matches!(self.peek_at(1), Tok::Punct("..")) {
                    return Err(self.no_ellipsis(&e));
                }
                let items = self.list("[", "]", |p| p.index_item())?;
                e = Expr {
                    span: e.span.to(self.last()),
                    kind: ExprKind::Index(Box::new(e), items),
                };
            } else {
                return Ok(e);
            }
        }
    }

    /// The error for `x[..., a:b]`, at the `[`.
    fn no_ellipsis(&mut self, x: &Expr) -> Diagnostic {
        self.bump();
        let at = self.bump().span;
        self.eat(".");
        let msg = "there is no `...` in an index, write";
        // `x[..., 0]` and `x[..., 0:n]` index the last axis.
        let last = match self.eat(",") {
            true => self.index_item().ok().filter(|_| self.is("]")),
            false => None,
        };
        let Some(last) = last else {
            return Diagnostic::new(at, format!("{msg} `:` for each axis to keep whole"));
        };
        let index = |axes: usize| {
            let mut items = vec![IndexItem::Range(None, None); axes - 1];
            items.push(last.clone());
            crate::print::expr(&Expr {
                span: at,
                kind: ExprKind::Index(Box::new(x.clone()), items),
            })
        };
        let msg = format!("{msg} `{}` for 3 axes or `{}` for 4", index(3), index(4));
        Diagnostic::new(at, msg)
    }

    fn index_item(&mut self) -> Result<IndexItem, Diagnostic> {
        if self.is("..") {
            let msg = "there is no `...` in an index, write `:` for each axis to keep whole";
            return Err(Diagnostic::new(self.span(), msg));
        }
        let lo = match self.is(":") {
            true => None,
            false => Some(self.expr()?),
        };
        if !self.eat(":") {
            return Ok(IndexItem::Expr(lo.expect("no `:` comes next")));
        }
        let hi = if self.is(",") || self.is("]") {
            None
        } else {
            Some(self.expr()?)
        };
        if self.is(":") {
            let msg = "a slice has no step, write `a:b`";
            return Err(Diagnostic::new(self.span(), msg));
        }
        Ok(IndexItem::Range(lo, hi))
    }

    /// The arguments of a call of `callee`.
    fn args(&mut self, callee: &str) -> Result<Vec<Arg>, Diagnostic> {
        let outer = self.callee.replace(callee.into());
        let args = self.list("(", ")", |p| {
            let name =
                if matches!(p.peek(), Tok::Ident(_)) && matches!(p.peek_at(1), Tok::Punct("=")) {
                    let id = p.ident()?;
                    p.bump();
                    Some(id)
                } else {
                    None
                };
            let start = p.pos;
            let value = p.expr().map_err(|d| match &name {
                Some(n) if n.name == "betas" => p.betas(n, start).unwrap_or(d),
                _ => d,
            })?;
            if let ExprKind::Name(n) = &value.kind
                && name.is_none()
                && p.is(":")
            {
                let msg = format!("an argument takes `=`, write `{n} = ...`");
                return Err(Diagnostic::new(p.span(), msg));
            }
            Ok(Arg { name, value })
        });
        self.callee = outer;
        args
    }

    /// The error for `cat([a, b], dim = 1)`, at the bracket of the list.
    fn no_list(&mut self, span: Span) -> Option<Diagnostic> {
        // The start of `cat(` or `torch.cat(`, if the list comes right after.
        let first = matches!(self.toks[self.pos - 1].tok, Tok::Punct("("));
        let mut start = self.pos.saturating_sub(2);
        while start >= 2 && matches!(self.toks[start - 1].tok, Tok::Punct(".")) {
            start -= 2;
        }
        let start = self.toks[start].span;
        let close = match self.bump().tok {
            Tok::Punct("[") => "]",
            _ => ")",
        };
        let mut parts = Vec::new();
        while !self.eat(close) {
            parts.push(self.expr().ok()?);
            if !self.eat(",") && !self.is(close) {
                return None;
            }
        }
        // Without an axis PyTorch joins along the first one.
        let mut axis = Expr {
            span: self.span(),
            kind: ExprKind::Int(0),
        };
        if self.eat(",") {
            if matches!(self.peek_at(1), Tok::Punct("=")) {
                self.bump();
                self.bump();
            }
            axis = self.expr().ok()?;
        }
        if parts.len() < 2 || !self.is(")") {
            return None;
        }
        let write = match self.callee.as_deref() {
            Some("stack") => crate::idiom::stack(parts.iter().map(crate::print::expr), &axis),
            _ => crate::idiom::concat(parts.iter().map(crate::print::expr), &axis),
        };
        let msg = format!("there are no lists, write `{write}`");
        let d = Diagnostic::new(span, msg);
        Some(match first {
            true => d.with_fix(start.to(self.span()), write),
            false => d,
        })
    }

    /// The span and the values of the tuple or list that starts at `span`.
    fn values(&mut self, span: Span) -> Option<(Span, String)> {
        let at = self.pos;
        while self.span().lo > span.lo {
            self.pos -= 1;
        }
        // Only a tuple that is a whole argument by place, as in `f(x, (a, b))`.
        let alone = |t: &Tok| matches!(t, Tok::Punct("(" | ","));
        let first = self.pos > 0 && alone(&self.toks[self.pos - 1].tok);
        let close = match self.bump().tok {
            Tok::Punct("[") => "]",
            _ => ")",
        };
        let mut parts = Vec::new();
        while !self.is(close) {
            let Ok(e) = self.expr() else { break };
            parts.push(crate::print::expr(&e));
            if !self.eat(",") {
                break;
            }
        }
        let last = matches!(self.peek_at(1), Tok::Punct(")" | ","));
        let found =
            (first && last && self.is(close)).then(|| (span.to(self.span()), parts.join(", ")));
        self.pos = at;
        found
    }

    /// The error for `betas = (0.9, 0.95)`, as PyTorch has it. The value at
    /// token `start` is no expression.
    fn betas(&mut self, name: &Ident, start: usize) -> Option<Diagnostic> {
        self.pos = start;
        if !self.eat("(") {
            return None;
        }
        let b1 = self.expr().ok()?.span;
        if !self.eat(",") {
            return None;
        }
        let b2 = self.expr().ok()?.span;
        let msg = format!(
            "an argument is one value and not a pair, `AdamW` takes `b1 = {}, b2 = {}`",
            self.text(b1),
            self.text(b2)
        );
        Some(Diagnostic::new(name.span, msg))
    }

    /// The error for a tuple or a list, which starts at `span`.
    fn no_tuples(&mut self, span: Span) -> Diagnostic {
        if matches!(
            self.callee.as_deref(),
            Some("concat" | "cat" | "concatenate" | "stack")
        ) {
            while self.span().lo > span.lo {
                self.pos -= 1;
            }
            if let Some(d) = self.no_list(span) {
                return d;
            }
        }
        let msg = match self.callee.as_deref() {
            Some("sum" | "mean") => {
                "there are no tuples, write the axes without the inner brackets"
            }
            Some("max" | "min") => "there are no tuples, reduce one axis as `axis = n`",
            Some(
                "reshape" | "permute" | "view" | "concat" | "cat" | "stack" | "ones" | "zeros"
                | "tokens" | "lines",
            ) => "there are no tuples, write the values without the inner brackets",
            _ => "there are no tuples or lists, give each value a name with `let`",
        };
        let d = Diagnostic::new(span, msg);
        let sizes = matches!(
            self.callee.as_deref(),
            Some("sum" | "mean" | "reshape" | "permute" | "view" | "ones" | "zeros")
        );
        match self.values(span).filter(|_| sizes) {
            Some((all, text)) => d.with_fix(all, text),
            None => d,
        }
    }

    fn primary(&mut self) -> Result<Expr, Diagnostic> {
        let span = self.span();
        let kind = match self.peek().clone() {
            Tok::Int(v) => ExprKind::Int(v),
            Tok::Float(v) => ExprKind::Float(v),
            Tok::Str(s) => ExprKind::Str(s),
            Tok::Ident(s) if !RESERVED.contains(&s.as_str()) || s == "model" => ExprKind::Name(s),
            Tok::Punct("(") => {
                self.bump();
                let mut e = self.expr()?;
                if self.is(",") {
                    return Err(self.no_tuples(span));
                }
                if self.is_kw("if") {
                    return Err(self.if_value("out", Some(&e), true));
                }
                self.close(span, ")")?;
                e.span = span.to(self.last());
                return Ok(e);
            }
            Tok::Punct("[") => return Err(self.no_tuples(span)),
            _ => {
                // `0.1%`, as people write it.
                if self.pos > 1
                    && self.toks[self.pos - 1].tok == Tok::Punct("%")
                    && let n = &self.toks[self.pos - 2]
                    && matches!(n.tok, Tok::Int(_) | Tok::Float(_))
                {
                    let msg = format!(
                        "`%` is the rest of a division, write `{} / 100.0` for a percentage",
                        self.text(n.span)
                    );
                    return Err(Diagnostic::new(n.span.to(self.last()), msg));
                }
                return self.error("an expression");
            }
        };
        self.bump();
        Ok(Expr { kind, span })
    }
}

/// The `eval` clause that people mean by the `words` after `eval`.
fn eval_words(words: Vec<&Token>) -> String {
    const WORDS: [&str; 6] = ["every", "on", "batches", "batch", "steps", "for"];
    // A number or the name of a constant.
    let value = |t: &Token| match &t.tok {
        Tok::Int(v) => Some(v.to_string()),
        Tok::Ident(w) if !WORDS.contains(&w.as_str()) => Some(w.clone()),
        _ => None,
    };
    let after = |words_before: &[&str]| {
        let at = (words.iter())
            .position(|t| matches!(&t.tok, Tok::Ident(w) if words_before.contains(&w.as_str())))?;
        words.get(at + 1).copied()
    };
    let first = words.first().filter(|t| matches!(t.tok, Tok::Int(_)));
    let every = after(&["every"]).or(first.copied()).and_then(value);
    let batches = after(&["batches", "batch"]).and_then(value);
    // `eval val every 50` and `eval every 50 on val` name the data. A name
    // before a bracket is a function.
    let named = words.iter().enumerate().find_map(|(i, t)| match &t.tok {
        Tok::Ident(w)
            if !WORDS.contains(&w.as_str())
                && !matches!(words.get(i + 1).map(|t| &t.tok), Some(Tok::Punct(_)))
                && !matches!(i.checked_sub(1).map(|i| &words[i].tok),
                    Some(Tok::Ident(b)) if matches!(b.as_str(), "every" | "batches" | "batch")) =>
        {
            Some(w.clone())
        }
        _ => None,
    });
    let on = after(&["on"]).and_then(value).or(named);
    format!(
        "eval every {} on {} batches {};",
        every.as_deref().unwrap_or("100"),
        on.as_deref().unwrap_or("val"),
        batches.as_deref().unwrap_or("4"),
    )
}

/// A whole clause of the kind `word`.
pub(crate) fn example(word: &str) -> Option<&'static str> {
    Some(match word {
        "model" => "model GPT;",
        "data" => "data train = tokens(\"file\", B, T);",
        "batch" => "batch x: f32[B, 8], y: f32[B];",
        "loss" => "loss mean(cross_entropy(forward(model, batch.idx), batch.tgt));",
        "optimizer" => "optimizer AdamW(lr = 1e-3);",
        "freeze" => "freeze wte, ln*;",
        "clip_grad_norm" => "clip_grad_norm 1.0;",
        "accumulate" => "accumulate 4;",
        "draft" => "draft 16;",
        "steps" => "steps 1000;",
        "eval" => "eval every 100 on val batches 4;",
        "budget" => "budget 64 MiB;",
        "allow" => "allow store bf16 for activations;",
        "store" => "store q4 for frozen;",
        "reward" => "reward \"python3 score.py\";",
        "sample" => "sample group 8, tokens 200, temperature 1.0;",
        "state" => "state teacher = model;",
        "let" => "let logits = forward(model, batch.x);",
        "log" => "log kl, entropy;",
        "update" => "update teacher = 0.99 * teacher + 0.01 * model;",
        "step" => "step critic { loss ...; optimizer AdamW(lr = 1e-4) for critic_*; }",
        _ => return None,
    })
}

/// The error for `word`, which starts no clause of a `train` block.
fn unknown_clause(word: &str, span: Span) -> Diagnostic {
    let clause = match word {
        "iterations" | "iters" | "max_steps" | "max_iters" | "num_steps" | "total_steps"
        | "train_steps" => "steps",
        "clip" | "grad_clip" | "clip_grad" | "gradient_clip" | "max_norm" | "max_grad_norm" => {
            "clip_grad_norm"
        }
        "memory" | "max_memory" | "vram" | "memory_limit" => "budget",
        "gradient_accumulation_steps" | "grad_accum" | "accum" | "accumulation" => "accumulate",
        "eval_every" | "eval_interval" | "eval_steps" | "evaluate" | "validate" => "eval",
        "precision" | "dtype" | "autocast" | "amp" => "allow",
        "quantize" | "quantization" => "store",
        "dataset" | "train_data" | "dataloader" => "data",
        "frozen" => "freeze",
        "buffer" | "register_buffer" | "queue" | "ema" | "ema_decay" | "teacher" | "target" => {
            "state"
        }
        "metric" | "metrics" | "print" | "wandb" => "log",
        "phase" | "substep" | "critic" | "discriminator" | "generator" => "step",
        _ => "",
    };
    let msg = match word {
        "epochs" | "epoch" | "num_epochs" => {
            let msg = format!("there is no train clause `{word}`, did you mean `steps`?");
            return Diagnostic::new(span, msg).with_note(None, "`steps 1000;` reads 1000 batches");
        }
        _ if !clause.is_empty() => format!("write `{}`", example(clause).unwrap()),
        "lr" | "learning_rate" => "the optimizer takes it, as in `optimizer AdamW(lr = 1e-3);`".into(),
        "wd" | "weight_decay" => {
            "the optimizer takes it, as in `optimizer AdamW(lr = 1e-3, wd = 0.1);`".into()
        }
        "betas" => "`AdamW` takes them, as in `optimizer AdamW(lr = 1e-3, b1 = 0.9, b2 = 0.95);`".into(),
        "eps" => "the optimizer takes it, as in `optimizer AdamW(lr = 1e-3, eps = 1e-8);`".into(),
        "momentum" => "it is `b1` of `AdamW`, as in `optimizer AdamW(lr = 1e-3, b1 = 0.9);`".into(),
        "warmup" | "warmup_steps" | "scheduler" | "schedule" | "lr_scheduler" => {
            "a schedule goes in the `step` of an optimizer, which gets the step number `t`".into()
        }
        "batch_size" | "seq_len" | "block_size" | "context_length" | "sequence_length" => {
            "`B` and `T` of the data give it, as in `data train = tokens(\"file\", B, T);`".into()
        }
        "val" | "valid" | "validation" | "test" => {
            "add it to the data, as in `data train = tokens(\"a\", B, T), val = tokens(\"b\", B, T);`"
                .into()
        }
        "device" => "`--backend` picks where the program runs".into(),
        "seed" => "`frugl train --seed N` sets it".into(),
        "save" | "checkpoint" | "output" | "out_dir" => {
            "`frugl train --save FILE` keeps what the model learns".into()
        }
        "lora" => "a LoRA is params of the model, `freeze` keeps the other ones as they are".into(),
        _ => match nearest(word, CLAUSES) {
            Some(near) => format!("did you mean `{near}`?"),
            None => {
                let names = CLAUSES.map(|c| format!("`{c}`"));
                let (last, rest) = names.split_last().unwrap();
                let msg = format!(
                    "expected a train clause ({} or {last}), found `{word}`",
                    rest.join(", ")
                );
                return Diagnostic::new(span, msg);
            }
        },
    };
    Diagnostic::new(span, format!("there is no train clause `{word}`, {msg}"))
}

fn binary(op: BinOp, l: Expr, r: Expr) -> Expr {
    Expr {
        span: l.span.to(r.span),
        kind: ExprKind::Binary(op, Box::new(l), Box::new(r)),
    }
}

/// The dtype named `name`. Quantized dtypes are not part of the language:
/// only `frugl sample` stores weights in them.
fn dtype(name: &str) -> Option<DType> {
    DType::from_name(name).filter(|d| !d.is_quantized())
}

fn unknown_dtype(id: &Ident) -> Diagnostic {
    let names: Vec<&str> = (DType::ALL.iter())
        .filter(|d| !d.is_quantized())
        .map(|d| d.name())
        .collect();
    if let Some(d) = crate::check::dtype_for(&id.name) {
        let msg = format!("unknown dtype `{}`, write `{d}`", id.name);
        return Diagnostic::new(id.span, msg);
    }
    let (last, rest) = names.split_last().unwrap();
    Diagnostic::new(
        id.span,
        format!(
            "unknown dtype `{}`, use {} or {last}",
            id.name,
            rest.join(", ")
        ),
    )
}
