//! Splits a template into its text and the tokens of its tags.

use super::text::is_space;
use super::value::{Fail, Res};

#[derive(Clone, PartialEq, Debug)]
pub enum Tok {
    /// Text outside of tags.
    Text(String),
    /// `{{` and `}}`.
    Print,
    PrintEnd,
    /// `{%` and `%}`.
    Tag,
    TagEnd,
    Name(String),
    Str(String),
    Int(i128),
    Float(f64),
    Op(&'static str),
    End,
}

/// Longer operators come before those they start with.
const OPS: [&str; 26] = [
    "//", "**", "==", "!=", ">=", "<=", "+", "-", "/", "*", "%", "~", "[", "]", "(", ")", "{", "}",
    ">", "<", "=", ".", ":", "|", ",", ";",
];

struct Lexer<'a> {
    src: &'a str,
    at: usize,
    line: usize,
    out: Vec<(usize, Tok)>,
}

/// The tokens of `src` with their lines. The last one is `Tok::End`.
pub fn tokens(src: &str) -> Res<Vec<(usize, Tok)>> {
    let mut src = src.replace("\r\n", "\n").replace('\r', "\n");
    if src.ends_with('\n') {
        src.pop();
    }
    let mut lexer = Lexer {
        src: &src,
        at: 0,
        line: 1,
        out: Vec::new(),
    };
    lexer.template().map_err(|e| e.at(lexer.line))?;
    lexer.push(Tok::End);
    Ok(lexer.out)
}

impl<'a> Lexer<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.at..]
    }

    fn push(&mut self, tok: Tok) {
        self.out.push((self.line, tok));
    }

    /// Moves over the next `n` bytes and returns them.
    fn skip(&mut self, n: usize) -> &'a str {
        let s = &self.rest()[..n];
        self.at += n;
        self.line += s.matches('\n').count();
        s
    }

    fn eat(&mut self, s: &str) -> bool {
        let yes = self.rest().starts_with(s);
        if yes {
            self.skip(s.len());
        }
        yes
    }

    fn space(&mut self) {
        let rest = self.rest();
        self.skip(rest.len() - rest.trim_start_matches(is_space).len());
    }

    fn template(&mut self) -> Res<()> {
        // Whether the text here starts a line, which holds after a tag that
        // took the line break behind it.
        let mut fresh = true;
        loop {
            let rest = self.rest();
            let starts = |i: &usize| matches!(rest.as_bytes().get(i + 1), Some(b'{' | b'%' | b'#'));
            let next = rest.match_indices('{').map(|m| m.0).find(starts);
            let Some(n) = next else {
                self.text(rest);
                self.skip(rest.len());
                return Ok(());
            };
            let kind = rest.as_bytes()[n + 1];
            let sign = rest.as_bytes().get(n + 2).copied();
            self.trimmed(&rest[..n], sign, kind != b'{', fresh);
            self.skip(n + 2);
            if let Some(b'-' | b'+') = sign {
                self.skip(1);
            }
            match kind {
                b'#' => self.comment()?,
                b'%' if self.raw_tag("raw", false) => self.raw()?,
                b'%' => {
                    self.push(Tok::Tag);
                    self.inside("%}", Tok::TagEnd)?;
                }
                _ => {
                    self.push(Tok::Print);
                    self.inside("}}", Tok::PrintEnd)?;
                }
            }
            fresh = self.src[..self.at].ends_with('\n');
        }
    }

    fn text(&mut self, s: &str) {
        if !s.is_empty() {
            self.push(Tok::Text(s.into()));
        }
    }

    /// Adds the text before a tag with the sign `sign`. A tag that is not a
    /// `{{` takes the spaces before it if it is the first of its line.
    fn trimmed(&mut self, s: &str, sign: Option<u8>, block: bool, fresh: bool) {
        let s = match sign {
            Some(b'-') => s.trim_end_matches(is_space),
            Some(b'+') => s,
            _ => {
                let line = s.rfind('\n').map_or(0, |i| i + 1);
                let first = line > 0 || fresh;
                if block && first && s[line..].chars().all(is_space) {
                    &s[..line]
                } else {
                    s
                }
            }
        };
        self.text(s);
    }

    /// Reads the end `end` of a tag, with its sign, if it is next.
    fn close(&mut self, end: &str) -> bool {
        let rest = self.rest();
        if rest.strip_prefix('-').is_some_and(|r| r.starts_with(end)) {
            self.skip(1 + end.len());
            self.space();
        } else if end != "}}" && rest.strip_prefix('+').is_some_and(|r| r.starts_with(end)) {
            self.skip(1 + end.len());
        } else if rest.starts_with(end) {
            self.skip(end.len());
            if end != "}}" {
                self.eat("\n");
            }
        } else {
            return false;
        }
        true
    }

    fn comment(&mut self) -> Res<()> {
        let from = self.line;
        while !self.close("#}") {
            let Some(c) = self.rest().chars().next() else {
                return Err(Fail::new("the comment has no end").at(from));
            };
            self.skip(c.len_utf8());
        }
        Ok(())
    }

    /// Reads `raw %}` or `endraw %}` after a `{%`, if it is next.
    fn raw_tag(&mut self, name: &str, trims: bool) -> bool {
        let (at, line) = (self.at, self.line);
        self.space();
        if self.eat(name) {
            self.space();
            // The line break after `{% raw %}` stays.
            if if trims {
                self.close("%}")
            } else if self.eat("-%}") {
                self.space();
                true
            } else {
                self.eat("%}")
            } {
                return true;
            }
        }
        (self.at, self.line) = (at, line);
        false
    }

    fn raw(&mut self) -> Res<()> {
        let from = self.line;
        let fresh = self.src[..self.at].ends_with('\n');
        let start = self.at;
        loop {
            let Some(n) = self.rest().find("{%") else {
                return Err(Fail::new("`raw` has no `endraw`").at(from));
            };
            self.skip(n);
            let body = &self.src[start..self.at];
            self.skip(2);
            let sign = self.rest().bytes().next();
            if let Some(b'-' | b'+') = sign {
                self.skip(1);
            }
            if self.raw_tag("endraw", true) {
                self.trimmed(body, sign, true, fresh);
                return Ok(());
            }
        }
    }

    /// The tokens of a tag up to its end `end`.
    fn inside(&mut self, end: &str, last: Tok) -> Res<()> {
        let from = self.line;
        let mut open = Vec::new();
        loop {
            self.space();
            if open.is_empty() && self.close(end) {
                self.push(last);
                return Ok(());
            }
            let rest = self.rest();
            let Some(c) = rest.chars().next() else {
                return Err(Fail::new(format!("the tag has no `{end}`")).at(from));
            };
            if c.is_ascii_digit() {
                self.number()?;
            } else if c == '"' || c == '\'' {
                self.string(c)?;
            } else if c == '_' || c.is_alphabetic() {
                let word = |c: char| c == '_' || c.is_alphanumeric();
                let n = rest.find(|c| !word(c)).unwrap_or(rest.len());
                let name = self.skip(n).into();
                self.push(Tok::Name(name));
            } else {
                let Some(op) = OPS.into_iter().find(|op| rest.starts_with(op)) else {
                    return Err(Fail::new(format!("unexpected character {c:?}")));
                };
                match op {
                    "(" => open.push(")"),
                    "[" => open.push("]"),
                    "{" => open.push("}"),
                    ")" | "]" | "}" if open.pop() != Some(op) => {
                        return Err(Fail::new(format!("unexpected `{op}`")));
                    }
                    _ => {}
                }
                self.push(Tok::Op(op));
                self.skip(op.len());
            }
        }
    }

    fn number(&mut self) -> Res<()> {
        let rest = self.rest();
        let b = rest.as_bytes();
        // The end of the digits from `i`, with single `_` between them.
        let digits = |mut i: usize, ok: fn(&u8) -> bool| {
            while b.get(i).is_some_and(ok)
                || (b.get(i) == Some(&b'_') && b.get(i + 1).is_some_and(ok))
            {
                i += 1;
            }
            i
        };
        let dec: fn(&u8) -> bool = u8::is_ascii_digit;
        let whole = digits(0, dec);
        let mut n = whole;
        // The parts of `x.0.1` are integers.
        if !self.src[..self.at].ends_with('.') {
            if b.get(n) == Some(&b'.') && b.get(n + 1).is_some_and(dec) {
                n = digits(n + 1, dec);
            }
            if let Some(b'e' | b'E') = b.get(n) {
                let sign = matches!(b.get(n + 1), Some(b'+' | b'-')) as usize;
                if b.get(n + 1 + sign).is_some_and(dec) {
                    n = digits(n + 1 + sign, dec);
                }
            }
        }
        if n > whole {
            let x = self.skip(n).replace('_', "").parse();
            self.push(Tok::Float(x.map_err(|_| Fail::new("bad number"))?));
            return Ok(());
        }
        let (radix, ok): (u32, fn(&u8) -> bool) = match (b[0], b.get(1).unwrap_or(&0) | 0x20) {
            (b'0', b'x') => (16, u8::is_ascii_hexdigit),
            (b'0', b'o') => (8, |b| matches!(b, b'0'..=b'7')),
            (b'0', b'b') => (2, |b| matches!(b, b'0' | b'1')),
            _ => (10, dec),
        };
        let text = if radix == 10 {
            self.skip(whole)
        } else {
            let end = digits(2, ok);
            &self.skip(end)[2..]
        };
        let text = text.replace('_', "");
        if radix == 10 && text.starts_with('0') && text.contains(|c| c != '0') {
            return Err(Fail::new(format!("the number `{text}` starts with 0")));
        }
        let value = i128::from_str_radix(&text, radix);
        self.push(Tok::Int(
            value.map_err(|_| Fail::new("bad number or one that is too large"))?,
        ));
        Ok(())
    }

    fn string(&mut self, quote: char) -> Res<()> {
        let from = self.line;
        self.skip(1);
        let mut out = String::new();
        loop {
            let Some(c) = self.rest().chars().next() else {
                return Err(Fail::new("the string has no end").at(from));
            };
            self.skip(c.len_utf8());
            if c == quote {
                self.out.push((from, Tok::Str(out)));
                return Ok(());
            }
            if c == '\\' {
                self.escape(&mut out)?;
            } else {
                out.push(c);
            }
        }
    }

    /// Reads an escape of Python after its `\`.
    fn escape(&mut self, out: &mut String) -> Res<()> {
        let Some(c) = self.rest().chars().next() else {
            return Ok(());
        };
        let code = |s: &str, radix| {
            let n = u32::from_str_radix(s, radix).ok();
            let n = n.filter(|_| !s.starts_with('+')).and_then(char::from_u32);
            n.ok_or_else(|| Fail::new("bad escape in a string"))
        };
        let hex = match c {
            'x' => 2,
            'u' => 4,
            'U' => 8,
            '0'..='7' => {
                let digits = self.rest().bytes().take(3);
                let n = digits.take_while(|b| matches!(b, b'0'..=b'7')).count();
                let digits = self.skip(n);
                out.push(code(digits, 8)?);
                return Ok(());
            }
            _ => 0,
        };
        self.skip(c.len_utf8());
        if hex > 0 {
            let digits = self.rest().get(..hex).unwrap_or("");
            out.push(code(digits, 16)?);
            self.skip(hex);
            return Ok(());
        }
        if !c.is_ascii() {
            // Jinja2 writes the number of the character here, as in `\xe9`.
            *out += &match c as u32 {
                n @ ..0x100 => format!("\\x{n:02x}"),
                n @ ..0x10000 => format!("\\u{n:04x}"),
                n => format!("\\U{n:08x}"),
            };
            return Ok(());
        }
        let c = match c {
            '\n' => return Ok(()),
            '\\' | '\'' | '"' => c,
            'a' => '\x07',
            'b' => '\x08',
            'f' => '\x0c',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'v' => '\x0b',
            'N' => return Err(Fail::new("the escape \\N is not supported")),
            // Python keeps the `\` of an escape that it does not know.
            c => {
                *out += "\\";
                c
            }
        };
        out.push(c);
        Ok(())
    }
}
