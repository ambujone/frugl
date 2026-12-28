//! The little JSON that safetensors headers, `tokenizer.json` files, chat
//! templates and the requests of `frugl serve` need: a parser for any
//! JSON text, string quoting for writing one and the text that
//! Python's `json.dumps` writes.

/// A JSON value. Numbers keep their text, so that integers of any size
/// read exactly.
#[derive(Clone, PartialEq, Debug)]
pub enum Json {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    /// Members in the order of the text, with no name twice.
    Obj(Vec<(String, Json)>),
}

/// How deeply arrays and objects may nest, which bounds the recursion.
const MAX_DEPTH: usize = 64;

impl Json {
    /// Parses `text`, which must hold one JSON value and nothing else but
    /// whitespace.
    pub fn parse(text: &[u8]) -> Result<Json, String> {
        Json::read(text, false)
    }

    /// As [`Json::parse`], for what a model wrote: of a member that comes
    /// twice the last one counts, as in JavaScript and Python.
    pub(crate) fn parse_reply(text: &[u8]) -> Result<Json, String> {
        Json::read(text, true)
    }

    fn read(text: &[u8], twice: bool) -> Result<Json, String> {
        let mut p = Parser {
            s: text,
            at: 0,
            twice,
        };
        let v = p.value(0)?;
        p.space();
        if p.at != text.len() {
            return Err(p.err("text after the JSON value"));
        }
        Ok(v)
    }

    /// Member `name` of an object. `None` for a missing member and for
    /// `null`, which JSON writers use for a member that is not set.
    pub fn get(&self, name: &str) -> Option<&Json> {
        let Json::Obj(members) = self else {
            return None;
        };
        let v = members.iter().find(|m| m.0 == name).map(|m| &m.1);
        v.filter(|v| **v != Json::Null)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    /// The value as a whole number that fits in a `u64`.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Num(n) if n.bytes().all(|b| b.is_ascii_digit()) => n.parse().ok(),
            _ => None,
        }
    }

    /// The value as the nearest `f64`, for a number.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => n.parse().ok(),
            _ => None,
        }
    }

    /// The text that transformers' `tojson` filter writes for the value in
    /// a chat template: Python's `json.dumps` with `ensure_ascii=False`,
    /// which puts `, ` and `: ` between items, keeps text that is not
    /// ASCII and writes numbers as Python reads and writes them.
    pub fn tojson(&self) -> String {
        let mut out = String::new();
        self.write_python(&mut out);
        out
    }

    fn write_python(&self, out: &mut String) {
        match self {
            Json::Null => *out += "null",
            Json::Bool(b) => *out += if *b { "true" } else { "false" },
            Json::Num(n) => *out += &python_number(n),
            Json::Str(s) => *out += &quote(s),
            Json::Arr(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        *out += ", ";
                    }
                    v.write_python(out);
                }
                out.push(']');
            }
            Json::Obj(members) => {
                out.push('{');
                for (i, (k, v)) in members.iter().enumerate() {
                    if i > 0 {
                        *out += ", ";
                    }
                    *out += &quote(k);
                    *out += ": ";
                    v.write_python(out);
                }
                out.push('}');
            }
        }
    }
}

/// The JSON number `n` as Python's `json` module reads and then writes it.
/// Python reads a number without a fraction or an exponent as an integer
/// and writes it back as it is, but for `-0`. Any other is a float, which
/// it writes with the fewest digits that read back to it and with an
/// exponent when the number is below 1e-4 or at least 1e16.
fn python_number(n: &str) -> String {
    if !n.contains(['.', 'e', 'E']) {
        return match n {
            "-0" => "0".into(),
            n => n.into(),
        };
    }
    // The parser checked the number. One too large for a float reads as
    // infinity, as in Python.
    let x: f64 = n.parse().unwrap();
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if x.is_infinite() {
        return format!("{sign}Infinity");
    }
    // Rust's `{:e}` also writes the fewest digits that read back.
    let e = format!("{:e}", x.abs());
    let (mantissa, exp) = e.split_once('e').unwrap();
    let digits = mantissa.replace('.', "");
    let exp: i32 = exp.parse().unwrap();
    // The value is 0.DIGITS times 10 to the `point`.
    let point = exp + 1;
    let body = if -4 < point && point <= 16 {
        match usize::try_from(point) {
            Err(_) | Ok(0) => format!("0.{}{digits}", "0".repeat(-point as usize)),
            Ok(p) if p >= digits.len() => format!("{digits}{}.0", "0".repeat(p - digits.len())),
            Ok(p) => format!("{}.{}", &digits[..p], &digits[p..]),
        }
    } else {
        let (first, rest) = digits.split_at(1);
        let dot = if rest.is_empty() { "" } else { "." };
        let s = if exp < 0 { '-' } else { '+' };
        format!("{first}{dot}{rest}e{s}{:02}", exp.abs())
    };
    format!("{sign}{body}")
}

/// The first 100 characters of `s`, for an error that names what a client
/// sent. An error with all of it could take many times the memory of the
/// request.
pub fn start_of(s: &str) -> &str {
    s.char_indices().nth(100).map_or(s, |(at, _)| &s[..at])
}

/// `s` as a JSON string, with its quotes, as Python's `json.dumps` writes
/// it with `ensure_ascii=False`.
pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out += "\\\"",
            '\\' => out += "\\\\",
            '\n' => out += "\\n",
            '\r' => out += "\\r",
            '\t' => out += "\\t",
            '\u{8}' => out += "\\b",
            '\u{c}' => out += "\\f",
            c if (c as u32) < 0x20 => out += &format!("\\u{:04x}", c as u32),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Parser<'a> {
    s: &'a [u8],
    at: usize,
    /// Whether the last of the members with one name counts.
    twice: bool,
}

impl Parser<'_> {
    fn err(&self, what: &str) -> String {
        format!("bad JSON at byte {}: {what}", self.at)
    }

    fn space(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.s.get(self.at) {
            self.at += 1;
        }
    }

    fn eat(&mut self, b: u8) -> bool {
        self.space();
        let yes = self.s.get(self.at) == Some(&b);
        self.at += yes as usize;
        yes
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        self.space();
        if depth > MAX_DEPTH {
            return Err(self.err("nested too deeply"));
        }
        let word = |p: &mut Self, w: &str, v: Json| {
            if p.s[p.at..].starts_with(w.as_bytes()) {
                p.at += w.len();
                Ok(v)
            } else {
                Err(p.err("expected a value"))
            }
        };
        match self.s.get(self.at) {
            Some(b'{') => {
                self.at += 1;
                let mut members: Vec<(String, Json)> = Vec::new();
                // A vocabulary has tens of thousands of members.
                let mut names = std::collections::HashSet::new();
                if self.eat(b'}') {
                    return Ok(Json::Obj(members));
                }
                loop {
                    self.space();
                    let name = self.string()?;
                    let known = !names.insert(name.clone());
                    if known && self.twice {
                        members.retain(|m| m.0 != name);
                    } else if known {
                        return Err(self.err(&format!("the name {} is given twice", quote(&name))));
                    }
                    if !self.eat(b':') {
                        return Err(self.err("expected `:`"));
                    }
                    members.push((name, self.value(depth + 1)?));
                    if self.eat(b'}') {
                        return Ok(Json::Obj(members));
                    }
                    if !self.eat(b',') {
                        return Err(self.err("expected `,` or `}`"));
                    }
                }
            }
            Some(b'[') => {
                self.at += 1;
                let mut items = Vec::new();
                if self.eat(b']') {
                    return Ok(Json::Arr(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    if self.eat(b']') {
                        return Ok(Json::Arr(items));
                    }
                    if !self.eat(b',') {
                        return Err(self.err("expected `,` or `]`"));
                    }
                }
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(b't') => word(self, "true", Json::Bool(true)),
            Some(b'f') => word(self, "false", Json::Bool(false)),
            Some(b'n') => word(self, "null", Json::Null),
            _ => Err(self.err("expected a value")),
        }
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.at;
        let digits = |p: &mut Self| {
            let from = p.at;
            while p.s.get(p.at).is_some_and(u8::is_ascii_digit) {
                p.at += 1;
            }
            p.at > from
        };
        self.at += (self.s[self.at] == b'-') as usize;
        let lead = self.at;
        if !digits(self) || (self.s[lead] == b'0' && self.at > lead + 1) {
            return Err(self.err("bad number"));
        }
        if self.s.get(self.at) == Some(&b'.') {
            self.at += 1;
            if !digits(self) {
                return Err(self.err("bad number"));
            }
        }
        if let Some(b'e' | b'E') = self.s.get(self.at) {
            self.at += 1;
            if let Some(b'+' | b'-') = self.s.get(self.at) {
                self.at += 1;
            }
            if !digits(self) {
                return Err(self.err("bad number"));
            }
        }
        // Only ASCII was consumed.
        Ok(Json::Num(
            String::from_utf8(self.s[start..self.at].to_vec()).unwrap(),
        ))
    }

    fn string(&mut self) -> Result<String, String> {
        if self.s.get(self.at) != Some(&b'"') {
            return Err(self.err("expected a string"));
        }
        self.at += 1;
        let mut out = Vec::new();
        loop {
            let Some(&b) = self.s.get(self.at) else {
                return Err(self.err("unterminated string"));
            };
            self.at += 1;
            match b {
                b'"' => break,
                b'\\' => {
                    let Some(&e) = self.s.get(self.at) else {
                        return Err(self.err("unterminated string"));
                    };
                    self.at += 1;
                    let c = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.escaped_char()?,
                        _ => return Err(self.err("bad escape")),
                    };
                    out.extend(c.encode_utf8(&mut [0; 4]).as_bytes());
                }
                0..0x20 => return Err(self.err("control character in a string")),
                b => out.push(b),
            }
        }
        String::from_utf8(out).map_err(|_| self.err("a string is not UTF-8"))
    }

    /// The character of a `\u` escape, after the `\u`, and of the low
    /// surrogate escape that must follow a high one.
    fn escaped_char(&mut self) -> Result<char, String> {
        let hex = |p: &mut Self| {
            let h = p.s.get(p.at..p.at + 4).and_then(|h| {
                let h = std::str::from_utf8(h).ok()?;
                u32::from_str_radix(h, 16)
                    .ok()
                    .filter(|_| !h.starts_with('+'))
            });
            p.at += 4;
            h.ok_or_else(|| p.err("bad \\u escape"))
        };
        let hi = hex(self)?;
        let code = match hi {
            0xd800..0xdc00 => {
                if !self.s[self.at..].starts_with(b"\\u") {
                    return Err(self.err("unpaired surrogate"));
                }
                self.at += 2;
                let lo = hex(self)?;
                if !(0xdc00..0xe000).contains(&lo) {
                    return Err(self.err("unpaired surrogate"));
                }
                0x10000 + ((hi - 0xd800) << 10) + (lo - 0xdc00)
            }
            code => code,
        };
        char::from_u32(code).ok_or_else(|| self.err("unpaired surrogate"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obj(members: &[(&str, Json)]) -> Json {
        Json::Obj(
            members
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        )
    }

    #[test]
    fn parses_values() {
        let text = br#" {"a": [1, -2.5e3, true, false, null], "b\u00e9\n": {"c": "\ud83d\ude00\"x"}, "e": {}} "#;
        let num = |s: &str| Json::Num(s.into());
        assert_eq!(
            Json::parse(text).unwrap(),
            obj(&[
                (
                    "a",
                    Json::Arr(vec![
                        num("1"),
                        num("-2.5e3"),
                        Json::Bool(true),
                        Json::Bool(false),
                        Json::Null
                    ])
                ),
                ("b\u{e9}\n", obj(&[("c", Json::Str("\u{1f600}\"x".into()))])),
                ("e", obj(&[])),
            ])
        );
        assert_eq!(num("18446744073709551615").as_u64(), Some(u64::MAX));
        assert_eq!(num("18446744073709551616").as_u64(), None);
        assert_eq!(num("-1").as_u64(), None);
        assert_eq!(num("1.0").as_u64(), None);
    }

    #[test]
    fn rejects_bad_text() {
        let deep = "[".repeat(100) + &"]".repeat(100);
        for (text, err) in [
            ("", "expected a value"),
            ("{\"a\":1,}", "expected a string"),
            ("{\"a\":1 \"b\":2}", "expected `,` or `}`"),
            ("{\"a\":1,\"a\":2}", "the name \"a\" is given twice"),
            ("[1 2]", "expected `,` or `]`"),
            ("\"abc", "unterminated string"),
            ("\"a\tb\"", "control character in a string"),
            ("\"\\x\"", "bad escape"),
            ("\"\\ud800\"", "unpaired surrogate"),
            ("\"\\u12\"", "bad \\u escape"),
            ("01", "bad number"),
            ("1.", "bad number"),
            ("-", "bad number"),
            ("tru", "expected a value"),
            ("{} x", "text after the JSON value"),
            (&deep, "nested too deeply"),
        ] {
            let e = Json::parse(text.as_bytes()).unwrap_err();
            assert!(e.ends_with(err), "{text:?}: {e}");
        }
        assert!(Json::parse(b"\"\xff\"").unwrap_err().ends_with("not UTF-8"));
    }

    /// What Python's `json.dumps(json.loads(text), ensure_ascii=False)`
    /// writes.
    #[test]
    fn writes_what_python_writes() {
        for (text, python) in [
            ("1.50", "1.5"),
            ("1E2", "100.0"),
            ("100e-2", "1.0"),
            ("-0", "0"),
            ("-0.0", "-0.0"),
            ("0.0", "0.0"),
            ("1e16", "1e+16"),
            ("1e15", "1000000000000000.0"),
            ("0.0001", "0.0001"),
            ("0.00001", "1e-05"),
            (
                "123456789012345678901234567890",
                "123456789012345678901234567890",
            ),
            ("1e400", "Infinity"),
            ("-1e400", "-Infinity"),
            ("2.5e-300", "2.5e-300"),
            ("12345.678e3", "12345678.0"),
            ("0.1", "0.1"),
            ("1e-7", "1e-07"),
            ("9007199254740993.0", "9007199254740992.0"),
            ("5e-324", "5e-324"),
            ("1.7976931348623157e308", "1.7976931348623157e+308"),
        ] {
            assert_eq!(
                Json::parse(text.as_bytes()).unwrap().tojson(),
                python,
                "{text}"
            );
        }
        let text = r#"{"a":[1,{},[],null,true],"b":"\b\f\u0001\u007f é \"\\\n"}"#;
        assert_eq!(
            Json::parse(text.as_bytes()).unwrap().tojson(),
            "{\"a\": [1, {}, [], null, true], \"b\": \"\\b\\f\\u0001\u{7f} \u{e9} \\\"\\\\\\n\"}"
        );
    }
}
