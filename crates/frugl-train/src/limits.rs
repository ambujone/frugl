//! Text within the limits of a schema: `minLength`, `maxLength` and
//! `pattern`, as an automaton that reads it a byte at a time.

use crate::json::{Json, start_of};
use crate::schema::{Automaton, Built, MAX_STATES, MAX_STEPS};
use std::collections::HashMap;

/// The most characters or items that a limit counts.
const MAX_COUNT: usize = 4096;

/// How deep the groups of a pattern nest.
const MAX_GROUPS: usize = 32;

/// The characters that one place of a text may have.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Chars {
    /// A bit for each ASCII character.
    ascii: u128,
    /// Whether it may have any other character too.
    rest: bool,
}

impl Chars {
    const NONE: Chars = Chars {
        ascii: 0,
        rest: false,
    };
    const ANY: Chars = Chars {
        ascii: u128::MAX,
        rest: true,
    };

    fn range(first: u8, last: u8) -> Chars {
        let ascii = (first..=last).fold(0, |bits, c| bits | 1 << c);
        Chars { ascii, rest: false }
    }

    fn or(self, other: Chars) -> Chars {
        Chars {
            ascii: self.ascii | other.ascii,
            rest: self.rest || other.rest,
        }
    }

    /// Those that `\d`, `\w` and `\s` stand for, or `\D`, `\W` and `\S`. Which
    /// characters past ASCII they have differs between languages, so none is
    /// taken.
    fn class(name: char) -> Option<Chars> {
        let class = match name.to_ascii_lowercase() {
            'd' => Chars::range(b'0', b'9'),
            'w' => (Chars::range(b'0', b'9').or(Chars::range(b'a', b'z')))
                .or(Chars::range(b'A', b'Z').or(Chars::range(b'_', b'_'))),
            's' => Chars::range(b'\t', b'\r').or(Chars::range(b' ', b' ')),
            _ => return None,
        };
        Some(match name.is_ascii_uppercase() {
            true => Chars {
                ascii: !class.ascii,
                rest: false,
            },
            false => class,
        })
    }
}

/// A part of a pattern.
#[derive(Clone, PartialEq, Debug)]
enum Part {
    One(Chars),
    /// Each after the one before.
    All(Vec<Part>),
    /// One of them.
    Any(Vec<Part>),
    /// So many times at least, and at most.
    Times(Box<Part>, usize, Option<usize>),
}

/// Reads the pattern of a schema, a regular expression of JavaScript.
struct Reader<'a> {
    pattern: &'a str,
    left: std::iter::Peekable<std::str::Chars<'a>>,
    depth: usize,
}

impl Reader<'_> {
    fn odd(&self, what: &str) -> String {
        format!(
            "frugl does not keep to {what} in the `pattern` {}",
            start_of(self.pattern)
        )
    }

    fn eat(&mut self, c: char) -> bool {
        self.left.next_if_eq(&c).is_some()
    }

    /// The ways to match the whole pattern.
    fn whole(&mut self) -> Result<Part, String> {
        let any = || Part::Times(Box::new(Part::One(Chars::ANY)), 0, None);
        let mut ways = Vec::new();
        loop {
            let first = (!self.eat('^')).then(any);
            let parts = self.parts()?;
            let last = (!self.eat('$')).then(any);
            ways.push(Part::All(
                first.into_iter().chain(parts).chain(last).collect(),
            ));
            match self.left.next() {
                None => return Ok(Part::Any(ways)),
                Some('|') => {}
                Some(c) => return Err(self.odd(&format!("this {c:?}"))),
            }
        }
    }

    /// The parts up to a `|`, a `)`, a `$` or the end.
    fn parts(&mut self) -> Result<Vec<Part>, String> {
        let mut parts = Vec::new();
        while let Some(c) = self.left.next_if(|c| !"|)$".contains(*c)) {
            let part = match c {
                '.' => Part::One(Chars {
                    ascii: Chars::ANY.ascii & !(1 << b'\n' | 1 << b'\r'),
                    rest: true,
                }),
                '[' => Part::One(self.set()?),
                '(' => self.group()?,
                '\\' => Part::One(self.escape()?.0),
                '^' | '*' | '+' | '?' | '{' => {
                    return Err(self.odd(&format!("this {c:?}")));
                }
                c => Part::One(self.literal(c)?),
            };
            parts.push(self.times(part)?);
        }
        Ok(parts)
    }

    fn literal(&self, c: char) -> Result<Chars, String> {
        match c.is_ascii() {
            true => Ok(Chars::range(c as u8, c as u8)),
            false => Err(self.odd(&format!("{c:?}"))),
        }
    }

    fn group(&mut self) -> Result<Part, String> {
        if self.depth == MAX_GROUPS {
            return Err(self.odd("so many groups in one another"));
        }
        if self.eat('?') && !self.eat(':') {
            return Err(self.odd("a group that starts with `(?`"));
        }
        self.depth += 1;
        let mut ways = Vec::new();
        loop {
            ways.push(Part::All(self.parts()?));
            match self.left.next() {
                Some('|') => {}
                Some(')') => break,
                Some(_) => return Err(self.odd("a `$` before the end")),
                None => return Err(self.odd("a `(` without its `)`")),
            }
        }
        self.depth -= 1;
        Ok(Part::Any(ways))
    }

    /// What follows a `\`, and the character if it stands for one.
    fn escape(&mut self) -> Result<(Chars, Option<u8>), String> {
        let c = (self.left.next()).ok_or_else(|| self.odd("a `\\` at the end"))?;
        if let Some(class) = Chars::class(c) {
            return Ok((class, None));
        }
        let c = match c {
            'n' => b'\n',
            't' => b'\t',
            'r' => b'\r',
            c if c.is_ascii_punctuation() => c as u8,
            c => return Err(self.odd(&format!("`\\{c}`"))),
        };
        Ok((Chars::range(c, c), Some(c)))
    }

    /// The characters between `[` and `]`.
    fn set(&mut self) -> Result<Chars, String> {
        let not = self.eat('^');
        let mut set = Chars::NONE;
        let mut classes = false;
        loop {
            let c = (self.left.next()).ok_or_else(|| self.odd("a `[` without its `]`"))?;
            let (chars, first) = match c {
                ']' => break,
                '\\' => self.escape()?,
                c => (self.literal(c)?, Some(c as u8)),
            };
            classes |= first.is_none();
            let mut ahead = self.left.clone();
            let range = ahead.next() == Some('-') && ahead.next().is_some_and(|c| c != ']');
            let (Some(first), true) = (first, range) else {
                set = set.or(chars);
                continue;
            };
            self.left.next();
            let last = match self.left.next().expect("a character follows") {
                '\\' => self.escape()?.1,
                c => self.literal(c).ok().map(|_| c as u8),
            };
            match last.filter(|&last| first <= last) {
                Some(last) => set = set.or(Chars::range(first, last)),
                None => return Err(self.odd("a range in `[]`")),
            }
        }
        Ok(match not {
            true => Chars {
                ascii: !set.ascii,
                rest: !classes,
            },
            // Such as `[\s\S]`, which any character matches.
            false if classes && set.ascii == Chars::ANY.ascii => Chars::ANY,
            false => set,
        })
    }

    /// `part` as often as what follows it says.
    fn times(&mut self, part: Part) -> Result<Part, String> {
        let (least, most) = match self.left.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => {
                if !self.left.clone().any(|c| c == '}') {
                    return Err(self.odd("a `{` without its `}`"));
                }
                let inside: String = (self.left.clone().skip(1))
                    .take_while(|&c| c != '}')
                    .collect();
                let number = |t: &str| t.parse().ok().filter(|&n: &usize| n <= MAX_COUNT);
                let read = match inside.split_once(',') {
                    None => number(&inside).map(|n| (n, Some(n))),
                    Some((least, "")) => number(least).map(|n| (n, None)),
                    Some((least, most)) => (number(least).zip(number(most)))
                        .filter(|(least, most)| least <= most)
                        .map(|(least, most)| (least, Some(most))),
                };
                let read = read.ok_or_else(|| self.odd(&format!("`{{{inside}}}`")))?;
                self.left.nth(inside.len());
                read
            }
            _ => return Ok(part),
        };
        self.left.next();
        // A `?` after it says which match to find first, not what matches.
        self.eat('?');
        Ok(Part::Times(Box::new(part), least, most))
    }
}

/// The limit `name` of `schema`, a count.
pub(crate) fn count(schema: &Json, name: &str) -> Result<Option<usize>, String> {
    let Some(v) = schema.get(name) else {
        return Ok(None);
    };
    let whole = v.as_f64().filter(|n| *n >= 0.0 && n.fract() == 0.0);
    match whole.map(|n| n as u64) {
        Some(n) if n <= MAX_COUNT as u64 => Ok(Some(n as usize)),
        Some(_) => Err(format!("frugl counts up to {MAX_COUNT} for `{name}`")),
        None => Err(format!("`{name}` must be a whole number")),
    }
}

/// What `schema` says of a text, the closest first. An empty list takes any.
/// With `strict` that is all it says, and what frugl cannot keep to is an
/// error. Without it the rest says less, for a limit that has too many states.
fn limits(schema: &Json, strict: bool) -> Result<Vec<Part>, String> {
    let all = every(schema);
    if strict {
        return Ok(all?.into_iter().collect());
    }
    let only = |names: &[&str]| {
        let Json::Obj(members) = schema else {
            return None;
        };
        let kept = members.iter().filter(|m| names.contains(&m.0.as_str()));
        every(&Json::Obj(kept.cloned().collect())).ok().flatten()
    };
    let mut parts: Vec<Part> = all.ok().flatten().into_iter().collect();
    parts.extend(only(&["pattern"]));
    for names in [
        &["minLength", "maxLength"][..],
        &["maxLength"],
        &["minLength"],
    ] {
        parts.extend(only(names));
    }
    parts.dedup();
    Ok(parts)
}

/// All that `schema` says of a text, or `None` if it takes any.
fn every(schema: &Json) -> Result<Option<Part>, String> {
    let (least, most) = (count(schema, "minLength")?, count(schema, "maxLength")?);
    if let Some(pattern) = schema.get("pattern") {
        if least.is_some() || most.is_some() {
            return Err(
                "frugl keeps to a `pattern` or to a length: write the length in the `pattern`, \
                 as in `^.{1,9}$`"
                    .into(),
            );
        }
        let pattern = pattern.as_str().ok_or("`pattern` must be a string")?;
        let mut reader = Reader {
            pattern,
            left: pattern.chars().peekable(),
            depth: 0,
        };
        return reader.whole().map(Some);
    }
    match (least.unwrap_or(0), most) {
        (0, None) => Ok(None),
        (least, Some(most)) if least > most => Err("`minLength` is above `maxLength`".into()),
        (least, most) => {
            let any = Box::new(Part::One(Chars::ANY));
            Ok(Some(Part::Times(any, least, most)))
        }
    }
}

impl Automaton {
    /// Reads a text after `from` that keeps to the limits of `schema`: a JSON
    /// string or, with `end`, the text as it is, which cannot have `end` in
    /// it. `None` if the schema takes any text. Without `strict` it keeps to
    /// those limits that it can.
    pub(crate) fn limited(
        &mut self,
        from: u32,
        schema: &Json,
        end: Option<&str>,
        strict: bool,
    ) -> Result<Option<u32>, String> {
        for part in limits(schema, strict)? {
            // Built apart, so that nothing of one that is too large stays.
            let mut a = Automaton {
                lost: self.lost + self.states.len(),
                ..Automaton::default()
            };
            let start = a.state();
            let last = match end {
                Some(_) => a.part(start, &part, false),
                None => {
                    let body = a.text(start, "\"");
                    let last = a.part(body, &part, true);
                    last.map(|last| a.text(last, "\""))
                }
            };
            self.lost += a.states.len();
            let size = self.size();
            let first = self.state();
            let read =
                last.and_then(|last| self.add(first, &a, last, end.unwrap_or("").as_bytes()));
            match read {
                Ok(end) => {
                    self.skip(from, first);
                    return Ok(Some(end));
                }
                Err(e) if strict => return Err(e),
                Err(_) => self.back_to(size),
            }
        }
        Ok(None)
    }

    fn part(&mut self, from: u32, part: &Part, json: bool) -> Built {
        self.room()?;
        Ok(match part {
            Part::One(chars) => {
                let to = self.state();
                self.chars(from, *chars, to, json);
                to
            }
            Part::All(parts) => (parts.iter()).try_fold(from, |at, p| self.part(at, p, json))?,
            Part::Any(ways) => {
                let end = self.state();
                for way in ways {
                    let start = self.state();
                    self.skip(from, start);
                    let at = self.part(start, way, json)?;
                    self.skip(at, end);
                }
                end
            }
            Part::Times(part, least, most) => {
                let mut at = from;
                for _ in 0..*least {
                    at = self.part(at, part, json)?;
                }
                let end = self.state();
                self.skip(at, end);
                for _ in *least..most.unwrap_or(0) {
                    at = self.part(at, part, json)?;
                    self.skip(at, end);
                }
                if most.is_none() {
                    let at = self.part(end, part, json)?;
                    self.skip(at, end);
                }
                end
            }
        })
    }

    /// Reads one of `chars` between the states `from` and `to`.
    fn chars(&mut self, from: u32, chars: Chars, to: u32, json: bool) {
        let escapes = [(b'"', b'"'), (b'\\', b'\\'), (b'\n', b'n'), (b'\t', b't')];
        let plain = |c: u8| match json {
            true => c >= b' ' && c != b'"' && c != b'\\',
            false => c >= b' ' || c == b'\n' || c == b'\t',
        };
        let has = |c: u8| chars.ascii >> c & 1 == 1;
        let bytes: Vec<u8> = (0..128).filter(|&c| has(c) && plain(c)).collect();
        for run in bytes.chunk_by(|a, b| a + 1 == *b) {
            self.byte(from, run[0], run[run.len() - 1], to);
        }
        if json && escapes.iter().any(|e| has(e.0)) {
            let escape = self.text(from, "\\");
            for (_, b) in escapes.iter().filter(|e| has(e.0)) {
                self.byte(escape, *b, *b, to);
            }
        }
        if chars.rest {
            // A `.` does not match the two characters past ASCII that end a
            // line in JavaScript.
            self.past_ascii(from, to, chars == Chars::ANY);
        }
    }

    /// Reads after `from` what `other` reads up to its state `last`, but not
    /// if `without` is in it, whose first byte comes in it once.
    fn add(&mut self, from: u32, other: &Automaton, last: u32, without: &[u8]) -> Built {
        let end = self.state();
        let base = self.states.len() as u32;
        let start = self.state();
        self.skip(from, start);
        // The states here: one of `other` and how much of `without` ends there.
        let mut order = vec![(0, 0)];
        let mut found = HashMap::from([((0, 0), base)]);
        let mut to = |a: &mut Automaton, order: &mut Vec<(u32, usize)>, key: (u32, usize)| {
            *found.entry(key).or_insert_with(|| {
                order.push(key);
                a.state()
            })
        };
        let mut this = base;
        while let Some(&(at, seen)) = order.get((this - base) as usize) {
            self.room()?;
            if at == last {
                self.skip(this, end);
            }
            for s in other.skips(at) {
                let s = to(self, &mut order, (s, seen));
                self.skip(this, s);
            }
            for (first, high, s) in other.bytes(at) {
                let mut low = first;
                let marks = without.get(seen).into_iter().chain(without.first());
                let mut marks: Vec<u8> = marks.copied().collect();
                marks.retain(|b| (first..=high).contains(b));
                marks.sort_unstable();
                marks.dedup();
                for b in marks {
                    if b > low {
                        let s = to(self, &mut order, (s, 0));
                        self.byte(this, low, b - 1, s);
                    }
                    low = b + 1;
                    let now = if b == without[seen] { seen + 1 } else { 1 };
                    if now < without.len() {
                        let s = to(self, &mut order, (s, now));
                        self.byte(this, b, b, s);
                    }
                }
                if low <= high {
                    let s = to(self, &mut order, (s, 0));
                    self.byte(this, low, high, s);
                }
            }
            this += 1;
        }
        Ok(end)
    }

    /// Says so if the states take more than three quarters of the room. The
    /// limits of a schema leave the rest to what it says else. Those built in
    /// vain count too, as other replies wait meanwhile.
    pub(crate) fn room(&self) -> Result<(), String> {
        let (size, steps) = self.size();
        let full = size > MAX_STATES / 4 * 3 || steps > MAX_STEPS / 4 * 3;
        match full || size + self.lost > 4 * MAX_STATES {
            true => Err("the schema is too large".into()),
            false => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the automaton of a string with `limits` reads `text`, as JSON
    /// and as the text of a tag.
    fn reads(limits: &str, text: &str) -> bool {
        let schema = Json::parse(format!("{{{limits}}}").as_bytes()).unwrap();
        let read = |text: &str, end: Option<&str>| {
            let mut a = Automaton::default();
            let start = a.state();
            let last = a.limited(start, &schema, end, true).unwrap().unwrap();
            a.states[last as usize].ends = true;
            a.reads(text)
        };
        let json = read(&Json::Str(text.into()).tojson(), None);
        assert_eq!(json, read(text, Some("</p>")), "{limits}: {text}");
        json
    }

    #[test]
    fn a_text_keeps_to_its_limits() {
        for (limits, yes, no) in [
            (
                r#""minLength": 2, "maxLength": 3"#,
                &["ab", "\"\\\n", "éé", "\u{1f600}ß/"][..],
                &["", "é", "abcd", "\"\"\"\""][..],
            ),
            (r#""minLength": 1"#, &["a", "<p></"], &[""]),
            (r#""maxLength": 0"#, &[""], &["a"]),
            (
                r#""pattern": "^wf_[a-z0-9-]{6,}$""#,
                &["wf_abc-12", "wf_------7"],
                &["wf_abc12", "wf_ABCDEF", " wf_abcdef"],
            ),
            (
                r#""pattern": "^(\\d{4})-(?:0[1-9]|1[0-2])$""#,
                &["2026-12", "0000-01"],
                &["2026-13", "2026-00", "2026-1", "2026-121"],
            ),
            (
                r#""pattern": "b+?c|^x$""#,
                &["bc", "a bbc d", "x"],
                &["b", "xx", "c"],
            ),
            (
                r#""pattern": "^[^/\"]+\\.rs$""#,
                &["é a.rs"],
                &["a/b.rs", "\".rs", "ars"],
            ),
            (
                r#""pattern": "^.{2}$""#,
                &["a "],
                &["a\n", "\u{2028}a", "a"],
            ),
            (r#""pattern": "^[\\w.-]*$""#, &["a-b.c_", ""], &["a b", "é"]),
            (r#""pattern": "^\\S+$""#, &["a-b"], &["a b", ""]),
            (r#""pattern": "^[\\s\\S]{1,2}$""#, &["é\n"], &["", "aaa"]),
            (r#""minLength": 1.0"#, &["a"], &[""]),
            (
                r#""pattern": "^a?[+\\-]{0,2}\\$$""#,
                &["a+-$", "$"],
                &["aa$", "a+++$"],
            ),
        ] {
            for text in yes {
                assert!(reads(limits, text), "{limits}: {text:?}");
            }
            for text in no {
                assert!(!reads(limits, text), "{limits}: {text:?}");
            }
        }
    }

    /// A text in a tag cannot have the end of the tag in it.
    #[test]
    fn a_text_ends_at_its_tag() {
        let schema = Json::parse(br#"{"maxLength": 9}"#).unwrap();
        let mut a = Automaton::default();
        let start = a.state();
        let last = a
            .limited(start, &schema, Some("</p>"), true)
            .unwrap()
            .unwrap();
        a.states[last as usize].ends = true;
        for (text, want) in [
            ("a</p", true),
            ("<<</p<//p", true),
            ("a</p>", false),
            ("<</</p>b", false),
        ] {
            assert_eq!(a.reads(text), want, "{text}");
        }
    }

    #[test]
    fn says_which_pattern_it_cannot_read() {
        for (pattern, what) in [
            ("a(?!b)", "a group that starts with `(?`"),
            ("(a", "a `(` without its `)`"),
            ("a)", "this ')'"),
            ("a$b", "this 'b'"),
            ("*a", "this '*'"),
            ("[a", "a `[` without its `]`"),
            ("[b-a]", "a range in `[]`"),
            ("\\\\1", "`\\1`"),
            ("a{9999}", "`{9999}`"),
            ("^a{2$", "a `{` without its `}`"),
            ("é", "'é'"),
        ] {
            let schema = format!(r#"{{"pattern": "{pattern}"}}"#);
            let e = every(&Json::parse(schema.as_bytes()).unwrap()).unwrap_err();
            let want = format!("frugl does not keep to {what} in the `pattern` ");
            assert!(e.starts_with(&want), "{e}");
        }
    }
}
