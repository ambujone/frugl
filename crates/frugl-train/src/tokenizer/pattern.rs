//! The regular expressions of the `Split` pre-tokenizers in a
//! `tokenizer.json`: the part of Oniguruma's syntax that such patterns use,
//! matched by backtracking as Oniguruma does.

use super::{LETTERS, LOWER, MARKS, NUMBERS, UPPER};

/// The most steps of a compiled pattern. Known patterns have fewer than 100.
const MOST_STEPS: usize = 10_000;

/// The most bytes of a pattern. Known patterns have fewer than 1000.
const MOST_BYTES: usize = 20_000;

/// The most groups inside each other.
const MOST_DEEP: usize = 100;

/// A compiled pattern.
#[derive(Clone, PartialEq, Debug)]
pub(super) struct Pattern {
    steps: Vec<Step>,
    sets: Vec<Set>,
    /// Whether a match may be empty. A look-ahead counts as one that may.
    empty: bool,
}

/// A step of a match. Jumps count from the step itself.
#[derive(Copy, Clone, PartialEq, Debug)]
enum Step {
    /// Takes as many characters of set `set` as it can, `min` to `max`. If the
    /// match fails later it gives them back one by one, but not with `keep`.
    Take {
        set: usize,
        min: usize,
        max: usize,
        keep: bool,
    },
    /// Goes on with the next step and, if the match fails, `other` steps on.
    Try { other: usize },
    /// Goes on `n` steps later.
    Skip(usize),
    /// Goes back `n` steps.
    Again(usize),
    /// Starts a group that ends with the `Close` `close` steps on.
    Open { group: Group, close: usize },
    /// Ends the group that was opened last.
    Close,
}

/// A group that gives nothing back once it has matched.
#[derive(Copy, Clone, PartialEq, Debug)]
enum Group {
    /// `(?=`
    Ahead,
    /// `(?!`
    NotAhead,
    /// A group with a possessive quantifier.
    Keep,
}

/// Where a match goes on when it fails.
enum Back {
    /// At step `step` and byte `at`.
    To { step: usize, at: usize },
    /// At step `step`, one character before byte `at` but not before `least`.
    Give {
        step: usize,
        least: usize,
        at: usize,
    },
    /// Nowhere, unless it is a `(?!` that then matches. The group opened at
    /// byte `at` and ends before step `end`.
    Group { group: Group, end: usize, at: usize },
}

/// A set of characters.
#[derive(Clone, PartialEq, Debug)]
struct Set {
    /// Bit `c` for each ASCII character `c` of the set.
    ascii: u128,
    ranges: Ranges,
}

/// Characters as `start, end, start, end, ...`, each end exclusive. Without
/// a last end the last range has none.
type Ranges = Vec<u32>;

impl Set {
    fn has(&self, c: char) -> bool {
        match c.is_ascii() {
            true => self.ascii >> c as u32 & 1 == 1,
            false => super::within(&self.ranges, c),
        }
    }
}

impl Pattern {
    /// Compiles `pattern`. The error names what frugl does not read in it.
    pub(super) fn new(pattern: &str) -> Result<Pattern, String> {
        if pattern.len() > MOST_BYTES {
            return Err(format!("more than {MOST_BYTES} bytes"));
        }
        let mut parser = Parser {
            rest: pattern,
            sets: Vec::new(),
            depth: 0,
        };
        let (steps, empty) = parser.alternatives(false)?;
        if !parser.rest.is_empty() {
            return Err("a `)` without a group".into());
        }
        let sets = (parser.sets.into_iter())
            .map(|ranges| Set {
                ascii: (0..128u8)
                    .filter(|&c| super::within(&ranges, c as char))
                    .fold(0, |bits, c| bits | 1 << c),
                ranges,
            })
            .collect();
        Ok(Pattern { steps, sets, empty })
    }

    /// The length in bytes of the match at the start of `text`.
    #[cfg(test)]
    fn at(&self, text: &str) -> Option<usize> {
        let mut left = usize::MAX;
        self.run(text, true, &mut left)
    }

    /// Whether every text is all matches. It may say no for a pattern of
    /// which that is true.
    pub(super) fn covers(&self) -> bool {
        // A match of one character without a group that gives nothing back
        // is also there with more text after it. The sets change only at the
        // bounds of their ranges.
        let bounds = self.sets.iter().flat_map(|s| s.ranges.iter().copied());
        let one = |c: char| {
            let mut bytes = [0; 4];
            let text = c.encode_utf8(&mut bytes);
            self.run(text, false, &mut (1 << 16)).is_some()
        };
        let mut chars = bounds.chain([0]).filter_map(char::from_u32);
        !self.empty && chars.all(one)
    }

    /// The length in bytes of the match at the start of `text`. Without
    /// `groups` no look-ahead and no group with a possessive quantifier
    /// matches. The places to go back to are on a stack of their own, so that a
    /// long text cannot overflow the call stack. Each step and each character
    /// takes one from `left`. At 0 there is no match, as a pattern such as
    /// `(?:a|aa)+b` can try for years.
    fn run(&self, text: &str, groups: bool, left: &mut usize) -> Option<usize> {
        let mut back = Vec::new();
        let (mut step, mut at) = (0, 0);
        while let Some(&now) = self.steps.get(step) {
            *left = left.saturating_sub(1);
            if *left == 0 {
                return None;
            }
            let ok = match now {
                Step::Take {
                    set,
                    min,
                    max,
                    keep,
                } => {
                    let set = &self.sets[set];
                    let (mut n, mut least, mut end) = (0, at, at);
                    for c in text[at..].chars().take(max) {
                        if !set.has(c) {
                            break;
                        }
                        n += 1;
                        end += c.len_utf8();
                        if n == min {
                            least = end;
                        }
                    }
                    *left = left.saturating_sub(n);
                    at = end;
                    step += 1;
                    if n >= min && at > least && !keep {
                        back.push(Back::Give { step, least, at });
                    }
                    n >= min
                }
                Step::Try { other } => {
                    let other = step + other;
                    back.push(Back::To { step: other, at });
                    step += 1;
                    true
                }
                Step::Skip(n) => {
                    step += n;
                    true
                }
                Step::Again(n) => {
                    step -= n;
                    true
                }
                Step::Open { group, close } => {
                    let end = step + close + 1;
                    back.push(Back::Group { group, end, at });
                    step += 1;
                    groups
                }
                Step::Close => {
                    let open = back.iter().rposition(|b| matches!(b, Back::Group { .. }));
                    let open = open.expect("a group is open");
                    let Back::Group {
                        group, at: from, ..
                    } = back[open]
                    else {
                        unreachable!()
                    };
                    back.truncate(open);
                    if group == Group::Ahead {
                        at = from;
                    }
                    step += 1;
                    group != Group::NotAhead
                }
            };
            if ok {
                continue;
            }
            (step, at) = loop {
                match back.pop()? {
                    Back::To { step, at } => break (step, at),
                    Back::Give { step, least, at } => {
                        let last = text[..at].chars().next_back().map_or(0, char::len_utf8);
                        let at = at - last;
                        if at > least {
                            back.push(Back::Give { step, least, at });
                        }
                        break (step, at);
                    }
                    Back::Group { group, end, at } => {
                        if group == Group::NotAhead && groups {
                            break (end, at);
                        }
                    }
                }
            };
        }
        Some(at)
    }

    /// The matches in `text` and the texts between them. What is left once the
    /// pattern has tried for too long is one piece.
    fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut pieces = Vec::new();
        let (mut from, mut at) = (0, 0);
        let mut left = (1 << 26) + text.len().saturating_mul(1000);
        while let Some(c) = text[at..].chars().next() {
            let found = self.run(&text[at..], true, &mut left);
            if left == 0 {
                break;
            }
            if found.is_some() && from < at {
                pieces.push(&text[from..at]);
                from = at;
            }
            match found {
                Some(n) if n > 0 => {
                    at += n;
                    pieces.push(&text[from..at]);
                    from = at;
                }
                // An empty match only ends the text before it.
                _ => at += c.len_utf8(),
            }
        }
        if from < text.len() {
            pieces.push(&text[from..]);
        }
        pieces
    }
}

/// The pieces of `text` after a `Split` at each of `patterns`, which splits
/// the pieces of the one before.
pub(super) fn pieces<'a>(patterns: &[Pattern], text: &'a str) -> Vec<&'a str> {
    patterns.iter().fold(vec![text], |pieces, p| {
        pieces.into_iter().flat_map(|t| p.split(t)).collect()
    })
}

/// The steps of a part of a pattern and whether it may match nothing.
type Part = (Vec<Step>, bool);

struct Parser<'a> {
    /// What is not read yet.
    rest: &'a str,
    sets: Vec<Ranges>,
    /// How many groups are open.
    depth: usize,
}

/// Characters of a class or an escape.
enum Item {
    Char(char),
    Many(Ranges),
}

impl Parser<'_> {
    fn next(&mut self) -> Option<char> {
        let c = self.rest.chars().next()?;
        self.rest = &self.rest[c.len_utf8()..];
        Some(c)
    }

    fn eat(&mut self, start: &str) -> bool {
        let rest = self.rest.strip_prefix(start);
        self.rest = rest.unwrap_or(self.rest);
        rest.is_some()
    }

    /// Reads alternatives up to a `)` or the end. With `fold`, as in `(?i:`,
    /// ASCII letters match in either case.
    fn alternatives(&mut self, fold: bool) -> Result<Part, String> {
        let mut parts = vec![self.sequence(fold)?];
        while self.eat("|") {
            parts.push(self.sequence(fold)?);
        }
        let (mut steps, mut empty) = parts.pop().unwrap();
        while let Some((first, e)) = parts.pop() {
            let mut all = vec![Step::Try {
                other: first.len() + 2,
            }];
            all.extend(first);
            all.push(Step::Skip(steps.len() + 1));
            all.extend(steps);
            steps = all;
            empty |= e;
            fits(steps.len())?;
        }
        Ok((steps, empty))
    }

    fn sequence(&mut self, fold: bool) -> Result<Part, String> {
        let (mut steps, mut empty) = (Vec::new(), true);
        while !self.rest.is_empty() && !self.rest.starts_with(['|', ')']) {
            let (atom, e) = self.atom(fold)?;
            let (atom, e) = self.quantifier(atom, e)?;
            steps.extend(atom);
            empty &= e;
            fits(steps.len())?;
        }
        Ok((steps, empty))
    }

    /// Reads a character, a class or a group.
    fn atom(&mut self, fold: bool) -> Result<Part, String> {
        let ranges = match self.next().expect("the pattern goes on") {
            '(' => return self.group(fold),
            '[' => self.class(fold)?,
            '\\' => match self.escape(fold, false)? {
                Item::Char(c) => either_case(one(c), fold),
                Item::Many(ranges) => ranges,
            },
            c @ ('.' | '^' | '$' | '*' | '+' | '?' | '{' | '}' | ']') => {
                return Err(format!(
                    "`{c}` where a character, a class or a group starts"
                ));
            }
            c => either_case(one(literal(c, fold)?), fold),
        };
        let known = self.sets.iter().position(|s| *s == ranges);
        let set = known.unwrap_or(self.sets.len());
        if known.is_none() {
            self.sets.push(ranges);
        }
        let take = Step::Take {
            set,
            min: 1,
            max: 1,
            keep: false,
        };
        Ok((vec![take], false))
    }

    /// Reads a group after its `(`.
    fn group(&mut self, fold: bool) -> Result<Part, String> {
        let (mut fold, mut ahead) = (fold, None);
        if self.eat("?i:") {
            fold = true;
        } else if self.eat("?=") {
            ahead = Some(Group::Ahead);
        } else if self.eat("?!") {
            ahead = Some(Group::NotAhead);
        } else if !self.eat("?:") && self.rest.starts_with('?') {
            let start: String = self.rest.chars().take(3).collect();
            return Err(format!("a group that starts with `({start}`"));
        }
        self.depth += 1;
        if self.depth > MOST_DEEP {
            return Err(format!("more than {MOST_DEEP} groups inside each other"));
        }
        let (steps, empty) = self.alternatives(fold)?;
        self.depth -= 1;
        if !self.eat(")") {
            return Err("a group without its `)`".into());
        }
        Ok(match ahead {
            Some(group) => (closed(group, steps), true),
            None => (steps, empty),
        })
    }

    /// Reads the quantifier after `steps`, if there is one, and repeats them.
    fn quantifier(&mut self, mut steps: Vec<Step>, empty: bool) -> Result<Part, String> {
        let (min, max) = match self.rest.chars().next() {
            Some('?') => (0, 1),
            Some('*') => (0, usize::MAX),
            Some('+') => (1, usize::MAX),
            Some('{') => self.counts()?,
            _ => return Ok((steps, empty)),
        };
        // Oniguruma reads the `+` in `{2}+` as a second quantifier.
        let counts = self.next() == Some('{');
        if counts {
            self.rest = self.rest.split_once('}').expect("counts end with `}`").1;
        }
        let possessive = !counts && self.eat("+");
        if let Some(c) = self.rest.chars().next().filter(|c| "?*+{".contains(*c)) {
            return Err(format!("the quantifier `{c}` after another quantifier"));
        }
        let empty_too = empty || min == 0;
        if let [
            Step::Take {
                min: a @ 1,
                max: b @ 1,
                keep,
                ..
            },
        ] = &mut steps[..]
        {
            (*a, *b, *keep) = (min, max, possessive);
            return Ok((steps, empty_too));
        }
        let endless = max == usize::MAX;
        if max > 1 && empty {
            return Err("a repeated group that may match nothing".into());
        }
        let n = steps.len();
        let more = if endless { 1 } else { max - min };
        fits((min + more).saturating_mul(n + 2))?;
        let mut all = steps.repeat(min);
        for left in (1..=more).rev() {
            // To the end, over this copy and those after it.
            let other = left * (n + 1) + endless as usize;
            all.push(Step::Try { other });
            all.extend(&steps);
        }
        if endless {
            all.push(Step::Again(n + 1));
        }
        if possessive {
            all = closed(Group::Keep, all);
        }
        Ok((all, empty_too))
    }

    /// The numbers of the `{m}`, `{m,}` or `{m,n}` that comes next.
    fn counts(&self) -> Result<(usize, usize), String> {
        let bad = "a `{` that is not `{m}`, `{m,}` or `{m,n}` with numbers up to 100000";
        // Oniguruma's own limit.
        let number = |s: &str| {
            let digits = !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
            let n = s.parse().ok().filter(|&n| digits && n <= 100_000);
            n.ok_or(bad)
        };
        let text = self.rest[1..].split_once('}').ok_or(bad)?.0;
        let (min, max) = match text.split_once(',') {
            None => (number(text)?, number(text)?),
            Some((min, "")) => (number(min)?, usize::MAX),
            Some((min, max)) => (number(min)?, number(max)?),
        };
        match min <= max {
            true => Ok((min, max)),
            false => Err(bad.into()),
        }
    }

    /// Reads a class after its `[`.
    fn class(&mut self, fold: bool) -> Result<Ranges, String> {
        let not = self.eat("^");
        if self.rest.starts_with(']') {
            return Err("a class that starts with `]`".into());
        }
        let mut ranges = Vec::new();
        let mut first = true;
        loop {
            let c = self.next().ok_or("a class without its `]`")?;
            let last = self.rest.starts_with(']');
            let item = match c {
                ']' => break,
                '[' => return Err("a `[` in a class".into()),
                '&' if self.rest.starts_with('&') => return Err("`&&` in a class".into()),
                '-' if !first && !last => {
                    return Err("a `-` in the middle of a class that is no range".into());
                }
                '\\' => self.escape(fold, true)?,
                c => Item::Char(literal(c, fold)?),
            };
            first = false;
            let item = match item {
                Item::Many(ranges) => ranges,
                Item::Char(from) if self.rest.starts_with('-') && !self.rest.starts_with("-]") => {
                    self.next();
                    let to = match self.next().ok_or("a class without its `]`")? {
                        '\\' => match self.escape(fold, true)? {
                            Item::Char(c) => c,
                            Item::Many(_) => {
                                return Err("a range in a class that ends with a class".into());
                            }
                        },
                        '[' => return Err("a `[` in a class".into()),
                        c => literal(c, fold)?,
                    };
                    if from > to {
                        return Err(format!("the range `{from}-{to}`, which is empty"));
                    }
                    vec![from as u32, to as u32 + 1]
                }
                Item::Char(c) => one(c),
            };
            ranges = join(&ranges, &item, |a, b| a || b);
        }
        let ranges = either_case(ranges, fold);
        Ok(if not { other_than(&ranges) } else { ranges })
    }

    /// Reads an escape after its `\`, in a class with `class`.
    fn escape(&mut self, fold: bool, class: bool) -> Result<Item, String> {
        let c = self.next().ok_or("a `\\` at its end")?;
        let ranges = match c {
            'r' => return Ok(Item::Char('\r')),
            'n' => return Ok(Item::Char('\n')),
            't' => return Ok(Item::Char('\t')),
            's' | 'S' => SPACES.to_vec(),
            'd' | 'D' => DIGITS.to_vec(),
            'w' | 'W' => {
                // Oniguruma has these six only outside a class.
                let more = if class { "" } else { "²³¹¼½¾" };
                let more = more.chars().map(one);
                let tables = [&LETTERS[..], &MARKS, &DIGITS, &WORD].map(<[u32]>::to_vec);
                (tables.into_iter().chain(more))
                    .fold(Vec::new(), |all, t| join(&all, &t, |a, b| a || b))
            }
            'p' | 'P' => {
                let name = self.rest.strip_prefix('{').and_then(|r| r.split_once('}'));
                let (name, rest) = name.ok_or(format!("a `\\{c}` without `{{` and `}}`"))?;
                if fold {
                    return Err(format!("`\\{c}{{{name}}}` inside `(?i:`"));
                }
                self.rest = rest;
                property(name).ok_or(format!("the property `\\{c}{{{name}}}`"))?
            }
            c if c.is_ascii() && !c.is_ascii_alphanumeric() => return Ok(Item::Char(c)),
            c => return Err(format!("the escape `\\{c}`")),
        };
        Ok(Item::Many(match c.is_ascii_uppercase() {
            true => other_than(&ranges),
            false => ranges,
        }))
    }
}

/// An error if a pattern of `n` steps is too large.
fn fits(n: usize) -> Result<(), String> {
    match n <= MOST_STEPS {
        true => Ok(()),
        false => Err(format!("more than {MOST_STEPS} steps with its repeats")),
    }
}

/// `steps` as the group `group`.
fn closed(group: Group, steps: Vec<Step>) -> Vec<Step> {
    let close = steps.len() + 1;
    let mut all = vec![Step::Open { group, close }];
    all.extend(steps);
    all.push(Step::Close);
    all
}

/// `c`, which must be ASCII with `fold`. Oniguruma folds letters by all of
/// Unicode, so there `(?i:s)` also matches the long s U+017F and `(?i:k)` the
/// Kelvin sign U+212A. Here they do not.
fn literal(c: char, fold: bool) -> Result<char, String> {
    match c.is_ascii() || !fold {
        true => Ok(c),
        false => Err(format!("`{c}`, which is not ASCII, inside `(?i:`")),
    }
}

fn one(c: char) -> Ranges {
    vec![c as u32, c as u32 + 1]
}

/// With `fold`, `ranges` and the other case of their ASCII letters.
fn either_case(ranges: Ranges, fold: bool) -> Ranges {
    let letters = (0..128u8).filter(|c| fold && c.is_ascii_alphabetic());
    let others = letters.filter(|c| super::within(&ranges, (c ^ 0x20) as char));
    let others: Vec<u8> = others.collect();
    (others.iter()).fold(ranges, |all, &c| join(&all, &one(c as char), |a, b| a || b))
}

/// The characters that are in `a`, in `b` or in both, as `keep` says.
fn join(a: &[u32], b: &[u32], keep: fn(bool, bool) -> bool) -> Ranges {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    while let Some(&at) = a.get(i).into_iter().chain(b.get(j)).min() {
        i += (a.get(i) == Some(&at)) as usize;
        j += (b.get(j) == Some(&at)) as usize;
        // An odd number of bounds so far is inside a range.
        if keep(i % 2 == 1, j % 2 == 1) != (out.len() % 2 == 1) {
            out.push(at);
        }
    }
    out
}

fn other_than(ranges: &[u32]) -> Ranges {
    join(&[0], ranges, |_, b| !b)
}

/// The characters of `\p{name}`.
fn property(name: &str) -> Option<Ranges> {
    let without = |a: &[u32], b: &[u32]| join(a, b, |a, b| a && !b);
    Some(match name {
        "L" => LETTERS.to_vec(),
        "N" => NUMBERS.to_vec(),
        "M" => MARKS.to_vec(),
        "P" => PUNCTUATION.to_vec(),
        "S" => SYMBOLS.to_vec(),
        // `UPPER` has Lt too.
        "Lu" => without(&UPPER, &TITLE),
        "Ll" => LOWER.to_vec(),
        "Lt" => TITLE.to_vec(),
        "Lm" => MODIFIER.to_vec(),
        "Lo" => without(&without(&without(&LETTERS, &UPPER), &LOWER), &MODIFIER),
        _ => return None,
    })
}

// The characters of general categories in `UnicodeData.txt` of Unicode 16.0,
// in the form of the tables in `tokenizer.rs`. A script wrote them from that
// file at unicode.org/Public/16.0.0/ucd. The class of every character is the
// one that tokenizers 0.23.3 gives. The license of the Unicode data is in
// `NOTICE.md`.

/// `\s`, the property White_Space.
#[rustfmt::skip]
static SPACES: [u32; 20] = [
    0x9, 0xE, 0x20, 0x21, 0x85, 0x86, 0xA0, 0xA1, 0x1680, 0x1681, 0x2000,
    0x200B, 0x2028, 0x202A, 0x202F, 0x2030, 0x205F, 0x2060, 0x3000, 0x3001,
];

/// `\p{Lt}`.
#[rustfmt::skip]
static TITLE: [u32; 20] = [
    0x1C5, 0x1C6, 0x1C8, 0x1C9, 0x1CB, 0x1CC, 0x1F2, 0x1F3, 0x1F88, 0x1F90,
    0x1F98, 0x1FA0, 0x1FA8, 0x1FB0, 0x1FBC, 0x1FBD, 0x1FCC, 0x1FCD, 0x1FFC,
    0x1FFD,
];

/// `\p{Lm}`.
#[rustfmt::skip]
static MODIFIER: [u32; 150] = [
    0x2B0, 0x2C2, 0x2C6, 0x2D2, 0x2E0, 0x2E5, 0x2EC, 0x2ED, 0x2EE, 0x2EF, 0x374,
    0x375, 0x37A, 0x37B, 0x559, 0x55A, 0x640, 0x641, 0x6E5, 0x6E7, 0x7F4, 0x7F6,
    0x7FA, 0x7FB, 0x81A, 0x81B, 0x824, 0x825, 0x828, 0x829, 0x8C9, 0x8CA, 0x971,
    0x972, 0xE46, 0xE47, 0xEC6, 0xEC7, 0x10FC, 0x10FD, 0x17D7, 0x17D8, 0x1843,
    0x1844, 0x1AA7, 0x1AA8, 0x1C78, 0x1C7E, 0x1D2C, 0x1D6B, 0x1D78, 0x1D79,
    0x1D9B, 0x1DC0, 0x2071, 0x2072, 0x207F, 0x2080, 0x2090, 0x209D, 0x2C7C,
    0x2C7E, 0x2D6F, 0x2D70, 0x2E2F, 0x2E30, 0x3005, 0x3006, 0x3031, 0x3036,
    0x303B, 0x303C, 0x309D, 0x309F, 0x30FC, 0x30FF, 0xA015, 0xA016, 0xA4F8,
    0xA4FE, 0xA60C, 0xA60D, 0xA67F, 0xA680, 0xA69C, 0xA69E, 0xA717, 0xA720,
    0xA770, 0xA771, 0xA788, 0xA789, 0xA7F2, 0xA7F5, 0xA7F8, 0xA7FA, 0xA9CF,
    0xA9D0, 0xA9E6, 0xA9E7, 0xAA70, 0xAA71, 0xAADD, 0xAADE, 0xAAF3, 0xAAF5,
    0xAB5C, 0xAB60, 0xAB69, 0xAB6A, 0xFF70, 0xFF71, 0xFF9E, 0xFFA0, 0x10780,
    0x10786, 0x10787, 0x107B1, 0x107B2, 0x107BB, 0x10D4E, 0x10D4F, 0x10D6F,
    0x10D70, 0x16B40, 0x16B44, 0x16D40, 0x16D43, 0x16D6B, 0x16D6D, 0x16F93,
    0x16FA0, 0x16FE0, 0x16FE2, 0x16FE3, 0x16FE4, 0x1AFF0, 0x1AFF4, 0x1AFF5,
    0x1AFFC, 0x1AFFD, 0x1AFFF, 0x1E030, 0x1E06E, 0x1E137, 0x1E13E, 0x1E4EB,
    0x1E4EC, 0x1E94B, 0x1E94C,
];

/// `\d`, the category Nd.
#[rustfmt::skip]
static DIGITS: [u32; 142] = [
    0x30, 0x3A, 0x660, 0x66A, 0x6F0, 0x6FA, 0x7C0, 0x7CA, 0x966, 0x970, 0x9E6,
    0x9F0, 0xA66, 0xA70, 0xAE6, 0xAF0, 0xB66, 0xB70, 0xBE6, 0xBF0, 0xC66, 0xC70,
    0xCE6, 0xCF0, 0xD66, 0xD70, 0xDE6, 0xDF0, 0xE50, 0xE5A, 0xED0, 0xEDA, 0xF20,
    0xF2A, 0x1040, 0x104A, 0x1090, 0x109A, 0x17E0, 0x17EA, 0x1810, 0x181A,
    0x1946, 0x1950, 0x19D0, 0x19DA, 0x1A80, 0x1A8A, 0x1A90, 0x1A9A, 0x1B50,
    0x1B5A, 0x1BB0, 0x1BBA, 0x1C40, 0x1C4A, 0x1C50, 0x1C5A, 0xA620, 0xA62A,
    0xA8D0, 0xA8DA, 0xA900, 0xA90A, 0xA9D0, 0xA9DA, 0xA9F0, 0xA9FA, 0xAA50,
    0xAA5A, 0xABF0, 0xABFA, 0xFF10, 0xFF1A, 0x104A0, 0x104AA, 0x10D30, 0x10D3A,
    0x10D40, 0x10D4A, 0x11066, 0x11070, 0x110F0, 0x110FA, 0x11136, 0x11140,
    0x111D0, 0x111DA, 0x112F0, 0x112FA, 0x11450, 0x1145A, 0x114D0, 0x114DA,
    0x11650, 0x1165A, 0x116C0, 0x116CA, 0x116D0, 0x116E4, 0x11730, 0x1173A,
    0x118E0, 0x118EA, 0x11950, 0x1195A, 0x11BF0, 0x11BFA, 0x11C50, 0x11C5A,
    0x11D50, 0x11D5A, 0x11DA0, 0x11DAA, 0x11F50, 0x11F5A, 0x16130, 0x1613A,
    0x16A60, 0x16A6A, 0x16AC0, 0x16ACA, 0x16B50, 0x16B5A, 0x16D70, 0x16D7A,
    0x1CCF0, 0x1CCFA, 0x1D7CE, 0x1D800, 0x1E140, 0x1E14A, 0x1E2F0, 0x1E2FA,
    0x1E4F0, 0x1E4FA, 0x1E5F1, 0x1E5FB, 0x1E950, 0x1E95A, 0x1FBF0, 0x1FBFA,
];

/// What `\w` has besides L, M and Nd: Nl, Pc and the circled and squared
/// letters.
#[rustfmt::skip]
static WORD: [u32; 44] = [
    0x5F, 0x60, 0x16EE, 0x16F1, 0x203F, 0x2041, 0x2054, 0x2055, 0x2160, 0x2183,
    0x2185, 0x2189, 0x24B6, 0x24EA, 0x3007, 0x3008, 0x3021, 0x302A, 0x3038,
    0x303B, 0xA6E6, 0xA6F0, 0xFE33, 0xFE35, 0xFE4D, 0xFE50, 0xFF3F, 0xFF40,
    0x10140, 0x10175, 0x10341, 0x10342, 0x1034A, 0x1034B, 0x103D1, 0x103D6,
    0x12400, 0x1246F, 0x1F130, 0x1F14A, 0x1F150, 0x1F16A, 0x1F170, 0x1F18A,
];

/// `\p{P}`.
#[rustfmt::skip]
static PUNCTUATION: [u32; 396] = [
    0x21, 0x24, 0x25, 0x2B, 0x2C, 0x30, 0x3A, 0x3C, 0x3F, 0x41, 0x5B, 0x5E,
    0x5F, 0x60, 0x7B, 0x7C, 0x7D, 0x7E, 0xA1, 0xA2, 0xA7, 0xA8, 0xAB, 0xAC,
    0xB6, 0xB8, 0xBB, 0xBC, 0xBF, 0xC0, 0x37E, 0x37F, 0x387, 0x388, 0x55A,
    0x560, 0x589, 0x58B, 0x5BE, 0x5BF, 0x5C0, 0x5C1, 0x5C3, 0x5C4, 0x5C6, 0x5C7,
    0x5F3, 0x5F5, 0x609, 0x60B, 0x60C, 0x60E, 0x61B, 0x61C, 0x61D, 0x620, 0x66A,
    0x66E, 0x6D4, 0x6D5, 0x700, 0x70E, 0x7F7, 0x7FA, 0x830, 0x83F, 0x85E, 0x85F,
    0x964, 0x966, 0x970, 0x971, 0x9FD, 0x9FE, 0xA76, 0xA77, 0xAF0, 0xAF1, 0xC77,
    0xC78, 0xC84, 0xC85, 0xDF4, 0xDF5, 0xE4F, 0xE50, 0xE5A, 0xE5C, 0xF04, 0xF13,
    0xF14, 0xF15, 0xF3A, 0xF3E, 0xF85, 0xF86, 0xFD0, 0xFD5, 0xFD9, 0xFDB,
    0x104A, 0x1050, 0x10FB, 0x10FC, 0x1360, 0x1369, 0x1400, 0x1401, 0x166E,
    0x166F, 0x169B, 0x169D, 0x16EB, 0x16EE, 0x1735, 0x1737, 0x17D4, 0x17D7,
    0x17D8, 0x17DB, 0x1800, 0x180B, 0x1944, 0x1946, 0x1A1E, 0x1A20, 0x1AA0,
    0x1AA7, 0x1AA8, 0x1AAE, 0x1B4E, 0x1B50, 0x1B5A, 0x1B61, 0x1B7D, 0x1B80,
    0x1BFC, 0x1C00, 0x1C3B, 0x1C40, 0x1C7E, 0x1C80, 0x1CC0, 0x1CC8, 0x1CD3,
    0x1CD4, 0x2010, 0x2028, 0x2030, 0x2044, 0x2045, 0x2052, 0x2053, 0x205F,
    0x207D, 0x207F, 0x208D, 0x208F, 0x2308, 0x230C, 0x2329, 0x232B, 0x2768,
    0x2776, 0x27C5, 0x27C7, 0x27E6, 0x27F0, 0x2983, 0x2999, 0x29D8, 0x29DC,
    0x29FC, 0x29FE, 0x2CF9, 0x2CFD, 0x2CFE, 0x2D00, 0x2D70, 0x2D71, 0x2E00,
    0x2E2F, 0x2E30, 0x2E50, 0x2E52, 0x2E5E, 0x3001, 0x3004, 0x3008, 0x3012,
    0x3014, 0x3020, 0x3030, 0x3031, 0x303D, 0x303E, 0x30A0, 0x30A1, 0x30FB,
    0x30FC, 0xA4FE, 0xA500, 0xA60D, 0xA610, 0xA673, 0xA674, 0xA67E, 0xA67F,
    0xA6F2, 0xA6F8, 0xA874, 0xA878, 0xA8CE, 0xA8D0, 0xA8F8, 0xA8FB, 0xA8FC,
    0xA8FD, 0xA92E, 0xA930, 0xA95F, 0xA960, 0xA9C1, 0xA9CE, 0xA9DE, 0xA9E0,
    0xAA5C, 0xAA60, 0xAADE, 0xAAE0, 0xAAF0, 0xAAF2, 0xABEB, 0xABEC, 0xFD3E,
    0xFD40, 0xFE10, 0xFE1A, 0xFE30, 0xFE53, 0xFE54, 0xFE62, 0xFE63, 0xFE64,
    0xFE68, 0xFE69, 0xFE6A, 0xFE6C, 0xFF01, 0xFF04, 0xFF05, 0xFF0B, 0xFF0C,
    0xFF10, 0xFF1A, 0xFF1C, 0xFF1F, 0xFF21, 0xFF3B, 0xFF3E, 0xFF3F, 0xFF40,
    0xFF5B, 0xFF5C, 0xFF5D, 0xFF5E, 0xFF5F, 0xFF66, 0x10100, 0x10103, 0x1039F,
    0x103A0, 0x103D0, 0x103D1, 0x1056F, 0x10570, 0x10857, 0x10858, 0x1091F,
    0x10920, 0x1093F, 0x10940, 0x10A50, 0x10A59, 0x10A7F, 0x10A80, 0x10AF0,
    0x10AF7, 0x10B39, 0x10B40, 0x10B99, 0x10B9D, 0x10D6E, 0x10D6F, 0x10EAD,
    0x10EAE, 0x10F55, 0x10F5A, 0x10F86, 0x10F8A, 0x11047, 0x1104E, 0x110BB,
    0x110BD, 0x110BE, 0x110C2, 0x11140, 0x11144, 0x11174, 0x11176, 0x111C5,
    0x111C9, 0x111CD, 0x111CE, 0x111DB, 0x111DC, 0x111DD, 0x111E0, 0x11238,
    0x1123E, 0x112A9, 0x112AA, 0x113D4, 0x113D6, 0x113D7, 0x113D9, 0x1144B,
    0x11450, 0x1145A, 0x1145C, 0x1145D, 0x1145E, 0x114C6, 0x114C7, 0x115C1,
    0x115D8, 0x11641, 0x11644, 0x11660, 0x1166D, 0x116B9, 0x116BA, 0x1173C,
    0x1173F, 0x1183B, 0x1183C, 0x11944, 0x11947, 0x119E2, 0x119E3, 0x11A3F,
    0x11A47, 0x11A9A, 0x11A9D, 0x11A9E, 0x11AA3, 0x11B00, 0x11B0A, 0x11BE1,
    0x11BE2, 0x11C41, 0x11C46, 0x11C70, 0x11C72, 0x11EF7, 0x11EF9, 0x11F43,
    0x11F50, 0x11FFF, 0x12000, 0x12470, 0x12475, 0x12FF1, 0x12FF3, 0x16A6E,
    0x16A70, 0x16AF5, 0x16AF6, 0x16B37, 0x16B3C, 0x16B44, 0x16B45, 0x16D6D,
    0x16D70, 0x16E97, 0x16E9B, 0x16FE2, 0x16FE3, 0x1BC9F, 0x1BCA0, 0x1DA87,
    0x1DA8C, 0x1E5FF, 0x1E600, 0x1E95E, 0x1E960,
];

/// `\p{S}`.
#[rustfmt::skip]
static SYMBOLS: [u32; 472] = [
    0x24, 0x25, 0x2B, 0x2C, 0x3C, 0x3F, 0x5E, 0x5F, 0x60, 0x61, 0x7C, 0x7D,
    0x7E, 0x7F, 0xA2, 0xA7, 0xA8, 0xAA, 0xAC, 0xAD, 0xAE, 0xB2, 0xB4, 0xB5,
    0xB8, 0xB9, 0xD7, 0xD8, 0xF7, 0xF8, 0x2C2, 0x2C6, 0x2D2, 0x2E0, 0x2E5,
    0x2EC, 0x2ED, 0x2EE, 0x2EF, 0x300, 0x375, 0x376, 0x384, 0x386, 0x3F6, 0x3F7,
    0x482, 0x483, 0x58D, 0x590, 0x606, 0x609, 0x60B, 0x60C, 0x60E, 0x610, 0x6DE,
    0x6DF, 0x6E9, 0x6EA, 0x6FD, 0x6FF, 0x7F6, 0x7F7, 0x7FE, 0x800, 0x888, 0x889,
    0x9F2, 0x9F4, 0x9FA, 0x9FC, 0xAF1, 0xAF2, 0xB70, 0xB71, 0xBF3, 0xBFB, 0xC7F,
    0xC80, 0xD4F, 0xD50, 0xD79, 0xD7A, 0xE3F, 0xE40, 0xF01, 0xF04, 0xF13, 0xF14,
    0xF15, 0xF18, 0xF1A, 0xF20, 0xF34, 0xF35, 0xF36, 0xF37, 0xF38, 0xF39, 0xFBE,
    0xFC6, 0xFC7, 0xFCD, 0xFCE, 0xFD0, 0xFD5, 0xFD9, 0x109E, 0x10A0, 0x1390,
    0x139A, 0x166D, 0x166E, 0x17DB, 0x17DC, 0x1940, 0x1941, 0x19DE, 0x1A00,
    0x1B61, 0x1B6B, 0x1B74, 0x1B7D, 0x1FBD, 0x1FBE, 0x1FBF, 0x1FC2, 0x1FCD,
    0x1FD0, 0x1FDD, 0x1FE0, 0x1FED, 0x1FF0, 0x1FFD, 0x1FFF, 0x2044, 0x2045,
    0x2052, 0x2053, 0x207A, 0x207D, 0x208A, 0x208D, 0x20A0, 0x20C1, 0x2100,
    0x2102, 0x2103, 0x2107, 0x2108, 0x210A, 0x2114, 0x2115, 0x2116, 0x2119,
    0x211E, 0x2124, 0x2125, 0x2126, 0x2127, 0x2128, 0x2129, 0x212A, 0x212E,
    0x212F, 0x213A, 0x213C, 0x2140, 0x2145, 0x214A, 0x214E, 0x214F, 0x2150,
    0x218A, 0x218C, 0x2190, 0x2308, 0x230C, 0x2329, 0x232B, 0x242A, 0x2440,
    0x244B, 0x249C, 0x24EA, 0x2500, 0x2768, 0x2794, 0x27C5, 0x27C7, 0x27E6,
    0x27F0, 0x2983, 0x2999, 0x29D8, 0x29DC, 0x29FC, 0x29FE, 0x2B74, 0x2B76,
    0x2B96, 0x2B97, 0x2C00, 0x2CE5, 0x2CEB, 0x2E50, 0x2E52, 0x2E80, 0x2E9A,
    0x2E9B, 0x2EF4, 0x2F00, 0x2FD6, 0x2FF0, 0x3000, 0x3004, 0x3005, 0x3012,
    0x3014, 0x3020, 0x3021, 0x3036, 0x3038, 0x303E, 0x3040, 0x309B, 0x309D,
    0x3190, 0x3192, 0x3196, 0x31A0, 0x31C0, 0x31E6, 0x31EF, 0x31F0, 0x3200,
    0x321F, 0x322A, 0x3248, 0x3250, 0x3251, 0x3260, 0x3280, 0x328A, 0x32B1,
    0x32C0, 0x3400, 0x4DC0, 0x4E00, 0xA490, 0xA4C7, 0xA700, 0xA717, 0xA720,
    0xA722, 0xA789, 0xA78B, 0xA828, 0xA82C, 0xA836, 0xA83A, 0xAA77, 0xAA7A,
    0xAB5B, 0xAB5C, 0xAB6A, 0xAB6C, 0xFB29, 0xFB2A, 0xFBB2, 0xFBC3, 0xFD40,
    0xFD50, 0xFDCF, 0xFDD0, 0xFDFC, 0xFE00, 0xFE62, 0xFE63, 0xFE64, 0xFE67,
    0xFE69, 0xFE6A, 0xFF04, 0xFF05, 0xFF0B, 0xFF0C, 0xFF1C, 0xFF1F, 0xFF3E,
    0xFF3F, 0xFF40, 0xFF41, 0xFF5C, 0xFF5D, 0xFF5E, 0xFF5F, 0xFFE0, 0xFFE7,
    0xFFE8, 0xFFEF, 0xFFFC, 0xFFFE, 0x10137, 0x10140, 0x10179, 0x1018A, 0x1018C,
    0x1018F, 0x10190, 0x1019D, 0x101A0, 0x101A1, 0x101D0, 0x101FD, 0x10877,
    0x10879, 0x10AC8, 0x10AC9, 0x10D8E, 0x10D90, 0x1173F, 0x11740, 0x11FD5,
    0x11FF2, 0x16B3C, 0x16B40, 0x16B45, 0x16B46, 0x1BC9C, 0x1BC9D, 0x1CC00,
    0x1CCF0, 0x1CD00, 0x1CEB4, 0x1CF50, 0x1CFC4, 0x1D000, 0x1D0F6, 0x1D100,
    0x1D127, 0x1D129, 0x1D165, 0x1D16A, 0x1D16D, 0x1D183, 0x1D185, 0x1D18C,
    0x1D1AA, 0x1D1AE, 0x1D1EB, 0x1D200, 0x1D242, 0x1D245, 0x1D246, 0x1D300,
    0x1D357, 0x1D6C1, 0x1D6C2, 0x1D6DB, 0x1D6DC, 0x1D6FB, 0x1D6FC, 0x1D715,
    0x1D716, 0x1D735, 0x1D736, 0x1D74F, 0x1D750, 0x1D76F, 0x1D770, 0x1D789,
    0x1D78A, 0x1D7A9, 0x1D7AA, 0x1D7C3, 0x1D7C4, 0x1D800, 0x1DA00, 0x1DA37,
    0x1DA3B, 0x1DA6D, 0x1DA75, 0x1DA76, 0x1DA84, 0x1DA85, 0x1DA87, 0x1E14F,
    0x1E150, 0x1E2FF, 0x1E300, 0x1ECAC, 0x1ECAD, 0x1ECB0, 0x1ECB1, 0x1ED2E,
    0x1ED2F, 0x1EEF0, 0x1EEF2, 0x1F000, 0x1F02C, 0x1F030, 0x1F094, 0x1F0A0,
    0x1F0AF, 0x1F0B1, 0x1F0C0, 0x1F0C1, 0x1F0D0, 0x1F0D1, 0x1F0F6, 0x1F10D,
    0x1F1AE, 0x1F1E6, 0x1F203, 0x1F210, 0x1F23C, 0x1F240, 0x1F249, 0x1F250,
    0x1F252, 0x1F260, 0x1F266, 0x1F300, 0x1F6D8, 0x1F6DC, 0x1F6ED, 0x1F6F0,
    0x1F6FD, 0x1F700, 0x1F777, 0x1F77B, 0x1F7DA, 0x1F7E0, 0x1F7EC, 0x1F7F0,
    0x1F7F1, 0x1F800, 0x1F80C, 0x1F810, 0x1F848, 0x1F850, 0x1F85A, 0x1F860,
    0x1F888, 0x1F890, 0x1F8AE, 0x1F8B0, 0x1F8BC, 0x1F8C0, 0x1F8C2, 0x1F900,
    0x1FA54, 0x1FA60, 0x1FA6E, 0x1FA70, 0x1FA7D, 0x1FA80, 0x1FA8A, 0x1FA8F,
    0x1FAC7, 0x1FACE, 0x1FADD, 0x1FADF, 0x1FAEA, 0x1FAF0, 0x1FAF9, 0x1FB00,
    0x1FB93, 0x1FB94, 0x1FBF0,
];

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    /// With possessive quantifiers, as tiktoken writes its patterns.
    const POSSESSIVE: [&str; 1] = [
        r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+",
    ];

    /// DeepSeek's three in a row.
    const DEEPSEEK: [&str; 3] = [
        r"\p{N}{1,3}",
        r"[一-龥぀-ゟ゠-ヿ]+",
        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
    ];

    /// The same first two before a pattern like Muse Glimmer's.
    const ROWS: [&str; 3] = [
        r"\p{N}{1,3}",
        r"[一-龥぀-ゟ゠-ヿ]+",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];

    /// Numbers in groups of three from the right.
    const THREES: [&str; 1] = [
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];

    /// The pieces that tokenizers 0.23.3 gives.
    #[test]
    fn splits_as_tokenizers_does() {
        let cases: &[(&[&str], &str, &[&str])] = &[
            (
                &POSSESSIVE,
                "Don'T stop'll 12345, naïve e\u{301}t 漢字かなabc x+=1;\r\n\r\n  end \t",
                &[
                    "Don",
                    "'T",
                    " stop",
                    "'ll",
                    " ",
                    "1",
                    "2",
                    "3",
                    "4",
                    "5",
                    ",",
                    " naïve",
                    " e",
                    "\u{301}t",
                    " 漢字かなabc",
                    " x",
                    "+=",
                    "1",
                    ";\r\n\r\n",
                    " ",
                    " end",
                    " \t",
                ],
            ),
            (
                &POSSESSIVE,
                "'S'Dx ¿Qué? a!!\n",
                &["'S", "'D", "x", " ¿", "Qué", "?", " a", "!!\n"],
            ),
            (
                &DEEPSEEK,
                "Don'T stop'll 12345, naïve e\u{301}t 漢字かなabc x+=1;\r\n\r\n  end \t",
                &[
                    "Don",
                    "'T",
                    " stop",
                    "'ll",
                    " ",
                    "123",
                    "45",
                    ",",
                    " naïve",
                    " e\u{301}t",
                    " ",
                    "漢字かな",
                    "abc",
                    " x",
                    "+=",
                    "1",
                    ";\r\n\r\n",
                    " ",
                    " end",
                    " \t",
                ],
            ),
            (
                &DEEPSEEK,
                "é1234567中文、カナ!foo €5",
                &[
                    "é", "123", "456", "7", "中文", "、", "カナ", "!foo", " €", "5",
                ],
            ),
            (
                &ROWS,
                "Don'T stop'll 12345, naïve e\u{301}t 漢字かなabc x+=1;\r\n\r\n  end \t",
                &[
                    "Don'T",
                    " stop'll",
                    " ",
                    "123",
                    "45",
                    ",",
                    " naïve",
                    " e\u{301}t",
                    " ",
                    "漢字かな",
                    "abc",
                    " x",
                    "+=",
                    "1",
                    ";\r\n\r\n",
                    " ",
                    " end",
                    " \t",
                ],
            ),
            (
                &ROWS,
                "HTTPResponse's iPhone //x\n/",
                &["HTTPResponse's", " i", "Phone", " //", "x", "\n", "/"],
            ),
            (
                &THREES,
                "1 12 1234 12345678 1٣²½",
                &[
                    "1", " ", "12", " ", "1", "234", " ", "12", "345", "678", " ", "1", "٣²½",
                ],
            ),
            (
                &THREES,
                "Don'T stop'll 12345, naïve e\u{301}t 漢字かなabc x+=1;\r\n\r\n  end \t",
                &[
                    "Don",
                    "'T",
                    " stop",
                    "'ll",
                    " ",
                    "12",
                    "345",
                    ",",
                    " naïve",
                    " e\u{301}t",
                    " 漢字かなabc",
                    " x",
                    "+=",
                    "1",
                    ";\r\n\r\n",
                    " ",
                    " end",
                    " \t",
                ],
            ),
            (&[r"a|ab"], "abab", &["a", "b", "a", "b"]),
            (&[r"(?:a|ab)(c|bcd)*"], "abcdabcc", &["abcd", "a", "bcc"]),
            (&[r"(?:a|ab)++c"], "abcaac", &["abc", "aac"]),
            (&[r"(?:ab)?+a"], "abaabb", &["aba", "abb"]),
            (&[r"a?+a|b*+c"], "aaabbcb", &["aa", "a", "bbc", "b"]),
            (&[r"(?:ab){2,3}"], "abababababx", &["ababab", "abab", "x"]),
            (&[r"(?:ab){2,}"], "ababababab ab", &["ababababab", " ab"]),
            (&[r"\d{2}"], "12345", &["12", "34", "5"]),
            (&[r"x*"], "abxxc", &["a", "b", "xx", "c"]),
            (&[r"(?=b)"], "abcb", &["a", "bc", "b"]),
            (&[r"a(?!b(?=c))"], "abcabdaa", &["abc", "a", "bd", "a", "a"]),
            (
                &[r"(?i:[k-m]l|x\-)"],
                "KLMl lkX-",
                &["KL", "Ml", " lk", "X-"],
            ),
            (&[r"(?i:[^b])+"], "aBbc", &["a", "Bb", "c"]),
            (&[r"\w+"], "a_1²ⓐ‿é!", &["a_1²ⓐ‿é", "!"]),
            (&[r"[\w]+"], "a_1²ⓐ‿é!", &["a_1", "²", "ⓐ‿é", "!"]),
            (&[r"[^\W\d]+"], "ab12_c", &["ab", "12", "_c"]),
            (&[r"\D+|\S"], "a 1٣²", &["a ", "1", "٣", "²"]),
            (&[r"[\p{Lu}\p{Lt}]+"], "ABǅaʰª", &["ABǅ", "aʰª"]),
            (&[r"\p{Lm}\p{Lo}|\p{Lt}"], "ʰªǅª", &["ʰª", "ǅ", "ª"]),
            (&[r"[\P{S}]"], "+€a", &["+€", "a"]),
            (&[r"\p{P}+|\P{M}"], "¿!e\u{301}", &["¿!", "e", "\u{301}"]),
            (&[r"[-a\]\\]+"], "b-a]\\c", &["b", "-a]\\", "c"]),
        ];
        for (patterns, text, want) in cases {
            let patterns: Vec<Pattern> = (patterns.iter())
                .map(|p| Pattern::new(p).unwrap())
                .collect();
            assert_eq!(pieces(&patterns, text), *want, "{text:?}");
        }
    }

    /// The word functions of the known patterns are faster and give the same.
    #[test]
    fn the_known_patterns_split_as_their_functions_do() {
        const GPT2_PATTERN: &str =
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
        type Known<'a> = (&'a [&'a str], fn(&str) -> usize);
        let known: [Known; 7] = [
            (&[GPT2_PATTERN], word_len),
            (&[QWEN2_PATTERN], |s| qwen2_word_len(s, 1, false)),
            (&[LLAMA3_PATTERN], |s| qwen2_word_len(s, 3, false)),
            (&[QWEN35_PATTERN], |s| qwen2_word_len(s, 1, true)),
            (&[CASED_PATTERN], |s| cased_word_len(s, 3, true)),
            (&[NEMOTRON3_PATTERN], |s| cased_word_len(s, 1, false)),
            (&GROUPS_PATTERNS, groups_word_len),
        ];
        let chars: Vec<char> = "'aa'bsStTrRelLvVdDm' \u{a0}\u{3000}\t\r\n\n\u{85}01٣²Ⅷ.,!/$€_-\
                                éÉßǅʰª漢かア\u{301}\u{93f}\u{20dd}😀\u{200d}\u{323b0}"
            .chars()
            .collect();
        let mut seed = 1u32;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as usize % n
        };
        for (patterns, word_len) in known {
            let compiled: Vec<Pattern> = (patterns.iter())
                .map(|p| Pattern::new(p).unwrap())
                .collect();
            for _ in 0..3000 {
                let n = next(16);
                let text: String = (0..n).map(|_| chars[next(chars.len())]).collect();
                let (mut words, mut rest) = (Vec::new(), &text[..]);
                while !rest.is_empty() {
                    let (word, r) = rest.split_at(word_len(rest));
                    words.push(word);
                    rest = r;
                }
                assert_eq!(pieces(&compiled, &text), words, "{patterns:?} {text:?}");
            }
        }
    }

    #[test]
    fn a_long_run_does_not_overflow_the_stack() {
        let run = "a".repeat(1_000_000);
        for pattern in [
            r"\p{L}+",
            r"(?:a|b)+",
            r"(?:aa?)++",
            r"(?=(?:a|b)*)a+",
            r"\p{Lu}*a+",
        ] {
            assert_eq!(Pattern::new(pattern).unwrap().at(&run), Some(run.len()));
        }
        assert_eq!(Pattern::new(r"(?:a|b)+c").unwrap().at(&run), None);
    }

    /// Each of these would try for years.
    #[test]
    fn a_pattern_that_tries_too_long_stops() {
        let text = format!("b{}", "a".repeat(200));
        for pattern in [r"b|(?:a|aa)+c", r"b|(?:(?:a|a)(?:a|a))+c"] {
            let pattern = [Pattern::new(pattern).unwrap()];
            assert_eq!(pieces(&pattern, &text), ["b", &text[1..]]);
        }
        let empty = format!("{}c", "(?:|)".repeat(60));
        assert!(!Pattern::new(&empty).unwrap().covers());
    }

    #[test]
    fn knows_the_patterns_that_match_every_character() {
        let covers = |p: &str| Pattern::new(p).unwrap().covers();
        for p in [
            QWEN2_PATTERN,
            CASED_PATTERN,
            THREES[0],
            r"\s|\S+",
            r"a++|[^a]",
        ] {
            assert!(covers(p), "{p}");
        }
        // The last two match an `a` alone but not in `abb`.
        for p in [
            ROWS[0],
            DEEPSEEK[2],
            r"\S+",
            r"[^中]",
            r"\s*\S*",
            r"a(?!b)|[^a]",
            r"(?:ab)?+a|[^a]",
        ] {
            assert!(!covers(p), "{p}");
        }
    }

    #[test]
    fn names_what_it_does_not_read() {
        for (pattern, want) in [
            (r"a|.", "`.` where"),
            (r"^a", "`^` where"),
            (r"a|*", "`*` where"),
            (r"a+?", "the quantifier `?` after"),
            (r"a{2}+", "the quantifier `+` after"),
            (r"a{,2}", "a `{` that is not"),
            (r"a{3,2}", "a `{` that is not"),
            (r"a{2", "a `{` that is not"),
            (r"(?<=a)b", "a group that starts with `(?<=`"),
            (r"(?i)a", "a group that starts with `(?i)`"),
            (r"(a", "a group without its `)`"),
            (r"a)", "a `)` without a group"),
            (r"(?:a*)+", "a repeated group that may match nothing"),
            (r"\bword", "the escape `\\b`"),
            (r"\p{Han}+", "the property `\\p{Han}`"),
            (r"\pL", "a `\\p` without"),
            (r"(?i:\p{Lu})", "`\\p{Lu}` inside `(?i:`"),
            (r"(?i:é)", "`é`, which is not ASCII"),
            (r"[a-z&&[^b]]", "`&&` in a class"),
            (r"[[:alpha:]]", "a `[` in a class"),
            (r"[\w-z]", "a `-` in the middle"),
            (r"[z-a]", "the range `z-a`"),
            (r"[a", "a class without its `]`"),
            (r"(?:(?:ab){1000}){1000}", "more than 10000 steps"),
            (&"(".repeat(1000), "more than 100 groups"),
            (&"a".repeat(20_001), "more than 20000 bytes"),
        ] {
            let e = Pattern::new(pattern).unwrap_err();
            assert!(e.starts_with(want), "{e}");
        }
    }

    /// The numbers of characters in `UnicodeData.txt`.
    #[test]
    fn the_tables_are_those_of_unicode_16() {
        let len = |r: &[u32]| r.chunks(2).map(|r| r[1] - r[0]).sum::<u32>();
        for (name, count) in [
            ("L", 141_028),
            ("N", 1911),
            ("M", 2501),
            ("P", 855),
            ("S", 8514),
            ("Lu", 1858),
            ("Ll", 2258),
            ("Lt", 31),
            ("Lm", 404),
            ("Lo", 136_477),
        ] {
            let ranges = property(name).unwrap();
            assert!(ranges.is_sorted_by(|a, b| a < b), "{name}");
            assert_eq!(len(&ranges), count, "{name}");
        }
        for (ranges, count) in [(&DIGITS[..], 760), (&WORD, 376), (&SPACES, 25)] {
            assert!(ranges.is_sorted_by(|a, b| a < b));
            assert_eq!(len(ranges), count);
        }
        let space = |c: &char| super::super::within(&SPACES, *c);
        assert!(('\0'..=char::MAX).all(|c| space(&c) == c.is_whitespace()));
    }
}
