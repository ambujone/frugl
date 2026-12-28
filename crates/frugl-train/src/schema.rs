//! What a reply may be when a request gives a JSON Schema or tools: an
//! automaton that reads the reply a byte at a time.
//!
//! JSON of a schema that does not refer to itself nests only as deep as the
//! schema, so a finite automaton reads it and no stack is needed. The JSON has the
//! spaces that Python's `json.dumps` writes and the members of an object in
//! the order of the schema, as chat templates show JSON to a model.

use crate::Template;
use crate::chat::written;
use crate::json::{Json, quote, start_of};
use crate::limits::count;
use std::collections::HashSet;
use std::ops::Range;

/// The members of a schema that say nothing about what is valid.
const NOTES: [&str; 11] = [
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
    "strict",
    "$schema",
    "$id",
    "$comment",
];

/// The parts of a schema that say what is valid and that frugl reads.
const RULES: [&str; 20] = [
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "anyOf",
    "$ref",
    "$defs",
    "definitions",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
];

/// Those of them that bound a number.
const BOUNDS: [&str; 4] = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"];

/// Those that say how long a text or a list is, or what a text is like.
const LIMITS: [&str; 5] = ["minLength", "maxLength", "pattern", "minItems", "maxItems"];

/// How deep a schema nests, with what its `$ref`s name.
const MAX_DEPTH: usize = 64;

/// The most ways in which one value may match a schema.
const MAX_WAYS: usize = 256;

/// How deep lists and objects nest in a value that a schema leaves open.
const OPEN_DEPTH: usize = 3;

/// The most digits of an integer, and of each part of a number. An integer
/// of so many fits in 64 bits.
const DIGITS: usize = 18;

/// The most values in a schema, with the lists and objects around them.
const MAX_PARTS: usize = 1 << 14;

/// The most states of an automaton, and the most steps between them.
pub(crate) const MAX_STATES: usize = 1 << 18;
pub(crate) const MAX_STEPS: usize = 1 << 20;

const CALL: &str = "<tool_call>";
/// How a call starts in tags, after [`CALL`] and a newline.
pub(crate) const BARE: &str = "<function=";
const CALL_END: &str = "</tool_call>";
/// The end of an argument as Qwen 3.5 and later write it.
const END: &str = "</parameter>";

/// Which tools a reply may call.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub enum Choice {
    /// Any or none, as the model chooses.
    #[default]
    Auto,
    /// One of them.
    Required,
    /// The one of this name.
    Named(String),
}

/// What a request asks a reply to keep to.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Shape {
    /// The JSON Schema of the content.
    pub schema: Option<Json>,
    pub choice: Choice,
    /// Whether a reply that chooses to call tools calls at most one.
    pub one_call: bool,
}

/// A nondeterministic automaton over bytes. State 0 is the start.
#[derive(Clone, PartialEq, Debug, Default)]
pub(crate) struct Automaton {
    pub states: Vec<State>,
    /// The steps of all states, as a list for each would take many times the
    /// memory.
    pub steps: Vec<Step>,
    /// How many states were built and are not among them.
    pub lost: usize,
}

#[derive(Clone, PartialEq, Debug)]
pub(crate) struct State {
    /// The last step from here, or [`NONE`].
    step: u32,
    /// Whether the reply may end here.
    pub ends: bool,
    /// Whether the reply is free text here, which may have special tokens.
    pub free: bool,
}

/// No step.
const NONE: u32 = u32::MAX;

impl Default for State {
    fn default() -> State {
        State {
            step: NONE,
            ends: false,
            free: false,
        }
    }
}

/// A step to the state `to` with a byte from `first` to `last`, or with none if
/// `first` is above `last`.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Step {
    first: u8,
    last: u8,
    to: u32,
    /// The step from the same state that was added before this one.
    before: u32,
}

/// What to do with the parts of a schema that frugl does not know.
#[derive(Copy, Clone, PartialEq)]
enum Unknown {
    /// Say so.
    Refuse,
    /// Allow any JSON there.
    Open,
}

pub(crate) type Built = Result<u32, String>;

/// Where a schema stands in the one that a request gives.
#[derive(Clone)]
struct Within<'a> {
    unknown: Unknown,
    /// The whole schema, of which a `$ref` names a part.
    root: &'a Json,
    /// The `$ref`s that lead here.
    refs: Vec<&'a str>,
    depth: usize,
}

impl<'a> Within<'a> {
    fn new(root: &'a Json, unknown: Unknown) -> Within<'a> {
        Within {
            unknown,
            root,
            refs: Vec::new(),
            depth: 0,
        }
    }

    fn deeper(&self) -> Result<Within<'a>, String> {
        let depth = self.depth + 1;
        match depth > MAX_DEPTH {
            true => Err("the schema nests too deeply".into()),
            false => Ok(Within {
                depth,
                ..self.clone()
            }),
        }
    }
}

/// One of the ways in which a value may match a schema.
enum Way<'a> {
    /// It is one of these.
    Values(Vec<&'a Json>),
    /// It has this type and what the schema says of values of the type.
    Type(&'a str, &'a Json),
    Any,
}

impl Way<'_> {
    /// Whether it takes any text.
    fn is_text(&self) -> bool {
        matches!(self, Way::Any | Way::Type("string", _))
    }
}

type Ways<'a> = Vec<(Way<'a>, Within<'a>)>;

impl Automaton {
    /// The automaton of the replies that keep to `shape`, with calls of
    /// `tools` as `template` writes them. `None` if any reply does.
    pub fn new(
        template: &Template,
        tools: &[String],
        shape: &Shape,
    ) -> Result<Option<Automaton>, String> {
        let mut a = Automaton::default();
        let start = a.state();
        // A reply that has to call a tool has no content.
        let content = tools.is_empty() || shape.choice == Choice::Auto;
        if let Some(schema) = shape.schema.as_ref().filter(|_| content) {
            small(schema)?;
            let end = a.value(start, schema, &Within::new(schema, Unknown::Refuse))?;
            a.states[end as usize].ends = true;
        }
        if !tools.is_empty() {
            // Free text, or the schema, comes before calls only if the
            // model may also not call a tool.
            let free = shape.choice == Choice::Auto && shape.schema.is_none();
            // Models of Qwen 3.5's kind often leave `<tool_call>` out. A line
            // that goes on as a call does is one too.
            let line = format!("\n{BARE}");
            let ends = match template.tags() {
                Some(_) => vec![CALL.as_bytes(), line.as_bytes()],
                None => vec![CALL.as_bytes()],
            };
            let (text, after) = match free {
                // The reply starts a line.
                true => a.until_one(start, b"\n", &ends),
                false => (start..start, vec![a.text(start, CALL)]),
            };
            for s in text.clone() {
                a.states[s as usize].ends = true;
                a.states[s as usize].free = true;
            }
            let (text, open, bare) = (text.start, after[0], after.get(1));
            let close = a.state();
            let tools: Vec<Json> = (tools.iter())
                .map(|t| Json::parse(t.as_bytes()))
                .collect::<Result<_, _>>()?;
            let mut calls = Vec::new();
            for tool in &tools {
                let f = tool.get("function").unwrap_or(tool);
                let name = (f.get("name").and_then(Json::as_str)).ok_or("a tool has no `name`")?;
                if matches!(&shape.choice, Choice::Named(n) if n != name) {
                    continue;
                }
                let at = a.word(open, &opening(template, name))?;
                if let Some(&bare) = bare {
                    let named = a.word(bare, &format!("{name}>\n"))?;
                    a.skip(named, at);
                }
                calls.push((f, name, at));
            }
            if let (Choice::Named(n), true) = (&shape.choice, calls.is_empty()) {
                return Err(format!("`tools` has no tool {}", start_of(n)));
            }
            // The size of the others does not make a strict tool too large.
            calls.sort_by_key(|c| !strict(c.0));
            // Where the arguments of a tool that is too large start. They may
            // be any. Built first, as the tools can take all the room.
            let any = a.state();
            let end = a.arguments(any, template, &Json::Obj(Vec::new()))?;
            a.skip(end, close);
            // The states built for tools that were too large, which takes time.
            let mut spent = 0;
            for (f, name, at) in calls {
                let size = a.size();
                if strict(f) || spent <= MAX_STATES {
                    match a.arguments(at, template, f) {
                        Ok(end) => {
                            a.skip(end, close);
                            continue;
                        }
                        Err(e) if strict(f) => {
                            return Err(format!("the tool {}: {e}", start_of(name)));
                        }
                        Err(_) => {}
                    }
                }
                spent += a.states.len() - size.0;
                a.back_to(size);
                a.states[at as usize] = State::default();
                a.skip(at, any);
            }
            match free && !shape.one_call {
                true => a.skip(close, text),
                false => a.states[close as usize].ends = true,
            }
        } else if shape.schema.is_none() {
            return Ok(None);
        }
        a.states.shrink_to_fit();
        a.steps.shrink_to_fit();
        Ok(Some(a))
    }

    fn fits(&self) -> Result<(), String> {
        self.takes(0)
    }

    /// Says so if `more` states are too many.
    fn takes(&self, more: usize) -> Result<(), String> {
        let states = self.states.len().saturating_add(more);
        match states > MAX_STATES || self.steps.len() > MAX_STEPS {
            true => Err("the schema is too large".into()),
            false => Ok(()),
        }
    }

    /// How many states and steps it has, for [`Automaton::back_to`].
    pub(crate) fn size(&self) -> (usize, usize) {
        (self.states.len(), self.steps.len())
    }

    /// Forgets what was built since it had this [`Automaton::size`]. A state
    /// from before that has new steps has to be made new.
    pub(crate) fn back_to(&mut self, (states, steps): (usize, usize)) {
        self.lost += self.states.len() - states;
        self.states.truncate(states);
        self.steps.truncate(steps);
    }

    /// The most bytes that it takes.
    pub(crate) const MOST: usize = size_of::<State>() * MAX_STATES + size_of::<Step>() * MAX_STEPS;

    /// The bytes that it takes.
    pub(crate) fn memory(&self) -> usize {
        size_of::<State>() * self.states.capacity() + size_of::<Step>() * self.steps.capacity()
    }

    fn steps(&self, from: u32) -> impl Iterator<Item = &Step> {
        let step = |i: u32| self.steps.get(i as usize);
        std::iter::successors(step(self.states[from as usize].step), move |s| {
            step(s.before)
        })
    }

    /// The states that no byte leads to from `from`.
    pub(crate) fn skips(&self, from: u32) -> impl Iterator<Item = u32> {
        self.steps(from).filter(|s| s.first > s.last).map(|s| s.to)
    }

    /// The states that the bytes from the first to the second lead to from
    /// `from`.
    pub(crate) fn bytes(&self, from: u32) -> impl Iterator<Item = (u8, u8, u32)> {
        let steps = self.steps(from).filter(|s| s.first <= s.last);
        steps.map(|s| (s.first, s.last, s.to))
    }

    pub(crate) fn state(&mut self) -> u32 {
        self.states.push(State::default());
        self.states.len() as u32 - 1
    }

    pub(crate) fn skip(&mut self, from: u32, to: u32) {
        self.byte(from, 1, 0, to);
    }

    pub(crate) fn byte(&mut self, from: u32, first: u8, last: u8, to: u32) {
        let at = &mut self.states[from as usize].step;
        let before = std::mem::replace(at, self.steps.len() as u32);
        self.steps.push(Step {
            first,
            last,
            to,
            before,
        });
    }

    /// Reads `text` after `from`. Returns the state after it, as the
    /// functions below do.
    pub(crate) fn text(&mut self, from: u32, text: &str) -> u32 {
        text.bytes().fold(from, |at, b| {
            let next = self.state();
            self.byte(at, b, b, next);
            next
        })
    }

    /// Reads `text` that a request gives, which can be of any length.
    fn word(&mut self, from: u32, text: &str) -> Built {
        self.takes(text.len())?;
        Ok(self.text(from, text))
    }

    /// Reads any bytes up to the first `end` and that. Returns the state
    /// after it.
    fn until(&mut self, from: u32, end: &[u8]) -> u32 {
        self.until_one(from, b"", &[end]).1[0]
    }

    /// Reads any bytes up to the first of `ends`, none of which is in another,
    /// and that, as if `before` came before them. Returns the states before an
    /// end, of which the first is where none has begun, and those after each.
    fn until_one(&mut self, from: u32, before: &[u8], ends: &[&[u8]]) -> (Range<u32>, Vec<u32>) {
        // In the state of each of these the last bytes are the start of an end.
        let mut starts: Vec<&[u8]> = Vec::new();
        for end in ends {
            for i in 0..end.len() {
                if !starts.contains(&&end[..i]) {
                    starts.push(&end[..i]);
                }
            }
        }
        let first = self.states.len() as u32;
        let after = first + starts.len() as u32;
        for _ in 0..starts.len() + ends.len() {
            self.state();
        }
        let to = |seen: &[u8]| {
            let ended = ends.iter().position(|end| seen.ends_with(end));
            let longest = (starts.iter().enumerate())
                .filter(|(_, start)| seen.ends_with(start))
                .max_by_key(|(_, start)| start.len());
            ended.map_or(first + longest.unwrap().0 as u32, |i| after + i as u32)
        };
        self.skip(from, to(before));
        for (i, start) in starts.iter().enumerate() {
            // Another byte than these begins no end and goes on with none.
            let mut marks: Vec<u8> = ends.concat();
            marks.sort_unstable();
            marks.dedup();
            let mut low = 0;
            for b in marks {
                if b > low {
                    self.byte(first + i as u32, low, b - 1, first);
                }
                self.byte(first + i as u32, b, b, to(&[start, &[b][..]].concat()));
                low = b + 1;
            }
            self.byte(first + i as u32, low, 255, first);
        }
        (first..after, (after..after + ends.len() as u32).collect())
    }

    /// Reads a JSON string of UTF-8 text.
    fn string(&mut self, from: u32) -> u32 {
        let body = self.text(from, "\"");
        let end = self.text(body, "\"");
        for (first, last) in [(0x20, 0x21), (0x23, 0x5b), (0x5d, 0x7f)] {
            self.byte(body, first, last, body);
        }
        let escape = self.text(body, "\\");
        for b in *b"\"\\/bfnrt" {
            self.byte(escape, b, b, body);
        }
        self.past_ascii(body, body, true);
        end
    }

    /// Reads a character of UTF-8 text that is not ASCII between two states.
    /// Those that end a line, U+2028 and U+2029, only if `lines` is set.
    pub(crate) fn past_ascii(&mut self, from: u32, to: u32, lines: bool) {
        // The states with one, two and three bytes of a character to come.
        let [one, two, three] = [(); 3].map(|_| self.state());
        self.byte(one, 0x80, 0xbf, to);
        self.byte(two, 0x80, 0xbf, one);
        self.byte(three, 0x80, 0xbf, two);
        self.byte(from, 0xc2, 0xdf, one);
        self.byte(from, 0xe1, 0xe1, two);
        self.byte(from, 0xe3, 0xec, two);
        self.byte(from, 0xee, 0xef, two);
        self.byte(from, 0xf1, 0xf3, three);
        // The first bytes after which not every second byte is UTF-8.
        for (b, first, last, next) in [
            (0xe0, 0xa0, 0xbf, one),
            (0xe2, 0x80 + u8::from(!lines), 0xbf, one),
            (0xed, 0x80, 0x9f, one),
            (0xf0, 0x90, 0xbf, two),
            (0xf4, 0x80, 0x8f, two),
        ] {
            let second = self.state();
            self.byte(from, b, b, second);
            self.byte(second, first, last, next);
            if (b, lines) == (0xe2, false) {
                let third = self.state();
                self.byte(second, 0x80, 0x80, third);
                self.byte(third, 0x80, 0xa7, to);
                self.byte(third, 0xaa, 0xbf, to);
            }
        }
    }

    /// Reads from 1 to `most` digits.
    fn digits(&mut self, from: u32, most: usize) -> u32 {
        let end = self.state();
        let mut at = from;
        for _ in 0..most {
            let next = self.state();
            self.byte(at, b'0', b'9', next);
            self.skip(next, end);
            at = next;
        }
        end
    }

    fn integer(&mut self, from: u32) -> u32 {
        let start = self.text(from, "-");
        self.skip(from, start);
        let end = self.text(start, "0");
        let first = self.state();
        self.byte(start, b'1', b'9', first);
        self.skip(first, end);
        let more = self.digits(first, DIGITS - 1);
        self.skip(more, end);
        end
    }

    /// Reads an integer from `least` to `most`.
    fn integer_within(&mut self, from: u32, least: i64, most: i64) -> u32 {
        let end = self.state();
        if most >= 0 {
            self.whole_within(from, least.max(0), most, end);
        }
        if least < 0 {
            let minus = self.text(from, "-");
            self.whole_within(minus, (-most).max(1), -least, end);
        }
        end
    }

    /// Reads a whole number from `least` to `most`, neither below 0, up to
    /// the state `end`.
    fn whole_within(&mut self, from: u32, least: i64, most: i64, end: u32) {
        let length = |n: i64| n.to_string().len() as u32;
        for n in length(least)..=length(most) {
            let shortest = if n == 1 { 0 } else { 10_i64.pow(n - 1) };
            let first = least.max(shortest).to_string();
            let last = most.min(10_i64.pow(n) - 1).to_string();
            self.digits_within(from, first.as_bytes(), last.as_bytes(), end);
        }
    }

    /// Reads as many digits as `first` and `last` have, from the one to the
    /// other, up to the state `end`.
    fn digits_within(&mut self, from: u32, first: &[u8], last: &[u8], end: u32) {
        let (Some((&a, first)), Some((&b, last))) = (first.split_first(), last.split_first())
        else {
            return self.skip(from, end);
        };
        let next = self.state();
        let (zeros, nines) = (vec![b'0'; first.len()], vec![b'9'; first.len()]);
        if a == b || (first, last) == (&zeros, &nines) {
            self.byte(from, a, b, next);
            return self.digits_within(next, first, last, end);
        }
        // After the least and the greatest digit the rest has a bound, and
        // after those between them it has none.
        self.byte(from, a, a, next);
        self.digits_within(next, first, &nines, end);
        if a + 1 < b {
            let next = self.state();
            self.byte(from, a + 1, b - 1, next);
            self.digits_within(next, &zeros, &nines, end);
        }
        let next = self.state();
        self.byte(from, b, b, next);
        self.digits_within(next, &zeros, last, end);
    }

    fn number(&mut self, from: u32) -> u32 {
        let whole = self.integer(from);
        let point = self.text(whole, ".");
        let fraction = self.digits(point, DIGITS);
        self.skip(whole, fraction);
        let e = self.state();
        self.byte(fraction, b'e', b'e', e);
        self.byte(fraction, b'E', b'E', e);
        let sign = self.state();
        self.skip(e, sign);
        self.byte(e, b'+', b'+', sign);
        self.byte(e, b'-', b'-', sign);
        let end = self.digits(sign, 2);
        self.skip(fraction, end);
        end
    }

    /// Reads a number without bounds, an integer if `kind` says so.
    fn any_number(&mut self, from: u32, kind: &str) -> u32 {
        match kind {
            "integer" => self.integer(from),
            _ => self.number(from),
        }
    }

    /// Reads a number within `b`, as an integer or with a fraction that is not
    /// 0. `None` if there is none.
    fn number_within(&mut self, from: u32, b: &Bounds) -> Option<u32> {
        if b.low.of > b.high.of {
            return None;
        }
        let end = self.state();
        // Up to 0, 1, 2 and more digits, first any and then with one above 0.
        let mut free = [vec![end], vec![self.state()]];
        for _ in 0..DIGITS {
            let (any, some) = (self.state(), self.state());
            let (last, zero) = (free[0][free[0].len() - 1], free[1][free[1].len() - 1]);
            self.skip(any, end);
            self.byte(any, b'0', b'9', last);
            self.byte(some, b'0', b'0', zero);
            self.byte(some, b'1', b'9', last);
            free[0].push(any);
            free[1].push(some);
        }
        let mut some = false;
        if b.high.of > 0.0 {
            let low = Edge::new(b.low.of.max(0.0), b.low.open);
            some |= self.fractions(from, &low, &b.high, &free);
        }
        if b.low.of < 0.0 {
            let minus = self.text(from, "-");
            let high = Edge::new((-b.high.of).max(0.0), b.high.open);
            some |= self.fractions(minus, &high, &Edge::new(-b.low.of, b.low.open), &free);
        }
        if b.least <= b.most {
            let integer = self.integer_within(from, b.least, b.most);
            self.skip(integer, end);
            some = true;
        }
        some.then_some(end)
    }

    /// Reads a number that is no integer from `low` to `high`, neither below
    /// 0, and says whether there is one. `free` is that of `fraction`.
    fn fractions(&mut self, from: u32, low: &Edge, high: &Edge, free: &[Vec<u32>; 2]) -> bool {
        let ((a, least), (b, most)) = (low.digits(), high.digits());
        // Without digits the fraction is 0, which is an integer.
        let open = low.open || least.is_empty();
        let whole = self.text(from, &format!("{a}."));
        if a == b {
            return self.fraction(
                whole,
                (&least, open),
                Some((&most, high.open)),
                DIGITS,
                free,
            );
        }
        let mut some = self.fraction(whole, (&least, open), None, DIGITS, free);
        if a + 1 < b {
            let whole = self.state();
            self.whole_within(from, a + 1, b - 1, whole);
            let point = self.text(whole, ".");
            some |= self.fraction(point, (b"", true), None, DIGITS, free);
        }
        let whole = self.text(from, &format!("{b}."));
        some | self.fraction(whole, (b"", true), Some((&most, high.open)), DIGITS, free)
    }

    /// Reads up to `left` more digits of a fraction and says whether there is
    /// one. It is not below the digits `least` and not above those of `most`, if
    /// there are any, and not equal to one that comes with true. `free` has the
    /// states that read what has no bounds, by whether a digit has to be above 0
    /// and by how many are left. The first of them is the end.
    fn fraction(
        &mut self,
        from: u32,
        (least, above): (&[u8], bool),
        most: Option<(&[u8], bool)>,
        left: usize,
        free: &[Vec<u32>; 2],
    ) -> bool {
        if least.is_empty() && most.is_none() {
            self.skip(from, free[usize::from(above)][left]);
            return left > 0 || !above;
        }
        let zero = |digits: &[u8]| digits.iter().all(|&d| d == b'0');
        if left == 0 || (above && most.is_some_and(|m| zero(m.0))) {
            return false;
        }
        let split = |digits: &'_ [u8]| digits.split_first().map_or(b'0', |d| *d.0);
        let (a, b) = (split(least), most.map_or(b':', |m| split(m.0)));
        let least = least.get(1..).unwrap_or_default();
        let most = most.map(|(m, below)| (m.get(1..).unwrap_or_default(), below));
        let mut some = false;
        let mut go = |first, last, low: (&[u8], bool), high: Option<(&[u8], bool)>| {
            let next = self.state();
            self.byte(from, first, last, next);
            if !low.1 && zero(low.0) && high.is_none_or(|(m, below)| !below || !zero(m)) {
                self.skip(next, free[0][0]);
                some = true;
            }
            some |= self.fraction(next, low, high, left - 1, free);
        };
        if a < b {
            go(a, a, (least, above), None);
        }
        if a + 1 < b {
            go(a + 1, b - 1, (b"", false), None);
        }
        match most {
            Some(_) if a == b => go(a, a, (least, above), most),
            Some(_) if a < b => go(b, b, (b"", false), most),
            _ => {}
        }
        some
    }

    /// Reads one of `texts`.
    fn one_of(&mut self, from: u32, texts: impl IntoIterator<Item = String>) -> Built {
        let end = self.state();
        for t in texts {
            let at = self.word(from, &t)?;
            self.skip(at, end);
        }
        Ok(end)
    }

    /// Reads from `least` to `most` of what `item` reads between `open` and
    /// `close`.
    fn list(
        &mut self,
        from: u32,
        open: &str,
        close: &str,
        (least, most): (usize, Option<usize>),
        item: &mut dyn FnMut(&mut Automaton, u32) -> Built,
    ) -> Built {
        let start = self.text(from, open);
        let end = self.state();
        if least == 0 {
            let last = self.text(start, close);
            self.skip(last, end);
        }
        // Where the next item starts. Those that a limit counts have states of
        // their own.
        let mut first = start;
        for n in 1..=most.unwrap_or(least.saturating_sub(1)) {
            self.room()?;
            let after = item(self, first)?;
            if n >= least {
                let last = self.text(after, close);
                self.skip(last, end);
            }
            if most != Some(n) {
                first = self.text(after, ", ");
            }
        }
        if most.is_none() {
            let again = self.state();
            self.skip(first, again);
            let after = item(self, again)?;
            let last = self.text(after, close);
            self.skip(last, end);
            let next = self.text(after, ", ");
            self.skip(next, again);
        }
        Ok(end)
    }

    /// Reads any JSON value, with lists and objects in it up to `depth`.
    fn open(&mut self, from: u32, depth: usize) -> Built {
        let end = self.one_of(from, ["true", "false", "null"].map(String::from))?;
        let string = self.string(from);
        self.skip(string, end);
        let number = self.number(from);
        self.skip(number, end);
        if depth > 0 {
            let list = self.list(from, "[", "]", (0, None), &mut |a, at| {
                a.open(at, depth - 1)
            })?;
            self.skip(list, end);
            let object = self.open_object(from, &mut |a, at| a.open(at, depth - 1))?;
            self.skip(object, end);
        }
        Ok(end)
    }

    /// Reads an object with any names, whose values `value` reads.
    fn open_object(
        &mut self,
        from: u32,
        value: &mut dyn FnMut(&mut Automaton, u32) -> Built,
    ) -> Built {
        self.list(from, "{", "}", (0, None), &mut |a, at| {
            let key = a.string(at);
            let at = a.text(key, ": ");
            value(a, at)
        })
    }

    /// Reads a value of `schema`.
    fn value(&mut self, from: u32, schema: &Json, within: &Within) -> Built {
        let end = self.state();
        for (way, within) in ways(schema, within)? {
            // A few `$ref`s can name a schema of any size.
            self.fits()?;
            let at = self.way(from, &way, &within)?;
            self.skip(at, end);
        }
        Ok(end)
    }

    /// Reads a value that matches a schema in the way `way`.
    fn way(&mut self, from: u32, way: &Way, within: &Within) -> Built {
        match self.exact(from, way, within) {
            // What was built for the way leads to no end, so no reply goes
            // there.
            Err(_) if within.unknown == Unknown::Open && self.fits().is_ok() => {
                self.open(from, OPEN_DEPTH)
            }
            r => r,
        }
    }

    fn exact(&mut self, from: u32, way: &Way, within: &Within) -> Built {
        let (kind, schema) = match way {
            Way::Any => return self.open(from, OPEN_DEPTH),
            Way::Values(list) => return self.one_of(from, list.iter().map(|v| v.tojson())),
            Way::Type(kind, schema) => (*kind, schema),
        };
        match kind {
            "string" => {
                let strict = within.unknown == Unknown::Refuse;
                let end = self.limited(from, schema, None, strict)?;
                Ok(end.unwrap_or_else(|| self.string(from)))
            }
            "integer" | "number" => match bounds(schema) {
                Ok(Some(b)) if kind == "integer" && b.least <= b.most => {
                    Ok(self.integer_within(from, b.least, b.most))
                }
                Ok(Some(b)) => {
                    let end = match kind {
                        "number" => self.number_within(from, &b),
                        _ => None,
                    };
                    match end {
                        Some(end) => Ok(end),
                        None if within.unknown == Unknown::Refuse => Err(format!(
                            "no {kind} of up to {DIGITS} digits is within its bounds"
                        )),
                        None => Ok(self.any_number(from, kind)),
                    }
                }
                Err(e) if within.unknown == Unknown::Refuse => Err(e),
                _ => Ok(self.any_number(from, kind)),
            },
            "boolean" => self.one_of(from, ["true", "false"].map(String::from)),
            "null" => Ok(self.text(from, "null")),
            "array" => {
                let limits = count(schema, "minItems").and_then(|least| {
                    match (least.unwrap_or(0), count(schema, "maxItems")?) {
                        (least, Some(most)) if least > most => {
                            Err("`minItems` is above `maxItems`".into())
                        }
                        limits => Ok(limits),
                    }
                });
                let any = (0, None);
                if within.unknown == Unknown::Refuse {
                    return self.array(from, schema, within, limits?);
                }
                // One with too many states takes any number of items.
                let start = self.state();
                let size = self.size();
                let limits = limits.unwrap_or(any);
                let mut end = self.array(start, schema, within, limits);
                if end.is_err() && limits != any {
                    self.back_to(size);
                    self.states[start as usize] = State::default();
                    end = self.array(start, schema, within, any);
                }
                self.skip(from, start);
                end
            }
            _ => self.object(from, schema, within),
        }
    }

    /// Reads a list of so many items at least and at most.
    fn array(
        &mut self,
        from: u32,
        schema: &Json,
        within: &Within,
        limits: (usize, Option<usize>),
    ) -> Built {
        let Some(items) = schema.get("items") else {
            let item = &mut |a: &mut Automaton, at| a.open(at, OPEN_DEPTH - 1);
            return self.list(from, "[", "]", limits, item);
        };
        let within = within.deeper()?;
        self.list(from, "[", "]", limits, &mut |a, at| {
            (a.value(at, items, &within)).map_err(|e| format!("`items`: {e}"))
        })
    }

    /// Reads an object: the properties of `schema` in their order, of
    /// which those that are not required may be left out. Without
    /// `properties` it is any object.
    fn object(&mut self, from: u32, schema: &Json, within: &Within) -> Built {
        let Some(list) = properties(schema, within.unknown)? else {
            let values = schema.get("additionalProperties");
            let Some(values @ Json::Obj(_)) = values else {
                return self.open_object(from, &mut |a, at| a.open(at, OPEN_DEPTH - 1));
            };
            let within = within.deeper()?;
            return self.open_object(from, &mut |a, at| a.value(at, values, &within));
        };
        let within = within.deeper()?;
        // The states before each property, if none or some were written.
        let mut none = self.text(from, "{");
        let mut some = self.state();
        for (name, property, required) in list {
            let key = self.word(none, &quote(name))?;
            let comma = self.text(some, ", ");
            let other = self.word(comma, &quote(name))?;
            self.skip(other, key);
            let value = self.text(key, ": ");
            let end = (self.value(value, property, &within))
                .map_err(|e| format!("the property {}: {e}", start_of(name)))?;
            let [next_none, next_some] = [(); 2].map(|_| self.state());
            self.skip(end, next_some);
            if !required {
                self.skip(none, next_none);
                self.skip(some, next_some);
            }
            (none, some) = (next_none, next_some);
        }
        let end = self.text(none, "}");
        let last = self.text(some, "}");
        self.skip(last, end);
        Ok(end)
    }

    /// Reads the rest of a call of the function `f` after its [`opening`].
    fn arguments(&mut self, from: u32, template: &Template, f: &Json) -> Built {
        let unknown = match strict(f) {
            true => Unknown::Refuse,
            false => Unknown::Open,
        };
        let nothing = Json::Obj(Vec::new());
        let schema = f.get("parameters").unwrap_or(&nothing);
        small(schema)?;
        let within = Within::new(schema, unknown);
        let end = self.state();
        for (schema, within) in objects(schema, &within)? {
            let start = self.state();
            self.skip(from, start);
            let at = match template.tags() {
                Some(json) => self.parameters(start, schema, &within, json)?,
                None => self.object(start, schema, &within)?,
            };
            self.skip(at, end);
        }
        let close = match template.tags() {
            Some(_) => "</function>",
            None => "}",
        };
        Ok(self.text(end, &format!("{close}\n{CALL_END}")))
    }

    /// Reads the arguments of a call as Qwen 3.5 and later write them, each
    /// in a tag. `json` says whether true is `true` or Python's `True`.
    fn parameters(&mut self, from: u32, schema: &Json, within: &Within, json: bool) -> Built {
        let Some(list) = properties(schema, within.unknown)? else {
            let at = self.text(from, "<parameter=");
            let name = self.state();
            for (first, last) in [(b'a', b'z'), (b'A', b'Z'), (b'0', b'9'), (b'_', b'_')] {
                self.byte(at, first, last, name);
                self.byte(name, first, last, name);
            }
            let value = self.text(name, ">\n");
            let any = Json::Obj(Vec::new());
            let of = match schema.get("additionalProperties") {
                Some(of @ Json::Obj(_)) => of,
                _ => &any,
            };
            let end = self.argument(value, of, within, json)?;
            self.skip(end, from);
            return Ok(from);
        };
        let mut at = from;
        for (name, property, required) in list {
            if name.contains('>') {
                return Err(format!(
                    "the property {:?}: a tag cannot hold a `>`",
                    start_of(name)
                ));
            }
            let value = self.word(at, &format!("<parameter={name}>\n"))?;
            let end = (self.argument(value, property, within, json))
                .map_err(|e| format!("the property {}: {e}", start_of(name)))?;
            if !required {
                self.skip(at, end);
            }
            at = end;
        }
        Ok(at)
    }

    /// Reads a value of `schema` as [`Automaton::parameters`] has it, and the
    /// end of its tag.
    fn argument(&mut self, from: u32, schema: &Json, within: &Within, json: bool) -> Built {
        let close = self.state();
        let ways = ways(schema, &within.deeper()?)?;
        let text = ways.iter().any(|(w, _)| w.is_text());
        for (way, within) in ways {
            let value = match &way {
                // The `5` of a text or number is read as text.
                Way::Type(kind, _) if text && !["string", "null"].contains(kind) => continue,
                // Text without quotes, up to the end of the tag.
                Way::Any | Way::Type("string", _) => {
                    let strict = within.unknown == Unknown::Refuse;
                    let limited = match &way {
                        Way::Type(_, schema) => self.limited(from, schema, Some(END), strict)?,
                        _ => None,
                    };
                    if let Some(value) = limited {
                        let end = self.text(value, &format!("\n{END}\n"));
                        self.skip(end, close);
                        continue;
                    }
                    let end = self.until(from, END.as_bytes());
                    let end = self.text(end, "\n");
                    self.skip(end, close);
                    continue;
                }
                Way::Values(list) => self.one_of(from, list.iter().map(|v| written(v, json)))?,
                Way::Type("boolean", _) if !json => {
                    self.one_of(from, ["True", "False"].map(String::from))?
                }
                Way::Type("null", _) if !json => self.text(from, "None"),
                way => self.way(from, way, &within)?,
            };
            let end = self.text(value, &format!("\n{END}\n"));
            self.skip(end, close);
        }
        Ok(close)
    }
}

/// Whether the tool with the function `f` asks for an error where its calls
/// cannot be kept to its `parameters`.
fn strict(f: &Json) -> bool {
    f.get("strict") == Some(&Json::Bool(true))
}

/// What `template` writes between `<tool_call>` and the arguments of a call of
/// the function `name`.
fn opening(template: &Template, name: &str) -> String {
    match template.tags() {
        Some(_) => format!("\n<function={name}>\n"),
        None => format!("\n{{\"name\": {}, \"arguments\": ", quote(name)),
    }
}

/// Says so if `schema` has too many parts to build an automaton of it while
/// other replies wait.
fn small(schema: &Json) -> Result<(), String> {
    fn count(v: &Json, left: &mut usize) -> Option<()> {
        *left = left.checked_sub(1)?;
        match v {
            Json::Arr(list) => list.iter().try_for_each(|v| count(v, left)),
            Json::Obj(members) => members.iter().try_for_each(|(_, v)| count(v, left)),
            _ => Some(()),
        }
    }
    count(schema, &mut MAX_PARTS.clone()).ok_or_else(|| "the schema is too large".into())
}

/// The ways in which a value may match `schema`. What frugl does not know is
/// refused or left out, as `within` says.
fn ways<'a>(schema: &'a Json, within: &Within<'a>) -> Result<Ways<'a>, String> {
    let mut list = Vec::new();
    match add_ways(schema, within, &mut list) {
        Err(_) if within.unknown == Unknown::Open => Ok(vec![(Way::Any, within.clone())]),
        Err(e) => Err(e),
        Ok(()) => Ok(list),
    }
}

fn add_ways<'a>(schema: &'a Json, within: &Within<'a>, list: &mut Ways<'a>) -> Result<(), String> {
    let Json::Obj(members) = schema else {
        return Err("a schema must be an object".into());
    };
    let strict = within.unknown == Unknown::Refuse;
    let has = |name: &str| members.iter().any(|(k, _)| k == name);
    let rules = || {
        let keys = members.iter().map(|(k, _)| k.as_str());
        keys.filter(|k| !NOTES.contains(k) && !["$defs", "definitions"].contains(k))
    };
    if strict && let Some(k) = rules().find(|k| !RULES.contains(k)) {
        return Err(format!(
            "`{}` is not a part of JSON Schema that frugl keeps to. It reads `type`, \
             `properties`, `required`, `items`, `enum`, `const`, `anyOf`, `$ref`, `minimum`, \
             `maximum`, `minLength`, `maxLength`, `pattern`, `minItems` and `maxItems`",
            start_of(k)
        ));
    }
    if list.len() >= MAX_WAYS {
        return Err("the schema has too many alternatives".into());
    }
    for name in ["$ref", "anyOf", "oneOf", "allOf"] {
        // Without `strict`, a type says more than an `anyOf` next to it.
        if !has(name) || !strict && has("type") && name != "$ref" {
            continue;
        }
        if strict && let Some(other) = rules().find(|k| *k != name) {
            return Err(format!(
                "`{name}` must stand without `{}` next to it",
                start_of(other)
            ));
        }
        let mut within = within.deeper()?;
        if name != "$ref" {
            let Some(Json::Arr(any)) = schema.get(name) else {
                return Err(format!("`{name}` must be a list of schemas"));
            };
            if any.is_empty() {
                return Err(format!("`{name}` is empty"));
            }
            if name == "allOf" && any.len() > 1 {
                return Err("frugl keeps to `allOf` with one schema".into());
            }
            return (any.iter()).try_for_each(|s| add_ways(s, &within, list));
        }
        let to = (schema.get(name).and_then(Json::as_str)).ok_or("`$ref` must be a string")?;
        if within.refs.contains(&to) {
            return Err(format!(
                "`$ref` {} leads back to itself, and frugl needs to know how deep a reply nests",
                start_of(to)
            ));
        }
        within.refs.push(to);
        let part =
            part(within.root, to).ok_or_else(|| format!("the schema has no {}", start_of(to)))?;
        return add_ways(part, &within, list);
    }
    let kinds: Vec<&str> = match schema.get("type") {
        Some(Json::Str(t)) => vec![t],
        Some(Json::Arr(types)) if !types.is_empty() => (types.iter().map(Json::as_str))
            .collect::<Option<_>>()
            .ok_or("`type` must be a name or a list of names")?,
        Some(_) => return Err("`type` must be a name or a list of names".into()),
        None if has("properties") => vec!["object"],
        None if has("items") => vec!["array"],
        None => Vec::new(),
    };
    const KINDS: [&str; 7] = [
        "object", "array", "string", "number", "integer", "boolean", "null",
    ];
    if let Some(t) = kinds.iter().find(|k| !KINDS.contains(k)) {
        return Err(format!(
            "the type \"{}\" is not one of object, array, string, number, integer, boolean and null",
            start_of(t)
        ));
    }
    let values = match members.iter().find(|(k, _)| k == "const" || k == "enum") {
        Some((k, v)) if k == "const" => Some(std::slice::from_ref(v)),
        Some((_, Json::Arr(values))) => Some(&values[..]),
        Some(_) => return Err("`enum` must be a list".into()),
        None => None,
    };
    if strict
        && values.is_some()
        && let Some(k) = rules().find(|k| BOUNDS.contains(k) || LIMITS.contains(k))
    {
        return Err(format!(
            "frugl does not keep to `{k}` next to `enum` or `const`: leave it out"
        ));
    }
    if let Some(values) = values {
        let values: Vec<&Json> = (values.iter())
            .filter(|v| kinds.is_empty() || kinds.iter().any(|k| is_a(v, k)))
            .collect();
        if values.is_empty() {
            return Err("`enum` or `const` has no value of its `type`".into());
        }
        list.push((Way::Values(values), within.clone()));
    } else if !kinds.is_empty() {
        list.extend(kinds.iter().map(|k| (Way::Type(k, schema), within.clone())));
    } else if strict && rules().next().is_some() {
        return Err("it has no `type`".into());
    } else {
        list.push((Way::Any, within.clone()));
    }
    Ok(())
}

/// What a schema says of the size of a number.
struct Bounds {
    /// The least and the greatest integer that it takes.
    least: i64,
    most: i64,
    /// The bounds of the numbers between them.
    low: Edge,
    high: Edge,
}

/// A bound of a number, which takes the bound itself if it is not `open`.
#[derive(Clone, Copy)]
struct Edge {
    of: f64,
    open: bool,
}

impl Edge {
    fn new(of: f64, open: bool) -> Edge {
        Edge { of, open }
    }

    /// The integer below the bound, which is not below 0, and the digits after
    /// its point.
    fn digits(&self) -> (i64, Vec<u8>) {
        let text = self.of.to_string();
        let (whole, digits) = text.split_once('.').unwrap_or((&text, ""));
        match whole.parse() {
            Ok(n) if n < LONGEST => (n, digits.into()),
            _ => (LONGEST, Vec::new()),
        }
    }
}

/// The largest integer that a number may have.
const LONGEST: i64 = 10_i64.pow(DIGITS as u32) - 1;

/// The bounds of the numbers that `schema` takes, if it has any.
fn bounds(schema: &Json) -> Result<Option<Bounds>, String> {
    let (mut least, mut most) = (-LONGEST, LONGEST);
    let mut low = Edge::new(least as f64, false);
    let mut high = Edge::new(most as f64, false);
    let mut any = false;
    for name in BOUNDS {
        let Some(v) = schema.get(name) else { continue };
        let x = (v.as_f64()).ok_or_else(|| format!("`{name}` must be a number"))?;
        // A float does not hold every integer of 18 digits.
        let whole = match v {
            Json::Num(n) => n.parse::<i64>().ok(),
            _ => None,
        };
        let (up, down) = (
            whole.unwrap_or(x.ceil() as i64),
            whole.unwrap_or(x.floor() as i64),
        );
        match name {
            "minimum" => least = least.max(up),
            "maximum" => most = most.min(down),
            "exclusiveMinimum" => least = least.max(down.saturating_add(1)),
            _ => most = most.min(up.saturating_sub(1)),
        }
        let open = name.starts_with("exclusive");
        let (closer, edge) = match name {
            "minimum" | "exclusiveMinimum" => (x > low.of, &mut low),
            _ => (x < high.of, &mut high),
        };
        if closer || (open && x == edge.of) {
            *edge = Edge::new(x, open);
        }
        any = true;
    }
    Ok(any.then_some(Bounds {
        least,
        most,
        low,
        high,
    }))
}

/// The schemas of the objects that match `schema`, that of the arguments of a
/// call, or `schema` itself if it takes any.
fn objects<'a>(
    schema: &'a Json,
    within: &Within<'a>,
) -> Result<Vec<(&'a Json, Within<'a>)>, String> {
    let ways = ways(schema, within)?;
    let any = ways.iter().any(|(way, _)| matches!(way, Way::Any));
    let list: Vec<_> = (ways.into_iter())
        .filter_map(|(way, within)| match way {
            Way::Type("object", schema) => Some((schema, within)),
            _ => None,
        })
        .collect();
    match list.is_empty() {
        false if !any => Ok(list),
        true if !any && within.unknown == Unknown::Refuse => {
            Err("`parameters` must be the schema of an object".into())
        }
        _ => Ok(vec![(schema, within.clone())]),
    }
}

/// The part of `root` that the `$ref` `to` names.
fn part<'a>(root: &'a Json, to: &str) -> Option<&'a Json> {
    let mut names = to.strip_prefix("#/")?.split('/');
    names.try_fold(root, |at, name| {
        at.get(&name.replace("~1", "/").replace("~0", "~"))
    })
}

/// The value that `text` stands for as the argument `name` of a call with the
/// schema `parameters`: one of an `enum` that is written so, or text if the
/// schema takes text there or does not have the name. `None` leaves it to the
/// text itself.
pub(crate) fn argument(parameters: &Json, name: &str, text: &str) -> Option<Json> {
    let mut ways = Vec::new();
    for (schema, within) in objects(parameters, &Within::new(parameters, Unknown::Open)).ok()? {
        let property = match schema.get("properties") {
            Some(all) => all.get(name),
            None => (schema.get("additionalProperties")).filter(|v| matches!(v, Json::Obj(_))),
        };
        if let Some(schema) = property {
            ways.extend(self::ways(schema, &within).ok()?);
        }
    }
    if ways.is_empty() {
        return Some(Json::Str(text.into()));
    }
    let known = ways.iter().find_map(|(way, _)| match way {
        Way::Values(list) => (list.iter())
            .find(|v| [true, false].iter().any(|&json| written(v, json) == text))
            .map(|v| (*v).clone()),
        _ => None,
    });
    // A model leaves out an optional text with null, not with that word.
    let null = [true, false]
        .iter()
        .any(|&json| written(&Json::Null, json) == text);
    if null && ways.iter().any(|(w, _)| matches!(w, Way::Type("null", _))) {
        return Some(Json::Null);
    }
    known.or_else(|| (ways.iter().any(|(w, _)| w.is_text())).then(|| Json::Str(text.into())))
}

/// The name of a property, its schema and whether it is required.
type Property<'a> = (&'a str, &'a Json, bool);

/// The properties of the object `schema`, each with whether it is required,
/// or `None` if it takes any.
fn properties(schema: &Json, unknown: Unknown) -> Result<Option<Vec<Property<'_>>>, String> {
    let closed = match schema.get("additionalProperties") {
        Some(Json::Bool(b)) => !b,
        Some(Json::Obj(_)) if schema.get("properties").is_none() => false,
        Some(_) if unknown == Unknown::Refuse => {
            return Err("`additionalProperties` must be true or false next to `properties`".into());
        }
        _ => false,
    };
    let (list, any) = match schema.get("properties") {
        Some(Json::Obj(list)) => (&list[..], false),
        Some(_) => return Err("`properties` must be an object".into()),
        None => (&[][..], !closed),
    };
    let required: Vec<&str> = match schema.get("required") {
        Some(Json::Arr(names)) => names.iter().filter_map(Json::as_str).collect(),
        Some(_) => return Err("`required` must be a list of names".into()),
        None => Vec::new(),
    };
    let known: HashSet<&str> = list.iter().map(|(k, _)| k.as_str()).collect();
    let missing = required.iter().find(|r| !known.contains(*r));
    if let (Some(name), Unknown::Refuse) = (missing, unknown) {
        return Err(format!(
            "`required` names {}, which `properties` does not have",
            start_of(name)
        ));
    }
    if any && missing.is_none() {
        return Ok(None);
    }
    // One that is required and not described takes what any other name does.
    static ANY: Json = Json::Obj(Vec::new());
    let other = (schema.get("additionalProperties")).filter(|v| matches!(v, Json::Obj(_)));
    let mut more: Vec<Property> = Vec::new();
    if !closed {
        let mut known = known;
        let names = required.iter().filter(|r| known.insert(r));
        more.extend(names.map(|r| (*r, other.unwrap_or(&ANY), true)));
    }
    let required: HashSet<&str> = required.into_iter().collect();
    let list = list.iter();
    let mut list: Vec<Property> = list
        .map(|(k, v)| (k.as_str(), v, required.contains(&k.as_str())))
        .collect();
    list.extend(more);
    Ok(Some(list))
}

/// Whether `v` is of the JSON Schema type `kind`.
fn is_a(v: &Json, kind: &str) -> bool {
    match v {
        Json::Null => kind == "null",
        Json::Bool(_) => kind == "boolean",
        Json::Num(_) if kind == "integer" => v.as_f64().is_some_and(|x| x.fract() == 0.0),
        Json::Num(_) => kind == "number",
        Json::Str(_) => kind == "string",
        Json::Arr(_) => kind == "array",
        Json::Obj(_) => kind == "object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Automaton {
        /// Whether `text` may be all that it reads.
        pub(crate) fn reads(&self, text: &str) -> bool {
            let close = |mut at: Vec<u32>| {
                let mut i = 0;
                while i < at.len() {
                    for s in self.skips(at[i]) {
                        if !at.contains(&s) {
                            at.push(s);
                        }
                    }
                    i += 1;
                }
                at
            };
            let mut at = close(vec![0]);
            for b in text.bytes() {
                let to = at.iter().flat_map(|&s| self.bytes(s));
                let to = to.filter(|t| (t.0..=t.1).contains(&b)).map(|t| t.2);
                at = close(to.collect());
            }
            at.iter().any(|&s| self.states[s as usize].ends)
        }
    }

    /// Without `properties`, only an object with `additionalProperties`
    /// false is empty.
    #[test]
    fn an_object_without_properties_is_open_or_empty() {
        let kept = |schema: &str| {
            let schema = Json::parse(schema.as_bytes()).unwrap();
            properties(&schema, Unknown::Refuse).map(|p| p.map(|p| p.len()))
        };
        assert_eq!(kept(r#"{"additionalProperties": false}"#), Ok(Some(0)));
        assert_eq!(kept(r#"{"additionalProperties": true}"#), Ok(None));
        assert_eq!(kept("{}"), Ok(None));
    }

    /// The integers that an automaton reads are those within the bounds.
    #[test]
    fn integers_keep_to_their_bounds() {
        let reads = Automaton::reads;
        let built = |rules: &str| {
            let schema = format!(r#"{{"type": "integer", {rules}}}"#);
            let schema = Json::parse(schema.as_bytes()).unwrap();
            let mut a = Automaton::default();
            let start = a.state();
            let end = a.value(start, &schema, &Within::new(&schema, Unknown::Refuse))?;
            a.states[end as usize].ends = true;
            Ok::<_, String>(a)
        };
        for (rules, least, most) in [
            (r#""minimum": 0, "maximum": 150"#, 0, 150),
            (r#""minimum": -37, "maximum": 1204"#, -37, 1204),
            (r#""minimum": -210, "maximum": -9"#, -210, -9),
            (r#""minimum": 7, "maximum": 7"#, 7, 7),
            (r#""minimum": 0, "maximum": 0"#, 0, 0),
            (
                r#""exclusiveMinimum": 98, "exclusiveMaximum": 1001"#,
                99,
                1000,
            ),
            (r#""minimum": 0.5, "maximum": 19.5"#, 1, 19),
            (
                r#""exclusiveMinimum": -1.5, "exclusiveMaximum": 2.0"#,
                -1,
                1,
            ),
        ] {
            let a = built(rules).unwrap();
            for n in -2500_i64..2500 {
                let want = (least..=most).contains(&n);
                assert_eq!(reads(&a, &n.to_string()), want, "{rules}: {n}");
            }
            for text in ["", "-", "-0", "00", "07", "1.0", "+1"] {
                assert!(!reads(&a, text), "{rules}: {text}");
            }
        }
        // What zod writes for every integer, those that a double holds.
        let safe = 9_007_199_254_740_991_i64;
        let a = built(&format!(r#""minimum": -{safe}, "maximum": {safe}"#)).unwrap();
        for (n, want) in [(0, true), (31, true), (safe, true), (safe + 1, false)] {
            assert_eq!(reads(&a, &n.to_string()), want, "{n}");
            assert_eq!(reads(&a, &(-n).to_string()), want, "-{n}");
        }
        assert!(a.states.len() < 2000, "{} states", a.states.len());
        // A bound past the 18 digits of an integer takes all of them.
        let a = built(r#""minimum": 5, "maximum": 1e300"#).unwrap();
        assert!(reads(&a, &"9".repeat(18)) && !reads(&a, &"9".repeat(19)) && !reads(&a, "4"));
        let e = built(r#""minimum": 3, "maximum": 2"#).unwrap_err();
        assert_eq!(e, "no integer of up to 18 digits is within its bounds");
        let e = built(r#""minimum": "3""#).unwrap_err();
        assert_eq!(e, "`minimum` must be a number");
    }

    /// A number can have a bound between two integers.
    #[test]
    fn numbers_keep_to_their_bounds() {
        for (rules, inside) in [
            (r#""minimum": 0.1, "maximum": 0.9"#, 0.1..=0.9),
            (r#""minimum": 0.01, "maximum": 1"#, 0.01..=1.0),
            (r#""minimum": 0.25, "maximum": 2.5"#, 0.25..=2.5),
            (r#""minimum": -0.5, "maximum": 1"#, -0.5..=1.0),
            (r#""minimum": -12.75, "maximum": -0.05"#, -12.75..=-0.05),
            (r#""minimum": 0, "maximum": 1"#, 0.0..=1.0),
            (r#""minimum": 0.5, "maximum": 0.5"#, 0.5..=0.5),
            (r#""minimum": 9.95"#, 9.95..=1e18),
            (
                r#""minimum": 0.123, "maximum": 0.1234567"#,
                0.123..=0.1234567,
            ),
        ] {
            let (least, most) = (*inside.start(), *inside.end());
            let exclusive = rules
                .replace("mini", "exclusiveMini")
                .replace("maxi", "exclusiveMaxi");
            for (rules, open) in [(rules, false), (&exclusive, true)] {
                let schema = format!(r#"{{"type": "number", {rules}}}"#);
                let schema = Json::parse(schema.as_bytes()).unwrap();
                let mut a = Automaton::default();
                let start = a.state();
                let within = Within::new(&schema, Unknown::Refuse);
                let end = match a.value(start, &schema, &within) {
                    Err(e) if open && least == most => {
                        assert!(e.starts_with("no number"), "{e}");
                        continue;
                    }
                    end => end.unwrap(),
                };
                a.states[end as usize].ends = true;
                for n in -1400..1400 {
                    for text in [
                        format!("{}", n as f64 / 100.0),
                        format!("{:.3}", n as f64 / 100.0),
                    ] {
                        let x: f64 = text.parse().unwrap();
                        let bound = open && (x == least || x == most);
                        let written = x.fract() != 0.0 || !text.contains('.');
                        let want = inside.contains(&x) && !bound && written && text != "-0";
                        assert_eq!(a.reads(&text), want, "{rules}: {text}");
                    }
                }
                assert!(a.states.len() < 800, "{} states", a.states.len());
            }
        }
        // What has more digits is not within them, so a call does not get stuck.
        for rules in [
            r#""exclusiveMinimum": 0, "maximum": 1e-19"#,
            r#""minimum": 0.0012345678901234567, "maximum": 0.0012345678901234567"#,
            r#""minimum": 2, "maximum": 1"#,
        ] {
            let schema =
                Json::parse(format!(r#"{{"type": "number", {rules}}}"#).as_bytes()).unwrap();
            for unknown in [Unknown::Refuse, Unknown::Open] {
                let mut a = Automaton::default();
                let start = a.state();
                let end = a.value(start, &schema, &Within::new(&schema, unknown));
                assert_eq!(end.is_err(), unknown == Unknown::Refuse, "{rules}");
                let Ok(end) = end else { continue };
                a.states[end as usize].ends = true;
                assert!(a.reads("7"), "{rules}");
            }
        }
    }

    /// What a tool says of properties that it does not name holds with tags
    /// too, and one that it requires and does not describe is there.
    #[test]
    fn properties_without_a_name_keep_to_the_schema() {
        let template = Template::Qwen3_5 { json: true };
        for (parameters, yes, no) in [
            (
                r#"{"type": "object", "additionalProperties": {"type": "integer"}}"#,
                "<parameter=a>\n5\n</parameter>\n",
                "<parameter=a>\nx\n</parameter>\n",
            ),
            (
                r#"{"type": "object", "additionalProperties": {"type": "integer"}, "required": ["a"]}"#,
                "<parameter=a>\n5\n</parameter>\n",
                "<parameter=a>\nx\n</parameter>\n",
            ),
            (
                r#"{"type": "object", "properties": {}, "required": ["a"]}"#,
                "<parameter=a>\nx\n</parameter>\n",
                "",
            ),
        ] {
            let tool = format!(
                r#"{{"type": "function", "function": {{"name": "f", "parameters": {parameters}}}}}"#
            );
            let shape = Shape {
                choice: Choice::Required,
                ..Shape::default()
            };
            let a = Automaton::new(&template, std::slice::from_ref(&tool), &shape)
                .unwrap()
                .unwrap();
            let call = |arguments: &str| {
                format!("<tool_call>\n<function=f>\n{arguments}</function>\n</tool_call>")
            };
            assert!(a.reads(&call(yes)) && !a.reads(&call(no)), "{parameters}");
            let read = template.read_reply(&call(yes), &[tool]).unwrap();
            let want = if yes.contains('5') {
                r#"{"a": 5}"#
            } else {
                r#"{"a": "x"}"#
            };
            assert_eq!(read.tool_calls[0].arguments, want);
        }
    }

    /// Models leave `<tool_call>` out, and what follows is still a call.
    #[test]
    fn a_line_that_starts_as_a_call_is_one() {
        fn skips(a: &Automaton, mut from: Vec<u32>) -> Vec<u32> {
            let mut all = Vec::new();
            while let Some(s) = from.pop() {
                if !all.contains(&s) {
                    all.push(s);
                    from.extend(a.skips(s));
                }
            }
            all
        }
        let reads = |a: &Automaton, text: &str| {
            let end = text.bytes().fold(skips(a, vec![0]), |at, b| {
                let bytes = at.iter().flat_map(|&s| a.bytes(s));
                let to = bytes.filter(|(first, last, _)| (first..=last).contains(&&b));
                skips(a, to.map(|x| x.2).collect())
            });
            end.iter().any(|&s| a.states[s as usize].ends)
        };
        let shape = Shape::default();
        let tools = [r#"{"function": {"name": "add", "parameters": {"properties": {"a": {"type": "integer"}}, "required": ["a"]}}}"#.to_string()];
        let template = Template::Qwen3_5 { json: true };
        let a = Automaton::new(&template, &tools, &shape).unwrap().unwrap();
        let call = "<function=add>\n<parameter=a>\n7\n</parameter>\n</function>\n</tool_call>";
        for (text, want) in [
            (call.to_string(), true),
            (format!("<tool_call>\n{call}"), true),
            (format!("Text.\n{call}\n<tool_call>\n{call}\n{call}"), true),
            // It stays text inside a line.
            (format!("Text {call}"), true),
            ("<function=add>".into(), false),
            ("Text\n<function=sub>".into(), false),
            (call.replace('7', "x"), false),
        ] {
            assert_eq!(reads(&a, &text), want, "{text}");
        }
    }

    /// A small schema that stands for a large automaton is refused before
    /// that is built.
    #[test]
    fn a_large_schema_takes_little_memory() {
        let long = "x".repeat(45_000);
        let same = vec![r##"{"$ref": "#/$defs/A"}"##; 256].join(", ");
        let values: Vec<String> = (0..1000)
            .map(|i| format!("\"{i}{}\"", &long[..1000]))
            .collect();
        for schema in [
            format!(r#"{{"$defs": {{"A": {{"const": "{long}"}}}}, "anyOf": [{same}]}}"#),
            format!(r#"{{"enum": [{}]}}"#, values.join(", ")),
            format!(r#"{{"properties": {{"{}": {{}}}}}}"#, long.repeat(20)),
        ] {
            let schema = Json::parse(schema.as_bytes()).unwrap();
            let mut a = Automaton::default();
            let start = a.state();
            let e = a.value(start, &schema, &Within::new(&schema, Unknown::Refuse));
            assert!(e.unwrap_err().ends_with("the schema is too large"));
            let n = a.states.len();
            assert!(n <= MAX_STATES + 100, "{n} states");
        }
    }

    /// A schema with very many names or values gets its error at once, as
    /// other replies wait for it.
    #[test]
    fn a_schema_with_many_parts_is_refused() {
        let numbers: Vec<String> = (0..20_000).map(|i| i.to_string()).collect();
        let names: Vec<String> = (0..40_000).map(|i| format!("\"n{i}\"")).collect();
        let list = names.join(", ");
        let properties = names.join(": {}, ");
        for schema in [
            format!(r#"{{"enum": [{}]}}"#, numbers.join(", ")),
            format!(r#"{{"properties": {{{properties}: {{}}}}, "required": [{list}]}}"#),
        ] {
            let shape = Shape {
                schema: Some(Json::parse(schema.as_bytes()).unwrap()),
                ..Shape::default()
            };
            let e = Automaton::new(&Template::Qwen3, &[], &shape).unwrap_err();
            assert_eq!(e, "the schema is too large");
        }
    }

    /// Limits that take too many states are left out after some work and not
    /// built again for each item around them.
    #[test]
    fn large_limits_take_bounded_work() {
        let item = r#"{"properties": {"a": {"type": "number"}}, "required": ["a"]}"#;
        let list = |of: &str| format!(r#"{{"type": "array", "maxItems": 4096, "items": {of}}}"#);
        let texts: Vec<String> = (0..200)
            .map(|i| format!(r#""p{i}": {{"type": "string", "pattern": "^(.{{4096}}){{4096}}$"}}"#))
            .collect();
        for schema in [
            list(&list(&list(item))),
            format!(r#"{{"properties": {{{}}}}}"#, texts.join(", ")),
        ] {
            let schema = Json::parse(schema.as_bytes()).unwrap();
            let mut a = Automaton::default();
            let start = a.state();
            a.value(start, &schema, &Within::new(&schema, Unknown::Open))
                .unwrap();
            let built = a.states.len() + a.lost;
            assert!(built <= 8 * MAX_STATES, "{built} states");
        }
    }

    /// Without `strict` a limit that frugl cannot keep to leaves the others,
    /// and an argument that is read as text keeps to those of a text.
    #[test]
    fn keeps_the_limits_that_it_can() {
        for (limits, yes, no) in [
            (r#""minLength": 1, "maxLength": 10000"#, "a", ""),
            (r#""minLength": 1, "pattern": "^[a-z]*$""#, "a", "A"),
            (r#""minLength": 1, "pattern": "(?=a)""#, "a", ""),
        ] {
            let schema = format!(r#"{{"type": "string", {limits}}}"#);
            let schema = Json::parse(schema.as_bytes()).unwrap();
            let mut a = Automaton::default();
            let start = a.state();
            let within = Within::new(&schema, Unknown::Open);
            let end = a.value(start, &schema, &within).unwrap();
            a.states[end as usize].ends = true;
            assert!(a.reads(&quote(yes)) && !a.reads(&quote(no)), "{limits}");
        }
        let both = r#"{"type": ["integer", "string"], "minLength": 3}"#;
        let schema = Json::parse(both.as_bytes()).unwrap();
        let mut a = Automaton::default();
        let start = a.state();
        let within = Within::new(&schema, Unknown::Open);
        let end = a.argument(start, &schema, &within, true).unwrap();
        a.states[end as usize].ends = true;
        assert!(a.reads("555\n</parameter>\n") && !a.reads("5\n</parameter>\n"));
    }

    /// Each required name is looked up once.
    #[test]
    fn many_required_names_are_found_fast() {
        let n = 100_000;
        let names: Vec<String> = (0..n).map(|i| format!("a name {i}")).collect();
        let list = names.iter().map(|k| (k.clone(), Json::Null)).collect();
        let required = names.iter().rev().map(|k| Json::Str(k.clone())).collect();
        let schema = Json::Obj(vec![
            ("properties".into(), Json::Obj(list)),
            ("required".into(), Json::Arr(required)),
        ]);
        let start = std::time::Instant::now();
        let list = properties(&schema, Unknown::Refuse).unwrap().unwrap();
        assert!(list.len() == n && list.iter().all(|p| p.2));
        let took = start.elapsed();
        assert!(took.as_secs() < 3, "{took:?}");
    }
}
