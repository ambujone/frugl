//! Drawing only the tokens that keep a reply to a JSON Schema or to calls
//! of the tools of a request.
//!
//! [`Automaton`] says which bytes may follow. The tokens that may follow
//! are found once for each state that a reply comes to and kept, so most
//! tokens of a reply take one look at a bitset.

use crate::schema::{Automaton, MAX_STATES};
use crate::{Choice, Shape, Template, Tokenizer};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// The state that no reply comes back from.
const DEAD: u32 = u32::MAX;
/// A transition that was not computed yet.
const UNKNOWN: u32 = u32::MAX - 1;

/// The tokens of a tokenizer in the order of their bytes, so that those
/// with the same start are next to each other.
#[derive(Debug)]
pub struct Pieces {
    /// The bytes of each token.
    bytes: Vec<Vec<u8>>,
    /// The tokens, each with how many of its bytes the one before starts
    /// with too.
    order: Vec<(u32, usize)>,
    /// The special tokens but those around a call, in the same way. Only free
    /// text may have them.
    special: Vec<(u32, usize)>,
}

impl Pieces {
    pub fn new(tk: &Tokenizer) -> Pieces {
        let bytes = tk.tokens.clone();
        let sorted = |special: bool| {
            let is_special = |k: u32| {
                let text = &bytes[k as usize][..];
                let call = [&b"<tool_call>"[..], b"</tool_call>"].contains(&text);
                text.is_empty() || tk.is_special(k) && !call
            };
            let mut ids: Vec<u32> = (0..bytes.len() as u32)
                .filter(|&k| is_special(k) == special)
                .collect();
            ids.sort_unstable_by(|&a, &b| bytes[a as usize].cmp(&bytes[b as usize]));
            let mut before: &[u8] = &[];
            (ids.into_iter())
                .map(|k| {
                    let this = &bytes[k as usize][..];
                    let same = before.iter().zip(this).take_while(|(a, b)| a == b);
                    let same = same.count();
                    before = this;
                    (k, same)
                })
                .collect()
        };
        Pieces {
            order: sorted(false),
            special: sorted(true),
            bytes,
        }
    }
}

/// The tokens that may follow a state.
#[derive(Clone, Debug)]
struct Next {
    /// A bit for each token.
    may: Vec<u64>,
    count: usize,
    /// The most bytes that a reply needs to end after one of them.
    most: usize,
}

/// A state of the deterministic automaton: a set of states of the
/// [`Automaton`].
#[derive(Clone, Debug)]
struct Set {
    states: Vec<u32>,
    to: Box<[u32; 256]>,
    /// The fewest bytes that a reply needs to end.
    left: usize,
    free: bool,
    next: Option<Next>,
}

/// What keeps a reply to a [`Shape`].
#[derive(Clone, Debug)]
pub struct Guide {
    automaton: Automaton,
    /// The fewest bytes from each state to an end.
    left: Vec<u32>,
    pieces: Arc<Pieces>,
    /// Whether the reply ends in the shape before it has no token left. A
    /// call that the model chose to make does not: cut short it would do
    /// something else than the model wrote.
    closes: bool,
    sets: Vec<Set>,
    ids: HashMap<Vec<u32>, u32>,
    /// About how many bytes `sets` and `ids` take, and the most they may.
    held: usize,
    room: usize,
    /// Whether [`Guide::set`] has seen each state of the automaton. All are
    /// false between its calls.
    seen: Vec<bool>,
    /// Where the reply is.
    at: u32,
}

impl Guide {
    /// The most bytes that its states take. It forgets some of them once they
    /// take half of that, as a text of a schema with a length has a state for
    /// each of its characters and a `pattern` can stand for more of them than
    /// any memory holds.
    pub const MOST: usize = 4 << 20;

    /// The error of a reply whose schema needs more than [`Guide::MOST`].
    pub const FULL: &str = "the schema takes too much memory: make its `pattern` simpler";

    /// The most bytes that the schema and the tools take next to
    /// [`Guide::MOST`]. While they are read they take up to twice that.
    pub const LARGEST: usize = Automaton::MOST + (size_of::<u32>() + 1) * MAX_STATES;

    /// Keeps replies to `shape`, with calls of `tools` as `template` writes
    /// them. `None` if any reply does.
    pub fn new(
        template: &Template,
        tools: &[String],
        shape: &Shape,
        pieces: &Arc<Pieces>,
    ) -> Result<Option<Guide>, String> {
        let Some(automaton) = Automaton::new(template, tools, shape)? else {
            return Ok(None);
        };
        let mut guide = Guide {
            left: distances(&automaton),
            seen: vec![false; automaton.states.len()],
            automaton,
            pieces: pieces.clone(),
            closes: tools.is_empty() || shape.choice != Choice::Auto || shape.schema.is_some(),
            sets: Vec::new(),
            ids: HashMap::new(),
            held: 0,
            room: Guide::MOST,
            at: 0,
        };
        match guide.set(vec![0]) {
            DEAD => Err("no reply can keep to the schema".into()),
            _ => Ok(Some(guide)),
        }
    }

    /// This guide or, if `last` keeps replies to the same, `last` at its
    /// start, which knows more states.
    pub fn or_last(self, last: Option<Guide>) -> Guide {
        match last {
            Some(last) if last.automaton == self.automaton => Guide { at: 0, ..last },
            _ => self,
        }
    }

    /// The deterministic state of the states `from`, which may come twice,
    /// and those that no byte leads to from them.
    fn set(&mut self, mut from: Vec<u32>) -> u32 {
        let mut states = Vec::new();
        while let Some(s) = from.pop() {
            if !std::mem::replace(&mut self.seen[s as usize], true) {
                from.extend(self.automaton.skips(s));
                states.push(s);
            }
        }
        for &s in &states {
            self.seen[s as usize] = false;
        }
        // No reply ends after the others.
        states.retain(|&s| self.left[s as usize] < u32::MAX);
        states.sort_unstable();
        if states.is_empty() {
            return DEAD;
        }
        if let Some(&id) = self.ids.get(&states) {
            return id;
        }
        // The states are there twice, once with room to grow.
        self.held += size_of::<Set>() + 1024 + 12 * states.len();
        let id = self.sets.len() as u32;
        let of = |s: &u32| &self.automaton.states[*s as usize];
        self.sets.push(Set {
            left: states.iter().map(|&s| self.left[s as usize]).min().unwrap() as usize,
            free: states.iter().any(|s| of(s).free),
            to: Box::new([UNKNOWN; 256]),
            states: states.clone(),
            next: None,
        });
        self.ids.insert(states, id);
        id
    }

    fn step(&mut self, at: u32, b: u8) -> u32 {
        let known = self.sets[at as usize].to[usize::from(b)];
        if known != UNKNOWN {
            return known;
        }
        let mut to = Vec::new();
        for &s in &self.sets[at as usize].states {
            for (first, last, t) in self.automaton.bytes(s) {
                if (first..=last).contains(&b) {
                    to.push(t);
                }
            }
        }
        let to = self.set(to);
        self.sets[at as usize].to[usize::from(b)] = to;
        to
    }

    /// Forgets all states but that of the reply, which then has another number.
    fn forget(&mut self) {
        let here = std::mem::take(&mut self.sets[self.at as usize].states);
        self.sets.clear();
        self.ids.clear();
        self.held = 0;
        // A reply starts at the first one.
        self.set(vec![0]);
        self.at = self.set(here);
    }

    /// The tokens after which a reply at `at` can still keep to the shape
    /// and end within `most` bytes. `None` if finding them takes more than
    /// the room for states.
    fn next(&mut self, at: u32, most: usize) -> Option<Next> {
        let pieces = self.pieces.clone();
        let mut next = Next {
            may: vec![0; pieces.bytes.len().div_ceil(64)],
            count: 0,
            most: 0,
        };
        self.walk(at, most, &pieces.bytes, &pieces.order, &mut next);
        if self.sets[at as usize].free {
            self.walk(at, most, &pieces.bytes, &pieces.special, &mut next);
        }
        (self.held <= self.room).then_some(next)
    }

    /// Finds the tokens that may follow the reply, if they are not known.
    /// Returns whether they are now.
    fn look(&mut self) -> bool {
        let at = self.at as usize;
        if self.sets[at].next.is_none()
            && let Some(next) = self.next(self.at, usize::MAX)
        {
            self.held += 8 * next.may.len();
            self.sets[at].next = Some(next);
        }
        self.sets[at].next.is_some()
    }

    /// Adds those of the tokens `order` to `next` that [`Guide::next`] says,
    /// until the states take more than their room.
    fn walk(
        &mut self,
        at: u32,
        most: usize,
        bytes: &[Vec<u8>],
        order: &[(u32, usize)],
        next: &mut Next,
    ) {
        // The states after the first bytes of a token.
        let mut path = vec![at];
        for &(k, same) in order {
            // The token starts like one that was dead by then.
            if same >= path.len() {
                continue;
            }
            path.truncate(same + 1);
            let bytes = &bytes[k as usize];
            for &b in &bytes[same..] {
                if self.held > self.room {
                    return;
                }
                match self.step(*path.last().unwrap(), b) {
                    DEAD => break,
                    to => path.push(to),
                }
            }
            if path.len() <= bytes.len() {
                continue;
            }
            let left = self.sets[*path.last().unwrap() as usize].left;
            if left <= most {
                next.may[k as usize / 64] |= 1 << (k % 64);
                next.count += 1;
                next.most = next.most.max(left);
            }
        }
    }

    /// `row`, the logits of the next token, with those that may not follow
    /// at minus infinity. `stops` may follow where the reply may end. At
    /// most `most` more tokens fit, and those that still let the reply end
    /// within them may follow, or none but `stops` if the reply may end now
    /// and nothing else fits. Every byte is a token, so a reply that
    /// needs `n` bytes to end can end in `n` tokens. After free text and in
    /// the calls that follow it, `most` does not count.
    pub fn keep(&mut self, row: &[f64], stops: &[u32], most: usize) -> Result<Vec<f64>, String> {
        if self.held > self.room / 2 {
            self.forget();
        }
        if !self.look() {
            return Err(Guide::FULL.into());
        }
        let at = self.at as usize;
        // If not even the shortest end fits, each token has to come nearer
        // to it.
        let left = self.sets[at].left;
        let most = most.max(left).saturating_sub(1);
        let near = match &self.sets[at].next {
            Some(n) if self.closes && n.most > most => {
                Some(self.next(self.at, most).ok_or(Guide::FULL)?)
            }
            _ => None,
        };
        let all = self.sets[at].next.as_ref().unwrap();
        let next = (near.as_ref())
            .filter(|n| n.count > 0 || left == 0)
            .unwrap_or(all);
        let mut kept = vec![f64::NEG_INFINITY; row.len()];
        for (k, (kept, &l)) in kept.iter_mut().zip(row).enumerate() {
            if next.may.get(k / 64).is_some_and(|b| b >> (k % 64) & 1 == 1) {
                *kept = l;
            }
        }
        for &k in stops.iter().filter(|&&k| (k as usize) < row.len()) {
            kept[k as usize] = match left {
                0 => row[k as usize],
                _ => f64::NEG_INFINITY,
            };
        }
        match kept.iter().any(|&l| l > f64::NEG_INFINITY) {
            true => Ok(kept),
            false => Err("no token of the model keeps the reply to the schema".into()),
        }
    }

    /// Adds token `k`, one that may follow, to the reply. Returns whether
    /// more may follow.
    pub fn push(&mut self, k: u32) -> bool {
        let pieces = self.pieces.clone();
        for &b in &pieces.bytes[k as usize] {
            self.at = self.step(self.at, b);
            if self.at == DEAD {
                return false;
            }
        }
        let set = &self.sets[self.at as usize];
        (set.states.iter()).any(|&s| self.automaton.bytes(s).next().is_some())
    }

    /// The bytes that it takes for the schema and the tools alone, at most
    /// [`Guide::LARGEST`]. [`Guide::MOST`] bounds the rest.
    pub fn bytes(&self) -> usize {
        self.automaton.memory() + (size_of::<u32>() + 1) * self.left.len()
    }

    /// Where the reply is, to compare.
    pub(crate) fn at(&self) -> u32 {
        self.at
    }

    /// How many of the next `most` tokens may be any token as long as
    /// [`Guide::at`] stays the same.
    pub(crate) fn free(&mut self, most: usize) -> usize {
        let at = self.at as usize;
        if !self.sets[at].free || !self.look() {
            return 0;
        }
        match &self.sets[at].next {
            Some(n) if n.count == self.pieces.bytes.len() => match self.closes {
                true => most.saturating_sub(n.most),
                false => most,
            },
            _ => 0,
        }
    }
}

/// The fewest bytes from each state of `a` to one where the reply may end, or
/// `u32::MAX`.
fn distances(a: &Automaton) -> Vec<u32> {
    let states = 0..a.states.len() as u32;
    // The steps to each state, with those to the same one next to each other:
    // twice where they come from, and one more if they read a byte.
    let mut ends = vec![0u32; a.states.len() + 1];
    let to = |s: u32| {
        let skips = a.skips(s).map(move |t| (t, 2 * s));
        skips.chain(a.bytes(s).map(move |(_, _, t)| (t, 2 * s + 1)))
    };
    for (t, _) in states.clone().flat_map(to) {
        ends[t as usize + 1] += 1;
    }
    for i in 1..ends.len() {
        ends[i] += ends[i - 1];
    }
    let mut from = vec![0u32; ends[a.states.len()] as usize];
    for (t, step) in states.clone().flat_map(to) {
        // It ends where the steps to the next state start.
        from[ends[t as usize] as usize] = step;
        ends[t as usize] += 1;
    }
    let mut left = vec![u32::MAX; a.states.len()];
    let mut queue: VecDeque<(u32, u32)> = states
        .filter(|&s| a.states[s as usize].ends)
        .map(|s| (s, 0))
        .collect();
    while let Some((s, n)) = queue.pop_front() {
        let s = s as usize;
        if left[s] <= n {
            continue;
        }
        left[s] = n;
        let start = if s == 0 { 0 } else { ends[s - 1] };
        for &step in &from[start as usize..ends[s] as usize] {
            let (p, cost) = (step / 2, step % 2);
            if left[p as usize] <= n + cost {
                continue;
            }
            match cost {
                0 => queue.push_front((p, n)),
                _ => queue.push_back((p, n + 1)),
            }
        }
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Json;
    use crate::{Choice, Context, Device, Draw, End, Feed, Predict, Rng};

    /// The 256 bytes, some longer tokens and one that ends a reply.
    fn tokenizer() -> Tokenizer {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for t in [
            "{\"",
            "\": ",
            "\", \"",
            "\"}",
            "}}",
            "}}\n",
            "[1",
            ", ",
            "12",
            "true",
            "name",
            "</tool_call>",
            "é",
            "\u{1f600}",
            "\\\"",
            "<|end|>",
        ] {
            tokens.push(t.into());
        }
        let end = tokens.len() as u32 - 1;
        Tokenizer::of_tokens(tokens, end)
    }

    fn json(text: &str) -> Json {
        Json::parse(text.as_bytes()).unwrap()
    }

    /// Whether `v` matches `schema`, a part of `root`, for the parts of JSON
    /// Schema that frugl reads.
    fn valid_in(v: &Json, schema: &Json, root: &Json) -> bool {
        let valid = |v: &Json, schema: &Json| valid_in(v, schema, root);
        if let Some(Json::Str(to)) = schema.get("$ref") {
            let name = to.strip_prefix("#/$defs/").unwrap();
            return valid(v, root.get("$defs").and_then(|d| d.get(name)).unwrap());
        }
        if let Some(Json::Arr(any)) = schema.get("anyOf").or(schema.get("oneOf")) {
            return any.iter().any(|s| valid(v, s));
        }
        if let Some(Json::Arr(list)) = schema.get("enum") {
            return list.contains(v);
        }
        if let Some(c) = schema.get("const") {
            return c == v;
        }
        let kinds = match schema.get("type") {
            Some(Json::Arr(kinds)) => kinds.clone(),
            Some(kind) => vec![kind.clone()],
            None => return true,
        };
        let limit = |name: &str| schema.get(name).and_then(Json::as_f64);
        let bounded = |x: f64| {
            limit("minimum").is_none_or(|y| x >= y)
                && limit("maximum").is_none_or(|y| x <= y)
                && limit("exclusiveMinimum").is_none_or(|y| x > y)
                && limit("exclusiveMaximum").is_none_or(|y| x < y)
        };
        let long = |n: usize, least: &str, most: &str| {
            limit(least).is_none_or(|y| n as f64 >= y) && limit(most).is_none_or(|y| n as f64 <= y)
        };
        kinds.iter().any(|kind| match (kind.as_str().unwrap(), v) {
            ("string", Json::Str(s)) => long(s.chars().count(), "minLength", "maxLength"),
            ("boolean", Json::Bool(_)) | ("null", Json::Null) => true,
            ("integer", Json::Num(n)) => n.parse::<i64>().is_ok_and(|n| bounded(n as f64)),
            ("number", Json::Num(_)) => v.as_f64().is_some_and(|x| x.is_finite() && bounded(x)),
            ("array", Json::Arr(list)) => {
                long(list.len(), "minItems", "maxItems")
                    && (schema.get("items")).is_none_or(|i| list.iter().all(|v| valid(v, i)))
            }
            ("object", Json::Obj(members)) => {
                let Some(Json::Obj(known)) = schema.get("properties") else {
                    let values = schema.get("additionalProperties");
                    let values = values.filter(|v| matches!(v, Json::Obj(_)));
                    return values.is_none_or(|s| members.iter().all(|m| valid(&m.1, s)));
                };
                let required = match schema.get("required") {
                    Some(Json::Arr(r)) => &r[..],
                    _ => &[],
                };
                let has = |r: &Json| members.iter().any(|m| Some(&m.0[..]) == r.as_str());
                required.iter().all(has)
                    && (members.iter())
                        .all(|(k, v)| known.iter().any(|(name, s)| name == k && valid(v, s)))
            }
            _ => false,
        })
    }

    fn valid(v: &Json, schema: &Json) -> bool {
        valid_in(v, schema, schema)
    }

    /// A reply of at most `max` tokens that keeps to `shape`, from a model
    /// that writes at random, and why it ended.
    fn reply(
        template: &Template,
        tools: &[String],
        shape: &Shape,
        max: usize,
        seed: u64,
    ) -> (String, End) {
        let tk = tokenizer();
        let pieces = Arc::new(Pieces::new(&tk));
        let guide = Guide::new(template, tools, shape, &pieces).unwrap();
        let mut context = Context::new(4096, 4096, tk.len(), Device::Cpu);
        context.append(&[0]);
        context.keep_to(guide);
        let mut noise = Rng(seed);
        let mut model = |_: Feed| {
            Ok((0..tk.len())
                .map(|_| 6.0 * noise.uniform())
                .collect::<Vec<f64>>())
        };
        let (end, _) = context
            .generate(
                &mut model,
                true,
                &Draw::new(1.0, max),
                &tk.stops,
                &mut Rng(seed),
                &mut |_, _| true,
            )
            .unwrap();
        (tk.decode(&context.tokens()[1..]), end)
    }

    const ORDER: &str = r#"{"type": "object", "title": "Order", "properties": {
        "name": {"type": "string", "description": "who"},
        "count": {"type": "integer"},
        "price": {"type": "number"},
        "paid": {"type": "boolean"},
        "size": {"type": "string", "enum": ["s", "sm", "\"x\" é", "large"]},
        "level": {"enum": [1, 12, 2.5, null, "1"]},
        "tags": {"type": "array", "items": {"type": "string"}},
        "to": {"type": "object", "properties": {
            "city": {"type": "string"}, "zip": {"type": "integer"}, "zone": {"type": "integer"}},
            "required": ["zip"], "additionalProperties": false},
        "rows": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}},
        "required": ["count", "size", "to"]}"#;

    /// What Pydantic writes for a model with an optional number, a color, a
    /// literal, and one and more of another model.
    const PYDANTIC: &str = r##"{"$defs": {
        "City": {"properties": {"name": {"title": "Name", "type": "string"},
            "color": {"$ref": "#/$defs/Color"}}, "required": ["name", "color"],
            "title": "City", "type": "object", "additionalProperties": false},
        "Color": {"enum": ["red", "blue"], "title": "Color", "type": "string"}},
        "properties": {
        "age": {"anyOf": [{"type": "integer"}, {"type": "null"}], "title": "Age"},
        "paid": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
        "color": {"anyOf": [{"$ref": "#/$defs/Color"}, {"type": "null"}]},
        "kind": {"const": "a", "title": "Kind", "type": "string"},
        "id": {"type": ["integer", "string"]},
        "home": {"$ref": "#/$defs/City"},
        "cities": {"items": {"$ref": "#/$defs/City"}, "type": "array"}},
        "required": ["age", "paid", "color", "kind", "id", "home", "cities"],
        "title": "Trip", "type": "object", "additionalProperties": false}"##;

    /// What OpenAI's Node client sent for a zod object of a name, an integer
    /// and an integer from 0 to 150.
    const ZOD: &str = r#"{"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
        "properties": {"name": {"type": "string"},
        "year": {"type": "integer", "minimum": -9007199254740991, "maximum": 9007199254740991},
        "age": {"type": "integer", "minimum": 0, "maximum": 150}},
        "required": ["name", "year", "age"], "additionalProperties": false}"#;

    /// What agents send for a list of notes and a search with limits.
    const LIMITS: &str = r#"{"type": "object", "properties": {
        "notes": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "object",
            "properties": {"name": {"type": "string", "minLength": 1, "maxLength": 6},
                "words": {"type": "array", "items": {"type": "string", "maxLength": 2},
                    "minItems": 2}},
            "required": ["name", "words"], "additionalProperties": false}},
        "query": {"type": "string", "minLength": 3},
        "cursor": {"type": "string", "maxLength": 14},
        "heat": {"type": "number", "minimum": 0, "maximum": 2},
        "share": {"type": "number", "exclusiveMinimum": -1, "exclusiveMaximum": 1},
        "none": {"type": "array", "maxItems": 0}},
        "required": ["notes", "query", "cursor", "heat", "share", "none"],
        "additionalProperties": false}"#;

    /// Whatever the model prefers, a reply is JSON of the schema, however
    /// few tokens it may have, as long as the shortest one fits.
    #[test]
    fn any_model_writes_json_of_the_schema() {
        for (schema, least) in [
            (ORDER, 60),
            (PYDANTIC, 130),
            (r#"{"type": "string"}"#, 2),
            (r#"{"type": "array", "items": {"type": "boolean"}}"#, 2),
            (r#"{"type": "number"}"#, 1),
            (
                r#"{"type": "object", "properties": {"a": {"type": "integer"}, "ab": {"type": "integer"}}}"#,
                2,
            ),
            (r#"{"type": "object", "properties": {}}"#, 2),
            (ZOD, 40),
            (LIMITS, 120),
        ] {
            let shape = Shape {
                schema: Some(json(schema)),
                ..Shape::default()
            };
            for seed in 0..60 {
                let max = least + seed as usize * 5;
                let (text, end) = reply(&Template::Qwen3, &[], &shape, max, seed);
                let v = Json::parse(text.as_bytes());
                let v = v.unwrap_or_else(|e| panic!("{e}: {text}"));
                assert!(valid(&v, &json(schema)), "{text}");
                // Digits may always follow a number.
                assert!(end == End::Stop || matches!(v, Json::Num(_)), "{text}");
            }
        }
        // Any object, with any JSON in it.
        for schema in [
            r#"{"type": "object"}"#,
            r#"{"type": "array"}"#,
            r#"{"type": "object", "additionalProperties": {"type": "integer", "minimum": 5}}"#,
            "{}",
        ] {
            let shape = Shape {
                schema: Some(json(schema)),
                ..Shape::default()
            };
            for seed in 0..60 {
                let (text, _) = reply(&Template::Qwen3, &[], &shape, 200, seed);
                match Json::parse(text.as_bytes()) {
                    Ok(v) => assert!(valid(&v, &json(schema)), "{text}"),
                    // JSON lets a name come twice.
                    Err(e) => assert!(e.contains("is given twice"), "{e}: {text}"),
                }
            }
        }
    }

    /// A request with the schema of the last one starts its reply anew.
    #[test]
    fn a_guide_starts_again_for_the_next_reply() {
        let tk = tokenizer();
        let shape = Shape {
            schema: Some(json(r#"{"type": "boolean"}"#)),
            ..Shape::default()
        };
        let pieces = Arc::new(Pieces::new(&tk));
        let new = || {
            let guide = Guide::new(&Template::Qwen3, &[], &shape, &pieces);
            guide.unwrap().unwrap()
        };
        let mut last = new();
        for k in tk.encoder().encode("true").unwrap() {
            last.push(k);
        }
        let row = vec![0.0; tk.len()];
        let want = new().keep(&row, &tk.stops, 9);
        assert_eq!(new().or_last(Some(last)).keep(&row, &tk.stops, 9), want);
    }

    /// A guide that forgets its states at every token lets the same tokens
    /// follow, and one that keeps them takes no more than its limit and what
    /// one token adds.
    #[test]
    fn a_guide_that_forgets_lets_the_same_follow() {
        let tk = tokenizer();
        let shape = Shape {
            schema: Some(json(ORDER)),
            ..Shape::default()
        };
        let pieces = Arc::new(Pieces::new(&tk));
        let new = || Guide::new(&Template::Qwen3, &[], &shape, &pieces);
        let [mut keeps, mut forgets] = [(); 2].map(|_| new().unwrap().unwrap());
        let mut noise = Rng(5);
        let mut most = 0;
        for left in (1..400).rev() {
            let row: Vec<f64> = (0..tk.len()).map(|_| noise.uniform()).collect();
            forgets.forget();
            assert!(forgets.sets.len() <= 2 && forgets.ids.len() == forgets.sets.len());
            let kept = keeps.keep(&row, &tk.stops, left).unwrap();
            assert_eq!(forgets.keep(&row, &tk.stops, left).unwrap(), kept);
            most = most.max(forgets.held);
            let best = (0..kept.len()).max_by(|&a, &b| kept[a].total_cmp(&kept[b]));
            let k = best.unwrap() as u32;
            if tk.stops.contains(&k) {
                break;
            }
            assert_eq!(forgets.push(k), keeps.push(k));
        }
        assert!(most < keeps.held, "{most} {}", keeps.held);
        let again = forgets.or_last(Some(keeps));
        assert_eq!(again.at, 0);
    }

    /// A number that ends with the last token that fits is one, even if the
    /// model wants to go on.
    #[test]
    fn a_number_ends_before_what_does_not_fit() {
        let shape = Shape {
            schema: Some(json(r#"{"type": "number"}"#)),
            ..Shape::default()
        };
        for max in 1..12 {
            for seed in 0..100 {
                let (text, _) = reply(&Template::Qwen3, &[], &shape, max, seed);
                let v = Json::parse(text.as_bytes());
                assert!(matches!(v, Ok(Json::Num(_))), "{max}: {text}");
            }
        }
    }

    /// A call that a model has to make reads back as a call of one of the
    /// tools with arguments of its schema, in the form of each template.
    #[test]
    fn any_model_writes_calls_of_the_tools() {
        let tools = [
            format!(r#"{{"type": "function", "function": {{"name": "order", "parameters": {ORDER}}}}}"#),
            r#"{"type": "function", "function": {"name": "stop", "parameters": {"type": "object", "properties": {}}}}"#.into(),
            format!(r#"{{"type": "function", "function": {{"name": "trip", "strict": true, "parameters": {PYDANTIC}}}}}"#),
            format!(r#"{{"type": "function", "function": {{"name": "note", "parameters": {LIMITS}}}}}"#),
        ];
        let (order, trip, note) = (json(ORDER), json(PYDANTIC), json(LIMITS));
        for template in [
            Template::Qwen3,
            Template::Qwen3_5 { json: false },
            Template::Qwen3_5 { json: true },
            Template::Qwen3_8,
            Template::Qwen4 { identity: None },
            Template::Nemotron3 {
                trims: false,
                keeps: false,
                json: false,
            },
        ] {
            let mut names = Vec::new();
            for seed in 0..60 {
                let choice = match seed % 4 {
                    0 => Choice::Named("order".into()),
                    1 => Choice::Named("trip".into()),
                    2 => Choice::Named("note".into()),
                    _ => Choice::Required,
                };
                // The schema is that of a reply without a call.
                let shape = Shape {
                    schema: (seed % 8 > 3).then(|| order.clone()),
                    choice: choice.clone(),
                    ..Shape::default()
                };
                let max = 300 + 5 * seed as usize;
                let (text, end) = reply(&template, &tools, &shape, max, seed);
                assert_eq!(end, End::Stop, "{text}");
                let m = template.read_reply(&text, &tools);
                let m = m.unwrap_or_else(|e| panic!("{e}: {text}"));
                assert_eq!((m.content.as_str(), m.tool_calls.len()), ("", 1), "{text}");
                let call = &m.tool_calls[0];
                let arguments = json(&call.arguments);
                match call.name.as_str() {
                    "order" => assert!(valid(&arguments, &order), "{text}"),
                    "trip" => assert!(valid(&arguments, &trip), "{text}"),
                    "note" => assert!(valid(&arguments, &note), "{text}"),
                    "stop" => assert_eq!(arguments, Json::Obj(Vec::new())),
                    name => panic!("{name}"),
                }
                if let Choice::Named(name) = choice {
                    assert_eq!(call.name, name);
                }
                names.push(call.name.clone());
            }
            assert!(names.iter().any(|n| n == "stop"));
        }
    }

    /// The `parameters` of a strict tool may be a `$ref` or an `anyOf`, whose
    /// objects its calls keep to.
    #[test]
    fn a_strict_tool_keeps_to_what_its_parameters_refer_to() {
        let parts = r##""$defs": {
            "A": {"type": "object", "properties": {"n": {"type": "integer"}, "of": {"enum": ["a", 1]}}, "required": ["n"]},
            "B": {"type": "object", "properties": {"n": {"type": "boolean"}, "s": {"type": "string"}}, "required": ["n", "s"]}}"##;
        let tool = |parameters: &str| {
            [format!(
                r#"{{"function": {{"name": "f", "strict": true, "parameters": {parameters}}}}}"#
            )]
        };
        let shape = Shape {
            choice: Choice::Required,
            ..Shape::default()
        };
        for schema in [
            format!(r##"{{{parts}, "$ref": "#/$defs/A"}}"##),
            format!(
                r##"{{{parts}, "anyOf": [{{"$ref": "#/$defs/A"}}, {{"$ref": "#/$defs/B"}}]}}"##
            ),
        ] {
            for template in [Template::Qwen3, Template::Qwen3_5 { json: false }] {
                for seed in 0..30 {
                    let (text, _) = reply(&template, &tool(&schema), &shape, 200, seed);
                    let m = template.read_reply(&text, &tool(&schema)).unwrap();
                    let arguments = json(&m.tool_calls[0].arguments);
                    assert!(valid(&arguments, &json(&schema)), "{text}");
                }
            }
        }
        let pieces = Arc::new(Pieces::new(&tokenizer()));
        let tools = tool(r#"{"type": "string"}"#);
        let e = Guide::new(&Template::Qwen3, &tools, &shape, &pieces).unwrap_err();
        assert_eq!(
            e,
            "the tool f: `parameters` must be the schema of an object"
        );
    }

    /// Tools that are too large for an automaton still get calls that read,
    /// with any arguments. Only a strict one gives an error, and only for
    /// its own size.
    #[test]
    fn tools_that_are_too_large_take_any_arguments() {
        let pieces = Arc::new(Pieces::new(&tokenizer()));
        let tool = |name: &str, strict: bool, parameters: &str| {
            format!(
                r#"{{"function": {{"name": "{name}", "strict": {strict}, "parameters": {parameters}}}}}"#
            )
        };
        let four = r#"{"type": "object", "properties": {"a": {}, "b": {}, "c": {}, "d": {}}}"#;
        let mut many: Vec<String> = (0..200)
            .map(|i| tool(&format!("t{i}"), false, four))
            .collect();
        let small = r#"{"properties": {"n": {"type": "integer"}}, "required": ["n"]}"#;
        many.push(tool("small", true, small));
        // Each part has the four others in it.
        let defs: Vec<String> = (0..5)
            .map(|i| {
                let others = (0..5).filter(|j| *j != i);
                let others: Vec<String> = others
                    .map(|j| format!(r##""p{j}": {{"type": "array", "items": {{"$ref": "#/$defs/{j}"}}}}, "q{j}": {{"$ref": "#/$defs/{j}"}}"##))
                    .collect();
                format!(r#""{i}": {{"type": "object", "properties": {{{}}}}}"#, others.join(", "))
            })
            .collect();
        let tangled = format!(
            r##"{{"type": "object", "$defs": {{{}}}, "properties": {{"a": {{"$ref": "#/$defs/0"}}}}}}"##,
            defs.join(", ")
        );
        // The first of these leaves almost no room for the second.
        let long = "x".repeat((1 << 18) - 500);
        let long = format!(
            r#"{{"properties": {{"a": {{"const": "{long}"}}}}, "additionalProperties": false}}"#
        );
        let full = |name: &str| tool(name, false, &long);
        let auto = Shape::default();
        let required = Shape {
            choice: Choice::Required,
            ..Shape::default()
        };
        for template in [Template::Qwen3, Template::Qwen3_5 { json: true }] {
            let tangled_one = vec![tool("tangled", false, &tangled)];
            for tools in [many.clone(), tangled_one, vec![full("a"), full("b")]] {
                let guide = Guide::new(&template, &tools, &auto, &pieces);
                assert_eq!(guide.map(|g| g.is_some()), Ok(true));
                for seed in 0..5 {
                    let (text, end) = reply(&template, &tools, &required, 400, seed);
                    assert_eq!(end, End::Stop, "{text}");
                    let m = template.read_reply(&text, &tools).unwrap();
                    assert_eq!(m.tool_calls.len(), 1, "{text}");
                }
            }
            let tools = [tool("tangled", true, &tangled)];
            let e = Guide::new(&template, &tools, &auto, &pieces).unwrap_err();
            assert!(e.starts_with("the tool tangled: "), "{e}");
        }
    }

    /// Text before a call is free, and what follows `<tool_call>` is not.
    #[test]
    fn a_call_in_free_text_keeps_to_its_tool() {
        /// Writes a text and then at random. Counts the tokens that it draws
        /// in steps of its own.
        struct Text(Vec<u8>, Rng);
        impl Predict for Text {
            fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
                let Feed::Next(_, pos) = feed else {
                    panic!("{feed:?}")
                };
                let mut row: Vec<f64> = (0..272).map(|_| 6.0 * self.1.uniform()).collect();
                if let Some(&b) = self.0.get(pos) {
                    row[usize::from(b)] = 100.0;
                }
                Ok(row)
            }

            #[allow(clippy::too_many_arguments)]
            fn steps(
                &mut self,
                token: u32,
                pos: usize,
                classes: usize,
                draw: &Draw,
                rng: &mut Rng,
                steps: usize,
                each: &mut dyn FnMut(u32) -> bool,
            ) -> Result<(), String> {
                crate::sample::host_steps(self, token, pos, classes, draw, rng, steps, &mut |k| {
                    STEPS.with(|s| s.set(s.get() + 1));
                    each(k)
                })
            }
        }
        thread_local!(static STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

        let tk = tokenizer();
        assert_eq!(tk.len(), 272);
        let pieces = Arc::new(Pieces::new(&tk));
        let tools = [r#"{"function": {"name": "f", "parameters": {"properties": {"n": {"type": "integer"}}, "required": ["n"]}}}"#.to_string()];
        let text = "It is < 5 é.\n<tool_call>{\"name\": \"g\"}";
        for (one_call, max) in [(true, 300), (false, 300), (false, 100)] {
            let shape = Shape {
                one_call,
                ..Shape::default()
            };
            let guide = Guide::new(&Template::Qwen3, &tools, &shape, &pieces).unwrap();
            let mut context = Context::new(4096, 4096, tk.len(), Device::Cpu);
            context.append(&[0]);
            context.keep_to(guide);
            let mut model = Text(text.into(), Rng(1));
            STEPS.with(|s| s.set(0));
            context
                .generate(
                    &mut model,
                    true,
                    &Draw::new(0.0, max),
                    &tk.stops,
                    &mut Rng(0),
                    &mut |_, _| true,
                )
                .unwrap();
            let got = tk.decode(&context.tokens()[1..]);
            let m = Template::Qwen3.read_reply(&got, &tools).unwrap();
            assert_eq!(m.content, "It is < 5 é.", "{got}");
            assert_eq!(m.tool_calls[0].name, "f", "{got}");
            let arguments = json(&m.tool_calls[0].arguments);
            assert!(arguments.get("n").is_some(), "{got}");
            if one_call {
                assert!(got.ends_with("</tool_call>"), "{got}");
            }
            // The model writes text by itself, as without tools.
            assert!(STEPS.with(|s| s.get()) >= 10 || max == 100);
        }
    }

    /// The time to find a state does not grow with the square of how many
    /// alternatives it stands for.
    #[test]
    fn many_alternatives_are_found_fast() {
        let n = 300_000;
        let mut automaton = Automaton::default();
        (0..n + 2).for_each(|_| _ = automaton.state());
        for s in 1..=n as u32 {
            automaton.skip(0, s);
            automaton.byte(s, b'a', b'a', n as u32 + 1);
            automaton.byte(s, b'b', b'b', 0);
        }
        automaton.states[n + 1].ends = true;
        let start = std::time::Instant::now();
        let mut guide = Guide {
            left: distances(&automaton),
            seen: vec![false; n + 2],
            automaton,
            pieces: Arc::new(Pieces::new(&tokenizer())),
            closes: true,
            sets: Vec::new(),
            ids: HashMap::new(),
            held: 0,
            room: Guide::MOST,
            at: 0,
        };
        guide.set(vec![0]);
        let [a, b] = b"ab".map(|k| guide.step(0, k));
        assert_eq!(guide.sets[a as usize].states, [n as u32 + 1]);
        assert_eq!(b, 0);
        let took = start.elapsed();
        assert!(took.as_secs() < 3, "{took:?}");
    }

    /// A pattern with more states than any memory holds stays in its room and
    /// the same tokens may follow. Without the room for one token it is refused.
    #[test]
    fn a_large_pattern_stays_in_its_room() {
        let tk = tokenizer();
        let shape = Shape {
            schema: Some(json(
                r#"{"type": "string", "pattern": "^[ab]*a[ab]{300}$"}"#,
            )),
            ..Shape::default()
        };
        let pieces = Arc::new(Pieces::new(&tk));
        let new = |room: usize| {
            let guide = Guide::new(&Template::Qwen3, &[], &shape, &pieces);
            Guide {
                room,
                ..guide.unwrap().unwrap()
            }
        };
        let row = vec![0.0; tk.len()];
        let (mut small, mut large) = (new(1 << 16), new(usize::MAX));
        let mut noise = Rng(0);
        for i in 0..200 {
            let kept = small.keep(&row, &tk.stops, 9999).unwrap();
            assert_eq!(kept, large.keep(&row, &tk.stops, 9999).unwrap(), "{i}");
            let k = match i {
                0 => b'"',
                _ => b"ab"[usize::from(noise.uniform() < 0.5)],
            };
            assert!(small.push(k.into()) && large.push(k.into()));
            assert!(small.held <= 1 << 16, "{i}: {}", small.held);
        }
        assert!(large.held > 1 << 17, "{}", large.held);
        let e = new(1000).keep(&row, &tk.stops, 9999).unwrap_err();
        assert!(e.contains("too much memory"), "{e}");
    }

    #[test]
    fn says_what_it_cannot_keep_to() {
        let pieces = Arc::new(Pieces::new(&tokenizer()));
        let schema = |s: &str| {
            let shape = Shape {
                schema: Some(json(s)),
                ..Shape::default()
            };
            Guide::new(&Template::Qwen3, &[], &shape, &pieces).map(|g| g.is_some())
        };
        for (text, want) in [
            (
                r#"{"type": "string", "format": "date"}"#,
                "`format` is not a part of JSON Schema",
            ),
            (
                r#"{"type": "string", "maxLength": 5000}"#,
                "frugl counts up to 4096 for `maxLength`",
            ),
            (
                r#"{"type": "array", "minItems": 2, "maxItems": 1}"#,
                "`minItems` is above `maxItems`",
            ),
            (
                r#"{"type": "string", "pattern": "a(?=b)"}"#,
                "frugl does not keep to a group that starts with `(?` in the `pattern` a(?=b)",
            ),
            (
                r#"{"type": "object", "properties": {"a": {"type": "array", "items": {"allOf": []}}}}"#,
                "the property a: `items`: `allOf` is not",
            ),
            (r#"{"type": 1}"#, "`type` must be a name or a list of names"),
            (r#"{"anyOf": []}"#, "`anyOf` is empty"),
            (
                r#"{"type": "string", "anyOf": [{"const": "a"}]}"#,
                "`anyOf` must stand without `type` next to it",
            ),
            (r##"{"$ref": "#/$defs/A"}"##, "the schema has no #/$defs/A"),
            (
                r##"{"$defs": {"A": {"type": "array", "items": {"$ref": "#/$defs/A"}}}, "$ref": "#/$defs/A"}"##,
                "`items`: `$ref` #/$defs/A leads back to itself",
            ),
            (r#"{"type": "date"}"#, "the type \"date\" is not one of"),
            (
                r#"{"type": "object", "properties": {"a": {"type": "number", "minimum": 2, "maximum": 1}}}"#,
                "the property a: no number of up to 18 digits is within its bounds",
            ),
            (
                r#"{"type": "integer", "enum": [1, 9], "maximum": 5}"#,
                "frugl does not keep to `maximum` next to `enum` or `const`",
            ),
            (
                r#"{"type": "string", "enum": [1]}"#,
                "`enum` or `const` has no value of its `type`",
            ),
            (
                r#"{"type": "object", "properties": {}, "required": ["b"]}"#,
                "`required` names b, which `properties` does not have",
            ),
            (
                r#"{"type": "object", "required": ["a"]}"#,
                "`required` names a, which `properties` does not have",
            ),
        ] {
            let e = schema(text).unwrap_err();
            assert!(e.starts_with(want), "{e}");
        }
        assert_eq!(schema(ORDER), Ok(true));

        // Each part names the next one twice.
        let defs: Vec<String> = (0..20)
            .map(|i| {
                let next = format!(r##"{{"$ref": "#/$defs/{}"}}"##, i + 1);
                format!(r#""{i}": {{"properties": {{"a": {next}, "b": {next}}}}}"#)
            })
            .collect();
        let doubled = format!(
            r##"{{"$defs": {{{}, "20": {{"type": "null"}}}}, "$ref": "#/$defs/0"}}"##,
            defs.join(", ")
        );
        let e = schema(&doubled).unwrap_err();
        assert!(e.contains("the schema is too large"), "{e}");

        // A tool may have such parts unless it is `strict`.
        let tool = |strict: bool| {
            [format!(
                r#"{{"function": {{"name": "f", "strict": {strict}, "parameters": {{"type": "object",
                 "properties": {{"a": {{"allOf": [{{"type": "string"}}]}}}}}}}}}}"#
            )]
        };
        let guide = |tools: &[String], choice: Choice| {
            let shape = Shape {
                choice,
                ..Shape::default()
            };
            Guide::new(&Template::Qwen3, tools, &shape, &pieces).map(|g| g.is_some())
        };
        assert_eq!(guide(&tool(false), Choice::Auto), Ok(true));
        let e = guide(&tool(true), Choice::Auto).unwrap_err();
        assert!(e.starts_with("the tool f: the property a: `allOf`"), "{e}");
        let e = guide(&tool(false), Choice::Named("g".into())).unwrap_err();
        assert_eq!(e, "`tools` has no tool g");
    }
}
