//! What a reply may be when a request gives a JSON Schema or tools: an
//! automaton that reads the reply a byte at a time.
//!
//! JSON of a schema without references nests only as deep as the schema,
//! so a finite automaton reads it and no stack is needed. The JSON has the
//! spaces that Python's `json.dumps` writes and the members of an object in
//! the order of the schema, as chat templates show JSON to a model.

use crate::Template;
use crate::chat::{is_text, written};
use crate::json::{Json, quote};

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

/// How deep lists and objects nest in a value that a schema leaves open.
const OPEN_DEPTH: usize = 3;

/// The most digits of an integer, and of each part of a number. An integer
/// of so many fits in 64 bits.
const DIGITS: usize = 18;

/// The most states of an automaton.
const MAX_STATES: usize = 1 << 18;

const CALL: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";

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
}

#[derive(Clone, PartialEq, Debug, Default)]
pub(crate) struct State {
    /// The states that the bytes from the first to the second lead to.
    pub bytes: Vec<(u8, u8, u32)>,
    /// The states that no byte leads to.
    pub skips: Vec<u32>,
    /// Whether the reply may end here.
    pub ends: bool,
    /// Whether the reply is free text here, which may have special tokens.
    pub free: bool,
}

/// What to do with the parts of a schema that frugl does not know.
#[derive(Copy, Clone, PartialEq)]
enum Unknown {
    /// Say so.
    Refuse,
    /// Allow any JSON there.
    Open,
}

type Built = Result<u32, String>;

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
        if let Some(schema) = &shape.schema {
            let end = a.value(start, schema, Unknown::Refuse)?;
            a.states[end as usize].ends = true;
        }
        if !tools.is_empty() {
            // Free text, or the schema, comes before calls only if the
            // model may also not call a tool.
            let free = shape.choice == Choice::Auto && shape.schema.is_none();
            let (text, open) = match free {
                true => a.until(start, CALL.as_bytes()),
                false => (start, a.text(start, CALL)),
            };
            if free {
                for s in text..open {
                    a.states[s as usize].ends = true;
                    a.states[s as usize].free = true;
                }
            }
            let close = a.state();
            let mut known = false;
            for tool in tools {
                let tool = Json::parse(tool.as_bytes())?;
                let f = tool.get("function").unwrap_or(&tool);
                let name = (f.get("name").and_then(Json::as_str)).ok_or("a tool has no `name`")?;
                if matches!(&shape.choice, Choice::Named(n) if n != name) {
                    continue;
                }
                known = true;
                let end = a
                    .call(open, template, name, f)
                    .map_err(|e| format!("the tool {name}: {e}"))?;
                a.skip(end, close);
            }
            if let (Choice::Named(n), false) = (&shape.choice, known) {
                return Err(format!("`tools` has no tool {n}"));
            }
            match free && !shape.one_call {
                true => a.skip(close, text),
                false => a.states[close as usize].ends = true,
            }
        } else if shape.schema.is_none() {
            return Ok(None);
        }
        if a.states.len() > MAX_STATES {
            return Err("the schema is too large".into());
        }
        Ok(Some(a))
    }

    fn state(&mut self) -> u32 {
        self.states.push(State::default());
        self.states.len() as u32 - 1
    }

    fn skip(&mut self, from: u32, to: u32) {
        self.states[from as usize].skips.push(to);
    }

    fn byte(&mut self, from: u32, first: u8, last: u8, to: u32) {
        self.states[from as usize].bytes.push((first, last, to));
    }

    /// Reads `text` after `from`. Returns the state after it, as the
    /// functions below do.
    fn text(&mut self, from: u32, text: &str) -> u32 {
        text.bytes().fold(from, |at, b| {
            let next = self.state();
            self.byte(at, b, b, next);
            next
        })
    }

    /// Reads any bytes up to the first `end` and that. Returns the first of
    /// the states before the end, which follow each other, and the state
    /// after it.
    fn until(&mut self, from: u32, end: &[u8]) -> (u32, u32) {
        let first = self.states.len() as u32;
        for _ in 0..=end.len() {
            self.state();
        }
        self.skip(from, first);
        // In state `i` the last `i` bytes are the first of `end`.
        for i in 0..end.len() {
            let mut low = 0;
            let mut marks: Vec<u8> = end[..=i].to_vec();
            marks.sort_unstable();
            marks.dedup();
            for b in marks {
                let seen = [&end[..i], &[b]].concat();
                let k = (0..=i + 1).rfind(|&k| seen.ends_with(&end[..k]));
                if b > low {
                    self.byte(first + i as u32, low, b - 1, first);
                }
                self.byte(first + i as u32, b, b, first + k.unwrap_or(0) as u32);
                low = b + 1;
            }
            self.byte(first + i as u32, low, 255, first);
        }
        (first, first + end.len() as u32)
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
        // The states with one, two and three bytes of a character to come.
        let [one, two, three] = [(); 3].map(|_| self.state());
        self.byte(one, 0x80, 0xbf, body);
        self.byte(two, 0x80, 0xbf, one);
        self.byte(three, 0x80, 0xbf, two);
        self.byte(body, 0xc2, 0xdf, one);
        self.byte(body, 0xe1, 0xec, two);
        self.byte(body, 0xee, 0xef, two);
        self.byte(body, 0xf1, 0xf3, three);
        // The first bytes after which not every second byte is UTF-8.
        for (b, first, last, to) in [
            (0xe0, 0xa0, 0xbf, one),
            (0xed, 0x80, 0x9f, one),
            (0xf0, 0x90, 0xbf, two),
            (0xf4, 0x80, 0x8f, two),
        ] {
            let second = self.state();
            self.byte(body, b, b, second);
            self.byte(second, first, last, to);
        }
        end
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

    /// Reads one of `texts`.
    fn one_of(&mut self, from: u32, texts: &[String]) -> u32 {
        let end = self.state();
        for t in texts {
            let at = self.text(from, t);
            self.skip(at, end);
        }
        end
    }

    /// Reads any number of what `item` reads between `open` and `close`.
    fn list(
        &mut self,
        from: u32,
        open: &str,
        close: &str,
        item: &mut dyn FnMut(&mut Automaton, u32) -> Built,
    ) -> Built {
        let start = self.text(from, open);
        let end = self.text(start, close);
        let first = self.state();
        self.skip(start, first);
        let after = item(self, first)?;
        let last = self.text(after, close);
        self.skip(last, end);
        let next = self.text(after, ", ");
        self.skip(next, first);
        Ok(end)
    }

    /// Reads any JSON value, with lists and objects in it up to `depth`.
    fn open(&mut self, from: u32, depth: usize) -> Built {
        let end = self.one_of(from, &["true", "false", "null"].map(String::from));
        let string = self.string(from);
        self.skip(string, end);
        let number = self.number(from);
        self.skip(number, end);
        if depth > 0 {
            let list = self.list(from, "[", "]", &mut |a, at| a.open(at, depth - 1))?;
            self.skip(list, end);
            let object = self.open_object(from, depth)?;
            self.skip(object, end);
        }
        Ok(end)
    }

    /// Reads any object.
    fn open_object(&mut self, from: u32, depth: usize) -> Built {
        self.list(from, "{", "}", &mut |a, at| {
            let key = a.string(at);
            let value = a.text(key, ": ");
            a.open(value, depth - 1)
        })
    }

    /// Reads a value of `schema`.
    fn value(&mut self, from: u32, schema: &Json, unknown: Unknown) -> Built {
        match self.typed(from, schema, unknown) {
            // What was built for the part leads to no end, so no reply
            // goes there.
            Err(_) if unknown == Unknown::Open => self.open(from, OPEN_DEPTH),
            r => r,
        }
    }

    fn typed(&mut self, from: u32, schema: &Json, unknown: Unknown) -> Built {
        let Json::Obj(members) = schema else {
            return Err("a schema must be an object".into());
        };
        let known = |k: &str| {
            let read = ["type", "enum", "properties", "required", "items"];
            NOTES.contains(&k) || read.contains(&k) || k == "additionalProperties"
        };
        if let Some((k, _)) = members.iter().find(|(k, _)| !known(k))
            && unknown == Unknown::Refuse
        {
            return Err(format!(
                "`{k}` is not a part of JSON Schema that frugl keeps to. It reads `type`, \
                 `properties`, `required`, `items` and `enum`"
            ));
        }
        let kind = match schema.get("type") {
            Some(Json::Str(t)) => Some(t.as_str()),
            Some(_) => return Err("`type` must be one name".into()),
            None if schema.get("properties").is_some() => Some("object"),
            None if schema.get("items").is_some() => Some("array"),
            None => None,
        };
        if let Some(list) = choices(schema)? {
            let texts: Vec<String> = list.iter().map(|v| v.tojson()).collect();
            return Ok(self.one_of(from, &texts));
        }
        match kind {
            Some("string") => Ok(self.string(from)),
            Some("integer") => Ok(self.integer(from)),
            Some("number") => Ok(self.number(from)),
            Some("boolean") => Ok(self.one_of(from, &["true", "false"].map(String::from))),
            Some("array") => match schema.get("items") {
                Some(items) => self.list(from, "[", "]", &mut |a, at| {
                    (a.value(at, items, unknown)).map_err(|e| format!("`items`: {e}"))
                }),
                None => self.list(from, "[", "]", &mut |a, at| a.open(at, OPEN_DEPTH - 1)),
            },
            Some("object") => self.object(from, schema, unknown),
            None if matches!(unknown, Unknown::Open) || !has_rules(members) => {
                self.open(from, OPEN_DEPTH)
            }
            None => Err("it has no `type`".into()),
            Some(t) => Err(format!(
                "the type \"{t}\" is not one of object, array, string, number, integer and boolean"
            )),
        }
    }

    /// Reads an object: the properties of `schema` in their order, of
    /// which those that are not required may be left out. Without
    /// `properties` it is any object.
    fn object(&mut self, from: u32, schema: &Json, unknown: Unknown) -> Built {
        let Some(list) = properties(schema, unknown)? else {
            return self.open_object(from, OPEN_DEPTH);
        };
        // The states before each property, if none or some were written.
        let mut none = self.text(from, "{");
        let mut some = self.state();
        for (name, property, required) in list {
            let key = self.text(none, &quote(name));
            let comma = self.text(some, ", ");
            let other = self.text(comma, &quote(name));
            self.skip(other, key);
            let value = self.text(key, ": ");
            let end = (self.value(value, property, unknown))
                .map_err(|e| format!("the property {name}: {e}"))?;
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

    /// Reads the rest of a call of the function `f`, `name`, after
    /// `<tool_call>`, as `template` writes it.
    fn call(&mut self, from: u32, template: &Template, name: &str, f: &Json) -> Built {
        let unknown = match f.get("strict") {
            Some(Json::Bool(true)) => Unknown::Refuse,
            _ => Unknown::Open,
        };
        let nothing = Json::Obj(Vec::new());
        let schema = f.get("parameters").unwrap_or(&nothing);
        let json = match template {
            Template::Qwen3_5 { json } => Some(*json),
            Template::Qwen3_8 => Some(true),
            _ => None,
        };
        if let Some(json) = json {
            let at = self.text(from, &format!("\n<function={name}>\n"));
            let at = self.parameters(at, schema, unknown, json)?;
            return Ok(self.text(at, &format!("</function>\n{CALL_END}")));
        }
        let head = format!("\n{{\"name\": {}, \"arguments\": ", quote(name));
        let at = self.text(from, &head);
        let end = self.object(at, schema, unknown)?;
        Ok(self.text(end, &format!("}}\n{CALL_END}")))
    }

    /// Reads the arguments of a call as Qwen 3.5 and later write them, each
    /// in a tag. `json` says whether true is `true` or Python's `True`.
    fn parameters(&mut self, from: u32, schema: &Json, unknown: Unknown, json: bool) -> Built {
        const END: &str = "</parameter>";
        let Some(list) = properties(schema, unknown)? else {
            let at = self.text(from, "<parameter=");
            let name = self.state();
            for (first, last) in [(b'a', b'z'), (b'A', b'Z'), (b'0', b'9'), (b'_', b'_')] {
                self.byte(at, first, last, name);
                self.byte(name, first, last, name);
            }
            let value = self.text(name, ">\n");
            let (_, end) = self.until(value, END.as_bytes());
            let end = self.text(end, "\n");
            self.skip(end, from);
            return Ok(from);
        };
        let mut at = from;
        for (name, property, required) in list {
            let value = self.text(at, &format!("<parameter={name}>\n"));
            let kind = property.get("type").and_then(Json::as_str);
            let end = if let Some(list) = choices(property)? {
                let texts: Vec<String> = list.iter().map(|v| written(v, json)).collect();
                self.one_of(value, &texts)
            } else if is_text(Some(property)) {
                // Text without quotes, up to the end of the tag.
                let (_, end) = self.until(value, END.as_bytes());
                let end = self.text(end, "\n");
                if !required {
                    self.skip(at, end);
                }
                at = end;
                continue;
            } else if kind == Some("boolean") && !json {
                self.one_of(value, &["True", "False"].map(String::from))
            } else {
                (self.value(value, property, unknown))
                    .map_err(|e| format!("the property {name}: {e}"))?
            };
            let end = self.text(end, &format!("\n{END}\n"));
            if !required {
                self.skip(at, end);
            }
            at = end;
        }
        Ok(at)
    }
}

/// Whether a schema with `members` says anything about what is valid.
fn has_rules(members: &[(String, Json)]) -> bool {
    members.iter().any(|(k, _)| !NOTES.contains(&k.as_str()))
}

/// The name of a property, its schema and whether it is required.
type Property<'a> = (&'a str, &'a Json, bool);

/// The properties of the object `schema`, each with whether it is required,
/// or `None` if it takes any.
fn properties(schema: &Json, unknown: Unknown) -> Result<Option<Vec<Property<'_>>>, String> {
    let closed = match schema.get("additionalProperties") {
        Some(Json::Bool(b)) => !b,
        Some(_) if unknown == Unknown::Refuse => {
            return Err("`additionalProperties` must be true or false".into());
        }
        _ => false,
    };
    let list = match schema.get("properties") {
        Some(Json::Obj(list)) => &list[..],
        Some(_) => return Err("`properties` must be an object".into()),
        None if closed => &[],
        None => return Ok(None),
    };
    let required: Vec<&str> = match schema.get("required") {
        Some(Json::Arr(names)) => names.iter().filter_map(Json::as_str).collect(),
        Some(_) => return Err("`required` must be a list of names".into()),
        None => Vec::new(),
    };
    let missing = (required.iter()).find(|r| list.iter().all(|(k, _)| k != *r));
    if let (Some(name), Unknown::Refuse) = (missing, unknown) {
        return Err(format!("`properties` has no {name}, which is required"));
    }
    let list = list.iter();
    Ok(Some(
        list.map(|(k, v)| (k.as_str(), v, required.contains(&k.as_str())))
            .collect(),
    ))
}

/// The values of the `enum` of `schema`, if it has one, that are of its
/// `type`.
fn choices(schema: &Json) -> Result<Option<Vec<&Json>>, String> {
    let list = match schema.get("enum") {
        None => return Ok(None),
        Some(Json::Arr(list)) => list,
        Some(_) => return Err("`enum` must be a list".into()),
    };
    let kind = schema.get("type").and_then(Json::as_str);
    let list: Vec<&Json> = (list.iter())
        .filter(|v| kind.is_none_or(|k| is_a(v, k)))
        .collect();
    match list.is_empty() {
        true => Err("`enum` has no value of its `type`".into()),
        false => Ok(Some(list)),
    }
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
