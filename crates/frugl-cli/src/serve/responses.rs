//! OpenAI's Responses API for `frugl serve`, which Codex and the OpenAI Agents
//! SDK speak: what a request to `/v1/responses` asks for, as the
//! [`ChatRequest`] that the chat path answers, and the JSON of the reply.
//!
//! frugl keeps no responses, so a request has the whole conversation in its
//! `input`, as these clients send it.

use super::{
    Accepts, Api, ApiError, ChatRequest, Members, flag, no_tools, now, picture_of, unread,
};
use frugl_train::json::{Json, quote, start_of};
use frugl_train::{Choice, Message, Role, Shape, ToolCall};
use std::collections::HashMap;

/// Where clients send a conversation.
pub(super) const PATH: &str = "/v1/responses";

/// The members of a request that frugl reads or refuses, and those that say
/// nothing about the reply or only how long the model may think.
const MEMBERS: [&str; 24] = [
    "background",
    "client_metadata",
    "conversation",
    "include",
    "input",
    "instructions",
    "max_output_tokens",
    "metadata",
    "min_p",
    "model",
    "parallel_tool_calls",
    "previous_response_id",
    "prompt_cache_key",
    "prompt_cache_retention",
    "reasoning",
    "safety_identifier",
    "service_tier",
    "store",
    "stream",
    "stream_options",
    "temperature",
    "text",
    "tool_choice",
    "tools",
];

/// How a request names a tool that the model knows by another name or that
/// takes text in place of JSON.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Named {
    name: String,
    namespace: Option<String>,
    /// Whether its calls have one text, the `input`.
    custom: bool,
}

/// The tools of a request by the names that the model knows them by.
pub(super) type Names = HashMap<String, Named>;

/// The most bytes of the name that the model knows a tool by. The name of a
/// namespace counts for each of its tools.
const LONGEST_NAME: usize = 160;

fn bad(message: String) -> ApiError {
    ApiError::new(400, message)
}

/// The name that the model knows the tool `name` of a `namespace` by.
fn known_as(namespace: Option<&str>, name: &str) -> String {
    match namespace {
        Some(space) => format!("{space}__{name}"),
        None => name.to_string(),
    }
}

/// The request of the JSON `body`, whose messages may have what `accepts`
/// says. What would change the reply in a way that frugl cannot do is
/// refused.
pub(super) fn parse(body: &[u8], accepts: Accepts) -> Result<ChatRequest, ApiError> {
    let root = Json::parse(body).map_err(|e| bad(format!("the body is not JSON: {e}")))?;
    if !matches!(root, Json::Obj(_)) {
        return Err(bad("the body is not a JSON object".into()));
    }
    for name in ["previous_response_id", "conversation"] {
        if root.get(name).is_some() {
            let e = format!(
                "frugl keeps no responses: leave out `{name}` and send the whole conversation as \
                 `input`"
            );
            return Err(bad(e).param(name));
        }
    }
    if flag(root.get("background"), "background")? {
        let e = "frugl answers while you wait, so leave out `background`";
        return Err(bad(e.into()).param("background"));
    }
    let mut odd = unread(&root, &[&MEMBERS[..], &["top_k", "top_p"]].concat(), "");
    let mut names = Names::new();
    let mut tools = Vec::new();
    match root.get("tools") {
        None => {}
        Some(Json::Arr(list)) => {
            for (i, t) in list.iter().enumerate() {
                add_tool(t, None, &mut tools, &mut names, &mut odd)
                    .map_err(|e| bad(format!("tools[{i}]: {e}")).param("tools"))?;
            }
        }
        Some(_) => return Err(bad("`tools` must be a list of tools".into()).param("tools")),
    }
    let mut shape = Shape::default();
    match root.get("tool_choice") {
        None => {}
        Some(Json::Str(c)) if c == "auto" => {}
        Some(Json::Str(c)) if c == "none" => tools.clear(),
        Some(Json::Str(c)) if c == "required" => shape.choice = Choice::Required,
        Some(c) => match (c.get("type").and_then(Json::as_str), word(c, "name")) {
            (Some("function" | "custom"), Ok(name)) => {
                let space = c.get("namespace").and_then(Json::as_str);
                shape.choice = Choice::Named(known_as(space, name));
            }
            _ => {
                let e = "`tool_choice` must be \"auto\", \"none\", \"required\" or have the \
                         `type` \"function\" and a `name`";
                return Err(bad(e.into()).param("tool_choice"));
            }
        },
    }
    if tools.is_empty() && shape.choice != Choice::Auto {
        let e = "`tool_choice` asks for a call and there are no `tools` that frugl can call";
        return Err(bad(e.into()).param("tool_choice"));
    }
    shape.one_call = root.get("parallel_tool_calls") == Some(&Json::Bool(false));
    if let Some(format) = root.get("text").and_then(|t| t.get("format")) {
        let bad = |e: &str| bad(e.into()).param("text");
        shape.schema = match format.get("type").and_then(Json::as_str) {
            Some("text") => None,
            Some("json_object") => {
                Some(Json::Obj(vec![("type".into(), Json::Str("object".into()))]))
            }
            Some("json_schema") => {
                let schema = format.get("schema");
                let e = "`text.format` has no `schema`";
                Some(schema.ok_or_else(|| bad(e))?.clone())
            }
            _ => {
                return Err(bad(
                    "the `type` of `text.format` must be \"text\", \"json_object\" or \
                     \"json_schema\"",
                ));
            }
        };
    }
    if !accepts.tools && !tools.is_empty() {
        return Err(no_tools("tools"));
    }
    let mut talk = Conversation {
        accepts,
        messages: Vec::new(),
        pictures: Vec::new(),
    };
    if let Some(text) = root.get("instructions") {
        let text = text.as_str();
        let text = text.ok_or_else(|| bad("`instructions` must be a string".into()))?;
        if !text.is_empty() {
            talk.messages.push(Message::new(Role::System, text));
        }
    }
    let before = talk.messages.len();
    match root.get("input") {
        Some(Json::Str(text)) => talk.messages.push(Message::new(Role::User, text)),
        Some(Json::Arr(items)) => {
            for (i, item) in items.iter().enumerate() {
                talk.read(item)
                    .map_err(|e| bad(format!("input[{i}]: {e}")).param("input"))?;
            }
        }
        _ => {
            let e = "`input` must be a string or a list of items";
            return Err(bad(e.into()).param("input"));
        }
    }
    if talk.messages.len() == before {
        return Err(bad("`input` is empty".into()).param("input"));
    }
    let calls = |m: &Message| m.role == Role::Tool || !m.tool_calls.is_empty();
    if !accepts.tools && talk.messages.iter().any(calls) {
        return Err(no_tools("input"));
    }
    let members = Members(&root);
    let max_tokens = members.count("max_output_tokens")?;
    if max_tokens == Some(0) {
        let e = "`max_output_tokens` must be at least 1";
        return Err(bad(e.into()).param("max_output_tokens"));
    }
    let whole = |n: u64| n.min(usize::MAX as u64) as usize;
    Ok(ChatRequest {
        api: Api::Responses,
        count: false,
        messages: talk.messages,
        pictures: talk.pictures,
        listed: tools.len(),
        tools,
        names,
        shape,
        max_tokens: max_tokens.map(whole),
        temperature: members.temperature()?,
        top_k: members.count("top_k")?.map(whole),
        top_p: members.top_p()?,
        min_p: members.min_p()?,
        stop: Vec::new(),
        stream: flag(root.get("stream"), "stream")?,
        include_usage: true,
        seed: None,
        logprobs: None,
        unread: odd,
    })
}

fn word<'a>(v: &'a Json, name: &str) -> Result<&'a str, String> {
    let text = v.get(name).and_then(Json::as_str);
    text.ok_or_else(|| format!("no `{name}` string"))
}

/// Adds the tool `t`, which may be one of a `namespace`, to `tools` as the
/// chat template takes them. Codex names web search in each request. frugl
/// has none, so the model is not told of the tools that OpenAI runs, and
/// their types go to `odd`.
fn add_tool(
    t: &Json,
    namespace: Option<&str>,
    tools: &mut Vec<String>,
    names: &mut Names,
    odd: &mut Vec<String>,
) -> Result<(), String> {
    let kind = word(t, "type")?;
    let custom = kind == "custom";
    let text = |s: &str| Json::Str(s.into());
    let parameters = match kind {
        "function" => t.get("parameters").cloned(),
        "custom" => {
            if (t.get("format")).is_some_and(|f| f.get("type") != Some(&text("text"))) {
                odd.push("tools.format".into());
            }
            let input = Json::Obj(vec![("type".into(), text("string"))]);
            Some(Json::Obj(vec![
                ("type".into(), text("object")),
                (
                    "properties".into(),
                    Json::Obj(vec![("input".into(), input)]),
                ),
                ("required".into(), Json::Arr(vec![text("input")])),
            ]))
        }
        "namespace" if namespace.is_none() => {
            let Some(Json::Arr(list)) = t.get("tools") else {
                return Err("the namespace has no list of `tools`".into());
            };
            let space = word(t, "name")?;
            return (list.iter()).try_for_each(|t| add_tool(t, Some(space), tools, names, odd));
        }
        other => {
            odd.push(format!("tools.{other}"));
            return Ok(());
        }
    };
    let name = word(t, "name")?;
    let length = namespace.map_or(0, |s| s.len() + 2) + name.len();
    if length > LONGEST_NAME {
        let with = if namespace.is_some() {
            " with its namespace"
        } else {
            ""
        };
        return Err(format!(
            "the `name` of a tool{with} has {length} bytes: make it {LONGEST_NAME} or shorter"
        ));
    }
    let known = known_as(namespace, name);
    let mut function = vec![("name".to_string(), text(&known))];
    if let Some(about) = t.get("description") {
        function.push(("description".into(), about.clone()));
    }
    if let Some(parameters) = parameters {
        function.push(("parameters".into(), parameters));
    }
    if t.get("strict") == Some(&Json::Bool(true)) {
        function.push(("strict".into(), Json::Bool(true)));
    }
    let tool = Json::Obj(vec![
        ("type".into(), text("function")),
        ("function".into(), Json::Obj(function)),
    ]);
    tools.push(tool.tojson());
    let named = Named {
        name: name.into(),
        namespace: namespace.map(str::to_string),
        custom,
    };
    match names.insert(known.clone(), named) {
        Some(_) => Err(format!("two tools have the name {known:?}")),
        None => Ok(()),
    }
}

/// The messages of a request as its items are read.
struct Conversation<'a> {
    accepts: Accepts<'a>,
    messages: Vec<Message>,
    pictures: Vec<Vec<u8>>,
}

impl Conversation<'_> {
    fn read(&mut self, item: &Json) -> Result<(), String> {
        // A message may leave out its type.
        let kind = match item.get("type") {
            None => "message",
            Some(_) => word(item, "type")?,
        };
        match kind {
            "message" => self.message(item),
            "function_call" => {
                let arguments = word(item, "arguments")?.trim();
                let arguments = if arguments.is_empty() {
                    "{}"
                } else {
                    arguments
                };
                Json::parse(arguments.as_bytes())
                    .map_err(|e| format!("`arguments` is not JSON: {e}"))?;
                self.call(item, arguments.to_string())
            }
            "custom_tool_call" => {
                let input = Json::Str(word(item, "input")?.into());
                self.call(item, Json::Obj(vec![("input".into(), input)]).tojson())
            }
            "function_call_output" | "custom_tool_call_output" => {
                let output = item.get("output").ok_or("no `output`")?;
                let mut pictures = String::new();
                let text = self.text(output, Role::Tool, &mut pictures)?;
                let mut result = Message::new(Role::Tool, &text);
                result.call_ids = vec![word(item, "call_id")?.into()];
                self.messages.push(result);
                // The chat templates write only text in the result of a tool.
                if !pictures.is_empty() {
                    self.messages.push(Message::new(Role::User, &pictures));
                }
                Ok(())
            }
            // The thoughts of another model, which only OpenAI can read.
            "reasoning" => Ok(()),
            other => Err(format!(
                "frugl reads the items `message`, `function_call`, `custom_tool_call` and their \
                 outputs, not `{}`",
                start_of(other)
            )),
        }
    }

    fn message(&mut self, item: &Json) -> Result<(), String> {
        let role = match word(item, "role")? {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "system" | "developer" => Role::System,
            other => {
                return Err(format!(
                    "the role {:?} is not system, developer, user or assistant",
                    start_of(other)
                ));
            }
        };
        let content = item.get("content").ok_or("no `content`")?;
        let mut pictures = String::new();
        let text = self.text(content, role, &mut pictures)?;
        self.messages.push(Message::new(role, &text));
        Ok(())
    }

    /// Adds the call `item` to the message of the assistant that it follows,
    /// as the chat templates write a reply.
    fn call(&mut self, item: &Json, arguments: String) -> Result<(), String> {
        let space = item.get("namespace").and_then(Json::as_str);
        let call = ToolCall {
            name: known_as(space, word(item, "name")?),
            arguments,
        };
        let id = word(item, "call_id")?.to_string();
        if (self.messages.last()).is_none_or(|m| m.role != Role::Assistant) {
            self.messages.push(Message::new(Role::Assistant, ""));
        }
        let reply = self.messages.last_mut().unwrap();
        reply.tool_calls.push(call);
        reply.call_ids.push(id);
        Ok(())
    }

    /// The text of `content`, a string or a list of parts. What stands for the
    /// pictures of a tool goes to `pictures`.
    fn text(
        &mut self,
        content: &Json,
        role: Role,
        pictures: &mut String,
    ) -> Result<String, String> {
        let parts = match content {
            Json::Str(text) => return Ok(text.clone()),
            Json::Arr(parts) => parts,
            _ => return Err("the content must be a string or a list of parts".into()),
        };
        let mut text = String::new();
        for part in parts {
            match word(part, "type")? {
                "input_text" | "output_text" | "text" => {
                    // Codex writes a block of its own in each part.
                    if !text.is_empty() && role != Role::Assistant {
                        text.push('\n');
                    }
                    text += word(part, "text")?;
                }
                "refusal" => text += word(part, "refusal")?,
                "input_image" => {
                    let mark = self.accepts.pictures?;
                    self.pictures.push(picture_of(part)?);
                    match role {
                        Role::User => text += mark,
                        Role::Tool => *pictures += mark,
                        _ => return Err("only the user and a tool can send a picture".into()),
                    }
                }
                other => {
                    return Err(format!(
                        "frugl reads only the parts `input_text`, `output_text` and \
                         `input_image`, not `{}`",
                        start_of(other)
                    ));
                }
            }
        }
        Ok(text)
    }
}

/// A reply as it is written.
pub(super) struct Reply<'a> {
    pub id: &'a str,
    pub model: &'a str,
    pub created: u64,
    /// The number of the request, for the ids of its calls.
    pub n: usize,
    pub names: &'a Names,
}

/// Where a reply is in its life.
pub(super) enum State<'a> {
    Runs,
    /// Done, or cut off for the reason, with the tokens of the prompt, those
    /// of them that came from the cache and those of the reply.
    Ended(Option<&'a str>, [usize; 3]),
}

impl Reply<'_> {
    /// The whole response with the items `output`.
    pub fn whole(&self, output: &[String], state: &State) -> String {
        let (status, details, usage) = match state {
            State::Runs => ("in_progress", "null".to_string(), "null".to_string()),
            State::Ended(cut, [prompt, cached, written]) => (
                if cut.is_some() {
                    "incomplete"
                } else {
                    "completed"
                },
                cut.map_or("null".into(), |r| format!(r#"{{"reason":"{r}"}}"#)),
                format!(
                    r#"{{"input_tokens":{prompt},"input_tokens_details":{{"cached_tokens":{cached}}},"output_tokens":{written},"output_tokens_details":{{"reasoning_tokens":0}},"total_tokens":{}}}"#,
                    prompt + written
                ),
            ),
        };
        format!(
            r#"{{"id":"{}","object":"response","created_at":{},"status":"{status}","error":null,"incomplete_details":{details},"instructions":null,"metadata":{{}},"model":{},"output":[{}],"parallel_tool_calls":true,"tool_choice":"auto","tools":[],"usage":{usage}}}"#,
            self.id,
            self.created,
            quote(self.model),
            output.join(",")
        )
    }

    /// The item of the message `text`, which is `status`.
    pub fn message(&self, text: Option<&str>, status: &str) -> String {
        format!(
            r#"{{"type":"message","id":"msg_{}","status":"{status}","role":"assistant","content":[{}]}}"#,
            self.id,
            text.map(part).unwrap_or_default()
        )
    }

    /// The item of `call`, the `i`th of the reply. One that begins has no
    /// arguments yet.
    pub fn call(&self, call: &ToolCall, i: usize, begins: bool) -> String {
        let named = self.names.get(&call.name);
        let name = named.map_or(&call.name[..], |n| &n.name);
        let space = named.and_then(|n| n.namespace.as_ref());
        let space = space.map_or(String::new(), |s| format!(r#""namespace":{},"#, quote(s)));
        let (created, n) = (self.created, self.n);
        let (kind, member) = match self.custom(call) {
            true => ("custom_tool_call", "input"),
            false => ("function_call", "arguments"),
        };
        let (status, value) = match begins {
            true => ("in_progress", String::new()),
            false => ("completed", self.value(call)),
        };
        format!(
            r#"{{"type":"{kind}","id":"fc_{created}_{n}_{i}","call_id":"call_{created}_{n}_{i}",{space}"name":{},"{member}":{},"status":"{status}"}}"#,
            quote(name),
            quote(&value)
        )
    }

    fn custom(&self, call: &ToolCall) -> bool {
        self.names.get(&call.name).is_some_and(|n| n.custom)
    }

    /// The arguments of `call`, or the text of one that takes text.
    fn value(&self, call: &ToolCall) -> String {
        if !self.custom(call) {
            return call.arguments.clone();
        }
        let input = Json::parse(call.arguments.as_bytes()).ok();
        let input = input.and_then(|v| v.get("input").and_then(|i| i.as_str().map(String::from)));
        input.unwrap_or_default()
    }

    /// The events that begin a stream.
    pub fn begin(&self, seq: &mut usize) -> String {
        let body = format!(r#""response":{}"#, self.whole(&[], &State::Runs));
        event("response.created", &body, seq) + &event("response.in_progress", &body, seq)
    }

    /// The events of new `text` of a stream, the `first` of its reply or not.
    pub fn text(&self, text: &str, first: bool, seq: &mut usize) -> String {
        let mut out = String::new();
        if first {
            let item = self.message(None, "in_progress");
            let added = format!(r#""output_index":0,"item":{item}"#);
            out += &event("response.output_item.added", &added, seq);
            let added = format!(r#"{},"part":{}"#, self.at(), part(""));
            out += &event("response.content_part.added", &added, seq);
        }
        let delta = format!(r#"{},"delta":{},"logprobs":[]"#, self.at(), quote(text));
        out + &event("response.output_text.delta", &delta, seq)
    }

    /// Where the text of the message is.
    fn at(&self) -> String {
        format!(
            r#""item_id":"msg_{}","output_index":0,"content_index":0"#,
            self.id
        )
    }

    /// The events that end a stream whose message, if it has one, is `text`.
    pub fn end(
        &self,
        text: Option<&str>,
        calls: &[ToolCall],
        state: &State,
        seq: &mut usize,
    ) -> String {
        let mut out = String::new();
        if let Some(text) = text {
            let done = format!(r#"{},"text":{},"logprobs":[]"#, self.at(), quote(text));
            out += &event("response.output_text.done", &done, seq);
            let done = format!(r#"{},"part":{}"#, self.at(), part(text));
            out += &event("response.content_part.done", &done, seq);
            let item = self.message(Some(text), "completed");
            let done = format!(r#""output_index":0,"item":{item}"#);
            out += &event("response.output_item.done", &done, seq);
        }
        for (i, call) in calls.iter().enumerate() {
            let at = i + usize::from(text.is_some());
            let item = |begins| {
                format!(
                    r#""output_index":{at},"item":{}"#,
                    self.call(call, i, begins)
                )
            };
            let place = format!(
                r#""item_id":"fc_{}_{}_{i}","output_index":{at}"#,
                self.created, self.n
            );
            let (kind, member) = match self.custom(call) {
                true => ("response.custom_tool_call_input", "input"),
                false => ("response.function_call_arguments", "arguments"),
            };
            let value = quote(&self.value(call));
            out += &event("response.output_item.added", &item(true), seq);
            let delta = format!(r#"{place},"delta":{value}"#);
            out += &event(&format!("{kind}.delta"), &delta, seq);
            let done = format!(r#"{place},"{member}":{value}"#);
            out += &event(&format!("{kind}.done"), &done, seq);
            out += &event("response.output_item.done", &item(false), seq);
        }
        let last = match state {
            State::Ended(Some(_), _) => "response.incomplete",
            _ => "response.completed",
        };
        let whole = self.whole(&self.items(text, calls), state);
        out + &event(last, &format!(r#""response":{whole}"#), seq)
    }

    /// The items of a reply that ended.
    pub fn items(&self, text: Option<&str>, calls: &[ToolCall]) -> Vec<String> {
        let message = text.map(|t| self.message(Some(t), "completed"));
        let calls = calls.iter().enumerate();
        let calls = calls.map(|(i, c)| self.call(c, i, false));
        message.into_iter().chain(calls).collect()
    }
}

/// The part of a message with `text`.
fn part(text: &str) -> String {
    format!(
        r#"{{"type":"output_text","text":{},"annotations":[],"logprobs":[]}}"#,
        quote(text)
    )
}

/// The event `name` of a stream with the `members` of its JSON besides its
/// type and its number, which is `seq`.
fn event(name: &str, members: &str, seq: &mut usize) -> String {
    let n = *seq;
    *seq += 1;
    format!("event: {name}\ndata: {{\"type\":\"{name}\",\"sequence_number\":{n},{members}}}\n\n")
}

/// The event that ends the stream of the response `id` with the error
/// `message`. It is the `n`th event.
pub(super) fn failed(id: &str, message: &str, code: &str, mut n: usize) -> String {
    let now = now();
    let error = format!(r#"{{"code":{},"message":{}}}"#, quote(code), quote(message));
    let body = format!(
        r#""response":{{"id":"{id}","object":"response","created_at":{now},"status":"failed","error":{error},"incomplete_details":null,"output":[],"usage":null}}"#
    );
    event("response.failed", &body, &mut n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The name of a namespace is there once for each of its tools, so a long
    /// one would take many times the memory of its request.
    #[test]
    fn a_tool_has_a_short_name() {
        let accepts = Accepts {
            tools: true,
            pictures: Err("no pictures here"),
            runs: None,
        };
        let ask = |space: usize, name: usize| {
            let (space, name) = ("s".repeat(space), "n".repeat(name));
            let body = format!(
                r#"{{"input": "hi", "tools": [{{"type": "namespace", "name": "{space}", "tools": [{{"type": "function", "name": "{name}"}}]}}]}}"#
            );
            parse(body.as_bytes(), accepts).map_err(|e| e.message)
        };
        assert_eq!(ask(64, 64).unwrap().tools.len(), 1);
        let want = "tools[0]: the `name` of a tool with its namespace has 165 bytes: make it 160 \
                    or shorter";
        assert_eq!(ask(99, 64).err().unwrap(), want);
    }
}
