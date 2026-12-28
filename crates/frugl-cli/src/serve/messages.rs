//! Anthropic's Messages API for `frugl serve`: what a request to
//! `/v1/messages` asks for, as the [`ChatRequest`] that the chat path
//! answers, and the JSON of the reply.
//!
//! An agent sends its whole conversation with each request, and the KV cache
//! keeps it only up to where the prompt changes. So what a later message
//! brings, such as the definition of a tool or a system message, is written
//! where it came and never at the start.

use super::{Accepts, Api, ApiError, ChatRequest, Members, flag, no_tools, now, unread};
use crate::pictures;
use frugl_train::json::{Json, quote, start_of};
use frugl_train::{Choice, Message, Role, Shape, ToolCall};
use std::collections::HashMap;

/// Where Anthropic's clients send a conversation.
pub(super) const PATH: &str = "/v1/messages";
/// Where they ask how many tokens it takes.
pub(super) const COUNT: &str = "/v1/messages/count_tokens";

/// The start of the text in which Claude Code tells Anthropic's server its
/// version and a mark that is another in each session. It is not for the
/// model, and at the start of the prompt it would keep a new session from
/// using the cache of the last one.
const BILLING: &str = "x-anthropic-billing-header:";

/// The members of a request that frugl reads or refuses, and those that say
/// nothing about the reply or only how long the model may think. Its prompt
/// cache needs no marks.
const MEMBERS: [&str; 23] = [
    "cache_control",
    "container",
    "context_management",
    "diagnostics",
    "inference_geo",
    "max_tokens",
    "mcp_servers",
    "messages",
    "metadata",
    "min_p",
    "model",
    "output_config",
    "output_format",
    "service_tier",
    "speed",
    "stop_sequences",
    "stream",
    "system",
    "temperature",
    "thinking",
    "thread",
    "tool_choice",
    "tools",
];

fn bad(message: String) -> ApiError {
    ApiError::new(400, message)
}

/// A tool of a request.
struct Tool {
    name: String,
    /// As the chat template takes it, in the form of OpenAI's API.
    json: String,
    /// Whether the model is told of it only once a tool's result names it.
    deferred: bool,
    /// Whether a result named it.
    loaded: bool,
}

/// The request of the JSON `body`, whose messages may have what `accepts`
/// says. What would change the reply in a way that frugl cannot do is
/// refused. With `count` only the tokens of its prompt are asked for.
pub(super) fn parse(body: &[u8], accepts: Accepts, count: bool) -> Result<ChatRequest, ApiError> {
    let root = Json::parse(body).map_err(|e| bad(format!("the body is not JSON: {e}")))?;
    if !matches!(root, Json::Obj(_)) {
        return Err(bad("the body is not a JSON object".into()));
    }
    let mut odd = unread(&root, &[&MEMBERS[..], &["top_k", "top_p"]].concat(), "");
    refuse_members(&root)?;
    let mut shape = Shape::default();
    if let Some(output) = root.get("output_config") {
        odd.extend(unread(output, &["effort", "format"], "output_config."));
        if let Some(format) = output.get("format") {
            let schema = match format.get("type").and_then(Json::as_str) {
                Some("json_schema") => format.get("schema"),
                _ => None,
            };
            let e = "`output_config.format` must have the `type` \"json_schema\" and a `schema`";
            shape.schema = Some(schema.ok_or_else(|| bad(e.into()))?.clone());
        }
    }
    let tools = match root.get("tools") {
        None => Vec::new(),
        Some(Json::Arr(list)) => (list.iter().enumerate())
            .map(|(i, t)| tool(t, &mut odd).map_err(|e| bad(format!("tools[{i}]: {e}"))))
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(bad("`tools` must be a list of tools".into())),
    };
    let mut none = false;
    if let Some(choice) = root.get("tool_choice") {
        match choice.get("type").and_then(Json::as_str) {
            Some("auto") => {}
            Some("none") => none = true,
            Some("any") => shape.choice = Choice::Required,
            Some("tool") => {
                let name = choice.get("name").and_then(Json::as_str);
                let name = name.ok_or_else(|| bad("`tool_choice` has no `name`".into()))?;
                shape.choice = Choice::Named(name.into());
            }
            _ => {
                return Err(bad(
                    "the `type` of `tool_choice` must be \"auto\", \"any\", \"tool\" or \"none\""
                        .into(),
                ));
            }
        }
        shape.one_call = flag(
            choice.get("disable_parallel_tool_use"),
            "disable_parallel_tool_use",
        )?;
    }
    if tools.is_empty() && shape.choice != Choice::Auto {
        return Err(bad(
            "`tool_choice` asks for a call and there are no `tools`".into(),
        ));
    }
    if !(accepts.tools || none || tools.is_empty()) {
        return Err(no_tools("tools"));
    }
    let Some(Json::Arr(list)) = root.get("messages") else {
        return Err(bad("`messages` must be a list of messages".into()));
    };
    let mut places = HashMap::new();
    for (i, t) in tools.iter().enumerate() {
        places.entry(t.name.clone()).or_insert(i);
    }
    let mut talk = Conversation {
        accepts,
        tools,
        places,
        messages: Vec::new(),
        pictures: Vec::new(),
        ids: HashMap::new(),
        results: Vec::new(),
        told: String::new(),
        said: None,
        odd,
    };
    if let Some(system) = root.get("system") {
        let text = talk
            .texts(system)
            .map_err(|e| bad(format!("`system`: {e}")))?;
        if !text.is_empty() {
            talk.messages.push(Message::new(Role::System, &text));
        }
    }
    for (i, m) in list.iter().enumerate() {
        talk.read(m)
            .map_err(|e| bad(format!("messages[{i}]: {e}")))?;
    }
    talk.close().map_err(|e| bad(format!("`messages`: {e}")))?;
    if !accepts.tools
        && (talk.messages.iter()).any(|m| m.role == Role::Tool || !m.tool_calls.is_empty())
    {
        return Err(no_tools("messages"));
    }
    match talk.messages.last().map(|m| m.role) {
        None | Some(Role::System) => return Err(bad("`messages` is empty".into())),
        Some(Role::Assistant) => {
            return Err(bad(
                "the last message is one of the assistant, and frugl does not continue a reply \
                 that you started: end `messages` with one of the user"
                    .into(),
            ));
        }
        _ => {}
    }
    let members = Members(&root);
    let max_tokens = members.count("max_tokens")?;
    if max_tokens == Some(0) {
        return Err(bad("`max_tokens` must be at least 1".into()));
    }
    let stop = match root.get("stop_sequences") {
        None => Some(Vec::new()),
        Some(Json::Arr(list)) => (list.iter())
            .map(|s| s.as_str().filter(|s| !s.is_empty()).map(str::to_string))
            .collect(),
        Some(_) => None,
    };
    let stop = stop
        .ok_or_else(|| bad("`stop_sequences` must be a list of strings that have text".into()))?;
    let whole = |n: u64| n.min(usize::MAX as u64) as usize;
    // The tools that the prompt starts with, then those that a result named.
    let (later, mut tools): (Vec<Tool>, Vec<Tool>) =
        talk.tools.into_iter().partition(|t| t.deferred);
    let mut listed = tools.len();
    tools.extend(later.into_iter().filter(|t| t.loaded));
    if none {
        // A model that is not told of the tools writes a message.
        (tools, listed) = (Vec::new(), 0);
    }
    if tools.is_empty() && shape.choice != Choice::Auto {
        return Err(bad(
            "`tool_choice` asks for a call and each of the `tools` has `defer_loading`: no \
             result has named one yet"
                .into(),
        ));
    }
    Ok(ChatRequest {
        api: Api::Anthropic,
        count,
        messages: talk.messages,
        pictures: talk.pictures,
        tools: tools.into_iter().map(|t| t.json).collect(),
        listed,
        names: HashMap::new(),
        shape,
        max_tokens: max_tokens.map(whole),
        temperature: members.temperature()?,
        top_k: members.count("top_k")?.map(whole),
        top_p: members.top_p()?,
        min_p: members.min_p()?,
        stop,
        // A count is one number, which no ping may come before.
        stream: flag(root.get("stream"), "stream")? && !count,
        include_usage: true,
        seed: None,
        logprobs: None,
        unread: talk.odd,
    })
}

/// Refuses the members of the request `root` that ask for what only
/// Anthropic's servers have.
fn refuse_members(root: &Json) -> Result<(), ApiError> {
    let empty = |v: &Json| matches!(v, Json::Arr(list) if list.is_empty());
    for (name, e) in [
        (
            "mcp_servers",
            "frugl connects to no MCP servers: let your app connect and send their tools as `tools`",
        ),
        (
            "container",
            "frugl runs no code and no skills, so leave out `container`",
        ),
        (
            "thread",
            "frugl keeps no message threads: leave out `thread` and send the whole conversation",
        ),
        (
            "output_format",
            "frugl reads the schema of a reply in `output_config.format`, not in `output_format`",
        ),
    ] {
        if root.get(name).is_some_and(|v| !empty(v)) {
            return Err(bad(e.into()));
        }
    }
    let edits = (root.get("context_management")).and_then(|c| c.get("edits"));
    if let Some(Json::Arr(edits)) = edits {
        for edit in edits {
            let kind = edit.get("type").and_then(Json::as_str).unwrap_or_default();
            // frugl writes no thinking, so there is none to clear.
            if !kind.starts_with("clear_thinking_") {
                return Err(bad(format!(
                    "frugl does not shorten a conversation, so leave out the edit {:?} of \
                     `context_management`",
                    start_of(kind)
                )));
            }
        }
    }
    Ok(())
}

/// The tool `t` of a request. The names of the members it does not read go to
/// `odd`.
fn tool(t: &Json, odd: &mut Vec<String>) -> Result<Tool, String> {
    if let Some(kind) = t.get("type").and_then(Json::as_str)
        && kind != "custom"
    {
        return Err(format!(
            "the tool {:?} is one of Anthropic's. frugl takes only tools with an \
             `input_schema`, which your app runs",
            start_of(kind)
        ));
    }
    let name = t.get("name").and_then(Json::as_str);
    let name = name.ok_or("the tool has no `name` string")?.to_string();
    let Some(schema @ Json::Obj(_)) = t.get("input_schema") else {
        return Err(format!(
            "the tool {:?} has no `input_schema` object",
            start_of(&name)
        ));
    };
    let known = [
        "cache_control",
        "defer_loading",
        "description",
        "eager_input_streaming",
        "input_schema",
        "name",
        "strict",
        "type",
    ];
    odd.extend(unread(t, &known, "tools."));
    let mut function = vec![("name".to_string(), Json::Str(name.clone()))];
    if let Some(text) = t.get("description") {
        function.push(("description".into(), text.clone()));
    }
    function.push(("parameters".into(), schema.clone()));
    if t.get("strict") == Some(&Json::Bool(true)) {
        function.push(("strict".into(), Json::Bool(true)));
    }
    let json = Json::Obj(vec![
        ("type".into(), Json::Str("function".into())),
        ("function".into(), Json::Obj(function)),
    ]);
    Ok(Tool {
        name,
        json: json.tojson(),
        deferred: t.get("defer_loading") == Some(&Json::Bool(true)),
        loaded: false,
    })
}

/// The messages of a request as they are read.
struct Conversation<'a> {
    accepts: Accepts<'a>,
    tools: Vec<Tool>,
    /// Where each name is in `tools`.
    places: HashMap<String, usize>,
    messages: Vec<Message>,
    pictures: Vec<Vec<u8>>,
    /// The ids of the calls of the last reply, each with its place.
    ids: HashMap<String, usize>,
    /// The turn of the user that is being read: the result of each of those
    /// calls, the text of system messages and what the user said.
    results: Vec<Option<String>>,
    told: String,
    said: Option<String>,
    /// The names of the members that frugl does not read.
    odd: Vec<String>,
}

impl Conversation<'_> {
    /// Adds the message `m`. Messages of one role in a row are one turn, as in
    /// Anthropic's API.
    fn read(&mut self, m: &Json) -> Result<(), String> {
        self.odd.extend(unread(
            m,
            &["role", "content", "output_config"],
            "messages.",
        ));
        let content = m.get("content").ok_or("no `content`")?;
        match m.get("role").and_then(Json::as_str) {
            Some("user") => self.user(content),
            Some("assistant") => self.assistant(content),
            Some("system") => {
                let text = self.texts(content)?;
                self.tell(&text);
                Ok(())
            }
            _ => Err("the `role` must be \"user\", \"assistant\" or \"system\"".into()),
        }
    }

    /// Adds the `text` of a system message to the turn of the user it came
    /// in, before the words of the user, so that the model reads the question
    /// last. Not every chat template has a place for one after the first
    /// message, and there it would change the start of the prompt.
    fn tell(&mut self, text: &str) {
        if !(text.is_empty() || self.told.is_empty()) {
            self.told.push('\n');
        }
        self.told += text;
    }

    /// Ends the turn of the user, if one began: the results of tools in the
    /// order of their calls, which is how the chat templates tell them apart,
    /// then the rest. Each call needs its result for that.
    fn close(&mut self) -> Result<(), String> {
        let told = std::mem::take(&mut self.told);
        let said = self.said.take();
        if told.is_empty() && said.is_none() && self.results.iter().all(Option::is_none) {
            return Ok(());
        }
        for (call, result) in std::mem::take(&mut self.results).into_iter().enumerate() {
            let Some(text) = result else {
                let id = self.ids.iter().find(|(_, at)| **at == call);
                let id = id.map_or("", |(id, _)| id);
                return Err(format!(
                    "the `tool_use` {:?} has no `tool_result` in the turn after it",
                    start_of(id)
                ));
            };
            self.messages.push(Message::new(Role::Tool, &text));
        }
        self.ids.clear();
        let said = match (told.is_empty(), said) {
            (true, None) => return Ok(()),
            (true, Some(said)) => said,
            (false, Some(said)) if !said.is_empty() => told + "\n" + &said,
            (false, _) => {
                // The work goes on after the results of tools. A turn of the
                // user would end it, and the templates then leave out how the
                // model thought before, which the cache holds.
                if let Some(result) = (self.messages.last_mut()).filter(|m| m.role == Role::Tool) {
                    result.content += &format!("\n{told}");
                    return Ok(());
                }
                told
            }
        };
        self.messages.push(Message::new(Role::User, &said));
        Ok(())
    }

    /// Adds `content` of the user to the turn.
    fn user(&mut self, content: &Json) -> Result<(), String> {
        // The text, or what stands for a picture.
        let mut rest: Vec<(String, bool)> = Vec::new();
        for block in blocks(content)? {
            match kind(&block)? {
                "text" => rest.push((self.text(&block)?, false)),
                "image" => rest.push((self.picture(&block)?, true)),
                "tool_result" => {
                    let known = [
                        "type",
                        "tool_use_id",
                        "content",
                        "is_error",
                        "cache_control",
                    ];
                    self.odd.extend(unread(&block, &known, "messages.content."));
                    let id = block.get("tool_use_id").and_then(Json::as_str);
                    let id = id.ok_or("the `tool_result` has no `tool_use_id` string")?;
                    let call = *self.ids.get(id).ok_or_else(|| {
                        format!(
                            "the `tool_use_id` {:?} of a `tool_result` is not the `id` of a \
                             `tool_use` in the reply before it",
                            start_of(id)
                        )
                    })?;
                    let text = self.result(&block, &mut rest)?;
                    if self.results[call].replace(text).is_some() {
                        return Err(format!("the `tool_use` {:?} has two results", start_of(id)));
                    }
                }
                other => {
                    return Err(format!(
                        "frugl reads the blocks `text`, `image` and `tool_result` of a message \
                         of the user, not `{}`",
                        start_of(other)
                    ));
                }
            }
        }
        for (text, picture) in rest {
            let mark = self.accepts.pictures.unwrap_or_default();
            let to = self.said.get_or_insert_default();
            let after_picture = !mark.is_empty() && to.ends_with(mark);
            if !(to.is_empty() || picture || after_picture) {
                to.push('\n');
            }
            to.push_str(&text);
        }
        Ok(())
    }

    /// The text of the `tool_result` `block`. The chat templates write only
    /// text there, so its pictures go to the `rest` of the message.
    fn result(&mut self, block: &Json, rest: &mut Vec<(String, bool)>) -> Result<String, String> {
        let mut text = String::new();
        for part in block.get("content").map_or(Ok(Vec::new()), blocks)? {
            let new = match kind(&part)? {
                "text" => self.text(&part)?,
                "image" => {
                    rest.push((self.picture(&part)?, true));
                    continue;
                }
                "tool_reference" => {
                    let name = part.get("tool_name").and_then(Json::as_str);
                    let name = name.ok_or("the `tool_reference` has no `tool_name` string")?;
                    let place = self.places.get(name).ok_or_else(|| {
                        format!(
                            "a `tool_reference` names {:?}, which is not in `tools`",
                            start_of(name)
                        )
                    })?;
                    let tool = &mut self.tools[*place];
                    // The definition comes once, however often it is named, so
                    // that a small request cannot become a huge prompt.
                    match std::mem::replace(&mut tool.loaded, true) {
                        false => tool.json.clone(),
                        true => name.to_string(),
                    }
                }
                other => {
                    return Err(format!(
                        "frugl reads the blocks `text`, `image` and `tool_reference` of a \
                         `tool_result`, not `{}`",
                        start_of(other)
                    ));
                }
            };
            if !text.is_empty() {
                text.push('\n');
            }
            text += &new;
        }
        // The templates have no other way to say it.
        if flag(block.get("is_error"), "is_error").map_err(|e| e.message)? {
            text.insert_str(0, "Error: ");
        }
        Ok(text)
    }

    /// Adds `content` of a reply. Thinking in it is left out: another model
    /// wrote it, and Anthropic's API leaves out what a model cannot read.
    fn assistant(&mut self, content: &Json) -> Result<(), String> {
        self.close()?;
        if (self.messages.last()).is_none_or(|m| m.role != Role::Assistant) {
            self.messages.push(Message::new(Role::Assistant, ""));
        }
        for block in blocks(content)? {
            match kind(&block)? {
                "text" => {
                    let text = self.text(&block)?;
                    self.messages.last_mut().unwrap().content += &text;
                }
                "thinking" | "redacted_thinking" => {}
                "tool_use" => {
                    let known = ["type", "id", "name", "input", "cache_control", "caller"];
                    self.odd.extend(unread(&block, &known, "messages.content."));
                    let word = |name: &str| {
                        (block.get(name).and_then(Json::as_str))
                            .ok_or_else(|| format!("the `tool_use` has no `{name}` string"))
                    };
                    let Some(input @ Json::Obj(_)) = block.get("input") else {
                        return Err("the `input` of a `tool_use` must be an object".into());
                    };
                    let id = word("id")?;
                    if (self.ids.insert(id.to_string(), self.results.len())).is_some() {
                        return Err(format!(
                            "two blocks `tool_use` have the `id` {:?}",
                            start_of(id)
                        ));
                    }
                    self.results.push(None);
                    // In the form that the model wrote it in, which the KV
                    // cache holds.
                    self.messages.last_mut().unwrap().tool_calls.push(ToolCall {
                        name: word("name")?.to_string(),
                        arguments: input.tojson(),
                    });
                }
                other => {
                    return Err(format!(
                        "frugl reads the blocks `text` and `tool_use` of a message of the \
                         assistant, not `{}`",
                        start_of(other)
                    ));
                }
            }
        }
        Ok(())
    }

    /// The text of `content` that may have only text, without that for
    /// Anthropic's servers.
    fn texts(&mut self, content: &Json) -> Result<String, String> {
        let mut texts = Vec::new();
        for block in blocks(content)? {
            match kind(&block)? {
                "text" => texts.push(self.text(&block)?),
                other => {
                    return Err(format!(
                        "frugl reads only the blocks `text` of a system message, not `{}`",
                        start_of(other)
                    ));
                }
            }
        }
        texts.retain(|t| !t.is_empty() && !t.starts_with(BILLING));
        Ok(texts.join("\n"))
    }

    fn text(&mut self, block: &Json) -> Result<String, String> {
        let known = ["type", "text", "cache_control", "citations"];
        self.odd.extend(unread(block, &known, "messages.content."));
        let text = block.get("text").and_then(Json::as_str);
        Ok(text.ok_or("a block has no `text` string")?.to_string())
    }

    /// Takes the picture of the `image` `block` and gives what stands for it
    /// in the message.
    fn picture(&mut self, block: &Json) -> Result<String, String> {
        let known = ["type", "source", "cache_control"];
        self.odd.extend(unread(block, &known, "messages.content."));
        let mark = self.accepts.pictures?;
        let source = block.get("source").ok_or("the `image` has no `source`")?;
        let data = match source.get("type").and_then(Json::as_str) {
            Some("base64") => source.get("data").and_then(Json::as_str),
            _ => None,
        };
        let data = data.ok_or(
            "frugl reads a picture only from the message itself: give it a `source` with the \
             `type` \"base64\" and `data`",
        )?;
        let file = pictures::base64(data.as_bytes()).ok_or("the picture is not valid base64")?;
        self.pictures.push(file);
        Ok(mark.to_string())
    }
}

/// The blocks of the `content` of a message. A string is one of text.
fn blocks(content: &Json) -> Result<Vec<Json>, String> {
    match content {
        Json::Str(_) => Ok(vec![Json::Obj(vec![
            ("type".into(), Json::Str("text".into())),
            ("text".into(), content.clone()),
        ])]),
        Json::Arr(list) => Ok(list.clone()),
        _ => Err("the `content` must be a string or a list of blocks".into()),
    }
}

fn kind(block: &Json) -> Result<&str, String> {
    let kind = block.get("type").and_then(Json::as_str);
    kind.ok_or_else(|| "a block has no `type` string".into())
}

/// The event `name` of a stream with the `members` of its JSON besides its
/// `type`.
pub(super) fn event(name: &str, members: &str) -> String {
    let comma = if members.is_empty() { "" } else { "," };
    format!("event: {name}\ndata: {{\"type\":\"{name}\"{comma}{members}}}\n\n")
}

/// Why a reply ended, as Anthropic's API says it.
pub(super) struct Stop {
    pub reason: &'static str,
    /// The stop sequence that ended it.
    pub sequence: Option<String>,
}

impl Stop {
    fn json(&self) -> String {
        let sequence = (self.sequence.as_deref()).map_or("null".to_string(), quote);
        format!(
            r#""stop_reason":"{}","stop_sequence":{sequence}"#,
            self.reason
        )
    }
}

/// The token counts of a reply of `written` tokens to a prompt of `prompt`,
/// of which the cache held `cached`. Anthropic's `input_tokens` are those that
/// were read.
fn usage(prompt: usize, cached: usize, written: usize) -> String {
    format!(
        r#"{{"input_tokens":{},"cache_creation_input_tokens":0,"cache_read_input_tokens":{cached},"output_tokens":{written}}}"#,
        prompt - cached
    )
}

/// The start of the reply `id` of `model`, a JSON object without its end.
fn head(id: &str, model: &str) -> String {
    format!(
        r#"{{"id":"{id}","type":"message","role":"assistant","model":{}"#,
        quote(model)
    )
}

/// The first event of a stream.
pub(super) fn start(id: &str, model: &str, prompt: usize) -> String {
    let message = format!(
        r#"{},"content":[],"stop_reason":null,"stop_sequence":null,"usage":{}}}"#,
        head(id, model),
        usage(prompt, 0, 0)
    );
    event("message_start", &format!(r#""message":{message}"#))
}

/// The events of new `text` of a stream, the `first` of its reply or not.
pub(super) fn text(text: &str, first: bool) -> String {
    let start = match first {
        true => event(
            "content_block_start",
            r#""index":0,"content_block":{"type":"text","text":""}"#,
        ),
        false => String::new(),
    };
    let delta = format!(
        r#""index":0,"delta":{{"type":"text_delta","text":{}}}"#,
        quote(text)
    );
    start + &event("content_block_delta", &delta)
}

/// The `tool_use` block of `call`, the `i`th of the `n`th request, with `input`.
fn tool_use(call: &ToolCall, i: usize, n: usize, input: &str) -> String {
    format!(
        r#"{{"type":"tool_use","id":"toolu_{}_{n}_{i}","name":{},"input":{input}}}"#,
        now(),
        quote(&call.name)
    )
}

/// The events that end the stream of the `n`th request after its text, if it
/// had `any`: its `calls` and why it stopped.
pub(super) fn end(
    any: bool,
    calls: &[ToolCall],
    n: usize,
    stop: &Stop,
    [prompt, cached, written]: [usize; 3],
) -> String {
    let close = |i: usize| event("content_block_stop", &format!(r#""index":{i}"#));
    let mut out = String::new();
    if any {
        out += &close(0);
    }
    for (i, call) in calls.iter().enumerate() {
        let at = i + usize::from(any);
        out += &event(
            "content_block_start",
            &format!(
                r#""index":{at},"content_block":{}"#,
                tool_use(call, i, n, "{}")
            ),
        );
        out += &event(
            "content_block_delta",
            &format!(
                r#""index":{at},"delta":{{"type":"input_json_delta","partial_json":{}}}"#,
                quote(&call.arguments)
            ),
        );
        out += &close(at);
    }
    let last = format!(
        r#""delta":{{{}}},"usage":{}"#,
        stop.json(),
        usage(prompt, cached, written)
    );
    out + &event("message_delta", &last) + &event("message_stop", "")
}

/// The whole reply `id` of `model` to the `n`th request.
pub(super) fn whole(
    id: &str,
    model: &str,
    content: &str,
    calls: &[ToolCall],
    n: usize,
    stop: &Stop,
    [prompt, cached, written]: [usize; 3],
) -> String {
    let mut blocks = Vec::new();
    if !content.is_empty() {
        blocks.push(format!(r#"{{"type":"text","text":{}}}"#, quote(content)));
    }
    let calls = calls.iter().enumerate();
    blocks.extend(calls.map(|(i, c)| tool_use(c, i, n, &c.arguments)));
    format!(
        r#"{},"content":[{}],{},"usage":{}}}"#,
        head(id, model),
        blocks.join(","),
        stop.json(),
        usage(prompt, cached, written)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: Accepts = Accepts {
        tools: false,
        pictures: Err("no pictures here"),
        runs: None,
    };
    const ALL: Accepts = Accepts {
        tools: true,
        pictures: Ok("<P>"),
        runs: None,
    };

    fn ask(messages: &str, members: &str) -> Result<ChatRequest, ApiError> {
        let body = format!(r#"{{"max_tokens": 9, "messages": [{messages}]{members}}}"#);
        parse(body.as_bytes(), ALL, false)
    }

    fn talk(messages: &str) -> Vec<(Role, String)> {
        let r = ask(messages, "").unwrap();
        r.messages
            .into_iter()
            .map(|m| (m.role, m.content))
            .collect()
    }

    const HI: &str = r#"{"role": "user", "content": "hi"}"#;
    const CALLS: &str = r#"{"role": "assistant", "content": [
        {"type": "thinking", "thinking": "hm", "signature": "s"},
        {"type": "text", "text": "Let me look."},
        {"type": "tool_use", "id": "a", "name": "Read", "input": {"path":"x","n":1}},
        {"type": "tool_use", "id": "b", "name": "Read", "input": {}}]}"#;
    const CALL: &str = r#"{"role": "assistant", "content": [
        {"type": "tool_use", "id": "a", "name": "Read", "input": {}}]}"#;

    /// The members that Claude Code 2.1.358 sends with a question, and a
    /// stop sequence.
    #[test]
    fn reads_the_request_of_an_agent() {
        let members = r#", "model": "claude-opus-5-6", "stream": true, "top_k": 5, "top_p": 0.5,
            "temperature": 0, "stop_sequences": ["END"], "metadata": {"user_id": "u"},
            "thinking": {"type": "adaptive", "display": "omitted"},
            "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
            "output_config": {"effort": "medium"},
            "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.358.1af;"},
                {"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Use tools."}],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
            "tools": [{"name": "Read", "description": "Reads", "input_schema": {"type": "object"}, "strict": false}]"#;
        let r = ask(HI, members).unwrap();
        let m = Message::new;
        assert_eq!(
            r.messages,
            [
                m(Role::System, "Be brief.\nUse tools."),
                m(Role::User, "hi")
            ]
        );
        let tool = r#"{"type": "function", "function": {"name": "Read", "description": "Reads", "parameters": {"type": "object"}}}"#;
        assert_eq!((r.tools, r.listed), (vec![tool.to_string()], 1));
        assert!(r.shape.one_call && r.shape.choice == Choice::Auto && r.stream && !r.count);
        assert_eq!((r.max_tokens, r.top_k), (Some(9), Some(5)));
        assert_eq!((r.temperature, r.top_p), (Some(0.0), Some(0.5)));
        assert_eq!(r.stop, ["END"]);
        assert!(r.unread.is_empty(), "{:?}", r.unread);

        let choice = |c: &str| {
            let tools = r#""tools": [{"name": "Read", "input_schema": {}}]"#;
            ask(HI, &format!(r#", {tools}, "tool_choice": {c}"#)).unwrap()
        };
        assert_eq!(choice(r#"{"type": "any"}"#).shape.choice, Choice::Required);
        let named = choice(r#"{"type": "tool", "name": "Read"}"#);
        assert_eq!(named.shape.choice, Choice::Named("Read".into()));
        assert!(choice(r#"{"type": "none"}"#).tools.is_empty());
        let format = r#", "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}"#;
        let schema = Json::parse(br#"{"type": "object"}"#).unwrap();
        assert_eq!(ask(HI, format).unwrap().shape.schema, Some(schema));
    }

    /// What frugl does not read is named with where it is.
    #[test]
    fn names_what_it_does_not_read() {
        let messages = r#"{"role": "user", "name": "n", "content": [{"type": "text", "text": "a", "mood": 1}]}"#;
        let members = r#", "safeguards": [], "output_config": {"task_budget": {}},
            "tools": [{"name": "t", "input_schema": {}, "input_examples": []}]"#;
        assert_eq!(
            ask(messages, members).unwrap().unread,
            [
                "safeguards",
                "output_config.task_budget",
                "tools.input_examples",
                "messages.name",
                "messages.content.mood"
            ]
        );
    }

    /// Results come in the order of the calls and before the words of the
    /// user. The arguments are written as the model wrote them.
    #[test]
    fn reads_calls_and_their_results() {
        let results = r#"{"role": "user", "content": [{"type": "text", "text": "Go on."},
            {"type": "tool_result", "tool_use_id": "b", "is_error": true, "content": [
                {"type": "text", "text": "no"}, {"type": "text", "text": "file"}]},
            {"type": "tool_result", "tool_use_id": "a", "content": "1"}]}"#;
        let r = ask(&[HI, CALLS, results].join(","), "").unwrap();
        let reply = &r.messages[1];
        assert_eq!(reply.content, "Let me look.");
        assert_eq!(reply.tool_calls[0].arguments, r#"{"path": "x", "n": 1}"#);
        assert_eq!(reply.tool_calls[1].arguments, "{}");
        let rest: Vec<_> = r.messages[2..]
            .iter()
            .map(|m| (m.role, &m.content[..]))
            .collect();
        let want = [
            (Role::Tool, "1"),
            (Role::Tool, "Error: no\nfile"),
            (Role::User, "Go on."),
        ];
        assert_eq!(rest, want);
        // A tool may give nothing.
        let empty = r#"{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a"}]}"#;
        assert_eq!(
            talk(&[HI, CALL, empty].join(","))[2],
            (Role::Tool, String::new())
        );
        // Results in messages of their own are in the order of the calls too.
        let result = |id: &str| {
            format!(
                r#"{{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "{id}", "content": "{id}"}}]}}"#
            )
        };
        let split = [
            HI,
            CALLS,
            &result("b"),
            HI,
            &result("a"),
            CALL,
            &result("a"),
        ]
        .join(",");
        let tool = |id: &str| (Role::Tool, id.to_string());
        let hi = (Role::User, "hi".to_string());
        assert_eq!(talk(&split)[2..5], [tool("a"), tool("b"), hi]);
        assert_eq!(talk(&split)[6..], [tool("a")]);
        // The model could not tell which call a lone result answers.
        for (more, want) in [
            (
                vec![result("b")],
                "the `tool_use` \"a\" has no `tool_result`",
            ),
            (vec![HI.into(), CALL.into()], "\"a\" has no `tool_result`"),
            (vec![result("a"), result("a")], "\"a\" has two results"),
            (vec![CALL.into()], "have the `id` \"a\""),
        ] {
            let e = ask(&[HI, CALLS, &more.join(",")].join(","), "").unwrap_err();
            assert!(e.message.contains(want), "{}", e.message);
        }
    }

    /// A system message in the conversation comes before the words of the
    /// user in its turn, and leaves what was before that turn as it was.
    #[test]
    fn a_later_system_message_keeps_the_start() {
        let system = |t: &str| format!(r#"{{"role": "system", "content": "{t}"}}"#);
        let first = [HI.to_string(), system("one"), system("two")].join(",");
        let user = |t: &str| (Role::User, t.to_string());
        assert_eq!(talk(&first), [user("one\ntwo\nhi")]);
        let more = [first, CALL.into(), r#"{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "1"}]}"#.into(), system("three")];
        let more = talk(&more.join(","));
        assert_eq!(more[0], user("one\ntwo\nhi"));
        assert_eq!(more[2..], [(Role::Tool, "1\nthree".into())]);
        // Messages of one role in a row are one turn.
        assert_eq!(talk(&[HI, HI].join(",")), [user("hi\nhi")]);
    }

    /// The prompt lists a deferred tool only in the result that names it, so
    /// its start stays the same.
    #[test]
    fn a_deferred_tool_comes_with_the_result_that_names_it() {
        let tools = r#", "tools": [{"name": "Later", "defer_loading": true, "input_schema": {}},
            {"name": "Never", "defer_loading": true, "input_schema": {}},
            {"name": "Read", "input_schema": {}}]"#;
        let r = ask(HI, tools).unwrap();
        assert_eq!((r.tools.len(), r.listed), (1, 1));
        let result = r#"{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a",
            "content": [{"type": "tool_reference", "tool_name": "Later"}]}]}"#;
        let r = ask(&[HI, CALL, result].join(","), tools).unwrap();
        assert_eq!((r.tools.len(), r.listed), (2, 1));
        assert!(r.tools[0].contains("Read") && r.tools[1].contains("Later"));
        assert_eq!(r.messages[2].content, r.tools[1]);
        let none = format!(r#"{tools}, "tool_choice": {{"type": "none"}}"#);
        let r = ask(&[HI, CALL, result].join(","), &none).unwrap();
        assert_eq!((r.tools.len(), r.listed), (0, 0));
        // The definition comes once.
        let name = r#"{"type": "tool_reference", "tool_name": "Later"}"#;
        let twice = result.replace(name, &[name, name].join(","));
        let r = ask(&[HI, CALL, &twice].join(","), tools).unwrap();
        assert_eq!(r.messages[2].content, format!("{}\nLater", r.tools[1]));
        let e = ask(&[HI, CALL, result].join(","), "").unwrap_err();
        assert!(
            e.message.contains("\"Later\", which is not in `tools`"),
            "{}",
            e.message
        );
    }

    /// Pictures come from the user or from a tool.
    #[test]
    fn reads_pictures() {
        let picture = |data: &str| {
            format!(
                r#"{{"type": "image", "source": {{"type": "base64", "media_type": "image/png", "data": "{data}"}}}}"#
            )
        };
        let see = format!(
            r#"{{"role": "user", "content": [{}, {{"type": "text", "text": "What?"}}]}}"#,
            picture("YQ==")
        );
        let shot = format!(
            r#"{{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "a", "content": [{}]}}]}}"#,
            picture("Yg==")
        );
        let r = ask(&[&see, CALL, &shot].join(","), "").unwrap();
        assert_eq!(r.pictures, [b"a".to_vec(), b"b".to_vec()]);
        assert_eq!(r.messages[0].content, "<P>What?");
        assert_eq!(
            (r.messages[2].role, r.messages[3].content.as_str()),
            (Role::Tool, "<P>")
        );
    }

    /// What frugl cannot do is refused in words that say what to send.
    #[test]
    fn refuses_what_it_cannot_do() {
        let user = |block: &str| format!(r#"{{"role": "user", "content": [{block}]}}"#);
        let started = [HI, r#"{"role": "assistant", "content": "I"}"#].join(",");
        let web = r#"{"type": "image", "source": {"type": "url", "url": "https://x/a.png"}}"#;
        for (messages, members, want) in [
            ("", "", "`messages` is empty"),
            (
                HI,
                r#", "tools": [{"type": "web_search_20250305", "name": "w"}]"#,
                "tools[0]: the tool \"web_search_20250305\" is one of Anthropic's",
            ),
            (
                HI,
                r#", "tools": [{"name": "w"}]"#,
                "tools[0]: the tool \"w\" has no `input_schema`",
            ),
            (
                HI,
                r#", "tool_choice": {"type": "any"}"#,
                "there are no `tools`",
            ),
            (
                HI,
                r#", "tool_choice": "any""#,
                "the `type` of `tool_choice`",
            ),
            (
                HI,
                r#", "tool_choice": {"type": "any"}, "tools": [{"name": "w", "defer_loading": true, "input_schema": {}}]"#,
                "no result has named one yet",
            ),
            (HI, r#", "mcp_servers": [{"name": "m"}]"#, "no MCP servers"),
            (HI, r#", "container": "c""#, "leave out `container`"),
            (HI, r#", "thread": {}"#, "send the whole conversation"),
            (HI, r#", "output_format": {}"#, "`output_config.format`"),
            (
                HI,
                r#", "output_config": {"format": {"type": "text"}}"#,
                "`type` \"json_schema\"",
            ),
            (
                HI,
                r#", "context_management": {"edits": [{"type": "compact_20260112"}]}"#,
                "\"compact_20260112\"",
            ),
            (
                HI,
                r#", "stop_sequences": [""]"#,
                "`stop_sequences` must be",
            ),
            (
                HI,
                r#", "temperature": 3"#,
                "`temperature` must be from 0 to 2",
            ),
            (HI, r#", "stream": 1"#, "`stream` must be true or false"),
            (&started, "", "does not continue a reply"),
            (
                r#"{"role": "tool", "content": "a"}"#,
                "",
                "messages[0]: the `role` must be",
            ),
            (&user(r#"{"type": "document"}"#), "", "not `document`"),
            (&user(web), "", "\"base64\""),
            (
                &user(r#"{"type": "tool_result", "tool_use_id": "z"}"#),
                "",
                "messages[0]: the `tool_use_id` \"z\"",
            ),
        ] {
            let e = ask(messages, members).unwrap_err();
            assert_eq!(e.status, 400);
            assert!(e.message.contains(want), "{}", e.message);
        }
        let count = format!(r#"{{"stream": true, "messages": [{HI}]}}"#);
        assert!(!parse(count.as_bytes(), ALL, true).unwrap().stream);
        let zero = format!(r#"{{"max_tokens": 0, "messages": [{HI}]}}"#);
        let e = parse(zero.as_bytes(), ALL, false).unwrap_err();
        assert_eq!(e.message, "`max_tokens` must be at least 1");
        let tools =
            format!(r#"{{"messages": [{HI}], "tools": [{{"name": "t", "input_schema": {{}}}}]}}"#);
        let e = parse(tools.as_bytes(), TEXT, false).unwrap_err();
        assert!(e.message.contains("does not write tools"), "{}", e.message);
    }
}
