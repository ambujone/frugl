//! The chat template of Flint. A message is `<|ROLE|>CONTENT` with nothing
//! after it: a reply ends where the model writes the token that starts the
//! message of the user or, after a tool call, that of the tool's result. So the
//! loss counts that token, which belongs to the next message. Before another
//! reply or a system message it does not: neither ends a reply when the model
//! writes. The text of messages is read apart from what the template writes.

use super::qwen4::{Part, Piece, own};
use super::{Message, Role};
use crate::json::Json;
use Part::{Own, Text};

/// What only this template writes.
pub(super) const MARK: &str = "&lt;|observation|&gt;";
/// What else it has, outside of Jinja's strings too.
pub(super) const TEXTS: [&str; 7] = [
    "<|system|>\n# Tools\n\n",
    "ns.tools_pending and m.role != 'system'",
    "<think>{{ m.reasoning_content }}</think>",
    "<tool_call>{{ fn.name }}",
    "<arg_key>{{ k }}</arg_key><arg_value>",
    "<|observation|><tool_response>{{ flint_text(m.content) }}</tool_response>",
    "<|user|>{{ flint_text(m.content) }}",
];
pub(super) const SPECIAL: [&str; 4] =
    ["<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"];
pub(super) const REPLY: &str = "<|assistant|>";
/// The token that ends a reply, and the one that ends a reply with calls.
pub(super) const END: &str = "<|user|>";
pub(super) const CALLED: &str = "<|observation|>";

const TOOLS_HEAD: &str = "<|system|>\n# Tools\n\nYou may call one or more functions to assist with \
    the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n\
    <tools>";
const TOOLS_TAIL: &str = "</tools>\n\nFor each function call, output the function name and \
    arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}\
    </arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n";

/// The system message that lists `tools`, if there are any.
fn declare(tools: &[String]) -> Option<Piece> {
    let specs = tools.iter().map(|t| match Json::parse(t.as_bytes()) {
        Ok(tool) => tool.get("function").unwrap_or(&tool).tojson(),
        Err(_) => t.clone(),
    });
    let parts = [
        Own(TOOLS_HEAD.into()),
        Text(specs.collect()),
        Own(TOOLS_TAIL.into()),
    ];
    (!tools.is_empty()).then(|| Piece(parts.into(), false))
}

/// What comes before the messages after the first system message.
pub(super) fn start(system: Option<&str>, tools: &[String]) -> Vec<Piece> {
    let system = system.map(|s| Piece(vec![Own(SPECIAL[0].into()), Text(plain(s))], false));
    system.into_iter().chain(declare(tools)).collect()
}

/// `text` as the template writes it in a message that is not a reply.
fn plain(text: &str) -> String {
    let mut text = ["\0", "<think>", "</think>"]
        .iter()
        .fold(text.to_string(), |t, s| t.replace(s, ""));
    for name in [
        "begin_of_text",
        "end_of_text",
        "system",
        "developer",
        "user",
        "assistant",
        "observation",
    ] {
        text = text.replace(&format!("<|{name}|>"), &format!("&lt;|{name}|&gt;"));
    }
    text
}

/// The token that starts the message `m`.
fn head(m: &Message) -> &'static str {
    match m.role {
        Role::System => SPECIAL[0],
        Role::User => END,
        Role::Assistant => REPLY,
        Role::Tool => CALLED,
    }
}

/// The parts of the message `m` after its [`head`].
fn body(m: &Message) -> Result<Vec<Part>, String> {
    match m.role {
        Role::System | Role::User => return Ok(vec![Text(plain(&m.content))]),
        Role::Tool => {
            return Ok(vec![
                Own("<tool_response>".into()),
                Text(plain(&m.content)),
                Own("</tool_response>".into()),
            ]);
        }
        Role::Assistant => {}
    }
    // The tags around the thoughts that a model wrote are tokens.
    let mut parts = Vec::new();
    for (i, after) in m.content.split("<think>").enumerate() {
        if i > 0 {
            parts.push(Own("<think>".into()));
        }
        for (i, text) in after.split("</think>").enumerate() {
            if i > 0 {
                parts.push(Own("</think>".into()));
            }
            parts.push(Text(text.into()));
        }
    }
    for call in &m.tool_calls {
        let Ok(Json::Obj(args)) = Json::parse(call.arguments.as_bytes()) else {
            return Err(format!(
                "the arguments of the call of {} are not a JSON object, which the chat template \
                 needs",
                call.name
            ));
        };
        parts.extend([Own("<tool_call>".into()), Text(call.name.clone())]);
        for (name, value) in args {
            let value = match value {
                Json::Str(s) => s,
                v => v.tojson(),
            };
            parts.extend([
                Own("<arg_key>".into()),
                Text(name),
                Own("</arg_key><arg_value>".into()),
                Text(value),
                Own("</arg_value>".into()),
            ]);
        }
        parts.push(Own("</tool_call>".into()));
    }
    Ok(parts)
}

/// The pieces of the message `m` alone.
pub(super) fn message(m: &Message) -> Result<Vec<Piece>, String> {
    let learned = m.role == Role::Assistant && m.learned;
    Ok(vec![own(head(m)), Piece(body(m)?, learned)])
}

/// The pieces of a conversation, with the start of a reply after it if
/// `reply` is set.
pub(super) fn render(
    messages: &[Message],
    tools: &[String],
    reply: bool,
) -> Result<Vec<Piece>, String> {
    let mut pieces: Vec<Piece> = Vec::new();
    let first = messages.iter().position(|m| m.role != Role::System);
    let first = first.unwrap_or(messages.len());
    for (i, m) in messages.iter().enumerate() {
        if i == first {
            pieces.extend(declare(tools));
        }
        let mut message = message(m)?;
        // The token that starts this message ends the reply before it.
        if i > 0
            && messages[i - 1].role == Role::Assistant
            && matches!(m.role, Role::User | Role::Tool)
            && let Some(said) = pieces.last_mut()
        {
            said.0.append(&mut message.remove(0).0);
        }
        pieces.extend(message);
    }
    if first == messages.len() {
        pieces.extend(declare(tools));
    }
    pieces.extend(reply.then(|| own(REPLY)));
    Ok(pieces)
}

/// [`render`] with the token that ends the last reply, which the template
/// leaves to the model.
pub(super) fn row(messages: &[Message], tools: &[String]) -> Result<Vec<Piece>, String> {
    let mut pieces = render(messages, tools, false)?;
    if let Some(m) = messages.last().filter(|m| m.role == Role::Assistant)
        && let Some(said) = pieces.last_mut()
    {
        let end = if m.tool_calls.is_empty() { END } else { CALLED };
        said.0.push(Own(end.into()));
    }
    Ok(pieces)
}
