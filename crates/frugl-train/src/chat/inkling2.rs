//! The chat template of Inkling 2 with thinking off. A message is
//! `<|message_ROLE|><|content_text|>CONTENT<|end_message|>` and a reply ends
//! with `<|content_model_end_sampling|>` after its messages: one for its
//! content and one for each tool call. All that the template writes around
//! the text are special tokens, so the text is read apart from them.

use super::qwen4::{Part, Piece, own};
use super::{Message, Role};
use crate::json::{Json, quote};
use Part::{Own, Text};

const TEXT: &str = "<|content_text|>";
const END: &str = "<|end_message|>";
/// What only this template writes.
pub(super) const MARK: &str = "<|message_system|><|content_text|>Thinking effort level: ";
/// What else it writes, as Jinja has it.
pub(super) const LITERALS: [&str; 8] = [
    "<|message_system|>tool_declare<|content_xml|>",
    TEXT,
    END,
    "<|message_model|>",
    "<|content_invoke_tool_json|>",
    r#"{"name":"#,
    r#","args":"#,
    "<|content_model_end_sampling|>",
];
pub(super) const SPECIAL: [&str; 9] = [
    "<|message_system|>",
    "<|message_user|>",
    "<|message_model|>",
    "<|message_tool|>",
    TEXT,
    "<|content_xml|>",
    "<|content_invoke_tool_json|>",
    END,
    "<|content_model_end_sampling|>",
];
/// The template leaves the start of a reply to the model. This one says that
/// its text comes next and no thoughts.
pub(super) const REPLY: &str = "<|message_model|><|content_text|>";
pub(super) const CLOSE: &str = "<|end_message|><|content_model_end_sampling|>";

/// The effort that turns thinking off.
fn effort() -> Piece {
    own(&format!("{MARK}0{END}"))
}

/// The system message that lists `tools`, if there are any.
fn declare(tools: &[String]) -> Option<Piece> {
    let specs: Vec<String> = tools.iter().map(|t| spec(t)).collect();
    (!tools.is_empty()).then(|| {
        Piece(
            vec![
                Own(LITERALS[0].into()),
                Text(format!("[{}]", specs.join(","))),
                Own(END.into()),
            ],
            false,
        )
    })
}

/// What comes before the messages after the first system message.
pub(super) fn start(system: Option<&str>, tools: &[String]) -> Vec<Piece> {
    let system = system.map(|s| text(Role::System, "", s));
    declare(tools)
        .into_iter()
        .chain(system)
        .chain([effort()])
        .collect()
}

/// The tool `text` as the template writes it: its fields in the order of
/// their names, without the ones that it does not know.
fn spec(text: &str) -> String {
    let Ok(tool) = Json::parse(text.as_bytes()) else {
        return text.into();
    };
    let f = tool.get("function").unwrap_or(&tool);
    let field = |of: &Json, name: &str, none: &str| match of.get(name) {
        None | Some(Json::Null | Json::Bool(false)) => none.to_string(),
        Some(Json::Str(s)) if s.is_empty() => none.to_string(),
        Some(Json::Obj(m)) if m.is_empty() => none.to_string(),
        Some(v) => compact(v, true),
    };
    format!(
        r#"{{"description":{},"name":{},"parameters":{},"type":{}}}"#,
        field(f, "description", r#""""#),
        field(f, "name", r#""""#),
        field(f, "parameters", "{}"),
        field(&tool, "type", r#""function""#),
    )
}

/// `v` as Python's `json` writes it without spaces, with the members of its
/// objects in the order of their names if `sorted`.
fn compact(v: &Json, sorted: bool) -> String {
    match v {
        Json::Arr(items) => {
            let items: Vec<String> = items.iter().map(|v| compact(v, sorted)).collect();
            format!("[{}]", items.join(","))
        }
        Json::Obj(members) => {
            let mut members: Vec<_> = members.iter().collect();
            if sorted {
                members.sort_by(|a, b| a.0.cmp(&b.0));
            }
            let members = members.iter();
            let members = members.map(|(k, v)| format!("{}:{}", quote(k), compact(v, sorted)));
            format!("{{{}}}", members.collect::<Vec<_>>().join(","))
        }
        v => v.tojson(),
    }
}

/// A message of `role` that is not a reply, from the tool `name` if it is the
/// result of one.
fn text(role: Role, name: &str, content: &str) -> Piece {
    let role = format!("<|message_{}|>", role.name());
    let parts = [
        Own(role),
        Text(name.into()),
        Own(TEXT.into()),
        Text(content.into()),
        Own(END.into()),
    ];
    Piece(parts.into(), false)
}

/// The pieces of the message `m`. `before` has the calls that the result of a
/// tool may answer.
pub(super) fn message(m: &Message, before: &[Message]) -> Result<Vec<Piece>, String> {
    if m.role != Role::Assistant {
        let name = match (&m.name, m.call_ids.first()) {
            (Some(name), _) if !name.is_empty() => name.clone(),
            (_, Some(id)) => called(id, before),
            _ => String::new(),
        };
        return Ok(vec![text(m.role, &name, &m.content)]);
    }
    let mut said = Vec::new();
    let head = match m.content.is_empty() && !m.tool_calls.is_empty() {
        true => "",
        false => {
            said.extend([Text(m.content.clone()), Own(END.into())]);
            TEXT
        }
    };
    for (i, call) in m.tool_calls.iter().enumerate() {
        // The start of the first message is not the model's to write.
        if i > 0 || !head.is_empty() {
            said.push(Own("<|message_model|>".into()));
        }
        let args = Json::parse(call.arguments.as_bytes());
        let Ok(Json::Obj(mut args)) = args else {
            return Err(format!(
                "the arguments of the call of {} are not a JSON object",
                call.name
            ));
        };
        args.sort_by(|a, b| a.0.cmp(&b.0));
        let args = compact(&Json::Obj(args), false);
        let name = quote(&call.name);
        said.extend([
            Text(call.name.clone()),
            Own("<|content_invoke_tool_json|>".into()),
            Text(format!(r#"{{"name":{name},"args":{args}}}"#)),
            Own(END.into()),
        ]);
    }
    said.push(Own("<|content_model_end_sampling|>".into()));
    let head = own(&format!("<|message_model|>{head}"));
    Ok(vec![head, Piece(said, m.learned)])
}

/// The names of the tools whose calls in `messages` have the id `id`.
fn called(id: &str, messages: &[Message]) -> String {
    let replies = messages
        .iter()
        .filter(|m| m.call_ids.len() == m.tool_calls.len());
    let calls = replies.flat_map(|m| m.call_ids.iter().zip(&m.tool_calls));
    calls
        .filter(|(k, _)| *k == id)
        .map(|(_, c)| &c.name[..])
        .collect()
}

/// The pieces of a conversation, with the start of a reply after it if
/// `reply` is set.
pub(super) fn render(
    messages: &[Message],
    tools: &[String],
    reply: bool,
) -> Result<Vec<Piece>, String> {
    let mut pieces: Vec<Piece> = declare(tools).into_iter().collect();
    let first = messages.iter().position(|m| m.role != Role::System);
    let (system, rest) = messages.split_at(first.unwrap_or(messages.len()));
    for m in system {
        pieces.extend(message(m, &[])?);
    }
    pieces.push(effort());
    for m in rest {
        pieces.extend(message(m, messages)?);
    }
    pieces.extend(reply.then(|| own(REPLY)));
    Ok(pieces)
}
