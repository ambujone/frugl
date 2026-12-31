//! The chat template of Qwen 4 with thinking off. Its own tokenizer turns
//! what the template writes and the text of the messages into tokens part by
//! part, so no token spans two of them and the name of a special token in a
//! message is text. frugl does the same.

use super::{Message, Role, qwen3_5, strip};
use crate::Tokenizer;
use crate::json::Json;

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user \
    query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_END: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOLS_TAIL: &str = "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
    {parameter-value}\n</parameter>\n</function>\n</tool_call>";

/// What only this template writes.
pub(super) const MARK: &str = "Reasoning effort is set to ";
/// What else it writes, as Jinja has it.
pub(super) const LITERALS: [&str; 12] = [
    "<|im_start|>system\n",
    TOOLS_HEAD,
    TOOLS_END,
    TOOLS_TAIL,
    "<tool_call>\n<function=",
    "<parameter=",
    "\n</parameter>\n",
    "</function>\n</tool_call>",
    "<|im_start|>assistant\n<think>",
    "</think>",
    "<|im_start|>tool\n",
    "\n<|im_end|>\n",
];
pub(super) const REPLY: &str = "<|im_start|>assistant\n<think></think>";
pub(super) const CLOSE: &str = "<|im_end|>\n";

/// A part of the text: what the template writes, which may have special
/// tokens, or text of the conversation.
#[derive(Clone, Debug)]
pub(super) enum Part {
    Own(String),
    Text(String),
}
use Part::{Own, Text};

/// Parts in a row and whether the loss counts them.
pub(super) struct Piece(pub(super) Vec<Part>, pub(super) bool);

impl Piece {
    pub(super) fn text(&self) -> (String, bool) {
        let parts = self.0.iter().map(|p| match p {
            Own(s) | Text(s) => s.as_str(),
        });
        (parts.collect(), self.1)
    }
}

/// What the template itself writes.
pub(super) fn own(text: &str) -> Piece {
    Piece(vec![Own(text.into())], false)
}

/// What the template `text` tells the model about itself in each chat.
pub(super) fn identity(text: &str) -> Option<String> {
    let (_, set) = text.split_once("{%- set identity_system = ")?;
    super::literals(&format!("{{%{set}")).into_iter().next()
}

/// The system message of the template, which lists `tools`, and the one with
/// `identity`.
pub(super) fn start(identity: Option<&str>, tools: &[String]) -> Piece {
    let mut parts = vec![Own(LITERALS[0].into()), Text(format!("{MARK}off."))];
    if !tools.is_empty() {
        parts.extend([Own("\n\n".into()), Own(TOOLS_HEAD.into())]);
        for t in tools {
            parts.extend([Text(tool(t)), Own("\n".into())]);
        }
        parts.extend([Own(TOOLS_END.into()), Own(TOOLS_TAIL.into())]);
    }
    parts.push(Own(CLOSE.into()));
    if let Some(text) = identity {
        let own = |s: &str| Own(s.into());
        parts.extend([own(LITERALS[0]), Text(text.into()), own(CLOSE)]);
    }
    Piece(parts, false)
}

/// The tool `text` as the template writes it: in OpenAI's object of the
/// type `function`, also if it is the function alone.
fn tool(text: &str) -> String {
    let Ok(tool) = Json::parse(text.as_bytes()) else {
        return text.into();
    };
    let function = tool.get("function");
    if function.is_some() && tool.get("type").and_then(Json::as_str) == Some("function") {
        return text.into();
    }
    let function = function.unwrap_or(&tool).tojson();
    format!("{{\"type\": \"function\", \"function\": {function}}}")
}

/// The pieces of the message `m`. The result of a tool is a message of its
/// own.
pub(super) fn message(m: &Message) -> Result<Vec<Piece>, String> {
    let role = format!("<|im_start|>{}\n", m.role.name());
    if m.role != Role::Assistant {
        let end = match m.role {
            Role::Tool => LITERALS[11],
            _ => CLOSE,
        };
        let parts = vec![Own(role), Text(m.content.clone()), Own(end.into())];
        return Ok(vec![Piece(parts, false)]);
    }
    let mut said = vec![Text(strip(&m.content).into())];
    for c in &m.tool_calls {
        let call = qwen3_5::calls("", std::slice::from_ref(c), true)?;
        let body = call.strip_prefix("<tool_call>\n");
        let body = body.and_then(|b| b.strip_suffix("</tool_call>"));
        let body = body.expect("a call is between its tags").to_string();
        said.extend([
            Own("<tool_call>\n".into()),
            Text(body),
            Own("</tool_call>".into()),
        ]);
    }
    said.push(Own("<|im_end|>".into()));
    Ok(vec![own(REPLY), Piece(said, m.learned), own("\n")])
}

/// The pieces of a conversation, with the start of a reply after it if
/// `reply` is set.
pub(super) fn render(
    identity: Option<&str>,
    messages: &[Message],
    tools: &[String],
    reply: bool,
) -> Result<Vec<Piece>, String> {
    let mut pieces = vec![start(identity, tools)];
    for m in in_order(messages) {
        pieces.extend(message(m)?);
    }
    pieces.extend(reply.then(|| own(REPLY)));
    Ok(pieces)
}

/// `messages` with the results of tools in a row in the order of the calls
/// that they answer, if each names one of the reply before them.
pub(super) fn in_order(messages: &[Message]) -> Vec<&Message> {
    let mut out = Vec::with_capacity(messages.len());
    let mut calls: &[String] = &[];
    for run in messages.chunk_by(|a, b| a.role == Role::Tool && b.role == Role::Tool) {
        if run[0].role == Role::Assistant {
            calls = &run[0].call_ids;
        }
        let place = |m: &&Message| {
            let id = m.call_ids.first()?;
            calls.iter().position(|c| c == id)
        };
        let mut run: Vec<&Message> = run.iter().collect();
        if run.iter().all(|m| place(m).is_some()) {
            run.sort_by_key(place);
        }
        out.extend(run);
    }
    out
}

/// The tokens of `pieces` and whether the loss counts each.
pub(super) fn tokens(tk: &Tokenizer, pieces: &[Piece]) -> Result<(Vec<u32>, Vec<bool>), String> {
    let encoder = tk.encoder();
    let (mut tokens, mut marks) = (Vec::new(), Vec::new());
    for Piece(parts, learned) in pieces {
        for part in parts {
            let new = match part {
                Own(s) => encoder.encode(s),
                Text(s) => encoder.encode_text(s),
            };
            tokens.extend(new.map_err(|c| {
                format!("the text has {c:?}, which the tokenizer has no token for")
            })?);
        }
        marks.resize(tokens.len(), *learned);
    }
    Ok((tokens, marks))
}
