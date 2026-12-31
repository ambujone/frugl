//! The chat format of Mistral's `tekken.json` of version v15, as NemoChonk Nano
//! has it. A user message is `[INST]CONTENT[/INST]` and a reply is its content
//! and calls up to `</s>`. The first user message comes after the tools and the
//! effort of the reasoning. Mistral's own library turns the text of each message
//! into tokens apart from what the format writes, so the name of a special token
//! in a message is text. frugl does the same. Only the `[THINK]` and `[/THINK]`
//! in a reply are tokens, as they hold the thoughts that the model wrote.

use super::qwen4::{Part, Piece, in_order, own};
use super::{Message, Role};
use crate::json::{Json, quote};
use Part::{Own, Text};
use std::path::Path;

/// The same format as a chat template. The model comes without one.
pub(super) const JINJA: &str = include_str!("tekken.jinja");
/// The effort in it if a file has no other default.
const EFFORT: &str = "'high'";
pub(super) const SPECIAL: [&str; 16] = [
    "<s>",
    "</s>",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[INST]",
    "[/INST]",
    "[THINK]",
    "[/THINK]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
];
pub(super) const CLOSE: &str = "</s>";

/// Whether the tokenizer at `path` is Mistral's.
pub(super) fn is(path: &Path) -> bool {
    path.file_name().is_some_and(|n| n == "tekken.json")
}

/// The chat template for the `tekken.json` with the contents `bytes`.
pub(super) fn template(bytes: &[u8]) -> Result<String, String> {
    let root = Json::parse(bytes)?;
    let version = root.get("config").and_then(|c| c.get("version")?.as_str());
    if version != Some("v15") {
        return Err(format!(
            "its version is {} and frugl knows the chat format of v15. Take the tokenizer.json \
             and the chat template of the model",
            version.unwrap_or("missing")
        ));
    }
    let effort = root.get("model_settings_builder");
    let effort = effort.and_then(|b| b.get("reasoning_effort")?.get("default")?.as_str());
    let word = |s: &&str| s.bytes().all(|b| b.is_ascii_alphanumeric());
    let effort = effort.filter(word).ok_or(
        "`reasoning_effort` in `model_settings_builder` has no `default`, which the chat format \
         writes",
    )?;
    Ok(JINJA.replacen(EFFORT, &format!("'{effort}'"), 1))
}

/// The effort that the chat template `text` writes, if it is that of
/// [`template`].
pub(super) fn effort(text: &str) -> Option<String> {
    let (before, after) = JINJA.split_once(EFFORT)?;
    let effort = text.strip_prefix(before)?.strip_suffix(after)?;
    let effort = effort.strip_prefix('\'')?.strip_suffix('\'')?;
    Some(effort.to_string())
}

/// What comes before the first user message.
fn head(effort: &str, tools: &[String]) -> Vec<Part> {
    let mut parts = Vec::new();
    if !tools.is_empty() {
        let tools: Vec<String> = tools.iter().map(|t| spec(t)).collect();
        parts.extend([
            Own("[AVAILABLE_TOOLS]".into()),
            Text(format!("[{}]", tools.join(", "))),
            Own("[/AVAILABLE_TOOLS]".into()),
        ]);
    }
    let settings = format!("{{\"reasoning_effort\": {}}}", quote(effort));
    parts.extend([
        Own("[MODEL_SETTINGS]".into()),
        Text(settings),
        Own("[/MODEL_SETTINGS]".into()),
    ]);
    parts
}

/// The tool `text` as Mistral writes it, without the fields that it does not
/// know.
fn spec(text: &str) -> String {
    let Ok(tool) = Json::parse(text.as_bytes()) else {
        return text.into();
    };
    let f = tool.get("function").unwrap_or(&tool);
    let field = |name: &str, none: &str| f.get(name).map_or(none.to_string(), Json::tojson);
    format!(
        r#"{{"type": "function", "function": {{"name": {}, "description": {}, "parameters": {}}}}}"#,
        field("name", r#""""#),
        field("description", r#""""#),
        field("parameters", "{}"),
    )
}

/// The parts of the replies `run`, which are one.
fn reply(run: &[&Message]) -> Vec<Part> {
    let (mut parts, mut text) = (Vec::new(), String::new());
    for m in run {
        let mut gap = if text.is_empty() { "" } else { "\n\n" };
        let mut rest = &m.content[..];
        loop {
            let marks = ["[THINK]", "[/THINK]"].into_iter();
            let mark = marks.filter_map(|t| Some((rest.find(t)?, t))).min();
            let said = &rest[..mark.map_or(rest.len(), |(at, _)| at)];
            if !said.is_empty() {
                text = text + std::mem::take(&mut gap) + said;
            }
            let Some((at, mark)) = mark else { break };
            parts.extend([Text(std::mem::take(&mut text)), Own(mark.into())]);
            gap = "";
            rest = &rest[at + mark.len()..];
        }
    }
    // Mistral's library does so only with a reply without thoughts.
    if parts.is_empty() {
        text.truncate(text.trim_end_matches(' ').len());
    }
    parts.push(Text(text));
    for call in run.iter().flat_map(|m| &m.tool_calls) {
        let arguments = Json::parse(call.arguments.as_bytes());
        parts.extend([
            Own("[TOOL_CALLS]".into()),
            Text(call.name.clone()),
            Own("[ARGS]".into()),
            Text(arguments.map_or(call.arguments.clone(), |a| a.tojson())),
        ]);
    }
    parts.push(Own(CLOSE.into()));
    parts
}

/// The piece of the messages `run`, which have one role. Those of the system and
/// of tools come one at a time.
fn piece(run: &[&Message]) -> Piece {
    let texts = run.iter().map(|m| &m.content[..]);
    let texts: Vec<&str> = texts.filter(|t| !t.is_empty()).collect();
    let between = |name: &str| {
        vec![
            Own(format!("[{name}]")),
            Text(texts.join("\n\n")),
            Own(format!("[/{name}]")),
        ]
    };
    match run[0].role {
        Role::System => Piece(between("SYSTEM_PROMPT"), false),
        Role::User => Piece(between("INST"), false),
        Role::Tool => Piece(between("TOOL_RESULTS"), false),
        Role::Assistant => Piece(reply(run), run[0].learned),
    }
}

/// The piece of the message `m` after the first user message.
pub(super) fn message(m: &Message) -> Vec<Piece> {
    vec![piece(&[m])]
}

/// The pieces of a conversation. Nothing starts a reply after them.
pub(super) fn render(effort: &str, messages: &[Message], tools: &[String]) -> Vec<Piece> {
    let mut pieces = vec![own("<s>")];
    let mut head = Some(head(effort, tools));
    // A reply that is learned and one that is not are two.
    let one = |a: &&Message, b: &&Message| {
        a.role == b.role && a.learned == b.learned && matches!(a.role, Role::User | Role::Assistant)
    };
    for run in in_order(messages).chunk_by(one) {
        if run[0].role == Role::User
            && let Some(head) = head.take()
        {
            pieces.push(Piece(head, false));
        }
        pieces.push(piece(run));
    }
    pieces
}
