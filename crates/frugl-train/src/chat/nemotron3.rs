//! What the chat template of Nemotron 3 writes in another way than Qwen's:
//! the list of tools, think blocks without newlines and the text of replies.
//! The rest of its text about tools is that of Qwen 3.5's. Granite 4.2's is
//! this template with the tools as JSON.

use super::{Message, Role, qwen3_5, strip};
use crate::json::Json;

/// The think block of a reply without reasoning.
pub(super) const EMPTY: &str = "<think></think>";
const HEAD: &str = "<|im_start|>assistant\n";

/// What only these templates write.
pub(super) const LITERALS: [&str; 9] = [
    EMPTY,
    "<|im_start|>assistant\n<think></think>",
    "\n</tools>",
    qwen3_5::TOOLS_TAIL,
    "<tool_call>\n<function=",
    "\n</parameter>\n",
    "</function>\n</tool_call>\n",
    "<tool_response>\n",
    "\n</tool_response>\n",
];
/// What Nemotron 3's list of tools writes.
pub(super) const TAGS: [&str; 2] = ["\n<function>\n<name>", "\n<required>"];
/// How Granite 4.2's writes the list.
pub(super) const JSON: &str = "k != 'defer_loading' and k != 'strict'";
/// What a user turns thinking off with in the templates of Nemotron 3 Nano Omni
/// and its fine-tunes, which take it out of the text. frugl refuses those.
pub(super) const SWITCH: &str = "/no_think";
/// How it writes past replies.
pub(super) const PAST: &str = "truncate_history_thinking and loop.index0 < ns.last_user_idx";
/// The system message of a conversation without one.
pub(super) const NO_SYSTEM: &str = "set system_message = \"\"";
/// Whether past replies lose their reasoning.
pub(super) const DROPS: &str = "truncate_history_thinking is defined else True";
pub(super) const KEEPS: &str = "truncate_history_thinking is defined else False";
/// Cascade 3's head of the results of tools.
pub(super) const TOOL: &str = "render_tool_as_user is defined else False";
/// The text of a past reply with calls of Nano's, Cascade 3's and Granite 4.2's.
pub(super) const TRIMS: &str = "\"<think></think>\" ~ c | trim";

/// Whether a template lists the tools as JSON, or `None` if it writes them
/// neither as Nemotron 3's nor as Granite 4.2's.
pub(super) fn json(has: impl Fn(&str) -> bool, lit: impl Fn(&str) -> bool) -> Option<bool> {
    let json = has(JSON);
    (json || TAGS.iter().all(|s| lit(s))).then_some(json)
}

/// The system message, which the template writes for every conversation,
/// with `tools` after its content.
pub(super) fn system(content: &str, tools: &[String], json: bool) -> String {
    let mut text = format!("<|im_start|>system\n{content}");
    if !tools.is_empty() {
        if !content.is_empty() {
            text += "\n\n";
        }
        text += qwen3_5::TOOLS_HEAD;
        let read = |t: &String| Json::parse(t.as_bytes()).unwrap_or(Json::Null);
        text.extend(tools.iter().map(|t| match json {
            true => json_tool(&read(t)),
            false => tool(&read(t)),
        }));
        text = text + qwen3_5::TOOLS_END + qwen3_5::TOOLS_TAIL;
    }
    text + "<|im_end|>\n"
}

/// The tool as JSON without `strict`. One to load later is not listed.
fn json_tool(v: &Json) -> String {
    let f = v.get("function").unwrap_or(v);
    let later = f.get("defer_loading") == Some(&Json::Bool(true));
    match f {
        Json::Obj(members) if !later => {
            let mut members = members.clone();
            members.retain(|(k, _)| k != "defer_loading" && k != "strict");
            format!("\n{}", Json::Obj(members).tojson())
        }
        _ => String::new(),
    }
}

fn tool(v: &Json) -> String {
    let f = v.get("function").unwrap_or(v);
    let name = f.get("name").map_or(String::new(), string);
    let mut text = format!("\n<function>\n<name>{name}</name>{}", description(f));
    text += "\n<parameters>";
    let parameters = f.get("parameters").unwrap_or(&Json::Null);
    if let Some(Json::Obj(properties)) = parameters.get("properties") {
        for (name, p) in properties {
            text += &format!("\n<parameter>\n<name>{name}</name>");
            if let Some(t) = p.get("type") {
                text += &format!("\n<type>{}</type>", string(t));
            }
            text += &description(p);
            if let Some(list) = p.get("enum") {
                text += &format!("\n<enum>{}</enum>", list.tojson());
            }
            text += &others(p, &["name", "type", "description", "enum"]);
            text += "\n</parameter>";
        }
    }
    text += &others(parameters, &["type", "properties", "required"]);
    if let Some(list) = parameters.get("required") {
        text += &format!("\n<required>{}</required>", list.tojson());
    }
    text += "\n</parameters>";
    text += &others(f, &["type", "name", "description", "parameters"]);
    text + "\n</function>"
}

fn description(v: &Json) -> String {
    v.get("description").map_or(String::new(), |d| {
        format!("\n<description>{}</description>", strip(&string(d)))
    })
}

/// The members of `v` that are not in `known`, each in a tag of its name.
fn others(v: &Json, known: &[&str]) -> String {
    let Json::Obj(members) = v else {
        return String::new();
    };
    (members.iter())
        .filter(|(k, _)| !known.contains(&k.as_str()))
        .map(|(k, v)| format!("\n<{k}>{}</{k}>", qwen3_5::written(v, false)))
        .collect()
}

/// `v` as Python's `str` writes it. A type may be a list of names, such as
/// `['string', 'null']`.
fn string(v: &Json) -> String {
    let Json::Arr(names) = v else {
        return qwen3_5::written(v, false);
    };
    let names = names.iter().map(|n| match n {
        Json::Str(s) => format!("'{s}'"),
        n => string(n),
    });
    format!("[{}]", names.collect::<Vec<_>>().join(", "))
}

/// The pieces of the reply `m`, as [`super::Template::message`] marks them.
/// One in the `past`, before the last user message, loses its reasoning, and
/// with calls also the whitespace around its text if the template `trims`. The
/// empty think block is the end of the start of a reply, which the model
/// reads but does not write. The arguments of its calls are objects.
pub(super) fn reply(m: &Message, past: bool, trims: bool) -> Vec<(String, bool)> {
    let content = &m.content;
    let calls = !m.tool_calls.is_empty();
    let (open, close) = (content.contains("<think>"), content.contains("</think>"));
    let mut text = match (open, close) {
        (false, false) => format!("{EMPTY}{content}"),
        (_, true) if past && (calls || open) => {
            format!("{EMPTY}{}", content.rsplit("</think>").next().unwrap_or(""))
        }
        (_, false) if past && calls => {
            format!("{EMPTY}{}", content.split("<think>").next().unwrap_or(""))
        }
        _ => content.clone(),
    };
    if !(past && calls) {
        text = strip(&text).to_string();
    } else if trims {
        text = format!("{EMPTY}{}", strip(&text[EMPTY.len()..]));
    }
    for c in &m.tool_calls {
        text += "\n";
        text += &qwen3_5::call(c, false).unwrap_or_default();
    }
    if calls {
        text += "\n";
    }
    let (head, text) = match text.strip_prefix(EMPTY) {
        Some(rest) => (format!("{HEAD}{EMPTY}"), rest),
        None => (HEAD.to_string(), &text[..]),
    };
    vec![
        (head, false),
        (format!("{text}<|im_end|>"), m.learned),
        ("\n".to_string(), false),
    ]
}

/// The result `content` of a tool. The results of tools in a row are one
/// message, of the role `tool` or else `user`, which the first one `open`s
/// and the last one `close`s.
pub(super) fn tool_response(content: &str, tool: bool, open: bool, close: bool) -> String {
    let open = match (open, tool) {
        (true, true) => "<|im_start|>tool\n",
        (true, false) => "<|im_start|>user\n",
        (false, _) => "",
    };
    let close = if close { "<|im_end|>\n" } else { "" };
    format!("{open}<tool_response>\n{content}\n</tool_response>\n{close}")
}

/// The pieces of `messages`, those after the first system message.
pub(super) fn messages(messages: &[Message], trims: bool, keeps: bool) -> Vec<(String, bool)> {
    let last = messages.iter().rposition(|m| m.role == Role::User);
    let mut pieces = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        match m.role {
            Role::Assistant => {
                let past = !keeps && last.is_some_and(|l| i < l);
                pieces.extend(reply(m, past, trims));
            }
            Role::Tool => {
                let result = |i: usize| messages.get(i).is_some_and(|m| m.role == Role::Tool);
                // The template opens no message for a result that comes first.
                let open = i > 0 && !result(i - 1);
                pieces.push((
                    tool_response(&m.content, keeps, open, !result(i + 1)),
                    false,
                ));
            }
            _ => pieces.push((
                format!("<|im_start|>{}\n{}<|im_end|>\n", m.role.name(), m.content),
                false,
            )),
        }
    }
    pieces
}
