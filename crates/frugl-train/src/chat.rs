//! Conversations with instruct models: the chat formats that turn them
//! into tokens, JSONL files of conversations to fine-tune on and the
//! batches made from them, whose mask counts only the replies.

use crate::json::Json;
use crate::{Batch, Tokenizer};
use std::path::Path;

/// Who wrote a message.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }

    fn parse(name: &str) -> Option<Role> {
        match name {
            "system" => Some(Role::System),
            "user" => Some(Role::User),
            "assistant" => Some(Role::Assistant),
            _ => None,
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

/// What [`Template::parse`] says when it does not know a template.
const KNOWN: &str = "frugl knows ChatML, as SmolLM2 and Qwen2.5 Instruct write it, \
                     Qwen3's ChatML with thinking off and the headers of Llama 3 Instruct";

/// The chat format of an instruct model, read from its chat template.
/// The template is a Jinja program. frugl does not run it: it finds which
/// format it writes and writes that format itself.
#[derive(Clone, PartialEq, Debug)]
pub enum Template {
    /// ChatML, as SmolLM2 and Qwen2.5 Instruct write it. Each message is
    /// `<|im_start|>ROLE\nCONTENT<|im_end|>\n` and a reply starts with
    /// `<|im_start|>assistant\n`. `system` is the system message that the
    /// template writes first when a conversation does not start with one.
    ChatMl { system: Option<String> },
    /// Qwen3's ChatML with its thinking turned off, as transformers writes
    /// it with `enable_thinking=False`. A reply starts with
    /// `<|im_start|>assistant\n<think>\n\n</think>\n\n`, and the template
    /// drops the think block of each reply before the last user message.
    Qwen3,
    /// The headers of Llama 3 Instruct. The text starts with
    /// `<|begin_of_text|>` and each message is
    /// `<|start_header_id|>ROLE<|end_header_id|>\n\nCONTENT<|eot_id|>`,
    /// with the content trimmed. With a `date`, as for Llama 3.1 and 3.2,
    /// the text starts with a system message that gives the model's
    /// knowledge cutoff and that date, then the conversation's own system
    /// message.
    Llama3 { date: Option<String> },
}

impl Template {
    /// Reads the chat template of the `tokenizer.json` at `path` from the
    /// files that Hugging Face keeps next to it: `chat_template.jinja`,
    /// or else `tokenizer_config.json`.
    pub fn find(path: &Path, tk: &Tokenizer) -> Result<Template, String> {
        let dir = path.parent().unwrap_or(Path::new("."));
        let read = |name: &str| {
            let p = dir.join(name);
            match std::fs::read(&p) {
                Ok(b) => Ok(Some(b)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(format!("{}: {}", p.display(), crate::io_message(&e))),
            }
        };
        if let Some(b) = read("chat_template.jinja")? {
            let text = String::from_utf8(b).map_err(|_| "chat_template.jinja is not UTF-8")?;
            return Template::parse(&text, tk);
        }
        let Some(b) = read("tokenizer_config.json")? else {
            return Err(format!(
                "no tokenizer_config.json next to {}, so its chat template is unknown",
                path.display()
            ));
        };
        let text = template_of_config(&b).map_err(|e| format!("tokenizer_config.json: {e}"))?;
        Template::parse(&text, tk)
    }

    /// The format that the chat template `text` writes. Every special
    /// token it writes must be an added token of `tk`.
    pub fn parse(text: &str, tk: &Tokenizer) -> Result<Template, String> {
        let has = |s: &str| text.contains(s);
        let need = |tokens: &[&str]| {
            for t in tokens {
                if tk.added(t).is_none() {
                    return Err(format!(
                        "the chat template writes {t}, which tokenizer.json has no token for"
                    ));
                }
            }
            Ok(())
        };
        let literals = literals(text);
        if has("<think>") {
            // Qwen3 writes an empty think block after the start of a reply
            // when thinking is off, and a think block in a reply after the
            // last user message.
            let lit = |s: &str| literals.iter().any(|l| l == s);
            let qwen3 = ["<think>\n\n</think>\n\n", "\n<think>\n", "\n</think>\n\n"];
            if has("<|im_start|>")
                && has("enable_thinking is false")
                && has("last_query_index")
                && qwen3.iter().all(|s| lit(s))
            {
                need(&["<|im_start|>", "<|im_end|>"])?;
                return Ok(Template::Qwen3);
            }
            return Err(format!(
                "the chat template writes <think> blocks in a way that frugl cannot write, \
                 such as a reply that always starts with <think>. {KNOWN}"
            ));
        }
        if has("<|im_start|>") && has("<|im_end|>") {
            if has("bos_token") {
                return Err(format!(
                    "the chat template writes ChatML after bos_token, which frugl cannot write. {KNOWN}"
                ));
            }
            need(&["<|im_start|>", "<|im_end|>"])?;
            // The one string that is a whole system message: the default.
            let system = literals.iter().find_map(|l| {
                let s = l.strip_prefix("<|im_start|>system\n")?;
                s.strip_suffix("<|im_end|>\n").filter(|s| !s.is_empty())
            });
            return Ok(Template::ChatMl {
                system: system.map(str::to_string),
            });
        }
        if has("<|start_header_id|>") && has("<|end_header_id|>") && has("<|eot_id|>") {
            if !has("bos_token") {
                return Err(format!(
                    "the chat template writes Llama 3's headers without bos_token, which frugl cannot write. {KNOWN}"
                ));
            }
            need(&[
                "<|begin_of_text|>",
                "<|start_header_id|>",
                "<|end_header_id|>",
                "<|eot_id|>",
            ])?;
            let dated = literals
                .iter()
                .any(|l| l == "Cutting Knowledge Date: December 2023\n");
            let date = match dated {
                // transformers gives the template today's date when it
                // can. frugl takes the template's own date instead, so
                // that the tokens of a conversation never change.
                true => Some(date_string(text).ok_or_else(|| {
                    format!(
                        "the chat template gives no date_string of its own, which frugl needs. {KNOWN}"
                    )
                })?),
                false => None,
            };
            return Ok(Template::Llama3 { date });
        }
        Err(format!(
            "the chat template is not one that frugl knows: {KNOWN}"
        ))
    }

    /// The special token that ends a message.
    pub fn end(&self) -> &'static str {
        match self {
            Template::ChatMl { .. } | Template::Qwen3 => "<|im_end|>",
            Template::Llama3 { .. } => "<|eot_id|>",
        }
    }

    /// The text that starts a reply, as transformers'
    /// `add_generation_prompt` writes it.
    pub fn reply(&self) -> &'static str {
        match self {
            Template::ChatMl { .. } => "<|im_start|>assistant\n",
            Template::Qwen3 => "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            Template::Llama3 { .. } => "<|start_header_id|>assistant<|end_header_id|>\n\n",
        }
    }

    /// The empty think block at the end of [`Template::reply`], which
    /// Qwen3's template leaves out of the replies before the last user
    /// message. Other templates have none.
    pub fn think_block(&self) -> &'static str {
        match self {
            Template::Qwen3 => "<think>\n\n</think>\n\n",
            _ => "",
        }
    }

    /// The text that follows the content of a reply.
    pub fn close(&self) -> &'static str {
        match self {
            Template::ChatMl { .. } | Template::Qwen3 => "<|im_end|>\n",
            Template::Llama3 { .. } => "<|eot_id|>",
        }
    }

    /// The text before the messages after the first system message, with
    /// `system` the content of that message if there is one.
    pub fn start(&self, system: Option<&str>) -> String {
        let chatml = |s: Option<&str>| match s {
            Some(s) => format!("<|im_start|>system\n{s}<|im_end|>\n"),
            None => String::new(),
        };
        match self {
            Template::ChatMl { system: default } => chatml(system.or(default.as_deref())),
            Template::Qwen3 => chatml(system),
            Template::Llama3 { date: Some(date) } => format!(
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n\
                 Cutting Knowledge Date: December 2023\nToday Date: {date}\n\n{}<|eot_id|>",
                strip(system.unwrap_or(""))
            ),
            Template::Llama3 { date: None } => {
                let first = system.map(|s| self.message(Role::System, s)[0].0.clone());
                format!("<|begin_of_text|>{}", first.unwrap_or_default())
            }
        }
    }

    /// The text of one message in pieces, each with whether its tokens are
    /// targets the loss counts: the content of a reply and the token that
    /// ends it. Qwen3 writes a reply this way before the last user message,
    /// without its reasoning.
    pub fn message(&self, role: Role, content: &str) -> Vec<(String, bool)> {
        let (head, content) = match self {
            Template::ChatMl { .. } => (format!("<|im_start|>{}\n", role.name()), content),
            Template::Qwen3 => (
                format!("<|im_start|>{}\n", role.name()),
                match role {
                    Role::Assistant => think(content).1,
                    _ => content,
                },
            ),
            Template::Llama3 { .. } => (
                format!("<|start_header_id|>{}<|end_header_id|>\n\n", role.name()),
                strip(content),
            ),
        };
        let end = self.end();
        let tail = match self {
            Template::ChatMl { .. } | Template::Qwen3 => "\n",
            Template::Llama3 { .. } => "",
        };
        let mut pieces = match role {
            Role::Assistant => vec![(head, false), (format!("{content}{end}"), true)],
            _ => vec![(format!("{head}{content}{end}"), false)],
        };
        if !tail.is_empty() {
            pieces.push((tail.to_string(), false));
        }
        pieces
    }

    /// The text of `messages` in pieces, as [`Template::message`] marks
    /// them. With `reply` it ends with the start of a reply. This is the
    /// text that transformers' `apply_chat_template` writes, with Llama 3's
    /// `date_string` set to the template's own date and Qwen3's
    /// `enable_thinking` set to false.
    pub fn render(&self, messages: &[Message], reply: bool) -> Vec<(String, bool)> {
        let (system, rest) = match messages {
            [] => (None, messages),
            [m, rest @ ..] if m.role == Role::System => (Some(m.content.as_str()), rest),
            _ => (None, messages),
        };
        // Qwen3 writes the replies after the last user message with their
        // think block. A user message that is only a tool's response does
        // not count.
        let query = match self {
            Template::Qwen3 => messages.iter().rposition(|m| {
                let c = &m.content;
                m.role == Role::User
                    && !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
            }),
            _ => None,
        };
        let mut pieces = Vec::new();
        // SmolLM2's template writes its system message for the first
        // message, so a conversation without messages has none.
        if !messages.is_empty() {
            pieces.push((self.start(system), false));
        }
        let first = messages.len() - rest.len();
        for (i, m) in (first..).zip(rest) {
            let (reasoning, content) = think(&m.content);
            let last = i + 1 == messages.len();
            let after = m.role == Role::Assistant && query.is_some_and(|q| i > q);
            if !(after && (last || !reasoning.is_empty())) {
                pieces.extend(self.message(m.role, &m.content));
                continue;
            }
            let head = "<|im_start|>assistant\n";
            let content = content.trim_start_matches('\n');
            // The empty think block is the end of the start of a reply,
            // which the model reads but does not write.
            pieces.extend(match reasoning {
                "" => [
                    (self.reply().to_string(), false),
                    (format!("{content}<|im_end|>"), true),
                ],
                _ => [
                    (head.to_string(), false),
                    (
                        format!("<think>\n{reasoning}\n</think>\n\n{content}<|im_end|>"),
                        true,
                    ),
                ],
            });
            pieces.push(("\n".to_string(), false));
        }
        if reply {
            pieces.push((self.reply().to_string(), false));
        }
        pieces
    }

    /// The tokens of `messages`, as [`Template::render`] writes them, and
    /// whether each token is one the loss counts as a target.
    pub fn tokens(
        &self,
        tk: &Tokenizer,
        messages: &[Message],
        reply: bool,
    ) -> Result<(Vec<u32>, Vec<bool>), String> {
        tk.encoder().encode_marked(&self.render(messages, reply))
    }
}

/// The text of a `chat_template` in a `tokenizer_config.json`: a string,
/// or a list of named templates of which frugl takes `default`.
fn template_of_config(bytes: &[u8]) -> Result<String, String> {
    let root = Json::parse(bytes)?;
    match root.get("chat_template") {
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(Json::Arr(list)) => list
            .iter()
            .find(|t| t.get("name").and_then(Json::as_str) == Some("default"))
            .and_then(|t| t.get("template")?.as_str())
            .map(str::to_string)
            .ok_or_else(|| "no chat template named `default`".into()),
        Some(_) => Err("`chat_template` is not a string".into()),
        None => Err("no chat_template, so the model is not an instruct model".into()),
    }
}

/// The string literals inside the `{{ }}` and `{% %}` tags of a Jinja
/// template, with their escapes read as Python reads them.
fn literals(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find(['{']) {
        rest = &rest[i + 1..];
        let close = match rest.chars().next() {
            Some('{') => "}}",
            Some('%') => "%}",
            _ => continue,
        };
        // The tag ends at the first `close` outside a string.
        let mut chars = rest[1..].char_indices();
        let mut end = rest.len();
        while let Some((j, c)) = chars.next() {
            if c == '\'' || c == '"' {
                let mut s = String::new();
                while let Some((_, d)) = chars.next() {
                    match d {
                        '\\' => match chars.next().map(|x| x.1) {
                            Some('n') => s.push('\n'),
                            Some('t') => s.push('\t'),
                            Some('r') => s.push('\r'),
                            Some(e @ ('\\' | '\'' | '"')) => s.push(e),
                            Some(e) => {
                                s.push('\\');
                                s.push(e);
                            }
                            None => break,
                        },
                        d if d == c => break,
                        d => s.push(d),
                    }
                }
                out.push(s);
            } else if rest[1 + j..].starts_with(close) {
                end = 1 + j + close.len();
                break;
            }
        }
        rest = &rest[end..];
    }
    out
}

/// The date that a Llama 3 template sets `date_string` to when it has
/// no other: the string in `set date_string = "..."`.
fn date_string(text: &str) -> Option<String> {
    text.match_indices("set date_string =").find_map(|(i, m)| {
        let after = text[i + m.len()..].trim_start();
        let quote = after.chars().next().filter(|c| matches!(c, '"' | '\''))?;
        let s = &after[1..];
        Some(s[..s.find(quote)?].to_string())
    })
}

/// The reasoning and the rest of a reply, as Qwen3's template splits them
/// when the reply holds `</think>`. Without it the reasoning is empty.
fn think(reply: &str) -> (&str, &str) {
    let Some((before, _)) = reply.split_once("</think>") else {
        return ("", reply);
    };
    let before = before.trim_end_matches('\n');
    let reasoning = before.rsplit("<think>").next().unwrap_or(before);
    let after = reply.rsplit("</think>").next().unwrap_or(reply);
    (
        reasoning.trim_start_matches('\n'),
        after.trim_start_matches('\n'),
    )
}

/// `s` without the whitespace at its ends, as Jinja's `trim` and Python's
/// `str.strip` remove it. Python counts U+001C to U+001F as whitespace
/// and Rust does not.
fn strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// A conversation from a JSONL file.
#[derive(Clone, PartialEq, Debug)]
pub struct Conversation {
    /// The line of the file it is on, from 1.
    pub line: usize,
    pub messages: Vec<Message>,
}

/// Reads conversations from a JSONL file: one JSON object a line, with
/// `messages`, a list of objects with a `role` (`system`, `user` or
/// `assistant`) and a `content` string, as OpenAI's fine-tuning files
/// have them. Other members of the object are ignored, but for `tools`:
/// frugl cannot write tool calls and their results yet. Blank lines are
/// skipped. Each conversation needs a reply to train on.
pub fn read_chats(path: &Path) -> Result<Vec<Conversation>, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("{}: {}", path.display(), crate::io_message(&e)))?;
    parse_chats(&bytes).map_err(|e| format!("{}{e}", path.display()))
}

/// Why a conversation with tools is refused.
const NO_TOOLS: &str = "frugl cannot write tool calls and their results yet";

/// The conversations of the JSONL text `bytes`. An error starts with `:`
/// and the line it is on.
pub fn parse_chats(bytes: &[u8]) -> Result<Vec<Conversation>, String> {
    let mut out = Vec::new();
    for (i, line) in bytes.split(|&b| b == b'\n').enumerate() {
        let line_no = i + 1;
        let err = |e: String| format!(":{line_no}: {e}");
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let v = Json::parse(line).map_err(err)?;
        let Some(Json::Arr(list)) = v.get("messages") else {
            return Err(err(
                "expected an object with `messages`, a list of messages".into(),
            ));
        };
        if v.get("tools").is_some() {
            return Err(err(format!("`tools` is not supported, {NO_TOOLS}")));
        }
        let mut messages = Vec::with_capacity(list.len());
        for (k, m) in list.iter().enumerate() {
            let at = |e: &str| err(format!("message {}: {e}", k + 1));
            let Json::Obj(members) = m else {
                return Err(at("not an object with a role and content"));
            };
            if let Some((key, _)) = members.iter().find(|(k, _)| k != "role" && k != "content") {
                let why = match key.starts_with("tool_") {
                    true => NO_TOOLS,
                    false => "a message has only `role` and `content`",
                };
                return Err(at(&format!("`{key}` is not supported, {why}")));
            }
            let role = m.get("role").and_then(Json::as_str);
            let role = role.ok_or_else(|| at("no `role` string"))?;
            let role = Role::parse(role).ok_or_else(|| match role {
                "tool" => at(&format!("the role \"tool\" is not supported, {NO_TOOLS}")),
                _ => at(&format!(
                    "the role {role:?} is not system, user or assistant"
                )),
            })?;
            let content = m.get("content").and_then(Json::as_str);
            let content = content.ok_or_else(|| at("no `content` string"))?;
            messages.push(Message {
                role,
                content: content.to_string(),
            });
        }
        if !messages.iter().any(|m| m.role == Role::Assistant) {
            return Err(err("no assistant message to train on".into()));
        }
        out.push(Conversation {
            line: line_no,
            messages,
        });
    }
    if out.is_empty() {
        return Err(": no conversations".into());
    }
    Ok(out)
}

/// The conversations of a data source and, once a tokenizer with a chat
/// template has made them, the rows of tokens that batches take.
#[derive(Clone, PartialEq, Debug)]
pub struct Chats {
    /// The file they come from, for errors.
    pub file: String,
    pub conversations: Vec<Conversation>,
    /// For each conversation that has a target in its first `T + 1`
    /// tokens: its tokens, cut there, and whether each is a target the
    /// loss counts.
    rows: Vec<(Vec<u32>, Vec<bool>)>,
    /// The lines of the conversations that were longer than `T + 1`
    /// tokens and were cut.
    pub cut: Vec<usize>,
    /// The lines of the conversations left out because no reply starts
    /// in their first `T + 1` tokens.
    pub dropped: Vec<usize>,
    /// The token after the end of a shorter conversation.
    pad: u32,
}

impl Chats {
    pub fn new(file: String, conversations: Vec<Conversation>) -> Chats {
        Chats {
            file,
            conversations,
            rows: Vec::new(),
            cut: Vec::new(),
            dropped: Vec::new(),
            pad: 0,
        }
    }

    /// Whether the conversations have been made into tokens.
    pub fn ready(&self) -> bool {
        !self.rows.is_empty()
    }

    /// The number of rows that batches draw from.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The tokens of the rows and how many of them the loss counts.
    pub fn counts(&self) -> (usize, usize) {
        (self.rows.iter()).fold((0, 0), |(n, k), r| {
            (n + r.0.len(), k + r.1.iter().filter(|&&m| m).count())
        })
    }

    /// Makes the rows of batches of `t` tokens from the conversations with
    /// `tk` and its chat template. Every token must be below `classes`.
    pub fn tokenize(
        &mut self,
        tk: &Tokenizer,
        template: &Template,
        t: usize,
        classes: usize,
    ) -> Result<(), String> {
        let file = &self.file;
        let end = template.end();
        self.pad = tk
            .added(end)
            .ok_or_else(|| format!("tokenizer.json has no token {end}"))?;
        let (mut rows, mut cut, mut dropped) = (Vec::new(), Vec::new(), Vec::new());
        for c in &self.conversations {
            let line = c.line;
            let (mut tokens, mut marks) = template
                .tokens(tk, &c.messages, false)
                .map_err(|e| format!("{file}:{line}: {e}"))?;
            if let Some(&k) = tokens.iter().find(|&&k| k as usize >= classes) {
                return Err(format!(
                    "{file}:{line}: token {k}, but the loss has {classes} classes"
                ));
            }
            if tokens.len() > t + 1 {
                tokens.truncate(t + 1);
                marks.truncate(t + 1);
                cut.push(line);
            }
            // The first token is never a target.
            if !marks[1..].contains(&true) {
                dropped.push(line);
                continue;
            }
            rows.push((tokens, marks));
        }
        if rows.is_empty() {
            return Err(format!(
                "{file}: no conversation has a reply in its first T + 1 = {} tokens",
                t + 1
            ));
        }
        (self.rows, self.cut, self.dropped) = (rows, cut, dropped);
        Ok(())
    }

    /// The batch whose row `r` is row `rows[r]`, as `t` tokens and the
    /// tokens after them. A shorter conversation is padded and its mask is
    /// 0 there, so the padding never counts. Causal attention keeps it from
    /// changing the tokens before it.
    pub fn batch(&self, rows: &[usize], t: usize) -> Batch {
        let n = rows.len() * t;
        let (mut idx, mut tgt, mut mask) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for &r in rows {
            let (tokens, marks) = &self.rows[r];
            for i in 0..t {
                let at = |i: usize| tokens.get(i).copied().unwrap_or(self.pad) as f64;
                idx.push(at(i));
                tgt.push(at(i + 1));
                mask.push(if marks.get(i + 1) == Some(&true) {
                    1.0
                } else {
                    0.0
                });
            }
        }
        Batch {
            idx,
            tgt,
            mask: Some(mask),
        }
    }
}

/// Why a reply ended.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum End {
    /// The model wrote the token that ends a message.
    Stop,
    /// The reply reached its most tokens.
    Length,
    /// The conversation filled the model's context of `T` tokens.
    Context,
}

/// A reply of [`Dialog::say`].
#[derive(Clone, PartialEq, Debug)]
pub struct Reply {
    pub text: String,
    /// The tokens of the reply, without the token that ended it.
    pub tokens: Vec<u32>,
    pub end: End,
    /// The number of earlier messages left out so that the conversation
    /// fits the context, if any were.
    pub dropped: usize,
}

/// A conversation with a model, one exchange at a time. A model with a KV
/// cache keeps the tokens of the turns before, so each turn feeds it only
/// its new tokens. When the conversation no longer fits in the context of
/// `T` tokens, its oldest exchanges are left out and the model reads the
/// rest again.
pub struct Dialog<'t> {
    tk: &'t Tokenizer,
    template: &'t Template,
    system: Option<String>,
    /// The messages after the system message, to write the conversation
    /// again when it no longer fits.
    messages: Vec<Message>,
    /// The tokens of the conversation that the model has read or written.
    tokens: Vec<u32>,
    /// How many of `tokens` the model's cache holds.
    fed: usize,
    /// The context `T`.
    context: usize,
    /// The tokens a reply draws from.
    classes: usize,
    /// The tokens that end a reply.
    stops: Vec<u32>,
    rng: crate::Rng,
    temperature: f64,
    /// The most tokens in a reply.
    max: usize,
}

impl<'t> Dialog<'t> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        tk: &'t Tokenizer,
        template: &'t Template,
        system: Option<String>,
        context: usize,
        classes: usize,
        temperature: f64,
        seed: u64,
        max: usize,
    ) -> Result<Dialog<'t>, String> {
        if !(temperature >= 0.0 && temperature.is_finite()) {
            return Err(format!("bad temperature {temperature}"));
        }
        let end = tk.added(template.end());
        let end = end.ok_or_else(|| format!("tokenizer.json has no token {}", template.end()))?;
        let mut stops = tk.stops.clone();
        stops.push(end);
        Ok(Dialog {
            tk,
            template,
            system,
            messages: Vec::new(),
            tokens: Vec::new(),
            fed: 0,
            context,
            classes,
            stops,
            rng: crate::Rng(seed),
            temperature,
            max,
        })
    }

    /// Starts the conversation over.
    pub fn reset(&mut self) {
        self.messages.clear();
        self.tokens.clear();
        self.fed = 0;
    }

    /// Sends the user's message `text` and generates the reply with
    /// `logits`, which keeps a KV cache if `cache` is set. Calls `out` with
    /// the text of the reply as it is written.
    pub fn say(
        &mut self,
        text: &str,
        logits: &mut crate::Logits,
        cache: bool,
        out: &mut dyn FnMut(&str),
    ) -> Result<Reply, String> {
        let encode = |s: &str| {
            (self.tk.encoder().encode(s))
                .map_err(|c| format!("the message has {c:?}, which the tokenizer has no token for"))
        };
        // The end of the reply before, this message and the start of the
        // reply, which transformers writes the same way.
        let mut turn = match self.messages.is_empty() {
            true => self.template.start(self.system.as_deref()),
            false => self.template.close().to_string(),
        };
        for (piece, _) in self.template.message(Role::User, text) {
            turn += &piece;
        }
        turn += self.template.reply();
        let turn = encode(&turn)?;
        self.messages.push(Message {
            role: Role::User,
            content: text.to_string(),
        });
        let mut dropped = 0;
        if self.tokens.len() + turn.len() < self.context {
            self.tokens.extend(turn);
        } else {
            // Leave out the oldest exchanges until the rest fits with room
            // for a reply.
            loop {
                let mut text = self.template.start(self.system.as_deref());
                for m in &self.messages[dropped..] {
                    text.extend(
                        self.template
                            .message(m.role, &m.content)
                            .into_iter()
                            .map(|p| p.0),
                    );
                }
                text += self.template.reply();
                let tokens = encode(&text)?;
                if tokens.len() < self.context {
                    (self.tokens, self.fed) = (tokens, 0);
                    break;
                }
                if dropped + 1 == self.messages.len() {
                    self.messages.pop();
                    return Err(format!(
                        "the message takes {} tokens with the chat template, and the model reads at most {}",
                        tokens.len(),
                        self.context - 1
                    ));
                }
                dropped += 2;
            }
            self.messages.drain(..dropped);
        }
        // The prefill reads all `T` positions at once, which costs about
        // as much as feeding `T / PREFILL` tokens one at a time.
        let new = self.tokens.len() - self.fed;
        let mut row = match cache && new * PREFILL <= self.context {
            true => {
                let mut row = Vec::new();
                for (pos, &k) in self.tokens.iter().enumerate().skip(self.fed) {
                    row = logits.logits(crate::Feed::Next(k, pos))?;
                }
                row
            }
            false => logits.logits(crate::Feed::Window(&self.tokens))?,
        };
        self.fed = self.tokens.len();
        let start = self.tokens.len();
        let mut text = Utf8::default();
        let mut end = End::Length;
        for i in 0..self.max {
            let n = self.classes.min(row.len());
            let next = crate::sample::pick(&row[..n], self.temperature, &mut self.rng) as u32;
            if self.stops.contains(&next) {
                end = End::Stop;
                break;
            }
            self.tokens.push(next);
            out(&text.push(&self.tk.tokens[next as usize]));
            if self.tokens.len() == self.context {
                end = End::Context;
                break;
            }
            // The next turn feeds the last token, if it needs it.
            if i + 1 == self.max {
                break;
            }
            if cache && self.temperature == 0.0 {
                // The rest of the reply, each token fed alone. The token
                // that ends it is not fed, like the last one of a reply
                // that takes all its tokens.
                let steps = (self.max - 1 - i).min(self.context - self.tokens.len());
                let (tokens, fed) = (&mut self.tokens, &mut self.fed);
                let (stops, tk) = (&self.stops, self.tk);
                logits.greedy(next, tokens.len() - 1, self.classes, steps, &mut |k| {
                    *fed = tokens.len();
                    if stops.contains(&k) {
                        end = End::Stop;
                        return false;
                    }
                    tokens.push(k);
                    out(&text.push(&tk.tokens[k as usize]));
                    true
                })?;
                if end != End::Stop && self.tokens.len() == self.context {
                    end = End::Context;
                }
                break;
            }
            row = match cache {
                true => logits.logits(crate::Feed::Next(next, self.tokens.len() - 1))?,
                false => logits.logits(crate::Feed::Window(&self.tokens))?,
            };
            self.fed = self.tokens.len();
        }
        out(&text.finish());
        let tokens = self.tokens[start..].to_vec();
        let reply = self.tk.decode(&tokens);
        // Qwen3's template writes this reply without its think block once
        // the user answers, so the next turn reads the reply again from
        // where the block started.
        let block = self.template.think_block();
        if !block.is_empty() {
            let at = start - encode(block)?.len();
            self.tokens.drain(at..start);
            self.fed = at;
        }
        self.messages.push(Message {
            role: Role::Assistant,
            content: reply.clone(),
        });
        Ok(Reply {
            text: reply,
            tokens,
            end,
            dropped,
        })
    }
}

/// How many times faster than one token at a time a model with a KV
/// cache reads a prompt in its prefill, which reads all `T` positions.
const PREFILL: usize = 8;

/// Bytes that arrive a token at a time, given back as text once they form
/// whole characters.
#[derive(Default)]
struct Utf8(Vec<u8>);

impl Utf8 {
    /// Adds `bytes` and takes the text of the whole characters so far.
    /// Bytes that can never be UTF-8 become U+FFFD.
    fn push(&mut self, bytes: &[u8]) -> String {
        self.0.extend_from_slice(bytes);
        let (text, rest) = match std::str::from_utf8(&self.0) {
            Ok(s) => (s.to_string(), self.0.len()),
            Err(e) => match e.error_len() {
                // An invalid sequence: read it all, lossy.
                Some(_) => (String::from_utf8_lossy(&self.0).into_owned(), self.0.len()),
                // A character cut off at the end, which more bytes finish.
                None => {
                    let ok = e.valid_up_to();
                    (String::from_utf8_lossy(&self.0[..ok]).into_owned(), ok)
                }
            },
        };
        self.0.drain(..rest);
        text
    }

    /// The text of the bytes that are left.
    fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.0).into_owned();
        self.0.clear();
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Conversations and what transformers made of them, written by
    /// `tests/chat_reference.py`.
    const GOLDEN: &str = include_str!("../tests/chat_golden.json");

    /// The format of each model of the golden file.
    fn template_of(model: &str) -> Template {
        match model {
            "SmolLM2-135M-Instruct" => Template::ChatMl {
                system: Some(
                    "You are a helpful AI assistant named SmolLM, trained by Hugging Face".into(),
                ),
            },
            "Qwen2.5-0.5B-Instruct" => Template::ChatMl {
                system: Some(
                    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.".into(),
                ),
            },
            "Llama-3.2-1B-Instruct" => Template::Llama3 {
                date: Some("26 Jul 2024".into()),
            },
            "Meta-Llama-3-8B-Instruct" => Template::Llama3 { date: None },
            "Qwen3-0.6B" => Template::Qwen3,
            m => panic!("no template for {m}"),
        }
    }

    /// Each model's name and cases: the messages, whether a reply starts
    /// after them, and transformers' text, tokens and mask.
    #[allow(clippy::type_complexity)]
    fn golden() -> Vec<(
        String,
        Vec<(Vec<Message>, bool, String, Vec<u32>, Vec<bool>)>,
    )> {
        let g = Json::parse(GOLDEN.as_bytes()).unwrap();
        let Some(Json::Arr(models)) = g.get("models") else {
            panic!("no models")
        };
        fn list(v: &Json) -> &[Json] {
            match v {
                Json::Arr(a) => a,
                _ => panic!("not a list"),
            }
        }
        models
            .iter()
            .map(|m| {
                let cases = list(m.get("cases").unwrap()).iter().map(|c| {
                    let messages = list(c.get("messages").unwrap()).iter().map(|m| Message {
                        role: Role::parse(m.get("role").unwrap().as_str().unwrap()).unwrap(),
                        content: m.get("content").map_or("", |c| c.as_str().unwrap()).into(),
                    });
                    let nums =
                        |k: &str| list(c.get(k).unwrap()).iter().map(|n| n.as_u64().unwrap());
                    (
                        messages.collect(),
                        c.get("reply") == Some(&Json::Bool(true)),
                        c.get("text").unwrap().as_str().unwrap().to_string(),
                        nums("tokens").map(|n| n as u32).collect(),
                        nums("mask").map(|n| n == 1).collect(),
                    )
                });
                (
                    m.get("model").unwrap().as_str().unwrap().to_string(),
                    cases.collect(),
                )
            })
            .collect()
    }

    #[test]
    fn writes_the_text_of_transformers() {
        let models = golden();
        assert_eq!(models.len(), 5);
        for (model, cases) in models {
            let t = template_of(&model);
            for (messages, reply, text, ..) in cases {
                let pieces = t.render(&messages, reply);
                let ours: String = pieces.iter().map(|p| p.0.as_str()).collect();
                assert_eq!(ours, text, "{model}: {messages:?}");
            }
        }
    }

    /// The tokens and masks of the golden file, with each model's own
    /// tokenizer.json and chat template. It needs a directory with a
    /// directory for each model, named as in the golden file, that holds
    /// its tokenizer.json and its tokenizer_config.json or
    /// chat_template.jinja:
    ///
    /// FRUGL_CHAT_DIR=DIR cargo test -p frugl-train --lib chat -- --ignored
    #[test]
    #[ignore = "needs the tokenizers of the models, see the comment"]
    fn makes_the_tokens_of_transformers() {
        let dir = std::env::var_os("FRUGL_CHAT_DIR").expect("set FRUGL_CHAT_DIR");
        for (model, cases) in golden() {
            let path = Path::new(&dir).join(&model).join("tokenizer.json");
            let tk = Tokenizer::read(&path).unwrap();
            let t = Template::find(&path, &tk).unwrap();
            assert_eq!(t, template_of(&model));
            for (messages, reply, _, tokens, mask) in cases {
                let (ours, marks) = t.tokens(&tk, &messages, reply).unwrap();
                assert_eq!(ours, tokens, "{model}: {messages:?}");
                assert_eq!(marks, mask, "{model}: {messages:?}");
            }
        }
    }

    /// A byte-level `tokenizer.json` with a token for every byte, the
    /// merges `merges` and the added tokens of ChatML, Qwen3 and Llama 3.
    fn tokenizer(nfc: bool, merges: &[(&str, &str)]) -> Tokenizer {
        let mut chars: Vec<(char, u8)> = crate::tokenizer::byte_chars().into_iter().collect();
        chars.sort_by_key(|c| c.1);
        let mut vocab: Vec<String> = chars.iter().map(|c| c.0.to_string()).collect();
        for (a, b) in merges {
            vocab.push(format!("{a}{b}"));
        }
        let added = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|begin_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<think>",
            "</think>",
        ];
        let n = vocab.len();
        let vocab: Vec<String> = (vocab.iter().enumerate())
            .map(|(i, t)| format!("{}: {i}", crate::json::quote(t)))
            .collect();
        let added: Vec<String> = (added.iter().enumerate())
            .map(|(i, t)| format!(r#"{{"id": {}, "content": "{t}", "special": true}}"#, n + i))
            .collect();
        let merges: Vec<String> = (merges.iter())
            .map(|(a, b)| crate::json::quote(&format!("{a} {b}")))
            .collect();
        let normalizer = if nfc { r#"{"type": "NFC"}"# } else { "null" };
        let json = format!(
            r#"{{"added_tokens": [{}], "normalizer": {normalizer},
               "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
               "model": {{"type": "BPE", "vocab": {{{}}}, "merges": [{}]}}}}"#,
            added.join(", "),
            vocab.join(", "),
            merges.join(", ")
        );
        Tokenizer::parse_json(json.as_bytes()).unwrap()
    }

    #[test]
    fn finds_the_format_of_a_template() {
        let tk = tokenizer(false, &[]);
        let parse = |s: &str| Template::parse(s, &tk);
        // The default system message, written with a newline or with `\n`.
        let smol = "{% for m in messages %}{% if loop.first and messages[0]['role'] != 'system' %}\
                    {{ '<|im_start|>system\nBe kind.<|im_end|>\n' }}{% endif %}\
                    {{'<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n'}}{% endfor %}";
        let kind = Template::ChatMl {
            system: Some("Be kind.".into()),
        };
        assert_eq!(parse(smol), Ok(kind.clone()));
        assert_eq!(parse(&smol.replace('\n', "\\n")), Ok(kind));
        let plain = "{% for m in messages %}{{'<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n'}}{% endfor %}";
        assert_eq!(parse(plain), Ok(Template::ChatMl { system: None }));
        let llama = r#"{{- bos_token }}{%- set date_string = "1 Jan 2025" %}
            {{- "<|start_header_id|>system<|end_header_id|>\n\n" }}
            {{- "Cutting Knowledge Date: December 2023\n" }}{{- "Today Date: " + date_string + "\n\n" }}
            {{- '<|start_header_id|>' + m['role'] + '<|end_header_id|>\n\n' + m['content'] | trim + '<|eot_id|>' }}"#;
        let dated = Template::Llama3 {
            date: Some("1 Jan 2025".into()),
        };
        assert_eq!(parse(llama), Ok(dated));
        let undated = llama.replace("Cutting Knowledge", "Knowledge");
        assert_eq!(parse(&undated), Ok(Template::Llama3 { date: None }));
        let no_date = llama.replace("set date_string", "set when");
        assert!(parse(&no_date).unwrap_err().contains("no date_string"));
        let think = plain.replace("m.content", "'<think>' + m.content");
        assert!(parse(&think).unwrap_err().contains("<think>"));
        let qwen3 = "{%- set ns = namespace(last_query_index=messages|length - 1) %}\
            {{- '<|im_start|>' + m.role + '\\n<think>\\n' + r + '\\n</think>\\n\\n' + c + '<|im_end|>\\n' }}\
            {%- if enable_thinking is defined and enable_thinking is false %}\
            {{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}";
        assert_eq!(parse(qwen3), Ok(Template::Qwen3));
        // Qwen3's Thinking models and QwQ always think.
        let thinking = qwen3.replace("enable_thinking is false", "true");
        assert!(parse(&thinking).unwrap_err().contains("<think>"));
        let bos = plain.replace("{% for", "{{ bos_token }}{% for");
        assert!(parse(&bos).unwrap_err().contains("bos_token"));
        let mistral =
            "{{ bos_token }}{% for m in messages %}[INST] {{ m['content'] }} [/INST]{% endfor %}";
        assert_eq!(
            parse(mistral),
            Err(format!(
                "the chat template is not one that frugl knows: {KNOWN}"
            ))
        );
        let other = tokenizer(false, &[]);
        let mut other = other.clone();
        assert!(other.added("<|im_end|>").is_some());
        other = Tokenizer::parse_json(
            br#"{"added_tokens": [{"id": 0, "content": "<|endoftext|>"}],
                 "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
                 "model": {"type": "BPE", "vocab": {"<|endoftext|>": 0, "a": 1}, "merges": []}}"#,
        )
        .unwrap();
        assert_eq!(
            Template::parse(plain, &other),
            Err(
                "the chat template writes <|im_start|>, which tokenizer.json has no token for"
                    .into()
            )
        );
    }

    #[test]
    fn reads_the_template_from_the_files_next_to_the_tokenizer() {
        let dir = std::env::temp_dir().join(format!("frugl-chat-find-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.json");
        let tk = tokenizer(false, &[]);
        let missing = Template::find(&path, &tk).unwrap_err();
        assert!(
            missing.starts_with("no tokenizer_config.json next to"),
            "{missing}"
        );
        let plain = "{{'<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n'}}";
        let config = |t: &str| format!("{{\"chat_template\": {t}}}");
        std::fs::write(
            dir.join("tokenizer_config.json"),
            "{\"bos_token\": \"<s>\"}",
        )
        .unwrap();
        let base = Template::find(&path, &tk).unwrap_err();
        assert!(base.contains("not an instruct model"), "{base}");
        let named = format!(
            r#"[{{"name": "tool_use", "template": "x"}}, {{"name": "default", "template": {}}}]"#,
            crate::json::quote(plain)
        );
        std::fs::write(dir.join("tokenizer_config.json"), config(&named)).unwrap();
        assert_eq!(
            Template::find(&path, &tk),
            Ok(Template::ChatMl { system: None })
        );
        // chat_template.jinja comes first, as in transformers.
        let jinja = plain.replace(
            "<|im_end|>\\n'}}",
            "<|im_end|>\\n'}}{{ '<|im_start|>system\\nHi<|im_end|>\\n' }}",
        );
        std::fs::write(dir.join("chat_template.jinja"), jinja).unwrap();
        assert_eq!(
            Template::find(&path, &tk),
            Ok(Template::ChatMl {
                system: Some("Hi".into())
            })
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The tokens that end in a reply or in its end token are marked, as
    /// transformers' offsets mark them, also where a token starts before
    /// the reply and where normalization changes the length of the text.
    #[test]
    fn marks_the_tokens_of_replies() {
        let chatml = Template::ChatMl { system: None };
        let user = |s: &str| Message {
            role: Role::User,
            content: s.into(),
        };
        let assistant = |s: &str| Message {
            role: Role::Assistant,
            content: s.into(),
        };
        let tk = tokenizer(false, &[("Ċ", "Ġ"), ("h", "i")]);
        let (tokens, marks) = chatml
            .tokens(&tk, &[user("hi"), assistant("  hi")], false)
            .unwrap();
        let text: Vec<String> = tokens.iter().map(|&k| tk.decode(&[k])).collect();
        let marked: Vec<&str> = (text.iter().zip(&marks))
            .filter(|m| *m.1)
            .map(|m| m.0.as_str())
            .collect();
        // GPT-2's pattern makes `\n ` a word, which starts before the reply.
        assert_eq!(marked, ["\n ", " ", "hi", "<|im_end|>"]);
        assert_eq!(text.last().unwrap(), "\n");
        assert!(!marks.last().unwrap());

        // NFC writes e and U+0301 as one character, a byte shorter.
        let tk = tokenizer(true, &[]);
        let (tokens, marks) = chatml
            .tokens(&tk, &[user("e\u{301}"), assistant("e\u{301}!")], false)
            .unwrap();
        let marked: Vec<u32> = (tokens.iter().zip(&marks))
            .filter(|m| *m.1)
            .map(|m| *m.0)
            .collect();
        let e = tk.encoder().encode("\u{e9}!<|im_end|>").unwrap();
        assert_eq!(marked, e);
        assert_eq!(marks.iter().filter(|&&m| m).count(), 4);
    }

    #[test]
    fn reads_conversations_from_jsonl() {
        let text = "\n{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}, \
                    {\"role\": \"assistant\", \"content\": \"hello\"}], \"id\": 7}\n\n\
                    {\"messages\": [{\"role\": \"system\", \"content\": \"s\"}, \
                    {\"content\": \"q\", \"role\": \"user\"}, {\"role\": \"assistant\", \"content\": \"a\"}]}\r\n";
        let chats = parse_chats(text.as_bytes()).unwrap();
        assert_eq!(chats.len(), 2);
        assert_eq!((chats[0].line, chats[1].line), (2, 4));
        assert_eq!(
            chats[1].messages[1],
            Message {
                role: Role::User,
                content: "q".into()
            }
        );
        let bad = |line: &str| parse_chats(format!("\n{line}\n").as_bytes()).unwrap_err();
        let ok = r#"{"role": "assistant", "content": "a"}"#;
        assert_eq!(
            bad("{\"messages\": [}"),
            ":2: bad JSON at byte 14: expected a value"
        );
        assert_eq!(
            bad("[1]"),
            ":2: expected an object with `messages`, a list of messages"
        );
        assert_eq!(
            bad(&format!(r#"{{"messages": [{ok}, "hi"]}}"#)),
            ":2: message 2: not an object with a role and content"
        );
        assert_eq!(
            bad(&format!(
                r#"{{"messages": [{ok}, {{"role": "tool", "content": "x"}}]}}"#
            )),
            format!(":2: message 2: the role \"tool\" is not supported, {NO_TOOLS}")
        );
        assert_eq!(
            bad(&format!(
                r#"{{"messages": [{ok}, {{"role": "critic", "content": "x"}}]}}"#
            )),
            ":2: message 2: the role \"critic\" is not system, user or assistant"
        );
        assert_eq!(
            bad(r#"{"messages": [{"role": "assistant", "content": "", "tool_calls": []}]}"#),
            format!(":2: message 1: `tool_calls` is not supported, {NO_TOOLS}")
        );
        assert_eq!(
            bad(&format!(r#"{{"messages": [{ok}], "tools": []}}"#)),
            format!(":2: `tools` is not supported, {NO_TOOLS}")
        );
        assert_eq!(
            bad(r#"{"messages": [{"role": "assistant", "content": "a", "name": "x"}]}"#),
            ":2: message 1: `name` is not supported, a message has only `role` and `content`"
        );
        assert_eq!(
            bad(r#"{"messages": [{"role": "assistant", "content": null}]}"#),
            ":2: message 1: no `content` string"
        );
        assert_eq!(
            bad(r#"{"messages": [{"content": "a"}]}"#),
            ":2: message 1: no `role` string"
        );
        assert_eq!(
            bad(r#"{"messages": [{"role": "user", "content": "a"}]}"#),
            ":2: no assistant message to train on"
        );
        assert_eq!(parse_chats(b"\n \n").unwrap_err(), ": no conversations");
    }

    /// A row is one conversation: its targets are the next tokens, its
    /// mask counts the reply, and padding and the first token never count.
    #[test]
    fn batches_mask_all_but_the_replies() {
        let tk = tokenizer(false, &[]);
        let t = Template::ChatMl { system: None };
        let chat = |reply: &str| Conversation {
            line: 1,
            messages: vec![
                Message {
                    role: Role::User,
                    content: "q".into(),
                },
                Message {
                    role: Role::Assistant,
                    content: reply.into(),
                },
            ],
        };
        // `<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n` is 20
        // tokens, then the reply, `<|im_end|>` and `\n`.
        let mut c = Chats::new("c.jsonl".into(), vec![chat("ab"), chat("abcdef")]);
        c.tokenize(&tk, &t, 24, 300).unwrap();
        assert_eq!(c.cut, [1]);
        assert_eq!(c.counts(), (24 + 25, 3 + 5));
        let b = c.batch(&[0], 24);
        let end = tk.added("<|im_end|>").unwrap() as f64;
        let [a, bb, nl] = b"ab\n".map(|c| c as f64);
        assert_eq!(&b.idx[19..], [nl, a, bb, end, nl]);
        assert_eq!(&b.tgt[19..], [a, bb, end, nl, end]);
        let ones = |b: Batch| {
            let m = b.mask.unwrap();
            (0..m.len()).filter(|&i| m[i] == 1.0).collect::<Vec<_>>()
        };
        assert_eq!(ones(b), [19, 20, 21]);
        assert_eq!(ones(c.batch(&[1], 24)), [19, 20, 21, 22, 23]);
        assert_eq!(ones(c.batch(&[1, 0], 24)), [19, 20, 21, 22, 23, 43, 44, 45]);

        let mut c = Chats::new("c.jsonl".into(), vec![chat("ab"), chat("abcdef")]);
        c.tokenize(&tk, &t, 19, 300).unwrap_err();
        assert_eq!(c.tokenize(&tk, &t, 20, 300), Ok(()));
        assert_eq!((c.len(), &c.dropped[..]), (2, &[][..]));
        assert_eq!(
            c.tokenize(&tk, &t, 24, 200),
            Err("c.jsonl:1: token 257, but the loss has 200 classes".into())
        );
    }

    /// Qwen3 trains on a reply after the empty think block and on a think
    /// block with reasoning. A dialog feeds a reply again without its think
    /// block once the user answers, so the model reads what transformers
    /// writes.
    #[test]
    fn qwen3_leaves_the_think_block_out_of_past_replies() {
        let tk = tokenizer(false, &[]);
        let template = Template::Qwen3;
        let message = |role, s: &str| Message {
            role,
            content: s.into(),
        };
        let targets = |m: &[Message]| -> Vec<String> {
            let pieces = template.render(m, false);
            pieces.into_iter().filter(|p| p.1).map(|p| p.0).collect()
        };
        let q = message(Role::User, "q");
        let a = message(Role::Assistant, "<think>why</think>\n\nhi");
        assert_eq!(
            targets(&[q.clone(), a.clone()]),
            ["<think>\nwhy\n</think>\n\nhi<|im_end|>"]
        );
        let plain = message(Role::Assistant, "hi");
        assert_eq!(targets(&[q.clone(), plain]), ["hi<|im_end|>"]);
        assert_eq!(targets(&[q.clone(), a, q.clone()]), ["hi<|im_end|>"]);

        let end = tk.added("<|im_end|>").unwrap();
        let prompt = tk.encoder().encode(template.reply()).unwrap();
        let mut d =
            Dialog::new(&tk, &template, Some("s".into()), 4096, tk.len(), 0.0, 0, 16).unwrap();
        let mut messages = vec![message(Role::System, "s")];
        // The tokens the model has read, by position.
        let mut read: Vec<u32> = Vec::new();
        for (say, reply) in [("a", "hi"), ("b", ""), ("c", "ok")] {
            let script = tk.encoder().encode(reply).unwrap();
            let mut logits = |f: crate::Feed| {
                let crate::Feed::Next(k, pos) = f else {
                    panic!("a prefill of the whole conversation")
                };
                assert!(pos <= read.len());
                read.truncate(pos);
                read.push(k);
                // The reply so far follows the last start of a reply.
                let next = (prompt.len()..=read.len())
                    .rfind(|&i| read[i - prompt.len()..i] == prompt[..])
                    .and_then(|at| script.get(read.len() - at).copied());
                let mut row = vec![0.0; tk.len()];
                row[next.unwrap_or(end) as usize] = 1.0;
                Ok(row)
            };
            let r = d.say(say, &mut logits, true, &mut |_| {}).unwrap();
            assert_eq!((r.text.as_str(), r.end), (reply, End::Stop));
            messages.push(message(Role::User, say));
            let want = template.tokens(&tk, &messages, true).unwrap().0;
            assert_eq!(read, [want, script].concat(), "{say}");
            messages.push(message(Role::Assistant, reply));
        }
    }

    /// With a KV cache a dialog feeds each position once, in order, also
    /// after an empty reply and after one that stops at `max` tokens. The
    /// model here replies from a script.
    #[test]
    fn a_dialog_feeds_each_position_once() {
        let tk = tokenizer(false, &[]);
        let template = Template::ChatMl { system: None };
        let end = tk.added("<|im_end|>").unwrap();
        let prompt = tk.encoder().encode("<|im_start|>assistant\n").unwrap();
        let script = ["", "hi", "", "abcdef"];
        let mut read: Vec<u32> = Vec::new();
        let mut logits = |f: crate::Feed| {
            let crate::Feed::Next(k, pos) = f else {
                panic!("a prefill of the whole conversation")
            };
            assert_eq!(pos, read.len(), "position {pos} fed again or skipped");
            read.push(k);
            // The reply so far follows the last start of a reply.
            let starts: Vec<usize> = (prompt.len()..=read.len())
                .filter(|&i| read[i - prompt.len()..i] == prompt[..])
                .collect();
            let mut row = vec![0.0; tk.len()];
            let next = match starts.last() {
                Some(&at) => {
                    let reply = tk.encoder().encode(script[starts.len() - 1]).unwrap();
                    reply.get(read.len() - at).copied().unwrap_or(end)
                }
                None => end,
            };
            row[next as usize] = 1.0;
            Ok(row)
        };
        let mut d = Dialog::new(&tk, &template, None, 4096, tk.len(), 0.0, 0, 4).unwrap();
        let mut replies = Vec::new();
        for say in ["a", "b", "c", "d"] {
            let r = d.say(say, &mut logits, true, &mut |_| {}).unwrap();
            replies.push((r.text, r.end));
        }
        let want = [
            ("", End::Stop),
            ("hi", End::Stop),
            ("", End::Stop),
            ("abcd", End::Length),
        ];
        assert_eq!(replies, want.map(|(t, e)| (t.to_string(), e)));
    }
}
