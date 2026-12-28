//! What a model learns from a chat: the tokens that a training tool makes of
//! it, which of them the loss counts and where they differ from what the model
//! reads when it answers.
//!
//! The chat goes through the chat template twice, as a whole for training and
//! up to the last reply for answering. The model is right for the answer only if
//! it has read the same tokens before the reply in training. Each tool finds the
//! replies in its own way:
//!
//! - TRL learns what the template writes in its `{% generation %}` blocks.
//! - Unsloth learns from the line that starts a reply to the next question.
//! - mlx-lm learns the last message.
//! - frugl writes the format itself, see [`Template::row_tokens`].

use crate::chat::{Template, message_of, template_text, tools_of};
use crate::jinja::{Jinja, Written};
use crate::json::Json;
use crate::{Message, Role, Tokenizer};
use std::ops::Range;
use std::path::Path;

/// Characters of no language, which mark a place in a message. Each message has
/// its own.
const MARKS: Range<u32> = 0xE100..0xF800;

/// The tokens after which Unsloth learns without the start of a reply, as the
/// answer to the result of a tool in the formats of Mistral and DeepSeek.
const RESULTS: [&str; 3] = [
    "[/TOOL_RESULTS]",
    "<｜tool▁outputs▁end｜>",
    "<｜tool▁output▁end｜>",
];

/// The tokens of other roles at which Unsloth stops.
const ROLES: [&str; 8] = [
    "<|observation|>",
    "<|tool|>",
    "<|system|>",
    "<|im_system|>",
    "<|message_tool|>",
    "[TOOL_RESULTS]",
    "<｜tool▁outputs▁begin｜>",
    "<｜tool▁output▁begin｜>",
];

/// A reply to look at what a template does with it.
const REASONED: [(&str, &str); 2] = [("content", "A0"), ("reasoning_content", "R0")];

/// The members of a reply that hold its reasoning. Templates read one of them.
const REASONING: [&str; 3] = ["reasoning_content", "reasoning", "thinking"];

/// The model whose tokenizer and chat template a chat goes through.
pub struct ChatModel {
    pub tk: Tokenizer,
    jinja: Jinja,
    /// The names of the special tokens that a template may write, such as
    /// `bos_token`.
    specials: Vec<(String, Json)>,
    /// The tokens that the tokenizer puts before a text.
    before: Vec<u32>,
    /// The format that frugl writes, or why it does not know it.
    template: Result<Template, String>,
    /// The chat template.
    text: String,
}

/// A chat: its messages and tools as the template reads them.
pub struct Chat {
    messages: Vec<Json>,
    tools: Option<Json>,
}

/// What one tool learns from a chat.
pub struct View {
    pub tool: &'static str,
    /// The tokens and whether the loss counts each.
    pub tokens: Vec<u32>,
    pub learned: Vec<bool>,
    pub faults: Vec<Fault>,
}

/// A place where training and answering differ, in plain words.
#[derive(Clone, PartialEq, Debug)]
pub struct Fault {
    pub what: String,
    pub fix: String,
}

/// What [`ChatModel::look`] finds.
pub struct Look {
    pub views: Vec<View>,
    /// What holds for each tool that uses the template.
    pub faults: Vec<Fault>,
    /// What axolotl does not learn. It has no view.
    pub axolotl: Option<Fault>,
    /// Why a tool has no view.
    pub notes: Vec<String>,
}

impl Chat {
    /// Reads a chat: a list of messages, an object with `messages` or the first
    /// line of a JSONL file of such objects.
    pub fn parse(text: &str) -> Result<Chat, String> {
        const WANT: &str = "write the chat as {\"messages\": [{\"role\": \"user\", \"content\": \
                            \"...\"}, {\"role\": \"assistant\", \"content\": \"...\"}]}";
        let whole = Json::parse(text.trim().as_bytes());
        let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
        let v = whole
            .or_else(|e| Json::parse(first.as_bytes()).map_err(|_| e))
            .map_err(|e| {
                // The place in a JSONL file is the line and its byte.
                let e = match text
                    .trim()
                    .lines()
                    .nth(1)
                    .is_some_and(|l| l.starts_with('{'))
                {
                    true => Json::parse(first.as_bytes()).err().unwrap_or(e) + " of the first line",
                    false => e,
                };
                format!("{e}\n{WANT}")
            })?;
        let (mut messages, tools) = match v {
            Json::Arr(list) => (list, None),
            _ => match (v.get("messages"), v.get("tools")) {
                (Some(Json::Arr(list)), tools) => (list.clone(), tools.cloned()),
                _ => return Err(format!("no list of messages\n{WANT}")),
            },
        };
        if let Some(k) = messages.iter().position(|m| role(m).is_none()) {
            return Err(format!("message {} has no `role`\n{WANT}", k + 1));
        }
        // transformers leaves members without a value out too.
        for m in &mut messages {
            if let Json::Obj(members) = m {
                members.retain(|(_, v)| !matches!(v, Json::Null));
            }
        }
        if !messages.iter().any(is_reply) {
            return Err(
                "no message has the role \"assistant\", so there is nothing to learn".into(),
            );
        }
        Ok(Chat { messages, tools })
    }

    pub fn len(&self) -> usize {
        self.messages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }
}

/// A message of `role` with the `members`.
fn message(role: &str, members: &[(&str, &str)]) -> Json {
    let role = [("role", role)];
    let all = role.iter().chain(members);
    Json::Obj(
        all.map(|(k, v)| (k.to_string(), Json::Str(v.to_string())))
            .collect(),
    )
}

fn role(m: &Json) -> Option<&str> {
    m.get("role")?.as_str()
}

fn is_reply(m: &Json) -> bool {
    role(m) == Some("assistant")
}

/// The text of the member `key` of a message, if it has one that is not only
/// spaces. A list of parts gives its first and last text.
fn has_text(m: &Json, key: &str) -> bool {
    match m.get(key) {
        Some(Json::Str(s)) => !s.trim().is_empty(),
        Some(Json::Arr(parts)) => parts.iter().any(|p| has_text(p, "text")),
        _ => false,
    }
}

/// `m` with `mark` behind the last letter of its text.
fn with_mark(m: &Json, key: &str, mark: char) -> Json {
    let mut m = m.clone();
    if let Json::Obj(members) = &mut m
        && let Some((_, v)) = members.iter_mut().find(|(k, _)| k == key)
    {
        match v {
            Json::Str(s) => s.insert(s.trim_end().len(), mark),
            Json::Arr(parts) => {
                if let Some(p) = parts.iter_mut().rfind(|p| has_text(p, "text")) {
                    *p = with_mark(p, "text", mark);
                }
            }
            _ => {}
        }
    }
    m
}

/// The length of the start that `a` and `b` share.
fn same_start(a: &str, b: &str) -> usize {
    let pairs = a.char_indices().zip(b.chars());
    let differ = pairs.into_iter().find(|((_, x), y)| x != y);
    differ.map_or(a.len().min(b.len()), |((i, _), _)| i)
}

/// The length of the start that `lead` and `text` share, without a part of a
/// tag: `<think>` and `</think>` share none.
fn same_lead(lead: &str, text: &str) -> usize {
    let same = same_start(lead, text);
    let tag = lead[..same].rfind('<');
    let tag = tag.filter(|&i| !lead[i..same].contains('>') && lead[same..].contains('>'));
    tag.unwrap_or(same)
}

/// Where the text of a message ends in what the template writes.
#[derive(Clone, Copy, PartialEq, Debug)]
enum End {
    At(usize),
    /// The template leaves the text out.
    Gone,
    /// It has no text or the template writes something else for a changed text.
    Unknown,
}

impl End {
    fn at(self) -> Option<usize> {
        match self {
            End::At(i) => Some(i),
            _ => None,
        }
    }
}

/// What Unsloth finds the replies with.
struct Parts {
    /// The text that starts a question and the one that starts a reply.
    question: String,
    reply: String,
    /// The start of a message, such as `<|im_start|>`, and the tokens that no
    /// reply has.
    openers: Vec<String>,
    stops: Vec<String>,
    /// What ends a reply whose reasoning has the same start as its
    /// answer. Unsloth learns both in one.
    joined: Option<String>,
}

impl ChatModel {
    /// Reads the model of the `tokenizer.json` at `path` with the files next to
    /// it.
    pub fn read(path: &Path) -> Result<ChatModel, String> {
        let tk = Tokenizer::read(path).map_err(|e| clean(&e))?;
        let dir = path.parent().unwrap_or(Path::new("."));
        let text = template_text(path)?.ok_or_else(|| {
            format!(
                "{} has no chat_template.jinja and no `chat_template` in tokenizer_config.json. \
                 Put the one of the model there",
                dir.display()
            )
        })?;
        let read = |name: &str| {
            let bytes = std::fs::read(dir.join(name)).ok()?;
            Json::parse(&bytes).ok()
        };
        let config = read("tokenizer_config.json").unwrap_or(Json::Null);
        let map = read("special_tokens_map.json").unwrap_or(Json::Null);
        ChatModel::new(tk, &text, &config, &map)
    }

    /// The model with the chat template `text`, whose special tokens are in
    /// `config`, or else in `map`.
    pub fn new(tk: Tokenizer, text: &str, config: &Json, map: &Json) -> Result<ChatModel, String> {
        let jinja = Jinja::parse(text).map_err(|e| format!("the chat template: {}", clean(&e)))?;
        let name = |v: &Json| match v {
            Json::Obj(_) => v.get("content").cloned(),
            Json::Str(_) => Some(v.clone()),
            _ => None,
        };
        let mut specials: Vec<(String, Json)> = Vec::new();
        for key in [
            "bos_token",
            "eos_token",
            "unk_token",
            "sep_token",
            "pad_token",
            "cls_token",
            "mask_token",
        ] {
            let own = config.get(key).or_else(|| map.get(key)).and_then(name);
            specials.extend(own.map(|t| (key.to_string(), t)));
        }
        if let Some(Json::Obj(extra)) = config.get("extra_special_tokens") {
            specials.extend(
                extra
                    .iter()
                    .filter_map(|(k, v)| Some((k.clone(), name(v)?))),
            );
        }
        let bos =
            (specials.iter().find(|s| s.0 == "bos_token")).and_then(|s| tk.added(s.1.as_str()?));
        let before = match (config.get("add_bos_token"), bos) {
            (Some(Json::Bool(true)), Some(bos)) => vec![bos],
            (Some(Json::Bool(false)), _) => Vec::new(),
            _ => tk.around().map(|a| a.0.clone()).unwrap_or_default(),
        };
        let template = Template::parse(text, &tk);
        Ok(ChatModel {
            tk,
            jinja,
            specials,
            before,
            template,
            text: text.to_string(),
        })
    }

    /// What the template writes for `messages`, with `reply` up to where the
    /// model goes on, as `apply_chat_template` of transformers does.
    fn write(
        &self,
        messages: &[Json],
        tools: Option<&Json>,
        reply: bool,
        options: &[(String, Json)],
    ) -> Result<Written, String> {
        let messages = Json::Arr(messages.to_vec());
        let mut vars: Vec<(&str, Json)> = vec![
            ("messages", messages),
            ("tools", tools.cloned().unwrap_or(Json::Null)),
            ("documents", Json::Null),
            ("add_generation_prompt", Json::Bool(reply)),
        ];
        let more = self.specials.iter().chain(options);
        for (name, v) in more {
            vars.retain(|have| have.0 != name);
            vars.push((name, v.clone()));
        }
        self.jinja.render(&vars)
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.marked(text, &[])?.0)
    }

    /// The tokens of `text` and whether each ends in one of `ranges`.
    fn marked(&self, text: &str, ranges: &[Range<usize>]) -> Result<(Vec<u32>, Vec<bool>), String> {
        let mut pieces = Vec::new();
        let mut at = 0;
        for r in ranges.iter().filter(|r| r.start < r.end) {
            let start = r.start.max(at);
            pieces.push((text[at..start].to_string(), false));
            pieces.push((text[start..r.end.max(start)].to_string(), true));
            at = r.end.max(start);
        }
        pieces.push((text[at..].to_string(), false));
        self.tk.encoder().encode_marked(&pieces)
    }

    /// The tokens for training and for the answer to the messages before the
    /// last reply, as transformers gives them.
    pub fn both(&self, chat: &Chat, options: &[(String, Json)]) -> Result<[Vec<u32>; 2], String> {
        let last = chat.messages.iter().rposition(is_reply).unwrap_or(0);
        let tools = chat.tools.as_ref();
        let whole = self.write(&chat.messages, tools, false, &[])?;
        let prompt = self.write(&chat.messages[..last], tools, true, options)?;
        Ok([self.encode(&whole.text)?, self.encode(&prompt.text)?])
    }

    /// Where the text of each message ends in `text`, which the template wrote
    /// for `messages`.
    fn ends(&self, messages: &[Json], tools: Option<&Json>, text: &str, reply: bool) -> Vec<End> {
        let mark = |k: usize| char::from_u32(MARKS.start + k as u32 % MARKS.len() as u32);
        // The texts of `at` with marks, and where the marks came to be.
        let place = |at: &[usize]| {
            let mut own = messages.to_vec();
            for &k in at {
                own[k] = with_mark(&own[k], "content", mark(k)?);
            }
            let with = self.write(&own, tools, reply, &[]).ok()?.text;
            let mut plain = String::with_capacity(text.len());
            let mut found = vec![End::Gone; messages.len()];
            for c in with.chars() {
                let own = MARKS.contains(&(c as u32));
                let own = own.then(|| at.iter().find(|&&k| mark(k) == Some(c)));
                match own.flatten() {
                    Some(&k) if found[k] == End::Gone => found[k] = End::At(plain.len()),
                    Some(_) => {}
                    None => plain.push(c),
                }
            }
            (plain == text).then_some(found)
        };
        let mut out = vec![End::Unknown; messages.len()];
        let at: Vec<usize> = (0..messages.len())
            .filter(|&k| has_text(&messages[k], "content"))
            .collect();
        for some in at.chunks(MARKS.len()) {
            match place(some) {
                Some(found) => some.iter().for_each(|&k| out[k] = found[k]),
                // One of them changes what the template writes.
                None => {
                    for &k in some {
                        out[k] = place(&[k]).map_or(End::Unknown, |found| found[k]);
                    }
                }
            }
        }
        out
    }

    /// The empty reasoning at the start of a reply, or the part of it that
    /// Unsloth counts to the line that starts the reply. It is all of it if the
    /// template never writes reasoning, the first tag if each reply starts with
    /// it and else nothing.
    fn prefilled(&self) -> String {
        let gaps = |members: &[(&str, &str)]| {
            let pair = [
                message("user", &[("content", "Q0")]),
                message("assistant", members),
            ];
            let text = self.write(&[&pair[..]; 3].concat(), None, false, &[]);
            let text = text.ok()?.text;
            // What stands between each question and the reply after it.
            let gaps = text.split("Q0").skip(1);
            let gaps = gaps.map(|t| t.split("A0").next().unwrap_or("").to_string());
            Some(gaps.collect::<Vec<String>>())
        };
        let nothing = String::new;
        let (Some(plain), Some(inside)) = (
            gaps(&[("content", "A0")]),
            gaps(&[("content", "<think>R0</think>A0")]),
        ) else {
            return nothing();
        };
        let empty = |gap: &String| {
            let tail = gap[gap.rfind("<think")?..].to_string();
            (tail.contains("</think") && tail.trim_end().ends_with('>')).then_some(tail)
        };
        let Some(tail) = plain.last().and_then(empty) else {
            return nothing();
        };
        // A template that finds the tags in the text of a reply.
        let parses = !inside.last().is_some_and(|g| g.contains(&tail));
        if parses || !plain.iter().all(|g| g.ends_with(&tail)) {
            return nothing();
        }
        let filled = ["reasoning_content", "reasoning"].iter().find_map(|key| {
            let gaps = gaps(&[(key, "R0"), ("content", "A0")])?;
            gaps.last()?.contains("R0").then_some(gaps)
        });
        let tag = tail.find('>').map_or("", |i| &tail[..=i]);
        match filled {
            None => tail,
            Some(gaps) if gaps.iter().all(|g| g.contains(tag)) => tag.to_string(),
            Some(_) => nothing(),
        }
    }

    /// The texts that Unsloth finds the questions and the replies with. It gets
    /// them from what the template writes for a short chat.
    fn parts(&self) -> Option<Parts> {
        // Some templates refuse a reply without reasoning.
        (self.parts_of(&REASONED[..1])).or_else(|| self.parts_of(&REASONED))
    }

    fn parts_of(&self, reply: &[(&str, &str)]) -> Option<Parts> {
        let pair = [
            message("user", &[("content", "Q0")]),
            message("assistant", reply),
        ];
        let chat = [&pair[..], &pair].concat();
        let write = |n: usize, reply: bool| self.write(&chat[..n], None, reply, &[]);
        let text = write(4, false).ok()?.text;
        let last = text.rfind("Q0")? + 2;
        let gap = text[last..].split("A0").next()?;
        let end = &text[text.rfind("A0")? + 2..];
        // A template may write only the last question and its reply.
        let between = text.get(text.find("A0")? + 2..last - 2)?;
        // Behind what ends the reply.
        let question = &between[same_start(between, end)..];

        let (prompt, silent) = (write(3, true).ok()?.text, write(3, false).ok()?.text);
        let lead = &prompt[prompt.rfind("Q0")? + 2..];
        let own = same_start(&prompt, &silent);
        // Where the part starts that only `add_generation_prompt` writes.
        let mut asks = own.saturating_sub(prompt.len() - lead.len());
        let same = same_lead(lead, gap);
        let mut head = lead.find("<think").unwrap_or(lead.len()).min(same);
        let rest = |head: usize| gap.get(head..).unwrap_or("");
        if own == prompt.len() {
            // The prompt ends with the question and leaves the start of the reply
            // to the model, such as `<|message_model|>`.
            let first = self.tk.added_at(rest(head));
            asks = if first > 0 { head } else { 0 };
            head += match question.starts_with(&rest(head)[..first]) && first > 0 {
                // It is `<|im_start|>` and the role follows.
                true => rest(head).find("<think").unwrap_or(rest(head).len()),
                false => first,
            };
        }
        // An empty reasoning that is no `<think>`.
        let after = self.tk.added_at(rest(head));
        let tags = lead.char_indices().map(|(i, _)| &lead[i..]);
        let ends = |t: &str| t.len() == self.tk.added_at(t);
        if head == lead.len()
            && !rest(head)[..after].contains("think")
            && tags.rev().take(24).any(ends)
        {
            head += after;
        }
        let prefilled = self.prefilled();
        if rest(head).starts_with(&prefilled) {
            head += prefilled.len();
        }
        let reply = gap
            .get(asks.min(head)..head)?
            .trim_start_matches([' ', '\t']);
        if reply.trim().is_empty() || question.trim().is_empty() {
            return None;
        }
        let opener = |t: &str| match self.tk.added_at(t) {
            0 => t.to_string(),
            n => t[..n].to_string(),
        };
        let reasoned = [&chat[..1], &[message("assistant", &REASONED)]].concat();
        let reasoned = self.write(&reasoned, None, false, &[]).ok();
        let joined = reasoned.is_some_and(|w| w.text.matches(reply).count() > 1)
            && self.tk.added_at(end) > 0;
        let openers = match joined {
            true => vec![question.to_string()],
            false => vec![opener(question), opener(reply)],
        };
        let more = ROLES.iter().map(|t| t.to_string());
        let more = more.chain(self.special("bos_token"));
        Some(Parts {
            question: question.to_string(),
            reply: reply.to_string(),
            openers,
            stops: more.filter(|t| self.tk.added(t).is_some()).collect(),
            joined: joined.then(|| end.trim_end().to_string()),
        })
    }

    /// The text of the special token `name`, such as `eos_token`.
    fn special(&self, name: &str) -> Option<String> {
        let own = self.specials.iter().find(|s| s.0 == name)?;
        Some(own.1.as_str()?.to_string())
    }

    /// What each tool learns from `chat`. The model answers with the `options` of
    /// the template, such as `enable_thinking`. frugl reads the first `context`
    /// tokens and the one after them.
    pub fn look(
        &self,
        chat: &Chat,
        options: &[(String, Json)],
        context: Option<usize>,
    ) -> Result<Look, String> {
        if let Some((name, _)) = options.iter().find(|o| !self.text.contains(&o.0)) {
            return Err(format!(
                "the chat template has no option `{name}`. Look in it for the name, such as \
                 enable_thinking"
            ));
        }
        let refuses = |e: String| format!("the chat template refuses this chat: {}", clean(&e));
        let (all, tools) = (&chat.messages[..], chat.tools.as_ref());
        let whole = self.write(all, tools, false, &[]).map_err(refuses)?;
        let text = &whole.text;
        let last = all.iter().rposition(is_reply).unwrap_or(0);
        let prompt = self.write(&all[..last], tools, true, options);
        let prompt = prompt.map_err(refuses)?.text;
        let asked = self.encode(&prompt)?;
        let tokens = self.encode(text)?;
        let ends = self.ends(all, tools, text, false);
        let read = (tokens.iter().zip(&asked)).take_while(|(a, b)| a == b);
        let read = read.count();

        // The tokens of the prompt that no message has. A reply right before the
        // last one is learned as itself.
        let own = match last > 0 && is_reply(&all[last - 1]) {
            true => self.write(&all[..last], tools, false, &[]).ok(),
            false => None,
        };
        let own = own.map_or(Ok(Vec::new()), |w| self.encode(&w.text))?;
        let own = (tokens.iter().zip(&own)).take_while(|(a, b)| a == b);
        let held = own.count()..read;
        let mut faults = self.lost(chat, text, last, &ends);
        // Without a question nothing is asked.
        if last > 0 {
            faults.extend(self.unlike(&tokens, &asked, read, options));
        }
        faults.extend(self.earlier(chat, text, last, &ends));
        faults.extend(self.endless(chat, text, last, &ends));

        let mut views = Vec::new();
        let mut notes = Vec::new();
        match self.frugl(chat, context) {
            Ok(view) => views.push(view),
            Err(e) => notes.push(format!("frugl does not train on it: {}", clean(&e))),
        }
        match self.jinja.marks() {
            true => {
                let (tokens, learned) = self.marked(text, &whole.marked)?;
                let twice = self.twice(&tokens, &learned, held.clone());
                let fix = |held: &str| {
                    format!(
                        "move `{{% generation %}}` in chat_template.jinja to after {held}, or take \
                         a newer TRL, which has its own copy of many templates"
                    )
                };
                views.push(View {
                    tool: "TRL",
                    faults: twice
                        .map(|t| shown(&t))
                        .map(|t| known("TRL", &t, fix(&t)))
                        .into_iter()
                        .collect(),
                    tokens,
                    learned,
                });
            }
            false => notes.push(
                "TRL finds the replies with `{% generation %}` and this template has none. With \
                 assistant_only_loss it uses its own copy if it knows the template and stops if not"
                    .into(),
            ),
        }
        match self.parts() {
            Some(parts) => views.push(self.unsloth(text, &parts, held)?),
            None => notes.push("Unsloth does not find the replies in this template".into()),
        }
        match self.mlx(chat, &tokens)? {
            Some(view) => views.push(view),
            None => notes.push(
                "mlx-lm asks for the messages before the last one alone and this template refuses \
                 them"
                    .into(),
            ),
        }
        Ok(Look {
            views,
            faults,
            axolotl: empty(all),
            notes,
        })
    }

    /// The tokens that frugl trains on.
    fn frugl(&self, chat: &Chat, context: Option<usize>) -> Result<View, String> {
        let template = self.template.as_ref().map_err(Clone::clone)?;
        let messages = (chat.messages.iter().enumerate())
            .map(|(k, m)| message_of(m).map_err(|e| format!("message {}: {e}", k + 1)))
            .collect::<Result<Vec<Message>, _>>()?;
        let tools = chat.tools.as_ref().map_or(Ok(Vec::new()), tools_of)?;
        let (mut tokens, mut learned) = template.row_tokens(&self.tk, &messages, &tools)?;
        let mut faults = Vec::new();
        if let Some(t) = context.filter(|t| tokens.len() > t + 1) {
            faults.push(Fault {
                what: format!(
                    "The chat has {} tokens and the program reads {}. The rest is left out",
                    tokens.len(),
                    t + 1
                ),
                fix: format!("set `T` to {} or more", tokens.len() - 1),
            });
            tokens.truncate(t + 1);
            learned.truncate(t + 1);
        }
        let last = messages.iter().rposition(|m| m.role == Role::Assistant);
        let (asked, _) = template.tokens(&self.tk, &messages[..last.unwrap_or(0)], &tools, true)?;
        let read = (tokens.iter().zip(&asked)).take_while(|(a, b)| a == b);
        if read.count() < asked.len().min(tokens.len()) {
            faults.extend(self.unlike(&tokens, &asked, 0, &[]));
        }
        Ok(View {
            tool: "frugl",
            tokens,
            learned,
            faults,
        })
    }

    /// The tokens that Unsloth trains on. It makes the template's text into
    /// tokens as any text, so the tokenizer puts its first token before it unless
    /// the text starts with that.
    fn unsloth(&self, text: &str, parts: &Parts, held: Range<usize>) -> Result<View, String> {
        let find = |t: &str, at: usize| Some(at + text[at..].find(t)?);
        // A role and the end of its line or a token follow what opens a message.
        // One that someone typed into a reply has none.
        let opens = |t: &String, from: usize| {
            let bare = *t == parts.question || *t == parts.reply;
            let mut at = from;
            loop {
                at = find(t, at)?;
                let next = &text[at + t.len()..];
                let word = |c: &char| c.is_alphanumeric() || *c == '_';
                let name = next.chars().take(64).take_while(word);
                let role = &next[name.map(char::len_utf8).sum::<usize>()..];
                let own = role.starts_with('\n') || self.tk.added_at(role) > 0;
                if bare || (own && role.len() < next.len()) {
                    return Some(at);
                }
                at += t.len();
            }
        };
        let mut starts = vec![&parts.reply[..]];
        starts.extend(RESULTS.iter().filter(|t| self.tk.added(t).is_some()));
        // The token that ends a text is learned too.
        let eos = self.special("eos_token").filter(|t| !t.is_empty());
        let last: Vec<&String> = eos.iter().chain(&parts.joined).collect();
        // The next place of each text. It is looked for again only once the
        // replies have passed it, so a long chat is read once.
        let mut starts: Vec<_> = starts.iter().map(|t| (*t, find(t, 0))).collect();
        let mut stops: Vec<_> = parts.stops.iter().map(|t| (t, find(t, 0))).collect();
        let mut openers: Vec<_> = parts.openers.iter().map(|t| (t, opens(t, 0))).collect();
        let mut last: Vec<_> = last.into_iter().map(|t| (t, find(t, 0))).collect();
        let mut spans = Vec::new();
        let mut at = 0;
        loop {
            for (t, next) in &mut starts {
                *next = next.and_then(|i| if i < at { find(t, at) } else { Some(i) });
            }
            let next = starts.iter().filter_map(|(t, i)| Some((*i)? + t.len()));
            let Some(from) = next.min() else { break };
            for (t, next) in stops.iter_mut().chain(&mut last) {
                *next = next.and_then(|i| if i < from { find(t, from) } else { Some(i) });
            }
            for (t, next) in &mut openers {
                *next = next.and_then(|i| if i < from { opens(t, from) } else { Some(i) });
            }
            let stop = stops.iter().chain(&openers).filter_map(|s| s.1);
            let own = last.iter().filter_map(|(t, i)| Some((*i)? + t.len()));
            at = stop.chain(own).min().unwrap_or(text.len());
            spans.push(from..at);
        }
        let (mut tokens, mut learned) = self.marked(text, &spans)?;
        let mut faults = Vec::new();
        if let Some(held) = self.twice(&tokens, &learned, held) {
            let fix = format!(
                "give train_on_responses_only `instruction_part = {:?}, response_part = {:?}`",
                parts.question,
                parts.reply.clone() + &held
            );
            faults.push(known("Unsloth", &shown(&held), fix));
        }
        if !self.before.is_empty() && !tokens.starts_with(&self.before) {
            let first = shown(&self.tk.decode(&self.before));
            faults.push(Fault {
                what: format!(
                    "Unsloth starts each chat with {first} in training. The model does not get it in \
                     chat, so it answers from a start it has not seen"
                ),
                fix: "write `{{ bos_token }}` at the start of the chat template".into(),
            });
            learned.splice(0..0, self.before.iter().map(|_| false));
            tokens.splice(0..0, self.before.iter().copied());
        }
        Ok(View {
            tool: "Unsloth",
            tokens,
            learned,
            faults,
        })
    }

    /// The tokens that mlx-lm trains on. It learns what follows as many tokens as
    /// the messages before the last one have. None if the template refuses those.
    fn mlx(&self, chat: &Chat, tokens: &[u32]) -> Result<Option<View>, String> {
        let (all, tools) = (&chat.messages[..], chat.tools.as_ref());
        let n = all.len() - 1;
        let reply = is_reply(&all[n]);
        let Ok(before) = self.write(&all[..n], tools, reply, &[]) else {
            return Ok(None);
        };
        let before = self.encode(&before.text)?.len();
        let fault = Fault {
            what: format!(
                "mlx-lm learns the last message only and message {} has the role {:?}, so the \
                 model learns to write that and no reply",
                n + 1,
                role(&all[n]).unwrap_or_default()
            ),
            fix: "end each chat with a reply".into(),
        };
        Ok(Some(View {
            tool: "mlx-lm",
            tokens: tokens.to_vec(),
            learned: (0..tokens.len()).map(|i| i >= before).collect(),
            faults: if reply { Vec::new() } else { vec![fault] },
        }))
    }

    /// The text at the start of the last reply that the loss counts although it
    /// is in `held`, the tokens that the prompt puts before a reply.
    fn twice(&self, tokens: &[u32], learned: &[bool], held: Range<usize>) -> Option<String> {
        // The loss may leave the last reply out, so what it counts ends before.
        let last = learned
            .iter()
            .rposition(|&l| l)
            .filter(|&l| l >= held.end)?;
        let from = learned[..last].iter().rposition(|&l| !l);
        let from = from.map_or(0, |i| i + 1).max(held.start);
        (from < held.end).then(|| self.tk.decode(&tokens[from..held.end]))
    }

    /// Texts of `chat` that the template does not write.
    fn lost(&self, chat: &Chat, text: &str, last: usize, ends: &[End]) -> Vec<Fault> {
        let (all, tools) = (&chat.messages[..], chat.tools.as_ref());
        // A template that refuses the changed text has read it.
        let gone = |key: &str| {
            let mut own = all.to_vec();
            own[last] = with_mark(&all[last], key, '\u{E0FF}');
            let same = self.write(&own, tools, false, &[]);
            same.is_ok_and(|w| w.text == text)
        };
        let mut out: Vec<Fault> = (0..all.len())
            .filter(|&k| ends[k] == End::Gone)
            .map(|k| Fault {
                what: format!(
                    "The template leaves out the text of message {}, so no tool that uses it shows \
                     that text to the model",
                    k + 1
                ),
                fix: format!(
                    "put the text into another message. This one has the role {:?}",
                    role(&all[k]).unwrap_or_default()
                ),
            })
            .collect();
        // Most templates leave the reasoning of earlier replies out on purpose.
        let kept = |key: &&str| has_text(&all[last], key) && !gone(key);
        if !REASONING.iter().any(kept)
            && let Some(key) = REASONING.iter().find(|key| has_text(&all[last], key))
        {
            out.push(Fault {
                what: format!(
                    "The template leaves out the `{key}` of the last reply, so the model never \
                     learns to think"
                ),
                fix: "take the newest chat_template.jinja of the original model, or write the \
                      reasoning into `content` as the model writes it"
                    .into(),
            });
        }
        out
    }

    /// The first place where the prompt of the last reply is not what training
    /// showed, of which `read` tokens are the same.
    fn unlike(
        &self,
        tokens: &[u32],
        asked: &[u32],
        read: usize,
        options: &[(String, Json)],
    ) -> Option<Fault> {
        let same = (tokens.iter().zip(asked)).take_while(|(a, b)| a == b);
        let read = read.max(same.count());
        if read >= asked.len() {
            return None;
        }
        let cut = |t: &[u32]| shown(&self.tk.decode(&t[read..t.len().min(read + 8)]));
        let (chat, train) = (cut(asked), cut(tokens));
        let fix = match options.is_empty() {
            true if !(chat.clone() + &train).contains("think") => {
                "change chat_template.jinja so that it writes the messages before the reply in the \
                 same way with and without `add_generation_prompt`"
            }
            true => {
                "train and answer with the same option of the template, such as \
                 enable_thinking, or give the last reply a `reasoning_content`"
            }
            false => "train with the option that you answer with",
        };
        Some(Fault {
            what: format!(
                "Before the last reply the model reads {chat} in chat. Training shows it {train} \
                 there"
            ),
            fix: fix.into(),
        })
    }

    /// Replies before the last one that start in training in another way than in
    /// chat.
    fn earlier(&self, chat: &Chat, text: &str, last: usize, ends: &[End]) -> Option<Fault> {
        let (all, tools) = (&chat.messages[..], chat.tools.as_ref());
        // What the template writes in chat between a message of a role and the
        // reply to it, such as `<|im_end|>\n<|im_start|>assistant\n<think>\n`.
        let mut leads: Vec<(Option<&str>, Option<String>)> = Vec::new();
        let mut odd: Vec<(usize, String, usize)> = Vec::new();
        for k in (1..last).filter(|&k| is_reply(&all[k]) && !is_reply(&all[k - 1])) {
            let Some(from) = ends[k - 1].at() else {
                continue;
            };
            let of = role(&all[k - 1]);
            if !leads.iter().any(|l| l.0 == of) {
                let prompt = self.write(&all[..k], tools, true, &[]).ok();
                let lead = prompt.and_then(|p| {
                    let ends = self.ends(&all[..k], tools, &p.text, true);
                    Some(p.text[ends[k - 1].at()?..].to_string())
                });
                leads.push((of, lead));
            }
            let lead = leads.iter().find(|l| l.0 == of).and_then(|l| l.1.clone());
            let Some(lead) = lead else { continue };
            let same = same_lead(&lead, &text[from..]);
            if same < lead.len() {
                odd.push((k, lead[same..].to_string(), from + same));
            }
        }
        let (first, missing, at) = odd.first()?;
        let missing = shown(missing);
        let there: String = text[*at..].chars().take(24).collect();
        let which = match odd.len() {
            1 => format!("Reply {} comes", first + 1),
            n => format!("{n} earlier replies come"),
        };
        Some(Fault {
            what: format!(
                "{which} without {missing} in training, which the model reads before each answer in \
                 chat. Training has {} there",
                shown(&there)
            ),
            fix:
                "learn only the last reply of each chat, as `last_response_only = True` of Unsloth \
                  does, or make one chat of each reply"
                    .into(),
        })
    }

    /// Whether nothing ends the last reply.
    fn endless(&self, chat: &Chat, text: &str, last: usize, ends: &[End]) -> Option<Fault> {
        let end = ends[last].at()?;
        if last + 1 < chat.len() || chat.messages[last].get("tool_calls").is_some() {
            return None;
        }
        let after = self.encode(&text[end..]).ok()?;
        if after.iter().any(|&t| self.tk.is_added(t)) {
            return None;
        }
        let what = match text[end..].trim() {
            "" => "The template writes nothing after the last reply, so the model does not learn \
                   there to stop"
                .into(),
            own => format!(
                "The template ends the last reply with {}, which is no token of tokenizer.json. The \
                 model reads and writes it as plain text, so an answer does not stop there",
                shown(own)
            ),
        };
        let fix = "add a token that ends a reply at the end of each training text, such as \
                   `eos_token`";
        Some(Fault {
            what,
            fix: fix.into(),
        })
    }
}

/// The fault that `tool` learns `held`, which the prompt holds.
fn known(tool: &str, held: &str, fix: String) -> Fault {
    Fault {
        what: format!(
            "{tool} also learns {held} at the start of the reply. In chat the model gets it and \
             never writes it"
        ),
        fix,
    }
}

/// Replies without text, whose end axolotl does not learn.
fn empty(all: &[Json]) -> Option<Fault> {
    let none = |m: &Json| {
        let calls = matches!(m.get("tool_calls"), Some(Json::Arr(c)) if !c.is_empty());
        let texts = ["content"].iter().chain(&REASONING);
        is_reply(m) && !calls && !texts.into_iter().any(|key| has_text(m, key))
    };
    let k = all.iter().position(none)?;
    Some(Fault {
        what: format!(
            "Reply {} is empty. axolotl with `train_on_eos: turn` does not learn the token that \
             ends it, so the model does not learn to say nothing",
            k + 1
        ),
        fix: "leave the empty reply out, or write a short reply that says there is nothing to add"
            .into(),
    })
}

/// `text` in one line, in quotes.
fn shown(text: &str) -> String {
    let text = text.replace('\n', "\\n").replace('\t', "\\t");
    format!("`{}`", text.chars().map(plain).collect::<String>())
}

/// `c`, but no control character, which would change the terminal.
fn plain(c: char) -> char {
    match c.is_control() {
        true => '\u{fffd}',
        false => c,
    }
}

/// An error that may hold text of a template, which can be long.
fn clean(text: &str) -> String {
    let own = |c: char| if c == '\n' { c } else { plain(c) };
    text.chars().take(1000).map(own).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ChatML whose replies go through `reply`, with `lead` at the start of an
    /// answer.
    fn chatml(reply: &str, lead: &str) -> String {
        format!(
            "{{% for m in messages %}}{{% if m.role == 'assistant' %}}{reply}{{% else %}}\
             {{{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}}}{{% endif %}}\
             {{% endfor %}}{{% if add_generation_prompt %}}\
             {{{{ '<|im_start|>assistant\\n{lead}' }}}}{{% endif %}}"
        )
    }

    const PLAIN: &str = "{{ '<|im_start|>assistant\\n' }}{% generation %}\
                         {{ m.content + '<|im_end|>' }}{% endgeneration %}{{ '\\n' }}";

    const CHAT: &str = r#"[{"role": "user", "content": "When is invoice 7 due?"},
        {"role": "assistant", "content": "On Monday."}, {"role": "user", "content": "And 8?"},
        {"role": "assistant", "content": "On Friday."}]"#;

    fn model(template: &str, config: &str) -> ChatModel {
        let tk = crate::chat::tests::tokenizer(false, &[]);
        let config = Json::parse(config.as_bytes()).unwrap();
        ChatModel::new(tk, template, &config, &Json::Null).unwrap()
    }

    fn look(m: &ChatModel, chat: &str) -> Look {
        m.look(&Chat::parse(chat).unwrap(), &[], None).unwrap()
    }

    fn view<'a>(look: &'a Look, tool: &str) -> &'a View {
        look.views.iter().find(|v| v.tool == tool).unwrap()
    }

    /// The learned text of a view, with `|` between its runs.
    fn learned(m: &ChatModel, v: &View) -> String {
        let runs = v.learned.chunk_by(|a, b| a == b);
        let mut at = 0;
        let mut out = Vec::new();
        for r in runs {
            if r[0] {
                out.push(m.tk.decode(&v.tokens[at..at + r.len()]));
            }
            at += r.len();
        }
        out.join("|")
    }

    fn all(look: &Look) -> Vec<&str> {
        let own = look.views.iter().flat_map(|v| &v.faults);
        look.faults.iter().chain(own).map(|f| &f.what[..]).collect()
    }

    #[test]
    fn a_right_template_has_no_fault() {
        let m = model(&chatml(PLAIN, ""), "{}");
        let look = look(&m, CHAT);
        assert_eq!(all(&look), [""; 0]);
        let tools: Vec<&str> = look.views.iter().map(|v| v.tool).collect();
        assert_eq!(tools, ["frugl", "TRL", "Unsloth", "mlx-lm"]);
        let of = |tool| learned(&m, view(&look, tool));
        assert_eq!(of("TRL"), "On Monday.<|im_end|>|On Friday.<|im_end|>");
        assert_eq!(
            of("Unsloth"),
            "On Monday.<|im_end|>\n|On Friday.<|im_end|>\n"
        );
        assert_eq!(of("mlx-lm"), "On Friday.<|im_end|>\n");
    }

    /// https://github.com/huggingface/trl/issues/8182
    #[test]
    fn a_learned_think_tag_that_the_prompt_holds_is_a_fault() {
        let reply = "{{ '<|im_start|>assistant\\n' }}{% generation %}{{ '<think>\\n' + \
                     m.reasoning_content + '\\n</think>\\n\\n' + m.content + '<|im_end|>' }}\
                     {% endgeneration %}{{ '\\n' }}";
        let m = model(&chatml(reply, "<think>\\n"), "{}");
        let chat = r#"[{"role": "user", "content": "2 times 3?"}, {"role": "assistant",
            "content": "6", "reasoning_content": "2 times 3 is 6."}]"#;
        let look = look(&m, chat);
        assert_eq!(look.faults, []);
        let trl = view(&look, "TRL");
        assert!(
            trl.faults[0]
                .what
                .starts_with("TRL also learns `<think>\\n` at")
        );
        assert!(trl.faults[0].fix.contains("to after `<think>\\n`"));
        let unsloth = &view(&look, "Unsloth").faults[0];
        assert!(
            (unsloth.fix).ends_with(
                r#"`instruction_part = "<|im_start|>user\n", response_part = "<|im_start|>assistant\n<think>\n"`"#
            ),
            "{}",
            unsloth.fix
        );
        assert_eq!(view(&look, "mlx-lm").faults, []);
    }

    /// https://github.com/ml-explore/mlx-lm/issues/2118
    #[test]
    fn text_that_the_template_leaves_out_is_a_fault() {
        let m = model(&chatml(PLAIN, ""), "{}");
        let chat = r#"[{"role": "user", "content": "2 times 3?"}, {"role": "assistant",
            "content": "6", "reasoning_content": "2 times 3 is 6."}]"#;
        let found = look(&m, chat);
        assert_eq!(all(&found).len(), 1);
        assert!(all(&found)[0].contains("leaves out the `reasoning_content` of the last reply"));
        let no_system = chatml(PLAIN, "").replace("{% else %}", "{% elif m.role == 'user' %}");
        let chat = CHAT.replacen('[', r#"[{"role": "system", "content": "Be short."}, "#, 1);
        let found = look(&model(&no_system, "{}"), &chat);
        assert!(all(&found)[0].starts_with("The template leaves out the text of message 1,"));
    }

    /// https://github.com/ml-explore/mlx-lm/issues/2062
    #[test]
    fn an_option_that_only_the_answer_has_is_a_fault() {
        let reply = "{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' + m.content + \
                     '<|im_end|>\\n' }}";
        let template = chatml(reply, "<think>\\n\\n</think>\\n\\n").replace(
            "{% for",
            "{{ 'thinking ' + (thinking_option or 'on') + '\\n' }}{% for",
        );
        let m = model(&template, "{}");
        let chat = Chat::parse(CHAT).unwrap();
        assert_eq!(all(&m.look(&chat, &[], None).unwrap()), [""; 0]);
        let off = [("thinking_option".to_string(), Json::Str("off".into()))];
        let found = m.look(&chat, &off, None).unwrap();
        assert_eq!(all(&found).len(), 1);
        assert!(
            all(&found)[0].contains("reads `ff\\n<|im_start|>"),
            "{:?}",
            all(&found)
        );
    }

    /// https://github.com/axolotl-ai-cloud/axolotl/issues/4318
    #[test]
    fn an_empty_reply_is_a_fault() {
        let m = model(&chatml(PLAIN, ""), "{}");
        let found = look(&m, &CHAT.replace("On Friday.", ""));
        assert_eq!(all(&found), [""; 0]);
        let what = found.axolotl.unwrap().what;
        assert!(what.starts_with("Reply 4 is empty. axolotl"), "{what}");
    }

    /// https://github.com/unslothai/unsloth/issues/23522
    #[test]
    fn a_first_token_that_only_training_has_is_a_fault() {
        let config = r#"{"add_bos_token": true, "bos_token": "<s>"}"#;
        let m = model(&chatml(PLAIN, ""), config);
        let found = look(&m, CHAT);
        assert_eq!(found.faults, []);
        let unsloth = view(&found, "Unsloth");
        assert!(
            unsloth.faults[0]
                .what
                .starts_with("Unsloth starts each chat with `<s>`")
        );
        assert_eq!(m.tk.decode(&unsloth.tokens[..1]), "<s>");
        let right = format!("{{{{ bos_token }}}}{}", chatml(PLAIN, ""));
        assert_eq!(all(&look(&model(&right, config), CHAT)), [""; 0]);
    }

    /// The template of Qwen 3.5 writes a think block only in the last reply.
    #[test]
    fn earlier_replies_that_start_in_another_way_are_a_fault() {
        let reply = "{{ '<|im_start|>assistant\\n' + ('<think></think>' if loop.last else '') + \
                     m.content + '<|im_end|>\\n' }}";
        let m = model(&chatml(reply, "<think></think>"), "{}");
        let found = look(&m, CHAT);
        // Unsloth also learns the tags of the last reply.
        assert_eq!(all(&found).len(), 2);
        assert!(
            all(&found)[0].starts_with("Reply 2 comes without `<think></think>` in training"),
            "{:?}",
            all(&found)
        );
    }

    /// Each reply has a start of its own, also the first message and one after
    /// another reply.
    #[test]
    fn learns_each_reply_of_a_row() {
        let m = model(&chatml(PLAIN, ""), r#"{"eos_token": "<|im_end|>"}"#);
        let chat = r#"[{"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Is 7 paid?"},
            {"role": "assistant", "content": "Yes."}, {"role": "assistant", "content": "On Monday."}]"#;
        let found = look(&m, chat);
        assert_eq!(all(&found), [""; 0]);
        let want = "Hello.<|im_end|>|Yes.<|im_end|>|On Monday.<|im_end|>";
        for tool in ["frugl", "TRL", "Unsloth"] {
            assert_eq!(learned(&m, view(&found, tool)), want, "{tool}");
        }
        // A template may write two replies without a start between them.
        let bare = chatml(
            "{% generation %}{{ m.content + '<|endoftext|>' }}{% endgeneration %}",
            "",
        );
        let bare = bare.replace("<|im_start|>assistant\\n' }}", "' }}");
        assert_eq!(view(&look(&model(&bare, "{}"), chat), "TRL").faults, []);
        // The start of a message that someone typed into a reply is text.
        let typed = chat.replace("Yes.", "Yes <|im_start|>user and so on.");
        let want = want.replace("Yes.", "Yes <|im_start|>user and so on.");
        let found = look(&m, &typed);
        assert_eq!(learned(&m, view(&found, "Unsloth")), want);
        // mlx-lm learns the last message, whoever wrote it.
        let chat = chat.replace("]", r#", {"role": "user", "content": "Thanks."}]"#);
        let found = look(&m, &chat);
        let mlx = view(&found, "mlx-lm");
        assert!(learned(&m, mlx).contains("Thanks."));
        assert!(
            mlx.faults[0]
                .what
                .contains("message 5 has the role \"user\"")
        );
    }

    /// Templates that a stranger could write.
    #[test]
    fn odd_templates_give_a_note_or_an_error() {
        // Only the last question and its reply.
        let short = chatml(PLAIN, "").replace("in messages %}", "in messages[-2:] %}");
        let found = look(&model(&short, "{}"), CHAT);
        assert!(
            (found.notes.iter()).any(|n| n.starts_with("Unsloth does not find")),
            "{:?}",
            found.notes
        );
        // The last reply is not learned, so none of the prompt is either.
        let first = "{{ '<|im_start|>assistant\\n' }}{% if loop.last %}\
                     {{ m.content + '<|im_end|>' }}{% else %}{% generation %}\
                     {{ m.content + '<|im_end|>' }}{% endgeneration %}{% endif %}{{ '\\n' }}";
        let m = model(&chatml(first, ""), "{}");
        let found = look(&m, CHAT);
        let trl = view(&found, "TRL");
        assert_eq!(learned(&m, trl), "On Monday.<|im_end|>");
        assert_eq!(trl.faults, []);
        // Four messages are refused, which mlx-lm asks for alone.
        let four = "{% if messages | length == 4 %}{{ raise_exception('a\\x1b[2Jb') }}{% endif %}";
        let m = model(&(four.to_string() + &chatml(PLAIN, "")), "{}");
        let more = CHAT.replace(
            "Friday.\"}]",
            "Friday.\"}, {\"role\": \"user\", \"content\": \"Hi.\"}]",
        );
        let found = look(&m, &more);
        assert!(found.views.iter().all(|v| v.tool != "mlx-lm"));
        assert!(found.notes.iter().any(|n| n.starts_with("mlx-lm asks")));
        // No text of a template changes the terminal.
        let e = m
            .look(&Chat::parse(CHAT).unwrap(), &[], None)
            .err()
            .unwrap();
        assert!(e.ends_with("a\u{fffd}[2Jb"), "{e:?}");
        assert_eq!(shown("a\n\u{1b}[2J"), "`a\\n\u{fffd}[2J`");
    }

    #[test]
    fn a_last_reply_without_an_end_is_a_fault() {
        let reply = "{{ '<|im_start|>assistant\\n' + m.content }}";
        let found = look(&model(&chatml(reply, ""), "{}"), CHAT);
        assert!(all(&found)[0].starts_with("The template writes nothing after the last reply"));
    }

    #[test]
    fn reads_a_chat_in_three_forms() {
        let len = |t: &str| Chat::parse(t).map(|c| c.len());
        assert_eq!(len(CHAT), Ok(4));
        let object = format!("{{\"messages\": {}}}", CHAT.replace('\n', " "));
        assert_eq!(len(&object), Ok(4));
        assert_eq!(len(&format!("\n{object}\n{object}\n")), Ok(4));
        for (text, want) in [
            ("hello", "write the chat as {\"messages\""),
            ("{}", "no list of messages"),
            ("[{\"content\": \"a\"}]", "message 1 has no `role`"),
            ("[{\"role\": \"user\"}]", "nothing to learn"),
        ] {
            let e = len(text).unwrap_err();
            assert!(e.contains(want), "{text}: {e}");
        }
    }
}
