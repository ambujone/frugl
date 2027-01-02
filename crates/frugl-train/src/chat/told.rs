//! The chat template of an export, which says by itself what the model learned
//! with.
//!
//! A model of `frugl new` learned with a system message, with thinking off and
//! with one date. Whoever runs the export would have to send all that by hand,
//! and a model that gets something else answers worse without a word. So the
//! template of an export starts with a head that sets it, and every program that
//! runs the template does the same as `frugl chat`.

use super::{Message, Role, Template, granite, smollm3, template_text};
use crate::Tokenizer;
use crate::json::Json;
use std::ops::Deref;
use std::path::Path;

/// The first line of the head.
const START: &str = "{#- What the model learned with, written by frugl export -#}\n";
/// The last line of the head. The template of the model follows.
const END: &str = "{#- The chat template of the model #}\n";
/// The system message is between the two. A conversation with one of its own
/// keeps that.
const SYSTEM: [&str; 2] = [
    "{%- if messages and messages[0][\"role\"] not in [\"system\", \"developer\"] %}\
     {%- set messages = [{\"role\": \"system\", \"content\": \"",
    "\"}] + messages %}{%- endif -%}\n",
];
/// Takes the spaces and line ends around each text of the user away. `frugl new` takes
/// them from the cells of a table, and a line end more is another token. A text that
/// comes as a list of parts is one text, as in `frugl serve`, also for a template that
/// reads no list: llama.cpp passes it on if any line of a template does.
const BARE: &str = "{%- set bare = namespace(all=[], text=\"\", only=true) -%}{%- for m in messages -%}\
     {%- if m[\"role\"] != \"user\" -%}{%- set bare.all = bare.all + [m] -%}\
     {%- elif m[\"content\"] is string -%}\
     {%- set bare.all = bare.all + [{\"role\": \"user\", \"content\": m[\"content\"] | trim}] -%}\
     {%- else -%}{%- set bare.text = \"\" -%}{%- set bare.only = true -%}\
     {%- for p in m[\"content\"] -%}{%- if p[\"type\"] == \"text\" -%}\
     {%- set bare.text = bare.text + p[\"text\"] -%}{%- else -%}{%- set bare.only = false -%}\
     {%- endif -%}{%- endfor -%}{%- if bare.only -%}\
     {%- set bare.all = bare.all + [{\"role\": \"user\", \"content\": bare.text | trim}] -%}\
     {%- else -%}{%- set bare.all = bare.all + [m] -%}{%- endif -%}{%- endif -%}{%- endfor -%}\
     {%- set messages = bare.all -%}\n";
/// Around what starts a reply after the text of the model's template.
const REPLY: [&str; 2] = [
    "\n{%- if add_generation_prompt %}{{- \"",
    "\" }}{%- endif %}",
];

/// What a model learned with, which only a folder of `frugl new` and an export say.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Usual {
    /// The system message for a conversation without one.
    pub system: Option<String>,
    /// Whether its texts came without spaces and line ends around them, as those of a
    /// table do.
    pub bare: bool,
}

/// The chat template of a model and what it learned with.
#[derive(Clone, PartialEq, Debug)]
pub struct Told {
    template: Template,
    pub learned: Usual,
}

impl From<Template> for Told {
    fn from(template: Template) -> Told {
        Told {
            template,
            learned: Usual::default(),
        }
    }
}

impl Deref for Told {
    type Target = Template;

    fn deref(&self) -> &Template {
        &self.template
    }
}

impl Told {
    /// Reads the chat template of the `tokenizer.json` at `path` with
    /// [`template_text`].
    pub fn find(path: &Path, tk: &Tokenizer) -> Result<Told, String> {
        if let Some(text) = template_text(path)? {
            return Told::parse(&text, tk);
        }
        let dir = path.parent().unwrap_or(Path::new("."));
        Err(match dir.join("tokenizer_config.json").exists() {
            true => {
                "tokenizer_config.json: no chat_template, so the model is not an instruct model"
                    .into()
            }
            false => format!(
                "no tokenizer_config.json next to {}, so its chat template is unknown. \
                 Put the one of the model there",
                path.display()
            ),
        })
    }

    /// The format that the chat template `text` writes. Every special
    /// token it writes must be an added token of `tk`.
    pub fn parse(text: &str, tk: &Tokenizer) -> Result<Told, String> {
        let told = Told::known(text)?;
        let missing = told.special().iter().find(|t| tk.added(t).is_none());
        match missing {
            Some(t) => Err(format!(
                "the chat template writes {t}, which tokenizer.json has no token for"
            )),
            None => Ok(told),
        }
    }

    /// As [`Told::parse`], before the tokenizer is there.
    pub fn known(text: &str) -> Result<Told, String> {
        let (learned, text) = split(text);
        Ok(Told {
            template: Template::known(text)?,
            learned,
        })
    }

    /// Takes what the model learned with. The name of a special token in the system
    /// message is text.
    pub fn learn(&mut self, tk: &Tokenizer, learned: &Usual) {
        if let Some(s) = &learned.system {
            self.learned.system = Some(self.plain(tk, Role::System, s));
        }
        self.learned.bare |= learned.bare;
    }

    /// `messages` as the model learned them, with its system message if they have none.
    fn full(&self, messages: &[Message]) -> Vec<Message> {
        let none = messages.first().is_some_and(|m| m.role != Role::System);
        let system = self.learned.system.as_deref().filter(|_| none);
        let system = system.map(|s| Message::new(Role::System, s));
        let mut all: Vec<Message> = system.into_iter().chain(messages.iter().cloned()).collect();
        let bare = all
            .iter_mut()
            .filter(|m| self.learned.bare && m.role == Role::User);
        bare.for_each(|m| m.content = m.content.trim().to_string());
        all
    }

    /// As [`Template::render`].
    pub fn render(
        &self,
        messages: &[Message],
        tools: &[String],
        reply: bool,
    ) -> Result<Vec<(String, bool)>, String> {
        self.template.render(&self.full(messages), tools, reply)
    }

    /// As [`Template::tokens`].
    pub fn tokens(
        &self,
        tk: &Tokenizer,
        messages: &[Message],
        tools: &[String],
        reply: bool,
    ) -> Result<(Vec<u32>, Vec<bool>), String> {
        self.template.tokens(tk, &self.full(messages), tools, reply)
    }

    /// As [`Template::row_tokens`].
    pub fn row_tokens(
        &self,
        tk: &Tokenizer,
        messages: &[Message],
        tools: &[String],
    ) -> Result<(Vec<u32>, Vec<bool>), String> {
        self.template.row_tokens(tk, &self.full(messages), tools)
    }
}

/// The chat template for an export of a model with the template `text` and the
/// tokenizer `tk`. It writes what `frugl chat` does for a conversation without a
/// system message, which then gets that of `learned` or the one that `text` already has.
/// The text of a model that says all by itself stays. `None` if frugl does not know
/// the template.
pub fn told(text: &str, tk: &Tokenizer, learned: &Usual) -> Option<String> {
    let mut told = Told::parse(text, tk).ok()?;
    told.learn(tk, learned);
    let own = split(text).1;
    let mut head = START.to_string();
    if let Some(s) = &told.learned.system {
        head = head + SYSTEM[0] + &escaped(s) + SYSTEM[1];
    }
    if told.learned.bare {
        head += BARE;
    }
    // llama.cpp says that thinking is on unless it is told otherwise, so this
    // does not look at what it says.
    let mut set = |name: &str, value: &str| head += &format!("{{%- set {name} = {value} -%}}\n");
    if own.contains("enable_thinking") {
        set("enable_thinking", "false");
    }
    // It also says that past thoughts stay, which only some templates do by
    // themselves.
    if own.contains("preserve_thinking") {
        let keeps = matches!(
            *told,
            Template::Qwen3_8 | Template::Qwen4 { .. } | Template::Nanbeige { .. } | Template::Zaya
        );
        set("preserve_thinking", if keeps { "true" } else { "false" });
    }
    if own.contains("truncate_history_thinking") {
        set("truncate_history_thinking", "true");
    }
    let day = match &*told {
        Template::Inkling2 => {
            set("reasoning_effort", "\"none\"");
            None
        }
        Template::MuseGlimmer => {
            // Empty and not none, which llama.cpp takes for a name that nothing set.
            set("current_date", "\"\"");
            None
        }
        Template::Llama3 { date: Some(date) } => {
            set("date_string", &format!("\"{date}\""));
            None
        }
        Template::Granite3 => Some(granite::DATE),
        Template::SmolLm3 => Some(smollm3::DATE),
        _ => None,
    };
    if let Some(day) = day {
        head += &format!(
            "{{%- macro strftime_now(format) -%}}{{{{- \"{day}\" -}}}}{{%- endmacro -%}}\n"
        );
    }
    let after = told.after();
    let tail = match after {
        "" => String::new(),
        _ => REPLY[0].to_string() + &escaped(after) + REPLY[1],
    };
    Some(match head == START && tail.is_empty() {
        true => own.to_string(),
        false => head + END + own + &tail,
    })
}

/// [`told`] for the model in the folder `model`. `None` if it has no chat template
/// that frugl knows or if that stays as it is.
pub fn told_of(model: &Path, learned: &Usual) -> Result<Option<String>, String> {
    let tokenizer = model.join("tokenizer.json");
    let text = template_text(&tokenizer)?.filter(|_| tokenizer.is_file());
    let Some(text) = text else { return Ok(None) };
    let told = told(&text, &Tokenizer::read(&tokenizer)?, learned);
    Ok(told.filter(|told| *told != text))
}

/// Writes [`told_of`] the model in the folder `model` to the files of its export
/// in the folder `to`. Returns whether there is one.
pub fn write_told(model: &Path, to: &Path, learned: &Usual) -> Result<bool, String> {
    let file = to.join("chat_template.jinja");
    let Some(text) = told_of(model, learned)? else {
        // An earlier export to this folder may have left its own.
        if std::fs::read_to_string(&file).is_ok_and(|old| old.starts_with(START))
            && let Some(text) = template_text(&model.join("tokenizer.json"))?
        {
            crate::write_own(&file, text.as_bytes())?;
        }
        return Ok(false);
    };
    put(to, &text)?;
    Ok(true)
}

/// Gives the model in the folder `dir` its own chat template back, without what
/// [`write_told`] put there: a new job teaches another thing.
pub fn write_untold(dir: &Path) -> Result<(), String> {
    match template_text(&dir.join("tokenizer.json"))? {
        Some(text) if text.starts_with(START) => put(dir, split(&text).1),
        _ => Ok(()),
    }
}

/// Writes the chat template `text` to the files of the model in the folder `dir`.
fn put(dir: &Path, text: &str) -> Result<(), String> {
    // Some programs read the template of this file alone.
    let config = dir.join("tokenizer_config.json");
    if let Ok(bytes) = std::fs::read(&config) {
        let mut json = Json::parse(&bytes).map_err(|e| format!("{}: {e}", config.display()))?;
        if let Json::Obj(members) = &mut json
            && let Some((_, value)) = members.iter_mut().find(|m| m.0 == "chat_template")
        {
            *value = Json::Str(text.to_string());
            crate::write_own(&config, (json.tojson() + "\n").as_bytes())?;
        }
    }
    crate::write_own(&dir.join("chat_template.jinja"), text.as_bytes())
}

/// What the head of `text` says, if [`told`] wrote one, and the template of the model.
fn split(text: &str) -> (Usual, &str) {
    let Some(head) = text.strip_prefix(START) else {
        return (Usual::default(), text);
    };
    let system = (head.strip_prefix(SYSTEM[0])).and_then(|rest| {
        let end = closes(rest)?;
        let after = rest[end..].strip_prefix(SYSTEM[1])?;
        Some((unescaped(&rest[..end]), after))
    });
    let (system, head) = match system {
        Some((system, after)) => (Some(system), after),
        None => (None, head),
    };
    let bare = head.starts_with(BARE);
    let Some((_, own)) = head.split_once(END) else {
        return (Usual::default(), text);
    };
    let without = own.rsplit_once(REPLY[0]);
    let without = without.filter(|(_, tail)| tail.ends_with(REPLY[1]));
    (Usual { system, bare }, without.map_or(own, |w| w.0))
}

/// Where the string that `text` is in ends.
fn closes(text: &str) -> Option<usize> {
    let mut chars = text.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return Some(i),
            '\\' => {
                chars.next();
            }
            _ => {}
        }
    }
    None
}

/// `s` inside the quotes of a string of Jinja. Jinja2 turns each line end of a
/// template into `\n`, and llama.cpp reads no `\u`.
fn escaped(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '\n' => out += "\\n",
            '\r' => out += "\\r",
            '"' | '\\' => out.extend(['\\', c]),
            c => out.push(c),
        }
    }
    out
}

/// What [`escaped`] made `s` from.
fn unescaped(s: &str) -> String {
    let (mut out, mut chars) = (String::new(), s.chars());
    while let Some(c) = chars.next() {
        out.extend(match c {
            '\\' => match chars.next() {
                Some('n') => Some('\n'),
                Some('r') => Some('\r'),
                c => c,
            },
            c => Some(c),
        });
    }
    out
}
