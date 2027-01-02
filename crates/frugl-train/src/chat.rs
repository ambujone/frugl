//! Conversations with instruct models: the chat formats that turn them
//! into tokens, JSONL files of conversations to fine-tune on and the
//! batches made from them, whose mask counts only the replies, and the
//! tool calls in a model's reply.

use crate::generate::{Context, Draw};
use crate::json::{Json, start_of};
use crate::pictures::{Picture, Placed, place};
use crate::schema::BARE;
use crate::{Rows, Tokenizer};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

mod granite;
mod inkling2;
mod minicpm5;
mod muse_glimmer;
mod nemotron3;
mod olmo2;
mod qwen3_5;
mod smollm3;
mod tekken;
mod told;
mod zaya;
pub(crate) use qwen3_5::written;
mod qwen4;

pub use told::{Told, Usual, told, told_of, write_told, write_untold};

/// Who wrote a message.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Role {
    System,
    User,
    Assistant,
    /// The result of a tool that a reply called.
    Tool,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }

    /// The role that OpenAI's messages name `name`.
    pub fn parse(name: &str) -> Option<Role> {
        match name {
            "system" => Some(Role::System),
            "user" => Some(Role::User),
            "assistant" => Some(Role::Assistant),
            "tool" => Some(Role::Tool),
            _ => None,
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// The files of the pictures in the content, in order, each with the byte
    /// of the content that it comes before.
    pub pictures: Vec<(usize, String)>,
    /// The tools that a reply calls, after its content.
    pub tool_calls: Vec<ToolCall>,
    /// The ids of those calls, or that of the call that a tool's result
    /// answers.
    pub call_ids: Vec<String>,
    /// The name of the tool that a result is from, if the message gives it.
    pub name: Option<String>,
    /// Whether the loss counts it if it is a reply. One with OpenAI's
    /// `weight` 0 is only context for the others.
    pub learned: bool,
}

impl Message {
    /// A message without tool calls, learned if it is a reply.
    pub fn new(role: Role, content: &str) -> Message {
        Message {
            role,
            content: content.to_string(),
            pictures: Vec::new(),
            tool_calls: Vec::new(),
            call_ids: Vec::new(),
            name: None,
            learned: true,
        }
    }
}

/// A call of a tool in a reply.
#[derive(Clone, PartialEq, Debug)]
pub struct ToolCall {
    pub name: String,
    /// The arguments as JSON text, which the template writes as it is.
    pub arguments: String,
}

/// Why tools are refused with a template other than those of Qwen3, Qwen 3.5,
/// Qwen 3.6, Qwen 3.8, Qwen 4, Nemotron 3, Inkling 2 and NemoChonk Nano.
const NO_TOOLS: &str = "frugl writes `tools`, `tool_calls` and the role \"tool\" only with the \
                        chat templates of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4, \
                        Nemotron 3, Inkling 2 and Mistral 5 Nano. Take \
                        one of those models or leave this conversation out";

/// Why pictures are refused with a template that has no text for them.
const NO_PICTURES: &str = "frugl shows pictures only to models with the chat templates of Qwen 3.5 \
                           and Qwen 3.8";

/// What Qwen3's template writes in its system message before and after
/// the tools, which follow `<tools>` one a line.
const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                          You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const TOOLS_TAIL: &str = "\n</tools>\n\nFor each function call, return a json object with function name \
                          and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
                          {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";

/// What [`Told::parse`] says when it does not know a template.
const KNOWN: &str = "frugl knows ChatML, as SmolLM2, Qwen2.5 Instruct and Qwen3-VL write it, \
                     those of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4, Nanbeige 4.3, MiniCPM5, LFM3, \
                     Nemotron 3, Granite 4.2, Inkling 2, ZAYA1.5 and SmolLM3 with thinking off, the roles of \
                     Granite 3.3 and of OLMo 2 up to 13B, the headers of Llama 3 Instruct, \
                     the turns of Gemma 3, those of Gemma 4 with thinking off, the [INST] tokens of Mistral 7B Instruct v0.3 and \
                     the messages of Muse Glimmer 1.5 to the user. For a tekken.json of version v15, as that of \
                     Mistral 5 Nano, frugl has a template of its own";

/// Why a conversation is refused with Gemma 3's or Mistral's template,
/// which raises an exception for it in transformers.
const ALTERNATE: &str = "the chat template needs the roles after the system message to \
                         alternate user/assistant/user/assistant/...";

/// Why Mistral's template refuses a system message after the first
/// message.
const FIRST_SYSTEM: &str = "the chat template takes a system message only as the first message";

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
    /// ChatML as Qwen3-VL Instruct writes it. A conversation without a
    /// system message gets none and one after the first message is left
    /// out.
    Qwen3Vl,
    /// Qwen3's ChatML with its thinking turned off, as transformers writes
    /// it with `enable_thinking=False`. A reply starts with
    /// `<|im_start|>assistant\n<think>\n\n</think>\n\n`, and the template
    /// drops the think block of each reply before the last user message.
    /// The system message lists the tools, a reply writes each tool call
    /// in `<tool_call>` tags and the results of tools in a row are one
    /// user message, each in `<tool_response>` tags.
    Qwen3,
    /// Qwen 3.5's ChatML with its thinking turned off. It differs from
    /// Qwen3's in what it writes around tools and in their calls, which
    /// name each parameter in a tag. It trims the content of every message,
    /// and each reply after the last user message has a think block. Only
    /// the first message may be a system message, and one message must be
    /// from the user. With `json`, as for Qwen 3.6, the values in a tool
    /// call that are not text are JSON. Without it only lists and objects
    /// are.
    Qwen3_5 { json: bool },
    /// Qwen 3.8's ChatML with its thinking turned off. It differs from
    /// Qwen 3.5's in three ways. Every reply keeps a think block, also
    /// those before the last user message, and it is empty: a think block
    /// in the content of a reply stays in the content. The values in a
    /// tool call that are not text are JSON, as for Qwen 3.6, and an empty
    /// system message is left out.
    Qwen3_8,
    /// Qwen 4's ChatML with its thinking turned off. The text starts with a
    /// system message of the template, which says so and lists the tools,
    /// and the conversation's own is a message after it. Only the content
    /// of a reply is trimmed. Every reply starts with
    /// `<|im_start|>assistant\n<think></think>`, its calls are those of Qwen
    /// 3.8 with nothing between them and the result of a tool is a message
    /// of its own. `identity` is what the template of Agnes 3.1 tells each model
    /// about itself, in a system message after that one.
    Qwen4 { identity: Option<String> },
    /// The messages of Inkling 2 with thinking turned off. Each is
    /// `<|message_ROLE|><|content_text|>CONTENT<|end_message|>`. A system
    /// message lists the tools before all others and one sets the thinking
    /// effort to 0 before the first that is not from the system. A reply has a
    /// message for its text and one for each tool call, then
    /// `<|content_model_end_sampling|>`. frugl starts each reply as text, which
    /// the template leaves to the model.
    Inkling2,
    /// Nanbeige 4.3's ChatML with its thinking turned off. A conversation
    /// that does not start with a system message gets `system`. Every reply
    /// keeps its think block, which is empty if the content has none and the
    /// content after it is trimmed. Only the first message may be a system
    /// message.
    Nanbeige { system: String },
    /// MiniCPM5's ChatML with its thinking turned off. The text starts with
    /// `<s>` and with `blocks` every reply keeps its think block, which is empty
    /// if the content has none. That of the 1B model keeps only the thoughts
    /// after the last user message.
    MiniCpm5 { blocks: bool },
    /// ZAYA1.5's ChatML with its thinking turned off. The text starts with
    /// `<bos>` and a system message, empty or not. Every reply keeps its think
    /// block, which is empty if the content has none.
    Zaya,
    /// LFM3's ChatML with its thinking turned off. The text starts with
    /// `<|startoftext|>`, an empty system message is left out and every reply
    /// starts with `<think></think>`. The template drops the think block of
    /// each reply before the last user message.
    Lfm3,
    /// Nemotron 3's ChatML with its thinking turned off. The text always
    /// starts with a system message, empty or not, which lists the tools in
    /// tags of their own. A reply starts with
    /// `<|im_start|>assistant\n<think></think>`, and the block stays in every
    /// reply: those before the last user message lose what is in it. Calls
    /// are those of Qwen 3.5. The template of Nemotron-3-Nano-4B `trims` the
    /// text of a past reply with calls and Dory 2.0's does not. Nemotron
    /// Cascade 3's also `keeps` the reasoning of past replies and heads the
    /// results of tools with `tool` in place of `user`. Granite 4.2's trims
    /// too and lists each tool as `json`.
    Nemotron3 {
        trims: bool,
        keeps: bool,
        json: bool,
    },
    /// The roles of Granite 3.3. Each message is
    /// `<|start_of_role|>ROLE<|end_of_role|>CONTENT<|end_of_text|>\n`. A
    /// conversation that does not start with a system message gets one with
    /// the date of the model's release.
    Granite3,
    /// SmolLM3's ChatML with its thinking turned off. The text starts with a
    /// system message that holds the date of the model's release and the
    /// system message of the conversation or a default one. Every reply starts
    /// with `<think>\n\n</think>\n`.
    SmolLm3,
    /// The roles of OLMo 2. The text starts with `<|endoftext|>`, a message is
    /// `<|ROLE|>\nCONTENT\n` and a reply ends with `<|endoftext|>` before the
    /// line break, which the last message does not have.
    Olmo2,
    /// The headers of Llama 3 Instruct. The text starts with
    /// `<|begin_of_text|>` and each message is
    /// `<|start_header_id|>ROLE<|end_header_id|>\n\nCONTENT<|eot_id|>`,
    /// with the content trimmed. With a `date`, as for Llama 3.1 and 3.2,
    /// the text starts with a system message that gives the model's
    /// knowledge cutoff and that date, then the conversation's own system
    /// message.
    Llama3 { date: Option<String> },
    /// The turns of Gemma 3. The text starts with `<bos>` and each message
    /// is `<start_of_turn>ROLE\nCONTENT<end_of_turn>\n`, with the content
    /// trimmed and `model` for the assistant. A reply starts with
    /// `<start_of_turn>model\n`. The system message is no turn of its own:
    /// its content and two newlines start the first user message. The
    /// messages after it must alternate user, assistant, user and so on.
    Gemma3,
    /// The turns of Gemma 4 with thinking turned off. The text
    /// starts with `<bos>` and each message is
    /// `<|turn>ROLE\nCONTENT<turn|>\n`, with the content trimmed and
    /// `model` for the assistant. A reply starts with `<|turn>model\n`, and
    /// replies in a row are one turn. The template drops the thoughts of a
    /// reply, which `<|channel>` and `<channel|>` enclose. With `thought`, as
    /// for the larger models, a reply starts with an empty one.
    /// Earlier versions end each of several replies in a row (`ends`).
    Gemma4 { thought: bool, ends: bool },
    /// The `[INST]` tokens of Mistral 7B Instruct v0.3. The text starts
    /// with `<s>`, a user message is `[INST] CONTENT[/INST]` and a reply is
    /// a space, its content trimmed and `</s>`. Nothing starts a reply.
    /// The system message is no message of its own: its content and two
    /// newlines start the last message if that is a user message, and it
    /// is left out otherwise. The messages after it must alternate user,
    /// assistant, user and so on.
    Mistral,
    /// The messages of Muse Glimmer 1.5. The text starts with
    /// `<|begin_of_text|>` and a system message that the template writes
    /// for every conversation, with the conversation's own in it. Each
    /// message is `<|start|>ROLE<|message|>CONTENT<|eot|>`. The role of a
    /// reply also names who it is for. frugl starts each reply as one to
    /// the user, `<|start|>assistant to=user<|message|>`, where the model
    /// may first write one to itself with its reasoning.
    MuseGlimmer,
    /// The `[INST]` tokens of a `tekken.json` of version v15, as NemoChonk Nano
    /// has it. The text starts with `<s>` and the system messages, each between
    /// `[SYSTEM_PROMPT]` and `[/SYSTEM_PROMPT]`. The tools and the `effort` of
    /// the reasoning come before the first user message. Nothing starts a
    /// reply, which has its thoughts between `[THINK]` and `[/THINK]` and ends
    /// with `</s>`. Messages of the user in a row are one and so are replies.
    Tekken { effort: String },
}

impl Template {
    /// The special tokens that it writes.
    fn special(&self) -> &'static [&'static str] {
        match self {
            Template::ChatMl { .. }
            | Template::Qwen3Vl
            | Template::Nanbeige { .. }
            | Template::Qwen3
            | Template::Qwen3_5 { .. }
            | Template::Qwen3_8
            | Template::SmolLm3
            | Template::Nemotron3 { .. } => &["<|im_start|>", "<|im_end|>"],
            Template::Qwen4 { .. } => &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
            Template::Inkling2 => &inkling2::SPECIAL,
            Template::Olmo2 => &["<|endoftext|>"],
            Template::Zaya => &["<bos>", "<|im_start|>", "<|im_end|>"],
            Template::MiniCpm5 { .. } => &["<s>", "<|im_start|>", "<|im_end|>"],
            Template::Granite3 => &["<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"],
            Template::Lfm3 => &["<|startoftext|>", "<|im_start|>", "<|im_end|>"],
            Template::Llama3 { .. } => &[
                "<|begin_of_text|>",
                "<|start_header_id|>",
                "<|end_header_id|>",
                "<|eot_id|>",
            ],
            Template::Gemma3 => &["<bos>", "<start_of_turn>", "<end_of_turn>"],
            Template::Gemma4 { .. } => &["<bos>", "<|turn>", "<turn|>"],
            Template::Mistral => &["<s>", "</s>", "[INST]", "[/INST]"],
            Template::MuseGlimmer => &["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>"],
            Template::Tekken { .. } => &tekken::SPECIAL,
        }
    }

    /// The format that the chat template `text` of a model writes. That of an
    /// export is for [`Told::known`].
    fn known(text: &str) -> Result<Template, String> {
        let has = |s: &str| text.contains(s);
        let literals = literals(text);
        let lit = |s: &str| literals.iter().any(|l| l == s);
        if let Some(effort) = tekken::effort(text) {
            return Ok(Template::Tekken { effort });
        }
        if granite::is(text, &literals) {
            return Ok(Template::Granite3);
        }
        if smollm3::is(text, &literals) {
            return Ok(Template::SmolLm3);
        }
        if olmo2::is(text, &literals) {
            return Ok(Template::Olmo2);
        }
        if let Some(blocks) = minicpm5::blocks(text, &literals) {
            return Ok(Template::MiniCpm5 { blocks });
        }
        if zaya::is(text, &literals) {
            return Ok(Template::Zaya);
        }
        if has("<start_of_turn>") || has("<end_of_turn>") {
            // Gemma 3 puts the system message at the start of the first
            // user message, where Gemma 2 refuses it.
            let gemma3 = [
                "<start_of_turn>",
                "\n",
                "model",
                "\n\n",
                "<end_of_turn>\n",
                "<start_of_turn>model\n",
            ];
            if has("bos_token")
                && has("first_user_prefix")
                && has("trim")
                && gemma3.iter().all(|s| lit(s))
            {
                return Ok(Template::Gemma3);
            }
            return Err(format!(
                "the chat template writes Gemma's turns in a way that frugl cannot write, \
                 such as one that refuses a system message. {KNOWN}"
            ));
        }
        if has("<|turn>") || has("<turn|>") {
            let gemma4 = ["<|turn>", "<|turn>system\n", "<|turn>model\n", "<turn|>\n"];
            if has("bos_token")
                && has("strip_thinking(message['content'])")
                && has("prev_nt.role == 'assistant'") != has("continues_into_next")
                && gemma4.iter().all(|s| lit(s))
            {
                // The larger models start a reply with an empty thought when
                // thinking is off.
                let thought = lit("<|channel>thought\n<channel|>");
                let ends = !has("continues_into_next");
                return Ok(Template::Gemma4 { thought, ends });
            }
            return Err(format!(
                "the chat template writes Gemma 4's turns in a way that frugl cannot write. \
                 {KNOWN}"
            ));
        }
        if has("[INST]") {
            // Mistral 7B Instruct v0.3 writes `[INST]` and `[/INST]` as
            // tokens of their own and the system message in the last user
            // message. Those of v0.1 and v0.2 write them as text, and
            // later models write no space after `[INST]`.
            let mistral = ["[INST] ", "[/INST]", " ", "\n\n"];
            if has("bos_token")
                && has("eos_token")
                && has("loop.last and system_message is defined")
                && has("trim")
                && mistral.iter().all(|s| lit(s))
            {
                return Ok(Template::Mistral);
            }
            return Err(format!(
                "the chat template writes Mistral's [INST] in a way that frugl cannot write, \
                 such as that of Mistral 7B Instruct v0.1 or v0.2. {KNOWN}"
            ));
        }
        if lit(inkling2::MARK) {
            if has(r#""none": 0.0"#) && inkling2::LITERALS.iter().all(|s| lit(s)) {
                return Ok(Template::Inkling2);
            }
            return Err(format!(
                "the chat template writes Inkling 2's messages in a way that frugl cannot write. \
                 {KNOWN}"
            ));
        }
        // Qwen 3.8's names an effort too, in a longer text.
        if lit(qwen4::MARK) {
            let identity = qwen4::identity(text);
            let unread = identity.is_none() && has("identity");
            if has("reasoning_effort != 'off'") && qwen4::LITERALS.iter().all(|s| lit(s)) && !unread
            {
                return Ok(Template::Qwen4 { identity });
            }
            return Err(format!(
                "the chat template writes a reasoning effort in a way that frugl cannot write. \
                 {KNOWN}"
            ));
        }
        if has("<think>") {
            // Qwen3 writes an empty think block after the start of a reply
            // when thinking is off, a think block in a reply after the
            // last user message, and tools, tool calls and their results.
            let thinks = |s: &str| has(&format!("enable_thinking is {s}"));
            let qwen3_5 = [
                "\n</think>\n\n",
                "<think>\n\n</think>\n\n",
                qwen3_5::TOOLS_HEAD,
                qwen3_5::TOOLS_END,
                qwen3_5::TOOLS_TAIL,
                "\n\n<tool_call>\n<function=",
                "<parameter=",
                "\n</parameter>\n",
                "</function>\n</tool_call>",
                "\n<tool_response>\n",
                "\n</tool_response>",
            ];
            // The smaller models think only if asked to and the larger ones
            // unless asked not to.
            if has("<|im_start|>")
                && (thinks("true") || thinks("false"))
                && has("last_query_index")
                && qwen3_5.iter().all(|s| lit(s))
            {
                // Qwen 3.8's keeps the think block of every reply unless
                // asked not to. Its first version wrote the start of a
                // block together with the role, as Qwen 3.5's does. So
                // did that of Qwen 3.6's, which leaves the block out of
                // past replies unless asked to keep it.
                let found = if has("preserve_thinking is undefined") {
                    Some(Template::Qwen3_8)
                } else if lit("\n<think>\n")
                    || has("preserve_thinking is defined and preserve_thinking is true")
                {
                    let json = has("args_value is string else args_value | tojson");
                    Some(Template::Qwen3_5 { json })
                } else {
                    None
                };
                if let Some(template) = found {
                    return Ok(template);
                }
            }
            let nanbeige = ["<think>\n\n</think>\n\n", "\n<think>\n", "\n</think>\n\n"];
            if has("System message must be at the beginning")
                && has("reasoning_content|trim")
                && has("preserve_thinking is defined and preserve_thinking is false")
                && nanbeige.iter().all(|s| lit(s))
                && let Some(system) = default_system(&literals)
            {
                let system = system.to_string();
                return Ok(Template::Nanbeige { system });
            }
            if has("bos_token")
                && has("ns.last_user_index")
                && has(r#"content.split("</think>")[-1] | trim"#)
                && lit("<|im_start|>system\n")
                && lit("<think></think>")
            {
                return Ok(Template::Lfm3);
            }
            if has("<|im_start|>")
                && has(nemotron3::PAST)
                && !has(nemotron3::SWITCH)
                && nemotron3::LITERALS.iter().all(|s| lit(s))
                && let Some(json) = nemotron3::json(has, lit)
            {
                let trims = has(nemotron3::TRIMS);
                let keeps = has(nemotron3::KEEPS) && has(nemotron3::TOOL);
                // Nemotron Cascade 2's has a system message of its own.
                if has(nemotron3::NO_SYSTEM) && (keeps || has(nemotron3::DROPS)) {
                    return Ok(Template::Nemotron3 { trims, keeps, json });
                }
            }
            let tail = format!("{TOOLS_TAIL}<|im_end|>\n");
            let qwen3 = [
                "<think>\n\n</think>\n\n",
                "\n<think>\n",
                "\n</think>\n\n",
                TOOLS_HEAD,
                &tail,
                "<tool_call>\n{\"name\": \"",
                "\", \"arguments\": ",
                "}\n</tool_call>",
                "\n<tool_response>\n",
                "\n</tool_response>",
            ];
            if has("<|im_start|>")
                && thinks("false")
                && has("last_query_index")
                && qwen3.iter().all(|s| lit(s))
            {
                return Ok(Template::Qwen3);
            }
            return Err(format!(
                "the chat template writes <think> blocks in a way that frugl cannot write, \
                 such as a reply that always starts with <think>. {KNOWN}"
            ));
        }
        if has("<|start|>") && has("<|message|>") {
            if has("bos_token")
                && has("'xhigh': 512")
                && has("<|eot|>")
                && muse_glimmer::LITERALS.iter().all(|s| lit(s))
            {
                return Ok(Template::MuseGlimmer);
            }
            return Err(format!(
                "the chat template writes messages with <|start|> and <|message|> in a way that \
                 frugl cannot write. {KNOWN}"
            ));
        }
        if has("<|im_start|>") && has("<|im_end|>") {
            if has("bos_token") {
                return Err(format!(
                    "the chat template writes ChatML after bos_token, which frugl cannot write. {KNOWN}"
                ));
            }
            // Of the models that read images only Qwen3-VL writes tools.
            if has("<|image_pad|>") && has("<tools></tools>") {
                return Ok(Template::Qwen3Vl);
            }
            // Qwen2.5-VL's template writes it outside of the tags.
            let system = default_system(&literals).or_else(|| {
                let after = text.split("%}<|im_start|>system\n").nth(1)?;
                let s = after.split_once("<|im_end|>\n")?.0;
                (!s.is_empty() && !s.contains(['{', '}'])).then_some(s)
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
            Template::Inkling2 => "<|end_message|>",
            _ => self.close().trim_end(),
        }
    }

    /// The text that starts a reply, as transformers'
    /// `add_generation_prompt` writes it. Muse Glimmer's also says that the
    /// reply is for the user and Inkling 2's that it is text, which is left to
    /// the model there.
    pub fn reply(&self) -> &'static str {
        match self {
            Template::ChatMl { .. } | Template::Qwen3Vl => "<|im_start|>assistant\n",
            Template::Qwen3
            | Template::Qwen3_5 { .. }
            | Template::Qwen3_8
            | Template::MiniCpm5 { .. }
            | Template::Nanbeige { .. } => "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            Template::Lfm3 | Template::Nemotron3 { .. } => "<|im_start|>assistant\n<think></think>",
            Template::Qwen4 { .. } => qwen4::REPLY,
            Template::Zaya => zaya::REPLY,
            Template::Inkling2 => inkling2::REPLY,
            Template::Granite3 => "<|start_of_role|>assistant<|end_of_role|>",
            Template::SmolLm3 => smollm3::REPLY,
            Template::Olmo2 => olmo2::REPLY,
            Template::Llama3 { .. } => "<|start_header_id|>assistant<|end_header_id|>\n\n",
            Template::Gemma3 => "<start_of_turn>model\n",
            Template::Gemma4 { thought: false, .. } => GEMMA4_MODEL,
            Template::Gemma4 { thought: true, .. } => "<|turn>model\n<|channel>thought\n<channel|>",
            Template::Mistral | Template::Tekken { .. } => "",
            Template::MuseGlimmer => "<|start|>assistant to=user<|message|>",
        }
    }

    /// The end of [`Template::reply`] that the template leaves to the model.
    fn after(&self) -> &'static str {
        match self {
            Template::MuseGlimmer => " to=user<|message|>",
            Template::Inkling2 => inkling2::REPLY,
            _ => "",
        }
    }

    /// The empty think block at the end of [`Template::reply`], which
    /// the templates of Qwen3, Qwen 3.5 and Qwen 3.6 leave out of the replies
    /// before the last user message and those of the larger Gemma 4 models out
    /// of every reply. [`Template::row_tokens`] puts it back for training.
    /// Other templates leave none out.
    pub fn think_block(&self) -> &'static str {
        match self {
            Template::Qwen3 | Template::Qwen3_5 { .. } | Template::MiniCpm5 { blocks: false } => {
                "<think>\n\n</think>\n\n"
            }
            Template::Gemma4 { thought: true, .. } => "<|channel>thought\n<channel|>",
            _ => "",
        }
    }

    /// The text that stands for a picture in the content of a user message,
    /// and the one token of it that the tokens of the picture take the place
    /// of. `None` if frugl shows no pictures to the models of this template.
    pub fn picture(&self) -> Option<(&'static str, &'static str)> {
        match self {
            Template::Qwen3_5 { .. } | Template::Qwen3_8 => Some((
                "<|vision_start|><|image_pad|><|vision_end|>",
                "<|image_pad|>",
            )),
            _ => None,
        }
    }

    /// The text at the start of a reply that the model writes but that is
    /// not its content: the space before the content of Mistral's replies,
    /// which the template writes itself. Other templates have none.
    pub fn lead(&self) -> &'static str {
        match self {
            Template::Mistral => " ",
            _ => "",
        }
    }

    /// Whether a system message moves to the last user message, so that
    /// the turn before is written again without it. Only Mistral's
    /// template moves it.
    pub fn moves_system(&self) -> bool {
        *self == Template::Mistral
    }

    /// Whether it takes a system message only at the start, and refuses or
    /// leaves out another one.
    pub fn one_system(&self) -> bool {
        matches!(
            self,
            Template::Qwen3_5 { .. }
                | Template::Qwen3_8
                | Template::Qwen4 { .. }
                | Template::Qwen3Vl
                | Template::SmolLm3
                | Template::Mistral
                | Template::Nanbeige { .. }
        )
    }

    /// The text that follows the content of a reply.
    pub fn close(&self) -> &'static str {
        match self {
            Template::ChatMl { .. }
            | Template::Qwen3Vl
            | Template::Nanbeige { .. }
            | Template::MiniCpm5 { .. }
            | Template::Zaya
            | Template::Lfm3
            | Template::Qwen3
            | Template::Qwen3_5 { .. }
            | Template::Qwen3_8
            | Template::SmolLm3
            | Template::Nemotron3 { .. } => "<|im_end|>\n",
            Template::Qwen4 { .. } => qwen4::CLOSE,
            Template::Inkling2 => inkling2::CLOSE,
            Template::Granite3 => "<|end_of_text|>\n",
            Template::Olmo2 => "<|endoftext|>\n",
            Template::Llama3 { .. } => "<|eot_id|>",
            Template::Gemma3 => "<end_of_turn>\n",
            Template::Gemma4 { .. } => "<turn|>\n",
            Template::Mistral => "</s>",
            Template::MuseGlimmer => "<|eot|>",
            Template::Tekken { .. } => tekken::CLOSE,
        }
    }

    /// The text before the messages after the first system message, with
    /// `system` the content of that message if there is one. Qwen3 lists
    /// `tools` in the system message, each as [`Template::render`] takes
    /// them. Gemma 3 writes the system message in the first user message
    /// and Mistral in the last one instead, as [`Template::render`] does.
    pub fn start(&self, system: Option<&str>, tools: &[String]) -> String {
        let chatml = |s: Option<&str>| match s {
            Some(s) => format!("<|im_start|>system\n{s}<|im_end|>\n"),
            None => String::new(),
        };
        match self {
            Template::ChatMl { system: default } => chatml(system.or(default.as_deref())),
            Template::Qwen3 if !tools.is_empty() => {
                let mut text = "<|im_start|>system\n".to_string();
                if let Some(s) = system {
                    text += &format!("{s}\n\n");
                }
                text += TOOLS_HEAD;
                for t in tools {
                    text += &format!("\n{t}");
                }
                text + TOOLS_TAIL + "<|im_end|>\n"
            }
            Template::Qwen3 | Template::Qwen3Vl => chatml(system),
            Template::Granite3 => format!(
                "<|start_of_role|>system<|end_of_role|>{}<|end_of_text|>\n",
                system.map_or_else(granite::system, str::to_string)
            ),
            Template::SmolLm3 => smollm3::start(system),
            Template::Olmo2 => {
                let first = system.map(|s| olmo2::message(Role::System, s));
                format!("<|endoftext|>{}", first.unwrap_or_default())
            }
            Template::Nanbeige { system: default } => chatml(system.or(Some(default))),
            Template::MiniCpm5 { .. } => format!("<s>{}", chatml(system)),
            Template::Zaya => format!("<bos>{}", chatml(system.or(Some("")))),
            Template::Lfm3 => {
                "<|startoftext|>".to_string() + &chatml(system.filter(|s| !s.is_empty()))
            }
            Template::Qwen3_5 { .. } | Template::Qwen3_8 if !tools.is_empty() => {
                let mut text = format!("<|im_start|>system\n{}", qwen3_5::TOOLS_HEAD);
                for t in tools {
                    text += &format!("\n{t}");
                }
                text = text + qwen3_5::TOOLS_END + qwen3_5::TOOLS_TAIL;
                match system.map(strip) {
                    Some(s) if !s.is_empty() => text + "\n\n" + s + "<|im_end|>\n",
                    _ => text + "<|im_end|>\n",
                }
            }
            Template::Qwen3_5 { .. } => chatml(system.map(strip)),
            Template::Qwen3_8 => chatml(system.map(strip).filter(|s| !s.is_empty())),
            Template::Qwen4 { identity } => {
                qwen4::start(identity.as_deref(), tools).text().0 + &chatml(system)
            }
            Template::Inkling2 => {
                let pieces = inkling2::start(system, tools);
                pieces.iter().map(|p| p.text().0).collect()
            }
            &Template::Nemotron3 { json, .. } => {
                nemotron3::system(system.unwrap_or(""), tools, json)
            }
            Template::Llama3 { date: Some(date) } => format!(
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n\
                 Cutting Knowledge Date: December 2023\nToday Date: {date}\n\n{}<|eot_id|>",
                strip(system.unwrap_or(""))
            ),
            Template::Llama3 { date: None } => {
                let first =
                    system.map(|s| self.message(&Message::new(Role::System, s))[0].0.clone());
                format!("<|begin_of_text|>{}", first.unwrap_or_default())
            }
            Template::Gemma3 => "<bos>".into(),
            Template::Gemma4 { .. } => match system {
                Some(s) => format!("<bos><|turn>system\n{}<turn|>\n", strip(s)),
                None => "<bos>".into(),
            },
            Template::Mistral => "<s>".into(),
            Template::MuseGlimmer => {
                format!("<|begin_of_text|>{}", muse_glimmer::system(system))
            }
            Template::Tekken { effort } => {
                let system = system.map(|s| Message::new(Role::System, s));
                let pieces = tekken::render(effort, system.as_slice(), tools);
                pieces.iter().map(|p| p.text().0).collect()
            }
        }
    }

    /// The text of one message in pieces, each with whether its tokens are
    /// targets the loss counts: the content of a reply, its tool calls and
    /// the token that ends it. Qwen3 writes a reply this way before the
    /// last user message, without its reasoning, and the result of a tool
    /// this way when no other result is next to it.
    pub fn message(&self, m: &Message) -> Vec<(String, bool)> {
        self.turn(m, "")
    }

    /// The pieces of [`Template::message`] with `prefix` after the role,
    /// where Gemma 3 and Mistral write the system message in a user
    /// message.
    fn turn(&self, m: &Message, prefix: &str) -> Vec<(String, bool)> {
        let role = m.role;
        match (self, role) {
            (&Template::Nemotron3 { trims, keeps, .. }, Role::Assistant) => {
                return nemotron3::reply(m, !keeps, trims);
            }
            (&Template::Nemotron3 { keeps, .. }, Role::Tool) => {
                let result = nemotron3::tool_response(&m.content, keeps, true, true);
                return vec![(result, false)];
            }
            _ => {}
        }
        if let (Template::Qwen3, Role::Tool) = (self, role) {
            return vec![(tool_response(&m.content, true, true), false)];
        }
        if let (Template::Qwen3_5 { .. } | Template::Qwen3_8, Role::Tool) = (self, role) {
            return vec![(tool_response(strip(&m.content), true, true), false)];
        }
        if let Some(pieces) = self.apart(m) {
            let pieces = pieces.unwrap_or_default();
            return pieces.iter().map(qwen4::Piece::text).collect();
        }
        let reply = role == Role::Assistant;
        let own = || self.reply().to_string();
        let chatml = || format!("<|im_start|>{}\n", role.name());
        let spoken;
        let (head, content) = match self {
            Template::Granite3 => (
                format!("<|start_of_role|>{}<|end_of_role|>", role.name()),
                &m.content[..],
            ),
            Template::Olmo2 if !reply => {
                return vec![(olmo2::message(role, &m.content), false)];
            }
            Template::Olmo2 => (own(), &m.content[..]),
            Template::MiniCpm5 { blocks: true } if reply => match think(&m.content).1 {
                // The template takes a block that has no end as it is.
                c if c.contains("<think>") => (chatml(), c),
                c => (own(), c.trim_start_matches('\n')),
            },
            Template::SmolLm3 if reply => (own(), m.content.trim_start_matches('\n')),
            Template::Zaya if reply => {
                let (head, content) = zaya::reply(&m.content);
                spoken = content;
                (head, &spoken[..])
            }
            Template::Qwen3 | Template::MiniCpm5 { blocks: false } if reply => {
                (chatml(), think(&m.content).1)
            }
            Template::Qwen3_5 { .. } if reply => (chatml(), think(strip(&m.content)).1),
            Template::Nanbeige { .. } if reply => (own(), strip(think(&m.content).1)),
            Template::Lfm3 if reply => {
                let after = m.content.rsplit_once("</think>");
                (
                    own(),
                    after.map_or(&m.content[..], |(_, after)| strip(after)),
                )
            }
            Template::Qwen3_8 if reply => (own(), strip(&m.content)),
            Template::Qwen3_5 { .. } | Template::Qwen3_8 => (chatml(), strip(&m.content)),
            Template::ChatMl { .. }
            | Template::Qwen3
            | Template::Qwen3Vl
            | Template::SmolLm3
            | Template::MiniCpm5 { .. }
            | Template::Zaya
            | Template::Nanbeige { .. }
            | Template::Lfm3
            | Template::Nemotron3 { .. } => (chatml(), &m.content[..]),
            Template::Qwen4 { .. } | Template::Inkling2 | Template::Tekken { .. } => {
                unreachable!("its messages have parts")
            }
            Template::Llama3 { .. } => (
                format!("<|start_header_id|>{}<|end_header_id|>\n\n", role.name()),
                strip(&m.content),
            ),
            Template::Gemma3 => (
                format!(
                    "<start_of_turn>{}\n",
                    match role {
                        Role::Assistant => "model",
                        r => r.name(),
                    }
                ),
                strip(&m.content),
            ),
            Template::Gemma4 { .. } if reply => {
                spoken = without_thoughts(&m.content);
                (GEMMA4_MODEL.to_string(), strip(&spoken))
            }
            Template::Gemma4 { .. } => (format!("<|turn>{}\n", role.name()), strip(&m.content)),
            // The model writes the space before the content of a reply.
            Template::Mistral => {
                return match role {
                    Role::Assistant => vec![(format!(" {}</s>", strip(&m.content)), m.learned)],
                    _ => vec![(format!("[INST] {prefix}{}[/INST]", m.content), false)],
                };
            }
            Template::MuseGlimmer => {
                spoken = muse_glimmer::content(&m.content);
                let head = match role {
                    Role::Assistant => self.reply().to_string(),
                    _ => format!("<|start|>{}<|message|>", role.name()),
                };
                (head, &spoken[..])
            }
        };
        let head = head + prefix;
        let end = self.end();
        let tail = match self {
            Template::Llama3 { .. } | Template::Mistral | Template::MuseGlimmer => "",
            _ => "\n",
        };
        let mut pieces = match role {
            Role::Assistant => vec![
                (head, false),
                (
                    format!("{content}{}{end}", self.calls(content, &m.tool_calls)),
                    m.learned,
                ),
            ],
            _ => vec![(format!("{head}{content}{end}"), false)],
        };
        if !tail.is_empty() {
            pieces.push((tail.to_string(), false));
        }
        pieces
    }

    /// The text of the tool calls `calls` after the content `content` of a
    /// reply. [`Template::render`] has checked those of Qwen 3.5, 3.6 and 3.8.
    fn calls(&self, content: &str, tool_calls: &[ToolCall]) -> String {
        match self.tags() {
            Some(json) => qwen3_5::calls(content, tool_calls, json).unwrap_or_default(),
            None => calls(content, tool_calls),
        }
    }

    /// The text of `messages` and `tools` in pieces, as
    /// [`Template::message`] marks them. With `reply` it ends with the
    /// start of a reply. This is the text that transformers'
    /// `apply_chat_template` writes, with Llama 3's `date_string` set to
    /// the template's own date, Qwen's `enable_thinking` set to false and
    /// Muse Glimmer's `current_date` to none.
    /// Each tool is the JSON text that transformers' `tojson` writes for
    /// it. Only Qwen's templates write tools, tool calls and the results
    /// of tools. Gemma 3's and Mistral's refuse messages whose roles do
    /// not alternate, as their templates do.
    pub fn render(
        &self,
        messages: &[Message],
        tools: &[String],
        reply: bool,
    ) -> Result<Vec<(String, bool)>, String> {
        let tool = |m: &Message| m.role == Role::Tool || !m.tool_calls.is_empty();
        if !self.writes_tools() && (!tools.is_empty() || messages.iter().any(tool)) {
            return Err(NO_TOOLS.into());
        }
        if let Some(pieces) = self.parts(messages, tools, reply) {
            return Ok(pieces?.iter().map(qwen4::Piece::text).collect());
        }
        let (system, rest) = match messages {
            [] => (None, messages),
            [m, rest @ ..] if m.role == Role::System => (Some(m.content.as_str()), rest),
            _ => (None, messages),
        };
        // Gemma 3 writes a later system message as a turn of its own.
        if matches!(self, Template::Gemma3 | Template::Mistral)
            && (rest.iter().enumerate()).any(|(k, m)| (m.role == Role::User) != (k % 2 == 0))
        {
            return Err(ALTERNATE.into());
        }
        if matches!(self, Template::Mistral | Template::Nanbeige { .. })
            && rest.iter().any(|m| m.role == Role::System)
        {
            return Err(FIRST_SYSTEM.into());
        }
        if *self == Template::SmolLm3 && system.is_some_and(smollm3::thinks) {
            return Err(smollm3::THINKS.into());
        }
        // Qwen's templates write the replies after the last user message with
        // their think block. A user message that is only a tool's response
        // does not count.
        let query = match self {
            Template::Qwen3
            | Template::Qwen3_5 { .. }
            | Template::Qwen3_8
            | Template::MiniCpm5 { blocks: false } => messages.iter().rposition(|m| {
                let c = match self {
                    Template::Qwen3 | Template::MiniCpm5 { .. } => &m.content,
                    _ => strip(&m.content),
                };
                m.role == Role::User
                    && !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
            }),
            _ => None,
        };
        if matches!(self, Template::Qwen3_5 { .. } | Template::Qwen3_8) {
            if query.is_none() {
                return Err(qwen3_5::NO_QUERY.into());
            }
            if rest.iter().any(|m| m.role == Role::System) {
                return Err(FIRST_SYSTEM.into());
            }
        }
        if self.tags().is_some() {
            for m in rest {
                qwen3_5::calls("", &m.tool_calls, false)?;
            }
        }
        // Gemma 3 writes the system message in the first user message and
        // Mistral in the last message, if that is a user message.
        let with_system = match self {
            Template::Gemma3 => Some(messages.len() - rest.len()),
            Template::Mistral => messages.len().checked_sub(1),
            _ => None,
        };
        let mut pieces = Vec::new();
        // SmolLM2's template writes its system message for the first
        // message, so a conversation without messages has none.
        if !messages.is_empty() || !tools.is_empty() {
            pieces.push((self.start(system, tools), false));
        }
        if let &Template::Nemotron3 { trims, keeps, .. } = self {
            pieces.extend(nemotron3::messages(rest, trims, keeps));
            if reply {
                pieces.push((self.reply().to_string(), false));
            }
            return Ok(pieces);
        }
        let first = messages.len() - rest.len();
        for (i, m) in (first..).zip(rest) {
            if matches!(self, Template::Qwen3Vl | Template::SmolLm3) && m.role == Role::System {
                continue;
            }
            if m.role == Role::Tool {
                let before = i.checked_sub(1).map(|i| messages[i].role);
                let (open, content) = match self {
                    Template::Qwen3_5 { .. } | Template::Qwen3_8 => {
                        (before.is_some(), strip(&m.content))
                    }
                    _ => (true, &m.content[..]),
                };
                let open = open && before != Some(Role::Tool);
                let close = messages.get(i + 1).is_none_or(|n| n.role != Role::Tool);
                pieces.push((tool_response(content, open, close), false));
                continue;
            }
            if let Some(s) = system
                && with_system == Some(i)
                && m.role == Role::User
            {
                pieces.extend(self.turn(m, &format!("{s}\n\n")));
                continue;
            }
            if matches!(self, Template::Gemma4 { .. }) && m.role == Role::Assistant {
                // Replies in a row are one turn.
                let reply = |i: usize| messages.get(i).is_some_and(|m| m.role == Role::Assistant);
                let mut turn = self.message(m);
                if reply(i + 1) && !matches!(self, Template::Gemma4 { ends: true, .. }) {
                    turn.pop();
                    let text = &mut turn[1].0;
                    text.truncate(text.len() - self.end().len());
                }
                if i > 0 && reply(i - 1) {
                    turn.remove(0);
                }
                pieces.extend(turn);
                continue;
            }
            // LFM3's keeps a think block after the last user message as it is,
            // and the start of the block is not what the model learns.
            if *self == Template::Lfm3
                && m.role == Role::Assistant
                && m.content.contains("</think>")
                && !messages[i..].iter().any(|m| m.role == Role::User)
            {
                let start = ["<think></think>", "<think>", ""];
                let start = start.iter().find(|s| m.content.starts_with(**s)).unwrap();
                let rest = &m.content[start.len()..];
                pieces.push((format!("<|im_start|>assistant\n{start}"), false));
                pieces.push((format!("{rest}<|im_end|>"), m.learned));
                pieces.push(("\n".to_string(), false));
                continue;
            }
            let (reasoning, content) = match self {
                Template::Qwen3_5 { .. } => {
                    let (reasoning, content) = think(strip(&m.content));
                    (strip(reasoning), content)
                }
                Template::Nanbeige { .. } => {
                    let (reasoning, content) = think(&m.content);
                    (strip(reasoning), strip(content))
                }
                _ => think(&m.content),
            };
            let last = i + 1 == messages.len() && *self != Template::MiniCpm5 { blocks: false };
            let after = m.role == Role::Assistant && query.is_some_and(|q| i > q);
            let always = matches!(self, Template::Qwen3_5 { .. });
            // Only a reply has a think block. Another message with the text of
            // one stays a message of its role.
            let kept = matches!(
                self,
                Template::Nanbeige { .. } | Template::MiniCpm5 { blocks: true }
            ) && m.role == Role::Assistant
                && !reasoning.is_empty();
            let kept = kept || after && (always || last || !reasoning.is_empty());
            if *self == Template::Qwen3_8 || !kept {
                pieces.extend(self.message(m));
                continue;
            }
            let head = "<|im_start|>assistant\n";
            let calls = self.calls(content, &m.tool_calls);
            let content = content.trim_start_matches('\n');
            // The empty think block is the end of the start of a reply,
            // which the model reads but does not write.
            pieces.extend(match reasoning {
                "" => [
                    (self.reply().to_string(), false),
                    (format!("{content}{calls}<|im_end|>"), m.learned),
                ],
                _ => [
                    (head.to_string(), false),
                    (
                        format!("<think>\n{reasoning}\n</think>\n\n{content}{calls}<|im_end|>"),
                        m.learned,
                    ),
                ],
            });
            pieces.push(("\n".to_string(), false));
        }
        if *self == Template::Olmo2 && rest.last().is_some_and(|m| m.role == Role::Assistant) {
            pieces.pop();
        }
        if reply {
            pieces.push((self.reply().to_string(), false));
        }
        Ok(pieces)
    }

    /// Whether the template writes tools, tool calls and the results of
    /// tools. Only those of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4,
    /// Nemotron 3, Granite 4.2, Inkling 2 and NemoChonk Nano do.
    pub fn writes_tools(&self) -> bool {
        matches!(
            self,
            Template::Qwen3 | Template::Inkling2 | Template::Tekken { .. }
        ) || self.tags().is_some()
    }

    /// The parts of a conversation, for a template whose own tokenizer reads the
    /// text of a message apart from what the template writes.
    fn parts(
        &self,
        messages: &[Message],
        tools: &[String],
        reply: bool,
    ) -> Option<Result<Vec<qwen4::Piece>, String>> {
        match self {
            Template::Qwen4 { identity } => {
                Some(qwen4::render(identity.as_deref(), messages, tools, reply))
            }
            Template::Inkling2 => Some(inkling2::render(messages, tools, reply)),
            Template::Tekken { effort } => Some(Ok(tekken::render(effort, messages, tools))),
            _ => None,
        }
    }

    /// The parts of the message `m` alone, as [`Template::parts`].
    fn apart(&self, m: &Message) -> Option<Result<Vec<qwen4::Piece>, String>> {
        match self {
            Template::Qwen4 { .. } => Some(qwen4::message(m)),
            Template::Inkling2 => Some(inkling2::message(m, &[])),
            Template::Tekken { .. } => Some(Ok(tekken::message(m))),
            _ => None,
        }
    }

    /// Whether true is `true` or Python's `True` in a tool call, for a
    /// template that writes each argument of a call in a tag.
    pub(crate) fn tags(&self) -> Option<bool> {
        match self {
            Template::Qwen3_5 { json } => Some(*json),
            Template::Qwen3_8 | Template::Qwen4 { .. } => Some(true),
            Template::Nemotron3 { .. } => Some(false),
            _ => None,
        }
    }

    /// `text` for a message of `role`, so that nothing in it is a special
    /// token or one that this template writes. Only the template starts and
    /// ends messages and the results of tools. A reply stays as it is, since
    /// it holds what a model wrote, and so does all text for Qwen 4, Inkling 2
    /// and NemoChonk Nano, whose messages are read apart from the template.
    pub fn plain(&self, tk: &Tokenizer, role: Role, text: &str) -> String {
        match role {
            _ if matches!(
                self,
                Template::Qwen4 { .. } | Template::Inkling2 | Template::Tekken { .. }
            ) =>
            {
                text.to_string()
            }
            Role::Assistant => text.to_string(),
            Role::Tool => {
                let result = ["<tool_response>", "</tool_response>"];
                tk.plain(text, &[self.special(), &result].concat())
            }
            Role::System | Role::User if *self == Template::Olmo2 => {
                olmo2::plain(&tk.plain(text, self.special()))
            }
            Role::System | Role::User => tk.plain(text, self.special()),
        }
    }

    /// The tokens of `messages` and `tools`, as [`Template::render`]
    /// writes them, and whether each token is one the loss counts as a
    /// target. The name of a special token in a tool or in a message is
    /// text, except in a reply, which holds what a model wrote.
    pub fn tokens(
        &self,
        tk: &Tokenizer,
        messages: &[Message],
        tools: &[String],
        reply: bool,
    ) -> Result<(Vec<u32>, Vec<bool>), String> {
        if let Some(parts) = self.parts(messages, tools, reply) {
            return qwen4::tokens(tk, &parts?);
        }
        (tk.encoder()).encode_marked(&self.pieces(tk, messages, tools, reply)?)
    }

    /// The tokens of a conversation to learn from, marked as by
    /// [`Template::tokens`]. The last reply that is learned follows what
    /// [`Template::reply`] writes, as in chat. The templates of the larger
    /// Gemma 4 models and of MiniCPM5-1B write their empty thought only there, so a model that
    /// learned from its text alone would answer in chat as before.
    pub fn row_tokens(
        &self,
        tk: &Tokenizer,
        messages: &[Message],
        tools: &[String],
    ) -> Result<(Vec<u32>, Vec<bool>), String> {
        if let Some(parts) = self.parts(messages, tools, false) {
            return qwen4::tokens(tk, &parts?);
        }
        let mut pieces = self.pieces(tk, messages, tools, false)?;
        let without = match self {
            Template::Gemma4 { thought: true, .. } => Some(GEMMA4_MODEL),
            Template::MiniCpm5 { blocks: false } => Some("<|im_start|>assistant\n"),
            _ => None,
        };
        if let Some(last) = pieces.iter().rposition(|p| p.1)
            && !pieces[last].0.starts_with("<think>")
            && let Some(head) = pieces[..last]
                .iter()
                .rposition(|p| Some(&p.0[..]) == without)
        {
            pieces[head].0 = self.reply().to_string();
        }
        tk.encoder().encode_marked(&pieces)
    }

    /// [`Template::render`] with the names of special tokens in `messages`
    /// and `tools` as text, except in a reply.
    fn pieces(
        &self,
        tk: &Tokenizer,
        messages: &[Message],
        tools: &[String],
        reply: bool,
    ) -> Result<Vec<(String, bool)>, String> {
        let messages = (messages.iter().cloned()).map(|mut m| {
            let (mut content, mut from) = (String::new(), 0);
            for (at, _) in &m.pictures {
                content += &self.plain(tk, m.role, &m.content[from..*at]);
                content += self.picture().ok_or(NO_PICTURES)?.0;
                from = *at;
            }
            m.content = content + &self.plain(tk, m.role, &m.content[from..]);
            Ok(m)
        });
        let messages = messages.collect::<Result<Vec<Message>, String>>()?;
        let tools = tools.iter().map(|t| self.plain(tk, Role::System, t));
        let tools: Vec<String> = tools.collect();
        self.render(&messages, &tools, reply)
    }

    /// Puts `pictures` in the place of the tokens that stand for them in
    /// `tokens`, in order, and returns where they are.
    pub fn place(
        &self,
        tk: &Tokenizer,
        tokens: Vec<u32>,
        pictures: &[Arc<Picture>],
    ) -> Result<(Vec<u32>, Vec<Placed>), String> {
        match self.picture().and_then(|(_, token)| tk.added(token)) {
            Some(image) => place(&tokens, image, pictures),
            None if pictures.is_empty() => Ok((tokens, Vec::new())),
            None => Err(NO_PICTURES.into()),
        }
    }

    /// What comes between the content of a reply and its first tool call, or
    /// `None` for a template that writes no tool calls.
    pub fn before_calls(&self) -> Option<&'static str> {
        match self {
            Template::Qwen3 | Template::Nemotron3 { .. } => Some("\n"),
            Template::Qwen3_5 { .. } | Template::Qwen3_8 => Some("\n\n"),
            Template::Qwen4 { .. } => Some(""),
            _ => None,
        }
    }

    /// The texts that end the content of a reply and start its calls, if the
    /// content follows a newline.
    pub fn call_starts(&self) -> Vec<String> {
        let gap = self.before_calls().unwrap_or_default();
        let mut starts = vec![format!("{gap}<tool_call>"), "<tool_call>".into()];
        if self.tags().is_some() {
            starts.extend([format!("\n\n{BARE}"), format!("\n{BARE}")]);
        }
        starts
    }

    /// The reply `text`, which ran out of tokens, up to the call that it did
    /// not finish. `None` if it is in no call.
    pub fn before_cut<'t>(&self, text: &'t str, tools: &[String]) -> Option<&'t str> {
        let starts = self.call_starts();
        // Its end may be the start of a call too.
        let begun = (starts.iter())
            .flat_map(|s| (1..s.len()).map(move |n| &s[..n]))
            // A `<` alone is not yet a call.
            .filter(|s| s.contains("<func") || s.contains("<tool"))
            .filter(|s| text.ends_with(s))
            .map(|s| text.len() - s.len());
        let calls = (starts.iter()).flat_map(|s| text.match_indices(&s[..]).map(|(i, _)| i));
        let mut at: Vec<usize> = begun.chain(calls).collect();
        at.extend((text.starts_with(BARE) && self.tags().is_some()).then_some(0));
        at.sort_unstable();
        // An argument may hold the start of a call.
        let i = (at.into_iter().rev()).find(|&i| self.read_reply(&text[..i], tools).is_ok())?;
        let (before, call) = text.split_at(i);
        let gap = self.before_calls().unwrap_or_default();
        let bare = call.trim_start().starts_with(&BARE[..5]);
        let line = before.strip_suffix('\n').filter(|_| bare);
        Some(before.strip_suffix(gap).or(line).unwrap_or(before))
    }

    /// Whether the reply `text` so far ends in a call.
    pub fn in_call(&self, text: &str, tools: &[String]) -> bool {
        // An argument can hold the text of the end, so only one that reads ends
        // the call.
        self.read_reply(text, tools).is_err()
    }

    /// The reply that a model wrote as `text`, with the tool calls in it.
    /// Qwen3 writes each call as `<tool_call>`, a JSON object with the
    /// tool's `name` and its `arguments`, and `</tool_call>`, after the
    /// content of the reply and a newline. The arguments become the JSON
    /// text that transformers' `tojson` writes. Text between and after the
    /// calls is left out, as vLLM does: the model wrote it before it saw
    /// what the tools return. Qwen 3.5, 3.6 and 3.8 write a blank line
    /// before the calls and each argument in a tag, whose type is in the
    /// request's `tools`. These models often leave the `<tool_call>` out, so a
    /// line that starts with `<function=` starts a call too. Qwen 4 writes the
    /// same calls right after the content. Other templates write no tool
    /// calls, so with them the whole text is the content.
    pub fn read_reply(&self, text: &str, tools: &[String]) -> Result<Message, String> {
        let mut reply = Message::new(Role::Assistant, text);
        let Some(gap) = self.before_calls() else {
            return Ok(reply);
        };
        // Where the next call starts, and where what is in it does. `line` says
        // whether the text starts one, which it does not after a call.
        let next = |text: &str, line: bool| {
            let whole = text
                .find("<tool_call>")
                .map(|i| (i, i + "<tool_call>".len()));
            let mut lines = text.match_indices(BARE).map(|(i, _)| (i, i));
            let starts = |i: usize| (line && i == 0) || text[..i].ends_with('\n');
            let bare = lines.find(|&(i, _)| self.tags().is_some() && starts(i));
            whole.into_iter().chain(bare).min()
        };
        let Some((at, _)) = next(text, true) else {
            return Ok(reply);
        };
        let content = &text[..at];
        reply.content = content.strip_suffix(gap).unwrap_or(content).to_string();
        let mut rest = &text[at..];
        while let Some((_, start)) = next(rest, reply.tool_calls.is_empty()) {
            let call = &rest[start..];
            let k = reply.tool_calls.len() + 1;
            let read = |text: &str| match self.tags() {
                Some(_) => qwen3_5::read_call(text, tools),
                None => (Json::parse_reply(text.as_bytes()).map_err(|e| format!("not JSON: {e}")))
                    .and_then(|v| tool_call(&v)),
            };
            // An argument can hold the text of the end too, so the call
            // ends at the first one up to which it reads.
            let mut ends = call.match_indices("</tool_call>").peekable();
            let Some(&(first, end)) = ends.peek() else {
                return Err(format!("tool call {k} has no </tool_call>"));
            };
            let (call, after) = match ends.find_map(|(i, _)| Some((read(&call[..i]).ok()?, i))) {
                Some((read, i)) => (read, &call[i + end.len()..]),
                None => {
                    let e = read(&call[..first]).unwrap_err();
                    return Err(format!("tool call {k}: {e}"));
                }
            };
            reply.tool_calls.push(call);
            rest = after;
        }
        Ok(reply)
    }
}

/// The start of a turn of the model in Gemma 4's template.
const GEMMA4_MODEL: &str = "<|turn>model\n";

/// The text that Qwen3's template writes for the tool calls `calls` after
/// the content `content` of a reply.
fn calls(content: &str, calls: &[ToolCall]) -> String {
    let mut text = String::new();
    for (i, c) in calls.iter().enumerate() {
        if i > 0 || !content.is_empty() {
            text.push('\n');
        }
        let (name, arguments) = (&c.name, &c.arguments);
        text += &format!(
            "<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {arguments}}}\n</tool_call>"
        );
    }
    text
}

/// The text that Qwen3's template writes for the result `content` of a
/// tool. The results of tools in a row are one user message, which the
/// first result `open`s and the last one `close`s.
fn tool_response(content: &str, open: bool, close: bool) -> String {
    let open = if open { "<|im_start|>user" } else { "" };
    let close = if close { "<|im_end|>\n" } else { "" };
    format!("{open}\n<tool_response>\n{content}\n</tool_response>{close}")
}

/// The call of the JSON object `v`, with OpenAI's `name` and `arguments`,
/// as a member `function` holds them or as `v` holds them itself.
/// `arguments` is JSON text, as OpenAI writes it, or JSON.
fn tool_call(v: &Json) -> Result<ToolCall, String> {
    let f = v.get("function").unwrap_or(v);
    let name = f.get("name").and_then(Json::as_str);
    let name = name.ok_or("no `name` string")?;
    let arguments = match f.get("arguments") {
        // Some clients send this for a function without parameters.
        Some(Json::Str(s)) if s.trim().is_empty() => "{}".into(),
        // The template writes the text as it is.
        Some(Json::Str(s)) => {
            Json::parse(s.as_bytes()).map_err(|e| format!("`arguments` is not JSON: {e}"))?;
            s.clone()
        }
        Some(v) => v.tojson(),
        None => return Err("no `arguments`".into()),
    };
    Ok(ToolCall {
        name: name.to_string(),
        arguments,
    })
}

/// The chat template of the `tokenizer.json` at `path`, from the files
/// that Hugging Face keeps next to it: `chat_template.jinja`, or else the
/// `chat_template` of `tokenizer_config.json`. `None` if neither gives one. A
/// `tekken.json` comes without a template, so it gets the one of frugl.
pub fn template_text(path: &Path) -> Result<Option<String>, String> {
    if tekken::is(path) {
        let err = |e: String| format!("{}: {e}", path.display());
        let bytes = std::fs::read(path).map_err(|e| err(crate::io_message(&e)))?;
        return tekken::template(&bytes).map(Some).map_err(err);
    }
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
        return Ok(Some(text));
    }
    match read("tokenizer_config.json")? {
        Some(b) => template_of_config(&b)
            .map_err(|e| format!("{}: {e}", dir.join("tokenizer_config.json").display())),
        None => Ok(None),
    }
}

/// The text of a `chat_template` in a `tokenizer_config.json`: a string,
/// or a list of named templates of which frugl takes `default`.
fn template_of_config(bytes: &[u8]) -> Result<Option<String>, String> {
    let root = Json::parse(bytes)?;
    match root.get("chat_template") {
        Some(Json::Str(s)) => Ok(Some(s.clone())),
        Some(Json::Arr(list)) => list
            .iter()
            .find(|t| t.get("name").and_then(Json::as_str) == Some("default"))
            .and_then(|t| t.get("template")?.as_str())
            .map(|t| Some(t.to_string()))
            .ok_or_else(|| "no chat template named `default`".into()),
        Some(_) => Err("`chat_template` is not a string".into()),
        None => Ok(None),
    }
}

/// The one string of `literals` that is a whole system message: the default.
fn default_system(literals: &[String]) -> Option<&str> {
    literals.iter().find_map(|l| {
        let s = l.strip_prefix("<|im_start|>system\n")?;
        s.strip_suffix("<|im_end|>\n").filter(|s| !s.is_empty())
    })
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

/// `reply` without its thoughts, as Gemma 4's template strips them: in each
/// part before a `<channel|>` or the end, what follows `<|channel>`.
fn without_thoughts(reply: &str) -> String {
    (reply.split("<channel|>"))
        .map(|part| part.split("<|channel>").next().unwrap_or(part))
        .collect()
}

/// `s` without the whitespace at its ends, as Jinja's `trim` and Python's
/// `str.strip` remove it. Python counts U+001C to U+001F as whitespace
/// and Rust does not.
fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// Whether Python's `strip` takes `c` for a space.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// A conversation from a JSONL file.
#[derive(Clone, PartialEq, Debug)]
pub struct Conversation {
    /// The line of the file it is on, from 1.
    pub line: usize,
    pub messages: Vec<Message>,
    /// The tools that the replies may call, as [`Template::render`] takes
    /// them.
    pub tools: Vec<String>,
}

/// Why a line of OpenAI's preference files, which has no `messages`, is
/// refused where conversations are read.
pub const PREFERENCE: &str = "`preferred_output` is of a preference (DPO) file. This reads \
                              conversations, so write `messages` that end with the preferred \
                              reply. A program's `tokens` source reads preference files for DPO";

/// How another trainer writes a conversation in a row.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// ShareGPT: a list of turns.
    Share,
    /// Alpaca: an instruction, maybe its input, and the output.
    Alpaca,
    /// TRL: a list of messages for the prompt and one for the completion.
    Lists,
    /// TRL: two texts.
    Texts,
}

impl Form {
    fn of(row: &Json) -> Option<Form> {
        let list = |name| match row.get(name) {
            Some(Json::Arr(all)) => all.first(),
            _ => None,
        };
        // Two texts, or one and a null for the other. `get` passes over a null.
        let texts = |a, b| {
            let null = |name| matches!(row, Json::Obj(all) if all.iter().any(|m| m.0 == name && m.1 == Json::Null));
            let text = |name| matches!(row.get(name), Some(Json::Str(_)));
            text(a) && (text(b) || null(b)) || null(a) && text(b)
        };
        let has = |turn: &Json, a, b| turn.get(a).is_some() && turn.get(b).is_some();
        let said = |t: &Json| has(t, "role", "content");
        if list("conversations").is_some_and(|t| has(t, "from", "value") || said(t)) {
            Some(Form::Share)
        } else if texts("instruction", "output") {
            Some(Form::Alpaca)
        } else if list("prompt").is_some_and(said) && list("completion").is_some_and(said) {
            Some(Form::Lists)
        } else if texts("prompt", "completion") {
            Some(Form::Texts)
        } else {
            // Files of ShareGPT have conversations without a turn. The filter
            // writes no message for one, and who reads the messages names its
            // line.
            let none = matches!(row.get("conversations"), Some(Json::Arr(all)) if all.is_empty());
            none.then_some(Form::Share)
        }
    }

    fn name(self) -> &'static str {
        match self {
            Form::Share => "\"conversations\"",
            Form::Alpaca => "\"instruction\" and \"output\"",
            Form::Lists => "lists in \"prompt\" and \"completion\"",
            Form::Texts => "\"prompt\" and \"completion\"",
        }
    }

    /// The `jq` filter that writes a row as `messages`. A system message among
    /// the turns stands for the one next to them.
    fn filter(self) -> String {
        let (unless, turns) = match self {
            Form::Share => (
                "select((.conversations[0] | .from // .role) != \"system\") | ",
                "(.conversations[] | (.from // .role) as $r | {role: ({human: \"user\", gpt: \
                 \"assistant\", chatgpt: \"assistant\"}[$r] // $r), content: (.value // \
                 .content)})",
            ),
            Form::Alpaca => (
                "",
                "(.history | arrays | .[] | {role: \"user\", content: .[0]}, {role: \
                 \"assistant\", content: .[1]}), {role: \"user\", content: ([.instruction, .input \
                 // \"\"] | map(select(. != \"\")) | join(\"\\n\\n\"))}, {role: \"assistant\", \
                 content: .output}",
            ),
            Form::Lists => (
                "select(.prompt[0].role != \"system\") | ",
                ".prompt[], .completion[]",
            ),
            Form::Texts => (
                "",
                "{role: \"user\", content: .prompt}, {role: \"assistant\", content: .completion}",
            ),
        };
        format!(
            "{{messages: [({unless}.system // \"\" | select(. != \"\") | {{role: \"system\", \
             content: .}}), {turns}], tools: (.tools | fromjson? // .)}} | del(.[] | select(. == \
             null or . == \"\"))"
        )
    }

    /// What of `row` the filter would lose or write wrongly.
    fn odd(self, row: &Json) -> Option<String> {
        let blank = |v: &Json| match v {
            Json::Null => true,
            Json::Str(s) => s.is_empty(),
            Json::Arr(all) => all.is_empty(),
            _ => false,
        };
        let filled = |name| row.get(name).filter(|v| !blank(v));
        if let (Form::Share, Some(Json::Arr(turns))) = (self, row.get("conversations")) {
            let known = ["from", "value", "role", "content"];
            for turn in turns {
                let Json::Obj(members) = turn else { continue };
                let other = |m: &&(String, Json)| !known.contains(&&m.0[..]) && !blank(&m.1);
                if let Some((name, _)) = members.iter().find(other) {
                    return Some(format!("a turn has {name:?}, which the command would lose"));
                }
            }
        }
        if matches!(self, Form::Lists | Form::Texts) {
            for name in ["input", "history"] {
                if filled(name).is_some() {
                    return Some(format!(
                        "it has \"{name}\" next to {}, and frugl cannot tell where that goes",
                        self.name()
                    ));
                }
            }
        }
        let text = |v: &Json| matches!(v, Json::Str(_));
        if self == Form::Alpaca {
            if filled("input").is_some_and(|v| !text(v)) {
                return Some("\"input\" is not a text".into());
            }
            let pair = |p: &Json| matches!(p, Json::Arr(p) if p.len() == 2 && p.iter().all(text));
            if filled("history")
                .is_some_and(|v| !matches!(v, Json::Arr(all) if all.iter().all(pair)))
            {
                return Some("\"history\" is not a list of [question, answer]".into());
            }
        }
        let tools = |v: &Json| match v {
            Json::Str(s) => matches!(Json::parse(s.as_bytes()), Ok(Json::Arr(_))),
            v => matches!(v, Json::Arr(_)),
        };
        if filled("tools").is_some_and(|v| !tools(v)) {
            return Some("\"tools\" is not a list".into());
        }
        let system = match row.get("system") {
            None | Some(Json::Null) => return None,
            Some(Json::Str(s)) if s.is_empty() => return None,
            Some(Json::Str(s)) if !s.trim().is_empty() => s,
            _ => return Some("\"system\" is blank or not a text".into()),
        };
        let first = match (self, row.get("conversations"), row.get("prompt")) {
            (Form::Share, Some(Json::Arr(all)), _) | (Form::Lists, _, Some(Json::Arr(all))) => {
                all.first()?
            }
            _ => return None,
        };
        let get = |a, b| first.get(a).or_else(|| first.get(b)).and_then(Json::as_str);
        (get("from", "role") == Some("system") && get("value", "content") != Some(system))
            .then(|| "it has two system messages that differ".into())
    }
}

/// The number of a line and what is wrong with it.
type OddLine = (usize, String);

/// What the rows of chats for another trainer have in place of `messages` and
/// the `jq` filter that writes them as `messages`, or the first line that it
/// would write wrongly and why. `None` if they are not all in one such format.
pub fn other_format<'a>(
    rows: impl IntoIterator<Item = (usize, &'a Json)>,
) -> Option<(&'static str, Result<String, OddLine>)> {
    let (mut form, mut odd) = (None, None);
    for (line, row) in rows {
        let this = Form::of(row)?;
        if *form.get_or_insert(this) != this {
            return None;
        }
        odd = odd.or_else(|| this.odd(row).map(|e| (line, e)));
    }
    let form = form?;
    Some((form.name(), odd.map_or_else(|| Ok(form.filter()), Err)))
}

/// Why a conversation whose replies all have weight 0 is refused.
pub const ALL_CONTEXT: &str = "every reply has `weight` 0, so there is nothing to learn. Give the \
                               reply to learn `weight` 1 or leave this conversation out";

/// The last reply of `messages` that the model learns and the messages
/// before it. What follows it is only context.
pub fn last_learned(messages: &[Message]) -> Option<(&Message, &[Message])> {
    let learned = |m: &Message| m.role == Role::Assistant && m.learned;
    let at = messages.iter().rposition(learned)?;
    Some((&messages[at], &messages[..at]))
}

/// Reads conversations from a JSONL file: one JSON object a line, with
/// `messages`, a list of objects with a `role` (`system`, `user`,
/// `assistant` or `tool`) and a `content` string, and `tools`, a list of
/// tools, if the replies call tools. A reply's `tool_calls` and `weight`
/// and a tool's result are as in OpenAI's fine-tuning files. Other members
/// of the object are ignored. Blank lines are skipped. Each conversation
/// needs a reply to train on. A user's message may have pictures.
pub fn read_chats(path: &Path) -> Result<Vec<Conversation>, String> {
    let bytes = crate::read_jsonl(path)
        .map_err(|e| format!("{}: {}", path.display(), crate::io_message(&e)))?;
    parse_shown_chats(&bytes).map_err(|e| format!("{}{e}", path.display()))
}

/// What `read` adds for the JSON value of each line of the JSONL text `bytes`,
/// which it also gets as bytes and with its number. An error starts with `:`
/// and the line it is on. `none` says that there was nothing to add.
fn each_line<T>(
    bytes: &[u8],
    none: &str,
    mut read: impl FnMut(usize, &[u8], Json, &mut Vec<T>) -> Result<(), String>,
) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    for (i, line) in bytes.split(|&b| b == b'\n').enumerate() {
        if !line.iter().all(u8::is_ascii_whitespace) {
            Json::parse(line)
                .and_then(|v| read(i + 1, line, v, &mut out))
                .map_err(|e| format!(":{}: {e}", i + 1))?;
        }
    }
    match out.is_empty() {
        true => Err(format!(": {none}")),
        false => Ok(out),
    }
}

/// The conversations of the JSONL text `bytes`. An error starts with `:`
/// and the line it is on.
pub fn parse_chats(bytes: &[u8]) -> Result<Vec<Conversation>, String> {
    parse_with(bytes, message_of)
}

/// As [`parse_chats`], with `read` for each message.
fn parse_with(
    bytes: &[u8],
    read: impl Fn(&Json) -> Result<Message, String>,
) -> Result<Vec<Conversation>, String> {
    each_line(bytes, "no conversations", |at, _, v, out| {
        let Some(Json::Arr(list)) = v.get("messages") else {
            if v.get("preferred_output").is_some() {
                return Err(PREFERENCE.into());
            }
            let mut what = "expected an object with `messages`, a list of messages".to_string();
            let lines = bytes.split(|&b| b == b'\n').enumerate();
            let rows: Vec<(usize, Json)> = lines
                .filter_map(|(i, line)| Some((i + 1, Json::parse(line).ok()?)))
                .collect();
            match other_format(rows.iter().map(|(line, row)| (*line, row))) {
                Some((has, Ok(filter))) => {
                    what += &format!(
                        ". This one has {has}. This writes such a file as `messages`:\n  \
                         jq -c '{filter}' OLD.jsonl > NEW.jsonl"
                    );
                }
                Some((_, Err((line, odd)))) => what += &format!(". On line {line} {odd}"),
                None => {}
            }
            return Err(what);
        };
        let tools = v.get("tools").map_or(Ok(Vec::new()), tools_of);
        let tools = tools?;
        let mut messages = Vec::with_capacity(list.len());
        for (k, m) in list.iter().enumerate() {
            messages.push(read(m).map_err(|e| format!("message {}: {e}", k + 1))?);
        }
        if !messages.iter().any(|m| m.role == Role::Assistant) {
            return Err("no assistant message to train on".into());
        }
        if last_learned(&messages).is_none() {
            return Err(ALL_CONTEXT.into());
        }
        out.push(Conversation {
            line: at,
            messages,
            tools,
        });
        Ok(())
    })
}

/// As [`parse_chats`], and the messages of the user may have pictures.
pub fn parse_shown_chats(bytes: &[u8]) -> Result<Vec<Conversation>, String> {
    parse_with(bytes, message_with_pictures)
}

/// Whether the JSON object `v` is a line of a preference file: OpenAI's,
/// with `preferred_output`, or TRL's, with `chosen`.
fn is_preference(v: &Json) -> bool {
    v.get("messages").is_none()
        && (v.get("preferred_output").is_some() || v.get("chosen").is_some())
}

/// Reads a `.jsonl` file of conversations, as [`read_chats`] does, or of
/// preference pairs, as [`parse_pairs`] does. Its first line that is not
/// blank says which. Gives the conversations, whose messages may have
/// pictures, and whether they come in pairs, which have none.
pub fn read_conversations(path: &Path) -> Result<(Vec<Conversation>, bool), String> {
    let bytes = crate::read_jsonl(path)
        .map_err(|e| format!("{}: {}", path.display(), crate::io_message(&e)))?;
    let first = bytes
        .split(|&b| b == b'\n')
        .find(|l| !l.iter().all(u8::is_ascii_whitespace));
    let pairs = first
        .and_then(|l| Json::parse(l).ok())
        .is_some_and(|v| is_preference(&v));
    let c = match pairs {
        true => parse_pairs(&bytes),
        false => parse_shown_chats(&bytes),
    };
    let c = c.map_err(|e| format!("{}{e}", path.display()))?;
    Ok((c, pairs))
}

/// The messages of the JSON list `v`, named `what` in errors.
fn messages_of(v: Option<&Json>, what: &str) -> Result<Vec<Message>, String> {
    let Some(Json::Arr(list)) = v else {
        return Err(format!("`{what}` is not a list of messages"));
    };
    (list.iter().enumerate())
        .map(|(k, m)| message_of(m).map_err(|e| format!("`{what}` message {}: {e}", k + 1)))
        .collect()
}

/// The preference pairs of the JSONL text `bytes`, each as two
/// conversations in a row: the one that ends with the chosen reply, then
/// the one that ends with the rejected reply. A line is either OpenAI's,
/// `{"input": {"messages": [...]}, "preferred_output": [...],
/// "non_preferred_output": [...]}`, or TRL's, `{"chosen": [...],
/// "rejected": [...]}`. In TRL's, `chosen` and `rejected` are whole
/// conversations, or only the replies after a `prompt`. A `prompt` is a
/// list of messages or a string, the user's message. After a string,
/// `chosen` and `rejected` may also be the texts of the replies, and a
/// whole conversation must start with the prompt. After a list it must hold
/// the messages of the list in their order. Each conversation must end with
/// a reply to learn. An error starts with `:` and the line it is on.
pub fn parse_pairs(bytes: &[u8]) -> Result<Vec<Conversation>, String> {
    each_line(bytes, "no preference pairs", |at, _, v, out| {
        if !is_preference(&v) {
            return Err(
                "expected a preference pair, with `preferred_output` and `non_preferred_output` \
                 or with `chosen` and `rejected`, as on the first line"
                    .into(),
            );
        }
        let (start, tools, keys) = match v.get("preferred_output") {
            Some(_) => {
                let input = v.get("input");
                let start = messages_of(input.and_then(|i| i.get("messages")), "input.messages");
                let tools = input.and_then(|i| i.get("tools"));
                (start, tools, ["preferred_output", "non_preferred_output"])
            }
            None => {
                let start = match v.get("prompt") {
                    None => Ok(Vec::new()),
                    Some(p @ Json::Arr(_)) => messages_of(Some(p), "prompt"),
                    Some(Json::Str(p)) => Ok(vec![Message::new(Role::User, p)]),
                    Some(_) => Err("`prompt` is neither a string nor a list of messages".into()),
                };
                (start, v.get("tools"), ["chosen", "rejected"])
            }
        };
        let start = start?;
        let tools = tools.map_or(Ok(Vec::new()), tools_of)?;
        let prompt_text = matches!(v.get("prompt"), Some(Json::Str(_)));
        for key in keys {
            let mut messages = match v.get(key) {
                // TRL's standard format: the text of the reply.
                Some(Json::Str(reply)) if !start.is_empty() => {
                    vec![Message::new(Role::Assistant, reply)]
                }
                Some(Json::Str(_)) => {
                    return Err(format!("`{key}` is text and needs a `prompt` before it"));
                }
                list => messages_of(list, key)?,
            };
            // A `prompt` string comes before replies alone. A list that
            // starts with the question holds the whole conversation, so
            // its first message must be the same as the prompt.
            let whole = messages.first().is_some_and(|m| m.role != Role::Assistant);
            if prompt_text && whole && messages[0].content != start[0].content {
                return Err(format!(
                    "`prompt` is not the first message of `{key}`. Give `{key}` the replies \
                     alone or the whole conversation that starts with the prompt"
                ));
            }
            let joined = key.ends_with("output");
            // One of the two may say with a weight that it is not learned.
            let same = |a: &Message, b: &Message| {
                (a.role, &a.content, &a.tool_calls) == (b.role, &b.content, &b.tool_calls)
            };
            let mut rest = messages.iter();
            if whole && !joined && !prompt_text && !start.iter().all(|m| rest.any(|n| same(m, n))) {
                return Err(format!(
                    "`{key}` leaves out a message of `prompt`. Give `{key}` the replies alone, \
                     from the assistant's first, or the whole conversation that starts with the \
                     prompt"
                ));
            }
            if joined || !whole && !start.is_empty() {
                messages.splice(0..0, start.iter().cloned());
            }
            if messages.last().map(|m| m.role) != Some(Role::Assistant) {
                return Err(format!("`{key}` does not end with a reply"));
            }
            if last_learned(&messages).is_none() {
                return Err(ALL_CONTEXT.into());
            }
            out.push(Conversation {
                line: at,
                messages,
                tools: tools.clone(),
            });
        }
        Ok(())
    })
}

/// A prompt from a JSONL file: the messages that a reply follows.
#[derive(Clone, PartialEq, Debug)]
pub struct Prompt {
    /// The line of the file it is on, from 1.
    pub line: usize,
    /// The messages, the last one from the user.
    pub messages: Vec<Message>,
    /// The line's `id`, a string or a number, if it has one.
    pub id: Option<Json>,
    /// The line as it is, the task that a reward command reads.
    pub task: String,
}

/// Reads prompts from a JSONL file: one JSON object a line, with either
/// `messages`, as [`read_chats`] reads them, that end with a user message,
/// or a `prompt` string, which is one user message. An `id` must be a
/// string or a number. Other members of the object are ignored. Blank
/// lines are skipped.
pub fn read_prompts(path: &Path) -> Result<Vec<Prompt>, String> {
    let bytes = crate::read_jsonl(path)
        .map_err(|e| format!("{}: {}", path.display(), crate::io_message(&e)))?;
    parse_prompts(&bytes).map_err(|e| format!("{}{e}", path.display()))
}

/// The prompts of the JSONL text `bytes`. An error starts with `:` and
/// the line it is on.
pub fn parse_prompts(bytes: &[u8]) -> Result<Vec<Prompt>, String> {
    each_line(bytes, "no prompts", |at, line, v, out| {
        let messages = match (v.get("messages"), v.get("prompt")) {
            (Some(_), Some(_)) => return Err("has both `messages` and `prompt`".into()),
            (Some(Json::Arr(list)), None) => {
                let mut messages = Vec::with_capacity(list.len());
                for (k, m) in list.iter().enumerate() {
                    let m = message_of(m).map_err(|e| format!("message {}: {e}", k + 1))?;
                    messages.push(m);
                }
                messages
            }
            (None, Some(Json::Str(p))) => vec![Message::new(Role::User, p)],
            (Some(_), None) => return Err("`messages` is not a list of messages".into()),
            (None, Some(_)) => return Err("`prompt` is not a string".into()),
            (None, None) => {
                return Err(
                    "expected an object with `messages`, a list of messages, or a `prompt` string"
                        .into(),
                );
            }
        };
        if messages.last().map(|m| m.role) != Some(Role::User) {
            return Err("the last message is not from the user".into());
        }
        let id = match v.get("id") {
            None => None,
            Some(id @ (Json::Str(_) | Json::Num(_))) => Some(id.clone()),
            Some(_) => return Err("`id` is not a string or a number".into()),
        };
        out.push(Prompt {
            line: at,
            messages,
            id,
            task: String::from_utf8_lossy(line).trim().to_string(),
        });
        Ok(())
    })
}

/// The message of the JSON object `m`, as OpenAI writes it. Qwen3's
/// template writes neither the call that a tool's result answers nor the
/// tool's name. Inkling 2's writes the name.
pub fn message_of(m: &Json) -> Result<Message, String> {
    let Json::Obj(members) = m else {
        return Err("not an object with a role and content".into());
    };
    let role = m.get("role").and_then(Json::as_str);
    let role = role.ok_or("no `role` string")?;
    let role = Role::parse(role).ok_or_else(|| {
        let fix = match role {
            "developer" => ". Write it as \"system\"",
            "function" => ". It is the older form of \"tool\". Leave this conversation out",
            _ => "",
        };
        let role = start_of(role);
        format!("the role {role:?} is not system, user, assistant or tool{fix}")
    })?;
    let known: &[&str] = match role {
        Role::Assistant => &["role", "content", "tool_calls", "weight"],
        Role::Tool => &["role", "content", "tool_call_id", "name"],
        _ => &["role", "content"],
    };
    if let Some((key, _)) = members.iter().find(|(k, _)| !known.contains(&k.as_str())) {
        let fix = match key.as_str() {
            "function_call" => "It is the older form of `tool_calls`. Leave this conversation out",
            _ => "Remove it",
        };
        return Err(format!(
            "`{key}` is not supported in a message of the role \"{}\". {fix}",
            role.name()
        ));
    }
    let tool_calls = match m.get("tool_calls") {
        Some(Json::Arr(calls)) => (calls.iter().enumerate())
            .map(|(i, c)| tool_call(c).map_err(|e| format!("tool call {}: {e}", i + 1)))
            .collect::<Result<_, _>>()?,
        Some(_) => return Err("`tool_calls` is not a list".into()),
        None => Vec::new(),
    };
    let id = |v: &Json, key: &str| v.get(key).and_then(Json::as_str).map(str::to_string);
    let call_ids = match (role, m.get("tool_calls")) {
        (Role::Tool, _) => id(m, "tool_call_id").into_iter().collect(),
        (_, Some(Json::Arr(calls))) => calls.iter().filter_map(|c| id(c, "id")).collect(),
        _ => Vec::new(),
    };
    let learned = match m.get("weight").map(Json::as_f64) {
        None | Some(Some(1.0)) => true,
        Some(Some(0.0)) => false,
        Some(_) => {
            return Err(
                "`weight` must be 0 or 1: 0 for a reply that is only context and 1 for one to learn"
                    .into(),
            );
        }
    };
    let content = match m.get("content") {
        Some(Json::Str(s)) => s.clone(),
        // A reply that only calls tools may have no content.
        None if !tool_calls.is_empty() => String::new(),
        Some(Json::Arr(parts)) => return Err(content_parts(parts)),
        _ => return Err("no `content` string".into()),
    };
    Ok(Message {
        role,
        content,
        pictures: Vec::new(),
        tool_calls,
        call_ids,
        name: id(m, "name"),
        learned,
    })
}

/// How a picture is written in a conversation to train on.
const PICTURE: &str = r#"{"type": "image_url", "image_url": {"url": "page.png"}}"#;

/// As [`message_of`], for a message to train on. That of a user may have
/// pictures: its `content` is then a list of parts, each a text or the path
/// of a picture file.
fn message_with_pictures(m: &Json) -> Result<Message, String> {
    let (Json::Obj(members), Some(Json::Arr(parts))) = (m, m.get("content")) else {
        return message_of(m);
    };
    let kind = |p: &Json| p.get("type").and_then(Json::as_str) == Some("text");
    if parts.iter().all(kind) {
        return message_of(m);
    }
    let (mut content, mut pictures) = (String::new(), Vec::new());
    for (k, p) in parts.iter().enumerate() {
        let err = |e: String| format!("part {} of `content`: {e}", k + 1);
        match p.get("type").and_then(Json::as_str) {
            Some("text") => {
                let text = p.get("text").and_then(Json::as_str);
                content += text.ok_or_else(|| err("no `text` string".into()))?;
            }
            Some("image_url") => {
                let url = p.get("image_url").and_then(|u| u.get("url"));
                let url = url.and_then(Json::as_str).filter(|u| !u.is_empty());
                let url = url.ok_or_else(|| err(format!("no path. Write {PICTURE}")))?;
                if url.starts_with("data:") || url.contains("://") {
                    return Err(err(format!(
                        "frugl trains on picture files. Save this one and write its path from \
                         the folder of this file, as in {PICTURE}"
                    )));
                }
                pictures.push((content.len(), url.to_string()));
            }
            kind => {
                return Err(err(format!(
                    "the type {:?} is neither \"text\" nor \"image_url\". Write a picture as \
                     {PICTURE}",
                    kind.unwrap_or("")
                )));
            }
        }
    }
    let members = members.iter().map(|(k, v)| match k.as_str() {
        "content" => (k.clone(), Json::Str(content.clone())),
        _ => (k.clone(), v.clone()),
    });
    let mut message = message_of(&Json::Obj(members.collect()))?;
    if message.role != Role::User && !pictures.is_empty() {
        return Err(format!(
            "a message of the role \"{}\" has a picture. Move it to a user message",
            message.role.name()
        ));
    }
    message.pictures = pictures;
    Ok(message)
}

/// Why a `content` that is a list of `parts` is refused.
fn content_parts(parts: &[Json]) -> String {
    let kinds = parts.iter().map(|p| p.get("type").and_then(Json::as_str));
    match kinds.flatten().find(|&kind| kind != "text") {
        Some(kind @ "image_url") => format!(
            "`content` has a part of the type \"{kind}\" and only text works here. `frugl train` \
             learns from pictures with the program that `frugl new MODEL --chat --images` writes"
        ),
        Some(kind) => format!(
            "`content` has a part of the type \"{kind}\" and frugl learns only from text. Leave \
             this conversation out"
        ),
        None => "`content` is a list of parts. Write their text as one string".into(),
    }
}

/// The tools of the JSON list `v`, as [`Template::render`] takes them.
pub fn tools_of(v: &Json) -> Result<Vec<String>, String> {
    match v {
        Json::Arr(list) => (list.iter())
            .map(|t| match t {
                Json::Obj(_) => Ok(t.tojson()),
                _ => Err("`tools` is not a list of objects".to_string()),
            })
            .collect(),
        _ => Err("`tools` is not a list of objects".into()),
    }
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
    pub rows: Rows,
    /// The lines of the conversations that were longer than `T + 1`
    /// tokens and were cut.
    pub cut: Vec<usize>,
    /// The lines of the conversations left out because no reply starts
    /// in their first `T + 1` tokens.
    pub dropped: Vec<usize>,
    /// The tokens of the longest conversation before it was cut.
    pub longest: usize,
    /// Whether the conversations are preference pairs: 2i ends with the
    /// chosen reply and 2i + 1 with the rejected one. A batch then holds
    /// whole pairs, in rows 2i and 2i + 1.
    pub paired: bool,
    /// What the model reads for each picture file of the conversations.
    pub(crate) seen: HashMap<String, Arc<Picture>>,
}

impl Chats {
    pub fn new(file: String, conversations: Vec<Conversation>) -> Chats {
        Chats {
            file,
            conversations,
            rows: Rows::default(),
            cut: Vec::new(),
            dropped: Vec::new(),
            longest: 0,
            paired: false,
            seen: HashMap::new(),
        }
    }

    /// The preference pairs `conversations`, as [`parse_pairs`] gives them.
    pub fn pairs(file: String, conversations: Vec<Conversation>) -> Chats {
        Chats {
            paired: true,
            ..Chats::new(file, conversations)
        }
    }

    /// Whether the conversations have been made into tokens.
    pub fn ready(&self) -> bool {
        !self.rows.is_empty()
    }

    /// Makes the rows of batches of `t` tokens from the conversations with
    /// `tk` and its chat template. Every token must be below `classes`.
    pub fn tokenize(
        &mut self,
        tk: &Tokenizer,
        template: &Told,
        t: usize,
        classes: usize,
    ) -> Result<(), String> {
        let file = &self.file;
        let end = template.end();
        let pad = tk
            .added(end)
            .ok_or_else(|| format!("tokenizer.json has no token {end}"))?;
        let (mut rows, mut cut, mut dropped) = (Vec::new(), Vec::new(), Vec::new());
        let mut longest = 0;
        // A pair is kept or left out as a whole.
        let unit = if self.paired { 2 } else { 1 };
        for group in self.conversations.chunks(unit) {
            let mut kept = Vec::with_capacity(unit);
            for c in group {
                let line = c.line;
                let (mut tokens, mut marks) = template
                    .row_tokens(tk, &c.messages, &c.tools)
                    .map_err(|e| format!("{file}:{line}: {e}"))?;
                let files = c.messages.iter().flat_map(|m| &m.pictures);
                let seen: Option<Vec<_>> = files.map(|(_, f)| self.seen.get(f).cloned()).collect();
                let seen =
                    seen.ok_or_else(|| format!("{file}:{line}: its picture was not read"))?;
                let mut placed = Vec::new();
                if !seen.is_empty() {
                    (tokens, placed) = (template.place(tk, tokens, &seen))
                        .map_err(|e| format!("{file}:{line}: {e}"))?;
                    // The one token of a picture became as many as it has.
                    for p in &placed {
                        let more = std::iter::repeat_n(false, p.picture.tokens());
                        marks.splice(p.start..=p.start, more);
                    }
                }
                if let Some(&k) = tokens.iter().find(|&&k| k as usize >= classes) {
                    return Err(format!(
                        "{file}:{line}: token {k}, but the loss has {classes} classes"
                    ));
                }
                longest = longest.max(tokens.len());
                if tokens.len() > t + 1 {
                    tokens.truncate(t + 1);
                    marks.truncate(t + 1);
                    if cut.last() != Some(&line) {
                        cut.push(line);
                    }
                }
                kept.push(((tokens, marks), placed));
            }
            // The first token is never a target.
            if kept
                .iter()
                .any(|((_, marks), _)| !marks[1..].contains(&true))
            {
                dropped.push(group[0].line);
                continue;
            }
            rows.extend(kept);
        }
        if rows.is_empty() {
            return Err(format!(
                "{file}: no conversation has a reply in its first T + 1 = {} tokens",
                t + 1
            ));
        }
        let (rows, pictures) = rows.into_iter().unzip();
        self.rows = Rows {
            rows,
            pictures,
            pad,
            paired: self.paired,
        };
        (self.cut, self.dropped) = (cut, dropped);
        self.longest = longest;
        Ok(())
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

impl Template {
    /// The tokens that end a reply: those that end a document and the
    /// token that ends a message.
    pub fn stops(&self, tk: &Tokenizer) -> Result<Vec<u32>, String> {
        let end = tk.added(self.end());
        let end = end.ok_or_else(|| format!("tokenizer.json has no token {}", self.end()))?;
        let mut stops = tk.stops.clone();
        stops.push(end);
        Ok(stops)
    }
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
    template: &'t Told,
    system: Option<String>,
    /// The messages after the system message, to write the conversation
    /// again when it no longer fits.
    messages: Vec<Message>,
    /// The pictures of the messages, in order.
    pictures: Vec<Arc<Picture>>,
    /// How many of them, the last ones, belong to the next message.
    shown: usize,
    /// The tokens of the conversation that the model has read or written.
    context: Context,
    /// The tokens that end a reply.
    stops: Vec<u32>,
    rng: crate::Rng,
    draw: Draw,
}

impl<'t> Dialog<'t> {
    pub(crate) fn new(
        tk: &'t Tokenizer,
        template: &'t Told,
        system: Option<String>,
        context: Context,
        temperature: f64,
        seed: u64,
        max: usize,
    ) -> Result<Dialog<'t>, String> {
        let draw = Draw::new(temperature, max);
        draw.check()?;
        let system = system.or(template.learned.system.clone());
        Ok(Dialog {
            tk,
            template,
            system: system.map(|s| template.plain(tk, Role::System, &s)),
            messages: Vec::new(),
            pictures: Vec::new(),
            shown: 0,
            context,
            stops: template.stops(tk)?,
            rng: crate::Rng(seed),
            draw,
        })
    }

    /// The tokens of the conversation from the system message to the end of
    /// `messages`, then the start of a reply, with `pictures` and where
    /// those are.
    fn whole(
        &self,
        messages: &[Message],
        pictures: &[Arc<Picture>],
    ) -> Result<(Vec<u32>, Vec<Placed>), String> {
        let system = (self.system.as_deref()).map(|s| Message::new(Role::System, s));
        let all: Vec<Message> = system.into_iter().chain(messages.iter().cloned()).collect();
        if let Some(parts) = self.template.parts(&all, &[], true) {
            return Ok((qwen4::tokens(self.tk, &parts?)?.0, Vec::new()));
        }
        let pieces = self.template.render(&all, &[], true)?;
        let text: String = pieces.into_iter().map(|p| p.0).collect();
        self.encode(&text, pictures)
    }

    /// Starts the conversation over.
    pub fn reset(&mut self) {
        self.messages.clear();
        self.pictures.clear();
        self.shown = 0;
        self.context.reset();
    }

    /// Puts `picture` at the start of the next message, after those that
    /// were shown since the last one.
    pub fn show(&mut self, picture: Arc<Picture>) -> Result<(), String> {
        if self.template.picture().is_none() {
            return Err(NO_PICTURES.into());
        }
        self.pictures.push(picture);
        self.shown += 1;
        Ok(())
    }

    /// The number of pictures in `messages`.
    fn count(&self, messages: &[Message]) -> usize {
        let Some((_, token)) = self.template.picture() else {
            return 0;
        };
        (messages.iter())
            .map(|m| m.content.matches(token).count())
            .sum()
    }

    /// The tokens of `text`, which has `pictures`, and where those are.
    fn encode(
        &self,
        text: &str,
        pictures: &[Arc<Picture>],
    ) -> Result<(Vec<u32>, Vec<Placed>), String> {
        let tokens = (self.tk.encoder().encode(text))
            .map_err(|c| format!("the message has {c:?}, which the tokenizer has no token for"))?;
        self.template.place(self.tk, tokens, pictures)
    }

    /// Puts the user's `message`, which has the last `shown` pictures, and the
    /// start of a reply in the context. Returns how many of the oldest
    /// messages it left out to make room.
    fn enter(&mut self, message: Message, shown: usize) -> Result<usize, String> {
        // The end of the reply before, this message and the start of the
        // reply, which transformers writes the same way. The first turn
        // starts the conversation, with the system message. When the
        // system message moves to this message, the turn is the whole
        // conversation, which the model reads from where it differs. So it is
        // after a reply of Nemotron 3 with reasoning, which the template now
        // writes in another way than the model did.
        let thought = |m: &Message| m.content.contains("<think>") || m.content.contains("</think>");
        let again = self.system.is_some() && self.template.moves_system()
            || matches!(**self.template, Template::Nemotron3 { .. })
                && self.messages.last().is_some_and(thought);
        let (turn, pictures) = match self.messages.is_empty() || again {
            true => {
                let all = [&self.messages[..], std::slice::from_ref(&message)].concat();
                self.whole(&all, &self.pictures)?
            }
            false => match self.template.apart(&message) {
                Some(parts) => {
                    let mut turn = vec![qwen4::own(self.template.close())];
                    turn.extend(parts?);
                    turn.push(qwen4::own(self.template.reply()));
                    (qwen4::tokens(self.tk, &turn)?.0, Vec::new())
                }
                None => {
                    let mut turn = self.template.close().to_string();
                    turn.extend(self.template.message(&message).into_iter().map(|p| p.0));
                    turn += self.template.reply();
                    self.encode(&turn, &self.pictures[self.pictures.len() - shown..])?
                }
            },
        };
        self.messages.push(message);
        let size = self.context.size();
        if again && turn.len() < size {
            self.context.reuse_with(&turn, pictures);
            return Ok(0);
        }
        if !again && self.context.tokens().len() + turn.len() < size {
            self.context.append_with(&turn, pictures);
            return Ok(0);
        }
        // Leave out the oldest exchanges until the rest fits with room for
        // a reply.
        let mut dropped = 0;
        loop {
            let gone = self.count(&self.messages[..dropped]);
            let (tokens, pictures) =
                self.whole(&self.messages[dropped..], &self.pictures[gone..])?;
            if tokens.len() < size {
                self.context.reset();
                self.context.append_with(&tokens, pictures);
                self.messages.drain(..dropped);
                self.pictures.drain(..gone);
                return Ok(dropped);
            }
            if dropped + 1 == self.messages.len() {
                return Err(format!(
                    "the message takes {} tokens with the chat template and the model reads at most {}. \
                     Make it shorter or add --context {}, which also has room for a reply",
                    tokens.len(),
                    size - 1,
                    (tokens.len() + 64).next_multiple_of(64)
                ));
            }
            dropped += 2;
        }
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
        // Its pictures come before its text.
        let mark = self.template.picture().map_or("", |p| p.0);
        let shown = std::mem::take(&mut self.shown);
        let text = self.template.plain(self.tk, Role::User, text);
        let message = Message::new(Role::User, &(mark.repeat(shown) + &text));
        let before = self.messages.len();
        let dropped = match self.enter(message, shown) {
            Ok(dropped) => dropped,
            Err(e) => {
                self.messages.truncate(before);
                self.pictures.truncate(self.pictures.len() - shown);
                return Err(e);
            }
        };
        let start = self.context.tokens().len();
        // Qwen3's template writes this reply without its think block once
        // the user answers, so the next turn reads the reply again from
        // where the block started.
        let block = self.encode(self.template.think_block(), &[])?.0;
        // A tokenizer can have a token that starts before the block.
        let block = match self.context.tokens()[..start].ends_with(&block) {
            true => block.len(),
            false => 0,
        };
        if block > 0 {
            self.context.leave_at(start - block);
        }
        let mut text = Utf8::default();
        let mut lead = Lead::new(self.template.lead());
        let (end, _) = self.context.generate(
            logits,
            cache,
            &self.draw,
            &self.stops,
            &mut self.rng,
            &mut |k, _| {
                out(&lead.push(&text.push(&self.tk.tokens[k as usize])));
                true
            },
        )?;
        out(&lead.push(&text.finish()));
        out(&lead.finish());
        let tokens = self.context.tokens()[start..].to_vec();
        let reply = self.tk.decode(&tokens);
        let lead = self.template.lead();
        let reply = reply.strip_prefix(lead).unwrap_or(&reply).to_string();
        if block > 0 {
            self.context.truncate(start - block);
            self.context.append(&tokens);
        }
        // A reply shows no picture, so its text may not stand for one.
        let kept = match self.template.picture() {
            Some((_, token)) => {
                let (first, rest) = token.split_at(1);
                reply.replace(token, &format!("{first} {rest}"))
            }
            None => reply.clone(),
        };
        self.messages.push(Message::new(Role::Assistant, &kept));
        Ok(Reply {
            text: reply,
            tokens,
            end,
            dropped,
        })
    }
}

/// Text that arrives a part at a time, given back without `lead` at its
/// start.
pub struct Lead {
    lead: &'static str,
    /// The text so far while it may still be the start of `lead`.
    held: String,
    done: bool,
}

impl Lead {
    pub fn new(lead: &'static str) -> Lead {
        Lead {
            lead,
            held: String::new(),
            done: false,
        }
    }

    /// Adds `text` and takes what follows the lead so far.
    pub fn push(&mut self, text: &str) -> String {
        if self.done {
            return text.to_string();
        }
        self.held += text;
        if self.held.len() < self.lead.len() && self.lead.starts_with(&self.held) {
            return String::new();
        }
        self.done = true;
        let held = std::mem::take(&mut self.held);
        match held.strip_prefix(self.lead) {
            Some(rest) => rest.to_string(),
            None => held,
        }
    }

    /// The text held back, which ended before the lead did.
    pub fn finish(&mut self) -> String {
        self.done = true;
        std::mem::take(&mut self.held)
    }
}

/// Bytes that arrive a token at a time, given back as text once they form
/// whole characters.
#[derive(Default)]
pub struct Utf8(Vec<u8>);

impl Utf8 {
    /// Adds `bytes` and takes the text of the whole characters so far.
    /// Bytes that can never be UTF-8 become U+FFFD.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.0.extend_from_slice(bytes);
        // A character cut off at the end waits for the bytes that finish it.
        let rest = (self.0.utf8_chunks().last()).map_or(0, |last| {
            let cut = last.invalid();
            match std::str::from_utf8(cut).map_err(|e| e.error_len()) {
                Err(None) => cut.len(),
                _ => 0,
            }
        });
        let whole = self.0.len() - rest;
        let text = String::from_utf8_lossy(&self.0[..whole]).into_owned();
        self.0.drain(..whole);
        text
    }

    /// The text of the bytes that are left.
    pub fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.0).into_owned();
        self.0.clear();
        text
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Conversations and what transformers made of them, written by
    /// `tests/chat_reference.py`. The last are of Mistral's library, written by
    /// `tests/tekken_reference.py`.
    const GOLDEN: [&str; 12] = [
        include_str!("../tests/chat_golden.json"),
        include_str!("../tests/chat_golden_2.json"),
        include_str!("../tests/chat_golden_nemotron3.json"),
        include_str!("../tests/chat_golden_granite.json"),
        include_str!("../tests/chat_golden_smollm3.json"),
        include_str!("../tests/chat_golden_olmo2.json"),
        include_str!("../tests/chat_golden_minicpm5.json"),
        include_str!("../tests/chat_golden_gemma4.json"),
        include_str!("../tests/chat_golden_inkling2.json"),
        include_str!("../tests/chat_golden_zaya.json"),
        include_str!("../tests/chat_golden_agnes.json"),
        include_str!("../tests/chat_golden_tekken.json"),
    ];

    const QWEN4: Template = Template::Qwen4 { identity: None };

    fn parse(text: &str, tk: &Tokenizer) -> Result<Template, String> {
        Told::parse(text, tk).map(|t| (*t).clone())
    }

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
            "Qwen2.5-VL-3B-Instruct" => Template::ChatMl {
                system: Some("You are a helpful assistant.".into()),
            },
            "Qwen3-VL-2B-Instruct" => Template::Qwen3Vl,
            "Llama-3.2-1B-Instruct" => Template::Llama3 {
                date: Some("26 Jul 2024".into()),
            },
            "Meta-Llama-3-8B-Instruct" => Template::Llama3 { date: None },
            "Qwen3-0.6B" => Template::Qwen3,
            "Qwen3.5-0.8B" => Template::Qwen3_5 { json: false },
            "Qwen3.6-27B" => Template::Qwen3_5 { json: true },
            "Qwen3.8-27B" => Template::Qwen3_8,
            "Qwen4-35B-A3B" => QWEN4,
            "Agnes-3.1-Flash" => {
                let text = include_str!("../tests/chat_templates/Agnes-3.1-Flash.jinja");
                let identity = qwen4::identity(text);
                assert!(
                    identity
                        .as_ref()
                        .is_some_and(|s| s.starts_with("You are Agnes 3.1"))
                );
                Template::Qwen4 { identity }
            }
            "Inkling-2-Mini" => Template::Inkling2,
            "ZAYA1.5-8B-Diffusion" => Template::Zaya,
            "gemma-3-270m-it" => Template::Gemma3,
            "gemma-4-E4B-it-MLX-4bit" => Template::Gemma4 {
                thought: false,
                ends: true,
            },
            "gemma-4-E2B-it" => Template::Gemma4 {
                thought: false,
                ends: false,
            },
            "Nanbeige4.3-3B" => Template::Nanbeige {
                system: "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。".into(),
            },
            "LFM3-1.7B" => Template::Lfm3,
            "MiniCPM5-1B" => Template::MiniCpm5 { blocks: false },
            "MiniCPM5-2B" => Template::MiniCpm5 { blocks: true },
            "granite-3.3-2b-instruct" => Template::Granite3,
            "granite-4.2-3b" => Template::Nemotron3 {
                trims: true,
                keeps: false,
                json: true,
            },
            "SmolLM3-3B" => Template::SmolLm3,
            "OLMo-2-0425-1B-Instruct" => Template::Olmo2,
            "gemma-4-12B-it" => Template::Gemma4 {
                thought: true,
                ends: false,
            },
            "Mistral-7B-Instruct-v0.3" => Template::Mistral,
            "Muse-Glimmer-1.5-30B" => Template::MuseGlimmer,
            "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16" => Template::Nemotron3 {
                trims: false,
                keeps: false,
                json: false,
            },
            "NVIDIA-Nemotron-3-Nano-4B-BF16" => Template::Nemotron3 {
                trims: true,
                keeps: false,
                json: false,
            },
            "Nemotron-Labs-Cascade-3-30B-A3B" => Template::Nemotron3 {
                trims: true,
                keeps: true,
                json: false,
            },
            "tekken" => Template::Tekken {
                effort: "high".into(),
            },
            m => panic!("no template for {m}"),
        }
    }

    /// A case of the golden file: the messages, the tools, whether a reply
    /// starts after them, and transformers' text, tokens and mask, or the
    /// error that frugl gives for the exception the template raised.
    type Case = (
        Vec<Message>,
        Vec<String>,
        bool,
        Result<(String, Vec<u32>, Vec<bool>), String>,
    );

    /// Each model's name and cases.
    fn golden() -> Vec<(String, Vec<Case>)> {
        let models = GOLDEN.iter().flat_map(|g| {
            let g = Json::parse(g.as_bytes()).unwrap();
            list(g.get("models").unwrap()).to_vec()
        });
        fn list(v: &Json) -> &[Json] {
            match v {
                Json::Arr(a) => a,
                _ => panic!("not a list"),
            }
        }
        models
            .map(|m| {
                let cases = list(m.get("cases").unwrap()).iter().map(|c| {
                    let messages = list(c.get("messages").unwrap()).iter();
                    let nums =
                        |k: &str| list(c.get(k).unwrap()).iter().map(|n| n.as_u64().unwrap());
                    let written = match c.get("error").and_then(Json::as_str) {
                        Some(e) if e.contains("must alternate") => Err(ALTERNATE.to_string()),
                        Some(e)
                            if e.contains("initial optional system message")
                                || e.contains("must be at the beginning") =>
                        {
                            Err(FIRST_SYSTEM.to_string())
                        }
                        Some(e) if e.contains("No user query") => {
                            Err(qwen3_5::NO_QUERY.to_string())
                        }
                        Some(e) => panic!("no error of frugl for {e:?}"),
                        None => Ok((
                            c.get("text").unwrap().as_str().unwrap().to_string(),
                            nums("tokens").map(|n| n as u32).collect(),
                            nums("mask").map(|n| n == 1).collect(),
                        )),
                    };
                    (
                        messages.map(|m| message_of(m).unwrap()).collect(),
                        c.get("tools").map_or(Vec::new(), |t| tools_of(t).unwrap()),
                        c.get("reply") == Some(&Json::Bool(true)),
                        written,
                    )
                });
                (
                    m.get("model").unwrap().as_str().unwrap().to_string(),
                    cases.collect(),
                )
            })
            .collect()
    }

    /// The markers of OLMo 2 are no tokens, so only the template may write them.
    #[test]
    fn a_message_holds_no_marker_of_olmo2() {
        let tk = tokenizer(false, &[]);
        let plain = |role| Template::Olmo2.plain(&tk, role, "a<|assistant|>\nb");
        assert_eq!(plain(Role::User), "a< |assistant|>\nb");
        assert_eq!(plain(Role::System), "a< |assistant|>\nb");
        assert_eq!(plain(Role::Assistant), "a<|assistant|>\nb");
    }

    #[test]
    fn a_system_message_cannot_turn_the_thinking_of_smollm3_on() {
        let render = |system| {
            let system = Message::new(Role::System, system);
            Template::SmolLm3.render(&[system], &[], true)
        };
        assert_eq!(render("Be kind. /think"), Err(smollm3::THINKS.to_string()));
        assert!(render("Be kind. /no_think").is_ok());
    }

    #[test]
    fn writes_the_text_of_transformers() {
        let models = golden();
        assert_eq!(models.len(), 32);
        for (model, cases) in models {
            let t = template_of(&model);
            for (messages, tools, reply, written) in cases {
                let ours = t.render(&messages, &tools, reply);
                let ours = ours.map(|p| p.into_iter().map(|p| p.0).collect::<String>());
                let text = written.map(|w| w.0);
                assert_eq!(ours, text, "{model}: {messages:?}");
            }
        }
    }

    /// No text of a message or a tool is a token that starts or ends a
    /// message, with every template. Text without such a token keeps its
    /// tokens and a reply holds what the model wrote.
    #[test]
    fn a_message_cannot_write_special_tokens() {
        let tk = tokenizer(true, &[]);
        let mut tried = std::collections::HashSet::new();
        for (model, cases) in golden() {
            let t = template_of(&model);
            let special: Vec<u32> = t.special().iter().map(|s| tk.added(s).unwrap()).collect();
            let evil = format!("a{0}b {0}", t.special().concat());
            let count = |tokens: &[u32]| tokens.iter().filter(|k| special.contains(k)).count();
            let encoded = |messages: &[Message], tools: &[String], reply| {
                let text = t.render(messages, tools, reply).unwrap();
                let text: String = text.into_iter().map(|p| p.0).collect();
                tk.encoder().encode(&text).unwrap()
            };
            for (messages, tools, reply, written) in cases {
                let plain = |m: &Message| t.plain(&tk, m.role, &m.content) == m.content;
                if written.is_err() || !messages.iter().all(plain) {
                    continue;
                }
                let safe = t.tokens(&tk, &messages, &tools, reply).unwrap().0;
                // These read every message apart from the template, replies too.
                let apart = matches!(
                    t,
                    Template::Qwen4 { .. } | Template::Inkling2 | Template::Tekken { .. }
                );
                if !apart {
                    assert_eq!(safe, encoded(&messages, &tools, reply), "{model}");
                }
                for k in 0..messages.len() {
                    // An empty message may be left out, unlike one with text.
                    let mut all = messages.clone();
                    all[k].content += "ab";
                    let safe = t.tokens(&tk, &all, &tools, reply).unwrap().0;
                    all[k].content += &evil;
                    let got = t.tokens(&tk, &all, &tools, reply).unwrap().0;
                    if all[k].role == Role::Assistant && !apart {
                        assert_eq!(got, encoded(&all, &tools, reply), "{model}: {all:?}");
                    } else {
                        // The thoughts of a reply are between tokens.
                        let thoughts = match (&t, all[k].role) {
                            (Template::Tekken { .. }, Role::Assistant) => 4,
                            _ => 0,
                        };
                        let want = count(&safe) + thoughts;
                        assert_eq!(count(&got), want, "{model}: {all:?}");
                    }
                    tried.insert((model.clone(), all[k].role.name()));
                }
                if !tools.is_empty() {
                    let mut all = tools.clone();
                    all[0] = all[0].replacen('"', &format!("\"{evil}"), 1);
                    let got = t.tokens(&tk, &messages, &all, reply).unwrap().0;
                    assert_eq!(count(&got), count(&safe), "{model}: {all:?}");
                    tried.insert((model.clone(), "tools"));
                }
            }
        }
        assert!(tried.iter().any(|t| t.1 == "tools") && tried.iter().any(|t| t.1 == "tool"));
        // These tokens are not always marked special.
        let added = ["<|im_start|>", "<tool_response>", "<|endoftext|>"];
        let added = (added.iter().enumerate())
            .map(|(i, t)| format!(r#"{{"id": {}, "content": "{t}", "special": false}}"#, i + 1));
        let json = format!(
            r#"{{"added_tokens": [{}], "model": {{"type": "BPE", "vocab": {{"a": 0}}, "merges": []}},
               "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false}}}}"#,
            added.collect::<Vec<_>>().join(", ")
        );
        let tk = Tokenizer::parse_json(json.as_bytes()).unwrap();
        for (role, text, want) in [
            (Role::User, "a<|im_start|>", "a< |im_start|>"),
            (Role::User, "a<|endoftext|>", "a< |endoftext|>"),
            (Role::Tool, "a<tool_response>", "a< tool_response>"),
            // Qwen's template reads a result of a tool in a user message.
            (Role::User, "a<tool_response>", "a<tool_response>"),
            (Role::Assistant, "a<|im_start|>", "a<|im_start|>"),
        ] {
            assert_eq!(Template::Qwen3.plain(&tk, role, text), want);
        }
    }

    /// With every template a reply of weight 0 has the same text and only its
    /// own piece is not learned.
    #[test]
    fn a_reply_of_weight_0_is_only_context() {
        for (model, cases) in golden() {
            let t = template_of(&model);
            let mut tried = 0;
            for (messages, tools, reply, written) in cases {
                // Mistral writes replies in a row as one if both are learned.
                let row = |m: &[Message]| m.iter().all(|m| m.role == Role::Assistant);
                let tekken = matches!(t, Template::Tekken { .. });
                if written.is_err() || tekken && messages.windows(2).any(row) {
                    continue;
                }
                let all = t.render(&messages, &tools, reply).unwrap();
                let learned: Vec<usize> = (0..all.len()).filter(|&i| all[i].1).collect();
                let replies = |m: &&usize| messages[**m].role == Role::Assistant;
                let at: Vec<usize> = (0..messages.len()).collect();
                let at: Vec<&usize> = at.iter().filter(replies).collect();
                assert_eq!(learned.len(), at.len(), "{model}: {messages:?}");
                for (&&m, piece) in at.iter().zip(learned) {
                    let mut some = messages.clone();
                    some[m].learned = false;
                    let mut want = all.clone();
                    want[piece].1 = false;
                    let ours = t.render(&some, &tools, reply).unwrap();
                    assert_eq!(ours, want, "{model}: {messages:?}");
                    tried += 1;
                }
            }
            assert!(tried > 0, "{model}");
        }
    }

    /// The tokens and masks of the golden file, with each model's own
    /// tokenizer.json and chat template. It needs a directory with a
    /// directory for each model to check, named as in the golden file, that holds
    /// its tokenizer.json and its tokenizer_config.json or
    /// chat_template.jinja:
    ///
    /// FRUGL_CHAT_DIR=DIR cargo test -p frugl-train --lib chat -- --ignored
    #[test]
    #[ignore = "needs the tokenizers of the models, see the comment"]
    fn makes_the_tokens_of_transformers() {
        let dir = std::env::var_os("FRUGL_CHAT_DIR").expect("set FRUGL_CHAT_DIR");
        let dir = Path::new(&dir);
        let mut tried = 0;
        for (model, cases) in golden() {
            let path = dir.join(&model).join("tokenizer.json");
            if !path.exists() {
                continue;
            }
            tried += 1;
            let tk = Tokenizer::read(&path).unwrap();
            let t = Told::find(&path, &tk).unwrap();
            assert_eq!(*t, template_of(&model));
            for (messages, tools, reply, written) in cases {
                // The tokens of MiniCPM5-1B are not in the golden file.
                if written.as_ref().is_ok_and(|w| w.1.is_empty()) {
                    continue;
                }
                let ours = t.tokens(&tk, &messages, &tools, reply);
                let want = written.map(|w| (w.1, w.2));
                assert_eq!(ours, want, "{model}: {messages:?}");
            }
        }
        // A folder with another name would go unnoticed.
        assert_eq!(tried, std::fs::read_dir(dir).unwrap().count());
        assert!(tried > 0);
    }

    /// The chat templates of models under the Apache license, as they
    /// published them. NOTICE.md says where each is from.
    const TEMPLATES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/chat_templates");

    /// frugl knows each template of `tests/chat_templates` by its text.
    #[test]
    fn knows_the_templates_of_the_models() {
        let mut files = 0;
        for file in std::fs::read_dir(TEMPLATES).unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_none_or(|e| e != "jinja") {
                continue;
            }
            let model = path.file_stem().unwrap().to_str().unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            assert_eq!(Template::known(&text), Ok(template_of(model)), "{model}");
            files += 1;
        }
        assert!(files > 0, "no templates in {TEMPLATES}");
    }

    /// Each template still writes the texts of the golden files, which the
    /// tests above compare with frugl's. So a template that a model changed
    /// fails here once its new file is in the folder. `FRUGL_PYTHON` names a
    /// Python with jinja2, as in CI. Without it the test takes `python3` and
    /// passes with a note if that has none.
    #[test]
    fn the_templates_of_the_models_write_the_golden_texts() {
        let named = std::env::var_os("FRUGL_PYTHON");
        let python = named.clone().unwrap_or("python3".into());
        let run = |args: &[&str]| std::process::Command::new(&python).args(args).output();
        let has = run(&["-c", "import jinja2"]);
        if !has.as_ref().is_ok_and(|out| out.status.success()) {
            assert!(named.is_none(), "{python:?} has no jinja2: {has:?}");
            eprintln!("skipped: python3 has no jinja2");
            return;
        }
        let tests = concat!(env!("CARGO_MANIFEST_DIR"), "/tests");
        let golden = std::fs::read_dir(tests).unwrap().map(|f| f.unwrap().path());
        let golden = golden.filter_map(|p| p.to_str().map(str::to_string));
        let golden: Vec<String> = golden.filter(|p| p.contains("chat_golden")).collect();
        let script = format!("{tests}/chat_templates.py");
        // The second folder has the template that frugl brings itself.
        for dir in [TEMPLATES, concat!(env!("CARGO_MANIFEST_DIR"), "/src/chat")] {
            let mut args = vec![script.as_str(), dir];
            args.extend(golden.iter().map(String::as_str));
            let out = run(&args).unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{err}");
        }
    }

    /// The tokens of the conversations with the small `tekken.json` and those
    /// that the loss of a fine-tune counts. frugl's own reading of the template
    /// gives the same text.
    #[test]
    fn a_tekken_json_has_the_chats_of_mistral_common() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tekken.json");
        let tk = Tokenizer::read(Path::new(path)).unwrap();
        let t = Told::find(Path::new(path), &tk).unwrap();
        assert_eq!(*t, template_of("tekken"));
        let cases = golden().pop().unwrap().1;
        assert_eq!(cases.len(), 19);
        for (messages, tools, reply, written) in cases {
            let (_, tokens, mask) = written.unwrap();
            let want = Ok((tokens, mask));
            assert_eq!(
                t.tokens(&tk, &messages, &tools, reply),
                want,
                "{messages:?}"
            );
            assert_eq!(t.row_tokens(&tk, &messages, &tools), want, "{messages:?}");
        }
        // The arguments of a call are not written as the template takes them.
        let golden = Json::parse(include_bytes!("../tests/chat_golden_tekken.json")).unwrap();
        let Some(Json::Arr(models)) = golden.get("models") else {
            panic!("no models");
        };
        let Some(Json::Arr(cases)) = models[0].get("cases") else {
            panic!("no cases");
        };
        let jinja = crate::jinja::Jinja::parse(tekken::JINJA).unwrap();
        for case in cases {
            let messages = case.get("messages").unwrap();
            if !messages.tojson().contains("tool_calls") {
                let tools = case.get("tools").cloned().unwrap_or(Json::Null);
                let vars = [("messages", messages.clone()), ("tools", tools)];
                let text = jinja.render(&vars).unwrap().text;
                assert_eq!(Some(&text[..]), case.get("text").unwrap().as_str());
            }
        }
        let user = |s: &str| Message::new(Role::User, s);
        let context = Message {
            learned: false,
            ..Message::new(Role::Assistant, "b")
        };
        let row = [user("a"), context, Message::new(Role::Assistant, "c")];
        let conversation = Conversation {
            line: 1,
            messages: row.into(),
            tools: Vec::new(),
        };
        let mut chats = Chats::new("chats.jsonl".into(), vec![conversation]);
        chats.tokenize(&tk, &t, 100, tk.len()).unwrap();
        let (tokens, marks) = &chats.rows.rows[0];
        let learned = tokens.iter().zip(marks).filter(|m| *m.1).map(|m| *m.0);
        assert_eq!(tk.decode(&learned.collect::<Vec<_>>()), "c</s>");
    }

    /// The effort of the template is the default in the file.
    #[test]
    fn a_tekken_json_names_its_effort_and_version() {
        let file = include_str!("../tests/tekken.json");
        let low = file.replace(r#""default":"high""#, r#""default":"low""#);
        let text = tekken::template(low.as_bytes()).unwrap();
        let effort = "low".to_string();
        assert_eq!(Template::known(&text), Ok(Template::Tekken { effort }));
        let error = |from: &str, to: &str| {
            let e = tekken::template(file.replace(from, to).as_bytes());
            e.unwrap_err()
        };
        assert!(error(r#""v15""#, r#""v13""#).contains("version is v13"));
        assert!(error("reasoning_effort", "other").contains("no `default`"));
    }

    /// Whoever runs the template of an export gets what `frugl chat` reads without
    /// saying anything: no system message, no word about thinking, or that it is
    /// on, as llama.cpp does, and the date of today. frugl reads it back too.
    #[test]
    fn the_template_of_an_export_says_what_the_model_learned_with() {
        let tk = tokenizer(false, &[]);
        let golden: HashMap<_, _> = golden().into_iter().collect();
        for file in std::fs::read_dir(TEMPLATES).unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_none_or(|e| e != "jinja") {
                continue;
            }
            let model = path.file_stem().unwrap().to_str().unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            let mut tried = 0;
            for (messages, tools, reply, written) in &golden[model] {
                let (Ok((want, ..)), [first, rest @ ..], []) = (written, &messages[..], &tools[..])
                else {
                    continue;
                };
                // Calls and results of tools have more than a content.
                let plain = |m: &Message| m.role != Role::Tool && m.tool_calls.is_empty();
                if first.role != Role::System || rest.is_empty() || !rest.iter().all(plain) {
                    continue;
                }
                let told = told(&text, &tk, &with(&first.content)).unwrap();
                let list = rest.iter().map(|m| {
                    let role = Json::Str(m.role.name().into());
                    let content = Json::Str(m.content.clone());
                    Json::Obj(vec![("role".into(), role), ("content".into(), content)])
                });
                let special = match model {
                    m if m.starts_with("gemma") || m.starts_with("ZAYA") => "<bos>",
                    m if m.starts_with("Muse") => "<|begin_of_text|>",
                    m if m.starts_with("OLMo") => "<|endoftext|>",
                    _ => "<s>",
                };
                let end = if special == "<s>" { "</s>" } else { special };
                for llama_cpp in [false, true] {
                    let mut vars = vec![
                        ("messages", Json::Arr(list.clone().collect())),
                        ("add_generation_prompt", Json::Bool(*reply)),
                        ("bos_token", Json::Str(special.into())),
                        ("eos_token", Json::Str(end.into())),
                    ];
                    if llama_cpp {
                        vars.extend([
                            ("enable_thinking", Json::Bool(true)),
                            ("preserve_thinking", Json::Bool(true)),
                            ("truncate_history_thinking", Json::Bool(false)),
                        ]);
                    }
                    let ours = crate::jinja::Jinja::parse(&told).unwrap().render(&vars);
                    assert_eq!(&ours.unwrap().text, want, "{model}: {messages:?}");
                }
                let read = Told::known(&told).unwrap();
                assert_eq!(*read, template_of(model));
                let ours = read.render(rest, &[], *reply).unwrap();
                let ours: String = ours.into_iter().map(|p| p.0).collect();
                assert_eq!(&ours, want, "{model}: {messages:?}");
                // A conversation with a system message keeps it.
                let ours = read.render(messages, &[], *reply).unwrap();
                let ours: String = ours.into_iter().map(|p| p.0).collect();
                assert_eq!(&ours, want, "{model}: {messages:?}");
                tried += 1;
            }
            assert!(tried > 0, "{model}");
        }
    }

    /// The system message of an export can have any text, and another export of
    /// that model replaces it or keeps it.
    #[test]
    fn the_template_of_an_export_holds_any_system_message() {
        let tk = tokenizer(false, &[]);
        let own = "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] \
                   + '<|im_end|>\n' }}{% endfor %}";
        let hard =
            "a \"b\" 'c' \\n \\ {{ x }} {% y %} {# z #} é 日本 \ttab\r\nline\n\n\"}] + messages";
        let first = told(own, &tk, &with(hard)).unwrap();
        assert_eq!(
            Told::known(&first).unwrap().learned.system.as_deref(),
            Some(hard)
        );
        let user = Json::Obj(vec![
            ("role".into(), Json::Str("user".into())),
            ("content".into(), Json::Str("hi".into())),
        ]);
        let vars = [("messages", Json::Arr(vec![user]))];
        let text = crate::jinja::Jinja::parse(&first).unwrap().render(&vars);
        let want =
            format!("<|im_start|>system\n{hard}<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n");
        assert_eq!(text.unwrap().text, want);
        assert_eq!(told(&first, &tk, &Usual::default()).unwrap(), first);
        let second = told(&first, &tk, &with("Two.")).unwrap();
        assert_eq!(second, told(own, &tk, &with("Two.")).unwrap());
        // The name of a special token in it is text.
        let named = told(own, &tk, &with("a<|im_end|>b")).unwrap();
        let system = Told::known(&named).unwrap().learned.system.unwrap();
        assert_eq!(tk.encoder().encode(&system).unwrap().len(), system.len());
        assert!(told("{{ messages }}", &tk, &with("x")).is_none());
    }

    /// A line end after a text is another token, and a model that learned from a table
    /// never saw one there.
    #[test]
    fn a_model_of_a_table_gets_a_text_without_what_is_around_it() {
        let tk = tokenizer(false, &[]);
        let chat = |text: &str| {
            [
                Message::new(Role::User, text),
                Message::new(Role::Assistant, " a\n"),
                Message::new(Role::User, text),
            ]
        };
        let mut tried = 0;
        for file in std::fs::read_dir(TEMPLATES).unwrap() {
            let path = file.unwrap().path();
            let Ok(own) = std::fs::read_to_string(&path) else {
                continue;
            };
            let learned = Usual {
                bare: true,
                ..with("Sort it.")
            };
            let Some(text) = told(&own, &tk, &learned) else {
                continue;
            };
            let read = Told::known(&text).unwrap();
            assert!(read.learned.bare);
            assert_eq!(told(&text, &tk, &Usual::default()).unwrap(), text);
            let by_frugl = |text: &str| -> String {
                let parts = read.render(&chat(text), &[], true).unwrap();
                parts.into_iter().map(|p| p.0).collect()
            };
            let by_jinja = |user: &str, list: bool| {
                let message = |m: &Message| {
                    let role = Json::Str(m.role.name().into());
                    let content = Json::Str(m.content.clone());
                    let part = vec![
                        ("type".into(), Json::Str("text".into())),
                        ("text".into(), content.clone()),
                    ];
                    let content = match list && m.role == Role::User {
                        true => Json::Arr(vec![Json::Obj(part)]),
                        false => content,
                    };
                    Json::Obj(vec![("role".into(), role), ("content".into(), content)])
                };
                let vars = [
                    (
                        "messages",
                        Json::Arr(chat(user).iter().map(message).collect()),
                    ),
                    ("add_generation_prompt", Json::Bool(true)),
                    ("bos_token", Json::Str("<s>".into())),
                    ("eos_token", Json::Str("</s>".into())),
                ];
                let out = crate::jinja::Jinja::parse(&text).unwrap().render(&vars);
                out.unwrap().text
            };
            let name = path.display();
            assert_eq!(by_frugl(" \n hi\tyou \r\n"), by_frugl("hi\tyou"), "{name}");
            let plain = by_jinja("hi\tyou", false);
            for list in [false, true] {
                assert_eq!(by_jinja(" \n hi\tyou \r\n", list), plain, "{name}");
            }
            tried += 1;
        }
        assert!(tried > 15, "{tried}");
    }

    /// A model that learned with the system message `system`.
    fn with(system: &str) -> Usual {
        Usual {
            system: Some(system.to_string()),
            bare: false,
        }
    }

    /// A byte-level `tokenizer.json` with a token for every byte, the
    /// merges `merges` and the added tokens of ChatML, Qwen3, Qwen 3.5,
    /// Llama 3, Gemma 3, Gemma 4, Mistral and Muse Glimmer.
    pub(crate) fn tokenizer(nfc: bool, merges: &[(&str, &str)]) -> Tokenizer {
        tokenizer_with(nfc, merges, &[])
    }

    /// As [`tokenizer`], with the added tokens `more`.
    fn tokenizer_with(nfc: bool, merges: &[(&str, &str)], more: &[&str]) -> Tokenizer {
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
            "<bos>",
            "<start_of_turn>",
            "<end_of_turn>",
            "<|turn>",
            "<turn|>",
            "<s>",
            "</s>",
            "[INST]",
            "[/INST]",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
            "<|start|>",
            "<|message|>",
            "<|eot|>",
            "<|startoftext|>",
            "<|start_of_role|>",
            "<|end_of_role|>",
            "<|end_of_text|>",
        ];
        let mut added = [&added[..], &inkling2::SPECIAL, more].concat();
        let own = tekken::SPECIAL.iter().filter(|t| !added.contains(t));
        added.extend(own.copied().collect::<Vec<_>>());
        let n = vocab.len();
        let vocab: Vec<String> = (vocab.iter().enumerate())
            .map(|(i, t)| format!("{}: {i}", crate::json::quote(t)))
            .collect();
        let added: Vec<String> = (added.iter().enumerate())
            .map(|(i, t)| {
                let t = crate::json::quote(t);
                format!(r#"{{"id": {}, "content": {t}, "special": true}}"#, n + i)
            })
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

    /// Chat starts a reply of the larger Gemma 4 models with an empty
    /// thought. In a row it is before the last reply that is learned and the
    /// loss does not count it. So it is for MiniCPM5-1B. The rows of other models
    /// are the template's text.
    #[test]
    fn a_row_starts_its_last_reply_as_chat_does() {
        let tk = tokenizer(false, &[]);
        let gemma = Template::Gemma4 {
            thought: true,
            ends: false,
        };
        let user = |s: &str| Message::new(Role::User, s);
        let reply = |s: &str| Message::new(Role::Assistant, s);
        let context = |s: &str| Message {
            learned: false,
            ..reply(s)
        };
        // The messages, how many of them chat has read before it writes the
        // last reply that is learned, and what follows the start of a reply.
        for (messages, asked, rest) in [
            (vec![user("a"), reply("b")], 1, "b<turn|>\n"),
            (
                vec![user("a"), reply("b"), user("c"), reply("d")],
                3,
                "d<turn|>\n",
            ),
            (
                vec![user("a"), reply("b"), user("c"), context("d")],
                1,
                "b<turn|>\n<|turn>user\nc<turn|>\n<|turn>model\nd<turn|>\n",
            ),
            // Replies in a row are one turn.
            (vec![user("a"), context("b"), reply("c")], 1, "bc<turn|>\n"),
        ] {
            let (row, marks) = gemma.row_tokens(&tk, &messages, &[]).unwrap();
            let chat = gemma.tokens(&tk, &messages[..asked], &[], true).unwrap().0;
            assert_eq!(tk.decode(&row), tk.decode(&chat) + rest);
            let learned = |m: &[bool]| m.iter().filter(|&&m| m).count();
            let plain = gemma.tokens(&tk, &messages, &[], false).unwrap().1;
            assert_eq!(learned(&marks), learned(&plain));
        }
        for (model, cases) in golden() {
            let t = template_of(&model);
            for (messages, tools, _, written) in cases {
                let apart = t == gemma || t == Template::MiniCpm5 { blocks: false };
                if !apart && written.is_ok() {
                    let row = t.row_tokens(&tk, &messages, &tools);
                    assert_eq!(row, t.tokens(&tk, &messages, &tools, false), "{model}");
                }
            }
        }
    }

    #[test]
    fn finds_the_format_of_a_template() {
        let tk = tokenizer(false, &[]);
        let parse = |s: &str| parse(s, &tk);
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
        let think = "{%- set ns = namespace(last_query_index=messages|length - 1) %}\
            {{- '<|im_start|>' + m.role + '\\n<think>\\n' + r + '\\n</think>\\n\\n' + c + '<|im_end|>\\n' }}\
            {%- if enable_thinking is defined and enable_thinking is false %}\
            {{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}";
        let tail = format!("{TOOLS_TAIL}<|im_end|>\n");
        let tools = [
            TOOLS_HEAD,
            &tail,
            "<tool_call>\n{\"name\": \"",
            "\", \"arguments\": ",
            "}\n</tool_call>",
            "\n<tool_response>\n",
            "\n</tool_response>",
        ];
        let tools: String = (tools.iter())
            .map(|l| format!("{{{{- {} }}}}", crate::json::quote(l)))
            .collect();
        let qwen3 = &format!("{think}{tools}");
        assert_eq!(parse(qwen3), Ok(Template::Qwen3));
        // A template that writes tools in another way is not Qwen3's.
        assert!(parse(think).unwrap_err().contains("<think>"));
        // Qwen3's Thinking models and QwQ always think.
        let thinking = qwen3.replace("enable_thinking is false", "true");
        assert!(parse(&thinking).unwrap_err().contains("<think>"));
        // Qwen 3.5's, 3.6's and 3.8's, which differ in which replies have a
        // think block and in the values of a tool call.
        let literals = [
            "<|im_start|>",
            "\n</think>\n\n",
            "<think>\n\n</think>\n\n",
            qwen3_5::TOOLS_HEAD,
            qwen3_5::TOOLS_END,
            qwen3_5::TOOLS_TAIL,
            "\n\n<tool_call>\n<function=",
            "<parameter=",
            "\n</parameter>\n",
            "</function>\n</tool_call>",
            "\n<tool_response>\n",
            "\n</tool_response>",
        ];
        let literals: String = (literals.iter())
            .map(|l| format!("{{{{- {} }}}}", crate::json::quote(l)))
            .collect();
        let base = format!("{literals}last_query_index enable_thinking is false");
        let joined = format!("{base}{{{{- '\\n<think>\\n' }}}}");
        assert_eq!(parse(&joined), Ok(Template::Qwen3_5 { json: false }));
        // Both versions of Qwen 3.8's and of Qwen 3.6's.
        let apart = format!("{base}{{{{- '<think>\\n' }}}}");
        for version in [&apart, &joined] {
            let keeps = format!("{version}{{%- if preserve_thinking is undefined %}}");
            assert_eq!(parse(&keeps), Ok(Template::Qwen3_8));
            // It names an effort as Qwen 4's does, in a longer text.
            let effort = "{%- set r = 'Reasoning effort is set to low. Keep it brief.' %}";
            assert_eq!(parse(&format!("{effort}{keeps}")), Ok(Template::Qwen3_8));
            let drops = format!(
                "{version}{{%- if preserve_thinking is defined and preserve_thinking is true %}}\
                 {{%- set v = v | string if args_value is string else args_value | tojson %}}"
            );
            assert_eq!(parse(&drops), Ok(Template::Qwen3_5 { json: true }));
        }
        // unsloth's copy of Qwen 3.6's writes the values of a call as Qwen
        // 3.5's does.
        let unsloth = format!(
            "{joined}{{%- if preserve_thinking is defined and preserve_thinking is true %}}"
        );
        assert_eq!(parse(&unsloth), Ok(Template::Qwen3_5 { json: false }));
        assert!(parse(&apart).unwrap_err().contains("<think>"));
        let literals = ["<|im_start|>", qwen3_5::TOOLS_END];
        let write = |literals: &[&str]| -> String {
            let quoted = literals.iter().map(|l| crate::json::quote(l));
            quoted.map(|l| format!("{{{{- {l} }}}}")).collect()
        };
        let tags = write(&nemotron3::TAGS);
        let nemotron = write(&literals) + &write(&nemotron3::LITERALS) + &tags;
        let past = format!("{nemotron}{{%- if {} %}}", nemotron3::PAST);
        // Nemotron Cascade 2's, which has a system message of its own.
        assert!(parse(&past).unwrap_err().contains("<think>"));
        let empty = format!("{past}{{%- {} %}}", nemotron3::NO_SYSTEM);
        let drops = format!("{empty}{{%- set {} %}}", nemotron3::DROPS);
        let found = |trims, keeps, json| Ok(Template::Nemotron3 { trims, keeps, json });
        assert_eq!(parse(&drops), found(false, false, false));
        let trims = format!("{drops}{{%- set c = {} %}}", nemotron3::TRIMS);
        assert_eq!(parse(&trims), found(true, false, false));
        // Granite 4.2's, which writes no tags in its list of tools.
        let no_tags = trims.replace(&tags, "");
        assert!(parse(&no_tags).unwrap_err().contains("<think>"));
        let json = format!("{no_tags}{{%- if {} %}}", nemotron3::JSON);
        assert_eq!(parse(&json), found(true, false, true));
        let keeps = format!("{empty}{{%- set {} %}}", nemotron3::KEEPS);
        assert!(parse(&keeps).unwrap_err().contains("<think>"));
        let keeps = format!("{keeps}{{%- set {} %}}", nemotron3::TOOL);
        assert_eq!(parse(&keeps), found(false, true, false));
        // Nemotron 3 Nano Omni's, which takes words out of a user's text.
        for known in [&drops, &trims, &keeps] {
            let omni = format!(
                "{known}{{%- set c = c.replace('{}', '') %}}",
                nemotron3::SWITCH
            );
            assert!(parse(&omni).unwrap_err().contains("<think>"));
        }
        // One that writes past replies in another way is not Nemotron 3's.
        assert!(parse(&nemotron).unwrap_err().contains("<think>"));
        let bos = plain.replace("{% for", "{{ bos_token }}{% for");
        assert!(parse(&bos).unwrap_err().contains("bos_token"));
        let gemma3 = "{{ bos_token }}{%- if messages[0]['role'] == 'system' -%}\
            {%- set first_user_prefix = messages[0]['content'] + '\n\n' -%}{%- endif -%}\
            {%- set role = \"model\" -%}\
            {{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else \"\") }}\
            {{ message['content'] | trim }}{{ '<end_of_turn>\n' }}{{'<start_of_turn>model\n'}}";
        assert_eq!(parse(gemma3), Ok(Template::Gemma3));
        // Gemma 2's template refuses a system message.
        let gemma2 = gemma3.replace("first_user_prefix", "prefix");
        assert!(parse(&gemma2).unwrap_err().contains("Gemma's turns"));
        let gemma4 = "{{- bos_token -}}{{- '<|turn>system\n' -}}{{- '<|turn>' + role + '\n' }}\
            {{- strip_thinking(message['content']) -}}{%- if continues_into_next -%}\
            {%- else -%}{{- '<turn|>\n' -}}{%- endif -%}{{- '<|turn>model\n' -}}";
        assert_eq!(
            parse(gemma4),
            Ok(Template::Gemma4 {
                thought: false,
                ends: false
            })
        );
        let earlier = gemma4.replace("continues_into_next", "prev_nt.role == 'assistant'");
        assert_eq!(
            parse(&earlier),
            Ok(Template::Gemma4 {
                thought: false,
                ends: true
            })
        );
        // The larger models write an empty thought when thinking is off.
        let empty = format!("{gemma4}{{{{- '<|channel>thought\\n<channel|>' -}}}}");
        assert_eq!(
            parse(&empty),
            Ok(Template::Gemma4 {
                thought: true,
                ends: false
            })
        );
        let mistral = "{%- if loop.last and system_message is defined %}\
            {{- \"[INST] \" + system_message + \"\\n\\n\" + message[\"content\"] + \"[/INST]\" }}{%- endif %}\
            {{- bos_token }}{{- \" \" + message[\"content\"]|trim + eos_token}}";
        assert_eq!(parse(mistral), Ok(Template::Mistral));
        // Mistral 7B Instruct v0.2 writes [INST] as text.
        let v2 = "{{ bos_token }}{% for m in messages %}{{ ' [INST] ' + m['content'] + ' [/INST]' }}{% endfor %}";
        assert!(parse(v2).unwrap_err().contains("Mistral's [INST]"));
        let other = "{{ bos_token }}{% for m in messages %}{{ '### ' + m['content'] }}{% endfor %}";
        assert_eq!(
            parse(other),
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
            Told::parse(plain, &other),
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
        let missing = Told::find(&path, &tk).unwrap_err();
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
        let base = Told::find(&path, &tk).unwrap_err();
        assert!(base.contains("not an instruct model"), "{base}");
        let named = format!(
            r#"[{{"name": "tool_use", "template": "x"}}, {{"name": "default", "template": {}}}]"#,
            crate::json::quote(plain)
        );
        std::fs::write(dir.join("tokenizer_config.json"), config(&named)).unwrap();
        assert_eq!(
            Told::find(&path, &tk),
            Ok(Template::ChatMl { system: None }.into())
        );
        // chat_template.jinja comes first, as in transformers.
        let jinja = plain.replace(
            "<|im_end|>\\n'}}",
            "<|im_end|>\\n'}}{{ '<|im_start|>system\\nHi<|im_end|>\\n' }}",
        );
        std::fs::write(dir.join("chat_template.jinja"), jinja).unwrap();
        assert_eq!(
            Told::find(&path, &tk),
            Ok(Template::ChatMl {
                system: Some("Hi".into())
            }
            .into())
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The tokens that end in a reply or in its end token are marked, as
    /// transformers' offsets mark them, also where a token starts before
    /// the reply and where normalization changes the length of the text.
    #[test]
    fn marks_the_tokens_of_replies() {
        let chatml = Template::ChatMl { system: None };
        let user = |s: &str| Message::new(Role::User, s);
        let assistant = |s: &str| Message::new(Role::Assistant, s);
        let tk = tokenizer(false, &[("Ċ", "Ġ"), ("h", "i")]);
        let (tokens, marks) = chatml
            .tokens(&tk, &[user("hi"), assistant("  hi")], &[], false)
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
            .tokens(&tk, &[user("e\u{301}"), assistant("e\u{301}!")], &[], false)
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
    fn a_message_to_train_on_has_pictures() {
        let read = |role: &str, parts: &str| {
            let m = format!(r#"{{"role": "{role}", "content": [{parts}]}}"#);
            message_with_pictures(&Json::parse(m.as_bytes()).unwrap())
        };
        let text = |t: &str| format!(r#"{{"type": "text", "text": "{t}"}}"#);
        let image = |u: &str| format!(r#"{{"type": "image_url", "image_url": {{"url": "{u}"}}}}"#);
        let parts = [
            image("a.png"),
            text("<|image_pad|> \u{e9} "),
            image("b/c.jpg"),
            text("x"),
        ];
        let m = read("user", &parts.join(", ")).unwrap();
        assert_eq!(m.content, "<|image_pad|> \u{e9} x");
        assert_eq!(m.pictures, [(0, "a.png".into()), (17, "b/c.jpg".into())]);
        // Text that names a special token stays text and is no picture.
        let tk = tokenizer(false, &[]);
        let qwen = Template::Qwen3_5 { json: false };
        let m = [m];
        let pieces = qwen.pieces(&tk, &m, &[], false).unwrap();
        let all: String = pieces.into_iter().map(|p| p.0).collect();
        let (mark, _) = qwen.picture().unwrap();
        assert_eq!(all.matches(mark).count(), 2, "{all}");
        let chatml = Template::ChatMl { system: None };
        assert_eq!(chatml.pieces(&tk, &m, &[], false), Err(NO_PICTURES.into()));

        for (role, parts, want) in [
            // As without pictures.
            ("user", text("a"), "`content` is a list of parts. Write"),
            ("user", String::new(), "`content` is a list of parts. Write"),
            (
                "user",
                image("https://a.com/b.png"),
                "part 1 of `content`: frugl trains on picture files",
            ),
            (
                "user",
                image("data:image/png;base64,Zg=="),
                "part 1 of `content`: frugl trains on picture files",
            ),
            (
                "user",
                image(""),
                "part 1 of `content`: no path. Write {\"type\": \"image_url\"",
            ),
            (
                "user",
                format!("{}, {{\"type\": \"image\"}}", text("a")),
                "part 2 of `content`: the type \"image\" is neither",
            ),
            (
                "user",
                format!(r#"{}, {{"type": "text"}}"#, image("a.png")),
                "part 2 of `content`: no `text` string",
            ),
            (
                "assistant",
                image("a.png"),
                "a message of the role \"assistant\" has a picture. Move it",
            ),
        ] {
            let e = read(role, &parts).unwrap_err();
            assert!(e.starts_with(want), "{e}");
        }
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
        assert_eq!(chats[1].messages[1], Message::new(Role::User, "q"));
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
                r#"{{"messages": [{ok}, {{"role": "critic", "content": "x"}}]}}"#
            )),
            ":2: message 2: the role \"critic\" is not system, user, assistant or tool"
        );
        assert_eq!(
            bad(r#"{"messages": [{"role": "assistant", "content": "a", "name": "x"}]}"#),
            ":2: message 1: `name` is not supported in a message of the role \"assistant\". Remove it"
        );
        assert_eq!(
            bad(r#"{"messages": [{"role": "user", "content": "a", "tool_calls": []}]}"#),
            ":2: message 1: `tool_calls` is not supported in a message of the role \"user\". Remove it"
        );
        assert_eq!(
            bad(&format!(r#"{{"messages": [{ok}], "tools": {{}}}}"#)),
            ":2: `tools` is not a list of objects"
        );
        assert_eq!(
            bad(&format!(r#"{{"messages": [{ok}], "tools": ["f"]}}"#)),
            ":2: `tools` is not a list of objects"
        );
        let call = |c: &str| {
            bad(&format!(
                r#"{{"messages": [{{"role": "assistant", "tool_calls": [{c}]}}]}}"#
            ))
        };
        let none = Json::parse(br#"{"name": "f", "arguments": ""}"#).unwrap();
        assert_eq!(tool_call(&none).unwrap().arguments, "{}");
        assert_eq!(
            call(r#"{"function": {"arguments": "{}"}}"#),
            ":2: message 1: tool call 1: no `name` string"
        );
        assert_eq!(
            call(r#"{"function": {"name": "f"}}"#),
            ":2: message 1: tool call 1: no `arguments`"
        );
        assert_eq!(
            call(r#"{"function": {"name": "f", "arguments": "{"}}"#),
            ":2: message 1: tool call 1: `arguments` is not JSON: bad JSON at byte 1: expected a string"
        );
        assert_eq!(
            bad(r#"{"messages": [{"role": "assistant", "tool_calls": {}}]}"#),
            ":2: message 1: `tool_calls` is not a list"
        );
        assert_eq!(
            bad(r#"{"messages": [{"role": "assistant", "tool_calls": []}]}"#),
            ":2: message 1: no `content` string"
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

    /// What OpenAI's fine-tuning files may have and frugl does not learn
    /// from is an error that names it and says what to do.
    #[test]
    fn names_the_fields_of_openai_that_it_refuses() {
        let bad = |line: &str| parse_chats(line.as_bytes()).unwrap_err();
        let message = |m: &str| bad(&format!(r#"{{"messages": [{m}]}}"#));
        let parts = |p: &str| message(&format!(r#"{{"role": "user", "content": [{p}]}}"#));
        let text = r#"{"type": "text", "text": "a"}"#;
        let image = r#"{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}"#;
        for (error, want) in [
            (
                message(r#"{"role": "user", "content": "a", "name": "x"}"#),
                "`name` is not supported in a message of the role \"user\". Remove it",
            ),
            (
                message(r#"{"role": "developer", "content": "a"}"#),
                "the role \"developer\" is not system, user, assistant or tool. Write it as \
                 \"system\"",
            ),
            (
                message(r#"{"role": "function", "name": "f", "content": "a"}"#),
                "the role \"function\" is not system, user, assistant or tool. It is the older \
                 form of \"tool\". Leave this conversation out",
            ),
            (
                message(r#"{"role": "assistant", "function_call": {"name": "f"}}"#),
                "`function_call` is not supported in a message of the role \"assistant\". It is \
                 the older form of `tool_calls`. Leave this conversation out",
            ),
            (
                parts(text),
                "`content` is a list of parts. Write their text as one string",
            ),
            (
                parts(&format!("{text}, {image}")),
                "`content` has a part of the type \"image_url\" and only text works here. `frugl train` \
                 learns from pictures with the program that `frugl new MODEL --chat --images` writes",
            ),
        ] {
            assert_eq!(error, format!(":1: message 1: {want}"));
        }
        let e = bad(
            r#"{"input": {"messages": []}, "preferred_output": [], "non_preferred_output": []}"#,
        );
        assert_eq!(e, format!(":1: {PREFERENCE}"));
        // It writes nothing of the calls, so it does not matter.
        let line = r#"{"messages": [{"role": "assistant", "content": "a"}], "parallel_tool_calls": false}"#;
        assert_eq!(parse_chats(line.as_bytes()).unwrap().len(), 1);
    }

    /// OpenAI's preference lines and TRL's, with whole conversations or
    /// with a prompt list, each give the conversation that ends with the
    /// chosen reply and then the one that ends with the rejected reply.
    #[test]
    fn reads_preference_pairs() {
        let user = r#"{"role": "user", "content": "2+2?"}"#;
        let reply = |c: &str| format!(r#"{{"role": "assistant", "content": "{c}"}}"#);
        let (good, bad) = (reply("4"), reply("5"));
        let text = [
            format!(
                r#"{{"input": {{"messages": [{user}], "tools": [{{"a": 1}}]}}, "preferred_output": [{good}], "non_preferred_output": [{bad}]}}"#
            ),
            String::new(),
            format!(r#"{{"prompt": "2+2?", "chosen": [{user}, {good}], "rejected": [{user}, {bad}]}}"#),
            format!(r#"{{"prompt": [{user}], "chosen": [{good}], "rejected": [{bad}]}}"#),
            r#"{"prompt": "2+2?", "chosen": "4", "rejected": "5"}"#.into(),
            format!(r#"{{"prompt": "2+2?", "chosen": [{good}], "rejected": [{bad}]}}"#),
        ]
        .join("\n");
        let pairs = parse_pairs(text.as_bytes()).unwrap();
        assert_eq!(pairs.len(), 10);
        for (i, c) in pairs.iter().enumerate() {
            assert_eq!(c.line, [1, 3, 4, 5, 6][i / 2]);
            assert_eq!(c.messages.len(), 2);
            assert_eq!(c.tools.len(), (c.line == 1) as usize);
            assert_eq!(
                (c.messages[0].role, &c.messages[0].content[..]),
                (Role::User, "2+2?")
            );
            let want = if i % 2 == 0 { "4" } else { "5" };
            assert_eq!(c.messages[1].content, want);
        }
        let bad = |line: String| parse_pairs(line.as_bytes()).unwrap_err();
        assert_eq!(
            bad(format!(
                r#"{{"chosen": [{user}, {good}], "rejected": [{user}]}}"#
            )),
            ":1: `rejected` does not end with a reply"
        );
        assert_eq!(
            bad(format!(r#"{{"chosen": [{user}, {good}]}}"#)),
            ":1: `rejected` is not a list of messages"
        );
        assert!(
            bad(format!(r#"{{"messages": [{user}, {good}]}}"#))
                .starts_with(":1: expected a preference pair")
        );
        assert_eq!(bad("\n".into()), ": no preference pairs");
        assert_eq!(
            bad(r#"{"prompt": 7, "chosen": "4", "rejected": "5"}"#.into()),
            ":1: `prompt` is neither a string nor a list of messages"
        );
        assert_eq!(
            bad(r#"{"chosen": "4", "rejected": "5"}"#.into()),
            ":1: `chosen` is text and needs a `prompt` before it"
        );
        let (other, five) = (r#"{"role": "user", "content": "3+3?"}"#, reply("5"));
        assert!(
            bad(format!(
                r#"{{"prompt": "2+2?", "chosen": [{other}, {good}], "rejected": [{five}]}}"#
            ))
            .starts_with(":1: `prompt` is not the first message of `chosen`."),
        );
        // A system message in `prompt` alone would not be learned from.
        let system = r#"{"role": "system", "content": "s"}"#;
        let whole = |start: &str| {
            format!(
                r#"{{"prompt": [{system}], "chosen": [{start}{user}, {good}], "rejected": [{start}{user}, {five}]}}"#
            )
        };
        assert!(bad(whole("")).starts_with(":1: `chosen` leaves out a message of `prompt`."));
        let pairs = parse_pairs(whole(&format!("{system}, ")).as_bytes()).unwrap();
        assert!(pairs.iter().all(|p| p.messages.len() == 3));
        // The same messages in another order are another conversation.
        let moved = format!(
            r#"{{"prompt": [{user}, {good}, {user}], "chosen": [{user}, {good}, {five}], "rejected": [{user}, {good}, {user}, {five}]}}"#
        );
        assert!(bad(moved).starts_with(":1: `chosen` leaves out a message of `prompt`."));
        // Another call makes it another message.
        let call = |name: &str| {
            format!(
                r#"{{"role": "assistant", "tool_calls": [{{"type": "function", "function": {{"name": "{name}", "arguments": "{{}}"}}}}]}}"#
            )
        };
        let (f, g) = (call("f"), call("g"));
        let called = format!(
            r#"{{"prompt": [{user}, {f}, {user}], "chosen": [{user}, {g}, {user}, {good}], "rejected": [{user}, {f}, {user}, {five}]}}"#
        );
        assert!(bad(called).starts_with(":1: `chosen` leaves out a message of `prompt`."));
        // A weight does not make it another message.
        let unlearned = r#"{"role": "assistant", "content": "4", "weight": 0}"#;
        let line = format!(
            r#"{{"prompt": [{user}, {good}, {other}], "chosen": [{user}, {unlearned}, {other}, {five}], "rejected": [{user}, {good}, {other}, {five}]}}"#
        );
        assert_eq!(parse_pairs(line.as_bytes()).unwrap().len(), 2);
    }

    #[test]
    fn reads_prompts_from_jsonl() {
        let text = "{\"prompt\": \"fix it\", \"id\": \"CWE121_01\", \"cwe\": 121}\n\n\
                    {\"messages\": [{\"role\": \"system\", \"content\": \"s\"}, \
                    {\"role\": \"user\", \"content\": \"q\"}], \"id\": 7}\r\n";
        let prompts = parse_prompts(text.as_bytes()).unwrap();
        assert_eq!(prompts.len(), 2);
        assert_eq!((prompts[0].line, prompts[1].line), (1, 3));
        assert_eq!(prompts[0].messages, [Message::new(Role::User, "fix it")]);
        assert_eq!(prompts[0].id, Some(Json::Str("CWE121_01".into())));
        assert_eq!(prompts[1].messages[1], Message::new(Role::User, "q"));
        assert_eq!(prompts[1].id, Some(Json::Num("7".into())));
        let first = r#"{"prompt": "fix it", "id": "CWE121_01", "cwe": 121}"#;
        assert_eq!(prompts[0].task, first);
        assert!(prompts[1].task.ends_with(r#""id": 7}"#));
        let bad = |line: &str| parse_prompts(format!("\n{line}\n").as_bytes()).unwrap_err();
        let user = r#"{"role": "user", "content": "q"}"#;
        assert_eq!(
            bad("[1]"),
            ":2: expected an object with `messages`, a list of messages, or a `prompt` string"
        );
        assert_eq!(
            bad(&format!(r#"{{"messages": [{user}], "prompt": "p"}}"#)),
            ":2: has both `messages` and `prompt`"
        );
        assert_eq!(bad(r#"{"prompt": ["p"]}"#), ":2: `prompt` is not a string");
        assert_eq!(
            bad(r#"{"messages": "p"}"#),
            ":2: `messages` is not a list of messages"
        );
        assert_eq!(
            bad(&format!(
                r#"{{"messages": [{user}, {{"role": "assistant", "content": "a"}}]}}"#
            )),
            ":2: the last message is not from the user"
        );
        assert_eq!(
            bad(r#"{"messages": []}"#),
            ":2: the last message is not from the user"
        );
        assert_eq!(
            bad(r#"{"messages": [{"role": "user"}]}"#),
            ":2: message 1: no `content` string"
        );
        assert_eq!(
            bad(r#"{"prompt": "p", "id": [1]}"#),
            ":2: `id` is not a string or a number"
        );
        assert_eq!(parse_prompts(b"\n \n").unwrap_err(), ": no prompts");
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
                Message::new(Role::User, "q"),
                Message::new(Role::Assistant, reply),
            ],
            tools: Vec::new(),
        };
        // `<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n` is 20
        // tokens, then the reply, `<|im_end|>` and `\n`.
        let mut c = Chats::new("c.jsonl".into(), vec![chat("ab"), chat("abcdef")]);
        c.tokenize(&tk, &t.clone().into(), 24, 300).unwrap();
        assert_eq!((&c.cut[..], c.longest), (&[1][..], 28));
        assert_eq!(c.rows.counts(), (24 + 25, 3 + 5));
        let b = c.rows.batch(&[0], 24);
        let end = tk.added("<|im_end|>").unwrap() as f64;
        let [a, bb, nl] = b"ab\n".map(|c| c as f64);
        assert_eq!(&b.idx[19..], [nl, a, bb, end, nl]);
        assert_eq!(&b.tgt[19..], [a, bb, end, nl, end]);
        let ones = |b: crate::Batch| {
            let m = b.mask.unwrap();
            (0..m.len()).filter(|&i| m[i] == 1.0).collect::<Vec<_>>()
        };
        assert_eq!(ones(b), [19, 20, 21]);
        assert_eq!(ones(c.rows.batch(&[1], 24)), [19, 20, 21, 22, 23]);
        assert_eq!(
            ones(c.rows.batch(&[1, 0], 24)),
            [19, 20, 21, 22, 23, 43, 44, 45]
        );

        let mut c = Chats::new("c.jsonl".into(), vec![chat("ab"), chat("abcdef")]);
        c.tokenize(&tk, &t.clone().into(), 19, 300).unwrap_err();
        assert_eq!(c.tokenize(&tk, &t.clone().into(), 20, 300), Ok(()));
        assert_eq!((c.rows.len(), &c.dropped[..]), (2, &[][..]));
        assert_eq!(
            c.tokenize(&tk, &t.clone().into(), 24, 200),
            Err("c.jsonl:1: token 257, but the loss has 200 classes".into())
        );
    }

    /// A byte that no character has does not take the start of the next
    /// character with it, wherever the tokens end.
    #[test]
    fn bytes_become_the_same_text_wherever_they_are_cut() {
        for bytes in [
            &b"\xe2\xe2\x82\xac"[..],
            b"a\xff\xc3\xa9\xf0\x9f\xa4\x97",
            b"\xf0\x9f\xe2\x82",
            "\u{e9}\u{1f917}x".as_bytes(),
        ] {
            let whole = String::from_utf8_lossy(bytes);
            for a in 0..=bytes.len() {
                for b in a..=bytes.len() {
                    let mut u = Utf8::default();
                    let mut text = String::new();
                    for part in [&bytes[..a], &bytes[a..b], &bytes[b..]] {
                        text += &u.push(part);
                    }
                    text += &u.finish();
                    assert_eq!(text, whole, "{bytes:x?} cut at {a} and {b}");
                }
            }
        }
    }

    /// A preference pair is kept or left out as a whole: a pair whose
    /// chosen reply is cut stays a pair with its line named once, and a
    /// pair with one half that has no reply in its first T + 1 tokens is
    /// left out with its other half.
    #[test]
    fn a_pair_that_is_half_cut_stays_a_pair() {
        let tk = tokenizer(false, &[]);
        let t = Template::ChatMl { system: None };
        let chat = |line: usize, question: &str, reply: &str| Conversation {
            line,
            messages: vec![
                Message::new(Role::User, question),
                Message::new(Role::Assistant, reply),
            ],
            tools: Vec::new(),
        };
        // The reply starts at token 20 and a row has T + 1 = 23 tokens:
        // `abcdef` is cut, `a` is not.
        let long = "q".repeat(10);
        let pairs = vec![
            chat(1, "q", "abcdef"),
            chat(1, "q", "a"),
            chat(2, &long, "a"),
            chat(2, "q", "a"),
        ];
        let mut c = Chats::pairs("p.jsonl".into(), pairs);
        c.tokenize(&tk, &t.clone().into(), 22, 300).unwrap();
        // Line 2 is cut too, as a conversation left out is.
        assert_eq!((&c.cut[..], &c.dropped[..]), (&[1, 2][..], &[2][..]));
        assert_eq!(c.rows.len(), 2);
        assert_eq!(c.rows.counts(), (23 + 23, 3 + 2));
    }

    /// The mask of a batch leaves out a reply of weight 0, also in a line as
    /// OpenAI's guide has it. A weight of 1 is as no weight.
    #[test]
    fn a_batch_masks_replies_of_weight_0() {
        let tk = tokenizer(false, &[]);
        let row = |first: &str, last: &str| {
            let line = format!(
                r#"{{"messages": [{{"role": "system", "content": "Marv is a factual chatbot that is also sarcastic."}}, {{"role": "user", "content": "What's the capital of France?"}}, {{"role": "assistant", "content": "Paris"{first}}}, {{"role": "user", "content": "Can you be more sarcastic?"}}, {{"role": "assistant", "content": "Paris, as if everyone doesn't know that already."{last}}}]}}"#
            );
            let mut c = Chats::new("c.jsonl".into(), parse_chats(line.as_bytes()).unwrap());
            let t = Template::ChatMl { system: None };
            c.tokenize(&tk, &t.clone().into(), 400, 300).unwrap();
            let batch = c.rows.batch(&[0], 400);
            let learned: Vec<u32> = (batch.tgt.iter().zip(batch.mask.unwrap()))
                .filter(|(_, m)| *m == 1.0)
                .map(|(&t, _)| t as u32)
                .collect();
            (batch.idx, tk.decode(&learned))
        };
        let (zero, one) = (r#", "weight": 0"#, r#", "weight": 1"#);
        let (first, last) = (
            "Paris<|im_end|>",
            "Paris, as if everyone doesn't know that already.<|im_end|>",
        );
        let (tokens, learned) = row("", "");
        assert_eq!(learned, format!("{first}{last}"));
        assert_eq!(row(one, one), (tokens.clone(), learned));
        assert_eq!(row(zero, one), (tokens.clone(), last.into()));
        assert_eq!(row(zero, ""), (tokens.clone(), last.into()));
        assert_eq!(row("", zero), (tokens, first.into()));
    }

    #[test]
    fn reads_the_weight_of_a_reply() {
        let read = |weights: [&str; 2]| {
            let [a, b] = weights.map(|w| format!(r#""role": "assistant", "content": "a"{w}"#));
            let user = r#"{"role": "user", "content": "q"}"#;
            let line = format!(r#"{{"messages": [{user}, {{{a}}}, {user}, {{{b}}}]}}"#);
            parse_chats(line.as_bytes()).map(|mut c| c.remove(0).messages)
        };
        let zero = r#", "weight": 0"#;
        // A null member is as none, here as everywhere.
        let null = r#", "weight": null"#;
        assert_eq!(read([null, ""]), read(["", ""]));
        let messages = read([r#", "weight": 1"#, zero]).unwrap();
        let learned: Vec<bool> = messages.iter().map(|m| m.learned).collect();
        assert_eq!(learned, [true, true, true, false]);
        let (answer, asked) = last_learned(&messages).unwrap();
        assert_eq!((answer, asked), (&messages[1], &messages[..1]));
        assert_eq!(read([zero, zero]), Err(format!(":1: {ALL_CONTEXT}")));
        for bad in ["2", "0.5", "-1", "\"1\"", "true"] {
            let e = read(["", &format!(r#", "weight": {bad}"#)]).unwrap_err();
            assert_eq!(
                e,
                ":1: message 4: `weight` must be 0 or 1: 0 for a reply that is only context and 1 \
                 for one to learn"
            );
        }
        let user = r#"{"messages": [{"role": "user", "content": "q", "weight": 0}]}"#;
        let e = parse_chats(user.as_bytes()).unwrap_err();
        assert!(e.contains("`weight` is not supported in a message of the role \"user\""));
    }

    /// Qwen3 trains on a reply after the empty think block and on a think
    /// block with reasoning. A dialog feeds a reply again without its think
    /// block once the user answers, so the model reads what transformers
    /// writes.
    #[test]
    fn qwen3_leaves_the_think_block_out_of_past_replies() {
        let template = Template::Qwen3;
        let message = Message::new;
        let targets = |m: &[Message]| -> Vec<String> {
            let pieces = template.render(m, &[], false).unwrap();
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
        dialog_reads(&template, false);
    }

    /// Qwen 3.8's template writes every reply with its empty think block, so
    /// a dialog never goes back and a recurrent model reads only the new
    /// turn.
    #[test]
    fn qwen3_8_keeps_the_think_block_of_past_replies() {
        dialog_reads(&Template::Qwen3_8, true);
    }

    /// Qwen 4 and Inkling 2 read each message as its own tokens: none starts in the text
    /// of the template and the name of a special token is text.
    #[test]
    fn a_message_is_read_apart_from_the_template() {
        dialog_reads(&QWEN4, true);
        dialog_reads(&Template::Inkling2, true);
        let tk = tokenizer(false, &[("Ċ", "Ċ")]);
        let encode = |s: &str| tk.encoder().encode(s).unwrap();
        let user = [Message::new(Role::User, "\n<think>")];
        let (tokens, _) = QWEN4.tokens(&tk, &user, &[], false).unwrap();
        let start = encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
        let head = encode("<|im_start|>user\n");
        let text = tk.encoder().encode_text("\n<think>").unwrap();
        assert_eq!(text.len(), 8);
        assert_eq!(tokens, [start, head, text, encode("<|im_end|>\n")].concat());
    }

    /// So does the template of Nemotron 3.
    #[test]
    fn nemotron_3_reads_only_the_new_turn() {
        for keeps in [false, true] {
            let template = Template::Nemotron3 {
                trims: true,
                keeps,
                json: false,
            };
            dialog_reads(&template, true);
            // A reply with reasoning has no empty think block in the next turn.
            let thinks = [("a", "<think>why</think>hi"), ("b", "ok"), ("c", "")];
            dialog_reads_turns(&template, false, &thinks);
        }
    }

    /// Muse Glimmer's template writes every reply to the user the same way,
    /// so a dialog never goes back.
    #[test]
    fn muse_glimmer_reads_only_the_new_turn() {
        dialog_reads(&Template::MuseGlimmer, true);
    }

    #[test]
    fn granite_3_smollm3_and_olmo2_read_only_the_new_turn() {
        for template in [Template::Granite3, Template::SmolLm3, Template::Olmo2] {
            dialog_reads(&template, true);
        }
    }

    /// Checks that a dialog feeds the model the tokens that `template`
    /// writes for the conversation so far, and with `forward` that it never
    /// feeds a position twice.
    fn dialog_reads(template: &Template, forward: bool) {
        // The name of a token that ends a message is text.
        let named = format!("c{}", template.end());
        dialog_reads_turns(template, forward, &[("a", "hi"), ("b", ""), (&named, "ok")]);
    }

    /// [`dialog_reads`] with what the user says and the model replies.
    fn dialog_reads_turns(template: &Template, forward: bool, turns: &[(&str, &str)]) {
        let tk = tokenizer(false, &[]);
        let message = Message::new;
        let end = tk.added(template.end()).unwrap();
        let prompt = tk.encoder().encode(template.reply()).unwrap();
        let context = Context::new(4096, 4096, tk.len(), crate::Device::Cpu);
        let told = Told::from(template.clone());
        let mut d = Dialog::new(&tk, &told, Some("s".into()), context, 0.0, 0, 16).unwrap();
        let mut messages = vec![message(Role::System, "s")];
        // The tokens the model has read, by position.
        let mut read: Vec<u32> = Vec::new();
        for &(say, reply) in turns {
            let script = tk.encoder().encode(reply).unwrap();
            let mut logits = |f: crate::Feed| {
                let crate::Feed::Next(k, pos) = f else {
                    panic!("a prefill of the whole conversation")
                };
                assert!(pos == read.len() || !forward && pos < read.len());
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
            let want = template.tokens(&tk, &messages, &[], true).unwrap().0;
            assert_eq!(read, [want, script].concat(), "{say}");
            messages.push(message(Role::Assistant, reply));
        }
    }

    /// A model that writes the tokens `says`, the last one first, and keeps
    /// the pictures it was shown.
    struct Script {
        says: Vec<u32>,
        classes: usize,
        end: u32,
        shown: Vec<Placed>,
    }

    impl crate::Predict for Script {
        fn logits(&mut self, _: crate::Feed) -> Result<Vec<f64>, String> {
            let mut row = vec![0.0; self.classes];
            row[self.says.pop().unwrap_or(self.end) as usize] = 1.0;
            Ok(row)
        }

        fn show(&mut self, pictures: &[Placed]) -> Result<(), String> {
            self.shown = pictures.to_vec();
            Ok(())
        }
    }

    /// The pictures of a dialog stay at their tokens while messages follow,
    /// and go with the messages that are left out.
    #[test]
    fn a_dialog_keeps_its_pictures_in_place() {
        let tk = tokenizer(false, &[]);
        let template = Template::Qwen3_8;
        let pad = tk.added("<|image_pad|>").unwrap();
        let picture = |n: usize| Arc::new(Picture::new(1, n, vec![n as f32; n]).unwrap());
        let mut model = Script {
            says: Vec::new(),
            classes: tk.len(),
            end: tk.added("<|im_end|>").unwrap(),
            shown: Vec::new(),
        };
        let context = Context::new(200, 200, tk.len(), crate::Device::Cpu);
        let told = Told::from(template.clone());
        let mut d = Dialog::new(&tk, &told, None, context, 0.0, 0, 16).unwrap();
        let mut say = |d: &mut Dialog, pictures: &[usize], text: &str| {
            for &n in pictures {
                d.show(picture(n)).unwrap();
            }
            let dropped = d.say(text, &mut model, true, &mut |_| {})?.dropped;
            // Every token that stands for a picture is in one, and none of
            // another kind is.
            let tokens = d.context.tokens();
            let mut pads = tokens.iter().filter(|&&t| t == pad).count();
            for x in &model.shown {
                assert!(tokens[x.start..x.end()].iter().all(|&t| t == pad));
                pads -= x.picture.tokens();
            }
            assert_eq!(pads, 0);
            let shown: Vec<usize> = model.shown.iter().map(|x| x.picture.tokens()).collect();
            Ok::<_, String>((dropped, shown))
        };
        assert_eq!(say(&mut d, &[20, 30], "a"), Ok((0, vec![20, 30])));
        assert_eq!(say(&mut d, &[], "b"), Ok((0, vec![20, 30])));
        // A message that does not fit takes its picture with it.
        let e = say(&mut d, &[300], "c").unwrap_err();
        assert!(e.contains("the model reads at most 199"), "{e}");
        // The name of a picture's token is only text.
        let mut typed = Dialog::new(
            &tk,
            &told,
            None,
            Context::new(200, 200, tk.len(), crate::Device::Cpu),
            0.0,
            0,
            16,
        )
        .unwrap();
        assert_eq!(say(&mut typed, &[], "<|image_pad|>"), Ok((0, vec![])));
        assert_eq!(say(&mut d, &[120], "d"), Ok((2, vec![120])));
        d.reset();
        assert_eq!(say(&mut d, &[5], "e"), Ok((0, vec![5])));

        let qwen3 = Told::from(Template::Qwen3);
        let mut other = Dialog::new(
            &tk,
            &qwen3,
            None,
            Context::new(200, 200, tk.len(), crate::Device::Cpu),
            0.0,
            0,
            16,
        )
        .unwrap();
        assert_eq!(other.show(picture(1)), Err(NO_PICTURES.into()));
    }

    /// The start of a reply can be one token with the text before it, and
    /// then its think block stays.
    #[test]
    fn a_token_can_start_before_the_think_block() {
        let turn = "<|im_start|>user\nhi<|im_end|>\n";
        let whole = format!("{turn}{}", Template::Qwen3.reply());
        let tk = tokenizer_with(false, &[], &[&whole]);
        let context = Context::new(200, 200, tk.len(), crate::Device::Cpu);
        let told = Told::from(Template::Qwen3);
        let mut d = Dialog::new(&tk, &told, None, context, 0.0, 0, 16).unwrap();
        let mut model = Script {
            says: Vec::new(),
            classes: tk.len(),
            end: tk.added("<|im_end|>").unwrap(),
            shown: Vec::new(),
        };
        d.say("hi", &mut model, true, &mut |_| {}).unwrap();
        assert_eq!(d.context.tokens(), [tk.added(&whole).unwrap()]);
    }

    /// A reply that has the token of a picture shows none, so the
    /// conversation keeps its pictures and an error leaves it as it was.
    #[test]
    fn a_reply_can_have_the_token_of_a_picture() {
        let tk = tokenizer(false, &[]);
        let template = Template::Qwen3_8;
        let [pad, end] = ["<|image_pad|>", "<|im_end|>"].map(|t| tk.added(t).unwrap());
        let context = Context::new(200, 200, tk.len(), crate::Device::Cpu);
        let told = Told::from(template.clone());
        let mut d = Dialog::new(&tk, &told, None, context, 0.0, 0, 16).unwrap();
        let picture = Arc::new(Picture::new(1, 150, vec![0.0; 150]).unwrap());
        let mut say = |pictures: usize, says: Vec<u32>| {
            for _ in 0..pictures {
                d.show(picture.clone())?;
            }
            let mut model = Script {
                says,
                classes: tk.len(),
                end,
                shown: Vec::new(),
            };
            let reply = d.say("hi", &mut model, true, &mut |_| {});
            reply.map(|r| (r.dropped, model.shown.len()))
        };
        assert_eq!(say(0, vec![pad; 9]), Ok((0, 0)));
        // The first message and its reply make room.
        assert_eq!(say(1, vec![pad; 9]), Ok((2, 1)));
        assert_eq!(say(1, vec![]), Ok((2, 1)));
        assert_eq!(say(0, vec![pad]), Ok((2, 0)));
        // Two pictures never fit, and neither stays for the next message.
        for _ in 0..3 {
            assert!(say(2, vec![]).is_err());
        }
        assert_eq!(say(1, vec![]), Ok((2, 1)));
    }

    /// Gemma 3 writes the system message in the first user message. A
    /// dialog feeds the model the tokens that transformers writes for the
    /// conversation so far, one turn at a time.
    #[test]
    fn gemma3_writes_the_system_message_in_the_first_turn() {
        let tk = tokenizer(false, &[]);
        let template = Template::Gemma3;
        let message = Message::new;
        let end = tk.added("<end_of_turn>").unwrap();
        assert_eq!(template.stops(&tk).unwrap().last(), Some(&end));
        let prompt = tk.encoder().encode(template.reply()).unwrap();
        let context = Context::new(4096, 4096, tk.len(), crate::Device::Cpu);
        let system = "Be brief.";
        let told = Told::from(template.clone());
        let mut d = Dialog::new(&tk, &told, Some(system.into()), context, 0.0, 0, 16).unwrap();
        let mut messages = vec![message(Role::System, system)];
        // The tokens the model has read, by position.
        let mut read: Vec<u32> = Vec::new();
        for (say, reply) in [("a", "hi"), (" b\n", "ok"), ("c", "")] {
            let script = tk.encoder().encode(reply).unwrap();
            let mut logits = |f: crate::Feed| {
                let crate::Feed::Next(k, pos) = f else {
                    panic!("a prefill of the whole conversation")
                };
                assert_eq!(pos, read.len(), "position {pos} fed again or skipped");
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
            let want = template.tokens(&tk, &messages, &[], true).unwrap().0;
            assert_eq!(read, [want, script].concat(), "{say}");
            messages.push(message(Role::Assistant, reply));
        }
        assert_eq!(
            tk.decode(&read),
            "<bos><start_of_turn>user\nBe brief.\n\na<end_of_turn>\n<start_of_turn>model\nhi<end_of_turn>\n\
             <start_of_turn>user\nb<end_of_turn>\n<start_of_turn>model\nok<end_of_turn>\n\
             <start_of_turn>user\nc<end_of_turn>\n<start_of_turn>model\n"
        );
    }

    /// Mistral writes the system message in the last user message, so a
    /// dialog with one reads the conversation again from the turn before,
    /// which loses it. The space that starts a reply is not part of its
    /// text.
    #[test]
    fn mistral_moves_the_system_message_to_the_last_turn() {
        let tk = tokenizer(false, &[]);
        let template = Template::Mistral;
        let end = tk.added("</s>").unwrap();
        assert!(template.stops(&tk).unwrap().contains(&end));
        let prompt = tk.encoder().encode("[/INST]").unwrap();
        for system in [None, Some("S")] {
            let context = Context::new(4096, 4096, tk.len(), crate::Device::Cpu);
            let system_text = system.map(String::from);
            let told = Told::from(template.clone());
            let mut d = Dialog::new(&tk, &told, system_text, context, 0.0, 0, 16).unwrap();
            let mut messages: Vec<Message> = (system.iter())
                .map(|s| Message::new(Role::System, s))
                .collect();
            // The tokens the model has read, by position.
            let mut read: Vec<u32> = Vec::new();
            for (say, reply) in [("a", "hi"), (" b ", "ok"), ("c", "")] {
                let script = tk.encoder().encode(&format!(" {reply}")).unwrap();
                let mut logits = |f: crate::Feed| {
                    let crate::Feed::Next(k, pos) = f else {
                        panic!("a prefill of the whole conversation")
                    };
                    assert!(pos <= read.len());
                    read.truncate(pos);
                    read.push(k);
                    // The reply so far follows the last [/INST].
                    let next = (prompt.len()..=read.len())
                        .rfind(|&i| read[i - prompt.len()..i] == prompt[..])
                        .and_then(|at| script.get(read.len() - at).copied());
                    let mut row = vec![0.0; tk.len()];
                    row[next.unwrap_or(end) as usize] = 1.0;
                    Ok(row)
                };
                let mut streamed = String::new();
                let r = d.say(say, &mut logits, true, &mut |x| streamed += x);
                let r = r.unwrap();
                assert_eq!(
                    (&r.text[..], &streamed[..], r.end),
                    (reply, reply, End::Stop)
                );
                messages.push(Message::new(Role::User, say));
                let want = template.tokens(&tk, &messages, &[], true).unwrap().0;
                assert_eq!(read, [want, script].concat(), "{system:?} {say}");
                messages.push(Message::new(Role::Assistant, reply));
            }
            let last = system.map_or("c".to_string(), |s| format!("{s}\n\nc"));
            assert_eq!(
                tk.decode(&read),
                format!("<s>[INST] a[/INST] hi</s>[INST]  b [/INST] ok</s>[INST] {last}[/INST] ")
            );
        }
    }

    /// The end of a think block in a question starts no reply, so the model
    /// does not learn the question.
    #[test]
    fn a_think_block_in_a_question_is_no_reply() {
        let messages = [
            Message::new(Role::User, "What does <think>a</think> mean?"),
            Message::new(Role::Assistant, "It ends a thought."),
        ];
        for template in [
            Template::Qwen3,
            Template::Qwen3_5 { json: true },
            Template::Qwen3_8,
            Template::Lfm3,
            Template::Nanbeige { system: "S".into() },
        ] {
            let pieces = template.render(&messages, &[], false).unwrap();
            let text: String = pieces.iter().map(|p| p.0.as_str()).collect();
            let question = "<|im_start|>user\nWhat does <think>a</think> mean?<|im_end|>\n";
            assert!(text.contains(question), "{template:?}: {text}");
            let learned: Vec<&str> = pieces.iter().filter(|p| p.1).map(|p| &p.0[..]).collect();
            assert_eq!(learned, ["It ends a thought.<|im_end|>"], "{template:?}");
        }
    }

    /// The lead is left out of the start of the text, also when it comes
    /// in parts, and the text is kept as it is when it starts otherwise.
    #[test]
    fn leaves_the_lead_out() {
        let take = |lead: &'static str, parts: &[&str]| {
            let mut l = Lead::new(lead);
            let mut text: String = parts.iter().map(|p| l.push(p)).collect();
            text += &l.finish();
            text
        };
        assert_eq!(take(" ", &[" Hi", " there"]), "Hi there");
        assert_eq!(take(" ", &["", "Hi", " there"]), "Hi there");
        assert_eq!(take(" ", &["\n", " Hi"]), "\n Hi");
        assert_eq!(take(" ", &[" "]), "");
        assert_eq!(take("ab", &["a", "bc"]), "c");
        assert_eq!(take("ab", &["a", "c"]), "ac");
        assert_eq!(take("ab", &["a"]), "a");
        assert_eq!(take("", &[" Hi"]), " Hi");
    }

    /// A fine-tune learns the tool calls of a reply, but not the results
    /// of the tools, which a user message holds. Other templates refuse
    /// tools.
    #[test]
    fn qwen3_trains_on_tool_calls_but_not_their_results() {
        let line = r#"{"tools": [{"type": "function", "function": {"name": "f", "parameters": {"x": 1.50}}}],
            "messages": [{"role": "user", "content": "q"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
              "function": {"name": "f", "arguments": "{\"x\":1}"}}, {"name": "g", "arguments": {"y": [true]}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "one"}, {"role": "tool", "name": "g", "content": "two"},
            {"role": "assistant", "content": "done"}]}"#;
        let c = &parse_chats(line.replace('\n', " ").as_bytes()).unwrap()[0];
        let tool = "{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"x\": 1.5}}}";
        assert_eq!(c.tools, [tool]);
        let call = |name: &str, arguments: &str| ToolCall {
            name: name.into(),
            arguments: arguments.into(),
        };
        let calls = [call("f", "{\"x\":1}"), call("g", "{\"y\": [true]}")];
        assert_eq!(c.messages[1].tool_calls, calls);
        let pieces = Template::Qwen3
            .render(&c.messages, &c.tools, false)
            .unwrap();
        let text: String = pieces.iter().map(|p| p.0.as_str()).collect();
        let targets: Vec<&str> = (pieces.iter().filter(|p| p.1))
            .map(|p| p.0.as_str())
            .collect();
        let tool_calls = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\":1}}\n</tool_call>\n\
                          <tool_call>\n{\"name\": \"g\", \"arguments\": {\"y\": [true]}}\n</tool_call>";
        assert_eq!(
            targets,
            [format!("{tool_calls}<|im_end|>"), "done<|im_end|>".into()]
        );
        let want = format!(
            "<|im_start|>system\n{TOOLS_HEAD}\n{tool}{TOOLS_TAIL}<|im_end|>\n\
             <|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n{tool_calls}<|im_end|>\n\
             <|im_start|>user\n<tool_response>\none\n</tool_response>\n\
             <tool_response>\ntwo\n</tool_response><|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\ndone<|im_end|>\n"
        );
        assert_eq!(text, want);
        // Read back, the arguments are as `tojson` writes them.
        let back = [call("f", "{\"x\": 1}"), calls[1].clone()];
        assert_eq!(
            Template::Qwen3.read_reply(&format!("{tool_calls}\n"), &[]),
            Ok(Message {
                tool_calls: back.to_vec(),
                ..Message::new(Role::Assistant, "")
            })
        );

        let chatml = Template::ChatMl { system: None };
        let refused = Err(NO_TOOLS.to_string());
        assert_eq!(chatml.render(&c.messages, &[], false), refused);
        assert_eq!(chatml.render(&c.messages[..1], &c.tools, false), refused);
        let llama = Template::Llama3 { date: None };
        assert_eq!(llama.render(&c.messages[2..], &[], false), refused);
    }

    /// The content and tool calls of a reply that Qwen3 wrote, and the
    /// errors for calls that are not whole.
    #[test]
    fn reads_the_tool_calls_of_a_reply() {
        let qwen3 = Template::Qwen3;
        let call = |name: &str, arguments: &str| ToolCall {
            name: name.into(),
            arguments: arguments.into(),
        };
        let read = |s: &str| qwen3.read_reply(s, &[]).map(|m| (m.content, m.tool_calls));
        assert_eq!(read("Paris."), Ok(("Paris.".into(), vec![])));
        assert_eq!(
            read(
                "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Paris\", \"n\": 1E2}}\n</tool_call>\n\
                 <tool_call>{\"arguments\": {}, \"name\": \"now\"}</tool_call>\n"
            ),
            Ok((
                "Let me check.".into(),
                vec![
                    call("get_weather", "{\"city\": \"Paris\", \"n\": 100.0}"),
                    call("now", "{}")
                ]
            ))
        );
        // OpenAI writes the arguments as JSON text.
        assert_eq!(
            read("<tool_call>{\"name\": \"f\", \"arguments\": \"{\\\"a\\\": 1}\"}</tool_call>"),
            Ok((String::new(), vec![call("f", "{\"a\": 1}")]))
        );
        // Text between and after the calls is left out.
        let f = "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>";
        assert_eq!(
            read(&format!("First:\n{f}\n\nThen:\n{f}\nDone.")),
            Ok(("First:".into(), vec![call("f", "{}"), call("f", "{}")]))
        );
        // An argument can hold the text that ends a call.
        let html =
            "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": \"</tool_call>\"}}</tool_call>";
        assert_eq!(
            read(&format!("{html}\n{f}")),
            Ok((
                String::new(),
                vec![call("f", "{\"a\": \"</tool_call>\"}"), call("f", "{}")]
            ))
        );
        // Other templates write no tool calls.
        let chatml = Template::ChatMl { system: None };
        let text = "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>";
        assert_eq!(
            chatml.read_reply(text, &[]),
            Ok(Message::new(Role::Assistant, text))
        );
        for (text, err) in [
            (
                "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": }}\n</tool_call>",
                "tool call 1: not JSON: bad JSON at byte 34: expected a value",
            ),
            (
                "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call><tool_call>{\"name\": \"g\"",
                "tool call 2 has no </tool_call>",
            ),
            (
                "<tool_call>{\"arguments\": {}}</tool_call>",
                "tool call 1: no `name` string",
            ),
            (
                "<tool_call>[1]</tool_call>",
                "tool call 1: no `name` string",
            ),
            (
                "<tool_call>{\"name\": \"f\"}</tool_call>",
                "tool call 1: no `arguments`",
            ),
            (
                "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>\nThen:\n<tool_call>{}</tool_call>",
                "tool call 2: no `name` string",
            ),
        ] {
            assert_eq!(qwen3.read_reply(text, &[]), Err(err.to_string()), "{text}");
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
        let told = Told::from(template.clone());
        let mut d = Dialog::new(
            &tk,
            &told,
            None,
            Context::new(4096, 4096, tk.len(), crate::Device::Cpu),
            0.0,
            0,
            4,
        )
        .unwrap();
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
