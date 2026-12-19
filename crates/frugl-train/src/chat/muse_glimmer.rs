//! What Muse Glimmer's chat template writes around the text of a
//! conversation: its system message, which every conversation has, and the
//! content of messages, in which no special token may stand.

/// The parts of the system message before that of the conversation. The
/// template writes the date of the day after them unless it is given none.
/// frugl gives it none, so that the tokens of a conversation never change.
const HEAD: [&str; 2] = [
    "You are an open source large language model trained by Meta Superintelligence Labs",
    "Knowledge cutoff: 2026-02-28.",
];

/// The effort that the template asks for when it is given none.
const STRENGTH: &str = "Reasoning strength: 512.";

/// The last part, for a conversation without tools.
const RECIPIENTS: &str = "Use the appropriate recipient for each message:\n\n\
    - \"self\": private reasoning and tool planning.\n\
    - \"commentary\": user-visible intermediate updates while the assistant will continue \
    working, including messages sent to the user before or between tool calls.\n\
    - \"user\": messages that end the assistant turn, such as a completed response or \
    clarification question that waits for the user's reply; do not use for pre-tool updates or \
    partial responses.\n\n\
    # Valid recipients: \"self\", \"commentary\", \"user\".";

/// The strings of the template that hold what frugl writes.
pub(super) const LITERALS: [&str; 9] = [
    HEAD[0],
    "2026-02-28",
    "<|start|>system<|message|>",
    "<|start|>user<|message|>",
    "<|start|>assistant to=",
    "<|start|>assistant",
    "- \"self\": private reasoning and tool planning.\n",
    "\n# Valid recipients: ",
    "< |",
];

/// The content `text` of a message as the template writes it, with the
/// special tokens and the names of media in it broken up.
pub(super) fn content(text: &str) -> String {
    text.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

/// The system message, with `system` that of the conversation. A system
/// message that sets the reasoning strength itself takes the place of the
/// template's.
pub(super) fn system(system: Option<&str>) -> String {
    let own = content(system.unwrap_or(""))
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH");
    let mut parts = HEAD.to_vec();
    if !own.is_empty() {
        parts.push(&own);
    }
    if !own.to_lowercase().contains("reasoning strength:") {
        parts.push(STRENGTH);
    }
    parts.push(RECIPIENTS);
    format!("<|start|>system<|message|>{}<|eot|>", parts.join("\n\n"))
}
