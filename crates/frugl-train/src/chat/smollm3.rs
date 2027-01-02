//! What the chat template of SmolLM3 writes with its thinking turned off.

use super::is_space;

/// The start of a reply.
pub(super) const REPLY: &str = "<|im_start|>assistant\n<think>\n\n</think>\n";

/// The system message up to the instructions, with DATE for the date. The
/// template writes today's. frugl writes that of the model's release, so that
/// the tokens of a conversation never change.
const HEAD: [&str; 3] = [
    "## Metadata\n\n",
    "Knowledge Cutoff Date: June 2025\n",
    "Today Date: ",
];
pub(super) const DATE: &str = "08 July 2025";
const INSTRUCTIONS: &str = "## Custom Instructions\n\n";
const DEFAULT: &str = "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n";
/// What a system message holds to stand alone, without what the template
/// writes around it.
const ALONE: &str = "/system_override";

/// Why a system message that turns thinking on is refused.
pub(super) const THINKS: &str = "`/think` in the system message turns on the thinking of SmolLM3, which frugl \
     writes turned off. Take `/think` out of the message";

/// Whether `text`, whose string literals are `literals`, is this template.
pub(super) fn is(text: &str, literals: &[String]) -> bool {
    let lit = |s: &&str| literals.iter().any(|l| l == s);
    let parts = [
        "<|im_start|>assistant\n",
        "<think>\n\n</think>\n",
        INSTRUCTIONS,
        DEFAULT,
        ALONE,
        "%d %B %Y",
    ];
    let content = r#"content.lstrip("\n") + "<|im_end|>\n""#;
    HEAD.iter().chain(&parts).all(lit) && text.contains(content)
}

/// Whether the system message `system` turns thinking on.
pub(super) fn thinks(system: &str) -> bool {
    system.contains("/think") && !system.contains("/no_think")
}

/// The text before the first message. The system message ends with
/// `<|im_end|>` only if it stands alone, as the template has it.
pub(super) fn start(system: Option<&str>) -> String {
    let system = system.unwrap_or("");
    let custom = system.replace("/no_think", "").replace("/think", "");
    let custom = custom.trim_end_matches(is_space);
    if system.contains(ALONE) {
        let custom = custom.replace(ALONE, "");
        return format!(
            "<|im_start|>system\n{}<|im_end|>\n",
            custom.trim_end_matches(is_space)
        );
    }
    let custom = match custom {
        "" => DEFAULT.to_string(),
        _ => format!("{custom}\n\n"),
    };
    format!(
        "<|im_start|>system\n{}{DATE}\nReasoning Mode: /no_think\n\n{INSTRUCTIONS}{custom}",
        HEAD.concat()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python takes these four for spaces and Rust does not.
    #[test]
    fn a_system_message_of_separators_is_empty() {
        assert_eq!(start(Some("\u{1c}\u{1d} \u{1e}\u{1f}")), start(None));
        assert_eq!(start(Some("Be brief.\u{1c}")), start(Some("Be brief.")));
    }
}
