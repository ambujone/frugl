//! What the chat template of Granite 3.3 writes.

/// The default system message of Granite 3.3's template, with DATE for the
/// date. The template writes today's. frugl writes that of the model's
/// release, so that the tokens of a conversation never change.
const SYSTEM: [&str; 3] = [
    "Knowledge Cutoff Date: April 2024.\nToday's Date: ",
    ".\nYou are Granite, developed by IBM.",
    " You are a helpful AI assistant.",
];
pub(super) const DATE: &str = "April 16, 2025";

/// Whether `text`, whose string literals are `literals`, is this template.
pub(super) fn is(text: &str, literals: &[String]) -> bool {
    let lit = |s: &str| literals.iter().any(|l| l == s);
    let all = [
        "<|start_of_role|>system<|end_of_role|>",
        "<|start_of_role|>",
        "<|end_of_role|>",
        "<|end_of_text|>\n",
        "<|start_of_role|>assistant",
        "%B %d, %Y",
    ];
    all.iter().chain(&SYSTEM).all(|s| lit(s))
        && text.contains("write your response between <response></response>")
}

/// The system message of a Granite 3.3 conversation without one.
pub(super) fn system() -> String {
    format!("{}{DATE}{}{}", SYSTEM[0], SYSTEM[1], SYSTEM[2])
}
