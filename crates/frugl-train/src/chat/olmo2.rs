//! What the chat template of OLMo 2 Instruct writes. The markers of its roles
//! are text and no tokens of their own.

use super::Role;

/// The start of a reply.
pub(super) const REPLY: &str = "<|assistant|>\n";

/// Whether `text`, whose string literals are `literals`, is this template,
/// which starts with `<|endoftext|>`.
pub(super) fn is(text: &str, literals: &[String]) -> bool {
    let lit = |s: &str| literals.iter().any(|l| l == s);
    let ends = "message['content'] + eos_token }}{% endif %}";
    ["<|system|>\n", "<|user|>\n", REPLY].into_iter().all(lit)
        && text.starts_with("{{ bos_token }}{% for message in messages %}")
        && text.contains(ends)
}

/// A message of the system or the user.
pub(super) fn message(role: Role, content: &str) -> String {
    format!("<|{}|>\n{content}\n", role.name())
}

/// `text` with a space in each marker of a role, such as `< |user|>`, as
/// `Tokenizer::plain` writes one in a special token.
pub(super) fn plain(text: &str) -> String {
    let markers = ["|system|>", "|user|>", "|assistant|>"];
    (markers.iter()).fold(text.to_string(), |text, m| {
        text.replace(&format!("<{m}"), &format!("< {m}"))
    })
}
