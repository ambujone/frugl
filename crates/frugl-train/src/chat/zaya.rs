//! The chat template of ZAYA1.5 with thinking off.

use super::strip;

/// The empty think block, which every reply without thoughts has.
const BLOCK: &str = "<think></think>\n\n";
pub(super) const REPLY: &str = "<|im_start|>assistant\n<think></think>\n\n";

/// Whether `text`, whose string literals are `literals`, is this template.
pub(super) fn is(text: &str, literals: &[String]) -> bool {
    let parts = [
        "<|im_start|>system\n",
        "<|im_end|>\n",
        "<|im_start|>assistant\n",
        "\n</think>\n\n",
        BLOCK,
        REPLY,
        "<zyphra_tool_response>\n",
    ];
    let code = [
        "{{- bos_token }}",
        "preserve_thinking if preserve_thinking is defined else True",
        "'<think>' not in content and '</think>' not in content",
        "'<|im_start|>' + message.role + '\\n'",
    ];
    code.iter().all(|s| text.contains(s)) && (parts.iter()).all(|s| literals.iter().any(|l| l == s))
}

/// The text before the content of a reply and the content, which the
/// template trims together. The model reads an empty think block and does
/// not write it.
pub(super) fn reply(content: &str) -> (String, String) {
    let text = match content.contains("<think>") || content.contains("</think>") {
        true => content.to_string(),
        false => BLOCK.to_string() + content.strip_prefix("\n\n").unwrap_or(content),
    };
    let text = strip(&text);
    let blocks = [BLOCK, "<think></think>"];
    let block = blocks.iter().find(|b| text.starts_with(**b));
    let (block, content) = text.split_at(block.map_or(0, |b| b.len()));
    (format!("<|im_start|>assistant\n{block}"), content.into())
}
