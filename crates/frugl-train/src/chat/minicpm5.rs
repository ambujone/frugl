//! The chat template of MiniCPM5 with thinking off.

/// Whether `text`, whose string literals are `literals`, is this template.
pub(super) fn is(text: &str, literals: &[String]) -> bool {
    let lit = |s: &&str| literals.iter().any(|l| l == s);
    let parts = [
        "<|im_start|>system\n",
        "\n<think>\n",
        "\n</think>\n\n",
        "\n<think>\n\n</think>\n\n",
        "<|im_start|>assistant\n",
        "<think>\n\n</think>\n\n",
        "<function name=\"",
    ];
    let bare = "'<think>' not in content and '</think>' not in content";
    text.contains("{{- bos_token }}") && text.contains(bare) && parts.iter().all(lit)
}
