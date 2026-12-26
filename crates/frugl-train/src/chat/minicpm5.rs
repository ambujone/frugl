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
    let code = [
        "{{- bos_token }}",
        // Another version adds instructions of its own to the system message.
        r"'<|im_start|>system\n' + messages[0].content + '<|im_end|>\n'",
        "'<think>' not in content and '</think>' not in content",
    ];
    code.iter().all(|s| text.contains(s)) && parts.iter().all(lit)
}

#[cfg(test)]
mod tests {
    use crate::Template;

    #[test]
    fn knows_the_template_unless_it_adds_instructions() {
        let text = r#"{{- bos_token }}
            {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
            {%- if reasoning_content %}
                {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
            {%- elif '<think>' not in content and '</think>' not in content %}
                {{- '<|im_start|>' + message.role + '\n<think>\n\n</think>\n\n' + content }}
            {%- endif %}
            {{- '<function name="' ~ tool_call.name ~ '">' }}
            {{- '<|im_start|>assistant\n' }}{{- '<think>\n\n</think>\n\n' }}"#;
        assert_eq!(Template::known(text), Ok(Template::MiniCpm5));
        let adds = text.replace("messages[0].content", "_system");
        assert!(Template::known(&adds).unwrap_err().contains("<think>"));
    }
}
