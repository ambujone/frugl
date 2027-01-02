//! The chat template of MiniCPM5 with thinking off.

/// Whether every reply of this template has a think block, if `text`, whose string
/// literals are `literals`, is one of MiniCPM5. That of the 1B model writes only
/// the thoughts after the last user message.
pub(super) fn blocks(text: &str, literals: &[String]) -> Option<bool> {
    let lit = |s: &&str| literals.iter().any(|l| l == s);
    let parts = [
        "<|im_start|>system\n",
        "\n<think>\n",
        "\n</think>\n\n",
        "<|im_start|>assistant\n",
        "<think>\n\n</think>\n\n",
        "<function name=\"",
    ];
    let code = [
        "{{- bos_token }}",
        // Another version adds instructions of its own to the system message.
        r"'<|im_start|>system\n' + messages[0].content + '<|im_end|>\n'",
    ];
    if !code.iter().all(|s| text.contains(s)) || !parts.iter().all(lit) {
        return None;
    }
    if text.contains("'<think>' not in content and '</think>' not in content") {
        return lit(&"\n<think>\n\n</think>\n\n").then_some(true);
    }
    let last =
        "{%- if loop.index0 > ns.last_query_index %}\n            {%- if reasoning_content %}";
    (text.contains(last) && text.contains("enable_thinking is false")).then_some(false)
}

#[cfg(test)]
mod tests {
    use crate::Template;
    use crate::chat::{Message, Role};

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
        assert_eq!(
            Template::known(text),
            Ok(Template::MiniCpm5 { blocks: true })
        );
        let adds = text.replace("messages[0].content", "_system");
        assert!(Template::known(&adds).unwrap_err().contains("<think>"));
    }

    /// The template of the 1B model writes no empty think block in a reply, and a
    /// chat starts one with it. So the model learns its last reply after one.
    #[test]
    fn a_reply_of_the_1b_model_is_learned_as_it_is_written_in_chat() {
        let tk = crate::chat::tests::tokenizer(false, &[]);
        let t = Template::MiniCpm5 { blocks: false };
        let user = |s| Message::new(Role::User, s);
        let reply = |s| Message::new(Role::Assistant, s);
        let row = [user("a"), reply("b"), user("c"), reply("d")];
        let (tokens, learned) = t.row_tokens(&tk, &row, &[]).unwrap();
        let (chat, _) = t.tokens(&tk, &row[..3], &[], true).unwrap();
        assert!(tokens.starts_with(&chat));
        assert!(learned[chat.len()]);
        let row = [user("a"), reply("<think>\nb\n</think>\n\nc")];
        let whole = t.tokens(&tk, &row, &[], false).unwrap();
        assert_eq!(t.row_tokens(&tk, &row, &[]).unwrap(), whole);
    }
}
