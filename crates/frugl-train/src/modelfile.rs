//! Ollama's Modelfile for a GGUF file that frugl wrote.
//!
//! Ollama does not always use the chat template in a GGUF file as frugl
//! does. It takes one of its own for some, lets Qwen3 think before it answers
//! and tells Llama 3 today's date. So the Modelfile says what [`Template`]
//! writes, in the template language of Go.

use crate::names::{TOKENIZER, model_file};
use crate::{Message, Role, Template, Tokenizer, Told};
use std::path::Path;

/// What Ollama writes in the place of a message.
const CONTENT: &str = "{{ .Content }}";
const SYSTEM: &str = "{{ .System }}";
/// The same with `$system`, which holds the system message, before the first.
const FIRST_CONTENT: &str =
    "{{ if $system }}{{ $system }}\n\n{{ $system = \"\" }}{{ end }}{{ .Content }}";

/// The Modelfile that runs `gguf`, as its `FROM` line names it, with the chat
/// format of the model whose files are in `dir`. `system` is the system
/// message of every chat that has none of its own.
pub fn modelfile(
    dir: &Path,
    gguf: &str,
    system: Option<&str>,
    temperature: f64,
) -> Result<String, String> {
    let path = model_file(dir, TOKENIZER);
    let tk = Tokenizer::read(&path)?;
    let template = Told::find(&path, &tk)?;
    // Ollama writes the first token itself if the tokenizer does.
    let first = match tk.around() {
        Some((before, _)) => tk.decode(before),
        None => String::new(),
    };
    let mut text = format!("FROM {gguf}\n");
    let format = go_template(&template, &first)?;
    text += &format!("TEMPLATE {}\n", quoted(&format)?);
    // Without this Ollama 0.40.23 writes the format of Qwen3 and Llama 3
    // itself and does not read the TEMPLATE.
    text += "PARSER passthrough\n";
    if let Some(s) = system.or(template.learned.system.as_deref()) {
        text += &format!("SYSTEM {}\n", quoted(s)?);
    }
    // All that end a reply in `frugl chat`.
    let mut stops: Vec<String> = Vec::new();
    for stop in template.stops(&tk)?.iter().map(|&k| tk.decode(&[k])) {
        if !stops.contains(&stop) {
            text += &format!("PARAMETER stop {}\n", quoted(&stop)?);
            stops.push(stop);
        }
    }
    text += &format!("PARAMETER temperature {temperature}\n");
    Ok(text)
}

/// Whether `frugl export --gguf --modelfile` can write the model in `dir` for
/// Ollama. Without a tokenizer.json only its config says so.
pub fn runs_in_ollama(dir: &Path) -> Result<(), String> {
    let tokenizer = model_file(dir, TOKENIZER).exists();
    crate::hf::known_gguf(dir, tokenizer)?;
    if tokenizer {
        modelfile(dir, "", None, 0.0)?;
    }
    Ok(())
}

/// What `template` writes, as a template of Ollama. `first` is what Ollama
/// puts before it.
fn go_template(template: &Template, first: &str) -> Result<String, String> {
    if *template == Template::Mistral {
        return Err(
            "this chat template puts the system message in the last message of the user, which \
             frugl cannot write for Ollama"
                .into(),
        );
    }
    let start = |system| {
        let text = template.start(system, &[]);
        text.strip_prefix(first).unwrap_or(&text).to_string()
    };
    let message = |role| -> String {
        let pieces = template.message(&Message::new(role, CONTENT));
        pieces.into_iter().map(|p| p.0).collect()
    };
    // Gemma 3 has no turn for the system message. It goes in the first
    // message of the user.
    let (begin, user) = match template {
        Template::Gemma3 => (
            format!("{{{{ $system := .System }}}}{}", start(None)),
            message(Role::User).replace(CONTENT, FIRST_CONTENT),
        ),
        _ => (
            format!(
                "{{{{ if .System }}}}{}{{{{ else }}}}{}{{{{ end }}}}",
                start(Some(SYSTEM)),
                start(None)
            ),
            message(Role::User),
        ),
    };
    Ok(format!(
        "{begin}{{{{ range .Messages }}}}\
         {{{{ if eq .Role \"user\" }}}}{user}{{{{ else if eq .Role \"assistant\" }}}}{}\
         {{{{ end }}}}{{{{ end }}}}{}",
        message(Role::Assistant),
        template.reply()
    ))
}

/// `text` as a value of a Modelfile, which has no way to write three quotes
/// in a row.
fn quoted(text: &str) -> Result<String, String> {
    if text.contains("\"\"\"") {
        return Err("a Modelfile cannot hold a text with three quotes in a row".into());
    }
    Ok(format!("\"\"\"{text}\"\"\""))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_what_each_template_does() {
        let system = Some("Be kind.".to_string());
        let chatml = Template::ChatMl { system };
        assert_eq!(
            go_template(&chatml, "").unwrap(),
            "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ else }}\
             <|im_start|>system\nBe kind.<|im_end|>\n{{ end }}{{ range .Messages }}\
             {{ if eq .Role \"user\" }}<|im_start|>user\n{{ .Content }}<|im_end|>\n\
             {{ else if eq .Role \"assistant\" }}<|im_start|>assistant\n{{ .Content }}<|im_end|>\n\
             {{ end }}{{ end }}<|im_start|>assistant\n"
        );
        let qwen3 = go_template(&Template::Qwen3, "").unwrap();
        assert!(qwen3.contains("{{ else }}{{ end }}{{ range"), "{qwen3}");
        assert!(
            qwen3.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            "{qwen3}"
        );
        // Ollama writes the first token of Llama 3 itself.
        let llama3 = Template::Llama3 { date: None };
        let bos = "<|begin_of_text|>";
        assert!(!go_template(&llama3, bos).unwrap().contains(bos));
        assert_eq!(go_template(&llama3, "").unwrap().matches(bos).count(), 2);
        assert_eq!(
            go_template(&Template::Gemma3, "<bos>").unwrap(),
            "{{ $system := .System }}{{ range .Messages }}{{ if eq .Role \"user\" }}\
             <start_of_turn>user\n{{ if $system }}{{ $system }}\n\n{{ $system = \"\" }}{{ end }}\
             {{ .Content }}<end_of_turn>\n{{ else if eq .Role \"assistant\" }}\
             <start_of_turn>model\n{{ .Content }}<end_of_turn>\n{{ end }}{{ end }}\
             <start_of_turn>model\n"
        );
        assert!(go_template(&Template::Mistral, "").is_err());
        assert!(quoted("a \"\"\" b").is_err());
    }
}
