//! The tokens of a chat for `bench/chat-check/compare.py`: for training, for the
//! answer and with what each tool learns, as JSON.
//!
//!     cargo run --release -p frugl-train --example chat_tokens -- MODEL CHAT.json

use frugl_train::json::quote;
use frugl_train::{Chat, ChatModel, Fault};
use std::path::Path;

fn list(faults: &[Fault]) -> String {
    let all: Vec<String> = faults.iter().map(|f| quote(&f.what)).collect();
    format!("[{}]", all.join(", "))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, chat] = &args[..] else {
        return Err("usage: chat_tokens MODEL CHAT.json".into());
    };
    let model = ChatModel::read(&Path::new(model).join("tokenizer.json"))?;
    let text = std::fs::read_to_string(chat).map_err(|e| format!("{chat}: {e}"))?;
    let chat = Chat::parse(&text)?;
    let [train, prompt] = model.both(&chat, &[])?;
    let look = model.look(&chat, &[], None)?;
    let views = look.views.iter().map(|v| {
        let learned: Vec<u8> = v.learned.iter().map(|&l| l.into()).collect();
        let faults = list(&v.faults);
        let (tool, tokens) = (v.tool, &v.tokens);
        format!(
            "{tool:?}: {{\"tokens\": {tokens:?}, \"learned\": {learned:?}, \"faults\": {faults}}}"
        )
    });
    let views = views.collect::<Vec<_>>().join(", ");
    let faults = list(&look.faults);
    println!(
        "{{\"train\": {train:?}, \"prompt\": {prompt:?}, \"faults\": {faults}, \"views\": {{{views}}}}}"
    );
    Ok(())
}
