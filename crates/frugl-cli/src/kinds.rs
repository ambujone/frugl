//! Checks that the data files of a program are of the kind that its model
//! learns from, before any of them is read, and says how to write them if
//! not.

use std::path::{Path, PathBuf};

use crate::app::in_terminal;
use frugl_front::Module;

/// The line of a file of conversations that the errors show.
const CHAT: &str = r#"{"messages": [{"role": "user", "content": "QUESTION"}, {"role": "assistant", "content": "ANSWER"}]}"#;

fn is(path: &Path, ext: &str) -> bool {
    path.extension().is_some_and(|e| e == ext)
}

/// Fails if program `m` in `dir`, with `data` in place of its first data
/// file, mixes conversations, text and tokens, or gives text to a model
/// whose tokenizer is known: `tokenizer`, or the one next to the weights
/// that it starts from. `resumed` says that it starts from a checkpoint of
/// its own instead, which knows what it was trained on.
pub fn check(
    m: &Module,
    dir: &Path,
    data: Option<&Path>,
    tokenizer: Option<&Path>,
    resumed: bool,
) -> Result<(), String> {
    let train = m.train.as_ref();
    // `lines` takes text.
    let Some(train) = train.filter(|t| t.grpo.is_none() && t.answer_after.is_none()) else {
        return Ok(());
    };
    let files: Vec<PathBuf> = (train.data.iter().enumerate())
        .map(|(k, (_, file))| match data {
            Some(p) if k == 0 => p.to_path_buf(),
            _ => dir.join(file),
        })
        .collect();
    let find = |ext: &str| files.iter().find(|f| is(f, ext));
    let plain = find("txt").or(find("bin"));
    if let (Some(chats), Some(plain)) = (find("jsonl"), plain) {
        let what = if is(plain, "txt") { "text" } else { "tokens" };
        return Err(format!(
            "{} holds {what} and {} holds conversations, but a program learns from one kind of file\n  \
             to teach it answers, write a .jsonl file with a conversation on each line:\n    {CHAT}\n  \
             to teach it plain text, use the program that `frugl new` writes without --chat",
            plain.display(),
            chats.display()
        ));
    }
    // The weights of a model from Hugging Face come with its tokenizer.
    let weights = (train.checkpoint.as_ref())
        .map(|f| dir.join(f))
        .filter(|f| is(f, "safetensors"));
    let beside = (weights.as_ref())
        .map(|f| f.with_file_name("tokenizer.json"))
        .filter(|f| f.exists());
    let reads_tokens = !resumed && beside.is_some() || weights.is_some() && tokenizer.is_some();
    if find("txt").is_none() || !reads_tokens && find("bin").is_none() {
        return Ok(());
    }
    let tokenizer = tokenizer.or(beside.as_deref()).map(in_terminal);
    let lines: Vec<String> = (files.iter().filter(|f| is(f, "txt")))
        .map(|f| {
            format!(
                "  frugl encode {} --tokenizer {} -o {}\n",
                in_terminal(f),
                tokenizer.as_deref().unwrap_or("tokenizer.json"),
                in_terminal(&f.with_extension("bin"))
            )
        })
        .collect();
    Err(format!(
        "this model learns from tokens and not from a .txt file. Turn the text into tokens:\n{}\
         then use the .bin file in place of the .txt file",
        lines.concat()
    ))
}
