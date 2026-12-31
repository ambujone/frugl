//! Checks that the data files of a program are of the kind that its model
//! learns from, before any of them is read, and says how to write them if
//! not.

use std::path::{Path, PathBuf};

use crate::app::in_terminal;
use frugl_front::Module;
use frugl_train::names::{TOKENIZER, model_file};

/// The line of a file of conversations that the errors show.
const CHAT: &str = r#"{"messages": [{"role": "user", "content": "QUESTION"}, {"role": "assistant", "content": "ANSWER"}]}"#;

fn is(path: &Path, ext: &str) -> bool {
    path.extension().is_some_and(|e| e == ext)
}

/// The tokenizer next to the model file `weights`.
fn beside(weights: &Path) -> Option<PathBuf> {
    Some(model_file(crate::dir_of(weights), TOKENIZER)).filter(|f| f.exists())
}

/// The file that program `m` in `dir` starts from, if it is a downloaded
/// model, which reads tokens. A safetensors file that is not there to say
/// so is taken for one if there is a tokenizer for it.
fn downloaded(m: &Module, dir: &Path, tokenizer: Option<&Path>) -> Option<PathBuf> {
    let file = dir.join(m.train.as_ref()?.checkpoint.as_ref()?);
    frugl_train::reads_tokens(&file)
        .unwrap_or_else(|| {
            is(&file, "safetensors") && (tokenizer.is_some() || beside(&file).is_some())
        })
        .then_some(file)
}

/// The data files of program `m` in `dir`, with `data` in place of the
/// first.
fn files(m: &Module, dir: &Path, data: Option<&Path>) -> Vec<PathBuf> {
    let sources = m.train.iter().flat_map(|t| &t.data).enumerate();
    sources
        .map(|(k, (_, file))| frugl_train::data_path(dir, data, k, file))
        .collect()
}

/// Fails if program `m` in `dir` gives the characters of `lines` to a
/// downloaded model, which reads tokens. No data file changes that, so it
/// holds for commands that read none.
pub fn check_lines(
    m: &Module,
    dir: &Path,
    data: Option<&Path>,
    tokenizer: Option<&Path>,
) -> Result<(), String> {
    let lines = (m.train.as_ref()).is_some_and(|t| t.answer_after.is_some());
    if !lines || downloaded(m, dir, tokenizer).is_none() {
        return Ok(());
    }
    Err(format!(
        "{}: this model reads tokens and `lines` gives it characters\n  \
         to teach it answers, write a .jsonl file with a conversation on each line:\n    {CHAT}\n  \
         then use the program that `frugl new --chat` writes",
        files(m, dir, data)[0].display()
    ))
}

/// Fails if program `m` in `dir`, with `data` in place of its first data
/// file, mixes conversations, text and tokens, or gives text to a
/// downloaded model, whose tokenizer is `tokenizer` or the one next to it.
/// `resumed` says that it starts from a checkpoint of its own instead,
/// which knows what it was trained on. `lines` gives characters, so it
/// fails for a model that reads tokens even then.
pub fn check(
    m: &Module,
    dir: &Path,
    data: Option<&Path>,
    tokenizer: Option<&Path>,
    resumed: bool,
) -> Result<(), String> {
    let Some(train) = m.train.as_ref().filter(|t| t.grpo.is_none()) else {
        return Ok(());
    };
    if train.answer_after.is_some() {
        return check_lines(m, dir, data, tokenizer);
    }
    let files = files(m, dir, data);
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
    let weights = downloaded(m, dir, tokenizer);
    let reads_tokens = weights.is_some() && (!resumed || tokenizer.is_some());
    if find("txt").is_none() || !reads_tokens && find("bin").is_none() {
        return Ok(());
    }
    let beside = weights.as_deref().and_then(beside);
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
