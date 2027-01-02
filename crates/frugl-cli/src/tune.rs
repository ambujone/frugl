//! How `frugl app` and `frugl new --job` teach a small open model: a LoRA
//! on conversations, with rows as long as the examples need.

use crate::hub;
use frugl_train::{Conversation, Tokenizer, Told};
use std::path::Path;

/// The examples that each step reads, in as many batches as it takes.
pub const ROWS: usize = 4;

/// The tokens of a batch. `frugl fit` planned a step of one row of 1024,
/// and shorter rows with as many tokens take no more memory.
pub const BATCH_TOKENS: usize = 1024;

/// The lengths of a row, in tokens.
const CONTEXTS: [usize; 4] = [128, 256, 512, BATCH_TOKENS];

/// The fewest and the most steps of a run without `--steps`.
const STEPS: (u64, u64) = (60, 1500);

/// How many times a run tests the model on the examples kept aside, besides
/// the test before the first step.
const TESTS: u64 = 5;

/// The most batches of a test, as `frugl new` writes it.
const BATCHES: usize = 10;

/// The steps for `n` examples: they read twice as many as there are.
/// Training picks them at random.
pub fn steps_for(n: usize) -> u64 {
    let steps = (2 * n).div_ceil(ROWS) as u64;
    steps.next_multiple_of(TESTS).clamp(STEPS.0, STEPS.1)
}

/// The rows of `context` tokens in a batch. Each step reads [`ROWS`] in
/// whole batches.
pub fn batch(context: usize) -> usize {
    match BATCH_TOKENS / context {
        0 | 1 => 1,
        2 | 3 => 2,
        _ => ROWS,
    }
}

/// Puts the files of the model in `from` in the folder of a run, which
/// needs them for as long as it is used. A second name for the weights takes
/// no space, and they stay when the first is deleted or downloaded again. On
/// another disk they are copied. A link that leads out of the folder of the
/// model and the cache of Hugging Face stops it before it writes a file.
pub fn bring_model(from: &Path, dir: &Path) -> Result<(), String> {
    let weights = hub::weight_files(from)?;
    crate::export::check_links(from, weights.iter().map(String::as_str))?;
    crate::export::copy_model_files(from, dir)?;
    for name in weights {
        // Hugging Face's library keeps links itself.
        let file = from.join(&name);
        let file = file
            .canonicalize()
            .map_err(|e| crate::file_error(&file, &e))?;
        let to = dir.join(&name);
        std::fs::hard_link(&file, &to)
            .or_else(|e| match e.kind() {
                // Another run may have put the weights there. A copy of a file
                // onto its own second name would empty both.
                std::io::ErrorKind::AlreadyExists => Err(e),
                _ => std::fs::copy(&file, &to).map(|_| ()),
            })
            .map_err(|e| crate::file_error(&to, &e))?;
    }
    frugl_train::write_untold(dir)
}

/// The tokenizer at `path` and its chat template, without what an earlier job learned with.
pub fn template(path: &Path) -> Result<(Tokenizer, Told), String> {
    let tk = Tokenizer::read(path)?;
    let mut template = Told::find(path, &tk)?;
    template.learned = Default::default();
    Ok((tk, template))
}

/// The tokens of the row of each of `chats` with the chat template of the tokenizer at
/// `path`.
pub fn lengths(path: &Path, chats: &[Conversation]) -> Result<Vec<usize>, String> {
    each_length(path, chats)?.into_iter().collect()
}

/// As [`lengths`], or why the model cannot read a chat.
pub fn each_length(
    path: &Path,
    chats: &[Conversation],
) -> Result<Vec<Result<usize, String>>, String> {
    let (tk, template) = template(path)?;
    Ok((chats.iter())
        .map(|c| Ok(template.row_tokens(&tk, &c.messages, &c.tools)?.0.len()))
        .collect())
}

/// A row of T tokens trains on T + 1, as each is guessed from those
/// before it.
pub fn context_of(lengths: &[usize]) -> (usize, usize) {
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let t = CONTEXTS.into_iter().find(|t| longest <= t + 1);
    let t = t.unwrap_or(BATCH_TOKENS);
    (t, lengths.iter().filter(|&&n| n > t + 1).count())
}

/// Puts `to` in the place of `from`, which the program `src` from `path` has
/// once.
pub fn swap(src: &mut String, path: &str, from: &str, to: &str) -> Result<(), String> {
    match src.matches(from).count() {
        1 => {
            *src = src.replace(from, to);
            Ok(())
        }
        _ => Err(format!("{path} has no line `{}`", from.trim())),
    }
}

/// Makes each step of the program at `path` read `n` batches, which takes
/// the memory of one, and tests it on the `kept` examples kept aside before the
/// first of `steps` steps, after the last and a few times between. Its
/// learning rate falls from step to step, as large moves at the end undo
/// some of what it has learned.
pub fn set_up(path: &str, n: usize, steps: u64, kept: usize) -> Result<(), String> {
    let at = |e: std::io::Error| crate::file_error(Path::new(path), &e);
    let mut src = std::fs::read_to_string(path).map_err(at)?;
    let mut swap = |from: &str, to: &str| swap(&mut src, path, from, to);
    // More batches than hold them all would read some again.
    let batches = kept.div_ceil(ROWS / n).clamp(1, BATCHES);
    swap(
        &format!("\n  eval      every 50 on val batches {BATCHES};"),
        &format!(
            "\n  eval      every {} on val batches {batches};",
            steps.div_ceil(TESTS)
        ),
    )?;
    let accumulate = match n {
        1 => String::new(),
        n => format!("\n  accumulate {n};"),
    };
    swap(
        "\n  steps     200;",
        &format!("{accumulate}\n  steps     STEPS;"),
    )?;
    swap(
        "\noptimizer AdamW(",
        &format!("\nconst STEPS = {steps};\n\noptimizer AdamW("),
    )?;
    swap(
        "\n    p = p - lr * (",
        "\n    let rate = lr * max(1.0 - t / STEPS, 0.1);   // smaller moves towards STEPS\n    \
         p = p - rate * (",
    )?;
    std::fs::write(path, src).map_err(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_hold_the_longest_example() {
        assert_eq!(context_of(&[5, 129]), (128, 0));
        assert_eq!(context_of(&[5, 130]), (256, 0));
        assert_eq!(context_of(&[1025]), (1024, 0));
        assert_eq!(context_of(&[1026, 3, 4000]), (1024, 2));
        for t in CONTEXTS {
            assert_eq!(batch(t), (BATCH_TOKENS / t).min(ROWS));
        }
        assert_eq!((batch(300), batch(4096)), (2, 1));
    }

    /// The weights of a model are in its folder or in the cache of Hugging
    /// Face, to which its library links.
    #[cfg(unix)]
    #[test]
    fn weights_come_from_the_folder_of_the_model() {
        use std::os::unix::fs::symlink;
        let base = frugl_codegen_c::new_temp_dir("own-weights").unwrap();
        let from = base.join("models--o--m/snapshots/1a");
        let blobs = base.join("models--o--m/blobs");
        std::fs::create_dir_all(&from).unwrap();
        std::fs::create_dir(&blobs).unwrap();
        std::fs::write(blobs.join("b"), "weights").unwrap();
        std::fs::write(base.join("else"), "else").unwrap();
        let index = r#"{"weight_map": {"a": "1.safetensors", "b": "2.safetensors"}}"#;
        std::fs::write(from.join("model.safetensors.index.json"), index).unwrap();
        for name in ["1.safetensors", "2.safetensors"] {
            symlink("../../blobs/b", from.join(name)).unwrap();
        }
        let run = |name: &str| {
            let dir = base.join(name);
            std::fs::create_dir(&dir).unwrap();
            (bring_model(&from, &dir), dir)
        };
        let (done, dir) = run("whole");
        assert_eq!(done, Ok(()));
        assert_eq!(
            std::fs::read(dir.join("2.safetensors")).unwrap(),
            b"weights"
        );
        std::fs::remove_file(from.join("2.safetensors")).unwrap();
        symlink(base.join("else"), from.join("2.safetensors")).unwrap();
        // Also next to a config.json that is not one of a model.
        for name in ["other", "config"] {
            let (done, dir) = run(name);
            assert!(done.unwrap_err().contains("2.safetensors is a link to "));
            assert_eq!(std::fs::read_dir(dir).unwrap().count(), 0);
            std::fs::write(from.join("config.json"), "{}").unwrap();
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Two runs that fill the same folder leave the model's weights whole.
    #[test]
    fn weights_already_in_the_folder_stay_whole() {
        let base = frugl_codegen_c::new_temp_dir("bring-model").unwrap();
        let (from, dir) = (base.join("model"), base.join("run"));
        std::fs::create_dir(&from).unwrap();
        std::fs::create_dir(&dir).unwrap();
        let weights = from.join("model.safetensors");
        std::fs::write(&weights, "weights").unwrap();
        bring_model(&from, &dir).unwrap();
        let e = bring_model(&from, &dir).unwrap_err();
        assert!(e.contains("model.safetensors: "), "{e}");
        assert_eq!(std::fs::read(&weights).unwrap(), b"weights");
        std::fs::remove_dir_all(&base).unwrap();
    }
}
