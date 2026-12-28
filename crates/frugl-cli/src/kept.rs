//! `frugl check MODEL.gguf --like ADAPTER`: whether an exported file still has what
//! the adapter learned.

use crate::help::unknown_option;
use crate::hub::{self, Need};
use frugl_train::{PEFT_CONFIG, PEFT_FILE, printable};
use std::path::Path;

/// Compares the GGUF file `path` with the adapter after `--like` and its base model. An error
/// if the file does not have all of the training, so that a script stops there.
pub fn check(path: &str, args: &[String]) -> Result<(), String> {
    let (mut like, mut base) = (None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        let to = match a.as_str() {
            "--like" => &mut like,
            "--base" => &mut base,
            _ if a.starts_with('-') => return Err(unknown_option("check", a)),
            _ => return Err(format!("check takes only one file, got `{a}` too")),
        };
        *to = Some(rest.next().ok_or_else(|| {
            format!("{a} needs a folder, as in `frugl check {path} --like my-adapter`")
        })?);
    }
    let like = Path::new(like.ok_or_else(|| {
        format!(
            "to see whether the file still has your training write `frugl check {path} --like \
             ADAPTER`, where ADAPTER is the folder with {PEFT_FILE} and {PEFT_CONFIG}"
        )
    })?);
    if let Some(f) = ([PEFT_FILE, PEFT_CONFIG].iter()).find(|f| !like.join(f).is_file()) {
        return Err(format!(
            "{} has no {f}. --like needs the folder of the adapter, as PEFT, Unsloth and frugl \
             save it",
            like.display()
        ));
    }
    let named = frugl_train::adapter_base(like);
    let base = base.cloned().or(named).ok_or_else(|| {
        format!(
            "{} names no base model. Add --base MODEL, the id or the folder of the model that the \
             adapter was trained on",
            like.join(PEFT_CONFIG).display()
        )
    })?;
    if !Path::new(&base).exists() && !hub::is_id(&base) {
        return Err(format!(
            "there is no folder {base:?}, the base model that {} names. Add --base MODEL, the id \
             or the folder of that model",
            like.join(PEFT_CONFIG).display()
        ));
    }
    let base = hub::local(&base, Need::All)?;
    let found = frugl_train::kept(Path::new(path), like, Path::new(&base))
        .map_err(|e| format!("{path}: {e}"))?;
    match found.whole {
        true => {
            // The names in it come from the files.
            println!("{path}: {}", printable(&found.text));
            Ok(())
        }
        false => Err(format!("{path}: {}", found.text)),
    }
}
