//! `frugl fmt`: writes programs in one style.

use crate::program::source;
use crate::{file_error, help::unknown_option};
use std::path::Path;

/// Formats the files, or with `--check` says which are not formatted. A
/// file that does not parse stays as it is and the others are still done.
pub fn command(args: &[String]) -> Result<(), String> {
    let (options, files): (Vec<&String>, Vec<&String>) =
        args.iter().partition(|a| a.starts_with('-'));
    if let Some(o) = options.iter().find(|o| **o != "--check") {
        return Err(unknown_option("fmt", o));
    }
    let check = !options.is_empty();
    if files.is_empty() {
        return Err("`fmt` needs a file, see `frugl help fmt`".into());
    }
    let (mut changed, mut failed) = (Vec::new(), 0);
    for path in &files {
        match format(path, check) {
            Ok(true) => changed.push(path.as_str()),
            Ok(false) => {}
            Err(e) => {
                eprintln!("{}", e.trim_end());
                failed += 1;
            }
        }
    }
    for path in &changed {
        match check {
            true => println!("{path}: not formatted"),
            false => println!("{path}: formatted"),
        }
    }
    let count = |n: usize| match n {
        1 => "1 file".to_string(),
        n => format!("{n} files"),
    };
    if failed > 0 {
        return Err(format!("could not format {}", count(failed)));
    }
    if check && !changed.is_empty() {
        let n = count(changed.len());
        return Err(format!("run `frugl fmt` on {n}"));
    }
    Ok(())
}

/// Formats the file at `path`, unless `check`, and says whether that changes
/// it.
fn format(path: &str, check: bool) -> Result<bool, String> {
    if !path.ends_with(".frugl") {
        return Err(format!("`fmt` needs a .frugl program, got `{path}`"));
    }
    let src = source(path)?;
    let out = frugl_front::format(&src).map_err(|d| d.render(path, &src))?;
    if out != src && !check {
        let path = Path::new(path);
        frugl_train::write_file(path, |f| {
            std::io::Write::write_all(f, out.as_bytes()).map_err(|e| file_error(path, &e))
        })?;
    }
    Ok(out != src)
}
