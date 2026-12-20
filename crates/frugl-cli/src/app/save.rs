//! Copies of a trained model. The folder of a run has the model that it
//! started from and what it learned next to each other. A copy has both in
//! one model and works without the run.
//!
//! A copy for Ollama is a GGUF file with its Modelfile. If Ollama runs it
//! gets the model too. frugl never installs Ollama and sends no model
//! anywhere.

use super::App;
use super::chat::changed;
use super::run::{self, LEARNED, Phase, SYSTEM};
use crate::http::HttpError;
use frugl_train::json::{Json, quote};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// The folder of the copies, next to those of the runs.
const FOLDER: &str = "models";

/// The most characters of a name.
const LONGEST: usize = 60;

/// A copy that the user asked for.
pub struct Copy {
    dir: PathBuf,
    /// What became of it, or nothing while it is written.
    done: Option<Result<Done, String>>,
}

/// A copy that is there.
struct Done {
    /// Whether it is ready to use, or else why Ollama does not have it.
    phase: &'static str,
    /// The lines for a terminal that talk to it.
    command: String,
}

impl Copy {
    pub fn working(&self) -> bool {
        self.done.is_none()
    }

    pub fn failed(&self) -> bool {
        matches!(self.done, Some(Err(_)))
    }

    /// The copy as the page reads it.
    pub fn json(&self) -> String {
        let (phase, error, command) = match &self.done {
            None => ("working", "", ""),
            Some(Ok(d)) => (d.phase, "", d.command.as_str()),
            Some(Err(e)) => ("failed", e.as_str(), ""),
        };
        format!(
            r#"{{"dir":{},"phase":"{phase}","error":{},"command":{}}}"#,
            quote(&self.dir.display().to_string()),
            quote(error),
            quote(command)
        )
    }
}

/// Whether the lines on the page are for PowerShell, as on Windows, and not
/// for a POSIX shell.
const POWERSHELL: bool = cfg!(windows);

/// `path` in a line for a terminal on this system.
pub fn in_terminal(path: &Path) -> String {
    in_line(path, POWERSHELL)
}

/// `path` in a line for a terminal, for PowerShell with `powershell`.
fn in_line(path: &Path, powershell: bool) -> String {
    match powershell {
        true => quoted_for_powershell(path),
        false => quoted(path, std::env::home_dir().as_deref()),
    }
}

/// `path` as PowerShell reads it.
fn quoted_for_powershell(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', "''"))
}

/// `path` as a shell reads it, with `~` for the folder `home`.
fn quoted(path: &Path, home: Option<&Path>) -> String {
    let (start, rest) = match home.and_then(|h| path.strip_prefix(h).ok()) {
        Some(rest) => ("~/", rest),
        None => ("", path),
    };
    let rest = rest.display().to_string();
    let plain = |c: char| c.is_ascii_alphanumeric() || "/-_.".contains(c);
    match rest.chars().all(plain) {
        true => format!("{start}{rest}"),
        false => format!("{start}'{}'", rest.replace('\'', r"'\''")),
    }
}

/// The line that talks to the model in `dir` in a terminal, for PowerShell
/// with `powershell`.
fn chat_command(dir: &Path, system: bool, powershell: bool) -> String {
    let path = |p: &Path| in_line(p, powershell);
    let file = path(&dir.join(SYSTEM));
    let system = match (system, powershell) {
        (false, _) => String::new(),
        (true, true) => format!(" --system (Get-Content {file} -Raw -Encoding UTF8).Trim()"),
        (true, false) => format!(r#" --system "$(cat {file})""#),
    };
    format!("frugl chat {}{system}", path(dir))
}

/// The folder of the copy `name` among the runs in `runs`. The name comes
/// from the page, so only plain ones pass, which stay inside.
fn folder(runs: &Path, name: &str) -> Result<PathBuf, HttpError> {
    let letter = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit();
    let plain = name.chars().all(|c| letter(c) || "-_.".contains(c));
    if !plain || !name.starts_with(letter) || name.len() > LONGEST {
        return Err(HttpError::new(
            400,
            "Use a short name with the letters a to z, numbers and dashes.".into(),
        ));
    }
    Ok(runs.join(FOLDER).join(name))
}

/// The name of the folder of the copy `name` for Ollama.
fn for_ollama(name: &str) -> String {
    format!("{name}-ollama")
}

/// A name for a copy of a model that learned from the examples `from`. No
/// copy in `runs` has it yet.
pub fn suggest(runs: &Path, from: &str) -> String {
    let from = from.rsplit_once('.').map_or(from, |(name, _)| name);
    let from = from.to_lowercase();
    let words = from.split(|c: char| !c.is_ascii_alphanumeric());
    let words: Vec<&str> = words.filter(|w| !w.is_empty() && *w != "the").collect();
    let mut name = words.join("-");
    name.truncate(LONGEST - 10);
    let name = match name.trim_end_matches('-') {
        "" => "my-model",
        n => n,
    };
    let there = |n: String| runs.join(FOLDER).join(n).exists();
    let free = |n: &String| !there(n.clone()) && !there(for_ollama(n));
    let more = (2..).map(|n| format!("{name}-{n}"));
    let mut names = std::iter::once(name.to_string()).chain(more);
    names.find(free).expect("one of them is free")
}

/// Starts to write a copy of the model of the run on the page, with the name
/// in the JSON `body` and for Ollama if that says so.
pub fn start(app: &'static App, body: &[u8]) -> Result<(), HttpError> {
    let busy = |e: &str| HttpError::new(409, e.into());
    let body = Json::parse(body).ok();
    let name = body.as_ref().and_then(|b| b.get("name")?.as_str());
    let name = name.unwrap_or("");
    let ollama = body.as_ref().and_then(|b| b.get("ollama")) == Some(&Json::Bool(true));
    let name = name.to_string();
    let dir = match ollama {
        true => folder(&app.dir, &name)?.with_file_name(for_ollama(&name)),
        false => folder(&app.dir, &name)?,
    };
    let mut state = app.lock();
    let state = &mut *state;
    let run = match &mut state.run {
        Some(run) if run.saving() => return Err(busy("The model is being saved already.")),
        Some(run) if run.phase == Phase::Done => run,
        Some(run) if run.active() => return Err(busy("Wait until the training is done.")),
        _ => return Err(busy("Train a model first.")),
    };
    if ollama && run.gguf == Some(false) {
        return Err(busy(
            "frugl cannot write this kind of model for Ollama yet.",
        ));
    }
    let failed = |e| HttpError::new(500, crate::file_error(&dir, &e));
    std::fs::create_dir_all(app.dir.join(FOLDER)).map_err(failed)?;
    // Only a new folder, so a copy never writes over another one.
    std::fs::create_dir(&dir).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => busy(&format!(
            "There is a model with the name {name} already. Pick another name."
        )),
        _ => failed(e),
    })?;
    // Merging needs the memory of the model that the page talks to.
    state.chat = None;
    let copy = Copy {
        dir: dir.clone(),
        done: None,
    };
    run.save(copy, ollama);
    let (from, system) = (run.dir.clone(), run.system);
    std::thread::spawn(move || {
        let write = std::panic::AssertUnwindSafe(|| match ollama {
            true => write_for_ollama(app, &from, &dir, system, &name),
            false => write(app, &from, &dir, system),
        });
        let done = std::panic::catch_unwind(write)
            .unwrap_or_else(|_| Err("frugl hit a bug. The terminal shows where".into()));
        if done.is_err() {
            // It was made for this copy a moment ago.
            let _ = std::fs::remove_dir_all(&dir);
        }
        app.run(|run| run.copy(ollama).as_mut().expect("it was started").done = Some(done));
    });
    Ok(())
}

/// Writes the model of the run in `from` to the new folder `to`.
fn write(app: &App, from: &Path, to: &Path, system: bool) -> Result<Done, String> {
    let out = to.join("model.safetensors");
    export(app, from, &out, &["--weights", "bf16"])?;
    if system {
        let to = to.join(SYSTEM);
        std::fs::copy(from.join(SYSTEM), &to).map_err(|e| crate::file_error(&to, &e))?;
    }
    Ok(Done {
        phase: "done",
        command: chat_command(to, system, POWERSHELL),
    })
}

/// Merges what the run in `from` learned into its model and writes that to
/// the file `out`, as `more` says.
fn export(app: &App, from: &Path, out: &Path, more: &[&str]) -> Result<(), String> {
    let path = |p: &Path| p.display().to_string();
    let (program, learned) = (path(&from.join("model.frugl")), path(&from.join(LEARNED)));
    let out = path(out);
    let mut export = vec!["export", &program, "--load", &learned, "--merge-lora"];
    export.extend(["-o", &out]);
    export.extend(more);
    run::frugl(app, from, &export, || ()).map_err(|e| {
        changed(from, &e).unwrap_or_else(|| format!("frugl could not save the model: {e}"))
    })
}

/// Writes the model of the run in `from` for Ollama to the new folder `to`
/// and gives it to Ollama as `name` if that runs here.
fn write_for_ollama(
    app: &App,
    from: &Path,
    to: &Path,
    system: bool,
    name: &str,
) -> Result<Done, String> {
    let names = ollama_models();
    if let Ok(names) = &names
        && names.iter().any(|n| n.eq_ignore_ascii_case(name))
    {
        return Err(format!(
            "Ollama has a model with the name {name} already. Pick another name."
        ));
    }
    let system = match system {
        true => {
            let path = from.join(SYSTEM);
            let text = std::fs::read_to_string(&path).map_err(|e| crate::file_error(&path, &e))?;
            Some(text.trim_end_matches('\n').to_string())
        }
        false => None,
    };
    let modelfile = to.join("Modelfile");
    let file = modelfile.display().to_string();
    let mut more = vec!["--gguf", "--modelfile", &file];
    if let Some(text) = &system {
        more.extend(["--system", text]);
    }
    export(app, from, &to.join(format!("{name}.gguf")), &more)?;
    let run = format!("ollama run {name}");
    match names {
        Ok(_) => {
            let create = ["create", name, "-f", &file];
            run::execute(app, from, Path::new("ollama"), &create, || ())
                .map_err(|e| format!("Ollama did not take the model: {e}"))?;
            Ok(Done {
                phase: "done",
                command: run,
            })
        }
        Err(phase) => {
            let file = in_line(&modelfile, POWERSHELL);
            Ok(Done {
                phase,
                command: format!("ollama create {name} -f {file}\n{run}"),
            })
        }
    }
}

/// The names of the models that Ollama has here, or why it does not say.
fn ollama_models() -> Result<Vec<String>, &'static str> {
    let list = Command::new("ollama")
        .arg("list")
        .stdin(Stdio::null())
        .output()
        .map_err(|_| "missing")?;
    if !list.status.success() {
        return Err("stopped");
    }
    let names = String::from_utf8_lossy(&list.stdout);
    let names = names.lines().filter_map(|l| l.split_whitespace().next());
    Ok(names
        .map(|n| n.strip_suffix(":latest").unwrap_or(n).to_string())
        .collect())
}

/// Shows the folder of the last copy in the program of the system for files.
pub fn show(app: &App) -> Result<(), HttpError> {
    let state = app.lock();
    let saved = state.run.as_ref().and_then(|r| r.saved.as_ref());
    match saved.map(|c| &c.dir).filter(|d| d.is_dir()) {
        Some(dir) => {
            super::open(dir);
            Ok(())
        }
        None => Err(HttpError::new(409, "The folder is not there.".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_stays_in_the_folder() {
        let of = |name: &str| folder(Path::new("/runs"), name).map_err(|e| e.status);
        assert_eq!(of("a-2.b_c"), Ok("/runs/models/a-2.b_c".into()));
        let long = "x".repeat(LONGEST + 1);
        for bad in [
            "", ".", "..", ".a", "-a", "../a", "a/b", "/a", "a\\b", "a b", "A", "a\n", "a\0",
            "\u{e9}", "~", "$(a)", &long,
        ] {
            assert_eq!(of(bad), Err(400), "{bad:?}");
        }
    }

    #[test]
    fn suggests_a_name_that_is_free() {
        let dir = std::env::temp_dir().join(format!("frugl-app-names-{}", std::process::id()));
        let name = |from: &str| {
            let name = suggest(&dir, from);
            assert!(folder(&dir, &name).is_ok(), "{name}");
            name
        };
        assert_eq!(name("the pirate chats"), "pirate-chats");
        assert_eq!(name("My Shop (new).csv"), "my-shop-new");
        assert_eq!(name("\u{65e5}\u{672c}.csv"), "my-model");
        name(&"long name ".repeat(20));
        std::fs::create_dir_all(dir.join("models/pirate-chats")).unwrap();
        assert_eq!(name("the pirate chats"), "pirate-chats-2");
        std::fs::create_dir_all(dir.join("models/pirate-chats-2-ollama")).unwrap();
        assert_eq!(name("the pirate chats"), "pirate-chats-3");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn one_line_talks_to_a_copy() {
        let dir = Path::new("/a b/models/x");
        assert_eq!(
            chat_command(dir, false, false),
            "frugl chat '/a b/models/x'"
        );
        assert_eq!(
            chat_command(dir, true, false),
            r#"frugl chat '/a b/models/x' --system "$(cat '/a b/models/x/system.txt')""#
        );
    }

    #[test]
    fn powershell_reads_the_lines() {
        let path = |p: &str| quoted_for_powershell(Path::new(p));
        assert_eq!(path(r"C:\Users\me\frugl-runs"), r"'C:\Users\me\frugl-runs'");
        assert_eq!(path(r"D:\it's $x"), r"'D:\it''s $x'");
        let dir = Path::new(r"C:\Users\me\my runs\models\x");
        let line = r"frugl chat 'C:\Users\me\my runs\models\x'";
        assert_eq!(chat_command(dir, false, true), line);
        let file = quoted_for_powershell(&dir.join(SYSTEM));
        assert_eq!(
            chat_command(dir, true, true),
            format!("{line} --system (Get-Content {file} -Raw -Encoding UTF8).Trim()")
        );
    }

    #[test]
    fn a_shell_reads_the_path() {
        let home = Some(Path::new("/home/me"));
        let path = |p: &str| quoted(Path::new(p), home);
        assert_eq!(path("/a/run-1"), "/a/run-1");
        assert_eq!(path("/a b/it's"), r"'/a b/it'\''s'");
        assert_eq!(path("/home/me/runs/run-1"), "~/runs/run-1");
        assert_eq!(path("/home/me/my runs"), "~/'my runs'");
        assert_eq!(path("/home/me2/runs"), "/home/me2/runs");
    }
}
