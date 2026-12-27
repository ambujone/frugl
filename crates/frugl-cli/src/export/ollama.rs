//! The Ollama of this computer. frugl never installs it.

use std::path::Path;
use std::process::{Command, Stdio};

/// The names of the models that Ollama has here, or why it does not say.
pub fn models() -> Result<Vec<String>, &'static str> {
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

/// Whether `name` is one of `names`. Ollama does not tell capitals apart.
pub fn has(names: &[String], name: &str) -> bool {
    names.iter().any(|n| n.eq_ignore_ascii_case(name))
}

/// Gives the model of `modelfile` to Ollama as `name` if that runs here and has
/// no model of that name. Returns the line for a terminal that comes next.
pub fn load(name: &str, modelfile: &Path) -> String {
    let file = crate::app::in_terminal(modelfile);
    let line = format!("load it in Ollama: ollama create {name} -f {file}");
    let why = match models() {
        Err(_) => return line,
        Ok(names) if has(&names, name) => "it has a model of that name already".to_string(),
        Ok(_) => {
            let mut create = Command::new("ollama");
            create.args(["create", name, "-f"]).arg(modelfile);
            match create.stdin(Stdio::null()).output() {
                Ok(o) if o.status.success() => return format!("talk to it: ollama run {name}"),
                // Its progress is there too, and the reason is the last line.
                Ok(o) => {
                    let text = String::from_utf8_lossy(&o.stderr);
                    text.trim().lines().last().unwrap_or("").to_string()
                }
                Err(e) => e.to_string(),
            }
        }
    };
    eprintln!("note: Ollama did not get the model {name}: {why}");
    line
}
