//! The Ollama of this computer. frugl never installs it.

use frugl_train::json::Json;
use std::path::{Path, PathBuf};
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

/// The GGUF file that Ollama runs as `name`.
pub fn file(name: &str) -> Result<PathBuf, String> {
    let homes = match std::env::var_os("OLLAMA_MODELS") {
        Some(dir) => vec![PathBuf::from(dir)],
        // The second is that of the service on Linux.
        None => (std::env::home_dir().into_iter())
            .chain([PathBuf::from("/usr/share/ollama")])
            .map(|h| h.join(".ollama/models"))
            .collect(),
    };
    file_in(&homes, name)
}

/// The same with the folders where Ollama may have its models.
fn file_in(homes: &[PathBuf], name: &str) -> Result<PathBuf, String> {
    let (model, tag) = match name.rsplit_once(':') {
        Some((model, tag)) if !tag.contains('/') => (model, tag),
        _ => (name, "latest"),
    };
    let full = match model.matches('/').count() {
        0 => format!("registry.ollama.ai/library/{model}"),
        1 => format!("registry.ollama.ai/{model}"),
        _ => model.to_string(),
    };
    let there = |home: &&PathBuf| home.join("manifests").join(&full).join(tag).is_file();
    let home = homes.iter().find(there).ok_or_else(|| {
        let tags = (homes.iter())
            .filter_map(|h| std::fs::read_dir(h.join("manifests").join(&full)).ok())
            .flat_map(|dir| dir.flatten());
        let mut own: Vec<String> = tags
            .map(|tag| format!("ollama:{model}:{}", tag.file_name().to_string_lossy()))
            .collect();
        own.sort_unstable();
        match own.is_empty() {
            true => format!(
                "Ollama has no model {name} in {}. Get it with `ollama pull {name}`, or take a \
                 name that `ollama list` shows. If the models are in another folder, set \
                 OLLAMA_MODELS to it",
                homes[0].display()
            ),
            false => format!(
                "Ollama has no model {name}. Write one that it has: {}",
                own.join(" or ")
            ),
        }
    })?;
    let path = home.join("manifests").join(&full).join(tag);
    let text = std::fs::read(&path).map_err(|e| crate::file_error(&path, &e))?;
    let manifest = Json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = |l: &Json, key: &str| l.get(key).and_then(Json::as_str).map(str::to_string);
    let layers = match manifest.get("layers") {
        Some(Json::Arr(layers)) => &layers[..],
        _ => &[],
    };
    let is = |l: &Json, kind: &str| {
        text(l, "mediaType").is_some_and(|m| m == format!("application/vnd.ollama.image.{kind}"))
    };
    if layers.iter().any(|l| is(l, "adapter")) {
        return Err(format!(
            "{name} is a model with an adapter in Ollama. Give frugl new the model it was made from"
        ));
    }
    let digest = (layers.iter().find(|l| is(l, "model"))).and_then(|l| text(l, "digest"));
    let digest = digest.ok_or_else(|| {
        format!("{name} is no GGUF file in Ollama. Give frugl new the model's id on Hugging Face")
    })?;
    Ok(home.join("blobs").join(digest.replace(':', "-")))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_file_of_a_model() {
        let home = std::env::temp_dir().join(format!("frugl-ollama-{}", std::process::id()));
        let add = |at: &str, kind: &str| {
            let path = home.join("manifests").join(at);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let layer = |kind: &str, n: u32| {
                format!(
                    r#"{{"mediaType":"application/vnd.ollama.image.{kind}","digest":"sha256:{n}"}}"#
                )
            };
            let text = format!(
                r#"{{"layers":[{},{}]}}"#,
                layer("license", 1),
                layer(kind, 2)
            );
            std::fs::write(path, text).unwrap();
        };
        add("registry.ollama.ai/library/qwen3/0.6b", "model");
        add("registry.ollama.ai/library/mine/latest", "model");
        add("registry.ollama.ai/me/other/latest", "adapter");
        add("registry.ollama.ai/library/cloud/latest", "params");
        add("hf.co/unsloth/Qwen3-GGUF/Q4_K_M", "model");
        let homes = [home.join("none"), home.clone()];
        for name in ["qwen3:0.6b", "mine", "hf.co/unsloth/Qwen3-GGUF:Q4_K_M"] {
            let got = file_in(&homes, name);
            assert_eq!(got.unwrap(), home.join("blobs/sha256-2"), "{name}");
        }
        for (name, want) in [
            ("qwen3", "Write one that it has: ollama:qwen3:0.6b"),
            ("qwen4", "Get it with `ollama pull qwen4`"),
            ("me/other", "with an adapter"),
            ("cloud", "is no GGUF file"),
        ] {
            let e = file_in(&homes, name).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
        std::fs::remove_dir_all(&home).unwrap();
    }
}
