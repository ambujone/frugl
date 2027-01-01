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

/// The folders where Ollama may have its models.
fn homes() -> Vec<PathBuf> {
    match std::env::var_os("OLLAMA_MODELS") {
        Some(dir) => vec![PathBuf::from(dir)],
        // The second is that of the service on Linux.
        None => (std::env::home_dir().into_iter())
            .chain([PathBuf::from("/usr/share/ollama")])
            .map(|h| h.join(".ollama/models"))
            .collect(),
    }
}

/// The GGUF file that Ollama runs as `name`.
pub fn file(name: &str) -> Result<PathBuf, String> {
    let found = file_in(&homes(), name);
    // Ollama may have its models where only it knows.
    let shown = match &found {
        Err(_) => (Command::new("ollama").args(["show", "--modelfile", name]))
            .stdin(Stdio::null())
            .output(),
        Ok(_) => return found,
    };
    let text = shown.map_or(String::new(), |o| String::from_utf8_lossy(&o.stdout).into());
    let line = |start: &str| text.lines().find_map(|l| l.strip_prefix(start));
    let path = line("FROM ").map(PathBuf::from).filter(|p| p.is_absolute());
    match path {
        Some(path) if line("ADAPTER ").is_none() => match std::fs::File::open(&path) {
            Ok(_) => Ok(path),
            Err(e) => Err(format!(
                "Ollama has {name} in a folder that you may not read: {}. On Linux run `sudo \
                 usermod -aG ollama $USER` and log in again",
                crate::file_error(&path, &e)
            )),
        },
        _ => found,
    }
}

/// Whether Ollama has a model `name`, also while it does not run.
fn taken(name: &str) -> bool {
    match models() {
        Ok(names) => has(&names, name),
        Err(_) => (tags(&homes(), name).iter()).any(|(_, dir)| dir.join("latest").is_file()),
    }
}

/// `name`, or one like it that Ollama has no model of.
fn free(name: &str) -> String {
    let more = (2..).map(|n| format!("{name}-{n}"));
    let mut names = std::iter::once(name.to_string()).chain(more);
    names.find(|n| !taken(n)).expect("a free name")
}

/// The name in Ollama of the model that trains in the folder `dir`. If Ollama
/// has one of that name, the error says so and ends with what `other` says of
/// the folder and of one whose name is free.
pub fn name_for(dir: &Path, other: impl Fn(&Path, &Path) -> String) -> Result<String, String> {
    // Such as `.`, which `mv` cannot give a name.
    let full = dir
        .canonicalize()
        .ok()
        .filter(|_| dir.file_name().is_none());
    let dir = full.as_deref().unwrap_or(dir);
    let name = super::ollama_name(&dir.file_name().unwrap_or_default().to_string_lossy());
    if !taken(&name) {
        return Ok(name);
    }
    // A name has 80 letters at most.
    let start = &name[..name.len().min(70)];
    let folder = (2..)
        .map(|n| format!("{start}-{n}"))
        .find(|other| !dir.with_file_name(other).exists() && !taken(other))
        .map(|other| dir.with_file_name(other))
        .expect("a free name");
    Err(format!(
        "Ollama has a model {name} already and frugl never replaces one. {}",
        other(dir, &folder)
    ))
}

/// Whether any of `homes` has a folder of Ollama models, also when `ollama`
/// itself is not on PATH.
fn has_manifests(homes: &[PathBuf]) -> bool {
    homes
        .iter()
        .any(|h| h.join("manifests").is_dir() || h.join("manifests-v2").is_dir())
}

/// The folders that may have a manifest for each tag of `model`, with the one of
/// `homes` that each is in. Ollama 0.40.26 keeps the models that `ollama create`
/// makes only in the first kind and older ones know only the second.
fn tags<'a>(homes: &'a [PathBuf], model: &str) -> Vec<(&'a PathBuf, PathBuf)> {
    let dir = |(kind, host): (&str, &str)| match model.matches('/').count() {
        0 => format!("{kind}/{host}/library/{model}"),
        1 => format!("{kind}/{host}/{model}"),
        _ => format!("{kind}/{model}"),
    };
    let kinds = [
        ("manifests-v2", "ollama.com"),
        ("manifests", "registry.ollama.ai"),
    ];
    (homes.iter())
        .flat_map(|h| kinds.map(|kind| (h, h.join(dir(kind)))))
        .collect()
}

/// The same with the folders where Ollama may have its models.
fn file_in(homes: &[PathBuf], name: &str) -> Result<PathBuf, String> {
    let (model, tag) = match name.rsplit_once(':') {
        Some((model, tag)) if !tag.contains('/') => (model, tag),
        _ => (name, "latest"),
    };
    let dirs = tags(homes, model);
    let there = |(_, dir): &&(_, PathBuf)| dir.join(tag).is_file();
    let (home, dir) = dirs.iter().find(there).ok_or_else(|| {
        let tags = (dirs.iter())
            .filter_map(|(_, dir)| std::fs::read_dir(dir).ok())
            .flat_map(|dir| dir.flatten());
        let mut own: Vec<String> = tags
            .map(|tag| format!("ollama:{model}:{}", tag.file_name().to_string_lossy()))
            .collect();
        own.sort_unstable();
        own.dedup();
        match own.is_empty() {
            true if matches!(models(), Err("missing")) && !has_manifests(homes) => format!(
                "Ollama is not installed. Get it from https://ollama.com/download. Then run \
                 `ollama pull {name}`"
            ),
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
    let path = dir.join(tag);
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
    let line = |name: &str| format!("load it in Ollama: ollama create {name} -f {file}");
    let why = match models() {
        Err("missing") => {
            eprintln!("note: Ollama is not installed. Get it from https://ollama.com/download");
            return line(&free(name));
        }
        Err(_) => {
            eprintln!(
                "note: Ollama does not run. Open its app or run `ollama serve`. If `ollama list` \
                 then shows {name}, write another name in the next command"
            );
            return line(&free(name));
        }
        Ok(names) if has(&names, name) => {
            eprintln!("note: Ollama has a model {name} already, which stays as it is");
            return line(&free(name));
        }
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
    line(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_file_of_a_model() {
        let home = std::env::temp_dir().join(format!("frugl-ollama-{}", std::process::id()));
        let add = |at: &str, kind: &str| {
            let path = home.join(at);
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
        add("manifests/registry.ollama.ai/library/qwen3/0.6b", "model");
        add("manifests/registry.ollama.ai/library/mine/latest", "model");
        add("manifests/registry.ollama.ai/me/other/latest", "adapter");
        add(
            "manifests/registry.ollama.ai/library/cloud/latest",
            "params",
        );
        add("manifests/hf.co/unsloth/Qwen3-GGUF/Q4_K_M", "model");
        add("manifests-v2/ollama.com/library/qwen3/0.6b", "model");
        add("manifests-v2/ollama.com/library/cafe/latest", "model");
        add("manifests-v2/hf.co/me/My-GGUF/Q8_0", "model");
        let homes = [home.join("none"), home.clone()];
        for name in [
            "qwen3:0.6b",
            "mine",
            "hf.co/unsloth/Qwen3-GGUF:Q4_K_M",
            "cafe",
            "hf.co/me/My-GGUF:Q8_0",
        ] {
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
