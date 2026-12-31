//! The names of the files of a model. frugl asks for a file by its name on
//! Hugging Face. A model of Mistral can have only Mistral's own files, which
//! have other names.

use std::path::{Path, PathBuf};

/// What the model is.
pub const CONFIG: &str = "config.json";
/// How a model splits text into tokens, which can take megabytes.
pub const TOKENIZER: &str = "tokenizer.json";
/// The weights of a model in one file.
pub const WEIGHTS: &str = "model.safetensors";
/// The index of weights split across several files.
pub const INDEX: &str = "model.safetensors.index.json";

/// The name of Mistral's own file beside that on Hugging Face.
pub const MISTRAL: [(&str, &str); 4] = [
    (CONFIG, "params.json"),
    (TOKENIZER, "tekken.json"),
    (INDEX, "consolidated.safetensors.index.json"),
    (WEIGHTS, "consolidated.safetensors"),
];

/// The name of the file `name` in a model that `has` files. It is Mistral's own
/// only if the model lacks `name` and has no `config.json`, as some models
/// have the files of both.
pub fn name_of(has: impl Fn(&str) -> bool, name: &str) -> &str {
    let own = MISTRAL.iter().find(|n| n.0 == name).map(|n| n.1);
    match own {
        Some(own) if !has(name) && !has(CONFIG) && (has(own) || has(MISTRAL[0].1)) => own,
        _ => name,
    }
}

/// The path of the file `name` of the model in `dir`, as [`name_of`] says.
pub fn model_file(dir: &Path, name: &str) -> PathBuf {
    dir.join(name_of(|f| dir.join(f).exists(), name))
}

/// The program `src` for the model in `dir` with the names of its tokenizer and
/// its weights.
pub fn with_names(src: String, dir: &Path) -> String {
    let names = MISTRAL[1..].iter().map(|n| n.0);
    names.fold(src, |src, name| {
        src.replace(name, name_of(|f| dir.join(f).exists(), name))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_with_a_config_json_keeps_the_names_of_hugging_face() {
        let own = MISTRAL.map(|n| n.1);
        let name = |files: &[&str], name| name_of(|f| files.contains(&f), name).to_string();
        for (hf, own_name) in MISTRAL {
            assert_eq!(name(&own, hf), own_name);
            assert_eq!(name(&["params.json"], hf), own_name);
            assert_eq!(name(&[&own[..], &[CONFIG]].concat(), hf), hf);
            assert_eq!(name(&[&own[..], &[hf]].concat(), hf), hf);
            assert_eq!(name(&[], hf), hf);
        }
        // Next to a program there is no params.json.
        assert_eq!(name(&["tekken.json"], TOKENIZER), "tekken.json");
        assert_eq!(
            name(&own, "generation_config.json"),
            "generation_config.json"
        );
    }

    #[test]
    fn a_program_names_the_files_of_its_model() {
        let dir = std::env::temp_dir().join(format!("frugl-names-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = "from \"model.safetensors.index.json\"; // --tokenizer tokenizer.json, tokenizer_config.json\n";
        assert_eq!(with_names(src.into(), &dir), src);
        std::fs::write(dir.join("params.json"), "{}").unwrap();
        assert_eq!(
            with_names(src.into(), &dir),
            "from \"consolidated.safetensors.index.json\"; // --tokenizer tekken.json, tokenizer_config.json\n"
        );
        assert_eq!(model_file(&dir, CONFIG), dir.join("params.json"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
