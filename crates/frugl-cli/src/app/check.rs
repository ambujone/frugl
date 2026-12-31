//! Whether the page can train a model of Hugging Face that is not on its
//! list. That is known before the weights download, from its small files.

use super::{Refusal, WEIGHTS};
use crate::fit::{self, Room};
use crate::hub::{self, Hub, Miss};
use frugl_train::names::{CONFIG, INDEX, TOKENIZER, WEIGHTS as WEIGHT_FILE, model_file, name_of};
use frugl_train::{Lora, NewOptions, Told, Tune};
use std::path::Path;

/// The kinds of models that the page can train, as their names say them.
const KINDS: &str = "Llama, Mistral, Qwen 2, Qwen 2.5, Qwen 3, Qwen 3.5, Qwen 3.8, Qwen 4, Qwen VL, \
                     Gemma 3, Gemma 4, GPT-2, Nanbeige 4.3, LFM3, Dory 2.0, Nemotron 3, \
                     Granite 3.3 and 4.2, ZAYA, SmolLM3, OLMo 2 and 3, Aion and MiniCPM5-MoE";

/// What Hugging Face says some models are for that share a kind with chat
/// models but do not answer in words.
const NOT_CHAT: [(&str, &str); 4] = [
    ("feature-extraction", "turns text into numbers for a search"),
    ("sentence-similarity", "says how alike two texts are"),
    ("text-ranking", "puts the results of a search in order"),
    ("text-classification", "sorts text into fixed classes"),
];

/// What is known of a model once it was checked.
pub struct Checked {
    /// Its id as Hugging Face writes it.
    pub id: String,
    /// The bytes that frugl downloads for it.
    pub bytes: u64,
    pub room: Result<Room, Refusal>,
    /// Whether frugl can write it for Ollama, if it can train it.
    pub gguf: Option<bool>,
}

/// Checks whether the page can train model `id` in `limit` bytes. The
/// weights are not downloaded, only files of a few kilobytes.
pub fn check(id: &str, limit: Option<u64>) -> Checked {
    let (mut name, mut bytes) = (id.to_string(), 0);
    let room = room(&mut name, &mut bytes, limit);
    let gguf = (room.is_ok()).then(|| runs_in_ollama(&name)).flatten();
    Checked {
        id: name,
        bytes,
        room,
        gguf,
    }
}

/// Whether frugl can write model `id` for Ollama, once its small files are
/// here.
pub fn runs_in_ollama(id: &str) -> Option<bool> {
    let config = hub::local(id, hub::Need::Config).ok()?;
    let dir = Path::new(&config).parent()?;
    Some(frugl_train::runs_in_ollama(dir).is_ok())
}

fn room(id: &mut String, bytes: &mut u64, limit: Option<u64>) -> Result<Room, Refusal> {
    let mut base = None;
    let dir = match hub::downloaded(id) {
        Some(dir) => dir,
        None => {
            let hub = Hub::from_env();
            let repo = hub.repo(id).map_err(|m| say(m, id))?;
            if let Some(named) = &repo.id {
                *id = named.clone();
            }
            can_train_files(&repo)?;
            if repo.gated && !hub.has_token() {
                return Err(say(Miss::Locked(String::new()), id));
            }
            let dir = hub::cache_dir(id).map_err(Refusal::new)?;
            base = repo.base.clone();
            *bytes = (hub.bring_small(id, repo, &dir)).map_err(|m| say(m, id))?;
            dir
        }
    };
    can_train_kind(&dir).map_err(|e| kind(id, &e, base))?;
    let text = frugl_train::template_text(&model_file(&dir, TOKENIZER));
    match text.and_then(|t| t.as_deref().map(Told::known).transpose()) {
        Ok(Some(_)) => {}
        Ok(None) => {
            return Err(Refusal::new(
                "This model has no chat format. It can go on with a text but it was not made to \
                 chat. Look for one with Instruct, Chat or -it in its name."
                    .into(),
            ));
        }
        Err(e) => {
            eprintln!("{id}: {e}");
            return Err(Refusal::new(
                "frugl cannot write chats in the format of this model yet, so it cannot train it."
                    .into(),
            ));
        }
    }
    fit::lora_room(id, limit, &WEIGHTS).map_err(|e| unknown(id, &e))
}

/// Refuses a model without the files that frugl trains, or one that is not
/// for chat.
fn can_train_files(repo: &hub::Repo) -> Result<(), Refusal> {
    let refuse = |text: &str| {
        Err(Refusal {
            base: repo.base.clone(),
            ..Refusal::new(text.into())
        })
    };
    let has = |f| repo.has(name_of(|f| repo.has(f), f));
    let weights = has(WEIGHT_FILE) || has(INDEX);
    if repo.has("adapter_config.json") && !weights {
        return refuse(
            "This is an add-on for another model (a LoRA) and not a whole model. frugl trains \
             whole models.",
        );
    }
    if !weights && repo.has_kind(".gguf") {
        return refuse(
            "These are GGUF files. They are made for running a model and cannot be trained. \
             Use the original model that they were made from.",
        );
    }
    if !weights || !has(CONFIG) {
        return refuse(
            "This model does not have the files that frugl trains: a config.json and weights \
             in the safetensors format.",
        );
    }
    if repo.find(name_of(|f| repo.has(f), TOKENIZER)).is_none() {
        return refuse("This model has no tokenizer.json. frugl needs that file to read text.");
    }
    let task = NOT_CHAT.iter().find(|t| Some(t.0) == repo.task.as_deref());
    if let Some((_, what)) = task {
        return refuse(&format!(
            "This model was not made to chat. It {what}. Pick one that answers in words."
        ));
    }
    Ok(())
}

/// Whether frugl writes a program that trains the model in `dir`, or the
/// error of `frugl new`.
fn can_train_kind(dir: &Path) -> Result<(), String> {
    let path = model_file(dir, CONFIG);
    let config = std::fs::read(&path).map_err(|e| crate::file_error(&path, &e))?;
    let new = NewOptions {
        batch: 1,
        context: crate::tune::BATCH_TOKENS,
        file: "model.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(16, Lora::targets("all").unwrap())),
        tune: Tune::Text,
    };
    frugl_train::hf_program(&config, &new)?;
    match frugl_train::hf_is_mixture(&config) {
        true => Err("a mixture of experts".into()),
        false => Ok(()),
    }
}

/// Why `frugl new` refused the config of model `id` with the error `e`, in
/// plain words.
fn kind(id: &str, e: &str, base: Option<String>) -> Refusal {
    if e.starts_with("`quantization") {
        return Refusal {
            base,
            ..Refusal::new(
                "The weights of this model were made smaller already (quantized) and cannot be \
                 trained. Use the original model that it was made from."
                    .into(),
            )
        };
    }
    let name = e.strip_prefix("`architectures` is ");
    let name = name.and_then(|n| n.split('.').next());
    let name = match name {
        Some(n) => n.split("For").next().unwrap_or(n),
        None if e.contains("mixture of experts") => "a mixture of experts",
        None => return unknown(id, e),
    };
    Refusal::new(format!(
        "frugl cannot train this kind of model yet: {name}. It can train {KINDS} models."
    ))
}

/// A model that frugl does not take for a reason that only a developer can
/// read, which goes to the terminal.
fn unknown(id: &str, e: &str) -> Refusal {
    eprintln!("{id}: {e}");
    Refusal::new(
        "frugl cannot train this model yet. The terminal window says what it does not know.".into(),
    )
}

/// What a person can do about a model, or a search, that did not come.
pub fn say(m: Miss, id: &str) -> Refusal {
    let text = match m {
        Miss::Locked(_) => {
            let first = "This model is locked until you accept its license. Open its page on \
                         Hugging Face, log in and accept it.";
            let start = match cfg!(windows) {
                true => "$env:HF_TOKEN = \"YOUR_TOKEN\"; frugl app",
                false => "HF_TOKEN=YOUR_TOKEN frugl app",
            };
            let then = match Hub::from_env().has_token() {
                true => " Use the account of your access token. Then press Search again. Some \
                         owners take a while to let people in."
                    .to_string(),
                false => format!(
                    " Then make an access token that can read and start frugl app again with \
                     {start}. Or pick a model without a license."
                ),
            };
            return Refusal {
                locked: true,
                ..Refusal::new(format!("{first}{then}"))
            };
        }
        Miss::Unknown(_) => {
            let token = match Hub::from_env().has_token() {
                true => " Your access token could also be an old one.",
                false => "",
            };
            return Refusal {
                missing: true,
                ..Refusal::new(format!(
                    "Hugging Face has no public model with the name {id}. Check the spelling or type \
                 a part of the name to search. The model could also be private.{token}"
                ))
            };
        }
        Miss::Offline(_) => format!(
            "frugl cannot reach Hugging Face. Check your internet connection and press Search \
             again.{}",
            copy_hint(id)
        ),
        Miss::NotAsked(e) => format!("{e}.{}", copy_hint(id)),
        Miss::Damaged(e) | Miss::Full(e) | Miss::Other(e) => {
            eprintln!("{id}: {e}");
            "frugl could not ask Hugging Face about this. The terminal window says why. Try \
             again in a minute."
                .into()
        }
    };
    Refusal::new(text)
}

/// The error `e` of a command that needs the internet or the disk, for the page of
/// somebody who ran no command.
pub fn plain(e: &str) -> String {
    let has = |words: &[&str]| words.iter().any(|w| e.contains(w));
    if is_full(e) {
        return "The disk of this computer is full. Delete files that you do not need or empty \
                the trash. Then try again. What is here already stays."
            .into();
    }
    if has(&["does not match"]) {
        return "The AI came damaged over the internet. Try again.".into();
    }
    if has(&[
        "cannot reach",
        "could not reach",
        "could not resolve",
        "Could not resolve",
        "the download of",
    ]) {
        return "frugl cannot reach huggingface.co, where the AI comes from. Is this computer \
                online? Then try again. It goes on where it stopped. Some offices block that \
                address."
            .into();
    }
    e.replace("Run the same command again", "Try again")
        .replace("run the same command again", "try again")
}

/// Whether the error `e` is that of a full disk, as frugl, Linux and macOS, and Windows
/// say it.
pub fn is_full(e: &str) -> bool {
    let words = ["took no more", "No space left", "not enough space"];
    words.iter().any(|w| e.contains(w))
}

/// How to bring model `id` without internet, or nothing if `id` is only
/// words that somebody searched for.
fn copy_hint(id: &str) -> String {
    if !hub::is_id(id) {
        return String::new();
    }
    match hub::cache_dir(id) {
        Ok(dir) => format!(" {}.", hub::copy_hint(id, &dir, hub::Need::Model)),
        Err(_) => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reasons are those that `frugl new` gives, so this fails if it
    /// words them in another way.
    #[test]
    fn a_kind_that_frugl_does_not_train_is_named() {
        let dir = std::env::temp_dir().join(format!("frugl-app-kind-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let text = |config: &str| {
            std::fs::write(dir.join("config.json"), config).unwrap();
            let e = can_train_kind(&dir).unwrap_err();
            let r = kind("o/m", &e, Some("o/first".into()));
            (r.text, r.base.is_some())
        };
        let (phi, base) = text(r#"{"architectures": ["Phi3ForCausalLM"]}"#);
        assert_eq!(
            phi,
            "frugl cannot train this kind of model yet: Phi3. It can train Llama, Mistral, \
             Qwen 2, Qwen 2.5, Qwen 3, Qwen 3.5, Qwen 3.8, Qwen 4, Qwen VL, Gemma 3, Gemma 4, \
             GPT-2, Nanbeige 4.3, LFM3, Dory 2.0, Nemotron 3, Granite 3.3 and 4.2, ZAYA, \
             SmolLM3, OLMo 2 and 3, Aion and MiniCPM5-MoE models."
        );
        assert!(!base);
        let llama = r#""architectures": ["LlamaForCausalLM"], "hidden_size": 64,
            "intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 1,
            "vocab_size": 64"#;
        for small in [
            r#""quantization_config": {"bits": 4}"#,
            r#""quantization": {"bits": 4}"#,
        ] {
            let (text, base) = text(&format!("{{{llama}, {small}}}"));
            assert!(text.contains("made smaller already"), "{text}");
            assert!(base);
        }
        let (moe, _) = text(
            r#"{"architectures": ["Qwen3MoeForCausalLM"], "hidden_size": 64,
            "moe_intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 1,
            "num_experts": 4, "num_experts_per_tok": 2, "vocab_size": 64}"#,
        );
        assert!(moe.contains("yet: a mixture of experts. "), "{moe}");
        let gemma4 = include_str!("../../../frugl-train/tests/gemma4_config.json");
        let (rope, _) = text(&format!(
            "{{{llama}, \"rope_scaling\": {{\"rope_type\": \"yarn\"}}}}"
        ));
        assert!(rope.contains("The terminal window says"), "{rope}");
        let gpt2 = r#"{"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2",
            "n_embd": 64, "n_head": 2, "n_layer": 1, "n_positions": 1024, "vocab_size": 64}"#;
        for config in [&format!("{{{llama}}}"), gemma4, gpt2] {
            std::fs::write(dir.join("config.json"), config).unwrap();
            can_train_kind(&dir).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
