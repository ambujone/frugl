//! The search for models on Hugging Face.

use super::check::say;
use crate::hub::{self, Hub};
use frugl_train::json::Json;

/// The most models that a search gives.
const HITS: usize = 5;

/// The models that a search asks for, as some are left out.
const ASKED: usize = 64;

/// What Hugging Face says a model is for if it answers in words. Those that
/// also read pictures, such as Qwen 3.5, train as text models.
const TASKS: [&str; 3] = ["text-generation", "image-text-to-text", "any-to-any"];

/// A model that a search found.
pub struct Hit {
    pub id: String,
    /// The bytes of its weights, if Hugging Face says.
    pub bytes: Option<u64>,
    pub gated: bool,
}

/// What the user typed to find a model.
#[derive(Debug, PartialEq)]
pub enum Words {
    /// An id or a link to a model.
    Id(String),
    Search(String),
}

/// Reads what the user typed. `endpoint` is the address of Hugging Face.
pub fn words(typed: &str, endpoint: &str) -> Result<Words, String> {
    let typed = typed
        .trim()
        .trim_matches(|c: char| "\"'`“”‘’<>".contains(c))
        .trim();
    let bare = |s: &str| {
        let s = s.strip_prefix("https://").or(s.strip_prefix("http://"));
        s.map(|s| s.trim_start_matches("www.").to_string())
    };
    let host = bare(endpoint).unwrap_or_default();
    let link = bare(typed).unwrap_or(typed.to_string());
    let path = ["huggingface.co", "hf.co", &host]
        .iter()
        .filter(|h| !h.is_empty())
        .find_map(|h| link.strip_prefix(*h)?.strip_prefix('/'));
    if let Some(path) = path {
        let path = path.split(['?', '#']).next().unwrap_or("");
        let mut parts = path.split('/').filter(|p| !p.is_empty());
        let (owner, name) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
        if ["datasets", "spaces", "collections", "papers", "docs"].contains(&owner) {
            return Err(
                "This link does not lead to a model. Open the page of a model on \
                        Hugging Face and copy its address."
                    .into(),
            );
        }
        let id = format!("{owner}/{name}");
        return match hub::is_id(&id) {
            true => Ok(Words::Id(id)),
            false if !owner.is_empty() => Ok(Words::Search(owner.into())),
            false => Err("Type a name or paste the link of a model.".into()),
        };
    }
    if typed.contains("://") {
        return Err(
            "This is not a link to Hugging Face. The link of a model starts with \
                    huggingface.co."
                .into(),
        );
    }
    if hub::is_id(typed) {
        return Ok(Words::Id(typed.into()));
    }
    // Ollama writes `qwen3:0.6b`, which Hugging Face does not find.
    let text = typed.replace(':', " ");
    match text.trim() {
        "" => Err("Type a name or paste the link of a model.".into()),
        t if t.len() > 200 => Err("This is too long for a name.".into()),
        t => Ok(Words::Search(t.into())),
    }
}

/// `text` as a part of a URL.
fn escape(text: &str) -> String {
    let plain = |b: u8| b.is_ascii_alphanumeric() || b"-_.".contains(&b);
    text.bytes()
        .map(|b| match plain(b) {
            true => (b as char).to_string(),
            false => format!("%{b:02X}"),
        })
        .collect()
}

/// The models that answer in words and have `words` in their names, those
/// downloaded most first. Copies with smaller weights are left out, as they
/// cannot be trained. Only the words go to Hugging Face and no access
/// token does.
pub fn search(words: &str) -> Result<Vec<Hit>, String> {
    let query = format!(
        "models?search={}&filter=safetensors&sort=downloads&limit={ASKED}\
         &expand%5B%5D=gated&expand%5B%5D=pipeline_tag&expand%5B%5D=safetensors",
        escape(words)
    );
    let answer = Hub::from_env().without_token().ask(&query);
    let (status, body) = answer.map_err(|m| say(m, words).text)?;
    if status != "200" {
        return Err(busy());
    }
    let Ok(Json::Arr(models)) = Json::parse(&body) else {
        return Err(busy());
    };
    Ok(models.iter().filter_map(hit).take(HITS).collect())
}

fn hit(m: &Json) -> Option<Hit> {
    let id = m.get("id")?.as_str().filter(|s| hub::is_id(s))?;
    let task = m.get("pipeline_tag")?.as_str()?;
    if !TASKS.contains(&task) {
        return None;
    }
    let numbers = m.get("safetensors").and_then(|s| s.get("parameters"));
    let bytes = match numbers {
        // How many numbers of each type the weights have.
        Some(Json::Obj(types)) => Some((types.iter()).try_fold(0, |sum: u64, (t, n)| {
            sum.checked_add(n.as_u64()?.checked_mul(width(t)?)?)
        })?),
        _ => None,
    };
    Some(Hit {
        id: id.into(),
        bytes,
        gated: hub::is_gated(m),
    })
}

/// The bytes of a number of the safetensors type `t`, or `None` for a type
/// that only quantized weights have.
fn width(t: &str) -> Option<u64> {
    match t {
        "F64" => Some(8),
        "F32" => Some(4),
        "F16" | "BF16" => Some(2),
        _ => None,
    }
}

fn busy() -> String {
    "Hugging Face did not give an answer that frugl can read. Try again in a minute.".into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_id_a_link_and_words_are_told_apart() {
        let read = |typed: &str| words(typed, "https://huggingface.co");
        let id = |s: &str| Ok(Words::Id(s.into()));
        let search = |s: &str| Ok(Words::Search(s.into()));
        assert_eq!(read(" Qwen/Qwen3-1.7B\n"), id("Qwen/Qwen3-1.7B"));
        assert_eq!(read("\"Qwen/Qwen3-1.7B\""), id("Qwen/Qwen3-1.7B"));
        for link in [
            "https://huggingface.co/Qwen/Qwen3-1.7B",
            "http://www.huggingface.co/Qwen/Qwen3-1.7B/",
            "huggingface.co/Qwen/Qwen3-1.7B?library=transformers",
            "https://hf.co/Qwen/Qwen3-1.7B/blob/main/config.json#L3",
        ] {
            assert_eq!(read(link), id("Qwen/Qwen3-1.7B"), "{link}");
        }
        let own = words("http://localhost:5/a/b", "http://localhost:5");
        assert_eq!(own, id("a/b"));
        assert_eq!(read("qwen3"), search("qwen3"));
        assert_eq!(read("qwen3:0.6b"), search("qwen3 0.6b"));
        assert_eq!(read("https://huggingface.co/Qwen"), search("Qwen"));
        for (bad, why) in [
            ("", "Type a name"),
            ("  ", "Type a name"),
            ("https://huggingface.co/", "Type a name"),
            (
                "https://huggingface.co/datasets/a/b",
                "does not lead to a model",
            ),
            ("https://example.com/a/b", "not a link to Hugging Face"),
            (&"a ".repeat(200), "too long"),
        ] {
            let e = read(bad).unwrap_err();
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    /// Words cannot add anything to the question or leave its place in it.
    #[test]
    fn words_stay_words_in_a_url() {
        assert_eq!(escape("qwen3 0.6b"), "qwen3%200.6b");
        assert_eq!(
            escape("a&limit=9#/../é[1-9]"),
            "a%26limit%3D9%23%2F..%2F%C3%A9%5B1-9%5D"
        );
    }

    #[test]
    fn a_hit_has_its_size_and_whether_it_is_locked() {
        let read = |text: &str| hit(&Json::parse(text.as_bytes()).unwrap());
        let m = read(
            r#"{"id": "o/m", "pipeline_tag": "image-text-to-text", "gated": "manual",
                "safetensors": {"parameters": {"BF16": 5, "F32": 2}}}"#,
        )
        .unwrap();
        assert_eq!((&*m.id, m.bytes, m.gated), ("o/m", Some(18), true));
        let m = read(r#"{"id": "o/m", "pipeline_tag": "any-to-any", "gated": false}"#).unwrap();
        assert_eq!((m.bytes, m.gated), (None, false));
        for no in [
            r#"{"id": "o/m", "pipeline_tag": "text-generation",
                "safetensors": {"parameters": {"BF16": 5, "U32": 2}}}"#,
            r#"{"id": "o/m", "pipeline_tag": "text-generation",
                "safetensors": {"parameters": {"F32": 18446744073709551615}}}"#,
            r#"{"id": "o/m", "pipeline_tag": "text-to-image"}"#,
            r#"{"id": "o/m"}"#,
            r#"{"id": "<img src=x>", "pipeline_tag": "text-generation"}"#,
        ] {
            assert!(read(no).is_none(), "{no}");
        }
        assert!(read("{}").is_none());
    }
}
