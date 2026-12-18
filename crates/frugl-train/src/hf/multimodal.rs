//! The text model inside a multimodal Hugging Face model.
//!
//! A multimodal model wraps a text model together with the parts that read
//! images. Its `config.json` holds the text model's settings in
//! `text_config`, and its weights hold the text model's tensors under a
//! prefix. frugl runs the text model alone. [`text_model`] gives its config
//! and [`keep_text`] its tensors as the text model has them on its own, so
//! the rest of frugl sees a text model, and `frugl export` writes one.

use super::not_quantized;
use crate::json::Json;
use crate::safetensors::TensorInfo;

/// A multimodal architecture whose text model frugl runs.
struct Wrapper {
    arch: &'static str,
    /// The architecture of its text model, if transformers has one for the
    /// text model alone with its LM head. Without one the program names the
    /// tensors as the whole model does and `frugl export` keeps its config.
    text_arch: Option<&'static str>,
    /// The `model_type` of its text model.
    text_type: &'static str,
}

const WRAPPERS: [Wrapper; 5] = [
    Wrapper {
        arch: "Gemma3ForConditionalGeneration",
        text_arch: Some("Gemma3ForCausalLM"),
        text_type: "gemma3_text",
    },
    Wrapper {
        arch: "Gemma4ForConditionalGeneration",
        text_arch: Some("Gemma4ForCausalLM"),
        text_type: "gemma4_text",
    },
    Wrapper {
        arch: "Qwen3_5ForConditionalGeneration",
        text_arch: Some("Qwen3_5ForCausalLM"),
        text_type: "qwen3_5_text",
    },
    Wrapper {
        arch: "Qwen3_5MoeForConditionalGeneration",
        text_arch: Some("Qwen3_5MoeForCausalLM"),
        text_type: "qwen3_5_moe_text",
    },
    Wrapper {
        arch: "MuseGlimmerForConditionalGeneration",
        text_arch: None,
        text_type: super::muse_glimmer::TYPE,
    },
];

/// The modules of those models that are not in the text model. `mtp` is the
/// draft head of Qwen 3.5.
const OTHER_PARTS: [&str; 9] = [
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
    "multi_modal_projector.",
    "audio_tower.",
    "embed_vision.",
    "embed_audio.",
    "visual.",
    "mtp.",
];

/// The prefix that a text model's tensors have in a multimodal model's
/// file. In the older layout, which most files on the Hub have, the LM head
/// has it too. In the newer one only the tensors of the text model's
/// `model` do.
const OLD_PREFIX: &str = "language_model.";
const NEW_PREFIX: &str = "model.language_model.";

/// The name of the architecture of `config` if it is multimodal, with the
/// config that its text model has on its own. `None` for any other config.
pub(super) fn text_model(config: &Json) -> Result<Option<(&'static str, Json)>, String> {
    let Some(Json::Arr(names)) = config.get("architectures") else {
        return Ok(None);
    };
    let wrapper = match &names[..] {
        [name] => WRAPPERS.iter().find(|w| name.as_str() == Some(w.arch)),
        _ => None,
    };
    let Some(w) = wrapper else {
        return Ok(None);
    };
    not_quantized(config)?;
    let Some(Json::Obj(mut text)) = config.get("text_config").cloned() else {
        return Err("the config has no `text_config` object".into());
    };
    let mut set = |name: &str, v: Json| match text.iter_mut().find(|m| m.0 == name) {
        Some(m) => m.1 = v,
        None => text.push((name.into(), v)),
    };
    let given = |name: &str| config.get("text_config").and_then(|t| t.get(name));
    match given("model_type").map(Json::as_str) {
        None => set("model_type", Json::Str(w.text_type.into())),
        Some(t) if t == Some(w.text_type) => {}
        Some(_) => return Err(format!("`text_config.model_type` is not {}", w.text_type)),
    }
    if let Some(arch) = w.text_arch {
        set("architectures", Json::Arr(vec![Json::Str(arch.into())]));
    }
    // transformers before version 5 ties the LM head as `text_config` says
    // and later ones as the whole config says. Both tie it by default.
    if config.get("tie_word_embeddings") == Some(&Json::Bool(false)) {
        set("tie_word_embeddings", Json::Bool(false));
    }
    // What the whole config says for the text model too.
    for name in [
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "dtype",
        "torch_dtype",
        "transformers_version",
    ] {
        if let (None, Some(v)) = (given(name), config.get(name)) {
            set(name, v.clone());
        }
    }
    Ok(Some((w.arch, Json::Obj(text))))
}

/// Keeps the text model's tensors of a multimodal model's file, under the
/// names they have in the text model alone. A file without such tensors
/// stays as it is, and so does a tensor of a part that frugl does not know.
/// Gives whether the file is a multimodal model's.
pub(crate) fn keep_text(tensors: &mut Vec<TensorInfo>) -> bool {
    if !tensors.iter().any(|t| text_name(&t.name).is_some()) {
        return false;
    }
    tensors.retain(|t| !other_part(&t.name));
    for t in tensors {
        if let Some(name) = text_name(&t.name) {
            t.name = name;
        }
    }
    true
}

/// Whether the tensor `name` of a multimodal model is in a part that is not
/// the text model.
pub(crate) fn other_part(name: &str) -> bool {
    let name = name.strip_prefix("model.").unwrap_or(name);
    OTHER_PARTS.iter().any(|p| name.starts_with(p))
}

/// The name that the text model alone has for `name`, a tensor or module of
/// the text model in a multimodal model. `None` for any other name.
pub(crate) fn text_name(name: &str) -> Option<String> {
    match name.strip_prefix(NEW_PREFIX) {
        Some(rest) => Some(format!("model.{rest}")),
        None => name.strip_prefix(OLD_PREFIX).map(String::from),
    }
}

/// The name that transformers gives the module `name` of a text model in a
/// multimodal model.
pub(crate) fn whole_name(name: &str) -> String {
    match name.strip_prefix("model.") {
        Some(rest) => format!("{NEW_PREFIX}{rest}"),
        None => name.into(),
    }
}
