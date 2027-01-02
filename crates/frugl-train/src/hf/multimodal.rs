//! The text model inside a multimodal Hugging Face model.
//!
//! A multimodal model wraps a text model together with the parts that read
//! images. Its `config.json` holds the text model's settings in
//! `text_config`, and its weights hold the text model's tensors under a
//! prefix. frugl runs the text model alone. [`text_model`] gives its config
//! and [`keep_text`] its tensors as the text model has them on its own, so
//! the rest of frugl sees a text model, and `frugl export` writes one.

use crate::json::Json;
use crate::safetensors::TensorInfo;

/// A text model that frugl also runs inside a multimodal one, whatever the
/// class around it is called.
struct Text {
    /// Its `model_type` in there, `text_config.model_type`.
    kind: &'static str,
    /// The architecture that it has alone.
    arch: &'static str,
    /// Its `model_type` alone where that is another one. The text
    /// models of Qwen2-VL, Qwen2.5-VL and Qwen3-VL are a Qwen2 and a Qwen3:
    /// RoPE turns by a time, a height and a width, which are all the position
    /// of a token of text. That of Agnes 3.1 is a Qwen 4 under other names.
    alone: Option<&'static str>,
}

const fn same(kind: &'static str, arch: &'static str) -> Text {
    Text {
        kind,
        arch,
        alone: None,
    }
}

const fn turned(kind: &'static str, arch: &'static str, alone: &'static str) -> Text {
    Text {
        kind,
        arch,
        alone: Some(alone),
    }
}

const TEXTS: [Text; 19] = [
    turned("qwen2_vl_text", "Qwen2ForCausalLM", "qwen2"),
    turned("qwen2_5_vl_text", "Qwen2ForCausalLM", "qwen2"),
    turned("qwen3_vl_text", "Qwen3ForCausalLM", "qwen3"),
    same("gemma3_text", "Gemma3ForCausalLM"),
    same("gemma4_text", "Gemma4ForCausalLM"),
    same("gemma4_unified_text", "Gemma4UnifiedForCausalLM"),
    same("qwen3_5_text", "Qwen3_5ForCausalLM"),
    same("qwen3_5_moe_text", "Qwen3_5MoeForCausalLM"),
    same("qwen4_moe_text", "Qwen4MoeForCausalLM"),
    turned("agnes_moe_text", "Qwen4MoeForCausalLM", "qwen4_moe_text"),
    same("lfm3", "Lfm3ForCausalLM"),
    same("llama", "LlamaForCausalLM"),
    same("mistral", "MistralForCausalLM"),
    same("qwen2", "Qwen2ForCausalLM"),
    same("qwen3", "Qwen3ForCausalLM"),
    same("granite", "GraniteForCausalLM"),
    same("smollm3", "SmolLM3ForCausalLM"),
    same("olmo2", "Olmo2ForCausalLM"),
    same("nemotron_h", "NemotronHForCausalLM"),
];

/// The models whose text model has no class of its own in transformers, each
/// with the `model_type` of that. The program names the tensors as the whole
/// model does and `frugl export` keeps its config.
const WHOLE: [(&str, &str); 2] = [
    (
        "MuseGlimmerForConditionalGeneration",
        super::muse_glimmer::TYPE,
    ),
    (
        "Inkling2LoopForConditionalGeneration",
        super::inkling2::TYPE,
    ),
];

/// The classes around a text model whose logits frugl's tests compare with those of
/// their own code, or that only pass text on to it.
const SEEN: [&str; 13] = [
    "Qwen2VLForConditionalGeneration",
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen3VLForConditionalGeneration",
    "Gemma3ForConditionalGeneration",
    "Gemma4ForConditionalGeneration",
    "Gemma4UnifiedForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration",
    "MuseGlimmerForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
    "Lfm3VlForConditionalGeneration",
    "MiniCPMOcrForConditionalGeneration",
];

/// What to tell about the class `arch` around a text model if frugl's tests have not
/// compared it with its own code. It could change what the text model computes.
pub(super) fn unseen(arch: &str) -> Option<String> {
    (!SEEN.contains(&arch)).then(|| {
        format!(
            "frugl knows the text model inside {arch}, but its tests never ran {arch} itself. If \
             that class changes what its text model computes, frugl gives other numbers. Compare \
             them first: \
             https://github.com/ambujone/frugl/blob/main/docs/add-a-model.md#4-compare-with-the-original"
        )
    })
}

/// The modules of those models that are not in the text model. `mtp` is the
/// draft head of Qwen 3.5 and Qwen 4.
const OTHER_PARTS: [&str; 10] = [
    "vision_tower.",
    "vision_adapter.",
    "vision_embedder.",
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

/// The name of the architecture of `config` if it is multimodal and frugl
/// runs its text model, with the config that this has on its own. `None` for
/// any other config.
pub(super) fn text_model(config: &Json) -> Result<Option<(String, Json)>, String> {
    let arch = match config.get("architectures") {
        Some(Json::Arr(names)) => match &names[..] {
            [Json::Str(name)] if name.ends_with("ForConditionalGeneration") => name,
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    let given = |name: &str| config.get("text_config").and_then(|t| t.get(name));
    // An older config leaves out the kind of its text model.
    let kind = match (given("model_type"), config.get("model_type")) {
        (Some(k), _) => k.as_str().unwrap_or_default().to_string(),
        (None, Some(k)) => format!("{}_text", k.as_str().unwrap_or_default()),
        (None, None) => String::new(),
    };
    let whole = WHOLE.iter().find(|w| w.0 == arch);
    let known = TEXTS.iter().find(|t| t.kind == kind);
    let alone = match (whole, known) {
        (Some((_, own)), _) if given("model_type").is_some() && kind != *own => {
            return Err(format!("`text_config.model_type` is not {own}"));
        }
        (None, None) => return Ok(None),
        (None, Some(t)) => t.alone,
        (Some(_), _) => None,
    };
    let mut text = match (config.get("text_config"), config) {
        (Some(Json::Obj(text)), _) => text.clone(),
        // The files of Qwen2-VL and Qwen2.5-VL on the Hub have the fields of
        // the text model next to `vision_config`.
        (None, Json::Obj(all)) if alone == Some("qwen2") => {
            let own = |name: &str| name != "model_type" && !name.contains("vision");
            all.iter().filter(|m| own(&m.0)).cloned().collect()
        }
        _ => return Err("the config has no `text_config` object".into()),
    };
    let mut set = |name: &str, v: Json| match text.iter_mut().find(|m| m.0 == name) {
        Some(m) => m.1 = v,
        None => text.push((name.into(), v)),
    };
    let kind = whole.map_or(kind.as_str(), |w| w.1);
    set("model_type", Json::Str(alone.unwrap_or(kind).into()));
    if alone.is_some() {
        for field in ["rope_scaling", "rope_parameters"] {
            if let Some(Json::Obj(rope)) = given(field).or(config.get(field)) {
                set(field, plain_rope(rope));
            }
        }
    }
    if let (None, Some(t)) = (whole, known) {
        set("architectures", Json::Arr(vec![Json::Str(t.arch.into())]));
    }
    // transformers before version 5 ties the LM head as `text_config` says
    // and later ones as the whole config says. Both tie it by default.
    let ties = config.get("tie_word_embeddings");
    let own = given("tie_word_embeddings");
    // Around another model's text model it depends on the class.
    let outer = config.get("model_type").and_then(Json::as_str);
    let foreign = whole.is_none() && outer.is_none_or(|o| kind != format!("{o}_text"));
    if foreign && ties.is_some() && own.is_some() && ties != own {
        return Err(
            "`tie_word_embeddings` is not `text_config.tie_word_embeddings`. Write true for both \
             if the weights have no `lm_head.weight` and false for both if they have one"
                .into(),
        );
    }
    let ties = ties.filter(|t| **t == Json::Bool(false) || own.is_none());
    if let Some(ties) = ties {
        set("tie_word_embeddings", ties.clone());
    }
    // What the whole config says for the text model too.
    for name in [
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "dtype",
        "torch_dtype",
        "transformers_version",
        "quantization_config",
        "quantization",
    ] {
        if let (None, Some(v)) = (given(name), config.get(name)) {
            set(name, v.clone());
        }
    }
    Ok(Some((arch.clone(), Json::Obj(text))))
}

/// The RoPE that `rope`, whose `mrope_section` splits the channels of a head
/// between the time, the height and the width of a token, is for text.
fn plain_rope(rope: &[(String, Json)]) -> Json {
    let kept = rope.iter().filter(|m| !m.0.starts_with("mrope_")).cloned();
    Json::Obj(
        kept.map(|(name, v)| match v.as_str() {
            Some("mrope") => (name, Json::Str("default".into())),
            _ => (name, v),
        })
        .collect(),
    )
}

/// Keeps the text model's tensors of a multimodal model's file and its LM
/// head, under the names they have in the text model alone. A file without
/// such tensors stays as it is. Gives whether the file is a multimodal model's.
pub(crate) fn keep_text(tensors: &mut Vec<TensorInfo>) -> bool {
    if tensors.iter().any(|t| text_name(&t.name).is_some()) {
        tensors.retain(|t| text_name(&t.name).is_some() || t.name.starts_with("lm_head."));
    } else if tensors.iter().any(|t| t.name.starts_with("visual.")) {
        // The files of Qwen2-VL and Qwen2.5-VL have no prefix for the text model.
        tensors.retain(|t| !other_part(&t.name));
    } else {
        return false;
    }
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

#[cfg(test)]
mod tests {
    use super::super::tests::opts;
    use super::super::{hf_program, hf_unseen};

    /// The text model of a class that no test compared runs, but not without a word.
    #[test]
    fn a_class_that_no_test_ran_is_named() {
        let of = |arch: &str| {
            format!(
                r#"{{"architectures": ["{arch}"], "model_type": "other", "text_config":
                {{"model_type": "qwen2", "hidden_size": 64, "intermediate_size": 128,
                "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2,
                "tie_word_embeddings": true, "vocab_size": 512}}}}"#
            )
        };
        let new = of("BrandNewForConditionalGeneration");
        let said = hf_unseen(new.as_bytes()).unwrap();
        assert!(said.contains("never ran BrandNewForConditionalGeneration itself"));
        let program = |config: &str| {
            let src = hf_program(config.as_bytes(), &opts()).unwrap();
            src.replace("\n// ", " ")
        };
        let src = program(&new);
        assert!(src.contains("Compare them first"), "{src}");
        let seen = of("MiniCPMOcrForConditionalGeneration");
        assert_eq!(hf_unseen(seen.as_bytes()), None);
        let src = program(&seen);
        assert!(!src.contains("Compare them first"), "{src}");
        assert_eq!(
            hf_unseen(br#"{"architectures": ["LlamaForCausalLM"]}"#),
            None
        );
    }

    /// transformers ties the LM head of some of these classes as the whole config says
    /// and that of others as the text model's does.
    #[test]
    fn a_config_that_ties_the_lm_head_in_one_place_only_is_refused() {
        let of = |outer: bool, own: bool| {
            let config = format!(
                r#"{{"architectures": ["LlavaOnevisionForConditionalGeneration"],
                "model_type": "llava_onevision", "tie_word_embeddings": {outer}, "text_config":
                {{"model_type": "qwen2", "hidden_size": 64, "intermediate_size": 128,
                "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2,
                "tie_word_embeddings": {own}, "vocab_size": 512}}}}"#
            );
            hf_program(config.as_bytes(), &opts())
        };
        assert!(!of(true, true).unwrap().contains("lm_head"));
        assert!(of(false, false).unwrap().contains("lm_head"));
        for (outer, own) in [(true, false), (false, true)] {
            let e = of(outer, own).unwrap_err();
            assert!(e.contains("Write true for both if the weights"), "{e}");
        }
    }
}
