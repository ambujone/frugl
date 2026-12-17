//! The text model inside a multimodal Hugging Face model.
//!
//! A multimodal model wraps a text model together with the parts that read
//! images. Its weights hold the text model's tensors under a prefix.
//! [`keep_text`] gives them as the text model has them on its own.

use crate::safetensors::TensorInfo;

/// The modules of a multimodal model that are not in the text model.
const OTHER_PARTS: [&str; 2] = ["vision_tower.", "multi_modal_projector."];

/// The prefix that a text model's tensors have in a multimodal model's
/// file. In the older layout, which most files on the Hub have, the LM head
/// has it too. In the newer one only the tensors of the text model's
/// `model` do.
const OLD_PREFIX: &str = "language_model.";
const NEW_PREFIX: &str = "model.language_model.";

/// Keeps the text model's tensors of a multimodal model's file, under the
/// names they have in the text model alone. A file without such tensors
/// stays as it is, and so does a tensor of a part that frugl does not know.
pub(crate) fn keep_text(tensors: &mut Vec<TensorInfo>) {
    let text_name = |name: &str| match name.strip_prefix(NEW_PREFIX) {
        Some(rest) => Some(format!("model.{rest}")),
        None => name.strip_prefix(OLD_PREFIX).map(String::from),
    };
    if !tensors.iter().any(|t| text_name(&t.name).is_some()) {
        return;
    }
    tensors.retain(|t| {
        let name = t.name.strip_prefix("model.").unwrap_or(&t.name);
        !OTHER_PARTS.iter().any(|p| name.starts_with(p))
    });
    for t in tensors {
        if let Some(name) = text_name(&t.name) {
            t.name = name;
        }
    }
}
