//! Checks the Qwen2.5-0.5B example against Hugging Face transformers: the
//! tokens of `tokenizer.json`, the logits of the model with the weights of
//! `model.safetensors` and the tokens of greedy decoding.
//!
//! It is ignored by default. It needs a directory DIR with
//! `model.safetensors` and `tokenizer.json` of Qwen/Qwen2.5-0.5B and the
//! `reference.bin` and `encodings.bin` that `examples/qwen2.5/reference.py`
//! writes, about 5.5 GB of memory and a C compiler. docs/guide.md gives the
//! commands and the numbers of one run.
//!
//! ```text
//! FRUGL_QWEN2_DIR=DIR cargo test --release -p frugl-train --test qwen2 -- --ignored --nocapture
//! ```

use std::path::PathBuf;

#[path = "common/hub.rs"]
mod hub;

const QWEN2: &str = include_str!("../../../examples/qwen2.5/qwen2.5.frugl");

fn dir() -> PathBuf {
    let dir = std::env::var_os("FRUGL_QWEN2_DIR").expect(
        "set FRUGL_QWEN2_DIR to a directory with model.safetensors, tokenizer.json, \
         reference.bin and encodings.bin",
    );
    PathBuf::from(dir)
}

#[test]
#[ignore = "needs Qwen2.5-0.5B's tokenizer.json, see the module docs"]
fn encodes_as_hugging_face_does() {
    hub::encodes_as_hugging_face_does(&dir());
}

#[test]
#[ignore = "needs Qwen2.5-0.5B's files, see the module docs"]
fn qwen2_matches_transformers() {
    hub::matches_transformers(&dir(), Some(QWEN2));
}
