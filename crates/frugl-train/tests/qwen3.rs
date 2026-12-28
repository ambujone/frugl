//! Checks the program that `frugl new` writes for Qwen3-0.6B against
//! Hugging Face transformers: the tokens of `tokenizer.json`, the logits of
//! the model with the weights of `model.safetensors` and the tokens of
//! greedy decoding.
//!
//! It is ignored by default. It needs a directory DIR with `config.json`,
//! `generation_config.json`, `model.safetensors` and `tokenizer.json` of
//! Qwen/Qwen3-0.6B and the `reference.bin` and `encodings.bin` that
//! `qwen3_reference.py` writes, about 7 GB of memory and a C compiler.
//! On a batch of 4x128 tokens the logits were within 1.6e-4 of transformers 5.27.
//!
//! The script also needs `tokenizer_config.json` in DIR, `torch` and `transformers`:
//!
//! ```text
//! curl -L -o DIR/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
//! python crates/frugl-train/tests/qwen3_reference.py DIR DIR/input.txt DIR 4 128
//! FRUGL_QWEN3_DIR=DIR cargo test --release -p frugl-train --test qwen3 -- --ignored --nocapture --test-threads 1
//! ```

use std::path::PathBuf;

#[path = "common/hub.rs"]
mod hub;

fn dir() -> PathBuf {
    let dir = std::env::var_os("FRUGL_QWEN3_DIR").expect(
        "set FRUGL_QWEN3_DIR to a directory with config.json, model.safetensors, \
         tokenizer.json, reference.bin and encodings.bin",
    );
    PathBuf::from(dir)
}

#[test]
#[ignore = "needs Qwen3-0.6B's tokenizer.json, see the module docs"]
fn encodes_as_hugging_face_does() {
    hub::encodes_as_hugging_face_does(&dir());
}

#[test]
#[ignore = "needs Qwen3-0.6B's files, see the module docs"]
fn qwen3_matches_transformers() {
    hub::matches_transformers(&dir(), None);
}
