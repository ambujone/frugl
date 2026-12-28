//! Checks the program that `frugl new` writes for TinyLlama-1.1B, a Llama 2
//! model, against Hugging Face transformers: the tokens of SentencePiece's
//! BPE in `tokenizer.json` and their text, the logits of the model with the
//! weights of `model.safetensors` and the text of greedy decoding.
//!
//! It is ignored by default. It needs a directory DIR with `config.json`,
//! `model.safetensors` and `tokenizer.json` of TinyLlama and the
//! `reference.bin` and `encodings.bin` that `llama2_reference.py` writes,
//! about 10 GB of memory and a C compiler. On a batch of 1x128 tokens the logits
//! were within 5.3e-5 of transformers 5.27. The tokenizer check needs only
//! `tokenizer.json` and `encodings.bin`, so it also checks the tokenizers
//! of other Llama 2 models, Mistral 7B and Gemma 3.
//!
//! The script also needs `tokenizer_config.json` in DIR, `torch` and `transformers`:
//!
//! ```text
//! curl -L -o DIR/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
//! python crates/frugl-train/tests/llama2_reference.py DIR DIR/input.txt DIR
//! FRUGL_LLAMA2_DIR=DIR cargo test --release -p frugl-train --test llama2 -- --ignored --nocapture --test-threads 1
//! ```

use frugl_train::Tokenizer;
use std::path::PathBuf;

#[path = "common/hub.rs"]
mod hub;
use hub::Bytes;

fn dir() -> PathBuf {
    let dir = std::env::var_os("FRUGL_LLAMA2_DIR").expect(
        "set FRUGL_LLAMA2_DIR to a directory with config.json, model.safetensors, \
         tokenizer.json, reference.bin and encodings.bin",
    );
    PathBuf::from(dir)
}

#[test]
#[ignore = "needs a Llama 2 tokenizer.json, see the module docs"]
fn encodes_as_hugging_face_does() {
    let dir = dir();
    let tk = Tokenizer::read(&dir.join("tokenizer.json")).unwrap();
    let enc = tk.encoder();
    let file = std::fs::read(dir.join("encodings.bin")).unwrap();
    let mut b = Bytes(&file);
    let (mut same, mut differ, mut texts) = (0, Vec::new(), Vec::new());
    while !b.0.is_empty() {
        let [text, joined, decoded] = [b.str(), b.str(), b.str()];
        let n = b.u32();
        let want = b.u32s(n);
        match enc.encode(text) {
            Ok(got) if got == want => same += 1,
            got => differ.push((text, got, want.clone())),
        }
        // `joined` keeps the space before the text and `decoded`, as
        // transformers' decode gives it, does not.
        let got = (tk.decode(&want), tk.decode_after(&[], &want));
        if (got.0.as_str(), got.1.as_str()) != (joined, decoded) {
            texts.push((want, got, (joined, decoded)));
        }
    }
    println!(
        "{same} strings encode as Hugging Face's tokenizer does, {} differ, \
         {} decode differently",
        differ.len(),
        texts.len()
    );
    for (text, got, want) in differ.iter().take(20) {
        println!("{text:?}: frugl {got:?}, Hugging Face {want:?}");
    }
    for (tokens, got, want) in texts.iter().take(20) {
        println!("{tokens:?}: frugl {got:?}, Hugging Face {want:?}");
    }
    assert!(differ.is_empty() && texts.is_empty() && same > 1000);
}

#[test]
#[ignore = "needs TinyLlama's files, see the module docs"]
fn tinyllama_matches_transformers() {
    hub::matches_transformers(&dir(), None);
}
