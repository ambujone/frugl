//! Checks greedy decoding with the program that `frugl new` writes for a
//! Gemma 3 text model against `generate` in Hugging Face transformers: the
//! tokens of each prompt, each new token as the most likely one from the
//! logits of the whole forward model, and the text that sampling with the
//! KV cache writes.
//!
//! The logits, the loss and the gradients are checked by
//! `generated_program_matches_transformers` in `smollm2.rs`, and the
//! tokenizer on many strings by `encodes_as_hugging_face_does` in
//! `llama2.rs`.
//!
//! It is ignored by default. It needs a directory DIR with `config.json`,
//! `model.safetensors` and `tokenizer.json` of the model and the
//! `greedy.bin` that `gemma3_reference.py` writes, and a C compiler.
//! docs/guide.md gives the commands and the numbers of one run.
//!
//! ```text
//! FRUGL_GEMMA3_DIR=DIR cargo test --release -p frugl-train --test gemma3 -- --ignored --nocapture
//! ```

use frugl_train::{
    Batch, COptions, NewOptions, RunOptions, Sampling, Tokenizer, Trainer, default_cache,
    hf_program,
};
use std::path::PathBuf;

/// The tokens that end a document: <eos> and <end_of_turn>.
const STOPS: [usize; 2] = [1, 106];

/// Reads little-endian values off the front of a byte slice.
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        head
    }

    fn u32(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }

    fn u32s(&mut self) -> Vec<usize> {
        let n = self.u32();
        (0..n).map(|_| self.u32()).collect()
    }

    fn str(&mut self) -> &'a str {
        let n = self.u32();
        std::str::from_utf8(self.take(n)).unwrap()
    }
}

/// A prompt, its tokens, the tokens that greedy decoding adds and their
/// text.
struct Case<'a> {
    prompt: &'a str,
    tokens: Vec<usize>,
    new: Vec<usize>,
    text: &'a str,
}

#[test]
#[ignore = "needs a Gemma 3 model's files, see the module docs"]
fn greedy_decoding_matches_transformers() {
    let dir = std::env::var_os("FRUGL_GEMMA3_DIR")
        .map(PathBuf::from)
        .expect(
            "set FRUGL_GEMMA3_DIR to a directory with config.json, model.safetensors, \
         tokenizer.json and greedy.bin",
        );
    let file = std::fs::read(dir.join("greedy.bin")).unwrap();
    let mut r = Bytes(&file);
    let cases: Vec<Case> = (0..r.u32())
        .map(|_| Case {
            prompt: r.str(),
            tokens: r.u32s(),
            new: r.u32s(),
            text: r.str(),
        })
        .collect();
    assert!(r.0.is_empty());

    let t = 128;
    let config = std::fs::read(dir.join("config.json")).unwrap();
    let o = NewOptions {
        batch: 1,
        context: t,
        file: "model.frugl".into(),
        sharded: false,
        lora: None,
        chat: false,
    };
    let src = hf_program(&config, &o).unwrap();
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "model.frugl", &src)));
    let v = m.graph.params[0].ty.shape[0];
    // The data sources only have to exist: the check feeds its own tokens.
    let data = std::env::temp_dir().join(format!("frugl-gemma3-{}", std::process::id()));
    std::fs::create_dir_all(&data).unwrap();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&data.join(name), &vec![0; t + 1], v).unwrap();
    }
    let mut tr = Trainer::new(&m, &data, None).unwrap();
    std::fs::remove_dir_all(&data).unwrap();
    tr.set_tokenizer(Tokenizer::read(&dir.join("tokenizer.json")).unwrap())
        .unwrap();
    tr.fit(None).unwrap();
    let params = tr.load_from(&dir.join("model.safetensors")).unwrap();
    let opts = COptions {
        portable_gemm: false,
        cache: default_cache(),
        ..COptions::default()
    };
    let c = tr.build_c(&opts).unwrap();
    let start = RunOptions {
        from: Some(params),
        ..RunOptions::new(1, 0)
    };
    let env = tr.start_env::<f32>(start).unwrap();

    let mut same = true;
    for case in &cases {
        let tk = tr.tokenizer().unwrap();
        let prompt = tk.prompt(case.prompt).unwrap();
        let prompt: Vec<usize> = prompt.iter().map(|&k| k as usize).collect();
        if prompt != case.tokens {
            println!("{:?}: frugl's tokens {prompt:?}", case.prompt);
            println!("  transformers {:?}", case.tokens);
            same = false;
        }
        let mut ids = prompt.clone();
        while ids.len() - prompt.len() < 40 && ids.len() < t {
            let mut idx: Vec<f64> = ids.iter().map(|&k| k as f64).collect();
            idx.resize(t, 0.0);
            let batch = Batch {
                tgt: idx.clone(),
                idx,
                mask: None,
                adv: None,
            };
            let (_, logits) = tr.forward_c(&c, &env, &batch).unwrap();
            let row = &logits[(ids.len() - 1) * v..][..v];
            let top = (0..v).fold(0, |a, b| if row[b] > row[a] { b } else { a });
            if STOPS.contains(&top) {
                break;
            }
            ids.push(top);
        }
        let got = &ids[prompt.len()..];
        if got != case.new {
            println!("{:?}: frugl's tokens {got:?}", case.prompt);
            println!("  transformers {:?}", case.new);
            same = false;
        }
        // Sampling at temperature 0 with the KV cache writes the text of
        // the same tokens.
        let s = Sampling {
            prompt: case.prompt.to_string(),
            tokens: 40,
            temperature: 0.0,
            seed: 0,
        };
        let text = tr.sample_c(&c, &env, &s).unwrap();
        println!(
            "{:?}: {} tokens, frugl {text:?}",
            case.prompt,
            case.new.len()
        );
        if text != case.text {
            println!("  transformers {:?}", case.text);
            same = false;
        }
    }
    assert!(same, "greedy decoding differs from transformers'");
}
