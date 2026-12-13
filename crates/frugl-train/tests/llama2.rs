//! Checks the program that `frugl new` writes for TinyLlama-1.1B, a Llama 2
//! model, against Hugging Face transformers: the tokens of SentencePiece's
//! BPE in `tokenizer.json` and their text, the logits of the model with the
//! weights of `model.safetensors` and the text of greedy decoding.
//!
//! It is ignored by default. It needs a directory DIR with `config.json`,
//! `model.safetensors` and `tokenizer.json` of TinyLlama and the
//! `reference.bin` and `encodings.bin` that `llama2_reference.py` writes,
//! about 10 GB of memory and a C compiler. docs/guide.md gives the commands
//! and the numbers of one run. The tokenizer check needs only
//! `tokenizer.json` and `encodings.bin`, so it also checks the tokenizers
//! of other Llama 2 models, Mistral 7B and Gemma 3.
//!
//! ```text
//! FRUGL_LLAMA2_DIR=DIR cargo test --release -p frugl-train --test llama2 -- --ignored --nocapture --test-threads 1
//! ```

use frugl_train::{
    Batch, COptions, NewOptions, RunOptions, Sampling, Tokenizer, Trainer, default_cache,
    hf_program,
};
use std::path::PathBuf;

fn dir() -> PathBuf {
    let dir = std::env::var_os("FRUGL_LLAMA2_DIR").expect(
        "set FRUGL_LLAMA2_DIR to a directory with config.json, model.safetensors, \
         tokenizer.json, reference.bin and encodings.bin",
    );
    PathBuf::from(dir)
}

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

    fn u32s(&mut self, n: usize) -> Vec<u32> {
        let b = self.take(4 * n);
        b.as_chunks()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect()
    }

    fn str(&mut self) -> &'a str {
        let n = self.u32();
        std::str::from_utf8(self.take(n)).unwrap()
    }

    fn f32s(&mut self, n: usize) -> Vec<f32> {
        let b = self.take(4 * n);
        b.as_chunks()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }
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
    let dir = dir();
    let file = std::fs::read(dir.join("reference.bin")).unwrap();
    let mut r = Bytes(&file);
    let [b, t, v] = [r.u32(), r.u32(), r.u32()];
    let idx: Vec<f64> = r.u32s(b * t).into_iter().map(f64::from).collect();
    let logits = r.f32s(b * t * v);

    let config = std::fs::read(dir.join("config.json")).unwrap();
    let o = NewOptions {
        batch: b,
        context: t,
        file: "model.frugl".into(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Text,
    };
    let src = hf_program(&config, &o).unwrap();
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "model.frugl", &src)));
    let tk = Tokenizer::read(&dir.join("tokenizer.json")).unwrap();
    // The data sources only have to exist: the check feeds its own tokens.
    let data = std::env::temp_dir().join(format!("frugl-llama2-{}", std::process::id()));
    std::fs::create_dir_all(&data).unwrap();
    let tokens: Vec<u32> = idx.iter().map(|&k| k as u32).chain([0]).collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&data.join(name), &tokens, tk.len()).unwrap();
    }
    let mut tr = Trainer::new(&m, &data, None).unwrap();
    std::fs::remove_dir_all(&data).unwrap();
    assert_eq!((tr.shape, tr.fwd.params[0].ty.shape[0]), ([b, t], v));
    tr.set_tokenizer(tk).unwrap();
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
    let batch = Batch {
        tgt: idx.clone(),
        idx,
        mask: None,
        adv: None,
    };
    let (_, c_logits) = tr.forward_c(&c, &env, &batch).unwrap();
    let diffs = logits.iter().zip(&c_logits).map(|(a, b)| (a - b).abs());
    let d = diffs.fold(0f32, f32::max);
    let top = logits.iter().fold(0f32, |m, l| m.max(l.abs()));
    println!("logits: max abs diff {d:.3e}, the largest logit is {top:.2}");
    drop((c_logits, logits));

    let mut same = true;
    for _ in 0..r.u32() {
        let prompt = r.str();
        let n = r.u32();
        let want = r.u32s(n);
        let text = r.str();
        // Ask for the 40 tokens that llama2_reference.py asks for. frugl
        // stops at </s> as the reference does.
        let s = Sampling {
            prompt: prompt.to_string(),
            tokens: 40,
            temperature: 0.0,
            seed: 0,
        };
        let got = tr.sample_c(&c, &env, &s).unwrap();
        println!("{prompt:?}: {} tokens, frugl {got:?}", want.len());
        if got != text {
            println!("  transformers {text:?}");
            same = false;
        }
    }
    assert!(r.0.is_empty());
    assert!(d < 1e-2, "the logits differ from transformers'");
    assert!(same, "greedy decoding differs from transformers'");
}
