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
//! `long_context_matches_transformers` checks the logits at a context
//! longer than the sliding window, and the text that sampling with the KV
//! cache writes after a prompt longer than it.
//!
//! Both are ignored by default. They need a directory DIR with
//! `config.json`, `tokenizer.json` and the weights of the model, in
//! `model.safetensors` or the files of `model.safetensors.index.json`. DIR
//! also needs the `greedy.bin` and `long.bin` that `gemma3_reference.py`
//! writes. The tests need a C compiler. At a context of 1024 tokens the logits
//! of gemma-3-270m-it were within 1.0e-4 of transformers 5.27.
//!
//! ```text
//! curl -L -o DIR/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
//! python crates/frugl-train/tests/gemma3_reference.py DIR DIR
//! python crates/frugl-train/tests/gemma3_reference.py --long DIR DIR/input.txt DIR
//! FRUGL_GEMMA3_DIR=DIR cargo test --release -p frugl-train --test all gemma3:: -- --ignored --nocapture
//! ```

use frugl_train::{
    Batch, COptions, NewOptions, RunOptions, Sampling, Tokenizer, Trainer, default_cache,
    hf_program,
};
use std::path::{Path, PathBuf};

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

    fn f32s(&mut self, n: usize) -> Vec<f32> {
        let b = self.take(4 * n);
        b.as_chunks()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }

    fn str(&mut self) -> &'a str {
        let n = self.u32();
        std::str::from_utf8(self.take(n)).unwrap()
    }
}

/// The weights of the model in `dir`: its only file or the index of several.
fn weights(dir: &Path) -> PathBuf {
    let one = dir.join("model.safetensors");
    match one.exists() {
        true => one,
        false => dir.join("model.safetensors.index.json"),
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
            "set FRUGL_GEMMA3_DIR to a directory with config.json, the weights, \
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
        tune: frugl_train::Tune::Text,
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
    let params = tr.load_from(&weights(&dir)).unwrap();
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
        // Attention is causal, so one pass over the prompt and the new
        // tokens gives the logits that each of them was picked from.
        let ids = [&prompt[..], &case.new].concat();
        let mut idx: Vec<f64> = ids.iter().map(|&k| k as f64).collect();
        idx.resize(t, 0.0);
        let batch = Batch {
            tgt: idx.clone(),
            idx,
            mask: None,
            adv: None,
        };
        let (_, logits) = tr.forward_c(&c, &env, &batch).unwrap();
        let top = |row: &[f32]| (0..v).fold(0, |a, b| if row[b] > row[a] { b } else { a });
        let got: Vec<usize> = (logits.chunks(v).skip(prompt.len() - 1))
            .take(case.new.len())
            .map(top)
            .collect();
        if got != case.new {
            println!("{:?}: frugl's tokens {got:?}", case.prompt);
            println!("  transformers {:?}", case.new);
            same = false;
        }
        if case.new.len() < 40 && !STOPS.contains(&top(&logits[(ids.len() - 1) * v..][..v])) {
            println!("{:?}: frugl goes on after the last token", case.prompt);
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

#[test]
#[ignore = "needs a Gemma 3 model's files, see the module docs"]
fn long_context_matches_transformers() {
    let dir = std::env::var_os("FRUGL_GEMMA3_DIR")
        .map(PathBuf::from)
        .expect(
            "set FRUGL_GEMMA3_DIR to a directory with config.json, the weights, \
         tokenizer.json and long.bin",
        );
    let file = std::fs::read(dir.join("long.bin")).unwrap();
    let mut r = Bytes(&file);
    let [t, v] = [r.u32(), r.u32()];
    let idx: Vec<f64> = (0..t).map(|_| r.u32() as f64).collect();
    let at = r.u32s();
    let want = r.f32s(at.len() * v);
    let case = Case {
        prompt: r.str(),
        tokens: r.u32s(),
        new: r.u32s(),
        text: r.str(),
    };
    assert!(r.0.is_empty());

    let config = std::fs::read(dir.join("config.json")).unwrap();
    let o = NewOptions {
        batch: 1,
        context: t,
        file: "model.frugl".into(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Text,
    };
    let src = hf_program(&config, &o).unwrap();
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "model.frugl", &src)));
    assert_eq!(m.graph.params[0].ty.shape[0], v);
    let data = std::env::temp_dir().join(format!("frugl-gemma3-long-{}", std::process::id()));
    std::fs::create_dir_all(&data).unwrap();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&data.join(name), &vec![0; t + 1], v).unwrap();
    }
    let mut tr = Trainer::new(&m, &data, None).unwrap();
    std::fs::remove_dir_all(&data).unwrap();
    tr.set_tokenizer(Tokenizer::read(&dir.join("tokenizer.json")).unwrap())
        .unwrap();
    tr.fit(None).unwrap();
    let params = tr.load_from(&weights(&dir)).unwrap();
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
    let (_, logits) = tr.forward_c(&c, &env, &batch).unwrap();
    let got = at.iter().flat_map(|&p| &logits[p * v..][..v]);
    let d = got.zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let top = want.iter().fold(0f32, |m, l| m.max(l.abs()));
    println!(
        "logits at {} positions of {t}: max abs diff {d:.3e}, the largest logit is {top:.2}",
        at.len()
    );

    let tk = tr.tokenizer().unwrap();
    let prompt: Vec<usize> = (tk.prompt(case.prompt).unwrap().iter())
        .map(|&k| k as usize)
        .collect();
    assert_eq!(prompt, case.tokens, "frugl's prompt tokens differ");
    let s = Sampling {
        prompt: case.prompt.to_string(),
        tokens: 40,
        temperature: 0.0,
        seed: 0,
    };
    let text = tr.sample_c(&c, &env, &s).unwrap();
    println!(
        "a prompt of {} tokens: {} new tokens, frugl {text:?}",
        prompt.len(),
        case.new.len()
    );
    assert!(d < 1e-2, "the logits differ from transformers'");
    assert_eq!(text, case.text, "sampling differs from transformers'");
}
