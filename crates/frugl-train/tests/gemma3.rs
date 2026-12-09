//! Checks greedy decoding with the program that `frugl new` writes for a
//! Gemma 3 text model against `generate` in Hugging Face transformers.
//! frugl cannot read Gemma's tokenizer.json yet, so the check compares
//! tokens: each new token is the most likely one after the prompt's tokens
//! and those before it, from the logits of the whole forward model.
//!
//! The logits, the loss and the gradients are checked by
//! `generated_program_matches_transformers` in `smollm2.rs`.
//!
//! It is ignored by default. It needs a directory DIR with `config.json`
//! and `model.safetensors` of the model and the `greedy.bin` that
//! `gemma3_reference.py` writes, and a C compiler. docs/guide.md gives the
//! commands and the numbers of one run.
//!
//! ```text
//! FRUGL_GEMMA3_DIR=DIR cargo test --release -p frugl-train --test gemma3 -- --ignored --nocapture
//! ```

use frugl_train::{Batch, COptions, NewOptions, RunOptions, Trainer, default_cache, hf_program};
use std::path::PathBuf;

/// The tokens that end a document: <eos> and <end_of_turn>.
const STOPS: [usize; 2] = [1, 106];

/// Reads little-endian u32 values off the front of a byte slice.
struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn u32(&mut self) -> usize {
        let (head, rest) = self.0.split_at(4);
        self.0 = rest;
        u32::from_le_bytes(head.try_into().unwrap()) as usize
    }

    fn u32s(&mut self) -> Vec<usize> {
        let n = self.u32();
        (0..n).map(|_| self.u32()).collect()
    }
}

#[test]
#[ignore = "needs a Gemma 3 model's files, see the module docs"]
fn greedy_decoding_matches_transformers() {
    let dir = std::env::var_os("FRUGL_GEMMA3_DIR").map(PathBuf::from).expect(
        "set FRUGL_GEMMA3_DIR to a directory with config.json, model.safetensors and greedy.bin",
    );
    let file = std::fs::read(dir.join("greedy.bin")).unwrap();
    let mut r = Bytes(&file);
    let cases: Vec<(Vec<usize>, Vec<usize>)> = (0..r.u32()).map(|_| (r.u32s(), r.u32s())).collect();
    assert!(r.0.is_empty());

    let t = 128;
    let config = std::fs::read(dir.join("config.json")).unwrap();
    let o = NewOptions {
        batch: 1,
        context: t,
        file: "model.frugl".into(),
        sharded: false,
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
    for (prompt, want) in &cases {
        let mut ids = prompt.clone();
        while ids.len() - prompt.len() < 40 && ids.len() < t {
            let mut idx: Vec<f64> = ids.iter().map(|&k| k as f64).collect();
            idx.resize(t, 0.0);
            let batch = Batch {
                tgt: idx.clone(),
                idx,
                mask: None,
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
        let ok = got == want;
        println!(
            "{} prompt tokens: {} new tokens, same: {ok}",
            prompt.len(),
            want.len()
        );
        if !ok {
            println!("  frugl {got:?}\n  transformers {want:?}");
            same = false;
        }
    }
    assert!(same, "greedy decoding differs from transformers'");
}
