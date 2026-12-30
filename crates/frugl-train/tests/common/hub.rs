//! What the checks against models of the Hub in transformers share. The
//! tests that call it are ignored by default and need the model's files.

use frugl_train::{
    Batch, COptions, NewOptions, RunOptions, Sampling, Tokenizer, Trainer, default_cache,
    hf_program,
};
use std::path::Path;

/// Reads little-endian values off the front of a byte slice.
pub struct Bytes<'a>(pub &'a [u8]);

impl<'a> Bytes<'a> {
    pub fn take(&mut self, n: usize) -> &'a [u8] {
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        head
    }

    pub fn u32(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }

    pub fn u32s(&mut self, n: usize) -> Vec<u32> {
        let b = self.take(4 * n);
        b.as_chunks()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect()
    }

    pub fn str(&mut self) -> &'a str {
        let n = self.u32();
        std::str::from_utf8(self.take(n)).unwrap()
    }

    pub fn i32s(&mut self, n: usize) -> Vec<f64> {
        let b = self.take(4 * n);
        let ints = b.as_chunks().0.iter().map(|&b| i32::from_le_bytes(b));
        ints.map(f64::from).collect()
    }

    pub fn f32s(&mut self, n: usize) -> Vec<f32> {
        let b = self.take(4 * n);
        b.as_chunks()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }
}

/// Encodes the strings of `encodings.bin` in `dir` and decodes them again.
#[allow(dead_code)] // llama2.rs also checks how tokens decode one by one.
pub fn encodes_as_hugging_face_does(dir: &Path) {
    let tk = Tokenizer::read(&dir.join("tokenizer.json")).unwrap();
    let enc = tk.encoder();
    let file = std::fs::read(dir.join("encodings.bin")).unwrap();
    let mut b = Bytes(&file);
    let (mut same, mut normalized, mut differ) = (0, 0, Vec::new());
    while !b.0.is_empty() {
        let text = b.str();
        let norm = b.str();
        let n = b.u32();
        let want = b.u32s(n);
        match enc.encode(text) {
            Ok(got) if got == want => {
                assert_eq!(tk.decode(&got), norm, "{text:?}");
                same += 1;
                normalized += usize::from(norm != text);
            }
            got => differ.push((text, got, want)),
        }
    }
    println!(
        "{same} strings encode as Hugging Face's tokenizer does ({normalized} of them \
         change in normalization), {} differ",
        differ.len()
    );
    for (text, got, want) in differ.iter().take(20) {
        println!("{text:?}: frugl {got:?}, Hugging Face {want:?}");
    }
    assert!(differ.is_empty() && same > 1000);
}

/// Compares the logits of `reference.bin` in `dir` and the text of greedy
/// decoding with those of `example`, or else of the program that
/// `frugl new` writes for `config.json`.
pub fn matches_transformers(dir: &Path, example: Option<&str>) {
    let file = std::fs::read(dir.join("reference.bin")).unwrap();
    let mut r = Bytes(&file);
    let [b, t, v] = [r.u32(), r.u32(), r.u32()];
    let idx: Vec<f64> = r.u32s(b * t).into_iter().map(f64::from).collect();
    let logits = r.f32s(b * t * v);

    let src = match example {
        Some(src) => src.to_string(),
        None => {
            let config = std::fs::read(dir.join("config.json")).unwrap();
            let o = NewOptions {
                batch: b,
                context: t,
                file: "model.frugl".into(),
                sharded: false,
                lora: None,
                tune: frugl_train::Tune::Text,
            };
            hf_program(&config, &o).unwrap()
        }
    };
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "model.frugl", &src)));
    let tk = Tokenizer::read(&dir.join("tokenizer.json")).unwrap();
    // The data sources only have to exist: the check feeds its own tokens.
    let data = std::env::temp_dir().join(format!("frugl-hub-{}", std::process::id()));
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
        // Ask for the 40 tokens that the reference script asks for. frugl
        // stops at the tokens that end a document as the script does.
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
