//! Checks the SmolLM2-135M example against Hugging Face transformers: the
//! tokens of `tokenizer.json`, and the logits, the loss and gradients of
//! the model with the weights of `model.safetensors`.
//!
//! It is ignored by default. It needs a directory DIR with
//! `model.safetensors` and `tokenizer.json` of HuggingFaceTB/SmolLM2-135M
//! and the `reference.bin` and `encodings.bin` that
//! `smollm2_reference.py` writes, about 2.1 GB of memory and a C
//! compiler. On a batch of 4x128 tokens the logits were within 1.4e-4 of
//! transformers 4.57, the loss within 3.5e-5 and the gradients within 7.6e-4.
//!
//! The script also needs `tokenizer_config.json` in DIR, `torch` and `transformers`:
//!
//! ```text
//! curl -L -o DIR/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
//! python crates/frugl-train/tests/smollm2_reference.py DIR DIR/input.txt DIR
//! FRUGL_SMOLLM2_DIR=DIR cargo test --release -p frugl-train --test all smollm2:: -- --ignored --nocapture --test-threads 1
//! ```
//!
//! `generated_program_matches_transformers` runs the same check on the
//! program that `frugl new` writes from DIR's `config.json`, at the batch
//! of `reference.bin`. It works for any model that `frugl new` supports
//! and whose weights are one `model.safetensors`. If a batch of 4x128 needs too
//! much memory, give the script a smaller one after the last DIR, such as `1 128`:
//!
//! ```text
//! FRUGL_SMOLLM2_DIR=DIR cargo test --release -p frugl-train --test all smollm2::generated -- --ignored --nocapture
//! ```
//!
//! `metal_steps_run_ahead_with_the_same_text` needs only `config.json`,
//! `model.safetensors` and `tokenizer.json` in DIR, and a Metal device.
//! It generates 128 tokens at temperature 0 with bf16, q8 and q4 weights,
//! with the steps queued ahead on the GPU and with every step waited for,
//! and checks that the text is the same:
//!
//! ```text
//! FRUGL_SMOLLM2_DIR=DIR cargo test --release -p frugl-train --test all smollm2::metal_steps -- --ignored --nocapture
//! ```

use frugl_train::{
    Batch, COptions, NewOptions, RunOptions, Tokenizer, Trainer, default_cache, hf_program,
};
use std::path::PathBuf;

const SMOLLM2: &str = include_str!("models/smollm2.frugl");

fn dir() -> PathBuf {
    let dir = std::env::var_os("FRUGL_SMOLLM2_DIR").expect(
        "set FRUGL_SMOLLM2_DIR to a directory with model.safetensors, tokenizer.json, \
         reference.bin and encodings.bin",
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

    fn f32s(&mut self, n: usize) -> Vec<f32> {
        let b = self.take(4 * n);
        b.as_chunks()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }

    fn i32s(&mut self, n: usize) -> Vec<f64> {
        let b = self.take(4 * n);
        let ints = b.as_chunks().0.iter().map(|&b| i32::from_le_bytes(b));
        ints.map(f64::from).collect()
    }
}

fn max_diff(want: &[f32], got: &[f32]) -> f64 {
    assert_eq!(want.len(), got.len());
    let diffs = want.iter().zip(got).map(|(a, b)| (a - b).abs() as f64);
    diffs.fold(0.0, f64::max)
}

#[test]
#[ignore = "needs SmolLM2-135M's tokenizer.json, see the module docs"]
fn encodes_as_hugging_face_does() {
    let dir = dir();
    let tk = Tokenizer::read(&dir.join("tokenizer.json")).unwrap();
    let enc = tk.encoder();
    let file = std::fs::read(dir.join("encodings.bin")).unwrap();
    let mut b = Bytes(&file);
    let (mut same, mut no_token, mut differ) = (0, 0, Vec::new());
    while !b.0.is_empty() {
        let n = b.u32();
        let text = std::str::from_utf8(b.take(n)).unwrap();
        let n = b.u32();
        let want: Vec<u32> = b
            .take(2 * n)
            .as_chunks()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b).into())
            .collect();
        match enc.encode(text) {
            Ok(got) if got == want => {
                assert_eq!(tk.decode(&got), text);
                same += 1;
            }
            Ok(got) => differ.push((text, got, want)),
            // Hugging Face drops a byte that has no token.
            Err(_) => no_token += 1,
        }
    }
    println!(
        "{same} strings encode as Hugging Face's tokenizer does, {} differ, \
         {no_token} have a byte without a token",
        differ.len()
    );
    for (text, got, want) in differ.iter().take(20) {
        println!("{text:?}: frugl {got:?}, Hugging Face {want:?}");
    }
    assert!(differ.is_empty() && same > 1000);
}

#[test]
#[ignore = "needs SmolLM2-135M's files, see the module docs"]
fn smollm2_matches_transformers() {
    matches_transformers("smollm2.frugl", SMOLLM2);
}

#[test]
#[ignore = "needs a model's files, see the module docs"]
fn generated_program_matches_transformers() {
    let dir = dir();
    let file = std::fs::read(dir.join("reference.bin")).unwrap();
    let [b, t] = [Bytes(&file).u32(), Bytes(&file[4..]).u32()];
    let config = std::fs::read(dir.join("config.json")).unwrap();
    let o = NewOptions {
        batch: b,
        context: t,
        file: "model.frugl".into(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Text,
    };
    matches_transformers("model.frugl", &hf_program(&config, &o).unwrap());
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "needs SmolLM2-135M's files and a Metal device, see the module docs"]
fn metal_steps_run_ahead_with_the_same_text() {
    use frugl_train::{Device, Sampling, Weights};
    let dir = dir();
    let config = std::fs::read(dir.join("config.json")).unwrap();
    let o = NewOptions {
        batch: 1,
        context: 256,
        file: "model.frugl".into(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Text,
    };
    let src = hf_program(&config, &o).unwrap();
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "model.frugl", &src)));
    // The data sources only have to exist.
    let data = std::env::temp_dir().join(format!("frugl-ahead-{}", std::process::id()));
    std::fs::create_dir_all(&data).unwrap();
    let mut tokens: Vec<u8> = [20240520, 1, 257]
        .into_iter()
        .chain([0; 253])
        .flat_map(i32::to_le_bytes)
        .collect();
    tokens.extend([0; 2 * 257]);
    for name in ["train.bin", "val.bin"] {
        std::fs::write(data.join(name), &tokens).unwrap();
    }
    let mut tr = Trainer::new(&m, &data, None).unwrap();
    std::fs::remove_dir_all(&data).unwrap();
    let tk = std::fs::read(dir.join("tokenizer.json")).unwrap();
    tr.set_tokenizer(Tokenizer::parse_json(&tk).unwrap())
        .unwrap();
    let opts = COptions {
        cache: default_cache(),
        ..COptions::default()
    };
    let s = Sampling {
        prompt: "Once upon a time, there was a little dragon who".into(),
        tokens: 128,
        temperature: 0.0,
        seed: 0,
    };
    for weights in [Weights::Bf16, Weights::Q8, Weights::Q4] {
        let mut sampler = tr
            .build_sampler(&opts, Device::Metal, weights, || {})
            .unwrap();
        assert!(sampler.overlap, "{weights:?}: no steps are queued");
        let mut text = |overlap: bool| {
            sampler.overlap = overlap;
            let params = tr.load_from(&dir.join("model.safetensors")).unwrap();
            tr.sample_from(&sampler, params, &s).unwrap()
        };
        let (ahead, waited) = (text(true), text(false));
        assert_eq!(ahead, waited, "{weights:?}");
        println!("{weights:?}: {} bytes, the same text", ahead.len());
    }
}

/// Checks `program` against the `reference.bin` of transformers.
fn matches_transformers(name: &str, program: &str) {
    let dir = dir();
    let file = std::fs::read(dir.join("reference.bin")).unwrap();
    let mut r = Bytes(&file);
    let [b, t, v, grads] = [r.u32(), r.u32(), r.u32(), r.u32()];
    let batch = Batch {
        idx: r.i32s(b * t),
        tgt: r.i32s(b * t),
        mask: None,
        adv: None,
    };
    let logits = r.f32s(b * t * v);
    let loss = r.f32s(1)[0] as f64;

    // With b1 = 0, AdamW's first moment after one step is the gradient.
    let from = "AdamW(lr = 1e-5)";
    assert!(program.contains(from), "{name} no longer has `{from}`");
    let src = program.replacen(from, "AdamW(lr = 1e-5, b1 = 0.0)", 1);
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, name, &src)));
    // The data sources only have to exist: the step trains on the batch.
    let data = std::env::temp_dir().join(format!("frugl-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&data).unwrap();
    let mut tokens: Vec<u8> = [20240520, 1, (b * t + 1) as i32]
        .into_iter()
        .chain([0; 253])
        .flat_map(i32::to_le_bytes)
        .collect();
    let seq = batch.idx.iter().chain(batch.tgt.last());
    tokens.extend(seq.flat_map(|&k| (k as u16).to_le_bytes()));
    for name in ["train.bin", "val.bin"] {
        std::fs::write(data.join(name), &tokens).unwrap();
    }
    let mut tr = Trainer::new(&m, &data, None).unwrap();
    std::fs::remove_dir_all(&data).unwrap();
    assert_eq!((tr.shape, tr.fwd.params[0].ty.shape[0]), ([b, t], v));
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
        batch: Some(&batch),
        ..RunOptions::new(1, 0)
    };
    let mut ok = true;
    let env = tr.start_env::<f32>(start.clone()).unwrap();
    let (c_loss, c_logits) = tr.forward_c(&c, &env, &batch).unwrap();
    let d = max_diff(&logits, &c_logits);
    let top = logits.iter().fold(0f32, |m, l| m.max(l.abs()));
    println!("logits: max abs diff {d:.3e}, the largest logit is {top:.2}");
    ok &= d < 1e-2;
    // PyTorch adds the losses of the rows in float32, which is most of
    // the difference to its loss. frugl's loss is compared with the loss
    // of transformers' logits added in float64.
    let exact = loss_f64(&logits, &batch.tgt, v);
    let d = (c_loss - exact).abs();
    println!(
        "loss: {c_loss:.6}, transformers {loss:.6}, from its logits in float64 {exact:.6}, diff {d:.2e}"
    );
    ok &= d < 1e-5;
    drop((env, c_logits, logits));

    let run = tr.run_c(&c, start, |_| {}).unwrap();
    let mut worst = 0.0f64;
    let mut largest = 0f32;
    for _ in 0..grads {
        let n = r.u32();
        let name = std::str::from_utf8(r.take(n)).unwrap();
        let n = r.u32();
        let want = r.f32s(n);
        let got = grad(&tr, &run.env.states, name);
        let d = max_diff(&want, got);
        largest = want.iter().fold(largest, |m, g| m.max(g.abs()));
        println!("grad {name}: max abs diff {d:.3e}");
        worst = worst.max(d);
    }
    println!("grads: max abs diff {worst:.3e}, the largest gradient is {largest:.3}");
    // For gemma-3-270m the gradient of the last layer's down_proj is 3.7e-3
    // from transformers', whose own float32 gradient is 4.6e-3 from float64.
    ok &= worst < 5e-3;
    assert!(r.0.is_empty());
    assert!(ok, "frugl does not match transformers");
}

/// The mean cross-entropy of `logits`, rows of `v` values, for the targets
/// `tgt`, in float64.
fn loss_f64(logits: &[f32], tgt: &[f64], v: usize) -> f64 {
    let rows = logits.chunks(v).zip(tgt);
    let sum: f64 = rows
        .map(|(row, &t)| {
            let top = row.iter().fold(f64::MIN, |m, &l| m.max(l as f64));
            let exp: f64 = row.iter().map(|&l| (l as f64 - top).exp()).sum();
            top + exp.ln() - row[t as usize] as f64
        })
        .sum();
    sum / tgt.len() as f64
}

/// The gradient of the tensor that the model file calls `name`: the first
/// moment `m.<param>` of the param that names it, or `m.<param>.<l>` for a
/// param split into one param per layer.
fn grad<'a>(tr: &Trainer, states: &'a [frugl_interp::Tensor<f32>], name: &str) -> &'a [f32] {
    let state = |s: &str| tr.step.states.iter().position(|x| x.name == s);
    for (param, from) in &tr.tensors {
        let (head, tail) = from.split_once("{}").unwrap_or((from, ""));
        let layer = name
            .strip_prefix(head)
            .and_then(|n| n.strip_suffix(tail))
            .filter(|_| from.contains("{}"));
        if let Some(l) = layer.and_then(|l| l.parse::<usize>().ok()) {
            if let Some(i) = state(&format!("m.{param}.{l}")) {
                return &states[i].data;
            }
            let all = &states[state(&format!("m.{param}")).unwrap()];
            let n = all.data.len() / all.shape[0];
            return &all.data[l * n..][..n];
        }
        if from == name {
            return &states[state(&format!("m.{param}")).unwrap()].data;
        }
    }
    panic!("no param names `{name}`");
}
