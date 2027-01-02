//! `batch.grams`, the n-gram embeddings that the host reads from a table in
//! the model's file.

use crate::chatml;
use crate::small::{dir, portable};
use crate::table;
use crate::table::{Raw, f32s, i64s};
use crate::tools;
use frugl_ir::DType;
use frugl_train::{
    Batch, Device, Feed, Logits, RunOptions, Saved, Template, Tokenizer, Trainer, Weights,
};
use std::path::Path;

const SRC: &str = "
const B = 2;  const T = 8;  const P = 4;  const V = 16;
model M {
  param w: f32[V, P] = normal(0.1) from \"w\";
}
fn forward(m: M, idx: i32[B, T], grams: f32[B, T, P]) -> f32[B, T, V] {
  return (m.w[idx] + grams + shift(grams, 1, axis = 1)) @ m.w.T;
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train run {
  model M from \"model.safetensors\";
  data d = tokens(\"d.bin\", B, T, grams = P, eos = 0);
  loss mean(cross_entropy(forward(model, batch.idx, batch.grams), batch.tgt));
  optimizer SGD(lr = 0.1);
}
";

/// The hash of one pair and one triple of tokens and their rows.
const TIMES: [i64; 3] = [1001, 77, 12345];
const SIZES: [i64; 2] = [5, 7];

fn w(i: usize) -> f32 {
    (i * 37 % 64) as f32 / 64.0 - 0.5
}

fn row(r: usize) -> [f32; 2] {
    [r as f32 / 4.0, 1.0 - r as f32 / 8.0]
}

/// The file of the model. The shards are not in the order of their numbers.
fn tensors() -> Vec<Raw> {
    let name = |s: &str| format!("m.ple_embedding.{s}");
    let shard = |k: usize, rows: std::ops::Range<usize>| {
        let shape = [rows.len(), 2];
        f32s(
            &name(&format!("ngram_embedding.shard_{k}.weight")),
            &shape,
            rows.flat_map(row),
        )
    };
    vec![
        shard(1, 4..12),
        f32s("w", &[16, 4], (0..64).map(w)),
        shard(0, 0..4),
        i64s(&name("layer_multipliers"), &TIMES),
        i64s(&name("ngram_heads_vocab_sizes"), &SIZES),
        i64s(&name("ngram_heads_offsets"), &[0, SIZES[0]]),
    ]
}

fn model(src: &str, dir: &Path, tensors: &[Raw]) -> (Trainer, Vec<Saved>) {
    let m = frugl_front::compile(src).unwrap();
    let path = dir.join("model.safetensors");
    table::write(&path, tensors);
    let mut t = Trainer::for_model(&m, dir, None).unwrap();
    t.set_kv(&m, 3, DType::F32).unwrap();
    let params = t.load_from(&path).unwrap();
    (t, params)
}

/// The embeddings of token `p` of `text`, straight from the definition.
fn grams(text: &[u32], p: usize) -> Vec<f32> {
    let at = |back: usize| if back > p { 0 } else { text[p - back] as i64 };
    let two = if at(1) == 0 { 0 } else { at(2) };
    let pair = (at(0) * TIMES[0]) ^ (at(1) * TIMES[1]);
    let three = pair ^ (two * TIMES[2]);
    let rows = [pair % SIZES[0], three % SIZES[1] + SIZES[0]];
    rows.iter().flat_map(|&r| row(r as usize)).collect()
}

/// The logits of all of `text`.
fn expected(text: &[u32]) -> Vec<f64> {
    let mut out = Vec::new();
    for (p, &token) in text.iter().enumerate() {
        let mut x = grams(text, p);
        if p > 0 {
            for (x, before) in x.iter_mut().zip(grams(text, p - 1)) {
                *x += before;
            }
        }
        for (c, x) in x.iter_mut().enumerate() {
            *x += w(token as usize * 4 + c);
        }
        for v in 0..16 {
            out.push((0..4).map(|c| x[c] * w(v * 4 + c)).sum::<f32>().into());
        }
    }
    out
}

/// A long prompt asks for its rows ahead, which changes none of them.
#[test]
fn a_long_prompt_reads_the_same_rows() {
    let dir = dir("long");
    let (t, params) = model(&SRC.replace("T = 8;", "T = 100;"), &dir, &tensors());
    let text: Vec<u32> = (0..100).map(|i| i * i * 7 % 16).collect();
    let env = t.start_env::<f32>(RunOptions {
        from: Some(params),
        ..RunOptions::new(0, 0)
    });
    let last = t.with_env(&env.unwrap(), |m, _| m.logits(Feed::Window(&text, 0)));
    let want = expected(&text);
    let pairs = last.unwrap().into_iter().zip(&want[99 * 16..]);
    let diff = tools::largest(pairs.map(|(a, b)| (a - b).abs()));
    assert!(diff < 1e-5, "{diff:e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Token 0 ends a text, so the n-grams after it start anew. Each row of a
/// batch is a text of its own.
#[test]
fn every_way_to_run_reads_the_same_rows() {
    let dir = dir("grams-runs");
    let (t, params) = model(SRC, &dir, &tensors());
    let texts = [[3u32, 9, 14, 0, 7, 7, 2, 11], [5, 1, 0, 0, 15, 8, 8, 8]];
    let batch = Batch {
        idx: texts.as_flattened().iter().map(|&k| k.into()).collect(),
        tgt: vec![0.0; 16],
        mask: None,
        adv: None,
    };
    let want: Vec<f64> = texts.iter().flat_map(|x| expected(x)).collect();
    let start = RunOptions {
        from: Some(params.clone()),
        ..RunOptions::new(0, 0)
    };
    let env = t.start_env::<f32>(start).unwrap();
    let close = |how: &str, got: &[f64], want: &[f64]| {
        assert_eq!(got.len(), want.len());
        let diff = tools::largest(got.iter().zip(want).map(|(a, b)| (a - b).abs()));
        assert!(diff < 1e-5, "{how}: {diff:e}");
    };
    let f64s = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<_>>();
    let (_, all) = t.forward(&env, &batch).unwrap();
    close("forward", &f64s(all.clone()), &want);

    // Whole texts, texts in parts and a text whose start the cache holds.
    let check = |how: &str, m: &mut Logits| {
        for (text, want) in texts.iter().zip(want.chunks(8 * 16)) {
            for ends in [&[8][..], &[1, 2, 6, 8], &[4, 5, 8]] {
                let mut from = 0;
                for &n in ends {
                    let got = m.logits(Feed::Window(&text[..n], from))?;
                    close(how, &got, &want[(n - 1) * 16..n * 16]);
                    from = n;
                }
            }
            m.logits(Feed::Window(&text[..3], 0))?;
            m.save(0)?;
            m.logits(Feed::Window(&[text[0], text[1], text[2], 6, 6], 3))?;
            m.restore(0)?;
            for p in 3..8 {
                let got = m.logits(Feed::Next(text[p], p))?;
                close(how, &got, &want[p * 16..(p + 1) * 16]);
            }
        }
        Ok(())
    };
    t.with_env(&env, |m, cache| {
        assert!(cache);
        check("interpreter", m)
    })
    .unwrap();
    if tools::have_cc() {
        let opts = portable();
        let c = t.build_native(&opts, Device::Cpu, || {}).unwrap();
        assert_eq!(t.forward_c(&c, &env, &batch).unwrap().1, all);
        let sampler = t
            .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
            .unwrap();
        t.with_sampler(&sampler, params, 0, |m, _| check("compiled", m))
            .unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Each step and each evaluation of a training run on conversations reads
/// the n-grams of its own batch and the C step gives the bits of the
/// interpreter, on two devices too.
#[test]
fn every_batch_reads_its_own_rows() {
    let dir = dir("grams-steps");
    let edits = [
        ("V = 16", "V = 263"),
        ("T = 8", "T = 128"),
        ("d = tokens(\"d.bin\"", "train = tokens(\"train.jsonl\""),
        (
            "eos = 0);",
            "eos = 0), val = tokens(\"val.jsonl\", B, T, grams = P, eos = 0);",
        ),
        ("loss mean(", "loss sum("),
        (
            "batch.tgt));",
            "batch.tgt) * batch.mask) / sum(batch.mask);\n  accumulate 2;\n  eval every 2 on val batches 2;",
        ),
    ];
    let mut src = SRC.to_string();
    for (from, to) in edits {
        assert!(src.contains(from), "{from}");
        src = src.replacen(from, to, 1);
    }
    let line = |i: usize| {
        let ask = "why ".repeat(1 + i * 5 % 21);
        format!(
            r#"{{"messages": [{{"role": "user", "content": "{ask}"}}, {{"role": "assistant", "content": "{i}"}}]}}"#
        )
    };
    for (name, lines) in [("train.jsonl", 0..24), ("val.jsonl", 24..30)] {
        let text: Vec<String> = lines.map(line).collect();
        std::fs::write(dir.join(name), text.join("\n")).unwrap();
    }
    let mut tensors = tensors();
    tensors[1] = f32s("w", &[263, 4], (0..263 * 4).map(w));
    table::write(&dir.join("model.safetensors"), &tensors);
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "", &src)));
    let mut t = Trainer::new(&m, &dir, None).unwrap();
    let tk = chatml::tokenizer_json(&[("h", "i"), ("Ġ", "t"), ("e", "r")]);
    t.set_tokenizer(Tokenizer::parse_json(tk.as_bytes()).unwrap())
        .unwrap();
    t.set_template(&Template::ChatMl { system: None }.into())
        .unwrap();
    let params = t.load_from(&dir.join("model.safetensors")).unwrap();
    let start = || RunOptions {
        from: Some(params.clone()),
        eval_first: true,
        ..RunOptions::new(6, 3)
    };
    let mut want = Vec::new();
    let run = t.run::<f32>(start(), |l| want.push(l.clone())).unwrap();
    assert!(want.iter().filter(|l| l.val.is_some()).count() > 2);
    if tools::have_cc() {
        let opts = portable();
        for devices in [1, 2] {
            t.devices = devices;
            let c = t.build_native(&opts, Device::Cpu, || {}).unwrap();
            let mut got = Vec::new();
            let native = t.run_c(&c, start(), |l| got.push(l.clone())).unwrap();
            // The first loss is no number, which equals nothing.
            assert_eq!(format!("{got:?}"), format!("{want:?}"), "{devices}");
            assert_eq!(native.env.params, run.env.params, "{devices}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A table in FP8, as in Qwen4-35B-A3B-FP8, gives the bits of one that holds
/// the numbers it stands for.
#[test]
fn a_table_in_fp8_is_read_with_its_factor() {
    let dir = dir("grams-fp8");
    // Exponent 7 and up is 1 to 1.875 and twice that, and 128 the sign.
    let byte = |i: usize| (7 * 8 + i % 16 + i % 3 / 2 * 128) as u8;
    let value = |i: usize| {
        let size = (1.0 + (i % 8) as f32 / 8.0) * (1 + i % 16 / 8) as f32;
        if i % 3 == 2 { -size } else { size }
    };
    let scale = 0.375f32;
    let (mut plain, mut fp8) = (tensors(), tensors());
    let mut from = 8;
    for k in [0, 2] {
        // Shard 1 with rows 4 to 11 comes first in the file.
        let n = plain[k].2[0] * 2;
        let at = if k == 0 { from..from + n } else { 0..n };
        from = 8;
        let name = plain[k].0.clone();
        let shape = plain[k].2.clone();
        plain[k] = f32s(&name, &shape, at.clone().map(|i| value(i) * scale));
        fp8[k] = (name, "F8_E4M3", shape, at.map(byte).collect());
    }
    let logits = |tensors: &[Raw]| {
        let (t, params) = model(SRC, &dir, tensors);
        let start = RunOptions {
            from: Some(params),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(start).unwrap();
        t.with_env(&env, |m, _| m.logits(Feed::Window(&[3, 9, 14, 0, 7], 0)))
    };
    let e = logits(&fp8).unwrap_err();
    assert!(
        e.contains("no `ple_embedding.ngram_embedding.weight_scale`"),
        "{e}"
    );
    // 0.375 in bf16.
    let factor = 0x3ec0u16.to_le_bytes().to_vec();
    let name = "m.ple_embedding.ngram_embedding.weight_scale";
    fp8.push((name.into(), "BF16", vec![1], factor));
    assert_eq!(logits(&fp8).unwrap(), logits(&plain).unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn files_that_do_not_fit_are_refused() {
    let dir = dir("grams-errors");
    let error = |src: &str, tensors: &[Raw]| {
        let (t, params) = model(src, &dir, tensors);
        let start = RunOptions {
            from: Some(params.clone()),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(start).unwrap();
        let written = t.write_safetensors(&params, &dir.join("out"), false);
        assert!(written.unwrap_err().contains("n-gram embeddings"));
        t.with_env(&env, |m, _| m.logits(Feed::Next(1, 0)))
            .unwrap_err()
    };
    let e = error(SRC, &tensors()[1..2]);
    assert!(
        e.contains("no tensor `ple_embedding.layer_multipliers`"),
        "{e}"
    );
    let e = error(&SRC.replace("P = 4", "P = 4 * 1"), &tensors()[1..]);
    assert!(e.contains("4 rows, fewer than its hashes"), "{e}");
    let mut wide = tensors();
    for x in &mut wide {
        if x.0.contains("shard") {
            x.2 = vec![x.2[0] / 2, 4];
        }
    }
    let e = error(SRC, &wide);
    assert!(e.contains("write `grams = 8`"), "{e}");
    let e = error(&SRC.replace(" from \"model.safetensors\"", ""), &tensors());
    assert!(e.contains("write `model M from \"FILE\"`"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}
