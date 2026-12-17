//! The text model of a Qwen 3.5, which has Gated DeltaNet layers, that
//! `frugl new` writes a program for, checked against Hugging Face
//! transformers on a small model: 4 layers with a Gated DeltaNet and 2 with
//! full attention.
//!
//! `qwen3_5_reference.py` writes `qwen3_5_golden.json` with the logits and
//! the greedy tokens that transformers computes for the model of
//! `qwen3_5_config.json`. The weights come from a formula that the script
//! and this test share, so no weights file is kept. The test writes them
//! under the names of the files on the Hub.
//!
//! `a_model_of_the_hub_matches_transformers` is ignored by default. It needs
//! a directory DIR with the files of a Qwen 3.5 model, `config.json`,
//! `tokenizer.json` and the weights with their index, and with the
//! `prompts.bin` that the script writes with `--model`. It needs a C
//! compiler and 16 GB of memory for the 0.8B.
//!
//! ```text
//! FRUGL_QWEN3_5_DIR=DIR cargo test --release -p frugl-train --test qwen3_5 -- --ignored --nocapture
//! ```

use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_train::json::Json;
use frugl_train::safetensors::{self, Out};
use frugl_train::{
    Batch, COptions, Device, Feed, NewOptions, RunOptions, Saved, Tokenizer, Trainer, Tune,
    Weights, default_cache, hf_program,
};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

mod common;
use common::{numbers, tensors, value};

const CONFIG: &str = include_str!("qwen3_5_config.json");
const GOLDEN: &str = include_str!("qwen3_5_golden.json");

/// The program of `config` for `rows` rows of `context` tokens, compiled.
fn program(config: &str, rows: usize, context: usize) -> frugl_front::Module {
    let o = NewOptions {
        batch: rows,
        context,
        file: "qwen3_5.frugl".into(),
        sharded: false,
        lora: None,
        tune: Tune::Text,
    };
    let src = hf_program(config.as_bytes(), &o).unwrap();
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "qwen3_5.frugl", &src)))
}

/// The model of `config` with the weights of the formula, read from a file
/// that also holds tensors of the parts that frugl skips.
fn model(config: &str, dir: &Path) -> (Trainer, Vec<Saved>) {
    let m = program(config, 2, 12);
    let t = Trainer::for_model(&m, dir, None).unwrap();

    let mut file: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (param, from) in &m.train.as_ref().unwrap().tensors {
        let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
        let (names, shape) = tensors(from, &p.ty.shape);
        let n: usize = shape.iter().product();
        for name in names {
            let data = (0..n).map(|i| value(&name, i)).collect();
            let name = match name.strip_prefix("model.") {
                Some(rest) => format!("model.language_model.{rest}"),
                None => name,
            };
            file.push((name, shape.clone(), data));
        }
    }
    for other in ["model.visual.merger.norm.weight", "mtp.norm.weight"] {
        file.push((other.into(), vec![2], vec![0.0; 2]));
    }
    let path = dir.join("model.safetensors");
    let outs: Vec<Out> = (file.iter())
        .map(|(name, shape, data)| Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(|| Cow::Borrowed(data)),
        })
        .collect();
    let mut f = std::fs::File::create(&path).unwrap();
    safetensors::write(&mut f, &[("format", "pt")], &outs).unwrap();
    drop(f);
    let params = t.load_from(&path).unwrap();
    (t, params)
}

/// The config of the model, with an LM head of its own if not `tied`.
fn config(tied: bool) -> String {
    let want = format!("\"tie_word_embeddings\": {tied}");
    CONFIG.replace("\"tie_word_embeddings\": true", &want)
}

fn dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The graph that reads one token at a time and keeps the KV cache, the
/// matrices of the Gated DeltaNets and the last tokens of their
/// convolutions gives the logits of the forward graph, bit for bit.
fn steps_give_the_forward_logits<F: Float>(t: &Trainer, params: &[Saved]) {
    let start = RunOptions {
        from: Some(params.to_vec()),
        ..RunOptions::new(0, 0)
    };
    let env = t.start_env::<F>(start).unwrap();
    let [rows, cols] = t.shape;
    let idx: Vec<f64> = (0..rows * cols)
        .map(|i| ((i * 7 + 3) % 64) as f64)
        .collect();
    let batch = Batch {
        idx: idx.clone(),
        tgt: vec![0.0; rows * cols],
        mask: None,
        adv: None,
    };
    let (_, want) = t.forward(&env, &batch).unwrap();
    let width = want.len() / (rows * cols);
    let bits = |v: &[F]| v.iter().map(|x| x.to_f64().to_bits()).collect::<Vec<_>>();

    let g = &t.kv.as_ref().unwrap().step;
    let mut kenv = Env {
        params: env.params[..t.fwd.params.len()].to_vec(),
        states: (g.states.iter())
            .map(|s| Tensor::full(s.ty.shape.clone(), F::from_f64(0.0)))
            .collect(),
        inputs: vec![None; 2],
        scalars: Vec::new(),
    };
    // Position 0 starts the second row from nothing.
    for (i, &token) in idx.iter().enumerate() {
        kenv.set(g, "idx", Tensor::from_f64(vec![1, 1], &[token]))
            .unwrap();
        let pos = [(i % cols) as f64];
        kenv.set(g, "pos", Tensor::from_f64(vec![1], &pos)).unwrap();
        let got = eval_graph(g, &mut kenv).unwrap();
        assert_eq!(
            bits(&got[0].data),
            bits(&want[i * width..][..width]),
            "token {i}"
        );
    }
}

#[test]
fn a_step_at_a_time_gives_the_logits_of_the_whole_text() {
    let dir = dir("qwen3-5-steps");
    let (t, params) = model(&config(true), &dir);
    std::fs::remove_dir_all(&dir).unwrap();
    steps_give_the_forward_logits::<f32>(&t, &params);
    steps_give_the_forward_logits::<f64>(&t, &params);
}

/// Feeds `tokens` to the compiled step graph one at a time and then the
/// tokens that greedy decoding adds, of which it returns `new`. `each` gets
/// the logits after each of `tokens`.
fn steps(
    t: &Trainer,
    opts: &COptions,
    params: Vec<Saved>,
    tokens: &[u32],
    new: usize,
    mut each: impl FnMut(usize, &[f64]),
) -> Vec<u32> {
    let sampler = t
        .build_sampler(opts, Device::Cpu, Weights::F32, || {})
        .unwrap();
    let mut ids = tokens.to_vec();
    t.with_sampler(&sampler, params, 0, |m, cache| {
        assert!(cache);
        let mut p = 0;
        while ids.len() < tokens.len() + new || p < tokens.len() {
            let logits = m.logits(Feed::Window(&ids[..=p], p))?;
            if p < tokens.len() {
                each(p, &logits);
            }
            p += 1;
            if p == ids.len() && new > 0 {
                ids.push(top(logits));
            }
        }
        Ok(())
    })
    .unwrap();
    ids.split_off(tokens.len())
}

/// The largest difference of two lists of numbers.
fn largest_diff(a: impl IntoIterator<Item = f64>, b: &[f64]) -> f64 {
    let a: Vec<f64> = a.into_iter().collect();
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b)).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    for (kind, tied) in [("tied", true), ("untied", false)] {
        let dir = dir(&format!("qwen3-5-{kind}"));
        let (t, params) = model(&config(tied), &dir);
        std::fs::remove_dir_all(&dir).unwrap();
        let start = RunOptions {
            from: Some(params.clone()),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(start).unwrap();
        let idx = numbers(golden.get("idx").unwrap());
        let batch = Batch {
            idx: idx.clone(),
            tgt: vec![0.0; idx.len()],
            mask: None,
            adv: None,
        };
        let of_kind = golden.get(kind).unwrap();
        let want = numbers(of_kind.get("logits").unwrap());
        // f32 rounds each of these logits, the largest of which is 14, by up
        // to 4e-4 and transformers' by up to 6e-5. f64 shows the second alone.
        let check = |how: &str, got: Vec<f64>, want: &[f64], most: f64| {
            let diff = largest_diff(got, want);
            println!("{kind}, {how}: largest difference of a logit: {diff:.2e}");
            assert!(diff < most, "{kind}, {how}: {diff:e}");
        };
        let f64s = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<_>>();
        let start = RunOptions {
            from: Some(params.clone()),
            ..RunOptions::new(0, 0)
        };
        let exact = t.start_env::<f64>(start).unwrap();
        check("f64", t.forward(&exact, &batch).unwrap().1, &want, 1e-4);
        check("f32", f64s(t.forward(&env, &batch).unwrap().1), &want, 1e-3);

        if !tools::have_cc() {
            eprintln!("the compiled model is skipped, no `cc` found");
            continue;
        }
        let opts = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = t.build_c(&opts).unwrap();
        check(
            "C",
            f64s(t.forward_c(&c, &env, &batch).unwrap().1),
            &want,
            1e-3,
        );
        let row: Vec<u32> = idx[..12].iter().map(|&x| x as u32).collect();
        let mut got = Vec::new();
        steps(&t, &opts, params.clone(), &row, 0, |_, x| got.extend(x));
        check("C, a token at a time", got, &want[..want.len() / 2], 1e-3);
        for (prompt, want) in lists(&golden, "prompts")
            .iter()
            .zip(lists(of_kind, "greedy"))
        {
            let got = steps(&t, &opts, params.clone(), prompt, want.len(), |_, _| {});
            assert_eq!(got, want, "{kind}, after {prompt:?}");
        }
    }
}

/// The lists of tokens in the field `name` of `j`.
fn lists(j: &Json, name: &str) -> Vec<Vec<u32>> {
    let Some(Json::Arr(lists)) = j.get(name) else {
        panic!("no {name}")
    };
    let tokens = |j| numbers(j).iter().map(|&x| x as u32).collect();
    lists.iter().map(tokens).collect()
}

/// Reads little-endian values off the front of a byte slice.
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        head
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn u32s(&mut self) -> Vec<u32> {
        let n = self.u32();
        (0..n).map(|_| self.u32()).collect()
    }

    fn str(&mut self) -> &'a str {
        let n = self.u32() as usize;
        std::str::from_utf8(self.take(n)).unwrap()
    }
}

/// The index of the largest of `logits`.
fn top(logits: impl IntoIterator<Item = f64>) -> u32 {
    let first = (0, f64::NEG_INFINITY);
    (logits.into_iter().enumerate())
        .fold(first, |a, (i, x)| if x > a.1 { (i, x) } else { a })
        .0 as u32
}

/// For each prompt of `prompts.bin`: the tokens, the logits of the whole
/// text against those of transformers, the logits of a token at a time
/// against those of the whole text, and the tokens of greedy decoding.
#[test]
#[ignore = "needs a Qwen 3.5 model's files, see the module docs"]
fn a_model_of_the_hub_matches_transformers() {
    let dir = std::env::var_os("FRUGL_QWEN3_5_DIR").map(PathBuf::from);
    let dir = dir.expect("set FRUGL_QWEN3_5_DIR to a directory with a model and prompts.bin");
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let tk = Tokenizer::read(&dir.join("tokenizer.json")).unwrap();
    let file = std::fs::read(dir.join("prompts.bin")).unwrap();
    let mut r = Bytes(&file);
    let opts = COptions {
        portable_gemm: false,
        cache: default_cache(),
        ..COptions::default()
    };
    let mut params: Option<Vec<Saved>> = None;
    let mut failed = Vec::new();
    for _ in 0..r.u32() {
        let (text, tokens, at) = (r.str(), r.u32s(), r.u32s());
        let v = r.u32() as usize;
        let want: Vec<f64> = (r.take(4 * at.len() * v).chunks(4))
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
            .collect();
        let greedy = r.u32s();
        let name: String = text.chars().take(40).collect();
        let n = tokens.len();
        if tk.encoder().encode(text).unwrap() != tokens {
            failed.push(format!("{name:?}: the tokens differ"));
        }

        // The whole text in one pass.
        let t = Trainer::for_model(&program(&config, 1, n), &dir, None).unwrap();
        let weights = dir.join("model.safetensors.index.json");
        let params = &*params.get_or_insert_with(|| t.load_from(&weights).unwrap());
        let start = RunOptions {
            from: Some(params.clone()),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(start).unwrap();
        let batch = Batch {
            idx: tokens.iter().map(|&k| k as f64).collect(),
            tgt: vec![0.0; n],
            mask: None,
            adv: None,
        };
        let c = t.build_c(&opts).unwrap();
        let (_, full) = t.forward_c(&c, &env, &batch).unwrap();
        drop((c, env));
        let row = |p: usize| full[p * v..][..v].iter().map(|&x| x as f64);
        let whole = largest_diff(at.iter().flat_map(|&p| row(p as usize)), &want);
        let largest = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));

        // A token at a time, and then the tokens that greedy decoding adds.
        let t = Trainer::for_model(&program(&config, 1, n + greedy.len()), &dir, None).unwrap();
        let (mut stepped, mut same_top) = (0.0f64, 0);
        let new = steps(&t, &opts, params.clone(), &tokens, greedy.len(), |p, x| {
            let full: Vec<f64> = row(p).collect();
            same_top += usize::from(top(full.iter().copied()) == top(x.iter().copied()));
            stepped = stepped.max(largest_diff(x.iter().copied(), &full));
        });
        println!(
            "{name:?}: {n} tokens, largest logit {largest:.2}\n  \
             whole text against transformers at {} positions: {whole:.3e}\n  \
             a token at a time against the whole text at {n} positions: {stepped:.3e}, \
             the same top token at {same_top}\n  greedy: {:?}",
            at.len(),
            tk.decode(&new),
        );
        if new != greedy {
            failed.push(format!(
                "{name:?}: greedy differs: {:?}",
                tk.decode(&greedy)
            ));
        }
        if whole > 1e-2 || stepped > 1e-2 {
            failed.push(format!("{name:?}: the logits differ"));
        }
    }
    assert!(r.0.is_empty());
    assert!(failed.is_empty(), "{failed:#?}");
}
