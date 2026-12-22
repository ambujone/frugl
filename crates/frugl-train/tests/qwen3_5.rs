//! The text model of a Qwen 3.5, which has Gated DeltaNet layers, that
//! `frugl new` writes a program for, checked against Hugging Face
//! transformers on a small model: 4 layers with a Gated DeltaNet and 2 with
//! full attention.
//!
//! `qwen3_5_reference.py` writes `qwen3_5_golden.json` with the logits and
//! the greedy tokens that transformers computes for the model of
//! `qwen3_5_config.json`. The weights come from a formula that the script
//! and this test share, so no weights file is kept. The test writes them
//! under the names of the files on the Hub. The file also has the loss and
//! the gradients of that model with LoRA updates.
//!
//! The tests of a model of the Hub are ignored by default. They need a
//! directory DIR with the files of a Qwen 3.5 model, `config.json`,
//! `tokenizer.json` and the weights with their index, and with the
//! `prompts.bin` and `grads.bin` that the script writes with `--model` and
//! `--grads`. They need a C compiler and 16 GB of memory for the 0.8B.
//!
//! ```text
//! FRUGL_QWEN3_5_DIR=DIR cargo test --release -p frugl-train --test qwen3_5 -- --ignored --nocapture
//! ```
//!
//! With `FRUGL_CUDA_NVCC=1` the compiled models of all tests are built with
//! `nvcc` and run on the GPU instead of as C on the CPU.

use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_ir::DType;
use frugl_sched::Target;
use frugl_train::json::Json;
use frugl_train::safetensors::{self, Out};
use frugl_train::{
    Batch, COptions, Device, Feed, Lora, NewOptions, RunOptions, Sampled, Sampler, Saved,
    SavedData, TokenSampling, Tokenizer, Trainer, Tune, Weights, default_cache, hf_program,
};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

mod common;
use common::{numbers, tensors, value};

const CONFIG: &str = include_str!("qwen3_5_config.json");
const GOLDEN: &str = include_str!("qwen3_5_golden.json");

/// The program of `config` for `rows` rows of `context` tokens, compiled.
fn program(config: &str, rows: usize, context: usize) -> frugl_front::Module {
    tuned(config, rows, context, None, true)
}

/// As [`program`], with the updates of `lora`. If the model's own params
/// are not `frozen`, they train too. With b1 = 0, AdamW's first moment after
/// one step is the gradient.
fn tuned(
    config: &str,
    rows: usize,
    context: usize,
    lora: Option<Lora>,
    frozen: bool,
) -> frugl_front::Module {
    let o = NewOptions {
        batch: rows,
        context,
        file: "qwen3_5.frugl".into(),
        sharded: false,
        lora,
        tune: Tune::Text,
    };
    let mut src = hf_program(config.as_bytes(), &o).unwrap();
    src = src.replace("AdamW(lr = 1e-3)", "AdamW(lr = 1e-3, b1 = 0.0)");
    if !frozen {
        src = src.replace("  freeze    ", "  // not frozen: ");
    }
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

/// Where the compiled models run.
fn device() -> Device {
    match std::env::var_os("FRUGL_CUDA_NVCC") {
        Some(v) if v == "1" => Device::Cuda,
        _ => Device::Cpu,
    }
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

/// A prompt read in chunks of 5 tokens, which the last ones do not fill, and
/// near the end of the context a token at a time, gives the logits of the
/// whole text, also after a part of it that the states hold.
#[test]
fn a_prompt_in_chunks_gives_the_logits_of_the_whole_text() {
    let dir = dir("qwen3-5-chunks");
    let (mut t, params) = model(&config(true), &dir);
    std::fs::remove_dir_all(&dir).unwrap();
    t.set_kv(&program(&config(true), 2, 12), 5, DType::F32)
        .unwrap();
    assert_eq!(t.kv.as_ref().unwrap().chunk, 5);
    let idx: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 64).collect();
    let batch = Batch {
        idx: idx.iter().chain(&idx).map(|&k| k as f64).collect(),
        tgt: vec![0.0; 24],
        mask: None,
        adv: None,
    };
    let start = RunOptions {
        from: Some(params.clone()),
        ..RunOptions::new(0, 0)
    };
    let env = t.start_env::<f64>(start).unwrap();
    let (_, want) = t.forward(&env, &batch).unwrap();
    let want = |n: usize| &want[(n - 1) * 64..n * 64];
    // How many tokens each call leaves the states with. The first call of
    // a row starts again from nothing.
    let reads: [&[usize]; 5] = [&[12], &[1], &[3, 4, 10], &[5, 12], &[2, 11, 12]];
    let check = |how: &str, m: &mut frugl_train::Logits, most: f64| {
        let mut worst = 0.0f64;
        for ends in reads {
            let mut from = 0;
            for &n in ends {
                let got = m.logits(Feed::Window(&idx[..n], from)).unwrap();
                worst = worst.max(largest_diff(got, want(n)));
                from = n;
            }
        }
        println!("{how}: largest difference of a logit: {worst:.2e}");
        assert!(worst < most, "{how}: {worst:e}");
    };
    t.with_env(&env, |m, _| {
        check("f64", m, 1e-10);
        Ok(())
    })
    .unwrap();
    if !tools::have_cc() {
        eprintln!("the compiled model is skipped, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let sampler = t
        .build_sampler(&opts, device(), Weights::F32, || {})
        .unwrap();
    t.with_sampler(&sampler, params, 0, |m, _| {
        check("compiled", m, 1e-3);
        Ok(())
    })
    .unwrap();
}

/// Feeds `tokens` to the compiled step graph one at a time and then the
/// tokens that greedy decoding adds, of which it returns `new`. `each` gets
/// the logits after each of `tokens`. Also returns the logits after `tokens`
/// when the prefill reads them in chunks and the greedy tokens after that.
fn steps(
    t: &Trainer,
    sampler: &Sampler,
    params: Vec<Saved>,
    tokens: &[u32],
    new: usize,
    mut each: impl FnMut(usize, &[f64]),
) -> (Vec<u32>, Vec<f64>, Vec<u32>) {
    let mut ids = tokens.to_vec();
    let (mut read, mut again) = (Vec::new(), tokens.to_vec());
    t.with_sampler(sampler, params, 0, |m, cache| {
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
        read = m.logits(Feed::Window(tokens, 0))?;
        let mut logits = read.clone();
        for p in tokens.len()..tokens.len() + new {
            again.push(top(logits));
            logits = m.logits(Feed::Window(&again, p))?;
        }
        Ok(())
    })
    .unwrap();
    let n = tokens.len();
    (ids.split_off(n), read, again.split_off(n))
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
        let c = t.build_native(&opts, device(), || {}).unwrap();
        check(
            "compiled",
            f64s(t.forward_c(&c, &env, &batch).unwrap().1),
            &want,
            1e-3,
        );
        let row: Vec<u32> = idx[..12].iter().map(|&x| x as u32).collect();
        let sampler = t
            .build_sampler(&opts, device(), Weights::F32, || {})
            .unwrap();
        let mut got = Vec::new();
        steps(&t, &sampler, params.clone(), &row, 0, |_, x| got.extend(x));
        check(
            "compiled, a token at a time",
            got,
            &want[..want.len() / 2],
            1e-3,
        );
        for (prompt, want) in lists(&golden, "prompts")
            .iter()
            .zip(lists(of_kind, "greedy"))
        {
            let (got, _, again) =
                steps(&t, &sampler, params.clone(), prompt, want.len(), |_, _| {});
            assert_eq!(got, want, "{kind}, after {prompt:?}");
            assert_eq!(again, want, "{kind}, in chunks, after {prompt:?}");
        }
    }
}

/// Several prompts in one run are read one after another, as the state of a
/// Gated DeltaNet takes one row. Each starts from an empty state, so it
/// gives the tokens it gives alone.
#[test]
fn prompts_are_sampled_one_after_another() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let want = lists(golden.get("tied").unwrap(), "greedy");
    let dir = dir("qwen3-5-prompts");
    let (t, params) = model(&config(true), &dir);
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(t.one_row());
    let prompts: Vec<TokenSampling> = (lists(&golden, "prompts").into_iter().zip(&want))
        .map(|(prompt, want)| TokenSampling {
            prompt,
            tokens: want.len(),
            temperature: 0.0,
            seed: 0,
            stops: Vec::new(),
        })
        .collect();
    assert!(prompts.len() > 1);
    // Twice, so that the first one also comes after another.
    let prompts = [prompts.clone(), prompts].concat();
    let want = [want.clone(), want].concat();
    let start = RunOptions {
        from: Some(params.clone()),
        ..RunOptions::new(0, 0)
    };
    let env = t.start_env::<f32>(start).unwrap();
    let mut got = Vec::new();
    let mut each = |done: Vec<Sampled>| {
        assert_eq!(done.len(), 1);
        got.extend(done.into_iter().map(|s| s.tokens));
        Ok(())
    };
    t.sample_tokens(&env, &prompts, 4, &mut each).unwrap();
    if tools::have_cc() {
        let opts = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let sampler = t.build_row_sampler(&opts, device(), Weights::F32, 4, || {});
        t.sample_tokens_from(&sampler.unwrap(), params, 0, &prompts, &mut each)
            .unwrap();
    }
    for got in got.chunks(want.len()) {
        assert_eq!(got, want);
    }
}

/// The names of the tensors of `param` of `m` as `qwen3_5_reference.py`
/// gives them, and the number of values of each. Those of the LoRA params
/// of the layer `x.weight` are `x.lora_a` and `x.lora_b`.
fn names(m: &frugl_front::Module, param: &str) -> (Vec<String>, usize) {
    let shape = |name: &str| {
        let p = m.graph.params.iter().find(|p| p.name == name);
        p.unwrap().ty.shape.clone()
    };
    let (base, part) = match param.split_once("_lora_") {
        Some((base, part)) => (format!("{base}_w"), Some(part)),
        None => (param.to_string(), None),
    };
    let all = &m.train.as_ref().unwrap().tensors;
    let (_, from) = all.iter().find(|(name, _)| *name == base).unwrap();
    let (mut names, _) = tensors(from, &shape(&base));
    if let Some(part) = part {
        for name in &mut names {
            *name = name.replace(".weight", &format!(".lora_{part}"));
        }
    }
    let values = shape(param).iter().product::<usize>() / names.len();
    (names, values)
}

/// What trains `m` on `batch`, with the frozen params in f32. Its data
/// files only have to exist.
fn trainer(m: &frugl_front::Module, data: &Path, batch: &Batch) -> Trainer {
    let vocab = m.graph.params[0].ty.shape[0];
    let tokens: Vec<u32> = (batch.idx.iter().chain(&batch.tgt))
        .map(|&k| k as u32)
        .collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&data.join(name), &tokens, vocab).unwrap();
    }
    let mut t = Trainer::with_weights(m, data, None, Weights::F32).unwrap();
    t.fit_for(None, device().target()).unwrap();
    t
}

/// `params` and the LoRA params of `m`, with the values of the formula.
fn with_lora(m: &frugl_front::Module, mut params: Vec<Saved>) -> Vec<Saved> {
    for p in &m.graph.params {
        if p.name.contains("_lora_") {
            let (names, n) = names(m, &p.name);
            let data = (names.iter())
                .flat_map(|name| (0..n).map(move |i| value(name, i)))
                .collect();
            params.push(Saved {
                name: p.name.clone(),
                shape: p.ty.shape.clone(),
                data: SavedData::F32(data),
            });
        }
    }
    params
}

/// The gradient of each tensor that trained in the one step of `states`,
/// the states of `t`, a program of [`tuned`], by the name of the tensor.
fn grads<F: Float>(
    m: &frugl_front::Module,
    t: &Trainer,
    states: &[Tensor<F>],
) -> HashMap<String, Vec<f64>> {
    let mut out = HashMap::new();
    for (p, s) in t.step.states.iter().zip(states) {
        // A param that holds all layers is split into one param for each.
        let Some(name) = p.name.strip_prefix("m.") else {
            continue;
        };
        let (param, layer) = match name.split_once('.') {
            Some((param, layer)) => (param, Some(layer.parse::<usize>().unwrap())),
            None => (name, None),
        };
        let (names, n) = names(m, param);
        let names = match layer {
            Some(l) => &names[l..=l],
            None => &names[..],
        };
        assert_eq!(s.data.len(), n * names.len(), "{name}");
        for (name, values) in names.iter().zip(s.data.chunks(n)) {
            out.insert(name.clone(), values.iter().map(|x| x.to_f64()).collect());
        }
    }
    out
}

fn norm(v: impl IntoIterator<Item = f64>) -> f64 {
    v.into_iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[test]
fn loss_and_gradients_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let idx = numbers(golden.get("idx").unwrap());
    let batch = Batch {
        tgt: (0..idx.len()).map(|i| ((i * 5 + 1) % 64) as f64).collect(),
        idx,
        mask: None,
        adv: None,
    };
    for (kind, tied) in [("tied", true), ("untied", false)] {
        let dir = dir(&format!("qwen3-5-grads-{kind}"));
        let (_, params) = model(&config(tied), &dir);
        let want = golden.get(kind).unwrap().get("lora").unwrap();
        let loss = want.get("loss").unwrap().as_f64().unwrap();
        let Some(Json::Obj(want)) = want.get("grads") else {
            panic!("no grads")
        };
        let lora = || Some(Lora::new(2, Lora::targets("all").unwrap()));
        for frozen in [false, true] {
            let m = tuned(&config(tied), 2, 12, lora(), frozen);
            let t = trainer(&m, &dir, &batch);
            let start = RunOptions {
                from: Some(with_lora(&m, params.clone())),
                batch: Some(&batch),
                ..RunOptions::new(1, 0)
            };
            let check = |how: &str, got_loss: f64, got: HashMap<String, Vec<f64>>, most: f64| {
                let mut worst = (0.0, "");
                let trained = |name: &str| !frozen || name.contains(".lora_");
                let of_kind = want.iter().filter(|(name, _)| trained(name));
                assert_eq!(got.len(), of_kind.clone().count());
                for (name, g) in of_kind {
                    let (g, x) = (numbers(g), &got[name.as_str()]);
                    let some = (0..8).map(|i| x[i * x.len() / 8]);
                    let some = std::iter::once(norm(x.iter().copied())).chain(some);
                    let diff = largest_diff(some, &g) / g[0];
                    if diff > worst.0 {
                        worst = (diff, name);
                    }
                }
                println!(
                    "{kind}, frozen {frozen}, {how}: loss off by {:.1e}, gradients of {} tensors by up to {:.1e} of the norm, {}",
                    (got_loss - loss).abs(),
                    got.len(),
                    worst.0,
                    worst.1
                );
                assert!((got_loss - loss).abs() < most && worst.0 < most);
            };
            let run = t.run::<f64>(start.clone(), |_| {}).unwrap();
            // transformers computes RoPE and the softmax in f32 even then.
            check("f64", run.losses[0], grads(&m, &t, &run.env.states), 1e-4);
            // Each LM head and each set of trained params compiles once.
            if tied == frozen {
                continue;
            }
            if !tools::have_cc() {
                eprintln!("the compiled step is skipped, no `cc` found");
                continue;
            }
            let opts = COptions {
                portable_gemm: true,
                ..COptions::default()
            };
            let run = t
                .run_c(
                    &t.build_native(&opts, device(), || {}).unwrap(),
                    start,
                    |_| {},
                )
                .unwrap();
            check(
                "compiled",
                run.losses[0],
                grads(&m, &t, &run.env.states),
                1e-2,
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// The LoRA layers of a block that read the same value share their GEMMs
/// on an NVIDIA GPU: those of the query, key and value layers of a block
/// with full attention and those of the gate and up layers of every block.
/// Each such group of layers copies its first matrices below each other and
/// has one GEMM where it had one for each layer: for the products with those
/// matrices, for their gradients and for the parts of the gradient of the
/// value, if it has one. The gradients stay those of the C step. The params
/// lie where they did, so a checkpoint and a safetensors file of them have
/// the bytes of the C step's before a step and the same tensors after one.
#[test]
fn cuda_joins_the_lora_products_of_layers_that_share_an_input() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let idx = numbers(golden.get("idx").unwrap());
    let batch = Batch {
        tgt: (0..idx.len()).map(|i| ((i * 5 + 1) % 64) as f64).collect(),
        idx,
        mask: None,
        adv: None,
    };
    let dir = dir("qwen3-5-join");
    let (_, params) = model(&config(true), &dir);
    let lora = Some(Lora::new(2, Lora::targets("all").unwrap()));
    let m = tuned(&config(true), 2, 12, lora, true);
    // Writes the data files.
    trainer(&m, &dir, &batch);
    let fitted = |target: Target| {
        let mut t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
        t.fit_for(None, target).unwrap();
        t
    };
    let (c, t) = (fitted(Target::Cpu), fitted(Target::Cuda));

    // The GEMMs of the step and those that each join saves.
    let gemms = |target: Target| {
        let p = frugl_sched::schedule_for(&t.step, target).unwrap();
        let name = |b: frugl_sched::BufferId| p.buffer(b).name.as_str();
        let gemms: Vec<&frugl_sched::Gemm> = (p.kernels.iter())
            .filter_map(|k| match &k.body {
                frugl_sched::KernelBody::Gemm(g) => Some(g),
                frugl_sched::KernelBody::Loop(_) | frugl_sched::KernelBody::Attention(_) => None,
            })
            .collect();
        let joins = p.buffers.iter().filter(|b| b.name.ends_with(".down"));
        let saved: Vec<usize> = (0..joins.count())
            .map(|j| {
                let of = |part: &str| format!("join{j}.{part}");
                let copies = (p.kernels.iter()).filter(|k| name(k.writes()[0]) == of("matrices"));
                let n: usize = copies
                    .map(|k| match &k.body {
                        frugl_sched::KernelBody::Loop(l) => l.passes[0].stores.len(),
                        _ => panic!("only a loop writes matrices"),
                    })
                    .sum();
                let grads = gemms.iter().filter(|g| name(g.c.buf) == of("grads"));
                let input = (gemms.iter())
                    .any(|g| name(g.a.buf) == of("grads") && name(g.b.buf) == of("matrices"));
                assert_eq!(grads.count(), n, "join {j}");
                (n - 1) * (2 + input as usize)
            })
            .collect();
        // An attention kernel does the 2 matmuls of the forward or the 4 of
        // the gradients.
        let attention: usize = (p.kernels.iter())
            .map(|k| match &k.body {
                frugl_sched::KernelBody::Attention(a) => 2 + 2 * a.grad.is_some() as usize,
                _ => 0,
            })
            .sum();
        (gemms.len() + attention, saved)
    };
    let (plain, none) = gemms(Target::Gpu);
    let (fewer, saved) = gemms(Target::Cuda);
    assert!(none.is_empty());
    // 6 blocks, 2 of them with full attention: two layers are joined in
    // each block and three more in those two.
    assert!(saved.len() >= 8, "{saved:?}");
    assert!(saved.contains(&3) && saved.contains(&6), "{saved:?}");
    assert_eq!(plain - fewer, saved.iter().sum::<usize>());

    if !tools::have_cc() {
        eprintln!("the compiled steps are skipped, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let cuda = match std::env::var_os("FRUGL_CUDA_NVCC") {
        Some(v) if v == "1" => Device::Cuda,
        _ => Device::CudaEmulated,
    };
    let start = |steps: u64| RunOptions {
        from: Some(with_lora(&m, params.clone())),
        batch: Some(&batch),
        ..RunOptions::new(steps, 0)
    };
    let (on_c, on_cuda) = (
        c.build_c(&opts).unwrap(),
        t.build_native(&opts, cuda, || {}).unwrap(),
    );
    let files = |t: &Trainer, env: Env<f32>, steps: u64, name: &str| {
        let ck = t.checkpoint(env, steps).unwrap();
        let tensors: Vec<(String, Vec<usize>)> = (ck.params.iter().chain(&ck.states))
            .map(|s| (s.name.clone(), s.shape.clone()))
            .collect();
        let paths = [format!("{name}.ck"), format!("{name}.safetensors")].map(|f| dir.join(f));
        ck.write(&paths[0]).unwrap();
        t.write_safetensors(&ck.params, &paths[1], false).unwrap();
        (tensors, paths.map(|p| std::fs::read(p).unwrap()))
    };
    // The params that a step's memory was loaded with are saved unchanged.
    let before = |t: &Trainer, step, name: &str| {
        files(t, t.run_c(step, start(0), |_| {}).unwrap().env, 0, name)
    };
    assert!(before(&c, &on_c, "c0") == before(&t, &on_cuda, "cuda0"));

    let (want, got) = (
        c.run_c(&on_c, start(1), |_| {}).unwrap(),
        t.run_c(&on_cuda, start(1), |_| {}).unwrap(),
    );
    assert!((got.losses[0] - want.losses[0]).abs() < 1e-5 * want.losses[0].abs());
    let (want_grads, got_grads) = (
        grads(&m, &c, &want.env.states),
        grads(&m, &t, &got.env.states),
    );
    assert_eq!(want_grads.len(), got_grads.len());
    let mut worst = 0f64;
    for (name, w) in &want_grads {
        let diff = largest_diff(got_grads[name].iter().copied(), w) / norm(w.iter().copied());
        assert!(diff < 1e-4, "{name}: off by {diff:.1e} of the norm");
        worst = worst.max(diff);
    }
    println!(
        "{} joins save {} of {plain} GEMMs, gradients of {} tensors within {worst:.1e} of the norm of C's",
        saved.len(),
        saved.iter().sum::<usize>(),
        want_grads.len()
    );
    // The same tensors in files of the same sizes, with the same header
    // in the safetensors file.
    let (want, got) = (files(&c, want.env, 1, "c1"), files(&t, got.env, 1, "cuda1"));
    assert_eq!(want.0, got.0);
    let header = |f: &[u8]| {
        let n = u64::from_le_bytes(f[..8].try_into().unwrap()) as usize;
        f[..8 + n].to_vec()
    };
    for (w, g) in want.1.iter().zip(&got.1) {
        assert_eq!(w.len(), g.len());
    }
    assert!(header(&want.1[1]) == header(&got.1[1]));
    std::fs::remove_dir_all(&dir).unwrap();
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

        // The whole text in one pass. The step that is built with the forward
        // model trains a LoRA update, which is 0 at first, so that it needs no
        // memory for training the model's own params.
        let batch = Batch {
            idx: tokens.iter().map(|&k| k as f64).collect(),
            tgt: vec![0.0; n],
            mask: None,
            adv: None,
        };
        let lora = Some(Lora::new(1, Lora::targets("q").unwrap()));
        let data = self::dir("qwen3-5-forward");
        let t = trainer(&tuned(&config, 1, n, lora, true), &data, &batch);
        std::fs::remove_dir_all(&data).unwrap();
        let weights = dir.join("model.safetensors.index.json");
        let params = &*params.get_or_insert_with(|| t.load_from(&weights).unwrap());
        let start = RunOptions {
            from: Some(params.clone()),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(start).unwrap();
        let c = t.build_native(&opts, device(), || {}).unwrap();
        let (_, full) = t.forward_c(&c, &env, &batch).unwrap();
        drop((c, env));
        let row = |p: usize| full[p * v..][..v].iter().map(|&x| x as f64);
        let whole = largest_diff(at.iter().flat_map(|&p| row(p as usize)), &want);
        let largest = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));

        // A token at a time, and then the tokens that greedy decoding adds.
        let m = program(&config, 1, n + greedy.len());
        let mut t = Trainer::for_model(&m, &dir, None).unwrap();
        t.set_kv(&m, 256, DType::F32).unwrap();
        let (mut stepped, mut same_top) = (0.0f64, 0);
        let sampler = t
            .build_sampler(&opts, device(), Weights::F32, || {})
            .unwrap();
        let (new, read, again) = steps(
            &t,
            &sampler,
            params.clone(),
            &tokens,
            greedy.len(),
            |p, x| {
                let full: Vec<f64> = row(p).collect();
                same_top += usize::from(top(full.iter().copied()) == top(x.iter().copied()));
                stepped = stepped.max(largest_diff(x.iter().copied(), &full));
            },
        );
        let last: Vec<f64> = row(n - 1).collect();
        let chunked = largest_diff(read, &last);
        println!(
            "{name:?}: {n} tokens, largest logit {largest:.2}\n  \
             whole text against transformers at {} positions: {whole:.3e}\n  \
             a token at a time against the whole text at {n} positions: {stepped:.3e}, \
             the same top token at {same_top}\n  \
             in chunks of up to 256 tokens, after the last one: {chunked:.3e}\n  greedy: {:?}",
            at.len(),
            tk.decode(&new),
        );
        if new != greedy {
            failed.push(format!(
                "{name:?}: greedy differs: {:?}",
                tk.decode(&greedy)
            ));
        }
        if again != new {
            failed.push(format!("{name:?}: the tokens after chunks differ"));
        }
        if whole > 1e-2 || stepped > 1e-2 || chunked > 1e-2 {
            failed.push(format!("{name:?}: the logits differ"));
        }
    }
    assert!(r.0.is_empty());
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The loss and the gradients of LoRA updates of rank 16 on a model of the
/// Hub, against those of `grads.bin`, as a share of the norm of each.
#[test]
#[ignore = "needs a Qwen 3.5 model's files, see the module docs"]
fn gradients_of_a_model_of_the_hub_match_transformers() {
    let dir = std::env::var_os("FRUGL_QWEN3_5_DIR").map(PathBuf::from);
    let dir = dir.expect("set FRUGL_QWEN3_5_DIR to a directory with a model and grads.bin");
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let file = std::fs::read(dir.join("grads.bin")).unwrap();
    let mut r = Bytes(&file);
    let tokens: Vec<f64> = r.u32s().iter().map(|&k| k as f64).collect();
    let n = tokens.len() - 1;
    let batch = Batch {
        idx: tokens[..n].to_vec(),
        tgt: tokens[1..].to_vec(),
        mask: None,
        adv: None,
    };
    let loss = f64::from_le_bytes(r.take(8).try_into().unwrap());

    let lora = Some(Lora::new(16, Lora::targets("all").unwrap()));
    let m = tuned(&config, 1, n, lora, true);
    let data = self::dir("qwen3-5-real");
    let t = trainer(&m, &data, &batch);
    std::fs::remove_dir_all(&data).unwrap();
    let params = t.load_from(&dir.join("model.safetensors.index.json"));
    let start = RunOptions {
        from: Some(with_lora(&m, params.unwrap())),
        batch: Some(&batch),
        ..RunOptions::new(1, 0)
    };
    let opts = COptions {
        portable_gemm: false,
        cache: default_cache(),
        ..COptions::default()
    };
    let run = t
        .run_c(
            &t.build_native(&opts, device(), || {}).unwrap(),
            start,
            |_| {},
        )
        .unwrap();
    let got = grads(&m, &t, &run.env.states);
    let off = (run.losses[0] - loss).abs();
    println!("loss {:.6}, {off:.1e} from transformers", run.losses[0]);

    let count = r.u32() as usize;
    assert_eq!(got.len(), count);
    let mut shares = Vec::new();
    for _ in 0..count {
        let name = r.str();
        let len = 4 * r.u32() as usize;
        let want = (r.take(len).chunks(4)).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let want: Vec<f64> = want.map(f64::from).collect();
        let diff = norm(want.iter().zip(&got[name]).map(|(x, y)| x - y));
        shares.push((diff / norm(want.iter().copied()), norm(want), name));
    }
    assert!(r.0.is_empty());
    shares.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("{count} gradients, the furthest from transformers by share of the norm:");
    for (share, norm, name) in &shares[..5] {
        println!("  {share:.2e} of {norm:.2e}, {name}");
    }
    assert!(off < 1e-4 && shares[0].0 < 1e-2);
}
