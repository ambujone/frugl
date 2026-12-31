//! What the checks of a small Gemma 4 and a small Qwen 3.5 against
//! transformers share.

use super::common::{numbers, tensors, value};
use super::tools::{have_cc, largest};
use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_ir::DType;
use frugl_train::json::Json;
use frugl_train::{
    Batch, COptions, Device, Feed, Logits, RunOptions, Sampled, Saved, SavedData, TokenSampling,
    Trainer, Weights,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub fn dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The graph that reads one token at a time and keeps the KV cache, or the
/// matrices of the Gated DeltaNets and the last tokens of their
/// convolutions, gives the logits of the forward graph, bit for bit.
pub fn steps_give_the_forward_logits<F: Float>(t: &Trainer, params: &[Saved]) {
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

/// A prompt read in chunks of 5 tokens, which the last ones do not fill, and
/// near the end of the context a token at a time, gives the logits of the
/// whole text of 12 tokens, also after a part of it that the states hold.
/// With the portable GEMM a token at a time gives them bit for bit, in the
/// interpreter and in the compiled model on `device`. A GPU rounds `exp` and
/// others in its own way, so there they are only close.
pub fn chunks_give_the_forward_logits(
    m: &frugl_front::Module,
    t: &mut Trainer,
    params: Vec<Saved>,
    device: Device,
) {
    t.set_kv(m, 5, DType::F32).unwrap();
    assert_eq!(t.kv.as_ref().unwrap().chunk, 5);
    let idx: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 64).collect();
    let batch = Batch {
        idx: idx.iter().chain(&idx).map(|&k| k as f64).collect(),
        tgt: vec![0.0; 24],
        mask: None,
        adv: None,
    };
    let start = || RunOptions {
        from: Some(params.clone()),
        ..RunOptions::new(0, 0)
    };
    let env = t.start_env::<f64>(start()).unwrap();
    let want = t.forward(&env, &batch).unwrap().1;
    // How many tokens each call leaves the states with. The first call of
    // a row starts again from nothing.
    let reads: [&[usize]; 5] = [&[12], &[1], &[3, 4, 10], &[5, 12], &[2, 11, 12]];
    let check = |how: &str, m: &mut Logits, most: f64| {
        let mut worst = 0.0f64;
        for ends in reads {
            let mut from = 0;
            for &n in ends {
                let got = m.logits(Feed::Window(&idx[..n], from)).unwrap();
                worst = worst.max(largest_diff(got, &want[(n - 1) * 64..n * 64]));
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
    if !have_cc() {
        eprintln!("the compiled model is skipped, no `cc` found");
        return;
    }
    let env = t.start_env::<f32>(start()).unwrap();
    let f32s = t.forward(&env, &batch).unwrap().1;
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let sampler = t.build_sampler(&opts, device, Weights::F32, || {}).unwrap();
    t.with_sampler(&sampler, params, 0, |m, _| {
        check("compiled", m, 1e-3);
        for p in 0..12 {
            let got = m.logits(Feed::Next(idx[p], p)).unwrap();
            let want = f32s[p * 64..][..64].iter().map(|&x| f64::from(x));
            let most = if device == Device::Cuda { 1e-3 } else { 0.0 };
            let diff = largest_diff(want, &got);
            assert!(diff <= most, "compiled, token {p}: {diff:e}");
        }
        Ok(())
    })
    .unwrap();
}

/// A recurrent model samples one prompt after another, as a GRPO run asks
/// for them, and gives each the tokens `want`: in the interpreter, in the
/// compiled model and in the arena of a training step.
pub fn prompts_give(
    t: &Trainer,
    params: Vec<Saved>,
    prompts: &[Vec<u32>],
    want: &[Vec<u32>],
    device: Device,
) {
    assert!(t.one_row());
    let prompts: Vec<TokenSampling> = (prompts.iter().zip(want))
        .map(|(prompt, want)| TokenSampling {
            prompt: prompt.clone(),
            tokens: want.len(),
            temperature: 0.0,
            seed: 0,
            stops: Vec::new(),
            logprob: false,
        })
        .collect();
    assert!(prompts.len() > 1);
    // Twice, so that the first one also comes after another.
    let prompts = [prompts.clone(), prompts].concat();
    let want = [want, want].concat();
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
    if have_cc() {
        let opts = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let sampler = t.build_row_sampler(&opts, device, Weights::F32, 4, usize::MAX, || {});
        t.sample_tokens_from(&sampler.unwrap(), params, 0, &prompts, &mut each)
            .unwrap();
        // As a GRPO run does, in the arena of the training step.
        let c = t.build_with_rows(&opts, device, 4, || {}).unwrap();
        t.sample_tokens_c(&c, &env, &prompts, &mut each).unwrap();
    }
    for got in got.chunks(want.len()) {
        assert_eq!(got, want);
    }
}

/// The largest difference of two lists of numbers.
pub fn largest_diff(a: impl IntoIterator<Item = f64>, b: &[f64]) -> f64 {
    let a: Vec<f64> = a.into_iter().collect();
    assert_eq!(a.len(), b.len());
    largest((a.iter().zip(b)).map(|(x, y)| (x - y).abs()))
}

/// The names of the tensors of `param` of `m` as the reference
/// script gives them, and the number of values of each. Those of the LoRA
/// params of the layer `x.weight` are `x.lora_a` and `x.lora_b`.
pub fn names(m: &frugl_front::Module, param: &str) -> (Vec<String>, usize) {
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

/// `params` and the LoRA params of `m`, with the values of the formula.
pub fn with_lora(m: &frugl_front::Module, mut params: Vec<Saved>) -> Vec<Saved> {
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
/// the states of `t`, a program of `tuned`, by the name of the tensor.
pub fn grads<F: Float>(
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
            // One tensor, or one for each expert.
            Some(l) => names.chunks(s.data.len() / n).nth(l).unwrap(),
            None => &names[..],
        };
        assert_eq!(s.data.len(), n * names.len(), "{name}");
        for (name, values) in names.iter().zip(s.data.chunks(n)) {
            out.insert(name.clone(), values.iter().map(|x| x.to_f64()).collect());
        }
    }
    out
}

pub fn norm(v: impl IntoIterator<Item = f64>) -> f64 {
    v.into_iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The lists of tokens in the field `name` of `j`.
pub fn lists(j: &Json, name: &str) -> Vec<Vec<u32>> {
    let Some(Json::Arr(lists)) = j.get(name) else {
        panic!("no {name}")
    };
    let tokens = |j| numbers(j).iter().map(|&x| x as u32).collect();
    lists.iter().map(tokens).collect()
}

/// Reads little-endian values off the front of a byte slice.
pub struct Bytes<'a>(pub &'a [u8]);

impl<'a> Bytes<'a> {
    pub fn take(&mut self, n: usize) -> &'a [u8] {
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        head
    }

    pub fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    pub fn u32s(&mut self) -> Vec<u32> {
        let n = self.u32();
        (0..n).map(|_| self.u32()).collect()
    }

    pub fn str(&mut self) -> &'a str {
        let n = self.u32() as usize;
        std::str::from_utf8(self.take(n)).unwrap()
    }
}

/// The index of the largest of `logits`, none of which may be NaN.
pub fn top(logits: impl IntoIterator<Item = f64>) -> u32 {
    let first = (0, f64::NEG_INFINITY);
    (logits.into_iter().enumerate())
        .inspect(|(i, x)| assert!(!x.is_nan(), "logit {i} is NaN"))
        .fold(first, |a, (i, x)| if x > a.1 { (i, x) } else { a })
        .0 as u32
}

/// Options that start from `params`.
pub fn from(params: &[Saved]) -> RunOptions<'static> {
    RunOptions {
        from: Some(params.to_vec()),
        ..RunOptions::new(0, 0)
    }
}

/// The GEMM that gives the bits of the interpreter.
pub fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

pub fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x.into()).collect()
}

/// The logits of the batch from a model with a cache: of each token fed
/// alone and of the last one after a prompt read in chunks, whole and after
/// a part of it.
pub fn by_token(m: &mut Logits, rows: &[Vec<u32>]) -> Result<[Vec<f64>; 2], String> {
    let (mut each, mut last) = (Vec::new(), Vec::new());
    for row in rows {
        each.extend(m.logits(Feed::Window(&row[..1], 0))?);
        for (p, &token) in row.iter().enumerate().skip(1) {
            each.extend(m.logits(Feed::Next(token, p))?);
        }
        last.extend(m.logits(Feed::Window(row, 0))?);
        m.logits(Feed::Window(&row[..6], 0))?;
        last.extend(m.logits(Feed::Window(row, 6))?);
    }
    Ok([each, last])
}

fn greedy(m: &mut Logits, prompt: &[u32], new: usize) -> Result<Vec<u32>, String> {
    let mut ids = prompt.to_vec();
    let mut row = m.logits(Feed::Window(&ids, 0))?;
    while ids.len() < prompt.len() + new {
        ids.push(top(row));
        row = m.logits(Feed::Next(ids[ids.len() - 1], ids.len() - 1))?;
    }
    Ok(ids.split_off(prompt.len()))
}

/// The model `t`, which has a cache, gives the logits and the greedy tokens
/// that `golden` has from transformers: whole, token by token and in chunks,
/// in the interpreter and compiled, whose bits are the same.
pub fn logits_match(t: &Trainer, params: Vec<Saved>, batch: &Batch, golden: &Json) {
    let cols = t.shape[1];
    let want = numbers(golden.get("logits").unwrap());
    let rows: Vec<Vec<u32>> = (batch.idx.chunks(cols))
        .map(|row| row.iter().map(|&k| k as u32).collect())
        .collect();
    let check = |how: &str, got: &[f64], want: &[f64], most: f64| {
        let diff = largest_diff(got.iter().copied(), want);
        println!("{how}: largest difference of a logit: {diff:.2e}");
        assert!(diff < most, "{how}: {diff:e}");
    };
    // The last logits of each row, twice.
    let ends = |all: &[f64]| -> Vec<f64> {
        let row = all.len() / rows.len();
        let last = row - row / cols;
        (all.chunks(row))
            .flat_map(|r| [&r[last..]; 2].concat())
            .collect()
    };
    let greedy = |how: &str, m: &mut Logits| -> Result<(), String> {
        let prompts = lists(golden, "prompts").into_iter();
        for (prompt, want) in prompts.zip(lists(golden, "greedy")) {
            assert_eq!(self::greedy(m, &prompt, want.len())?, want, "{how}");
        }
        Ok(())
    };

    let exact = t.start_env::<f64>(from(&params)).unwrap();
    check("f64", &t.forward(&exact, batch).unwrap().1, &want, 1e-5);
    let env = t.start_env::<f32>(from(&params)).unwrap();
    let (loss, all) = t.forward(&env, batch).unwrap();
    let all = f64s(&all);
    check("f32", &all, &want, 3e-5);
    let steps = t
        .with_env(&env, |m, cache| {
            assert!(cache);
            greedy("interpreter", m)?;
            by_token(m, &rows)
        })
        .unwrap();
    assert_eq!(steps[0], all, "token by token");
    check("in chunks", &steps[1], &ends(&all), 1e-5);

    if have_cc() {
        let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
        let (c_loss, c_all) = t.forward_c(&c, &env, batch).unwrap();
        assert_eq!(
            (c_loss as f32, f64s(&c_all)),
            (loss as f32, all),
            "compiled"
        );
        let sampler = t
            .build_sampler(&portable(), Device::Cpu, Weights::F32, || {})
            .unwrap();
        let compiled = t.with_sampler(&sampler, params, 0, |m, _| {
            greedy("compiled", m)?;
            by_token(m, &rows)
        });
        assert_eq!(compiled.unwrap(), steps, "compiled, with a cache");
    }
}

/// One step of `m` from `params` on `batch` gives the loss and the
/// gradients that `golden` has from transformers under `lora`, in f64 and
/// compiled, whose bits are those of the interpreter. `m` trains with
/// b1 = 0, so that AdamW's first moment is the gradient. If it is not
/// `frozen` the model's own params train too. Params whose name ends with
/// `picks` only pick experts and have a gradient of 0. `dir` holds the data.
pub fn step_matches(
    m: &frugl_front::Module,
    frozen: bool,
    dir: &Path,
    params: &[Saved],
    batch: &Batch,
    golden: &Json,
    picks: Option<&str>,
) {
    let want = golden.get("lora").unwrap();
    let loss = want.get("loss").unwrap().as_f64().unwrap();
    let Some(Json::Obj(want)) = want.get("grads") else {
        panic!("no grads")
    };
    let tokens: Vec<u32> = batch.idx.iter().map(|&k| k as u32).collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &tokens, 64).unwrap();
    }
    let mut t = Trainer::with_weights(m, dir, None, Weights::F32).unwrap();
    t.fit(None).unwrap();
    let start = RunOptions {
        batch: Some(batch),
        steps: 1,
        ..from(&with_lora(m, params.to_vec()))
    };
    let check = |how: &str, got_loss: f64, mut got: HashMap<String, Vec<f64>>, most: f64| {
        got.retain(|name, g| {
            let pick = picks.is_some_and(|p| name.ends_with(p));
            assert!(!pick || g.iter().all(|&x| x == 0.0), "{name}");
            !pick
        });
        let mut worst = (0.0, "");
        let trained = |name: &str| !frozen || name.contains(".lora_");
        let of_kind = want.iter().filter(|(name, _)| trained(name));
        assert_eq!(got.len(), of_kind.clone().count());
        for (name, g) in of_kind {
            // The norm, then values that lie evenly apart.
            let (g, x) = (numbers(g), &got[name.as_str()]);
            let n = g.len() - 1;
            let some = (0..n).map(|i| x[i * x.len() / n]);
            let some = std::iter::once(norm(x.iter().copied())).chain(some);
            let diff = largest_diff(some, &g) / g[0];
            if diff > worst.0 {
                worst = (diff, name);
            }
        }
        println!(
            "frozen {frozen}, {how}: loss off by {:.1e}, gradients of {} tensors by up to {:.1e} of the norm, {}",
            (got_loss - loss).abs(),
            got.len(),
            worst.0,
            worst.1
        );
        assert!((got_loss - loss).abs() < most && worst.0 < most);
    };
    let run = t.run::<f64>(start.clone(), |_| {}).unwrap();
    check("f64", run.losses[0], grads(m, &t, &run.env.states), 1e-4);
    if frozen && have_cc() {
        let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
        let run = t.run_c(&c, start.clone(), |_| {}).unwrap();
        let same = t.run::<f32>(start, |_| {}).unwrap();
        assert_eq!(run.losses[0] as f32, same.losses[0] as f32);
        // The moments and the trained params.
        assert!(!run.env.states.is_empty());
        for (c, i) in run.env.states.iter().zip(&same.env.states) {
            assert_eq!(c.data, i.data);
        }
        let trained = run.env.params.iter().zip(&same.env.params);
        for (c, i) in trained.filter_map(|(c, i)| Some((c.as_ref()?, i.as_ref()?))) {
            assert_eq!(c.data, i.data);
        }
        let got = grads(m, &t, &run.env.states);
        check("compiled", run.losses[0], got, 1e-2);
    }
}
