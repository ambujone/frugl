//! What the checks of a small Gemma 4 and a small Qwen 3.5 against
//! transformers share.

use super::common::{numbers, tensors, value};
use super::tools::largest;
use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_train::json::Json;
use frugl_train::{Batch, RunOptions, Saved, SavedData, Trainer};
use std::collections::HashMap;
use std::path::PathBuf;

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

/// The index of the largest of `logits`.
pub fn top(logits: impl IntoIterator<Item = f64>) -> u32 {
    let first = (0, f64::NEG_INFINITY);
    (logits.into_iter().enumerate())
        .fold(first, |a, (i, x)| if x > a.1 { (i, x) } else { a })
        .0 as u32
}
