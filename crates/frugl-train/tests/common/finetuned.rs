//! What the checks of fine-tuning against transformers, PEFT and TRL share:
//! the weights that a program of `frugl new` starts from and the trained ones
//! under the names of the reference.

use super::common::{numbers, tensors, value};
use frugl_interp::{Env, Float};
use frugl_train::Saved;
use frugl_train::json::Json;

/// The tensors of the param `name` in the reference, one for each layer if
/// it has layers. PEFT names those of a LoRA param after the weight that it
/// updates.
fn names(m: &frugl_front::Module, name: &str) -> Vec<String> {
    let shape = |p: &str| {
        &m.graph
            .params
            .iter()
            .find(|q| q.name == p)
            .unwrap()
            .ty
            .shape
    };
    let of = |p: &str| {
        let from = &m.train.as_ref().unwrap().tensors;
        let (_, from) = from.iter().find(|t| t.0 == p).unwrap();
        tensors(from, shape(p)).0
    };
    match name.split_once("_lora_") {
        None => of(name),
        Some((layer, factor)) => {
            let to = format!(".lora_{}.default.weight", factor.to_uppercase());
            let weights = of(&format!("{layer}_w"));
            (weights.iter())
                .map(|w| w.replace(".weight", &to))
                .collect()
        }
    }
}

/// The weights that the reference starts from.
pub fn start(m: &frugl_front::Module) -> Vec<Saved> {
    let weights = m.graph.params.iter().map(|p| {
        let names = names(m, &p.name);
        let n = p.ty.elems() / names.len();
        let data = (names.iter())
            .flat_map(|name| (0..n).map(move |i| (name, i)))
            .map(|(name, i)| match name {
                n if n.contains(".lora_B.") => 0.0,
                n if n.contains(".lora_A.") => value(n, i),
                n => (value(n, i) * 128.0).round_ties_even() / 128.0,
            });
        Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: data.collect(),
        }
    });
    weights.collect()
}

/// The largest difference between two lists.
pub fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// The largest difference of the trained weights from `want`, which has four
/// values of each tensor that the reference trains.
pub fn weights_off<F: Float>(m: &frugl_front::Module, env: &Env<F>, want: &Json) -> f64 {
    let Json::Obj(want) = want else {
        panic!("no weights")
    };
    let (mut off, mut seen) = (0.0f64, 0);
    // The params of the program come first and hold all layers.
    for (p, v) in m.graph.params.iter().zip(&env.params) {
        let names = names(m, &p.name);
        let v = v.as_ref().unwrap().to_f64();
        for (name, v) in names.iter().zip(v.chunks(v.len() / names.len())) {
            let Some((_, want)) = want.iter().find(|w| w.0 == *name) else {
                assert!(!name.contains(".lora_"), "{name} is not in the reference");
                continue;
            };
            let k = v.len();
            let got = [0, k / 3, k / 2, k - 1].map(|i| v[i]);
            off = off.max(worst(&got, &numbers(want)));
            seen += 1;
        }
    }
    assert_eq!(seen, want.len());
    off
}
