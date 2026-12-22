//! What the checks against small models of transformers share: weights from
//! a formula, so that no weights file is kept, and a check of gradients.

use frugl_interp::Env;
use frugl_train::json::Json;
use frugl_train::{Batch, Trainer};

/// Value `i` of the tensor `name`, as `value` of `qwen3_moe_reference.py`
/// computes it.
pub fn value(name: &str, i: usize) -> f32 {
    let (base, amp) = match name {
        n if n.contains("norm") || n.contains("scalar") => (1.0, 0.25),
        n if n.contains("embed_tokens") => (0.0, 1.0),
        n if n.ends_with("mlp.gate.weight") => (0.0, 0.5),
        n if n.contains("lora") => (0.0, 0.02),
        _ => (0.0, 0.3),
    };
    let h = (name.bytes()).fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619));
    let mut x = h.wrapping_add((i as u32).wrapping_mul(2654435761));
    x ^= x >> 15;
    x = x.wrapping_mul(2246822519);
    x ^= x >> 13;
    (base + ((x >> 8) as f64 / (1u64 << 24) as f64 - 0.5) * 2.0 * amp) as f32
}

/// The names of the tensors that `from` stands for in a param of `shape`,
/// and the shape of each.
pub fn tensors(from: &str, shape: &[usize]) -> (Vec<String>, Vec<usize>) {
    frugl_front::tensor_names(from, shape).unwrap()
}

/// The numbers of the JSON array `j`.
pub fn numbers(j: &Json) -> Vec<f64> {
    let Json::Arr(a) = j else {
        panic!("not an array")
    };
    a.iter().map(|x| x.as_f64().unwrap()).collect()
}

/// Checks `grad`, the gradient of the loss of `t` on `batch` at `env` for the
/// param `name`, against central differences in f64 with a step of `eps`, and
/// returns the largest difference. A step moves every entry of the param at
/// once, up or down by a sign of its own, so two forward passes check them
/// all. Two such steps, and one for each of 4 single entries, which are
/// compared more closely, take fewer passes than one step for each entry.
#[allow(dead_code)] // Not every model here has its gradients checked.
pub fn check_gradient(
    t: &Trainer,
    batch: &Batch,
    env: &Env<f64>,
    name: &str,
    grad: &[f64],
    eps: f64,
) -> f64 {
    let g = &t.step;
    let base = env.get(g, g.lookup(name).unwrap()).unwrap();
    let n = base.data.len();
    assert_eq!(grad.len(), n, "{name}");
    let mut probe = env.clone();
    let mut check = |what: &str, step: &dyn Fn(usize) -> f64| {
        let mut loss = |eps: f64| {
            let mut x = base.clone();
            for (i, x) in x.data.iter_mut().enumerate() {
                *x += eps * step(i);
            }
            probe.set(g, name, x).unwrap();
            t.forward(&probe, batch).unwrap().0
        };
        let numeric = (loss(eps) - loss(-eps)) / (2.0 * eps);
        let want: f64 = (0..n).map(|i| grad[i] * step(i)).sum();
        let err = (want - numeric).abs();
        let most = 1e-6 * want.abs().max(numeric.abs()) + 1e-8;
        assert!(err <= most, "{name}, {what}: {want} against {numeric}");
        err
    };
    let mut worst = 0.0f64;
    for k in 0..2 {
        // Steps of length 1, as those of a single entry are.
        let (signs, size) = (format!("{name} {k}"), 1.0 / (n as f64).sqrt());
        let step = |i| size * f64::from(value(&signs, i)).signum();
        worst = worst.max(check(&format!("all entries, signs {k}"), &step));
    }
    for k in 0..n.min(4) {
        let c = k * n / n.min(4);
        let step = |i| f64::from(u8::from(i == c));
        worst = worst.max(check(&format!("entry {c}"), &step));
    }
    worst
}
