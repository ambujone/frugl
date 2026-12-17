//! What the checks against small models of transformers share: weights from
//! a formula, so that no weights file is kept.

use frugl_train::json::Json;

/// Value `i` of the tensor `name`, as `value` of `qwen3_moe_reference.py`
/// computes it.
pub fn value(name: &str, i: usize) -> f32 {
    let (base, amp) = match name {
        n if n.contains("norm") => (1.0, 0.25),
        n if n.contains("embed_tokens") => (0.0, 1.0),
        n if n.ends_with("mlp.gate.weight") => (0.0, 0.5),
        _ => (0.0, 0.3),
    };
    let h = (name.bytes()).fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619));
    let mut x = h.wrapping_add((i as u32).wrapping_mul(2654435761));
    x ^= x >> 15;
    x = x.wrapping_mul(2246822519);
    x ^= x >> 13;
    (base + ((x >> 8) as f64 / (1u64 << 24) as f64 - 0.5) * 2.0 * amp) as f32
}

/// The names of the tensors that `from` stands for, with a `{}` for each
/// of the first dims of `shape`, and the shape of each.
pub fn tensors(from: &str, shape: &[usize]) -> (Vec<String>, Vec<usize>) {
    let n = from.matches("{}").count();
    let mut names = vec![from.to_string()];
    for &d in &shape[..n] {
        names = (names.iter())
            .flat_map(|name| (0..d).map(move |i| name.replacen("{}", &i.to_string(), 1)))
            .collect();
    }
    (names, shape[n..].to_vec())
}

/// The numbers of the JSON array `j`.
pub fn numbers(j: &Json) -> Vec<f64> {
    let Json::Arr(a) = j else {
        panic!("not an array")
    };
    a.iter().map(|x| x.as_f64().unwrap()).collect()
}
