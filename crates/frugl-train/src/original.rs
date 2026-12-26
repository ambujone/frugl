//! Compares a program with the model that it was written after, such as the
//! PyTorch code of its authors.

use crate::safetensors::{SafeTensors, TensorInfo};
use crate::{Batch, Trainer, Weights, set_batch};
use frugl_autodiff::{Optimizer, build_step};
use frugl_front::Module;
use frugl_interp::{Env, eval_graph};
use std::fs::File;
use std::path::Path;

/// The largest difference of a logit that counts as the same.
const LOGIT: f64 = 1e-4;

/// The largest difference of a gradient that counts as the same, as a part
/// of its norm.
const GRADIENT: f64 = 1e-3;

/// A gradient with a smaller norm is 0 but for rounding.
const NONE: f64 = 1e-5;

/// Runs `module`, a program in the directory `dir`, in f64 with the weights that
/// its `model ... from` names. Says how far its logits and gradients are from
/// those of the original in the safetensors file `path`: the tokens `idx` and
/// `tgt`, the `logits` for them and for each weight `x` the gradient `grad.x` of
/// their mean cross-entropy. The error says where they differ.
pub fn compare(module: &Module, dir: &Path, path: &Path) -> Result<String, String> {
    let mut t = Trainer::for_plan(module, Weights::F32)?;
    t.set_dir(module, dir);
    let weights = (t.base.as_ref()).ok_or(
        "the program starts from no weights. Write `model NAME from \"model.safetensors\"`",
    )?;
    let mut file = SafeTensors::open(path)?;
    let (shape, idx) = values(&mut file, path, "idx")?;
    let [rows, tokens] = t.shape;
    if shape != t.shape {
        return Err(format!(
            "the program reads {:?} tokens and the original read {shape:?}. Write its sizes in \
             the program",
            t.shape
        ));
    }
    let batch = Batch {
        idx,
        tgt: values(&mut file, path, "tgt")?.1,
        mask: None,
        adv: None,
    };
    let want = values(&mut file, path, "logits")?.1;

    // The step moves each param by its gradient.
    let step = build_step(&t.fwd, "loss", Optimizer::Sgd).map_err(|e| e.to_string())?;
    let step = step.graph;
    let mut env = Env::<f64>::try_new(&step, 0).map_err(|e| e.0)?;
    let mut own = Vec::new();
    for p in t.open_from(weights)?.read()? {
        own.push(p.name.clone());
        let values: Vec<f64> = p.data.to_f32().iter().map(|&x| x.into()).collect();
        env.set_f64(&step, &p.name, p.shape, &values)
            .map_err(|e| e.0)?;
    }
    let before = env.params.clone();
    let logits = t.forward(&env, &batch)?.1;
    if logits.len() != want.len() {
        return Err(format!(
            "the program gives {} logits and the original {}",
            logits.len(),
            want.len()
        ));
    }
    let classes = want.len() / (rows * tokens);
    let off: Vec<f64> = (logits.chunks(classes).zip(want.chunks(classes)))
        .map(|(a, b)| largest(a.iter().zip(b).map(|(a, b)| a - b)))
        .collect();
    let logit = largest(off.iter().copied());
    let wrong = |row: &[f64]| row.iter().position(|&x| x > LOGIT);
    if let Some(at) = off.chunks(tokens).filter_map(wrong).min() {
        let hint = match at {
            0 => "It sees no other token, so look at the norms, the MLP and the scales first",
            _ => "Those before it are right, so look at the positions and the mask first",
        };
        return Err(format!(
            "the logits are up to {logit:.1e} from those of the original, more than {LOGIT:.0e}. \
             The first that differ are those of token {at} of a row. {hint}"
        ));
    }

    let beside = t.beside(&batch.idx, &[])?;
    set_batch(&step, &mut env, shape, &batch, &beside)?;
    for s in &step.scalars {
        env.set_f64(&step, &s.name, vec![], &[1.0])
            .map_err(|e| e.0)?;
    }
    eval_graph(&step, &mut env).map_err(|e| e.0)?;
    // Under the names that the program gives the weights.
    file.tensors.retain_mut(|t| {
        let name = t.name.strip_prefix("grad.").map(String::from);
        name.map(|name| t.name = name).is_some()
    });
    if !t.names_multimodal() {
        crate::hf::keep_text(&mut file.tensors);
    }
    let (mut all, mut worst, mut without) = (0, (0.0, String::new()), Vec::new());
    for (p, (before, after)) in t.fwd.params.iter().zip(before.iter().zip(&env.params)) {
        let (Some(before), Some(after)) = (before, after) else {
            continue;
        };
        let (names, _) = t.file_tensors(p);
        let n = before.data.len() / names.len();
        let moved = before.data.chunks(n).zip(after.data.chunks(n));
        for (name, (before, after)) in names.into_iter().zip(moved) {
            let Some(info) = file.get(&name).cloned() else {
                // LoRA is not in the original.
                if own.contains(&p.name) {
                    without.push(name);
                }
                continue;
            };
            let want = read(&mut file, &info)?;
            if want.len() != before.len() {
                return Err(format!(
                    "`grad.{name}` has {} values and the program's weight {}",
                    want.len(),
                    before.len()
                ));
            }
            let norm = |x: f64, y: f64| x + y * y;
            let off = (before.iter().zip(after).zip(&want)).map(|((b, a), w)| b - a - w);
            let off = off.fold(0.0, norm).sqrt();
            let of = want.iter().copied().fold(0.0, norm).sqrt();
            all += 1;
            let off = off / of.max(NONE);
            if off.is_nan() || off > worst.0 {
                worst = (off, name);
            }
        }
    }
    if all == 0 {
        return Err(format!(
            "{} has no gradient of a weight of the program, such as `grad.{}`",
            path.display(),
            without.first().map_or("NAME", String::as_str)
        ));
    }
    let (off, name) = worst;
    if off.is_nan() || off > GRADIENT {
        return Err(format!(
            "the logits are those of the original, but the gradient of `{name}` is {off:.1e} of \
             its norm from it, more than {GRADIENT:.0e}"
        ));
    }
    let rest = match &without[..] {
        [] => String::new(),
        [one] => format!(". It has no gradient of `{one}`"),
        [one, ..] => format!(
            ". It has no gradient of {} weights, such as `{one}`",
            without.len()
        ),
    };
    Ok(format!(
        "logits within {logit:.1e} of the original and {all} gradients within {off:.1e} of their \
         norm{rest}"
    ))
}

/// The shape and the values of tensor `name` of the file at `path`.
fn values(
    file: &mut SafeTensors<File>,
    path: &Path,
    name: &str,
) -> Result<(Vec<usize>, Vec<f64>), String> {
    let info = file.get(name).cloned().ok_or_else(|| {
        format!(
            "{} has no tensor `{name}`. examples/new-model/original.py writes a file for --like",
            path.display()
        )
    })?;
    Ok((info.shape.clone(), read(file, &info)?))
}

fn read(file: &mut SafeTensors<File>, info: &TensorInfo) -> Result<Vec<f64>, String> {
    Ok(file.read(info)?.into_iter().map(f64::from).collect())
}

/// The largest distance from 0. NaN is farther than everything.
fn largest(x: impl Iterator<Item = f64>) -> f64 {
    let far = |x: f64| if x.is_nan() { f64::INFINITY } else { x.abs() };
    x.map(far).fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{Out, write};
    use std::borrow::Cow;

    const PROGRAM: &str = r#"
model M {
  param wte:  f32[3, 2] = zeros from "model.embed.weight";
  param head: f32[3, 2] = zeros from "model.head.weight";
}
fn forward(m: M, idx: i32[1, 2]) -> f32[1, 2, 3] {
  return m.wte[idx] @ m.head.T;
}
train t {
  model     M from "model.safetensors";
  data      train = tokens("train.bin", 1, 2);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer AdamW(lr = 1e-3);
  freeze    wte;
}
"#;

    fn save(path: &Path, tensors: &[(&str, &[usize], &[f32])]) {
        let out = |&(name, shape, data): &(&str, &[usize], &[f32])| {
            let data = data.to_vec();
            Out {
                name: name.into(),
                shape: shape.to_vec(),
                data: Box::new(move || Ok(Cow::Owned(data.clone()))),
            }
        };
        let outs: Vec<Out> = tensors.iter().map(out).collect();
        write(&mut File::create(path).unwrap(), &[], &outs).unwrap();
    }

    /// The numbers are worked out by hand: both rows of `wte` that are read are the
    /// unit vectors and `head` is 0, so each of the three classes has a third.
    #[test]
    fn a_program_is_compared_with_the_numbers_of_its_original() {
        let dir = std::env::temp_dir().join(format!("frugl-original-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wte = [1.0, 0.0, 0.0, 1.0, 5.0, 5.0];
        save(
            &dir.join("model.safetensors"),
            &[
                ("model.embed.weight", &[3, 2], &wte),
                ("model.head.weight", &[3, 2], &[0.0; 6]),
            ],
        );
        let (a, b) = (1.0 / 6.0, -1.0 / 3.0);
        let grad = [a, b, a, a, b, a];
        let like = |logits: &[f32], grad: &[f32], idx: &[usize]| {
            let path = dir.join("original.safetensors");
            let shape = [grad.len() / 2, 2];
            let shape = if grad.len() == 3 { &[3][..] } else { &shape };
            let all = [
                ("idx", idx, &[0.0, 1.0][..]),
                ("tgt", idx, &[2.0, 0.0]),
                ("logits", &[1, 2, 3], logits),
                ("grad.model.head.weight", shape, grad),
            ];
            save(&path, &all[..if grad.is_empty() { 3 } else { 4 }]);
            compare(&frugl_front::compile(PROGRAM).unwrap(), &dir, &path)
        };
        let ok = like(&[0.0; 6], &grad, &[1, 2]).unwrap();
        assert!(ok.contains("1 gradients within"), "{ok}");
        assert!(ok.ends_with("no gradient of `model.embed.weight`"), "{ok}");
        let none = like(&[0.0; 6], &[], &[1, 2]).unwrap_err();
        assert!(none.contains("such as `grad.model.embed.weight`"), "{none}");
        let first = like(&[0.1, 0.0, 0.0, 0.0, 0.0, 0.0], &grad, &[1, 2]).unwrap_err();
        assert!(first.contains("token 0 of a row"), "{first}");
        let later = like(&[0.0, 0.0, 0.0, 0.0, f32::NAN, 0.0], &grad, &[1, 2]).unwrap_err();
        assert!(later.contains("token 1 of a row"), "{later}");
        let gradient = like(&[0.0; 6], &[a, b, a, a, b, 0.0], &[1, 2]).unwrap_err();
        assert!(gradient.contains("`model.head.weight`"), "{gradient}");
        let short = like(&[0.0; 6], &grad[..3], &[1, 2]).unwrap_err();
        assert!(short.contains("has 3 values"), "{short}");
        let sizes = like(&[0.0; 6], &grad, &[2, 1]).unwrap_err();
        assert!(sizes.contains("[1, 2] tokens"), "{sizes}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
