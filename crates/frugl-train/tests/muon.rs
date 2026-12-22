//! The Muon of examples/muon against Muon written out in Rust.
//!
//! One step of SGD with a learning rate of 1 gives the gradient of every
//! param. One step from the same weights with Muon for the two matrices
//! must then move each of them by the update that Muon makes of that
//! gradient: momentum, Nesterov, 5 Newton-Schulz steps and the scale
//! `sqrt(max(1, rows / cols))`.

use frugl_train::{Batch, RunOptions, Saved, Trainer};

/// An embedding, a matrix wider than tall, one taller than wide and a tied
/// head.
const MODEL: &str = "
const V = 8;  const C = 6;  const H = 4;
const B = 2;  const T = 3;

model Toy {
  param wte: f32[V, C] = zeros;
  param w:   f32[H, C] = zeros;
  param u:   f32[C, H] = zeros;
}

fn forward(m: Toy, idx: i32[B, T]) -> f32[B, T, V] {
  return tanh(m.wte[idx] @ m.w.T) @ m.u.T @ m.wte.T;
}

optimizer SGD(lr: f32) {
  step(p, g, t) {
    p = p - lr * g;
  }
}

MUON

train toy {
  model     Toy;
  data      train = tokens(\"toy.txt\", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
  OPTIMIZER
}
";

const SHAPES: [(&str, [usize; 2]); 3] = [("wte", [8, 6]), ("w", [4, 6]), ("u", [6, 4])];

/// The optimizer Muon of examples/muon, as it is written there.
fn muon() -> &'static str {
    let src = include_str!("../../../examples/muon/muon.frugl");
    let start = src.find("optimizer Muon").unwrap();
    let end = start + src[start..].find("\n}\n").unwrap() + 2;
    &src[start..end]
}

fn toy(optimizer: &str) -> Trainer {
    let src = MODEL
        .replace("MUON", muon())
        .replace("OPTIMIZER", optimizer);
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "toy.frugl", &src)));
    Trainer::from_texts(&m, &["abcdefghabcdefgh"]).unwrap()
}

fn weights() -> Vec<Saved> {
    (SHAPES.iter().enumerate())
        .map(|(k, (name, shape))| Saved {
            name: name.to_string(),
            shape: shape.to_vec(),
            data: (0..shape.iter().product())
                .map(|i: usize| ((i * 37 + k * 11) % 101) as f32 / 64.0 - 50.0 / 64.0)
                .collect(),
        })
        .collect()
}

/// Every param after one step with `optimizer`, in f64, by name.
fn one_step(optimizer: &str) -> Vec<(String, Vec<f64>)> {
    let t = toy(optimizer);
    let batch = Batch {
        idx: vec![0., 3., 5., 7., 2., 2.],
        tgt: vec![3., 5., 1., 2., 2., 6.],
        mask: None,
        adv: None,
    };
    let o = RunOptions {
        from: Some(weights()),
        batch: Some(&batch),
        ..RunOptions::new(1, 0)
    };
    let run = t.run::<f64>(o, |_| {}).unwrap();
    (t.step.params.iter().zip(&run.env.params))
        .filter_map(|(p, v)| Some((p.name.clone(), v.as_ref()?.to_f64())))
        .collect()
}

fn get<'a>(params: &'a [(String, Vec<f64>)], name: &str) -> &'a [f64] {
    &params.iter().find(|p| p.0 == name).unwrap().1
}

/// `a @ b` for row-major `a` of `[n, k]` and `b` of `[k, m]`.
fn matmul(a: &[f64], b: &[f64], n: usize, k: usize, m: usize) -> Vec<f64> {
    let mut c = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            c[i * m + j] = (0..k).map(|l| a[i * k + l] * b[l * m + j]).sum();
        }
    }
    c
}

fn transpose(a: &[f64], n: usize, m: usize) -> Vec<f64> {
    (0..m * n).map(|i| a[(i % n) * m + i / n]).collect()
}

/// Keller Jordan's Newton-Schulz iteration for `g` of `[n, m]`: 5 steps
/// with the coefficients 3.4445, -4.7750 and 2.0315.
fn newton_schulz(g: &[f64], n: usize, m: usize) -> Vec<f64> {
    let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut x: Vec<f64> = g.iter().map(|v| v / (norm + 1e-7)).collect();
    for _ in 0..5 {
        let a = matmul(&x, &transpose(&x, n, m), n, m, n);
        let aa = matmul(&a, &a, n, n, n);
        let b: Vec<f64> = a
            .iter()
            .zip(&aa)
            .map(|(a, aa)| -4.7750 * a + 2.0315 * aa)
            .collect();
        let bx = matmul(&b, &x, n, n, m);
        x = x.iter().zip(&bx).map(|(x, bx)| 3.4445 * x + bx).collect();
    }
    x
}

#[test]
fn muon_moves_each_matrix_as_muon_does() {
    let (lr, mu) = (0.05, 0.95);
    let start = weights();
    let sgd = one_step("optimizer SGD(lr = 1.0);");
    let ours = one_step("optimizer SGD(lr = 1.0) with Muon(lr = 0.05) for w, u;");
    for (k, (name, [n, m])) in SHAPES.iter().enumerate() {
        let frugl_train::SavedData::F32(w0) = &start[k].data else {
            unreachable!("written as f32")
        };
        let w0: Vec<f64> = w0.iter().map(|&v| v as f64).collect();
        let grad: Vec<f64> = w0.iter().zip(get(&sgd, name)).map(|(a, b)| a - b).collect();
        let want: Vec<f64> = if *name == "wte" {
            get(&sgd, name).to_vec()
        } else {
            let momentum: Vec<f64> = grad.iter().map(|g| (1.0 - mu) * g).collect();
            let nesterov: Vec<f64> = (grad.iter().zip(&momentum))
                .map(|(g, m)| (1.0 - mu) * g + mu * m)
                .collect();
            let x = newton_schulz(&nesterov, *n, *m);
            let scale = (1f64).max(*n as f64 / *m as f64).sqrt();
            w0.iter().zip(&x).map(|(w, x)| w - lr * scale * x).collect()
        };
        let got = get(&ours, name);
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        println!("{name}: off by {err:e}");
        assert!(err < 1e-12, "{name}: off by {err:e}");
        let moved = got
            .iter()
            .zip(&w0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(moved > 1e-3, "{name} did not move");
    }
}

/// The step of a matrix is nearly orthogonal: its singular values are near
/// 1, so `x @ x.T` is near the identity, whatever the scale of the
/// gradient.
#[test]
fn newton_schulz_makes_a_matrix_nearly_orthogonal() {
    let (n, m) = (4, 6);
    let g: Vec<f64> = (0..n * m).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let x = newton_schulz(&g, n, m);
    let a = matmul(&x, &transpose(&x, n, m), n, m, n);
    for i in 0..n {
        let d = a[i * n + i];
        assert!((0.5..1.5).contains(&d), "diagonal {d}");
    }
}

/// The Metal backend refuses a step that declares its param's type, with
/// what to do instead.
#[test]
fn metal_refuses_a_typed_step() {
    let t = toy("optimizer SGD(lr = 1.0) with Muon(lr = 0.05) for w, u;");
    let opts = frugl_train::COptions::default();
    let e = t
        .build_native(&opts, frugl_train::Device::Metal, || {})
        .err()
        .unwrap();
    assert!(
        e.contains("optimizer `Muon`") && e.contains("--backend c"),
        "{e}"
    );
}
