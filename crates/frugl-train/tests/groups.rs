//! Param groups of the optimizer against PyTorch.
//!
//! `groups_reference.py` next to this file runs the model of tests/clip.rs
//! with the same weights and tokens in PyTorch (2.15.0, float64), for 3
//! AdamW steps with three param groups, and prints the constants below: for
//! each param, six of its values and a weighted sum of all of them.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_interp::{Env, Float};
use frugl_train::{Batch, COptions, RunOptions, Saved, Trainer};
use tools::{have_cc, largest};

/// An embedding, one tanh layer and a tied head.
const MODEL: &str = "
const V = 8;  const Vp = 160;  const C = 32;
const B = 2;  const T = 3;

model Toy {
  param wte: f32[Vp, C] = zeros;
  param w:   f32[C, C]  = zeros;
  param b:   f32[C]     = zeros;
}

fn forward(m: Toy, idx: i32[B, T]) -> f32[B, T, Vp] {
  return tanh(m.wte[idx] @ m.w.T + m.b) @ m.wte.T;
}

optimizer AdamW(lr: f32, b1: f32 = 0.9, b2: f32 = 0.999, eps: f32 = 1e-8, wd: f32 = 0.0) {
  state m = zeros;
  state v = zeros;
  step(p, g, t) {
    m = b1 * m + (1.0 - b1) * g;
    v = b2 * v + (1.0 - b2) * g * g;
    let mh = m / (1.0 - b1 ** t);
    let vh = v / (1.0 - b2 ** t);
    p = p - lr * (mh / (sqrt(vh) + eps) + wd * p);
  }
}

train toy {
  model     Toy;
  data      train = tokens(\"toy.txt\", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
  OPTIMIZER
}
";

const SHAPES: [(&str, &[usize]); 3] = [("wte", &[160, 32]), ("w", &[32, 32]), ("b", &[32])];
const IDX: [f64; 6] = [0., 3., 5., 7., 2., 2.];
const TGT: [f64; 6] = [3., 5., 1., 2., 2., 6.];

/// `w` with lr 0.01 and decay 0.5, `b` without decay and `wte` with lr 0.02.
const GROUPED: [[f64; 7]; 3] = [
    [
        -0.24612835763038599,
        0.005868511345538591,
        -0.08011283933259039,
        0.21076504680720798,
        -0.1119039776398271,
        -0.08712897682326357,
        -1.1582812612579805,
    ],
    [
        -0.12160280597878481,
        0.021078425354942105,
        -0.06834757039027423,
        -0.22219576445730824,
        -0.10130494057426492,
        -0.015586777531000304,
        0.4178262427064737,
    ],
    [
        -0.07941585406493701,
        0.06457967275119623,
        0.12292152909646104,
        -0.19408203714395547,
        -0.1429177362502946,
        0.061055774224799575,
        -0.29456601781308883,
    ],
];

/// The values of `groups_reference.py`'s `probes` for the params of `env`.
fn probes<F: Float>(t: &Trainer, env: &Env<F>) -> Vec<[f64; 7]> {
    (0..3)
        .map(|k| {
            let v = env.params[k].as_ref().unwrap().to_f64();
            let n = v.len().min(8 * 32);
            let at = [0, 1, n / 3, n / 2, n - 2, n - 1];
            let check: f64 = (v.iter().enumerate())
                .map(|(i, x)| x * ((i * 13) % 7) as f64 - x * 3.0)
                .sum();
            assert_eq!(t.step.params[k].name, SHAPES[k].0);
            let mut p = [check; 7];
            for (d, i) in p.iter_mut().zip(at) {
                *d = v[i];
            }
            p
        })
        .collect()
}

/// The largest difference between the probes of `env` and `want`.
fn error<F: Float>(t: &Trainer, env: &Env<F>, want: &[[f64; 7]; 3]) -> f64 {
    let got = probes(t, env);
    let pairs = got.iter().flatten().zip(want.iter().flatten());
    largest(pairs.map(|(a, b)| (a - b).abs()))
}

/// The trainer of the model with the clause `optimizer`.
fn toy(optimizer: &str) -> Trainer {
    let src = MODEL.replace("OPTIMIZER", optimizer);
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "toy.frugl", &src)));
    Trainer::from_texts(&m, &["abcdefghabcdefgh"]).unwrap()
}

/// A run of 3 steps on `batch` from the weights of the reference.
fn options(batch: &Batch) -> RunOptions<'_> {
    let weights = (SHAPES.iter().enumerate())
        .map(|(k, (name, shape))| Saved {
            name: name.to_string(),
            shape: shape.to_vec(),
            data: (0..shape.iter().product())
                .map(|i: usize| ((i * 37 + k * 11) % 101) as f32 / 256.0 - 50.0 / 256.0)
                .collect(),
        })
        .collect();
    RunOptions {
        from: Some(weights),
        batch: Some(batch),
        ..RunOptions::new(3, 0)
    }
}

#[test]
fn param_groups_train_like_torch_adamw_param_groups() {
    let t = toy("optimizer AdamW(lr = 0.01, wd = 0.5) with wd = 0 for b with lr = 0.02 for wte;");
    let batch = Batch {
        idx: IDX.to_vec(),
        tgt: TGT.to_vec(),
        mask: None,
        adv: None,
    };
    let wide = t.run::<f64>(options(&batch), |_| {}).unwrap();
    let narrow = t.run::<f32>(options(&batch), |_| {}).unwrap();
    let errors = [
        error(&t, &wide.env, &GROUPED),
        error(&t, &narrow.env, &GROUPED),
    ];
    println!("off by {:e} in f64, {:e} in f32", errors[0], errors[1]);
    assert!(errors[0] < 1e-12, "f64: {}", errors[0]);
    assert!(errors[1] < 5e-5, "f32: {}", errors[1]);
    if have_cc() {
        let c = t.build_c(&COptions::default()).unwrap();
        let native = t.run_c(&c, options(&batch), |_| {}).unwrap();
        let e = error(&t, &native.env, &GROUPED);
        println!("off by {e:e} in C");
        assert!(e < 5e-5, "C: {e}");
    }
}

/// Without the groups every param decays with lr 0.01, which ends far from
/// the reference, so the test above can fail.
#[test]
fn without_groups_the_params_end_elsewhere() {
    let t = toy("optimizer AdamW(lr = 0.01, wd = 0.5);");
    let batch = Batch {
        idx: IDX.to_vec(),
        tgt: TGT.to_vec(),
        mask: None,
        adv: None,
    };
    let run = t.run::<f64>(options(&batch), |_| {}).unwrap();
    let e = error(&t, &run.env, &GROUPED);
    println!("off by {e:e} without groups");
    assert!(e > 1e-3, "{e}");
}
