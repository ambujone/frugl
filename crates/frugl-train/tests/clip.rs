//! Gradient clipping and accumulation against PyTorch.
//!
//! `clip_reference.py` next to this file runs the same model, weights and
//! tokens in PyTorch (2.15.0, float64) and prints the constants below: for
//! each param after one SGD step with lr 1, six of its values and a
//! weighted sum of all of them.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_interp::{Env, Float};
use frugl_train::{Batch, COptions, RunOptions, Saved, Trainer};
use tools::{have_cc, largest};

/// An embedding, one tanh layer and a tied head. `wte` has more than 4096
/// values, so its sum of squares is added in two levels.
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

optimizer SGD(lr: f32) {
  step(p, g, t) {
    p = p - lr * g;
  }
}

train toy {
  model     Toy;
  data      train = tokens(\"toy.txt\", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
  optimizer SGD(lr = 1.0);
  GRADS
}
";

const SHAPES: [(&str, &[usize]); 3] = [("wte", &[160, 32]), ("w", &[32, 32]), ("b", &[32])];
/// Two batches of B rows. The cases without accumulation train on the first.
const IDX: [f64; 12] = [0., 3., 5., 7., 2., 2., 1., 6., 4., 3., 3., 0.];
const TGT: [f64; 12] = [3., 5., 1., 2., 2., 6., 6., 4., 7., 3., 0., 5.];

/// The gradient norm before clipping is 0.5905532784594013.
const CLIPPED: [[f64; 7]; 3] = [
    [
        -0.19546230821843327,
        -0.04843990776910254,
        -0.1354917341403356,
        0.1566502245952562,
        -0.17135953781715185,
        -0.033080646440894104,
        -0.056878244569466364,
    ],
    [
        -0.15222736233134368,
        -0.007335565094789612,
        -0.09718901977972351,
        -0.19556044496345748,
        -0.13196179106167633,
        0.011453335900546863,
        0.6667538735648709,
    ],
    [
        -0.10688040290384217,
        0.039262944696341236,
        0.14705976930966266,
        -0.1691340215335505,
        -0.11428798219942823,
        0.035313573087253365,
        -0.27976893290566274,
    ],
];
/// The gradient norm before clipping is 0.5905532784594013.
const NOT_CLIPPED: [[f64; 7]; 3] = [
    [
        -0.1970818976868831,
        -0.023127456564116522,
        -0.07999555768211225,
        0.16097708694146462,
        -0.12355602904605932,
        -0.052871921760329746,
        -1.178563449690858,
    ],
    [
        -0.15096908528630185,
        -0.002179381023627528,
        -0.09213775388780375,
        -0.1982409991798455,
        -0.12276470393498615,
        0.008583921360090015,
        0.6113889374640663,
    ],
    [
        -0.07991110023663184,
        0.08366077246501694,
        0.08993420192048858,
        -0.22396267479874477,
        -0.1251718501527037,
        0.07924520945019901,
        -0.5171418078429185,
    ],
];
/// The gradient norm before clipping is 0.3875153574177373.
const ACCUMULATED: [[f64; 7]; 3] = [
    [
        -0.18359703174232234,
        -0.03932115530036079,
        -0.11945296847978101,
        0.15536471434827484,
        -0.13473203534436312,
        -0.04976946576905777,
        -0.09686782503619035,
    ],
    [
        -0.15319133650477504,
        -0.0033366303411367353,
        -0.09214671395719973,
        -0.19373470534787285,
        -0.12895097930455124,
        0.008138970927954186,
        0.6411593898375911,
    ],
    [
        -0.1004985048825062,
        0.0634167273735737,
        0.13051368049785736,
        -0.1832370989472769,
        -0.1174997049749937,
        0.05879904625813706,
        -0.27358761969255274,
    ],
];
/// The gradient norm before clipping is 0.3875153574177373.
const ACCUMULATED_CLIPPED: [[f64; 7]; 3] = [
    [
        -0.19380089048553395,
        -0.049302590521467925,
        -0.1378932402800618,
        0.1561357744150951,
        -0.1704848007185847,
        -0.03363950761878343,
        0.0283283216102101,
    ],
    [
        -0.15245311138417783,
        -0.007234992809246973,
        -0.09694537213157739,
        -0.19510892218684123,
        -0.13231426029714197,
        0.01125686252047525,
        0.6679118627576027,
    ],
    [
        -0.1082296941377335,
        0.03880260928685577,
        0.1495270857374112,
        -0.16653653736387403,
        -0.11382554379486119,
        0.03480456559843222,
        -0.25984791339489166,
    ],
];
/// The values of `clip_reference.py`'s `probes` for the params of `env`.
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

/// One step of the model with the train clauses `grads` on `batches`
/// batches, from the weights of the reference, in f64 and f32 in the
/// interpreter and in C, checked against `want`.
fn check(grads: &str, batches: usize, want: &[[f64; 7]; 3]) {
    let src = MODEL.replace("GRADS", grads);
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "toy.frugl", &src)));
    let t = Trainer::from_texts(&m, &["abcdefghabcdefgh"]).unwrap();
    let weights = || -> Vec<Saved> {
        (SHAPES.iter().enumerate())
            .map(|(k, (name, shape))| Saved {
                name: name.to_string(),
                shape: shape.to_vec(),
                data: (0..shape.iter().product())
                    .map(|i: usize| ((i * 37 + k * 11) % 101) as f32 / 256.0 - 50.0 / 256.0)
                    .collect(),
            })
            .collect()
    };
    let batch = Batch {
        idx: IDX[..batches * 6].to_vec(),
        tgt: TGT[..batches * 6].to_vec(),
        mask: None,
        adv: None,
    };
    let options = || RunOptions {
        from: Some(weights()),
        batch: Some(&batch),
        ..RunOptions::new(1, 0)
    };
    let wide = t.run::<f64>(options(), |_| {}).unwrap();
    let narrow = t.run::<f32>(options(), |_| {}).unwrap();
    let errors = [error(&t, &wide.env, want), error(&t, &narrow.env, want)];
    println!(
        "`{grads}`: off by {:e} in f64, {:e} in f32",
        errors[0], errors[1]
    );
    assert!(errors[0] < 1e-12, "f64: {}", errors[0]);
    assert!(errors[1] < 2e-6, "f32: {}", errors[1]);
    if have_cc() {
        let c = t.build_c(&COptions::default()).unwrap();
        let native = t.run_c(&c, options(), |_| {}).unwrap();
        let e = error(&t, &native.env, want);
        println!("`{grads}`: off by {e:e} in C");
        assert!(e < 2e-6, "C: {e}");
    }
}

#[test]
fn a_large_gradient_is_scaled_to_the_norm_like_clip_grad_norm() {
    check("clip_grad_norm 0.05;", 1, &CLIPPED);
}

#[test]
fn a_small_gradient_is_not_scaled() {
    check("clip_grad_norm 100.0;", 1, &NOT_CLIPPED);
}

#[test]
fn accumulated_gradients_are_averaged() {
    check("accumulate 2;", 2, &ACCUMULATED);
}

/// The norm is that of the averaged gradient, as when PyTorch clips after
/// the last `backward()`.
#[test]
fn accumulated_gradients_are_clipped_after_averaging() {
    check(
        "clip_grad_norm 0.05; accumulate 2;",
        2,
        &ACCUMULATED_CLIPPED,
    );
}
