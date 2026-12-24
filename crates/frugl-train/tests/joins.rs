//! Random programs that join features which other tests check on their own.
//! Each has gradients that match differences, takes the same steps bit for
//! bit in the interpreter, in C and in its smallest budget, and ends the
//! same when it stops and goes on from its checkpoint.

#[allow(dead_code)] // Only `check_gradient` is needed here.
#[path = "common/mod.rs"]
mod common;
#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use common::check_gradient;
use frugl_interp::Env;
use frugl_plan::FitError;
use frugl_train::{Batch, COptions, Checkpoint, RunOptions, Trainer};
use std::path::Path;

/// What a layer may do.
const LAYERS: [&str; 8] = [
    "h = h + tanh(h @ m.w[l].T);",
    "if l == 0 { h = h * m.g; } else { h = h + tanh(h) @ m.w[0].T; }",
    "h = h + topk(h, 2).values @ m.k.T;",
    // Every largest value is there twice.
    "h = h + max(concat(h, h, axis = 1), axis = 1, keep) * m.g;",
    "h = h + reshape(conv2d(reshape(h, B, 1, T, C), m.c, m.d, padding = 1), B, T, C);",
    "h = h + (abs(h) + 0.5) ** m.g * exp(-h * h);",
    "h = h + softmax(causal_mask(h @ h.T * 0.4)) @ h;",
    "h = h * (ones(C) + zeros(T, 1)) + m.g * ones(B, T, C);",
];

const HEADS: [&str; 2] = [
    "h @ m.wte.T",
    "h @ m.out.T + (h @ m.lora_a.T) @ m.lora_b.T * 2.0",
];

/// The next of a fixed series of random numbers below `n`.
fn next(state: &mut u64, n: usize) -> usize {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 33) as usize % n
}

/// The program number `seed`, with `clauses` in its train block.
fn program(seed: u64, clauses: &str) -> String {
    let mut r = seed;
    next(&mut r, 1);
    let layers: Vec<&str> = (0..3).map(|_| LAYERS[next(&mut r, LAYERS.len())]).collect();
    let head = HEADS[next(&mut r, HEADS.len())];
    format!(
        "const B = 2;  const T = 6;  const L = 2;  const C = 8;  const V = 32;
model M {{
  param wte: f32[V, C] = normal(0.5);
  param w: f32[L, C, C] = normal(0.3);
  param g: f32[C] = normal(0.5);
  param k: f32[C, 2] = normal(0.3);
  param c: f32[1, 1, 3, 3] = normal(0.3);
  param d: f32[1] = zeros;
  param out: f32[V, C] = normal(0.5);
  param lora_a: f32[2, C] = normal(0.3);
  param lora_b: f32[V, 2] = normal(0.3);
}}
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {{
  var h = m.wte[idx];
  for l in 0..L {{
    {}
    h = h * rsqrt(mean(h * h, -1, keep) + 1e-2);
  }}
  return {head};
}}
optimizer Momentum(lr: f32, b: f32 = 0.0) {{
  state m = zeros;
  step(p, g, t) {{
    m = b * m + g;
    p = p - lr * m;
  }}
}}
train t {{
  model M from \"model.safetensors\";
  data train = tokens(\"train.bin\", B, T);
  loss mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  {clauses}
  steps 4;
}}",
        layers.join("\n    ")
    )
}

fn trainer(src: &str, dir: &Path) -> Trainer {
    let m = frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "joins.frugl", src)));
    Trainer::new(&m, dir, None).unwrap()
}

/// The names, shapes and bits of what `ck` holds.
fn bits(ck: Checkpoint) -> Vec<(String, Vec<usize>, Vec<u32>)> {
    let all = ck.params.into_iter().chain(ck.states).map(|s| {
        let values = s.data.into_f32().into_iter().map(f32::to_bits);
        (s.name, s.shape, values.collect())
    });
    all.collect()
}

fn check(seed: u64, dir: &Path) {
    let model = dir.join("model.safetensors");
    let plain = "optimizer Momentum(lr = 1.0);";
    let first = trainer(
        &program(seed, plain).replace(" from \"model.safetensors\"", ""),
        dir,
    );
    let env = first.start_env::<f32>(RunOptions::new(0, seed)).unwrap();
    let params = first.checkpoint(env, 0).unwrap().params;
    first.write_safetensors(&params, &model, false).unwrap();

    let t = trainer(&program(seed, plain), dir);
    let idx: Vec<f64> = (0..12).map(|i| (i * 7 % 32) as f64).collect();
    let batch = Batch {
        tgt: idx.iter().map(|k| (k * 5.0 + 1.0) % 32.0).collect(),
        idx,
        mask: None,
        adv: None,
    };
    let start = || RunOptions {
        from: Some(t.load_from(&model).unwrap()),
        batch: Some(&batch),
        ..RunOptions::new(1, seed)
    };
    let env: Env<f64> = t.start_env(start()).unwrap();
    let run = t.run::<f64>(start(), |_| {}).unwrap();
    for (s, grad) in t.step.states.iter().zip(&run.env.states) {
        let name = s.name.strip_prefix("m.").unwrap();
        check_gradient(&t, &batch, &env, name, &grad.data, 1e-5);
    }

    if !tools::have_cc() {
        return;
    }
    let clauses = "optimizer Momentum(lr = 0.1, b = 0.9);\n  accumulate 2;\n  \
                   freeze wte, w, out;\n  store q4 for frozen;";
    let src = program(seed, clauses);
    let t = trainer(&src, dir);
    let mut small = trainer(&src, dir);
    let least = match frugl_plan::fit(&small.step, Some(1), small.allow) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        fit => panic!("{:?}", fit.map(|f| f.total_bytes())),
    };
    small.fit(Some(least)).unwrap();
    let from = |steps| RunOptions {
        from: Some(t.load_from(&model).unwrap()),
        ..RunOptions::new(steps, seed)
    };
    let [part, end] = ["part.ck", "end.ck"].map(|n| dir.join(n));
    let run = t.run::<f32>(from(4), |_| {}).unwrap();
    let want = bits(t.checkpoint(run.env, 4).unwrap());
    let saved = || bits(t.open_checkpoint(&end).unwrap().read().unwrap());

    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = small.build_c(&opts).unwrap();
    let mut run = small.train_c(&c, from(4), |_| {}).unwrap();
    run.save(&end, 4).unwrap();
    assert!(saved() == want, "C in its smallest budget");

    // The checkpoint leaves out the frozen weights.
    let mut params = small.open_from(&model).unwrap();
    let base = small.base(&part, &mut params).unwrap().unwrap();
    let two = || RunOptions::new(2, seed);
    let mut run = small.train_from(&c, params, two(), |_| {}).unwrap();
    run.save_on(&base, &part, 2).unwrap();
    let ck = small.open_checkpoint(&part).unwrap();
    let mut run = small.resume_from(&c, ck, two(), |_| {}).unwrap();
    run.save(&end, 4).unwrap();
    assert!(saved() == want, "C that goes on after step 2");
}

#[test]
fn joined_features_keep_their_gradients_and_bits() {
    let dir = std::env::temp_dir().join(format!("frugl-joins-{}", std::process::id()));
    std::thread::scope(|s| {
        for worker in 0..4 {
            let dir = dir.join(worker.to_string());
            s.spawn(move || {
                std::fs::create_dir_all(&dir).unwrap();
                let tokens: Vec<u32> = (0..200).map(|i| i * i % 32).collect();
                frugl_train::write_tokens(&dir.join("train.bin"), &tokens, 32).unwrap();
                for seed in (worker..8).step_by(4) {
                    println!("{}", program(seed, ""));
                    check(seed, &dir);
                }
            });
        }
    });
    std::fs::remove_dir_all(&dir).unwrap();
}
