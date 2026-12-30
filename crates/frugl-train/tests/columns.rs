//! Programs that train on columns of safetensors files.

use crate::tools::have_cc;
use frugl_train::{COptions, Device, Log, RunOptions, Trainer};
use std::path::{Path, PathBuf};

/// The model and the functions that the tasks share.
const MODEL: &str = "
const B = 4;
const T = 5;
const V = 20;
const C = 8;
const K = 3;
const F = 6;
const W = 7;
const H = 2;

model M {
  param emb: f32[V, C] = normal(0.5);
  param head: f32[K, C] = normal(0.5);
  param one: f32[1, C] = normal(0.5);
  param a: f32[C, F] = normal(0.5);
  param ts: f32[H, W] = normal(0.5);
  param user: f32[V, C] = normal(0.5);
  param item: f32[V, C] = normal(0.5);
}

fn softplus[..S](x: f32[..S]) -> f32[..S] {
  return max(x, 0.0) + log(1.0 + exp(-abs(x)));
}

fn unit[N, D](x: f32[N, D]) -> f32[N, D] {
  return x * rsqrt(sum(x * x, -1, keep) + 1e-6);
}

// The mean of the tokens that are not padding, which is 0.
fn encode(m: M, text: i32[B, T]) -> f32[B, C] {
  let real = reshape((text != 0) as f32, B, T, 1);
  return sum(m.emb[text] * real, 1) / max(sum(real, 1), 1.0);
}

fn pair(m: M, left: i32[B, T], right: i32[B, T], score: f32[B]) -> f32 {
  return mean((sum(unit(encode(m, left)) * unit(encode(m, right)), 1) - score) ** 2);
}

fn prefer(m: M, chosen: i32[B, T], rejected: i32[B, T]) -> f32 {
  return mean(softplus(encode(m, rejected) @ m.one.T - encode(m, chosen) @ m.one.T));
}

fn match(m: M, query: i32[B, T], doc: i32[B, T]) -> f32 {
  let s = unit(encode(m, query)) @ unit(encode(m, doc)).T * 5.0;
  return mean(cross_entropy(s, arange(B) as i32));
}

fn classes(m: M, x: f32[B, F]) -> f32[B, K] {
  return tanh(x @ m.a.T) @ m.head.T;
}

fn distill(z: f32[B, K], teacher: f32[B, K], label: i32[B]) -> f32 {
  let p = softmax(teacher / 2.0);
  return mean(sum(p * (log(p + 1e-9) - log(softmax(z / 2.0) + 1e-9)), 1)) + mean(cross_entropy(z, label));
}

fn tags(z: f32[B, K], tags: f32[B, K]) -> f32 {
  return mean(softplus(z) - z * tags);
}
";

/// What people train small models on: the columns and the loss of each task.
const TASKS: [(&str, &str, &str); 10] = [
    (
        "sentence classification",
        "text: i32[B, T], label: i32[B]",
        "mean(cross_entropy(encode(model, batch.text) @ model.head.T, batch.label))",
    ),
    (
        "similarity of two texts",
        "left: i32[B, T], right: i32[B, T], score: f32[B]",
        "pair(model, batch.left, batch.right, batch.score)",
    ),
    (
        "reward model",
        "chosen: i32[B, T], rejected: i32[B, T]",
        "prefer(model, batch.chosen, batch.rejected)",
    ),
    (
        "time series",
        "past: f32[B, W], next: f32[B, H]",
        "mean((batch.past @ model.ts.T - batch.next) ** 2)",
    ),
    (
        "two towers",
        "query: i32[B, T], doc: i32[B, T]",
        "match(model, batch.query, batch.doc)",
    ),
    (
        "distillation",
        "x: f32[B, F], teacher: f32[B, K], label: i32[B]",
        "distill(classes(model, batch.x), batch.teacher, batch.label)",
    ),
    (
        "tabular regression",
        "x: f32[B, F], y: f32[B]",
        "mean((reshape(tanh(batch.x @ model.a.T) @ model.one.T, B) - batch.y) ** 2)",
    ),
    (
        "weighted classes",
        "x: f32[B, F], label: i32[B], weight: f32[B]",
        "sum(cross_entropy(classes(model, batch.x), batch.label) * batch.weight) / max(sum(batch.weight), 1e-6)",
    ),
    (
        "several labels",
        "text: i32[B, T], tags: f32[B, K]",
        "tags(encode(model, batch.text) @ model.head.T, batch.tags)",
    ),
    (
        "matrix factorization",
        "who: i32[B], what: i32[B], rating: f32[B]",
        "mean((sum(model.user[batch.who] * model.item[batch.what], 1) - batch.rating) ** 2)",
    ),
];

fn program(columns: &str, loss: &str, more: &str) -> String {
    format!(
        "{MODEL}
train t {{
  model M;
  data train = columns(\"train.safetensors\"), val = columns(\"val.safetensors\");
  batch {columns};
  loss {loss};
  optimizer AdamW(lr = 1e-2);
  steps 12;
  eval every 3 on val batches 2;
  {more}
}}
"
    )
}

/// A column of a file: its name, its safetensors dtype, its shape and the
/// bytes of its values.
type Column<'a> = (&'a str, &'a str, Vec<usize>, Vec<u8>);

fn write(path: &Path, columns: &[Column]) {
    let (mut head, mut data) = (Vec::new(), Vec::<u8>::new());
    for (name, dtype, shape, bytes) in columns {
        let from = data.len();
        data.extend(bytes);
        head.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape:?},\"data_offsets\":[{from},{}]}}",
            data.len()
        ));
    }
    let head = format!("{{{}}}", head.join(","));
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head.as_bytes());
    file.extend(data);
    std::fs::write(path, file).unwrap();
}

fn f32s(v: impl IntoIterator<Item = f32>) -> Vec<u8> {
    v.into_iter().flat_map(f32::to_le_bytes).collect()
}

fn i64s(v: impl IntoIterator<Item = i64>) -> Vec<u8> {
    v.into_iter().flat_map(i64::to_le_bytes).collect()
}

/// A new empty directory for the test `name`.
fn dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-columns-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes `rows` rows of the columns that `src` declares, whole numbers from
/// 0 to 2 as i64 and others as f32.
fn fill(path: &Path, src: &str, rows: usize) {
    let train = frugl_front::compile(src).unwrap().train.unwrap();
    let columns: Vec<Column> = (train.columns.iter().enumerate())
        .map(|(k, (name, ty))| {
            let mut shape = ty.shape.clone();
            shape[0] = rows;
            let n: usize = shape.iter().product();
            let v = (0..n).map(|i| (i * i * 7 + i * 5 + k * 3 + rows) % 11);
            match ty.dtype.name() {
                "i32" => (name.as_str(), "I64", shape, i64s(v.map(|x| x as i64 % 3))),
                _ => (
                    name.as_str(),
                    "F32",
                    shape,
                    f32s(v.map(|x| x as f32 / 8.0 + 0.1)),
                ),
            }
        })
        .collect();
    write(path, &columns);
}

fn trainer(src: &str, dir: &Path) -> Trainer {
    let m = frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t.frugl", src)));
    Trainer::new(&m, dir, None).unwrap()
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

/// Every task trains in C with the bits of the interpreter, and as the CUDA
/// step.
#[test]
fn ten_tasks_train_alike_on_every_backend() {
    if !have_cc() {
        return;
    }
    let dir = dir("tasks");
    for (k, (name, columns, loss)) in TASKS.iter().enumerate() {
        // Some tasks take several batches a step.
        let more = ["", "", "accumulate 2;"][k % 3];
        let src = program(columns, loss, more);
        fill(&dir.join("train.safetensors"), &src, 14);
        fill(&dir.join("val.safetensors"), &src, 9);
        let mut t = trainer(&src, &dir);
        t.fit(None).unwrap();
        let o = RunOptions::new(12, 3);
        let mut want: Vec<Log> = Vec::new();
        let run = t.run::<f32>(o.clone(), |l| want.push(l.clone())).unwrap();
        assert_eq!(want.iter().filter(|l| l.val.is_some()).count(), 4, "{name}");
        assert_ne!(want.last().unwrap().val, want[2].val, "{name}");
        let c = t.build_c(&portable()).unwrap();
        let mut got = Vec::new();
        let native = t.run_c(&c, o.clone(), |l| got.push(l.clone())).unwrap();
        assert_eq!(got, want, "{name}");
        assert_eq!(native.env.params, run.env.params, "{name}");
        assert_eq!(native.env.states, run.env.states, "{name}");

        let t = trainer(&src, &dir);
        let c = t
            .build_native(&portable(), Device::CudaEmulated, || {})
            .unwrap();
        let mut got = Vec::new();
        t.run_c(&c, o, |l| got.push(l.clone())).unwrap();
        for (g, w) in got.iter().zip(&want) {
            let near = |a: f64, b: f64| (a - b).abs() <= 1e-4 * b.abs().max(1e-3);
            assert!(near(g.loss, w.loss), "{name}: {g:?} {w:?}");
            assert_eq!(g.val.is_some(), w.val.is_some(), "{name}");
            assert!(g.val.zip(w.val).is_none_or(|(a, b)| near(a, b)), "{name}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Attentions with projections of their own share a mask in two shapes and
/// keys in two widths. Each skips the pairs of its own tiles.
#[test]
fn attentions_of_two_shapes_share_a_mask() {
    if !have_cc() {
        return;
    }
    let dir = dir("shapes");
    let src = r#"
const T = 128;  const E = 2 * T;  const H = 2;  const D = 32;

model M {
  param a: f32[H*D, D] = normal(0.2);
  param b: f32[H*D, D] = normal(0.2);
  param c: f32[H*D, D] = normal(0.2);
  param d: f32[H*D, D] = normal(0.2);
  param e: f32[H*D, D] = normal(0.2);
  param f: f32[H*D, D] = normal(0.2);
}

fn heads[N](x: f32[2, N, D], w: f32[H*D, D]) -> f32[2, H, N, D] {
  return (x @ w.T).reshape(2, N, H, D).permute(0, 2, 1, 3);
}

fn look[N, L, K](q: f32[2, H, N, K], k: f32[2, H, L, K], v: f32[2, H, L, D], see: bool[2, 1, N, L]) -> f32 {
  let y = softmax(where(see, q @ k.T * 0.2, -1e39)) @ v;
  return mean(y * y);
}

fn losses(m: M, x: f32[2, T, D], y: f32[2, E, D], id: i32[2, T, E]) -> f32 {
  let see = where(id > 0, id < 9, id > 20);
  let q = heads(x, m.a);
  let k = heads(y, m.b);
  let v = heads(y, m.c);
  let wide = look(q, k, v, see.reshape(2, 1, T, E));
  let slim = look(q[:, :, :, 0:16], k[:, :, :, 0:16], v, see.reshape(2, 1, T, E));
  let back = look(heads(y, m.d), heads(x, m.e), heads(x, m.f), see.reshape(2, 1, E, T));
  return wide + slim + back;
}

optimizer Sgd(lr: f32) { step(p, g, t) { p = p - lr * g; } }

train shapes {
  model M;
  data train = columns("shapes.safetensors");
  batch x: f32[2, T, D], y: f32[2, E, D], id: i32[2, T, E];
  loss losses(model, batch.x, batch.y, batch.id);
  optimizer Sgd(lr = 0.5);
  steps 4;
}
"#;
    let (rows, t, d) = (8, 128, 32);
    let wave = |n: usize| (0..n).map(|i| (i as f32 * 0.7).sin()).collect::<Vec<_>>();
    let id = (0..rows * t * 2 * t).map(|i| {
        let (r, q, k) = (i / (2 * t * t), i / (2 * t) % t, i % (2 * t));
        let shown = (r + q / 64) % 4 != k / 64 && (7 * q + 3 * k) % 5 != 0;
        if shown { 5 } else { 0 }
    });
    let columns = [
        ("x", "F32", vec![rows, t, d], f32s(wave(rows * t * d))),
        (
            "y",
            "F32",
            vec![rows, 2 * t, d],
            f32s(wave(rows * 2 * t * d)),
        ),
        ("id", "I64", vec![rows, t, 2 * t], i64s(id)),
    ];
    write(&dir.join("shapes.safetensors"), &columns);
    let run = |tiles: bool| {
        let mut t = trainer(src, &dir);
        t.f16_matmuls = tiles;
        let c = if tiles {
            let device = Device::CudaEmulated;
            let (p, _, _) = frugl_plan::prepare(&t.step, device.step_target(true)).unwrap();
            let scores = |b: &frugl_sched::Buffer| b.elems == 2 * 2 * 128 * 256;
            assert!(!p.buffers.iter().any(scores), "a buffer holds scores");
            t.build_native(&COptions::default(), device, || {})
        } else {
            t.build_c(&COptions::default())
        };
        let mut losses = Vec::new();
        let o = RunOptions::new(4, 3);
        t.run_c(&c.unwrap(), o, |l| losses.push(l.loss)).unwrap();
        losses
    };
    let (got, want) = (run(true), run(false));
    assert_eq!(got.len(), 4);
    assert!(want[3] < 0.9 * want[0], "{want:?}");
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 2e-4 * w, "{got:?} {want:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `idx` names the tokens of a program that reads text. In one that reads
/// columns it may be a param, and the program still writes no text.
#[test]
fn a_param_may_have_the_name_of_the_tokens() {
    let dir = dir("idx");
    let (_, columns, loss) = TASKS[0];
    let src = program(columns, loss, "")
        .replace("param emb:", "param idx:")
        .replace("m.emb", "m.idx");
    fill(&dir.join("train.safetensors"), &src, 14);
    fill(&dir.join("val.safetensors"), &src, 9);
    let e = trainer(&src, &dir).check_logits().unwrap_err();
    assert!(e.contains("its model writes no text"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Batches that go into one step count alike, so a loss that divides by the
/// weights of a batch says what to divide by. A count works.
#[test]
fn accumulated_batches_divide_by_a_constant_or_a_count() {
    let dir = dir("accumulate");
    let (_, columns, loss) = TASKS[7];
    let build = |loss: &str| {
        let src = program(columns, loss, "accumulate 2;");
        for file in ["train.safetensors", "val.safetensors"] {
            fill(&dir.join(file), &src, 8);
        }
        Trainer::new(&frugl_front::compile(&src).unwrap(), &dir, None).map(|_| ())
    };
    let e = build(loss).unwrap_err();
    assert!(
        e.contains("Divide by a constant, as in `mean(X * batch.weight)`"),
        "{e}"
    );
    let sum = "* batch.weight) / max(sum(batch.weight), 1e-6)";
    let of = |by: &str| {
        assert!(loss.contains(sum));
        build(&loss.replace(sum, by))
    };
    // The same mean with the division inside of the sum.
    let share = of("* (batch.weight / sum(batch.weight)))").unwrap_err();
    assert_eq!(share, e);
    for by in [
        "(sum(batch.weight) - 0.5)",
        "sqrt(sum(batch.weight * batch.weight))",
        "max(batch.weight)",
        "where(sum(batch.weight) > 0.0, sum(batch.weight), 1.0)",
    ] {
        let share = of(&format!("* (batch.weight / {by}))"));
        assert_eq!(share.unwrap_err(), e, "{by}");
    }
    of("* batch.weight) / max(sum((batch.weight != 0.0) as f32), 1.0)").unwrap();
    of("* batch.weight) / 4.0").unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A program whose loss is the mean of the numbers of the rows it reads, and
/// a param that keeps its value.
fn numbered(b: usize) -> String {
    format!(
        "model M {{ param w: f32 = zeros; }}
train t {{
  model M;
  data train = columns(\"train.safetensors\"), val = columns(\"val.safetensors\");
  batch y: f32[{b}];
  loss mean(batch.y) + model.w * 0.0;
  optimizer AdamW(lr = 0.0);
  steps 21;
  eval every 7 on val batches 5;
}}
"
    )
}

/// A pass reads each training row once and no other row, the next pass reads
/// them in another order, a run with the same seed reads the same rows and a
/// resumed run goes on where the first one stopped.
#[test]
fn a_pass_reads_every_training_row_once() {
    let dir = dir("order");
    let one = |file: &str, y: Vec<f32>| {
        write(
            &dir.join(file),
            &[("y", "F32", vec![y.len()], f32s(y.iter().copied()))],
        );
    };
    one("train.safetensors", (0..7).map(|i| i as f32).collect());
    one(
        "val.safetensors",
        (0..5).map(|i| 100.0 + i as f32).collect(),
    );
    let t = trainer(&numbered(1), &dir);
    let losses = |seed| {
        let mut vals = Vec::new();
        let run = t.run::<f32>(RunOptions::new(21, seed), |l| vals.extend(l.val));
        // The mean of 100 to 104.
        assert_eq!(vals, [102.0; 3]);
        run.unwrap().losses
    };
    let first = losses(0);
    for pass in first.chunks(7) {
        let mut rows = pass.to_vec();
        rows.sort_by(f64::total_cmp);
        assert_eq!(rows, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
    assert_ne!(first[..7], first[7..14]);
    assert_eq!(first, losses(0));
    assert_ne!(first, losses(1));

    let run = t.run::<f32>(RunOptions::new(9, 0), |_| {}).unwrap();
    let rest = RunOptions {
        resume: Some(t.checkpoint(run.env, 9).unwrap()),
        ..RunOptions::new(12, 0)
    };
    let rest = t.run::<f32>(rest, |_| {}).unwrap().losses;
    assert_eq!(rest, first[9..]);

    // An evaluation on more rows than there are reads no row twice in a batch.
    let equal = "mean((batch.y.reshape(3, 1) == batch.y.reshape(1, 3)) as f32)";
    let t = trainer(&numbered(3).replace("mean(batch.y)", equal), &dir);
    let mut vals = Vec::new();
    t.run::<f64>(RunOptions::new(7, 0), |l| vals.extend(l.val))
        .unwrap();
    assert!((vals[0] - 1.0 / 3.0).abs() < 1e-12, "{vals:?}");

    // Rows of the same pass fill its last batch.
    let t = trainer(&numbered(3), &dir);
    let mut val = None;
    let run = t.run::<f64>(RunOptions::new(7, 0), |l| val = l.val.or(val));
    // Five batches of three read each of the five rows of val three times.
    assert_eq!(val.map(f64::round), Some(102.0));
    let sum: f64 = run.unwrap().losses[..3].iter().map(|l| l * 3.0).sum();
    assert!((21.0..=21.0 + 11.0).contains(&sum.round()), "{sum}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every number type of NumPy that fits reads as the type of the program.
#[test]
fn numbers_of_other_types_convert() {
    let dir = dir("types");
    let src = numbered(1).replace("100", "1");
    let vals = |dtype: &str, bytes: Vec<u8>| {
        write(
            &dir.join("train.safetensors"),
            &[("y", dtype, vec![2], bytes.clone())],
        );
        write(
            &dir.join("val.safetensors"),
            &[("y", dtype, vec![2], bytes)],
        );
        let run = trainer(&src, &dir).run::<f32>(RunOptions::new(2, 0), |_| {});
        let mut l = run.unwrap().losses;
        l.sort_by(f64::total_cmp);
        [l[0], l[1]]
    };
    assert_eq!(
        vals("F64", [0.5f64, 2.0].map(f64::to_le_bytes).concat()),
        [0.5, 2.0]
    );
    assert_eq!(
        vals("F16", [0x3800u16, 0x4000].map(u16::to_le_bytes).concat()),
        [0.5, 2.0]
    );
    assert_eq!(
        vals("BF16", [0x3f00u16, 0x4000].map(u16::to_le_bytes).concat()),
        [0.5, 2.0]
    );
    assert_eq!(vals("I64", i64s([-3, 7])), [-3.0, 7.0]);
    assert_eq!(
        vals("I32", [-3i32, 7].map(i32::to_le_bytes).concat()),
        [-3.0, 7.0]
    );
    assert_eq!(
        vals("I16", [-3i16, 7].map(i16::to_le_bytes).concat()),
        [-3.0, 7.0]
    );
    // The largest numbers of these would be negative with a sign.
    let most = [2f64.powi(16) - 1.0, 2f64.powi(31), 2f64.powi(63)];
    assert_eq!(
        vals("U16", [7, u16::MAX].map(u16::to_le_bytes).concat()),
        [7.0, most[0]]
    );
    assert_eq!(
        vals("U32", [7, 1 << 31].map(u32::to_le_bytes).concat()),
        [7.0, most[1]]
    );
    assert_eq!(
        vals("U64", [7, 1 << 63].map(u64::to_le_bytes).concat()),
        [7.0, most[2]]
    );
    assert_eq!(vals("I8", vec![0xff, 7]), [-1.0, 7.0]);
    assert_eq!(vals("U8", vec![0xff, 7]), [7.0, 255.0]);
    assert_eq!(vals("BOOL", vec![1, 0]), [0.0, 1.0]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// f32 has no 16777217, so a column of whole numbers that needs it stops.
#[test]
fn whole_numbers_that_f32_rounds_are_refused() {
    let dir = dir("rounds");
    let src = numbered(1).replace("100", "1");
    let run = |last: i64| {
        for file in ["train.safetensors", "val.safetensors"] {
            write(&dir.join(file), &[("y", "I64", vec![2], i64s([7, last]))]);
        }
        let t = Trainer::new(&frugl_front::compile(&src).unwrap(), &dir, None)?;
        let run = t.run::<f64>(RunOptions::new(2, 0), |_| {});
        run.map(|r| r.losses.into_iter().fold(0.0, f64::max))
    };
    assert_eq!(run(16777216), Ok(16777216.0));
    assert_eq!(run(16777218), Ok(16777218.0));
    let e = run(16777217).unwrap_err();
    assert!(
        e.contains("row 1 of `y`, counted from 0, holds 16777217, which f32 rounds"),
        "{e}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A number above 2^24 in a program is compared as it is written, where f32
/// has only every second one. The f32 interpreter says so.
#[test]
fn a_program_tells_large_numbers_apart() {
    let dir = dir("large");
    let src = program(
        "who: i32[B], y: f32[B]",
        "mean((where(batch.who == 16777217, 1.0, 0.0) + model.w * 0.0 - batch.y) ** 2)",
        "",
    )
    .replace("model M {", "model M {\n  param w: f32 = ones;");
    let who = (0..32).map(|i| 16777216 + i % 3);
    let y = (0..32).map(|i| (i % 3 == 1) as u8 as f32);
    for file in ["train.safetensors", "val.safetensors"] {
        let who = ("who", "I64", vec![32], i64s(who.clone()));
        write(
            &dir.join(file),
            &[who, ("y", "F32", vec![32], f32s(y.clone()))],
        );
    }
    let t = trainer(&src, &dir);
    let o = RunOptions::new(2, 0);
    let run = t.run::<f64>(o.clone(), |_| {}).unwrap();
    assert_eq!(run.losses, [0.0, 0.0]);
    let e = t.run::<f32>(o.clone(), |_| {}).err().unwrap();
    assert!(
        e.contains("16777217, which the interpreter in f32 would round"),
        "{e}"
    );
    if have_cc() {
        for own_kernels in [false, true] {
            let c = COptions {
                own_kernels,
                ..portable()
            };
            let run = t.run_c(&t.build_c(&c).unwrap(), o.clone(), |_| {});
            assert_eq!(run.unwrap().losses, [0.0, 0.0], "{own_kernels}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A program that picks with a part of a column checks that part before the
/// run: of a slice, also of a turned column, and of two that are joined. The
/// rest may hold any number.
#[test]
fn a_part_of_a_column_is_checked_before_the_run() {
    let dir = dir("part");
    let src = numbered(2)
        .replace(
            "param w",
            "param large: f32[9] = ones; param small: f32[4] = ones; param w",
        )
        .replace("batch y: f32[2]", "batch y: i32[2, 3]");
    let new = |loss: &str| {
        let m = frugl_front::compile(&src.replace("mean(batch.y)", loss)).unwrap();
        Trainer::new(&m, &dir, None)
    };
    let file = |file: &str, v: [i64; 6]| {
        write(&dir.join(file), &[("y", "I64", vec![2, 3], i64s(v))]);
    };
    // The first place of a row picks from 9 rows and the others from 4.
    let sliced = "mean(model.large[batch.y]) + mean(model.small[batch.y[:, 1:3].T])";
    let turned = "mean(model.large[batch.y]) + mean(model.small[batch.y.reshape(2, 3, 1).permute(1, 2, 0)[1:3]])";
    let joined = "mean(model.large[batch.y]) \
                  + mean(model.small[concat(batch.y[:, 1:3], batch.y[:, 1:3], axis = 1)[:, 1:4]])";
    // Each row picks with another place in a batch, so the step checks it.
    let by_row = "mean(model.small[batch.y[0, 1:3]]) + mean(model.small[batch.y[1:2, 0:1]])";
    file("val.safetensors", [0; 6]);
    for loss in [sliced, turned, joined] {
        file("train.safetensors", [8, 1, 2, 5, 3, 0]);
        let t = new(loss).unwrap();
        t.run::<f32>(RunOptions::new(2, 0), |_| {}).unwrap();
        for (bad, what) in [
            ([0, 1, 2, 0, 3, 4], "4, but param `small` has 4 rows"),
            ([0, 1, 2, 9, 3, 0], "9, but param `large` has 9 rows"),
            ([0, 1, 2, 0, 3, 9], "9, but param `small` has 4 rows"),
        ] {
            file("train.safetensors", bad);
            let e = new(loss).err().unwrap();
            let want = format!("row 1 of `y`, counted from 0, holds {what}");
            assert!(e.contains(&want), "{loss}: {e}");
        }
    }
    file("train.safetensors", [0, 0, 0, 0, 0, 7]);
    let e = new(by_row)
        .unwrap()
        .run::<f32>(RunOptions::new(9, 0), |_| {});
    let e = e.err().unwrap();
    assert!(e.contains(" of `train`, counted from 0: "), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A number that the program computes from a column is checked by the step.
/// Its error names the step and the rows, also in a later pass, and that of an
/// evaluation the rows of the batch.
#[test]
fn a_computed_pick_names_the_rows_of_its_batch() {
    let dir = dir("computed");
    let src = numbered(2)
        .replace("param w", "param table: f32[4] = ones; param w")
        .replace("mean(batch.y)", "mean(model.table[(batch.y * 2.0) as i32])");
    let one = |file: &str, y: [f32; 6]| {
        write(&dir.join(file), &[("y", "F32", vec![6], f32s(y))]);
    };
    one("val.safetensors", [0.0; 6]);
    one("train.safetensors", [0.0; 6]);
    let good = trainer(&src, &dir);
    let run = good.run::<f32>(RunOptions::new(4, 0), |_| {}).unwrap();
    let ck = good.checkpoint(run.env, 4).unwrap();
    // A program that prints its rows draws row 4 with row 1 in step 6, the last
    // one of the second pass.
    one("train.safetensors", [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]);
    let shown = trainer(&numbered(2), &dir).run::<f32>(RunOptions::new(6, 0), |_| {});
    assert_eq!(shown.unwrap().losses[3..], [3.0, 8.0, 4.5]);
    one("train.safetensors", [0.0, 0.0, 0.0, 0.0, 5.0, 0.0]);
    let t = trainer(&src, &dir);
    let go_on = || RunOptions {
        resume: Some(ck.clone()),
        ..RunOptions::new(2, 0)
    };
    let places = |e: String| {
        assert!(e.contains("] of `train`, counted from 0: "), "{e}");
        let rows = ["step 6 on the rows [1, 4]", "step 6 on the rows [4, 1]"];
        assert!(rows.iter().any(|r| e.starts_with(r)), "{e}");
    };
    places(t.run::<f32>(go_on(), |_| {}).err().unwrap());
    if have_cc() {
        let c = t.build_c(&portable()).unwrap();
        places(t.run_c(&c, go_on(), |_| {}).err().unwrap());
    }
    // Two devices draw both batches of a step before they run them. The error
    // names the rows of the one that failed, as on one device.
    let two = src.replace("  steps ", "  accumulate 2;\n  steps ");
    for bad in (0..6).filter(|_| have_cc()) {
        let y = std::array::from_fn(|i| if i == bad { 5.0 } else { 0.0 });
        one("train.safetensors", y);
        let [first, second] = [1, 2].map(|devices| {
            let mut t = trainer(&two, &dir);
            t.devices = devices;
            let c = t.build_c(&portable()).unwrap();
            let run = t.run_c(&c, RunOptions::new(2, 0), |_| {});
            run.err().unwrap()
        });
        assert!(
            first.contains(&format!("{bad}] of `train`")) || first.contains(&format!("[{bad}, "))
        );
        assert_eq!(first, second.replace("GPU 1: ", ""));
    }
    one("train.safetensors", [0.0; 6]);
    one("val.safetensors", [0.0, 0.0, 0.0, 0.0, 0.0, 5.0]);
    let e = trainer(&src, &dir).run::<f32>(RunOptions::new(7, 0), |_| {});
    let e = e.err().unwrap();
    assert!(e.starts_with("eval on the rows ["), "{e}");
    assert!(e.contains("5] of `val`, counted from 0: "), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run that goes on after its file got more rows reads all of them, each
/// once in a pass.
#[test]
fn a_resumed_run_reads_the_rows_that_were_added() {
    let dir = dir("grown");
    let rows = |n: usize| {
        let y = (0..n).map(|i| i as f32);
        write(
            &dir.join("train.safetensors"),
            &[("y", "F32", vec![n], f32s(y))],
        );
    };
    write(
        &dir.join("val.safetensors"),
        &[("y", "F32", vec![1], f32s([0.0]))],
    );
    rows(3);
    let t = trainer(&numbered(1), &dir);
    let run = t.run::<f32>(RunOptions::new(5, 0), |_| {}).unwrap();
    let ck = t.checkpoint(run.env, 5).unwrap();
    rows(5);
    let go_on = RunOptions {
        resume: Some(ck),
        ..RunOptions::new(5, 0)
    };
    let mut read = trainer(&numbered(1), &dir)
        .run::<f32>(go_on, |_| {})
        .unwrap()
        .losses;
    read.sort_by(f64::total_cmp);
    assert_eq!(read, [0.0, 1.0, 2.0, 3.0, 4.0]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Batches of the held-out rows are spread evenly over their file.
#[test]
fn eval_spreads_its_batches_over_the_file() {
    let dir = dir("spread");
    let src = numbered(1).replace("batches 5", "batches 2");
    let one = |file: &str, y: Vec<f32>| {
        write(&dir.join(file), &[("y", "F32", vec![y.len()], f32s(y))]);
    };
    one("train.safetensors", vec![1.0; 7]);
    // Rows 0 and 5 of 10.
    let y = |i| [100.0, 0.0, 0.0, 0.0, 0.0, 300.0, 0.0, 0.0, 0.0, 0.0][i];
    one("val.safetensors", (0..10).map(y).collect());
    let mut vals = Vec::new();
    let t = trainer(&src, &dir);
    t.run::<f32>(RunOptions::new(7, 0), |l| vals.extend(l.val))
        .unwrap();
    assert_eq!(vals, [200.0]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A column may end in `_`, which C names of the step used to grow by.
#[test]
fn a_column_may_end_in_an_underscore() {
    if !have_cc() {
        return;
    }
    let dir = dir("underscore");
    let src = numbered(2)
        .replace("batch y:", "batch y_:")
        .replace("batch.y", "batch.y_");
    fill(&dir.join("train.safetensors"), &src, 8);
    fill(&dir.join("val.safetensors"), &src, 8);
    let t = trainer(&src, &dir);
    let c = t.build_c(&portable()).unwrap();
    let native = t.run_c(&c, RunOptions::new(4, 0), |_| {}).unwrap().losses;
    let run = t.run::<f32>(RunOptions::new(4, 0), |_| {}).unwrap();
    assert_eq!(native, run.losses);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A file that does not fit the program fails before the run and the error
/// names the file, the column, the row and what to write.
#[test]
fn wrong_files_say_what_to_write() {
    let dir = dir("wrong");
    let (_, columns, _) = TASKS[0];
    let src = program(columns, TASKS[0].2, "");
    let m = frugl_front::compile(&src).unwrap();
    let path = dir.join("train.safetensors");
    let error = || match Trainer::new(&m, &dir, None) {
        Ok(_) => panic!("expected an error"),
        Err(e) => {
            let file = format!("{}: ", path.display());
            let e = e.strip_prefix(&file).map(str::to_string).unwrap_or(e);
            e.lines().next().unwrap().to_string()
        }
    };
    let text = |v: i64| ("text", "I64", vec![3, 5], i64s((0..15).map(|i| i * v)));
    let label = |v: [i64; 3]| ("label", "I64", vec![3], i64s(v));
    fill(&dir.join("val.safetensors"), &src, 9);
    let cases: Vec<(Vec<Column>, &str)> = vec![
        (vec![], "no column `text`, the file is empty"),
        (
            vec![text(1)],
            "no column `label`, the file has \"text\" (I64[3, 5]). Name one of them in the \
             `batch` clause or write the file again with `label`",
        ),
        (
            vec![("text", "I64", vec![3, 4], i64s(0..12)), label([0; 3])],
            "column `text` has the shape [3, 4], but the program reads `i32[B, 5]`. Write rows of \
             that shape to the file or change the program to read `text: i32[B, 4]`",
        ),
        (
            vec![text(1), ("label", "I64", vec![3, 1], i64s([0; 3]))],
            "column `label` has the shape [3, 1], but the program reads `i32[B]`. Write \
             `label.reshape(-1)` to the file",
        ),
        (
            vec![text(1), ("label", "I64", vec![], i64s([0]))],
            "column `label` has the shape [], but the program reads `i32[B]`. Write an array with \
             a row for each example to the file",
        ),
        (
            vec![text(1), ("label", "I64", vec![2], i64s([0; 2]))],
            "`text` has 3 rows and `label` has 2, but every column needs one row for each example",
        ),
        (
            vec![text(1), ("label", "I64", vec![4], i64s([0; 4]))],
            "`text` has 3 rows and `label` has 4, but every column needs one row for each example",
        ),
        (
            vec![
                ("text", "I64", vec![0, 5], vec![]),
                ("label", "I64", vec![0], vec![]),
            ],
            "the columns have no rows",
        ),
        (
            vec![text(1), ("label", "F32", vec![3], f32s([0.0; 3]))],
            "column `label` is F32, but the program reads it as i32. Write \
             `label.astype(\"int32\")` to the file, or read it as f32",
        ),
        (
            vec![text(1), ("label", "C64", vec![3], vec![0; 24])],
            "column `label` is C64, write `label.astype(\"int32\")` to the file",
        ),
        (
            vec![text(1), label([0, 2, 3])],
            "row 2 of `label`, counted from 0, holds 3, but `cross_entropy` has 3 classes. Write \
             a number from 0 to 2",
        ),
        (
            vec![text(1), label([0, -100, 3])],
            "row 1 of `label`, counted from 0, holds -100, but `cross_entropy` has 3 classes. \
             Write a number from 0 to 2",
        ),
        (
            vec![text(2), label([0; 3])],
            "row 2 of `text`, counted from 0, holds 20, but param `emb` has 20 rows. Write a \
             number from 0 to 19",
        ),
        (
            vec![text(1 << 40), label([0; 3])],
            "row 0 of `text`, counted from 0, holds 1099511627776, which does not fit i32",
        ),
    ];
    for (columns, want) in cases {
        write(&path, &columns);
        assert_eq!(error(), want);
    }

    std::fs::write(&path, [0xff; 64]).unwrap();
    assert!(
        error().contains("Is this a safetensors file?"),
        "{}",
        error()
    );
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        error(),
        format!("cannot find the data file {}", path.display())
    );

    // A float column says where a value is no number.
    let src = numbered(1);
    let m = frugl_front::compile(&src).unwrap();
    for (v, want) in [
        (f64::NAN, "holds NaN, which no loss can use"),
        (f64::INFINITY, "holds inf, which no loss can use"),
        (1e300, "holds 1e300, which does not fit f32"),
    ] {
        let y = [0.0, 1.0, v, v].map(f64::to_le_bytes).concat();
        write(&path, &[("y", "F64", vec![4], y)]);
        let e = Trainer::new(&m, &dir, None).err().unwrap();
        let want = format!("{}: row 2 of `y`, counted from 0, {want}", path.display());
        assert!(e.starts_with(&want), "{e}");
    }

    let other = dir.join("train.npy");
    std::fs::write(&other, "").unwrap();
    let e = Trainer::new(&m, &dir, Some(&other)).err().unwrap();
    let file = other.display();
    assert!(
        e.starts_with(&format!("{file}: `columns` reads a .safetensors file.")),
        "{e}"
    );
    assert!(e.contains("save_file({\"y\": y.copy()}"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The file that trains cannot be the one that tests, under any name.
#[test]
fn a_file_that_trains_does_not_test() {
    let dir = dir("same");
    let src = numbered(1);
    for file in ["train.safetensors", "val.safetensors"] {
        fill(&dir.join(file), &src, 6);
    }
    let m = frugl_front::compile(&src).unwrap();
    // Rust compares `./a` and `a` as the same path but not this one.
    std::fs::create_dir(dir.join("sub")).unwrap();
    let val = dir.join("sub/../val.safetensors");
    let e = Trainer::new(&m, &dir, Some(&val)).err().unwrap();
    assert!(
        e.contains("the program trains on this file, so its rows test nothing"),
        "{e}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A program with columns has no text to write and says so.
#[test]
fn a_model_of_columns_writes_no_text() {
    let m = frugl_front::compile(&numbered(1)).unwrap();
    let t = Trainer::for_model(&m, Path::new("no-such-dir"), None).unwrap();
    let e = t.check_logits().unwrap_err();
    assert!(e.starts_with("the program reads `columns`"), "{e}");
}

/// The program that docs/train-on-numbers.md gives for a CSV table trains.
#[test]
fn the_program_of_the_guide_trains() {
    let guide = include_str!("../../../docs/train-on-numbers.md");
    let part = (guide.split("### From a CSV table to a model\n").nth(1)).unwrap();
    let src = part.split("```frugl\n").nth(1).unwrap();
    // The labels of `fill` have three classes.
    let src = (src.split("```").next().unwrap()).replace("K = 2;", "K = 3;");
    let dir = dir("guide");
    for file in ["train.safetensors", "test.safetensors"] {
        fill(&dir.join(file), &src, 256);
    }
    let t = trainer(&src, &dir);
    let mut vals = Vec::new();
    let log = |l: &frugl_train::Log| {
        assert_eq!(l.tokens, 64, "the rows of a step");
        vals.extend(l.val);
    };
    t.run::<f32>(RunOptions::new(200, 0), log).unwrap();
    assert!(vals[1] < vals[0], "{vals:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}
