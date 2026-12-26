//! Eleven programs whose loss breaks, as people write them. A run of each
//! stops at the first loss that is not finite, the steps before it give the
//! same bits when they run again, and [`Trainer::explain`] names the line to
//! change and the row of data that broke it. On the C step and on the CUDA
//! step compiled as C.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{COptions, Device, RunOptions, Trainer};
use std::path::{Path, PathBuf};
use tools::have_cc;

const B: usize = 32;
const F: usize = 8;
const ROWS: usize = 256;
/// The row of the data that is broken on purpose, where there is one.
const BAD: usize = 100;

/// The head of every program and the clauses of its train block that all
/// share.
fn program(body: &str, data: &str, batch: &str, loss: &str, optimizer: &str) -> String {
    format!(
        "const B = {B};  const F = {F};
{body}
optimizer SGD(lr: f32) {{
  step(p, g, t) {{
    p = p - lr * g;
  }}
}}

train broken {{
  model     M;
  data      train = columns(\"{data}\");
  batch     {batch};
  loss      {loss};
  optimizer {optimizer};
  steps     300;
}}
"
    )
}

/// A program, the text of the line that breaks it and the row of data
/// that does, if one does.
struct Case {
    name: &'static str,
    src: String,
    line: &'static str,
    row: Option<usize>,
}

fn cases() -> Vec<Case> {
    let xy = "x: f32[B, F], y: f32[B]";
    let sq = "mean((forward(model, batch.x) - batch.y) ** 2)";
    vec![
        Case {
            name: "log of 0",
            src: program(
                "model M { param w: f32[F, 1] = normal(0.1); param b: f32 = zeros; }
fn sigmoid[..S](x: f32[..S]) -> f32[..S] { return 0.5 + 0.5 * tanh(0.5 * x); }
fn bce(p: f32[B], y: f32[B]) -> f32 {
  return mean(-(y * log(p) + (1.0 - y) * log(1.0 - p)));
}",
                "classes.safetensors",
                xy,
                "bce(sigmoid(reshape(batch.x @ model.w, B) + model.b), batch.y)",
                "AdamW(lr = 0.5)",
            ),
            line: "log(1.0 - p)",
            row: None,
        },
        Case {
            name: "a division by a sum that can be 0",
            src: program(
                "model M { param a: f32[F, 16] = normal(0.5); param out: f32[F, 1] = normal(0.1); }
fn forward(m: M, x: f32[B, F]) -> f32[B] {
  let w = max(x @ m.a, 0.0);
  let att = w / sum(w, -1, keep);
  return reshape(((att @ m.a.T) * x) @ m.out, B);
}",
                "zero_row.safetensors",
                xy,
                sq,
                "AdamW(lr = 1e-2)",
            ),
            line: "w / sum(w, -1, keep)",
            row: Some(BAD),
        },
        Case {
            name: "a learning rate too high",
            src: program(
                "model M { param w1: f32[32, F] = normal(0.3); param b1: f32[32] = zeros;
  param w2: f32[1, 32] = normal(0.3); }
fn forward(m: M, x: f32[B, F]) -> f32[B] {
  return reshape(linear(max(linear(x, m.w1) + m.b1, 0.0), m.w2), B);
}",
                "values.safetensors",
                xy,
                sq,
                "SGD(lr = 0.5)",
            ),
            line: "optimizer SGD(lr = 0.5)",
            row: None,
        },
        Case {
            name: "an overflow of f16",
            src: program(
                "model M { param w: f32[F, 1] = normal(0.1); }
fn forward(m: M, x: f32[B, F]) -> f32[B] { return reshape(x @ m.w, B); }
fn sq_error(e: f32[B]) -> f32[B] {
  let sq = (e * e) as f16;
  return sq as f32;
}",
                "prices.safetensors",
                xy,
                "mean(sq_error(forward(model, batch.x) - batch.y))",
                "AdamW(lr = 1e-3)",
            ),
            line: "(e * e) as f16",
            row: None,
        },
        Case {
            name: "a bad row of data",
            src: program(
                "model M { param w: f32[F, 1] = zeros; }
fn forward(m: M, x: f32[B, F]) -> f32[B] { return reshape(x @ m.w, B); }",
                "huge_row.safetensors",
                xy,
                sq,
                "AdamW(lr = 1e-2)",
            ),
            line: "loss      mean(",
            row: Some(BAD),
        },
        Case {
            name: "a missing mask",
            src: program(
                "const T = 4;
model M { param q: f32[F] = normal(0.3); param w: f32[F, 1] = normal(0.1); }
fn forward(m: M, x: f32[B, T, F], n: i32[B]) -> f32[B] {
  let s = reshape(x @ reshape(m.q, F, 1), B, T);
  let keep = reshape(arange(T), 1, T) * ones(B, T) < reshape(n as f32, B, 1);
  let p = softmax(where(keep, s, -1.0 / 0.0));
  return reshape(reshape(reshape(p, B, 1, T) @ x, B, F) @ m.w, B);
}",
                "lengths.safetensors",
                "x: f32[B, T, F], n: i32[B], y: f32[B]",
                "mean((forward(model, batch.x, batch.n) - batch.y) ** 2)",
                "AdamW(lr = 1e-2)",
            ),
            line: "softmax(where(",
            row: Some(BAD),
        },
        Case {
            name: "a wrong init",
            src: program(
                "const H = 256;  const L = 20;
model M {
  param inp: f32[H, F] = normal(0.3);
  param hid: f32[L, H, H] = normal(1.0);
  param out: f32[1, H] = normal(0.05);
}
fn forward(m: M, x: f32[B, F]) -> f32[B] {
  var h = linear(x, m.inp);
  for l in 0..L {
    h = max(linear(h, m.hid[l]), 0.0);
  }
  return reshape(linear(h, m.out), B);
}",
                "values.safetensors",
                xy,
                sq,
                "AdamW(lr = 1e-3)",
            ),
            line: "param hid",
            row: None,
        },
        Case {
            name: "a norm without epsilon",
            src: program(
                "model M { param g: f32[F] = ones; param w: f32[F, 1] = normal(0.1); }
fn norm(x: f32[B, F], g: f32[F]) -> f32[B, F] {
  let xc = x - mean(x, -1, keep);
  let var = mean(xc * xc, -1, keep);
  return xc * rsqrt(var) * g;
}
fn forward(m: M, x: f32[B, F]) -> f32[B] { return reshape(norm(x, m.g) @ m.w, B); }",
                "flat_row.safetensors",
                xy,
                sq,
                "AdamW(lr = 1e-2)",
            ),
            line: "rsqrt(var)",
            row: Some(BAD),
        },
        Case {
            name: "an infinity that harms nothing before the one that does",
            src: program(
                "model M { param a: f32[F, 16] = normal(0.5); param out: f32[F, 1] = normal(0.1); }
fn forward(m: M, x: f32[B, F]) -> f32[B] {
  let gate = min(exp(x * 1000.0), 1.0);
  let w = max(x @ m.a, 0.0);
  let att = w / sum(w, -1, keep);
  return reshape(((att @ m.a.T) * x * gate) @ m.out, B);
}",
                "zero_row.safetensors",
                xy,
                sq,
                "AdamW(lr = 1e-2)",
            ),
            line: "w / sum(w, -1, keep)",
            row: Some(BAD),
        },
        Case {
            name: "a pick from a table with other infinities",
            src: program(
                "model M { param b: f32 = zeros; }
fn forward(m: M, x: f32[B, F], n: i32[B]) -> f32[B] {
  let lp = log(max(x, 0.0));
  return reshape(lp, B * F)[(arange(B) * F + n as f32) as i32] + m.b;
}",
                "picks.safetensors",
                "x: f32[B, F], n: i32[B], y: f32[B]",
                "mean((forward(model, batch.x, batch.n) - batch.y) ** 2)",
                "AdamW(lr = 1e-2)",
            ),
            line: "log(max(x, 0.0))",
            row: Some(BAD),
        },
        Case {
            name: CHANNELS,
            src: program(
                "model M { param a: f32[F, B] = zeros; param out: f32[B, 1] = normal(0.1); }
fn forward(m: M, x: f32[B, F]) -> f32[B] {
  let h = x @ m.a;
  let power = mean(h * h, 0);
  return reshape((h * rsqrt(power)) @ m.out, B);
}",
                "values.safetensors",
                xy,
                sq,
                "AdamW(lr = 1e-2)",
            ),
            line: "rsqrt(power)",
            row: None,
        },
    ]
}

/// The case whose broken value belongs to no row of the data, though its
/// shape is that of a column.
const CHANNELS: &str = "a channel of zeros";

/// `n` values drawn from a normal distribution with a fixed seed.
fn normal(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut uniform = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u, v) = (uniform(), uniform());
            ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
        })
        .collect()
}

/// Writes the data files of every case to `dir`.
fn write_data(dir: &Path) {
    let x = normal(ROWS * F, 1);
    let w = normal(F, 2);
    let y: Vec<f32> = (0..ROWS)
        .map(|r| (0..F).map(|i| x[r * F + i] * w[i]).sum())
        .collect();
    let classes: Vec<f32> = (0..ROWS).map(|r| (x[r * F] > 0.0) as u8 as f32).collect();
    let with_row = |v: f32| {
        let mut x = x.clone();
        x[BAD * F..][..F].fill(v);
        x
    };
    let mut huge = x.clone();
    huge[BAD * F + 3] = 1e30;
    let scaled = |v: &[f32]| v.iter().map(|a| a * 300.0).collect::<Vec<_>>();
    let xy = |x: &[f32], y: &[f32]| vec![("x", vec![ROWS, F], f32s(x)), ("y", vec![ROWS], f32s(y))];
    let files = [
        ("classes", xy(&x, &classes)),
        ("values", xy(&x, &y)),
        ("zero_row", xy(&with_row(0.0), &y)),
        ("flat_row", xy(&with_row(2.5), &y)),
        ("huge_row", xy(&huge, &y)),
        ("prices", xy(&scaled(&x), &scaled(&y))),
    ];
    for (name, columns) in files {
        write(&dir.join(format!("{name}.safetensors")), &columns, &[]);
    }
    // The picked value of a row is 1, and 0 in the bad one.
    let mut x = x;
    let n: Vec<i64> = (0..ROWS).map(|r| (r % F) as i64).collect();
    for r in 0..ROWS {
        x[r * F + r % F] = if r == BAD { 0.0 } else { 1.0 };
    }
    write(&dir.join("picks.safetensors"), &xy(&x, &y), &[("n", n)]);
    let t = 4;
    let seq = normal(ROWS * t * F, 3);
    let n: Vec<i64> = (0..ROWS)
        .map(|r| if r == BAD { 0 } else { 1 + r as i64 % 4 })
        .collect();
    let y: Vec<f32> = (0..ROWS).map(|r| seq[r * t * F]).collect();
    let columns = [
        ("x", vec![ROWS, t, F], f32s(&seq)),
        ("y", vec![ROWS], f32s(&y)),
    ];
    write(&dir.join("lengths.safetensors"), &columns, &[("n", n)]);
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Writes a safetensors file of the f32 columns `floats` and the i64
/// columns `ints`.
fn write(path: &Path, floats: &[(&str, Vec<usize>, Vec<u8>)], ints: &[(&str, Vec<i64>)]) {
    let (mut head, mut data) = (Vec::new(), Vec::<u8>::new());
    let ints = ints.iter().map(|(name, v)| {
        let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        (*name, vec![v.len()], bytes, "I64")
    });
    let floats = floats
        .iter()
        .map(|(n, s, b)| (*n, s.clone(), b.clone(), "F32"));
    for (name, shape, bytes, dtype) in floats.chain(ints) {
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

fn dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-broke-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The 1-based line of `src` that holds `text`.
fn line_of(src: &str, text: &str) -> usize {
    let at = src
        .find(text)
        .unwrap_or_else(|| panic!("no `{text}` in\n{src}"));
    src[..at].matches('\n').count() + 1
}

/// Runs `case` on `device` for 300 steps, runs the steps before the first
/// loss that broke again, and checks the place and the row that explain
/// names.
fn check(case: &Case, dir: &Path, device: Device) {
    let m = frugl_front::compile(&case.src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t.frugl", &case.src)));
    let mut t = Trainer::new(&m, dir, None).unwrap();
    if device == Device::Cpu {
        t.fit(None).unwrap();
    }
    let options = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_native(&options, device, || {}).unwrap();
    let seed = 1;
    let mut losses = t
        .train_c(&c, RunOptions::new(300, seed), |_| {})
        .unwrap()
        .losses;
    let what = format!("{} on {device:?}", case.name);
    let broke = losses.iter().position(|l| !l.is_finite());
    let k = broke.unwrap_or_else(|| panic!("{what}: {losses:?}")) as u64 + 1;
    losses.truncate(k as usize);

    let from = k.saturating_sub(2);
    let mut again = t
        .train_c(&c, RunOptions::new(from, seed), |_| {})
        .unwrap()
        .into_run();
    let same = again
        .losses
        .iter()
        .zip(&losses)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(same, "{what}: the steps before gave other losses");
    let d = t
        .explain(
            &mut again.env,
            seed,
            from,
            k,
            &losses,
            &case.src,
            &|| Ok(()),
        )
        .unwrap();
    let report = d.render("t.frugl", &case.src);
    let (line, _) = frugl_front::line_col(&case.src, d.span.lo as usize);
    assert_eq!(line, line_of(&case.src, case.line), "{what}:\n{report}");
    if let Some(row) = case.row {
        let named = format!("row {row} of `train`");
        assert!(report.contains(&named), "{what}:\n{report}");
    }
    if case.name == CHANNELS {
        assert!(!report.contains("of `train`"), "{what}:\n{report}");
    }
    eprintln!("{what}:\n{report}");
}

#[test]
fn eleven_broken_programs_name_their_line() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = dir();
    write_data(&dir);
    for case in cases() {
        for device in [Device::Cpu, Device::CudaEmulated] {
            check(&case, &dir, device);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Params that became NaN pick a row that does not exist. The run ends as one
/// that broke its params and not with an index out of range.
#[test]
fn a_row_picked_with_nan_ends_the_run_as_broken() {
    let dir = std::env::temp_dir().join(format!("frugl-broke-nan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    write_data(&dir);
    let src = program(
        "model M { param w: f32[F, 1] = normal(0.1); }
fn forward(m: M, x: f32[B, F]) -> f32[B] {
  let row = sum(where(m.w == m.w, 0.0, 99.0)) as i32;
  return reshape(x @ m.w, B) + m.w[row];
}",
        "classes.safetensors",
        "x: f32[B, F], y: f32[B]",
        "mean((forward(model, batch.x) - batch.y) ** 2)",
        "Bad(lr = 0.01)",
    ) + "
optimizer Bad(lr: f32) { step(p, g, t) { p = p - lr * g + 0.0 * log((t - 3.0) * (t - 3.0)); } }
";
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t.frugl", &src)));
    let mut t = Trainer::new(&m, &dir, None).unwrap();
    let run = t.run::<f32>(RunOptions::new(8, 1), |_| {}).unwrap();
    assert_eq!(run.losses.len(), 3);
    assert!(run.losses.iter().all(|l| l.is_finite()) && t.is_broken(&run.env));
    if have_cc() {
        t.fit(None).unwrap();
        let options = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = t.build_native(&options, Device::Cpu, || {}).unwrap();
        let mut run = t.train_c(&c, RunOptions::new(8, 1), |_| {}).unwrap();
        assert!(run.losses.len() == 3 && run.is_broken());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
