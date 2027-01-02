//! `frugl predict` with a program that reads columns: what the model gives for
//! each row of a file.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_codegen_c::new_temp_dir;
use frugl_train::safetensors::SafeTensors;
use std::path::Path;
use std::process::Command;
use tools::have_cc;

/// A loss with a weight for each row and dropout in the model.
const WEIGHTED: &str = "
const B = 8; const F = 3; const H = 16;
model Net {
  param emb: f32[5, H] = normal(0.5);
  param a: f32[H, F] = normal(0.5);
  param b: f32[2, H] = normal(0.5);
}
fn forward(m: Net, x: f32[B, F], kind: i32[B]) -> f32[B, 2] {
  let h = dropout(tanh(linear(x, m.a) + m.emb[kind]), 0.5);
  return linear(h, m.b);
}
train net {
  model Net;
  data train = columns(\"train.safetensors\"), val = columns(\"val.safetensors\");
  batch x: f32[B, F], y: f32[B, 2], kind: i32[B], weight: f32[B];
  loss mean(abs(forward(model, batch.x, batch.kind) - batch.y) * reshape(batch.weight, B, 1));
  optimizer AdamW(lr = 1e-2);
  steps 20;
  eval every 20 on val batches 3;
}
";

/// Numbers that look random, from -1 to 1.
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed;
    let next = |_| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    (0..n).map(next).collect()
}

/// The columns of `rows` rows that `WEIGHTED` reads.
struct Rows {
    x: Vec<f32>,
    y: Vec<f32>,
    kind: Vec<i32>,
    weight: Vec<f32>,
}

impl Rows {
    fn new(rows: usize) -> Rows {
        Rows {
            x: noise(rows * 3, 1),
            y: noise(rows * 2, 2),
            kind: (0..rows as i32).map(|r| r * 7 % 5).collect(),
            weight: noise(rows, 3).iter().map(|w| w + 1.5).collect(),
        }
    }

    /// Writes those of `names`.
    fn write(&self, path: &Path, names: &[&str]) {
        let n = self.kind.len();
        let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (mut head, mut data) = (Vec::new(), Vec::new());
        for &name in names {
            let (dtype, shape, bytes) = match name {
                "x" => ("F32", vec![n, 3], floats(&self.x)),
                "y" => ("F32", vec![n, 2], floats(&self.y)),
                "weight" => ("F32", vec![n], floats(&self.weight)),
                _ => {
                    let bytes = self.kind.iter().flat_map(|x| x.to_le_bytes());
                    ("I32", vec![n], bytes.collect())
                }
            };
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
}

fn frugl(dir: &Path, args: &[&str]) -> (bool, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
    let out = (c.args(args).current_dir(dir))
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .output()
        .unwrap();
    let text = [out.stdout, out.stderr].map(|t| String::from_utf8(t).unwrap());
    (out.status.success(), text.concat())
}

fn works(dir: &Path, args: &[&str]) -> String {
    let (ok, text) = frugl(dir, args);
    assert!(ok, "{args:?}: {text}");
    text
}

/// The shape and the values that `frugl predict` writes for `file` with `more`.
fn predict(dir: &Path, file: &str, more: &[&str]) -> (Vec<usize>, Vec<f32>) {
    let args = [
        "predict",
        "net.frugl",
        "--load",
        "net.ck",
        file,
        "-o",
        "out.safetensors",
    ];
    works(dir, &[&args[..], more].concat());
    let mut st = SafeTensors::open(&dir.join("out.safetensors")).unwrap();
    assert_eq!(st.tensors.len(), 1);
    let t = st.get("predicted").unwrap().clone();
    let values = st.read(&t).unwrap();
    (t.shape, values)
}

/// The rows that the model never saw get the same bits from C and from the
/// interpreter, whatever their number is, and need no column of the loss.
#[test]
fn every_row_gets_what_the_model_gives() {
    let dir = new_temp_dir("predict").unwrap();
    std::fs::write(dir.join("net.frugl"), WEIGHTED).unwrap();
    let all = ["x", "y", "kind", "weight"];
    Rows::new(40).write(&dir.join("train.safetensors"), &all);
    let val = Rows::new(24);
    val.write(&dir.join("val.safetensors"), &all);
    let text = works(
        &dir,
        &[
            "train",
            "net.frugl",
            "--backend",
            "interp",
            "--save",
            "net.ck",
        ],
    );
    let interp = |file: &str| predict(&dir, file, &["--backend", "interp"]);
    let (shape, want) = interp("val.safetensors");
    assert_eq!(shape, [24, 2]);

    // The loss that `frugl train` prints for the same rows at the end.
    let errors = want.iter().zip(&val.y).enumerate();
    let loss = errors.map(|(i, (z, y))| (z - y).abs() * val.weight[i / 2]);
    let loss = format!("val {:.4}", loss.sum::<f32>() / 48.0);
    assert!(text.contains(&loss), "{loss}: {text}");

    // The first rows of a file get the same, also if they fill no batch.
    for rows in [1, 5, 8, 19] {
        let new = Rows::new(rows);
        new.write(&dir.join("new.safetensors"), &["kind", "x"]);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (shape, got) = interp("new.safetensors");
        assert_eq!(shape, [rows, 2]);
        assert_eq!(bits(&got), bits(&want[..rows * 2]));
        if have_cc() {
            let c = predict(
                &dir,
                "new.safetensors",
                &["--backend", "c", "--portable-gemm"],
            );
            assert_eq!(c.0, shape);
            assert_eq!(bits(&c.1), bits(&got));
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn wrong_rows_say_what_to_write() {
    let dir = new_temp_dir("predict").unwrap();
    std::fs::write(dir.join("net.frugl"), WEIGHTED).unwrap();
    let mut rows = Rows::new(9);
    for file in ["train", "val", "rows"] {
        let path = dir.join(format!("{file}.safetensors"));
        rows.write(&path, &["x", "y", "kind", "weight"]);
    }
    let run = ["--backend", "interp"];
    works(
        &dir,
        &[
            &["train", "net.frugl", "--steps", "1", "--save", "net.ck"],
            &run[..],
        ]
        .concat(),
    );
    let refused = |program: &str, more: &[&str]| {
        let args = ["predict", program, "--load", "net.ck"];
        let (ok, text) = frugl(&dir, &[&args[..], &run, more].concat());
        assert!(!ok, "{text}");
        assert!(!dir.join("out.safetensors").exists());
        text
    };
    let to = ["new.safetensors", "-o", "out.safetensors"];
    rows.write(&dir.join("new.safetensors"), &["x", "weight"]);
    let e = refused("net.frugl", &to);
    assert!(e.contains("new.safetensors: no column `kind`"), "{e}");
    assert!(e.contains("write the file again with `kind`"), "{e}");
    rows.kind[6] = 5;
    rows.write(&dir.join("new.safetensors"), &["x", "kind"]);
    let e = refused("net.frugl", &to);
    assert!(e.contains("row 6 of `kind`"), "{e}");
    assert!(e.contains("Write a number from 0 to 4"), "{e}");

    let e = refused("net.frugl", &["new.safetensors"]);
    assert!(e.contains("ROWS.safetensors -o OUT.safetensors"), "{e}");
    let e = refused("net.frugl", &["new.safetensors", "-o", "val.safetensors"]);
    assert!(e.contains("holds the data of the program"), "{e}");
    let e = refused("net.frugl", &[&to[..], &["--text", "x"]].concat());
    assert!(e.contains("--text"), "{e}");

    let product = WEIGHTED.replace(" - batch.y)", " * batch.y)");
    std::fs::write(dir.join("product.frugl"), product).unwrap();
    let e = refused("product.frugl", &to);
    assert!(
        e.contains("product.frugl: line 16: the loss compares no prediction with a column: write"),
        "{e}"
    );
    let (start, rest) = WEIGHTED.split_once("  loss ").unwrap();
    let end = rest.split_once('\n').unwrap().1;
    let one = "linear(mean(batch.x, 0, keep), model.a[0:2]) - mean(batch.y, 0, keep)";
    let mean = format!("{start}  loss mean(({one}) ** 2);\n{end}");
    std::fs::write(dir.join("mean.frugl"), mean).unwrap();
    let e = refused("mean.frugl", &to);
    assert!(
        e.contains("shape [1, 2], which has no row for each of the 8 rows of a batch"),
        "{e}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// A prediction reads the states that the run left, from a checkpoint and from
/// an export of it.
#[test]
fn predicts_with_the_states() {
    if !have_cc() {
        return;
    }
    let dir = new_temp_dir("frugl-predict-states").unwrap();
    let program = "
const B = 8;
model Net { param w: f32[2, 3] = normal(0.5); }
train net {
  model Net;
  data train = columns(\"train.safetensors\");
  batch x: f32[B, 3], y: f32[B, 2];
  state size: f32[2] = ones;
  state old = model;
  loss mean((batch.x @ model.w.T * size + 0 * batch.x @ old.w.T - batch.y) ** 2);
  optimizer AdamW(lr = 0.0);
  update size = 2 * size;
  steps 3;
}
";
    std::fs::write(dir.join("p.frugl"), program).unwrap();
    let rows = Rows::new(13);
    rows.write(&dir.join("train.safetensors"), &["x", "y"]);
    works(&dir, &["train", "p.frugl", "--save", "p.ck"]);
    let read = |file: &str, name: &str| {
        let file = std::fs::File::open(dir.join(file)).unwrap();
        let len = file.metadata().unwrap().len();
        let mut st = SafeTensors::new(file, len).unwrap();
        let t = st.get(name).unwrap().clone();
        st.read(&t).unwrap()
    };
    works(
        &dir,
        &["export", "p.frugl", "--load", "p.ck", "-o", "p.safetensors"],
    );
    let w = read("p.safetensors", "w");
    for backend in ["c", "interp"] {
        let args = ["predict", "p.frugl", "--backend", backend, "--load", "p.ck"];
        works(
            &dir,
            &[&args[..], &["train.safetensors", "-o", "o.safetensors"]].concat(),
        );
        for (i, p) in read("o.safetensors", "predicted").iter().enumerate() {
            let x = &rows.x[i / 2 * 3..][..3];
            let want: f32 = x
                .iter()
                .zip(&w[i % 2 * 3..])
                .map(|(x, w)| x * w * 8.0)
                .sum();
            assert!((p - want).abs() < 1e-5, "{backend}: {p} against {want}");
        }
    }
    let args = [
        "predict",
        "p.frugl",
        "--load",
        "p.safetensors",
        "train.safetensors",
    ];
    let (ok, e) = frugl(&dir, &[&args[..], &["-o", "o.safetensors"]].concat());
    assert!(!ok && e.contains("has no param `old.w`"), "{e}");
}
