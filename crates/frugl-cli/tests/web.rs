//! `frugl build --target web`, run in node by `web.mjs`. These tests need
//! node and a compiler that makes WebAssembly. frugl works without them, so
//! where one is missing they pass with a note, also with
//! `FRUGL_REQUIRE_TOOLS=1`. That fails only what misses a C compiler. With
//! `FRUGL_REQUIRE_WEBGPU=1`, as in webgpu.yml, they fail where one is missing.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_codegen_c::{CC, new_temp_dir};
use frugl_train::{RunOptions, TokenSampling, Trainer, Weights};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tools::have_cc;

const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/tiny/tiny.frugl"
);

/// A model of sizes that fill no whole SIMD vectors, with holes for its
/// attention, its loss and its dropout.
const SMALL: &str = "
const V = 13; const C = 20; const T = 9; const B = 3;
model Small {
  param wte: f32[V, C] = normal(0.5);
  param wpe: f32[T, C] = normal(0.2);
  param qk: f32[C, C] = normal(0.2);
  param out: f32[C, C] = normal(0.2);
}
fn forward(m: Small, idx: i32[B, T]) -> f32[B, T, V] {
  let x = m.wte[idx] + m.wpe[0:T];
  let s = tanh((x @ m.qk) @ x.T);
  let y = ATTENTION @ x;
  return dropout(x + tanh(y @ m.out), DROPOUT) @ m.wte.T;
}
optimizer AdamW(lr: f32, b1: f32 = 0.9, b2: f32 = 0.99, eps: f32 = 1e-8) {
  state m = zeros;
  state v = zeros;
  step(p, g, t) {
    m = b1 * m + (1.0 - b1) * g;
    v = b2 * v + (1.0 - b2) * g * g;
    p = p - lr * (m / (1.0 - b1 ** t)) / (sqrt(v / (1.0 - b2 ** t)) + eps);
  }
}
train small {
  model Small;
  data train = tokens(\"small.txt\", B, T);
  loss LOSS;
  optimizer AdamW(lr = 3e-3);
  steps 100;
}
";

/// The gradient of a picture that is too wide for the convolution's own kernel.
/// It runs as GEMMs on memory that the convolution has, and both ask for the one
/// block of the page.
const WIDE: &str = "
const V = 13; const T = 9; const B = 1; const W = 140000;
model Wide {
  param picture: f32[1, 1, 1, W] = normal(0.5);
  param filter: f32[1, 1, 1, 9] = normal(0.5);
  param shift: f32[1] = zeros;
  param next: f32[V, V] = normal(0.1);
}
fn forward(m: Wide, idx: i32[B, T]) -> f32[B, T, V] {
  let y = tanh(conv2d(m.picture, m.filter, m.shift));
  return y.reshape(W - 8)[0:T * V].reshape(B, T, V) + m.next[idx];
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - g / sqrt(t) * lr; } }
train wide {
  model Wide;
  data train = tokens(\"small.txt\", B, T);
  loss mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer SGD(lr = 0.5);
  steps 100;
}
";

const SOFTMAX: &str = "softmax(causal_mask(s), -1)";
/// Causal too, but frugl makes no model of one row from it.
const SUMS: &str = "(0.1 * exp(causal_mask(s)))";
const MEAN: &str = "mean(cross_entropy(forward(model, batch.idx), batch.tgt))";
/// The same loss from logits with one axis for the rows and their tokens.
const FLAT: &str = "mean(cross_entropy(forward(model, batch.idx).reshape(B * T, V), \
                    batch.tgt.reshape(B * T)))";
/// As [`FLAT`], with the rows of all first tokens before those of all second
/// ones.
const TURNED: &str = "mean(cross_entropy(forward(model, batch.idx).permute(1, 0, 2) \
                      .reshape(B * T, V), batch.tgt.permute(1, 0).reshape(B * T)))";
/// A loss that reads the logits of the last tokens only.
const LAST: &str = "mean(cross_entropy(forward(model, batch.idx)[:, T-1], batch.tgt[:, T-1]))";
const MASKED: &str = "sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.mask) \
                      / sum(batch.mask)";

fn small(attention: &str, dropout: &str, loss: &str) -> String {
    (SMALL.replace("ATTENTION", attention))
        .replace("DROPOUT", dropout)
        .replace("LOSS", loss)
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir() -> TempDir {
    TempDir(new_temp_dir("test-web").unwrap())
}

fn build(program: &Path, dir: &Path) -> Output {
    build_for("web", program, dir)
}

fn build_for(target: &str, program: &Path, dir: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_frugl"))
        .arg("build")
        .arg(program)
        .args(["--target", target, "-o"])
        .arg(dir)
        .output()
        .unwrap()
}

/// Builds `program` for the web in `dir`, or says which tool is missing.
fn built(program: &Path, dir: &Path) -> bool {
    built_for("web", program, dir)
}

const REQUIRE: &str = "FRUGL_REQUIRE_WEBGPU";

fn skip(why: &str) {
    let required = std::env::var_os(REQUIRE).is_some_and(|v| v == "1");
    assert!(!required, "{REQUIRE}=1 but {why}");
    eprintln!("skipped: {why}");
}

fn built_for(target: &str, program: &Path, dir: &Path) -> bool {
    if Command::new("node").arg("--version").output().is_err() {
        skip("no node found");
        return false;
    }
    let out = build_for(target, program, dir);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if stderr.contains("--target web needs zig or") {
        skip(&stderr);
        return false;
    }
    assert!(out.status.success(), "{stderr}");
    true
}

/// Runs `web.mjs` on the model `name` in `dir` in both builds, with the
/// model `other` there as another program. Gives the losses that the plain
/// build printed.
fn check(dir: &Path, name: &str, other: &str, about: &str) -> String {
    let mut runs = [false, true].map(|plain| {
        Command::new("node")
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/web.mjs"))
            .arg(dir.join(format!("{name}.js")))
            .arg(dir.join(format!("{other}.js")))
            .arg(dir.join(if plain { "plain" } else { "fast" }))
            .arg(format!("{{{about}, \"plain\": {plain}}}"))
            .output()
            .unwrap()
    });
    for (out, build) in runs.iter().zip(["fast", "plain"]) {
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{name}, {build}: {stderr}");
    }
    String::from_utf8(std::mem::take(&mut runs[1].stdout)).unwrap()
}

/// Resuming, seeds, refused files and predictions of small programs with a
/// mask, with dropout, with attention that has no model of one row and with
/// logits of two axes in either order.
#[test]
fn a_model_goes_on_after_a_load_as_if_it_had_never_stopped() {
    let dir = temp_dir();
    let programs = [
        ("masked", small(SOFTMAX, "0.0", MASKED)),
        ("dropped", small(SOFTMAX, "0.2", MEAN)),
        ("sums", small(SUMS, "0.0", MEAN)),
        ("flat", small(SOFTMAX, "0.0", FLAT)),
        ("turned", small(SOFTMAX, "0.0", TURNED)),
    ];
    for (name, src) in &programs {
        let p = dir.0.join(format!("{name}.frugl"));
        std::fs::write(&p, src).unwrap();
        if !built(&p, &dir.0) {
            return;
        }
    }
    let about = |masked: bool, dropout: bool| {
        format!("\"batch\": 3, \"lr\": 3e-3, \"masked\": {masked}, \"dropout\": {dropout}")
    };
    check(&dir.0, "masked", "sums", &about(true, false));
    check(&dir.0, "dropped", "masked", &about(false, true));
    check(&dir.0, "sums", "masked", &about(false, false));
    check(&dir.0, "flat", "masked", &about(false, false));
    check(&dir.0, "turned", "masked", &about(false, false));
}

/// A model that gives one answer for a whole row, as one that names a picture
/// does, learns and answers in the page like the native step.
#[test]
fn a_model_with_one_answer_for_a_row_learns_in_a_page() {
    let dir = temp_dir();
    let p = dir.0.join("last.frugl");
    std::fs::write(&p, small(SOFTMAX, "0.0", LAST)).unwrap();
    let other = dir.0.join("other.frugl");
    std::fs::write(&other, small(SOFTMAX, "0.0", MEAN)).unwrap();
    if !built(&p, &dir.0) || !built(&other, &dir.0) {
        return;
    }
    let about =
        "\"batch\": 3, \"lr\": 3e-3, \"masked\": false, \"dropout\": false, \"oneAnswer\": true";
    let web = check(&dir.0, "last", "other", about);
    let Some((losses, tensors)) = native(&dir.0, &p, "last", &[]) else {
        return;
    };
    let saved = std::fs::read(dir.0.join("plain.bytes")).unwrap();
    compare((&web, &saved), (&losses, &tensors));
}

/// The params of [`SMALL`] with their shapes.
const PARAMS: [(&str, [usize; 2]); 4] = [
    ("wte", [13, 20]),
    ("wpe", [9, 20]),
    ("qk", [20, 20]),
    ("out", [20, 20]),
];

/// Values for param `name` of [`SMALL`] that bf16 holds exactly.
fn values(name: &str, seed: usize) -> Vec<f32> {
    let k = PARAMS.iter().position(|p| p.0 == name).unwrap();
    let [rows, cols] = PARAMS[k].1;
    (0..rows * cols)
        .map(|i| ((i * 37 + i / 7 + k + seed) % 101) as f32 / 256.0 - 0.1953125)
        .collect()
}

/// Writes [`values`] of the params `names` as a safetensors file.
fn write_params(path: &Path, names: &[&str], seed: usize) {
    let params = PARAMS.iter().filter(|p| names.contains(&p.0));
    let params: Vec<_> = params.map(|&(n, s)| (n, s, values(n, seed))).collect();
    write_tensors(path, &params);
}

fn write_tensors(path: &Path, tensors: &[(&str, [usize; 2], Vec<f32>)]) {
    let (mut head, mut data) = (Vec::new(), Vec::new());
    for (name, shape, values) in tensors {
        let from = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        head.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{from},{}]}}",
            data.len()
        ));
    }
    let head = format!("{{{}}}", head.join(","));
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head.as_bytes());
    file.extend(data);
    std::fs::write(path, file).unwrap();
}

/// [`SMALL`] that starts from `file` and freezes the params `frozen`.
fn tuned(file: &str, frozen: &str) -> String {
    small(SOFTMAX, "0.0", MEAN)
        .replace("model Small;", &format!("model Small from \"{file}\";"))
        .replace("steps 100;", &format!("steps 100; freeze {frozen};"))
}

/// [`SMALL`] with the channels of a block of ternary values, whose frozen
/// params come from `wide.safetensors`.
fn ternary() -> String {
    tuned("wide.safetensors", "wte, qk; store ternary for frozen")
        .replace("const C = 20;", "const C = 128;")
}

/// The frozen params of [`ternary`], with three values in each row or with more.
fn write_wide(path: &Path, three: bool) {
    let shapes = [("wte", [13, 128]), ("qk", [128, 128])];
    let outs = shapes.map(|(name, shape)| {
        let value = |i: usize| match three {
            true => ((i * 7919 / 5 % 3) as f32 - 1.0) * (1 + i / 128 % 5) as f32 / 64.0,
            false => (i * 37 % 101) as f32 / 256.0 - 0.1953125,
        };
        let data = (0..shape[0] * shape[1]).map(value).collect();
        (name, shape, data)
    });
    write_tensors(path, &outs);
}

/// Params from a file, drawn ones where it has none, frozen ones of both
/// kinds, and a file saved over other frozen values.
#[test]
fn a_model_from_a_file_with_frozen_params_goes_on_after_a_load() {
    let dir = temp_dir();
    let all = PARAMS.map(|p| p.0);
    write_params(&dir.0.join("some.safetensors"), &["wte", "qk"], 0);
    write_params(&dir.0.join("one.safetensors"), &all, 0);
    write_params(&dir.0.join("two.safetensors"), &all, 1);
    for (name, src) in [
        ("some", tuned("some.safetensors", "qk, wpe")),
        ("one", tuned("one.safetensors", "qk, wpe")),
        ("two", tuned("two.safetensors", "qk, wpe")),
        (
            "q8",
            tuned("one.safetensors", "wte, qk; store q8 for frozen"),
        ),
    ] {
        let p = dir.0.join(format!("{name}.frugl"));
        std::fs::write(&p, src).unwrap();
        if !built(&p, &dir.0) {
            return;
        }
    }
    let about = |drawn| {
        format!(
            "\"batch\": 3, \"lr\": 3e-3, \"masked\": false, \"dropout\": false, \"drawn\": {drawn}"
        )
    };
    check(&dir.0, "some", "one", &about(true));
    check(&dir.0, "one", "two", &about(false));
    check(&dir.0, "q8", "one", &about(false));
}

/// Runs 5 steps of the C of `frugl build` for `program`, which is
/// `<name>.frugl`, on the feed that [`check`] left in `dir`. Gives the
/// losses it printed and the tensors after them, or `None` without a C
/// compiler.
fn native(dir: &Path, program: &Path, name: &str, load: &[&str]) -> Option<(String, Vec<u8>)> {
    if !have_cc() {
        return None;
    }
    let run = |c: &mut Command| {
        let out = match c.current_dir(dir).output() {
            Ok(out) => out,
            Err(e) => panic!("{c:?}: {e}"),
        };
        assert!(out.status.success(), "{c:?}: {out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let mut frugl = Command::new(env!("CARGO_BIN_EXE_frugl"));
    run(frugl
        .arg("build")
        .arg(program)
        .args(["-o", ".", "--emit-main"]));
    let flags = [
        "-std=c99",
        "-O2",
        "-ffp-contract=off",
        "-DFRUGL_GEMM_PORTABLE",
    ];
    let files = [format!("{name}.c"), format!("{name}_main.c")];
    let link = ["-o", "native", "-lm", "-pthread"];
    run(Command::new(CC).args(flags).args(files).args(link));
    let args = ["-n", "5", "--feed", "plain.feed", "--save", "native.bytes"];
    let losses = run(Command::new(dir.join("native")).args(args).args(load));
    // The file has 16 bytes before the tensors.
    let tensors = std::fs::read(dir.join("native.bytes")).unwrap();
    Some((losses, tensors[16..].to_vec()))
}

/// Fails unless the losses that both print are the same and so are the bits of
/// the tensors.
fn compare(web: (&str, &[u8]), native: (&str, &[u8])) {
    let number = |l: &str| l.split(' ').next_back().unwrap().parse::<f32>().unwrap();
    let losses = |all: &str| all.lines().map(number).collect::<Vec<_>>();
    assert_eq!(losses(web.0).len(), 5);
    assert_eq!(losses(web.0), losses(native.0));
    assert_eq!(web.1.len(), native.1.len());
    let differ = (web.1.chunks(4).zip(native.1.chunks(4))).filter(|(a, b)| a != b);
    assert_eq!(differ.count(), 0, "of {} numbers", web.1.len() / 4);
}

/// The plain build and the C step of `frugl build` give the same bits.
#[test]
fn the_browser_and_the_native_step_agree() {
    let dir = temp_dir();
    let other = dir.0.join("other.frugl");
    std::fs::write(&other, small(SOFTMAX, "0.0", MEAN)).unwrap();
    if !built(TINY.as_ref(), &dir.0) || !built(&other, &dir.0) {
        return;
    }
    let about = "\"batch\": 8, \"lr\": 3e-3, \"masked\": false, \"dropout\": false";
    let web = check(&dir.0, "tiny", "other", about);
    let Some((losses, tensors)) = native(&dir.0, TINY.as_ref(), "tiny", &[]) else {
        return;
    };
    let saved = std::fs::read(dir.0.join("plain.bytes")).unwrap();
    compare((&web, &saved), (&losses, &tensors));
}

/// So do they for a convolution that shares the page's memory with its GEMMs.
#[test]
fn the_browser_and_the_native_step_agree_on_a_wide_picture() {
    let dir = temp_dir();
    let (wide, other) = (dir.0.join("wide.frugl"), dir.0.join("other.frugl"));
    std::fs::write(&wide, WIDE).unwrap();
    std::fs::write(&other, small(SOFTMAX, "0.0", MEAN)).unwrap();
    if !built(&wide, &dir.0) || !built(&other, &dir.0) {
        return;
    }
    let about = "\"batch\": 1, \"lr\": 0.5, \"masked\": false, \"dropout\": false";
    let web = check(&dir.0, "wide", "other", about);
    let Some((losses, tensors)) = native(&dir.0, &wide, "wide", &[]) else {
        return;
    };
    let saved = std::fs::read(dir.0.join("plain.bytes")).unwrap();
    compare((&web, &saved), (&losses, &tensors));
}

/// So do they for a model that starts from a file and has frozen params. The
/// native step gets the same values in its own format.
#[test]
fn the_browser_and_the_native_step_agree_on_a_fine_tune() {
    let dir = temp_dir();
    write_params(&dir.0.join("start.safetensors"), &PARAMS.map(|p| p.0), 0);
    let (program, other) = (dir.0.join("tuned.frugl"), dir.0.join("other.frugl"));
    std::fs::write(&program, tuned("start.safetensors", "wpe, qk")).unwrap();
    std::fs::write(&other, small(SOFTMAX, "0.0", MEAN)).unwrap();
    if !built(&program, &dir.0) || !built(&other, &dir.0) {
        return;
    }
    let about =
        "\"batch\": 3, \"lr\": 3e-3, \"masked\": false, \"dropout\": false, \"drawn\": false";
    let web = check(&dir.0, "tuned", "other", about);

    // The params in their order, the frozen ones in bf16, and then zeros for
    // the two states of the others.
    let f32s = |name| -> Vec<u8> {
        values(name, 0)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    };
    let bf16s = |name| -> Vec<u8> {
        let high = |v: &f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        values(name, 0).iter().flat_map(high).collect()
    };
    let (wte, wpe, qk, out) = (f32s("wte"), bf16s("wpe"), bf16s("qk"), f32s("out"));
    let frozen = wte.len()..wte.len() + wpe.len() + qk.len();
    let states = vec![0; 2 * (wte.len() + out.len())];
    let tensors = [wte, wpe, qk, out, states].concat();
    let mut start = b"FRUGLP01".to_vec();
    start.extend((tensors.len() as u64).to_le_bytes());
    start.extend(&tensors);
    std::fs::write(dir.0.join("start.bytes"), start).unwrap();
    let load = ["--load", "start.bytes"];
    let Some((losses, mut after)) = native(&dir.0, &program, "tuned", &load) else {
        return;
    };
    // The frozen params are as they were and the browser does not save them.
    let kept: Vec<u8> = after.drain(frozen.clone()).collect();
    assert_eq!(kept, tensors[frozen]);
    let saved = std::fs::read(dir.0.join("plain.bytes")).unwrap();
    compare((&web, &saved), (&losses, &after));
}

/// Programs that the target does not have yet and wrong options get an error
/// that says so. This needs no tools.
#[test]
fn what_the_target_cannot_do_is_an_error() {
    let dir = temp_dir();
    let p = dir.0.join("p.frugl");
    let plain = small(SOFTMAX, "0.0", MEAN);
    for (from, to, error) in [
        ("steps 100;", "steps 100; accumulate 2;", "`accumulate`"),
        ("batch.tgt))", "batch.tgt) * batch.adv)", "`batch.adv`"),
        (
            "steps 100;",
            "steps 100; state usual: f32 = zeros; let x = mean(model.wte[batch.idx]); update usual = 0.9 * usual + 0.1 * x;",
            "`state`",
        ),
    ] {
        std::fs::write(&p, plain.replace(from, to)).unwrap();
        let out = build(&p, &dir.0);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let want = format!("--target web does not support {error}");
        assert!(!out.status.success() && stderr.contains(&want), "{stderr}");
    }
    std::fs::write(&p, tuned("none.safetensors", "wpe")).unwrap();
    let out = build(&p, &dir.0);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains("none.safetensors: "),
        "{stderr}"
    );
    std::fs::write(&p, plain).unwrap();
    let frugl = |args: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        let out = c.arg("build").arg(&p).args(args).output().unwrap();
        assert!(!out.status.success());
        String::from_utf8(out.stderr).unwrap()
    };
    assert!(frugl(&["--target", "wab", "-o", "x"]).contains("unknown target `wab`"));
    assert!(frugl(&["--target", "web"]).contains("build needs -o DIR"));
    assert!(frugl(&["--target", "web", "--emit-main"]).contains("does not go with --target web"));
}

/// A program that reads columns, one of them to pick rows of a table.
/// Their names are words of the module's template.
const COLUMNS: &str = "
const B = 2; const K = 5; const C = 6;
model Mix {
  param kinds: f32[K, C] = normal(0.5);
  param w: f32[C, 3] = normal(0.5);
  param out: f32[2, C] = normal(0.5);
}
fn forward(m: Mix, x: f32[B, 3], kind: i32[B]) -> f32[B, 2] {
  return softmax(tanh(x @ m.w.T + m.kinds[kind]) @ m.out.T, -1);
}
train mix {
  model Mix;
  data train = columns(\"rows.safetensors\");
  batch SIZE: f32[B, 3], NAME: i32[B], y: f32[B, 2];
  loss mean((forward(model, batch.SIZE, batch.NAME) - batch.y) ** 2);
  optimizer AdamW(lr = 1e-2);
  steps 3;
}
";

/// A trained model that reads columns predicts in a page what `frugl predict`
/// does.
#[test]
fn a_model_that_reads_columns_predicts() {
    let dir = temp_dir();
    let (x, kind) = ([0.5f32, -1.0, 2.0, 0.25, 3.0, -0.75], [4i32, 1]);
    let y = [1.0f32, 0.0, 0.0, 1.0];
    let head = "{\"SIZE\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]},\
                \"NAME\":{\"dtype\":\"I32\",\"shape\":[2],\"data_offsets\":[24,32]},\
                \"y\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[32,48]}}";
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head.as_bytes());
    file.extend(x.iter().flat_map(|v| v.to_le_bytes()));
    file.extend(kind.iter().flat_map(|v| v.to_le_bytes()));
    file.extend(y.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(dir.0.join("rows.safetensors"), file).unwrap();
    let p = dir.0.join("mix.frugl");
    std::fs::write(&p, COLUMNS).unwrap();
    let frugl = |args: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        let out = c.current_dir(&dir.0).args(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
    };
    frugl(&[
        "train",
        "mix.frugl",
        "--save",
        "mix.ck",
        "--backend",
        "interp",
    ]);
    let predict =
        "predict mix.frugl --load mix.ck rows.safetensors -o out.safetensors --backend interp";
    frugl(&predict.split(' ').collect::<Vec<_>>());
    let bytes = std::fs::read(dir.0.join("out.safetensors")).unwrap();
    let (want, _) = bytes[bytes.len() - 16..].as_chunks::<4>();
    let want: Vec<f32> = want.iter().map(|b| f32::from_le_bytes(*b)).collect();

    let refused = |target: &str| {
        let out = build_for(target, &p, &dir.0);
        assert!(!out.status.success());
        String::from_utf8(out.stderr).unwrap()
    };
    let instead = "train it with `--save mix.ck` and write `model ... from \"mix.ck\";`\n";
    let stderr = refused("web");
    assert!(stderr.ends_with(instead), "{stderr}");
    let stderr = refused("webgpu");
    assert!(stderr.contains("write `--target web`"), "{stderr}");
    let trained = COLUMNS.replace("model Mix;", "model Mix from \"mix.ck\";");
    for (more, instead) in [
        ("randn(B, 3)", "write it without `rand` and `randn`"),
        ("batch.step", "write a number instead"),
    ] {
        let more = format!("batch.SIZE + {more}");
        std::fs::write(&p, trained.replace("batch.SIZE", &more)).unwrap();
        let stderr = refused("web");
        assert!(stderr.contains(instead), "{stderr}");
    }
    std::fs::write(&p, &trained).unwrap();
    if !built(&p, &dir.0) {
        return;
    }
    let page = format!(
        "const run = async () => {{
           const model = await (await import({:?})).create();
           model.batch.SIZE.set({x:?});
           model.batch.NAME.set({kind:?});
           console.log(Array.from(model.predict()).join(' '));
           const was = model.params.out.slice();
           model.params.out.fill(0);
           console.log(Array.from(model.predict()).join(' '));
           model.params.out.set(was);
           console.log(Array.from(model.predict()).join(' '));
           model.batch.NAME[1] = 5;
           try {{ model.predict(); }} catch (e) {{ console.log(e.message); }}
         }};",
        format!("file://{}", dir.0.join("mix.js").display())
    );
    for before in ["", "WebAssembly.validate = () => false; "] {
        let out = Command::new("node")
            .args(["-e", &format!("{page} {before}run()")])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let out = String::from_utf8(out.stdout).unwrap();
        let [y, none, again, error] = out.trim_end().split('\n').collect::<Vec<_>>()[..] else {
            panic!("{out}");
        };
        // With zeros in `out` both answers get the same share. The old numbers bring the old answer.
        assert_eq!((none, again), ("0.5 0.5 0.5 0.5", y));
        let y: Vec<f32> = y.split(' ').map(|v| v.parse().unwrap()).collect();
        assert_eq!(y.len(), want.len());
        let close = y.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(close, "{y:?} is not {want:?}");
        assert!(error.contains("too large or below 0"), "{error}");
    }
}

/// A link at the name of a file gives way to it.
#[cfg(unix)]
#[test]
fn a_build_writes_in_its_folder() {
    let dir = temp_dir();
    let (other, to) = (dir.0.join("other"), dir.0.join("to"));
    std::fs::write(&other, "other").unwrap();
    std::fs::create_dir(&to).unwrap();
    std::os::unix::fs::symlink(&other, to.join("tiny.wasm")).unwrap();
    std::os::unix::fs::symlink(dir.0.join("new"), to.join("tiny.js")).unwrap();
    if !built(Path::new(TINY), &to) {
        return;
    }
    assert_eq!(std::fs::read_to_string(&other).unwrap(), "other");
    assert!(!dir.0.join("new").exists());
    assert!(
        std::fs::read(to.join("tiny.wasm"))
            .unwrap()
            .starts_with(b"\0asm")
    );
}

/// Without a compiler for WebAssembly one sentence says what to install.
#[test]
fn a_missing_compiler_is_named() {
    let dir = temp_dir();
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["build", TINY, "--target", "web", "-o"])
        .arg(&dir.0)
        .env("PATH", &dir.0)
        .output()
        .unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    // A Mac may have Homebrew's clang, which frugl finds without the PATH.
    if cfg!(target_os = "macos") && out.status.success() {
        return;
    }
    for system in ["macOS", "Linux", "Windows"] {
        assert!(stderr.contains(system), "{stderr}");
    }
}

const WEBGPU_MJS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/webgpu.mjs");

/// The kernels for the graphics chip give the losses of the processor within
/// the tolerance of the tests on Metal, for the tiny GPT and for sizes that
/// fill no vectors, with a mask, with dropout, with other ways to attend and
/// with frozen weights in bf16, q4 and ternary.
// Slow: Chromium compiles and runs the kernels of 8 programs on the processor.
#[test]
fn the_graphics_chip_and_the_processor_agree() {
    let dir = temp_dir();
    let programs = [
        ("masked", small(SOFTMAX, "0.0", MASKED)),
        ("dropped", small(SOFTMAX, "0.2", MEAN)),
        ("sums", small(SUMS, "0.0", MEAN)),
        ("turned", small(SOFTMAX, "0.0", TURNED)),
        ("bf16", tuned("one.safetensors", "wte, qk")),
        (
            "q4",
            tuned("one.safetensors", "wte, qk; store q4 for frozen"),
        ),
        ("ternary", ternary()),
    ];
    write_wide(&dir.0.join("wide.safetensors"), true);
    write_params(&dir.0.join("one.safetensors"), &PARAMS.map(|p| p.0), 0);
    let mut paths = vec![PathBuf::from(TINY)];
    for (name, src) in &programs {
        paths.push(dir.0.join(format!("{name}.frugl")));
        std::fs::write(paths.last().unwrap(), src).unwrap();
    }
    let broken = dir.0.join("broken.frugl");
    let loss = format!("{MEAN} + log(0.0 * {MEAN})");
    std::fs::write(&broken, small(SOFTMAX, "0.0", &loss)).unwrap();
    let mut all = paths.iter().chain([&broken]);
    if !all.all(|p| built_for("webgpu", p, &dir.0)) {
        return;
    }
    let out = Command::new("node")
        .arg(WEBGPU_MJS)
        .arg(&dir.0)
        .args(paths.iter().map(|p| p.file_stem().unwrap()))
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if out.status.code() == Some(77) {
        skip(&stderr);
        return;
    }
    assert!(out.status.success(), "{stderr}");
    print!("{}", String::from_utf8_lossy(&out.stdout));
}

/// Where the kernels have to run, a missing browser is a failure and no note.
#[test]
fn a_missing_browser_fails_where_it_is_required() {
    if Command::new("node").arg("--version").output().is_err() {
        return skip("no node found");
    }
    for (required, code) in [("0", 77), ("1", 1)] {
        let out = Command::new("node")
            .arg(WEBGPU_MJS)
            .arg(".")
            .env("PLAYWRIGHT_BROWSERS_PATH", "/no browser here")
            .env(REQUIRE, required)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(code), "{out:?}");
    }
}

/// No build has weights that ternary would round, from a file or drawn.
#[test]
fn a_build_refuses_weights_that_are_not_ternary() {
    let dir = temp_dir();
    let p = dir.0.join("ternary.frugl");
    write_wide(&dir.0.join("wide.safetensors"), false);
    let from = " from \"wide.safetensors\"";
    for (target, src) in [
        ("web", ternary()),
        ("web", ternary().replace(from, "")),
        ("c", ternary().replace(from, "")),
    ] {
        std::fs::write(&p, src).unwrap();
        let out = match target {
            "web" => build(&p, &dir.0),
            _ => (Command::new(env!("CARGO_BIN_EXE_frugl")).arg("build"))
                .arg(&p)
                .arg("-o")
                .arg(&dir.0)
                .output()
                .unwrap(),
        };
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            !out.status.success() && stderr.contains("has more than three values"),
            "{target}: {stderr}"
        );
    }
    // C gets the weights of a file from who calls it. A driver draws them.
    std::fs::write(&p, ternary()).unwrap();
    let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
    let c = c.arg("build").arg(&p).arg("-o").arg(dir.0.join("c"));
    assert!(c.status().unwrap().success());
    assert!(!c.arg("--emit-main").status().unwrap().success());
    // Ternary holds the zeros of the draw.
    let zeros = ternary()
        .replace(from, "")
        .replace("normal(", "normal(0.0 * ");
    std::fs::write(&p, zeros).unwrap();
    // It says so where no compiler for the web is.
    built(&p, &dir.0);
}

/// What has no kernel for WebGPU gets an error with its line and what to write.
#[test]
fn what_webgpu_lacks_names_the_line_and_what_to_write() {
    let dir = temp_dir();
    let p = dir.0.join("lacks.frugl");
    std::fs::write(&p, WIDE).unwrap();
    let out = build_for("webgpu", &p, &dir.0);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8(out.stderr).unwrap();
    let want = "line 10: --target webgpu does not support `conv2d`: write `--target web` instead";
    assert!(stderr.contains(want), "{stderr}");
    let line = "allow store bf16 for activations, store int8 for optimizer";
    let p = dir.0.join("allowed.frugl");
    let src = small(SOFTMAX, "0.0", MEAN).replace("steps 100;", &format!("steps 100; {line};"));
    std::fs::write(&p, src).unwrap();
    let said = |target| String::from_utf8(build_for(target, &p, &dir.0).stdout).unwrap();
    let note = format!("`{line}` does nothing with --target webgpu");
    assert!(said("webgpu").contains(&note) && !said("web").contains(&note));
}

const DISK_MJS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/disk.mjs");

/// A mixture of experts whose weights do not fit in the budget learns in a page
/// that reads them from its disk. The LoRA file that the page saves is that of
/// `frugl train` and its answers, with room for a few experts, are those of the
/// interpreter. The page goes on after it was closed.
#[test]
fn a_page_trains_experts_from_the_disk_with_webgpu() {
    const EVEN: &str = "\"num_experts\": 128";
    let dir = temp_dir();
    let path = |name: &str| dir.0.join(name);
    let config = include_str!("../../frugl-train/tests/qwen3_5_moe_config.json");
    let layers = "[\"linear_attention\", \"full_attention\", \"linear_attention\"]";
    let config = config
        .replace("\"num_experts\": 8", EVEN)
        .replace("\"num_hidden_layers\": 3", "\"num_hidden_layers\": 2")
        .replace(layers, "[\"linear_attention\", \"full_attention\"]")
        // Equal sizes share kernels, which take the most time to compile.
        .replace(
            "\"shared_expert_intermediate_size\": 64",
            "\"shared_expert_intermediate_size\": 32",
        )
        .replace("\"linear_num_key_heads\": 2", "\"linear_num_key_heads\": 4")
        .replace("\"num_key_value_heads\": 2", "\"num_key_value_heads\": 4");
    assert!(config.contains(EVEN));
    std::fs::write(path("config.json"), config).unwrap();
    let frugl = |args: &[&str]| {
        let mut run = Command::new(env!("CARGO_BIN_EXE_frugl"));
        let out = run.current_dir(&dir.0).args(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    frugl(&[
        "new",
        "config.json",
        "-o",
        "new.frugl",
        "--batch",
        "1",
        "--context",
        "16",
        "--lora",
        "2",
        "--lora-targets",
        "o",
        "--weights",
        "q4",
    ]);
    // The file has the params under the names of the program.
    let src = std::fs::read_to_string(path("new.frugl")).unwrap();
    let lines = src
        .lines()
        .map(|l| match l.trim_start().starts_with("param ") {
            true => {
                l.split(" from ").next().unwrap().to_string()
                    + if l.contains(" from ") { ";" } else { "" }
            }
            false => l.to_string(),
        });
    let src = lines.collect::<Vec<_>>().join("\n");
    let eval = src
        .lines()
        .find(|l| l.trim_start().starts_with("eval "))
        .unwrap()
        .to_string();
    let src = src
        .replace(&eval, "")
        .replace("steps     200;", "steps 2;")
        .replace("lr = 1e-3", "lr = 0.03");
    let paged = src.replace("budget    none;", "budget 480KiB;");
    assert_ne!(src, paged);
    std::fs::write(path("native.frugl"), &src).unwrap();
    std::fs::write(path("paged.frugl"), &paged).unwrap();

    let m = frugl_front::compile(&src).unwrap();
    let params: Vec<_> = (m.graph.params.iter().filter(|p| !p.name.contains("lora")))
        .enumerate()
        .map(|(k, p)| frugl_train::safetensors::Out {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: Box::new(move || {
                let value = |i| ((i * 37 + i / 7 + k) % 101) as f32 / 256.0 - 0.1953125;
                Ok((0..p.ty.elems()).map(value).collect())
            }),
        })
        .collect();
    let mut file = std::fs::File::create(path("model.safetensors")).unwrap();
    frugl_train::safetensors::write(&mut file, &[], &params).unwrap();
    let row: Vec<u32> = (0..17).map(|i| i * 7 % 32).collect();
    for data in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&path(data), &row, 32).unwrap();
    }

    for (from, to, why) in [
        (
            "batch.idx), batch.tgt))",
            "batch.idx), batch.tgt) * batch.adv)",
            "does not support `batch.adv`",
        ),
        (
            "f32[L, E, 2 * H, C]",
            "f32[L, E, 2 * H + 1, C]",
            "a page copies 4 at a time: give it a multiple of 64 values",
        ),
    ] {
        let other =
            (paged.replace(from, to)).replace("gu[:, :, :, :, H:]", "gu[:, :, :, :, H:2 * H]");
        assert_ne!(paged, other, "{from}");
        std::fs::write(path("other.frugl"), other).unwrap();
        let out = build_for("webgpu", &path("other.frugl"), &dir.0);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && stderr.contains(why), "{stderr}");
    }

    if !built_for("webgpu", &path("paged.frugl"), &dir.0) {
        return;
    }
    let out = Command::new("node")
        .arg(DISK_MJS)
        .arg(&dir.0)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if out.status.code() == Some(77) {
        return skip(&stderr);
    }
    assert!(out.status.success(), "{stderr}");
    frugl(&[
        "train",
        "native.frugl",
        "--backend",
        "interp",
        "--save",
        "native.safetensors",
    ]);

    let learned = |name: &str| {
        let bytes = std::fs::read(path(name)).unwrap();
        let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let values = bytes[start..]
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()));
        (bytes[..start].to_vec(), values.collect::<Vec<_>>())
    };
    let (native, page) = (learned("native.safetensors"), learned("paged.safetensors"));
    let head = |h: &[u8]| String::from_utf8_lossy(h).into_owned();
    assert_eq!(head(&native.0), head(&page.0));
    let norm = |x: &mut dyn Iterator<Item = f32>| x.map(|v| v * v).sum::<f32>().sqrt();
    let far = norm(&mut native.1.iter().zip(&page.1).map(|(a, b)| a - b));
    let far = far / norm(&mut native.1.iter().copied());
    assert!(far < 1e-4, "the learned params are {far} apart");

    let t = Trainer::with_weights(&m, &dir.0, None, Weights::of(&m)).unwrap();
    let from = |file: &str| {
        let from = t.load_from(&path(file)).unwrap();
        let o = RunOptions {
            from: Some(from),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(o).unwrap();
        let ask = TokenSampling {
            prompt: row[..4].to_vec(),
            tokens: 8,
            temperature: 0.0,
            seed: 0,
            logprob: false,
            stops: Vec::new(),
        };
        let mut answer = Vec::new();
        t.sample_tokens(&env, &[ask], 1, |r| {
            answer.extend(r.into_iter().flat_map(|r| r.tokens));
            Ok(())
        })
        .unwrap();
        format!("{answer:?}")
    };
    let answer = String::from_utf8_lossy(&out.stdout);
    assert_eq!(answer.trim(), from("paged.safetensors"));
    assert_ne!(answer.trim(), from("model.safetensors"));
    eprintln!("the learned params are within {far:.1e}");
}
