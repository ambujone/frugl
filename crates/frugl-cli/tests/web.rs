//! `frugl build --target web`, run in node by `web.mjs`. These tests need
//! node and a compiler that makes WebAssembly. frugl works without them, so
//! where one is missing they pass with a note, also with
//! `FRUGL_REQUIRE_TOOLS=1`.

use frugl_codegen_c::{CC, new_temp_dir};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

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

const SOFTMAX: &str = "softmax(causal_mask(s), -1)";
/// Causal too, but frugl makes no model of one row from it.
const SUMS: &str = "(0.1 * exp(causal_mask(s)))";
const MEAN: &str = "mean(cross_entropy(forward(model, batch.idx), batch.tgt))";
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
    Command::new(env!("CARGO_BIN_EXE_frugl"))
        .arg("build")
        .arg(program)
        .args(["--target", "web", "-o"])
        .arg(dir)
        .output()
        .unwrap()
}

/// Builds `program` for the web in `dir`, or says which tool is missing.
fn built(program: &Path, dir: &Path) -> bool {
    if Command::new("node").arg("--version").output().is_err() {
        eprintln!("skipped: no node found");
        return false;
    }
    let out = build(program, dir);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if stderr.contains("--target web needs zig or") {
        eprintln!("skipped: {stderr}");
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
/// mask, with dropout and with attention that has no model of one row.
#[test]
fn a_model_goes_on_after_a_load_as_if_it_had_never_stopped() {
    let dir = temp_dir();
    let programs = [
        ("masked", small(SOFTMAX, "0.0", MASKED)),
        ("dropped", small(SOFTMAX, "0.2", MEAN)),
        ("sums", small(SUMS, "0.0", MEAN)),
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
}

/// The plain build and the C step of `frugl build` compute the same sums in
/// the same order. Only exp, tanh and the like differ, by the last bit.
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

    let run = |c: &mut Command| {
        let out = match c.current_dir(&dir.0).output() {
            Ok(out) => out,
            Err(e) => panic!("{c:?}: {e}"),
        };
        assert!(out.status.success(), "{c:?}: {out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    if Command::new(CC).arg("--version").output().is_err() {
        eprintln!("skipped: no {CC} found");
        return;
    }
    run(Command::new(env!("CARGO_BIN_EXE_frugl")).args(["build", TINY, "-o", ".", "--emit-main"]));
    let flags = [
        "-std=c99",
        "-O2",
        "-ffp-contract=off",
        "-DFRUGL_GEMM_PORTABLE",
    ];
    let files = ["tiny.c", "tiny_main.c", "-o", "native", "-lm", "-pthread"];
    run(Command::new(CC).args(flags).args(files));
    let native = run(Command::new(dir.0.join("native")).args([
        "-n",
        "5",
        "--feed",
        "plain.feed",
        "--save",
        "native.bytes",
    ]));

    let number = |l: &str| l.split(' ').next_back().unwrap().parse::<f64>().unwrap();
    let loss = (web.lines().zip(native.lines()))
        .map(|(w, n)| (number(w) - number(n)).abs())
        .fold(0.0, f64::max);
    assert_eq!((web.lines().count(), native.lines().count()), (5, 5));
    // The native file has 16 bytes before the tensors.
    let tensors = |file: &str, skip: usize| -> Vec<f32> {
        let bytes = std::fs::read(dir.0.join(file)).unwrap();
        (bytes[skip..].as_chunks::<4>().0.iter())
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let (w, n) = (tensors("plain.bytes", 0), tensors("native.bytes", 16));
    assert_eq!(w.len(), n.len());
    let far = (w.iter().zip(&n)).map(|(a, b)| (a - b).abs());
    let far = far.fold(0.0, f32::max);
    let differ = w.iter().zip(&n).filter(|(a, b)| a != b).count();
    println!(
        "after 5 steps the losses are at most {loss:e} apart and {differ} of {} numbers \
         differ, by at most {far:e}",
        w.len()
    );
    assert!(loss < 1e-5 && far < 1e-4);
}

/// Programs that the target does not have yet and wrong options get an error
/// that says so. This needs no tools.
#[test]
fn what_the_target_cannot_do_is_an_error() {
    let dir = temp_dir();
    let p = dir.0.join("p.frugl");
    let plain = small(SOFTMAX, "0.0", MEAN);
    for (from, to, error) in [
        (
            "model Small;",
            "model Small from \"x.ck\";",
            "a model that starts from a file",
        ),
        ("steps 100;", "steps 100; freeze wpe;", "`freeze`"),
        ("steps 100;", "steps 100; accumulate 2;", "`accumulate`"),
        ("batch.tgt))", "batch.tgt) * batch.adv)", "`batch.adv`"),
    ] {
        std::fs::write(&p, plain.replace(from, to)).unwrap();
        let out = build(&p, &dir.0);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let want = format!("--target web does not support {error}");
        assert!(!out.status.success() && stderr.contains(&want), "{stderr}");
    }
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
