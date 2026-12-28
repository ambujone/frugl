//! A run that stops on one computer and goes on on another ends with the bits
//! of a run that never stopped. The checksums here are the same on every
//! computer: CI trains on Linux, Windows and macOS and compares with them, so
//! a save at step 30 of one is the file that another goes on from.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

#[allow(dead_code)]
#[path = "../src/sha256.rs"]
mod sha256;

use std::path::{Path, PathBuf};
use std::process::Command;
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const LORA: &str = include_str!("../../../examples/lora/lora.frugl");
const DOC: &str = include_str!("../../../docs/train-here-finish-there.md");

/// What runs the steps.
#[derive(Copy, Clone, PartialEq, Debug)]
enum Engine {
    /// The C that the compiler makes for this processor.
    C,
    /// frugl's own kernels, which run without a compiler.
    Kernels,
    Interpreter,
}
use Engine::*;

/// A folder with `program` and its data that is removed at the end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str, program: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("frugl-same-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("p.frugl"), program).unwrap();
        let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
        for file in ["rhymes.txt", "rhymes_val.txt"] {
            std::fs::copy(tiny.join(file), dir.join(file)).unwrap();
        }
        Dir(dir)
    }

    /// Trains `steps` more steps on `engine` from the save `load` and gives
    /// the SHA-256 of the file `save`.
    fn train(&self, engine: Engine, steps: &str, load: Option<&str>, save: &str) -> String {
        let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
        c.current_dir(&self.0)
            .env("XDG_CACHE_HOME", self.0.join("cache"))
            .args(["train", "p.frugl", "--steps", steps, "--sample", "0"])
            .args(["--no-check", "--save", save]);
        match engine {
            C => c.arg("--portable-gemm"),
            Kernels => c.arg("--portable-gemm").env("PATH", ""),
            Interpreter => c.arg("--f32"),
        };
        if let Some(load) = load {
            c.args(["--load", load]);
        }
        let out = c.output().unwrap();
        assert!(out.status.success(), "{engine:?}: {out:?}");
        let bytes = std::fs::read(self.0.join(save)).unwrap();
        let mut hash = sha256::Sha256::new();
        hash.update(&bytes);
        hash.hex()
    }

    /// Trains 50 steps on each engine in one go, and 30 on it and 20 on the
    /// next one.
    fn check(&self, half: &str, whole: &str) {
        let mut engines = vec![Kernels, Interpreter];
        match have_cc() {
            true => engines.push(C),
            false => eprintln!("C skipped, no C compiler found"),
        }
        for (i, &engine) in engines.iter().enumerate() {
            let next = engines[(i + 1) % engines.len()];
            let got = [
                self.train(engine, "30", None, "half.ck"),
                self.train(next, "20", Some("half.ck"), "rest.ck"),
                self.train(engine, "50", None, "whole.ck"),
            ];
            assert_eq!(got, [half, whole, whole], "{engine:?}, then {next:?}");
        }
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_model_from_scratch_is_the_same_on_every_computer() {
    let whole = "1b94e66271319e8d2179bb95e26a8535c8c4acbe350bd6502e907d486eaa5172";
    assert!(DOC.contains(whole), "the page has another checksum");
    let half = "f8c29a3741f19f5c96e9fb7bcdd78abd522c1c8d2bee002d1240fde60c33077e";
    Dir::new("tiny", TINY).check(half, whole);
}

/// A state that holds 0 / 0 where a gradient is 0. The sign of that NaN is another
/// on ARM than on x86, but not in the file.
#[test]
fn a_nan_is_the_same_on_every_computer() {
    let mut src = TINY.to_string();
    for (from, to) in [
        (
            "  state v = zeros;",
            "  state v = zeros;\n  state q = zeros;",
        ),
        ("    let mh = ", "    q = g / sqrt(g * g);\n    let mh = "),
    ] {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    Dir::new("nan", &src).check(
        "61cec4a6bf74ef17d35a4cad2b088a2bf6dc3e220042cad59443ebdaf9ecc5b0",
        "04e1f49798f06ea8fea6c58291c133f1183d333f49f4a7a5dfe76d958ebe02d7",
    );
}

/// The LoRA of examples/lora with small sizes, on characters and from weights
/// that it draws. It has the functions that the tiny model lacks: the sine,
/// cosine, exponential and logarithm of its positions.
#[test]
fn a_lora_is_the_same_on_every_computer() {
    let mut src = String::new();
    for line in LORA.lines() {
        src += match line.split_once(" from \"") {
            Some((param, _)) if line.starts_with("  param") => param,
            _ => line,
        };
        src += if line.starts_with("  param") && line.contains(" from \"") {
            ";\n"
        } else {
            "\n"
        };
    }
    for (from, to) in [
        ("const V = 49152;", "const V = 32;"),
        ("const C = 576;", "const C = 32;"),
        ("const L = 30;", "const L = 2;"),
        ("const NH = 9;", "const NH = 4;"),
        ("const NKV = 3;", "const NKV = 2;"),
        ("const H = 1536;", "const H = 64;"),
        ("const T = 128;", "const T = 16;"),
        ("Llama from \"model.safetensors\";", "Llama;"),
        (
            "tokens(\"train.bin\", B, T)",
            "tokens(\"rhymes.txt\", B, T)",
        ),
        (
            "tokens(\"val.bin\", B, T)",
            "tokens(\"rhymes_val.txt\", B, T)",
        ),
    ] {
        assert!(src.contains(from), "lora.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let half = "8c826b6e97ac04580213a69ba356a6fe7136c58a90d93cfb37002a08661fbb90";
    let whole = "26eefc545e335f85325737d0d042a541f2b5f9f028fe12578b3ef3e9ac83aff6";
    Dir::new("lora", &src).check(half, whole);
}
