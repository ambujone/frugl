//! Starting a run from the params of a `model ... from "file"` clause: a
//! frugl checkpoint or an llm.c GPT-2 model file.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{COptions, Checkpoint, RunOptions, Saved, Trainer, batch};
use std::path::{Path, PathBuf};
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

/// maxT, V, L, NH, C and Vp of [`program`], as an llm.c header gives them.
const DIMS: [i32; 6] = [16, 30, 1, 4, 16, 32];

/// A fresh directory for one test.
fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-from-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `n` tokens below 30 in which each token gives the next.
fn pattern(n: usize) -> Vec<u16> {
    (0..n).map(|i| (i * 7 % 30) as u16).collect()
}

fn write_tokens(path: &Path, tokens: &[u16]) {
    let mut bytes: Vec<u8> = [20240520, 1, tokens.len() as i32]
        .into_iter()
        .chain([0; 253])
        .flat_map(i32::to_le_bytes)
        .collect();
    bytes.extend(tokens.iter().flat_map(|t| t.to_le_bytes()));
    std::fs::write(path, bytes).unwrap();
}

/// The tiny example made small, on token files in `dir`, or on its text
/// with `text`.
fn trainer(dir: &Path, text: bool) -> Trainer {
    let mut src = TINY.to_string();
    let mut edits = vec![
        ("const C = 32;", "const C = 16;"),
        ("const L = 2; ", "const L = 1; "),
        ("const B = 8; ", "const B = 4; "),
        ("const T = 16;", "const T = 8;"),
    ];
    if !text {
        edits.extend([
            ("\"rhymes.txt\"", "\"train.bin\""),
            ("\"rhymes_val.txt\"", "\"val.bin\""),
        ]);
        write_tokens(&dir.join("train.bin"), &pattern(2000));
        write_tokens(&dir.join("val.bin"), &pattern(300));
    }
    for (from, to) in edits {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", &src)));
    let dir = if text {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny")
    } else {
        dir.to_path_buf()
    };
    Trainer::new(&m, &dir, None).unwrap()
}

/// An llm.c GPT-2 model file of `version` with the header `dims` and the
/// values of `params`, as f32 for version 3 and bf16 otherwise.
fn write_llmc(path: &Path, version: i32, dims: [i32; 6], params: &[Saved]) {
    let mut header = [0i32; 256];
    header[..2].copy_from_slice(&[20240326, version]);
    header[2..8].copy_from_slice(&dims);
    let mut bytes: Vec<u8> = header.iter().flat_map(|w| w.to_le_bytes()).collect();
    for v in params.iter().flat_map(|p| &p.data) {
        if version == 3 {
            bytes.extend(v.to_le_bytes());
        } else {
            bytes.extend(((v.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap();
}

/// Params drawn from `seed`, named as the program names them.
fn params(t: &Trainer, seed: u64) -> Vec<Saved> {
    let env = t.start_env::<f32>(&RunOptions::new(0, seed)).unwrap();
    t.checkpoint(&env, 0).unwrap().params
}

#[test]
fn llmc_model_files_load_in_f32_and_bf16() {
    let dir = temp_dir("llmc");
    let t = trainer(&dir, false);
    let want = params(&t, 1);
    let path = dir.join("model.bin");
    write_llmc(&path, 3, DIMS, &want);
    assert_eq!(t.load_from(&path).unwrap(), want);

    write_llmc(&path, 5, DIMS, &want);
    let mut bf16 = want.clone();
    for v in bf16.iter_mut().flat_map(|p| &mut p.data) {
        *v = f32::from_bits(v.to_bits() & 0xffff_0000);
    }
    assert_eq!(t.load_from(&path).unwrap(), bf16);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bad_model_files_are_rejected() {
    let dir = temp_dir("bad");
    let t = trainer(&dir, false);
    let p = params(&t, 0);
    let path = dir.join("model.bin");
    let err = |version, dims| {
        write_llmc(&path, version, dims, &p);
        t.load_from(&path).unwrap_err()
    };

    let e = err(4, DIMS);
    assert!(
        e.ends_with("llm.c model file version 4, frugl reads versions 3 (f32) and 5 (bf16)"),
        "{e}"
    );
    let e = err(3, [16, 30, 1, 4, 8, 32]);
    assert!(
        e.ends_with(
            "llm.c's `wte` is f32[32,8] for maxT 16, L 1, C 8 and Vp 32, \
             the program's param `wte` is f32[32,16]"
        ),
        "{e}"
    );
    let e = err(3, [16, 30, 2, 4, 16, 32]);
    assert!(e.contains("llm.c's `ln1w` is f32[2,16]"), "{e}");

    write_llmc(&path, 3, DIMS, &p);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.pop();
    std::fs::write(&path, &bytes).unwrap();
    let e = t.load_from(&path).unwrap_err();
    assert!(e.ends_with("but the file has 17343 bytes"), "{e}");

    for bytes in [&b"GPT-2 weights"[..], b"fr"] {
        std::fs::write(&path, bytes).unwrap();
        let e = t.load_from(&path).unwrap_err();
        assert!(
            e.ends_with("not a frugl checkpoint or an llm.c GPT-2 model file"),
            "{e}"
        );
    }
    std::fs::write(&path, b"FRUGLP01\0\0\0\0\0\0\0\0").unwrap();
    let e = t.load_from(&path).unwrap_err();
    assert!(e.contains("saved by a generated C program"), "{e}");
    let e = Checkpoint::read(&path).unwrap_err();
    assert!(e.contains("saved by a generated C program"), "{e}");

    write_llmc(&path, 3, DIMS, &p);
    let text = trainer(&dir, true);
    let e = text.load_from(&path).unwrap_err();
    assert!(
        e.contains("the data is text of 30 distinct characters"),
        "{e}"
    );

    let mut missing = p.clone();
    missing.remove(1);
    let o = RunOptions {
        from: Some(&missing),
        ..RunOptions::new(1, 0)
    };
    let e = t.run::<f32>(&o, |_| {}).err().unwrap();
    assert_eq!(e, "the checkpoint has no param `wpe`");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run from loaded params starts with them and fresh optimizer state, in
/// the interpreter and in C, and both backends train the same.
#[test]
fn runs_start_from_loaded_params() {
    let dir = temp_dir("run");
    let t = trainer(&dir, false);
    let trained = t.run::<f32>(&RunOptions::new(30, 5), |_| {}).unwrap();
    let ck = t.checkpoint(&trained.env, 30).unwrap();
    let path = dir.join("ck.bin");
    ck.write(&path).unwrap();
    let params = t.load_from(&path).unwrap();
    assert_eq!(params, ck.params);

    let tokens = pattern(100);
    let fixed = batch(&tokens, 8, &[0, 9, 20, 41]);
    let o = RunOptions {
        from: Some(&params),
        batch: Some(&fixed),
        ..RunOptions::new(10, 2)
    };
    let env = t.start_env::<f32>(&o).unwrap();
    assert_eq!(env.params, trained.env.params);
    assert!(env.states.iter().all(|s| s.data.iter().all(|&v| v == 0.0)));
    let (loss, logits) = t.forward(&env, &fixed).unwrap();
    assert_eq!(logits.len(), 4 * 8 * 32);

    let interp = t.run::<f32>(&o, |_| {}).unwrap();
    assert_eq!(interp.losses[0], loss);
    // Every step on the same batch lowers its loss.
    let falls = interp.losses.windows(2).all(|w| w[1] < w[0]);
    assert!(falls, "{:?}", interp.losses);

    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        cache: None,
    };
    let c = t.build_c(&opts).unwrap();
    assert_eq!(t.forward_c(&c, &env, &fixed).unwrap(), (loss, logits));
    let native = t.run_c(&c, &o, |_| {}).unwrap();
    assert_eq!(native.losses, interp.losses);
    assert_eq!(native.env.params, interp.env.params);
    assert_eq!(native.env.states, interp.env.states);
    std::fs::remove_dir_all(&dir).unwrap();
}
