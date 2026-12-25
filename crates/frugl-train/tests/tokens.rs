//! Training on token files in llm.c's format, written by the tests.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{COptions, Checkpoint, Ids, RunOptions, Sampling, Tokenizer, Trainer, Vocab};
use std::path::{Path, PathBuf};
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

/// A fresh directory for one test.
fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-tokens-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A token file with the given header words and tokens.
fn write_tokens(path: &Path, header: [i32; 3], tokens: &[u16]) {
    let mut words = [0i32; 256];
    words[..3].copy_from_slice(&header);
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(tokens.iter().flat_map(|t| t.to_le_bytes()));
    std::fs::write(path, bytes).unwrap();
}

/// A valid GPT-2 token file.
fn gpt2_tokens(path: &Path, tokens: &[u16]) {
    write_tokens(path, [20240520, 1, tokens.len() as i32], tokens);
}

/// A token file with 32-bit tokens, as llm.c writes them for Llama 3.
fn long_tokens(path: &Path, tokens: &[u32]) {
    let mut words = [0i32; 256];
    words[..3].copy_from_slice(&[20240801, 7, tokens.len() as i32]);
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(tokens.iter().flat_map(|t| t.to_le_bytes()));
    std::fs::write(path, bytes).unwrap();
}

/// `n` tokens below 30 in which each token gives the next.
fn pattern(n: usize) -> Vec<u16> {
    (0..n).map(|i| (i * 7 % 30) as u16).collect()
}

/// A tokenizer whose token `i` is the letter `i` places after `a`, with
/// end-of-text 0.
fn letters(n: usize) -> Tokenizer {
    let mut words = [0u32; 256];
    words[..4].copy_from_slice(&[20240328, 2, n as u32, 0]);
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for i in 0..n {
        bytes.extend([1, b'a' + i as u8]);
    }
    Tokenizer::parse(&bytes).unwrap()
}

/// The tiny example made small, reading `train.bin` and `val.bin`.
fn program() -> frugl_front::Module {
    let mut src = TINY.to_string();
    for (from, to) in [
        ("const C = 32;", "const C = 16;"),
        ("const L = 2; ", "const L = 1; "),
        ("const B = 8; ", "const B = 4; "),
        ("const T = 16;", "const T = 8;"),
        ("\"rhymes.txt\"", "\"train.bin\""),
        ("\"rhymes_val.txt\"", "\"val.bin\""),
    ] {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", &src)))
}

/// A directory with a training and a validation token file.
fn data(name: &str) -> PathBuf {
    let dir = temp_dir(name);
    gpt2_tokens(&dir.join("train.bin"), &pattern(2000));
    gpt2_tokens(&dir.join("val.bin"), &pattern(300));
    dir
}

#[test]
fn trains_and_evaluates_on_token_files() {
    let dir = data("train");
    let t = Trainer::new(&program(), &dir, None).unwrap();
    assert_eq!(t.vocab, None);
    assert_eq!(
        t.sources[0].1.tokens().unwrap().ids(),
        frugl_train::Ids::Short(&pattern(2000))
    );
    let mut vals = Vec::new();
    let run = t
        .run::<f32>(RunOptions::new(100, 0), |l| vals.extend(l.val))
        .unwrap();
    let uniform = 30f64.ln();
    assert!(
        (run.losses[0] - uniform).abs() < 0.1,
        "first loss {}",
        run.losses[0]
    );
    assert!(
        run.losses[99] < uniform - 1.0,
        "last loss {}",
        run.losses[99]
    );
    assert_eq!(vals.len(), 2);
    assert!(vals[1] < uniform - 1.0, "val loss {}", vals[1]);

    let ck = t.checkpoint(run.env.clone(), 100).unwrap();
    let path = dir.join("ck.bin");
    ck.write(&path).unwrap();
    let back = Checkpoint::read(&path).unwrap();
    assert_eq!(back, ck);
    assert_eq!(
        t.restore::<f32>(back.clone()).unwrap().params,
        run.env.params
    );
    let mut wrong = ck;
    wrong.vocab = Some(Vocab::new(["ab"]));
    let e = t.restore::<f32>(wrong).err().unwrap();
    assert!(e.contains("the data is token files"), "{e}");

    let s = Sampling {
        prompt: "a".into(),
        tokens: 5,
        temperature: 0.0,
        seed: 0,
    };
    let e = t.sample(&run.env, &s).unwrap_err();
    assert!(e.contains("no tokenizer"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Sampling needs no token files: a trainer for the model alone samples
/// what one with the data does and cannot train. Text files are still
/// read, since they give the vocabulary.
#[test]
fn samples_without_token_files() {
    let dir = data("model");
    let mut t = Trainer::new(&program(), &dir, None).unwrap();
    t.set_tokenizer(letters(30)).unwrap();
    let run = t.run::<f32>(RunOptions::new(100, 0), |_| {}).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();

    let empty = temp_dir("model-empty");
    let mut m = Trainer::for_model(&program(), &empty, None).unwrap();
    m.set_tokenizer(letters(30)).unwrap();
    let s = Sampling {
        prompt: String::new(),
        tokens: 6,
        temperature: 0.0,
        seed: 0,
    };
    assert_eq!(m.sample(&run.env, &s).unwrap(), "hov}fm");
    let e = m.run::<f32>(RunOptions::new(1, 0), |_| {}).err().unwrap();
    assert_eq!(e, "training needs the data files, which were not read");

    let tiny = frugl_front::compile(TINY).unwrap();
    let e = Trainer::for_model(&tiny, &empty, None).err().unwrap();
    assert!(e.starts_with("cannot find the data file"), "{e}");
    std::fs::remove_dir_all(&empty).unwrap();
}

/// With a tokenizer, a model trained on token files samples text that
/// starts after the end-of-text token, or continues a prompt.
#[test]
fn samples_token_models_with_a_tokenizer() {
    let dir = data("sample");
    let mut t = Trainer::new(&program(), &dir, None).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(!t.can_sample());
    t.set_tokenizer(letters(30)).unwrap();
    assert!(t.can_sample());
    let run = t.run::<f32>(RunOptions::new(100, 0), |_| {}).unwrap();
    let mut s = Sampling {
        prompt: String::new(),
        tokens: 6,
        temperature: 0.0,
        seed: 0,
    };
    // Each token k is followed by k + 7 mod 30 and the end-of-text token
    // is 0, so a trained model continues with 7, 14, 21, 28, 5 and 12.
    assert_eq!(t.sample(&run.env, &s).unwrap(), "hov}fm");
    // The prompt is tokens 2 and 9, which 16, 23 and then the end-of-text
    // token 0 follow. A sample ends there, before the next document.
    s.prompt = "cj".into();
    t.check_sampling(&s).unwrap();
    assert_eq!(t.sample(&run.env, &s).unwrap(), "qx");
    // `a` is the end-of-text token, which no text encodes to.
    s.prompt = "ca".into();
    let e = t.check_sampling(&s).unwrap_err();
    assert_eq!(
        e,
        "the prompt has 'a', which the tokenizer has no token for"
    );
    assert_eq!(t.sample(&run.env, &s).unwrap_err(), e);

    // A tokenizer may have more tokens than the model, as Gemma 3's has an
    // image token. A prompt with one of them is refused.
    t.set_tokenizer(letters(31)).unwrap();
    s.prompt = "c\u{7f}".into();
    let e = t.check_sampling(&s).unwrap_err();
    assert_eq!(
        e,
        "the prompt has token 30 (\"\\u{7f}\"), but the model has 30 tokens"
    );

    // A tokenizer may have fewer tokens than the loss has classes. Token 22
    // is followed by 29, which 29 letters have no token for, so sampling
    // draws the most likely of the others.
    t.set_tokenizer(letters(29)).unwrap();
    s.prompt = "w".into();
    s.tokens = 1;
    let got = t.sample(&run.env, &s).unwrap();
    assert!(got.len() <= 1 && !got.contains('~'), "{got:?}");

    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let mut text = Trainer::new(&frugl_front::compile(TINY).unwrap(), &tiny, None).unwrap();
    let e = text.set_tokenizer(letters(30)).unwrap_err();
    assert_eq!(e, "a tokenizer is for .bin token files, the data is text");
}

/// With the portable GEMM the C step trains exactly as the f32 interpreter
/// does on token files.
#[test]
fn c_step_matches_the_interpreter_on_token_files() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = data("c");
    let t = Trainer::new(&program(), &dir, None).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let interp = t
        .run::<f32>(RunOptions::new(50, 2), |l| want.push(l.clone()))
        .unwrap();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let native = t
        .run_c(&c, RunOptions::new(50, 2), |l| got.push(l.clone()))
        .unwrap();
    assert_eq!(got, want);
    assert!(got.iter().any(|l| l.val.is_some()));
    assert_eq!(native.env.params, interp.env.params);
}

/// A file of 32-bit tokens trains as the same tokens in 16 bits do, and
/// `write_tokens` writes 16 bits for a vocabulary that fits them.
#[test]
fn trains_the_same_on_32_bit_token_files() {
    let short = data("short");
    let long = temp_dir("long");
    let wide = |n| pattern(n).into_iter().map(u32::from).collect::<Vec<u32>>();
    frugl_train::write_tokens(&long.join("train.bin"), &wide(2000), 1 << 17).unwrap();
    long_tokens(&long.join("val.bin"), &wide(300));
    let written = std::fs::read(long.join("train.bin")).unwrap();
    assert_eq!(
        written[..8],
        [20240801u32.to_le_bytes(), 7u32.to_le_bytes()].concat()
    );
    assert_eq!(written.len(), 1024 + 4 * 2000);
    frugl_train::write_tokens(&long.join("short.bin"), &wide(2000), 1 << 16).unwrap();
    let same = std::fs::read(long.join("short.bin")).unwrap();
    assert_eq!(same, std::fs::read(short.join("train.bin")).unwrap());
    let e = frugl_train::write_tokens(&long.join("short.bin"), &[3, 30], 30).unwrap_err();
    assert_eq!(e, "token 30 is not below the 30 tokens of the vocabulary");

    let m = program();
    let a = Trainer::new(&m, &short, None).unwrap();
    let b = Trainer::new(&m, &long, None).unwrap();
    assert!(matches!(
        b.sources[0].1.tokens().unwrap().ids(),
        Ids::Long(_)
    ));
    assert_eq!(a.sources, b.sources);
    let run = |t: &Trainer| t.run::<f32>(RunOptions::new(20, 5), |_| {}).unwrap();
    assert_eq!(run(&a).losses, run(&b).losses);
    std::fs::remove_dir_all(&short).unwrap();
    std::fs::remove_dir_all(&long).unwrap();
}

#[test]
fn bad_token_files_are_rejected() {
    let dir = data("bad");
    let m = program();
    let file = dir.join("bad.bin");
    let error = |header: [i32; 3], tokens: &[u16]| {
        write_tokens(&file, header, tokens);
        Trainer::new(&m, &dir, Some(&file)).err().unwrap()
    };
    let tokens = pattern(20);
    let n = tokens.len() as i32;
    let cases = [
        (
            [1234, 1, n],
            "not an llm.c token file (magic 1234). If it holds uint16 tokens and no header",
        ),
        ([20240520, 2, n], "unknown token file version 2"),
        ([20240801, 1, n], "unknown token file version 1"),
        (
            [20240520, 1, n + 1],
            "the header gives 21 tokens (42 bytes), but 40 bytes follow it",
        ),
        (
            [20240801, 7, n],
            "the header gives 20 tokens (80 bytes), but 40 bytes follow it",
        ),
    ];
    for (header, want) in cases {
        let e = error(header, &tokens);
        assert!(e.contains(want), "{e}");
    }
    // nanoGPT's tokens have no header. The command writes a file of its own
    // that has one, also where the path has a quote.
    #[cfg(unix)]
    if std::process::Command::new("python3")
        .arg("-V")
        .output()
        .is_ok()
    {
        let odd = dir.join("bob's");
        std::fs::create_dir_all(&odd).unwrap();
        let bare = odd.join("train.bin");
        let ids = pattern(2000);
        let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        std::fs::write(&bare, &bytes).unwrap();
        let e = frugl_train::read_data(&bare, false).unwrap_err();
        let command = e.lines().find(|l| l.contains("python3 -c")).expect(&e);
        let run = std::process::Command::new("sh")
            .args(["-c", command])
            .output();
        let run = run.unwrap();
        assert!(run.status.success(), "{run:?}");
        assert_eq!(std::fs::read(&bare).unwrap(), bytes);
        let data = frugl_train::read_data(&odd.join("train.tokens.bin"), false).unwrap();
        let frugl_train::Data::Tokens(tokens) = data else {
            panic!("{data:?}")
        };
        assert_eq!(tokens.ids(), Ids::Short(&ids));
        // More tokens than the header can count. The file has only a hole.
        let long = odd.join("long.bin");
        let file = std::fs::File::create(&long).unwrap();
        file.set_len(2 * (u64::from(u32::MAX) + 1)).unwrap();
        let e = frugl_train::read_data(&long, false).unwrap_err();
        assert!(e.contains("split it") && !e.contains("python3"), "{e}");
    }
    let e = error([20240520, 1, 8], &pattern(8));
    assert!(
        e.ends_with("bad.bin: 8 tokens, need more than T = 8: use a longer text or a smaller T"),
        "{e}"
    );
    let e = error([20240520, 1, 12], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 30, 0]);
    assert!(
        e.ends_with("bad.bin: token 30 at position 10, but the loss has 30 classes"),
        "{e}"
    );
    // Past the first 4 MiB, which the scan of a mapped file reads at once.
    let mut long = pattern(2_200_000);
    long[2_100_000] = 31;
    gpt2_tokens(&file, &long);
    let e = Trainer::new(&m, &dir, Some(&file)).err().unwrap();
    assert!(
        e.ends_with("bad.bin: token 31 at position 2100000, but the loss has 30 classes"),
        "{e}"
    );

    // A 32-bit token file can hold a token past 16 bits.
    let mut long: Vec<u32> = long.iter().map(|&k| k as u32).collect();
    long[2_100_000] = 70_000;
    long_tokens(&file, &long);
    let e = Trainer::new(&m, &dir, Some(&file)).err().unwrap();
    assert!(
        e.ends_with("bad.bin: token 70000 at position 2100000, but the loss has 30 classes"),
        "{e}"
    );

    std::fs::write(&file, [0u8; 100]).unwrap();
    let e = Trainer::new(&m, &dir, Some(&file)).err().unwrap();
    assert!(e.contains("too short for the header"), "{e}");

    let text = dir.join("train.txt");
    std::fs::write(&text, "hello, world").unwrap();
    let e = Trainer::new(&m, &dir, Some(&text)).err().unwrap();
    assert_eq!(e, "the data sources mix .txt text and .bin token files");
    std::fs::remove_dir_all(&dir).unwrap();
}
