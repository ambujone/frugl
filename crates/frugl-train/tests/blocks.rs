//! A model that drafts blocks: examples/blocks/blocks.frugl, small and on
//! the nursery rhymes.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{COptions, RunOptions, Sampling, Trainer};
use tools::have_cc;

const BLOCKS: &str = include_str!("../../../examples/blocks/blocks.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// One layer of 32 channels, blocks of 8 and a context of 32, so that runs
/// stay fast in debug builds.
const SMALL: [(&str, &str); 3] = [
    ("const T = 64;", "const T = 32;"),
    (
        "const B = 16;  const C = 96;  const L = 3;",
        "const B = 4;  const C = 32;  const L = 1;",
    ),
    ("AdamW(lr = 3e-3, wd = 0.05)", "AdamW(lr = 1e-2, wd = 0.05)"),
];

/// The small example with `edits`.
fn source(edits: &[(&str, &str)]) -> String {
    let mut src = BLOCKS.to_string();
    for (from, to) in SMALL.iter().chain(edits) {
        assert!(src.contains(from), "blocks.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    src
}

fn trainer(edits: &[(&str, &str)]) -> Result<Trainer, String> {
    let src = source(edits);
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "blocks.frugl", &src)));
    Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL])
}

fn sampling(temperature: f64, tokens: usize) -> Sampling {
    Sampling {
        prompt: "mary had a little lamb,\n".into(),
        tokens,
        temperature,
        seed: 5,
    }
}

/// The program without its `draft` clause samples one token a pass.
const PLAIN: [(&str, &str); 1] = [("draft     BLOCK;", "")];

/// Greedy decoding by blocks writes the text of greedy decoding one token at
/// a time while the text fits in the context, in fewer passes.
#[test]
fn greedy_blocks_write_the_greedy_text() {
    let t = trainer(&[]).unwrap();
    let run = t.run::<f32>(RunOptions::new(150, 0), |_| {}).unwrap();
    // 24 letters of prompt and 8 more fill the context of 32.
    let s = sampling(0.0, 8);
    let plain = trainer(&PLAIN).unwrap();
    assert_eq!(plain.draft, None);
    assert_eq!(
        t.sample(&run.env, &s).unwrap(),
        plain.sample(&run.env, &s).unwrap()
    );
    // Past the context the window moves by whole blocks, so only the
    // length is the same.
    let s = sampling(0.0, 60);
    assert_eq!(t.sample(&run.env, &s).unwrap().chars().count(), 60);
}

/// With the portable GEMM the C step trains as the interpreter does and its
/// forward model writes the same text by blocks.
#[test]
fn c_step_matches_the_interpreter_exactly() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = trainer(&[("eval      every 250", "eval      every 10")]).unwrap();
    let o = RunOptions::new(20, 1);
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let interp = t.run::<f32>(o.clone(), |l| want.push(l.clone())).unwrap();
    let options = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&options).unwrap();
    let native = t.run_c(&c, o, |l| got.push(l.clone())).unwrap();
    assert_eq!(got, want);
    assert!(got.iter().any(|l| l.val.is_some()));
    assert_eq!(native.env.params, interp.env.params);
    for s in [sampling(0.0, 40), sampling(0.8, 40)] {
        let text = t.sample(&interp.env, &s).unwrap();
        assert_eq!(t.sample_c(&c, &interp.env, &s).unwrap(), text);
        assert_eq!(text.chars().count(), 40);
    }
}

/// `draft` needs guesses of `batch.idx` and blocks that fill the context.
#[test]
fn draft_names_what_it_needs() {
    let e = trainer(&[(
        "mean(cross_entropy(logits[:, :T], tgt)) + mean(cross_entropy(logits[:, T:], idx))",
        "mean(cross_entropy(logits[:, :T], tgt))",
    )])
    .err()
    .unwrap();
    assert!(
        e.contains("`draft 8` needs a loss that guesses each token"),
        "{e}"
    );
    let e = trainer(&[("draft     BLOCK;", "draft     12;")])
        .err()
        .unwrap();
    assert!(
        e.contains("T must be a multiple of 12 and at least 24"),
        "{e}"
    );
    // A block as long as the row leaves no text before it to read.
    let e = trainer(&[("draft     BLOCK;", "draft     T;")])
        .err()
        .unwrap();
    assert!(
        e.contains("T must be a multiple of 32 and at least 64"),
        "{e}"
    );
}
