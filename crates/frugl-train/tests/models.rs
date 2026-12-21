//! The programs of `examples/models` compile at the same size, and small
//! copies of them train in C as in the interpreter.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{COptions, RunOptions, Trainer};
use std::thread;
use tools::have_cc;

macro_rules! model {
    ($file:literal) => {
        (
            $file,
            include_str!(concat!("../../../examples/models/", $file)),
        )
    };
}

const MODELS: [(&str, &str); 6] = [
    model!("gpt2.frugl"),
    model!("llama.frugl"),
    model!("gemma.frugl"),
    model!("qwen3.frugl"),
    model!("mixtral.frugl"),
    model!("qwen3.5.frugl"),
];
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");

fn compile(name: &str, src: &str) -> frugl_front::Module {
    frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, name, src)))
}

/// The README compares their losses, so none may have many more weights.
#[test]
fn all_have_about_the_same_number_of_weights() {
    let sizes: Vec<usize> = MODELS
        .iter()
        .map(|(name, src)| {
            let m = compile(name, src);
            m.graph.params.iter().map(|p| p.ty.elems()).sum()
        })
        .collect();
    let (min, max) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
    assert!(*max as f64 <= 1.03 * *min as f64, "{sizes:?}");
}

/// With 1 layer of each kind and 8 channels.
#[test]
fn small_copies_train_in_c_as_in_the_interpreter() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let check = |name: &str, src: &str| {
        let mut src = src.to_string();
        for (from, to) in [
            ("const WIDTH = 128;", "const WIDTH = 8;"),
            ("const CONTEXT = 128;", "const CONTEXT = 12;"),
            ("const BATCH = 16;", "const BATCH = 2;"),
            ("const LAYERS = 4;", "const LAYERS = 2;"),
            ("const HEADS = 4;", "const HEADS = 2;"),
        ] {
            assert!(src.contains(from), "{name} no longer has `{from}`");
            src = src.replacen(from, to, 1);
        }
        let src = src
            .replace("const WINDOW = 16;", "const WINDOW = 3;")
            .replace("const DELTAS = 3;", "const DELTAS = 1;")
            .replace("const HIDDEN = 352;", "const HIDDEN = 24;")
            .replace("const HIDDEN = 316;", "const HIDDEN = 24;")
            .replace("const HIDDEN = 44;", "const HIDDEN = 3;");
        let t = Trainer::from_texts(&compile(name, &src), &[RHYMES, RHYMES]).unwrap();
        let interp = t.run::<f32>(RunOptions::new(3, 1), |_| {}).unwrap();
        let opts = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = t.build_c(&opts).unwrap();
        let native = t.run_c(&c, RunOptions::new(3, 1), |_| {}).unwrap();
        assert_eq!(native.losses, interp.losses, "{name}");
        assert_eq!(native.env.params, interp.env.params, "{name}");
        assert_eq!(native.env.states, interp.env.states, "{name}");
    };
    thread::scope(|s| {
        for (name, src) in MODELS {
            s.spawn(move || check(name, src));
        }
    });
}
