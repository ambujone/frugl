//! examples/autoresearch against the model of karpathy/autoresearch.
//!
//! `autoresearch_reference.py` next to this file runs the model of its
//! train.py from the same weights on the same batch and trains it with the
//! optimizers of the example. The losses below are its output. They cover the
//! value embeddings of every other layer, the windows of the layers, the
//! rotary tables in bf16, the norms of the queries and keys and the soft cap.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{Batch, COptions, RunOptions, Saved, Trainer};
use tools::{have_cc, largest};

const AUTORESEARCH: &str = include_str!("../../../examples/autoresearch/autoresearch.frugl");

/// How close the losses are in f64.
const TOLERANCE: f64 = 1e-9;

/// The losses of the 12 steps.
const LOSSES: [f64; 12] = [
    3.65413297597721,
    2.6147423410396082,
    1.9232353753748328,
    1.5068258247253516,
    1.1704823132731508,
    0.9112356774564203,
    0.697912295208548,
    0.532544411793477,
    0.4262432600303384,
    0.35667950746829946,
    0.31189354298092736,
    0.2851525803011436,
];

/// The example at the size of the reference, with `change` made to it.
fn small(change: [&str; 2]) -> Trainer {
    let mut src = AUTORESEARCH.to_string();
    for [from, to] in [
        ["V = 30;", "V = 32;"],
        ["B = 8;", "B = 2;"],
        ["T = 32;", "T = 8;"],
        ["STEPS = 120;", "STEPS = 12;"],
        // F.rms_norm takes the epsilon of the dtype, here f64.
        ["EPS = 1.1920929e-07;", "EPS = 2.220446049250313e-16;"],
        change,
    ] {
        assert!(src.contains(from), "{from}");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src).unwrap_or_else(|e| {
        panic!(
            "{}",
            frugl_front::render_all(&e, "autoresearch.frugl", &src)
        )
    });
    let text = "abcdefghijklmnopqrstuvwxyz";
    Trainer::from_texts(&m, &[text, text]).unwrap()
}

/// The weights and the batch of the reference.
fn start(t: &Trainer) -> (Vec<Saved>, Batch) {
    let weights = (t.fwd.params.iter().enumerate())
        .map(|(k, p)| Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: (0..p.ty.shape.iter().product())
                .map(|i: usize| ((i * 37 + k * 11) % 101) as f32 / 256.0 - 50.0 / 256.0)
                .collect(),
        })
        .collect();
    let tokens = |a: usize, b: usize| (0..16).map(|i| ((i * a + b) % 32) as f64).collect();
    let batch = Batch {
        idx: tokens(7, 3),
        tgt: tokens(5, 1),
        mask: None,
        adv: None,
    };
    (weights, batch)
}

/// The largest difference between `losses` and those of the first `steps` steps
/// of autoresearch.
fn error(losses: &[f64], steps: usize) -> f64 {
    assert_eq!(losses.len(), steps);
    let pairs = losses.iter().zip(LOSSES);
    largest(pairs.map(|(a, b)| (a - b).abs()))
}

/// The losses of `steps` steps of `t` in f64 from the start of the reference.
fn losses(t: &Trainer, steps: usize) -> Vec<f64> {
    let (weights, batch) = start(t);
    let options = RunOptions {
        from: Some(weights),
        batch: Some(&batch),
        ..RunOptions::new(steps as u64, 0)
    };
    t.run::<f64>(options, |_| {}).unwrap().losses
}

#[test]
fn trains_like_autoresearch() {
    let t = small(["", ""]);
    let wide = error(&losses(&t, LOSSES.len()), LOSSES.len());
    println!("off by {wide:e} in f64");
    assert!(wide < TOLERANCE, "f64: {wide}");
    if have_cc() {
        let (weights, batch) = start(&t);
        let options = RunOptions {
            from: Some(weights),
            batch: Some(&batch),
            ..RunOptions::new(LOSSES.len() as u64, 0)
        };
        let c = t.build_c(&COptions::default()).unwrap();
        let native = t.run_c(&c, options, |_| {}).unwrap();
        let native = error(&native.losses, LOSSES.len());
        println!("off by {native:e} in C");
        assert!(native < 2e-5, "C: {native}");
    }
}

/// With the portable GEMM the C step gives the bits of the f32 interpreter:
/// the losses, the params and the optimizer state.
#[test]
fn c_gives_the_bits_of_the_interpreter() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = small(["", ""]);
    let (weights, batch) = start(&t);
    let options = || RunOptions {
        from: Some(weights.clone()),
        batch: Some(&batch),
        ..RunOptions::new(4, 0)
    };
    let mut logs = Vec::new();
    let run = t.run::<f32>(options(), |l| logs.push(l.clone())).unwrap();
    let portable = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&portable).unwrap();
    let mut native = Vec::new();
    let c_run = t.run_c(&c, options(), |l| native.push(l.clone())).unwrap();
    assert_eq!(native, logs);
    assert_eq!(c_run.env.params, run.env.params);
    assert_eq!(c_run.env.states, run.env.states);
}

/// A program with one layer not as in autoresearch ends elsewhere, so the
/// test above can fail. The first steps show it.
#[test]
fn a_change_shows_in_the_losses() {
    for change in [
        ["l % 2 == (L - 1) % 2", "l % 2 != (L - 1) % 2"],
        ["l % 4 == 3 or l == L - 1", "l % 4 == 3"],
        ["l % 4 == 3 or", "l % 4 == 2 or"],
        ["var window = T / 2 + 1;", "var window = T / 2;"],
        ["cos(freqs) as bf16 as f32", "cos(freqs)"],
    ] {
        let e = error(&losses(&small(change), 2), 2);
        println!("off by {e:e} with {change:?}");
        assert!(e > TOLERANCE, "{change:?}: {e}");
    }
}

/// With an odd number of layers the value embeddings are those of the even
/// layers, as `has_ve` of autoresearch gives them: the model builds what it
/// builds with those layers named one by one.
#[test]
fn builds_with_an_odd_number_of_layers() {
    let graph = |src: &str| {
        let m = frugl_front::compile(src).unwrap();
        let text = frugl_ir::text::print(&m.graph);
        // Without the places in the source, which differ.
        (text.split(", span=").enumerate())
            .map(|(k, part)| {
                if k == 0 {
                    part
                } else {
                    &part[part.find(')').unwrap()..]
                }
            })
            .collect::<String>()
    };
    for n in [3, 5, 7] {
        let src = AUTORESEARCH.replacen("L = 6;", &format!("L = {n};"), 1);
        let even: Vec<String> = (0..n)
            .filter(|l| l % 2 == (n - 1) % 2)
            .map(|l| format!("l == {l}"))
            .collect();
        let by_hand = src.replacen("if has_ve(l) {", &format!("if {} {{", even.join(" or ")), 1);
        assert_ne!(src, by_hand);
        assert_eq!(graph(&src), graph(&by_hand), "L = {n}");
        let t = small(["L = 6;", &format!("L = {n};")]);
        let ve = t.fwd.params.iter().find(|p| p.name == "ve").unwrap();
        assert_eq!(ve.ty.shape[0], even.len());
    }
}

/// Small models whose layers differ by four conditions of `%`, `floor`,
/// `and`, `or` and `not`: the portable C step gives the bits of the f32
/// interpreter for each.
#[test]
fn chosen_layers_give_the_bits_of_the_interpreter() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let conditions = [
        "l % 2 == 0",
        "floor(l / 2) == 1 or l == L - 1",
        "not (l % 3 == 1) and l >= 1",
        "(l + 1) % 4 != 0 and not (l < 2)",
    ];
    for c in conditions {
        let src = format!(
            "const V = 8; const B = 2; const T = 4; const C = 8; const L = 5;\n\
             model M {{\n  param wte: f32[V, C] = normal(0.5);\n  param w: f32[L, C, C] = normal(0.3);\n  \
             param b: f32[L, C] = normal(0.1);\n  param out: f32[V, C] = normal(0.3);\n}}\n\
             fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {{\n  var h = m.wte[idx];\n  \
             for l in 0..L {{\n    if {c} {{\n      h = h + tanh(h @ m.w[l].T);\n    }} \
             else if l % 2 == 1 {{\n      h = h * exp(m.b[l]);\n    }} else {{\n      \
             h = softmax(h, -1) + m.b[l];\n    }}\n  }}\n  return h @ m.out.T;\n}}\n\
             train t {{\n  model M;\n  data train = tokens(\"a.txt\", B, T);\n  \
             loss mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));\n  \
             optimizer AdamW(lr = 1e-2);\n  steps 3;\n}}\n"
        );
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t.frugl", &src)));
        let t = Trainer::from_texts(&m, &["abcdefgh"]).unwrap();
        let tokens = |a: usize, b: usize| (0..8).map(|i| ((i * a + b) % 8) as f64).collect();
        let batch = Batch {
            idx: tokens(3, 1),
            tgt: tokens(5, 2),
            mask: None,
            adv: None,
        };
        let options = || RunOptions {
            batch: Some(&batch),
            ..RunOptions::new(3, 0)
        };
        let mut logs = Vec::new();
        let run = t.run::<f32>(options(), |l| logs.push(l.clone())).unwrap();
        let portable = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c_build = t.build_c(&portable).unwrap();
        let mut native = Vec::new();
        let c_run = t
            .run_c(&c_build, options(), |l| native.push(l.clone()))
            .unwrap();
        assert_eq!(native, logs, "{c}");
        assert_eq!(c_run.env.params, run.env.params, "{c}");
        assert_eq!(c_run.env.states, run.env.states, "{c}");
    }
}
