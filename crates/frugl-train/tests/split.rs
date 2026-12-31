//! A training step split by layers over two cards gives the losses, params,
//! optimizer state and saved checkpoint of one card bit for bit, unless it
//! says that it rounds otherwise.
//!
//! Here the cards are two arenas on one CPU, for the C step and for the CUDA
//! step as it runs without a GPU. With `FRUGL_CUDA_NVCC=1` and two GPUs the
//! CUDA part runs on both.

use crate::small::portable;
use crate::tools::have_cc;
use frugl_ir::DType;
use frugl_plan::{Allow, Fit, FitError};
use frugl_sched::Target;
use frugl_train::{
    Checkpoint, Device, Keep, Log, Lora, NewOptions, Run, RunOptions, Saves, Trainer, Tune,
    Weights, hf_program,
};
use std::path::{Path, PathBuf};

const LOSS: &str = "mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));";
const WEIGHED: &str = "sum(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V) * batch.mask) / sum(batch.mask);";

fn examples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

fn compile(name: &str, src: &str) -> frugl_front::Module {
    frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, name, src)))
}

/// The example `name` after `edits`, with its frozen params stored as
/// `weights`.
fn example(name: &str, edits: &[(&str, &str)], weights: Weights) -> Trainer {
    let path = examples().join(name);
    let mut src = std::fs::read_to_string(&path).unwrap();
    for &(from, to) in edits {
        assert!(src.contains(from), "{name} no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = compile(name, &src);
    let mut t = Trainer::with_weights(&m, path.parent().unwrap(), None, weights).unwrap();
    // Nothing here writes text, whose models take long to compile.
    t.write_no_text();
    t
}

/// The tiny example with 5 layers, whose head is its embedding, and `edits`.
fn tiny(edits: &[(&str, &str)]) -> Trainer {
    let layers = [("const L = 2; ", "const L = 5; ")];
    let edits: Vec<_> = layers.iter().chain(edits).copied().collect();
    example("tiny/tiny.frugl", &edits, Weights::F32)
}

/// Gives the tiny example a head of its own. Only one card then has a gradient
/// for the token table.
const HEAD: [(&str, &str); 2] = [
    (
        "  param wpe: ",
        "  param head:   f32[Vp, C]      = normal(0.02);\n  param wpe: ",
    ),
    ("@ m.wte.T; ", "@ m.head.T; "),
];

/// Batches that a step adds up, a clipped gradient, a loss weighed by its
/// targets and dropout before the layers and in the last one.
const ALL: [(&str, &str); 5] = [
    ("  steps ", "  accumulate 3; clip_grad_norm 1.0;\n  steps "),
    (LOSS, WEIGHED),
    (
        "var x = m.wte[idx] + m.wpe[0:T];",
        "var x = dropout(m.wte[idx] + m.wpe[0:T], 0.1);",
    ),
    ("x = x + linear(gelu(", "x = x + dropout(linear(gelu("),
    (
        "m.proj_w[l], m.proj_b[l]);",
        "m.proj_w[l], m.proj_b[l]), 0.2);",
    ),
];

/// The tiny example with LoRA on three projections of each layer and the
/// other params frozen as `weights`.
fn lora(weights: Weights) -> Trainer {
    let edits = [
        ("const L = 2; ", "const L = 4; "),
        (
            "  param lnf_b:  f32[C]          = zeros;\n",
            "  param lnf_b:  f32[C]          = zeros;\n  param lora_down: f32[L, 4, C] = normal(0.02);\n  param lora_up:   f32[L, 3*C, 4] = zeros;\n",
        ),
        (
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]))",
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.lora_down[l].T) @ m.lora_up[l].T)",
        ),
        (
            "  steps",
            "  freeze wte, wpe, *_w, *_b;\n  accumulate 2;\n  steps",
        ),
    ];
    example("tiny/tiny.frugl", &edits, weights)
}

/// The tiny example with a vocabulary so large that the logits take most of
/// the memory, and frozen embeddings. In bf16 a CUDA step of the last layer
/// needs less working memory than its evaluation.
fn wide_logits() -> Trainer {
    let edits = [
        (
            "const V = 30;  const Vp = 32;",
            "const V = 8190; const Vp = 8192;",
        ),
        ("  steps ", "  freeze wte, wpe;\n  steps "),
    ];
    example("tiny/tiny.frugl", &edits, Weights::F32)
}

/// A mixture of experts as `frugl new` writes it, with 4 layers, LoRA on the
/// attention and on each expert and the other weights in q4, but two of each
/// expert in fp4.
fn mixture() -> Trainer {
    let config = include_str!("qwen3_moe_config.json");
    let config = config.replace("\"num_hidden_layers\": 2", "\"num_hidden_layers\": 4");
    let o = NewOptions {
        batch: 2,
        context: 8,
        file: "moe.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(2, Lora::targets("all").unwrap())),
        tune: Tune::Text,
    };
    let src = hf_program(config.as_bytes(), &o).unwrap();
    let store = "  store q4 for frozen, fp4 for up_w, down_w;\n  steps ";
    let src = src.replacen("  steps ", store, 1);
    let dir = frugl_codegen_c::new_temp_dir("split-moe").unwrap();
    let tokens: Vec<u32> = (0..640).map(|i| i * i % 31).collect();
    for file in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(file), &tokens, 32).unwrap();
    }
    let t = Trainer::with_weights(&compile("moe.frugl", &src), &dir, None, Weights::Q4).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    t
}

fn cc() -> bool {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
    }
    have_cc()
}

fn target(device: Device) -> Target {
    match device {
        Device::Cpu => Target::Cpu,
        _ => Target::Cuda,
    }
}

/// `t` split over two cards with `budget` bytes on each.
fn split(mut t: Trainer, budget: Option<u64>, device: Device) -> Trainer {
    let fits = t.split_for(budget, target(device)).unwrap();
    assert!((1..t.layers()).contains(&t.split_at().unwrap()));
    for f in fits {
        assert!(budget.is_none_or(|b| f.total_bytes() <= b));
    }
    t
}

/// The logs and the run of `t` on `device`.
fn train(t: &Trainer, device: Device, o: &RunOptions) -> (Vec<Log>, Run<f32>) {
    let c = t.build_native(&portable(), device, || {}).unwrap();
    let mut logs = Vec::new();
    let run = t.run_c(&c, o.clone(), |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

/// Asserts that two runs have the same losses, params and state bit for bit.
fn same(what: &str, a: &(Vec<Log>, Run<f32>), b: &(Vec<Log>, Run<f32>)) {
    let bits = |l: &[Log]| {
        let bits = l
            .iter()
            .map(|l| (l.loss.to_bits(), l.val.map(f64::to_bits)));
        bits.collect::<Vec<_>>()
    };
    assert_eq!(bits(&a.0), bits(&b.0), "{what}: losses");
    assert_eq!(a.1.env.params, b.1.env.params, "{what}: params");
    assert_eq!(a.1.env.states, b.1.env.states, "{what}: states");
}

/// Asserts that the losses of two runs differ by less than 1e-4.
fn close(what: &str, a: &[Log], b: &[Log]) {
    assert_eq!(a.len(), b.len(), "{what}: steps");
    for (a, b) in a.iter().zip(b) {
        let (a, b) = (a.val.unwrap_or(a.loss), b.val.unwrap_or(b.loss));
        assert!((a - b).abs() < 1e-4, "{what}: {a} {b}");
    }
}

/// Asserts that the trainer `t` makes trains on two cards as on one, and
/// that the model changes. Returns whether the split says that it rounds
/// otherwise. On a GPU only the losses have to be close then.
fn as_one(what: &str, t: impl Fn() -> Trainer, device: Device) -> bool {
    let o = RunOptions {
        eval_first: true,
        ..RunOptions::new(3, 2)
    };
    let one = train(&t(), device, &o);
    let two = split(t(), None, device);
    let at = two.split_at().unwrap();
    let run = train(&two, device, &o);
    if device == Device::Cuda && two.split_rounds() {
        close(what, &one.0, &run.0);
    } else {
        same(what, &one, &run);
    }
    let bits = |i: usize| one.0[i].loss.to_bits();
    assert!(bits(1) != bits(2), "{what}: the loss stays the same");
    println!("{what}: cut before layer {at} of {}", two.layers());
    two.split_rounds()
}

/// The models that every device trains. A tied head and the token table share
/// a gradient. On one card a GEMM adds the part of the table to that of the
/// head. In a split the head is on the other card and a loop adds the rows one
/// by one, which cuBLAS rounds otherwise.
fn on_two_cards(device: Device) {
    let tied = [
        as_one("tied embedding", || tiny(&[]), device),
        as_one("accumulate, clip, dropout", || tiny(&ALL), device),
    ];
    assert_eq!(tied, [device != Device::Cpu; 2]);
    let all: Vec<_> = HEAD.iter().chain(&ALL).copied().collect();
    let rounds = [
        as_one("own head", || tiny(&HEAD), device),
        as_one("own head, accumulate, clip, dropout", || tiny(&all), device),
        as_one("LoRA on bf16", || lora(Weights::Bf16), device),
        as_one("LoRA on q4", || lora(Weights::Q4), device),
        as_one("LoRA on experts", mixture, device),
    ];
    assert_eq!(rounds, [false; 5]);
}

/// The gradient of a matrix that layers on both cards read is a sum over the
/// cards, which a GEMM of one card adds to another. The split says so.
#[test]
fn a_split_says_when_it_rounds_otherwise() {
    if !cc() {
        return;
    }
    let shared = || {
        tiny(&[
            ("param attn_w: f32[L, C, C]", "param attn_w: f32[C, C]"),
            ("m.attn_w[l]", "m.attn_w"),
        ])
    };
    for (device, rounds) in [(Device::Cpu, false), (Device::CudaEmulated, true)] {
        let two = split(shared(), None, device);
        assert_eq!(two.split_rounds(), rounds);
        let o = RunOptions::new(4, 2);
        let (one, two) = (train(&shared(), device, &o), train(&two, device, &o));
        assert_eq!(one.1.env.params != two.1.env.params, rounds);
        close("shared matrix", &one.0, &two.0);
    }
}

/// The layers of Gemma 4 read values of a stack in an order that some cuts do
/// not keep, and wait for each other after others. The split takes one that
/// runs, also where the search starts at one that does not.
#[test]
fn a_split_leaves_out_cuts_that_cannot_run() {
    if !cc() {
        return;
    }
    let o = NewOptions {
        batch: 2,
        context: 8,
        file: "gemma.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(2, vec!["q", "v"])),
        tune: Tune::Text,
    };
    let src = hf_program(include_bytes!("gemma4_config.json"), &o).unwrap();
    let dir = frugl_codegen_c::new_temp_dir("split-gemma").unwrap();
    let tokens: Vec<u32> = (0..640).map(|i| i * i % 31).collect();
    for file in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(file), &tokens, 32).unwrap();
    }
    let m = compile("gemma.frugl", &src);
    let t = || Trainer::with_weights(&m, &dir, None, Weights::Bf16).unwrap();
    as_one("Gemma 4", t, Device::CudaEmulated);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_c_step_trains_on_two_cards_as_on_one() {
    if cc() {
        on_two_cards(Device::Cpu);
    }
}

#[test]
fn the_cuda_step_trains_on_two_cards_as_on_one() {
    if cc() {
        on_two_cards(match std::env::var_os("FRUGL_CUDA_NVCC") {
            Some(v) if v == "1" => Device::Cuda,
            _ => Device::CudaEmulated,
        });
    }
}

/// Layers of two kinds, experts, recurrent layers, sparse attention, a
/// second head, another optimizer and rows of different length.
#[test]
fn other_models_train_on_two_cards_as_on_one() {
    if !cc() {
        return;
    }
    for name in [
        "designs/deltanet.frugl",
        "designs/moe.frugl",
        "designs/mamba.frugl",
        "designs/sparse.frugl",
        "designs/mtp.frugl",
        "muon/muon.frugl",
        "questions/questions.frugl",
        "names/names.frugl",
    ] {
        as_one(name, || example(name, &[], Weights::F32), Device::Cpu);
    }
}

/// A split run saves the checkpoint of a run on one card, byte for byte. A
/// run on one card goes on from it and a split run from that of one card,
/// with the losses, params and state of one long run.
#[test]
fn checkpoints_of_two_cards_are_those_of_one() {
    if !cc() {
        return;
    }
    let dir = frugl_codegen_c::new_temp_dir("split").unwrap();
    for (what, t) in [
        ("all", (|| tiny(&ALL)) as fn() -> Trainer),
        ("lora", || lora(Weights::Q4)),
    ] {
        let two = || split(t(), None, Device::Cpu);
        let save = |t: &Trainer, name: &str| {
            let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
            let mut run = t.train_c(&c, RunOptions::new(2, 5), |_| {}).unwrap();
            let path = dir.join(name);
            run.save(&path, 2).unwrap();
            std::fs::read(&path).unwrap()
        };
        let one = save(&t(), "one.ckpt");
        assert_eq!(
            one,
            save(&two(), "two.ckpt"),
            "{what}: the checkpoints differ"
        );
        let whole = train(&t(), Device::Cpu, &RunOptions::new(4, 5));
        for (t, from) in [(t(), "two.ckpt"), (two(), "one.ckpt")] {
            let o = RunOptions {
                resume: Some(Checkpoint::read(&dir.join(from)).unwrap()),
                ..RunOptions::new(2, 5)
            };
            let rest = train(&t, Device::Cpu, &o);
            assert_eq!(rest.0[..], whole.0[2..], "{what}: from {from}");
            assert_eq!(rest.1.env.params, whole.1.env.params, "{what}: from {from}");
            assert_eq!(rest.1.env.states, whole.1.env.states, "{what}: from {from}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model that does not fit in a budget on one card trains split over two
/// with that budget on each, and with the same bits. The arenas are as large
/// as the plans say.
#[test]
fn a_model_too_large_for_one_card_fits_on_two() {
    if !cc() {
        return;
    }
    let t = || {
        let mut t = tiny(&[("  steps ", "  accumulate 2;\n  steps ")]);
        t.allow = Allow::default();
        t
    };
    let least = |r: Result<Fit, FitError>| match r {
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("1 byte is enough: {:?}", r.map(|f| f.total_bytes())),
    };
    let whole = least(t().fit_for(Some(1), Target::Cpu));
    let budget = whole * 3 / 4;
    assert!(t().fit_for(Some(budget), Target::Cpu).is_err());
    let mut two = t();
    let fits = two.split_for(Some(budget), Target::Cpu).unwrap();
    assert!(fits.iter().all(|f| f.total_bytes() <= budget));
    let c = two.build_native(&portable(), Device::Cpu, || {}).unwrap();
    // An arena holds a 64-byte header before the planned memory.
    let arenas = [c.arena_bytes, c.device_bytes].map(|b| b as u64);
    assert_eq!(arenas, [0, 1].map(|i| fits[i].total_bytes() + 64));
    let o = RunOptions::new(3, 2);
    let one = train(&t(), Device::Cpu, &o);
    same("budget", &one, &train(&two, Device::Cpu, &o));

    let e = t().split_for(Some(1), Target::Cpu).err().unwrap();
    assert!(e.contains("split over two GPUs with layer"), "{e}");
    assert!(e.contains("smallest plan"), "{e}");
    // The budget that the error names is enough and a byte less is not.
    let least = named(&e);
    assert!(t().split_for(Some(least), Target::Cpu).is_ok());
    assert!(t().split_for(Some(least - 1), Target::Cpu).is_err());
}

/// The bytes of the smallest budget that the refusal `e` names.
fn named(e: &str) -> u64 {
    let (_, least) = e.split_once("smallest budget that fits is ").expect(e);
    let mut words = least.split(['(', ' ']);
    let bytes = words.find_map(|w| w.parse::<u64>().ok().filter(|b| *b > 9999));
    bytes.expect(e)
}

/// The evaluation of each card runs in the memory of its step, which can need
/// less than the evaluation. Both keep to the smallest budget.
#[test]
fn a_split_counts_its_evaluation() {
    if !cc() {
        return;
    }
    let stored = Allow {
        activations: Some(DType::BF16),
        optimizer: None,
    };
    for allow in [Allow::default(), stored] {
        for (name, trainer) in [
            ("tiny", (|| tiny(&[])) as fn() -> Trainer),
            ("lora", || lora(Weights::Q4)),
            ("wide", wide_logits),
        ] {
            for device in [Device::Cpu, Device::CudaEmulated] {
                let t = || {
                    let mut t = trainer();
                    t.allow = allow;
                    t
                };
                let e = t().split_for(Some(1), target(device)).err().unwrap();
                let budget = named(&e);
                let mut two = t();
                let fits = two.split_for(Some(budget), target(device)).unwrap();
                let c = two.build_native(&portable(), device, || {}).unwrap();
                for (arena, fit) in [c.arena_bytes, c.device_bytes].into_iter().zip(&fits) {
                    let what = format!("{name} {allow:?} {device:?}");
                    let taken = arena as u64 + fit.outside;
                    assert!(taken <= budget + 64, "{what}: {taken} of {budget}");
                }
            }
        }
    }
}

/// A program without two layers says what a split needs.
#[test]
fn one_layer_does_not_split() {
    let mut t = example(
        "tiny/tiny.frugl",
        &[("const L = 2; ", "const L = 1; ")],
        Weights::F32,
    );
    let e = t.split_for(None, Target::Cpu).err().unwrap();
    assert!(e.contains("`for l in 0..L`"), "{e}");
}

/// With a budget in which one card trains only with weights in host memory,
/// each card of a split has all its weights and trains with the bits of one.
/// A budget that is too small for that says so before the first step.
#[test]
fn a_split_keeps_its_weights_on_the_cards() {
    if !cc() {
        return;
    }
    let device = Device::CudaEmulated;
    for weights in [Weights::Bf16, Weights::Q8, Weights::Q4] {
        // The activations stay in f32, so the bits have to be those of one.
        let lora = || {
            let mut t = lora(weights);
            t.allow = Allow::default();
            t
        };
        // The largest budget in which weights of one card wait.
        let budgets = (1..90).rev().map(|n| n * 8192);
        let waits = |b: &u64| {
            let fit = lora().fit_for(Some(*b), target(device));
            fit.is_ok_and(|f| f.hosted.is_some())
        };
        let budget = budgets.into_iter().find(waits);
        assert!(budget.is_some());
        let mut two = lora();
        for fit in two.split_for(budget, target(device)).unwrap() {
            assert!(fit.hosted.is_none());
            assert!(Some(fit.total_bytes()) <= budget);
        }
        let o = RunOptions::new(3, 2);
        let one = train(&lora(), device, &o);
        same("a budget", &one, &train(&two, device, &o));
        match lora().split_for(Some(1), target(device)) {
            Err(e) => assert!(e.to_string().contains("does not fit"), "{e}"),
            Ok(_) => panic!("1 byte fits"),
        }
    }
}

/// A split run that saves on its way writes the checkpoint of one card at
/// that step, and two cards and one go on from it to the end of the whole run.
#[test]
fn a_split_run_saves_on_its_way() {
    if !cc() {
        return;
    }
    let dir = frugl_codegen_c::new_temp_dir("split-way").unwrap();
    let path = dir.join("run.ckpt");
    for device in [Device::Cpu, Device::CudaEmulated] {
        let trainer = |cards| match cards {
            2 => split(lora(Weights::Q4), None, device),
            _ => lora(Weights::Q4),
        };
        // The whole run on `cards` and its first save.
        let saving = |cards| {
            let first = std::cell::OnceCell::new();
            let keep = Keep {
                path: &path,
                saves: &Saves::All,
                every: std::time::Duration::ZERO,
                before: &|| Ok(()),
                told: &|step, saved| {
                    saved.unwrap();
                    first.get_or_init(|| (step, std::fs::read(&path).unwrap()));
                },
            };
            let o = RunOptions {
                keep: Some(keep),
                ..RunOptions::new(4, 2)
            };
            let run = train(&trainer(cards), device, &o);
            (run, first.into_inner().unwrap())
        };
        let (one, (at, file)) = saving(1);
        let (two, saved) = saving(2);
        same("saves on the way", &one, &two);
        assert_eq!(at, 1);
        assert!(saved == (at, file), "the first saves differ");
        std::fs::write(&path, &saved.1).unwrap();
        for cards in [1, 2] {
            let rest = RunOptions {
                resume: Some(Checkpoint::read(&path).unwrap()),
                ..RunOptions::new(3, 2)
            };
            let rest = train(&trainer(cards), device, &rest);
            assert_eq!(rest.0[..], two.0[1..], "on {cards}");
            assert_eq!(rest.1.env.params, two.1.env.params, "on {cards}");
            assert_eq!(rest.1.env.states, two.1.env.states, "on {cards}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A split run says that its params are NaN, which are then never saved.
#[test]
fn a_split_run_tells_that_its_params_are_nan() {
    if !cc() {
        return;
    }
    let update = "p = p - lr * (mh / (sqrt(vh) + eps) + wd * p);";
    let nan = format!("{update}\n    p = p + 0.0 / (3.0 - t);");
    let t = split(tiny(&[(update, &nan)]), None, Device::CudaEmulated);
    let c = t
        .build_native(&portable(), Device::CudaEmulated, || {})
        .unwrap();
    for (steps, broken) in [(2, false), (3, true)] {
        let mut run = t.train_c(&c, RunOptions::new(steps, 5), |_| {}).unwrap();
        assert_eq!(run.is_broken(), broken, "after {steps} steps");
    }
}
