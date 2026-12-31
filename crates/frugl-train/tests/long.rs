//! A step on a long text, which computes the scores of attention for a few
//! rows at a time and lets the values for the backward pass wait in host memory,
//! gives the bits of the plain step.

use crate::small::portable;
use crate::tools::have_cc;
use frugl_ir::Op;
use frugl_plan::{Allow, pieces_of, rows_of, tokens_of};
use frugl_sched::Target;
use frugl_train::{
    Device, Log, Lora, NewOptions, Run, RunOptions, Trainer, Tune, Weights, hf_program,
};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const TEXTS: [&str; 2] = [
    include_str!("../../../examples/tiny/rhymes.txt"),
    include_str!("../../../examples/tiny/rhymes_val.txt"),
];

fn trainer(edits: &[(&str, &str)]) -> Trainer {
    let mut src = TINY.to_string();
    for (from, to) in edits {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", &src)));
    let mut t = Trainer::from_texts(&m, &TEXTS).unwrap();
    t.allow = Allow::default();
    t.write_no_text();
    t
}

/// 64 tokens, of which 24 wait for 8 rows at a time below.
const LONGER: [(&str, &str); 2] = [("maxT = 16", "maxT = 64"), ("T = 16", "T = 64")];

fn native(t: &Trainer, device: Device) -> (Vec<Log>, Run<f32>) {
    let c = t.build_native(&portable(), device, || {}).unwrap();
    let mut logs = Vec::new();
    let run = t.run_c(&c, RunOptions::new(2, 1), |l| logs.push(l.clone()));
    (logs, run.unwrap())
}

fn interp(t: &Trainer) -> (Vec<Log>, Run<f32>) {
    let mut logs = Vec::new();
    let run = t.run::<f32>(RunOptions::new(2, 1), |l| logs.push(l.clone()));
    (logs, run.unwrap())
}

fn same(what: &str, a: &(Vec<Log>, Run<f32>), b: &(Vec<Log>, Run<f32>)) {
    assert_eq!(a.0, b.0, "{what}");
    assert!(a.1.env.params == b.1.env.params, "{what}: other params");
    assert!(a.1.env.states == b.1.env.states, "{what}: other states");
}

#[test]
fn attention_in_rows_trains_with_the_same_bits() {
    let windowed = (
        "causal_mask(q @ k.T * (1.0 / sqrt(HS)))",
        "causal_mask(q @ k.T * (1.0 / sqrt(HS)), window = 20)",
    );
    for (name, mask) in [
        ("causal", None),
        ("window", Some(windowed)),
        ("no mask", Some((windowed.0, "q @ k.T * (1.0 / sqrt(HS))"))),
    ] {
        let edits: Vec<_> = LONGER.into_iter().chain(mask).collect();
        let whole = trainer(&edits);
        let mut cut = trainer(&edits);
        let (g, how) = rows_of(&whole.step, |_, _| 24).unwrap();
        g.validate().unwrap();
        assert_eq!((how.cut, how.count), (2, 3), "{name}");
        cut.step = g;
        let sum = |op: &Op| matches!(op, Op::MatMulAdd { .. });
        assert!(cut.step.nodes.iter().any(|n| sum(&n.op)), "{name}");
        let want = interp(&whole);
        same(name, &want, &interp(&cut));
        if have_cc() {
            same(name, &want, &native(&cut, Device::Cpu));
        }
    }
}

/// Calls `run` with what makes a LoRA step of a small copy of a hybrid model of
/// 2026 on 12,288 tokens, whose texts lie in a folder of this `name`.
fn with_long_lora(name: &str, run: impl FnOnce(&dyn Fn() -> Trainer)) {
    let layers = ["linear_attention", "full_attention", "linear_attention"];
    let config = include_str!("qwen3_5_config.json")
        .replace("\"hidden_size\": 16", "\"hidden_size\": 64")
        .replace("\"intermediate_size\": 24", "\"intermediate_size\": 64")
        .replace("\"num_attention_heads\": 4", "\"num_attention_heads\": 1")
        .replace("\"num_key_value_heads\": 2", "\"num_key_value_heads\": 1")
        .replace("\"head_dim\": 8", "\"head_dim\": 16")
        .replace("\"num_hidden_layers\": 6", "\"num_hidden_layers\": 3")
        .replace("\"linear_key_head_dim\": 4", "\"linear_key_head_dim\": 16")
        .replace(
            "\"linear_value_head_dim\": 6",
            "\"linear_value_head_dim\": 16",
        )
        .replace(
            "\"max_position_embeddings\": 64",
            "\"max_position_embeddings\": 12288",
        );
    let types = config.find("\"layer_types\": [").unwrap() + 16;
    let end = types + config[types..].find(']').unwrap();
    let config = format!(
        "{}{}{}",
        &config[..types],
        format!("{layers:?}").trim_matches(['[', ']']),
        &config[end..]
    );
    let o = NewOptions {
        batch: 1,
        context: 12288,
        file: "long.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(4, Lora::targets("all").unwrap())),
        tune: Tune::Text,
    };
    let src = hf_program(config.as_bytes(), &o).unwrap();
    let src = src.replace(" from \"model.safetensors\"", "");
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "long.frugl", &src)));
    let dir = std::env::temp_dir().join(format!("frugl-long-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = 40_000u32;
    let mut tokens: Vec<u8> = Vec::new();
    (0..256).for_each(|i| tokens.extend([20240520, 1, n, 0][i.min(3)].to_le_bytes()));
    (0..n).for_each(|i| tokens.extend(((i * i / 7 % 61) as u16).to_le_bytes()));
    for name in ["train.bin", "val.bin"] {
        std::fs::write(dir.join(name), &tokens).unwrap();
    }
    run(&|| {
        let mut t = Trainer::with_weights(&m, &dir, None, Weights::Q4).unwrap();
        t.allow = Allow::default();
        t.write_no_text();
        t
    });
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A LoRA step of a small copy of a hybrid model of 2026 on 12,288 tokens fits a
/// budget that only attention in pieces and values in host memory reach. It then
/// learns as the step without a budget: each loss has the same bits in C and is
/// within 1e-5 on CUDA, whose GEMMs of attention read f16. It takes about 45
/// seconds: only attention over more than about 5,800 tokens is cut into pieces.
#[test]
fn a_long_text_that_fits_as_a_last_resort_learns_the_same() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    with_long_lora("bits", |new| {
        for (device, target, budget, tol) in [
            (Device::Cpu, Target::Cpu, 1000 << 20, 0.0),
            (Device::CudaEmulated, Target::Cuda, 1000 << 20, 1e-5),
        ] {
            let mut t = new();
            let fit = t.fit_for(Some(budget), target).unwrap();
            assert!(fit.rows.is_some());
            let hosted = fit.hosted.as_ref().map_or(0, |h| h.values);
            assert_eq!(hosted > 0, target.cuda());
            if hosted > 0 {
                // Values cannot lie on the disk, so a limit below them is an error.
                let mut little = new();
                little.host_memory = Some(hosted - 1);
                let e = little.fit_for(Some(budget), target);
                let e = e.expect_err("the values fit").to_string();
                assert!(e.contains("Write --host-memory"), "{e}");
            }
            let mut whole = new();
            whole.fit_for(None, target).unwrap();
            let (want, got) = (native(&whole, device), native(&t, device));
            for (w, g) in want.0.iter().zip(&got.0) {
                assert!((w.loss - g.loss).abs() <= tol * w.loss, "{w:?} {g:?}");
            }
            assert!(want.0.len() == 2 && got.0.len() == 2);
        }
    });
}

/// On a CPU `--host-memory` is the budget. A long text that is over it in pieces
/// too leaves its frozen weights on the disk and learns with the same bits.
#[test]
fn a_long_text_in_pieces_reads_its_weights_from_the_disk_on_a_cpu() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    with_long_lora("disk", |new| {
        let least = match new().fit_for(Some(1 << 20), Target::Cpu) {
            Err(frugl_plan::FitError::TooBig { best, .. }) => best.total_bytes(),
            _ => panic!("the step fits in 1 MiB"),
        };
        let mut t = new();
        t.host_memory = Some(least - 1);
        let fit = t.fit_for(t.host_memory, Target::Cpu).unwrap();
        assert!(fit.rows.is_some());
        let hosted = fit.hosted.as_ref().expect("no weights lie on the disk");
        assert!(hosted.disk == hosted.bytes && hosted.disk > 0, "{hosted}");
        let mut whole = new();
        whole.fit_for(None, Target::Cpu).unwrap();
        let (want, got) = (native(&whole, Device::Cpu), native(&t, Device::Cpu));
        same("disk", &want, &got);
    });
}

/// A LoRA step of a small Qwen3 with its MLPs, its attention and its loss in three
/// pieces or more gives the loss and every gradient of the whole step: the same
/// bits in the interpreter and in C, and within 1e-5 on CUDA.
#[test]
fn a_model_in_pieces_has_the_same_gradients() {
    const CONFIG: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "hidden_act": "silu", "hidden_size": 32, "intermediate_size": 96, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 61,
        "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 1000000,
        "attention_bias": false, "tie_word_embeddings": false, "initializer_range": 0.02}"#;
    let o = NewOptions {
        batch: 2,
        context: 24,
        file: "pieces.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(4, Lora::targets("all").unwrap())),
        tune: Tune::Text,
    };
    let src = hf_program(CONFIG.as_bytes(), &o).unwrap();
    // The states then hold the gradients. A second factor of 0 would hide those
    // of the first one.
    let mut src = src.replace(" from \"model.safetensors\"", "");
    for (from, to) in [
        ("m = b1 * m + (1.0 - b1) * g;", "m = g;"),
        ("RANK] = zeros", "RANK] = normal(0.02)"),
    ] {
        assert!(src.contains(from), "no `{from}` in {src}");
        src = src.replace(from, to);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "pieces.frugl", &src)));
    let dir = std::env::temp_dir().join(format!("frugl-pieces-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = 4000u32;
    let mut tokens: Vec<u8> = Vec::new();
    (0..256).for_each(|i| tokens.extend([20240520, 1, n, 0][i.min(3)].to_le_bytes()));
    (0..n).for_each(|i| tokens.extend(((i * i / 7 % 61) as u16).to_le_bytes()));
    for name in ["train.bin", "val.bin"] {
        std::fs::write(dir.join(name), &tokens).unwrap();
    }
    let new = || {
        let mut t = Trainer::with_weights(&m, &dir, None, Weights::Q4).unwrap();
        t.allow = Allow::default();
        t.write_no_text();
        t
    };
    let whole = new();
    let mut cut = new();
    let (g, how) = tokens_of(&whole.step, |rows, _| rows.div_ceil(3)).unwrap();
    assert_eq!((how.cut, how.count), (2, 3));
    let (g, how) = rows_of(&g, |rows, _| rows.div_ceil(3)).unwrap();
    assert_eq!((how.cut, how.count), (2, 3));
    let (g, how) = pieces_of(&g, 0, |rows| rows.div_ceil(4)).unwrap();
    assert_eq!(how.count, 4);
    g.validate().unwrap();
    cut.step = g;
    let want = interp(&whole);
    // One of the two states of each param holds its gradient.
    for s in want.1.env.states.iter() {
        assert!(s.data.iter().any(|&x| x != 0.0));
    }
    same("interpreter", &want, &interp(&cut));
    if have_cc() {
        same(
            "C",
            &native(&whole, Device::Cpu),
            &native(&cut, Device::Cpu),
        );
        let [want, got] = [&whole, &cut].map(|t| native(t, Device::CudaEmulated));
        for (w, g) in want.0.iter().zip(&got.0) {
            assert!((w.loss - g.loss).abs() <= 1e-5 * w.loss, "{w:?} {g:?}");
        }
        // The GEMMs of CUDA read f16, so the whole step is off by some too.
        let exact = interp(&whole);
        let off = |run: &Run<f32>| {
            let pairs = exact.1.env.states.iter().zip(run.env.states.iter());
            pairs.fold(0f32, |most, (a, b)| {
                let each = a.data.iter().zip(b.data.iter());
                each.fold(most, |most, (a, b)| most.max((a - b).abs()))
            })
        };
        let (whole, cut) = (off(&want.1), off(&got.1));
        assert!(cut <= 1e-5 && cut <= 1.5 * whole, "{cut} and {whole}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A step whose MLP alone takes more than the budget fits it once the planner cuts
/// that too, and one that fits without keeps its plan.
#[test]
fn a_wide_layer_on_a_long_text_fits_in_pieces() {
    const CONFIG: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "hidden_act": "silu", "hidden_size": 64, "intermediate_size": 32768, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 32, "vocab_size": 256,
        "max_position_embeddings": 16384, "rms_norm_eps": 1e-6, "rope_theta": 1000000,
        "attention_bias": false, "tie_word_embeddings": false, "initializer_range": 0.02}"#;
    let o = NewOptions {
        batch: 1,
        context: 16384,
        file: "wide.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(4, Lora::targets("all").unwrap())),
        tune: Tune::Text,
    };
    let src = hf_program(CONFIG.as_bytes(), &o).unwrap();
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "wide.frugl", &src)));
    for (mib, cut) in [(6000, false), (1500, true)] {
        let mut t = Trainer::for_plan(&m, Weights::Q4).unwrap();
        let fit = t.fit_for(Some(mib << 20), Target::Cuda);
        let fit = fit.unwrap_or_else(|e| panic!("{e}"));
        assert!(fit.total_bytes() <= mib << 20);
        assert_eq!(fit.tokens.is_some(), cut, "{}", fit.plan_text(None));
    }
}
