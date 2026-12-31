//! A run with `freeze` leaves the frozen weights out of its checkpoint. A run
//! that resumes from it takes them from the model's file and ends with the
//! bits of the run that never stopped.

use crate::lora::{
    CONFIGS, compile, of_three_values, opts, program, temp_dir, trainer, with_reference,
    write_base, write_base_of,
};
use crate::tools::have_cc;
use frugl_ir::DType;
use frugl_train::{Checkpoint, Device, RunOptions, Trainer, Weights};
use std::path::{Path, PathBuf};

/// Trains `t` in C for `steps` steps, from its model or from the checkpoint
/// `load`, and saves it to `name` in `dir` as `frugl train` does. Also saves
/// it with every param to `name.full`.
fn train(t: &Trainer, dir: &Path, load: Option<&Path>, steps: u64, name: &str) -> PathBuf {
    let c = t.build_native(&opts(dir), Device::Cpu, || {}).unwrap();
    let (save, o) = (dir.join(name), RunOptions::new(steps, 1));
    let (base, mut run, done) = match load {
        Some(load) => {
            let mut ck = t.open_checkpoint(load).unwrap();
            let base = t.base(&save, &mut ck.params).unwrap();
            let done = ck.step;
            (base, t.resume_from(&c, ck, o, |_| {}).unwrap(), done)
        }
        None => {
            let mut from = t.open_from(&dir.join("model.safetensors")).unwrap();
            let base = t.base(&save, &mut from).unwrap();
            (base, t.train_from(&c, from, o, |_| {}).unwrap(), 0)
        }
    };
    run.save(&full(&save), done + steps).unwrap();
    match base {
        Some(base) => run.save_on(&base, &save, done + steps).unwrap(),
        None => run.save(&save, done + steps).unwrap(),
    }
    save
}

fn full(save: &Path) -> PathBuf {
    save.with_extension("full")
}

/// The name, shape and bits of each tensor.
type Tensors = Vec<(String, Vec<usize>, Vec<u32>)>;

fn bits(ck: Checkpoint) -> (u64, Tensors) {
    let mut all: Tensors = (ck.params.into_iter().chain(ck.states))
        .map(|s| {
            let values = s.data.into_f32().into_iter().map(f32::to_bits);
            (s.name, s.shape, values.collect())
        })
        .collect();
    all.sort();
    (ck.step, all)
}

/// A run of 5 steps, and one of 3 that another of 2 resumes, end the same.
/// The checkpoint has the values of the one with every param, and the
/// interpreter resumes from it too.
fn resumes(t: &Trainer, dir: &Path) {
    let whole = train(t, dir, None, 5, "whole.ck");
    let part = train(t, dir, None, 3, "part.ck");
    let size = |p: &Path| std::fs::metadata(p).unwrap().len();
    assert!(size(&part) < size(&full(&part)));
    let read = |p: &Path| bits(t.open_checkpoint(p).unwrap().read().unwrap());
    assert!(read(&part) == read(&full(&part)));
    let end = std::fs::read(&whole).unwrap();
    let resumed = train(t, dir, Some(&part), 2, "resumed.ck");
    assert!(std::fs::read(&resumed).unwrap() == end);
    // A checkpoint with every param resumes with the same values and is
    // saved with every param again.
    let old = train(t, dir, Some(&full(&part)), 2, "old.ck");
    assert!(std::fs::read(&old).unwrap() == std::fs::read(full(&whole)).unwrap());

    let mut ck = t.open_checkpoint(&part).unwrap();
    let base = t.base(&resumed, &mut ck.params).unwrap().unwrap();
    let o = RunOptions {
        resume: Some(ck.read().unwrap()),
        ..RunOptions::new(2, 1)
    };
    let run = t.run::<f32>(o, |_| {}).unwrap();
    let ck = t.checkpoint(run.env, 5).unwrap();
    ck.write_on(&base, &resumed).unwrap();
    assert!(std::fs::read(&resumed).unwrap() == end);
}

#[test]
fn lora_resumes_in_every_dtype_of_the_frozen_weights() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("resume");
    for (config, weights) in [
        (0, Weights::Bf16),
        (1, Weights::F32),
        (2, Weights::F16),
        (2, Weights::Q8),
        (3, Weights::Q4),
    ] {
        let src = program(CONFIGS[config], 2, "all");
        write_base(&dir, &src, &["_lora_"], 7);
        resumes(&trainer(&dir, &src, weights), &dir);
    }
    // A block of three values has 128.
    let wide = CONFIGS[1].replace("\"hidden_size\": 32", "\"hidden_size\": 128");
    let src = program(
        &wide.replace("size\": 64, \"num", "size\": 256, \"num"),
        2,
        "all",
    );
    write_base_of(&dir, &src, &["_lora_"], of_three_values);
    let t = trainer(&dir, &src, Weights::Ternary);
    let ternary = t
        .step
        .params
        .iter()
        .filter(|p| p.ty.dtype == DType::Ternary);
    assert!(ternary.count() >= 8);
    resumes(&t, &dir);
    let src = program(CONFIGS[1], 2, "all");
    let src = src.replacen(
        "  steps ",
        "  store q8 for frozen, fp4 for *_w;\n  steps ",
        1,
    );
    write_base(&dir, &src, &["_lora_"], 7);
    let t = trainer(&dir, &src, Weights::Q8);
    let fp4 = t.step.params.iter().filter(|p| p.ty.dtype == DType::Fp4);
    assert!(fp4.count() >= 7);
    resumes(&t, &dir);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Next to a reference model, as in DPO, and with a step of 3 batches.
#[test]
fn a_reference_model_and_accumulation_resume() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("resume-dpo");
    let src = with_reference(&program(CONFIGS[2], 2, "all"));
    let src = src.replace("  steps ", "  accumulate 3;\n  steps ");
    assert!(src.contains("accumulate 3"));
    write_base(&dir, &src, &["_lora_"], 7);
    resumes(&trainer(&dir, &src, Weights::Q4), &dir);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn int8_state_resumes() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("resume-int8");
    let src = program(CONFIGS[2], 16, "all");
    write_base(&dir, &src, &["_lora_"], 7);
    let mut t = trainer(&dir, &src, Weights::Q4);
    t.allow = frugl_plan::Allow {
        activations: None,
        optimizer: Some(DType::I8),
    };
    let smallest = match frugl_plan::fit(&t.step, Some(1), Default::default()) {
        Err(frugl_plan::FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    };
    t.fit(Some(smallest - 1)).unwrap();
    assert!(t.step.states.iter().any(|s| s.ty.dtype == DType::I8));
    resumes(&t, &dir);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run may store the frozen weights in another dtype than the one before.
/// It trains on the values of that one, so the checkpoint names both.
#[test]
fn weights_stored_in_two_dtypes_keep_their_values() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("resume-dtypes");
    let src = program(CONFIGS[0], 2, "q,v");
    write_base(&dir, &src, &["_lora_"], 7);
    let mut last = train(&trainer(&dir, &src, Weights::Q4), &dir, None, 2, "a.ck");
    for (weights, name, stored) in [
        (Weights::F32, "b.ck", "frozen q_w q4,f32 "),
        (Weights::Bf16, "c.ck", "frozen q_w q4,f32,bf16 "),
        (Weights::Q8, "d.ck", "frozen q_w q4,f32,bf16,q8 "),
    ] {
        let t = trainer(&dir, &src, weights);
        let from_full = train(&t, &dir, Some(&full(&last)), 2, "want.ck");
        let next = train(&t, &dir, Some(&last), 2, name);
        let read = |p: &Path| bits(t.open_checkpoint(p).unwrap().read().unwrap());
        assert!(read(&next) == read(&full(&next)), "{name}");
        assert!(read(&next) == read(&from_full), "{name}");
        let bytes = std::fs::read(&next).unwrap();
        let head = String::from_utf8_lossy(&bytes[..2000]);
        assert!(head.contains(stored), "{head}");
        last = next;
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A param that is frozen but not in the model's file is in the checkpoint,
/// and a run that saves over the model's file saves every param.
#[test]
fn only_what_the_model_file_holds_is_left_out() {
    let dir = temp_dir("resume-held");
    let src = program(CONFIGS[0], 2, "q").replace("  freeze    ", "  freeze    q_lora_a, ");
    write_base(&dir, &src, &["_lora_"], 7);
    let t = trainer(&dir, &src, Weights::Bf16);
    let model = dir.join("model.safetensors");
    let mut from = t.open_from(&model).unwrap();
    assert_eq!(t.base(&model, &mut from).unwrap(), None);
    // Also under another spelling, or the frozen weights would be gone.
    let model = dir.join("..").join(dir.file_name().unwrap());
    let model = model.join("model.safetensors");
    assert_eq!(t.base(&model, &mut from).unwrap(), None);
    let base = t.base(&dir.join("a.ck"), &mut from).unwrap().unwrap();
    let env = t.start_env::<f32>(RunOptions {
        from: Some(from.read().unwrap()),
        ..RunOptions::new(0, 1)
    });
    let ck = t.checkpoint(env.unwrap(), 0).unwrap();
    ck.write_on(&base, &dir.join("a.ck")).unwrap();
    let head = std::fs::read(dir.join("a.ck")).unwrap();
    let head = String::from_utf8_lossy(&head[..1500]).to_string();
    assert!(head.contains("\nparam q_lora_a f32 "), "{head}");
    assert!(head.contains("\nfrozen q_w bf16 "), "{head}");
    let mut again = t.open_checkpoint(&dir.join("a.ck")).unwrap();
    let same = t.base(&dir.join("a.ck"), &mut again.params).unwrap();
    assert_eq!(same, Some(base));
    assert!(bits(again.read().unwrap()) == bits(ck));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Each error says what to do.
#[test]
fn a_checkpoint_needs_its_model_and_program() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("resume-errors");
    let src = program(CONFIGS[2], 2, "q,v");
    write_base(&dir, &src, &["_lora_"], 7);
    let model = dir.join("model.safetensors");
    let ck = train(&trainer(&dir, &src, Weights::Q4), &dir, None, 1, "a.ck");
    let error = |src: &str, wants: &[&str]| {
        let t = trainer(&dir, src, Weights::Q4);
        let e = t.open_checkpoint(&ck).map(|c| c.step).unwrap_err();
        for want in wants {
            assert!(e.contains(want), "{e}");
        }
    };
    const PROGRAM: &str = "Use the program that trained it";
    error(
        &program(CONFIGS[2], 4, "q,v"),
        &[
            "param `q_lora_a` has shape [2, 2, 32] in the checkpoint, [2, 4, 32] in the program",
            PROGRAM,
        ],
    );
    error(
        &program(CONFIGS[2], 2, "q"),
        &["the program has no param `v_lora_a`", PROGRAM],
    );
    error(
        &program(CONFIGS[2], 2, "q,v,o"),
        &["has no param `o_lora_a`", PROGRAM],
    );
    let sgd = src
        .replace("  state v = zeros;\n", "")
        .replace("v = b2 * v + (1.0 - b2) * g * g;", "let v = g * g;");
    assert_ne!(sgd, src);
    error(
        &sgd,
        &[
            "has the state `v.q_lora_a.0`, which the program does not",
            PROGRAM,
        ],
    );
    error(
        &src.replace(" from \"model.safetensors\"", ""),
        &["has no `model ... from FILE`"],
    );
    // `frugl sample` says the same.
    let m = compile(&program(CONFIGS[2], 4, "q,v"));
    let t = Trainer::for_model(&m, &dir, None).unwrap();
    let e = t.open_from(&ck).map(|p| p.len()).unwrap_err();
    assert!(e.contains(PROGRAM), "{e}");
    // The checkpoint as the model to start from.
    let m = compile(&src.replace("\"model.safetensors\"", "\"a.ck\""));
    let t = Trainer::for_model(&m, &dir, None).unwrap();
    let e = t.open_from(&ck).map(|p| p.len()).unwrap_err();
    assert!(e.contains("no model can start from it"), "{e}");
    assert!(e.contains("frugl export PROGRAM --load"), "{e}");
    let e = Checkpoint::read(&ck).unwrap_err();
    assert!(e.contains("so it needs its program"), "{e}");

    // A damaged header, which must not start the frozen params from their init.
    let good = std::fs::read(&ck).unwrap();
    let end = good.windows(5).position(|w| w == b"\nend\n").unwrap();
    let head = std::str::from_utf8(&good[..end]).unwrap();
    let line = |kind: &str| head.lines().find(|l| l.starts_with(kind)).unwrap();
    let q_w = line("frozen q_w q4 ");
    for (from, to, want) in [
        (format!("{}\n", line("base ")), "", "no `base` line"),
        (
            "frozen q_w q4 ".into(),
            "frozen q_w i32 ",
            "it has the line `frozen q_w i32 ",
        ),
        // Only whole blocks of 32 values can be quantized.
        (
            q_w.into(),
            "frozen q_w q4 40",
            "it has the line `frozen q_w q4 40`",
        ),
        (format!("{}\n", line("step ")), "", "no `step` line"),
    ] {
        let mut bad = head.replace(&from, to).into_bytes();
        assert_ne!(bad.len(), head.len());
        bad.extend(&good[end..]);
        std::fs::write(&ck, bad).unwrap();
        error(
            &src,
            &["the checkpoint is damaged", want, "Use another copy"],
        );
        let t = trainer(&dir, &src, Weights::Q4);
        let e = t.open_from(&ck).map(|p| p.len()).unwrap_err();
        assert!(e.contains(want), "{e}");
    }
    std::fs::write(&ck, &good).unwrap();

    // The weights of another model, and none.
    write_base(&dir, &src, &["_lora_"], 8);
    error(
        &src,
        &[
            "trained on other weights than those in",
            "must name the model",
        ],
    );
    std::fs::remove_file(&model).unwrap();
    error(&src, &["but there is no", "Put that file back"]);
    std::fs::remove_dir_all(&dir).unwrap();
}
