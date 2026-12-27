//! NVIDIA's Dory 2.0, whose middle block runs K times with the same
//! params, that `frugl new` writes a program for, checked on a small model
//! against `dory2_reference.py`, a second program of it in PyTorch: 8
//! layers, of which the middle 3 run 1, 2 or 3 times.
//!
//! The script writes `dory2_golden.json` with the logits for each number of
//! loops and the loss and the gradients of LoRA updates. The weights come
//! from a formula that the script and this test share, so no weights file
//! is kept. The test writes them under the names of the files on the Hub.

use frugl_ir::Op;
use frugl_train::json::Json;
use frugl_train::safetensors::{self, Out};
use frugl_train::{
    Batch, COptions, Device, Lora, NewOptions, Run, RunOptions, Saved, Trainer, Tune, Weights,
    hf_program,
};
use std::borrow::Cow;
use std::path::Path;

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

mod common;
use common::{numbers, tensors, value};

#[path = "common/small.rs"]
#[allow(dead_code)] // These checks use a part of what the others share.
mod small;
use small::{
    chunks_give_the_forward_logits, dir, grads, largest_diff, norm, prompts_give,
    steps_give_the_forward_logits, top, with_lora,
};

#[path = "common/two.rs"]
mod two;

const CONFIG: &str = include_str!("dory2_config.json");
const GOLDEN: &str = include_str!("dory2_golden.json");

fn options(lora: Option<Lora>) -> NewOptions {
    NewOptions {
        batch: 2,
        context: 12,
        file: "dory2.frugl".into(),
        sharded: false,
        lora,
        tune: Tune::Text,
    }
}

/// The program with `loops` loops for 2 rows of 12 tokens, compiled. With
/// LoRA, AdamW's first moment after one step is the gradient.
fn program(loops: usize, lora: Option<Lora>) -> frugl_front::Module {
    let src = hf_program(CONFIG.as_bytes(), &options(lora)).unwrap();
    assert!(src.contains("const K = 2;"));
    let src = src.replace("const K = 2;", &format!("const K = {loops};"));
    let src = src.replace("AdamW(lr = 1e-3)", "AdamW(lr = 1e-3, b1 = 0.0)");
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "dory2.frugl", &src)))
}

/// The params of `m` with the weights of the formula, read from a file.
fn model(m: &frugl_front::Module, dir: &Path) -> (Trainer, Vec<Saved>) {
    let t = Trainer::for_model(m, dir, None).unwrap();
    let mut file: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (param, from) in &m.train.as_ref().unwrap().tensors {
        let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
        let (names, shape) = tensors(from, &p.ty.shape);
        let n: usize = shape.iter().product();
        for name in names {
            let data = (0..n).map(|i| value(&name, i)).collect();
            file.push((name, shape.clone(), data));
        }
    }
    let path = dir.join("model.safetensors");
    let outs: Vec<Out> = (file.iter())
        .map(|(name, shape, data)| Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(|| Ok(Cow::Borrowed(data))),
        })
        .collect();
    let mut f = std::fs::File::create(&path).unwrap();
    safetensors::write(&mut f, &[("format", "pt")], &outs).unwrap();
    drop(f);
    let params = t.load_from(&path).unwrap();
    (t, params)
}

fn batch(golden: &Json) -> Batch {
    let idx = numbers(golden.get("idx").unwrap());
    Batch {
        tgt: (0..idx.len()).map(|i| ((i * 5 + 1) % 64) as f64).collect(),
        idx,
        mask: None,
        adv: None,
    }
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

/// The params are read once for all loops, so the middle block's weights
/// are one tensor each, as in the file.
#[test]
fn the_loops_share_their_params() {
    let count =
        |m: &frugl_front::Module| -> usize { m.graph.params.iter().map(|p| p.ty.elems()).sum() };
    assert_eq!(count(&program(1, None)), count(&program(3, None)));
}

#[test]
fn logits_match_the_reference_for_each_number_of_loops() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let batch = batch(&golden);
    for loops in [1, 2, 3] {
        let dir = dir(&format!("dory2-{loops}"));
        let (t, params) = model(&program(loops, None), &dir);
        std::fs::remove_dir_all(&dir).unwrap();
        let want = numbers(golden.get(&format!("loops{loops}")).unwrap());
        let check = |how: &str, got: Vec<f64>, most: f64| {
            let diff = largest_diff(got, &want);
            println!("{loops} loops, {how}: largest difference of a logit: {diff:.2e}");
            assert!(diff < most, "{loops} loops, {how}: {diff:e}");
        };
        let start = || RunOptions {
            from: Some(params.clone()),
            ..RunOptions::new(0, 0)
        };
        let exact = t.start_env::<f64>(start()).unwrap();
        check("f64", t.forward(&exact, &batch).unwrap().1, 1e-6);
        let env = t.start_env::<f32>(start()).unwrap();
        let f32s = t.forward(&env, &batch).unwrap().1;
        let f32s: Vec<f64> = f32s.into_iter().map(f64::from).collect();
        check("f32", f32s.clone(), 1e-4);
        if !tools::have_cc() {
            eprintln!("the compiled model is skipped, no `cc` found");
            continue;
        }
        let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
        let compiled = t.forward_c(&c, &env, &batch).unwrap().1;
        let compiled: Vec<f64> = compiled.into_iter().map(f64::from).collect();
        // The C step with the portable GEMM computes what the interpreter
        // does in f32, bit for bit.
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&compiled), bits(&f32s), "{loops} loops");
    }
}

/// Each loop keeps states of its own, so a token at a time gives the logits
/// of the whole text for each number of loops, bit for bit, and so does a
/// prompt in chunks up to rounding.
#[test]
fn the_cache_gives_the_logits_of_the_whole_text_for_each_number_of_loops() {
    for loops in [1, 2, 3] {
        let dir = dir(&format!("dory2-cache-{loops}"));
        let m = program(loops, None);
        let (mut t, params) = model(&m, &dir);
        std::fs::remove_dir_all(&dir).unwrap();
        // The first and last blocks have 1 gated delta product, whose scan
        // and convolution keep a state each, and 1 attention, which keeps
        // its keys and values. The middle block has the same for each loop.
        let kv = t.kv.as_ref().unwrap();
        assert!(kv.recurrent);
        assert_eq!(kv.step.states.len(), 4 * (1 + loops) + 2);
        // Each scan adds the product of the token to its state in one op.
        let sums = (kv.step.updates.iter())
            .filter(|u| matches!(kv.step.node(u.value).op, Op::MatMulAdd { .. }));
        assert_eq!(sums.count(), 2 + loops);
        steps_give_the_forward_logits::<f32>(&t, &params);
        steps_give_the_forward_logits::<f64>(&t, &params);
        println!("{loops} loops");
        chunks_give_the_forward_logits(&m, &mut t, params, Device::Cpu);
    }
}

/// The likely tokens after a prompt are those that the logits of the whole
/// text pick one by one.
#[test]
fn prompts_are_sampled_one_after_another() {
    let dir = dir("dory2-prompts");
    let (t, params) = model(&program(2, None), &dir);
    std::fs::remove_dir_all(&dir).unwrap();
    let start = RunOptions {
        from: Some(params.clone()),
        ..RunOptions::new(0, 0)
    };
    let env = t.start_env::<f64>(start).unwrap();
    let prompts = [vec![3, 10, 17], vec![5, 1, 2, 60, 8]];
    let want = prompts.clone().map(|mut text| {
        let n = text.len();
        while text.len() < n + 4 {
            let mut idx: Vec<f64> = text.iter().map(|&k| k.into()).collect();
            idx.resize(24, 0.0);
            let batch = Batch {
                idx,
                tgt: vec![0.0; 24],
                mask: None,
                adv: None,
            };
            let all = t.forward(&env, &batch).unwrap().1;
            text.push(top(all[(text.len() - 1) * 64..][..64].iter().copied()));
        }
        text.split_off(n)
    });
    prompts_give(&t, params, &prompts, &want, Device::Cpu);
    // `frugl new --grpo` writes the program of such a run.
    let grpo = NewOptions {
        tune: Tune::Grpo,
        ..options(None)
    };
    frugl_front::compile(&hf_program(CONFIG.as_bytes(), &grpo).unwrap()).unwrap();
}

/// Each loop applies the same update to the same weight, so merging adds it
/// once.
#[test]
fn a_lora_merges_once_for_all_loops() {
    let dir = dir("dory2-merge");
    let m = program(2, Some(Lora::new(2, Lora::targets("all").unwrap())));
    let (t, params) = model(&m, &dir);
    let path = dir.join("merged.safetensors");
    let params = with_lora(&m, params);
    let lines = t.write_merged(&params, &path, false).unwrap();
    assert_eq!(lines.len(), 11);
    let logits = |t: &Trainer, p: Vec<Saved>| {
        let start = RunOptions {
            from: Some(p),
            ..RunOptions::new(0, 0)
        };
        let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
        let env = t.start_env::<f64>(start).unwrap();
        t.forward(&env, &batch(&golden)).unwrap().1
    };
    let (base, plain) = model(&program(2, None), &dir);
    let want = logits(&t, params);
    let got = logits(&base, base.load_from(&path).unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
    let moved = largest_diff(logits(&base, plain), &want);
    let diff = largest_diff(got, &want);
    println!("merged: logits off by {diff:.1e}, the updates move them by {moved:.1e}");
    assert!(diff < 1e-4 * moved);
}

/// One step of LoRA on every linear layer that it adapts gives the loss and
/// the gradients of the reference, at 2 loops.
#[test]
fn lora_gradients_match_the_reference() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let batch = batch(&golden);
    let want = golden.get("lora").unwrap();
    let loss = want.get("loss").unwrap().as_f64().unwrap();
    let Some(Json::Obj(want)) = want.get("grads") else {
        panic!("no grads")
    };
    let m = program(2, Some(Lora::new(2, Lora::targets("all").unwrap())));
    let dir = dir("dory2-lora");
    let (_, params) = model(&m, &dir);
    let tokens: Vec<u32> = (batch.idx.iter().chain(&batch.tgt))
        .map(|&k| k as u32)
        .collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &tokens, 64).unwrap();
    }
    let mut t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
    t.fit_for(None, Device::Cpu.target()).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let start = RunOptions {
        from: Some(with_lora(&m, params)),
        batch: Some(&batch),
        ..RunOptions::new(1, 0)
    };
    let check = |how: &str,
                 got_loss: f64,
                 got: std::collections::HashMap<String, Vec<f64>>,
                 most: f64| {
        assert_eq!(got.len(), want.len());
        let mut worst = (0.0, "");
        for (name, g) in want {
            let (g, x) = (numbers(g), &got[name.as_str()]);
            let some = (0..8).map(|i| x[i * x.len() / 8]);
            let some = std::iter::once(norm(x.iter().copied())).chain(some);
            let diff = largest_diff(some, &g) / g[0];
            if diff > worst.0 {
                worst = (diff, name);
            }
        }
        println!(
            "{how}: loss off by {:.1e}, gradients of {} tensors by up to {:.1e} of the norm, {}",
            (got_loss - loss).abs(),
            got.len(),
            worst.0,
            worst.1
        );
        assert!((got_loss - loss).abs() < most && worst.0 < most, "{how}");
    };
    let run = t.run::<f64>(start.clone(), |_| {}).unwrap();
    check("f64", run.losses[0], grads(&m, &t, &run.env.states), 1e-9);
    if !tools::have_cc() {
        eprintln!("the compiled step is skipped, no `cc` found");
        return;
    }
    let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
    let run = t.run_c(&c, start, |_| {}).unwrap();
    check(
        "compiled",
        run.losses[0],
        grads(&m, &t, &run.env.states),
        1e-3,
    );
}

/// With the smallest budget the backward pass recomputes a short stretch of the
/// sublayers at a time. Two steps then give the losses, the params and the
/// optimizer state of the step without a budget, bit for bit, in the
/// interpreter, in C and with the CUDA kernels. For CUDA, no two adapters read
/// the same value: their joined gradient has other last bits in a layer that
/// is recomputed, whole or not.
#[test]
fn a_small_budget_trains_with_the_same_bits() {
    small_budget(Device::Cpu, "all");
    small_budget(Device::CudaEmulated, "o,down");
}

fn small_budget(device: Device, targets: &str) {
    let m = program(2, Some(Lora::new(2, Lora::targets(targets).unwrap())));
    let dir = dir(&format!("dory2-budget-{device:?}"));
    let (_, params) = model(&m, &dir);
    let tokens: Vec<u32> = (0..640).map(|i| i * i % 61).collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &tokens, 64).unwrap();
    }
    let params = with_lora(&m, params);
    let start = || RunOptions {
        from: Some(params.clone()),
        ..RunOptions::new(2, 1)
    };
    let same = |how: &str, got: Run<f32>, want: &Run<f32>| {
        assert_eq!(got.losses, want.losses, "{how}");
        assert!(got.env.params == want.env.params, "{how}: params");
        assert!(got.env.states == want.env.states, "{how}: states");
    };
    // The step with the least memory, or with all that it asks for.
    let trainer = |least: bool| {
        let mut t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
        t.write_no_text();
        let budget = least.then(|| match t.fit_for(Some(1), device.target()) {
            Err(frugl_plan::FitError::TooBig { best, .. }) => best.total_bytes(),
            r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
        });
        let fit = t.fit_for(budget, device.target()).unwrap();
        assert_eq!(fit.recompute.apart.is_empty(), !least, "{}", fit.recompute);
        t
    };
    let (plain, small) = (trainer(false), trainer(true));
    let c = |t: &Trainer| {
        let c = t.build_native(&portable(), device, || {}).unwrap();
        t.run_c(&c, start(), |_| {}).unwrap()
    };
    if device == Device::Cpu {
        let want = plain.run(start(), |_| {}).unwrap();
        same("interpreter", small.run(start(), |_| {}).unwrap(), &want);
        if tools::have_cc() {
            same("C", c(&plain), &want);
            same("C in the least memory", c(&small), &want);
        }
    } else if tools::have_cc() {
        same("CUDA", c(&small), &c(&plain));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// LoRA with 1 and 2 loops trains with a copy on each of two devices as on
/// one. The loops read the same params, so no cut gives each device its own
/// and a split says what to do.
#[test]
fn loops_train_on_two_devices_as_on_one() {
    if !tools::have_cc() {
        return eprintln!("skipped, no `cc` found");
    }
    let dir = dir("dory2-two");
    let tokens: Vec<u32> = (0..640).map(|i| i * i % 61).collect();
    for name in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(name), &tokens, 64).unwrap();
    }
    for (loops, refused) in [
        (1, "needs a `for l in 0..L` loop with two layers or more"),
        (2, "Make the batch or the context smaller"),
    ] {
        let lora = Lora::new(2, Lora::targets("all").unwrap());
        let mut m = program(loops, Some(lora));
        m.train.as_mut().unwrap().accumulate = 2;
        let params = with_lora(&m, model(&m, &dir).1);
        two::two_devices_train_as_one(
            &format!("{loops} loops"),
            &|| Trainer::with_weights(&m, &dir, None, Weights::Bf16).unwrap(),
            &|_| params.clone().into(),
            Some(refused),
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
