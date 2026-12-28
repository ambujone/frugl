//! examples/new-design/moe.frugl against Open-Neon, the PyTorch file whose
//! design it writes, at commit 4631a278d2552a20a7275a13d1ab6d18dc3c01d4.
//!
//! `new_design_reference.py` builds the model of `NeonConfig.small()` in
//! float64, gives value i of each tensor as `value` below and writes the loss
//! of one batch and the gradients of every param to `new_design_golden.json`.
//! The test runs the program at the same size, with the 8192 tokens of that
//! config in place of the characters of Shakespeare, on the same batch and
//! weights, in the interpreter in f64.
//!
//! The loss has to be within 1e-9 of Open-Neon's, as a share of it. For each
//! param the largest difference of a gradient value has to be within 1e-6 of
//! the largest gradient value of PyTorch and its norm within 1e-6 of
//! PyTorch's. The JSON holds the norm, the largest value and 16 values of
//! each param. To check every value, write them all with the
//! script's `--all` and run
//!
//! ```sh
//! FRUGL_NEON_GRADS=grads.bin cargo test --release -p frugl-train --test new_design -- --ignored --nocapture
//! ```
//!
//! `FRUGL_NEON_MOST` sets another bound, such as 1e-3 for the gradients of
//! the script's `--f32`, which are those of Open-Neon as it is. At these
//! weights PyTorch's own float32 and float64 gradients differ by up to 0.39
//! of a tensor's largest value, so that check fails.

use frugl_train::json::Json;
use frugl_train::{Batch, COptions, Device, Log, RunOptions, Saved, SavedData, Trainer};
use std::collections::HashMap;

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;
use tools::have_cc;

mod common;
use common::{numbers, tensors};

#[path = "common/small.rs"]
#[allow(dead_code)] // This check uses a part of what the others share.
mod small;
use small::{dir, grads};

const PROGRAM: &str = include_str!("../../../examples/new-design/moe.frugl");
const GOLDEN: &str = include_str!("new_design_golden.json");
const V: usize = 8192;
const B: usize = 2;
const T: usize = 72;

/// Value `i` of the tensor `name`, as `value` of `new_design_reference.py`
/// computes it.
fn value(name: &str, i: usize) -> f32 {
    let (base, amp) = match name {
        n if n.contains("norm") => (1.0, 0.25),
        n if n.ends_with("query") => (0.0, 0.5),
        n if n.contains("embed_tokens") => (0.0, 0.1),
        _ => (0.0, 0.05),
    };
    let h = (name.bytes()).fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619));
    let mut x = h.wrapping_add((i as u32).wrapping_mul(2654435761));
    x ^= x >> 15;
    x = x.wrapping_mul(2246822519);
    x ^= x >> 13;
    (base + ((x >> 8) as f64 / (1u64 << 24) as f64 - 0.5) * 2.0 * amp) as f32
}

/// The program at the size of `NeonConfig.small()` and the batch of the
/// reference. With b1 = 0 the first moment of AdamW after one step is the
/// gradient, and no clipping changes it.
fn program() -> frugl_front::Module {
    let mut src = PROGRAM.to_string();
    for [from, to] in [
        ["const V = 65;", "const V = 8192;"],
        ["const B = 6;", "const B = 2;"],
        ["const T = 128;", "const T = 72;"],
        ["b1: f32 = 0.9", "b1: f32 = 0.0"],
        ["  clip_grad_norm 1.0;\n", ""],
        ["../shakespeare/shakespeare.txt", "train.bin"],
        ["../shakespeare/shakespeare_val.txt", "val.bin"],
    ] {
        assert_eq!(src.matches(from).count(), 1, "{from}");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "moe.frugl", &src)))
}

/// The program, its trainer, the weights of `value` and the batch of the
/// reference. The data files go to a directory of `name`.
fn setup(name: &str) -> (frugl_front::Module, Trainer, Vec<Saved>, Batch) {
    let m = program();
    let dir = dir(name);
    // The data sources only have to exist.
    let tokens: Vec<u8> = [20240520, 1, 256]
        .into_iter()
        .chain([0; 253])
        .flat_map(i32::to_le_bytes)
        .chain([0; 2 * 256])
        .collect();
    for name in ["train.bin", "val.bin"] {
        std::fs::write(dir.join(name), &tokens).unwrap();
    }
    let t = Trainer::new(&m, &dir, None).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();

    let params: Vec<Saved> = (m.train.as_ref().unwrap().tensors.iter())
        .map(|(param, from)| {
            let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
            let (names, shape) = tensors(from, &p.ty.shape);
            let n: usize = shape.iter().product();
            let data = (names.iter())
                .flat_map(|name| (0..n).map(move |i| value(name, i)))
                .collect();
            Saved {
                name: p.name.clone(),
                shape: p.ty.shape.clone(),
                data: SavedData::F32(data),
            }
        })
        .collect();
    assert_eq!(params.len(), m.graph.params.len());
    let tokens = |a: usize, b: usize| (0..B * T).map(|i| ((i * a + b) % V) as f64).collect();
    let batch = Batch {
        idx: tokens(7, 3),
        tgt: tokens(5, 1),
        mask: None,
        adv: None,
    };
    (m, t, params, batch)
}

/// The loss of the program on the batch of the reference and the gradient of
/// each tensor of Open-Neon, by its name, in f64.
fn loss_and_grads() -> (f64, HashMap<String, Vec<f64>>) {
    let (m, t, params, batch) = setup("new-design-f64");
    let start = RunOptions {
        from: Some(params),
        batch: Some(&batch),
        ..RunOptions::new(1, 0)
    };
    let run = t.run::<f64>(start, |_| {}).unwrap();
    (run.losses[0], grads(&m, &t, &run.env.states))
}

/// The names of the tensors of the golden file, in the order of PyTorch's
/// `named_parameters`, with what it holds for each.
fn golden() -> (Json, Vec<(String, Vec<f64>)>) {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let Some(Json::Obj(each)) = golden.get("grads") else {
        panic!("no grads")
    };
    let each = (each.iter())
        .map(|(name, j)| (name.clone(), numbers(j)))
        .collect();
    (golden, each)
}

// Slow: the interpreter runs a step of 13 million params in f64.
#[test]
fn loss_and_gradients_match_open_neon() {
    let (golden, want) = golden();
    let (loss, got) = loss_and_grads();
    let torch = golden.get("loss").unwrap().as_f64().unwrap();
    let off = (loss - torch).abs() / torch.abs();
    println!("loss {loss} against {torch}, off by {off:.1e} of it");
    assert!(off <= 1e-9);

    assert_eq!(got.len(), want.len());
    let mut worst = (0.0, String::new());
    for (name, w) in &want {
        let g = &got[name];
        let (norm, most, picks) = (w[0], w[1], &w[2..]);
        let got_norm = g.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut off = 0.0f64;
        for (k, p) in picks.iter().enumerate() {
            off = off.max((g[k * g.len() / 16] - p).abs());
        }
        // A gradient of 0, as that of the first sublayer's query, is 0 here too.
        let share = match most == 0.0 {
            true => off.max(got_norm),
            false => (off / most).max((got_norm - norm).abs() / norm),
        };
        if share >= worst.0 {
            worst = (share, name.clone());
        }
    }
    println!(
        "{} tensors, the furthest by {:.1e} of its largest value: {}",
        want.len(),
        worst.0,
        worst.1
    );
    assert!(worst.0 <= 1e-6);
}

// Slow: the interpreter runs a step of 13 million params in f32.
/// The C step gives the losses and gradients of the interpreter in f32, bit
/// for bit with the portable GEMM.
#[test]
fn the_c_step_gives_the_bits_of_the_interpreter() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let (_, t, params, batch) = setup("new-design-c");
    let start = RunOptions {
        from: Some(params),
        batch: Some(&batch),
        ..RunOptions::new(1, 0)
    };
    let want = t.run::<f32>(start.clone(), |_| {}).unwrap();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let got = t.run_c(&t.build_c(&opts).unwrap(), start, |_| {}).unwrap();
    assert_eq!(got.losses[0].to_bits(), want.losses[0].to_bits());
    assert_eq!(got.env.states.len(), want.env.states.len());
    for (g, w) in got.env.states.iter().zip(&want.env.states) {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert!(bits(&g.data) == bits(&w.data));
    }
    let (golden, _) = golden();
    let torch = golden.get("loss").unwrap().as_f64().unwrap();
    let off = (want.losses[0] - torch).abs() / torch;
    println!("loss in f32 off by {off:.1e} of Open-Neon's in float64");
    assert!(off <= 1e-5);
}

/// Every value of every gradient, against those of `grads.bin`.
#[test]
#[ignore = "needs the gradients that new_design_reference.py --all writes"]
fn every_gradient_matches_open_neon() {
    let path = std::env::var("FRUGL_NEON_GRADS").expect("set FRUGL_NEON_GRADS to grads.bin");
    let bytes = std::fs::read(path).unwrap();
    let mut all = bytes
        .chunks(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()));
    let (_, want) = golden();
    let (_, got) = loss_and_grads();
    let (mut worst, mut values) = ((0.0, String::new()), 0);
    for (name, _) in &want {
        let g = &got[name];
        let w: Vec<f64> = all.by_ref().take(g.len()).collect();
        let most = w.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let off = (g.iter().zip(&w)).fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        let share = if most == 0.0 { off } else { off / most };
        if share >= worst.0 {
            worst = (share, name.clone());
        }
        values += g.len();
    }
    assert!(all.next().is_none());
    println!(
        "{values} values of {} tensors, the furthest by {:.1e} of its largest value: {}",
        want.len(),
        worst.0,
        worst.1
    );
    let most = std::env::var("FRUGL_NEON_MOST").map_or(1e-6, |s| s.parse().unwrap());
    assert!(worst.0 <= most);
}

// Slow: the threads of every CUDA kernel run one after another on the CPU.
/// The CUDA step, compiled as C as it is without a GPU, trains the program
/// on the nursery rhymes for 2 steps within 1e-4 of the interpreter in f32.
/// With `FRUGL_CUDA_NVCC=1` it is built with `nvcc` and runs on the GPU.
/// Rounding grows fast in this model: at step 3 the interpreter in f32 is
/// 1.5e-3 off its own loss in f64, and the CUDA step, whose kernels add in
/// another order, 3.8e-4. So more steps would check the rounding.
#[test]
fn the_cuda_step_trains_as_the_interpreter() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let mut src = PROGRAM.to_string();
    for [from, to] in [
        ["const B = 6;", "const B = 2;"],
        ["const T = 128;", "const T = 72;"],
    ] {
        assert_eq!(src.matches(from).count(), 1, "{from}");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src).unwrap();
    let rhymes = include_str!("../../../examples/tiny/rhymes.txt");
    let rhymes_val = include_str!("../../../examples/tiny/rhymes_val.txt");
    let mut t = Trainer::from_texts(&m, &[rhymes, rhymes_val]).unwrap();
    t.write_no_text();
    let o = RunOptions::new(2, 0);
    let mut want: Vec<Log> = Vec::new();
    t.run::<f32>(o.clone(), |l| want.push(l.clone())).unwrap();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let gpu = std::env::var_os("FRUGL_CUDA_NVCC").is_some_and(|v| v == "1");
    let device = if gpu {
        Device::Cuda
    } else {
        Device::CudaEmulated
    };
    let c = t.build_native(&opts, device, || {}).unwrap();
    let mut got: Vec<Log> = Vec::new();
    t.run_c(&c, o, |l| got.push(l.clone())).unwrap();
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        let off = (g.loss - w.loss).abs() / w.loss.abs();
        println!(
            "step {}: CUDA {} against {}, off by {off:.1e}",
            g.step, g.loss, w.loss
        );
        assert!(off < 1e-4);
    }
}
