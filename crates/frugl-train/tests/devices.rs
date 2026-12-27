//! Training on several devices: each device takes some of the batches of
//! a step, the host adds their gradient sums in the order of the batches
//! and every device makes the same update. The losses, params, optimizer
//! state and saved checkpoints are those of one device bit for bit.
//!
//! Here the devices are copies of the C step on one CPU, and of the CUDA
//! step as it runs without a GPU. With `FRUGL_CUDA_NVCC=1` and two GPUs the
//! CUDA part runs on both.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_plan::{Allow, FitError};
use frugl_train::{
    COptions, Checkpoint, Device, Keep, Log, Run, RunOptions, Saves, Trainer, Weights,
};
use std::path::Path;
use std::sync::Arc;
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// One layer, 16 channels, batches of 4 rows and a short context.
const SIZES: [(&str, &str); 4] = [
    ("const C = 32;", "const C = 16;"),
    ("const L = 2; ", "const L = 1; "),
    ("const B = 8; ", "const B = 4; "),
    ("const T = 16;", "const T = 8;"),
];
const STEPS: &str = "  steps     200;";
const LOSS: &str = "mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));";
const WEIGHED: &str = "sum(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V) * batch.mask) / sum(batch.mask);";
const DROPOUT: (&str, &str) = (
    "var x = m.wte[idx] + m.wpe[0:T];",
    "var x = dropout(m.wte[idx] + m.wpe[0:T], 0.1);",
);

fn edit(src: &str, edits: &[(&str, &str)]) -> String {
    let mut src = src.to_string();
    for &(from, to) in edits {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    src
}

/// `t` for runs that write no text, whose models take long to compile.
fn mute(mut t: Trainer) -> Trainer {
    t.write_no_text();
    t
}

/// The small tiny example with the train clauses `grads` and `edits`.
fn trainer(grads: &str, edits: &[(&str, &str)]) -> Trainer {
    let clauses = format!("  {grads}\n{STEPS}");
    let src = edit(&edit(TINY, &SIZES), &[(STEPS, clauses.as_str())]);
    let src = edit(&src, edits);
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", &src)));
    mute(Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap())
}

/// The tiny example with a rank-4 term on the query, key and value
/// projections, every other param frozen in bf16, and `grads`.
fn lora(grads: &str) -> Trainer {
    let clauses = format!("  freeze wte, wpe, *_w, *_b;\n  {grads}\n  steps");
    let src = edit(
        TINY,
        &[
            (
                "  param lnf_b:  f32[C]          = zeros;\n",
                "  param lnf_b:  f32[C]          = zeros;\n  param lora_down: f32[L, 4, C] = normal(0.02);\n  param lora_up:   f32[L, 3*C, 4] = zeros;\n",
            ),
            (
                "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]))",
                "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.lora_down[l].T) @ m.lora_up[l].T)",
            ),
            ("  steps", clauses.as_str()),
        ],
    );
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "lora.frugl", &src)));
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    mute(Trainer::with_weights(&m, &dir, None, Weights::Bf16).unwrap())
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

fn on_gpu() -> bool {
    std::env::var_os("FRUGL_CUDA_NVCC").is_some_and(|v| v == "1")
}

/// `t` on `devices` devices.
fn on(mut t: Trainer, devices: usize) -> Trainer {
    t.devices = devices;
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
    let bits = |l: &[Log]| l.iter().map(|l| l.loss.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.0), bits(&b.0), "{what}: losses");
    assert_eq!(a.0, b.0, "{what}: logs");
    assert_eq!(a.1.env.params, b.1.env.params, "{what}: params");
    assert_eq!(a.1.env.states, b.1.env.states, "{what}: states");
}

/// Asserts that the trainer `t` makes trains on 1 device as on each number of
/// them in `several` on `device`.
fn as_one(what: &str, t: impl Fn() -> Trainer, several: &[usize], device: Device, o: &RunOptions) {
    let one = train(&t(), device, o);
    for &n in several {
        same(what, &one, &train(&on(t(), n), device, o));
        println!("{what}: {n} devices give the bits of one");
    }
}

fn cc() -> bool {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return false;
    }
    true
}

/// With 2 and 4 batches a step, a loss weighed by its targets, dropout and
/// clipping, 2 devices give the losses, params and state of one. So does
/// a step with 4 batches on 4 devices and on 3, which takes the last
/// batch alone.
#[test]
fn several_devices_train_as_one() {
    if !cc() {
        return;
    }
    let o = RunOptions::new(6, 2);
    let plain = || trainer("accumulate 2;", &[]);
    as_one("accumulate 2", plain, &[2], Device::Cpu, &o);
    let all = || {
        trainer(
            "accumulate 4; clip_grad_norm 1.0;",
            &[(LOSS, WEIGHED), DROPOUT],
        )
    };
    as_one("accumulate 4, weighed", all, &[2, 3, 4], Device::Cpu, &o);
}

/// A run on 2 devices saves the checkpoint of a run on one, byte for
/// byte, and resuming it on 1, 2 or 3 devices continues the run of one.
#[test]
fn checkpoints_of_several_devices_are_those_of_one() {
    if !cc() {
        return;
    }
    let dir = frugl_codegen_c::new_temp_dir("devices").unwrap();
    let t = || trainer("accumulate 2; clip_grad_norm 1.0;", &[(LOSS, WEIGHED)]);
    let save = |t: &Trainer, name: &str| {
        let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
        let mut run = t.train_c(&c, RunOptions::new(4, 5), |_| {}).unwrap();
        let path = dir.join(name);
        run.save(&path, 4).unwrap();
        std::fs::read(&path).unwrap()
    };
    let one = save(&t(), "one.ckpt");
    assert_eq!(one, save(&on(t(), 2), "two.ckpt"), "the checkpoints differ");

    let whole = train(&t(), Device::Cpu, &RunOptions::new(7, 5));
    let o = RunOptions {
        resume: Some(Checkpoint::read(&dir.join("two.ckpt")).unwrap()),
        ..RunOptions::new(3, 5)
    };
    for n in [1, 2, 3] {
        let rest = train(&on(t(), n), Device::Cpu, &o);
        assert_eq!(rest.0[..], whole.0[4..], "{n} devices");
        assert_eq!(rest.1.env.params, whole.1.env.params, "{n} devices");
        assert_eq!(rest.1.env.states, whole.1.env.states, "{n} devices");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A step fitted to the smallest budget it fits in trains on 2 devices
/// as on one, and the memory of each device stays in the budget.
#[test]
fn the_budget_holds_on_each_device() {
    if !cc() {
        return;
    }
    let fitted = || {
        let mut t = trainer("accumulate 2; clip_grad_norm 1.0;", &[]);
        let smallest = match frugl_plan::fit(&t.step, Some(1), Allow::default()) {
            Err(FitError::TooBig { best, .. }) => best.total_bytes(),
            r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
        };
        t.allow = Allow::default();
        let total = t.fit(Some(smallest)).unwrap().total_bytes();
        (t, total)
    };
    let (two, total) = fitted();
    let c = on(two, 2).build_native(&portable(), Device::Cpu, || {});
    let c = c.unwrap();
    // The arena holds a 64-byte header before the planned memory. Each
    // batch runs without the update, which takes less.
    assert!(c.step_arena_bytes as u64 <= total + 64);
    assert!(c.device_bytes as u64 <= total + 64);
    as_one(
        "budget",
        || fitted().0,
        &[2],
        Device::Cpu,
        &RunOptions::new(4, 1),
    );
}

/// No model that runs on 2 devices takes more than [`Trainer::plan_run`] says
/// nor more than the budget. The part of a step that runs for a batch can take
/// more than the step: here 89,856 bytes more in the diffusion example, where
/// the budget did not count it before.
#[test]
fn a_run_on_two_devices_takes_what_its_plan_says() {
    if !cc() {
        return;
    }
    let diffusion = || {
        let src = include_str!("../../../examples/designs/diffusion.frugl");
        let src = edit(src, &[("  steps ", "  accumulate 2;\n  steps ")]);
        let m = frugl_front::compile(&src).unwrap();
        on(mute(Trainer::from_texts(&m, &[RHYMES]).unwrap()), 2)
    };
    let tiny = || on(trainer("accumulate 2;", &[]), 2);
    let waiting = || on(lora("accumulate 2;"), 2);
    for (name, t) in [
        ("tiny", &tiny as &dyn Fn() -> Trainer),
        ("lora", &waiting),
        ("diffusion", &diffusion),
    ] {
        let device = Device::CudaEmulated;
        let total = |budget| match t().fit_for(budget, device.target()) {
            Ok(fit) => fit.total_bytes(),
            Err(FitError::TooBig { best, .. }) => best.total_bytes(),
            Err(e) => panic!("{name}: {e}"),
        };
        let (least, most) = (total(Some(1)), total(None));
        for budget in [least, least.midpoint(most), most] {
            let mut t = t();
            let fit = t.fit_for(Some(budget), device.target()).unwrap();
            let run = t.plan_run(&fit, None, false).unwrap();
            let c = t.build_native(&portable(), device, || {}).unwrap();
            // Each arena holds a 64-byte header before the planned memory.
            let taken = (c.arena_bytes - c.host_bytes - 64) as u64 + run.outside;
            let what = format!("{name} in {budget}: {taken} of {}", run.total_bytes());
            assert!(taken <= run.total_bytes(), "{what}");
            assert!(run.total_bytes() <= budget, "{what}");
        }
    }
}

/// Attention with four wide heads over 1,500 tokens, and Muon on a large
/// matrix that takes most of the memory of the step.
const WIDE_HEADS: &str = r#"
const V = 32;  const C = 64;  const NH = 4;  const HS = 512;
const B = 1;   const T = 1500;
model M {
  param e: f32[V, C]        = normal(0.02);
  param q: f32[2, NH*HS, C] = normal(0.02);
  param k: f32[2, NH*HS, C] = normal(0.02);
  param v: f32[2, NH*HS, C] = normal(0.02);
  param u: f32[2, C, NH*HS] = normal(0.02);
  param z: f32[8192, 64]    = normal(0.02);
}
fn heads(x: f32[B, T, C], w: f32[NH*HS, C]) -> f32[B, NH, T, HS] {
  return (x @ w.T).reshape(B, T, NH, HS).permute(0, 2, 1, 3);
}
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
  var x = m.e[idx];
  for l in 0..2 {
    let q = heads(x, m.q[l]);
    let k = heads(x, m.k[l]);
    let v = heads(x, m.v[l]);
    let y = softmax(causal_mask(q @ k.T), -1) @ v;
    x = x + tanh(y.permute(0, 2, 1, 3).reshape(B, T, NH*HS) @ m.u[l].T);
  }
  return (x + mean(m.z)) @ m.e.T;
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
optimizer Muon(lr: f32) {
  step[M, N](p: f32[M, N], g, t) {
    let x = g / (sqrt(sum(g * g)) + 1e-7);
    p = p - lr * (1.5 * x - 0.5 * (x @ x.T) @ x);
  }
}
train t {
  model      M;
  data       train = tokens("../tiny/rhymes.txt", B, T);
  loss       mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
  optimizer  SGD(lr = 0.1) with Muon(lr = 0.1) for z;
  accumulate 2;
  steps      1;
  allow      store f16 for activations;
}
"#;

/// The plan of a run counts what the matmuls of the part that runs for a
/// batch take outside the arena. Here the whole step runs its attention in
/// parts of two heads. The part for a batch runs all four at once and so
/// widens twice as many stored f16 values: 16 MiB, where the budget counted 8
/// before.
#[test]
fn the_budget_counts_the_matmuls_of_a_batch() {
    use frugl_codegen_cuda::{Widen, wide_bytes};
    use frugl_sched::Target::Cuda;
    let m = frugl_front::compile(WIDE_HEADS)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "wide.frugl", WIDE_HEADS)));
    let new = || on(mute(Trainer::for_plan(&m, Weights::F32).unwrap()), 2);
    let total = |budget| match new().fit_for(budget, Cuda) {
        Ok(fit) => fit.total_bytes(),
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        Err(e) => panic!("{e}"),
    };
    let (least, most) = (total(Some(1)), total(None));
    let mut more = 0;
    for i in [0, 1, 4, 8, 16] {
        let budget = least + (most - least) * i / 16;
        let mut t = new();
        let fit = t.fit_for(Some(budget), Cuda).unwrap();
        let run = t.plan_run(&fit, None, false).unwrap();
        // As `Trainer::build_native` makes it.
        let batch = frugl_autodiff::sums_of_batch(&fit.graph).unwrap();
        let batch = frugl_plan::rewrite(&batch, &[], Cuda);
        let (batch, ..) = frugl_plan::prepare(&batch, Cuda).unwrap();
        let [step, batch] = [&fit.program, &batch].map(|p| wide_bytes(p, Widen::F16Step));
        println!("{budget}: the step takes {step} outside, a batch {batch}");
        assert!(run.outside >= step.max(batch), "{budget}: {}", run.outside);
        assert!(run.total_bytes() <= budget, "{budget}");
        more += usize::from(batch > step);
    }
    assert!(more > 0, "no batch takes more than the step");
}

/// Attention that runs in parts gives the bits of one device with a copy on
/// each of two and split by layers over two.
#[test]
fn attention_in_parts_trains_on_two_devices_as_on_one() {
    use frugl_sched::{KernelBody, Target::Cuda};
    if !cc() {
        return;
    }
    let src = edit(
        WIDE_HEADS,
        &[
            ("const HS = 512;", "const HS = 8;"),
            ("const T = 1500;", "const T = 1100;"),
            ("f32[8192, 64]", "f32[8, 64]"),
        ],
    );
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "parts.frugl", &src)));
    let text = RHYMES.repeat(3);
    let new = || mute(Trainer::from_texts(&m, &[&text]).unwrap());
    // The matmuls that run for two of the four heads.
    let parts = |p: &frugl_sched::KernelProgram| {
        let two =
            |k: &&Arc<frugl_sched::Kernel>| matches!(&k.body, KernelBody::Gemm(g) if g.batch == 2);
        p.kernels.iter().filter(two).count()
    };
    let copies = on(new(), 2).fit_for(None, Cuda).unwrap();
    assert!(parts(&copies.program) > 0, "a copy runs no parts");
    let o = RunOptions::new(3, 2);
    for device in [Device::Cpu, Device::CudaEmulated] {
        let one = train(&new(), device, &o);
        assert!(one.0[1].loss != one.0[2].loss, "the loss stays the same");
        let what = format!("attention in parts, {device:?}");
        same(&what, &one, &train(&on(new(), 2), device, &o));
        let mut split = new();
        let cards = split.split_for(None, device.target()).unwrap();
        if device.target().cuda() {
            for (card, fit) in cards.iter().enumerate() {
                assert!(parts(&fit.program) > 0, "card {card} runs no parts");
            }
        }
        same(&format!("{what}, split"), &one, &train(&split, device, &o));
    }
}

/// The CUDA step trains on 2 devices as on one, also with dropout, a loss
/// weighed by its targets and LoRA, on two GPUs with `FRUGL_CUDA_NVCC=1`.
#[test]
fn cuda_on_several_devices_trains_as_on_one() {
    if !cc() {
        return;
    }
    let device = if on_gpu() {
        Device::Cuda
    } else {
        Device::CudaEmulated
    };
    let t = || {
        trainer(
            "accumulate 2; clip_grad_norm 1.0;",
            &[(LOSS, WEIGHED), DROPOUT],
        )
    };
    let o = RunOptions::new(4, 2);
    match on(t(), 2).build_native(&portable(), device, || {}) {
        Err(e)
            if e.contains("NVIDIA driver finds")
                && std::env::var_os("FRUGL_REQUIRE_TOOLS").is_none_or(|v| v != "1") =>
        {
            eprintln!("skipped: {e}");
            return;
        }
        r => drop(r.unwrap()),
    }
    as_one("cuda", t, &[2], device, &o);
    as_one("cuda lora", || lora("accumulate 2;"), &[2], device, &o);
}

/// Frozen weights that wait in host memory wait there for each device, also
/// for its update. The run gives the bits of one device with every weight in
/// its memory. A run that goes on with one device from a save on the way ends
/// as the run of two.
#[test]
fn weights_in_host_memory_train_on_several_devices() {
    if !cc() {
        return;
    }
    let device = if on_gpu() {
        Device::Cuda
    } else {
        Device::CudaEmulated
    };
    if on_gpu() && on(lora("accumulate 2;"), 2).check_devices(device).is_err() {
        eprintln!("skipped, there is one GPU");
        return;
    }
    let least = match lora("accumulate 2;").fit_for(Some(1), device.target()) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    };
    let fitted = |devices: usize| {
        let mut t = on(lora("accumulate 2;"), devices);
        let fit = t.fit_for(Some(least), device.target()).unwrap();
        assert!(fit.hosted.is_some());
        (t, fit)
    };
    let (two, fit) = fitted(2);
    let mut on_gpu = lora("accumulate 2;");
    on_gpu.step = fit.graph.clone();
    let c = two.build_native(&portable(), device, || {}).unwrap();
    assert!(c.host_bytes > 0 && c.device_bytes > c.host_bytes);

    let dir = frugl_codegen_c::new_temp_dir("waiting").unwrap();
    let path = dir.join("run.ckpt");
    // The first save on the way, which comes after the first step.
    let first = std::cell::OnceCell::new();
    let keep = Keep {
        path: &path,
        saves: &Saves::All,
        every: std::time::Duration::ZERO,
        before: &|| Ok(()),
        told: &|step, saved| {
            saved.unwrap();
            first.get_or_init(|| (step, Checkpoint::read(&path).unwrap()));
        },
    };
    let o = RunOptions::new(4, 2);
    let saving = RunOptions {
        keep: Some(keep),
        ..o.clone()
    };
    let several = train(&two, device, &saving);
    same("host memory", &train(&on_gpu, device, &o), &several);
    let (step, saved) = first.into_inner().unwrap();
    assert_eq!(step, 1);
    let rest = RunOptions {
        resume: Some(saved),
        ..RunOptions::new(3, 2)
    };
    let one = train(&fitted(1).0, device, &rest);
    assert_eq!(one.0[..], several.0[1..]);
    assert_eq!(one.1.env.params, several.1.env.params);
    assert_eq!(one.1.env.states, several.1.env.states);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The emulated CUDA step adds up the sums of the devices in a random order
/// that their streams and events allow, another one in each of 200 steps,
/// and trains as on one device for five models: 2 batches on 2 devices, 4
/// on 2, 3 and 4 with dropout, clipping and a weighed loss, and LoRA.
#[test]
fn cuda_streams_in_random_orders_train_as_one() {
    if !cc() || on_gpu() {
        return;
    }
    let o = RunOptions::new(200, 3);
    let all = || {
        trainer(
            "accumulate 4; clip_grad_norm 1.0;",
            &[(LOSS, WEIGHED), DROPOUT],
        )
    };
    let plain = || trainer("accumulate 2;", &[]);
    let lora = || lora("accumulate 2;");
    let device = Device::CudaEmulated;
    as_one("orders, accumulate 2", plain, &[2], device, &o);
    as_one("orders, accumulate 4", all, &[2, 3, 4], device, &o);
    as_one("orders, lora", lora, &[2], device, &o);
}

/// The emulated CUDA step trains on 9 devices as on one, more than the 8
/// that add up the sums themselves, so the host adds them.
#[test]
fn nine_cuda_devices_train_as_one() {
    if !cc() || on_gpu() {
        return;
    }
    let o = RunOptions::new(3, 2);
    let t = || trainer("accumulate 2;", &[]);
    as_one("9 devices", t, &[9], Device::CudaEmulated, &o);
}

/// A param too large for its f16 copy stops the step on 2 emulated GPUs
/// with the error of one, which says to train with f32 matmuls.
#[test]
fn an_f16_overflow_on_several_cuda_devices_says_why() {
    if !cc() || on_gpu() {
        return;
    }
    let src = edit(
        include_str!("../../../bench/gpt_3m.frugl"),
        &[
            ("const L = 4; ", "const L = 1; "),
            (
                "f32[L, 4*C, C]  = normal(0.02)",
                "f32[L, 4*C, C]  = normal(1000000.0)",
            ),
            (STEPS, "  accumulate 2;\n  steps 200;"),
        ],
    );
    let m = frugl_front::compile(&src).unwrap();
    let fail = |devices: usize| {
        let mut t = on(
            Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap(),
            devices,
        );
        t.f16_matmuls = true;
        let c = t
            .build_native(&portable(), Device::CudaEmulated, || {})
            .unwrap();
        t.run_c(&c, RunOptions::new(1, 0), |_| {}).err().unwrap()
    };
    let (one, two) = (fail(1), fail(2));
    assert!(one.contains("65504"), "{one}");
    assert_eq!(one, two);
}

/// What a device runs for its batch has the GEMMs of the step on one
/// device, in the same order and with the same shapes, so cuBLAS gives
/// the same bits. Before, the key and value layers of SmolLM2 were one GEMM
/// on one device and two on several, and the losses differed on two T4s.
#[test]
fn a_batch_runs_the_gemms_of_the_step() {
    use frugl_sched::{KernelBody, Target};
    let src = include_str!("models/smollm2.frugl")
        .replacen("const L = 30;", "const L = 2; ", 1)
        .replacen("  steps ", "  accumulate 2;\n  steps ", 1);
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "smollm2.frugl", &src)));
    let t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    let gemms = |g: &frugl_ir::Graph| {
        let (p, ..) = frugl_plan::prepare(g, Target::Cuda).unwrap();
        (p.kernels.into_iter())
            .filter_map(|k| match &k.body {
                KernelBody::Gemm(g) => {
                    let shape = (g.batch, g.m, g.n, g.k, g.ta, g.tb, g.alpha, g.beta);
                    Some(format!(
                        "{} {shape:?} {:?}",
                        k.label,
                        (g.a.ld, g.b.ld, g.c.ld)
                    ))
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let step = gemms(&t.step);
    // As `Trainer::build_native` makes it.
    let batch = frugl_autodiff::sums_of_batch(&t.step).unwrap();
    let batch = gemms(&frugl_plan::rewrite(&batch, &[], Target::Cuda));
    assert!(
        step.iter().any(|g| g.contains("f32[4,128,384]")),
        "the key and value layers are no longer one GEMM: {step:#?}"
    );
    assert_eq!(batch, step);
}

/// What a device runs for its batch makes each sum of the gradients right
/// after the gradient, so that the devices exchange it while the batch
/// runs. Before, every sum came after the last GEMM.
#[test]
fn a_batch_sums_each_gradient_when_it_is_made() {
    use frugl_sched::{KernelBody, Target};
    let t = trainer("accumulate 2;", &[]);
    let batch = frugl_autodiff::sums_of_batch(&t.step).unwrap();
    let (p, ..) = frugl_plan::prepare(
        &frugl_plan::rewrite(&batch, &[], Target::Cuda),
        Target::Cuda,
    )
    .unwrap();
    let sums = |k: &Arc<frugl_sched::Kernel>| {
        (k.writes().iter()).any(|b| p.buffer(*b).name.starts_with("accumulate.grad."))
    };
    let first = p.kernels.iter().position(sums).unwrap();
    let last = (p.kernels.iter())
        .rposition(|k| matches!(k.body, KernelBody::Gemm(_)))
        .unwrap();
    assert!(
        first < last,
        "the first sum is kernel {first}, the last GEMM {last}"
    );
}
