//! Training every param stored in bf16, each with a state for what bf16
//! rounds off. The interpreter, C with the portable GEMM and the CUDA step
//! compiled as C agree bit for bit, and so does a run that stops and goes on.
//! On a GPU the optimizer states and the gradients can wait in host memory.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_ir::DType;
use frugl_plan::{Allow, FitError};
use frugl_sched::{BufKind, Target};
use frugl_train::{COptions, Device, Log, Run, RunOptions, Trainer};
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");
const STORE: &str = "  store bf16 for params;\n  steps";

fn trainer(src: &str, allow: Allow) -> Trainer {
    on_devices(src, allow, 1)
}

fn on_devices(src: &str, allow: Allow, devices: usize) -> Trainer {
    let m = frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "full.frugl", src)));
    let mut t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    (t.allow, t.devices) = (allow, devices);
    t
}

fn stored() -> String {
    TINY.replacen("  steps", STORE, 1)
}

fn portable() -> COptions {
    COptions {
        portable_gemm: true,
        ..COptions::default()
    }
}

type Out = (Vec<Log>, Run<f32>);

fn interp(t: &Trainer, o: &RunOptions) -> Out {
    let mut logs = Vec::new();
    let run = t.run::<f32>(o.clone(), |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

fn native(t: &Trainer, device: Device, o: &RunOptions) -> Out {
    let c = t.build_native(&portable(), device, || {}).unwrap();
    let mut logs = Vec::new();
    let run = t.run_c(&c, o.clone(), |l| logs.push(l.clone())).unwrap();
    (logs, run)
}

/// Both runs have the same losses from step `from` of `a` on, params and
/// optimizer states.
fn same(what: &str, a: &Out, b: &Out, from: usize) {
    assert_eq!(a.0[from..], b.0[..], "{what}: losses");
    assert!(a.1.env.params == b.1.env.params, "{what}: params");
    assert!(a.1.env.states == b.1.env.states, "{what}: states");
}

#[test]
fn params_in_bf16_train_with_the_same_bits_and_go_on_exactly() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let mut t = trainer(&stored(), Allow::default());
    assert!(t.step.params.iter().all(|p| p.ty.dtype == DType::BF16));
    t.fit(None).unwrap();
    let whole = native(&t, Device::Cpu, &RunOptions::new(12, 1));
    same("C", &interp(&t, &RunOptions::new(12, 1)), &whole, 0);
    let first = native(&t, Device::Cpu, &RunOptions::new(7, 1));
    let resume = RunOptions {
        resume: Some(t.checkpoint(first.1.env, 7).unwrap()),
        ..RunOptions::new(5, 1)
    };
    same("resumed", &whole, &native(&t, Device::Cpu, &resume), 7);
}

/// With a learning rate that is far below what one step of bf16 can hold,
/// the losses stay those of the f32 step.
#[test]
fn the_rest_keeps_small_updates() {
    let last = |src: &str| {
        let t = trainer(&src.replacen("lr = 3e-3", "lr = 1e-5", 1), Allow::default());
        let logs = interp(&t, &RunOptions::new(60, 1)).0;
        logs.iter().rev().take(8).map(|l| l.loss).sum::<f64>() / 8.0
    };
    let (f32, bf16) = (last(TINY), last(&stored()));
    assert!((f32 - bf16).abs() < 1e-3 * f32, "f32 {f32}, bf16 {bf16}");
}

/// A param at 1, where bf16 has steps of 0.0078, moves by the learning rate
/// in each step. The rest is rounded too, but does not swallow the updates.
#[test]
fn updates_of_a_large_param_add_up() {
    let src = "const B = 1; const T = 4; const V = 32;
model M { param w: f32[V] = ones; }
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
  return zeros(B, T, V) + (m.w * 0.0).reshape(1, 1, V);
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p + lr + 0.0 * g; } }
train one {
  model M;
  data train = tokens(\"a.txt\", B, T), val = tokens(\"b.txt\", B, T);
  loss mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer SGD(lr = 3e-6);
  store bf16 for params;
  steps 1000;
}
";
    let t = trainer(src, Allow::default());
    let run = interp(&t, &RunOptions::new(1000, 1)).1;
    let param = run.env.params[0].as_ref().unwrap().data[0];
    let moved = param + run.env.states[0].data[0] - 1.0;
    assert!((moved - 3e-3).abs() < 3e-4, "moved by {moved}");
}

/// `src` for the GPU in the smallest budget, with the storage `allow`, where
/// its optimizer states wait in host memory, and the same step on the GPU.
/// Gives the bytes that wait too.
fn waiting(src: &str, allow: Allow) -> ([Trainer; 2], u64) {
    let gpu = Target::Cuda;
    let least = match trainer(src, allow).fit_for(Some(1), gpu) {
        Err(FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("it takes {:?}", r.map(|f| f.total_bytes())),
    };
    let mut t = trainer(src, allow);
    let f = t.fit_for(Some(least), gpu).unwrap();
    let h = f.hosted.as_ref().expect("states wait");
    assert!(h.back > 0 && h.frozen == 0, "{h}");
    // All params are on the GPU, so the computer loads each of them for it.
    let p = &f.program;
    let params = p.buffers.iter().filter(|b| b.kind == BufKind::Param);
    let params: u64 = params.map(|b| b.bytes()).sum();
    assert!(params > 0);
    assert_eq!(f.loaded_bytes(), params);
    let mut plain = trainer(src, allow);
    plain.step = f.graph.clone();
    ([t, plain], h.bytes)
}

/// The states of `src` wait in host memory and the losses, params and states
/// are those of the step that keeps them on the GPU, also after a stop. It
/// takes 10 to 20 s, as `cc` compiles both steps.
fn same_bits(src: &str, allow: Allow) {
    if have_cc() {
        same_bits_of(&waiting(src, allow).0);
    } else {
        eprintln!("skipped, no `cc` found");
    }
}

/// [`same_bits`] for the two steps that [`waiting`] gives.
fn same_bits_of([t, plain]: &[Trainer; 2]) {
    let gpu = Device::CudaEmulated;
    let c = [t, plain].map(|t| t.build_native(&portable(), gpu, || {}).unwrap());
    let run = |i: usize, o: &RunOptions| -> Out {
        let mut logs = Vec::new();
        let run = [t, plain][i].run_c(&c[i], o.clone(), |l| logs.push(l.clone()));
        (logs, run.unwrap())
    };
    let whole = run(1, &RunOptions::new(8, 1));
    same("waiting", &whole, &run(0, &RunOptions::new(8, 1)), 0);
    // A save reads the params from the GPU and gives their host copy back.
    let dir = std::env::temp_dir().join(format!(
        "frugl-full-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let [path, by_hand] = ["run.ck", "values.ck"].map(|n| dir.join(n));
    let o = RunOptions::new(8, 1);
    let mut saves = t.train_c(&c[0], o, |_| {}).unwrap();
    for _ in 0..2 {
        saves.save(&path, 8).unwrap();
    }
    let values = t.checkpoint(whole.1.env.clone(), 8).unwrap();
    values.write(&by_hand).unwrap();
    let read = |p| std::fs::read(p).unwrap();
    assert!(read(&path) == read(&by_hand), "the checkpoints differ");
    std::fs::remove_dir_all(&dir).unwrap();
    let first = run(0, &RunOptions::new(5, 1));
    let resume = RunOptions {
        resume: Some(t.checkpoint(first.1.env, 5).unwrap()),
        ..RunOptions::new(3, 1)
    };
    same("resumed", &whole, &run(0, &resume), 5);
}

const INT8: Allow = Allow {
    activations: None,
    optimizer: Some(DType::I8),
};

#[test]
fn states_that_wait_in_host_memory_give_the_same_bits() {
    same_bits(&stored(), Allow::default());
}

#[test]
fn states_in_int8_that_wait_give_the_same_bits() {
    same_bits(&stored(), INT8);
}

/// Params in f32 train with their states in host memory too.
#[test]
fn params_in_f32_with_waiting_states_give_the_same_bits() {
    same_bits(TINY, Allow::default());
}

/// The norm needs every gradient before the first update, so they wait too.
#[test]
fn a_clipped_step_with_waiting_states_gives_the_same_bits() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let deep = stored().replacen("const L = 2; ", "const L = 6; ", 1);
    let clip = "  clip_grad_norm 0.5;\n  steps";
    let src = deep.replacen("  steps", clip, 1);
    let (both, hosted) = waiting(&src, Allow::default());
    let states: u64 = both[1].step.states.iter().map(|s| s.ty.bytes()).sum();
    assert!(hosted > states, "no gradient waits");
    same_bits_of(&both);
}

/// A layer that runs twice adds up its gradients over the loops, and two
/// batches add up theirs in a state that stays on the GPU.
#[test]
fn loops_and_batches_with_waiting_states_give_the_same_bits() {
    let twice = (stored().replacen("for l in 0..L {", "for k in 0..2 { for l in 0..L {", 1))
        .replacen("  }\n  return layernorm", "  } }\n  return layernorm", 1);
    same_bits(
        &twice.replacen("  steps", "  accumulate 2;\n  steps", 1),
        INT8,
    );
}

#[test]
fn two_gpus_with_waiting_states_give_the_same_bits() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let src = stored().replacen("  steps", "  accumulate 2;\n  steps", 1);
    let ([mut t, mut plain], _) = waiting(&src, INT8);
    (t.devices, plain.devices) = (2, 2);
    let o = RunOptions::new(6, 1);
    let run = |t: &Trainer| native(t, Device::CudaEmulated, &o);
    let want = run(&plain);
    same("two GPUs", &want, &run(&t), 0);
}
