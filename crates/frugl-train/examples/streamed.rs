//! What a planned CUDA step streams from host memory, over its whole run.
//!
//! `cargo run --release -p frugl-train --example streamed -- PROGRAM.frugl GIB [NAME ...]`
//! plans the step in a budget of GIB and prints the memory that the frozen
//! params take on the GPU: those that stay and, at the most, the windows of
//! those that wait on the host. With NAMEs it counts only these params. It
//! then says how long the GPU waits at three speeds of the bus. It needs no
//! weights and no GPU.

use frugl_plan::{liveness, waits};
use frugl_sched::{BufferId, KernelBody, Way};
use frugl_train::{Device, Trainer, Weights};

/// Operations a second of a Tesla T4 in a step of a mixture of experts, as in
/// `frugl plan --devices`.
const T4: f64 = 2e12;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, gib, names @ ..] = &args[..] else {
        return Err("usage: streamed PROGRAM.frugl GIB [NAME ...]".into());
    };
    let gib: f64 = gib.parse().map_err(|_| format!("`{gib}` is no number"))?;
    let source = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let module = frugl_front::compile(&source).map_err(|e| format!("{path}: {e:?}"))?;
    let trainer = Trainer::for_plan(&module, Weights::of(&module)).map_err(|e| e.to_string())?;
    let budget = Some((gib * (1u64 << 30) as f64) as u64);
    let fit = trainer
        .plan_for(&trainer.step, budget, Device::Cuda.step_target(false))
        .map_err(|e| e.to_string())?;

    let p = &fit.program;
    let counts = |b: BufferId| names.is_empty() || names.contains(&p.buffer(b).name);
    let stays = p.persistent.iter().copied();
    let stays = stays.filter(|b| !p.host.contains(b) && counts(*b));
    let stays: u64 = stays.map(|b| p.buffer(b).bytes()).sum();
    let copies = p.kernels.iter().filter_map(|k| match &k.body {
        KernelBody::Fetch(f) if f.way == Way::ToGpu && counts(f.from) => Some(f.to),
        _ => None,
    });
    let copies: Vec<BufferId> = copies.collect();
    let live = liveness(p);
    let mut windows = vec![0u64; live.exit + 1];
    for &b in &copies {
        if let Some(i) = live.live[b.index()] {
            for w in &mut windows[i.first..=i.last] {
                *w += p.buffer(b).bytes();
            }
        }
    }
    let copied: u64 = copies.iter().map(|&b| p.buffer(b).bytes()).sum();
    println!("total {} outside {}", fit.total_bytes(), fit.outside);
    println!("flops {} without a budget {}", fit.flops, fit.base_flops);
    println!(
        "stays {stays} windows {}",
        windows.iter().max().unwrap_or(&0)
    );
    println!("copies {} bytes {copied}", copies.len());
    for bus in [12e9, 6e9, 3e9] {
        println!("waits {:.3} s at {} GB/s", waits(p, bus, T4), bus / 1e9);
    }
    Ok(())
}
