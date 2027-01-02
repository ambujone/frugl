//! Times each kernel of the training step of a `.frugl` program on a graphics
//! card through Vulkan and prints a table of the kernels that take the most
//! time.
//!
//!     cargo run --release -p frugl-train --example vulkan_times -- \
//!         lora.frugl q4 20
//!
//! After the program come how to store frozen params (f16, bf16, q8, q4 or
//! f32) and the steps to time. The step is the one that `frugl train --backend
//! vulkan` runs. It needs no weights and no tokens. The times of the kernels
//! come from the clock of the card, in steps after those whose whole time is
//! measured without it.

use frugl_sched::Target;
use frugl_train::{Trainer, Weights, time_vulkan};
use std::collections::BTreeMap;
use std::process::ExitCode;

fn run(args: &[String]) -> Result<(), String> {
    let [file, weights, steps] = args else {
        return Err("usage: vulkan_times FILE.frugl WEIGHTS STEPS".into());
    };
    let weights = match weights.as_str() {
        "f32" => Weights::F32,
        "f16" => Weights::F16,
        "bf16" => Weights::Bf16,
        "q8" => Weights::Q8,
        "q4" => Weights::Q4,
        w => return Err(format!("no weights `{w}`: write f16, bf16, q8, q4 or f32")),
    };
    let steps = (steps.parse().ok().filter(|&n| n > 0)).ok_or("STEPS is a number from 1 on")?;
    let src = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let module = frugl_front::compile(&src).map_err(|e| frugl_front::render_all(&e, file, &src))?;
    let mut t = Trainer::for_plan(&module, weights)?;
    let fit = t.fit_for(None, Target::Gpu).map_err(|e| e.to_string())?;
    let mut timed = time_vulkan(&fit.program, &fit.plan.layout, t.classes(), 5, steps)?;
    timed.steps.sort_by(f64::total_cmp);
    let (n, all) = (timed.steps.len(), &timed.steps);
    println!(
        "{file} with {weights:?} weights on {}: {:.1} ms a step, the median of {n}, from {:.1} to \
         {:.1}",
        timed.card,
        all[n / 2],
        all[0],
        all[n - 1],
    );
    let mut rows: BTreeMap<&str, (usize, f64)> = BTreeMap::new();
    for (what, ms) in &timed.kernels {
        let row = rows.entry(what).or_default();
        *row = (row.0 + 1, row.1 + ms);
    }
    let sum = |gemm: bool| -> f64 {
        let of = |(what, _): &&(String, f64)| what.starts_with("GEMM") == gemm;
        timed.kernels.iter().filter(of).map(|k| k.1).sum()
    };
    println!(
        "{} kernels: {:.1} ms in GEMMs and {:.1} ms in loops",
        timed.kernels.len(),
        sum(true),
        sum(false)
    );
    let mut rows: Vec<_> = rows.into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    println!("     ms  count  Gprod/s  kernel");
    for (what, (count, ms)) in rows {
        // The products of a GEMM are the sizes in its name.
        let size = what.strip_prefix("GEMM ").and_then(|w| w.split(',').next());
        let products = size.map(|s| s.split('x').filter_map(|n| n.parse::<f64>().ok()).product());
        let rate = products.map_or(String::new(), |p: f64| {
            format!("{:.0}", p * count as f64 / ms.max(1e-9) / 1e6)
        });
        println!("{ms:7.2}  {count:5}  {rate:>7}  {what:.150}");
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vulkan_times: {e}");
            ExitCode::FAILURE
        }
    }
}
