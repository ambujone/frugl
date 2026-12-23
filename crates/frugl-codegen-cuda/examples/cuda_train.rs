//! Trains a `.frugl` program with the CUDA step and with the C step, on the
//! same params, windows and evaluation batches, and compares the losses
//! and the time per step. `frugl train --backend cuda` trains with the
//! same step.
//!
//!     cargo run --release -p frugl-codegen-cuda --example cuda_train -- \
//!         examples/tiny/tiny.frugl --steps 50
//!
//! Options:
//!
//!     --steps N      steps to train (default: the program's `steps`)
//!     --seed S       seeds the initial params and the windows (default 0)
//!     --emulate      build the CUDA step as C and run it on the CPU
//!     --text FILE    train and evaluate on this text, one token per
//!                    character, instead of the program's data
//!     --warmup N     steps left out of the times (default 2)
//!     --tol X        fail if a loss differs from the C step's by more
//!                    than X, relative to it (default 1e-2)
//!     --no-c         run only the CUDA step
//!     --devices N    instead of the C step, train on 1 GPU and on N GPUs
//!                    with N times the batches of the program's
//!                    `accumulate` clause, as `frugl train --devices N`
//!                    does, and fail unless the two give the same bits
//!
//! The memory budget and the `allow` lines of the program are not applied.

use frugl_codegen_cuda::{Launch, launches};
use frugl_sched::Target;
use frugl_train::{COptions, Device, Log, RunOptions, Trainer};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

struct Args {
    program: PathBuf,
    steps: Option<u64>,
    seed: u64,
    device: Device,
    text: Option<PathBuf>,
    warmup: usize,
    tol: f64,
    c: bool,
    devices: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        program: PathBuf::new(),
        steps: None,
        seed: 0,
        device: Device::Cuda,
        text: None,
        warmup: 2,
        tol: 1e-2,
        c: true,
        devices: 1,
    };
    let mut rest = std::env::args().skip(1);
    let mut program = None;
    while let Some(arg) = rest.next() {
        let mut value = || rest.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| v.parse::<f64>().map_err(|_| format!("bad number `{v}`"));
        match arg.as_str() {
            "--steps" => a.steps = Some(number(value()?)? as u64),
            "--seed" => a.seed = number(value()?)? as u64,
            "--warmup" => a.warmup = number(value()?)? as usize,
            "--tol" => a.tol = number(value()?)?,
            "--text" => a.text = Some(value()?.into()),
            "--emulate" => a.device = Device::CudaEmulated,
            "--no-c" => a.c = false,
            "--devices" => a.devices = (number(value()?)? as usize).max(1),
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ => program = Some(PathBuf::from(arg)),
        }
    }
    a.program = program.ok_or("usage: cuda_train PROGRAM.frugl [options]")?;
    Ok(a)
}

/// The median of `times` after the first `warmup`, in milliseconds.
fn median_ms(times: &[Duration], warmup: usize) -> f64 {
    let mut v: Vec<f64> = times
        .iter()
        .skip(warmup.min(times.len().saturating_sub(1)))
        .map(|t| t.as_secs_f64() * 1e3)
        .collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The files of cuBLAS and NVRTC that this process has loaded, which Linux
/// lists.
fn libraries() -> BTreeSet<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let paths = maps.lines().filter_map(|l| Some(&l[l.find('/')?..]));
    let ours = ["/libcublas.so", "/libnvrtc.so"];
    (paths.filter(|p| ours.iter().any(|lib| p.contains(lib))))
        .map(String::from)
        .collect()
}

fn run(a: &Args) -> Result<bool, String> {
    let src =
        std::fs::read_to_string(&a.program).map_err(|e| format!("{}: {e}", a.program.display()))?;
    let mut module = frugl_front::compile(&src)
        .map_err(|errs| frugl_front::render_all(&errs, &a.program.display().to_string(), &src))?;
    let steps = a
        .steps
        .or(module.train.as_ref().and_then(|t| t.steps))
        .ok_or("the program sets no steps, give --steps")?;
    if a.devices > 1 {
        if let Some(t) = &mut module.train {
            t.accumulate = (t.accumulate.checked_mul(a.devices as u64))
                .ok_or("--devices is too large. Give the number of GPUs to train on")?;
        }
        return on_devices(a, &module, steps);
    }
    let t = trainer(a, &module)?;
    run_one(a, &t, steps)
}

/// The trainer of `module` on the data that `a` names.
fn trainer(a: &Args, module: &frugl_front::Module) -> Result<Trainer, String> {
    Ok(match &a.text {
        Some(path) => {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let sources = module.train.as_ref().map_or(0, |t| t.data.len());
            Trainer::from_texts(module, &vec![text.as_str(); sources])?
        }
        None => {
            let dir = a.program.parent().unwrap_or(Path::new("."));
            Trainer::new(module, dir, None)?
        }
    })
}

/// Trains `module` on 1 GPU and on `a.devices` and compares the losses,
/// params and optimizer state bit for bit and the time of a step.
fn on_devices(a: &Args, module: &frugl_front::Module, steps: u64) -> Result<bool, String> {
    let o = RunOptions::new(steps, a.seed);
    let opts = COptions::default();
    let train = |devices| {
        let mut t = trainer(a, module)?;
        t.devices = devices;
        let c = t.build_native(&opts, a.device, || {})?;
        let mut logs: Vec<Log> = Vec::new();
        let run = t.run_c(&c, o.clone(), |l| logs.push(l.clone()))?;
        let ms = median_ms(&run.times, a.warmup);
        eprintln!(
            "{devices} device{}: {ms:.3} ms per step of {} batches, arena {:.1} MiB on each",
            if devices == 1 { "" } else { "s" },
            t.accumulate,
            c.step_arena_bytes as f64 / (1 << 20) as f64
        );
        Ok::<_, String>((logs, run, ms))
    };
    let (one, several) = (train(1)?, train(a.devices)?);
    for (x, y) in one.0.iter().zip(&several.0) {
        let mut line = format!("{:>4}  {:<10.6}  {:<10.6}", x.step, x.loss, y.loss);
        if let (Some(v), Some(w)) = (x.val, y.val) {
            line += &format!("  val {v:<10.6}  {w:<10.6}");
        }
        if x.step <= 5 || x.val.is_some() || x.step % 10 == 0 {
            println!("{line}");
        }
    }
    let same = one.0 == several.0
        && one.1.env.params == several.1.env.params
        && one.1.env.states == several.1.env.states;
    println!(
        "{:?}, {} devices: {:.3} ms per step against {:.3} on one ({:.2}x), {}",
        a.device,
        a.devices,
        several.2,
        one.2,
        one.2 / several.2,
        if same {
            "the same bits"
        } else {
            "the losses, params or state differ"
        }
    );
    Ok(same)
}

fn run_one(a: &Args, t: &Trainer, steps: u64) -> Result<bool, String> {
    let o = RunOptions::new(steps, a.seed);
    let opts = COptions::default();
    let train = |device| {
        let start = Instant::now();
        let c = t.build_native(&opts, device, || {})?;
        let built = start.elapsed().as_secs_f64();
        let mut logs: Vec<Log> = Vec::new();
        let run = t.run_c(&c, o.clone(), |l| logs.push(l.clone()))?;
        Ok::<_, String>((logs, run.times, built, c))
    };

    let reference = if a.c {
        let (logs, times, built, c) = train(Device::Cpu)?;
        eprintln!(
            "C step compiled in {built:.1} s, GEMM: {}",
            c.gemm.describe()
        );
        Some((logs, times))
    } else {
        None
    };

    let (logs, times, built, c) = train(a.device)?;
    let (p, _, plan) = frugl_plan::prepare(&t.step, Target::Cuda).map_err(|e| e.to_string())?;
    let how = launches(&p, &plan.layout);
    let count = |f: fn(&Option<Launch>) -> bool| how.iter().filter(|l| f(l)).count();
    eprintln!(
        "CUDA step compiled in {built:.1} s ({:?}): arena {:.1} MiB, {} kernels: {} GEMMs, {} one thread per element, {} one block per row, {} one thread per row, {} on one thread",
        a.device,
        c.step_arena_bytes as f64 / (1 << 20) as f64,
        how.len(),
        count(|l| l.is_none()),
        count(|l| *l == Some(Launch::Elementwise)),
        count(|l| matches!(l, Some(Launch::Rows { .. }))),
        count(|l| *l == Some(Launch::Threads)),
        count(|l| *l == Some(Launch::Serial)),
    );

    for path in libraries() {
        println!("library {path}");
    }

    let mut worst = 0f64;
    println!("step  cuda loss   c loss      rel diff   cuda val    c val");
    for (i, l) in logs.iter().enumerate() {
        let want = reference.as_ref().map(|r| &r.0[i]);
        let mut line = format!("{:>4}  {:<10.6}", l.step, l.loss);
        match want {
            Some(w) => {
                let e = (l.loss - w.loss).abs() / w.loss.abs();
                worst = worst.max(e);
                line += &format!("  {:<10.6}  {e:<9.1e}", w.loss);
            }
            None => line += &format!("  {:<10}  {:<9}", "-", "-"),
        }
        if let Some(v) = l.val {
            line += &format!("  {v:<10.6}");
            if let Some(wv) = want.and_then(|w| w.val) {
                worst = worst.max((v - wv).abs() / wv.abs());
                line += &format!("  {wv:<10.6}");
            }
        }
        let edge = i < 10 || i + 5 >= logs.len();
        if edge || l.val.is_some() || (i + 1) % 10 == 0 {
            println!("{}", line.trim_end());
        }
    }
    println!(
        "cuda ({:?}): {:.3} ms per step (median of {} steps after {} warmup)",
        a.device,
        median_ms(&times, a.warmup),
        times.len().saturating_sub(a.warmup).max(1),
        a.warmup
    );
    let Some((_, c_times)) = &reference else {
        return Ok(true);
    };
    println!("c: {:.3} ms per step", median_ms(c_times, a.warmup));
    println!(
        "largest loss difference from the C step: {worst:.1e} relative (bound {:.0e})",
        a.tol
    );
    Ok(worst <= a.tol)
}

fn main() -> ExitCode {
    match parse_args().and_then(|a| run(&a)) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("error: the losses differ by more than the bound");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
