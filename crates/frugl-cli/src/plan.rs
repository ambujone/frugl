//! `frugl plan` and the fitting of a step in a budget, which `train` and `build` do too.

use crate::help::unknown_option;
use crate::options::{
    Common, MATMUL_NEEDS_CUDA, count, have_cc, parse_budget, parse_matmul, parse_weights,
};
use crate::program::{program_dir, step_weights, training_step};
use crate::status::in_words;
use crate::{kinds, program, serve, train};
use frugl_front::Module;
use frugl_plan::{Fit, FitError};
use frugl_sched::Target;
use frugl_train::{Device, RunPlan, Trainer};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

/// `frugl plan`: the memory plan of a training step or of sampling.
pub fn command(path: &str, args: &[String]) -> Result<(), String> {
    let start = Instant::now();
    let frugl = path.ends_with(".frugl");
    let (mut budget, mut sample, mut weights, mut rows) = (None, false, None, None);
    let (mut device, mut matmul, mut devices, mut timed) = (None, None, None, true);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--budget" => budget = Some(parse_budget(rest.next())?),
            "--matmul" => matmul = Some(parse_matmul(rest.next())?),
            "--sample" => sample = true,
            "--no-time" => timed = false,
            "--weights" => weights = Some(parse_weights(rest.next())?),
            "--rows" => rows = Some(count(a, rest.next())?),
            "--devices" => devices = Some(count(a, rest.next())?),
            "--backend" => {
                device = match rest.next().map(String::as_str) {
                    Some("c") => Some(Device::Cpu),
                    Some("metal") => Some(Device::Metal),
                    Some("cuda") => Some(Device::Cuda),
                    _ => return Err("--backend needs c, metal or cuda".into()),
                }
            }
            _ => return Err(unknown_option("plan", a)),
        }
    }
    let given = [
        ("--weights", weights.is_some()),
        ("--rows", rows.is_some()),
        ("--backend", device.is_some()),
        ("--devices", devices.is_some()),
    ];
    for (flag, given) in given {
        if given && !frugl {
            return Err(format!("{flag} needs a .frugl program, got `{path}`"));
        }
    }
    if sample && rows.is_some() {
        return Err("--rows plans sampling in the training step's memory, \
                    so it does not go with --sample"
            .into());
    }
    if sample && device.is_some() {
        return Err("--backend plans the training step, so it does not go with --sample".into());
    }
    if sample && devices.is_some() {
        return Err("--devices plans the training step, so it does not go with --sample".into());
    }
    let device = device.unwrap_or(Device::Cpu);
    if matmul.is_some() && device != Device::Cuda {
        return Err(MATMUL_NEEDS_CUDA.into());
    }
    if rows.is_some() && device == Device::Cuda {
        return Err("--rows does not go with --backend cuda yet".into());
    }
    if sample {
        if !frugl {
            return Err(format!("--sample needs a .frugl program, got `{path}`"));
        }
        // The train block's budget is for the training step.
        let budget = budget.flatten();
        let m = program::program(path)?.1;
        kinds::check_lines(&m, program_dir(path), None, None)?;
        let weights = weights.unwrap_or_else(|| frugl_train::Weights::of(&m));
        let p = frugl_train::plan_sampling(&m, frugl_sched::Target::Cpu, weights)
            .map_err(|e| format!("{path}: {e}"))?;
        let text = p.text(budget).map_err(|e| format!("{path}: {e}"))?;
        print!("{path}: {text}");
        return Ok(());
    }
    if let Some(devices) = devices.filter(|n| *n > 1) {
        return plan_devices(path, budget, matmul == Some(true), weights, device, devices);
    }
    let given = weights;
    let weights = |m: &Module| step_weights(given, m, device);
    let (g, own, allow, at) = if frugl {
        let (src, m) = program::compile_source(path)?;
        let at = budget_place(path, &src, &m);
        kinds::check_lines(&m, program_dir(path), None, None)?;
        let weights = weights(&m);
        let (g, t, s) = training_step(path, m, weights)?;
        println!("{path}: training step with {}", s.optimizer);
        (g, t.budget, t.allow, at)
    } else {
        (
            program::load("plan", path)?,
            None,
            Vec::new(),
            path.to_string(),
        )
    };
    let at = if budget.is_some() { path } else { &at };
    let budget = budget.unwrap_or(own);
    let (allow, notes) = frugl_plan::Allow::of(&allow);
    for n in notes {
        println!("{n}");
    }
    let f16 = matmul == Some(true);
    let target = device.step_target(f16);
    // The trainer counts the memory that a run takes besides the step's arena.
    // A program that it cannot train has only the step.
    let trainer = match frugl {
        true => {
            let m = program::compile(path)?;
            match Trainer::for_plan(&m, weights(&m)) {
                Ok(mut t) => {
                    t.f16_matmuls = f16;
                    leave_out_text(&mut t, &m);
                    Some(t)
                }
                Err(e) if device == Device::Cuda || rows.is_some() => {
                    return Err(format!("{path}: {e}"));
                }
                Err(_) => None,
            }
        }
        false => None,
    };
    let fit = fit_step(at, budget, || match &trainer {
        Some(t) => t.plan_for(&t.step, budget, target),
        None => frugl_plan::fit_for(&g, budget, allow, target),
    })?;
    print!("{}", fit.plan_text(budget));
    let run = (trainer.as_ref())
        .map(|t| print_run(at, budget, t, &fit))
        .transpose()?;
    let (total, outside) = match &run {
        Some(run) => (run.plan.total_bytes(), run.plan.outside),
        None => (fit.total_bytes(), fit.outside),
    };
    if device == Device::Cuda {
        println!("{}", on_cuda(total, outside));
    }
    let planning = start.elapsed();
    if let (Some(rows), Some(t)) = (rows, &trainer) {
        let p = t.plan_run(&fit, Some(rows), true);
        let p = p.map_err(|e| format!("{path}: {e}"))?;
        let total = p.total_bytes();
        println!(
            "sampling {rows} rows at once: {} for their caches and working memory, {} in all",
            frugl_plan::fmt_bytes(p.rows_bytes),
            frugl_plan::fmt_bytes(total)
        );
        if let Some(b) = budget
            && total > b
        {
            return Err(format!(
                "{path}: sampling {rows} rows at once does not fit in {}: over by {}",
                frugl_plan::fmt_bytes(b),
                frugl_plan::fmt_bytes(total - b)
            ));
        }
    }
    // The time is that of this computer, so it needs the GPU of a CUDA plan.
    let here = match device {
        _ if !timed => false,
        Device::Metal => false,
        Device::Cuda => frugl_train::check_cuda().is_ok(),
        _ => true,
    };
    if let (Some(trainer), Some(run)) = (&trainer, &run)
        && here
    {
        let time = Time {
            path,
            weights: given,
            device,
            trainer,
            planning,
        };
        match time.text(&fit, run) {
            Ok(text) => print!("{text}"),
            Err(e) => eprintln!("note: this plan has no time: {e}"),
        }
    }
    Ok(())
}

/// The run whose time `frugl plan` says.
struct Time<'a> {
    path: &'a str,
    weights: Option<frugl_train::Weights>,
    device: Device,
    /// The trainer that planned the run, without its data.
    trainer: &'a Trainer,
    /// How long reading the program and planning its step took, which the
    /// run does too.
    planning: Duration,
}

impl Time<'_> {
    /// The time and the memory of `run` with its step as `fit` plans it, and
    /// without a budget if that plan is another one. That one may not fit in
    /// the memory that is free, and then has its memory alone. Empty for a run whose
    /// time is not known before, as the replies that GRPO draws are not.
    fn text(&self, fit: &frugl_plan::Fit, run: &Run) -> Result<String, String> {
        let (src, m) = program::compile_source(self.path)?;
        let train = m.train.as_ref().ok_or("the program has no train block")?;
        if train.grpo.is_some() {
            return Ok(String::new());
        }
        if self.device == Device::Cpu && !have_cc() {
            return Err("it takes a C compiler to time the step".into());
        }
        let memory = serve::memory_bytes().filter(|_| self.device == Device::Cpu);
        if let Some(note) = memory.and_then(|n| train::too_large(run.plan.total_bytes(), n)) {
            return Ok(format!("{note}\n"));
        }
        let mut text = self.line(&src, &m, fit, run)?;
        if fit.describe().is_some() {
            let t = self.trainer;
            let whole = t.plan_for(&t.step, None, fit.target);
            let whole = whole.map_err(|e| e.to_string());
            let planned = whole.and_then(|w| Ok((fit_run(self.path, None, t, &w, false)?, w)));
            text += &match planned {
                Ok((run, whole)) => match self.line(&src, &m, &whole, &run) {
                    Ok(line) => format!("without the budget {line}"),
                    Err(e) => format!(
                        "without the budget {}, whose time is not known: {}\n",
                        frugl_plan::fmt_bytes(run.plan.total_bytes()),
                        e.trim_end()
                    ),
                },
                Err(e) => format!("without the budget there is no plan: {}\n", e.trim_end()),
            };
        }
        Ok(text)
    }

    /// The trainer of the run, with its data if that is there, which says
    /// how long the rows are.
    fn trainer(&self, src: &str, m: &Module) -> Result<Trainer, String> {
        let tokenizer = program_dir(self.path).join("tokenizer.json");
        let mut o = Common::new();
        o.weights = Some(step_weights(self.weights, m, self.device));
        o.tokenizer = tokenizer.exists().then_some(&tokenizer);
        let missing = frugl_train::missing_files(m, program_dir(self.path), None, false);
        let with_data = match missing.is_empty() {
            true => o.trainer(self.path, src, m, true).ok(),
            false => None,
        };
        let mut t = match with_data {
            Some(t) => t,
            None => Trainer::for_plan(m, step_weights(self.weights, m, self.device))?,
        };
        t.f16_matmuls = self.trainer.f16_matmuls;
        Ok(t)
    }

    fn line(
        &self,
        src: &str,
        m: &Module,
        fit: &frugl_plan::Fit,
        run: &Run,
    ) -> Result<String, String> {
        // Reading the data takes the run as long as this.
        let start = Instant::now();
        let mut t = self.trainer(src, m)?;
        // `frugl train` says why a model writes no text.
        let (mut tokens, _) = train::sampled(&mut t, None);
        if !run.text {
            tokens = 0;
            t.write_no_text();
        }
        t.run_as(fit);
        let train = m.train.as_ref().expect("a trainer has a train block");
        let steps = train.steps.unwrap_or(1);
        t.add_short_steps(m, fit, steps)?;
        let work = frugl_train::RunWork {
            steps,
            from_file: train.checkpoint.is_some(),
            tokens,
            seed: 0,
        };
        let options = frugl_train::COptions {
            cache: frugl_train::default_cache(),
            ..Default::default()
        };
        let reading = (self.planning + start.elapsed()).as_secs_f64();
        let mut time = t.predict(&options, self.device, &work)?;
        time.starting += reading;
        // A long run also saves on its way.
        time.saving *= 1.0 + (time.total() / (60.0 * train::SAVE_EVERY)).floor();
        let bytes = frugl_plan::fmt_bytes(run.plan.total_bytes());
        let each = step_time(time.step);
        if train.steps.is_none() {
            return Ok(format!("{each} a step and {bytes} on this computer\n"));
        }
        let parts = [
            (time.evaluation, "evaluating"),
            (time.compiling + time.starting, "starting"),
            (time.sampling, "sampling"),
            (time.saving, "saving"),
        ];
        let parts: String = (parts.iter())
            .filter(|p| p.0 >= 0.5 && p.0 >= time.total() / 200.0)
            .map(|(s, what)| format!(", {} {what}", in_words(*s)))
            .collect();
        Ok(format!(
            "{} and {bytes} on this computer: {steps} steps of {each}{parts}\n",
            in_words(time.total().max(1.0)),
        ))
    }
}

/// The time of a step, such as `2.18 s` or `21.3 ms`.
fn step_time(seconds: f64) -> String {
    match seconds {
        s if s >= 0.1 => format!("{s:.2} s"),
        s => format!("{:.*} ms", if s < 0.01 { 2 } else { 1 }, s * 1e3),
    }
}

/// Leaves the text out of the plan of a run of `m` that writes none: a model
/// that learns to answer writes no text after a run.
fn leave_out_text(t: &mut Trainer, m: &Module) {
    let data = m.train.iter().flat_map(|t| &t.data);
    let chats = data.into_iter().any(|d| d.1.ends_with(".jsonl"));
    if t.grpo.is_none() && (chats || t.check_logits().is_err()) {
        t.write_no_text();
    }
}

/// Plans the run of `t` whose step `fit` planned, as [`fit_run`] does, and says
/// what takes more than the step.
fn print_run(at: &str, budget: Option<u64>, t: &Trainer, fit: &Fit) -> Result<Run, String> {
    let run = fit_run(at, budget, t, fit, false)?;
    if let Some(what) = run.most() {
        println!(
            "a training run takes {} in all, for {what}",
            frugl_plan::fmt_bytes(run.plan.total_bytes())
        );
    }
    if let Some(note) = &run.note {
        println!("{note}");
    }
    Ok(run)
}

/// The plan of a step that trains on `devices` GPUs: that of the copy on each,
/// or if two GPUs split its layers, that of each half.
fn plan_devices(
    path: &str,
    budget: Option<Option<u64>>,
    f16: bool,
    weights: Option<frugl_train::Weights>,
    device: Device,
    devices: usize,
) -> Result<(), String> {
    let (src, given) = program::compile_source(path)?;
    let m = train::on_devices(path, &src, &given, devices, device == Device::Cuda)?;
    kinds::check_lines(&m, program_dir(path), None, None)?;
    for n in (m.train.iter()).flat_map(|t| frugl_plan::Allow::of(&t.allow).1) {
        println!("{n}");
    }
    let own = m.train.as_ref().and_then(|t| t.budget);
    let at = match budget {
        Some(_) => path.to_string(),
        None => budget_place(path, &src, &m),
    };
    let budget = budget.unwrap_or(own);
    let trainer = |m: &Module| -> Result<_, String> {
        let t = frugl_train::Trainer::for_plan(m, step_weights(weights, m, device));
        let mut t = t.map_err(|e| format!("{path}: {e}"))?;
        t.f16_matmuls = f16;
        Ok(t)
    };
    let target = device.step_target(f16);
    let mut t = trainer(&m)?;
    // A copy also makes the update of the sums, as in `frugl train`.
    t.devices = devices;
    leave_out_text(&mut t, &m);
    let whole = noting_slow_plan(budget, || t.fit_for(budget, target));
    let two = match budget.filter(|_| devices == 2) {
        Some(room) => on_two(&at, &whole, room, (None, false), target, || trainer(&given))?,
        None => OnTwo::Copies(String::new()),
    };
    match two {
        OnTwo::Split { t, fits, why } => {
            println!("{path}: {why}");
            for (gpu, fit) in fits.iter().enumerate() {
                let layers = layers_on(&t, gpu);
                print!("\nGPU {gpu}, {layers}: {}", fit.plan_text(budget));
                println!("{}", on_cuda(fit.total_bytes(), fit.outside));
            }
        }
        OnTwo::Copies(why) => {
            let fit = whole.map_err(|e| format!("{at}: {e}"))?;
            println!("{path}: a copy of the step on each of {devices} GPUs");
            print!("{}", fit.plan_text(budget));
            let plan = print_run(&at, budget, &t, &fit)?.plan;
            let (total, outside) = (plan.total_bytes(), plan.outside);
            println!("{}{}", on_cuda(total, outside), sums_in_host(&fit, devices));
            if !why.is_empty() {
                println!("{why}");
            }
        }
    }
    Ok(())
}

/// What two GPUs run of a step, and why if not all of it fits on one.
pub enum OnTwo {
    /// A copy on each, with weights in host memory unless the text is empty.
    Copies(String),
    /// The first layers on one and the others on the second. `t` trains so.
    Split {
        t: Box<frugl_train::Trainer>,
        fits: Box<[Fit; 2]>,
        why: String,
    },
}

/// Chooses what two GPUs with a budget of `room` bytes each run of a step
/// whose copy for one GPU is planned as `whole`. If all of the copy is on the
/// GPU, that is what trains the most rows a second. If weights of it wait in
/// host memory, this takes what trains more, a copy on each or a split, as
/// long as 3/4 of the `memory` of the computer hold two copies. A run that
/// writes `text` takes copies, as a split writes none. `given` makes the
/// trainer of the program as it is, which a split trains. An error starts with
/// `at`, the place it is about.
pub fn on_two(
    at: &str,
    whole: &Result<Fit, FitError>,
    room: u64,
    (memory, text): (Option<u64>, bool),
    target: Target,
    given: impl FnOnce() -> Result<frugl_train::Trainer, String>,
) -> Result<OnTwo, String> {
    let copy = match whole {
        Ok(fit) if fit.hosted.is_none() => return Ok(OnTwo::Copies(String::new())),
        Ok(fit) => Some(fit),
        Err(FitError::TooBig { .. }) => None,
        Err(e) => return Err(format!("{at}: {e}")),
    };
    let mut t = Box::new(given()?);
    let split = noting_slow_plan(Some(room), || t.split_for(Some(room), target));
    let fits = match (split, whole) {
        (Ok(fits), _) => Box::new(fits),
        (Err(e), Err(one)) => {
            return Err(format!(
                "{at}: the step fits neither on one GPU nor on two\n{e}\non one GPU: {one}"
            ));
        }
        (Err(_), Ok(copy)) => {
            return Ok(OnTwo::Copies(format!("{COPIES}{}", held_twice(copy))));
        }
    };
    let mut why = SPLIT.to_string();
    if let Some(copy) = copy {
        let (held, faster) = (host_bytes(copy), rows_of_copies(copy, &fits));
        let fmt = frugl_plan::fmt_bytes;
        match memory {
            Some(m) if held > m / 4 * 3 => {
                why += &format!(
                    ". A copy on each with weights in host memory would take {} of the memory of \
                     the computer, more than 3/4 of its {}",
                    fmt(held),
                    fmt(m)
                );
            }
            _ if text => {
                return Ok(OnTwo::Copies(format!(
                    "{COPIES}, as a split over two writes no text{}",
                    held_twice(copy)
                )));
            }
            _ if faster >= 1.0 => {
                let mut why = format!(
                    "{COPIES}. That trains about {faster:.1} times as many rows a second as its \
                     layers split over two{}",
                    held_twice(copy)
                );
                if memory.is_none() {
                    why += &format!(
                        ". On a computer with less than {} `frugl train` splits the layers:\n{}",
                        fmt(held.div_ceil(3) * 4),
                        on_two_cards(&t, &fits)
                    );
                }
                return Ok(OnTwo::Copies(why));
            }
            _ => {
                why += &format!(
                    ". That trains about {:.1} times as many rows a second as a copy on each with \
                     weights in host memory",
                    1.0 / faster
                );
            }
        }
    }
    if t.allow.optimizer.is_some() {
        eprintln!(
            "note: a split over two GPUs keeps the optimizer state in f32, so `store int8 for \
             optimizer` is ignored"
        );
    }
    if t.split_rounds() {
        eprintln!("{ROUNDS}");
    }
    Ok(OnTwo::Split { t, fits, why })
}

const SPLIT: &str = "the step does not fit on one GPU, so its layers are split over two";
const COPIES: &str = "the step does not fit on one GPU with all its weights, so each GPU trains a \
                      copy of it with weights in host memory";

const ROUNDS: &str = "note: this split rounds some sums otherwise than one GPU does, so the last \
                      digits of the losses can differ from those of one GPU";

/// The bytes that two copies of `copy` hold in the memory of the computer:
/// all params and states of each and the sums that the GPUs exchange.
fn host_bytes(copy: &Fit) -> u64 {
    let l = &copy.plan.layout;
    2 * (l.persistent_bytes + l.host_bytes) + frugl_train::exchange_bytes(&copy.graph, 2)
}

/// Says how much host memory `devices` GPUs that each train `copy` add up
/// the sums of the gradients in, if they do.
pub fn sums_in_host(copy: &Fit, devices: usize) -> String {
    match frugl_train::exchange_bytes(&copy.graph, devices) {
        0 => String::new(),
        n => format!(
            ". The GPUs add up the sums of the gradients in {} of host memory",
            frugl_plan::fmt_bytes(n)
        ),
    }
}

fn held_twice(copy: &Fit) -> String {
    format!(
        ". The two copies take {} of the memory of the computer",
        frugl_plan::fmt_bytes(host_bytes(copy))
    )
}

/// The floating-point operations of a step that a Tesla T4 runs in a second.
/// It took 8 s for the 15 TFLOP of a LoRA step of Qwen3-30B-A3B. A model
/// without experts runs several times as fast, but its step computes so much
/// more for each byte of weights that the copies hardly count.
const T4_FLOPS: f64 = 2e12;

/// How many rows two GPUs that each train `copy` get through in the time in
/// which the two halves of a split, which run one after the other, get
/// through one.
fn rows_of_copies(copy: &Fit, split: &[Fit; 2]) -> f64 {
    let computes = |f: &Fit| f.flops as f64 / T4_FLOPS;
    let copies = copy.hosted.as_ref().map_or(0.0, |h| h.seconds());
    2.0 * (computes(&split[0]) + computes(&split[1])) / (computes(copy) + copies)
}

fn layers_on(t: &frugl_train::Trainer, gpu: usize) -> String {
    frugl_train::layers_on(gpu, t.split_at().unwrap_or(1), t.layers())
}

/// What each of two GPUs holds of the step of `t` that `fits` plans.
pub fn on_two_cards(t: &frugl_train::Trainer, fits: &[Fit; 2]) -> String {
    let each = fits.iter().enumerate().map(|(gpu, fit)| {
        let cuda = on_cuda(fit.total_bytes(), fit.outside);
        let more = fit.describe().map_or(String::new(), |d| format!("\n{d}"));
        format!("GPU {gpu}, {}: {cuda}{more}", layers_on(t, gpu))
    });
    each.collect::<Vec<_>>().join("\n")
}

/// Runs `plan`, which fits a step in `budget`. If the search is still
/// running after 2 seconds, this says so on stderr.
pub fn noting_slow_plan<T>(budget: Option<u64>, plan: impl FnOnce() -> T) -> T {
    let Some(b) = budget else {
        return plan();
    };
    let (done, wait) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|s| {
        s.spawn(move || {
            if let Err(RecvTimeoutError::Timeout) = wait.recv_timeout(Duration::from_secs(2)) {
                eprintln!(
                    "searching for a plan that fits {}...",
                    frugl_plan::fmt_bytes(b)
                );
            }
        });
        let r = plan();
        drop(done);
        r
    })
}

/// A training run that fits its budget.
pub struct Run {
    pub plan: RunPlan,
    /// The replies that GRPO draws at once.
    pub rows: Option<usize>,
    /// False if it writes no text so that it fits.
    pub text: bool,
    /// What it does to fit, besides what the step does.
    pub note: Option<String>,
}

impl Run {
    /// What takes the most memory of the run, if that is not the step.
    pub fn most(&self) -> Option<String> {
        let p = &self.plan;
        let work = [
            (p.eval_bytes, "evaluation".to_string()),
            (p.text_bytes, "writing text".to_string()),
            (
                p.rows_bytes,
                format!("sampling {} rows at once", self.rows.unwrap_or(0)),
            ),
        ];
        let most = work.into_iter().max_by_key(|w| w.0)?;
        (most.0 > p.step_bytes).then_some(most.1)
    }
}

/// How much memory a run of `t` takes whose step `fit` planned in `budget`:
/// that of the step, evaluation, text and the replies of GRPO. Every command
/// that runs or plans a run asks this. To fit, the run draws fewer replies
/// at once, which gives the same ones, and writes no text unless it was
/// `asked` to. An error starts with `at`.
pub fn fit_run(
    at: &str,
    budget: Option<u64>,
    t: &Trainer,
    fit: &frugl_plan::Fit,
    asked: bool,
) -> Result<Run, String> {
    let fmt = frugl_plan::fmt_bytes;
    let over = |p: &RunPlan| budget.filter(|&b| p.total_bytes() > b);
    let plan = |rows, text| {
        let p = t.plan_run(fit, rows, text);
        p.map_err(|e| format!("{at}: {e}"))
    };
    let (mut rows, mut text, mut note) = (None, true, None);
    let p = match &t.grpo {
        Some(_) => {
            let all = match t.one_row() {
                true => 1,
                false => t.accumulate * t.shape[0],
            };
            let found = crate::fit::rows(budget, all, |r| plan(Some(r), true))?;
            let (n, p) = found.unwrap_or_else(|one| (1, one));
            rows = Some(n);
            if n < all {
                note = Some(format!(
                    "note: sampling {all} rows at once does not fit in the budget. The run \
                     samples {n} at once, which gives the same replies, slower"
                ));
            }
            p
        }
        None => {
            let p = plan(None, true)?;
            match over(&p).filter(|_| !asked && p.text_bytes > p.step_bytes) {
                Some(b) => {
                    text = false;
                    note = Some(format!(
                        "note: writing text takes {}, over the budget of {}, so the run writes \
                         none. `frugl sample` writes text with the saved model",
                        fmt(p.total_bytes()),
                        fmt(b)
                    ));
                    plan(None, false)?
                }
                None => p,
            }
        }
    };
    let run = Run {
        plan: p,
        rows,
        text,
        note,
    };
    let Some(b) = over(&run.plan) else {
        return Ok(run);
    };
    let total = run.plan.total_bytes();
    let what = run.most().unwrap_or("the run".into());
    let then = match what.as_str() {
        "writing text" if t.grpo.is_none() => "Leave the text out with --sample 0".to_string(),
        _ => format!(
            "The smallest budget that fits is {} ({total} bytes)",
            fmt(total)
        ),
    };
    Err(format!(
        "{at}: the step fits, but {what} takes {}, over the budget of {}. {then}",
        fmt(total),
        fmt(b)
    ))
}

/// The place of the `budget` clause of program `m` at `path`, as
/// `path:line:column`, or `path` if it has none.
pub fn budget_place(path: &str, src: &str, m: &Module) -> String {
    m.budget_at.map_or(path.to_string(), |at| {
        let (line, col) = frugl_front::line_col(src, at.lo as usize);
        format!("{path}:{line}:{col}")
    })
}

/// Runs `fit`, which fits a training step in `budget`. An error starts with
/// `path`, the place it is about.
pub fn fit_step(
    path: &str,
    budget: Option<u64>,
    fit: impl FnOnce() -> Result<frugl_plan::Fit, frugl_plan::FitError>,
) -> Result<frugl_plan::Fit, String> {
    noting_slow_plan(budget, || fit().map_err(|e| format!("{path}: {e}")))
}

/// Checks a CUDA step of `need` bytes, all that its budget counts, against
/// the `free` bytes of GPU `gpu`, before it compiles. A step that takes more
/// than is free fails. A step that leaves less than
/// [`frugl_train::CUDA_RESERVED`] gives a note, since CUDA may need that
/// much. Both name the `--budget` in what is free that `fit` plans the step
/// in, with the options that `fit` says it needs, or the smallest plan. An
/// error starts with `path`.
pub fn check_free(
    path: &str,
    gpu: usize,
    free: u64,
    need: u64,
    fit: impl FnOnce(u64) -> Result<&'static str, frugl_plan::FitError>,
) -> Result<Option<String>, String> {
    let own = frugl_train::CUDA_RESERVED;
    if need + own <= free {
        return Ok(None);
    }
    let fmt = frugl_plan::fmt_bytes;
    // A budget in MiB that leaves CUDA its own memory.
    let mib = free.saturating_sub(own) >> 20;
    let then = match noting_slow_plan(Some(mib << 20), || fit(mib << 20)) {
        Ok(options) => format!(". With --budget {mib}MiB{options} it fits in what is free"),
        Err(e) => match &e {
            frugl_plan::FitError::TooBig { best, .. } => {
                let allow: String = e.allow_lines().iter().map(|l| format!("\n  {l}")).collect();
                format!(
                    ". The smallest plan takes {} and CUDA needs up to {} besides. Free \
                     memory on the GPU or make the model smaller{allow}",
                    fmt(best.total_bytes()),
                    fmt(own)
                )
            }
            _ => String::new(),
        },
    };
    let what = format!(
        "the step takes {} on the GPU besides what CUDA needs for itself, up to {}, and {} \
         is free on GPU {gpu}",
        fmt(need),
        fmt(own),
        fmt(free)
    );
    match need > free {
        true => Err(format!("{path}: {what}{then}")),
        false => Ok(Some(format!(
            "note: {what}, so it may run out of memory{then}"
        ))),
    }
}

/// What a CUDA step takes on the GPU in all: the `total` bytes that its
/// budget counts, with `outside` of them where its matmuls widen weights,
/// and what CUDA keeps for itself, which no budget counts.
pub fn on_cuda(total: u64, outside: u64) -> String {
    let own = frugl_train::CUDA_RESERVED;
    let parts = match outside {
        0 => String::new(),
        n => format!(
            "{} for matmuls outside the arena and ",
            frugl_plan::fmt_bytes(n)
        ),
    };
    format!(
        "on a CUDA GPU {} in all, with {parts}{} for CUDA itself",
        frugl_plan::fmt_bytes(total + own),
        frugl_plan::fmt_bytes(own)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_plan::{Allow, Planner};
    use std::borrow::Cow;

    /// GPT-2 124M at batch 16x64, whose plan shrinks by more than CUDA's
    /// own memory when it recomputes values.
    fn gpt2() -> Trainer {
        let src = include_str!("../../../examples/gpt2-124m/gpt2.frugl");
        let src = src.replacen("const B = 4; ", "const B = 16;", 1);
        assert!(src.contains("const B = 16;"));
        let m = frugl_front::compile(&src).unwrap();
        let text = include_str!("../../../examples/tiny/rhymes.txt");
        Trainer::from_texts(&m, &[text, text]).unwrap()
    }

    /// Weights wait in host memory on both GPUs while that trains more rows a
    /// second, or to write text, and the computer has room for two copies.
    /// Else two GPUs split the layers.
    #[test]
    fn two_gpus_wait_for_weights_or_split_the_layers() {
        let mut src = include_str!("../../../examples/tiny/tiny.frugl").to_string();
        for (from, to) in [
            ("  steps", "  freeze wte, wpe, *_w;\n  steps"),
            ("store int8 for optimizer", "store bf16 for params"),
        ] {
            assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
            src = src.replacen(from, to, 1);
        }
        let m = frugl_front::compile(&src).unwrap();
        let on_each = train::on_devices("a", &src, &m, 2, true).unwrap();
        let text = include_str!("../../../examples/tiny/rhymes.txt");
        let given = || frugl_train::Trainer::from_texts(&m, &[text, text]);
        let fit = |kib: u64| {
            let mut t = frugl_train::Trainer::from_texts(&on_each, &[text, text]).unwrap();
            t.fit_for(Some(kib << 10), Target::Cuda)
        };
        let waits = |kib: &u64| fit(*kib).is_ok_and(|f| f.hosted.is_some());
        let kib = (1..100).rev().map(|n| n * 8).find(waits).unwrap();
        let mut copy = fit(kib);
        let run = |copy: &Result<Fit, FitError>, memory, text| {
            let two = on_two("a", copy, kib << 10, (memory, text), Target::Cuda, given);
            match two.unwrap() {
                OnTwo::Copies(why) => (false, why),
                OnTwo::Split { fits, why, .. } => {
                    assert!(fits.iter().all(|f| f.hosted.is_none()));
                    (true, why)
                }
            }
        };
        // The memory in which the GPUs add up the sums of the gradients counts:
        // on each 4 bytes for every element that trains.
        let held = host_bytes(copy.as_ref().unwrap());
        let frozen = |n: &str| ["wte", "wpe"].contains(&n) || n.ends_with("_w");
        let trained = (m.graph.params.iter()).filter(|p| !frozen(&p.name));
        let trained = trained.map(|p| p.ty.elems() as u64);
        let sums = 2 * 4 * trained.sum::<u64>();
        let l = &copy.as_ref().unwrap().plan.layout;
        assert_eq!(held, 2 * (l.persistent_bytes + l.host_bytes) + sums);
        let room = held.div_ceil(3) * 4;
        let without = (held - sums).div_ceil(3) * 4;
        for (memory, text, splits, says) in [
            (Some(without), false, true, "more than 3/4 of its "),
            (None, false, false, "`frugl train` splits the layers"),
            (Some(room), false, false, "The two copies take "),
            (Some(room - 4), false, true, "more than 3/4 of its "),
            (Some(room - 4), true, true, "more than 3/4 of its "),
            (Some(room), true, false, "writes no text"),
        ] {
            let (split, why) = run(&copy, memory, text);
            assert_eq!(split, splits, "{memory:?}, {text}: {why}");
            assert!(why.contains(says), "{memory:?}, {text}: {why}");
        }
        // Copying for an hour takes longer than the two halves.
        let hosted = copy.as_mut().unwrap().hosted.as_mut().unwrap();
        hosted.copied = 12_000_000_000 * 3600;
        let (split, why) = run(&copy, None, false);
        assert!(split && why.contains(" as a copy on each"), "{why}");
        assert!(!run(&copy, None, true).0);
        // All of it on each GPU needs no choice.
        assert_eq!(run(&fit(1 << 20), Some(1), false), (false, String::new()));
    }

    /// With the free memory of the GPU in place of the driver's: a step
    /// that fits gives nothing, one that leaves CUDA too little a note,
    /// one that does not fit an error. Each names a budget that `frugl
    /// plan` accepts and that fits in what is free, or the smallest plan.
    /// All of them count the memory outside the arena once.
    #[test]
    fn a_step_is_checked_against_the_free_memory() {
        let t = gpt2();
        // Its matmuls take 48 MiB outside the arena here.
        let plan = |budget| {
            Planner::new(Cow::Borrowed(&t.step), Target::Cuda)
                .counting(|_| 48 << 20)
                .fit(budget, Allow::default())
        };
        let whole = plan(None).unwrap();
        let l = &whole.plan.layout;
        let need = l.persistent_bytes + l.transient_bytes + (48 << 20);
        assert_eq!(need, whole.total_bytes());
        let least = match plan(Some(1)) {
            Err(FitError::TooBig { best, .. }) => best.total_bytes(),
            r => panic!("{:?}", r.map(|f| f.total_bytes())),
        };
        let own = frugl_train::CUDA_RESERVED;
        assert!(least + own + (64 << 20) < need, "{least} {need}");
        let check = |free| check_free("p.frugl", 1, free, need, |b| plan(Some(b)).map(|_| ""));
        let fmt = frugl_plan::fmt_bytes;
        assert_eq!(check(need + own), Ok(None));
        // The budget it names fits with the room CUDA needs.
        let named = |text: &str| {
            let (_, mib) = text.split_once("--budget ").unwrap();
            let mib: u64 = mib.split_once("MiB").unwrap().0.parse().unwrap();
            let budget = Some(mib << 20);
            let fit = fit_step("p.frugl", budget, || plan(budget)).unwrap();
            (mib, fit.total_bytes())
        };

        let free = need + own - 1;
        let note = check(free).unwrap().unwrap();
        let says = format!("note: the step takes {} on the GPU besides", fmt(need));
        assert!(note.starts_with(&says), "{note}");
        assert!(note.contains(&format!("and {} is free on GPU 1", fmt(free))));
        assert!(
            note.contains("so it may run out of memory. With --budget "),
            "{note}"
        );
        let (mib, total) = named(&note);
        assert_eq!(mib, (free - own) >> 20);
        assert!(total < need);

        let free = least + own + (32 << 20);
        let e = check(free).unwrap_err();
        assert!(e.starts_with("p.frugl: the step takes "), "{e}");
        assert!(e.ends_with("MiB it fits in what is free"), "{e}");
        let (mib, total) = named(&e);
        assert_eq!(mib, (free - own) >> 20);
        assert!(total + own <= free);
        // A plan that has room for the step but not for text says so.
        let e = check_free("p.frugl", 1, free, need, |_| Ok(" --sample 0")).unwrap_err();
        assert!(e.ends_with("MiB --sample 0 it fits in what is free"), "{e}");

        // The run stops only when the step takes more than is free.
        assert!(check(need).unwrap().is_some());
        let e = check(least + own - 1).unwrap_err();
        let says = format!(
            "The smallest plan takes {} and CUDA needs up to",
            fmt(least)
        );
        assert!(e.contains(&says), "{e}");
        // The `allow` lines are those that `frugl plan` gives for the budget
        // that leaves CUDA its own memory.
        let budget = Some((least - 1) >> 20 << 20);
        let planned = fit_step("p.frugl", budget, || plan(budget)).unwrap_err();
        let allow = e.split_once("\n  ").map(|(_, lines)| lines).unwrap();
        assert!(
            allow.contains("with `allow store int8 for optimizer` it fits"),
            "{e}"
        );
        assert!(planned.contains(allow), "{e}\n{planned}");
    }
}
