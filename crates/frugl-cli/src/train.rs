//! `frugl train`: a training run, what it prints and what it says to do next.

use crate::datafile::shared_system;
use crate::dir_of;
use crate::help::unknown_option;
use crate::options::{
    Backend, Common, MATMUL_NEEDS_CUDA, check_output, num, parse_budget, parse_matmul, step_name,
};
use crate::plan::{
    OnTwo, budget_place, check_free, noting_slow_plan, on_cuda, on_two, on_two_cards,
};
use crate::program::{program_dir, warn};
use crate::{detach, file_error, first_lines, interrupt, score, seal, serve, shell_arg, status};
use frugl_codegen_c::GemmLib;
use frugl_front::Module;
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_train::{Device, Saves};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Prints a line of a training run. The run goes on if that fails, as when
/// the disk with its output is full for a while.
macro_rules! say {
    ($($text:tt)*) => {{
        use std::io::Write;
        interrupt::printed(writeln!(std::io::stdout(), $($text)*));
    }};
}

/// The minutes between two saves of a run, if --save-every does not say.
const SAVE_EVERY: f64 = 10.0;

pub fn train(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    let mut steps = m.train.as_ref().and_then(|t| t.steps);
    let (mut warmup, mut sample, mut every_eval, mut save) = (0, None, false, None);
    let (mut budget, mut log, mut matmul) = (None, None, None);
    let mut devices = 1;
    let mut save_every = None;
    let (mut f32, mut f64, mut detach) = (false, false, false);
    let (mut sealed, mut test) = (None, None);
    // Where each option starts, since a value can look like an option.
    let mut starts = Vec::new();
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        starts.push(args.len() - rest.len() - 1);
        if o.parse(a, &mut rest)? {
            continue;
        }
        match a.as_str() {
            "--steps" => match num("--steps", rest.next())? {
                0 => return Err("--steps must be a positive integer".into()),
                n => steps = Some(n),
            },
            "--warmup" => warmup = num("--warmup", rest.next())?,
            "--sample" => sample = Some(num("--sample", rest.next())? as usize),
            "--sample-every-eval" => every_eval = true,
            "--save" => save = Some(Path::new(rest.next().ok_or("--save needs a file")?)),
            "--save-every" => save_every = Some(minutes(rest.next())?),
            "--log" => log = Some(Path::new(rest.next().ok_or("--log needs a file")?)),
            "--budget" => budget = Some(parse_budget(rest.next())?),
            "--matmul" => matmul = Some(parse_matmul(rest.next())?),
            "--devices" => match num("--devices", rest.next())? {
                0 => return Err("--devices needs at least 1".into()),
                n => devices = n as usize,
            },
            "--f32" => (f32, f64) = (true, false),
            "--f64" => (f32, f64) = (false, true),
            "--detach" => detach = true,
            "--sealed" => {
                sealed = Some(Path::new(rest.next().ok_or("--sealed needs a rules file")?))
            }
            "--test" => test = Some(Path::new(rest.next().ok_or("--test needs a file")?)),
            _ => return Err(unknown_option("train", a)),
        }
    }
    if let Some(p) = save {
        // A run may save to the file that it resumes from.
        let index = o
            .load
            .filter(|l| l.extension().is_some_and(|e| e == "json"));
        let reads: Vec<&Path> = index.into_iter().chain(sealed).collect();
        check_output("--save", p, (path, m), &o, &reads)?;
    }
    if let Some(p) = log {
        let full = |p: &Path| std::path::absolute(p).ok();
        if save.is_some_and(|save| full(save) == full(p)) {
            return Err(
                "--log and --save name the same file, so name another one for --log".into(),
            );
        }
        let reads: Vec<&Path> = o.load.into_iter().chain(sealed).collect();
        check_output("--log", p, (path, m), &o, &reads)?;
    }
    if let Some(p) = save {
        // Before the status of an earlier run to that file goes away.
        frugl_train::check_save(p)?;
    }
    if detach && !status::begun() {
        let save = save.ok_or("--detach needs --save FILE, or the trained model is lost")?;
        return detach::start(save);
    }
    if let Some(p) = save {
        status::begin_once(p)?;
    } else if save_every.is_some() {
        return Err("--save-every needs --save FILE".into());
    }
    if o.backend.is_some_and(|b| b != Backend::Interp) && f64 {
        return Err(
            "the C, Metal and CUDA backends compute in f32, --f64 is for the interpreter".into(),
        );
    }
    o.pick_backend(f32 || f64);
    if matmul.is_some() && o.backend != Some(Backend::Cuda) {
        return Err(MATMUL_NEEDS_CUDA.into());
    }
    let scaled;
    let given = m;
    let mut m = match devices {
        1 => m,
        n => {
            if sealed.is_some() && o.backend == Some(Backend::Cuda) {
                return Err("a sealed run trains on one GPU, leave out --devices".into());
            }
            scaled = on_devices(path, src, m, n, o.backend == Some(Backend::Cuda))?;
            &scaled
        }
    };
    let steps = steps.ok_or("the train block has no `steps`, pass --steps N")?;
    // The checks of a sealed run come before any data is read.
    let seal = match sealed {
        Some(file) => {
            let rules = seal::Rules::read(file)?;
            let asked = seal::Asked {
                common: &o,
                steps,
                test,
                rules: file,
                writes: [save, log],
            };
            Some(seal::Seal::check(path, src, m, rules, &asked)?)
        }
        None if test.is_some() && m.train.iter().any(|t| !t.columns.is_empty()) => {
            return Err(
                "--test reads a text. For `columns` write the file as a second source of `data` \
                 and score on it with `eval`"
                    .into(),
            );
        }
        None if test.is_some() => {
            return Err(
                "--test needs --sealed RULES here. `frugl score` tests a saved model with --test \
                 FILE"
                    .into(),
            );
        }
        None => None,
    };
    let mut t = o.trainer(path, src, m, true)?;
    let compute = match &seal {
        Some(s) => Some(s.prepare(&mut t)?),
        None => None,
    };
    t.f16_matmuls = matmul == Some(true);
    t.devices = devices;
    t.check_devices(o.device())?;
    let no_text = t.check_logits().err();
    let asked_text =
        sample.is_some_and(|n| n > 0) || o.prompt.is_some() || (every_eval && sample.is_none());
    // A model trained on conversations answers messages, not prompts.
    let mut sample = match (sample, &no_text) {
        (Some(n), _) => n,
        (None, _) if !t.can_sample() || t.has_chats() => 0,
        (None, Some(e)) => {
            eprintln!("note: {e}");
            0
        }
        (None, None) => 100,
    };
    if sample == 0 && t.grpo.is_none() {
        t.write_no_text();
    }
    let at = match budget {
        Some(_) => path.to_string(),
        None => budget_place(path, src, m),
    };
    let asked = budget.is_some();
    let budget = budget.unwrap_or(m.train.as_ref().and_then(|t| t.budget));
    if let Some(train) = &m.train {
        for n in frugl_plan::Allow::of(&train.allow).1 {
            println!("{n}");
        }
        warn(path, src, m);
        if let Some(note) = train.unused_data() {
            eprintln!("note: {note}");
        }
    }
    // The budget holds for the program that runs: the Metal and CUDA
    // steps are scheduled for the GPU.
    let target = o.device().step_target(t.f16_matmuls);
    let cuda = o.device() == Device::Cuda;
    // Two GPUs choose what they run by what both have free too, if that is
    // less than the budget. The command that goes on then names it, so that
    // the run chooses the same again.
    let own = budget;
    let free = (cuda && devices == 2).then(free_on_two);
    let mut budget = match &free {
        Some(Ok((free, _))) => {
            let room = free.saturating_sub(frugl_train::CUDA_RESERVED);
            Some(own.map_or(room, |b| b.min(room)))
        }
        _ => own,
    };
    let mut limit = match (&free, budget) {
        (Some(Ok((free, gpu))), Some(b)) if budget != own => {
            let fmt = frugl_plan::fmt_bytes;
            Some(format!(
                "budget {}: {} is free on GPU {gpu} and CUDA needs up to {} of it for itself",
                fmt(b),
                fmt(*free),
                fmt(frugl_train::CUDA_RESERVED)
            ))
        }
        _ => None,
    };
    // The step as it is before the fit, to plan it for the memory a GPU
    // has free.
    let unfitted = cuda.then(|| t.step.clone());
    let mut whole = noting_slow_plan(budget, || t.fit_for(budget, target));
    let two = match budget {
        Some(room) if cuda && devices == 2 => {
            let given = || {
                let mut t = o.trainer(path, src, given, true)?;
                t.f16_matmuls = matmul == Some(true);
                Ok(t)
            };
            let may = (serve::memory_bytes(), asked_text);
            on_two(&at, &whole, room, may, target, given)
        }
        _ => Ok(OnTwo::Copies(String::new())),
    };
    let two = match (two, limit.take()) {
        (Err(e), Some(why)) => {
            // CUDA may need less for itself, so copies that fit in all that is
            // free run with a note, as one GPU does.
            whole = noting_slow_plan(own, || t.fit_for(own, target));
            match (&whole, &free) {
                (Ok(fit), Some(Ok((free, _)))) if fit.total_bytes() <= *free => {
                    budget = own;
                    OnTwo::Copies(String::new())
                }
                _ => {
                    return Err(format!(
                        "{e}\n{why}. Free memory on the GPU or make the model smaller"
                    ));
                }
            }
        }
        (two, why) => {
            limit = why;
            two?
        }
    };
    if let Some(limit) = &limit {
        println!("{limit}");
    }
    let fit = if let OnTwo::Split {
        t: split,
        fits,
        why,
    } = two
    {
        if asked_text {
            return Err(format!(
                "{at}: the step does not fit on one GPU, so it is split over two, which write no \
                 text. Leave the text out with --sample 0"
            ));
        }
        if sample > 0 {
            eprintln!(
                "note: a split over two GPUs writes no text at the end of the run. Write it with \
                 `frugl sample` from the saved model"
            );
        }
        (m, t, sample) = (given, *split, 0);
        println!("{why}\n{}", on_two_cards(&t, &fits));
        if let Some(Err(e)) = &free {
            eprintln!("note: {e}, so frugl cannot check that the step fits");
        }
        let [_, last] = *fits;
        last
    } else {
        let fit = whole.map_err(|e| format!("{at}: {e}"))?;
        if let OnTwo::Copies(why) = two
            && !why.is_empty()
        {
            println!("{why}");
        }
        let mut total = fit.total_bytes();
        if let Some(b) = budget {
            let text = t.text_bytes(&fit, o.device().target());
            let text = text.map_err(|e| format!("{path}: {e}"))?;
            let text = text.map(|n| n + fit.outside);
            if let Some(n) = text
                && n > b
            {
                return Err(format!(
                    "{at}: the step fits, but writing text takes {}, over the \
                     budget of {}. Leave the text out with --sample 0",
                    frugl_plan::fmt_bytes(n),
                    frugl_plan::fmt_bytes(b)
                ));
            }
            let of_it = match fit.outside {
                0 => String::new(),
                n => format!(", {} of it outside the arena", frugl_plan::fmt_bytes(n)),
            };
            let step = frugl_plan::fmt_bytes(total);
            let for_text = match text {
                Some(n) if n > total => {
                    total = n;
                    format!(". Writing text takes that, the step {step}")
                }
                _ => String::new(),
            };
            println!(
                "budget {}: planned {}{of_it}{for_text}",
                frugl_plan::fmt_bytes(b),
                frugl_plan::fmt_bytes(total)
            );
        }
        if cuda {
            let each = match devices {
                1 => String::new(),
                n => format!("each of {n} GPUs: "),
            };
            println!("{each}{}", on_cuda(total, fit.outside));
            // The GPU with the least free memory counts.
            let free = (0..devices).map(|gpu| match frugl_train::cuda_memory(gpu as i32) {
                Ok((free, _)) => Ok((free, gpu)),
                Err(e) => Err(format!("GPU {gpu}: {e}")),
            });
            match free.collect::<Result<Vec<_>, String>>() {
                Ok(free) => {
                    let (free, gpu) = free.into_iter().min().expect("a run has a GPU");
                    let step = unfitted.as_ref().expect("a CUDA run keeps its step");
                    let plan = |b| {
                        let fit = t.plan_for(step, Some(b), target)?;
                        let text = t.text_bytes(&fit, o.device().target());
                        // Writing text may take more than the step.
                        Ok(match text.map_err(frugl_plan::FitError::Schedule)? {
                            Some(n) if n + fit.outside > b => " --sample 0",
                            _ => "",
                        })
                    };
                    if let Some(note) = check_free(&at, gpu, free, total, plan)? {
                        eprintln!("{note}");
                    }
                }
                Err(e) => eprintln!("note: {e}, so frugl cannot check that the step fits"),
            }
        } else if budget.is_none()
            && !asked
            && let Some(note) = serve::memory_bytes().and_then(|m| too_large(fit.total_bytes(), m))
        {
            eprintln!("{note}");
        }
        if let Some(d) = fit.describe() {
            println!("{d}");
        }
        fit
    };
    // The steps for short rows do not run on two cards. The batches stay
    // those of one card. Else they are those of one long run, as BLAS and a
    // GPU round each length differently.
    let done = o.load.and_then(frugl_train::saved_step).unwrap_or(0);
    let short = if t.split_at().is_some() {
        0
    } else {
        done + steps
    };
    let lengths = t.add_short_steps(m, &fit, short)?;
    if let [short @ .., t] = &lengths[..]
        && !short.is_empty()
    {
        let short: Vec<String> = short.iter().map(|s| s.to_string()).collect();
        println!(
            "a batch takes rows of about the same length and is padded to {} or {t} tokens",
            short.join(", ")
        );
    }
    let s = o.sampling(&t, sample);
    if sample > 0 || o.prompt.is_some() {
        t.check_sampling(&s)?;
    }
    // A file that ends in .safetensors holds only what trained. This says
    // what that is, or why it cannot, before the run.
    let file = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
    let file = file.filter(|_| o.load.is_none());
    let small = save.filter(|p| p.extension().is_some_and(|e| e == "safetensors"));
    let mut resume = o.load.map(|p| t.open_checkpoint(p)).transpose()?;
    let what = |from: Option<&mut frugl_train::Params>| match (small, save, from) {
        (Some(p), _, from) => t.learned(p, from).map(Saves::Learned),
        (None, Some(p), Some(from)) => Ok(t.base(p, from)?.map_or(Saves::All, Saves::On)),
        _ => Ok(Saves::All),
    };
    let mut saves = match file {
        None => what(resume.as_mut().map(|r| &mut r.params))?,
        Some(_) => Saves::All,
    };
    // Open the log before the long part, so that a bad path fails first.
    let log = log
        .map(|p| std::fs::File::create(p).map_err(|e| file_error(p, &e)))
        .transpose()?;
    let ends = starts.iter().skip(1).copied().chain([args.len()]);
    let options: Vec<&[String]> = starts.iter().zip(ends).map(|(a, b)| &args[*a..b]).collect();
    let report = Report {
        warmup,
        log,
        last_val: std::cell::Cell::new(None),
    };
    // The compiled step takes seconds, so the weights are read meanwhile.
    let native = o.backend != Some(Backend::Interp);
    std::thread::scope(|scope| {
        let built = native.then(|| {
            let start = Instant::now();
            let job = scope.spawn(|| o.build_for(&t));
            Built { job, start }
        });
        let from = match file {
            Some(file) => {
                let file = program_dir(path).join(file);
                let mut params = t.open_from(&file)?;
                saves = what(Some(&mut params))?;
                println!("starting from {}", file.display());
                if let Some(line) = missing_line(&t, &params) {
                    println!("{line}");
                }
                if let Some(note) = unlearned_end(&t, o.tokenizer, &mut params)? {
                    eprintln!("note: {note}");
                }
                Some(params)
            }
            _ => None,
        };
        let engine = if native {
            Engine::Native(&o)
        } else if f32 {
            Engine::F32
        } else {
            Engine::F64
        };
        // A fine-tune shows the held-out loss of the model it starts from.
        let run = frugl_train::RunOptions {
            steps,
            seed: o.seed,
            eval_first: from.is_some(),
            sample: (every_eval && sample > 0).then_some(&s),
            ..Default::default()
        };
        let again = match save {
            Some(load) => saved_next(path, &t, m, load, &o, no_text.is_none()),
            None => unsaved_next(path, args),
        };
        let program = path;
        let save = save.map(|path| Save {
            path,
            // A sealed run is one run from its start to its end.
            on: (!matches!(saves, Saves::Learned(_)) && sealed.is_none())
                .then(|| go_on(program, &options, path, limit.and(budget))),
            saves,
            every: Duration::from_secs_f64(save_every.unwrap_or(SAVE_EVERY) * 60.0),
            older: Cell::new(
                path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
                    && !o.load.is_some_and(|l| frugl_train::same_file(l, path)),
            ),
        });
        if let Some(s) = save.as_ref().filter(|s| !s.older.get()) {
            status::goes_on(s.on.as_deref());
        }
        let done = resume.as_ref().map_or(0, |r| r.step);
        // `--detach` shows the notes printed until `checked`.
        let past = past_end(m, done, done + steps);
        if let Some(note) = &past {
            say!("{note}");
        }
        status::checked(done, done + steps);
        let on = train_with(&t, &engine, built, run, from, resume, &report, &s, save)?;
        let first = past.or(on.map(|on| format!("go on: {on}")));
        let again = first.map_or(again.clone(), |first| format!("{first}\n{again}"));
        status::done(Some(&again));
        say!("{again}");
        if let (Some(seal), Some(c)) = (&seal, &compute) {
            // A run that ended early has no score.
            let val = match report.last_val.get() {
                Some((k, v)) if k == steps => v,
                _ => {
                    return Err(
                        "the sealed run ended before its last step, so it has no result".into(),
                    );
                }
            };
            // The backends and the precisions round differently.
            let backend = match o.backend {
                Some(Backend::Interp) | None if f32 => "interp-f32".to_string(),
                Some(Backend::Interp) | None => "interp-f64".to_string(),
                Some(b) => format!("{b:?}").to_lowercase(),
            } + &seal::rounding(args);
            say!("{}", seal.result(src, c, &backend, val)?);
        }
        Ok(())
    })
}

/// The value of --save-every.
fn minutes(v: Option<&String>) -> Result<f64, String> {
    v.and_then(|v| v.parse().ok())
        .filter(|m| *m > 0.0 && *m <= 1e6)
        .ok_or_else(|| "--save-every needs a number of minutes, such as 5 or 0.5".into())
}

/// The command that goes on with a run of program `path` with `options`, each
/// with its values, from the checkpoint `save`, without the number of steps
/// that are left. The log of the run stays, so the new one goes to another
/// file. `free` is the budget of a run on two GPUs that is what they have free,
/// and the command names it.
fn go_on(path: &str, options: &[&[String]], save: &Path, free: Option<u64>) -> String {
    let mut command = format!("frugl train {}", shell_arg(path));
    for o in options {
        match (o[0].as_str(), o.get(1)) {
            ("--steps" | "--load", _) => {}
            ("--budget", _) if free.is_some() => {}
            ("--log", Some(log)) => {
                let log = Path::new(log);
                let ext = log.extension().unwrap_or_default().to_string_lossy();
                let new = unused(log, &ext).display().to_string();
                command += &format!(" --log {}", shell_arg(&new));
            }
            _ => o
                .iter()
                .for_each(|a| command += &format!(" {}", shell_arg(a))),
        }
    }
    if let Some(bytes) = free {
        command += &format!(" --budget {bytes}");
    }
    format!(
        "{command} --load {}",
        shell_arg(&save.display().to_string())
    )
}

/// A note if a step of `planned` bytes takes more than the 3/4 of the
/// computer's `memory` that `frugl fit` plans for. Without a budget nothing
/// else says so before the computer slows down or stops the run.
fn too_large(planned: u64, memory: u64) -> Option<String> {
    let room = memory / 4 * 3;
    (planned > room).then(|| {
        format!(
            "note: the step is planned to take {} and this computer has {}. With --budget {}MiB \
             frugl makes it fit or says what would",
            frugl_plan::fmt_bytes(planned),
            frugl_plan::fmt_bytes(memory),
            room >> 20
        )
    })
}

/// What to do with the model that a run of program `path` with the options
/// `o` saved to `load`. `text` tells whether the model can write text.
fn saved_next(
    path: &str,
    t: &frugl_train::Trainer,
    m: &Module,
    load: &Path,
    o: &Common,
    text: bool,
) -> String {
    let command = |cmd| saved_command(cmd, path, load, o);
    let export = || {
        format!(
            "{} -o {}",
            command("export"),
            shell_arg(&unused(load, "safetensors").display().to_string())
        )
    };
    let next = match &t.sources[0].1 {
        _ if !text => format!("use it in other programs: {}", export()),
        frugl_train::Source::Chats(c) => {
            let system = system_option(c.conversations.iter().map(|c| &c.messages[..]));
            format!("talk to it: {}{system}", command("chat"))
        }
        frugl_train::Source::Prompts(p) => {
            let system = system_option(p.prompts.iter().map(|p| &p.messages[..]));
            format!("talk to it: {}{system}", command("chat"))
        }
        frugl_train::Source::Lines(_) => format!("talk to it: {}", command("chat")),
        frugl_train::Source::Columns(_) => format!("use it in other programs: {}", export()),
        // Another seed gives another text.
        frugl_train::Source::Tokens(_) if t.can_sample() => {
            format!("more text: {} --seed 7", command("sample"))
        }
        frugl_train::Source::Tokens(_) => format!(
            "frugl sample writes text with it and --tokenizer FILE. For other programs: {}",
            export()
        ),
    };
    // The score of answers and replies needs the model to write them.
    let written = !matches!(
        t.sources[0].1,
        frugl_train::Source::Tokens(_) | frugl_train::Source::Columns(_)
    );
    match score::can_score(t, m) && (text || !written) {
        true => format!("score it: {}\n{next}", command("score")),
        false => next,
    }
}

/// The error `e` that ended a run after step `step`, which is in `file`, with
/// the command `on` that goes on from there.
fn ended(e: &str, step: u64, file: &Path, on: Option<String>) -> String {
    let on = on.map_or(String::new(), |on| format!(". {}{on}", status::GO_ON));
    format!("{e}\nStep {step} is saved in {}{on}", file.display())
}

/// How to repeat a run of program `path` with the options `args` that saved
/// nothing, so that there is a model.
fn unsaved_next(path: &str, args: &[String]) -> String {
    let args: Vec<String> = args.iter().map(|a| shell_arg(a)).collect();
    let save = unused(Path::new(path), "ck").display().to_string();
    format!(
        "This run did not save the model. To have one to use train with --save: {} --save {}",
        [&["frugl train".to_string(), shell_arg(path)], &args[..]]
            .concat()
            .join(" "),
        shell_arg(&save)
    )
}

/// What to know of a run from step `done` to step `last` if the optimizer of
/// `m` moves no param after the program's last step, as one whose rate falls
/// to 0 there. Such a run learns nothing more and looks as if it did.
fn past_end(m: &Module, done: u64, last: u64) -> Option<String> {
    let steps = m.train.as_ref()?.steps.filter(|&n| last > n)?;
    let step = m.step.as_ref().filter(|s| s.at.is_empty())?;
    // One param of 1 with a gradient of 1.
    let g = &step.graph;
    let one = |ty: &frugl_ir::TensorType| Tensor::full(ty.shape.clone(), 1.0);
    let mut env = Env::<f64>::new(g, 0);
    env.inputs = g.inputs.iter().map(|p| Some(one(&p.ty))).collect();
    let mut moves = |at: u64| {
        env.params = g.params.iter().map(|p| Some(one(&p.ty))).collect();
        env.scalars = (g.scalars.iter().enumerate())
            .map(|(i, s)| match i {
                0 => Some(at as f64),
                _ => (step.values.iter()).find(|v| v.0 == s.name).map(|v| v.1),
            })
            .collect();
        eval_graph(g, &mut env).is_err() || env.params.iter().flatten().any(|p| p.data != [1.0])
    };
    // A rate such as a cosine can come back up, so this looks at up to 1000
    // steps and not only at the last one.
    let first = steps.max(done) + 1;
    let mut tried = (first..=last).step_by(((last - first) / 1000 + 1) as usize);
    let moved = moves(last) || tried.any(&mut moves);
    (!moved).then(|| {
        format!(
            "note: after step {steps} the optimizer of this program changes nothing, as it is made \
             for {steps} steps. To train longer raise {steps} in the program and start again \
             without --load"
        )
    })
}

/// `path` with the extension `ext`, or with a number before it if there is
/// such a file or that is `path` itself, which a run may not have written yet.
pub fn unused(path: &Path, ext: &str) -> PathBuf {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let dot = if ext.is_empty() { "" } else { "." };
    let numbered = (2..).map(|n| path.with_file_name(format!("{stem}-{n}{dot}{ext}")));
    std::iter::once(path.with_extension(ext))
        .chain(numbered)
        // A run that did not save yet has the name of its status.
        .find(|p| p != path && !p.exists() && !status::status_file(p).exists())
        .expect("a free name")
}

/// The option with the system message that all of `chats` have. A model that
/// learned with one answers best with the same.
pub fn system_option<'a>(chats: impl Iterator<Item = &'a [frugl_train::Message]>) -> String {
    match shared_system(chats) {
        Some(s) => format!(" --system {}", shell_arg(&s)),
        None => String::new(),
    }
}

/// The `frugl {cmd}` command for the model that a run of program `path` with
/// the options `o` saved to `load`.
pub fn saved_command(cmd: &str, path: &str, load: &Path, o: &Common) -> String {
    let mut command = format!("frugl {cmd} {}", shell_arg(path));
    // A model of conversations needs no data to answer.
    let instruct = cmd == "chat" && o.tokenizer.is_some();
    let files = [
        ("--load", Some(load)),
        ("--data", o.data.filter(|_| !instruct)),
        ("--tokenizer", o.tokenizer),
    ];
    for (name, file) in files {
        if let Some(file) = file {
            command += &format!(" {name} {}", shell_arg(&file.display().to_string()));
        }
    }
    command
}

/// What a run reports besides the losses it prints.
struct Report {
    /// The steps before those whose time it prints on its own.
    warmup: u64,
    /// The file of `--log`, which gets a JSON line for each step.
    log: Option<std::fs::File>,
    /// The last step that was evaluated and its held-out loss.
    last_val: std::cell::Cell<Option<(u64, f64)>>,
}

impl Report {
    /// Writes the line of a step that ended after `time`. A log that
    /// cannot be written does not end the run.
    fn log(&self, l: &frugl_train::Log, time: Duration) {
        use std::io::Write;
        if let Some(v) = l.val {
            self.last_val.set(Some((l.step, v)));
        }
        let Some(mut file) = self.log.as_ref() else {
            return;
        };
        // JSON has no NaN or infinity.
        let num = |v: Option<f64>| match v.filter(|v| v.is_finite()) {
            Some(v) => v.to_string(),
            None => "null".into(),
        };
        let line = format!(
            "{{\"step\":{},\"loss\":{},\"val\":{},\"seconds\":{:.3}}}\n",
            l.step,
            num(Some(l.loss)),
            num(l.val),
            time.as_secs_f64()
        );
        if let Err(e) = file.write_all(line.as_bytes()) {
            interrupt::tell(&format!("note: --log: {}", frugl_train::io_message(&e)));
        }
    }
}

/// Where a run saves the trained model, what of it and how often on its way.
struct Save<'a> {
    path: &'a Path,
    saves: Saves,
    every: Duration,
    /// The command of [`go_on`], if a run can go on from the file.
    on: Option<String>,
    /// Whether the file has the model of a run that this one does not go on
    /// from. The last step of this run replaces it and nothing before that.
    older: Cell<bool>,
}

impl Save<'_> {
    /// Gives the model of another run a name of its own before this run,
    /// which is not at its end, saves to the file.
    fn put_aside(&self) -> Result<(), String> {
        if !self.older.get() {
            return Ok(());
        }
        if self.path.exists() {
            self.rename()?;
        }
        self.older.set(false);
        Ok(())
    }

    /// Gives the model in the file another name and says so. If the path is
    /// a symbolic link, that is the file it names, which the run writes to.
    fn rename(&self) -> Result<(), String> {
        let file = frugl_train::followed(self.path).unwrap_or_else(|_| self.path.to_path_buf());
        let ext = file.extension().unwrap_or_default().to_string_lossy();
        let new = unused(&file, &ext);
        // With a hard link the file is there all the time. Some disks have none.
        std::fs::hard_link(&file, &new)
            .or_else(|_| std::fs::rename(&file, &new))
            .map_err(|e| {
                format!(
                    "{}: the model that is there cannot get another name: {}",
                    self.path.display(),
                    frugl_train::io_message(&e)
                )
            })?;
        // The scale of a LoRA adapter is in a file next to it.
        let name = new.file_stem().unwrap_or_default().to_string_lossy();
        if let Some(number) = name.strip_prefix("adapter_model") {
            let config = |of: &Path, n| of.with_file_name(format!("adapter_config{n}.json"));
            let _ = std::fs::copy(config(self.path, ""), config(&new, number));
        }
        interrupt::tell(&format!(
            "note: the model that was in {} is now in {}",
            self.path.display(),
            new.display()
        ));
        Ok(())
    }

    /// Makes the folder of the file again if somebody moved it.
    fn make_folder(&self) {
        let file = frugl_train::followed(self.path).unwrap_or_else(|_| self.path.to_path_buf());
        let _ = std::fs::create_dir_all(dir_of(&file));
    }

    /// Saves the model of a run that ended, `early` or not, with `write`. This
    /// is the only copy of its last steps, so if that fails it waits until the
    /// file can be written or somebody gives it up. `failed` is why the run
    /// ended, if it had to.
    fn at_end(
        &self,
        early: bool,
        failed: Option<&str>,
        mut write: impl FnMut() -> Result<(), String>,
    ) -> Result<(), String> {
        let mut told = false;
        let why = failed.map_or(String::new(), |f| format!("{f}\n"));
        loop {
            self.make_folder();
            let ready = if early { self.put_aside() } else { Ok(()) };
            let Err(e) = ready.and_then(|()| write()) else {
                return Ok(());
            };
            // Another error than one of the file does not go away and a pipe
            // that nobody reads stays so.
            let device = self.path.metadata().is_ok_and(|m| !m.is_file());
            let file = e.starts_with(&self.path.display().to_string());
            if device || !file || interrupt::unseen() {
                return Err(match failed {
                    Some(_) => format!("{why}The steps before are lost: {e}"),
                    None => e,
                });
            }
            if !std::mem::replace(&mut told, true) {
                // First, since the text says that `kill` works.
                interrupt::end_on_kill();
                let kill = match cfg!(unix) {
                    true => format!(" or `kill {}`", std::process::id()),
                    false => String::new(),
                };
                interrupt::tell(&format!(
                    "{why}warning: {e}. The trained model is only in memory now. frugl tries to save \
                     it every 10 seconds, so make room on the disk or make the folder writable. \
                     Ctrl-C twice{kill} gives it up"
                ));
            }
            // A first Ctrl-C while it waits makes the process ignore `kill` again.
            for _ in 0..10 {
                interrupt::end_on_kill();
                std::thread::sleep(Duration::from_secs(1));
            }
        }
    }

    /// The file has the model after step `step` of `last`. Returns the command
    /// that goes on from there if the run ends there and that is not its end.
    fn saved(&self, step: u64, last: u64) -> Option<String> {
        status::saved(self.on.as_deref());
        interrupt::release();
        self.rest(step, last)
    }

    /// The command for the steps after `step` up to `last`, if some are left.
    fn rest(&self, step: u64, last: u64) -> Option<String> {
        let on = self.on.as_ref().filter(|_| step < last)?;
        Some(format!("{on} --steps {}", last - step))
    }
}

/// A step that another thread compiles, and when it started.
struct Built<'scope> {
    job: std::thread::ScopedJoinHandle<'scope, Result<frugl_train::Compiled, String>>,
    start: Instant,
}

enum Engine<'a> {
    F32,
    F64,
    /// The C, Metal or CUDA backend.
    Native(&'a Common<'a>),
}

/// Trains, from the params `from` or the checkpoint `resume` if one is given,
/// and prints the losses, writes the trained model to `save` if it is given,
/// then prints the time and a sample of `s.tokens` tokens. The file comes
/// first so that a failed sample does not lose the run. Returns the command
/// that goes on with a run that ended early.
#[allow(clippy::too_many_arguments)]
fn train_with(
    t: &frugl_train::Trainer,
    engine: &Engine<'_>,
    built: Option<Built<'_>>,
    mut o: frugl_train::RunOptions,
    from: Option<frugl_train::Params>,
    resume: Option<frugl_train::Resume>,
    report: &Report,
    s: &frugl_train::Sampling,
    save: Option<Save>,
) -> Result<Option<String>, String> {
    let elems: u128 = t.fwd.params.iter().map(|p| p.ty.elems() as u128).sum();
    let [b, bt] = t.shape;
    let batches = match (t.accumulate, t.devices) {
        (1, _) => String::new(),
        (n, 1) => format!(", {n} batches for each step"),
        (n, d) => format!(", {n} batches for each step on {d} GPUs"),
    };
    let data = match (&t.sources[0].1, &t.vocab) {
        (frugl_train::Source::Chats(c), _) if c.paired => {
            let (n, k) = c.rows.counts();
            format!(
                "{} preference pairs, {n} tokens with {k} in replies",
                c.rows.len() / 2
            )
        }
        (frugl_train::Source::Chats(c), _) => {
            let (n, k) = c.rows.counts();
            format!(
                "{} conversations, {n} tokens with {k} in replies",
                c.rows.len()
            )
        }
        (frugl_train::Source::Lines(rows), _) => {
            let (n, k) = rows.counts();
            format!("{} lines, {n} characters with {k} in answers", rows.len())
        }
        (frugl_train::Source::Tokens(k), Some(v)) => format!(
            "{} characters in the vocabulary, {} training tokens",
            v.len(),
            k.len()
        ),
        (frugl_train::Source::Tokens(k), None) => {
            format!("token files, {} training tokens", k.len())
        }
        (frugl_train::Source::Prompts(p), _) => {
            format!("{} prompts, {b} replies to each", p.prompts.len())
        }
        (frugl_train::Source::Columns(c), _) => format!("{} training rows", c.len()),
    };
    let columns = matches!(t.sources[0].1, frugl_train::Source::Columns(_));
    let (batch, read) = match columns {
        true => (format!("{b} rows"), "rows"),
        false => (format!("{b}x{bt}"), "tokens"),
    };
    say!("{elems} params, {data}, batch {batch}{batches}");
    let mut longest = 0;
    for (_, s) in &t.sources {
        let frugl_train::Source::Chats(c) = s else {
            continue;
        };
        let (all, what) = match c.paired {
            true => (c.conversations.len() / 2, "preference pairs"),
            false => (c.conversations.len(), "conversations"),
        };
        if !c.cut.is_empty() {
            longest = longest.max(c.longest);
            say!(
                "{}: {} of {all} {what} are longer than T + 1 = {} tokens and are cut there (lines {})",
                c.file,
                c.cut.len(),
                bt + 1,
                first_lines(&c.cut)
            );
        }
        if !c.dropped.is_empty() {
            say!(
                "{}: {} of {all} {what} have no reply in their first {} tokens and are left out (lines {})",
                c.file,
                c.dropped.len(),
                bt + 1,
                first_lines(&c.dropped)
            );
        }
    }
    if longest > 0 {
        say!(
            "The longest conversation has {longest} tokens. Set T to {} in the program to read \
             every one whole. frugl plan says whether that fits in memory",
            (longest - 1).next_multiple_of(64)
        );
    }
    let done = resume.as_ref().map_or(0, |r| r.step);
    if done > 0 {
        say!("resuming after step {done}");
    }
    let compiled = match engine {
        Engine::Native(o) => {
            let (c, start) = match built {
                Some(Built { job, start }) => {
                    let c = job.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                    (c?, start)
                }
                None => (o.build_for(t)?, Instant::now()),
            };
            let how = if c.cached { "loaded" } else { "compiled" };
            // A GPU step's GEMMs run on the GPU. On Metal, `--gemm` or
            // `--portable-gemm` picks the kernel.
            let gemm = match c.device {
                Device::Cuda if t.f16_matmuls => "cuBLAS in f16".into(),
                Device::Cuda => "cuBLAS".to_string(),
                Device::Metal if c.gemm == GemmLib::Portable => "Metal reference".into(),
                Device::Metal if o.gemm == Some(frugl_train::GemmKernel::Mps) => "Metal MPS".into(),
                Device::Metal => "Metal tiled".into(),
                _ => c.gemm.describe(),
            };
            // Evaluation and sampling run in the step's arena and may need
            // more memory than the step.
            let mut arena = frugl_plan::fmt_bytes(c.step_arena_bytes as u64);
            let all = c.arena_bytes - c.host_bytes;
            if all > c.step_arena_bytes {
                arena += &format!(", {} with evaluation", frugl_plan::fmt_bytes(all as u64));
            }
            say!(
                "{} step {how} in {:.2} s, arena {arena}, GEMM: {gemm}",
                step_name(c.device),
                start.elapsed().as_secs_f64(),
            );
            let cpu_gemm = c.device != Device::Cuda;
            if cpu_gemm && c.gemm == GemmLib::Portable && !o.portable && !cfg!(target_os = "macos")
            {
                let asked = std::env::var(frugl_codegen_c::BLAS_VAR).unwrap_or_default();
                if asked.is_empty() || asked == "auto" {
                    say!(
                        "no OpenBLAS found, so large models train slower. Install it to \
                         speed them up (libopenblas-dev on Debian and Ubuntu)"
                    );
                }
            }
            Some(c)
        }
        _ => None,
    };
    // The compiled step takes the params from their file a piece at a time.
    // The interpreter takes them from memory.
    let (from, resume) = match engine {
        Engine::Native(_) => (from, resume),
        _ => {
            o.from = from.map(|p| p.read()).transpose()?;
            o.resume = resume.map(|r| r.read()).transpose()?;
            (None, None)
        }
    };
    say!(
        "step  loss{}",
        if t.grpo.is_some() { "     reward" } else { "" }
    );
    let last = done + o.steps;
    let every = o.steps.div_ceil(20);
    // A run that saves what it learned can end early and keep it.
    o.stop = save.is_some().then(interrupt::catch);
    // The step that the run saved last on its way.
    let kept = Cell::new(None);
    let failing = Cell::new(false);
    let told = |step: u64, saved: Result<(), String>| {
        let Some(s) = &save else { return };
        match saved {
            Ok(()) => {
                status::saved(s.on.as_deref());
                failing.set(false);
                if kept.replace(Some(step)).is_none() {
                    let file = s.path.display();
                    say!("saved step {step} to {file} and saves again as it goes on");
                }
            }
            // Once until a save works, since a disk can stay full.
            Err(e) if !failing.replace(true) => interrupt::tell(&format!(
                "warning: {e}. Step {step} is not saved. The run goes on and tries again later"
            )),
            Err(_) => {}
        }
    };
    let before = || {
        let Some(s) = &save else { return Ok(()) };
        s.make_folder();
        s.put_aside()
    };
    // A pipe or a device takes one model.
    let keep = (save.as_ref())
        .filter(|s| s.path.metadata().map_or(true, |m| m.is_file()))
        .map(|s| frugl_train::Keep {
            path: s.path,
            saves: &s.saves,
            every: s.every,
            before: &before,
            told: &told,
        });
    let o = frugl_train::RunOptions { keep, ..o };
    // After an error that ends the run.
    let failed = |e: String| match (&save, kept.get()) {
        (Some(s), Some(k)) => ended(&e, k, s.path, s.rest(k, last)),
        _ => e,
    };
    let wall = Instant::now();
    // The tokens that each step read.
    let tokens = RefCell::new(Vec::new());
    // The reward each tied group of a GRPO step agreed on, a step a row.
    let ties = RefCell::new(Vec::new());
    // The step and mean reward of each evaluation of a GRPO run, in order.
    let vals = RefCell::new(Vec::new());
    // The lowest and the highest reward of any reply of the run.
    let range = RefCell::new((f64::INFINITY, f64::NEG_INFINITY));
    let log = |l: &frugl_train::Log| {
        report.log(l, wall.elapsed());
        status::step(l.step, l.loss);
        if l.step > 0 {
            tokens.borrow_mut().push(l.tokens);
        }
        if let Some(g) = &l.grpo {
            ties.borrow_mut().push(g.tied.clone());
            let mut r = range.borrow_mut();
            *r = (r.0.min(g.range.0), r.1.max(g.range.1));
        }
        if let (Some(v), Some(_)) = (l.val, &t.grpo) {
            vals.borrow_mut().push((l.step, v));
        }
        let k = l.step - done;
        let val = match &t.grpo {
            Some(_) => l.val.map(|v| format!("  val reward {v:.4}")),
            None => l.val.map(|v| format!("  val {v:.4}")),
        };
        let val = val.unwrap_or_default();
        if l.step == 0 {
            say!("{:4}        {val}", 0);
        } else if k == 1 || k.is_multiple_of(every) || l.step == last || l.val.is_some() {
            match &l.grpo {
                Some(g) => say!(
                    "{:4}  {:.4}  {:.4}  {} of {} groups tied, {:.1} tokens a reply{val}",
                    l.step,
                    l.loss,
                    g.reward,
                    g.tied.len(),
                    t.accumulate,
                    g.length
                ),
                None => say!("{:4}  {:.4}{val}", l.step, l.loss),
            }
        }
        if let Some(text) = &l.sample {
            for line in format!("{}{text}", s.prompt).lines() {
                say!("{}", format!("      | {line}").trim_end());
            }
        }
    };
    // Skip the final sample if the last evaluation just printed it.
    let samples = o.sample.is_some();
    let sampled = |last: u64| {
        samples
            && t.eval
                .as_ref()
                .is_some_and(|e| last.is_multiple_of(e.every))
    };
    let sample = |last: u64| s.tokens > 0 && !sampled(last);
    let end = last;
    let file = save.as_ref().map(|s| s.path);
    // However a run ends, its params are looked at before they are saved.
    let check = |broken: bool, steps: usize| match broken {
        true => Err(broken_error(
            done + steps as u64,
            save.as_ref().map(|s| s.path),
            kept.get(),
        )),
        false => Ok(()),
    };
    let mut on = None;
    let (times, wall, sampled, last, failed) = match (engine, &compiled) {
        (Engine::Native(_), Some(c)) => {
            // Sampling and saving read the trained params and optimizer
            // state where the step left them, so the params are not held
            // twice and int8 state is never all held as f32.
            let mut run = match (from, resume) {
                (Some(params), _) => t.train_from(c, params, o, log),
                (_, Some(ck)) => t.resume_from(c, ck, o, log),
                _ => t.train_c(c, o, log),
            }
            .map_err(failed)?;
            check(run.is_broken(), run.times.len())?;
            let last = done + run.times.len() as u64;
            if let Some(save) = &save {
                let failed = run.failed.clone();
                save.at_end(last < end, failed.as_deref(), || {
                    run.save_as(&save.saves, save.path, last)
                })?;
                on = save.saved(last, end);
            }
            let text = (sample(last) && run.failed.is_none())
                .then(|| run.sample(s))
                .transpose()?;
            (run.times, run.wall, text, last, run.failed)
        }
        (Engine::F32, _) => {
            let run = t.run::<f32>(o, log).map_err(failed)?;
            check(t.is_broken(&run.env), run.times.len())?;
            let (wall, last) = (wall.elapsed(), done + run.times.len() as u64);
            if let Some(save) = &save {
                save.at_end(last < end, run.failed.as_deref(), || {
                    t.save_env(run.env.clone(), &save.saves, save.path, last)
                })?;
                on = save.saved(last, end);
            }
            let text = (sample(last) && run.failed.is_none())
                .then(|| t.sample(&run.env, s))
                .transpose()?;
            (run.times, wall, text, last, run.failed)
        }
        _ => {
            let run = t.run::<f64>(o, log).map_err(failed)?;
            check(t.is_broken(&run.env), run.times.len())?;
            let (wall, last) = (wall.elapsed(), done + run.times.len() as u64);
            if let Some(save) = &save {
                save.at_end(last < end, run.failed.as_deref(), || {
                    t.save_env(run.env.clone(), &save.saves, save.path, last)
                })?;
                on = save.saved(last, end);
            }
            let text = (sample(last) && run.failed.is_none())
                .then(|| t.sample(&run.env, s))
                .transpose()?;
            (run.times, wall, text, last, run.failed)
        }
    };
    for line in speed_lines(&times, (&tokens.take(), read), report.warmup, wall) {
        say!("{line}");
    }
    if let Some(line) = tied_line(&ties.take(), t.accumulate) {
        say!("{line}");
    }
    let (low, high) = range.take();
    if let Some(line) = fell_line(&vals.take(), done, high - low, val_replies(t)) {
        say!("{line}");
    }
    if let Some(text) = sampled {
        say!("sample at temperature {}:", s.temperature);
        say!("{}{text}", s.prompt);
    }
    if let Some(Save { path, saves, .. }) = &save {
        let path = path.display();
        match saves {
            Saves::All => say!("saved step {last} to {path}"),
            Saves::On(_) => say!(
                "saved step {last} to {path}. Keep the model it started from, which has the \
                 frozen weights"
            ),
            Saves::Learned(l) => {
                let (n, all) = (l.params.len(), t.fwd.params.len());
                let what = match n == all {
                    true => format!("all {all} params"),
                    false => format!("the {n} of {all} params that trained"),
                };
                say!("saved {what} to {path}. No run can resume from this file");
            }
        }
    }
    match failed {
        Some(e) => Err(match file {
            Some(file) => ended(&e, last, file, on),
            None => {
                format!("{e}\nNothing was saved. With --save FILE a run keeps the steps before")
            }
        }),
        None => Ok(on),
    }
}

/// The lines that give the time of a run and, after `warmup` steps, that of
/// the steps after them. `times` and `counts` hold the time of each step and
/// the tokens it read, or the rows, as `unit` says. A GRPO step that skipped
/// the training because every group tied has 0 and counts in neither speed.
fn speed_lines(
    times: &[Duration],
    (counts, unit): (&[usize], &str),
    warmup: u64,
    wall: Duration,
) -> Vec<String> {
    let trained = |from: usize| {
        let steps = times.iter().zip(counts).skip(from).filter(|s| *s.1 > 0);
        steps.fold((0, 0.0, 0), |(n, secs, sum), (time, count)| {
            (n + 1, secs + time.as_secs_f64(), sum + count)
        })
    };
    let (n, secs, read) = trained(0);
    let mut line = format!(
        "{} steps in {secs:.2} s ({:.2} s with evaluation)",
        times.len(),
        wall.as_secs_f64()
    );
    if n > 0 {
        line += &format!(", {:.0} {unit}/s", read as f64 / secs);
    }
    if n < times.len() {
        line += &format!(", {} skipped because every group tied", times.len() - n);
    }
    let mut lines = vec![line];
    let (n, secs, read) = trained(warmup as usize);
    if warmup > 0 && n > 0 {
        lines.push(format!(
            "after {warmup} warmup steps: {n} steps in {secs:.3} s, {:.3} ms/step, {:.0} {unit}/s",
            1000.0 * secs / n as f64,
            read as f64 / secs
        ));
    }
    lines
}

/// The error of a run whose params broke by step `step` and that would have
/// saved to `save`, where it saved step `kept` on its way.
fn broken_error(step: u64, save: Option<&Path>, kept: Option<u64>) -> String {
    let kept = save.map_or(String::new(), |p| match (kept, p.exists()) {
        (Some(k), _) => format!(" {} has step {k}.", p.display()),
        (None, true) => format!(" {} still has the model from before.", p.display()),
        (None, false) => format!(" Nothing was saved to {}.", p.display()),
    });
    format!(
        "the params are NaN or infinite after step {step} and no later step can repair \
         them.{kept} Try a smaller lr, and look for a log or a division that can get a 0"
    )
}

/// How far apart two rewards must be to count as different, so that one
/// reward reached by adding up different replies still reads as one.
const SAME_REWARD: f64 = 1e-9;

/// The line that says every group of the run tied, so that no step had
/// anything to train on. `steps` holds the reward each tied group of a
/// step agreed on, a step a row, and `groups` is how many groups a step
/// has.
///
/// Two very different runs end this way and the count of tied groups does
/// not tell them apart: a reward that gives every reply to one prompt the
/// same number, and a model that already gets the reward's best number on
/// every reply. The line names both and says how to look. Where the
/// groups tied at rewards that differ, the reward does tell the prompts
/// apart and only the replies to one prompt score alike, which is a third
/// thing to say and not the mean of the first two.
pub fn tied_line(steps: &[Vec<f64>], groups: usize) -> Option<String> {
    if steps.is_empty() || steps.iter().any(|tied| tied.len() != groups) {
        return None;
    }
    let all = steps.iter().flatten().copied();
    let low = all.clone().fold(f64::INFINITY, f64::min);
    let high = all.fold(f64::NEG_INFINITY, f64::max);
    let (n, draw) = (
        steps.len(),
        "`frugl sample MODEL --prompts FILE` draws replies",
    );
    Some(match high - low <= SAME_REWARD {
        true => format!(
            "every group of all {n} steps tied, with every reply scoring {low:.4}: either \
             the reward gives the replies to one prompt the same number, or the model \
             already gets its best number on every reply. {draw} to score by hand and tell \
             the two apart"
        ),
        false => format!(
            "every group of all {n} steps tied, at rewards from {low:.4} to {high:.4}: the \
             reward tells the prompts apart but never the replies to one of them, which is \
             what GRPO trains on. {draw} to one prompt to see what could separate them"
        ),
    })
}

/// How many replies of an evaluation must change what they score before a
/// fall in its mean reward is worth a line.
///
/// An evaluation draws its replies with the same seeds every time, so the
/// same weights always score the same and any fall is a real change in
/// the weights. What a small one is not is a change worth acting on: an
/// evaluation scores a fixed number of replies, so the least it can move
/// by is one reply going from the highest reward of the run to the
/// lowest, and a fall of a reply or two is the step it can resolve rather
/// than a run that trained too far.
const FALL_REPLIES: f64 = 2.0;

/// How many replies an evaluation of a GRPO run scores: a group of
/// replies to each prompt it takes, picked as `Trainer` picks them.
fn val_replies(t: &frugl_train::Trainer) -> Option<usize> {
    let e = t.eval.as_ref()?;
    let (_, source) = t.sources.iter().find(|s| s.0 == e.on)?;
    let frugl_train::Source::Prompts(p) = source else {
        return None;
    };
    Some((e.batches as usize).min(p.prompts.len()) * t.shape[0])
}

/// The line that says the mean reward on the evaluation prompts ended
/// below the best of the run, and names the step that best was at, so
/// that a shorter run can keep it. `vals` holds the step and mean reward
/// of each evaluation in order, `done` is the step the run started from,
/// `spread` is the highest reward of any reply of the run less the
/// lowest, and `replies` is how many replies an evaluation scores.
///
/// The steps of `vals` count from the start of training, as the log
/// prints them, while `--steps` counts the steps of this run, so the line
/// names the step and offers `--steps` for how far into the run it is. An
/// evaluation at the step the run started from is the one before it
/// trained, which no number of steps reaches, so the line names it and
/// offers nothing.
///
/// The fall has to be more than `FALL_REPLIES` replies' worth of the
/// reward's own spread, so that the line means the same for a reward
/// scored out of 1 and for one scored out of 100, and does not fire on
/// the step a long evaluation can resolve.
pub fn fell_line(
    vals: &[(u64, f64)],
    done: u64,
    spread: f64,
    replies: Option<usize>,
) -> Option<String> {
    let replies = replies.filter(|n| *n > 0)?;
    let &(_, last) = vals.last()?;
    let best = (vals.iter()).fold(vals.first()?, |b, v| match v.1 > b.1 {
        true => v,
        false => b,
    });
    // A run whose replies all scored alike has no spread to read a fall
    // against, and no fall either, since its evaluations all come to the
    // same mean.
    let spread = Some(spread).filter(|s| *s > 0.0)?;
    // In replies: how many would have to go from the run's highest reward
    // to its lowest to move the mean this far. Counting in replies rather
    // than comparing with a reward keeps a fall of exactly FALL_REPLIES
    // replies, which lands on the mark, off the line whichever way the
    // means happened to round.
    let moved = (best.1 - last) * replies as f64 / spread;
    (moved > FALL_REPLIES + 1e-9).then(|| {
        let stop = match best.0.saturating_sub(done) {
            0 => ", which is the evaluation from before this run trained".into(),
            steps => format!(": `--steps {steps}` stops a run there"),
        };
        format!(
            "the val reward ended at {last:.4}, below the {:.4} of step {}{stop}",
            best.1, best.0
        )
    })
}

/// The line that names the params a run starts from their init because
/// the file it loads does not hold them, so that a typo in a name shows.
pub fn missing_line(t: &frugl_train::Trainer, params: &frugl_train::Params) -> Option<String> {
    let missing = t.missing_params(params);
    (!missing.is_empty()).then(|| {
        format!(
            "params not in the file start from their init: {}",
            missing.join(", ")
        )
    })
}

/// Says that a model cannot learn to end a reply: the token that ends one has
/// the same logits as others, as in base models that never saw a chat.
fn unlearned_end(
    t: &frugl_train::Trainer,
    tokenizer: Option<&Path>,
    params: &mut frugl_train::Params,
) -> Result<Option<String>, String> {
    let (true, Some(path), Some(tk)) = (t.has_chats(), tokenizer, t.tokenizer()) else {
        return Ok(None);
    };
    let end = frugl_train::Template::find(path, tk)?.end();
    let Some(token) = tk.added(end) else {
        return Ok(None);
    };
    let same = t.same_logits(params, token)?;
    let others = if same == 1 { "token" } else { "tokens" };
    Ok((same > 0).then(|| {
        format!(
            "this model cannot learn to end a reply. {end} has the same output weights as {same} \
             other {others} and they are frozen, so its loss stays above {:.2}. Start from an \
             instruct model, such as Qwen/Qwen3-0.6B",
            (same as f64 + 1.0).ln()
        )
    }))
}

/// The bytes that are free on the one of two GPUs that has less, and its
/// number.
fn free_on_two() -> Result<(u64, usize), String> {
    let free = |gpu: usize| match frugl_train::cuda_memory(gpu as i32) {
        Ok((free, _)) => Ok((free, gpu)),
        Err(e) => Err(format!("GPU {gpu}: {e}")),
    };
    Ok(free(0)?.min(free(1)?))
}

/// The program `m` trained with `--devices n` on a copy of it on each GPU:
/// each step takes `n` times the batches of its `accumulate` clause, `n` at a
/// time, one on each GPU. `cuda` says whether the backend is CUDA.
pub fn on_devices(
    path: &str,
    src: &str,
    m: &Module,
    n: usize,
    cuda: bool,
) -> Result<Module, String> {
    if !cuda {
        return Err("--devices needs --backend cuda".into());
    }
    if m.train.as_ref().is_some_and(|t| t.grpo.is_some()) {
        let at = clause_place(path, src, |k| {
            matches!(k, frugl_front::ClauseKind::Reward(..))
        });
        return Err(format!(
            "{at}: the `reward` clause draws its own batches and trains on one GPU, \
             leave out --devices"
        ));
    }
    let mut scaled = m.clone();
    if let Some(t) = &mut scaled.train {
        t.accumulate = (t.accumulate.checked_mul(n as u64)).ok_or_else(|| {
            format!("--devices {n} is too large. Give the number of GPUs to train on")
        })?;
    }
    Ok(scaled)
}

/// `path:line:col` of the first clause of the train block for which `is`
/// is true, or `path`.
fn clause_place(path: &str, src: &str, is: impl Fn(&frugl_front::ClauseKind) -> bool) -> String {
    let clause = frugl_front::parse(src).ok().and_then(|p| {
        p.items.into_iter().find_map(|i| match i {
            frugl_front::Item::Train(t) => t.clauses.into_iter().find(|c| is(&c.kind)),
            _ => None,
        })
    });
    clause.map_or(path.to_string(), |c| {
        let (line, col) = frugl_front::line_col(src, c.span.lo as usize);
        format!("{path}:{line}:{col}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A skipped step takes no time and reads no tokens, so it counts in
    /// neither speed, and a run or a warmup with nothing else gives none.
    #[test]
    fn skipped_steps_do_not_count_in_the_speed() {
        let s = Duration::from_secs;
        let lines = |times: &[Duration], tokens: &[usize], warmup| {
            speed_lines(times, (tokens, "tokens"), warmup, s(9))
        };
        assert_eq!(
            lines(&[s(2), s(2)], &[100, 100], 1),
            [
                "2 steps in 4.00 s (9.00 s with evaluation), 50 tokens/s",
                "after 1 warmup steps: 1 steps in 2.000 s, 2000.000 ms/step, 50 tokens/s"
            ]
        );
        let o = Duration::ZERO;
        assert_eq!(
            lines(&[s(2), o, s(2), o], &[100, 0, 100, 0], 1),
            [
                "4 steps in 4.00 s (9.00 s with evaluation), 50 tokens/s, 2 skipped because every group tied",
                "after 1 warmup steps: 1 steps in 2.000 s, 2000.000 ms/step, 50 tokens/s"
            ]
        );
        assert_eq!(lines(&[s(2), o], &[100, 0], 1).len(), 1);
        // Data in columns counts rows.
        for line in speed_lines(&[s(2), s(2)], (&[8, 8], "rows"), 1, s(9)) {
            assert!(line.ends_with(", 4 rows/s"), "{line}");
        }
        // The warmup counts the steps that it skipped.
        assert_eq!(
            lines(&[o, s(2), s(4)], &[0, 100, 200], 1)[1],
            "after 1 warmup steps: 2 steps in 6.000 s, 3000.000 ms/step, 50 tokens/s"
        );
        assert_eq!(
            lines(&[o, o], &[0, 0], 1),
            ["2 steps in 0.00 s (9.00 s with evaluation), 2 skipped because every group tied"]
        );
    }

    /// Only a program whose rate stays at 0 after its last step teaches
    /// nothing there. A cosine that is 0 at that step comes back up.
    #[test]
    fn a_rate_that_comes_back_up_still_teaches() {
        let note = |rate: &str, done, last| {
            let tiny = include_str!("../../../examples/tiny/tiny.frugl");
            let src = tiny
                .replace("p - lr * (", &format!("p - {rate} * ("))
                .replace("steps     200", "steps 10");
            let m = frugl_front::compile(&src).unwrap_or_else(|e| panic!("{e:?}"));
            past_end(&m, done, last)
        };
        let falls = "lr * (1.0 - min(t / 10.0, 1.0))";
        let wave = "lr * (0.5 + 0.5 * cos(pi * t / 10.0))";
        assert_eq!(note(falls, 0, 10), None);
        let text = note(falls, 0, 11).unwrap();
        assert!(text.starts_with("note: after step 10 the"), "{text}");
        assert!(note(falls, 10, 5_000_000).is_some());
        for (done, last) in [(0, 11), (0, 30), (10, 30), (29, 30), (0, 50_000)] {
            let up = note(wave, done, last).is_none();
            // Step 30 alone has a rate of 0.
            assert_eq!(up, (done, last) != (29, 30), "{done} {last}");
        }
        assert_eq!(note("lr", 0, 30), None);
    }

    /// A run where some step had a group to train on is not a run where
    /// nothing trained, and the runs that do end that way read very
    /// differently, so the line reads the rewards the groups tied at.
    #[test]
    fn a_run_whose_groups_all_tied_reads_the_rewards_they_tied_at() {
        assert_eq!(tied_line(&[], 2), None);
        // A step with a group that was trained on.
        assert_eq!(
            tied_line(&[vec![0.0, 1.0], vec![0.5], vec![0.0, 0.0]], 2),
            None
        );
        assert_eq!(tied_line(&[vec![]], 2), None);
        // Every reply of every group got one reward, so the model may be
        // getting it right every time or never: the line says both.
        let line = tied_line(&[vec![1.0, 1.0], vec![1.0, 1.0]], 2).unwrap();
        assert!(
            line.contains("all 2 steps tied, with every reply scoring 1.0000"),
            "{line}"
        );
        assert!(
            line.contains("already gets its best number on every reply"),
            "{line}"
        );
        // Groups that tied at 1 and at 0 have a mean of 0.5, which no
        // reply scored, so the line reads the rewards and not the mean.
        let line = tied_line(&[vec![1.0, 0.0], vec![0.0, 1.0]], 2).unwrap();
        assert!(line.contains("at rewards from 0.0000 to 1.0000"), "{line}");
        assert!(line.contains("never the replies to one of them"), "{line}");
        assert!(!line.contains("0.5000"), "{line}");
        // One reward summed in a different order is still one reward.
        let line = tied_line(&[vec![0.3], vec![0.1 + 0.2]], 1).unwrap();
        assert!(line.contains("every reply scoring 0.3000"), "{line}");
    }

    /// A run that ends at its best has nothing to say, and what counts as
    /// a fall has to hold for a reward scored out of 1 and for one scored
    /// out of 100, so the least fall is read off the reward's own spread
    /// and the number of replies an evaluation scores.
    #[test]
    fn a_val_reward_falls_by_what_the_evaluation_can_resolve() {
        let fell = |v: &[(u64, f64)], spread, replies| fell_line(v, 0, spread, Some(replies));
        assert_eq!(fell(&[], 1.0, 16), None);
        assert_eq!(fell(&[(10, 0.5)], 1.0, 16), None);
        assert_eq!(fell_line(&[(10, 0.9), (20, 0.1)], 0, 1.0, None), None);
        assert_eq!(fell(&[(10, 0.9), (20, 0.1)], 1.0, 0), None);
        // A run that only climbed, and one that ended where it peaked.
        assert_eq!(fell(&[(10, 0.1), (20, 0.4), (30, 0.9)], 1.0, 16), None);
        assert_eq!(fell(&[(10, 0.5), (20, 0.5)], 1.0, 16), None);
        // Of 16 replies on a reward out of 1, two replies are 0.125. Two
        // do not fall far enough; three do.
        assert_eq!(fell(&[(10, 0.5), (20, 0.375)], 1.0, 16), None);
        assert!(fell(&[(10, 0.5), (20, 0.3125)], 1.0, 16).is_some());
        // The same two and three replies on a reward out of 100.
        assert_eq!(fell(&[(10, 50.0), (20, 37.5)], 100.0, 16), None);
        assert!(fell(&[(10, 50.0), (20, 31.25)], 100.0, 16).is_some());
        // And on a reward out of 0.001, where a fixed 0.01 never fired.
        assert!(fell(&[(10, 5e-4), (20, 3.125e-4)], 1e-3, 16).is_some());
        // 160 replies resolve ten times finer, so two flipped replies of
        // the 160 are no longer a fall.
        assert_eq!(fell(&[(10, 0.5), (20, 0.4875)], 1.0, 160), None);
        // The line names the best of the run and its step, not the
        // evaluation before the last.
        let line = fell(&[(5, 0.2), (10, 0.9), (15, 0.3), (20, 0.31)], 1.0, 16).unwrap();
        assert!(
            line.contains("ended at 0.3100, below the 0.9000 of step 10"),
            "{line}"
        );
        assert!(line.contains("`--steps 10`"), "{line}");
        // The earliest step with the best reward is the one to stop at.
        let line = fell(&[(5, 0.9), (10, 0.9), (15, 0.1)], 1.0, 16).unwrap();
        assert!(line.contains("of step 5"), "{line}");
    }

    /// `--steps` counts the steps of one run and takes a positive number,
    /// while the steps of the log count from the start of training. A run
    /// that resumed therefore offers fewer steps than the step it names,
    /// and a best from before the run trained offers none.
    #[test]
    fn the_steps_a_fall_offers_are_the_steps_of_this_run() {
        let fell = |v: &[(u64, f64)], done| fell_line(v, done, 1.0, Some(16));
        // A run from scratch: the step of the log is the step to ask for.
        let line = fell(&[(10, 0.9), (20, 0.1)], 0).unwrap();
        assert!(
            line.contains("the 0.9000 of step 10: `--steps 10`"),
            "{line}"
        );
        // A run that resumed at step 50 reached its best 10 steps in.
        let line = fell(&[(60, 0.9), (70, 0.1)], 50).unwrap();
        assert!(
            line.contains("the 0.9000 of step 60: `--steps 10`"),
            "{line}"
        );
        // The evaluation at step 0 is the one before training, which no
        // number of steps reaches, and `--steps 0` is not a run at all.
        let line = fell(&[(0, 0.9), (10, 0.1)], 0).unwrap();
        assert!(
            line.contains("of step 0, which is the evaluation"),
            "{line}"
        );
        assert!(!line.contains("--steps"), "{line}");
        // The same at the step a resumed run started from.
        let line = fell(&[(50, 0.9), (60, 0.1)], 50).unwrap();
        assert!(
            line.contains("of step 50, which is the evaluation"),
            "{line}"
        );
        assert!(!line.contains("--steps"), "{line}");
    }

    /// The hint is made before the run writes its file, so the name of that
    /// file is not free either.
    #[test]
    fn an_unused_name_is_not_the_file_itself() {
        let saved = Path::new("no such folder/a.safetensors");
        assert_eq!(
            unused(saved, "safetensors"),
            saved.with_file_name("a-2.safetensors")
        );
        assert_eq!(unused(saved, "ck"), saved.with_file_name("a.ck"));
    }

    #[test]
    fn a_step_too_large_for_the_computer_gets_a_note() {
        let gib = 1 << 30;
        assert_eq!(too_large(12 * gib, 16 * gib), None);
        let note = too_large(13 * gib, 16 * gib).unwrap();
        assert!(note.contains("take 13.00 GiB"), "{note}");
        assert!(note.contains("--budget 12288MiB"), "{note}");
        assert!(parse_budget(Some(&"12288MiB".to_string())).is_ok());
    }

    #[test]
    fn a_command_has_the_system_message_that_all_share() {
        let say = frugl_train::Message::new;
        let chat = |system| {
            let user = say(frugl_train::Role::User, "hi");
            vec![say(frugl_train::Role::System, system), user]
        };
        let option = |chats: &[Vec<_>]| system_option(chats.iter().map(|c| &c[..]));
        assert_eq!(
            option(&[chat("Be brief."), chat("Be brief.")]),
            " --system 'Be brief.'"
        );
        assert_eq!(option(&[chat("Be brief."), chat("Rhyme.")]), "");
        assert_eq!(option(&[chat("a")[1..].to_vec()]), "");
    }
}
