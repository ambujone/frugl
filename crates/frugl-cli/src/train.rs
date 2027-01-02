//! `frugl train`: a training run, what it prints and what it says to do next.

use crate::datafile::shared_system;
use crate::dir_of;
use crate::help::unknown_option;
use crate::options::{
    self, Backend, Common, HOST_MEMORY_NEEDS, MATMUL_NEEDS_CUDA, check_output, host_memory, num,
    parse_budget, parse_host_memory, parse_image_tokens, parse_matmul, passes_through, positive,
    step_name,
};
use crate::plan::{
    OnTwo, budget_place, check_free, fit_run, noting_slow_plan, on_cuda, on_two, on_two_cards,
    room_on_gpu, sums_in_host,
};
use crate::program::{program_dir, step_weights, warn};
use crate::right::question;
use crate::score::same_question;
use crate::{
    agent, audit, choices, detach, file_error, first_lines, folder, from_disk, interrupt, profile,
    score, seal, serve, sha256, shell_arg, status, together,
};
use frugl_codegen_c::GemmLib;
use frugl_front::Module;
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_train::{Device, Saves};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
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
    let (mut devices, mut memory, mut on_disk) = (1, None, None);
    let (mut hosts, mut joins, mut parts) = (false, None, None);
    let (mut save_every, mut record) = (None, None);
    let (mut f32, mut f64, mut detach) = (false, false, false);
    let (mut sealed, mut test) = (None, None);
    let mut check_step = None;
    let mut no_check = false;
    // Where each option starts, since a value can look like an option.
    let mut starts = Vec::new();
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        starts.push(args.len() - rest.len() - 1);
        if o.parse(a, &mut rest)? {
            continue;
        }
        match a.as_str() {
            "--steps" => steps = Some(positive("--steps", rest.next())?),
            "--warmup" => warmup = num("--warmup", rest.next())?,
            "--check-step" => match num("--check-step", rest.next())? {
                0 => return Err("--check-step needs the number of a step, from 1".into()),
                n => check_step = Some(n),
            },
            "--sample" => sample = Some(num("--sample", rest.next())? as usize),
            "--sample-every-eval" => every_eval = true,
            "--no-check" => no_check = true,
            "--image-tokens" => o.image_tokens = parse_image_tokens(rest.next())?,
            "--save" => save = Some(Path::new(rest.next().ok_or("--save needs a file")?)),
            "--save-every" => save_every = Some(minutes(rest.next())?),
            "--record" => record = Some(positive("--record", rest.next())?),
            "--log" => log = Some(Path::new(rest.next().ok_or("--log needs a file")?)),
            "--budget" => budget = Some(parse_budget(a, rest.next())?),
            "--host-memory" => memory = Some(parse_host_memory(a, rest.next())?),
            "--disk" => on_disk = Some(parse_host_memory(a, rest.next())?),
            "--matmul" => matmul = Some(parse_matmul(rest.next())?),
            "--devices" => match num("--devices", rest.next())? {
                0 => return Err("--devices needs at least 1".into()),
                n => devices = n as usize,
            },
            "--host" => hosts = true,
            "--join" => joins = Some(rest.next().ok_or("--join needs what --host prints")?),
            "--parts" => parts = Some(two_parts(rest.next())?),
            "--f32" => (f32, f64) = (true, false),
            "--f64" => (f32, f64) = (false, true),
            "--profile" => o.profile = true,
            "--detach" => detach = true,
            "--sealed" => {
                sealed = Some(Path::new(rest.next().ok_or("--sealed needs a rules file")?))
            }
            "--test" => test = Some(Path::new(rest.next().ok_or("--test needs a file")?)),
            _ => return Err(unknown_option("train", a)),
        }
    }
    let ends = starts.iter().skip(1).copied().chain([args.len()]);
    let options: Vec<&[String]> = starts.iter().zip(ends).map(|(a, b)| &args[*a..b]).collect();
    let record = match record {
        Some(parts) => {
            let steps = steps.ok_or("the train block has no `steps`, which --record needs")?;
            // The bits of every computer are those of this product.
            o.portable = true;
            Some(audit::Recorder::new(path, m, &o, &options, (steps, parts))?)
        }
        None => None,
    };
    if check_step.is_some() {
        if save.is_some() || sealed.is_some() {
            return Err(
                "--check-step looks for the line that breaks a step and saves no model, so \
                 leave out --save and --sealed"
                    .into(),
            );
        }
        if m.train.as_ref().is_some_and(|t| t.grpo.is_some()) {
            return Err("--check-step is not for a program with a `reward` clause".into());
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
    // What came from Ollama goes back to it under a name of its own.
    let ollama = save.and_then(|p| Some((p, folder::of_ollama(path, p)?)));
    let ollama = ollama.map(|(p, dir)| {
        let name = crate::export::ollama::name_for(dir, |dir, other| {
            let [old, new] = [dir, other].map(|d| shell_arg(&d.display().to_string()));
            let options =
                folder::moved(together::without_code(std::env::args().skip(3)), dir, other);
            format!("Give yours another name:\n  mv {old} {new}\n  frugl train {new}{options}")
        })?;
        Ok::<_, String>((p, name))
    });
    let ollama = ollama.transpose()?;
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
            "only the interpreter computes in f64, take --backend interp or leave out --f64".into(),
        );
    }
    if o.profile && devices > 1 {
        return Err("--profile times a step on the CPU, leave out --devices".into());
    }
    if o.profile && !f32 && !f64 {
        o.backend.get_or_insert(Backend::C);
    }
    if ollama.is_some() && !f32 && !f64 {
        o.pick_gpu();
    }
    o.pick_backend(f32 || f64);
    if matmul.is_some() && o.backend != Some(Backend::Cuda) {
        return Err(MATMUL_NEEDS_CUDA.into());
    }
    if o.profile && o.own_kernels {
        return Err(format!(
            "--profile times the compiled step, which needs a C compiler. {}",
            frugl_train::CC_HINT
        ));
    }
    if o.profile && o.backend != Some(Backend::C) {
        return Err("--profile times the step of the C backend, write --backend c".into());
    }
    if memory.is_some() && o.backend == Some(Backend::Interp) {
        return Err(HOST_MEMORY_NEEDS.into());
    }
    let mut memory = host_memory(memory, o.device(), devices, &mut budget)?;
    let on_disk = options::disk(on_disk, o.device())?;
    let paired = hosts || joins.is_some();
    let in_parts = paired || parts.is_some();
    if in_parts {
        let no = [
            (
                hosts && joins.is_some(),
                "--host with --join. One computer hosts and the other joins",
            ),
            (
                joins.is_some() && parts.is_some(),
                "--parts with --join. Give it to the one that hosts",
            ),
            (
                o.backend == Some(Backend::Interp),
                "the interpreter. Write --backend c",
            ),
            (devices > 1, "--devices. Each computer trains on one GPU"),
            (sealed.is_some(), "--sealed"),
            (
                paired && detach,
                "--detach, as the other computer needs the code that --host prints",
            ),
            (
                paired && check_step.is_some(),
                "--check-step. Give it to one computer alone",
            ),
            (o.profile, "--profile"),
        ];
        if let Some((_, what)) = no.iter().find(|n| n.0) {
            return Err(format!(
                "a run on two computers or with --parts does not go with {what}"
            ));
        }
    }
    let scaled;
    let given = m;
    let mut m = match devices {
        1 if in_parts => {
            scaled = on_two_computers(path, src, m)?;
            &scaled
        }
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
    if record.is_some() && t.reads_pictures() {
        return Err("--record is for conversations without pictures".into());
    }
    let compute = match &seal {
        Some(s) => Some(s.prepare(&mut t)?),
        None => None,
    };
    t.f16_matmuls = matmul == Some(true);
    t.f32_values = matmul == Some(false);
    t.devices = devices;
    t.two_parts = in_parts;
    t.check_devices(o.device())?;
    let no_text = t.check_logits().err();
    // Text that nobody asked for is left out where it does not fit.
    (t.host_memory, t.disk) = (memory, on_disk);
    // Without --host-memory a faster step leaves a quarter of the computer's
    // memory free. Each GPU has its own weights there.
    let all = serve::memory_bytes().filter(|_| o.device() == Device::Cuda && memory.is_none());
    t.spare = all.map(|all| all / 4 * 3 / devices as u64);
    let asked_text =
        sample.is_some_and(|n| n > 0) || o.prompt.is_some() || (every_eval && sample.is_none());
    // A model trained on conversations answers messages, not prompts.
    let mut sample = match (sample, &no_text) {
        (Some(n), _) => n,
        (None, _) if !t.can_sample() || t.has_chats() => 0,
        (None, Some(e)) => {
            interrupt::tell(&format!("note: {e}"));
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
            interrupt::tell(&format!("note: {note}"));
        }
        if let Some(warning) = tested_on_training(path, src, train, &t) {
            // The run goes on when nobody reads this any more.
            let _ = frugl_train::tell(&warning);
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
    let free = (cuda && devices == 2).then(|| free_on(2));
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
    // The step as it is before the fit, to plan it for the memory a GPU or
    // this computer has.
    let on_cpu = o.device() == Device::Cpu && o.backend != Some(Backend::Interp) && !in_parts;
    let unfitted = (cuda || on_cpu).then(|| t.step.clone());
    let mut whole = noting_slow_plan(budget, || t.fit_for(budget, target));
    let two = match budget {
        Some(room) if cuda && devices == 2 => {
            let given = || {
                let mut t = o.trainer(path, src, given, true)?;
                t.f16_matmuls = matmul == Some(true);
                t.f32_values = matmul == Some(false);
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
    // The budget that this run chose for what is free.
    let limited = limit.as_ref().and(budget).map(|b| ("--budget", b));
    let mut chosen: Vec<Chosen> = limited.into_iter().collect();
    let (fit, rows) = if let OnTwo::Split {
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
            interrupt::tell(
                "note: a split over two GPUs writes no text at the end of the run. Write it with \
                 `frugl sample` from the saved model",
            );
        }
        (m, t, sample) = (given, *split, 0);
        println!("{why}\n{}", on_two_cards(&t, &fits));
        if let Some(Err(e)) = &free {
            interrupt::tell(&format!(
                "note: {e}, so frugl cannot check that the step fits"
            ));
        }
        let [_, last] = *fits;
        (last, None)
    } else {
        let mut fit = whole.map_err(|e| match &unfitted {
            Some(step) if !in_parts => choices::refusal(&at, &e, &t, step, o.device()),
            _ => format!("{at}: {e}"),
        })?;
        if let OnTwo::Copies(why) = two
            && !why.is_empty()
        {
            println!("{why}");
        }
        let mut run = fit_run(&at, budget, &t, &fit, asked_text)?;
        let free = cuda.then(|| free_on(devices));
        // Without a budget, a run that takes more than is free gets one, if it
        // fits in it. If not, `check_free` below says what to do. A run that
        // fits keeps its plan, so that a command gives the same bits whatever
        // else is on the GPU.
        let need = run.plan.total_bytes();
        if let (Some(Ok((free, gpu))), Some(step), None, false) = (&free, &unfitted, budget, asked)
            && need > *free
            && let Some(room) = room_on_gpu(*free, need)
        {
            // Never a plan that needs more of the computer's memory than there
            // is, which `too_much_waits` refuses. What has no room there then
            // stays on the disk, which is slower.
            let all = serve::memory_bytes().filter(|_| devices == 1 && memory.is_none());
            let there = |fit: &frugl_plan::Fit| {
                let waits = fit.hosted.as_ref().map_or(0, |h| h.in_memory());
                all.is_none_or(|all| waits < all)
            };
            let most = all.map(|all| (all / 4 * 3) >> 20 << 20);
            for host in [memory].into_iter().chain(most.map(Some)) {
                t.host_memory = host;
                let less = noting_slow_plan(Some(room), || t.plan_for(step, Some(room), target));
                // Less of the computer's memory makes no other step fit the GPU.
                let Ok(less) = less else {
                    break;
                };
                if !there(&less) {
                    continue;
                }
                let Ok(whole) = fit_run(&at, Some(room), &t, &less, asked_text) else {
                    break;
                };
                let host = host.filter(|_| memory.is_none());
                println!(
                    "the step takes {} and {} is free on GPU {gpu}, so frugl plans it in less. To \
                     repeat this run exactly, add:\n  --budget {}MiB{}",
                    frugl_plan::fmt_bytes(need),
                    frugl_plan::fmt_bytes(*free),
                    room >> 20,
                    host.map_or(String::new(), |h| format!(" --host-memory {}MiB", h >> 20))
                );
                if o.load.is_some() {
                    eprintln!(
                        "note: if the run before had another --budget, give that one to go on with \
                         the same bits"
                    );
                }
                t.use_plan(&less, target);
                chosen = vec![("--budget", room)];
                chosen.extend(host.map(|h| ("--host-memory", h)));
                memory = t.host_memory;
                (budget, fit, run) = (Some(room), less, whole);
                break;
            }
            t.host_memory = memory;
        }
        // On a CPU the frozen weights then stay on the disk. A step without them
        // that is larger than the computer gets a budget.
        if let (true, Some(step), None, false) = (on_cpu, &unfitted, budget, asked)
            && let Some(all) = serve::memory_bytes().filter(|&all| too_large(need, all).is_some())
        {
            let disk = from_disk::rooms(all).map(|room| (room, true));
            let less = (need > all).then_some(((all / 4 * 3) >> 20 << 20, false));
            for (room, on_disk) in disk.into_iter().chain(less) {
                t.host_memory = on_disk.then_some(room);
                if let Ok(less) =
                    noting_slow_plan(Some(room), || t.plan_for(step, Some(room), target))
                    && less.hosted.is_some() == on_disk
                    && let Ok(whole) = fit_run(&at, Some(room), &t, &less, asked_text)
                {
                    let (how, option) = match on_disk {
                        true => ("the frozen weights stay on the disk", "--host-memory"),
                        false => ("frugl plans it in less", "--budget"),
                    };
                    println!(
                        "the step takes {} and this computer has {}, so {how}. To repeat this run \
                         exactly, add:\n  {option} {}MiB",
                        frugl_plan::fmt_bytes(need),
                        frugl_plan::fmt_bytes(all),
                        room >> 20
                    );
                    t.use_plan(&less, target);
                    memory = t.host_memory;
                    (budget, fit, run) = (Some(room), less, whole);
                    chosen = vec![(option, room)];
                    break;
                }
                t.host_memory = None;
            }
        }
        if let Some(note) = &run.note {
            interrupt::tell(note);
        }
        if !run.text {
            sample = 0;
            t.write_no_text();
        }
        let (total, outside) = (run.plan.total_bytes(), run.plan.outside);
        if let Some(b) = budget {
            let of_it = match outside {
                0 => String::new(),
                n => format!(", {} of it outside the arena", frugl_plan::fmt_bytes(n)),
            };
            let p = &run.plan;
            let step = frugl_plan::fmt_bytes(p.persistent_bytes + p.step_bytes + fit.outside);
            let most = run.most().map_or(String::new(), |what| {
                let (first, rest) = what.split_at(1);
                let first = first.to_uppercase();
                format!(". {first}{rest} takes that, the step {step}")
            });
            println!(
                "budget {}: planned {}{of_it}{most}",
                frugl_plan::fmt_bytes(b),
                frugl_plan::fmt_bytes(total)
            );
        }
        if let Some(free) = free {
            let each = match devices {
                1 => String::new(),
                n => format!("each of {n} GPUs: "),
            };
            println!(
                "{each}{}{}",
                on_cuda(total, outside),
                sums_in_host(&fit, devices)
            );
            match free {
                Ok((free, gpu)) => {
                    let step = unfitted.as_ref().expect("a CUDA run keeps its step");
                    let plan = |b| {
                        let fit = t.plan_for(step, Some(b), target)?;
                        // Writing text may take more than the step.
                        let run = fit_run(path, Some(b), &t, &fit, false);
                        let run = run.map_err(frugl_plan::FitError::Schedule)?;
                        Ok(if run.text { "" } else { " --sample 0" })
                    };
                    if let Some(note) = check_free(&at, gpu, free, total, plan)? {
                        interrupt::tell(&note);
                    }
                }
                Err(e) => interrupt::tell(&format!(
                    "note: {e}, so frugl cannot check that the step fits"
                )),
            }
        } else if budget.is_none()
            && !asked
            && let Some(note) = serve::memory_bytes().and_then(|m| too_large(total, m))
        {
            interrupt::tell(&note);
        }
        if let Some(d) = fit.describe() {
            println!("{d}");
        }
        if let (Some(step), false, false) = (&unfitted, asked, own.is_some()) {
            let command = format!("frugl plan {}{}", shell_arg(path), choices::same(args));
            if let Some(line) = choices::taken(&t, step, &fit, budget, &command) {
                println!("{line}");
            }
        }
        if let Some(note) = passes_through(memory, &fit) {
            println!("{note}");
        }
        if let (Some(keeps), Some(all)) = (fit.faster, all) {
            println!("{}", slower_for_memory(keeps * devices as u64, all));
        }
        // One GPU gets its weights a part at a time as they load.
        let loaded = if devices == 1 { 0 } else { fit.loaded_bytes() };
        // Each GPU that runs the whole step has its own in this computer.
        let copies = if t.split_at().is_some() { 1 } else { devices };
        if let (Some(h), Some(memory)) = (&fit.hosted, serve::memory_bytes())
            && let Some(e) = too_much_waits(h.in_memory(), loaded, copies, memory)
        {
            return Err(e);
        }
        (fit, run.rows)
    };
    // The steps for short rows do not run on two cards. The batches stay
    // those of one card. Else they are those of one long run, as BLAS and a
    // GPU round each length differently. The program says how long that is, so
    // the first part of it does not take others than the whole.
    let done = o.load.and_then(frugl_train::saved_step).unwrap_or(0);
    if let Some(k) = check_step
        && !(done + 1..=done + steps).contains(&k)
    {
        return Err(format!(
            "--check-step {k}: this run has the steps {} to {}",
            done + 1,
            done + steps
        ));
    }
    let short = if t.split_at().is_some() {
        0
    } else {
        let whole = m.train.as_ref().and_then(|t| t.steps);
        whole.unwrap_or(0).max(done + steps)
    };
    let lengths = t.add_short_steps(m, &fit, short)?;
    // Before a check only the steps up to the two that it looks at run.
    let steps = check_step.map_or(steps, |k| before(k, done) - done);
    if let [short @ .., t] = &lengths[..]
        && !short.is_empty()
    {
        let short: Vec<String> = short.iter().map(|s| s.to_string()).collect();
        let padded = format!("padded to {} or {t} tokens", short.join(", "));
        match m.train.as_ref().is_some_and(|t| t.grpo.is_some()) {
            true => println!("a step reads the replies {padded}"),
            false => println!("a batch takes rows of about the same length and is {padded}"),
        }
    }
    let s = o.sampling(&t, sample);
    if sample > 0 || o.prompt.is_some() {
        t.check_sampling(&s)?;
    }
    // A file that ends in .safetensors holds only what trained. This says
    // what that is, or why it cannot, before the run.
    let file = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
    // An adapter of another tool has no state to resume, so a run starts from it.
    let adapter = o.load.filter(|p| frugl_train::is_adapter(p));
    let resumed = o.load.filter(|_| adapter.is_none());
    let file = match adapter {
        Some(p) => Some(p.to_path_buf()),
        None => file
            .filter(|_| resumed.is_none())
            .map(|f| program_dir(path).join(f)),
    };
    let small = save.filter(|p| p.extension().is_some_and(|e| e == "safetensors"));
    let index = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
    let files = match index.filter(|_| memory.is_some()) {
        Some(index) => crate::hub::OneAtATime::of(&program_dir(path).join(index))?,
        None => None,
    };
    t.files = files.map(|f| Arc::new(f) as _);
    let mut resume = resumed.map(|p| t.open_checkpoint(p)).transpose()?;
    let what = |from: Option<&mut frugl_train::Params>| match (small, save, from) {
        (Some(p), _, mut from) => {
            if let Some(from) = &mut from {
                from.name_base(crate::export::base_name(path, m));
            }
            t.learned(p, from).map(Saves::Learned)
        }
        (None, Some(p), Some(from)) => Ok(t.base(p, from)?.map_or(Saves::All, Saves::On)),
        _ => Ok(Saves::All),
    };
    let mut saves = match file {
        None => what(resume.as_mut().map(|r| &mut r.params))?,
        Some(_) => Saves::All,
    };
    // Open the log before the long part, so that a bad path fails first. The
    // log that is there stays until the run starts.
    let log = log
        .map(|p| {
            let mut to = std::fs::OpenOptions::new();
            let to = to.write(true).create(true).truncate(false).open(p);
            to.map_err(|e| file_error(p, &e))
        })
        .transpose()?;
    let check = |k: u64, from: Option<&Path>| check_command(path, &options, k, from, &chosen);
    let report = Report {
        path,
        src,
        check: &check,
        load: o.load,
        check_step,
        warmup,
        log,
        last_val: std::cell::Cell::new(None),
    };
    let agent = t.grpo.as_ref().is_some_and(|g| g.agent.is_some());
    let template = agent
        .then(|| agent::template(&t, o.tokenizer))
        .transpose()?;
    let server = (template.as_ref())
        .map(|x| {
            let name = Path::new(path).file_stem().unwrap_or_default();
            agent::AgentServer::new(&t, x, name.to_string_lossy().into_owned())
        })
        .transpose()?;
    let agents = (server.as_ref()).map(|s| {
        |c: &frugl_train::AgentCalls, logits: &mut frugl_train::RowLogits| s.run(c, logits)
    });
    drop(unfitted);
    // Both before the step compiles, which takes all cores and a minute.
    let disk = fit.hosted.as_ref().map_or(0, |h| h.disk);
    let cache = (disk > 0).then(frugl_train::default_cache).flatten();
    let step_time = match &cache {
        Some(dir) => {
            from_disk::check_room(dir, disk)?;
            // It counts what a processor computes.
            (o.device() == Device::Cpu).then(|| from_disk::step_time(&fit, dir))
        }
        None => None,
    };
    // The compiled step takes seconds, so the weights are read meanwhile.
    let native = o.backend != Some(Backend::Interp);
    std::thread::scope(|scope| {
        let built = native.then(|| {
            let start = Instant::now();
            let job = scope.spawn(|| o.build(&t, rows));
            Built { job, start }
        });
        // So is the check of what frugl made of the program.
        let weights = step_weights(o.weights, m, o.device());
        // A driver may be wrong too, so Vulkan runs its own kernels.
        let on = match o.device() {
            Device::Vulkan => Device::Vulkan,
            _ => Device::Cpu,
        };
        let c = native.then(|| (on, o.c_options()));
        let checking = (!no_check).then(|| frugl_train::Checking::start(src, weights, &fit, c));
        let states = fit.quantized.as_ref().map_or(0, |q| q.states.len());
        let rounding = rounding(&fit);
        let check = |checking: Option<&frugl_train::Checking>| {
            // The run has no more use for the plan of a large model after this.
            let fit = fit;
            match checking {
                Some(c) => say_checked(
                    path,
                    src,
                    &fit,
                    |compiled| what_ran(&o, devices, compiled),
                    c.wait(),
                ),
                None => Ok(()),
            }
        };
        let mut states_have = Saves::All;
        let from = match &file {
            Some(file) => {
                let mut params = t.open_from(file)?;
                saves = what(Some(&mut params))?;
                if let Some(r) = &record {
                    let first = r.path(r.every);
                    states_have = t.base(&first, &mut params)?.map_or(Saves::All, Saves::On);
                }
                println!("starting from {}", file.display());
                if let Some(line) = missing_line(&t, &params) {
                    println!("{line}");
                }
                if let Some(note) = unlearned_end(&t, o.tokenizer, &mut params)? {
                    interrupt::tell(&format!("note: {note}"));
                }
                Some(params)
            }
            _ => None,
        };
        let params = from.as_ref().or(resume.as_ref().map(|r| &r.params));
        let (all, most) = params.map_or((0, 0), |p| p.downloads());
        if let Some(dir) = &cache {
            // Without room for a whole file of the model it comes in pieces.
            let room = params.map_or(0, |p| p.room());
            let mut beside = most;
            if from_disk::check_room(dir, disk + room).is_err() {
                beside = room.min(frugl_train::PIECE);
                from_disk::check_room(dir, disk + beside)?;
            }
            println!(
                "the run takes {} of the disk",
                crate::hub::megabytes(disk + beside)
            );
            if let Some(time) = step_time.flatten() {
                println!(
                    "a step takes {} on this computer, reading included",
                    about(time)
                );
            }
        }
        if all > 0 {
            println!(
                "the weights download one file at a time, {} in all, and each file is deleted \
                 before the next one",
                crate::hub::megabytes(all)
            );
        }
        // Both read their files first. So a missing one is named before somebody
        // walks to the other computer, and does not use up the code.
        let link = match (hosts, joins) {
            (true, _) => Some(together::host(|to| say_join(path, args, to))?),
            (_, Some(to)) => Some(together::join(to)?),
            _ => None,
        };
        if link.is_some() {
            say!("the other computer is here");
        }
        // A pipe has no length.
        if let Some(log) = &report.log
            && log.metadata().is_ok_and(|m| m.is_file())
        {
            (log.set_len(0)).map_err(|e| format!("--log: {}", frugl_train::io_message(&e)))?;
        }
        let engine = if native {
            Engine::Native(&o, rows)
        } else if f32 {
            Engine::F32
        } else {
            Engine::F64
        };
        let split = Arc::<OnceLock<_>>::default();
        // A fine-tune shows the held-out loss of the model it starts from.
        // Both computers have to have the same of each of these.
        let same = [
            (frugl_train::PAIR_VERSION, env!("CARGO_PKG_VERSION").into()),
            (&format!("the program {path}"), sha256::text(src)),
            (
                "--budget or the free memory, which choose the optimizer states in int8",
                states.to_string(),
            ),
        ];
        if let Some(r) = &record {
            r.begin(t.checkpoint_bytes(Some(&states_have))?)?;
        }
        let state_path = record.as_ref().map(|r| |step| r.path(step));
        let state_told = record.as_ref().map(|r| |step, saved| r.told(step, saved));
        let states = record
            .as_ref()
            .zip(state_path.as_ref())
            .zip(state_told.as_ref());
        let run_options = frugl_train::RunOptions {
            states: states.map(|((r, path), told)| frugl_train::States {
                every: r.every,
                saves: &states_have,
                path,
                told,
            }),
            steps,
            seed: o.seed,
            eval_first: from.is_some() && check_step.is_none(),
            sample: (every_eval && sample > 0).then_some(&s),
            agents: agents.as_ref().map(|a| frugl_train::Agents(a)),
            parts,
            pair: link.map(|link| frugl_train::Pair {
                link: Arc::new(link),
                first: hosts,
                same: same.map(|(name, value)| (name.into(), value)).into(),
                rounding,
                split: split.clone(),
            }),
            ..Default::default()
        };
        // The last state of a record is the model too.
        let last = record.as_ref().map(|r| r.path(steps));
        let again = match save.or(last.as_deref()) {
            Some(load) => saved_next(path, &t, m, load, &o, no_text.is_none()),
            None => unsaved_next(path, args),
        };
        let adapter = save.filter(|p| p.ends_with("adapter_model.safetensors"));
        let again = match adapter.and_then(|_| crate::export::loops_note(path, src, m)) {
            Some(note) => format!("{again}\n{note}"),
            None => again,
        };
        let again = match &saves {
            Saves::Learned(l) if l.unnamed => {
                format!("{again}\n{}", crate::export::unnamed_note(path, m, None))
            }
            _ => again,
        };
        let program = path;
        let save = save.map(|path| Save {
            path,
            // A sealed run is one run from its start to its end.
            on: (!matches!(saves, Saves::Learned(_)) && sealed.is_none())
                .then(|| go_on(program, &options, path, &chosen)),
            split,
            saves,
            every: Duration::from_secs_f64(save_every.unwrap_or(SAVE_EVERY) * 60.0),
            older: Cell::new(
                path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
                    && !o.load.is_some_and(|l| frugl_train::same_file(l, path)),
            ),
            newer: Cell::new(false),
        });
        if let Some(s) = &save {
            status::saves(s.on.as_deref(), s.older.get());
        }
        let done = resume.as_ref().map_or(0, |r| r.step);
        // `--detach` shows the notes printed until `checked`.
        let past = past_end(m, done, done + steps);
        if let Some(note) = &past {
            say!("{note}");
        }
        // So `--detach` says that the run trains once the check is done.
        let check = |checking: Option<&frugl_train::Checking>| {
            check(checking)?;
            status::checked(done, done + steps);
            Ok(())
        };
        // A run whose loss breaks runs again from where it started.
        let start = || -> Result<Start, String> {
            let from = file.as_ref().map(|f| t.open_from(f));
            let resume = resumed.map(|p| t.open_checkpoint(p)).transpose()?;
            if let (Some(r), Some(p)) = (&resume, resumed)
                && r.step != done
            {
                return Err(format!("{} now holds step {}", p.display(), r.step));
            }
            Ok((from.transpose()?, resume))
        };
        let begin = (from, resume);
        let on = train_with(
            &t,
            &engine,
            built,
            (checking, check),
            run_options,
            begin,
            &start,
            &report,
            &s,
            save,
        )?;
        let put = ollama.as_ref().map(|(load, name)| {
            // Ctrl-C ends a run before its last step.
            let whole = frugl_train::steps_of(load) == Some(done + steps);
            into_ollama((path, src, given), load, name, whole)
        });
        let again = match (&ollama, &put) {
            (Some((load, _)), Some(Ok(next))) => {
                format!(
                    "score it: {}\n{next}",
                    saved_command("score", path, load, &o)
                )
            }
            _ => again,
        };
        let first = past.or(on.map(|on| format!("go on: {on}")));
        let again = first.map_or(again.clone(), |first| format!("{first}\n{again}"));
        say!("{again}");
        if let Some(r) = &record {
            say!("{}", r.finish(path)?);
        }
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
                _ if o.own_kernels => "own".to_string(),
                Some(Backend::Interp) | None if f32 => "interp-f32".to_string(),
                Some(Backend::Interp) | None => "interp-f64".to_string(),
                Some(b) => format!("{b:?}").to_lowercase(),
            } + &seal::rounding(args, &chosen);
            say!("{}", seal.result(src, c, &backend, val)?);
        }
        // Who waits for the end in `frugl status` then reads the output.
        status::done(Some(&again));
        // Last, so that a sealed run keeps its result.
        put.transpose().map(|_| ())
    })
}

/// Gives the model that a run saved to `load` to Ollama as `name` and returns
/// the line that comes next. If the run is not `whole`, that is the command
/// that gives it.
fn into_ollama(
    (path, src, m): (&str, &str, &Module),
    load: &Path,
    name: &str,
    whole: bool,
) -> Result<String, String> {
    let dir = dir_of(Path::new(path));
    // The files of an earlier run stay.
    let names = (2..).map(|n| format!("{name}-{n}"));
    let (out, file) = std::iter::once(name.to_string())
        .chain(names)
        .map(|n| ["gguf", "Modelfile"].map(|ext| dir.join(format!("{n}.{ext}"))))
        .find(|files| files.iter().all(|f| !f.exists()))
        .map(|[out, file]| (out, file))
        .expect("a free name");
    let command = format!(
        "frugl export {} --merge-lora --ollama -o {}",
        shell_arg(&dir.display().to_string()),
        shell_arg(&out.display().to_string())
    );
    if !whole {
        return Ok(format!("give it to Ollama: {command}"));
    }
    let [load, out, modelfile] = [load, &out, &file].map(|p| p.display().to_string());
    // As `--ollama` writes it, without its wait for a score.
    let args = [
        "--load",
        &load,
        "--merge-lora",
        "--gguf",
        "--weights",
        "q4",
        "--modelfile",
        &modelfile,
        "-o",
        &out,
    ];
    crate::export::export(path, src, m, &args.map(String::from)).map_err(|e| {
        format!("{e}\nThe training is saved. This gives it to Ollama:\n  {command}")
    })?;
    Ok(crate::export::ollama::load(name, &file))
}

/// A budget that a run chose for the memory that is there: the option that gives
/// the same and its bytes.
pub type Chosen = (&'static str, u64);

/// The value of --save-every.
fn minutes(v: Option<&String>) -> Result<f64, String> {
    v.and_then(|v| v.parse().ok())
        .filter(|m| *m > 0.0 && *m <= 1e6)
        .ok_or_else(|| "--save-every needs a number of minutes, such as 5 or 0.5".into())
}

/// The command that goes on with a run of program `path` with `options`, each
/// with its values, from the checkpoint `save`, without the number of steps
/// that are left. The log of the run stays, so the new one goes to another
/// file. The command names the budget that the run chose, if it did.
fn go_on(path: &str, options: &[&[String]], save: &Path, chosen: &[Chosen]) -> String {
    let mut command = format!("frugl train {}", shell_arg(path));
    for o in options {
        match (o[0].as_str(), o.get(1)) {
            ("--steps" | "--load" | "--join", _) => {}
            ("--budget", _) if !chosen.is_empty() => {}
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
    for (option, bytes) in chosen {
        command += &format!(" {option} {bytes}");
    }
    format!(
        "{command} --load {}",
        shell_arg(&save.display().to_string())
    )
}

/// `command` with the cut `parts` that the computers of its run agreed on. It
/// makes the same steps only with it.
fn with_parts(command: String, parts: Option<[usize; 2]>) -> String {
    match parts {
        Some([a, b]) if command.starts_with("frugl ") && !command.contains(" --parts ") => {
            format!("{command} --parts {a},{b}")
        }
        _ => command,
    }
}

/// The command that checks every value of step `k` of a run of program `path`
/// with `options`, each with its values. It goes on from the checkpoint
/// `from` if there is one. The command names the budget that the run chose, if
/// it did.
fn check_command(
    path: &str,
    options: &[&[String]],
    k: u64,
    from: Option<&Path>,
    chosen: &[Chosen],
) -> String {
    let mut command = format!("frugl train {}", shell_arg(path));
    for o in options {
        match o[0].as_str() {
            "--save" | "--save-every" | "--detach" | "--log" | "--sealed" | "--test" | "--host"
            | "--join" => {}
            "--load" if from.is_some() => {}
            "--budget" if !chosen.is_empty() => {}
            _ => o
                .iter()
                .for_each(|a| command += &format!(" {}", shell_arg(a))),
        }
    }
    for (option, bytes) in chosen {
        command += &format!(" {option} {bytes}");
    }
    if let Some(from) = from {
        command += &format!(" --load {}", shell_arg(&from.display().to_string()));
    }
    format!("{command} --check-step {k}")
}

/// How to check step `k` of a run that saves to `file`, which has whether a
/// run can go on from it and whether this one started from it. The run saved
/// step `kept` on its way and, if `ended`, the model at its end. `check`
/// gives the command.
fn check_from(
    k: u64,
    file: Option<(&Path, bool, bool)>,
    (kept, ended): (Option<u64>, bool),
    check: &dyn Fn(u64, Option<&Path>) -> String,
) -> String {
    match file {
        Some((path, true, _)) if !ended && kept.is_some_and(|n| n < k) => check(k, Some(path)),
        Some((path, _, true)) if ended || kept.is_some() => format!(
            "start again from a copy of {} from before this run, which saved over it",
            path.display()
        ),
        _ => check(k, None),
    }
}

/// The step before the two that frugl checks to find what broke step `k` of
/// a run that started after step `done`.
fn before(k: u64, done: u64) -> u64 {
    k.saturating_sub(2).max(done)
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

/// What a run says that did not take a faster step, which keeps `keeps` bytes of
/// the computer's `memory` in use.
fn slower_for_memory(keeps: u64, memory: u64) -> String {
    format!(
        "a faster step would keep {} in the computer's memory, which is more than 3/4 of its {}",
        frugl_plan::fmt_bytes(keeps),
        frugl_plan::fmt_bytes(memory)
    )
}

/// Why the steps on `devices` GPUs cannot run if each keeps `waits` bytes in
/// the computer's `memory` and loads all its `weights` there before the GPU has them,
/// if that is too little. Without this the system stops frugl in the first
/// step.
fn too_much_waits(waits: u64, weights: u64, devices: usize, memory: u64) -> Option<String> {
    let [waits, weights] = [waits, weights].map(|b| b * devices as u64);
    let fewer = match devices {
        // What the system and the run itself take stays free.
        1 if weights == 0 => format!(
            ", or --host-memory {}MiB, which reads what has no room from the disk",
            (memory / 4 * 3) >> 20
        ),
        // Two GPUs split the step.
        1 => String::new(),
        _ => ", or --devices 1 for the memory of one GPU".into(),
    };
    let next_to = match weights {
        0 => String::new(),
        w => format!(
            ", next to {} of weights until the GPU has them,",
            frugl_plan::fmt_bytes(w)
        ),
    };
    (waits + weights >= memory).then(|| {
        format!(
            "the step does not fit: it keeps {} in the computer's memory{next_to} and the \
             computer has {}. Write a larger --budget, which keeps more on the GPU{fewer}",
            frugl_plan::fmt_bytes(waits),
            frugl_plan::fmt_bytes(memory)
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
            let chats = c.conversations.iter().map(|c| &c.messages[..]);
            format!("talk to it: {}", chat_command(path, load, o, chats))
        }
        frugl_train::Source::Prompts(p) => {
            let chats = p.prompts.iter().map(|p| &p.messages[..]);
            format!("talk to it: {}", chat_command(path, load, o, chats))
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
    // `frugl predict` answers only texts.
    let shown = match &t.sources[0].1 {
        frugl_train::Source::Chats(c) => {
            (c.conversations.iter()).any(|c| c.messages.iter().any(|m| !m.pictures.is_empty()))
        }
        _ => false,
    };
    match score::can_score(t, m) && (text || !written) {
        true if written && !shown => format!(
            "score it: {}\nlet it answer a file of new texts: {} new.txt -o answers.csv\n{next}",
            command("score"),
            command("predict")
        ),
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
    let args = together::without_code(args.iter().cloned());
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
fn system_option<'a>(chats: impl Iterator<Item = &'a [frugl_train::Message]>) -> String {
    match shared_system(chats) {
        Some(s) => format!(" --system {}", shell_arg(&s)),
        None => String::new(),
    }
}

/// The command that talks to the model that a run of program `path` with the
/// options `o` saved to `load`, with the system message of all of `chats`.
pub fn chat_command<'a>(
    path: &str,
    load: &Path,
    o: &Common,
    chats: impl Iterator<Item = &'a [frugl_train::Message]>,
) -> String {
    let command = saved_command("chat", path, load, o);
    // With a folder it finds the message there.
    match command.contains(" --load ") {
        true => command + &system_option(chats),
        false => command,
    }
}

/// The `frugl {cmd}` command for the model that a run of program `path` with
/// the options `o` saved to `load`.
pub fn saved_command(cmd: &str, path: &str, load: &Path, o: &Common) -> String {
    let pictures =
        match ["chat", "score"].contains(&cmd) && o.image_tokens != crate::pictures::TOKENS {
            true => format!(" --image-tokens {}", o.image_tokens),
            false => String::new(),
        };
    if o.data.is_none()
        && let Some(short) = folder::command(cmd, path, load, o.tokenizer)
    {
        return short + &pictures;
    }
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
    command + &pictures
}

/// What a run reports besides the losses it prints.
struct Report<'a> {
    /// The program and its text.
    path: &'a str,
    src: &'a str,
    /// The command that checks every value of a step, from the checkpoint
    /// that it gets if there is one.
    check: &'a dyn Fn(u64, Option<&Path>) -> String,
    /// The file that the run starts from.
    load: Option<&'a Path>,
    /// The step that --check-step names.
    check_step: Option<u64>,
    /// The steps before those whose time it prints on its own.
    warmup: u64,
    /// The file of `--log`, which gets a JSON line for each step.
    log: Option<std::fs::File>,
    /// The last step that was evaluated and its held-out loss.
    last_val: std::cell::Cell<Option<(u64, f64)>>,
}

impl Report<'_> {
    /// Writes the line of a step that ended after `time`. A log that
    /// cannot be written does not end the run.
    fn log(&self, l: &frugl_train::Log, ran: bool, time: Duration) {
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
        // What a step with a reward did before it trained.
        let replies = l.grpo.as_ref().map_or(String::new(), |g| {
            format!(
                ",\"reward\":{},\"reply_tokens\":{},\"writing\":{:.3},\"scoring\":{:.3}",
                num(Some(g.reward)),
                g.length,
                g.writing.as_secs_f64(),
                g.scoring.as_secs_f64()
            )
        });
        let named: Vec<String> = (l.named.iter())
            .map(|(n, v)| format!("\"{n}\":{}", num(Some(*v))))
            .collect();
        let named = match named.is_empty() {
            true => String::new(),
            false => format!(",\"named\":{{{}}}", named.join(",")),
        };
        let line = format!(
            "{{\"step\":{},\"loss\":{},\"val\":{},\"seconds\":{:.3}{replies}{named}}}\n",
            l.step,
            num(ran.then_some(l.loss)),
            num(l.val),
            time.as_secs_f64()
        );
        if let Err(e) = file.write_all(line.as_bytes()) {
            interrupt::tell(&format!("note: --log: {}", frugl_train::io_message(&e)));
        }
    }
}

/// In the line that says that a run waits until it can save.
pub const ONLY_IN_MEMORY: &str = "The trained model is only in memory";

/// Where a run saves the trained model, what of it and how often on its way.
struct Save<'a> {
    path: &'a Path,
    saves: Saves,
    every: Duration,
    /// The command of [`go_on`], if a run can go on from the file.
    on: Option<String>,
    /// The cut of a step that this run agreed on with another computer.
    split: Arc<OnceLock<[usize; 2]>>,
    /// Whether the file has the model of a run that this one does not go on
    /// from. Only the last step of this run replaces it, and only if it says
    /// that it has no more steps than this run.
    older: Cell<bool>,
    /// Whether it can have the model of a run that began after this one, in a
    /// new folder with the name of the one that this run began in.
    newer: Cell<bool>,
}

impl Save<'_> {
    /// Gives the model of another run a name of its own before this run saves
    /// to the file. The `last` step of this run replaces one from before it.
    fn put_aside(&self, last: bool) -> Result<(), String> {
        if status::keep_place(self.path)? {
            self.newer.set(true);
        }
        if !self.newer.get() && (last || !self.older.get()) {
            return Ok(());
        }
        if self.path.exists() {
            self.rename()?;
        }
        self.newer.set(false);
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
            let old = config(self.path, "");
            if !old.is_symlink()
                && let Ok(text) = std::fs::read(old)
            {
                let _ = frugl_train::write_own(&config(&new, number), &text);
            }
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

    /// Saves the model of a run that ended after step `last` of `end` with
    /// `write`. A model of another run that has more steps keeps a name, since
    /// somebody who forgets `--load` would lose it. This is the only copy of
    /// the last steps, so if that fails it waits until the file can be written
    /// or somebody gives it up. `failed` is why the run ended, if it had to.
    fn at_end(
        &self,
        last: u64,
        end: u64,
        failed: Option<&str>,
        mut write: impl FnMut() -> Result<(), String>,
    ) -> Result<(), String> {
        let mut told = false;
        let why = failed.map_or(String::new(), |f| format!("{f}\n"));
        loop {
            self.make_folder();
            // A pipe is never older, and asking it for a step would hang. A
            // file that does not say its steps may have more.
            let more =
                self.older.get() && frugl_train::steps_of(self.path).is_none_or(|step| step > last);
            let ready = self.put_aside(last >= end && !more);
            let Err(e) = ready.and_then(|()| write()) else {
                return Ok(());
            };
            // Another error than one of the file does not go away and a pipe
            // that nobody reads stays so.
            let device = self.path.metadata().is_ok_and(|m| !m.is_file());
            let file = e.starts_with(&self.path.display().to_string());
            if device || !file || interrupt::unread() {
                return Err(match failed {
                    Some(_) => format!("{why}The steps before are lost: {e}"),
                    None => e,
                });
            }
            // Before the text, which says that `kill` works. Again in each round,
            // since a Ctrl-C at the same moment can undo it.
            interrupt::end_on_kill();
            if !std::mem::replace(&mut told, true) {
                let up = match (std::env::var_os(interrupt::APP), cfg!(unix)) {
                    (Some(_), _) => "Stop".into(),
                    (None, true) => format!("Ctrl-C twice or `kill {}`", std::process::id()),
                    (None, false) => "Ctrl-C twice".into(),
                };
                interrupt::tell(&format!(
                    "{why}warning: {e}. {ONLY_IN_MEMORY} now. frugl tries to save it every 10 \
                     seconds, so make room on the disk or make the folder writable. {up} gives it up"
                ));
            }
            std::thread::sleep(Duration::from_secs(10));
        }
    }

    /// The file has the model after step `step` of `last`. Returns the command
    /// that goes on from there if the run ends there and that is not its end.
    fn saved(&self, step: u64, last: u64) -> Option<String> {
        status::saved(self.on().as_deref());
        interrupt::release();
        self.rest(step, last)
    }

    /// The command that goes on from the file, with the cut of a step.
    fn on(&self) -> Option<String> {
        let on = self.on.clone()?;
        Some(with_parts(on, self.split.get().copied()))
    }

    /// The command for the steps after `step` up to `last`, if some are left.
    fn rest(&self, step: u64, last: u64) -> Option<String> {
        let on = self.on().filter(|_| step < last)?;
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
    /// The C, Metal or CUDA backend, with the replies it draws at once.
    Native(&'a Common<'a>, Option<frugl_train::Replies>),
}

/// What the check of a step with `o` on `devices` GPUs runs of the plan, and
/// what of the step it does not run. `compiled` says that it ran C code.
fn what_ran(o: &Common, devices: usize, compiled: bool) -> &'static str {
    match o.device() {
        _ if o.backend == Some(Backend::Interp) => " and the plan",
        Device::Cpu if o.own_kernels => ", the plan and frugl's own kernels",
        Device::Cpu => ", the plan and its C code at -O0 with the portable GEMM",
        Device::Metal if !compiled => " and the plan, but not the Metal kernels",
        Device::Metal => {
            ", the plan and its C code at -O0 with the portable GEMM, but not the Metal kernels"
        }
        Device::Vulkan => ", the plan and its kernels on the graphics card",
        _ if devices > 1 => {
            " of one GPU and the plan, but not the CUDA kernels and how the GPUs add up their \
             gradients"
        }
        _ => " and the plan, but not the CUDA kernels",
    }
}

/// Prints what the check of the program `src` at `path`, planned as `fit`,
/// covered, which `ran` ends. A step that is wrong is an error, so that no run
/// trains with it.
fn say_checked(
    path: &str,
    src: &str,
    fit: &frugl_plan::Fit,
    ran: impl Fn(bool) -> &'static str,
    checked: Result<frugl_train::Checked, frugl_train::Wrong>,
) -> Result<(), String> {
    use frugl_train::Wrong;
    let wrong = match checked {
        Ok(c) => {
            say!(
                "checked on a small copy of the program{}: {} of {} gradients, the updates{}",
                if c.before { " by an earlier run" } else { "" },
                c.gradients,
                c.trained,
                ran(c.compiled)
            );
            return Ok(());
        }
        Err(Wrong::Unchecked(e)) => {
            interrupt::tell(&format!(
                "note: frugl could not check its work on this program: {e}"
            ));
            return Ok(());
        }
        Err(wrong) => wrong,
    };
    let at = wrong.param().and_then(|p| param_place(src, p));
    let at = at.map_or(path.to_string(), |(line, col)| {
        format!("{path}:{line}:{col}")
    });
    let instead = match &wrong {
        Wrong::Compiled { .. } => "To train in the interpreter use --backend interp. ",
        Wrong::Planned { .. } if fit.describe().is_some() => {
            "To train without the plan that saves memory use --budget none. "
        }
        _ => "",
    };
    Err(format!(
        "{at}: frugl compiled this program wrong, so it did not train: {wrong}. {instead}To train \
         without this check use --no-check. This is a bug in frugl and not in your program. \
         Please report it with the program at https://github.com/ambujone/frugl/issues"
    ))
}

/// The line and column of the declaration of `param` in `src`.
fn param_place(src: &str, param: &str) -> Option<(usize, usize)> {
    let program = frugl_front::parse(src).ok()?;
    let params = program.items.iter().filter_map(|i| match i {
        frugl_front::Item::Model(m) => Some(&m.params),
        _ => None,
    });
    let found = params.flatten().find(|p| p.name.name == param)?;
    Some(frugl_front::line_col(src, found.name.span.lo as usize))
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
    (mut checking, check): (
        Option<frugl_train::Checking>,
        impl FnOnce(Option<&frugl_train::Checking>) -> Result<(), String>,
    ),
    mut o: frugl_train::RunOptions,
    (from, resume): Start,
    start: &dyn Fn() -> Result<Start, String>,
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
        (frugl_train::Source::Chats(c), _) => {
            let (n, k) = c.rows.counts();
            let (rows, what) = match c.paired {
                true => (c.rows.len() / 2, "preference pairs"),
                false => (c.rows.len(), "conversations"),
            };
            format!("{rows} {what}, {n} tokens with {k} in replies")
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
            let (n, what) = match &t.grpo {
                Some(g) if g.agent.is_some() => (g.group, "runs of the agent for"),
                _ => (b as u64, "replies to"),
            };
            format!("{} prompts, {n} {what} each", p.prompts.len())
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
        // The rejected reply of a pair may be empty.
        let good = c.conversations.iter().step_by(if c.paired { 2 } else { 1 });
        let silent = |m: &frugl_train::Message| {
            m.role == frugl_train::Role::Assistant
                && m.learned
                && m.content.trim().is_empty()
                && m.tool_calls.is_empty()
        };
        let empty: Vec<usize> = good
            .filter(|c| c.messages.iter().any(silent))
            .map(|c| c.line)
            .filter(|l| c.dropped.binary_search(l).is_err())
            .collect();
        if !empty.is_empty() {
            say!(
                "{}: {} of {all} {what} teach an empty reply (lines {}). Take them out if the \
                 model has to answer",
                c.file,
                empty.len(),
                first_lines(&empty)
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
        Engine::Native(o, rows) => {
            let (c, start) = match built {
                Some(Built { job, start }) => {
                    let c = job.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                    (c?, start)
                }
                None => (o.build(t, *rows)?, Instant::now()),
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
                Device::Vulkan => {
                    let card = frugl_train::check_vulkan()?;
                    format!("{}, driver {}", card.name, card.driver)
                }
                _ => c.gemm.describe(),
            };
            // Evaluation and sampling run in the step's arena and may need
            // more memory than the step.
            let mut arena = frugl_plan::fmt_bytes(c.step_arena_bytes as u64);
            let all = c.arena_bytes - c.host_bytes;
            if all > c.step_arena_bytes {
                arena += &format!(", {} with evaluation", frugl_plan::fmt_bytes(all as u64));
            }
            let took = start.elapsed().as_secs_f64();
            if o.own_kernels {
                say!(
                    "step ready on frugl's own kernels in {took:.2} s, arena {arena}, GEMM: {gemm}"
                );
            } else {
                say!(
                    "{} step {how} in {took:.2} s, arena {arena}, GEMM: {gemm}",
                    step_name(c.device),
                );
            }
            if o.misses_blas(c.device, &c.gemm) {
                say!(
                    "no OpenBLAS found, so large models train slower. Install it to speed them \
                     up (libopenblas-dev on Debian and Ubuntu)"
                );
            }
            Some(c)
        }
        _ => None,
    };
    if let (Some(c), Some(pair)) = (&compiled, &mut o.pair) {
        let (system, chip) = (std::env::consts::OS, std::env::consts::ARCH);
        let gemm = c.gemm.describe();
        pair.rounding += &format!("{} with {gemm} on {system} {chip}", step_name(c.device));
    }
    if let Some(checking) = &mut checking {
        checking.look_up(compiled.as_ref().map_or(0, |c| c.code()));
    }
    check(checking.as_ref())?;
    // A run that is held to a budget has no room for what planning took.
    drop(checking);
    frugl_train::trim_heap();
    if let Some(c) = &compiled {
        c.load_text(t, &o)?;
    }
    // The compiled step takes the params from their file a piece at a time.
    // The interpreter takes them from memory.
    let (from, resume) = match engine {
        Engine::Native(..) => (from, resume),
        _ => {
            o.from = from.map(|p| p.read_all()).transpose()?;
            o.resume = resume.map(|r| r.read()).transpose()?;
            (None, None)
        }
    };
    // This takes longer than many steps.
    if o.eval_first && t.eval.is_some() {
        interrupt::tell("evaluating the model before the first step");
    }
    // Only for a person who watches, and only once nothing can stop the start.
    if let Engine::Native(c, _) = engine
        && c.may_try_card
        && o.pair.is_none()
        && std::io::IsTerminal::is_terminal(&std::io::stderr())
    {
        interrupt::tell(
            "note: this runs on the processor. To try the graphics card add --backend vulkan",
        );
    }
    say!(
        "step  loss{}",
        if t.grpo.is_some() { "     reward" } else { "" }
    );
    let last = done + o.steps;
    let every = o.steps.div_ceil(20);
    // A run that saves what it learned can end early and keep it.
    // One with an agent has processes to stop.
    let agent = t.grpo.as_ref().is_some_and(|g| g.agent.is_some());
    o.stop = match save.is_some() {
        true => Some(interrupt::catch()),
        false => agent.then(interrupt::catch_unsaved),
    };
    // The step that the run saved last on its way.
    let kept = Cell::new(None);
    let failing = Cell::new(false);
    let told = |step: u64, saved: Result<(), String>| {
        let Some(s) = &save else { return };
        match saved {
            Ok(()) => {
                status::saved(s.on().as_deref());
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
        s.put_aside(false)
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
    // How long the steps wrote replies and how long they waited for rewards.
    let waits = Cell::new([Duration::ZERO; 2]);
    // Whether the last loss was finite, so that the step whose loss breaks
    // is printed.
    let finite = Cell::new(true);
    // The first step and when it ended, until the time left was printed.
    let first = Cell::new(None);
    let untold = Cell::new(true);
    let log = |l: &frugl_train::Log| {
        report.log(l, t.grpo.is_some() || t.has_loss(l.step), wall.elapsed());
        status::step(l.step, l.loss);
        if l.step > 0 {
            tokens.borrow_mut().push(l.tokens);
        }
        if let Some(g) = &l.grpo {
            ties.borrow_mut().push(g.tied.clone());
            let mut r = range.borrow_mut();
            *r = (r.0.min(g.range.0), r.1.max(g.range.1));
            let [writing, scoring] = waits.get();
            waits.set([writing + g.writing, scoring + g.scoring]);
        }
        if let (Some(v), Some(_)) = (l.val, &t.grpo) {
            vals.borrow_mut().push((l.step, v));
        }
        let k = l.step - done;
        let val = match &t.grpo {
            Some(_) => l.val.map(|v| format!("  val reward {v:.4}")),
            None => l.val.map(|v| format!("  val {v:.4}")),
        };
        let named = l.named.iter().map(|(n, v)| format!("  {n} {v:.4}"));
        let val = val.into_iter().chain(named).collect::<String>();
        if l.step == 0 {
            say!("{:4}        {val}", 0);
        } else if k == 1
            || k.is_multiple_of(every)
            || l.step == last
            || l.val.is_some()
            || (t.grpo.is_none() && finite.replace(l.loss.is_finite()) && !l.loss.is_finite())
        {
            match &l.grpo {
                Some(g) => say!(
                    "{:4}  {:.4}  {:.4}  {} of {} groups tied, {:.1} tokens a {}{val}",
                    l.step,
                    l.loss,
                    g.reward,
                    g.tied.len(),
                    t.accumulate,
                    g.length,
                    if t.grpo.as_ref().is_some_and(|g| g.agent.is_some()) {
                        "run"
                    } else {
                        "reply"
                    }
                ),
                None if t.has_loss(l.step) => say!("{:4}  {:.4}{val}", l.step, l.loss),
                None => say!("{:4}  -{val}", l.step),
            }
        }
        if let Some(text) = &l.sample {
            for line in format!("{}{text}", s.prompt).lines() {
                let line = format!("      | {line}");
                say!("{}", crate::for_stdout(line.trim_end()));
            }
        }
        if l.step > 0 && untold.get() {
            let (from, start) = first.get().unwrap_or((l.step, Instant::now()));
            first.set(Some((from, start)));
            if let Some(line) = time_left(l.step - from, last - l.step, start.elapsed()) {
                untold.set(false);
                interrupt::tell(&line);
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
    // A run whose params broke runs again to find where.
    let broken = |steps: usize, found: Found| {
        let path = save.as_ref().map(|s| s.path);
        broken_error(
            done + steps as u64,
            path,
            kept.get(),
            &told_break(found, report),
        )
    };
    let seed = o.seed;
    // The last save is nearer to the break than the start of the run. The
    // save at the end of the run is past the break.
    let saved_end = Cell::new(false);
    let check = |k: u64| {
        let same = |s: &Save| (report.load).is_some_and(|l| frugl_train::same_file(l, s.path));
        let file = (save.as_ref()).map(|s| (s.path, s.on.is_some(), same(s)));
        check_from(k, file, (kept.get(), saved_end.get()), report.check)
    };
    let broke = Broke {
        seed,
        done,
        losses: &[],
        wall: Duration::ZERO,
        stop: o.stop,
        parts: o.parts,
        check: &check,
    };
    let mut on = None;
    let mut spent = Vec::new();
    macro_rules! interpreted {
        ($float:ty) => {{
            let again = |o| {
                let run = t.run::<$float>(started(o, start()?)?, |_| {})?;
                Ok((run.losses, run.env))
            };
            let run = t.run::<$float>(o, log).map_err(failed)?;
            if let Some(k) = report.check_step {
                let (env, losses) = (run.env, run.losses);
                return Err(check_step(t, env, &broke, k, losses, report, again));
            }
            let broke = Broke {
                losses: &run.losses,
                wall: wall.elapsed(),
                ..broke
            };
            if t.is_broken(&run.env) {
                drop(run.env);
                let found = find_break(t, &broke, report, again);
                return Err(broken(run.times.len(), found));
            }
            let (wall, last) = (wall.elapsed(), done + run.times.len() as u64);
            if let Some(save) = &save {
                save.at_end(last, end, run.failed.as_deref(), || {
                    t.save_env(run.env.clone(), &save.saves, save.path, last)
                })?;
                saved_end.set(true);
                on = save.saved(last, end);
            }
            let text = (sample(last) && run.failed.is_none()).then(|| t.sample(&run.env, s));
            let stuck = t.stuck(&run.env);
            drop(run.env);
            warn_break(t, &broke, report, again);
            if let Some(says) = stuck.and_then(|s| says_stuck(t, &broke, s, again)) {
                interrupt::tell(&says);
            }
            (run.times, wall, text, last, run.failed)
        }};
    }
    let (times, wall, sampled, last, failed) = match (engine, &compiled) {
        (Engine::Native(..), Some(c)) => {
            // Sampling and saving read the trained params and optimizer
            // state where the step left them, so the params are not held
            // twice and int8 state is never all held as f32.
            let run_c = |o, log: &mut dyn FnMut(&frugl_train::Log), start: Start| match start {
                (Some(params), _) => t.train_from(c, params, o, log),
                (_, Some(ck)) => t.resume_from(c, ck, o, log),
                _ => t.train_c(c, o, log),
            };
            let again = |o| {
                let run = run_c(o, &mut |_| {}, start()?)?;
                Ok((run.losses.clone(), run.into_run().env))
            };
            let mut log = log;
            let mut run = run_c(o, &mut log, (from, resume)).map_err(failed)?;
            let losses = std::mem::take(&mut run.losses);
            if let Some(k) = report.check_step {
                let env = run.into_run().env;
                return Err(check_step(t, env, &broke, k, losses, report, again));
            }
            let broke = Broke {
                losses: &losses,
                wall: wall.elapsed(),
                parts: run.parts(),
                ..broke
            };
            if run.is_broken() {
                let steps = run.times.len();
                drop(run);
                let found = find_break(t, &broke, report, again);
                return Err(broken(steps, found));
            }
            spent = run.spent();
            let last = done + run.times.len() as u64;
            if let Some(save) = &save {
                let failed = run.failed.clone();
                save.at_end(last, end, failed.as_deref(), || {
                    run.save_as(&save.saves, save.path, last)
                })?;
                saved_end.set(true);
                on = save.saved(last, end);
            }
            let text = (sample(last) && run.failed.is_none()).then(|| run.sample(s));
            let ran = (std::mem::take(&mut run.times), run.wall, text, last);
            let failed = run.failed.take();
            let stuck = run.stuck().map(str::to_string);
            drop(run);
            warn_break(t, &broke, report, again);
            if let Some(says) = stuck.and_then(|s| says_stuck(t, &broke, &s, again)) {
                interrupt::tell(&says);
            }
            (ran.0, ran.1, ran.2, ran.3, failed)
        }
        (Engine::F32, _) => interpreted!(f32),
        _ => interpreted!(f64),
    };
    let steps = times.len();
    let tokens = tokens.take();
    let secs = times.iter().sum::<Duration>().as_secs_f64();
    say!(
        "{steps} steps in {secs:.2} s ({:.2} s with evaluation), {:.0} {read}/s",
        wall.as_secs_f64(),
        tokens.iter().sum::<usize>() as f64 / secs
    );
    if t.grpo.is_some() {
        let [writing, scoring] = waits.get().map(|d| d.as_secs_f64());
        say!("the steps also wrote replies for {writing:.2} s and scored them for {scoring:.2} s");
    }
    let warmup = report.warmup;
    let timed = times.get(warmup as usize..).unwrap_or_default();
    if warmup > 0 && !timed.is_empty() {
        let secs = timed.iter().sum::<Duration>().as_secs_f64();
        say!(
            "after {warmup} warmup steps: {} steps in {secs:.3} s, {:.3} ms/step, {:.0} {read}/s",
            timed.len(),
            1000.0 * secs / timed.len() as f64,
            tokens[warmup as usize..].iter().sum::<usize>() as f64 / secs
        );
    }
    if !spent.is_empty() {
        say!("{}", profile::table(report.src, &spent));
    }
    let (low, high) = range.take();
    // A loss of the rewards themselves learns from groups that tie.
    if !t.reads_rewards()
        && let Some(line) = tied_line(&ties.take(), t.accumulate, low)
    {
        say!("{line}");
    }
    if let Some(line) = fell_line(&vals.take(), done, high - low, val_replies(t)) {
        say!("{line}");
    }
    if let Some(Ok(text)) = &sampled {
        say!("sample at temperature {}:", s.temperature);
        say!("{}{}", s.prompt, crate::for_stdout(text));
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
                say!("saved {what} to {path}. The model is ready to use");
            }
        }
    }
    // A text that fails takes nothing from a run that is saved.
    match (sampled, file) {
        (Some(Err(e)), Some(_)) => {
            interrupt::tell(&format!("note: the run ends without its sample: {e}"))
        }
        (Some(Err(e)), None) => return Err(e),
        _ => {}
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

/// The error of a run whose params broke by step `step` and that would have
/// saved to `save`, where it saved step `kept` on its way.
fn broken_error(step: u64, save: Option<&Path>, kept: Option<u64>, hint: &str) -> String {
    let kept = save.map_or(String::new(), |p| match (kept, p.exists()) {
        (Some(k), _) => format!(" {} has step {k}.", p.display()),
        (None, true) => format!(" {} still has the model from before.", p.display()),
        (None, false) => format!(" Nothing was saved to {}.", p.display()),
    });
    format!(
        "the params are NaN or infinite after step {step} and no later step can repair \
         them.{kept} {hint}"
    )
}

/// What to try when frugl cannot say where a run broke.
const TRY: &str = "Try a smaller lr, and look for a log or a division that can get a 0";

/// The params a run starts from, or the checkpoint it resumes.
type Start = (Option<frugl_train::Params>, Option<frugl_train::Resume>);

/// `o` with the values of `start` to begin from, as the interpreter takes
/// them.
fn started(
    mut o: frugl_train::RunOptions<'_>,
    (from, resume): Start,
) -> Result<frugl_train::RunOptions<'_>, String> {
    o.from = from.map(|p| p.read_all()).transpose()?;
    o.resume = resume.map(|r| r.read()).transpose()?;
    Ok(o)
}

/// How long frugl looks for the line that broke a run unless --check-step
/// asks for it, and how many bytes of values it holds for that.
const LOOK: Duration = Duration::from_secs(120);
const LOOK_BYTES: u64 = 2 << 30;

/// A run whose loss broke.
#[derive(Clone, Copy)]
struct Broke<'a> {
    seed: u64,
    /// The steps before the run.
    done: u64,
    losses: &'a [f64],
    /// The time of the run.
    wall: Duration,
    /// Whether somebody told the run to end.
    stop: Option<&'a AtomicBool>,
    /// The batches of each part of a step, if the run cut it in two.
    parts: Option<[usize; 2]>,
    /// The command that looks at step `k` for as long as it takes.
    check: &'a dyn Fn(u64) -> String,
}

impl<'a> Broke<'a> {
    /// The options that run the steps up to `to` again.
    fn steps(&self, to: u64) -> frugl_train::RunOptions<'a> {
        frugl_train::RunOptions {
            steps: to - self.done,
            seed: self.seed,
            stop: self.stop,
            parts: self.parts,
            ..Default::default()
        }
    }
}

/// What frugl can say about a run whose loss broke: the place in the
/// program if it found it, and the end of the error.
struct Found {
    place: Option<frugl_front::Diagnostic>,
    says: String,
}

/// Finds where the first step of `run` whose loss is not finite broke, or the
/// last step of a run that broke its params with a finite loss, if that takes
/// less than [`LOOK`]. If not it says what the losses and the data tell and
/// which command finds the line. `again` runs the first steps of the run with
/// the options it gets, from where the run started, and gives their losses and
/// the params and optimizer state they end with.
fn find_break<'a, F: frugl_interp::Float>(
    t: &frugl_train::Trainer,
    run: &Broke<'a>,
    report: &Report,
    again: impl Fn(frugl_train::RunOptions<'a>) -> Result<(Vec<f64>, Env<F>), String>,
) -> Found {
    let done = run.done;
    let only = |says: String| Found { place: None, says };
    // A GRPO step whose groups all tied has a NaN loss.
    let first = run.losses.iter().position(|l| !l.is_finite());
    let what = if first.is_some() { "loss" } else { "model" };
    let last = || run.losses.len().checked_sub(1);
    let Some(n) = first.or_else(last).filter(|_| t.grpo.is_none()) else {
        return only(TRY.into());
    };
    let losses = &run.losses[..=n];
    let mut k = done + losses.len() as u64;
    // The steps before the two that are checked run as they ran.
    let mut from = before(k, done);
    // What there is to say without the line.
    let last = k;
    let seen = |why: String| {
        let mut seen = t.seen(run.seed, last, losses);
        if seen.is_empty() {
            seen.push(TRY.into());
        }
        format!("{}. {why}", seen.join(". "))
    };
    // And how to find it.
    let look = |why: String, k: u64| {
        format!(
            "{}. To find the line: {}",
            seen(why),
            with_parts((run.check)(k), run.parts)
        )
    };
    let without = |why| only(look(why, last));
    let (check, bytes) = t.explain_cost::<F>(from, k);
    let share = (from - done) as f64 / run.losses.len() as f64;
    let whole = run.wall.mul_f64(share) + check;
    if whole > LOOK || bytes > LOOK_BYTES {
        return without(format!(
            "The {what} broke at step {k}, and to look for the line in it takes {}",
            about(whole)
        ));
    }
    if whole > Duration::from_secs(5) {
        interrupt::tell(&format!(
            "the {what} broke at step {k}, looking for the line that did it, which takes {}",
            about(whole)
        ));
    }
    let start = Instant::now();
    let steps = |to: u64| run.steps(to);
    let (ran, mut env) = match again(steps(from)) {
        Ok(ran) => ran,
        Err(e) => return without(format!("The steps before step {k} did not run again: {e}")),
    };
    let ended = || run.stop.is_some_and(|s| s.load(Ordering::Relaxed)) || start.elapsed() > LOOK;
    // Where a GPU adds in another order each time, the step that runs again
    // is not the one that broke.
    let bits = |v: &[f64]| v.iter().map(|l| l.to_bits()).collect::<Vec<_>>();
    if bits(&ran) != bits(&losses[..(from - done) as usize]) && !ended() {
        return without(format!(
            "The steps before step {k} gave other losses when they ran again, so frugl names no \
             line"
        ));
    }
    // A param can break in a step whose loss stays finite for many more. Then
    // the search halves the steps before until it has the one that did it.
    if t.is_broken(&env) {
        let go = |mid: u64| {
            let share = (mid - done) as f64 / run.losses.len() as f64;
            let late = start.elapsed() + run.wall.mul_f64(share) + check > LOOK;
            match late || ended() {
                true => Err("The search for the line ended early".to_string()),
                false => Ok(()),
            }
        };
        let broke = match first_broken(run, from, &again, |env| t.is_broken(env), go) {
            Ok(broke) => broke,
            Err((broke, e)) => {
                let why = format!("The params broke by step {broke}. {e}");
                return only(look(why, broke));
            }
        };
        (k, from) = (broke, before(broke, done));
        env = match again(steps(from)) {
            Ok((_, env)) => env,
            Err(e) => return only(look(e, k)),
        };
        if t.is_broken(&env) {
            return only("The model that the run started from holds NaN or infinite params".into());
        }
    }
    let losses = &run.losses[..(k - done) as usize];
    let go = || match ended() {
        true => Err("The search for the line ended early".to_string()),
        false => Ok(()),
    };
    let place = go().and_then(|()| t.explain(&mut env, run.seed, from, k, losses, report.src, &go));
    match place {
        Ok(d) => Found {
            place: Some(d),
            says: checked(done, from, k),
        },
        Err(e) if ended() => only(look(e, k)),
        // A longer look would find no more.
        Err(e) => only(seen(e)),
    }
}

/// The step of `run` that broke the params or the optimizer state, which are
/// `bad` after step `broke`. What is broken stays so, and each run halves the
/// steps that are left. `go` is asked before each one whether to run up to its
/// step. An error comes with the first step known to end with a broken value.
fn first_broken<'a, F: frugl_interp::Float>(
    run: &Broke<'a>,
    mut broke: u64,
    again: impl Fn(frugl_train::RunOptions<'a>) -> Result<(Vec<f64>, Env<F>), String>,
    bad: impl Fn(&Env<F>) -> bool,
    go: impl Fn(u64) -> Result<(), String>,
) -> Result<u64, (u64, String)> {
    let mut fine = run.done;
    if broke - fine > 1 {
        interrupt::tell(&format!(
            "a value broke by step {broke}, running parts of the steps before again to find \
             the one that did it"
        ));
    }
    while broke - fine > 1 {
        let mid = fine + (broke - fine) / 2;
        let ran = go(mid).and_then(|()| again(run.steps(mid)));
        match ran {
            Ok((_, env)) if bad(&env) => broke = mid,
            Ok(_) => fine = mid,
            Err(e) => return Err((broke, e)),
        }
    }
    Ok(broke)
}

/// `time` in words, for a wait.
fn about(time: Duration) -> String {
    let secs = time.as_secs_f64().ceil();
    match secs {
        s if s < 5.0 => "a few seconds".into(),
        s if s < 90.0 => format!("about {s:.0} seconds"),
        s if s < 5400.0 => format!("about {:.0} minutes", s / 60.0),
        s => format!("about {:.0} hours", s / 3600.0),
    }
}

/// What frugl did to find the line that broke step `k` of a run that started
/// after step `done`.
fn checked(done: u64, from: u64, k: u64) -> String {
    let checked = match from + 1 == k {
        true => format!("step {k}"),
        false => format!("steps {} to {k}", from + 1),
    };
    match from > done {
        true => format!(
            "frugl ran steps {} to {from} again and checked every value of {checked}",
            done + 1
        ),
        false => format!("frugl ran {checked} again and checked every value"),
    }
}

/// Prints where a run whose params broke went wrong, and gives the end of
/// the error.
fn told_break(found: Found, report: &Report) -> String {
    if let Some(d) = found.place {
        eprint!("{}", d.render(report.path, report.src));
    }
    found.says
}

/// Warns where the first loss of `run` that is not finite broke, for a run
/// whose params stayed finite. The arguments are those of `find_break`.
fn warn_break<'a, F: frugl_interp::Float>(
    t: &frugl_train::Trainer,
    run: &Broke<'a>,
    report: &Report,
    again: impl Fn(frugl_train::RunOptions<'a>) -> Result<(Vec<f64>, Env<F>), String>,
) {
    if t.grpo.is_some() || run.losses.iter().all(|l| l.is_finite()) {
        return;
    }
    let found = find_break(t, run, report, again);
    match found.place {
        Some(d) => {
            let d = d.with_note(None, found.says);
            eprint!("{}", d.render_warning(report.path, report.src));
        }
        None => interrupt::tell(&format!(
            "warning: a loss is NaN or infinite. {}",
            found.says
        )),
    }
}

/// The warning that the optimizer state `state` of `run`, whose losses and
/// params stayed finite, is NaN or infinite, with the step and the data that did
/// it if a look at them is short. `again` is that of `find_break`.
fn says_stuck<'a, F: frugl_interp::Float>(
    t: &frugl_train::Trainer,
    run: &Broke<'a>,
    state: &str,
    again: impl Fn(frugl_train::RunOptions<'a>) -> Result<(Vec<f64>, Env<F>), String>,
) -> Option<String> {
    if run.losses.is_empty() || run.losses.iter().any(|l| !l.is_finite()) {
        return None;
    }
    let small = "Make the numbers that reach its gradient smaller";
    let says = |when: String, why: &str| {
        if t.has_update(state) {
            let state = state.split('.').next().unwrap_or(state);
            return Some(format!(
                "warning: the state `{state}` is NaN or infinite {when}. Look at its `update`"
            ));
        }
        Some(format!(
            "warning: the optimizer state `{state}` is NaN or infinite {when}, so its param may \
             learn no more. {why}"
        ))
    };
    let steps = run.losses.len() as u64;
    // A long or large look is left out, as is one that would start the programs of
    // a reward again.
    let (_, bytes) = t.explain_cost::<F>(run.done, run.done + 1);
    let step = run.wall.div_f64(steps as f64);
    if t.grpo.is_some() || bytes > LOOK_BYTES || step > LOOK / 12 {
        return says(format!("by step {}", run.done + steps), small);
    }
    let bad = |env: &Env<F>| t.stuck(env).is_some();
    // A state may start with an infinity on purpose.
    if again(run.steps(run.done)).is_ok_and(|(_, env)| bad(&env)) {
        return None;
    }
    let start = Instant::now();
    let go = |mid: u64| {
        let share = (mid - run.done) as f64 / steps as f64;
        let ended = run.stop.is_some_and(|s| s.load(Ordering::Relaxed));
        match ended || start.elapsed() + run.wall.mul_f64(share) > LOOK / 12 {
            true => Err(String::new()),
            false => Ok(()),
        }
    };
    // Most often the first batch does it.
    let at_once = again(run.steps(run.done + 1)).is_ok_and(|(_, env)| bad(&env));
    let last = run.done + if at_once { 1 } else { steps };
    let (when, mut seen) = match first_broken(run, last, &again, bad, go) {
        Ok(k) => {
            let losses = &run.losses[..(k - run.done) as usize];
            (format!("at step {k}"), t.seen(run.seed, k, losses))
        }
        Err((k, _)) => (format!("by step {k}"), Vec::new()),
    };
    // A row of data is what it says last.
    says(when, &seen.pop().unwrap_or(small.into()))
}

/// Checks every value of step `k` of `run`, for --check-step, or of an earlier
/// step that broke the params. The run had `losses` and ended with `env` after
/// the step before the two that are checked. `again` is that of `find_break`.
fn check_step<'a, F: frugl_interp::Float>(
    t: &frugl_train::Trainer,
    mut env: Env<F>,
    run: &Broke<'a>,
    mut k: u64,
    mut losses: Vec<f64>,
    report: &Report,
    again: impl Fn(frugl_train::RunOptions<'a>) -> Result<(Vec<f64>, Env<F>), String>,
) -> String {
    let done = run.done;
    let mut from = done + losses.len() as u64;
    if let Some(n) = losses.iter().position(|l| !l.is_finite()) {
        let n = done + n as u64 + 1;
        return format!(
            "the loss broke at step {n}, before step {k}. Look at it with --check-step {n}"
        );
    }
    let start = "the model that the run starts from holds NaN or infinite params";
    if t.is_broken(&env) {
        if from == done {
            return start.into();
        }
        let stopped = || run.stop.is_some_and(|s| s.load(Ordering::Relaxed));
        let go = |_| match stopped() {
            true => Err("the search ended early".to_string()),
            false => Ok(()),
        };
        k = match first_broken(run, from, &again, |env| t.is_broken(env), go) {
            Ok(k) => k,
            Err((k, e)) => {
                return format!(
                    "the params broke by step {k} and {e}. Go on with --check-step {k}"
                );
            }
        };
        from = before(k, done);
        (losses, env) = match again(run.steps(from)) {
            Ok(ran) => ran,
            Err(e) => return format!("{e}. Go on with --check-step {k}"),
        };
        if t.is_broken(&env) {
            return start.into();
        }
    } else if from != before(k, done) {
        return format!(
            "the run ended after step {from}, before frugl could check step {k}. Look again with \
             --check-step {k}"
        );
    }
    let (time, _) = t.explain_cost::<F>(from, k);
    interrupt::tell(&format!(
        "checking every value of step {k}, which takes {}",
        about(time)
    ));
    // The losses of the steps that it checks are not known here.
    losses.resize((k - done) as usize, f64::NAN);
    match t.explain(&mut env, run.seed, from, k, &losses, report.src, &|| Ok(())) {
        Ok(d) => {
            eprint!("{}", d.render(report.path, report.src));
            format!("step {k} breaks")
        }
        Err(e) => format!("{e}. If the run broke after step {k}, give --check-step a later step"),
    }
}

/// How far apart two rewards must be to count as different, so that one
/// reward reached by adding up different replies still reads as one.
const SAME_REWARD: f64 = 1e-9;

/// The line that says every group of the run tied, so that no step had
/// anything to train on. `steps` holds the reward each tied group of a
/// step agreed on, a step a row, `groups` is how many groups a step has
/// and `least` the lowest reward of any reply of the run.
///
/// Different runs end this way and the count of tied groups does not tell
/// them apart: a reward that gives every reply to one prompt the same
/// number, a task that is too hard for any reply to score, and a model that
/// already gets the reward's best number on every reply. The line names
/// them and says how to look. Where the groups tied at rewards that differ,
/// the reward does tell the prompts apart and only the replies to one
/// prompt score alike, which is another thing to say.
///
/// A few replies that score do not save a run whose other steps, at least 9
/// of 10, all tied at the lowest reward. There the cause is known: the task
/// is too hard.
pub fn tied_line(steps: &[Vec<f64>], groups: usize, least: f64) -> Option<String> {
    let tied: Vec<_> = steps.iter().filter(|t| t.len() == groups).collect();
    let rewards = tied.iter().copied().flatten().copied();
    let low = rewards.clone().fold(f64::INFINITY, f64::min);
    let high = rewards.fold(f64::NEG_INFINITY, f64::max);
    let (n, all) = (tied.len(), steps.len());
    let (draw, easier) = (
        "`frugl sample MODEL --prompts FILE` draws replies",
        "train on a few hundred example answers first or let the reward give a part for a \
         part of the answer",
    );
    if n == 0 {
        return None;
    }
    if n < all {
        let hard = n * 10 >= all * 9 && high - least <= SAME_REWARD;
        return hard.then(|| {
            format!(
                "every group of {n} of {all} steps tied at the lowest reward, {least:.4}, so the \
                 run had almost nothing to learn from: the task is too hard for this model as \
                 it is, {easier}"
            )
        });
    }
    Some(match high - low <= SAME_REWARD {
        true => format!(
            "every group of all {n} steps tied, with every reply scoring {low:.4}: either \
             the reward gives the replies to one prompt the same number, or the model \
             already gets its best number on every reply, or the task is too hard for any \
             reply to score. {draw} to score by hand and tell these apart. If it is too \
             hard, {easier}"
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
    Some((e.batches as usize).min(p.prompts.len()) * t.rows_at_once().rows() / t.accumulate)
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
            "new params on top of those in the file: {}",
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
    let end = frugl_train::Told::find(path, tk)?.end();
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

/// The memory that is free on the one of `devices` GPUs with the least, and
/// that GPU.
fn free_on(devices: usize) -> Result<(u64, usize), String> {
    let free = (0..devices).map(|gpu| match frugl_train::cuda_memory(gpu as i32) {
        Ok((free, _)) => Ok((free, gpu)),
        Err(e) => Err(format!("GPU {gpu}: {e}")),
    });
    let free = free.collect::<Result<Vec<_>, String>>()?;
    Ok(free.into_iter().min().expect("a run has a GPU"))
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
    no_reward(path, src, m, "one GPU, leave out --devices")?;
    let mut scaled = m.clone();
    if let Some(t) = &mut scaled.train {
        t.accumulate = (t.accumulate.checked_mul(n as u64)).ok_or_else(|| {
            format!("--devices {n} is too large. Give the number of GPUs to train on")
        })?;
    }
    Ok(scaled)
}

/// Fails if `m` has a `reward` clause, a `log` line or more than one graph, which
/// trains on `one` only.
fn no_reward(path: &str, src: &str, m: &Module, one: &str) -> Result<(), String> {
    use frugl_front::ClauseKind::{Log, State, Step};
    if !m.one_graph() {
        let at = clause_place(path, src, |k| matches!(k, State(_) | Step(_)));
        return Err(format!(
            "{at}: a program with `state` or several `step` blocks trains on {one}"
        ));
    }
    let logs = |o: &frugl_ir::Output| o.name.starts_with(frugl_front::LOG);
    if m.graph.outputs.iter().any(logs) || m.train.as_ref().is_some_and(|t| t.grad_norm.is_some()) {
        let at = clause_place(path, src, |k| matches!(k, Log(_)));
        return Err(format!("{at}: a program with a `log` line trains on {one}"));
    }
    if m.train.as_ref().is_none_or(|t| t.grpo.is_none()) {
        return Ok(());
    }
    let at = clause_place(path, src, |k| {
        matches!(k, frugl_front::ClauseKind::Reward(..))
    });
    Err(format!(
        "{at}: the `reward` clause draws its own batches and trains on {one}"
    ))
}

/// The program `m` trained in two parts, one on each of two computers. A step
/// that reads one batch takes two, as with `accumulate 2;`.
fn on_two_computers(path: &str, src: &str, m: &Module) -> Result<Module, String> {
    let one = "one computer, leave out --host, --join and --parts";
    no_reward(path, src, m, one)?;
    let mut scaled = m.clone();
    if let Some(t) = &mut scaled.train
        && t.accumulate == 1
    {
        t.accumulate = 2;
        interrupt::tell(
            "note: each step takes two batches, one for each part. Write `accumulate 2;` in the \
             train block for the same steps without parts",
        );
    }
    Ok(scaled)
}

/// The value of --parts, as `2,2`.
fn two_parts(v: Option<&String>) -> Result<[usize; 2], String> {
    v.and_then(|v| v.split_once(','))
        .and_then(|(a, b)| Some([a.parse().ok()?, b.parse().ok()?]))
        .ok_or_else(|| {
            "--parts needs the batches of each part of a step, such as --parts 2,2".into()
        })
}

/// Prints the command for the computer that joins `to` a run of program `path`
/// with `args`.
fn say_join(path: &str, args: &[String], to: &str) {
    let mut command = format!("frugl train {}", shell_arg(path));
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--host" => {}
            "--parts" => _ = rest.next(),
            _ => command += &format!(" {}", shell_arg(a)),
        }
    }
    say!(
        "To train on two computers, copy the folder of this run to the other one and run there:\n  \
         {command} --join {to}\nWaiting for it. The code works once and both have to be in the same network"
    );
}

/// What of the plan `fit` rounds values. Two budgets can choose other values.
fn rounding(fit: &frugl_plan::Fit) -> String {
    let mut s = String::new();
    if let Some(l) = &fit.lowered {
        let flops = frugl_plan::fmt_flops(l.flops);
        s += &format!("{} activations in {} ({flops}), ", l.values, l.dtype);
    }
    if let Some(p) = &fit.pieces {
        s += &format!("logits in {} pieces, ", p.count);
    }
    if let Some(r) = &fit.rows {
        s += &format!("attention in {} pieces, ", r.count);
    }
    s
}

/// The questions of the source `s` with their lines, or none if it holds
/// no questions.
fn questions_of(s: &frugl_train::Source) -> (&str, Vec<(usize, String)>) {
    let same = |m: &[frugl_train::Message]| same_question(&question(m));
    match s {
        frugl_train::Source::Chats(c) if !c.paired => {
            let asked = c.conversations.iter().filter_map(|c| {
                let (_, asked) = frugl_train::last_learned(&c.messages)?;
                // The same words about another picture are another question.
                let files = asked.iter().flat_map(|m| &m.pictures).map(|p| &p.1);
                let words = same(asked);
                Some((c.line, files.fold(words, |all, f| all + "\0" + f)))
            });
            (&c.file, asked.collect())
        }
        frugl_train::Source::Prompts(p) => {
            let asked = p.prompts.iter().map(|p| (p.line, same(&p.messages)));
            (&p.file, asked.collect())
        }
        _ => ("", Vec::new()),
    }
}

/// The warning for an `eval` clause that asks questions which the model also
/// trains on, at the place of the clause.
fn tested_on_training(
    path: &str,
    src: &str,
    train: &frugl_front::Train,
    t: &frugl_train::Trainer,
) -> Option<String> {
    let on = &train.eval.as_ref()?.on;
    let at = t
        .sources
        .iter()
        .position(|s| s.0 == *on)
        .filter(|&i| i > 0)?;
    let (learned_file, learned) = questions_of(&t.sources[0].1);
    let (asked_file, asked) = questions_of(&t.sources[at].1);
    let learned: HashSet<String> = learned.into_iter().map(|q| q.1).collect();
    let both: Vec<usize> = (asked.iter())
        .filter(|q| learned.contains(&q.1))
        .map(|q| q.0)
        .collect();
    if both.is_empty() {
        return None;
    }
    let place = clause_place(path, src, |k| {
        matches!(k, frugl_front::ClauseKind::Eval { .. })
    });
    let one = both.len() == 1;
    Some(format!(
        "{place}: warning: {} of the {} questions of {asked_file} {} also in {learned_file} \
         (line{} {} of {asked_file}), so `{on}` will look better than your model is\n  = note: \
         take {} out of one of the two files, then `{on}` asks only what the model has not seen",
        both.len(),
        asked.len(),
        if one { "is" } else { "are" },
        if one { "" } else { "s" },
        first_lines(&both),
        if one { "it" } else { "them" }
    ))
}

/// `path:line:col` of the first clause of the train block for which `is`
/// is true, or `path`.
pub fn clause_place(
    path: &str,
    src: &str,
    is: impl Fn(&frugl_front::ClauseKind) -> bool,
) -> String {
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

/// How long the `left` steps take if `done` steps took `time`. `None` as long
/// as that is a guess and for a run that is over soon.
fn time_left(done: u64, left: u64, time: Duration) -> Option<String> {
    let seconds = time.as_secs_f64();
    let rest = seconds / done.max(1) as f64 * left as f64;
    (done > 0 && seconds >= 5.0 && rest >= 20.0).then(|| {
        let s = if left == 1 { "" } else { "s" };
        format!("{left} more step{s}, about {}", status::in_words(rest))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program for one GPU says so with the line of what it has.
    #[test]
    fn what_trains_on_one_gpu_is_refused_with_its_line() {
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let more = "  state usual: f32[C] = zeros;\n  let x = mean(model.wte[batch.idx], 0, 1);\n  \
                    update usual = 0.9 * usual + 0.1 * x;\n  steps ";
        for (to, says) in [
            (
                more,
                "a program with `state` or several `step` blocks trains on one GPU",
            ),
            (
                "  log grad_norm;\n  steps ",
                "a program with a `log` line trains on one GPU",
            ),
        ] {
            let src = src
                .replacen("  steps ", to, 1)
                .replace(", store int8 for optimizer", "");
            let m = frugl_front::compile(&src).unwrap();
            let e = on_devices("a.frugl", &src, &m, 2, true)
                .map(|_| ())
                .unwrap_err();
            assert!(e.starts_with("a.frugl:") && e.contains(says), "{e}");
        }
    }

    /// The command that goes on names the budget that frugl chose, so that it
    /// makes the same plan, and nothing if frugl chose none.
    #[test]
    fn a_run_goes_on_with_the_budget_that_frugl_chose() {
        let options = [["--steps", "9"], ["--backend", "cuda"]].map(|o| o.map(String::from));
        let options: Vec<&[String]> = options.iter().map(|o| &o[..]).collect();
        let on = |chosen: &[Chosen]| go_on("p.frugl", &options, Path::new("a.ck"), chosen);
        assert_eq!(on(&[]), "frugl train p.frugl --backend cuda --load a.ck");
        assert_eq!(
            on(&[("--budget", 700 << 20)]),
            "frugl train p.frugl --backend cuda --budget 734003200 --load a.ck"
        );
        // So do the command that checks a step and the line of a sealed run.
        assert_eq!(
            check_command("p.frugl", &options, 7, None, &[("--budget", 700 << 20)]),
            "frugl train p.frugl --steps 9 --backend cuda --budget 734003200 --check-step 7"
        );
        // Two computers agree on their parts in the run.
        let parts = |options: &[&[String]]| {
            let on = go_on("p.frugl", options, Path::new("a.ck"), &[]);
            with_parts(on, Some([3, 1]))
        };
        let joined = ["--join".to_string(), "x".to_string()];
        assert_eq!(
            parts(&[&joined]),
            "frugl train p.frugl --load a.ck --parts 3,1"
        );
        let again = unsaved_next("p.frugl", &joined);
        assert!(again.contains("ADDRESS/CODE"), "{again}");
        let asked = ["--parts".to_string(), "3,1".to_string()];
        assert_eq!(
            parts(&[&asked]),
            "frugl train p.frugl --parts 3,1 --load a.ck"
        );
        let typed = ["--weights", "q4", "--budget", "9GiB"].map(String::from);
        let line = seal::rounding(&typed, &[("--budget", 700 << 20)]);
        assert!(
            line.starts_with(" --weights q4 --budget 734003200"),
            "{line}"
        );
        assert!(seal::rounding(&typed, &[]).starts_with(" --weights q4 --budget 9GiB"));
    }

    /// frugl looks for the line that broke a run if that is quick, and names
    /// one only if the steps before gave the same losses again. If not it
    /// gives the command that looks.
    #[test]
    fn a_line_is_named_only_after_the_same_losses() {
        let src = include_str!("../../../examples/nan/nan.frugl");
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/nan");
        let m = frugl_front::compile(src).unwrap_or_else(|e| panic!("{e:?}"));
        let t = frugl_train::Trainer::new(&m, Path::new(dir), None).unwrap();
        let options = |steps| frugl_train::RunOptions::new(steps, 0);
        let losses = t.run::<f32>(options(25), |_| {}).unwrap().losses;
        let command = |k: u64, _: Option<&Path>| format!("--check-step {k}");
        let report = Report {
            path: "nan.frugl",
            src,
            check: &command,
            load: None,
            check_step: None,
            warmup: 0,
            log: None,
            last_val: Cell::new(None),
        };
        // `off` is what the steps add to their first loss when they run again.
        let look = |wall, stop: &AtomicBool, off: f64| {
            let run = Broke {
                parts: None,
                seed: 0,
                done: 0,
                losses: &losses,
                wall,
                stop: Some(stop),
                check: &|k| command(k, None),
            };
            find_break::<f32>(&t, &run, &report, |o| {
                assert!(wall < LOOK, "it ran the steps again");
                let mut run = t.run::<f32>(o, |_| {})?;
                run.losses[0] += off;
                Ok((run.losses, run.env))
            })
        };
        let (go, stop) = (AtomicBool::new(false), AtomicBool::new(true));
        let quick = Duration::from_millis(1);
        let place = look(quick, &go, 0.0).place.expect("a line");
        assert!(place.message.contains("`log` of 0"), "{}", place.message);
        for (wall, stop, off, why) in [
            (quick, &go, 1e-3, "gave other losses"),
            (quick, &stop, 0.0, "ended early"),
            (Duration::from_secs(36000), &go, 0.0, "takes about 9 hours"),
        ] {
            let found = look(wall, stop, off);
            assert!(found.place.is_none(), "{why}");
            assert!(found.says.contains(why), "{}", found.says);
            assert!(found.says.ends_with("--check-step 25"), "{}", found.says);
        }
    }

    /// A gradient whose square is too large for f32 stops AdamW without a word
    /// in the losses.
    #[test]
    fn an_optimizer_that_overflowed_says_so() {
        let src = "const V = 30;  const B = 8;  const T = 16;
model M { param emb: f32[V, V] = normal(0.1); param s: f32 = zeros; }
train m {
  model     M;
  data      train = tokens(\"../tiny/rhymes.txt\", B, T);
  loss      mean(cross_entropy(model.emb[batch.idx], batch.tgt)) + 1e25 * model.s;
  optimizer AdamW(lr = 0.1);
  steps     5;
}
";
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/nan");
        let says = |src: &str, wall: u64| {
            let m = frugl_front::compile(src).unwrap_or_else(|e| panic!("{e:?}"));
            let t = frugl_train::Trainer::new(&m, Path::new(dir), None).unwrap();
            let ran = Cell::new(false);
            let again = |o| {
                assert!(!ran.replace(wall > 1), "a long run does not run again");
                let run = t.run::<f32>(o, |_| {})?;
                Ok((run.losses, run.env))
            };
            let (losses, env) = again(frugl_train::RunOptions::new(5, 0)).unwrap();
            assert!(!t.is_broken(&env));
            let run = Broke {
                parts: None,
                seed: 0,
                done: 0,
                losses: &losses,
                wall: Duration::from_secs(wall),
                stop: None,
                check: &|k| format!("--check-step {k}"),
            };
            says_stuck(&t, &run, t.stuck(&env)?, again)
        };
        for (wall, when) in [(1, "at step 1"), (1000, "by step 5")] {
            let warning = says(src, wall).unwrap();
            let start = format!("warning: the optimizer state `v.s` is NaN or infinite {when}, so");
            assert!(warning.starts_with(&start), "{warning}");
        }
        assert_eq!(says(&src.replace("1e25", "1e3"), 1), None);
    }

    /// A step can break the params while its loss is finite, and an infinity
    /// that `where` leaves out is not to blame.
    #[test]
    fn a_gradient_that_breaks_the_params_names_its_line() {
        let src = "const V = 30;  const B = 8;  const T = 16;
model M { param emb: f32[V, V] = normal(0.1); param s: f32 = zeros; }
fn bonus(s: f32) -> f32 { return where(s > 0.0, log(s), 0.0); }
train m {
  model     M;
  data      train = tokens(\"../tiny/rhymes.txt\", B, T);
  loss      mean(cross_entropy(model.emb[batch.idx], batch.tgt)) + bonus(model.s);
  optimizer AdamW(lr = 0.1);
  steps     1;
}
";
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/nan");
        let m = frugl_front::compile(src).unwrap_or_else(|e| panic!("{e:?}"));
        let t = frugl_train::Trainer::new(&m, Path::new(dir), None).unwrap();
        let ran = t
            .run::<f32>(frugl_train::RunOptions::new(1, 0), |_| {})
            .unwrap();
        assert!(ran.losses[0].is_finite() && t.is_broken(&ran.env));
        let report = Report {
            path: "m.frugl",
            src,
            check: &|k, _| format!("--check-step {k}"),
            load: None,
            check_step: None,
            warmup: 0,
            log: None,
            last_val: Cell::new(None),
        };
        let run = Broke {
            parts: None,
            seed: 0,
            done: 0,
            losses: &ran.losses,
            wall: Duration::from_millis(1),
            stop: None,
            check: &|k| format!("--check-step {k}"),
        };
        let found = find_break::<f32>(&t, &run, &report, |o| {
            let run = t.run::<f32>(o, |_| {})?;
            Ok((run.losses, run.env))
        });
        let place = found.place.unwrap_or_else(|| panic!("{}", found.says));
        let says = "step 1: the gradient of `log` at 0 divides by 0";
        assert_eq!(place.message, says);
        assert_eq!(place.span.text(src), "log(s)");

        // `s` grows by 0.1 a step and `d` is 0 in step 5. The run looks at the
        // params after step 8, so the search has to go back.
        let src = &src.replace(
            "return where(s > 0.0, log(s), 0.0);",
            "let d = max(0.35 - s, 0.0) * (1.0 + s); return where(d > 0.0, log(d), 0.0);",
        );
        let m = frugl_front::compile(src).unwrap_or_else(|e| panic!("{e:?}"));
        let t = frugl_train::Trainer::new(&m, Path::new(dir), None).unwrap();
        let again = |o: frugl_train::RunOptions| {
            let run = t.run::<f32>(o, |_| {})?;
            Ok((run.losses, run.env))
        };
        let (losses, env) = again(frugl_train::RunOptions::new(20, 0)).unwrap();
        assert_eq!(losses.len(), 8, "{losses:?}");
        assert!(losses.iter().all(|l| l.is_finite()) && t.is_broken(&env));
        let run = Broke {
            parts: None,
            losses: &losses,
            ..run
        };
        let report = Report { src, ..report };
        let found = find_break::<f32>(&t, &run, &report, again);
        let place = found.place.unwrap_or_else(|| panic!("{}", found.says));
        let says = "step 5: the gradient of `log` at 0 divides by 0";
        assert_eq!(place.message, says);
        assert_eq!(place.span.text(src), "log(d)");
        // So does --check-step, which ran the 18 steps before the two.
        let says = check_step(&t, env, &run, 20, losses.clone(), &report, again);
        assert_eq!(says, "step 5 breaks");
    }

    /// The command that finds the line starts from a file that is older than
    /// the break, or it says that there is none.
    #[test]
    fn a_step_is_checked_from_a_save_before_it() {
        let ck = Path::new("m.ck");
        let command = |k: u64, from: Option<&Path>| match from {
            Some(p) => format!("--load {} --check-step {k}", p.display()),
            None => format!("--check-step {k}"),
        };
        let from = |file, saves| check_from(25, file, saves, &command);
        let new = Some((ck, true, false));
        assert_eq!(from(new, (Some(20), false)), "--load m.ck --check-step 25");
        assert_eq!(from(new, (Some(30), false)), "--check-step 25");
        // The save at the end of the run is past the break.
        assert_eq!(from(new, (Some(20), true)), "--check-step 25");
        assert_eq!(from(None, (None, false)), "--check-step 25");
        let own = Some((ck, true, true));
        assert_eq!(from(own, (None, false)), "--check-step 25");
        assert_eq!(from(own, (Some(20), false)), "--load m.ck --check-step 25");
        assert!(from(own, (None, true)).starts_with("start again from a copy of m.ck"));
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
        assert_eq!(tied_line(&[], 2, 0.0), None);
        // A step with a group that was trained on.
        assert_eq!(
            tied_line(&[vec![0.0, 1.0], vec![0.5], vec![0.0, 0.0]], 2, 0.0),
            None
        );
        assert_eq!(tied_line(&[vec![]], 2, 0.0), None);
        // Every reply of every group got one reward, so the model may be
        // getting it right every time or never: the line says both.
        let line = tied_line(&[vec![1.0, 1.0], vec![1.0, 1.0]], 2, 0.0).unwrap();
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
        let line = tied_line(&[vec![1.0, 0.0], vec![0.0, 1.0]], 2, 0.0).unwrap();
        assert!(line.contains("at rewards from 0.0000 to 1.0000"), "{line}");
        assert!(line.contains("never the replies to one of them"), "{line}");
        assert!(!line.contains("0.5000"), "{line}");
        // One reward summed in a different order is still one reward.
        let line = tied_line(&[vec![0.3], vec![0.1 + 0.2]], 1, 0.0).unwrap();
        assert!(line.contains("every reply scoring 0.3000"), "{line}");
        assert!(line.contains("too hard for any reply to score"), "{line}");
    }

    /// The run of 200 steps that had something to train on in 2 of them
    /// ended without a word on why it learned nothing.
    #[test]
    fn a_run_whose_replies_almost_never_score_says_that_the_task_is_too_hard() {
        let run = |tied: usize, at: f64, all: usize| {
            let mut steps = vec![vec![at; 4]; tied];
            steps.resize(all, vec![at; 3]);
            steps
        };
        let line = tied_line(&run(198, -0.1, 200), 4, -0.1).unwrap();
        assert!(
            line.starts_with("every group of 198 of 200 steps tied at the lowest reward, -0.1000,"),
            "{line}"
        );
        assert!(line.contains("train on a few hundred example answers first"));
        assert!(tied_line(&run(180, 0.0, 200), 4, 0.0).is_some());
        assert_eq!(tied_line(&run(179, 0.0, 200), 4, 0.0), None);
        // A model that has learned the task ties too, at the best reward.
        assert_eq!(tied_line(&run(198, 1.0, 200), 4, 0.0), None);
        assert_eq!(tied_line(&[vec![], vec![]], 4, 0.0), None);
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

    /// What waits for the GPUs has to fit in the memory of the computer with
    /// the weights that it loads.
    #[test]
    fn a_step_needs_memory_for_what_waits() {
        let gib = 1 << 30;
        assert_eq!(too_much_waits(20 * gib, 0, 1, 30 * gib), None);
        assert_eq!(
            too_much_waits(24 * gib, 0, 1, 24 * gib).unwrap(),
            "the step does not fit: it keeps 24.00 GiB in the computer's memory and the computer \
             has 24.00 GiB. Write a larger --budget, which keeps more on the GPU, or \
             --host-memory 18432MiB, which reads what has no room from the disk"
        );
        // Two halves of a step load whole. What waits would fit alone.
        let split = too_much_waits(20 * gib, 8 * gib, 1, 24 * gib).unwrap();
        assert!(split.contains("next to 8.00 GiB of weights"), "{split}");
        assert!(split.ends_with("which keeps more on the GPU"), "{split}");
        let two = too_much_waits(20 * gib, 8 * gib, 2, 30 * gib).unwrap();
        assert!(two.contains("keeps 40.00 GiB"), "{two}");
        assert!(two.contains("next to 16.00 GiB of weights"), "{two}");
        assert!(two.ends_with(", or --devices 1 for the memory of one GPU"));
    }

    #[test]
    fn a_step_too_large_for_the_computer_gets_a_note() {
        let gib = 1 << 30;
        assert_eq!(too_large(12 * gib, 16 * gib), None);
        let note = too_large(13 * gib, 16 * gib).unwrap();
        assert!(note.contains("take 13.00 GiB"), "{note}");
        assert!(note.contains("--budget 12288MiB"), "{note}");
        assert!(parse_budget("--budget", Some(&"12288MiB".to_string())).is_ok());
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

    /// The time left comes once a few steps show it and not for a short run.
    #[test]
    fn a_long_run_says_how_long_it_takes() {
        let left = |done, left, s| time_left(done, left, Duration::from_secs(s));
        assert_eq!(left(0, 225, 9), None);
        assert_eq!(left(8, 217, 4), None);
        assert_eq!(left(8, 20, 5), None);
        let line = "215 more steps, about 1 min 48 s";
        assert_eq!(left(10, 215, 5).as_deref(), Some(line));
    }
}
