//! A training run of `frugl app`. Each stage is a `frugl` command in a
//! process of its own, so stopping a run is stopping a process and a
//! crash leaves the page alive.

use super::App;
use super::compare::{self, Compare};
use super::save::Copy;
use crate::fit::Room;
use crate::folder::Columns;
use crate::http::HttpError;
use crate::hub;
#[cfg(unix)]
use crate::interrupt::sys::{SIGHUP, SIGINT, SIGTERM, raise, signal};
use crate::tune::{self, BATCH_TOKENS, ROWS, bring_model, context_of, set_up};
use frugl_train::json::{Json, quote};
use frugl_train::names::{CONFIG, TOKENIZER, model_file};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The file with what a run trained, in its folder. The name makes `frugl
/// train` leave out the rest of the model, which the folder has too.
pub const LEARNED: &str = "learned.safetensors";

/// The system message that all examples share, in the folder of a run.
pub const SYSTEM: &str = "system.txt";

/// What the page says of a run that is done, so that a later start has it again.
const PAGE: &str = "page.json";

/// What the page says while the disk has no room for the log or for the model.
const NO_LOG: &str = "The disk of this computer is full, so this page cannot show how far it is. \
                      It goes on all the same. Delete files that you do not need or empty the \
                      trash before it ends.";
const NO_ROOM: &str = "The disk of this computer is full, so frugl cannot save your AI yet. Delete \
                       files that you do not need or empty the trash. frugl tries again every 10 \
                       seconds. Stop throws away what it learned.";

/// Where a run is.
#[derive(Clone, PartialEq, Debug)]
pub enum Phase {
    Download,
    Prepare,
    Train,
    /// The model is saved and answers the questions kept aside.
    Test,
    Done,
    Stopped,
    Failed(String),
}

pub struct Run {
    /// The model's place in the models of the app's state.
    pub model: usize,
    /// The folder with all its files.
    pub dir: PathBuf,
    /// What the page calls its examples.
    pub examples: String,
    /// The columns of a table that make up a question.
    pub asks: Vec<String>,
    /// The column that the model fills in, if it learned from a table.
    pub fills: String,
    /// The name of the user's table, which the folder has as [`super::fill::GIVEN`].
    pub given: Option<String>,
    /// Whether the model fills in a table now.
    pub filling: bool,
    /// What to know of how the last table that it filled in was read.
    pub notes: String,
    /// How many cells of that table it filled in and where it would write something else.
    pub filled: usize,
    pub other: usize,
    pub phase: Phase,
    pub steps: u64,
    /// A line of the log for each step so far.
    pub log: Vec<Step>,
    /// What the user should know about the examples or the test.
    pub note: String,
    /// Why the trained model is not saved yet, while the training waits
    /// until it can be.
    pub waits: Option<String>,
    /// What the training changed.
    pub compare: Option<Compare>,
    /// Whether the folder has a system.txt with the system message of the
    /// examples.
    pub system: bool,
    /// Whether the user asked to stop it and to keep what it learned until
    /// then.
    pub keep: bool,
    /// Whether the user asked to stop it and to keep nothing.
    stop: bool,
    /// The last copy of the trained model in a folder that the user asked
    /// for, and the last one for Ollama.
    pub saved: Option<Copy>,
    pub ollama: Option<Copy>,
    /// Whether frugl can write the model for Ollama, once that is known.
    pub gguf: Option<bool>,
    /// The command that runs now.
    child: Option<Child>,
}

/// A line that `frugl train --log` writes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Step {
    pub step: u64,
    pub loss: Option<f64>,
    /// The loss on the examples kept aside.
    pub kept: Option<f64>,
    pub seconds: f64,
}

impl Run {
    pub fn active(&self) -> bool {
        use Phase::*;
        matches!(self.phase, Download | Prepare | Train | Test)
    }

    /// Whether the trained model is being saved or fills in a table.
    pub fn saving(&self) -> bool {
        let copies = [&self.saved, &self.ollama];
        self.filling || copies.into_iter().flatten().any(Copy::working)
    }

    /// Ends the command that runs.
    pub fn end(&mut self) {
        if let Some(child) = &mut self.child {
            end(child);
        }
    }

    /// Lets commands run again after a stop.
    pub fn go_on(&mut self) {
        self.stop = false;
    }

    /// Starts the copy `to` of the trained model, for Ollama or in a folder.
    /// Skipping the test stopped the commands of the run, and this one may
    /// run again.
    pub fn save(&mut self, to: Copy, ollama: bool) {
        self.stop = false;
        self.saved.take_if(|c| c.failed());
        self.ollama.take_if(|c| c.failed());
        *self.copy(ollama) = Some(to);
    }

    pub fn copy(&mut self, ollama: bool) -> &mut Option<Copy> {
        match ollama {
            true => &mut self.ollama,
            false => &mut self.saved,
        }
    }

    /// The seconds until the last step, once a few steps show the pace.
    pub fn seconds_left(&self) -> Option<f64> {
        let steps = self.log.iter().filter(|s| s.step > 0);
        let mut each: Vec<f64> = (steps.clone().zip(steps.skip(1)))
            .map(|(a, b)| (b.seconds - a.seconds) / (b.step - a.step).max(1) as f64)
            .collect();
        if each.len() < 3 {
            return None;
        }
        each.sort_by(f64::total_cmp);
        // A computer that slept is in one of them.
        let most = each[each.len() / 2] * 10.0;
        each.retain(|&s| s <= most);
        let left = self.steps.saturating_sub(self.log.last()?.step);
        Some(each.iter().sum::<f64>() / each.len() as f64 * left as f64)
    }
}

/// Starts training the model at `model` in the app's state on the examples.
pub fn start(app: &'static App, model: usize) -> Result<(), HttpError> {
    let busy = |e: &str| HttpError::new(409, e.into());
    let mut state = app.lock();
    if state.run.as_ref().is_some_and(Run::active) {
        return Err(busy("A run is going already. Stop it first."));
    }
    if state.run.as_ref().is_some_and(Run::saving) {
        return Err(busy("The last AI is being saved. Wait a moment."));
    }
    let weights = match &state.models[model].room {
        Some(Ok(Room::Fits { weights, .. })) => *weights,
        Some(Ok(Room::TooBig { .. })) => {
            return Err(busy("This model does not fit. Pick another one."));
        }
        Some(Err(_)) => {
            return Err(busy("frugl cannot train this model. Pick another one."));
        }
        None if !state.models[model].asked => {
            return Err(busy("Pick this model first."));
        }
        None => {
            return Err(busy(
                "frugl still checks if this model fits. Wait a moment.",
            ));
        }
    };
    if state.examples.is_none() {
        return Err(busy("Give it some examples first."));
    }
    // The training needs the memory of the model that the page talks to.
    state.chat = None;
    let gguf = state.models[model].gguf;
    let examples = state.examples.as_ref().expect("there are examples");
    let steps = (app.steps).unwrap_or_else(|| tune::steps_for(examples.train.len()));
    let write = |dir: &Path, name: &str, lines: &[String]| {
        let path = dir.join(name);
        std::fs::write(&path, lines.join("\n") + "\n").map_err(|e| crate::file_error(&path, &e))
    };
    let dir = new_folder(&app.dir)
        .and_then(|dir| {
            write(&dir, "train.jsonl", &examples.train)?;
            write(&dir, "val.jsonl", &examples.kept)?;
            if let Some(system) = &examples.system {
                write(&dir, SYSTEM, std::slice::from_ref(system))?;
            }
            // So that a score and new rows on the command line read the same ones.
            if let Some(columns) = &examples.columns {
                write(&dir, Columns::FILE, &[columns.json().trim_end().into()])?;
                if let Some((_, bytes)) = &state.file {
                    let path = dir.join(super::fill::GIVEN);
                    std::fs::write(&path, bytes).map_err(|e| crate::file_error(&path, &e))?;
                }
            }
            Ok(dir)
        })
        .map_err(|e| HttpError::new(500, e))?;
    state.run = Some(Run {
        model,
        dir: dir.clone(),
        examples: examples.name.clone(),
        asks: examples.asks.clone(),
        fills: (examples.columns.as_ref())
            .and_then(|c| c.labels.first().cloned())
            .unwrap_or_default(),
        given: (state.file.as_ref())
            .filter(|_| examples.columns.is_some())
            .map(|f| f.0.clone()),
        filling: false,
        notes: String::new(),
        filled: 0,
        other: 0,
        phase: Phase::Prepare,
        steps,
        log: Vec::new(),
        note: String::new(),
        waits: None,
        compare: None,
        system: examples.system.is_some(),
        keep: false,
        stop: false,
        saved: None,
        ollama: None,
        gguf,
        child: None,
    });
    state.pick = Some(model);
    drop(state);
    let work = move || {
        let stages = std::panic::AssertUnwindSafe(|| stages(app, &dir, model, weights, steps));
        let mut result = std::panic::catch_unwind(stages)
            .unwrap_or_else(|_| Err("frugl hit a bug. Try once more".into()));
        // A model that is saved stays, whatever becomes of its test.
        if app.run(|run| run.phase == Phase::Test)
            && let Err(e) = std::mem::replace(&mut result, Ok(()))
        {
            app.run(|run| {
                run.note = match run.stop {
                    true => "You skipped the test.".into(),
                    false => format!("Your AI is saved but its test did not work: {e}"),
                }
            });
        }
        if result.is_ok() {
            remember(app);
        }
        app.run(|run| {
            run.phase = match result {
                Ok(()) => Phase::Done,
                Err(_) if run.stop => Phase::Stopped,
                Err(e) => Phase::Failed(super::check::plain(&e)),
            }
        });
    };
    std::thread::spawn(work);
    Ok(())
}

/// Stops the run if there is one. What it wrote so far stays. With `keep`
/// the training ends after the step it is in and saves what it learned. A
/// model that is saved already stays, and stopping skips its test.
pub fn stop(app: &App, keep: bool) -> Result<(), HttpError> {
    let mut state = app.lock();
    let Some(run) = state.run.as_mut().filter(|r| r.active()) else {
        return Ok(());
    };
    if keep && run.phase == Phase::Test {
        return Ok(());
    }
    if keep {
        // `frugl train` takes Ctrl-C this way once it trains.
        if run.log.last().is_none_or(|s| s.step == 0) {
            return Err(HttpError::new(
                409,
                "It has not learned anything yet.".into(),
            ));
        }
        // A second Ctrl-C would end it at once.
        if !std::mem::replace(&mut run.keep, true)
            && let Some(child) = &run.child
        {
            interrupt(child);
        }
        return Ok(());
    }
    run.stop = true;
    if let Some(child) = &mut run.child {
        end(child);
    }
    Ok(())
}

/// Writes what the page needs to show the run that just ended again.
fn remember(app: &App) {
    let state = app.lock();
    let Some(run) = &state.run else { return };
    let asks: Vec<String> = run.asks.iter().map(|a| quote(a)).collect();
    let text = format!(
        "{{\"model\": {}, \"examples\": {}, \"asks\": [{}], \"fills\": {}, \"given\": {}, \"steps\": {}}}\n",
        quote(&state.models[run.model].id),
        quote(&run.examples),
        asks.join(", "),
        quote(&run.fills),
        quote(run.given.as_deref().unwrap_or("")),
        run.steps
    );
    // Without it only the next start does not show the run.
    let _ = std::fs::write(run.dir.join(PAGE), text);
}

/// Puts the last run that ended well back on the page, so that the user finds the model
/// that they trained yesterday.
pub fn last(app: &App) {
    let number =
        |p: &Path| -> Option<u32> { p.file_name()?.to_str()?.strip_prefix("run-")?.parse().ok() };
    let dirs = std::fs::read_dir(&app.dir).into_iter().flatten().flatten();
    let dirs = dirs.map(|d| d.path()).filter(|d| d.join(PAGE).is_file());
    let Some(dir) = dirs.max_by_key(|d| number(d)) else {
        return;
    };
    let read = || -> Option<(String, Run)> {
        let page = Json::parse(&std::fs::read(dir.join(PAGE)).ok()?).ok()?;
        let text = |name: &str| page.get(name).and_then(Json::as_str).map(String::from);
        let Some(Json::Arr(asks)) = page.get("asks") else {
            return None;
        };
        dir.join(LEARNED).is_file().then_some(())?;
        let run = Run {
            model: 0,
            dir: dir.clone(),
            examples: text("examples")?,
            asks: (asks.iter().filter_map(Json::as_str))
                .map(String::from)
                .collect(),
            fills: text("fills")?,
            given: text("given").filter(|g| !g.is_empty()),
            filling: false,
            notes: String::new(),
            filled: 0,
            other: 0,
            phase: Phase::Done,
            steps: page.get("steps").and_then(Json::as_u64)?,
            log: Tail::new(dir.join("log.jsonl").to_str()?).read(),
            note: String::new(),
            waits: None,
            compare: Compare::read(&dir).ok(),
            system: dir.join(SYSTEM).is_file(),
            keep: false,
            stop: false,
            saved: None,
            ollama: None,
            gguf: Some(frugl_train::runs_in_ollama(&dir).is_ok()),
            child: None,
        };
        Some((text("model")?, run))
    };
    let Some((id, mut run)) = read() else { return };
    let mut state = app.lock();
    run.model = match state.models.iter().position(|m| m.id == id) {
        Some(i) => i,
        None => {
            let mut found = super::Offer::found(&id);
            found.asked = false;
            state.models.push(found);
            state.models.len() - 1
        }
    };
    state.run = Some(run);
}

/// Creates the first of `run-1`, `run-2` and so on in `dir` that is not
/// there yet, so a run never writes over another.
fn new_folder(dir: &Path) -> Result<PathBuf, String> {
    for n in 1.. {
        let path = dir.join(format!("run-{n}"));
        match std::fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(crate::file_error(&path, &e)),
        }
    }
    unreachable!()
}

/// Runs the stages of a run in `dir` one after the other.
fn stages(
    app: &App,
    dir: &Path,
    model: usize,
    weights: frugl_train::Weights,
    steps: u64,
) -> Result<(), String> {
    let id = app.lock().models[model].id.clone();
    if hub::downloaded(&id).is_none() {
        app.run(|r| r.phase = Phase::Download);
        frugl(app, dir, &["download", &id], || ())?;
        app.run(|r| r.phase = Phase::Prepare);
    }
    let files = hub::downloaded(&id).ok_or("the model's files are not where frugl keeps them")?;
    bring_model(&files, dir)?;
    // The tokenizer is here by now, which frugl may not write.
    let gguf = frugl_train::runs_in_ollama(dir).is_ok();
    app.run(|r| r.gguf = Some(gguf));
    let (context, cut) = context_for(dir)?;
    let batch = tune::batch(context);
    if cut > 0 {
        let s = if cut == 1 { " is" } else { "s are" };
        app.run(|r| {
            r.note = format!(
                "{cut} example{s} longer than about {} words. The AI reads only the start of a long \
                 example.",
                context * 3 / 4
            )
        });
    }
    let path = |name: &str| dir.join(name).display().to_string();
    let own = |name| model_file(dir, name).display().to_string();
    let (config, weights) = (own(CONFIG), weights.dtype().to_string());
    // One program trains on rows that fit the examples. The other one talks,
    // with room for a longer chat. The first has the name that lets the commands
    // take the folder, as in `frugl score run-1`.
    let program = path(crate::folder::PROGRAM);
    for (file, rows, context) in [
        (&program, batch, context),
        (&path("model.frugl"), 1, BATCH_TOKENS),
    ] {
        let (rows, context) = (rows.to_string(), context.to_string());
        let mut new = vec!["new", &config, "--chat", "--lora", "16"];
        new.extend(["--weights", &weights, "--batch", &rows]);
        new.extend(["--context", &context, "-o", file]);
        frugl(app, dir, &new, || ())?;
    }
    let kept = std::fs::read_to_string(dir.join("val.jsonl"));
    let kept = kept.map_or(0, |text| text.lines().count());
    set_up(&program, ROWS / batch, steps, kept)?;
    app.run(|r| r.phase = Phase::Train);
    let (tokenizer, learned, log) = (own(TOKENIZER), path(LEARNED), path("log.jsonl"));
    let (steps, budget) = (steps.to_string(), app.limit.map(|b| b.to_string()));
    let mut train = vec!["train", &program, "--tokenizer", &tokenizer];
    train.extend(["--steps", &steps, "--save", &learned, "--log", &log]);
    if let Some(b) = &budget {
        train.extend(["--budget", b]);
    }
    train.extend(app.backend());
    let mut tail = Tail::new(&log);
    frugl(app, dir, &train, || {
        let new = tail.read();
        app.run(|r| r.log.extend(new));
    })?;
    app.run(|r| {
        r.phase = Phase::Test;
        if r.note == NO_LOG {
            r.note.clear();
        }
    });
    let Some(tokens) = compare::write_questions(dir)? else {
        return Ok(());
    };
    let (model, questions) = (path("model.frugl"), path(compare::QUESTIONS));
    // The one file, or the index of several.
    let untrained = path(&hub::weight_files(dir)?[0]);
    let tokens = tokens.to_string();
    for (params, answers) in [
        (untrained, path(compare::BEFORE)),
        (learned, path(compare::AFTER)),
    ] {
        let mut sample = vec!["sample", &model, "--load", &params];
        sample.extend(["--tokenizer", &tokenizer, "--prompts", &questions]);
        sample.extend(["--temperature", "0", "--tokens", &tokens, "-o", &answers]);
        sample.extend(app.backend());
        frugl(app, dir, &sample, || ())?;
    }
    let compare = Compare::read(dir)?;
    app.run(|r| r.compare = Some(compare));
    Ok(())
}

/// The length of the rows that holds every example in `dir`, or the
/// longest there is, and how many examples it cuts.
fn context_for(dir: &Path) -> Result<(usize, usize), String> {
    let path = model_file(dir, TOKENIZER);
    let mut lengths = Vec::new();
    for name in ["train.jsonl", "val.jsonl"] {
        lengths.extend(tune::lengths(
            &path,
            &frugl_train::read_chats(&dir.join(name))?,
        )?);
    }
    Ok(context_of(&lengths))
}

/// Reads the lines that are added to a log.
struct Tail {
    path: PathBuf,
    file: Option<BufReader<File>>,
    line: String,
}

impl Tail {
    fn new(path: &str) -> Tail {
        Tail {
            path: path.into(),
            file: None,
            line: String::new(),
        }
    }

    /// The whole lines since the last call.
    fn read(&mut self) -> Vec<Step> {
        if self.file.is_none() {
            self.file = File::open(&self.path).ok().map(BufReader::new);
        }
        let mut steps = Vec::new();
        let Some(file) = &mut self.file else {
            return steps;
        };
        while file.read_line(&mut self.line).is_ok_and(|n| n > 0) && self.line.ends_with('\n') {
            if let Ok(j) = Json::parse(self.line.as_bytes())
                && let Some(step) = j.get("step").and_then(Json::as_u64)
            {
                let num = |name| j.get(name).and_then(Json::as_f64);
                steps.push(Step {
                    step,
                    loss: num("loss"),
                    kept: num("val"),
                    seconds: num("seconds").unwrap_or(0.0),
                });
            }
            self.line.clear();
        }
        steps
    }
}

/// The process group of the command that runs, or 0, for [`on_signal`].
static GROUP: AtomicI32 = AtomicI32::new(0);

/// Runs the command `frugl args` as [`execute`] does.
pub fn frugl(app: &App, dir: &Path, args: &[&str], tick: impl FnMut()) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| frugl_train::io_message(&e))?;
    execute(app, dir, &exe, args, tick)
}

/// Runs `program` with `args` and waits for it, with a `tick` now and then
/// and one at the end. All it prints goes to output.txt in `dir`. A command
/// that fails gives its error.
pub fn execute(
    app: &App,
    dir: &Path,
    program: &Path,
    args: &[&str],
    mut tick: impl FnMut(),
) -> Result<(), String> {
    let name = program.file_name().unwrap_or_default().to_string_lossy();
    let path = dir.join("output.txt");
    let at = |e: std::io::Error| crate::file_error(&path, &e);
    let mut output = File::options()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(at)?;
    writeln!(output, "$ {name} {}", args.join(" ")).map_err(at)?;
    let mut command = Command::new(program);
    // The output goes through pipes and not straight to the file: if this
    // process is killed they close, and the command ends when it prints
    // its next line.
    command
        .args(args)
        .env(crate::interrupt::APP, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let errors = Arc::new(Mutex::new(Vec::new()));
    let text = errors.clone();
    let copies = app.run(|run| {
        if run.stop {
            return Err("stopped".to_string());
        }
        let mut child = start_group(&mut command).map_err(|e| frugl_train::io_message(&e))?;
        let (mut out, mut err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
        run.child = Some(child);
        let (mut a, mut b) = (output.try_clone().map_err(at)?, output);
        Ok((
            std::thread::spawn(move || copy(&mut out, &mut a, &Mutex::default())),
            std::thread::spawn(move || copy(&mut err, &mut b, &text)),
        ))
    })?;
    let status = loop {
        std::thread::sleep(Duration::from_millis(200));
        tick();
        let (waits, no_log) = {
            let errors = errors.lock().unwrap();
            (waits(&errors), errors.windows(7).any(|w| w == b"--log: "))
        };
        let done = app.run(|run| {
            run.waits = waits;
            if no_log {
                run.note = NO_LOG.into();
            }
            let child = run.child.as_mut().expect("only this loop takes it");
            let done = child.try_wait().transpose();
            if done.is_some() {
                GROUP.store(0, Ordering::SeqCst);
                run.child = None;
            }
            done
        });
        if let Some(s) = done {
            break s.map_err(|e| frugl_train::io_message(&e))?;
        }
    };
    let _ = (copies.0.join(), copies.1.join());
    app.run(|run| run.waits = None);
    tick();
    if status.success() {
        return Ok(());
    }
    let text = errors.lock().unwrap();
    let text = String::from_utf8_lossy(&text);
    Err(error_of(&text).unwrap_or_else(|| format!("{name} {} ended early ({status})", args[0])))
}

/// Copies what a command prints to `file` and to `text`. It reads on when the
/// disk is full, since a command ends if nobody reads its output.
fn copy(from: &mut impl Read, file: &mut File, text: &Mutex<Vec<u8>>) {
    let mut some = [0; 4096];
    while let Ok(n @ 1..) = from.read(&mut some) {
        let _ = file.write_all(&some[..n]);
        text.lock().unwrap().extend(&some[..n]);
    }
}

/// The line of `errors` that says why the trained model is not saved yet.
fn waits(errors: &[u8]) -> Option<String> {
    let errors = String::from_utf8_lossy(errors);
    let line = (errors.lines()).find(|l| l.contains(crate::train::ONLY_IN_MEMORY))?;
    Some(match super::check::is_full(line) {
        true => NO_ROOM.into(),
        false => line.trim_start_matches("warning: ").to_string(),
    })
}

/// The error at the end of what a command printed.
pub fn error_of(output: &str) -> Option<String> {
    // Ollama writes a capital.
    let at = ["error: ", "Error: "].map(|e| output.rfind(e).map(|i| i + e.len()));
    let at = at.into_iter().flatten().max()?;
    Some(output[at..].trim().to_string())
}

/// Starts `command` in a group of its own, which also has all that it starts,
/// such as compilers and downloads. The group ends with this process after
/// [`end_with_this_process`].
pub fn start_group(command: &mut Command) -> std::io::Result<Child> {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(command, 0);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(
        command,
        crate::windows::CREATE_NEW_PROCESS_GROUP,
    );
    let child = command.spawn()?;
    GROUP.store(child.id() as i32, Ordering::SeqCst);
    #[cfg(windows)]
    crate::windows::own(&child);
    Ok(child)
}

/// Kills a command of [`start_group`] and all that it started, also if they
/// hang or if the command itself has ended.
pub fn kill_group(child: &mut Child) {
    end(child);
    GROUP.store(0, Ordering::SeqCst);
    let _ = child.kill();
    let _ = child.wait();
}

/// Ends a command and all that it started at once. A training run would save
/// first after another signal.
fn end(child: &mut Child) {
    #[cfg(unix)]
    // SAFETY: `kill` is the C library's. No other group gets the number while
    // the child, which is not waited for yet, or a process that it started is
    // there.
    unsafe {
        kill(-(child.id() as i32), SIGKILL);
    }
    #[cfg(windows)]
    {
        crate::windows::end_owned();
        // In case it is in no job.
        let _ = child.kill();
    }
}

/// Presses Ctrl-C in a command.
fn interrupt(child: &Child) {
    #[cfg(unix)]
    // SAFETY: as in `end`.
    unsafe {
        kill(child.id() as i32, SIGINT);
    }
    #[cfg(windows)]
    crate::windows::interrupt(child);
}

#[cfg(unix)]
const SIGKILL: i32 = 9;

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Makes Ctrl-C, a closed terminal and `kill` end the command that runs
/// before they end this process.
#[cfg(unix)]
pub fn end_with_this_process() {
    extern "C" fn on_signal(sig: i32) {
        let group = GROUP.load(Ordering::SeqCst);
        // SAFETY: a signal handler may call these three. 0 is SIG_DFL,
        // which ends the process.
        unsafe {
            if group > 0 {
                kill(-group, SIGTERM);
            }
            signal(sig, 0);
            raise(sig);
        }
    }
    let handler: extern "C" fn(i32) = on_signal;
    for sig in [SIGHUP, SIGINT, SIGTERM] {
        // SAFETY: `signal` is the C library's and the handler has its type.
        unsafe { signal(sig, handler as usize) };
    }
}

/// Windows ends the commands with this process as [`crate::windows::own`]
/// says.
#[cfg(windows)]
pub fn end_with_this_process() {}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(steps: u64, log: Vec<Step>) -> Run {
        Run {
            model: 0,
            dir: "/a b/run-1".into(),
            examples: String::new(),
            asks: Vec::new(),
            fills: String::new(),
            given: None,
            filling: false,
            notes: String::new(),
            filled: 0,
            other: 0,
            phase: Phase::Train,
            steps,
            log,
            note: String::new(),
            waits: None,
            compare: None,
            system: false,
            keep: false,
            stop: false,
            saved: None,
            ollama: None,
            gguf: None,
            child: None,
        }
    }

    #[test]
    fn the_time_left_comes_from_the_pace() {
        let step = |step, seconds| Step {
            step,
            loss: Some(1.0),
            kept: None,
            seconds,
        };
        assert_eq!(run(10, vec![]).seconds_left(), None);
        // Step 0 is the test before training and tells nothing.
        let mut log = vec![step(0, 5.0), step(1, 10.0), step(2, 12.0)];
        assert_eq!(run(10, log.clone()).seconds_left(), None);
        log.extend([step(3, 14.0), step(4, 16.0)]);
        assert_eq!(run(10, log.clone()).seconds_left(), Some(12.0));
        assert_eq!(run(4, log).seconds_left(), Some(0.0));
    }

    #[test]
    fn a_new_run_has_a_new_folder() {
        let dir = std::env::temp_dir().join(format!("frugl-app-folder-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("run-1")).unwrap();
        std::fs::write(dir.join("run-1/mine"), "x").unwrap();
        assert_eq!(new_folder(&dir).unwrap(), dir.join("run-2"));
        assert_eq!(new_folder(&dir).unwrap(), dir.join("run-3"));
        assert_eq!(std::fs::read(dir.join("run-1/mine")).unwrap(), b"x");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn half_a_line_of_the_log_waits() {
        let path = std::env::temp_dir().join(format!("frugl-app-log-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut tail = Tail::new(path.to_str().unwrap());
        assert_eq!(tail.read(), []);
        let mut file = File::create(&path).unwrap();
        file.write_all(b"{\"step\":0,\"loss\":null,\"val\":2.5,\"seconds\":0.1}\n{\"step\":1,")
            .unwrap();
        let first = Step {
            step: 0,
            loss: None,
            kept: Some(2.5),
            seconds: 0.1,
        };
        assert_eq!(tail.read(), [first]);
        file.write_all(b"\"loss\":1.5,\"val\":null,\"seconds\":0.2}\n")
            .unwrap();
        assert_eq!(tail.read()[0].loss, Some(1.5));
        assert_eq!(tail.read(), []);
        std::fs::remove_file(&path).unwrap();
    }
}
