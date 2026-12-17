//! A training run of `frugl app`. Each stage is a `frugl` command in a
//! process of its own, so stopping a run is stopping a process and a
//! crash leaves the page alive.

use super::App;
use super::compare::{self, Compare};
use crate::fit::Room;
use crate::http::HttpError;
use crate::hub;
use frugl_train::Template;
use frugl_train::Tokenizer;
use frugl_train::json::Json;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::Duration;

/// The file with what a run trained, in its folder. The name makes `frugl
/// train` leave out the rest of the model, which the folder has too.
pub const LEARNED: &str = "learned.safetensors";

/// The system message that all examples share, in the folder of a run.
pub const SYSTEM: &str = "system.txt";

/// The examples that each step reads, in as many batches as it takes.
const ROWS: usize = 4;

/// The tokens of a batch. `frugl fit` planned a step of one row of 1024,
/// and shorter rows with as many tokens take no more memory.
pub const BATCH_TOKENS: usize = 1024;

/// The lengths of a row, in tokens.
const CONTEXTS: [usize; 4] = [128, 256, 512, BATCH_TOKENS];

/// The fewest and the most steps of a run without `--steps`.
const STEPS: (u64, u64) = (60, 1500);

/// How many times a run tests the model on the examples kept aside, besides
/// the test before the first step.
const TESTS: u64 = 5;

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
    pub phase: Phase,
    pub steps: u64,
    /// A line of the log for each step so far.
    pub log: Vec<Step>,
    /// What the user should know about the examples or the test.
    pub note: String,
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

    /// The seconds until the last step, once a few steps show the pace.
    pub fn seconds_left(&self) -> Option<f64> {
        let first = self.log.iter().find(|s| s.step > 0)?;
        let last = self.log.last()?;
        let done = last.step - first.step;
        let left = self.steps.saturating_sub(last.step);
        (done >= 3).then(|| (last.seconds - first.seconds) / done as f64 * left as f64)
    }

    /// The commands that talk to the trained model in a terminal.
    pub fn chat_command(&self) -> String {
        let (dir, system) = if cfg!(windows) {
            let system = " --system (Get-Content system.txt -Raw -Encoding UTF8).Trim()";
            (quoted_for_powershell(&self.dir), system)
        } else {
            let dir = quoted(&self.dir, std::env::home_dir().as_deref());
            (dir, r#" --system "$(cat system.txt)""#)
        };
        let system = if self.system { system } else { "" };
        format!(
            "cd {dir}\nfrugl chat model.frugl --load {LEARNED} --tokenizer tokenizer.json{system}"
        )
    }
}

/// `path` as a shell reads it, with `~` for the folder `home`.
fn quoted(path: &Path, home: Option<&Path>) -> String {
    let (start, rest) = match home.and_then(|h| path.strip_prefix(h).ok()) {
        Some(rest) => ("~/", rest),
        None => ("", path),
    };
    let rest = rest.display().to_string();
    let plain = |c: char| c.is_ascii_alphanumeric() || "/-_.".contains(c);
    match rest.chars().all(plain) {
        true => format!("{start}{rest}"),
        false => format!("{start}'{}'", rest.replace('\'', r"'\''")),
    }
}

/// `path` as PowerShell reads it.
fn quoted_for_powershell(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', "''"))
}

/// Starts training the model at `model` in the app's state on the examples.
pub fn start(app: &'static App, model: usize) -> Result<(), HttpError> {
    let busy = |e: &str| HttpError::new(409, e.into());
    let mut state = app.lock();
    if state.run.as_ref().is_some_and(Run::active) {
        return Err(busy("A run is going already. Stop it first."));
    }
    if !state.cc {
        return Err(busy("frugl needs a C compiler first."));
    }
    let weights = match &state.models[model].room {
        Some(Ok(Room::Fits { weights, .. })) => *weights,
        Some(Ok(Room::TooBig { .. })) => {
            return Err(busy("This model does not fit. Pick another one."));
        }
        Some(Err(_)) => {
            return Err(busy("frugl cannot train this model. Pick another one."));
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
    let examples = state.examples.as_ref().expect("there are examples");
    let steps = app.steps.unwrap_or_else(|| {
        // Twice as many as there are. Training picks them at random.
        let steps = (2 * examples.train.len()).div_ceil(ROWS) as u64;
        steps.next_multiple_of(TESTS).clamp(STEPS.0, STEPS.1)
    });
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
            Ok(dir)
        })
        .map_err(|e| HttpError::new(500, e))?;
    state.run = Some(Run {
        model,
        dir: dir.clone(),
        phase: Phase::Prepare,
        steps,
        log: Vec::new(),
        note: String::new(),
        compare: None,
        system: examples.system.is_some(),
        keep: false,
        stop: false,
        child: None,
    });
    state.pick = Some(model);
    drop(state);
    let work = move || {
        let stages = std::panic::AssertUnwindSafe(|| stages(app, &dir, model, weights, steps));
        let mut result = std::panic::catch_unwind(stages)
            .unwrap_or_else(|_| Err("frugl hit a bug. The terminal shows where".into()));
        // A model that is saved stays, whatever becomes of its test.
        if app.run(|run| run.phase == Phase::Test)
            && let Err(e) = std::mem::replace(&mut result, Ok(()))
        {
            app.run(|run| {
                run.note = match run.stop {
                    true => "You skipped the test.".into(),
                    false => format!("The model is saved but its test did not work: {e}"),
                }
            });
        }
        app.run(|run| {
            run.phase = match result {
                Ok(()) => Phase::Done,
                Err(_) if run.stop => Phase::Stopped,
                Err(e) => Phase::Failed(e),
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
    let (context, cut) = context_for(dir)?;
    let batch = (BATCH_TOKENS / context).min(ROWS);
    if cut > 0 {
        let s = if cut == 1 { " is" } else { "s are" };
        app.run(|r| {
            r.note = format!(
                "{cut} example{s} longer than {context} tokens, which is about {} words. The \
                 model reads only the start of a long example.",
                context * 3 / 4
            )
        });
    }
    let path = |name: &str| dir.join(name).display().to_string();
    let (config, weights) = (path("config.json"), weights.dtype().to_string());
    // One program trains on rows that fit the examples. The other one talks,
    // with room for a longer chat.
    let program = path("train.frugl");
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
    set_up(&program, ROWS / batch, steps)?;
    app.run(|r| r.phase = Phase::Train);
    let (tokenizer, learned, log) = (path("tokenizer.json"), path(LEARNED), path("log.jsonl"));
    let (steps, budget) = (steps.to_string(), app.limit.map(|b| b.to_string()));
    let mut train = vec!["train", &program, "--tokenizer", &tokenizer];
    train.extend(["--steps", &steps, "--save", &learned, "--log", &log]);
    if let Some(b) = &budget {
        train.extend(["--budget", b]);
    }
    let mut tail = Tail::new(&log);
    frugl(app, dir, &train, || {
        let new = tail.read();
        app.run(|r| r.log.extend(new));
    })?;
    app.run(|r| r.phase = Phase::Test);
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
        frugl(app, dir, &sample, || ())?;
    }
    let compare = Compare::read(dir)?;
    app.run(|r| r.compare = Some(compare));
    Ok(())
}

/// Puts the files of the model in `from` in the folder of a run, which
/// needs them for as long as it is used. A second name for the weights takes
/// no space, and they stay when the first is deleted or downloaded again. On
/// another disk they are copied.
fn bring_model(from: &Path, dir: &Path) -> Result<(), String> {
    crate::copy_model_files(from, dir)?;
    for name in hub::weight_files(from)? {
        // Hugging Face's library keeps links itself.
        let file = from.join(&name);
        let file = file
            .canonicalize()
            .map_err(|e| crate::file_error(&file, &e))?;
        let to = dir.join(&name);
        std::fs::hard_link(&file, &to)
            .or_else(|_| std::fs::copy(&file, &to).map(|_| ()))
            .map_err(|e| crate::file_error(&to, &e))?;
    }
    Ok(())
}

/// The length of the rows that holds every example in `dir`, or the
/// longest there is, and how many examples it cuts.
fn context_for(dir: &Path) -> Result<(usize, usize), String> {
    let path = dir.join("tokenizer.json");
    let tk = Tokenizer::read(&path)?;
    let template = Template::find(&path, &tk)?;
    let mut lengths = Vec::new();
    for name in ["train.jsonl", "val.jsonl"] {
        for c in frugl_train::read_chats(&dir.join(name))? {
            lengths.push(template.tokens(&tk, &c.messages, &c.tools, false)?.0.len());
        }
    }
    Ok(context_of(&lengths))
}

/// A row of T tokens trains on T + 1, as each is guessed from those
/// before it.
fn context_of(lengths: &[usize]) -> (usize, usize) {
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let t = CONTEXTS.into_iter().find(|t| longest <= t + 1);
    let t = t.unwrap_or(BATCH_TOKENS);
    (t, lengths.iter().filter(|&&n| n > t + 1).count())
}

/// Makes each step of the program at `path` read `n` batches, which takes
/// the memory of one, and tests it on the examples kept aside before the
/// first of `steps` steps, after the last and a few times between.
fn set_up(path: &str, n: usize, steps: u64) -> Result<(), String> {
    let at = |e: std::io::Error| crate::file_error(Path::new(path), &e);
    let mut src = std::fs::read_to_string(path).map_err(at)?;
    let mut swap = |from: &str, to: &str| match src.matches(from).count() {
        1 => {
            src = src.replace(from, to);
            Ok(())
        }
        _ => Err(format!("{path} has no line `{}`", from.trim())),
    };
    swap(
        "\n  eval      every 50 ",
        &format!("\n  eval      every {} ", steps.div_ceil(TESTS)),
    )?;
    if n > 1 {
        swap(
            "\n  steps     ",
            &format!("\n  accumulate {n};\n  steps     "),
        )?;
    }
    std::fs::write(path, src).map_err(at)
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

/// Runs the command `frugl args` and waits for it, with a `tick` now and
/// then and one at the end. All it prints goes to output.txt in `dir`. A
/// command that fails gives its error.
fn frugl(app: &App, dir: &Path, args: &[&str], mut tick: impl FnMut()) -> Result<(), String> {
    let path = dir.join("output.txt");
    let at = |e: std::io::Error| crate::file_error(&path, &e);
    let mut output = File::options()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(at)?;
    writeln!(output, "$ frugl {}", args.join(" ")).map_err(at)?;
    let begin = output.metadata().map_err(at)?.len() as usize;
    let exe = std::env::current_exe().map_err(|e| frugl_train::io_message(&e))?;
    let mut command = Command::new(exe);
    // The output goes through pipes and not straight to the file: if this
    // process is killed they close, and the command ends when it prints
    // its next line.
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Its own group has the compilers and downloads that it starts too.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(
        &mut command,
        crate::windows::CREATE_NEW_PROCESS_GROUP,
    );
    let copies = app.run(|run| {
        if run.stop {
            return Err("stopped".to_string());
        }
        let mut child = command.spawn().map_err(|e| frugl_train::io_message(&e))?;
        GROUP.store(child.id() as i32, Ordering::SeqCst);
        #[cfg(windows)]
        crate::windows::own(&child);
        let (mut out, mut err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
        run.child = Some(child);
        let (mut a, mut b) = (output.try_clone().map_err(at)?, output);
        Ok([
            std::thread::spawn(move || std::io::copy(&mut out, &mut a)),
            std::thread::spawn(move || std::io::copy(&mut err, &mut b)),
        ])
    })?;
    let status = loop {
        std::thread::sleep(Duration::from_millis(200));
        tick();
        let done = app.run(|run| {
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
    for c in copies {
        let _ = c.join();
    }
    tick();
    if status.success() {
        return Ok(());
    }
    let text = std::fs::read(&path).map_err(at)?;
    let text = String::from_utf8_lossy(&text[begin.min(text.len())..]);
    Err(error_of(&text).unwrap_or_else(|| format!("frugl {} ended early ({status})", args[0])))
}

/// The error at the end of what a command printed.
pub fn error_of(output: &str) -> Option<String> {
    let (_, e) = output.rsplit_once("error: ")?;
    Some(e.trim().to_string())
}

/// Ends a command and all that it started.
fn end(child: &mut Child) {
    #[cfg(unix)]
    // SAFETY: `kill` is the C library's. The child is not waited for yet,
    // so its number is still its own.
    unsafe {
        kill(-(child.id() as i32), SIGTERM);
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
const SIGINT: i32 = 2;
#[cfg(unix)]
const SIGTERM: i32 = 15;

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
    fn signal(sig: i32, handler: usize) -> usize;
    fn raise(sig: i32) -> i32;
}

/// Makes Ctrl-C, a closed terminal and `kill` end the command that runs
/// before they end this process.
#[cfg(unix)]
pub fn end_with_this_process() {
    const SIGHUP: i32 = 1;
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
            phase: Phase::Train,
            steps,
            log,
            note: String::new(),
            compare: None,
            system: false,
            keep: false,
            stop: false,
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
    fn rows_hold_the_longest_example() {
        assert_eq!(context_of(&[5, 129]), (128, 0));
        assert_eq!(context_of(&[5, 130]), (256, 0));
        assert_eq!(context_of(&[1025]), (1024, 0));
        assert_eq!(context_of(&[1026, 3, 4000]), (1024, 2));
        for t in CONTEXTS {
            assert_eq!(ROWS % (BATCH_TOKENS / t).min(ROWS), 0);
        }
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

    #[test]
    fn powershell_reads_the_folder() {
        let path = |p: &str| quoted_for_powershell(Path::new(p));
        assert_eq!(path(r"C:\Users\me\frugl-runs"), r"'C:\Users\me\frugl-runs'");
        assert_eq!(path(r"D:\it's $x"), r"'D:\it''s $x'");
    }

    #[cfg(unix)]
    #[test]
    fn a_shell_reads_the_command() {
        let home = Some(Path::new("/home/me"));
        let path = |p: &str| quoted(Path::new(p), home);
        assert_eq!(path("/a/run-1"), "/a/run-1");
        assert_eq!(path("/a b/it's"), r"'/a b/it'\''s'");
        assert_eq!(path("/home/me/runs/run-1"), "~/runs/run-1");
        assert_eq!(path("/home/me/my runs"), "~/'my runs'");
        assert_eq!(path("/home/me2/runs"), "/home/me2/runs");
        let mut run = run(1, vec![]);
        assert_eq!(
            run.chat_command(),
            "cd '/a b/run-1'\nfrugl chat model.frugl --load learned.safetensors --tokenizer \
             tokenizer.json"
        );
        run.system = true;
        assert!(
            run.chat_command()
                .ends_with(r#"tokenizer.json --system "$(cat system.txt)""#)
        );
    }
}
