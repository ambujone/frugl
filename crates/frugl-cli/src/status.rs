//! How a training run is doing. `frugl train --save FILE` writes it to
//! `FILE.status` and `frugl status FILE` reads it.
//!
//! A run holds a lock on `.FILE.lock` until its process ends, however it
//! ends. So a status file that says "running" next to a free lock is that of
//! a killed run. The process id alone would not tell, because the system
//! gives it to another process later. The lock also keeps two runs from
//! saving to the same file.

use crate::lock::try_lock;
use crate::{shell_arg, together};
use frugl_train::json::{Json, quote};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

/// The time between two writes of the status file.
const EVERY: Duration = Duration::from_secs(1);

/// `file` with `start` before its name and `end` after it.
fn beside(file: &Path, start: &str, end: &str) -> PathBuf {
    let mut name = std::ffi::OsString::from(start);
    name.push(file.file_name().unwrap_or_default());
    name.push(end);
    file.with_file_name(name)
}

/// The status file of the run that saves to `save`.
pub fn status_file(save: &Path) -> PathBuf {
    beside(save, "", ".status")
}

/// The file with all that a detached run printed.
#[cfg(unix)]
pub fn output_file(save: &Path) -> PathBuf {
    beside(save, "", ".out")
}

/// The file that a run writes to if `save` is a link.
fn followed(save: &Path) -> PathBuf {
    frugl_train::followed(save).unwrap_or_else(|_| save.to_path_buf())
}

/// Next to the file that a link names, so that two runs cannot save to it
/// through different links.
fn lock_file(save: &Path) -> PathBuf {
    beside(&followed(save), ".", ".lock")
}

/// Tells the model that is in `file` now from one that a run saves there
/// later. A second name of the file has the same mark.
fn mark(file: &Path) -> Option<String> {
    let there = file
        .metadata()
        .ok()
        .filter(|m| m.is_file() && m.len() > 0)?;
    let time = there
        .modified()
        .ok()?
        .duration_since(SystemTime::UNIX_EPOCH);
    Some(format!(
        "{}-{}",
        there.len(),
        time.map_or(0, |t| t.as_nanos())
    ))
}

/// What the status file says.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Status {
    /// `running`, `done` or `failed`.
    pub state: String,
    /// The last step that ended and the last one of the run, which is known
    /// once the files, the options and the memory were checked.
    pub step: u64,
    pub steps: Option<u64>,
    /// `None` before the first step and if it is not a number.
    pub loss: Option<f64>,
    /// At the time of `updated`.
    pub seconds_left: Option<f64>,
    pub pid: u32,
    /// The file that the run saves to and whether it has.
    pub file: String,
    pub saved: bool,
    /// The command that goes on from the checkpoint in that file, without the
    /// number of steps that are left.
    pub on: Option<String>,
    /// The [`mark`] of the model that was in that file before and that the
    /// run does not go on from, or nothing if there was none. `None` until
    /// the run has looked.
    pub older: Option<String>,
    pub error: Option<String>,
    /// What to run after training, with a word on what it does.
    pub next: Option<String>,
    /// The command of the run and the directory it was given in.
    pub command: String,
    pub dir: String,
    /// The file with all that a detached run printed.
    pub output: Option<String>,
    /// Seconds since 1970.
    pub updated: f64,
}

impl Status {
    fn json(&self) -> String {
        fn or_null<T>(v: &Option<T>, f: impl Fn(&T) -> String) -> String {
            v.as_ref().map_or("null".into(), f)
        }
        let text = |v: &Option<String>| or_null(v, |s| quote(s));
        let fields = [
            ("state", quote(&self.state)),
            ("step", self.step.to_string()),
            ("steps", or_null(&self.steps, u64::to_string)),
            ("loss", or_null(&self.loss, f64::to_string)),
            (
                "seconds_left",
                or_null(&self.seconds_left, |s| format!("{s:.1}")),
            ),
            ("pid", self.pid.to_string()),
            ("file", quote(&self.file)),
            ("saved", self.saved.to_string()),
            ("on", text(&self.on)),
            ("older", text(&self.older)),
            ("error", text(&self.error)),
            ("next", text(&self.next)),
            ("command", quote(&self.command)),
            ("dir", quote(&self.dir)),
            ("output", text(&self.output)),
            ("updated", format!("{:.1}", self.updated)),
        ];
        let lines: Vec<String> = (fields.iter())
            .map(|(name, v)| format!("  \"{name}\": {v}"))
            .collect();
        format!("{{\n{}\n}}\n", lines.join(",\n"))
    }

    fn parse(text: &[u8]) -> Option<Status> {
        let j = Json::parse(text).ok()?;
        let text = |name: &str| j.get(name).and_then(Json::as_str).map(str::to_string);
        let num = |name: &str| j.get(name).and_then(Json::as_f64);
        let count = |name: &str| j.get(name).and_then(Json::as_u64);
        Some(Status {
            state: text("state")?,
            step: count("step")?,
            steps: count("steps"),
            loss: num("loss"),
            seconds_left: num("seconds_left"),
            pid: count("pid")? as u32,
            file: text("file")?,
            saved: matches!(j.get("saved"), Some(Json::Bool(true))),
            on: text("on"),
            older: text("older"),
            error: text("error"),
            next: text("next"),
            command: text("command")?,
            dir: text("dir")?,
            output: text("output"),
            updated: num("updated")?,
        })
    }

    /// The status of the run that saves to `save`, if there was one.
    pub fn read(save: &Path) -> Option<Status> {
        let mut s = Status::parse(&std::fs::read(status_file(save)).ok()?)?;
        if let Some(dir) = s.moved(save) {
            s.dir = dir.display().to_string();
        }
        Some(s)
    }

    /// The directory of the run now, if somebody moved it or brought it here
    /// from another computer.
    fn moved(&self, save: &Path) -> Option<PathBuf> {
        let file = Path::new(&self.file);
        let file = file.strip_prefix(".").unwrap_or(file);
        let now = std::path::absolute(save).ok()?;
        let gone = !status_file(&Path::new(&self.dir).join(file)).exists();
        (gone && now.ends_with(file))
            .then(|| now.ancestors().nth(file.components().count()))?
            .map(Path::to_path_buf)
    }

    /// Whether `save`, the file of this run, has a model of this run or of the
    /// one that it goes on with. A kill can come between a save and the
    /// status that tells of it, so this looks at the file.
    fn in_file(&self, save: &Path) -> bool {
        let new = |older: &String| mark(save).is_some_and(|m| m != *older);
        self.saved || self.older.as_ref().is_some_and(new)
    }

    /// The step of the checkpoint of this run in `save`.
    fn step_in(&self, save: &Path) -> Option<u64> {
        (self.on.as_ref().filter(|_| self.in_file(save)))
            .and_then(|_| frugl_train::saved_step(save))
    }

    /// How far the run is, such as "step 40 of 1000, loss 1.2345".
    fn progress(&self) -> String {
        let of = self.steps.map_or(String::new(), |n| format!(" of {n}"));
        let loss = match self.loss {
            Some(l) => format!(", loss {l:.4}"),
            // A run that goes on from a checkpoint has no loss before its first step.
            None if self.step > 0 && self.seconds_left.is_some() => ", loss is not a number".into(),
            None => String::new(),
        };
        format!("step {}{of}{loss}", self.step)
    }
}

/// The status of the run in this process.
struct Run {
    save: PathBuf,
    status: Status,
    /// That of the last run to the same file.
    before: Option<Status>,
    /// Holds the lock.
    lock: File,
    /// The [`mark`] of the model that was in the file when the run looked or
    /// that it saved there last.
    known: Option<String>,
    /// The first step that ended and when.
    first: Option<(u64, Instant)>,
    written: Option<Instant>,
}

static RUN: Mutex<Option<Run>> = Mutex::new(None);

/// Whether another run had the lock, whose status stays as it is.
static REFUSED: AtomicBool = AtomicBool::new(false);

fn run() -> MutexGuard<'static, Option<Run>> {
    RUN.lock().unwrap_or_else(|e| e.into_inner())
}

impl Run {
    /// Whether the lock of this run is still the one next to its file.
    fn has_place(&self) -> bool {
        in_place(&self.lock, &self.save)
    }

    /// Writes the status file through a temporary one, so that no reader
    /// sees half of it. A full disk still takes the bytes in the place of the
    /// old ones. If that fails too the file goes, because it can be that of
    /// an older run. The run goes on.
    fn write(&mut self) {
        if !self.has_place() {
            return;
        }
        let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
        self.status.updated = now.unwrap_or_default().as_secs_f64();
        self.written = Some(Instant::now());
        let path = status_file(&self.save);
        let part = beside(&path, "", ".part");
        let json = self.status.json();
        let in_place = || {
            if !path.is_file() || frugl_train::has_second_name(&path) {
                return Err(std::io::ErrorKind::AlreadyExists.into());
            }
            let mut file = frugl_train::open_itself(&path, File::options().write(true))?;
            // Spaces cover the end of a longer one. A kill before the file is
            // cut would leave it there and nothing could read the status.
            let mut bytes = json.clone().into_bytes();
            bytes.resize(bytes.len().max(file.metadata()?.len() as usize), b' ');
            std::io::Write::write_all(&mut file, &bytes)
        };
        if (frugl_train::create(&part))
            .and_then(|mut f| std::io::Write::write_all(&mut f, json.as_bytes()))
            .and_then(|()| std::fs::rename(&part, &path))
            .is_err()
        {
            let _ = std::fs::remove_file(&part);
            if in_place().is_err() {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
}

/// Makes the directory of `save` and opens the file with the lock of the run
/// that saves to it.
fn open_lock(save: &Path) -> Result<File, String> {
    let path = lock_file(save);
    for dir in [crate::dir_of(save), crate::dir_of(&path)] {
        std::fs::create_dir_all(dir).map_err(|e| crate::file_error(dir, &e))?;
    }
    let mut options = File::options();
    let options = options.create(true).truncate(false).read(true).write(true);
    // A link and a second name of another file give way to a new file, unless
    // another run holds the lock of the one that is there. A run removes it only
    // with its lock, so a new file of another run stays.
    let lock = frugl_train::open_itself(&path, options);
    let own = match &lock {
        Ok(lock) => {
            !frugl_train::has_second_name(&path)
                || try_lock(lock, false) == Some(false)
                || !frugl_train::has_second_name(&path)
        }
        Err(_) => !path.is_symlink(),
    };
    if own {
        return lock.map_err(|e| crate::file_error(&path, &e));
    }
    std::fs::remove_file(&path)
        .and_then(|()| frugl_train::open_itself(&path, options))
        .map_err(|e| crate::file_error(&path, &e))
}

/// Writes into `lock` which run has it, for [`in_place`]. The text is always as
/// long, so it takes the place of the old one also on a full disk.
fn sign(lock: &File) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
        let (pid, now) = (std::process::id(), now.unwrap_or_default().as_nanos());
        let _ = lock.write_all_at(format!("{pid:>10} {now:>20}\n").as_bytes(), 0);
    }
    #[cfg(windows)]
    let _ = lock;
}

/// Whether `lock` is the file with the lock of the run that saves to `save`.
/// It is not if somebody moved or deleted the folder. Another run can save to
/// that path then. The inode number does not tell, since some network file
/// systems change that of an open file. A run that took its own lock for that
/// of another would wait for ever, so a file that cannot be read is in place.
/// Windows moves no folder with an open file.
fn in_place(lock: &File, save: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let text = |file: &File| {
            let mut text = [0; 32];
            file.read_at(&mut text, 0).map(|_| text)
        };
        match File::open(lock_file(save)).map(|there| (text(&there), text(lock))) {
            Ok((Ok(there), Ok(own))) => there == own,
            Err(e) => e.kind() != std::io::ErrorKind::NotFound,
            _ => true,
        }
    }
    #[cfg(windows)]
    {
        let _ = (lock, save);
        true
    }
}

/// Removes what is there of a model that a run was writing to `save` when
/// something killed it. If no model is there it gets the whole new one or else
/// the one before it. No other run writes there while this one has the lock.
fn remove_halves(save: &Path) {
    let save = followed(save);
    frugl_train::finish_replacing(crate::dir_of(&save));
    let start = beside(&save, "", ".tmp-");
    let start = start.file_name().unwrap_or_default().to_string_lossy();
    let files = std::fs::read_dir(crate::dir_of(&save));
    for file in files.into_iter().flatten().flatten() {
        let name = file.file_name();
        let Some(end) = name.to_str().and_then(|n| n.strip_prefix(&*start)) else {
            continue;
        };
        let old = end.strip_suffix(frugl_train::OLD);
        if old.unwrap_or(end).parse::<u32>().is_err() {
            continue;
        }
        let _ = match old.is_some() && !save.exists() {
            true => std::fs::rename(file.path(), &save),
            false => std::fs::remove_file(file.path()),
        };
    }
}

/// Takes the lock of the run that saves to `save`. Fails if another run has
/// it. `None` if the file system has no locks. The status of the last run
/// stays until [`begin`] replaces it, so that a kill in between leaves one.
pub fn claim(save: &Path) -> Result<Option<File>, String> {
    // `frugl status` has the lock for a moment when it looks at it.
    for wait in [0, 50, 200, 500] {
        std::thread::sleep(Duration::from_millis(wait));
        let lock = open_lock(save)?;
        match try_lock(&lock, false) {
            // Another run can have put a new file there since it was opened, or
            // had the lock of one with a second name until now.
            Some(true)
                if frugl_train::has_second_name(&lock_file(save)) || !in_place(&lock, save) => {}
            Some(true) => {
                sign(&lock);
                // The folder can move away before the lock.
                if in_place(&lock, save) {
                    remove_halves(save);
                    return Ok(Some(lock));
                }
            }
            Some(false) => {}
            None => return Ok(None),
        }
    }
    let process = Status::read(save).map_or(String::new(), |s| format!(" (process {})", s.pid));
    REFUSED.store(true, Ordering::Relaxed);
    Err(format!(
        "another run{process} is saving to {}. Save to another file or wait for it: {}",
        save.display(),
        check_command(save)
    ))
}

/// Makes sure before a save that no other run saves to `save`, and returns
/// whether what is there is the model of a run that began after this one. Both
/// hold until somebody moves or deletes the folder.
pub fn keep_place(save: &Path) -> Result<bool, String> {
    let mut run = run();
    let Some(r) = run.as_mut().filter(|r| !r.has_place()) else {
        return Ok(false);
    };
    let lock = claim(save).map_err(|e| format!("{}: {e}", save.display()))?;
    if let Some(lock) = lock {
        r.lock = lock;
    }
    // Somebody may have deleted the lock alone.
    Ok(mark(save) != r.known)
}

/// Starts the status of this process, which trains and saves to `save` and
/// holds its `lock`. A detached run prints to `output`.
pub fn begin(save: &Path, lock: File, output: Option<&Path>) {
    let args = together::without_code(std::env::args().skip(1));
    let args: Vec<String> = args.iter().map(|a| shell_arg(a)).collect();
    let mut new = Run {
        save: save.to_path_buf(),
        status: Status {
            state: "running".into(),
            pid: std::process::id(),
            file: save.display().to_string(),
            command: format!("frugl {}", args.join(" ")),
            dir: this_dir(),
            output: output.map(|p| p.display().to_string()),
            ..Default::default()
        },
        before: Status::read(save),
        lock,
        known: None,
        first: None,
        written: None,
    };
    new.write();
    *run() = Some(new);
}

/// Whether this process has a status, as a detached run does from its start.
pub fn begun() -> bool {
    run().is_some()
}

/// Makes sure that the run which saves to `save` has a status, unless its
/// file system has no locks or takes no file next to `save`, as for
/// /dev/null.
pub fn begin_once(save: &Path) -> Result<(), String> {
    if !begun()
        && open_lock(save).is_ok()
        && let Some(lock) = claim(save)?
    {
        begin(save, lock, None);
    }
    Ok(())
}

/// Changes the status of this run, if it has one, and writes it.
fn change(f: impl FnOnce(&mut Run)) {
    if let Some(run) = run().as_mut() {
        f(run);
        run.write();
    }
}

/// Everything was checked and the run goes from step `done` to `last`.
pub fn checked(done: u64, last: u64) {
    change(|r| (r.status.step, r.status.steps) = (done, Some(last)));
}

/// A step ended. Most calls write nothing, so that fast steps stay fast.
pub fn step(step: u64, loss: f64) {
    let mut run = run();
    let Some(r) = run.as_mut().filter(|_| step > 0) else {
        return;
    };
    let now = Instant::now();
    let (first, start) = *r.first.get_or_insert((step, now));
    r.status.step = step;
    r.status.loss = Some(loss).filter(|l| l.is_finite());
    let last = r.status.steps.unwrap_or(step);
    let pace = (step > first).then(|| (now - start).as_secs_f64() / (step - first) as f64);
    r.status.seconds_left = pace.map(|p| p * last.saturating_sub(step) as f64);
    if step == first || step == last || r.written.is_none_or(|w| now - w >= EVERY) {
        r.write();
    }
}

/// The run saves to its file, from which `on` goes on. With `older` it does
/// not go on from the model that is there now.
pub fn saves(on: Option<&str>, older: bool) {
    change(|r| {
        r.known = mark(&r.save);
        r.status.on = on.map(str::to_string);
        r.status.older = Some(r.known.clone().filter(|_| older).unwrap_or_default());
    });
}

/// The trained model is in its file, from which `on` goes on.
pub fn saved(on: Option<&str>) {
    change(|r| {
        (r.status.saved, r.known) = (true, mark(&r.save));
        r.status.on = on.map(str::to_string);
    });
}

/// The run is over. `next` is what to do with the model.
pub fn done(next: Option<&str>) {
    change(|r| {
        r.status.state = "done".into();
        r.status.seconds_left = Some(0.0);
        r.status.next = next.map(str::to_string);
    });
}

/// The command `args` failed with `error`. If it was to train and got no
/// status of its own, that of an earlier run to the same file must not stand
/// for it. A detached run has written its own error.
pub fn command_failed(args: &[String], error: &str) {
    let save = args.iter().skip_while(|a| *a != "--save").nth(1);
    if let Some(save) = save
        .filter(|_| args[0] == "train" && !begun() && !REFUSED.load(Ordering::Relaxed))
        .map(Path::new)
        && Status::read(save).is_some_and(|s| s.state != "failed")
    {
        // Fails if that run still goes on.
        let _ = begin_once(save);
    }
    failed(error);
}

/// The run ended with `error`.
fn failed(error: &str) {
    change(|r| {
        // What was wrong before it began, such as a typo, changes nothing in
        // the file. So the last run can still go on from there.
        if r.status.steps.is_none()
            && let Some(old) = r.before.take()
            && old.step_in(&r.save).is_some_and(|k| Some(k) < old.steps)
            && let Some(on) = old.on
        {
            let there = match old.dir == r.status.dir {
                true => String::new(),
                false => format!("cd {} && ", shell_arg(&old.dir)),
            };
            r.status.on = Some(there + &on);
            // The step in the file is of the run before.
            (r.status.steps, r.status.saved) = (old.steps, true);
        }
        r.status.state = "failed".into();
        r.status.seconds_left = None;
        r.status.error = Some(error.to_string());
    });
}

fn this_dir() -> String {
    std::env::current_dir().map_or(String::new(), |d| d.display().to_string())
}

/// The command that waits for the run which saves to `save` and says how it
/// is doing.
pub fn check_command(save: &Path) -> String {
    let save = save.display().to_string();
    // A dash would make it an option.
    let save = match save.starts_with('-') {
        true => format!("./{save}"),
        false => save,
    };
    format!("frugl status {} --wait 60", shell_arg(&save))
}

/// A time to wait in words.
pub fn in_words(seconds: f64) -> String {
    let s = seconds.max(0.0).round() as u64;
    match s {
        0..60 => format!("{s} s"),
        60..3600 => format!("{} min {} s", s / 60, s % 60),
        _ => format!("{} h {} min", s / 3600, s % 3600 / 60),
    }
}

/// What became of the run of a status file.
#[derive(Debug, PartialEq)]
enum Found {
    Running(Status),
    /// Its process ended and did not say so.
    Died(Status),
    /// Done or failed.
    Ended(Status),
}

/// Looks at the run that saves to `save`.
fn look(save: &Path) -> Result<Found, String> {
    let none = || {
        format!(
            "found no run that saves to {}. `frugl status` takes the file that `frugl train` \
             got with --save and has to run in the same directory",
            save.display()
        )
    };
    let lock = File::open(lock_file(save)).ok();
    // A shared lock, so that two commands that look do not see each other.
    let free = lock.as_ref().and_then(|l| try_lock(l, true));
    if free == Some(true) {
        // No run begins while this has the lock.
        remove_halves(save);
    }
    let held = free == Some(false);
    // Read after the lock: a run writes its last status before it frees it.
    match Status::read(save) {
        Some(s) if s.state != "running" => Ok(Found::Ended(s)),
        Some(s) if held => Ok(Found::Running(s)),
        Some(s) => Ok(Found::Died(s)),
        // It holds the lock and has not written yet.
        None if held => Ok(Found::Running(Status {
            state: "running".into(),
            ..Default::default()
        })),
        None => Err(none()),
    }
}

/// Fails if the model in `save` is an older one, as the last run that saves
/// there has not saved yet or ended before it did.
pub fn is_older(save: &Path) -> Result<(), String> {
    let (s, what) = match look(save) {
        Ok(Found::Running(s)) => (s, "a run that is training has not saved yet"),
        Ok(Found::Died(s)) => (s, "the last training died before it saved"),
        Ok(Found::Ended(s)) if s.state != "done" => (s, "the last training failed before it saved"),
        _ => return Ok(()),
    };
    if mark(save).is_none() || s.older != mark(save) || s.saved {
        return Ok(());
    }
    let file = shell_arg(&save.display().to_string());
    Err(format!(
        "{} has the model of an earlier training, as {what}. See what became of it: frugl status \
         {file}. To use the earlier model all the same add --load {file}",
        save.display()
    ))
}

/// `frugl status FILE [--wait SECONDS]`.
pub fn command(args: &[String]) -> Result<(), String> {
    let (mut save, mut wait) = (None, 0);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--wait" => wait = crate::options::num("--wait", rest.next())?,
            _ if a.starts_with('-') => return Err(crate::help::unknown_option("status", a)),
            _ if save.is_some() => return Err("status takes one file".into()),
            _ => save = Some(Path::new(a)),
        }
    }
    let save = save.ok_or(
        "`status` needs the file that `frugl train` got with --save, see `frugl help status`",
    )?;
    // The status file itself will do too.
    let stem = save.extension().is_some_and(|e| e == "status");
    let save = &if stem && save.exists() {
        save.with_extension("")
    } else {
        save.to_path_buf()
    };
    let start = Instant::now();
    let mut found = look(save)?;
    while matches!(found, Found::Running(_)) && start.elapsed().as_secs() < wait {
        std::thread::sleep(Duration::from_millis(200));
        found = look(save)?;
    }
    if !show(save, &found) {
        std::process::exit(1);
    }
    Ok(())
}

/// The words before the command in the error of a run that can go on.
pub const GO_ON: &str = "To go on from there: ";

/// Prints what became of a run and the next command. Returns whether it is
/// running or done.
fn show(save: &Path, found: &Found) -> bool {
    // The commands of a run hold for the directory it was started in.
    let here = |s: &Status| s.dir.is_empty() || s.dir == this_dir();
    let there = |s: &Status, command: &str| match here(s) {
        true => command.to_string(),
        false => format!("cd {} && {command}", shell_arg(&s.dir)),
    };
    // Each line of `text` with its command, if it gives one.
    let from_here = |s: &Status, text: &str| {
        let lines = text.lines().map(|line| match line.split_once(": frugl ") {
            Some((what, rest)) => format!("{what}: {}", there(s, &format!("frugl {rest}"))),
            None => line.to_string(),
        });
        lines.collect::<Vec<_>>().join("\n")
    };
    // The step comes from the file, since a run can end right after a save.
    let step = |s: &Status| s.step_in(save);
    let file = |s: &Status| match (step(s), s.in_file(save)) {
        (Some(k), _) => format!("{} has step {k}.", save.display()),
        (None, true) => format!("It had saved {} before that.", save.display()),
        (None, false) => format!("It did not save {}.", save.display()),
    };
    let output = |s: &Status| {
        if let Some(o) = &s.output {
            let path = match here(s) {
                true => PathBuf::from(o),
                false => Path::new(&s.dir).join(o),
            };
            println!("all that it printed: {}", path.display());
        }
    };
    let again = |s: &Status, first: &str| match (step(s), s.steps, &s.on) {
        (Some(k), Some(n), _) if k >= n => {
            println!("that was its last step, so the model is trained")
        }
        (Some(k), Some(n), Some(on)) => {
            let on = there(s, &format!("{on} --steps {}", n - k));
            println!("{first}go on from step {k}: {on}")
        }
        _ => println!("{first}run it again: {}", there(s, &s.command)),
    };
    match found {
        Found::Running(s) => {
            let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
            let age = (now.unwrap_or_default().as_secs_f64() - s.updated).max(0.0);
            let doing = match (s.steps, s.seconds_left) {
                (None, _) => "checking the files and the memory, no step yet".into(),
                (Some(_), None) if s.loss.is_none() => {
                    format!("{}, getting the first step ready", s.progress())
                }
                (Some(_), None) => format!("{}, time left not known yet", s.progress()),
                (Some(n), _) if s.step >= n => format!("{}, saving", s.progress()),
                (Some(_), Some(t)) if t - age < 1.0 => format!("{}, finishing", s.progress()),
                (Some(_), Some(t)) => {
                    format!("{}, about {} left", s.progress(), in_words(t - age))
                }
            };
            let process = match s.pid {
                0 => String::new(),
                pid => format!(" (process {pid})"),
            };
            println!("running: {doing}{process}");
            println!("check again: {}", check_command(save));
            true
        }
        Found::Ended(s) if s.state == "done" => {
            let early = match s.steps.is_some_and(|n| s.step < n) {
                true => "stopped early at ",
                false => "",
            };
            println!(
                "done: {early}{}, 0 s left, saved to {}",
                s.progress(),
                save.display()
            );
            output(s);
            if let Some(next) = &s.next {
                println!("{}", from_here(s, next));
            }
            true
        }
        Found::Ended(s) => {
            println!("failed: {}. {}", s.progress(), file(s));
            output(s);
            let error = s.error.as_deref().unwrap_or("unknown");
            eprintln!("error: {}", from_here(s, error));
            if !error.contains(GO_ON) {
                again(s, "after a fix ");
            }
            false
        }
        Found::Died(s) => {
            println!(
                "died: process {} ended at {} and did not say why. {}",
                s.pid,
                s.progress(),
                file(s)
            );
            println!(
                "Somebody stopped it, the memory ran out, frugl crashed or the computer restarted."
            );
            output(s);
            again(s, "");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("frugl-status-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn status(state: &str) -> Status {
        Status {
            state: state.into(),
            step: 40,
            steps: Some(100),
            loss: Some(1.25),
            seconds_left: Some(90.5),
            pid: std::process::id(),
            file: "a b.bin".into(),
            error: Some("line 1\n\"line\" 2".into()),
            command: "frugl train x".into(),
            dir: "/tmp".into(),
            updated: 5.0,
            ..Default::default()
        }
    }

    #[test]
    fn a_status_reads_back() {
        let s = status("failed");
        assert_eq!(Status::parse(s.json().as_bytes()), Some(s));
        let empty = Status::default();
        assert_eq!(Status::parse(empty.json().as_bytes()), Some(empty));
        assert_eq!(Status::parse(b"{\"state\": \"run"), None);
    }

    /// Two runs cannot save to one file through different links. The folder
    /// that a link names is made before the training.
    #[cfg(unix)]
    #[test]
    fn a_link_shares_the_lock_of_its_file() {
        let dir = folder("links");
        for link in ["a.ck", "b.ck"] {
            std::os::unix::fs::symlink("disk/m.ck", dir.join(link)).unwrap();
        }
        let _lock = claim(&dir.join("a.ck")).unwrap().unwrap();
        for other in ["b.ck", "disk/m.ck"] {
            let e = claim(&dir.join(other)).unwrap_err();
            assert!(e.contains("another run"), "{e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A person who trains again on better examples and stops it by accident
    /// must not take the old answers for new ones.
    #[test]
    fn a_model_of_an_earlier_run_is_not_that_of_the_last() {
        let dir = folder("older");
        let save = dir.join("a.bin");
        std::fs::write(&save, "old").unwrap();
        assert_eq!(is_older(&save), Ok(()));
        let write = |state: &str, older: Option<String>| {
            let older = Status {
                older,
                ..status(state)
            };
            std::fs::write(status_file(&save), older.json()).unwrap();
        };
        for (state, word) in [("running", "died"), ("failed", "failed")] {
            write(state, mark(&save));
            assert!(is_older(&save).unwrap_err().contains(word));
            // It had no older one or did not get to look.
            write(state, None);
            assert_eq!(is_older(&save), Ok(()));
        }
        write("done", mark(&save));
        assert_eq!(is_older(&save), Ok(()));
        write("running", mark(&save));
        let lock = claim(&save).unwrap().unwrap();
        assert!(is_older(&save).unwrap_err().contains("is training"));
        // The run saved since.
        std::fs::write(&save, "newer").unwrap();
        assert_eq!(is_older(&save), Ok(()));
        drop(lock);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The process of this status lives, but it is not the run.
    #[test]
    fn a_run_without_its_lock_died() {
        let dir = folder("died");
        let save = dir.join("a.bin");
        assert!(look(&save).unwrap_err().contains("found no run"));
        let lock = claim(&save).unwrap().unwrap();
        assert!(matches!(look(&save), Ok(Found::Running(_))));
        std::fs::write(status_file(&save), status("running").json()).unwrap();
        assert_eq!(look(&save), Ok(Found::Running(status("running"))));
        let e = claim(&save).unwrap_err();
        assert!(e.contains("another run (process "), "{e}");
        drop(lock);
        assert_eq!(look(&save), Ok(Found::Died(status("running"))));
        std::fs::write(status_file(&save), status("done").json()).unwrap();
        assert_eq!(look(&save), Ok(Found::Ended(status("done"))));
        // A new run that is killed before it has a status leaves the last one,
        // which says how to go on.
        drop(claim(&save).unwrap());
        assert_eq!(look(&save), Ok(Found::Ended(status("done"))));
        // A new run does not show the state of the last one.
        begin(&save, claim(&save).unwrap().unwrap(), None);
        assert!(matches!(look(&save), Ok(Found::Running(s)) if s.step == 0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A folder that moves while a run waits for the lock in it takes the lock
    /// along. The run needs the one in the new folder.
    #[cfg(unix)]
    #[test]
    fn a_lock_that_moved_away_is_none() {
        let dir = folder("moved");
        let save = dir.join("out/a.ck");
        let first = claim(&save).unwrap().unwrap();
        std::thread::scope(|s| {
            let second = s.spawn(|| claim(&save));
            std::thread::sleep(Duration::from_millis(20));
            std::fs::rename(dir.join("out"), dir.join("gone")).unwrap();
            let new = claim(&save).unwrap();
            drop(first);
            // Not both of them have the place.
            let second = second.join().unwrap();
            assert!(new.is_some() && second.is_err(), "{second:?}");
        });
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Two runs that start at once on a lock with a second name, which
    /// `frugl status` looks at. One of them has it and the other file stays as
    /// it is.
    #[cfg(unix)]
    #[test]
    fn a_lock_with_a_second_name_goes_to_one_run() {
        let dir = folder("second");
        let round = |dir: PathBuf| {
            std::fs::create_dir(&dir).unwrap();
            let (save, other) = (dir.join("a.ck"), dir.join("other"));
            std::fs::write(&other, "other").unwrap();
            std::fs::hard_link(&other, lock_file(&save)).unwrap();
            let start = std::sync::Barrier::new(3);
            let run = || {
                start.wait();
                claim(&save)
            };
            let runs = std::thread::scope(|s| {
                let runs = [s.spawn(run), s.spawn(run)];
                start.wait();
                for _ in 0..20 {
                    try_lock(&File::open(&other).unwrap(), true);
                }
                runs.map(|r| r.join().unwrap())
            });
            assert_eq!(runs.iter().filter(|r| r.is_ok()).count(), 1, "{runs:?}");
            assert_eq!(std::fs::read(&other).unwrap(), b"other");
        };
        for part in 0..3 {
            std::thread::scope(|s| {
                for i in 0..40 {
                    let dir = dir.join(format!("{part}-{i}"));
                    s.spawn(|| round(dir));
                }
            });
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn times_in_words() {
        assert_eq!(in_words(-3.0), "0 s");
        assert_eq!(in_words(59.6), "1 min 0 s");
        assert_eq!(in_words(200.0), "3 min 20 s");
        assert_eq!(in_words(7500.0), "2 h 5 min");
    }
}
