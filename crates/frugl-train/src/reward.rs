//! A reward command: a checker program that scores the replies to a
//! prompt. It is started once and speaks JSON lines. For each group of
//! replies frugl writes `{"task":<the prompt's line>,"replies":[...]}` and
//! reads back `{"rewards":[...],"info":[...]}`: a finite number for each
//! reply and, if the command gives them, a JSON value of notes for each.
//!
//! It fails closed. A wrong count, a reward that is not a finite number, a
//! line that is not such an object, the command ending and no answer within
//! the time limit each stop the command and give an error with the end of
//! its stderr, never a made-up score. One group is out at a time, so the
//! command decides how many replies it scores at once.

use crate::io_message;
use crate::json::{Json, quote};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ExitStatus, Stdio};
use std::sync::atomic::{AtomicI32, Ordering::SeqCst};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// The longest line the command may write, which bounds what an answer
/// can take.
const MAX_LINE: u64 = 1 << 20;
/// The largest reward, and the smallest is minus this. The mean of a group and
/// the squares of its distances from it stay finite in f64.
const MAX_REWARD: f64 = 1e100;
/// How much of the end of the command's stderr an error shows.
const STDERR_TAIL: usize = 4096;
/// How long a command that closed its output gets to exit by itself, and
/// how long its stderr gets to arrive after it is stopped.
const GRACE: Duration = Duration::from_secs(1);

/// The process groups of the reward and agent commands that run, for the
/// handler of a signal that ends this process. One that does not find room is
/// only missed there.
static GROUPS: [AtomicI32; 256] = [const { AtomicI32::new(0) }; 256];

/// The place of a command in [`GROUPS`]. Drop it before the command is reaped,
/// as its id can become that of another process then.
pub(crate) struct Group(&'static AtomicI32);

impl Group {
    pub(crate) fn of(child: &Child) -> Option<Group> {
        let id = i32::try_from(child.id()).ok()?;
        let free = |g: &&AtomicI32| g.compare_exchange(0, id, SeqCst, SeqCst).is_ok();
        GROUPS.iter().find(free).map(Group)
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        self.0.store(0, SeqCst);
    }
}

/// Stops the reward and agent commands and what they started, for a process
/// that ends right after. The handler of a signal may call this.
#[cfg(unix)]
pub fn end_commands() {
    for g in &GROUPS {
        let id = g.load(SeqCst);
        if id > 0 {
            os::kill_group(id);
        }
    }
}

/// A running reward command. Dropping it stops the command and every
/// process it started.
pub struct Reward {
    command: String,
    /// How long [`Reward::score`] waits for an answer.
    pub(crate) timeout: Duration,
    child: Child,
    group: Option<Group>,
    /// Whether the command was stopped, and how it ended.
    stopped: Option<Option<ExitStatus>>,
    requests: Sender<Vec<u8>>,
    lines: Receiver<Result<Vec<u8>, String>>,
    stderr: Arc<Mutex<Vec<u8>>>,
    stderr_done: Receiver<()>,
}

/// The scores of a group of replies, in the order of the replies.
#[derive(Clone, PartialEq, Debug)]
pub struct Scores {
    pub rewards: Vec<f64>,
    /// The command's notes on each reply, `Json::Null` for each when it
    /// gives none.
    pub info: Vec<Json>,
}

impl Reward {
    /// Starts `command` with the shell in `dir`, or in the current
    /// directory if `dir` is empty. Each call to [`Reward::score`] waits at
    /// most `timeout` for its answer.
    pub fn start(command: &str, dir: &Path, timeout: Duration) -> Result<Reward, String> {
        let mut shell = os::shell(command);
        if !dir.as_os_str().is_empty() {
            shell.current_dir(dir);
        }
        let mut child = shell
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("the reward command `{command}`: {}", io_message(&e)))?;
        let (Some(mut stdin), Some(stdout), Some(mut err)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err(format!("the reward command `{command}` has no pipes"));
        };
        // Writing happens on a thread so that a command that stops reading
        // cannot hold up `score` past its time limit.
        let (requests, todo) = mpsc::channel::<Vec<u8>>();
        thread::spawn(move || {
            os::keep_closed_pipes_from_ending_us(&stdin);
            for r in todo {
                if stdin.write_all(&r).and_then(|()| stdin.flush()).is_err() {
                    return;
                }
            }
        });
        let (send, lines) = mpsc::channel();
        thread::spawn(move || {
            let mut out = BufReader::new(stdout);
            loop {
                let mut line = Vec::new();
                let line = match (&mut out).take(MAX_LINE + 1).read_until(b'\n', &mut line) {
                    Ok(0) => return,
                    Ok(_) if line.len() as u64 > MAX_LINE => {
                        Err(format!("wrote a line over {} MiB", MAX_LINE >> 20))
                    }
                    Ok(_) => Ok(line),
                    Err(e) => Err(io_message(&e)),
                };
                let failed = line.is_err();
                if send.send(line).is_err() || failed {
                    return;
                }
            }
        });
        let stderr = Arc::new(Mutex::new(Vec::new()));
        let (done, stderr_done) = mpsc::channel();
        let tail = Arc::clone(&stderr);
        thread::spawn(move || {
            let _done = done;
            let mut chunk = [0; 4096];
            while let Ok(n @ 1..) = err.read(&mut chunk) {
                let Ok(mut tail) = tail.lock() else { return };
                tail.extend_from_slice(&chunk[..n]);
                let over = tail.len().saturating_sub(STDERR_TAIL);
                tail.drain(..over);
            }
        });
        Ok(Reward {
            command: command.to_string(),
            timeout,
            group: Group::of(&child),
            child,
            stopped: None,
            requests,
            lines,
            stderr,
            stderr_done,
        })
    }

    /// Scores `replies` to the prompt `task`, which is one line of JSON
    /// that the command gets as it is. On an error the command is stopped.
    pub fn score(&mut self, task: &str, replies: &[&str]) -> Result<Scores, String> {
        if self.stopped.is_some() {
            let c = &self.command;
            return Err(format!(
                "the reward command `{c}` was stopped after an error"
            ));
        }
        if let Ok(line) = self.lines.try_recv() {
            let what = match line {
                Ok(line) => format!(
                    "wrote `{}` before it got the replies. Write one line for each group, and \
                     anything else to stderr",
                    shown(&line)
                ),
                Err(e) => e,
            };
            return Err(self.fail(what, false));
        }
        let replies_json: Vec<String> = replies.iter().map(|r| quote(r)).collect();
        let request = format!(
            "{{\"task\":{task},\"replies\":[{}]}}\n",
            replies_json.join(",")
        );
        // A failed send means the writer has stopped, which the read below
        // reports with the command's status.
        let _ = self.requests.send(request.into_bytes());
        let line = match self.lines.recv_timeout(self.timeout) {
            Ok(Ok(line)) => line,
            Ok(Err(e)) => return Err(self.fail(e, false)),
            Err(RecvTimeoutError::Timeout) => {
                let what = format!(
                    "gave no scores within {:?}. A command that keeps its output in a buffer \
                     must flush it after each line, as print(..., flush=True) does in Python",
                    self.timeout
                );
                return Err(self.fail(what, false));
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(self.fail("ended before it scored the replies".into(), true));
            }
        };
        scores(&line, replies.len()).map_err(|what| self.fail(what, false))
    }

    /// Whether the command ends within `wait` though no replies came, as one
    /// does that misses a module.
    pub(crate) fn ends_unasked(&mut self, wait: Duration) -> bool {
        self.lines.recv_timeout(wait) == Err(RecvTimeoutError::Disconnected)
    }

    /// Stops the command and gives the error `what` with the end of the
    /// command's stderr. `ended` is for a command that closed its output:
    /// it gets a moment to exit by itself, and the error gives its status.
    fn fail(&mut self, what: String, ended: bool) -> String {
        if ended {
            let _ = self.stderr_done.recv_timeout(GRACE);
        }
        let status = self.stop();
        let _ = self.stderr_done.recv_timeout(GRACE);
        let status = match status {
            Some(s) if ended && s.success() => {
                format!(" ({s}). It must answer groups until its input ends")
            }
            Some(s) if ended => format!(" ({s})"),
            _ => String::new(),
        };
        let tail = self.stderr.lock().map(|t| t.clone()).unwrap_or_default();
        let tail = String::from_utf8_lossy(&tail);
        let tail = match tail.trim() {
            "" => ". It wrote nothing to stderr".to_string(),
            t => format!(". The end of its stderr:\n{t}"),
        };
        format!("the reward command `{}` {what}{status}{tail}", self.command)
    }

    /// Stops the command and every process it started, once.
    fn stop(&mut self) -> Option<ExitStatus> {
        *self.stopped.get_or_insert_with(|| {
            os::kill_all(&mut self.child);
            self.group = None;
            self.child.wait().ok()
        })
    }
}

impl Drop for Reward {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Reads the answer `line` for a group of `n` replies.
fn scores(line: &[u8], n: usize) -> Result<Scores, String> {
    let answer = Json::parse(line).ok();
    let Some(Json::Arr(rewards)) = answer.as_ref().and_then(|a| a.get("rewards")) else {
        return Err(format!(
            "wrote `{}`, not an object with `rewards`. Write one line such as \
             {{\"rewards\": [1.0, 0.0]}} for each group, with a finite number for each of its {n} \
             replies, and anything else to stderr",
            shown(line)
        ));
    };
    if rewards.len() != n {
        return Err(format!(
            "gave {} rewards for {n} replies. Write a number for each reply, in their order",
            rewards.len()
        ));
    }
    let rewards = (rewards.iter().enumerate())
        .map(|(i, r)| match r.as_f64().filter(|r| r.is_finite()) {
            Some(r) if r.abs() <= MAX_REWARD => Ok(r),
            Some(r) => Err(format!(
                "gave {r:e} as the reward of reply {} of {n}. A reward beyond {MAX_REWARD:e} is \
                 too large to average, so write a number nearer to the others, such as -1 for a \
                 reply that fails",
                i + 1
            )),
            None => {
                let text = match r {
                    Json::Num(n) => n.clone(),
                    r => r.tojson(),
                };
                Err(format!(
                    "gave `{}` as the reward of reply {} of {n}, not a finite number",
                    shown(text.as_bytes()),
                    i + 1
                ))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let info = match answer.as_ref().and_then(|a| a.get("info")) {
        None => vec![Json::Null; n],
        Some(Json::Arr(info)) if info.len() == n => info.clone(),
        Some(Json::Arr(info)) => {
            return Err(format!("gave {} `info` values for {n} replies", info.len()));
        }
        Some(_) => return Err("gave an `info` that is not a list".into()),
    };
    Ok(Scores { rewards, info })
}

/// The start of `text` for an error, on one line.
fn shown(text: &[u8]) -> String {
    let text = String::from_utf8_lossy(text);
    let text = text.trim();
    match text.char_indices().nth(200) {
        Some((at, _)) => format!("{}...", &text[..at]),
        None => text.to_string(),
    }
}

#[cfg(unix)]
pub(crate) mod os {
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command};

    pub fn shell(command: &str) -> Command {
        let mut c = Command::new("sh");
        c.arg("-c").arg(command).process_group(0);
        c
    }

    /// Makes writing from this thread to `pipe`, whose command may have ended,
    /// an error and not the end of frugl, which stops quietly when its own
    /// output closes. macOS sends SIGPIPE to the whole process, so there the
    /// pipe itself is told to send none.
    #[cfg(target_os = "macos")]
    pub fn keep_closed_pipes_from_ending_us(pipe: &std::process::ChildStdin) {
        use std::os::fd::AsRawFd;
        const F_SETNOSIGPIPE: i32 = 73;
        unsafe extern "C" {
            fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        }
        // SAFETY: the pipe is open and the command takes an int.
        unsafe { fcntl(pipe.as_raw_fd(), F_SETNOSIGPIPE, 1i32) };
    }

    /// Makes writing from this thread to a pipe whose command has ended an
    /// error and not the end of frugl, which stops quietly when its own
    /// output closes. It blocks SIGPIPE, which goes to the thread that writes.
    #[cfg(not(target_os = "macos"))]
    pub fn keep_closed_pipes_from_ending_us(_: &std::process::ChildStdin) {
        block_sigpipe();
    }

    /// Runs `write`, whose writes to a closed pipe are errors and do not end
    /// frugl.
    #[cfg(target_os = "macos")]
    pub fn without_sigpipe<T>(write: impl FnOnce() -> T) -> T {
        const SIGPIPE: i32 = 13;
        const SIG_IGN: usize = 1;
        const SIG_ERR: usize = usize::MAX;
        unsafe extern "C" {
            fn signal(signal: i32, action: usize) -> usize;
        }
        // The action is that of the whole process, so one at a time.
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `SIG_IGN` is an action that `signal` takes for SIGPIPE.
        let old = unsafe { signal(SIGPIPE, SIG_IGN) };
        let out = write();
        if old != SIG_ERR {
            // SAFETY: `old` is the action that the call above gave.
            unsafe { signal(SIGPIPE, old) };
        }
        out
    }

    /// Runs `write`, whose writes to a closed pipe are errors and do not end
    /// frugl. The signal goes to the thread that writes, so one of its own
    /// blocks it for itself alone.
    #[cfg(not(target_os = "macos"))]
    pub fn without_sigpipe<T: Send>(write: impl FnOnce() -> T + Send) -> T {
        std::thread::scope(|s| {
            let write = || {
                block_sigpipe();
                write()
            };
            match s.spawn(write).join() {
                Ok(out) => out,
                Err(e) => std::panic::resume_unwind(e),
            }
        })
    }

    /// Blocks SIGPIPE in this thread.
    #[cfg(not(target_os = "macos"))]
    fn block_sigpipe() {
        const SIGPIPE: i32 = 13;
        const SIG_BLOCK: i32 = if cfg!(any(target_os = "linux", target_os = "android")) {
            0
        } else {
            1
        };
        unsafe extern "C" {
            fn sigemptyset(set: *mut u64) -> i32;
            fn sigaddset(set: *mut u64, sig: i32) -> i32;
            fn pthread_sigmask(how: i32, set: *const u64, old: *mut u64) -> i32;
        }
        // A signal set takes 128 bytes on Linux and less elsewhere.
        let mut set = [0u64; 16];
        // SAFETY: `set` has room for a signal set and lives through the calls,
        // which take the old mask as null.
        unsafe {
            sigemptyset(set.as_mut_ptr());
            sigaddset(set.as_mut_ptr(), SIGPIPE);
            pthread_sigmask(SIG_BLOCK, set.as_ptr(), std::ptr::null_mut());
        }
    }

    /// Kills the command's process group, which holds every process it
    /// started that did not leave it. The command is not reaped yet, so
    /// its id still names the group.
    pub fn kill_all(child: &mut Child) {
        if let Ok(pid) = i32::try_from(child.id()) {
            kill_group(pid);
        }
        let _ = child.kill();
    }

    /// Kills the process group `group`. The handler of a signal may call this.
    pub fn kill_group(group: i32) {
        unsafe extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        const SIGKILL: i32 = 9;
        // SAFETY: `kill` takes no pointers.
        unsafe { kill(-group, SIGKILL) };
    }
}

#[cfg(windows)]
pub(crate) mod os {
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command, Stdio};

    /// cmd reads the command as it is written. With `/S` it drops the outer
    /// quotes only, and `/D` skips the user's startup commands.
    pub fn shell(command: &str) -> Command {
        let mut c = Command::new("cmd");
        c.args(["/D", "/S", "/C"]).raw_arg(format!("\"{command}\""));
        c
    }

    /// Kills the command and the processes under it. Windows finds them by
    /// their parents, so one whose parent has ended stays.
    pub fn kill_all(child: &mut Child) {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &child.id().to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = child.kill();
    }

    pub fn keep_closed_pipes_from_ending_us(_: &std::process::ChildStdin) {}

    pub fn without_sigpipe<T>(write: impl FnOnce() -> T) -> T {
        write()
    }
}

#[cfg(not(any(unix, windows)))]
pub(crate) mod os {
    use std::process::{Child, Command};

    pub fn shell(command: &str) -> Command {
        Command::new(command)
    }

    pub fn kill_all(child: &mut Child) {
        let _ = child.kill();
    }

    pub fn keep_closed_pipes_from_ending_us(_: &std::process::ChildStdin) {}

    pub fn without_sigpipe<T>(write: impl FnOnce() -> T) -> T {
        write()
    }
}
