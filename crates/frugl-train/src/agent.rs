//! The runs of an agent that GRPO trains on.
//!
//! An agent is any command that asks a model through OpenAI's chat API. It
//! reads a prompt on stdin and prints its answer. Each request of a run is a
//! call: the model read the tokens of a prompt and wrote a reply. The loss
//! trains on these tokens as they were, never on text made into tokens again,
//! so it sees what the model saw.

use crate::io_message;
use crate::reward::{Group, os};
use crate::{RowLogits, Widths};
use std::io::{ErrorKind, Read, Write};
use std::path::Path;
use std::process::{Child, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// Tokens that the model read and wrote one after another.
#[derive(Clone, PartialEq, Debug)]
pub struct AgentRow {
    pub tokens: Vec<u32>,
    /// Whether the model wrote each token. The loss counts these only.
    pub wrote: Vec<bool>,
}

impl AgentRow {
    pub fn new(prompt: &[u32], reply: &[u32]) -> AgentRow {
        AgentRow {
            tokens: [prompt, reply].concat(),
            wrote: [vec![false; prompt.len()], vec![true; reply.len()]].concat(),
        }
    }
}

/// What one run of an agent did.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct AgentRun {
    /// What the agent printed, which the reward command scores.
    pub output: String,
    pub rows: Vec<AgentRow>,
}

impl AgentRun {
    /// Adds a call that read `prompt` and wrote `reply`. A prompt that goes
    /// on from all the tokens of an earlier call goes on in its row. Any
    /// other starts a row, as when the agent leaves out old messages or the
    /// chat template writes an old reply in another way.
    pub fn call(&mut self, prompt: &[u32], reply: &[u32]) {
        let new = AgentRow::new(prompt, reply);
        match (self.rows.iter_mut()).find(|r| prompt.starts_with(&r.tokens)) {
            Some(row) => {
                let n = row.tokens.len();
                row.tokens.extend(&new.tokens[n..]);
                row.wrote.extend(&new.wrote[n..]);
            }
            None => self.rows.push(new),
        }
    }

    /// The tokens that the model wrote.
    pub fn written(&self) -> usize {
        let wrote = self.rows.iter().flat_map(|r| &r.wrote);
        wrote.filter(|w| **w).count()
    }
}

/// The runs that a step asks for.
pub struct AgentCalls<'a> {
    pub command: &'a str,
    /// Where the command runs.
    pub dir: &'a Path,
    /// The prompt of each run and what seeds its draws.
    pub runs: &'a [(&'a str, u64)],
    /// The most tokens of a reply.
    pub tokens: usize,
    pub temperature: f64,
    /// The rows that the model runs at once and what its prefills read.
    pub rows: (usize, Widths),
}

type RunAgents<'a> = dyn Fn(&AgentCalls, &mut RowLogits) -> Result<Vec<AgentRun>, String> + 'a;

/// Runs an agent for each of the runs asked for, with the given model
/// answering its requests, and gives the runs in the same order.
#[derive(Clone, Copy)]
pub struct Agents<'a>(pub &'a RunAgents<'a>);

impl std::fmt::Debug for Agents<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("Agents")
    }
}

/// How long the output of an agent that ended may stay open. Only a process
/// that left its group, or on Windows one that it left behind, holds it.
const GRACE: Duration = Duration::from_secs(1);

/// What an agent that ended left.
pub struct AgentEnd {
    pub stdout: String,
    pub stderr: String,
    pub status: ExitStatus,
}

/// A running agent. Dropping it stops the command and every process it
/// started.
pub struct AgentProcess {
    child: Child,
    /// What it wrote to stdout and to stderr so far.
    written: [Arc<Mutex<Vec<u8>>>; 2],
    /// Has no sender once both are closed.
    open: Receiver<()>,
    /// How the command ended and when.
    exit: Option<(ExitStatus, Instant)>,
    group: Option<Group>,
}

impl AgentProcess {
    /// Starts `command` with the shell in `dir`, with the `prompt` on stdin
    /// and `url` as the address of OpenAI's API.
    pub fn start(
        command: &str,
        dir: &Path,
        prompt: &str,
        url: &str,
    ) -> Result<AgentProcess, String> {
        let mut shell = os::shell(command);
        if !dir.as_os_str().is_empty() {
            shell.current_dir(dir);
        }
        // A proxy of the user does not reach this address.
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        for (name, other) in [("NO_PROXY", "no_proxy"), ("no_proxy", "NO_PROXY")] {
            shell.env(name, without_proxy(var(name).or_else(|| var(other))));
        }
        let mut child = shell
            .env("OPENAI_BASE_URL", url)
            .env("OPENAI_API_KEY", "none")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("the agent command `{command}`: {}", io_message(&e)))?;
        let group = Group::of(&child);
        let (Some(mut stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err(format!("the agent command `{command}` has no pipes"));
        };
        let prompt = prompt.to_string();
        thread::spawn(move || {
            os::keep_closed_pipes_from_ending_us(&stdin);
            // An agent may not read all of it.
            let _ = stdin.write_all(prompt.as_bytes());
        });
        let (send, open) = mpsc::channel();
        let written = [collect(stdout, send.clone()), collect(stderr, send)];
        Ok(AgentProcess {
            child,
            written,
            open,
            exit: None,
            group,
        })
    }

    /// Whether the command ended. What it left running ends with it.
    fn exited(&mut self) -> bool {
        if self.exit.is_none()
            && let Ok(Some(status)) = self.child.try_wait()
        {
            // From here on the id can become that of another process.
            self.group = None;
            // The id names the group as long as a process is in it. Windows
            // finds no process by a parent that ended.
            if cfg!(unix) {
                os::kill_all(&mut self.child);
            }
            self.exit = Some((status, Instant::now()));
        }
        self.exit.is_some()
    }

    /// Stops the command and every process it started. Returns whether it
    /// still ran. [`AgentProcess::ended`] then gives what it wrote so far.
    pub fn stop(&mut self) -> bool {
        let runs = !self.exited();
        if runs {
            os::kill_all(&mut self.child);
        }
        runs
    }

    /// What the agent wrote and how it ended, once it has.
    pub fn ended(&mut self) -> Option<AgentEnd> {
        self.exited();
        let (status, at) = self.exit?;
        let closed = self.open.try_recv() == Err(TryRecvError::Disconnected);
        if !closed && at.elapsed() < GRACE {
            return None;
        }
        let [stdout, stderr] = self.written.each_ref().map(|w| {
            let text = w.lock().unwrap_or_else(PoisonError::into_inner);
            String::from_utf8_lossy(&text).into_owned()
        });
        Some(AgentEnd {
            stdout,
            stderr,
            status,
        })
    }
}

/// The hosts `old` that need no proxy and this computer. A `*` stands for all
/// hosts only if it is alone.
fn without_proxy(old: Option<String>) -> String {
    match old {
        None => "127.0.0.1".into(),
        Some(old) if old.trim() == "*" => old,
        Some(old) => format!("{old},127.0.0.1"),
    }
}

/// Reads `pipe` to its end on a thread, which then drops `open`. The text can
/// be read meanwhile.
fn collect(mut pipe: impl Read + Send + 'static, open: Sender<()>) -> Arc<Mutex<Vec<u8>>> {
    let text = Arc::new(Mutex::new(Vec::new()));
    let to = Arc::clone(&text);
    thread::spawn(move || {
        let _open = open;
        let mut chunk = [0; 4096];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) => return,
                Ok(n) => {
                    let mut to = to.lock().unwrap_or_else(PoisonError::into_inner);
                    to.extend_from_slice(&chunk[..n]);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(_) => return,
            }
        }
    });
    text
}

impl Drop for AgentProcess {
    fn drop(&mut self) {
        if self.stop() {
            self.group = None;
            let _ = self.child.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_goes_on_in_the_row_whose_tokens_it_starts_with() {
        let mut run = AgentRun::default();
        run.call(&[1, 2], &[3, 4]);
        run.call(&[1, 2, 3, 4, 5], &[6]);
        assert_eq!(run.rows.len(), 1);
        assert_eq!(run.rows[0].tokens, [1, 2, 3, 4, 5, 6]);
        let wrote = [false, false, true, true, false, true];
        assert_eq!(run.rows[0].wrote, wrote);
        // The template left out token 3, so the model read other tokens.
        run.call(&[1, 2, 4, 5], &[7]);
        // A request that is sent again is a call of its own.
        run.call(&[1, 2, 4, 5], &[8]);
        assert_eq!(run.rows[1], AgentRow::new(&[1, 2, 4, 5], &[7]));
        assert_eq!(run.rows[2], AgentRow::new(&[1, 2, 4, 5], &[8]));
        assert_eq!(run.written(), 5);
    }

    #[test]
    fn this_computer_needs_no_proxy() {
        let hosts = |old: &str| without_proxy(Some(old.into()));
        assert_eq!(without_proxy(None), "127.0.0.1");
        assert_eq!(hosts("a.example,b"), "a.example,b,127.0.0.1");
        assert_eq!(hosts("*"), "*");
    }

    /// Waits until `p` ended, for at most ten seconds.
    #[cfg(unix)]
    fn end(p: &mut AgentProcess) -> AgentEnd {
        let start = Instant::now();
        loop {
            if let Some(end) = p.ended() {
                return end;
            }
            assert!(start.elapsed() < Duration::from_secs(10), "it did not end");
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// A process that the agent leaves behind holds its output open.
    #[cfg(unix)]
    #[test]
    fn a_run_ends_with_its_shell_and_ends_what_it_left() {
        let run = |command: &str| AgentProcess::start(command, Path::new(""), "", "url").unwrap();
        let start = Instant::now();
        let file = std::env::temp_dir().join(format!("frugl-left-{}", std::process::id()));
        let helper = format!("(sleep 2; echo late > '{}'; sleep 60)", file.display());
        let left = end(&mut run(&format!(
            "{helper} & echo half; echo why >&2; exit 3"
        )));
        assert_eq!(left.status.code(), Some(3));
        assert_eq!([left.stdout, left.stderr], ["half\n", "why\n"]);
        thread::sleep(Duration::from_secs(3).saturating_sub(start.elapsed()));
        assert!(!file.exists(), "it still runs");
        // One that is stopped gives what it wrote.
        let mut p = run("echo half; sleep 60; echo late");
        while p.written[0].lock().unwrap().is_empty() {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(p.ended().is_none() && p.stop());
        let stopped = end(&mut p);
        assert!(!stopped.status.success());
        assert_eq!(stopped.stdout, "half\n");
    }
}
