//! The runs of an agent that GRPO trains on.
//!
//! An agent is any command that asks a model through OpenAI's chat API. It
//! reads a prompt on stdin and prints its answer. Each request of a run is a
//! call: the model read the tokens of a prompt and wrote a reply. The loss
//! trains on these tokens as they were, never on text made into tokens again,
//! so it sees what the model saw.

use crate::io_message;
use crate::reward::os;
use crate::{RowLogits, Widths};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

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

/// A running agent. Dropping it stops the command and every process it
/// started.
pub struct AgentProcess {
    child: Child,
    done: Receiver<(String, String)>,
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
        let mut child = shell
            .env("OPENAI_BASE_URL", url)
            .env("OPENAI_API_KEY", "none")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("the agent command `{command}`: {}", io_message(&e)))?;
        let (Some(mut stdin), Some(mut stdout), Some(mut stderr)) =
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
        let errors = thread::spawn(move || {
            let mut text = Vec::new();
            let _ = stderr.read_to_end(&mut text);
            String::from_utf8_lossy(&text).trim().to_string()
        });
        let (send, done) = mpsc::channel();
        thread::spawn(move || {
            let mut text = Vec::new();
            let _ = stdout.read_to_end(&mut text);
            let text = String::from_utf8_lossy(&text).into_owned();
            let _ = send.send((text, errors.join().unwrap_or_default()));
        });
        Ok(AgentProcess { child, done })
    }

    /// What the agent wrote to stdout and to stderr, once it has ended.
    pub fn ended(&mut self) -> Option<(String, String)> {
        match self.done.try_recv() {
            Ok(out) => {
                let _ = self.child.wait();
                Some(out)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Default::default()),
        }
    }
}

impl Drop for AgentProcess {
    fn drop(&mut self) {
        // One that ended was waited for and its id may name another process.
        if matches!(self.child.try_wait(), Ok(None)) {
            os::kill_all(&mut self.child);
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
}
