//! The agent of an `agent` clause: runs its command and answers its requests
//! with the model that trains.

use crate::app::new_token;
use crate::interrupt;
use crate::serve::{Job, Kept, Model, Running, Runs, accept_runs};
use frugl_train::{AgentCalls, AgentProcess, AgentRun, Draw, Rng, RowLogits, Template, Trainer};
use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::net::TcpListener;
use std::path::Path;
use std::sync::{Arc, mpsc::Receiver};
use std::time::{Duration, Instant};

/// How long a run may take, in seconds, with the replies of the model.
const LIMIT: u64 = 600;
/// Sets another limit.
const LIMIT_VAR: &str = "FRUGL_AGENT_SECONDS";

/// How often to look whether an agent ended.
const LOOK: Duration = Duration::from_millis(5);

/// The addresses of the runs, `/run/TOKEN-N/v1` for the run `N`. Others who use
/// the computer reach the port too, so they must not guess one.
pub struct Door {
    token: String,
}

impl Door {
    /// The path of the run `n`.
    fn path(&self, n: usize) -> String {
        format!("/run/{}-{n}", self.token)
    }

    /// The run whose address `path` starts with and the rest of `path`.
    pub fn run_of<'p>(&self, path: &'p str) -> Option<(usize, &'p str)> {
        let run = path.strip_prefix("/run/")?;
        let run = run.strip_prefix(&self.token)?.strip_prefix('-')?;
        let at = run.find('/')?;
        Some((run[..at].parse().ok()?, &run[at..]))
    }
}

/// Runs agents and answers them.
pub struct AgentServer<'a> {
    model: Model<'a>,
    port: u16,
    door: Arc<Door>,
    jobs: Receiver<Job>,
    /// The tokens that the model sees and those that a reply draws from.
    size: usize,
    classes: usize,
    /// Whether a row of the cache goes back only a few tokens.
    window: bool,
    /// The number of the next run. No two runs have the same one, so a
    /// request that comes after its run ended counts for no other.
    next: Cell<usize>,
    /// Whether any run got a reply.
    replied: Cell<bool>,
    /// How long a run may take, and whether the output says that one took
    /// longer.
    limit: Duration,
    told: Cell<bool>,
}

impl<'a> AgentServer<'a> {
    /// The server for the program of `t`, with the chat template next to the
    /// file `tokenizer`.
    pub fn new(
        t: &'a Trainer,
        template: &'a Template,
        name: String,
    ) -> Result<AgentServer<'a>, String> {
        let tk = t.tokenizer().ok_or("an `agent` clause needs --tokenizer")?;
        let model = Model {
            id: name,
            tk,
            template,
            stops: template.stops(tk)?,
            draw: Draw::new(0.0, 0),
            seed: 0,
            longest: 0,
            eyes: Err(String::new()),
        };
        let limit = match std::env::var(LIMIT_VAR) {
            Ok(s) => (s.parse().ok().filter(|n| (1..=1 << 30).contains(n)))
                .ok_or_else(|| format!("{LIMIT_VAR} is {s:?}, not a number of seconds"))?,
            Err(_) => LIMIT,
        };
        let bad = |e: std::io::Error| format!("127.0.0.1: {}", frugl_train::io_message(&e));
        let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(bad)?;
        let port = listener.local_addr().map_err(bad)?.port();
        let context = t.context(frugl_train::Device::Cpu);
        let door = Arc::new(Door {
            token: new_token()?,
        });
        Ok(AgentServer {
            jobs: accept_runs(listener, &model, &door)?,
            model,
            port,
            door,
            size: t.shape[1],
            classes: context.classes(),
            window: context.has_window(),
            next: Cell::new(0),
            replied: Cell::new(false),
            limit: Duration::from_secs(limit),
            told: Cell::new(false),
        })
    }

    /// Runs the agent for each of the runs of `c`, as many at once as the
    /// model has rows.
    pub fn run(&self, c: &AgentCalls, logits: &mut RowLogits) -> Result<Vec<AgentRun>, String> {
        let (rows, widths) = c.rows;
        let mut held = vec![Vec::new(); rows];
        let mut tops = self.window.then(|| vec![0; rows]);
        let mut out: Vec<AgentRun> = Vec::with_capacity(c.runs.len());
        let mut errors = String::new();
        for runs in c.runs.chunks(rows) {
            let first = self.next.replace(self.next.get() + runs.len());
            let mut live = Vec::with_capacity(runs.len());
            let mut trained = HashMap::new();
            let until = Instant::now() + self.limit;
            for (n, &(prompt, seed)) in (first..).zip(runs) {
                let url = format!("http://127.0.0.1:{}{}/v1", self.port, self.door.path(n));
                live.push(Some(AgentProcess::start(c.command, c.dir, prompt, &url)?));
                trained.insert(n, (AgentRun::default(), Rng(seed)));
            }
            let mut kept = Kept::of_runs(Runs {
                runs: trained,
                temperature: c.temperature,
                tokens: c.tokens,
                until,
            });
            let mut texts = vec![(String::new(), String::new()); runs.len()];
            let (mut n, mut stopped) = (0, false);
            while live.iter().any(Option::is_some) {
                if let Ok(job) = self.jobs.recv_timeout(LOOK) {
                    let mut on = Running {
                        model: &self.model,
                        size: self.size,
                        classes: self.classes,
                        widths,
                        held: &mut held,
                        one: None,
                        tops: tops.as_mut(),
                        kept: &mut kept,
                        n: &mut n,
                    };
                    on.answer(logits, &mut VecDeque::from([job]), &self.jobs);
                }
                // Dropping the runs stops them.
                if interrupt::pressed() {
                    return Err("the run was told to end before a step was done".into());
                }
                for (p, text) in live.iter_mut().zip(&mut texts) {
                    if let Some(done) = p.as_mut().and_then(AgentProcess::ended) {
                        *text = (done.stdout, done.stderr);
                        *p = None;
                    }
                }
                if !stopped && Instant::now() >= until {
                    stopped = true;
                    let mut late = false;
                    for p in live.iter_mut().flatten() {
                        late |= p.stop();
                    }
                    if late && !self.told.replace(true) {
                        interrupt::tell(&format!(
                            "warning: the agent command `{}` did not end within {} s, so frugl \
                             stopped it. The reward scores what it printed so far. {LIMIT_VAR} \
                             sets another limit. This is said once",
                            c.command,
                            self.limit.as_secs()
                        ));
                    }
                }
            }
            let mut trained = kept.runs.take().map(|r| r.runs).unwrap_or_default();
            for (n, (text, stderr)) in (first..).zip(texts) {
                let mut run = trained.remove(&n).map(|r| r.0).unwrap_or_default();
                run.output = text;
                if errors.is_empty() {
                    errors = stderr;
                }
                out.push(run);
            }
        }
        // An agent may fail on a task. One whose every run asks nothing does
        // not know the address.
        let replied = self.replied.get() || out.iter().any(|r| !r.rows.is_empty());
        self.replied.set(replied);
        if !replied {
            let end: Vec<&str> = errors.lines().rev().take(5).collect();
            let end: String = end.iter().rev().map(|l| format!("\n  {l}")).collect();
            return Err(format!(
                "no run of the agent command `{}` got a reply. It has to send its requests \
                 to the address in the environment variable OPENAI_BASE_URL{end}",
                c.command
            ));
        }
        Ok(out)
    }
}

/// The chat template of the tokenizer at `path`.
pub fn template(t: &Trainer, path: Option<&Path>) -> Result<Template, String> {
    match (path, t.tokenizer()) {
        (Some(path), Some(tk)) => Template::find(path, tk),
        _ => Err("an `agent` clause needs --tokenizer with the tokenizer.json of the model".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_address_of_a_run_is_its_own() {
        let door = Door {
            token: "ab1".into(),
        };
        let path = door.path(12) + "/v1/models";
        assert_eq!(door.run_of(&path), Some((12, "/v1/models")));
        for wrong in [
            "/v1/models",
            "/run/12/v1/models",
            "/run/-12/v1/models",
            "/run/ab-12/v1/models",
            "/run/ab2-12/v1/models",
            "/run/ab1-/v1/models",
            "/run/ab1-12",
        ] {
            assert_eq!(door.run_of(wrong), None, "{wrong}");
        }
    }
}
