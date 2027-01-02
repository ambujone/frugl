//! GRPO: for each prompt, draw a group of replies with the weights being
//! trained, score them with the reward command, and train on each reply
//! weighted by how much better it did than its group.
//!
//! Each reply is used for one update, from the weights that drew it, so the
//! probability ratio of PPO is 1 and cross entropy times the advantage gives
//! GRPO's gradient. The loss reads the advantage of each target as
//! `batch.adv`.
//!
//! With an `agent` clause a reply is a whole run of an agent: every call that
//! it made, scored once for what it printed (see [`crate::agent`]).

use crate::agent::{AgentCalls, AgentRow, AgentRun};
use crate::data::Prompts;
use crate::probe::{LIMIT, Watch, probe};
use crate::reward::Reward;
use crate::save::Keeper;
use crate::{
    Batch, Engine, Inputs, Log, Rng, RunOptions, Sampled, Scored, Source, Stop, TokenSampling,
    Trainer, tell,
};
use frugl_autodiff::sums_targets;
use frugl_front::{Eval, Grpo};
use frugl_ir::{BinaryOp, Op, UnaryOp};
use std::time::{Duration, Instant};

/// How long the reward command may take to score one group.
const REWARD_TIMEOUT: Duration = Duration::from_secs(300);

/// What one GRPO step did, for its log.
#[derive(Clone, PartialEq, Debug)]
pub struct GrpoLog {
    /// The mean reward of the step's replies.
    pub reward: f64,
    /// The reward that each group whose replies all got the same one gave
    /// to every one of them. Such a group teaches nothing, and the reward
    /// it agreed on says why: the mean of the step does not, since groups
    /// tied at different rewards average to one that no reply got.
    pub tied: Vec<f64>,
    /// The lowest and the highest reward of any reply of the step, which
    /// is the scale the rewards of this run are on.
    pub range: (f64, f64),
    /// The mean number of tokens of a reply, with its stop token.
    pub length: f64,
    /// How long the model took to write the replies.
    pub writing: Duration,
    /// How long the reward command took to score them.
    pub scoring: Duration,
}

/// A row of a batch with the reward and the advantage of its reply.
#[derive(Clone)]
struct Weighted {
    row: AgentRow,
    adv: f64,
    reward: f64,
}

impl Trainer {
    /// Trains with GRPO as `g` sets it: each optimizer step draws a group
    /// of replies to each of `accumulate` prompts of the first data
    /// source and runs the step on each group. If the rewards fail after
    /// a step, the run ends there and keeps the steps before, and the error
    /// comes with the losses and times.
    pub(crate) fn train_grpo(
        &self,
        engine: &mut dyn Engine,
        o: &RunOptions,
        done: u64,
        g: &Grpo,
        log: &mut dyn FnMut(&Log),
    ) -> Result<crate::Steps, String> {
        let prompts = self.prompts(&self.sources[0].1)?;
        if g.agent.is_some() {
            self.agents_can_start()?;
        }
        let b = self.shape[0];
        if g.agent.is_none() && g.group as usize != b {
            return Err(format!(
                "`sample group {}` needs batches of {} rows, but B is {b}",
                g.group, g.group
            ));
        }
        let mut rng = Rng(o.seed ^ 0xBB67_AE85_84CA_A73B);
        for _ in 0..done * self.accumulate as u64 {
            rng.next_u64();
        }
        let pick = |rng: &mut Rng, n: usize| -> Vec<usize> {
            (0..n).map(|_| rng.below(prompts.prompts.len())).collect()
        };
        // The prompts of the next steps.
        let picks = pick(&mut rng.clone(), 32);
        let command = (g.reward.as_str(), self.dir.as_path());
        let group = g.group as usize;
        let mut watch = probe(command, prompts, &picks, group, LIMIT, &mut |line: &str| {
            let _ = tell(line);
        });
        let mut reward = Reward::start(&g.reward, &self.dir, REWARD_TIMEOUT)?;
        let (mut losses, mut times) = (Vec::new(), Vec::new());
        let mut keeper = Keeper::new(o, done);
        if let Some(e) = self.eval.as_ref().filter(|_| o.eval_first && done == 0) {
            log(&Log {
                step: 0,
                loss: f64::NAN,
                tokens: 0,
                val: Some(self.eval_reward(engine, &mut reward, g, o, e)?),
                sample: None,
                grpo: None,
                named: Vec::new(),
            });
        }
        let mut failed = None;
        for k in done + 1..=done + o.steps {
            let picks = pick(&mut rng, self.accumulate);
            // Nothing trains before every group has its rewards, so without
            // them the params are those of the step before.
            let (batches, grpo) = match self.scored_groups(
                engine,
                (&mut reward, &mut watch),
                g,
                prompts,
                &picks,
                (o, k),
            ) {
                Ok(scored) => scored,
                // A step that was told to end leaves those before it.
                Err(_) if o.stopped() && !losses.is_empty() => break,
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            };
            // Groups that all tie have no gradient, but the optimizer takes the
            // step as in TRL. Where few replies score, its momentum is most of
            // what a rare good one teaches.
            let start = Instant::now();
            let mut tokens = 0;
            let loss = self.step_on(batches.len(), |j, micro| {
                let batch = &batches[j - 1];
                tokens += match batch {
                    Inputs::Tokens(b, _) if self.only_counts(b, micro) => 0,
                    _ => self.read_by(batch),
                };
                engine.step(k, j, micro, batch)
            })?;
            let time = start.elapsed();
            times.push(time);
            losses.push(loss);
            let mut val = None;
            if let Some(e) = self.eval.as_ref().filter(|e| k.is_multiple_of(e.every)) {
                match self.eval_reward(engine, &mut reward, g, o, e) {
                    Ok(v) => val = Some(v),
                    Err(_) if o.stopped() => {}
                    Err(e) => failed = Some(e),
                }
            }
            log(&Log {
                step: k,
                loss,
                tokens,
                val,
                sample: None,
                grpo: Some(grpo),
                named: engine.named(),
            });
            if failed.is_some() || o.stopped() || keeper.ends(engine, k, loss) {
                break;
            }
        }
        match failed {
            Some(e) if losses.is_empty() => Err(e),
            failed => Ok((losses, times, failed)),
        }
    }

    /// Draws a group of replies to each prompt of `picks` for step `k` of a
    /// run with the options `o` and scores them. Returns the batches of the
    /// step and its log.
    fn scored_groups(
        &self,
        engine: &mut dyn Engine,
        (reward, watch): (&mut Reward, &mut Watch),
        g: &Grpo,
        prompts: &Prompts,
        picks: &[usize],
        (o, k): (&RunOptions, u64),
    ) -> Result<(Vec<Inputs>, GrpoLog), String> {
        let n = g.group as usize;
        let draws: Vec<(usize, u64)> = (picks.iter().enumerate())
            .flat_map(|(i, &q)| (0..n).map(move |r| (q, draw_seed(o.seed, k, i * n + r))))
            .collect();
        let start = Instant::now();
        let replies = self.draw(engine, prompts, g, o, &draws)?;
        let (writing, mut scoring) = (start.elapsed(), Duration::ZERO);
        let (mut sum, mut tied, mut length) = (0.0, Vec::new(), 0);
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut groups = Vec::with_capacity(picks.len());
        let mut replies = replies.into_iter();
        for &q in picks {
            let group: Vec<AgentRun> = replies.by_ref().take(n).collect();
            let start = Instant::now();
            let rewards = self.score(reward, prompts, q, &group)?;
            scoring += start.elapsed();
            let texts: Vec<&str> = group.iter().map(|d| d.output.as_str()).collect();
            if let Some(w) = watch.group(prompts, q, &texts, &rewards) {
                let _ = tell(&format!("warning: {w}"));
            }
            sum += rewards.iter().sum::<f64>();
            length += group.iter().map(AgentRun::written).sum::<usize>();
            low = rewards.iter().copied().fold(low, f64::min);
            high = rewards.iter().copied().fold(high, f64::max);
            let adv = advantages(&rewards);
            // The group agreed on one reward, so any of them is it.
            if adv.is_none() {
                tied.extend(rewards.first().copied());
            }
            let teaches = adv.is_some();
            // Without advantages every weight is 0, so the group adds
            // nothing to the gradients.
            let adv = adv.unwrap_or_else(|| vec![0.0; n]);
            let rows: Vec<Weighted> = (group.into_iter().zip(adv).zip(rewards))
                .flat_map(|((d, adv), reward)| {
                    let of = move |row| Weighted { row, adv, reward };
                    d.rows.into_iter().map(of)
                })
                .collect();
            groups.push((teaches, rows));
        }
        let batches = match g.agent {
            None => self.batches_of_groups(groups),
            Some(_) => self.batches_of_runs(groups.into_iter().flat_map(|g| g.1).collect()),
        };
        let n = (picks.len() * n) as f64;
        let grpo = GrpoLog {
            reward: sum / n,
            tied,
            range: (low, high),
            length: length as f64 / n,
            writing,
            scoring,
        };
        Ok((batches.into_iter().map(Inputs::text).collect(), grpo))
    }

    /// The batches of the groups of replies, each group with whether it
    /// teaches.
    fn batches_of_groups(&self, groups: Vec<(bool, Vec<Weighted>)>) -> Vec<Batch> {
        let (b, n) = (self.shape[0], groups.len());
        let (teach, tied): (Vec<_>, Vec<_>) = groups.into_iter().partition(|g| g.0);
        let [tied, mut teach] =
            [tied, teach].map(|g| g.into_iter().flat_map(|g| g.1).collect::<Vec<_>>());
        // A row takes its advantage along, so it may train next to those of
        // other groups. Next to rows of its length it needs the least padding.
        // A loss with other numbers of the batch keeps each group by itself.
        if teach.len() > b && sums_targets(&self.fwd, "loss") {
            teach.sort_by_key(|w| w.row.tokens.len());
        }
        // A tied group adds 0 to the sum of the gradients. The graph that only
        // counts its targets reads whole rows. The last batch updates the
        // params and is never only counted, so the groups that teach come last.
        let counts = self.counts_ties();
        (tied.chunks(b).map(|rows| (rows, counts)))
            .chain(teach.chunks(b).map(|rows| (rows, false)))
            .enumerate()
            .map(|(i, (rows, counted))| {
                let longest = rows.iter().map(|w| w.row.tokens.len()).max();
                let t = match counted && i + 1 < n {
                    true => self.shape[1],
                    false => self.padded(longest.unwrap_or(1) - 1),
                };
                batch_of(b, t, rows)
            })
            .collect()
    }

    /// The batches of the rows of an agent's runs, each with its advantage:
    /// as many as hold them and at least the two of the smallest step that
    /// accumulates. A model that is sure writes the same calls in many runs
    /// of a group, and each is a row of its own. One row for all of them would
    /// save time, but a loss may use `batch.mask` in any way.
    fn batches_of_runs(&self, mut all: Vec<Weighted>) -> Vec<Batch> {
        let [b, t] = self.shape;
        // No run got a reply. A token without an advantage teaches nothing.
        if all.is_empty() {
            all.push(Weighted {
                row: AgentRow::new(&[0], &[0]),
                adv: 0.0,
                reward: 0.0,
            });
        }
        // The loss of a batch without a row divides 0 by 0. A row in both
        // batches counts twice in the sum and in what divides it.
        if let [one] = &all[..] {
            all.push(one.clone());
        }
        let n = all.len().div_ceil(b).max(2);
        let at = |i: usize| i * all.len() / n;
        (0..n)
            .map(|i| batch_of(b, t, &all[at(i)..at(i + 1)]))
            .collect()
    }

    /// Whether the loss reads `batch.reward`.
    pub fn reads_rewards(&self) -> bool {
        self.fwd.inputs.iter().any(|i| i.name == crate::REWARD)
    }

    /// Whether a group that ties has a loss of 0 and no gradient: each term
    /// of the loss is multiplied by `batch.adv`. A loss with a term of its
    /// own, such as a penalty on the params, trains on tied groups too.
    pub(crate) fn ties_teach_nothing(&self) -> bool {
        let g = &self.fwd;
        let Some(loss) = g.output("loss") else {
            return false;
        };
        // Whether each node is 0 where the advantages are, as its op shows.
        let mut zero: Vec<bool> = Vec::with_capacity(g.nodes.len());
        for n in &g.nodes {
            let mut args = n.args.iter().map(|a| zero[a.index()]);
            zero.push(match &n.op {
                Op::Input(i) => g.inputs[*i as usize].name == crate::ADV,
                Op::Binary(BinaryOp::Mul) => args.any(|z| z),
                Op::Binary(BinaryOp::Div) => args.next() == Some(true),
                Op::Binary(BinaryOp::Add | BinaryOp::Sub | BinaryOp::Min | BinaryOp::Max)
                | Op::Unary(UnaryOp::Neg)
                | Op::Reduce { .. }
                | Op::Reshape
                | Op::Broadcast
                | Op::Cast => args.all(|z| z),
                _ => false,
            });
        }
        zero[loss.index()]
    }

    /// The tokens of the longest prompt of any data source, or `None` if the
    /// sources hold no prompts or these are not made into tokens yet.
    pub(crate) fn longest_prompt(&self) -> Option<usize> {
        let of = |s: &(String, Source)| match &s.1 {
            Source::Prompts(p) => p.tokens.iter().map(Vec::len).max(),
            _ => None,
        };
        self.sources.iter().filter_map(of).max()
    }

    /// The prompts of `s`, made into tokens.
    fn prompts<'a>(&self, s: &'a Source) -> Result<&'a Prompts, String> {
        match s {
            Source::Prompts(p) if p.prompts.is_empty() => Err(format!("{} has no prompts", p.file)),
            Source::Prompts(p) => Ok(p),
            _ => Err("a `reward` clause reads prompts from .jsonl files".into()),
        }
    }

    /// Whether each prompt that the run may draw is a text that an agent can
    /// read. It looks at all of them before its first step.
    fn agents_can_start(&self) -> Result<(), String> {
        let first = &self.sources[0].0;
        let drawn =
            |name: &String| name == first || self.eval.as_ref().is_some_and(|e| *name == e.on);
        for (_, source) in self.sources.iter().filter(|s| drawn(&s.0)) {
            let prompts = self.prompts(source)?;
            if let Some(p) = prompts.prompts.iter().find(|p| p.messages.len() != 1) {
                return Err(format!(
                    "{}:{}: an agent writes its own messages, so give it one `prompt`",
                    prompts.file, p.line
                ));
            }
        }
        Ok(())
    }

    /// Draws a reply to prompt `q` with seed `seed` for each of `draws`,
    /// as many at once as the engine samples. A reply is cut where its row
    /// runs out of targets, so the loss trains on all of what was scored.
    fn draw(
        &self,
        engine: &mut dyn Engine,
        prompts: &Prompts,
        g: &Grpo,
        o: &RunOptions,
        draws: &[(usize, u64)],
    ) -> Result<Vec<AgentRun>, String> {
        if let Some(command) = &g.agent {
            return self.run_agents(engine, prompts, g, (o, command), draws);
        }
        let s: Vec<TokenSampling> = (draws.iter())
            .map(|&(q, seed)| TokenSampling {
                prompt: prompts.tokens[q].clone(),
                tokens: reply_budget(g.tokens, prompts.tokens[q].len(), self.shape[1]),
                temperature: g.temperature,
                seed,
                stops: self.stops.clone(),
                logprob: false,
            })
            .collect();
        let mut out = Vec::with_capacity(s.len());
        engine.sample_rows(&s, &mut |group| {
            out.extend(group);
            Ok(())
        })?;
        let tk = (self.tokenizer.as_ref()).ok_or("GRPO needs a tokenizer to read the replies")?;
        Ok((out.iter().zip(&s))
            .map(|(r, s)| AgentRun {
                output: tk.decode_after(&s.prompt, &r.tokens),
                rows: vec![row_of(&s.prompt, r)],
            })
            .collect())
    }

    /// Runs the agent `command` on prompt `q` for each `(q, seed)` of
    /// `draws`, with the params as they are.
    fn run_agents(
        &self,
        engine: &mut dyn Engine,
        prompts: &Prompts,
        g: &Grpo,
        (o, command): (&RunOptions, &str),
        draws: &[(usize, u64)],
    ) -> Result<Vec<AgentRun>, String> {
        let agents = (o.agents).ok_or("`agent` needs `frugl train`, which answers the agent")?;
        let mut runs = Vec::with_capacity(draws.len());
        for &(q, seed) in draws {
            // It is the only one, see `agents_can_start`.
            let message = &prompts.prompts[q].messages[0];
            runs.push((message.content.as_str(), seed));
        }
        let mut done: Vec<AgentRun> = Vec::new();
        engine.with_rows(&mut |rows, logits| {
            let calls = AgentCalls {
                command,
                dir: &self.dir,
                runs: &runs,
                tokens: g.tokens as usize,
                temperature: g.temperature,
                rows,
            };
            done = agents.0(&calls, logits)?;
            Ok(())
        })?;
        Ok(done)
    }

    /// The rewards of the replies `group` to prompt `q`.
    fn score(
        &self,
        reward: &mut Reward,
        prompts: &Prompts,
        q: usize,
        group: &[AgentRun],
    ) -> Result<Vec<f64>, String> {
        let texts: Vec<&str> = group.iter().map(|d| d.output.as_str()).collect();
        let p = &prompts.prompts[q];
        let scores = reward
            .score(&p.task, &texts)
            .map_err(|e| format!("{}:{}: {e}", prompts.file, p.line))?;
        Ok(scores.rewards)
    }

    /// The evaluation `e`: the mean reward of a group of replies to each of
    /// `batches` prompts spread evenly over its source, drawn with the same
    /// seeds each time.
    fn eval_reward(
        &self,
        engine: &mut dyn Engine,
        reward: &mut Reward,
        g: &Grpo,
        o: &RunOptions,
        e: &Eval,
    ) -> Result<f64, String> {
        let source = &self.sources.iter().find(|s| s.0 == e.on).unwrap().1;
        let prompts = self.prompts(source)?;
        let b = g.group as usize;
        let n = (e.batches as usize).min(prompts.prompts.len());
        let picks: Vec<usize> = (0..n).map(|i| i * prompts.prompts.len() / n).collect();
        let draws: Vec<(usize, u64)> = (picks.iter().enumerate())
            .flat_map(|(i, &q)| (0..b).map(move |r| (q, draw_seed(0, 0, i * b + r))))
            .collect();
        let replies = self.draw(engine, prompts, g, o, &draws)?;
        let mut sum = 0.0;
        for (&q, group) in picks.iter().zip(replies.chunks(b)) {
            sum += self.score(reward, prompts, q, group)?.iter().sum::<f64>();
        }
        Ok(sum / replies.len() as f64)
    }
}

/// The seed of draw `i` of step `k` of a run with `seed`.
fn draw_seed(seed: u64, k: u64, i: usize) -> u64 {
    let mixed = seed ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i as u64).wrapping_mul(0xC2B2_AE3D);
    Rng(mixed).next_u64()
}

/// The most tokens to draw for a reply to a prompt of `prompt` tokens, so
/// that the reply and its stop token, which counts toward the limit, are
/// all targets of a row of `t`: the last prompt token predicts the first.
pub(crate) fn reply_budget(tokens: u64, prompt: usize, t: usize) -> usize {
    (tokens as usize).min(t + 1 - prompt)
}

/// The prompt, the reply `s` to it and its stop token.
fn row_of(prompt: &[u32], s: &Sampled) -> AgentRow {
    let stop = match s.stop {
        Stop::Token(id) => Some(id),
        Stop::Length => None,
    };
    let reply: Vec<u32> = s.tokens.iter().chain(&stop).copied().collect();
    AgentRow::new(prompt, &reply)
}

/// The batch of at most `b` rows of `t` tokens, each padded to `t`. A target
/// that the model wrote counts in `batch.mask`, is weighted by the advantage
/// in `batch.adv` and has its reward in `batch.reward`.
fn batch_of(b: usize, t: usize, rows: &[Weighted]) -> Batch {
    let n = b * t;
    let (mut idx, mut tgt) = (vec![0.0; n], vec![0.0; n]);
    let (mut mask, mut weights) = (vec![0.0; n], vec![0.0; n]);
    let mut rewards = vec![0.0; n];
    for (r, Weighted { row, adv, reward }) in rows.iter().enumerate() {
        for i in 0..row.tokens.len().saturating_sub(1).min(t) {
            let at = r * t + i;
            idx[at] = row.tokens[i] as f64;
            tgt[at] = row.tokens[i + 1] as f64;
            if row.wrote[i + 1] {
                mask[at] = 1.0;
                weights[at] = *adv;
                rewards[at] = *reward;
            }
        }
    }
    Batch {
        idx,
        tgt,
        mask: Some(mask),
        adv: Some(Scored {
            adv: weights,
            reward: rewards,
        }),
    }
}

/// The advantage of each reward over its group: how far above the mean it
/// is, in standard deviations. `None` if every reward is the same.
fn advantages(rewards: &[f64]) -> Option<Vec<f64>> {
    // Whether the group is tied is decided on the rewards themselves. Their
    // variance is not 0 for every tied group: the mean of several equal
    // rewards carries rounding error, so eight rewards of -0.1 have a mean
    // of -0.09999999999999999 and a variance of 1.9e-34. Comparing that
    // with 0 called such a group untied and trained it on advantages of
    // about 1e-13, which is rounding noise and not a direction.
    let first = *rewards.first()?;
    if rewards.iter().all(|r| *r == first) {
        return None;
    }
    let n = rewards.len() as f64;
    let mean = rewards.iter().sum::<f64>() / n;
    let var = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    Some(rewards.iter().map(|r| (r - mean) / (std + 1e-4)).collect())
}

#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod common;
#[cfg(test)]
#[path = "../tests/common/finetuned.rs"]
mod finetuned;
#[cfg(test)]
#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
pub(crate) mod tools;

#[cfg(test)]
mod tests {
    use super::{Weighted, advantages, batch_of, finetuned, reply_budget, row_of};
    use crate::json::Json;
    use crate::{
        AgentRow, Batch, Engine, Inputs, Interp, Lora, NewOptions, RunOptions, Sampled, Scored,
        Stop, Trainer, Tune, hf_program,
    };

    #[test]
    fn advantages_are_standard_scores_and_ties_teach_nothing() {
        assert_eq!(advantages(&[1.0, 1.0, 1.0]), None);
        assert_eq!(advantages(&[]), None);
        // Ties whose variance does not come to exactly 0, as `advantages`
        // explains.
        assert_eq!(advantages(&[-0.1; 8]), None);
        assert_eq!(advantages(&[0.3; 3]), None);
        let a = advantages(&[1.0, 0.0, 0.0, 1.0]).unwrap();
        let x = 0.5 / (0.5 + 1e-4);
        assert_eq!(a, [x, -x, -x, x]);
    }

    #[test]
    fn a_reply_longer_than_its_row_is_cut_to_what_the_loss_trains_on() {
        let (t, prompt) = (8, [1, 2, 3]);
        let budget = reply_budget(100, prompt.len(), t);
        assert_eq!(budget, 6);
        let long = |stop| Sampled {
            tokens: (10..10 + budget as u32 - u32::from(stop != Stop::Length)).collect(),
            stop,
            logprob: 0.0,
        };
        for reply in [long(Stop::Length), long(Stop::Token(0))] {
            let b = batch_of(
                1,
                t,
                &[Weighted {
                    row: row_of(&prompt, &reply),
                    adv: 2.0,
                    reward: 5.0,
                }],
            );
            let ends = match reply.stop {
                Stop::Token(id) => Some(id),
                Stop::Length => None,
            };
            let scored: Vec<f64> = (reply.tokens.iter().chain(&ends))
                .map(|&id| id as f64)
                .collect();
            let mask = b.mask.unwrap();
            let trained: Vec<f64> = (0..t)
                .filter(|&i| mask[i] == 1.0)
                .map(|i| b.tgt[i])
                .collect();
            assert_eq!(trained, scored);
            let given = b.adv.unwrap();
            assert!((0..t).all(|i| given.adv[i] == 2.0 * mask[i]));
            assert!((0..t).all(|i| given.reward[i] == 5.0 * mask[i]));
        }
    }

    /// The models that draw many replies at once multiply their activations by
    /// q4 weights in more GPU memory outside the arena than the step does, and
    /// the plan of the run counts it.
    #[test]
    fn a_run_counts_the_gpu_memory_that_its_replies_widen_in() {
        let golden = Json::parse(include_bytes!("../tests/finetune_golden.json")).unwrap();
        let config = golden.get("qwen3").unwrap().get("config").unwrap();
        let o = NewOptions {
            batch: 2,
            context: 16,
            file: "grpo.frugl".into(),
            sharded: false,
            lora: Some(Lora {
                rank: 2,
                alpha: 2.0,
                targets: vec!["q", "v"],
                weights: Some(crate::Weights::Q4),
            }),
            tune: Tune::Grpo,
        };
        let src = hf_program(config.as_str().unwrap().as_bytes(), &o).unwrap();
        let m = frugl_front::compile(&src).unwrap();
        let mut t = Trainer::for_plan(&m, crate::Weights::Q4).unwrap();
        let fit = t.fit_for(None, crate::Target::Cuda).unwrap();
        let outside = |rows| {
            t.plan_run(&fit, Some(crate::Replies::from(rows)), false)
                .unwrap()
                .outside
        };
        assert_eq!(outside(1), fit.outside);
        // 2 bytes for each of the 48 values that the MLP multiplies per token.
        // Few rows take less than widening a KV cache does.
        assert_eq!(outside(512) - outside(256), 2 * 48 * 256 * 16);
        assert!(outside(256) > fit.outside);
    }

    /// In a deep model the KV cache of one reply takes more memory than the
    /// smallest step. On a GPU, writing text takes the most in a model with
    /// long rows. The smallest budget that a refusal names has room for both.
    #[test]
    fn the_smallest_budget_of_a_run_holds_a_reply_and_the_text() {
        let golden = Json::parse(include_bytes!("../tests/finetune_golden.json")).unwrap();
        let named = |model: &str, layers: usize, context, target| {
            let config = golden.get(model).unwrap().get("config").unwrap();
            let key = "\"num_hidden_layers\": ";
            let config =
                (config.as_str().unwrap()).replace(&format!("{key}2"), &format!("{key}{layers}"));
            let o = NewOptions {
                batch: 1,
                context,
                file: "grpo.frugl".into(),
                sharded: false,
                lora: None,
                tune: Tune::Grpo,
            };
            let src = hf_program(config.as_bytes(), &o).unwrap();
            let m = frugl_front::compile(&src).unwrap();
            let mut t = Trainer::for_plan(&m, crate::Weights::F32).unwrap();
            let refusal = t.fit_for(Some(1), target).unwrap_err().to_string();
            let named = refusal.split("the smallest budget that fits is ").nth(1);
            let named = named.unwrap().split(['(', ' ']).nth(3).unwrap();
            let named: u64 = named.parse().unwrap();
            let fit = t.fit_for(Some(named), target).unwrap();
            let run = t.plan_run(&fit, Some(1.into()), true).unwrap();
            assert_eq!(run.total_bytes(), named, "{model}: {run:?}");
            run
        };
        for target in [crate::Target::Cpu, crate::Target::Cuda] {
            let run = named("qwen3", 18, 128, target);
            // On a GPU the cache is in f16 and takes half as much.
            assert!(target.cuda() || run.rows_bytes > run.step_bytes, "{run:?}");
        }
        let run = named("gemma3", 2, 1024, crate::Target::Cuda);
        assert!(
            run.text_bytes > run.rows_bytes.max(run.step_bytes),
            "{run:?}"
        );
    }

    /// A step that draws its replies a few at a time trains on the same
    /// replies to the same losses and params, bit for bit, in C and on a
    /// CUDA step compiled as C. So does a run that stops after two steps and
    /// goes on with another number of replies at once.
    #[cfg(unix)]
    #[test]
    fn replies_drawn_a_few_at_a_time_train_the_same() {
        use crate::{COptions, Device, Log, Source, Tokenizer};
        if !super::tools::have_cc() {
            return;
        }
        let golden = Json::parse(include_bytes!("../tests/finetune_golden.json")).unwrap();
        let config = golden.get("qwen3").unwrap().get("config").unwrap();
        let o = NewOptions {
            batch: 4,
            context: 16,
            file: "grpo.frugl".into(),
            sharded: false,
            lora: None,
            tune: Tune::Grpo,
        };
        let src = hf_program(config.as_str().unwrap().as_bytes(), &o).unwrap();
        let src: String = (src.lines())
            .map(|l| match l.trim_start() {
                l if l.starts_with("model  ") => "  model Qwen3;\n".into(),
                l if l.starts_with("reward ") => "  reward \"sh score.sh\";\n".into(),
                l if l.starts_with("sample ") => {
                    "  sample group 4, tokens 9, temperature 1.0;\n".into()
                }
                l if l.starts_with("accumulate ") => "  accumulate 2;\n".into(),
                l if l.starts_with("eval ") => "  eval every 2 on val batches 1;\n".into(),
                _ => format!("{l}\n"),
            })
            .collect();
        let dir = std::env::temp_dir().join(format!("frugl-grpo-rows-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let prompts = "{\"prompt\": \"a\"}\n{\"prompt\": \"b\"}\n{\"prompt\": \"c\"}\n";
        for file in ["train.jsonl", "val.jsonl"] {
            std::fs::write(dir.join(file), prompts).unwrap();
        }
        // It keeps every line that it reads, which holds the replies, and the
        // rewards of the first two change with them.
        let score = "export LC_ALL=C\nwhile read -r l; do printf '%s\\n' \"$l\" >> replies\n\
                     echo \"{\\\"rewards\\\": [$(( ${#l} % 3 )), $(( ${#l} % 5 )), 1, 0]}\"; done\n";
        std::fs::write(dir.join("score.sh"), score).unwrap();
        let letters = ('0'..='9').chain('A'..='Z').chain('a'..='z').chain(['+']);
        let vocab: Vec<String> = (letters.enumerate())
            .map(|(i, c)| format!("\"{c}\": {i}"))
            .collect();
        let tokenizer = format!(
            "{{\"added_tokens\": [{{\"id\": 63, \"content\": \"<|endoftext|>\"}}], \"decoder\": {{\"type\": \"ByteLevel\"}}, \"pre_tokenizer\": \
             {{\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": true}}, \"model\": \
             {{\"type\": \"BPE\", \"vocab\": {{{}}}, \"merges\": []}}}}",
            vocab.join(", ")
        );
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "grpo.frugl", &src)));
        let opts = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        for device in [Device::Cpu, Device::CudaEmulated] {
            let mut t = Trainer::new(&m, &dir, None).unwrap();
            t.set_tokenizer(Tokenizer::parse_json(tokenizer.as_bytes()).unwrap())
                .unwrap();
            for (_, source) in &mut t.sources {
                let Source::Prompts(p) = source else {
                    panic!("the data is prompts");
                };
                p.tokens = vec![vec![10, 11, 12], vec![13], vec![14, 15, 16, 17, 18]];
            }
            t.stops = vec![1, 2, 3, 4, 5];
            t.fit_for(None, device.step_target(false)).unwrap();
            let train = |rows: usize, steps: u64, from: Option<&str>, to: &str| {
                std::fs::write(dir.join("replies"), "").unwrap();
                let c = t.build_with_rows(&opts, device, rows, || {}).unwrap();
                // On a GPU the step on rows draws the tokens too.
                let [_, next] = &c.rows.as_ref().unwrap().1;
                let draws = next.outputs.iter().any(|o| o.0 == crate::draw::TOKEN);
                assert_eq!(draws, device == Device::CudaEmulated);
                let (o, mut said) = (RunOptions::new(steps, 7), Vec::new());
                let log = |l: &Log| said.push((l.step, l.loss.to_bits(), l.val.map(f64::to_bits)));
                let mut run = match from {
                    Some(f) => {
                        let ck = t.open_checkpoint(&dir.join(f)).unwrap();
                        t.resume_from(&c, ck, o, log)
                    }
                    None => t.train_c(&c, o, log),
                }
                .unwrap();
                let step = steps + if from.is_some() { 2 } else { 0 };
                run.save(&dir.join(to), step).unwrap();
                drop(run);
                let replies = std::fs::read_to_string(dir.join("replies")).unwrap();
                // The check of the reward sends two groups before the run.
                let replies: Vec<String> = replies.lines().skip(2).map(String::from).collect();
                (said, replies, std::fs::read(dir.join(to)).unwrap())
            };
            let all = train(8, 4, None, "all.ck");
            // Two groups in each step and one in each evaluation.
            assert_eq!((all.0.len(), all.1.len()), (4, 10));
            for rows in [3, 1] {
                assert!(train(rows, 4, None, "few.ck") == all, "{device:?} {rows}");
            }
            let first = train(8, 2, None, "half.ck");
            let rest = train(3, 2, Some("half.ck"), "rest.ck");
            assert!([first.0, rest.0].concat() == all.0, "{device:?}");
            assert!([first.1, rest.1].concat() == all.1, "{device:?}");
            assert!(rest.2 == all.2, "{device:?}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The calls of an agent's runs fill any number of batches, which does not
    /// change what the step learns. A call that two runs made is two rows.
    #[test]
    fn the_batches_of_runs_give_the_step_of_all_their_rows() {
        let golden = Json::parse(include_bytes!("../tests/finetune_golden.json")).unwrap();
        let config = golden.get("qwen3").unwrap().get("config").unwrap();
        let program = |batch: usize| {
            let o = NewOptions {
                batch,
                context: 16,
                file: "agent.frugl".into(),
                sharded: false,
                lora: Some(Lora::new(4, Lora::targets("all").unwrap())),
                tune: Tune::Grpo,
            };
            let src = hf_program(config.as_str().unwrap().as_bytes(), &o).unwrap();
            // The rows are given, so the files do not matter.
            let drawn = |l: &&str| !l.contains("  reward ") && !l.contains("  sample ");
            let src: String = (src.lines().filter(drawn))
                .map(|l| l.replace(".jsonl", ".bin") + "\n")
                .collect();
            let src = src.replace("accumulate 4;", "accumulate 2;");
            frugl_front::compile(&src).unwrap()
        };
        let dir = std::env::temp_dir().join(format!("frugl-grpo-runs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["train.bin", "val.bin"] {
            crate::write_tokens(&dir.join(file), &[1; 64], 64).unwrap();
        }
        let row = |prompt: &[u32], reply: &[u32], adv| Weighted {
            row: AgentRow::new(prompt, reply),
            adv,
            reward: 0.0,
        };
        let rows = [
            row(&[5, 9], &[20, 21, 1], 1.0),
            row(&[5, 9, 20, 7], &[22, 1], 1.0),
            row(&[5, 9], &[20, 21, 1], 0.5),
            row(&[5, 9], &[23, 1], -1.5),
            row(&[7, 8, 9], &[30, 31, 32, 1], -0.7),
            row(&[7, 8, 9], &[33, 1], 0.7),
        ];
        // The number of batches of `b` rows, the loss and the optimizer state
        // after a step on them.
        let step = |b: usize, gathered: bool| {
            let m = program(b);
            let t = Trainer::new(&m, &dir, None).unwrap();
            let o = RunOptions {
                from: Some(finetuned::start(&m)),
                ..RunOptions::new(1, 0)
            };
            let mut env = t.start_env::<f64>(o).unwrap();
            t.set_values(&mut env, 0).unwrap();
            let batches: Vec<Batch> = match gathered {
                true => t.batches_of_runs(rows.to_vec()),
                false => rows.chunks(b).map(|r| batch_of(b, 16, r)).collect(),
            };
            let mut mask = batches.iter().flat_map(|b| b.mask.iter().flatten());
            assert!(mask.all(|m| [0.0, 1.0].contains(m)));
            let n = batches.len();
            let batches: Vec<Inputs> = batches.into_iter().map(Inputs::text).collect();
            let mut engine = Interp {
                t: &t,
                env: &mut env,
                seed: 0,
                named: Default::default(),
                last: 0.0,
            };
            let run = |j: usize, micro| engine.step(1, j, micro, &batches[j - 1]);
            let loss = t.step_on(n, run).unwrap();
            // The optimizer state after one step is the gradient and its square.
            let states = env.states.iter().flat_map(|s| s.data.clone());
            (n, loss, states.collect::<Vec<f64>>())
        };
        let (n, loss, states) = step(3, false);
        assert_eq!(n, 2);
        let most = states.iter().fold(0.0, |m: f64, s| m.max(s.abs()));
        assert!(most > 0.0);
        for (b, gathered, batches) in [(1, false, 6), (2, false, 3), (1, true, 6), (4, true, 2)] {
            let (n, other, moved) = step(b, gathered);
            assert_eq!(n, batches);
            assert!((loss - other).abs() < 1e-7, "{loss} {other}");
            let off = (states.iter().zip(&moved)).map(|(a, b)| (a - b).abs());
            let off = off.fold(0.0, f64::max);
            assert!(
                off < 1e-6 * most,
                "{b} rows, gathered {gathered}: {off} of {most}"
            );
        }
    }

    /// A step learns the same with each group in a batch of its own and with
    /// the replies sorted by length. A loss with the largest advantage of the
    /// batch keeps the groups.
    #[test]
    fn replies_learn_the_same_next_to_those_of_other_groups() {
        let golden = Json::parse(include_bytes!("../tests/finetune_golden.json")).unwrap();
        let config = golden.get("qwen3").unwrap().get("config").unwrap();
        let o = NewOptions {
            batch: 2,
            context: 16,
            file: "groups.frugl".into(),
            sharded: false,
            lora: Some(Lora::new(4, Lora::targets("all").unwrap())),
            tune: Tune::Grpo,
        };
        let src = hf_program(config.as_str().unwrap().as_bytes(), &o).unwrap();
        // The rows are given, so the files do not matter.
        let drawn = |l: &&str| !l.contains("  reward ") && !l.contains("  sample ");
        let src: String = (src.lines().filter(drawn))
            .map(|l| l.replace(".jsonl", ".bin") + "\n")
            .collect();
        let src = src.replace("accumulate 4;", "accumulate 3;");
        let dir = std::env::temp_dir().join(format!("frugl-grpo-sorted-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["train.bin", "val.bin"] {
            crate::write_tokens(&dir.join(file), &[1; 64], 64).unwrap();
        }
        let row = |prompt: &[u32], reply: &[u32], adv| Weighted {
            row: AgentRow::new(prompt, reply),
            adv,
            reward: 0.0,
        };
        let [long, short] = [
            row(&[5, 9], &[20, 21, 22, 1], 1.0),
            row(&[5, 9], &[23, 1], -1.0),
        ];
        let tied = vec![row(&[7], &[24, 1], 0.0), row(&[7], &[25, 1], 0.0)];
        let [brief, wide] = [
            row(&[8, 9], &[26, 1], -1.0),
            row(&[8, 9], &[27, 28, 29, 1], 1.0),
        ];
        let first = vec![long.clone(), short.clone()];
        let last = vec![brief.clone(), wide.clone()];
        let groups = [(true, first), (false, tied), (true, last)];
        let [first, tied, last] = [0, 1, 2].map(|i| batch_of(2, 16, &groups[i].1));

        let m = frugl_front::compile(&src).unwrap();
        let t = Trainer::new(&m, &dir, None).unwrap();
        let sorted = t.batches_of_groups(groups.to_vec());
        let [shorter, longer] = [[short, brief], [long, wide]].map(|r| batch_of(2, 16, &r));
        assert!(sorted == [tied.clone(), shorter, longer]);
        // The loss and the optimizer state after one step, which is the
        // gradient and its square.
        let step = |batches: Vec<Batch>| {
            let o = RunOptions {
                from: Some(finetuned::start(&m)),
                ..RunOptions::new(1, 0)
            };
            let mut env = t.start_env::<f64>(o).unwrap();
            t.set_values(&mut env, 0).unwrap();
            let n = batches.len();
            let batches: Vec<Inputs> = batches
                .into_iter()
                .map(|b| Inputs::Tokens(b, Vec::new()))
                .collect();
            let mut engine = Interp {
                t: &t,
                env: &mut env,
                seed: 0,
                named: Default::default(),
                last: 0.0,
            };
            let run = |j: usize, micro| engine.step(1, j, micro, &batches[j - 1]);
            let loss = t.step_on(n, run).unwrap();
            let states = env.states.iter().flat_map(|s| s.data.clone());
            (loss, states.collect::<Vec<f64>>())
        };
        let (loss, states) = step(vec![first.clone(), tied.clone(), last.clone()]);
        let (other, moved) = step(sorted);
        let most = states.iter().fold(0.0, |m: f64, s| m.max(s.abs()));
        let off = (states.iter().zip(&moved)).map(|(a, b)| (a - b).abs());
        let off = off.fold(0.0, f64::max);
        assert!(loss != 0.0 && most > 0.0);
        assert!((loss - other).abs() < 1e-7, "{loss} {other}");
        assert!(off < 1e-6 * most, "{off} of {most}");

        let scaled = src.replace("* batch.adv)", "* (batch.adv / max(batch.adv)))");
        assert!(scaled != src);
        let m = frugl_front::compile(&scaled).unwrap();
        let t = Trainer::new(&m, &dir, None).unwrap();
        assert!(t.batches_of_groups(groups.to_vec()) == [tied, first, last]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// 50 steps on one fixed group of replies and on two of different
    /// lengths, whose rows are sorted by length, end at the weights of TRL's
    /// GRPOTrainer.
    /// `tests/grpo_reference.py` writes them. TRL divides by
    /// the standard deviation of a sample, with n - 1, and frugl by that of
    /// the group, with n. That scales every gradient by the same factor,
    /// which AdamW all but cancels.
    #[test]
    fn groups_train_as_in_trl() {
        let read = |text: &[u8]| Json::parse(text).unwrap();
        let golden = read(include_bytes!("../tests/finetune_golden.json"));
        let config = golden.get("qwen3").unwrap().get("config").unwrap();
        let want = read(include_bytes!("../tests/grpo_golden.json"));
        let o = NewOptions {
            batch: 4,
            context: 16,
            file: "grpo.frugl".into(),
            sharded: false,
            lora: Some(Lora::new(4, Lora::targets("all").unwrap())),
            tune: Tune::Grpo,
        };
        // The replies are given, so nothing is drawn or scored and the files
        // do not matter.
        let src = hf_program(config.as_str().unwrap().as_bytes(), &o).unwrap();
        assert!(src.contains("lr = 3e-4"));
        let src = src.replace("lr = 3e-4", "lr = 1e-3"); // that of the reference
        let program: String = (src.lines())
            .filter(|l| {
                let l = l.trim_start();
                !["reward ", "sample ", "accumulate "]
                    .iter()
                    .any(|c| l.starts_with(c))
            })
            .map(|l| l.replace(".jsonl", ".bin") + "\n")
            .collect();
        let dir = std::env::temp_dir().join(format!("frugl-grpo-trl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["train.bin", "val.bin"] {
            crate::write_tokens(&dir.join(file), &[1; 64], 64).unwrap();
        }

        let reply = |tokens: &[u32]| Sampled {
            tokens: tokens.to_vec(),
            stop: Stop::Token(1),
            logprob: 0.0,
        };
        let groups = [
            (
                &[5, 9, 13][..],
                [&[20, 21][..], &[22], &[23, 24, 25, 26], &[27, 28, 29]].map(reply),
                [1.0, 0.0, 0.5, 0.0],
            ),
            (
                &[7, 40, 41, 42, 8],
                [
                    &[30][..],
                    &[31, 32, 33, 34, 35, 36],
                    &[37],
                    &[38, 39, 50, 51, 52, 53, 54],
                ]
                .map(reply),
                [0.0, 2.0, 0.0, 0.0],
            ),
        ];
        for (n, name) in [(1, "one"), (2, "two")] {
            let src = program.replace("  steps ", &format!("  accumulate {n};\n  steps "));
            let m = frugl_front::compile(&src)
                .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "grpo.frugl", &src)));
            let mut t = Trainer::new(&m, &dir, None).unwrap();
            t.fit(None).unwrap();
            let off = |sample: bool| {
                let (mut idx, mut tgt) = (Vec::new(), Vec::new());
                let (mut mask, mut adv, mut reward) = (Vec::new(), Vec::new(), Vec::new());
                let mut scored = Vec::new();
                for (prompt, replies, rewards) in &groups[..n] {
                    let mut adv = advantages(rewards).unwrap();
                    if sample {
                        let mean = rewards.iter().sum::<f64>() / 4.0;
                        let squares = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>();
                        let std = (squares / 3.0).sqrt();
                        adv = rewards.map(|r| (r - mean) / (std + 1e-4)).to_vec();
                    }
                    let rows: Vec<Weighted> = (replies.iter().zip(adv).zip(rewards))
                        .map(|((r, adv), &reward)| Weighted {
                            row: row_of(prompt, r),
                            adv,
                            reward,
                        })
                        .collect();
                    scored.push((true, rows));
                }
                let batches = t.batches_of_groups(scored);
                assert_eq!(batches.len(), n);
                // Every batch but the last holds the shorter rows.
                let targets = |b: &Batch| b.mask.iter().flatten().sum::<f64>();
                assert!(n == 1 || targets(&batches[0]) < targets(&batches[1]));
                for b in batches {
                    idx.extend(b.idx);
                    tgt.extend(b.tgt);
                    mask.extend(b.mask.unwrap());
                    let given = b.adv.unwrap();
                    adv.extend(given.adv);
                    reward.extend(given.reward);
                }
                let batch = Batch {
                    idx,
                    tgt,
                    mask: Some(mask),
                    adv: Some(Scored { adv, reward }),
                };
                let o = RunOptions {
                    from: Some(finetuned::start(&m)),
                    batch: Some(&batch),
                    ..RunOptions::new(50, 0)
                };
                let run = t.run::<f64>(o, |_| {}).unwrap();
                finetuned::weights_off(&m, &run.env, want.get(name).unwrap())
            };
            let (ours, sample) = (off(false), off(true));
            println!("{name}: weights off by {ours:.1e} and with n - 1 by {sample:.1e}");
            assert!(ours < 1e-4, "{name}: {ours}");
            assert!(sample < 1e-5, "{name}: {sample}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
