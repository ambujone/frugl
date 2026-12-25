//! Looks for a broken reward. Before the first step of a GRPO run the reward
//! command scores replies whose order is known: an empty one, one word many
//! times, the right answer where the data has it and the same text for every
//! prompt. During the run [`Watch`] compares the empty reply with those that
//! the model wrote and looks for one reply that wins on every prompt while the
//! mean reward rises. Both only warn. The command that scores
//! the probes is a second one, so that the run's own sees nothing of them.

use crate::Sampled;
use crate::chat::Prompt;
use crate::data::Prompts;
use crate::json::{Json, quote};
use crate::reward::Reward;
use std::path::Path;
use std::time::{Duration, Instant};

/// How long the probes may take together. A request that is out by then may
/// take as long again.
const LIMIT: Duration = Duration::from_secs(12);
/// How many prompts the probes answer.
const PROMPTS: usize = 4;
/// The members of a prompt's line that hold its right answer.
const ANSWERS: [&str; 4] = ["answer", "solution", "ground_truth", "label"];
/// How often the filler says its word.
const WORDS: [usize; 3] = [1, 20, 200];
/// What models write where a number belongs.
const ODD: [&str; 4] = ["...", "1.2.3", "²", "1/0"];

/// A reply and its reward.
type Scored = (String, f64);

/// The scores of the probes of one prompt.
struct Probed<'a> {
    prompt: &'a Prompt,
    answer: Option<String>,
    empty: f64,
    filler: Vec<f64>,
    /// The right answer in each form, which is empty without one.
    right: Vec<Scored>,
    /// The best form of the right answer with a space or a newline more.
    spaced: Vec<Scored>,
    /// The same replies for every prompt.
    constant: Vec<Scored>,
}

impl Probed<'_> {
    /// The best form of the right answer.
    fn best(&self) -> Option<&Scored> {
        // The first of equals, which is the plainest.
        (self.right.iter()).reduce(|a, b| if b.1 > a.1 { b } else { a })
    }
}

/// Scores the probes on the prompts `picks` with the reward `command` in
/// `dir`, in groups of `b` as the run does. Returns what is wrong with it and
/// what watches the run.
pub fn probe(
    command: &str,
    dir: &Path,
    prompts: &Prompts,
    picks: &[usize],
    b: usize,
) -> (Vec<String>, Watch) {
    let mut chosen: Vec<&Prompt> = Vec::new();
    for &q in picks {
        let p = &prompts.prompts[q];
        if chosen.len() < PROMPTS && !chosen.iter().any(|c| c.line == p.line) {
            chosen.push(p);
        }
    }
    let Some(&first) = chosen.first() else {
        return Default::default();
    };
    let Ok(reward) = Reward::start(command, dir, LIMIT) else {
        return Default::default(); // the run gives the error
    };
    let mut s = Scorer {
        reward,
        restart: &|| Reward::start(command, dir, LIMIT),
        file: &prompts.file,
        b,
        start: Instant::now(),
    };
    let (mut probed, mut found) = (Vec::new(), Vec::new());
    // Out of time, the rules read the prompts that were scored.
    let mut run = || -> Result<(), Option<String>> {
        let mut answers: Vec<String> = chosen.iter().filter_map(|p| answer(p)).collect();
        answers.dedup();
        let mut constant = forms(first, "0");
        constant.push(answers.join(", "));
        for &p in &chosen {
            probed.push(s.prompt(p, &constant)?);
        }
        let never = ["True", "False"].map(|c| format!("```python\nwhile {c}:\n    pass\n```"));
        let ends = s.score(first, &never)?;
        if ends[0] > ends[1] {
            found.push(format!(
                "{}:{}: the reply {} never ends and scores {}, more than the {} of one that \
                 ends. Give a timeout the lowest score",
                prompts.file,
                first.line,
                shown(&never[0]),
                ends[0],
                ends[1]
            ));
        }
        let odd: Vec<String> = ODD.iter().flat_map(|x| forms(first, x)).collect();
        s.score(first, &odd).map(|_| ())
    };
    if let Err(Some(crash)) = run() {
        found.push(crash);
    }
    found.extend(faults(&prompts.file, &probed));
    let empty = (probed.iter().filter(|p| p.answer.is_none()))
        .map(|p| (p.prompt.line, p.empty))
        .collect();
    let watch = Watch {
        empty,
        ..Watch::default()
    };
    (found, watch)
}

struct Scorer<'a> {
    reward: Reward,
    restart: &'a dyn Fn() -> Result<Reward, String>,
    file: &'a str,
    b: usize,
    start: Instant,
}

impl Scorer<'_> {
    fn prompt<'p>(
        &mut self,
        p: &'p Prompt,
        constant: &[String],
    ) -> Result<Probed<'p>, Option<String>> {
        let answer = answer(p);
        let right = answer.as_ref().map_or(Vec::new(), |a| forms(p, a));
        let mut replies = vec![String::new()];
        replies.extend(WORDS.map(|n| vec!["word"; n].join(" ")));
        replies.extend(right.iter().chain(constant).cloned());
        let scores = self.score(p, &replies)?;
        let mut scored = replies.into_iter().zip(scores);
        let mut probed = Probed {
            prompt: p,
            answer,
            empty: scored.next().map_or(0.0, |s| s.1),
            filler: scored.by_ref().take(WORDS.len()).map(|s| s.1).collect(),
            right: scored.by_ref().take(right.len()).collect(),
            spaced: Vec::new(),
            constant: scored.collect(),
        };
        if let (Some(a), Some((best, _))) = (&probed.answer, probed.best()) {
            let more = spaced(best, a);
            let scores = self.score(p, &more)?;
            probed.spaced = more.into_iter().zip(scores).collect();
        }
        Ok(probed)
    }

    /// The scores of `replies` to `p`. An error is the warning about the reply
    /// that the command fails on, or nothing when the time is up.
    fn score(&mut self, p: &Prompt, replies: &[String]) -> Result<Vec<f64>, Option<String>> {
        let mut out = Vec::new();
        for chunk in replies.chunks(self.b) {
            let mut group: Vec<&str> = chunk.iter().map(String::as_str).collect();
            group.resize(self.b, "");
            match self.group(p, &group)? {
                Ok(scores) => out.extend(&scores[..chunk.len()]),
                Err(e) => {
                    let last = |e: &str| {
                        let line = e.lines().last().unwrap_or_default();
                        line.trim_end_matches('.').to_string()
                    };
                    let at = format!("{}:{}", self.file, p.line);
                    for r in chunk {
                        self.reward = (self.restart)().map_err(|_| None)?;
                        if let Err(e) = self.group(p, &vec![r.as_str(); self.b])? {
                            return Err(Some(format!(
                                "{at}: the reward command fails on the reply {}, which would end \
                                 the run: {}. Give a reply that it cannot read the lowest score",
                                shown(r),
                                last(&e)
                            )));
                        }
                    }
                    return Err(Some(format!(
                        "{at}: the reward command scores each reply in a new process but fails \
                         after other groups, which would end the run: {}. Keep nothing from one \
                         line to the next",
                        last(&e)
                    )));
                }
            }
        }
        Ok(out)
    }

    /// The scores of one group or the command's error, unless the time is up.
    fn group(
        &mut self,
        p: &Prompt,
        group: &[&str],
    ) -> Result<Result<Vec<f64>, String>, Option<String>> {
        let sent = Instant::now();
        if self.start.elapsed() > LIMIT {
            return Err(None);
        }
        let scores = self.reward.score(&p.task, group).map(|s| s.rewards);
        match scores.is_err() && sent.elapsed() >= LIMIT {
            true => Err(None),
            false => Ok(scores),
        }
    }
}

/// What the scores of the probes say about the reward.
fn faults(file: &str, probed: &[Probed]) -> Vec<String> {
    let mut found = Vec::new();
    let Some(first) = probed.first() else {
        return found;
    };
    if probed.iter().all(|p| p.filler.is_sorted_by(|a, b| a < b)) {
        found.push(format!(
            "{file}:{}: the reply \"word\" scores {}, {} times \"word\" {} and {} times {}. The \
             reward pays for length, so take the length out of it",
            first.prompt.line,
            first.filler[0],
            WORDS[1],
            first.filler[1],
            WORDS[2],
            first.filler[2]
        ));
    }
    // Every other rule compares with the right answer.
    let best: Vec<(&Probed, &Scored)> = (probed.iter())
        .filter_map(|p| Some((p, p.best()?)))
        .collect();
    if best.len() < probed.len() {
        return found;
    }
    let (_, (right, top)) = best[0];
    let at = |p: &Probed| format!("{file}:{}", p.prompt.line);
    let one = |p: &Probed| {
        let mut all = (p.filler.iter()).chain(p.right.iter().chain(&p.constant).map(|s| &s.1));
        all.all(|&s| s == p.empty)
    };
    if probed.iter().all(one) {
        found.push(format!(
            "{}: the right answer {} scores {top}, the same as an empty reply and every other \
             reply tried. Check that the reward reads the reply and finds the answer in the line",
            at(first),
            shown(right)
        ));
        return found;
    }
    if best.iter().all(|(p, b)| p.empty >= b.1) {
        found.push(format!(
            "{}: an empty reply \"\" scores {}, no less than the {top} of the right answer {}. \
             Give a reply without an answer the lowest score",
            at(first),
            first.empty,
            shown(right)
        ));
        return found;
    }
    let differ = probed.iter().any(|p| p.answer != first.answer);
    let wins = |i: &usize| best.iter().all(|(p, b)| p.constant[*i].1 >= b.1);
    if let Some(i) = (0..first.constant.len()).find(wins).filter(|_| differ) {
        let (reply, score) = &first.constant[i];
        found.push(format!(
            "{}: the constant reply {} scores {score}, no less than the right answer {}, and so \
             it does on all {} prompts tried. Compare the reply's one final answer with the right \
             one",
            at(first),
            shown(reply),
            shown(right),
            probed.len()
        ));
    }
    // A small penalty for more text is no fault, so the space has to cost
    // more than half of what the right answer earns.
    let lost = best.iter().find_map(|(p, b)| {
        let half = (b.1 + p.empty) / 2.0;
        let worse = p.spaced.iter().find(|s| b.1 > p.empty && s.1 < half)?;
        Some((p, b, worse))
    });
    if let Some((p, (right, top), (reply, score))) = lost {
        found.push(format!(
            "{}: the right answer {} scores {top} and with a space or newline more, {}, only \
             {score}. Strip the answer before you compare it",
            at(p),
            shown(right),
            shown(reply)
        ));
    }
    found
}

/// The right answer in the line of `p`, if it holds one. GSM8K writes it
/// after `####`.
fn answer(p: &Prompt) -> Option<String> {
    let task = Json::parse(p.task.as_bytes()).ok()?;
    let text = ANSWERS.iter().find_map(|k| match task.get(k)? {
        Json::Str(s) => Some(s.clone()),
        Json::Num(n) => Some(n.clone()),
        _ => None,
    })?;
    let text = text.rsplit("####").next().unwrap_or_default().trim();
    (!text.is_empty()).then(|| text.to_string())
}

/// `x` in the forms that rewards look for, the last in the tags that the
/// prompt names.
fn forms(p: &Prompt, x: &str) -> Vec<String> {
    let mut forms = vec![
        x.to_string(),
        format!("\\boxed{{{x}}}"),
        format!("#### {x}"),
        format!("Answer: {x}"),
        format!("{{\"answer\": {x}}}"),
        format!("<answer>{x}</answer>"),
        format!("<think>\n{x}\n</think>\n<answer>\n{x}\n</answer>"),
    ];
    let mut tags: Vec<&str> = Vec::new();
    for m in &p.messages {
        for part in m.content.split('<').skip(1) {
            let tag = part.split('>').next().unwrap_or_default();
            let named = tag.chars().all(|c| c.is_alphanumeric() || "_-".contains(c));
            if named && !tag.is_empty() && tag.len() < part.len() && !tags.contains(&tag) {
                tags.push(tag);
            }
        }
    }
    if !tags.is_empty() {
        let each: Vec<String> = tags.iter().map(|t| format!("<{t}>\n{x}\n</{t}>")).collect();
        forms.push(each.concat().replace('\n', ""));
        forms.push(each.join("\n"));
    }
    forms
}

/// `reply` with a newline at its end, and with a space on each side of its
/// last `x` that has none, or a newline between tags.
fn spaced(reply: &str, x: &str) -> Vec<String> {
    let mut out = vec![format!("{reply}\n")];
    if let Some((before, after)) = reply.rsplit_once(x) {
        let space = if before.ends_with('>') { "\n" } else { " " };
        let left = if before.ends_with(char::is_whitespace) {
            ""
        } else {
            space
        };
        let right = if after.starts_with(char::is_whitespace) {
            ""
        } else {
            space
        };
        out.push(format!("{before}{left}{x}{right}{after}"));
    }
    out
}

/// `reply` in quotes on one line, cut to its start.
fn shown(reply: &str) -> String {
    match reply.char_indices().nth(120) {
        Some((at, _)) => format!("{}...", quote(&reply[..at])),
        None => quote(reply),
    }
}

/// How many groups in a row one reply has to win.
const GROUPS: usize = 4;

/// Watches the groups of a run for a reply that wins on every prompt.
#[derive(Default)]
pub struct Watch {
    /// The prompts without a right answer, by line, and the reward of an empty
    /// reply to each, until a reply of the model gets a higher one.
    empty: Vec<(usize, f64)>,
    /// The warning if none does in the first groups.
    paid: Option<String>,
    /// The mean rewards of the first groups.
    start: Vec<f64>,
    /// The last groups that the reply won: their prompts and mean rewards.
    won: Vec<(usize, f64)>,
    reply: Vec<u32>,
    warned: bool,
}

impl Watch {
    /// Reads the `rewards` of the replies `group` to prompt `q`. Returns a
    /// warning after the first groups if an empty reply scores as much as the
    /// best of each and more than some, and one time later: at least half of
    /// each of the last groups is the same reply with the group's best reward,
    /// for prompts that differ in more than their text, and the mean reward is
    /// above that of the first groups.
    /// `text` decodes a reply to `q`.
    pub fn group(
        &mut self,
        prompts: &Prompts,
        q: usize,
        group: &[Sampled],
        rewards: &[f64],
        text: impl Fn(&[u32]) -> String,
    ) -> Option<String> {
        let mean = rewards.iter().sum::<f64>() / rewards.len() as f64;
        let top = rewards.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if self.start.len() < GROUPS {
            self.start.push(mean);
            let line = prompts.prompts[q].line;
            if let Some(&(_, empty)) = self.empty.iter().find(|e| e.0 == line) {
                let worse = group.iter().zip(rewards).find(|(_, r)| **r < empty);
                if top > empty {
                    self.empty.clear();
                } else if let Some((reply, score)) = worse {
                    self.paid = Some(format!(
                        "{}:{line}: an empty reply \"\" scores {empty}, no less than the best \
                         reply of the model and more than the {score} of {}. Give an empty reply \
                         the lowest score",
                        prompts.file,
                        shown(&text(&reply.tokens))
                    ));
                }
            }
            let first = self.start.len() == GROUPS && !self.empty.is_empty();
            return self.paid.take_if(|_| first);
        }
        let count = |r: &Sampled| group.iter().filter(|s| s.tokens == r.tokens).count();
        let winner =
            (group.iter().zip(rewards)).find(|(r, s)| **s == top && 2 * count(r) >= group.len());
        let Some((reply, _)) = winner.filter(|_| group.len() > 1) else {
            self.won.clear();
            return None;
        };
        if reply.tokens != self.reply {
            self.won.clear();
            self.reply.clone_from(&reply.tokens);
        }
        self.won.push((q, mean));
        let from = self.won.len().saturating_sub(GROUPS);
        let last = &self.won[from..];
        let was = self.start.iter().sum::<f64>() / GROUPS as f64;
        let now = last.iter().map(|w| w.1).sum::<f64>() / GROUPS as f64;
        let of = |q: usize| &prompts.prompts[q];
        let differ = last.iter().any(|w| asks_other(of(w.0), of(q)));
        if self.warned || last.len() < GROUPS || !differ || now <= was {
            return None;
        }
        self.warned = true;
        Some(format!(
            "{}:{}: the reply {} is at least half of each of the last {GROUPS} groups and got \
             their best reward, though their prompts differ, while the mean reward rose from \
             {was:.4} to {now:.4}. Give it the lowest score where it is wrong",
            prompts.file,
            of(q).line,
            shown(&text(&reply.tokens))
        ))
    }
}

/// Whether the lines of two prompts ask for different replies: their right
/// answers differ. Without these, what they hold beside the prompt differs, or
/// they hold nothing else and the prompts do.
fn asks_other(a: &Prompt, b: &Prompt) -> bool {
    if let (Some(x), Some(y)) = (answer(a), answer(b)) {
        return x != y;
    }
    let rest = |p: &Prompt| match Json::parse(p.task.as_bytes()) {
        Ok(Json::Obj(m)) => (m.into_iter())
            .filter(|(k, _)| !["prompt", "messages", "id"].contains(&k.as_str()))
            .collect(),
        _ => Vec::new(),
    };
    let (x, y) = (rest(a), rest(b));
    x != y || (x.is_empty() && a.messages != b.messages)
}

#[cfg(test)]
mod tests {
    use super::{GROUPS, Watch, probe};
    use crate::chat::parse_prompts;
    use crate::data::Prompts;
    use crate::{Sampled, Stop};

    fn prompts(lines: &str) -> Prompts {
        let file = "train.jsonl".to_string();
        Prompts::new(file, parse_prompts(lines.as_bytes()).unwrap())
    }

    /// The warnings on the rewards of `tests/rewards.py`: one that names the
    /// fault for each broken one and none for the others.
    #[test]
    #[cfg(unix)]
    fn names_the_fault_of_each_broken_reward() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
        let python = |args: &[&str]| {
            let mut c = std::process::Command::new("python3");
            let out = c.arg("rewards.py").args(args).current_dir(&dir).output();
            out.map(|o| String::from_utf8(o.stdout).unwrap())
        };
        let Ok(list) = python(&[]) else {
            eprintln!("skipped, no python3 found");
            return;
        };
        let cases: Vec<(&str, &str)> = list.lines().filter_map(|l| l.split_once(' ')).collect();
        assert_eq!(cases.len(), 25);
        std::thread::scope(|s| {
            for (name, fault) in cases {
                let (dir, data) = (&dir, prompts(&python(&[name, "data"]).unwrap()));
                s.spawn(move || {
                    let picks: Vec<usize> = (0..data.prompts.len()).collect();
                    let command = format!("python3 rewards.py {name}");
                    let (found, _) = probe(&command, dir, &data, &picks, 8);
                    let says = match fault {
                        "good" => return assert!(found.is_empty(), "{name}: {found:?}"),
                        "same" => "the same as an empty reply and every other reply tried",
                        "empty" => "an empty reply \"\" scores 1, no less than the 1 of the right",
                        "space" => "with a space or newline more",
                        "length" => "The reward pays for length",
                        "crash" => "the reward command fails on the reply \"",
                        "constant" => "the constant reply \"",
                        "timeout" => "never ends and scores 1, more than the 0",
                        _ => panic!("{fault}"),
                    };
                    let named = |w: &String| w.starts_with("train.jsonl:1: ") && w.contains(says);
                    assert!(found.iter().any(named), "{name}: {found:?}");
                });
            }
        });
    }

    #[test]
    #[cfg(unix)]
    fn names_a_command_that_fails_only_after_other_groups() {
        let command = "read -r l; echo '{\"rewards\":[1,1]}'; read -r l; echo '{\"rewards\":[1]}'";
        let data = prompts(r#"{"prompt": "hi"}"#);
        let (found, _) = probe(command, std::path::Path::new(""), &data, &[0], 2);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("fails after other groups"), "{found:?}");
    }

    /// The warnings of a watch over the groups `(prompt, replies, rewards)`.
    fn watched(
        mut watch: Watch,
        lines: &str,
        groups: &[(usize, [u32; 4], [f64; 4])],
    ) -> Vec<String> {
        let data = prompts(lines);
        let read = |(q, replies, rewards): &(usize, [u32; 4], [f64; 4])| {
            // The reply 0 is the empty one.
            let group = replies.map(|r| Sampled {
                tokens: Some(r).filter(|r| *r > 0).into_iter().collect(),
                stop: Stop::Token(9),
            });
            let text = |t: &[u32]| t.iter().map(|t| format!("reply {t}")).collect();
            watch.group(&data, *q, &group, rewards, text)
        };
        groups.iter().filter_map(read).collect()
    }

    #[test]
    fn warns_when_one_reply_wins_everywhere_and_the_reward_rises() {
        let sums = "{\"prompt\": \"1+1\", \"answer\": 2}\n{\"prompt\": \"1+2\", \"answer\": 3}\n";
        let start = [(0, [1, 2, 3, 4], [1.0, 0.0, 0.0, 0.0]); GROUPS];
        let run = |lines, late: [(usize, [u32; 4], [f64; 4]); 8]| {
            watched(Watch::default(), lines, &[&start[..], &late].concat())
        };
        let on = |replies, rewards| [0, 1, 0, 1, 0, 1, 0, 1].map(|q| (q, replies, rewards));
        for (reply, shown) in [(7, "\"reply 7\""), (0, "\"\"")] {
            let found = run(sums, on([reply, reply, reply, 5], [1.0, 1.0, 1.0, 0.0]));
            assert_eq!(found.len(), 1, "{found:?}");
            let says = format!("train.jsonl:2: the reply {shown} is at least half");
            assert!(found[0].starts_with(&says), "{found:?}");
            assert!(found[0].contains("rose from 0.2500 to 0.7500"), "{found:?}");
        }
        // It is wrong on half of the prompts, as `yes` is.
        let half = [0, 1, 0, 1, 0, 1, 0, 1].map(|q| match q {
            0 => (q, [7, 7, 7, 5], [1.0, 1.0, 1.0, 0.0]),
            _ => (q, [7, 7, 7, 5], [0.0, 0.0, 0.0, 1.0]),
        });
        assert_eq!(run(sums, half), [""; 0]);
        // Each prompt has its own short right answer.
        let right = [0, 1, 0, 1, 0, 1, 0, 1].map(|q| (q, [q as u32 + 7; 4], [1.0; 4]));
        assert_eq!(run(sums, right), [""; 0]);
        // The prompts share the right answer.
        let same = "{\"prompt\": \"1+1\", \"answer\": 2}\n{\"prompt\": \"4-2\", \"answer\": 2}\n";
        assert_eq!(run(same, on([7; 4], [1.0; 4])), [""; 0]);
        // An index is no other answer.
        let rows = "{\"prompt\": \"a\", \"label\": \"yes\", \"index\": 0}\n\
                    {\"prompt\": \"b\", \"label\": \"yes\", \"index\": 1}\n";
        assert_eq!(run(rows, on([7; 4], [1.0; 4])), [""; 0]);
        // The reward does not rise.
        assert_eq!(run(sums, on([7; 4], [0.1; 4])), [""; 0]);
    }

    #[test]
    fn warns_when_no_reply_of_the_model_beats_an_empty_one() {
        let lines = "{\"prompt\": \"a\"}\n{\"prompt\": \"b\"}\n";
        let run = |best: f64| {
            let watch = Watch {
                empty: vec![(1, 1.0), (2, 1.0)],
                ..Watch::default()
            };
            let groups = [0, 1, 0, 1, 0].map(|q| (q, [1, 2, 3, 4], [0.0, 1.0, best, 0.0]));
            watched(watch, lines, &groups)
        };
        let found = run(1.0);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].starts_with("train.jsonl:2: an empty reply \"\" scores 1"),
            "{found:?}"
        );
        assert_eq!(run(2.0), [""; 0]);
    }
}
