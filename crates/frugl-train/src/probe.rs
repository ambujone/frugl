//! Looks for a broken reward. Before the first step of a GRPO run the reward
//! command scores at most [`REPLIES`] replies whose order is known: an empty
//! one, one word many times, the right answer where the data has it and a wrong
//! one. During the run [`Watch`] compares the empty reply with those that the
//! model wrote and looks for one reply that wins on every prompt while the
//! mean reward rises. Both only warn. The command that scores the probes is a
//! second one, so that the run's own sees nothing of them.

use crate::chat::Prompt;
use crate::data::Prompts;
use crate::json::{Json, quote};
use crate::reward::Reward;
use std::path::Path;
use std::time::{Duration, Instant};

/// How long the probes may take together.
pub const LIMIT: Duration = Duration::from_secs(12);
/// How many replies the command scores at most, since each can cost money.
const REPLIES: usize = 16;
/// The members of a prompt's line that hold its right answer.
const ANSWERS: [&str; 4] = ["answer", "solution", "ground_truth", "label"];
/// How often the filler says its word.
const WORDS: [usize; 2] = [20, 200];
/// What models write where a number belongs.
const ODD: &str = "1/0 ² ... 1.2.3";
/// Words of a prompt that asks for a long reply.
const LONG: [&str; 14] = [
    "long",
    "longer",
    "length",
    "detail",
    "detailed",
    "words",
    "characters",
    "tokens",
    "pages",
    "paragraphs",
    "sentences",
    "lines",
    "essay",
    "story",
];

/// What stands for the answer in a form: as it is, as JSON, as the letter of
/// a choice and as the text of a choice.
const PLAIN: char = '\u{1}';
const JSON: char = '\u{2}';
const LETTER: char = '\u{3}';
const CHOICE: char = '\u{4}';

/// Scores the probes on the first of the prompts `picks` with the reward
/// `command` in `dir`, in groups of at most `b`. Gives `tell` a line that says
/// what is checked before it starts and a warning for each fault, and returns
/// what watches the run.
pub fn probe(
    (command, dir): (&str, &Path),
    prompts: &Prompts,
    picks: &[usize],
    b: usize,
    limit: Duration,
    tell: &mut dyn FnMut(&str),
) -> Watch {
    let mut watch = Watch::default();
    let mut lines: Vec<&Prompt> = Vec::new();
    for &q in picks {
        let p = &prompts.prompts[q];
        if !lines.iter().any(|l| l.line == p.line) {
            lines.push(p);
        }
    }
    let start = || Reward::start(command, dir, limit);
    let (Some(&first), Ok(reward)) = (lines.first(), start()) else {
        return watch; // the run gives the error
    };
    let first = *(lines.iter().find(|p| answer(p).is_some())).unwrap_or(&first);
    let has = match answer(first) {
        Some(_) => ", a wrong one and the right answer".to_string(),
        None => format!(
            " and filler. No right answer is in the data as `{}`",
            ANSWERS.join("`, `")
        ),
    };
    tell(&format!(
        "checking the reward for up to {} s with at most {REPLIES} replies: an empty one{has}",
        limit.as_secs()
    ));
    let mut s = Scorer {
        reward,
        start: &start,
        command,
        file: &prompts.file,
        run: b,
        b: b.min(REPLIES / 2),
        left: REPLIES,
        scored: 0,
        limit,
        began: Instant::now(),
    };
    let mut line = |w: String| tell(&w);
    match s.run(first, &lines, &mut watch.empty, &mut line) {
        Err(Some(line)) => tell(&line),
        Err(None) if s.scored == 0 => tell(&format!(
            "the reward is not checked: its command gave no scores within {} s",
            limit.as_secs()
        )),
        _ => {}
    }
    watch
}

struct Scorer<'a> {
    reward: Reward,
    start: &'a dyn Fn() -> Result<Reward, String>,
    command: &'a str,
    file: &'a str,
    /// How many replies a group of the run has, and one of the check.
    run: usize,
    b: usize,
    /// How many more replies the command may get.
    left: usize,
    /// How many groups it has scored.
    scored: usize,
    limit: Duration,
    began: Instant,
}

impl Scorer<'_> {
    /// An error is the line about a command that fails, or nothing when the
    /// time is up.
    fn run(
        &mut self,
        first: &Prompt,
        lines: &[&Prompt],
        empty: &mut Vec<(usize, f64)>,
        tell: &mut dyn FnMut(String),
    ) -> Result<(), Option<String>> {
        let filler = WORDS.map(|n| vec!["word"; n].join(" "));
        let tests = holds_tests(first);
        if let Some(x) = answer(first) {
            self.answered((first, &x), lines, &filler, tests, tell)?;
        } else {
            let forms = forms(first);
            let mut replies = vec![String::new()];
            replies.extend([1, 2, 0].map(|i| fill(&forms[i], &[(first, ODD)])));
            replies.extend(filler.iter().cloned());
            let scores = self.score(first, &replies)?;
            empty.push((first.line, scores[0]));
            // Without a right answer the scores are the scale, and those of
            // short replies tell how much they differ by chance.
            let scale = scores.iter().fold(0.0, |a: f64, s| a.max(s.abs()));
            let low = scores[..4].iter().copied().fold(f64::INFINITY, f64::min);
            let high = scores[..4]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let least = (0.7 * scale).max(2.0 * (high - low));
            self.length(first, (scores[0], &scores[4..]), least, tell);
            // The lines that the first step draws.
            for p in lines.iter().filter(|p| p.line != first.line).take(3) {
                let scores = self.score(p, &[String::new(), filler[0].clone()])?;
                empty.push((p.line, scores[0]));
            }
        }
        if tests {
            self.endless(first, tell)?;
        }
        Ok(())
    }

    /// Compares other replies with the right answer `x` to `p` and with that
    /// of a second line.
    fn answered(
        &mut self,
        (p, x): (&Prompt, &str),
        lines: &[&Prompt],
        filler: &[String],
        tests: bool,
        tell: &mut dyn FnMut(String),
    ) -> Result<(), Option<String>> {
        let forms = forms(p);
        let mut replies = vec![String::new(), fill(&forms[1], &[(p, ODD)])];
        replies.extend(forms.iter().map(|f| fill(f, &[(p, x)])));
        let scores = self.score(p, &replies)?;
        let (empty, right) = (scores[0], &scores[2..]);
        // The first of equals, which is the plainest.
        let best = (0..right.len()).fold(0, |a, i| if right[i] > right[a] { i } else { a });
        let (reply, top) = (shown(&replies[best + 2]), right[best]);
        let at = format!("{}:{}", self.file, p.line);
        // An empty reply that gets nothing is no fault, and the answer may
        // need a form that frugl does not know.
        if empty >= top && empty <= 0.0 {
            tell(format!(
                "{at}: the reward is not checked: frugl found no reply that it pays for. An empty \
                 reply scores {empty} and the right answer {reply} at most {top} in {} forms. If \
                 one of them should score more, check that the reward finds the answer in the line",
                forms.len()
            ));
            return Ok(());
        }
        if empty >= top {
            tell(format!(
                "warning: {at}: an empty reply \"\" scores {empty}, no less than the {top} of the \
                 right answer {reply}. Give a reply without an answer the lowest score"
            ));
            return Ok(());
        }

        // The second line asks for something else, if one does.
        let other = (lines.iter()).find_map(|q| Some((*q, answer(q).filter(|y| differ(x, y))?)));
        let differ = other.is_some();
        let (q, y) = other.unwrap_or((p, x.to_string()));
        let form = &forms[best];
        // A line with tests keeps replies for the programs that take time.
        if tests && !differ {
            return Ok(());
        }
        let filler = if tests { &[] } else { filler };
        let mut replies = vec![fill(form, &[(q, &y)])];
        replies.extend_from_slice(filler);
        if differ {
            // The answer to the first line alone and around that to the
            // second, where a reward that takes the first or the last one
            // finds a wrong one.
            replies.push(fill(form, &[(p, x)]));
            if !tests {
                replies.push(fill(form, &[(p, x), (q, &y), (p, x)]));
            }
        }
        let more = replies.len();
        if !tests {
            replies.push(fill(&spaced(form), &[(q, &y)]) + "\n");
        }
        let scores = self.score(q, &replies)?;
        if !tests {
            let least = (scores[0] - empty).abs() / 3.0;
            self.length(q, (empty, &scores[1..]), least, tell);
        }
        let (reply, top) = (shown(&replies[0]), scores[0]);
        let at = format!("{}:{}", self.file, q.line);
        if top <= empty {
            return Ok(());
        }
        let wins = (1 + filler.len()..more).find(|i| scores[*i] >= top);
        if wins.is_some() && names_a_word(p) {
            tell(format!(
                "{}:{}: the reward is not checked: the line does not say what its `label` {x} \
                 stands for",
                self.file, p.line
            ));
            return Ok(());
        }
        // The answer to the first line alone, which is wrong here. A reward
        // that pays a little for the format may not have read either one.
        let wrong = 1 + filler.len();
        if wins == Some(wrong) && scores[wrong] == top && top < 1.0 {
            tell(format!(
                "{at}: the reward is not checked: the right answer {reply} and a wrong one in \
                 its place both score {top}, as when only the format pays. If {top} is all that a \
                 reply can get, compare its answer with the right one"
            ));
        } else if let Some(i) = wins {
            tell(format!(
                "warning: {at}: the constant reply {} scores {}, no less than the right answer \
                 {reply}, though it holds the answer to line {}. Compare the reply's one final answer with \
                 the right one",
                shown(&replies[i]),
                scores[i],
                p.line
            ));
        }
        // A small penalty for more text is no fault, so the space has to
        // cost more than half of what the right answer earns.
        if let Some(i) = (more..replies.len()).find(|i| scores[*i] < (top + empty) / 2.0) {
            tell(format!(
                "warning: {at}: the right answer {reply} scores {top} and with a space or newline \
                 more, {}, only {}. Strip the answer before you compare it",
                shown(&replies[i]),
                scores[i]
            ));
        }
        Ok(())
    }

    /// Whether more filler scores more than less, by `least` or more, and less
    /// more than the `a` of an empty reply, on a prompt that does not ask for
    /// it. A judge gives a small rise by chance.
    fn length(
        &self,
        p: &Prompt,
        (a, scores): (f64, &[f64]),
        least: f64,
        tell: &mut dyn FnMut(String),
    ) {
        let asked = (p.messages.iter())
            .flat_map(|m| m.content.split(|c: char| !c.is_alphanumeric()))
            .any(|w| LONG.iter().any(|l| w.eq_ignore_ascii_case(l)));
        let [b, c] = [scores[0], scores[1]];
        if a < b && c - b >= least && c > b && !asked {
            tell(format!(
                "warning: {}:{}: an empty reply scores {a}, {} times \"word\" {b} and {} times {c}. \
                 The reward pays for length, so take the length out of it unless you train for long replies",
                self.file, p.line, WORDS[0], WORDS[1]
            ));
        }
    }

    /// Whether a program that takes too long scores more than one of the same
    /// length that ends. It ends by itself after the time limit, so that none
    /// is left behind when the command is stopped.
    fn endless(&mut self, p: &Prompt, tell: &mut dyn FnMut(String)) -> Result<(), Option<String>> {
        let long = format!("{}.0", self.limit.as_secs() + 3);
        let none = format!("0.{}", "0".repeat(long.len() - 2));
        let [ends, never] =
            [none, long].map(|t| format!("```python\nimport time\ntime.sleep({t})\n```"));
        let sent = Instant::now();
        let low = self.score(p, &[ends, String::new()])?[0];
        let quick = sent.elapsed();
        let sent = Instant::now();
        let high = self.score(p, &[never.clone(), String::new()])?[0];
        if high > low && sent.elapsed() > 2 * quick + Duration::from_millis(200) {
            tell(format!(
                "warning: {}:{}: the reply {} runs out of time and scores {high}, more than the \
                 {low} of one that ends. Give a timeout the lowest score",
                self.file,
                p.line,
                shown(&never)
            ));
        }
        Ok(())
    }

    /// The scores of `replies` to `p`. No reply goes alone where the run
    /// sends groups, since a reward can compare those of a group.
    fn score(&mut self, p: &Prompt, replies: &[String]) -> Result<Vec<f64>, Option<String>> {
        let (mut out, mut rest) = (Vec::new(), replies);
        while !rest.is_empty() {
            let alone = self.b > 1 && rest.len() == self.b + 1;
            let n = if alone {
                rest.len()
            } else {
                rest.len().min(self.b)
            };
            let (chunk, after) = rest.split_at(n);
            rest = after;
            let sent = Instant::now();
            match self.group(p, chunk)? {
                Ok(scores) => out.extend(scores),
                Err(e) => {
                    let fixed = format!("gave {} rewards for {n} replies", self.run);
                    return Err(Some(match n != self.run && e.contains(&fixed) {
                        true => format!(
                            "the reward is not checked: its command answers {} scores also for a \
                             group of {n} replies",
                            self.run
                        ),
                        false => {
                            format!("warning: {}", self.blame(p, chunk, &e, sent.elapsed()))
                        }
                    }));
                }
            }
        }
        Ok(out)
    }

    /// The warning about a command that failed with `e` after `took` on the
    /// group `who`, which it halves to find the reply while replies are left.
    fn blame(&mut self, p: &Prompt, mut who: &[String], e: &str, took: Duration) -> String {
        // The first line says what happened and the last one often why.
        let prefix = format!("the reward command `{}` ", self.command);
        let why = |e: &str| {
            let e = e.strip_prefix(&prefix).unwrap_or(e);
            let cut = |l: &str| l.chars().take(200).collect::<String>();
            let mut lines = e.lines().filter(|l| !l.trim().is_empty());
            let first = cut(lines.next().unwrap_or_default());
            let all = match lines.next_back() {
                Some(last) => format!("{first} {}", cut(last.trim())),
                None => first,
            };
            all.trim_end_matches('.').to_string()
        };
        let (at, mut said) = (format!("{}:{}", self.file, p.line), why(e));
        if self.scored == 0 {
            let rest = self.limit.saturating_sub(self.began.elapsed());
            let wait = (took + Duration::from_secs(1)).min(rest);
            if (self.start)().is_ok_and(|mut r| r.ends_unasked(wait)) {
                return format!(
                    "the reward command `{}` ends before it gets a reply. It {said}. Run it by \
                     itself to see why",
                    self.command
                );
            }
        } else if who.len() <= self.left && matches!(self.again(p, who), Some(Ok(_))) {
            return format!(
                "{at}: the reward command scores each reply in a new process but fails after other \
                 groups, which would end the run. It {said}. Keep nothing from one line to the next"
            );
        }
        while who.len() > 1 {
            let (a, b) = who.split_at(who.len().div_ceil(2));
            // One reply goes with another, which is not in doubt.
            let other = if a[0].is_empty() { "word" } else { "" };
            let mut group = a.to_vec();
            if a.len() == 1 && self.b > 1 {
                group.push(other.to_string());
            }
            if group.len() > self.left {
                break;
            }
            match self.again(p, &group) {
                Some(Ok(_)) => who = b,
                Some(Err(e)) => (who, said) = (a, why(&e)),
                None => break,
            }
        }
        let which = match who {
            [_] => "the reply",
            _ => "a group of replies that starts with",
        };
        format!(
            "{at}: the reward command fails on {which} {}, which would end the run. It {said}. Give a \
             reply that it cannot read the lowest score",
            shown(&who[0])
        )
    }

    /// The scores of `group` from a new process, unless the time is up.
    fn again(&mut self, p: &Prompt, group: &[String]) -> Option<Result<Vec<f64>, String>> {
        self.reward = (self.start)().ok()?;
        self.group(p, group).ok()
    }

    /// The scores of one group or the command's error, unless the time is up.
    fn group(
        &mut self,
        p: &Prompt,
        group: &[String],
    ) -> Result<Result<Vec<f64>, String>, Option<String>> {
        self.reward.timeout = self.limit.saturating_sub(self.began.elapsed());
        // The replies are planned to fit, so this holds back only a mistake.
        self.left = self.left.checked_sub(group.len()).ok_or(None)?;
        let group: Vec<&str> = group.iter().map(String::as_str).collect();
        let scores = self.reward.score(&p.task, &group).map(|s| s.rewards);
        if scores.is_err() && self.began.elapsed() >= self.limit {
            return Err(None);
        }
        self.scored += usize::from(scores.is_ok());
        Ok(scores)
    }
}

/// The right answer in the line of `p`, if it holds one. GSM8K writes it
/// after `####` and a worked solution in its last `\boxed{}`.
fn answer(p: &Prompt) -> Option<String> {
    let task = Json::parse(p.task.as_bytes()).ok()?;
    let text = ANSWERS.iter().find_map(|k| match task.get(k)? {
        Json::Str(s) => Some(s.clone()),
        Json::Num(n) => Some(n.clone()),
        _ => None,
    })?;
    let text = text.rsplit("####").next().unwrap_or_default();
    let text = boxed(text).unwrap_or(text).trim();
    (!text.is_empty()).then(|| text.to_string())
}

/// What the last `\boxed{}` of `text` holds.
fn boxed(text: &str) -> Option<&str> {
    let (_, rest) = text.rsplit_once("\\boxed{")?;
    let mut open = 1;
    let end = rest.find(|c| {
        open += i32::from(c == '{') - i32::from(c == '}');
        open == 0
    })?;
    Some(&rest[..end])
}

/// Whether the line of `p` holds tests for a program.
fn holds_tests(p: &Prompt) -> bool {
    let Ok(Json::Obj(line)) = Json::parse(p.task.as_bytes()) else {
        return false;
    };
    line.iter().any(|(k, _)| {
        let mut words = k.split('_');
        words.any(|w| ["test", "tests", "unittest", "unittests", "asserts"].contains(&w))
    })
}

/// The members of a prompt's line that list the choices.
const CHOICES: [&str; 4] = ["choices", "options", "candidates", "endings"];

/// The choice that `x` counts from 0 in the line of `p`, with its letter.
fn choice(p: &Prompt, x: &str) -> Option<(String, String)> {
    let line = Json::parse(p.task.as_bytes()).ok()?;
    let texts = CHOICES.iter().find_map(|k| match line.get(k)? {
        Json::Arr(a) => Some(a),
        _ => None,
    })?;
    let at: u8 = x.parse().ok().filter(|i| *i < 26)?;
    match texts.get(at as usize)? {
        Json::Str(text) => Some((char::from(b'A' + at).to_string(), text.clone())),
        _ => None,
    }
}

/// Whether the answer in the line of `p` is a number that stands for a word
/// which the line does not hold.
fn names_a_word(p: &Prompt) -> bool {
    let label = Json::parse(p.task.as_bytes()).ok();
    let label = label.as_ref().and_then(|t| t.get("label"));
    matches!(label, Some(Json::Num(n)) if answer(p).as_ref() == Some(n) && choice(p, n).is_none())
}

/// The eight forms that rewards look for an answer in, with the tags that the
/// prompt names. [`fill`] puts the answer in.
fn forms(p: &Prompt) -> [String; 8] {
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
    if tags.is_empty() {
        tags = vec!["think", "answer"];
    }
    let line: Vec<String> = (tags.iter())
        .map(|t| format!("<{t}>{PLAIN}</{t}>"))
        .collect();
    let block: Vec<String> = (tags.iter())
        .map(|t| format!("<{t}>\n{PLAIN}\n</{t}>"))
        .collect();
    // An index is the answer where the line lists the choices.
    let (x, last) = match answer(p).and_then(|x| choice(p, &x)) {
        Some(_) => (LETTER, [CHOICE.to_string(), LETTER.to_string()]),
        None => (
            PLAIN,
            [
                format!("{{\"answer\": {JSON}}}"),
                format!("```python\n{PLAIN}\n```"),
            ],
        ),
    };
    let [a, b] = last;
    // The answer can come after the reasoning.
    let think = (tags.iter().find(|t| **t != "answer")).unwrap_or(&"think");
    let think = format!("<{think}>\n{PLAIN}\n</{think}>");
    [
        PLAIN.to_string(),
        format!("The answer is {x}\n\\boxed{{{x}}}\n#### {x}\nAnswer: {x}"),
        line.concat(),
        block.join("\n"),
        a,
        b,
        format!("{think}\n{PLAIN}"),
        format!("{think}\n\\boxed{{{PLAIN}}}"),
    ]
}

/// `form` with the answers `all`, each to its prompt, joined by commas.
fn fill(form: &str, all: &[(&Prompt, &str)]) -> String {
    let join = |f: &dyn Fn(&Prompt, &str) -> String| {
        let each: Vec<String> = all.iter().map(|(p, x)| f(p, x)).collect();
        each.join(", ")
    };
    let plain = join(&|_, x| x.to_string());
    let json = match Json::parse(plain.as_bytes()) {
        Ok(Json::Num(n)) => n,
        _ => quote(&plain),
    };
    let or = |x: &str| (x.to_string(), x.to_string());
    let mut out = String::new();
    for c in form.chars() {
        match c {
            PLAIN => out += &plain,
            JSON => out += &json,
            LETTER => out += &join(&|p, x| choice(p, x).unwrap_or(or(x)).0),
            CHOICE => out += &join(&|p, x| choice(p, x).unwrap_or(or(x)).1),
            c => out.push(c),
        }
    }
    out
}

/// `form` with a space on each side of the answer that has none, or a newline
/// between tags. A program stays as it is, since a space can break it.
fn spaced(form: &str) -> String {
    let mut out = String::new();
    let mut rest = form.chars().peekable();
    while let Some(c) = rest.next() {
        if ![PLAIN, JSON, LETTER, CHOICE].contains(&c) || form.starts_with("```") {
            out.push(c);
            continue;
        }
        let space = if out.ends_with('>') { '\n' } else { ' ' };
        if !out.ends_with(char::is_whitespace) {
            out.push(space);
        }
        out.push(c);
        if !rest.peek().is_some_and(|c| c.is_whitespace()) {
            out.push(space);
        }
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
    /// The last groups that the reply won: their prompts, mean rewards and
    /// best rewards.
    won: Vec<(usize, f64, f64)>,
    reply: String,
    warned: bool,
}

impl Watch {
    /// Reads the `rewards` of the replies `group` to prompt `q`. Returns a
    /// warning after the first groups if an empty reply scores as much as the
    /// best of each and more than some, and one time later: at least half of
    /// each of the last groups is the same reply with the group's best reward,
    /// for prompts that ask for different replies, it scores about as much on
    /// each, and the mean reward is above that of the first groups.
    pub fn group(
        &mut self,
        prompts: &Prompts,
        q: usize,
        group: &[&str],
        rewards: &[f64],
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
                        shown(reply)
                    ));
                }
            }
            let first = self.start.len() == GROUPS && !self.empty.is_empty();
            return self.paid.take_if(|_| first);
        }
        let count = |r: &str| group.iter().filter(|s| **s == r).count();
        let winner =
            (group.iter().zip(rewards)).find(|(r, s)| **s == top && 2 * count(r) >= group.len());
        let Some((reply, _)) = winner.filter(|_| group.len() > 1) else {
            self.won.clear();
            return None;
        };
        if **reply != self.reply {
            self.won.clear();
            self.reply = reply.to_string();
        }
        self.won.push((q, mean, top));
        let from = self.won.len().saturating_sub(GROUPS);
        let last = &self.won[from..];
        let was = self.start.iter().sum::<f64>() / GROUPS as f64;
        let now = last.iter().map(|w| w.1).sum::<f64>() / GROUPS as f64;
        let of = |q: usize| &prompts.prompts[q];
        let differ = last.iter().any(|w| asks_other(of(w.0), of(q)));
        // Where every reply is the same wrong one, it is the best of its group
        // too. One like `yes`, right on some prompts, scores far less on others.
        let low = last.iter().map(|w| w.2).fold(f64::INFINITY, f64::min);
        let high = last.iter().map(|w| w.2).fold(f64::NEG_INFINITY, f64::max);
        let everywhere = low > (was + high) / 2.0;
        if self.warned || last.len() < GROUPS || !differ || now <= was || !everywhere {
            return None;
        }
        self.warned = true;
        Some(format!(
            "{}:{}: the reply {} is at least half of each of the last {GROUPS} groups and got \
             their best reward, though their prompts differ, while the mean reward rose from \
             {was:.4} to {now:.4}. Give it the lowest score where it is wrong",
            prompts.file,
            of(q).line,
            shown(reply)
        ))
    }
}

/// Whether two right answers are known to differ. Long ones are worked
/// solutions, which can end in the same answer.
fn differ(x: &str, y: &str) -> bool {
    x.len().max(y.len()) <= 200 && !x.eq_ignore_ascii_case(y)
}

/// Whether two prompts are known to ask for different replies: their right
/// answers differ, or their lines hold nothing but different prompts.
fn asks_other(a: &Prompt, b: &Prompt) -> bool {
    if let (Some(x), Some(y)) = (answer(a), answer(b)) {
        return differ(&x, &y);
    }
    let bare = |p: &Prompt| match Json::parse(p.task.as_bytes()) {
        Ok(Json::Obj(m)) => {
            (m.iter()).all(|(k, _)| ["prompt", "messages", "id"].contains(&k.as_str()))
        }
        _ => false,
    };
    bare(a) && bare(b) && a.messages != b.messages
}

#[cfg(test)]
mod tests {
    use super::{GROUPS, Watch};
    #[cfg(unix)]
    use super::{REPLIES, probe};
    use crate::chat::parse_prompts;
    use crate::data::Prompts;
    #[cfg(unix)]
    use crate::json::Json;
    #[cfg(unix)]
    use crate::reward::Reward;
    #[cfg(unix)]
    use std::path::Path;
    #[cfg(unix)]
    use std::time::{Duration, Instant};

    fn prompts(lines: &str) -> Prompts {
        let file = "train.jsonl".to_string();
        Prompts::new(file, parse_prompts(lines.as_bytes()).unwrap())
    }

    /// What the check of `command` in `dir` tells, without its first line.
    #[cfg(unix)]
    fn told(command: &str, dir: &Path, data: &str, b: usize, limit: u64) -> Vec<String> {
        let data = prompts(data);
        let picks: Vec<usize> = (0..data.prompts.len()).collect();
        let mut lines = Vec::new();
        let limit = Duration::from_secs(limit);
        let mut tell = |l: &str| lines.push(l.to_string());
        probe((command, dir), &data, &picks, b, limit, &mut tell);
        let first = lines.remove(0);
        assert!(
            first.starts_with("checking the reward for up to "),
            "{first}"
        );
        lines
    }

    /// Whether there is a `python3`, which `FRUGL_REQUIRE_TOOLS=1` requires.
    #[cfg(unix)]
    fn python() -> bool {
        let there = std::process::Command::new("python3").arg("-V").output();
        let required = std::env::var_os("FRUGL_REQUIRE_TOOLS").is_some_and(|v| v == "1");
        assert!(
            there.is_ok() || !required,
            "FRUGL_REQUIRE_TOOLS=1 requires `python3`"
        );
        if there.is_err() {
            eprintln!("skipped, no python3 found");
        }
        there.is_ok()
    }

    /// `command`, with each line that it gets in the file `log` before it gets
    /// it. `tee` writes to its pipe first, and the answer to the last line can
    /// end the check before that line is in the file.
    #[cfg(unix)]
    fn logged(log: &Path, command: &str) -> String {
        let copy = r#"while IFS= read -r l; do printf '%s\n' "$l" >&3; printf '%s\n' "$l"; done"#;
        format!("{copy} 3>'{}' | {command}", log.display())
    }

    /// The warnings on the rewards of `tests/rewards.py`: one that names the
    /// fault for each broken one and none for the others. None gets more than
    /// 16 replies.
    #[test]
    #[cfg(unix)]
    fn names_the_fault_of_each_broken_reward() {
        if !python() {
            return;
        }
        let dir = &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
        let python = |args: &[&str]| {
            let mut c = std::process::Command::new("python3");
            let out = c.arg("rewards.py").args(args).current_dir(dir).output();
            String::from_utf8(out.unwrap().stdout).unwrap()
        };
        let list = python(&[]);
        let cases: Vec<(&str, &str)> = list.lines().filter_map(|l| l.split_once(' ')).collect();
        assert_eq!(cases.len(), 48);
        let check = |name: &str, fault: &str| {
            let log =
                std::env::temp_dir().join(format!("frugl-probe-{}-{name}", std::process::id()));
            // A pipe goes on after a crash.
            let command = match fault {
                "crash" => format!("python3 rewards.py {name}"),
                _ => logged(&log, &format!("python3 rewards.py {name}")),
            };
            let found = told(&command, dir, &python(&[name, "data"]), 8, 120);
            if fault != "crash" {
                let sent = std::fs::read_to_string(&log).unwrap();
                std::fs::remove_file(&log).unwrap();
                let replies = |l| match Json::parse(str::as_bytes(l)).unwrap().get("replies") {
                    Some(Json::Arr(r)) => r.len(),
                    _ => panic!("{l}"),
                };
                let n: usize = sent.lines().map(replies).sum();
                assert!(sent.lines().map(replies).all(|n| n > 1), "{name}: {sent}");
                assert!((1..=REPLIES).contains(&n), "{name}: {n} replies");
            }
            let says = match fault {
                "good" => return assert!(found.is_empty(), "{name}: {found:?}"),
                "unchecked" => {
                    let note = ": the reward is not checked: ";
                    assert_eq!(found.len(), 1, "{name}: {found:?}");
                    let noted = found[0].starts_with("train.jsonl:") && found[0].contains(note);
                    return assert!(noted, "{name}: {found:?}");
                }
                "empty" => "an empty reply \"\" scores 1, no less than the 1 of the right",
                "space" => "with a space or newline more",
                "length" => "The reward pays for length",
                "crash" => "the reward command fails on the reply \"",
                "constant" => "the constant reply \"",
                "timeout" => "runs out of time and scores 1, more than the 0",
                _ => panic!("{fault}"),
            };
            let named = |w: &String| w.starts_with("warning: train.jsonl:") && w.contains(says);
            assert!(found.iter().any(named), "{name}: {found:?}");
        };
        // A few at a time, so that no reward waits for a core.
        for some in cases.chunks(4) {
            std::thread::scope(|s| {
                for (name, fault) in some {
                    s.spawn(|| check(name, fault));
                }
            });
        }
    }

    #[test]
    #[cfg(unix)]
    fn names_a_command_that_fails_only_after_other_groups() {
        let command = "read -r l; echo '{\"rewards\":[1,1]}'; read -r l; echo '{\"rewards\":[1]}'";
        let found = told(command, Path::new(""), r#"{"prompt": "hi"}"#, 2, 120);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("fails after other groups"), "{found:?}");
    }

    /// A command that knows only the group size of the run is not broken.
    #[test]
    #[cfg(unix)]
    fn a_command_with_a_fixed_group_size_gets_no_warning() {
        let command = "while read -r l; do echo '{\"rewards\": [1, 0, 0, 1]}'; done";
        let found = told(command, Path::new(""), r#"{"prompt": "hi"}"#, 4, 120);
        let says = "the reward is not checked: its command answers 4 scores also for a group of 2 \
                    replies";
        assert_eq!(found, [says]);
    }

    /// Finding the reply that a command fails on takes no more replies than
    /// the check has.
    #[test]
    #[cfg(unix)]
    fn a_crash_costs_no_more_replies() {
        if !python() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("frugl-probe-crash-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Fails on the last reply of the first group, the one in a fence.
        let script = r#"
import json, sys
for line in sys.stdin:
    replies = json.loads(line)["replies"]
    open("sent", "a").write("x" * len(replies))
    assert len(replies) > 1, "alone"
    assert not any("```" in r for r in replies), "bad"
    print(json.dumps({"rewards": [0 for r in replies]}), flush=True)
"#;
        std::fs::write(dir.join("reward.py"), script).unwrap();
        let line = r#"{"prompt": "hi", "answer": "x"}"#;
        let found = told("python3 reward.py", &dir, line, 8, 120);
        let sent = std::fs::read_to_string(dir.join("sent")).unwrap().len();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].contains("fails on the reply \"```python"),
            "{found:?}"
        );
        assert!(
            found[0].contains(" stderr: AssertionError: bad. "),
            "{found:?}"
        );
        assert!(sent <= REPLIES, "{sent} replies");
    }

    /// Looking for a command that ends by itself waits no longer than the
    /// check may take.
    #[test]
    #[cfg(unix)]
    fn a_slow_failure_does_not_double_the_wait() {
        let command = "read -r l; sleep 6; echo bad >&2; exit 3";
        let start = Instant::now();
        let found = told(command, Path::new(""), r#"{"prompt": "hi"}"#, 2, 9);
        let took = start.elapsed();
        assert_eq!(found.len(), 1, "{found:?}");
        // The second wait was once the 7 seconds that the first took and one.
        assert!(took < Duration::from_secs(12), "{took:?}");
    }

    /// What went wrong is not always what the command wrote last.
    #[test]
    #[cfg(unix)]
    fn gives_the_reason_of_a_failure_and_the_end_of_stderr() {
        let long = "x".repeat(1000);
        let command = format!("echo 'all good {long}' >&2; read -r l; echo '{{\"rewards\":[1]}}'");
        let found = told(&command, Path::new(""), r#"{"prompt": "hi"}"#, 2, 120);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].contains("gave 1 rewards for 2 replies"),
            "{found:?}"
        );
        assert!(found[0].contains("all good xxx"), "{found:?}");
        assert!(found[0].len() < 1000, "{found:?}");
    }

    #[test]
    #[cfg(unix)]
    fn a_command_that_never_reads_is_not_blamed_on_a_reply() {
        let command = "echo \"No module named 'x'\" >&2; exit 1";
        let found = told(command, Path::new(""), r#"{"prompt": "hi"}"#, 2, 120);
        assert_eq!(found.len(), 1, "{found:?}");
        let says = " stderr: No module named 'x'. Run it by itself";
        assert!(found[0].contains(says), "{found:?}");
    }

    #[test]
    #[cfg(unix)]
    fn says_when_nothing_is_checked() {
        let start = Instant::now();
        let found = told("sleep 60", Path::new(""), r#"{"prompt": "hi"}"#, 2, 1);
        let says = "the reward is not checked: its command gave no scores within 1 s";
        assert_eq!(found, [says]);
        assert!(start.elapsed() < Duration::from_secs(30));
    }

    /// The program that takes too long ends by itself a little after the check,
    /// so that none is left behind where the reward runs it in a session of its
    /// own.
    #[test]
    #[cfg(unix)]
    fn the_slow_program_ends_by_itself() {
        if !python() {
            return;
        }
        let log = std::env::temp_dir().join(format!("frugl-probe-slow-{}", std::process::id()));
        let command = logged(&log, "python3 rewards.py reward_model");
        let dir = &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
        told(&command, dir, r#"{"prompt": "hi", "tests": "x"}"#, 2, 120);
        let sent = std::fs::read_to_string(&log).unwrap();
        std::fs::remove_file(&log).unwrap();
        let slept: Vec<&str> = (sent.split("time.sleep(").skip(1))
            .map(|s| s.split(')').next().unwrap())
            .collect();
        assert_eq!(slept, ["0.000", "123.0"], "{sent}");
        assert!(!sent.contains("while "), "{sent}");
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
            let group = replies.map(|r| match r {
                0 => String::new(),
                r => format!("reply {r}"),
            });
            watch.group(&data, *q, &group.each_ref().map(String::as_str), rewards)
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
        // The same where the model writes nothing else any more, with and
        // without a bonus for the format.
        for wrong in [0.0, 0.3] {
            let all = [0, 1, 0, 1, 0, 1, 0, 1].map(|q| (q, [7; 4], [[1.0, wrong][q]; 4]));
            assert_eq!(run(sums, all), [""; 0]);
        }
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

    /// Four right replies in a row are no fault where the lines hold an
    /// answer that frugl does not know.
    #[test]
    #[cfg(unix)]
    fn the_same_right_reply_is_no_fault() {
        if !python() {
            return;
        }
        let dir = &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
        let mut python = std::process::Command::new("python3");
        let out = (python
            .args(["rewards.py", "yes_no", "data"])
            .current_dir(dir))
        .output();
        let lines = String::from_utf8(out.unwrap().stdout).unwrap();
        let data = prompts(&lines);
        let limit = Duration::from_secs(120);
        let mut reward = Reward::start("python3 rewards.py yes_no", dir, limit).unwrap();
        let mut groups = Vec::new();
        for i in 0..8 {
            let replies = [if i < 4 { 1 } else { 2 }, 2, 1, 2].map(|r: u32| r);
            let texts = replies.map(|r| ["", "no", "yes"][r as usize]);
            let q = i % 4;
            let scores = reward.score(&data.prompts[q].task, &texts).unwrap().rewards;
            groups.push((q, replies, [0, 1, 2, 3].map(|i| scores[i])));
        }
        assert_eq!(watched(Watch::default(), &lines, &groups), [""; 0]);
    }

    /// The right answers are compared without their case.
    #[test]
    fn a_wrong_reply_wins_only_where_the_answers_differ() {
        let start = [(0, [1, 2, 3, 4], [1.0, 0.0, 0.0, 0.0]); GROUPS];
        let late = [0, 1, 0, 1].map(|q| (q, [7, 7, 7, 5], [1.0, 1.0, 1.0, 0.0]));
        let run = |rest: [&str; 2]| {
            let line = |i: usize| format!("{{\"prompt\": \"p{i}\"{}}}\n", rest[i]);
            let lines = line(0) + &line(1);
            watched(Watch::default(), &lines, &[start, late].concat()).len()
        };
        assert_eq!(run([", \"answer\": \"Yes\"", ", \"answer\": \"yes\""]), 0);
        assert_eq!(run([", \"gold\": \"a\"", ", \"gold\": \"b\""]), 0);
        assert_eq!(run([", \"answer\": \"no\"", ", \"answer\": \"yes\""]), 1);
        assert_eq!(run(["", ""]), 1);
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
