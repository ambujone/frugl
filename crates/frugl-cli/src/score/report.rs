//! What `frugl score` says of the answers: the counts next to what they
//! have to beat, where the model is wrong and a verdict in plain words.

use crate::first_lines;
use crate::right::{
    are_labels, come_again, fields, is_calls, is_short, meaning, most_common, same_answer, value,
};
use frugl_train::json::{Json, quote};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Fewer questions than this give a rough score.
const FEW: usize = 30;

/// The most words of an answer that is no sentence.
const WORDS: usize = 5;

/// How likely a lead may be by luck to count: that of 5 answers in a row,
/// each won by the toss of a coin, is less.
const LUCK: f64 = 0.05;

/// How many mix-ups and sentences the report shows, and how many questions
/// that were not asked.
const SHOWN: usize = 5;
const NOT_ASKED: usize = 20;

/// The fewest questions of a label that show whether the model knows it. If
/// it is right on 9 of 10 others, 5 wrong ones in a row are no luck.
const JUDGED: usize = 5;

/// How likely it may be by luck that a label or the empty fields do so badly.
const BAD_LUCK: f64 = 0.01;

/// What the report has in place of the answer to a question that was not asked.
pub const UNASKED: &str = "(not asked)";

/// The most characters of an answer in the report.
const WIDTH: usize = 60;

/// The number of questions with their answers before and after the training.
/// They are the first ones and not the best ones.
const BEFORE_AND_AFTER: usize = 3;

/// A question and its answers.
pub struct Row {
    /// The line of the file it is on, from 1.
    pub line: usize,
    pub question: String,
    pub right: String,
    /// Whether the right answer is a tool call.
    pub calls: bool,
    /// The answers of the model and of the model before training. `None` if
    /// it was not asked.
    pub given: Option<String>,
    pub untrained: Option<String>,
    /// The answer that counting words gives it and how far that is ahead of the
    /// next one, if the answers are a few that come again.
    pub words: Option<(String, f64)>,
    /// The answer of the last version, if it was asked and did not learn it.
    pub last: Option<String>,
    /// How sure the model is of its answer, from 0 to 1, if it was asked for
    /// that.
    pub sure: Option<f64>,
    /// The answer of the other tool of `--other`.
    pub other: Option<String>,
    /// Whether the training file has the same question.
    pub in_training: bool,
    /// Whether the training file has nearly the same question or the same.
    pub near: bool,
}

impl Row {
    pub fn is_right(&self, answer: &Option<String>) -> bool {
        (answer.as_ref()).is_some_and(|a| same_answer(a, &self.right, self.calls))
    }

    /// The line of `-o`.
    pub fn json(&self) -> String {
        let text = |a: &Option<String>| a.as_ref().map_or("null".into(), |a| quote(a));
        let ok = |a: &Option<String>| match a {
            Some(_) => self.is_right(a).to_string(),
            None => "null".into(),
        };
        let sure = self
            .sure
            .map_or(String::new(), |s| format!(r#","sure":{s}"#));
        let other = match self.other {
            Some(_) => format!(
                r#","other":{},"other_correct":{}"#,
                text(&self.other),
                ok(&self.other)
            ),
            None => String::new(),
        };
        let last = (self.last.as_ref()).map_or(String::new(), |a| {
            let ok = self.is_right(&self.last);
            format!(r#","last":{},"last_correct":{ok}"#, quote(a))
        });
        format!(
            r#"{{"line":{},"question":{},"right":{},"given":{},"correct":{}{sure}{last},"untrained":{},"untrained_correct":{},"in_training":{}{other}}}"#,
            self.line,
            quote(&self.question),
            quote(&self.right),
            text(&self.given),
            self.is_right(&self.given),
            text(&self.untrained),
            ok(&self.untrained),
            self.in_training
        )
    }
}

/// `x` as JSON, which has no infinity.
pub fn number(x: f64) -> String {
    x.clamp(f64::MIN, f64::MAX).to_string()
}

pub struct Report<'a> {
    pub rows: &'a [Row],
    /// The answers of the training file.
    pub train: &'a [&'a str],
    /// The names of the two files.
    pub test_file: String,
    pub train_file: String,
    /// The questions are the lines that the model trained on, as the
    /// program keeps none back.
    pub own: bool,
    /// Whether the questions were compared with those of the training file.
    pub compared: bool,
    /// Whether the model before training was asked.
    pub untrained: bool,
    /// The file with the answers of another tool.
    pub other: Option<String>,
    /// The lines of the questions that were not asked and why.
    pub skipped: &'a [(usize, String)],
    /// What to do about those that are too long.
    pub longer: Option<String>,
    /// What to try when the model has not learned the job.
    pub tips: Vec<String>,
}

/// Whether the right answers are labels, by those of the training file too.
pub fn labels(train: &[&str], rights: &[&str]) -> bool {
    !rights.iter().any(|r| is_calls(r))
        && !rights.iter().all(|r| fields(r).is_some())
        && are_labels(&[train, rights].concat())
}

/// Whether the right answers are a few that come again, short or not. Then
/// counting words can pick one of them.
pub fn few(train: &[&str], rights: &[&str]) -> bool {
    !rights.iter().any(|r| is_calls(r))
        && !rights.iter().all(|r| fields(r).is_some())
        && come_again(&[train, rights].concat())
}

/// The name of the model before training.
const UNTRAINED: &str = "before training";

/// Something that the model has to beat.
pub struct Rival {
    pub name: String,
    /// Whether it is right on each row.
    pub right: Vec<bool>,
}

pub fn count(right: &[bool]) -> usize {
    right.iter().filter(|&&r| r).count()
}

/// How many more answers `model` has right than `rival`, and how many it
/// takes to rule out luck. Only the questions where one is right and the
/// other is wrong tell them apart. If both were as good, each of those
/// would go to either by the toss of a coin. So this is the sign test.
pub fn lead(model: &[bool], rival: &[bool]) -> (isize, isize) {
    let only = |a: &[bool], b: &[bool]| a.iter().zip(b).filter(|(a, b)| **a && !**b).count();
    let (won, lost) = (only(model, rival), only(rival, model));
    let n = won + lost;
    // The chance of exactly k heads in n tosses, from n heads down.
    let (mut chance, mut sum) = (-(n as f64) * std::f64::consts::LN_2, 0.0);
    let mut need = n as isize + 1;
    for k in (0..=n).rev() {
        sum += chance.exp();
        if sum >= LUCK {
            break;
        }
        need = k as isize;
        chance += (k as f64 / (n - k + 1) as f64).ln();
    }
    // With fewer than 5 such questions no lead is enough, and 5 all won are.
    let need = match need > n as isize {
        true => 5,
        false => 2 * need - n as isize,
    };
    (won as isize - lost as isize, need)
}

/// The chance of `right` or fewer of `n` right answers if each is right with
/// the chance `share`, which is not 0 or 1.
pub fn chance(right: usize, n: usize, share: f64) -> f64 {
    let mut one = n as f64 * (1.0 - share).ln();
    let mut sum = 0.0;
    for k in 0..=right {
        sum += one.exp();
        one += ((n - k) as f64 / (k + 1) as f64).ln() + (share / (1.0 - share)).ln();
    }
    sum
}

/// Whether a field has nothing in it.
fn is_empty(v: Option<&Json>) -> bool {
    match v {
        None | Some(Json::Null) => true,
        Some(Json::Str(s)) => s.trim().is_empty(),
        _ => false,
    }
}

/// An answer on one line and not longer than [`WIDTH`].
fn brief(answer: &str) -> String {
    shorter(answer, WIDTH)
}

/// `answer` on one line with at most `width` characters.
fn shorter(answer: &str, width: usize) -> String {
    let line = answer.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.is_empty() {
        return "(nothing)".into();
    }
    match line.char_indices().nth(width) {
        Some((end, _)) => format!("{}...", &line[..end]),
        None => line,
    }
}

/// An answer in a sentence. JSON has quotes of its own.
fn quoted(answer: &str) -> String {
    match fields(answer) {
        Some(_) => brief(answer),
        None => format!("\"{}\"", brief(answer)),
    }
}

fn is_sentence(answer: &str) -> bool {
    !is_short(answer) || answer.split_whitespace().count() > WORDS
}

/// What to do about a file that lost too much.
const LARGER: &str = "`--gguf --modelfile FILE` in place of `--ollama` writes a file that is about \
                      3 times as large and rounds less";

/// The score of the exported file `gguf` next to that of the model it was
/// made of, by their answers `ours` and `theirs` to the questions of `file`
/// with the answers `rights`.
pub fn exported(rights: &[&str], [ours, theirs]: [&[String]; 2], file: &str, gguf: &str) -> String {
    let n = rights.len();
    let sentences = rights
        .iter()
        .filter(|r| is_sentence(r) && fields(r).is_none());
    // A label can be a sentence.
    if sentences.count() * 2 > n && !are_labels(rights) {
        let same = ours.iter().zip(theirs).filter(|(a, b)| a == b).count();
        let mut s = format!(
            "{gguf} gives word for word the reply of the trained model to {same} of {n} questions \
             of {file}. The answers there are sentences, so one in other words can be as good"
        );
        if same * 2 < n {
            s += "\nMost are other words, so read some before you use the file. ";
            s += LARGER;
        }
        return s;
    }
    let right = |given: &[String]| -> Vec<bool> {
        let rows = given.iter().zip(rights);
        rows.map(|(a, r)| same_answer(a, r, is_calls(r))).collect()
    };
    let (ours, theirs) = (right(ours), right(theirs));
    let mut s = format!(
        "{gguf} has {} of {n} questions of {file} right, the trained model {}",
        count(&theirs),
        count(&ours)
    );
    let (lead, need) = lead(&ours, &theirs);
    if lead >= need {
        s += "\nThat is worse by more than luck. ";
        s += LARGER;
    }
    s
}

/// The answers of `rows` next to those of the last version in the folder
/// `dir`: which of its mistakes are gone, which are still there and which are
/// new.
pub fn against(rows: &[Row], dir: &str) -> String {
    let mut both: Vec<&Row> = (rows.iter())
        .filter(|r| r.last.is_some() && !r.in_training)
        .collect();
    let learned = rows.len() - both.len();
    // A question that comes again shows nothing more and counts once.
    let mut seen = HashSet::new();
    both.retain(|r| seen.insert(super::same_question(&r.question)));
    let n = both.len();
    let mut s = String::new();
    if learned > 0 {
        s = format!(
            "One of the two versions learned {learned} of the {} test questions, so those say \
             nothing here. `frugl new DATA --last {}` keeps every row on its side.\n",
            rows.len(),
            crate::shell_arg(dir)
        );
    }
    if n == 0 {
        return s;
    }
    let now: Vec<bool> = both.iter().map(|r| r.is_right(&r.given)).collect();
    let before: Vec<bool> = both.iter().map(|r| r.is_right(&r.last)).collect();
    let which = |was: bool, is: bool| -> Vec<&Row> {
        let all = both.iter().zip(before.iter().zip(&now));
        (all.filter(|(_, (b, a))| (**b, **a) == (was, is)))
            .map(|(r, _)| *r)
            .collect()
    };
    let (fixed, new, still) = (which(false, true), which(true, false), which(false, false));
    s += &format!(
        "Next to the last version in {dir}: {} of {n} right now and {} before\n\
         Old mistakes: {} fixed and {} still there. New mistakes: {}.\n",
        count(&now),
        count(&before),
        fixed.len(),
        still.len(),
        new.len()
    );
    for (what, some) in [("new", new), ("still there", still)] {
        for r in some.iter().take(SHOWN) {
            let given = r.given.as_deref().map_or(UNASKED.into(), brief);
            s += &format!(
                "  {what}: {}\n    right: {}, before: {}, now: {given}\n",
                brief(&r.question),
                brief(&r.right),
                brief(r.last.as_deref().unwrap_or_default())
            );
        }
        if some.len() > SHOWN {
            s += &format!("  and {} more. -o FILE writes all\n", some.len() - SHOWN);
        }
    }
    let ((lead_now, need), (lead_before, least)) = (lead(&now, &before), lead(&before, &now));
    s += &match lead_now {
        1.. if lead_now >= need => {
            format!("The new version has {lead_now} more right. That is more than luck.\n")
        }
        1.. => format!(
            "The new version has {lead_now} more right. That can be luck: on these questions it \
             takes a lead of {need} or more.\n"
        ),
        _ if lead_before >= least => format!(
            "The new version has {lead_before} fewer right. That is more than luck, so keep {dir}.\n"
        ),
        _ => format!("The new version is no better on these questions, so keep {dir}.\n"),
    };
    s
}

impl Report<'_> {
    /// What the model has to beat on `rows`: always giving the most common
    /// answer of the training file, if one comes again, and the model
    /// before training.
    pub fn rivals(&self, rows: &[&Row]) -> Vec<Rival> {
        let mut rivals = Vec::new();
        let calls = rows.iter().any(|r| r.calls) || self.train.iter().any(|a| is_calls(a));
        if !calls && let Some((common, 2..)) = most_common(self.train, meaning) {
            let same = meaning(common);
            rivals.push(Rival {
                name: format!("always {}", quoted(common)),
                right: rows.iter().map(|r| meaning(&r.right) == same).collect(),
            });
        }
        if self.untrained {
            rivals.push(Rival {
                name: UNTRAINED.into(),
                right: rows.iter().map(|r| r.is_right(&r.untrained)).collect(),
            });
        }
        rivals
    }

    /// Whether most of the right answers of `rows` are sentences, which can be
    /// right in other words too. A few fixed answers are right or wrong,
    /// however long they are.
    pub fn sentences(&self, rows: &[&Row]) -> bool {
        let rights: Vec<&str> = rows.iter().map(|r| r.right.as_str()).collect();
        let sentences = rights.iter().filter(|r| is_sentence(r)).count();
        !rights.iter().all(|r| fields(r).is_some())
            && !few(self.train, &rights)
            && sentences * 2 > rights.len()
    }

    pub fn text(&self) -> String {
        let mut s = String::new();
        // Writing to a string cannot fail.
        let _ = self.write(&mut s);
        s
    }

    fn write(&self, s: &mut String) -> std::fmt::Result {
        let all: Vec<&Row> = self.rows.iter().collect();
        let rights: Vec<&str> = all.iter().map(|r| r.right.as_str()).collect();
        let objects = rights.iter().all(|r| fields(r).is_some());
        let labels = labels(self.train, &rights);
        let sentences = self.sentences(&all);

        self.write_skipped(s)?;
        let n = all.len();
        let model: Vec<bool> = all.iter().map(|r| r.is_right(&r.given)).collect();
        writeln!(s, "{} of {n} right", count(&model))?;
        if all.iter().any(|r| r.calls) || self.train.iter().any(|a| is_calls(a)) {
            writeln!(
                s,
                "The most common tool call is no baseline: each question can need another call."
            )?;
        }
        for r in self.rivals(&all) {
            write!(s, "{}: {} of {n}", r.name, count(&r.right))?;
            if r.name == UNTRAINED {
                self.write_before(s, &all, labels, count(&r.right))?;
            }
            writeln!(s)?;
        }
        if let Some(words) = by_words(&all) {
            let (words, model) = (count(&words), count(&model));
            let gain = (model as f64 - words as f64) * 100.0 / n as f64;
            writeln!(
                s,
                "counting words: {words} of {n}, your model: {model} of {n}, {gain:+.1} points"
            )?;
        }

        if let Some(file) = &self.other {
            let right: Vec<bool> = all.iter().map(|r| r.is_right(&r.other)).collect();
            writeln!(s, "{file}: {} of {n}", count(&right))?;
        }
        if self.untrained && !self.own {
            write_before_and_after(s, &all, sentences)?;
        }

        let new: Vec<&Row> = all.iter().copied().filter(|r| !r.in_training).collect();
        if self.own {
            writeln!(
                s,
                "These are the lines it trained on, as {} keeps none back. So the count shows \
                 how much of its file it learned. It says nothing on questions that are not in \
                 the file.",
                self.train_file
            )?;
        } else if new.is_empty() {
            writeln!(
                s,
                "warning: every test question is also in {}, so this is no test. Test with \
                 questions that are not in that file: --test FILE",
                self.train_file
            )?;
        } else if new.len() < n {
            self.write_overlap(s, &new)?;
        }
        if self.compared {
            self.write_near(s, &new)?;
        } else if !self.own {
            writeln!(
                s,
                "Too many questions share most of their words to look for near copies of {}.",
                self.train_file
            )?;
        }
        if objects {
            self.write_fields(s, &all)?;
        }
        if labels {
            write_mixed_up(s, &all)?;
            // More test questions are no help when it was asked what it learned.
            if !self.own {
                self.write_labels(s, &all)?;
            }
        }
        if n < FEW {
            writeln!(
                s,
                "Only {n} question{}, so one answer moves the score by {:.0} in 100. More test \
                 rows give a better idea.",
                if n == 1 { "" } else { "s" },
                100.0 / n as f64
            )?;
        }
        if sentences {
            writeln!(
                s,
                "Most right answers here are sentences. The same answer in other words counts as \
                 wrong, so read what it said before you say how good it is:"
            )?;
            write_answers(s, all.iter().copied())?;
        } else if !labels && count(&model) < n {
            let rule = match objects {
                true => "An answer is right if all its fields are.",
                false => {
                    "An answer is right if it is the same text but for capitals and a period at \
                     its end."
                }
            };
            writeln!(s, "{rule} Wrong ones, and -o FILE writes all:")?;
            write_answers(s, all.iter().copied().filter(|r| !r.is_right(&r.given)))?;
        }
        // The same question again is no more proof. With another right answer it
        // is one more that the model has to miss.
        let mut asked = HashSet::new();
        let (once, again): (Vec<&Row>, Vec<&Row>) = (new.iter())
            .partition(|r| asked.insert((super::same_question(&r.question), meaning(&r.right))));
        if !self.own && !again.is_empty() {
            let right: Vec<bool> = once.iter().map(|r| r.is_right(&r.given)).collect();
            writeln!(
                s,
                "{} test question{} the same as one before (line{} {} of {}). Each counted once: \
                 {} of {} right",
                again.len(),
                if again.len() == 1 { " is" } else { "s are" },
                if again.len() == 1 { "" } else { "s" },
                first_lines(&again.iter().map(|r| r.line).collect::<Vec<_>>()),
                self.test_file,
                count(&right),
                once.len()
            )?;
        }
        let rows = if self.own { &all } else { &once };
        if !rows.is_empty() {
            self.write_verdict(s, rows, sentences)?;
        }
        Ok(())
    }

    /// Why the model before training is right so rarely, which looks broken: it
    /// has not learned the answers and often says something that is no label.
    fn write_before(
        &self,
        s: &mut String,
        rows: &[&Row],
        labels: bool,
        right: usize,
    ) -> std::fmt::Result {
        let new = ". It had not learned your answers yet";
        if !labels {
            return if right == 0 {
                write!(s, "{new}.")
            } else {
                Ok(())
            };
        }
        let labels: HashSet<String> = (self.train.iter().copied())
            .chain(rows.iter().map(|r| r.right.as_str()))
            .map(meaning)
            .collect();
        let given = rows.iter().filter_map(|r| r.untrained.as_deref());
        let other: Vec<&str> = given.filter(|a| !labels.contains(&meaning(a))).collect();
        match other[..] {
            [first, ..] if other.len() * 2 > rows.len() => write!(
                s,
                "{new}: {} of the {} are other words, such as {}.",
                other.len(),
                rows.len(),
                quoted(first)
            ),
            _ if right == 0 => write!(s, "{new}."),
            _ => Ok(()),
        }
    }

    fn write_skipped(&self, s: &mut String) -> std::fmt::Result {
        for (line, why) in self.skipped.iter().take(NOT_ASKED) {
            writeln!(
                s,
                "{}:{line}: not asked and counted as wrong: {why}",
                self.test_file
            )?;
        }
        if let Some(more) = self.skipped.len().checked_sub(NOT_ASKED + 1) {
            writeln!(s, "and {} more", more + 1)?;
        }
        if let Some(longer) = &self.longer {
            writeln!(s, "{longer}")?;
        }
        Ok(())
    }

    /// The warning that only the questions `new` are not in the training
    /// file.
    fn write_overlap(&self, s: &mut String, new: &[&Row]) -> std::fmt::Result {
        let seen: Vec<usize> = (self.rows.iter())
            .filter(|r| r.in_training)
            .map(|r| r.line)
            .collect();
        let model: Vec<bool> = new.iter().map(|r| r.is_right(&r.given)).collect();
        write!(
            s,
            "warning: {} of the {} test questions {} also in {} (line{} {} of {}). Without {}: \
             {} of {} right",
            seen.len(),
            self.rows.len(),
            if seen.len() == 1 { "is" } else { "are" },
            self.train_file,
            if seen.len() == 1 { "" } else { "s" },
            first_lines(&seen),
            self.test_file,
            if seen.len() == 1 { "it" } else { "them" },
            count(&model),
            new.len()
        )?;
        for r in self.rivals(new) {
            write!(s, ", {}: {}", r.name, count(&r.right))?;
        }
        if let Some(words) = by_words(new) {
            write!(s, ", counting words: {}", count(&words))?;
        }
        writeln!(s)
    }

    /// The score without the questions of `new` that are nearly the same as
    /// one of the training file.
    fn write_near(&self, s: &mut String, new: &[&Row]) -> std::fmt::Result {
        let (near, rest): (Vec<&Row>, Vec<&Row>) = new.iter().partition(|r| r.near);
        if near.is_empty() {
            return Ok(());
        }
        let at: Vec<usize> = near.iter().map(|r| r.line).collect();
        write!(
            s,
            "{} test question{} nearly the same as one in {} (line{} {} of {}). ",
            at.len(),
            if at.len() == 1 { " is" } else { "s are" },
            self.train_file,
            if at.len() == 1 { "" } else { "s" },
            first_lines(&at),
            self.test_file
        )?;
        if rest.is_empty() {
            return writeln!(s, "So the score says little on new ones.");
        }
        let right: Vec<bool> = rest.iter().map(|r| r.is_right(&r.given)).collect();
        writeln!(
            s,
            "On the {} new one{} it has {} right.",
            rest.len(),
            if rest.len() == 1 { "" } else { "s" },
            count(&right)
        )
    }

    /// The labels that the model is much worse on, which one count for all
    /// hides, and those with too few questions to tell.
    fn write_labels(&self, s: &mut String, rows: &[&Row]) -> std::fmt::Result {
        // One that was not asked says nothing on what the model knows.
        let rows: Vec<&Row> = (rows.iter().copied())
            .filter(|r| r.given.is_some())
            .collect();
        // The name of each label, how many answers are right and of how many.
        let mut all: Vec<(&str, usize, usize)> = Vec::new();
        let mut at: HashMap<String, usize> = HashMap::new();
        let mut label = |answer| {
            *at.entry(meaning(answer)).or_insert_with(|| {
                all.push((answer, 0, 0));
                all.len() - 1
            })
        };
        let asked: Vec<usize> = rows.iter().map(|r| label(&r.right)).collect();
        self.train.iter().for_each(|a| {
            label(a);
        });
        for (r, i) in rows.iter().zip(asked) {
            all[i].1 += usize::from(r.is_right(&r.given));
            all[i].2 += 1;
        }
        // Results of sums can repeat as labels do, and nobody asks for more of one.
        let short = all.iter().filter(|l| l.2 < JUDGED).count();
        if short * 2 > all.len() && all.iter().all(|l| is_number(l.0)) {
            return Ok(());
        }
        let (n, right) = (rows.len(), all.iter().map(|l| l.1).sum::<usize>());
        let weak: Vec<String> = (all.iter())
            .filter(|l| l.2 < n && l.1 * 2 < l.2)
            .filter(|l| {
                let others = (right - l.1) as f64 / (n - l.2) as f64;
                let others = others.clamp(0.01, 0.99);
                chance(l.1, l.2, others) * (all.len() as f64) < BAD_LUCK
            })
            .map(|l| format!("{} ({} of {} right)", quoted(l.0), l.1, l.2))
            .collect();
        if !weak.is_empty() {
            writeln!(s, "It is much worse on {}.", some(&weak))?;
        }
        all.retain(|l| l.2 < JUDGED);
        all.sort_by_key(|l| l.2);
        if !all.is_empty() {
            let few: Vec<String> = (all.iter())
                .map(|l| format!("{} has {}", quoted(l.0), l.2))
                .collect();
            writeln!(
                s,
                "The test has too few rows of {} label{} to say how well the model knows {}: {}. \
                 Add rows with {} to your file and train again, so that the test gets {JUDGED} or \
                 more of each.",
                all.len(),
                if all.len() == 1 { "" } else { "s" },
                if all.len() == 1 { "it" } else { "them" },
                some(&few),
                if all.len() == 1 { "it" } else { "them" },
            )?;
        }
        Ok(())
    }

    /// The right answers of each field of JSON objects, as a whole object is
    /// wrong when one field is.
    fn write_fields(&self, s: &mut String, rows: &[&Row]) -> std::fmt::Result {
        let parse = |a: &str| fields(a).unwrap_or_default();
        let get = |o: &[(String, Json)], name: &str| field(o, name).map(|v| (value(v), v.tojson()));
        let train: Vec<_> = self.train.iter().map(|a| parse(a)).collect();
        let right: Vec<_> = rows.iter().map(|r| parse(&r.right)).collect();
        let given: Vec<_> = (rows.iter())
            .map(|r| r.given.as_deref().and_then(fields))
            .collect();
        writeln!(s, "Each field on its own:")?;
        for name in names(&right) {
            let (mut n, mut good) = (0, 0);
            let mut wanted = Vec::new();
            for (right, given) in right.iter().zip(&given) {
                let Some((want, _)) = get(right, name) else {
                    continue;
                };
                n += 1;
                let got = given.as_ref().and_then(|g| get(g, name));
                good += usize::from(got.is_some_and(|g| g.0 == want));
                wanted.push(want);
            }
            write!(s, "  {name}: {good} of {n} right")?;
            let values: Vec<(String, String)> = train.iter().filter_map(|t| get(t, name)).collect();
            let mut times: HashMap<&str, usize> = HashMap::new();
            for (v, _) in &values {
                *times.entry(v).or_default() += 1;
            }
            let most = times.values().copied().max().unwrap_or(0);
            if most > 1
                && let Some((common, text)) = values.iter().find(|v| times[v.0.as_str()] == most)
            {
                let always = wanted.iter().filter(|w| *w == common).count();
                write!(s, ", always {}: {always}", brief(text))?;
            }
            writeln!(s)?;
        }
        let bad = given.iter().filter(|g| g.is_none()).count();
        if bad > 0 {
            writeln!(s, "{bad} of {} answers are not a JSON object", rows.len())?;
        }
        write_empty(s, &right, &given)
    }

    fn write_verdict(&self, s: &mut String, rows: &[&Row], sentences: bool) -> std::fmt::Result {
        let model: Vec<bool> = rows.iter().map(|r| r.is_right(&r.given)).collect();
        let (right, n) = (count(&model), rows.len());
        let rivals = self.rivals(rows);
        let leads: Vec<(&str, isize, isize)> = (rivals.iter())
            .map(|r| {
                let (lead, need) = lead(&model, &r.right);
                (r.name.as_str(), lead, need)
            })
            .collect();
        let than = |name: &str| match name {
            UNTRAINED => "than the model before training".to_string(),
            always => format!("than always answering {}", &always["always ".len()..]),
        };
        if self.own && right == n {
            return writeln!(s, "It learned every line of its file.");
        }
        // A plain method that does no better than one answer knows nothing.
        let beats_one_answer = |words: &[bool]| {
            (rivals.iter().filter(|r| r.name.starts_with("always "))).all(|r| {
                let (lead, need) = lead(words, &r.right);
                lead >= need
            })
        };
        let write_words = |s: &mut String| {
            let Some(w) = by_words(rows).filter(|w| beats_one_answer(w)) else {
                return Ok(());
            };
            match lead(&model, &w) {
                (more, need) if right == n && more < need => writeln!(
                    s,
                    "All {n} are right. Counting words, a plain method without a model, gets {} of \
                     them, so these questions are easy. Harder ones show what the model adds.",
                    count(&w)
                ),
                (more, _) if more <= 0 => writeln!(
                    s,
                    "Counting words, a plain method without a model, does as well on these \
                     questions. This job may not need a model."
                ),
                (more, need) if more < need => writeln!(
                    s,
                    "Only {more} more right than counting words, a plain method without a model. \
                     That can be luck: on these questions it takes a lead of {need} or more. This \
                     job may not need a model."
                ),
                _ => Ok(()),
            }
        };
        let learned = right > 0 && leads.iter().all(|l| l.1 >= l.2);
        if learned {
            let by: Vec<String> = (leads.iter())
                .map(|l| format!("{} more right {}", l.1, than(l.0)))
                .collect();
            match by.is_empty() {
                true => writeln!(
                    s,
                    "There is nothing to compare this count with, so it does not show what the \
                     training did. Leave out --no-untrained."
                )?,
                false => writeln!(s, "It learned: {}.", by.join(" and "))?,
            }
            if right < n {
                writeln!(s, "It is still wrong on {} of {n}.", n - right)?;
            }
            if !self.own {
                let (low, high) = super::page::range(right, n);
                writeln!(
                    s,
                    "Of new ones like these expect {low}% to {high}% to be right."
                )?;
            }
            // What is right on most questions may need no more training.
            if !self.own && right * 2 >= n {
                return write_words(s);
            }
        } else if sentences {
            // The count says too little for a verdict.
            return Ok(());
        } else if right == 0 {
            let of = match n < self.rows.len() {
                true => "On the questions that are not in the training file no",
                false => "No",
            };
            writeln!(s, "{of} answer is right. It has not learned the job yet.")?;
        } else if let Some(l) = leads.iter().find(|l| l.1 <= 0) {
            writeln!(
                s,
                "It is no better {}. It has not learned the job yet.",
                than(l.0)
            )?;
        } else if let Some(l) = leads.iter().find(|l| l.1 < l.2) {
            writeln!(
                s,
                "Only {} more right {}. That can be luck: on these questions it takes a lead of \
                 {} or more. Do not say yet that it works.",
                l.1,
                than(l.0),
                l.2
            )?;
        }
        write_words(s)?;
        writeln!(s, "To make it better try one of these and score it again:")?;
        for tip in &self.tips {
            writeln!(s, "- {tip}")?;
        }
        Ok(())
    }
}

/// The first of `items` in a sentence.
fn some(items: &[String]) -> String {
    let mut shown: Vec<&str> = items.iter().take(SHOWN).map(String::as_str).collect();
    let more = format!("{} more", items.len().saturating_sub(SHOWN));
    if items.len() > SHOWN {
        shown.push(&more);
    }
    crate::list(&shown)
}

/// Whether an answer is a number, with a unit or without.
fn is_number(answer: &str) -> bool {
    let digits = answer.trim().trim_start_matches(['-', '+', '$', '€', '£']);
    digits.starts_with(|c: char| c.is_ascii_digit())
}

fn field<'a>(object: &'a [(String, Json)], name: &str) -> Option<&'a Json> {
    (object.iter().find(|(k, _)| k == name)).map(|(_, v)| v)
}

/// The names of the fields of `objects`, each once.
pub fn names(objects: &[Vec<(String, Json)>]) -> Vec<&str> {
    let mut names: Vec<&str> = Vec::new();
    for (name, _) in objects.iter().flatten() {
        if !names.contains(&name.as_str()) {
            names.push(name);
        }
    }
    names
}

/// How often the model leaves a field empty that is empty in the file or that
/// the file leaves out. A count of right answers hides when it never does.
fn write_empty(
    s: &mut String,
    right: &[Vec<(String, Json)>],
    given: &[Option<Vec<(String, Json)>>],
) -> std::fmt::Result {
    // How many are right and of how many: the empty fields and the others.
    let (mut empty, mut filled) = ((0, 0), (0, 0));
    // The answers with a field that should be empty and is not.
    let mut wrong = 0;
    let names = names(right);
    for (right, given) in right.iter().zip(given) {
        let Some(given) = given else {
            continue;
        };
        let before = empty.1 - empty.0;
        for name in &names {
            let (want, got) = (field(right, name), field(given, name));
            let (of, good) = match is_empty(want) {
                true => (&mut empty, is_empty(got)),
                false => (&mut filled, got.map(value) == want.map(value)),
            };
            of.0 += usize::from(good);
            of.1 += 1;
        }
        wrong += usize::from(empty.1 - empty.0 > before);
    }
    if empty.1 == 0 {
        return Ok(());
    }
    write!(
        s,
        "Fields with no value: {} of {} left empty",
        empty.0, empty.1
    )?;
    if filled.1 > 0 {
        write!(s, ". With a value: {} of {} right", filled.0, filled.1)?;
        let share = (0.8 * filled.0 as f64 / filled.1 as f64).max(0.01);
        // The fields of one answer are often wrong together.
        if wrong >= JUDGED && chance(empty.0, empty.1, share) < BAD_LUCK {
            write!(s, ". It fills in fields that should be empty")?;
        }
    }
    writeln!(s)
}

/// Whether counting words is right on each of `rows`, if it was tried.
pub fn by_words(rows: &[&Row]) -> Option<Vec<bool>> {
    (rows.iter())
        .map(|r| r.words.as_ref().map(|w| w.0 == meaning(&r.right)))
        .collect()
}

/// The fields of the JSON objects `right` and `given` that are not the same,
/// as `Day: "today"`. None if there are none, if one is no object or if one has
/// another field.
fn other_fields(right: &str, given: &str) -> Option<(String, String)> {
    let (right, given) = (fields(right)?, fields(given)?);
    if right.len() != given.len() {
        return None;
    }
    let (mut want, mut got) = (Vec::new(), Vec::new());
    for (name, v) in &right {
        let g = field(&given, name)?;
        if value(v) != value(g) {
            want.push(format!("{name}: {}", brief(&v.tojson())));
            got.push(format!("{name}: {}", brief(&g.tojson())));
        }
    }
    (!want.is_empty()).then(|| (want.join(", "), got.join(", ")))
}

/// The answers to the first questions before and after the training.
fn write_before_and_after(s: &mut String, rows: &[&Row], sentences: bool) -> std::fmt::Result {
    let quoted = |text: &str| match fields(text) {
        Some(_) => shorter(text, 3 * WIDTH),
        None => format!("\"{}\"", shorter(text, 3 * WIDTH)),
    };
    let shown: Vec<_> = (rows.iter())
        .filter_map(|r| Some((r, r.untrained.as_deref()?, r.given.as_deref()?)))
        .take(BEFORE_AND_AFTER)
        .collect();
    if shown.is_empty() {
        return Ok(());
    }
    writeln!(
        s,
        "The first {} of them, before and after the training:",
        shown.len()
    )?;
    for (r, before, after) in shown {
        let ok = match r.is_right(&r.given) {
            true => "right".to_string(),
            // The same answer in other words can be right.
            false if sentences => format!("your file says {}", quoted(&r.right)),
            false => format!("wrong, it is {}", quoted(&r.right)),
        };
        writeln!(
            s,
            "  {}\n    before: {}\n    after: {}, {ok}",
            quoted(&r.question),
            quoted(before),
            quoted(after)
        )?;
    }
    Ok(())
}

/// The first of `rows` with their questions and both answers.
fn write_answers<'a>(s: &mut String, rows: impl Iterator<Item = &'a Row>) -> std::fmt::Result {
    for r in rows.take(SHOWN) {
        writeln!(s, "  question: {}", brief(&r.question))?;
        let given = r.given.as_deref();
        let other = given.and_then(|g| other_fields(&r.right, g));
        let (right, given) = match other {
            Some(other) => other,
            None => (brief(&r.right), given.map_or(UNASKED.into(), brief)),
        };
        writeln!(s, "  right:    {right}")?;
        writeln!(s, "  given:    {given}")?;
    }
    Ok(())
}

/// The labels that the model gives for others most often.
fn write_mixed_up(s: &mut String, rows: &[&Row]) -> std::fmt::Result {
    let mut mixed: Vec<(String, String, usize)> = Vec::new();
    for r in rows {
        let Some(given) = r.given.as_ref().filter(|_| !r.is_right(&r.given)) else {
            continue;
        };
        let same = |m: &(String, String, usize)| {
            same_answer(&m.0, &r.right, r.calls) && same_answer(&m.1, given, r.calls)
        };
        match mixed.iter_mut().find(|m| same(m)) {
            Some(m) => m.2 += 1,
            None => mixed.push((r.right.clone(), given.clone(), 1)),
        }
    }
    if mixed.is_empty() {
        return Ok(());
    }
    mixed.sort_by_key(|m| std::cmp::Reverse(m.2));
    writeln!(
        s,
        "Most frequent mistakes, as right answer -> given answer:"
    )?;
    for (right, given, times) in mixed.iter().take(SHOWN) {
        writeln!(s, "  {} -> {}: {times}", brief(right), brief(given))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_what_an_exported_file_lost() {
        let list = |right: usize| -> Vec<String> {
            (0..20)
                .map(|i| if i < right { "Spam." } else { "ham" }.into())
                .collect()
        };
        let of = |ours, theirs| exported(&["spam"; 20], [&list(ours), &list(theirs)], "v", "g");
        let same = "g has 18 of 20 questions of v right, the trained model 19";
        assert_eq!(of(19, 18), same);
        let worse = of(19, 5);
        assert!(worse.starts_with("g has 5 of 20 questions of v right, the trained model 19\n"));
        assert!(
            worse.contains("more than luck") && worse.ends_with(LARGER),
            "{worse}"
        );
        let label = "i want to change my address";
        let given = vec![label.to_string(); 20];
        let text = exported(&[label; 20], [&given, &given], "v", "g");
        assert_eq!(
            text,
            "g has 20 of 20 questions of v right, the trained model 20"
        );
        // Better by as much is no reason to warn.
        assert_eq!(of(5, 19).lines().count(), 1);
    }

    /// `now` and `before` have a letter for each question: `y` for a right
    /// answer, `n` for a wrong one and `-` for a question that was learned.
    fn versions(now: &str, before: &str) -> String {
        let rows: Vec<Row> = (now.chars().zip(before.chars()).enumerate())
            .map(|(i, (now, before))| {
                let answer = |c| if c == 'y' { "a" } else { "b" };
                let mut r = row(i + 1, "a", answer(now), "");
                r.last = (before != '-').then(|| answer(before).to_string());
                r
            })
            .collect();
        against(&rows, "old")
    }

    #[test]
    fn says_which_mistakes_are_gone_and_which_are_new() {
        let s = versions("yyyyyyynn", "nnnnnnyyn");
        assert_eq!(
            s,
            "Next to the last version in old: 7 of 9 right now and 2 before\n\
             Old mistakes: 6 fixed and 1 still there. New mistakes: 1.\n  \
             new: q8\n    right: a, before: a, now: b\n  \
             still there: q9\n    right: a, before: b, now: b\n\
             The new version has 5 more right. That can be luck: on these questions it takes a \
             lead of 7 or more.\n"
        );
        assert!(versions("yyyyy", "nnnnn").ends_with("5 more right. That is more than luck.\n"));
        let worse = versions("nnnnnn", "yyyyyy");
        assert!(worse.contains("and 1 more. -o FILE writes all"), "{worse}");
        assert!(worse.ends_with("6 fewer right. That is more than luck, so keep old.\n"));
        assert!(versions("yn", "ny").ends_with("no better on these questions, so keep old.\n"));
        let learned = versions("yy", "-n");
        assert!(learned.starts_with("One of the two versions learned 1 of the 2 "));
        assert!(learned.contains(" 1 of 1 right now and 0 before\n"));
        assert!(!versions("yy", "--").contains("Next to"));
        let mut again: Vec<Row> = (1..=5).map(|i| row(i, "a", "a", "")).collect();
        for r in &mut again {
            (r.question, r.last) = ("the same".into(), Some("b".into()));
        }
        assert!(against(&again, "old").contains(" 1 of 1 right now and 0 before\n"));
    }

    #[test]
    fn compares_the_words_of_sentences() {
        let right = ["Arr, sail to the port in the south, matey."; 4];
        let ours: Vec<String> = (0..4)
            .map(|i| format!("Arr, sail to island number {i}."))
            .collect();
        let mut theirs = ours.clone();
        theirs[0] = "No.".into();
        let text = exported(&right, [&ours, &theirs], "v", "g");
        assert!(
            text.starts_with("g gives word for word the reply of the trained model to 3 of 4 ")
        );
        assert!(!text.contains(LARGER), "{text}");
        theirs[1..3].fill("No.".into());
        assert!(exported(&right, [&ours, &theirs], "v", "g").ends_with(LARGER));
    }

    fn row(line: usize, right: &str, given: &str, untrained: &str) -> Row {
        Row {
            line,
            question: format!("q{line}"),
            right: right.into(),
            calls: false,
            given: Some(given.into()),
            untrained: Some(untrained.into()),
            words: None,
            last: None,
            sure: None,
            other: None,
            in_training: false,
            near: false,
        }
    }

    fn report<'a>(rows: &'a [Row], train: &'a [&'a str]) -> Report<'a> {
        Report {
            rows,
            train,
            test_file: "val.jsonl".into(),
            train_file: "train.jsonl".into(),
            own: false,
            compared: true,
            untrained: true,
            other: None,
            skipped: &[],
            longer: None,
            tips: vec!["more rows".into()],
        }
    }

    /// 40 questions, 30 with the answer "a" and 10 with "b". The model gives
    /// `right_b` of the last ones right and says "a" to the others.
    fn sorted(right_b: usize) -> Vec<Row> {
        (1..=40)
            .map(|i| {
                let right = if i <= 30 { "a" } else { "b" };
                row(i, right, if i <= 40 - right_b { "a" } else { "B." }, "what")
            })
            .collect()
    }

    const TRAIN: [&str; 8] = ["a", "a", "a", "b", "a", "a", "b", "a"];

    #[test]
    fn counts_stand_next_to_what_they_have_to_beat() {
        let rows = sorted(9);
        let text = report(&rows, &TRAIN).text();
        assert_eq!(
            text,
            "39 of 40 right\n\
             always \"a\": 30 of 40\n\
             before training: 0 of 40. It had not learned your answers yet: 40 of the 40 are \
             other words, such as \"what\".\n\
             The first 3 of them, before and after the training:\n  \
             \"q1\"\n    before: \"what\"\n    after: \"a\", right\n  \
             \"q2\"\n    before: \"what\"\n    after: \"a\", right\n  \
             \"q3\"\n    before: \"what\"\n    after: \"a\", right\n\
             Most frequent mistakes, as right answer -> given answer:\n  b -> a: 1\n\
             It learned: 9 more right than always answering \"a\" and 39 more right than the \
             model before training.\n\
             It is still wrong on 1 of 40.\n\
             Of new ones like these expect 86% to 100% to be right.\n"
        );
        // One that beats the others and is wrong most of the time is told
        // what to try.
        let rows: Vec<Row> = (1..=40)
            .map(|i| row(i, &format!("n{i}"), &format!("n{}", i.max(31)), ""))
            .collect();
        let text = report(&rows, &["x", "y"]).text();
        assert!(
            text.contains(
                "wrong on 30 of 40.\nOf new ones like these expect 12% to 42% to be right.\nTo make it better"
            ),
            "{text}"
        );
    }

    /// Exports of tickets are full of texts that come again.
    #[test]
    fn a_question_that_comes_again_is_no_more_proof() {
        let mut rows = sorted(10);
        // The 30 with the answer "a" ask 10 things.
        for (i, r) in rows.iter_mut().enumerate().take(30) {
            r.question = format!("Q {}", i % 10);
        }
        let text = report(&rows, &TRAIN).text();
        assert!(text.starts_with("40 of 40 right\n"), "{text}");
        assert!(
            text.contains(
                "20 test questions are the same as one before (lines 11, 12, 13, 14, 15, ... of \
                 val.jsonl). Each counted once: 20 of 20 right\n"
            ),
            "{text}"
        );
        assert!(text.contains("expect 83% to 100% to be right"), "{text}");
        // The same text with another right answer is no proof that the model is right.
        for r in rows.iter_mut().take(10) {
            r.right = "b".into();
        }
        let text = report(&rows, &TRAIN).text();
        assert!(
            text.contains("Each counted once: 20 of 30 right\n"),
            "{text}"
        );
    }

    /// A person who sees "0 right" needs the rule and some of the answers.
    #[test]
    fn wrong_answers_stand_next_to_the_right_ones() {
        let rows: Vec<Row> = (1..=40)
            .map(|i| row(i, &format!("n{i}"), &format!("n{}", i.max(3)), ""))
            .collect();
        let text = report(&rows, &["x", "y"]).text();
        let shown = "-o FILE writes all:\n  question: q1\n  right:    n1\n  given:    n3\n  \
                     question: q2\n  right:    n2\n  given:    n3\nIt learned";
        assert!(text.contains(shown), "{text}");
    }

    /// The replies that a shop gives again and again are right or wrong.
    #[test]
    fn fixed_answers_may_be_sentences() {
        let reply = "Open the settings and choose a new password there.";
        let mut rows: Vec<Row> = (1..=8).map(|i| row(i, reply, reply, "")).collect();
        rows[7].given = Some("Ask us.".into());
        for r in &mut rows {
            r.words = Some((meaning(reply), 1.0));
        }
        let text = report(&rows, &[reply, "Ask us."]).text();
        assert!(
            text.contains("counting words: 8 of 8, your model: 7 of 8"),
            "{text}"
        );
        assert!(text.contains("  given:    Ask us.\n"), "{text}");
        assert!(!text.contains("read what it said"), "{text}");
        assert_eq!(text.matches("  question: ").count(), 1, "{text}");
        let different: Vec<String> = (0..8).map(|i| format!("{reply} {i}")).collect();
        let different: Vec<&str> = different.iter().map(|s| s.as_str()).collect();
        assert!(few(&[], &[reply; 4]) && !few(&[], &different));
    }

    /// Counting words has the first `words` of 40 right and the model 39.
    #[test]
    fn the_gain_over_counting_words_is_in_points() {
        let text = |words: usize| {
            let mut rows = sorted(9);
            for (i, r) in rows.iter_mut().enumerate() {
                let right = if i < words { &r.right } else { "c" };
                r.words = Some((meaning(right), 1.0));
            }
            report(&rows, &TRAIN).text()
        };
        let plain = report(&sorted(9), &TRAIN).text();
        for (words, gain) in [(20, "+47.5"), (39, "+0.0"), (40, "-2.5")] {
            let line =
                format!("counting words: {words} of 40, your model: 39 of 40, {gain} points\n");
            let text = text(words);
            assert!(text.contains(&line), "{text}");
            // The verdict says when a model gains nothing. Nothing else is new.
            let as_well = "Counting words, a plain method without a model, does as well on these \
                           questions. This job may not need a model.\n";
            assert_eq!(text.contains(as_well), words >= 39, "{text}");
            assert_eq!(text.replace(&line, "").replace(as_well, ""), plain);
        }
        // A lead of one is no reason for a model either.
        let near = text(38);
        assert!(
            near.contains("Only 1 more right than counting words"),
            "{near}"
        );
        assert!(near.ends_with("This job may not need a model.\n"), "{near}");
        assert!(!text(20).contains("may not need"));
        // With all right the questions are easy only if words do as well.
        for (words, easy) in [(35, false), (38, true)] {
            let mut rows = sorted(10);
            for (i, r) in rows.iter_mut().enumerate() {
                let right = if i < words { &r.right } else { "c" };
                r.words = Some((meaning(right), 1.0));
            }
            let text = report(&rows, &TRAIN).text();
            assert!(text.starts_with("40 of 40 right"), "{text}");
            let says = "All 40 are right. Counting words, a plain method without a model, gets 38";
            assert_eq!(text.contains(says), easy, "{text}");
            assert_eq!(text.contains("questions are easy"), easy, "{text}");
        }
        // It also says so of a model that did not learn.
        let mut rows = sorted(4);
        for r in &mut rows {
            r.words = Some((meaning(&r.right), 1.0));
        }
        let text = report(&rows, &TRAIN).text();
        assert!(text.contains("That can be luck"), "{text}");
        assert_eq!(text.matches("Counting words, a plain").count(), 1, "{text}");
        // Neither the model nor the words beat always answering "a".
        let mut rows = sorted(0);
        for r in &mut rows {
            r.words = Some((meaning("a"), 1.0));
        }
        let text = report(&rows, &TRAIN).text();
        assert!(text.contains("It is no better than always"), "{text}");
        assert!(!text.contains("Counting words, a plain"), "{text}");
    }

    #[test]
    fn the_constant_answer_is_not_a_success() {
        let rows = sorted(0);
        let text = report(&rows, &TRAIN).text();
        assert!(
            text.contains(
                "It is no better than always answering \"a\". It has not learned the job yet.\n\
                 To make it better try one of these and score it again:\n- more rows\n"
            ),
            "{text}"
        );
        // A lead of a few answers can be luck.
        let rows = sorted(4);
        let text = report(&rows, &TRAIN).text();
        assert!(
            text.contains("Only 4 more right than always answering \"a\". That"),
            "{text}"
        );
        assert!(text.contains("a lead of 5 or more"), "{text}");
        let nothing: Vec<Row> = (1..=40).map(|i| row(i, "a", "b", "a")).collect();
        let text = report(&nothing, &TRAIN).text();
        assert!(text.contains("No answer is right."), "{text}");
    }

    /// The lead that rules out luck, by the binomial distribution.
    #[test]
    fn a_lead_has_to_be_larger_than_luck() {
        let need = |won: usize, lost: usize| {
            let model: Vec<bool> = (0..won + lost).map(|i| i < won).collect();
            let rival: Vec<bool> = model.iter().map(|m| !m).collect();
            lead(&model, &rival)
        };
        assert_eq!(need(0, 0), (0, 5));
        assert_eq!(need(4, 0), (4, 5));
        assert_eq!(need(5, 0), (5, 5));
        // 8 of 10 has a chance of 0.055 and 9 of 10 one of 0.011.
        assert_eq!(need(8, 2), (6, 8));
        // 59 of 100 has a chance of 0.044 and 58 one of 0.067.
        assert_eq!(need(50, 50), (0, 18));
        // The chance of a single row of heads is below what a float holds.
        let (lead, need) = need(1500, 1500);
        assert_eq!(lead, 0);
        assert!((86..=96).contains(&need), "{need}");
    }

    #[test]
    fn questions_of_the_training_file_are_no_test() {
        let mut rows = sorted(9);
        let text = report(&rows, &TRAIN).text();
        assert!(!text.contains("warning"), "{text}");
        rows[39].in_training = true;
        let text = report(&rows, &TRAIN).text();
        assert!(
            text.contains(
                "warning: 1 of the 40 test questions is also in train.jsonl (line 40 of \
                 val.jsonl). Without it: 38 of 39 right, always \"a\": 30, before training: 0\n"
            ),
            "{text}"
        );
        // The verdict is on the others.
        assert!(
            text.contains("It learned: 8 more right than always"),
            "{text}"
        );
        for r in &mut rows {
            r.in_training = true;
        }
        let text = report(&rows, &TRAIN).text();
        assert!(text.contains("so this is no test"), "{text}");
        assert!(!text.contains("It learned"), "{text}");
    }

    #[test]
    fn the_lines_it_trained_on_show_what_it_learned() {
        let mut rows = vec![row(1, "lima", "lima", ""), row(2, "8", "8", "")];
        rows.iter_mut().for_each(|r| r.in_training = true);
        let mut r = report(&rows, &["lima", "8"]);
        (r.own, r.train_file) = (true, "pairs.txt".into());
        let text = r.text();
        assert!(text.starts_with("2 of 2 right\nbefore training: 0 of 2. It had not"));
        assert!(text.contains("These are the lines it trained on"), "{text}");
        assert!(text.contains("Only 2 questions, so one answer moves the score by 50 in 100"));
        assert!(text.ends_with("It learned every line of its file.\n"));
        assert!(!text.contains("warning"), "{text}");
    }

    #[test]
    fn fields_are_counted_on_their_own() {
        let right = r#"{"shop": "Aldi", "total": 12.50}"#;
        let rows = [
            row(1, right, r#"{"total": 12.5, "shop": "ALDI"}"#, "no"),
            row(2, right, r#"{"total": 12.5, "shop": "Lidl"}"#, "no"),
            row(3, right, r#"{"total": 12.5, "sho"#, "no"),
        ];
        let train = [right, r#"{"shop": "Rewe", "total": 12.5}"#, right];
        let text = report(&rows, &train).text();
        assert!(text.starts_with("1 of 3 right\nalways {\"shop\""), "{text}");
        assert!(
            text.contains(
                "Each field on its own:\n  shop: 1 of 3 right, always \"Aldi\": 3\n  \
                 total: 2 of 3 right, always 12.5: 3\n1 of 3 answers are not a JSON object\n"
            ),
            "{text}"
        );
        // The rows to look at are the ones with a wrong field.
        assert!(
            text.contains("right if all its fields are. Wrong ones"),
            "{text}"
        );
        let wrong = &text[text.find("Wrong ones").unwrap()..];
        assert!(!wrong.contains("ALDI"), "{text}");
        assert!(
            text.contains("  right:    shop: \"Aldi\"\n  given:    shop: \"Lidl\"\n"),
            "{text}"
        );
    }

    /// Tool calls are counted by name and arguments. The most common call is
    /// no baseline, so the trained model is compared with the untrained one.
    #[test]
    fn tool_calls_are_counted_and_the_most_common_call_is_left_out() {
        let right = r#"[{"name": "get_weather", "arguments": {"city": "Paris", "n": 1}}]"#;
        let same = r#"[{"name": "get_weather", "arguments": {"n": 1, "city": "Paris"}}]"#;
        let wrong_name = r#"[{"name": "get_time", "arguments": {"city": "Paris", "n": 1}}]"#;
        let wrong_args = r#"[{"name": "get_weather", "arguments": {"city": "Lyon", "n": 1}}]"#;
        let mut rows = vec![
            row(1, right, same, "no"),
            row(2, right, wrong_name, "no"),
            row(3, right, wrong_args, "no"),
        ];
        for r in &mut rows {
            r.calls = true;
        }
        let train = [right, right, right];
        let text = report(&rows, &train).text();
        assert!(text.starts_with("1 of 3 right\n"), "{text}");
        assert!(
            text.contains(
                "The most common tool call is no baseline: each question can need another call."
            ),
            "{text}"
        );
        assert!(!text.contains("always "), "{text}");
        assert!(text.contains("before training: 0 of 3"), "{text}");
        assert!(rows[0].is_right(&rows[0].given));
        assert!(!rows[1].is_right(&rows[1].given));
        assert!(!rows[2].is_right(&rows[2].given));
    }

    #[test]
    fn a_label_that_it_does_not_know_is_named() {
        // Right on 45 of 50, and all 5 mistakes are the 5 with "rare".
        let rows: Vec<Row> = (1..=50)
            .map(|i| match i {
                1..=25 => row(i, "a", "a", ""),
                26..=45 => row(i, "b", "b", ""),
                _ => row(i, "Rare", "a", ""),
            })
            .collect();
        let train = [TRAIN.repeat(5), vec!["rare"; 5]].concat();
        let text = report(&rows, &train).text();
        assert!(
            text.contains("It is much worse on \"Rare\" (0 of 5 right).\n"),
            "{text}"
        );
        assert!(!text.contains("has too few rows"), "{text}");
        // What it was not asked is no mistake of the model.
        let mut unasked = rows;
        unasked[45..].iter_mut().for_each(|r| r.given = None);
        let text = report(&unasked, &train).text();
        assert!(!text.contains("much worse"), "{text}");
        let rows = unasked;
        // As many mistakes that are spread over the labels name none. A label
        // that no question asks is one to add.
        let mut rows = rows;
        for (i, r) in rows.iter_mut().enumerate() {
            r.given = Some(if i % 10 == 0 { "c" } else { &r.right }.into());
        }
        let train = [train, vec!["new"; 2]].concat();
        let text = report(&rows, &train).text();
        assert!(!text.contains("much worse"), "{text}");
        let few = "The test has too few rows of 1 label to say how well the model knows it: \
                   \"new\" has 0. Add rows with it to your file and train again, so that the \
                   test gets 5 or more of each.\n";
        assert!(text.contains(few), "{text}");
        // Numbers that are results and no labels.
        let rows: Vec<Row> = (0..40)
            .map(|i| row(i, &(i % 10).to_string(), "1", ""))
            .collect();
        let text = report(&rows, &["1"]).text();
        assert!(!text.contains("has too few rows"), "{text}");
        let rows: Vec<Row> = (0..40)
            .map(|i| row(i, &format!("{} km", i % 10), "1 km", ""))
            .collect();
        let text = report(&rows, &["1 km"]).text();
        assert!(!text.contains("has too few rows"), "{text}");
    }

    #[test]
    fn a_model_that_never_leaves_a_field_empty_is_told_apart() {
        let right = r#"{"city": "Rome", "date": "", "people": null}"#;
        let of = |right: &str, given: &str, n: usize| {
            let rows: Vec<Row> = (1..=n).map(|i| row(i, right, given, "")).collect();
            report(&rows, &[right]).text()
        };
        let text = |given: &str| of(right, given, 10);
        let good = text(r#"{"city": "Rome", "date": null}"#);
        let says = "Fields with no value: 20 of 20 left empty. With a value: 10 of 10 right";
        assert!(good.contains(&format!("{says}\n")), "{good}");
        let bad = text(r#"{"city": "Rome", "date": "today", "people": 2}"#);
        let says = "Fields with no value: 0 of 20 left empty. With a value: 10 of 10 right. It \
                    fills in fields that should be empty\n";
        assert!(bad.contains(says), "{bad}");
        // A few answers can be bad luck, however many fields they have.
        let many = |v: &str| {
            let all: Vec<String> = (0..9).map(|i| format!("\"f{i}\": {v}")).collect();
            format!(r#"{{"city": "Rome", {}}}"#, all.join(", "))
        };
        let few = of(&many("null"), &many("1"), 4);
        assert!(few.contains("0 of 36 left empty"), "{few}");
        assert!(!few.contains("fills in"), "{few}");
        assert!(of(&many("null"), &many("1"), 5).contains("fills in"));
        // A field that the file leaves out where the text has no value.
        let (rome, both) = (
            r#"{"city": "Rome"}"#,
            r#"{"city": "Rome", "date": "today"}"#,
        );
        let rows: Vec<Row> = (0..20)
            .map(|i| row(i, if i < 10 { rome } else { both }, both, ""))
            .collect();
        let text_of = report(&rows, &[rome, both]).text();
        assert!(text_of.contains("0 of 10 left empty"), "{text_of}");
        assert!(text_of.contains("fills in"), "{text_of}");
        // An answer that is no object says nothing on its fields.
        assert!(!text("no").contains("fills in"));
    }

    #[test]
    fn near_questions_get_a_score_without_them() {
        let mut rows = sorted(9);
        rows[39].near = true;
        let text = report(&rows, &TRAIN).text();
        let says = "1 test question is nearly the same as one in train.jsonl (line 40 of \
                    val.jsonl). On the 39 new ones it has 38 right.\n";
        assert!(text.contains(says), "{text}");
        rows.iter_mut().for_each(|r| r.near = true);
        let text = report(&rows, &TRAIN).text();
        assert!(text.contains("40 test questions are nearly"), "{text}");
        assert!(text.contains("So the score says little on new ones."));
        let mut r = report(&rows, &TRAIN);
        r.compared = false;
        let text = r.text();
        assert!(text.contains("to look for near copies of train"), "{text}");
        assert!(!text.contains("are nearly"), "{text}");
    }

    #[test]
    fn sentences_are_shown_to_read() {
        let right = "Open the settings and choose a new password there.";
        let rows: Vec<Row> = (1..=7)
            .map(|i| row(i, &format!("{right} {i}"), "Go to settings\nand look.", ""))
            .collect();
        let text = report(&rows, &["x", "y"]).text();
        assert!(text.contains("read what it said"), "{text}");
        assert_eq!(
            text.matches("  given:    Go to settings and look.\n")
                .count(),
            5
        );
        // The count alone does not say that it learned nothing.
        assert!(!text.contains("has not learned"), "{text}");
    }

    #[test]
    fn a_question_that_was_not_asked_is_wrong() {
        let mut rows = sorted(9);
        rows[39].given = None;
        rows[39].untrained = None;
        let skipped = [(40, "it is too long".to_string())];
        let mut r = report(&rows, &TRAIN);
        (r.skipped, r.longer) = (&skipped, Some("Set `T` to 256.".into()));
        assert!(r.text().starts_with(
            "val.jsonl:40: not asked and counted as wrong: it is too long\nSet `T` to 256.\n\
             38 of 40 right\n"
        ));
        let line = Json::parse(rows[39].json().as_bytes()).unwrap();
        assert_eq!(line.get("correct"), Some(&Json::Bool(false)));
        assert_eq!(line.get("given"), None);
    }
}
