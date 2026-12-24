//! What `frugl score` says of the answers: the counts next to what they
//! have to beat, where the model is wrong and a verdict in plain words.

use crate::first_lines;
use crate::right::{are_labels, fields, is_short, meaning, most_common, value};
use frugl_train::json::{Json, quote};
use std::collections::HashMap;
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

/// The most characters of an answer in the report.
const WIDTH: usize = 60;

/// A question and its answers.
pub struct Row {
    /// The line of the file it is on, from 1.
    pub line: usize,
    pub question: String,
    pub right: String,
    /// The answers of the model and of the model before training. `None` if
    /// it was not asked.
    pub given: Option<String>,
    pub untrained: Option<String>,
    /// The label that counting words gives it, if the answers are labels.
    pub words: Option<String>,
    /// Whether the training file has the same question.
    pub in_training: bool,
}

impl Row {
    fn is_right(&self, answer: &Option<String>) -> bool {
        (answer.as_ref()).is_some_and(|a| meaning(a) == meaning(&self.right))
    }

    /// The line of `-o`.
    pub fn json(&self) -> String {
        let text = |a: &Option<String>| a.as_ref().map_or("null".into(), |a| quote(a));
        let ok = |a: &Option<String>| match a {
            Some(_) => self.is_right(a).to_string(),
            None => "null".into(),
        };
        format!(
            r#"{{"line":{},"question":{},"right":{},"given":{},"correct":{},"untrained":{},"untrained_correct":{},"in_training":{}}}"#,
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
    /// Whether the model before training was asked.
    pub untrained: bool,
    /// The lines of the questions that were not asked and why.
    pub skipped: &'a [(usize, String)],
    /// What to do about those that are too long.
    pub longer: Option<String>,
    /// What to try when the model has not learned the job.
    pub tips: Vec<String>,
}

/// Whether the right answers are labels, by those of the training file too.
pub fn labels(train: &[&str], rights: &[&str]) -> bool {
    !rights.iter().all(|r| fields(r).is_some()) && are_labels(&[train, rights].concat())
}

/// Something that the model has to beat.
struct Rival {
    name: String,
    /// Whether it is right on each row.
    right: Vec<bool>,
}

fn count(right: &[bool]) -> usize {
    right.iter().filter(|&&r| r).count()
}

/// How many more answers `model` has right than `rival`, and how many it
/// takes to rule out luck. Only the questions where one is right and the
/// other is wrong tell them apart. If both were as good, each of those
/// would go to either by the toss of a coin. So this is the sign test.
fn lead(model: &[bool], rival: &[bool]) -> (isize, isize) {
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

/// An answer on one line and not longer than [`WIDTH`].
fn brief(answer: &str) -> String {
    let line = answer.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.is_empty() {
        return "(nothing)".into();
    }
    match line.char_indices().nth(WIDTH) {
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
        rows.map(|(a, r)| meaning(a) == meaning(r)).collect()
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

impl Report<'_> {
    /// What the model has to beat on `rows`: always giving the most common
    /// answer of the training file, if one comes again, and the model
    /// before training.
    fn rivals(&self, rows: &[&Row]) -> Vec<Rival> {
        let mut rivals = Vec::new();
        if let Some((common, 2..)) = most_common(self.train, meaning) {
            let same = meaning(common);
            rivals.push(Rival {
                name: format!("always {}", quoted(common)),
                right: rows.iter().map(|r| meaning(&r.right) == same).collect(),
            });
        }
        if self.untrained {
            rivals.push(Rival {
                name: "untrained model".into(),
                right: rows.iter().map(|r| r.is_right(&r.untrained)).collect(),
            });
        }
        rivals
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
        let sentences = rights.iter().filter(|r| is_sentence(r)).count();
        let sentences = !objects && !labels && sentences * 2 > rights.len();

        self.write_skipped(s)?;
        let n = all.len();
        let model: Vec<bool> = all.iter().map(|r| r.is_right(&r.given)).collect();
        writeln!(s, "{} of {n} right", count(&model))?;
        for r in self.rivals(&all) {
            writeln!(s, "{}: {} of {n}", r.name, count(&r.right))?;
        }
        if let Some(words) = by_words(&all) {
            let (words, model) = (count(&words), count(&model));
            let gain = (model as f64 - words as f64) * 100.0 / n as f64;
            writeln!(
                s,
                "counting words: {words} of {n}, your model: {model} of {n}, {gain:+.1} points"
            )?;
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
        if objects {
            self.write_fields(s, &all)?;
        }
        if labels {
            write_mixed_up(s, &all)?;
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
        } else if !labels && !objects && count(&model) < n {
            writeln!(
                s,
                "An answer is right if it is the same text but for capitals and a period at its \
                 end. Wrong ones, and -o FILE writes all:"
            )?;
            write_answers(s, all.iter().copied().filter(|r| !r.is_right(&r.given)))?;
        }
        let rows = if self.own { &all } else { &new };
        if !rows.is_empty() {
            self.write_verdict(s, rows, sentences)?;
        }
        Ok(())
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

    /// The right answers of each field of JSON objects, as a whole object is
    /// wrong when one field is.
    fn write_fields(&self, s: &mut String, rows: &[&Row]) -> std::fmt::Result {
        let parse = |a: &str| fields(a).unwrap_or_default();
        let get = |o: &[(String, Json)], name: &str| {
            (o.iter().find(|(k, _)| k == name)).map(|(_, v)| (value(v), v.tojson()))
        };
        let train: Vec<_> = self.train.iter().map(|a| parse(a)).collect();
        let right: Vec<_> = rows.iter().map(|r| parse(&r.right)).collect();
        let given: Vec<_> = (rows.iter())
            .map(|r| r.given.as_deref().and_then(fields))
            .collect();
        let mut names: Vec<&str> = Vec::new();
        for (name, _) in right.iter().flatten() {
            if !names.contains(&name.as_str()) {
                names.push(name);
            }
        }
        writeln!(s, "Each field on its own:")?;
        for name in names {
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
        Ok(())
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
            "untrained model" => "than the model before training".to_string(),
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
        let write_words = |s: &mut String| match by_words(rows) {
            Some(w) if count(&w) >= right && beats_one_answer(&w) => writeln!(
                s,
                "Counting words, a plain method without a model, does as well on these \
                 questions. This job may not need a model."
            ),
            _ => Ok(()),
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

/// Whether counting words is right on each of `rows`, if it was tried.
fn by_words(rows: &[&Row]) -> Option<Vec<bool>> {
    (rows.iter())
        .map(|r| r.words.as_ref().map(|w| *w == meaning(&r.right)))
        .collect()
}

/// The first of `rows` with their questions and both answers.
fn write_answers<'a>(s: &mut String, rows: impl Iterator<Item = &'a Row>) -> std::fmt::Result {
    for r in rows.take(SHOWN) {
        writeln!(s, "  question: {}", brief(&r.question))?;
        writeln!(s, "  right:    {}", brief(&r.right))?;
        let given = r.given.as_deref();
        writeln!(
            s,
            "  given:    {}",
            given.map_or("(not asked)".into(), brief)
        )?;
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
            meaning(&m.0) == meaning(&r.right) && meaning(&m.1) == meaning(given)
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
            given: Some(given.into()),
            untrained: Some(untrained.into()),
            words: None,
            in_training: false,
        }
    }

    fn report<'a>(rows: &'a [Row], train: &'a [&'a str]) -> Report<'a> {
        Report {
            rows,
            train,
            test_file: "val.jsonl".into(),
            train_file: "train.jsonl".into(),
            own: false,
            untrained: true,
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
             untrained model: 0 of 40\n\
             Most frequent mistakes, as right answer -> given answer:\n  b -> a: 1\n\
             It learned: 9 more right than always answering \"a\" and 39 more right than the \
             model before training.\n\
             It is still wrong on 1 of 40.\n"
        );
        // One that beats the others and is wrong most of the time is told
        // what to try.
        let rows: Vec<Row> = (1..=40)
            .map(|i| row(i, &format!("n{i}"), &format!("n{}", i.max(31)), ""))
            .collect();
        let text = report(&rows, &["x", "y"]).text();
        assert!(
            text.contains("wrong on 30 of 40.\nTo make it better"),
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

    /// Counting words has the first `words` of 40 right and the model 39.
    #[test]
    fn the_gain_over_counting_words_is_in_points() {
        let text = |words: usize| {
            let mut rows = sorted(9);
            for (i, r) in rows.iter_mut().enumerate() {
                let right = if i < words { &r.right } else { "c" };
                r.words = Some(meaning(right));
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
        // It also says so of a model that did not learn.
        let mut rows = sorted(4);
        for r in &mut rows {
            r.words = Some(meaning(&r.right));
        }
        let text = report(&rows, &TRAIN).text();
        assert!(text.contains("That can be luck"), "{text}");
        assert_eq!(text.matches("Counting words, a plain").count(), 1, "{text}");
        // Neither the model nor the words beat always answering "a".
        let mut rows = sorted(0);
        for r in &mut rows {
            r.words = Some(meaning("a"));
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
                 val.jsonl). Without it: 38 of 39 right, always \"a\": 30, untrained model: 0\n"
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
        assert!(text.starts_with("2 of 2 right\nuntrained model: 0 of 2\n"));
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
        assert!(!text.contains("not learned"), "{text}");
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
