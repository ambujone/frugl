//! The page of `frugl score --page`: one HTML file that says in plain words
//! what a model does, how good it is and what it saves. It loads nothing and
//! sends nothing. Each number on it is also in the last line of `-o`.

use super::report::{Report, Row, by_words, count, few, lead, number};
use super::sure::{self, Cut};
use crate::right::{fields, meaning, value};
use crate::sha256::Sha256;
use frugl_train::json::{Json, quote};
use std::collections::HashSet;
use std::fmt::Write;

const STYLE: &str = include_str!("page/style.css");
const SCRIPT: &str = include_str!("page/page.js");

/// The most bytes of a page, so that it fits in a mail and opens at once.
const MOST: usize = 290_000;

/// The most characters of a text on the page, and the fewest that a page
/// with many wrong answers cuts them to.
const TEXT: usize = 4_000;
const SHORT: usize = 250;

/// The wrong answers that are open, and the lines that a sentence names.
const OPEN: usize = 5;
const NAMED: usize = 50;

/// How many of 100 answers without a person a reader may accept as wrong.
const ACCEPTED: [f64; 4] = [1.0, 2.0, 5.0, 10.0];

/// In how many of 100 tests what is promised on these holds.
const PROMISED: usize = 100 - (sure::RISK * 100.0) as usize;

/// The range of the right answers holds in so many of 100 tests.
const HOLDS: usize = 95;

/// A range of this many points is wide.
const WIDE: usize = 15;

/// How long the trained model took for its answers.
pub struct Measured {
    pub seconds: f64,
    pub asked: usize,
    pub at_once: usize,
    /// The most bytes of the computer's memory up to then.
    pub memory: Option<u64>,
}

/// How the test was made.
pub struct Facts {
    pub command: String,
    pub date: String,
    /// What each file is, its name and its SHA-256.
    pub files: Vec<(&'static str, String, String)>,
    pub measured: Measured,
    pub processor: Option<String>,
    pub cores: usize,
    /// Whether a graphics card with memory of its own holds the model.
    pub card: bool,
    /// The file with the answers of another tool.
    pub other: Option<String>,
    /// How many of 100 answers may be wrong by `--wrong`.
    pub wrong: Option<f64>,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// The tool that somebody uses today, which may be an AI.
    Tool,
    /// A method that needs no AI.
    Plain,
    /// The model before training, which nobody uses.
    Before,
}

/// Another way to do the job.
struct Way {
    name: String,
    kind: Kind,
    right: usize,
    /// How many more the model has right, and how many it takes to rule out
    /// luck.
    lead: (isize, isize),
    /// The same from the side of this way.
    behind: (isize, isize),
}

/// What the model does alone if so many of 100 of these answers may be wrong.
struct Line {
    accepted: f64,
    /// Where the line is, or about how many texts it takes to promise that.
    /// `None` if the model is wrong too often.
    alone: Result<Cut, Option<usize>>,
}

/// How many of 100 new answers may be right after `right` of `n` were: the
/// exact range of Clopper and Pearson, rounded away from its middle.
fn range(right: usize, n: usize) -> (usize, usize) {
    let tail = (100 - HOLDS) as f64 / 200.0;
    // The share at which `at_most` falls to `chance`.
    let share = |right: usize, chance: f64| {
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..60 {
            let mid = (low + high) / 2.0;
            match super::report::chance(right, n, mid) > chance {
                true => low = mid,
                false => high = mid,
            }
        }
        low
    };
    let low = match right {
        0 => 0.0,
        r => share(r - 1, 1.0 - tail),
    };
    let high = if right == n { 1.0 } else { share(right, tail) };
    // The search ends just beside a whole number.
    let low = (low * 100.0 + 1e-9).floor() as usize;
    (low, (high * 100.0 - 1e-9).ceil() as usize)
}

/// `s` as the text of a page, also in quotes.
fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out += "&amp;",
            '<' => out += "&lt;",
            '>' => out += "&gt;",
            '"' => out += "&quot;",
            '\'' => out += "&#39;",
            // A browser shows none of these or changes the text.
            c if c.is_control() && !matches!(c, '\n' | '\t') => out.push('\u{fffd}'),
            c => out.push(c),
        }
    }
    out
}

/// The first `most` characters of `text`, escaped.
fn cut(text: &str, most: usize) -> String {
    match text.char_indices().nth(most) {
        Some((end, _)) => escape(&text[..end]) + " ...",
        None => escape(text),
    }
}

/// `bytes` in base64.
fn base64(bytes: &[u8]) -> String {
    const SIGNS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for three in bytes.chunks(3) {
        let byte = |i: usize| u32::from(three.get(i).copied().unwrap_or(0));
        let bits = byte(0) << 16 | byte(1) << 8 | byte(2);
        for i in 0..4 {
            out.push(match i <= three.len() {
                true => char::from(SIGNS[(bits >> (18 - 6 * i)) as usize & 63]),
                false => '=',
            });
        }
    }
    out
}

/// `n` with a comma between thousands.
fn whole(n: usize) -> String {
    let digits = n.to_string();
    let mut s = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            s.push(',');
        }
        s.push(c);
    }
    s
}

/// A measured number with as many digits as mean something.
fn rounded(x: f64) -> String {
    match x {
        x if x >= 10.0 => format!("{x:.0}"),
        x if x >= 1.0 => format!("{x:.1}"),
        x if x > 0.0 => format!("{x:.*}", 1 + (-x.log10()).ceil() as usize),
        _ => "0".into(),
    }
}

fn plural(n: usize, one: &str) -> String {
    format!("{} {one}{}", whole(n), if n == 1 { "" } else { "s" })
}

/// The `lines` of a file in a sentence.
fn named(lines: &[usize]) -> String {
    let mut all: Vec<String> = lines.iter().take(NAMED).map(usize::to_string).collect();
    if lines.len() > NAMED {
        all.push("others".into());
    }
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    let s = if lines.len() == 1 { "" } else { "s" };
    format!("line{s} {}", crate::list(&all))
}

/// The day of `seconds` since 1970, in UTC.
pub fn day(seconds: u64) -> String {
    let (mut year, mut days) = (1970, seconds / 86_400);
    let leap = |y: u64| y.is_multiple_of(4) && !y.is_multiple_of(100) || y.is_multiple_of(400);
    while days >= 365 + u64::from(leap(year)) {
        days -= 365 + u64::from(leap(year));
        year += 1;
    }
    let february = 28 + u64::from(leap(year));
    let mut month = 1;
    for long in [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if days < long {
            break;
        }
        days -= long;
        month += 1;
    }
    format!("{year}-{month:02}-{:02}", days + 1)
}

pub struct Page<'a> {
    report: &'a Report<'a>,
    facts: &'a Facts,
    /// The cases that the training file does not have, each once. Only these
    /// count.
    new: Vec<&'a Row>,
    /// The lines of the cases that ask the same as one before.
    again: Vec<usize>,
    right: usize,
    range: (usize, usize),
    ways: Vec<Way>,
    lines: Vec<Line>,
    /// How many cases the lines are drawn on.
    tested: usize,
    /// The wrong answers, those that the model was most sure of first.
    wrong: Vec<&'a Row>,
    /// How many of them the page has, and how many characters of a text.
    shown: usize,
    text: usize,
}

impl<'a> Page<'a> {
    pub fn new(report: &'a Report<'a>, facts: &'a Facts) -> Page<'a> {
        // The same case twice is no more proof than once.
        let mut asked = HashSet::new();
        let (new, again): (Vec<&Row>, Vec<&Row>) = (report.rows.iter())
            .filter(|r| !r.in_training)
            .partition(|r| asked.insert(super::same_question(&r.question)));
        let model: Vec<bool> = new.iter().map(|r| r.is_right(&r.given)).collect();
        let mut ways = Vec::new();
        let mut way = |name: String, kind: Kind, right: Vec<bool>| {
            ways.push(Way {
                name,
                kind,
                right: count(&right),
                lead: lead(&model, &right),
                behind: lead(&right, &model),
            });
        };
        if let Some(file) = &facts.other {
            let right = new.iter().map(|r| r.is_right(&r.other)).collect();
            way(format!("Another tool ({file})"), Kind::Tool, right);
        }
        if let Some(right) = by_words(&new) {
            way(
                "Counting words, a plain method without AI".into(),
                Kind::Plain,
                right,
            );
        }
        for r in report.rivals(&new) {
            let (name, kind) = match r.name.strip_prefix("always ") {
                Some(answer) => (
                    format!("The same answer to every text: {answer}"),
                    Kind::Plain,
                ),
                None => (
                    "The same AI before it learned this job".into(),
                    Kind::Before,
                ),
            };
            way(name, kind, r.right);
        }
        // A near copy of what it learned promises nothing for new texts and one
        // that it was not asked goes to a person.
        let answers: Vec<(f64, bool)> = (new.iter().zip(&model))
            .filter(|(r, _)| !r.near)
            .map(|(r, right)| (r.sure.unwrap_or(0.0), *right))
            .collect();
        let mut accepted = ACCEPTED.to_vec();
        accepted.extend(facts.wrong.filter(|w| !ACCEPTED.contains(w)));
        accepted.sort_by(f64::total_cmp);
        if answers.iter().all(|a| a.0 == 0.0) {
            accepted.clear();
        }
        let cuts = sure::cuts(&answers);
        let mut lines: Vec<Line> = (accepted.into_iter())
            .map(|accepted| Line {
                accepted,
                alone: sure::best(&cuts, accepted)
                    .ok_or_else(|| Some(sure::needed(&cuts, accepted)? * answers.len())),
            })
            .collect();
        // A looser limit that lets nothing more out is no choice, unless it is
        // the one that was asked for.
        lines.dedup_by(|b, a| match (&a.alone, &b.alone) {
            (Ok(x), Ok(y)) => x == y && facts.wrong != Some(b.accepted),
            _ => false,
        });
        let mut wrong: Vec<&Row> = (new.iter().zip(&model))
            .filter(|(_, right)| !**right)
            .map(|(r, _)| *r)
            .collect();
        let sure = |r: &Row| r.sure.unwrap_or(0.0);
        wrong.sort_by(|a, b| sure(b).total_cmp(&sure(a)));
        let right = count(&model);
        Page {
            report,
            facts,
            right,
            range: range(right, new.len()),
            ways,
            lines,
            tested: answers.len(),
            shown: wrong.len(),
            wrong,
            new,
            again: again.iter().map(|r| r.line).collect(),
            text: TEXT,
        }
    }

    /// The page, with shorter texts and then fewer of them if it would be too
    /// large.
    pub fn html(&mut self) -> String {
        loop {
            let mut s = String::new();
            // Writing to a string cannot fail.
            let _ = self.write(&mut s);
            match s.len() <= MOST || self.shown == 0 {
                true => return s,
                false if self.text > SHORT => self.text = (self.text / 2).max(SHORT),
                false => self.shown = self.shown * 3 / 4,
            }
        }
    }

    /// All numbers of the page as the last line of `-o`.
    pub fn json(&self) -> String {
        let ways = self.ways.iter().map(|w| {
            format!(
                r#"{{"name":{},"right":{},"ahead":{},"no_luck":{}}}"#,
                quote(&w.name),
                w.right,
                w.lead.0,
                w.lead.1
            )
        });
        let lines = self.lines.iter().map(|l| match l.alone {
            Ok(c) => format!(
                r#"{{"wrong_in_100":{},"alone":{},"wrong":{},"person":{},"sure_above":{}}}"#,
                l.accepted,
                c.alone,
                c.wrong,
                self.tested - c.alone,
                number(c.above)
            ),
            Err(texts) => format!(
                r#"{{"wrong_in_100":{},"texts_needed":{}}}"#,
                l.accepted,
                texts.map_or("null".into(), |n| n.to_string())
            ),
        });
        let files = self.facts.files.iter().map(|(what, name, sum)| {
            format!(
                r#"{{"what":{},"name":{},"sha256":{}}}"#,
                quote(what),
                quote(name),
                quote(sum)
            )
        });
        let numbers = |rows: &mut dyn Iterator<Item = usize>| {
            let all: Vec<String> = rows.map(|n| n.to_string()).collect();
            format!("[{}]", all.join(","))
        };
        let list = |all: Vec<String>| format!("[{}]", all.join(","));
        let (near, rest) = self.near();
        let m = &self.facts.measured;
        let mut all = vec![
            ("cases", self.new.len().to_string()),
            ("right", self.right.to_string()),
            ("wrong", self.wrong.len().to_string()),
            ("right_in_100", self.in_100().to_string()),
            ("range", format!("[{},{}]", self.range.0, self.range.1)),
            ("range_holds_in_100", HOLDS.to_string()),
            ("answers", self.kinds().len().to_string()),
            ("fields", self.names().len().to_string()),
            ("ways", list(ways.collect())),
            ("alone", list(lines.collect())),
            ("alone_of", self.tested.to_string()),
            ("promise_holds_in_100", PROMISED.to_string()),
            (
                "wrong_lines",
                numbers(&mut self.wrong.iter().map(|r| r.line)),
            ),
            ("in_training", numbers(&mut self.seen().into_iter())),
            ("again", numbers(&mut self.again.iter().copied())),
            ("near", numbers(&mut near.iter().copied())),
            ("without_near", format!("[{},{}]", rest.0, rest.1)),
            ("wrong_shown", self.shown.to_string()),
            ("text_shown", self.text.to_string()),
            ("asked", m.asked.to_string()),
        ];
        if m.asked > 0 {
            all.extend([
                ("at_once", m.at_once.to_string()),
                ("seconds", rounded(m.seconds)),
                ("seconds_a_case", rounded(self.each())),
                ("hours_a_million", rounded(self.hours())),
            ]);
        }
        all.extend(m.memory.map(|b| ("memory_gb", rounded(b as f64 / 1e9))));
        let processor = self.facts.processor.as_ref();
        all.extend(processor.map(|p| ("processor", quote(p))));
        all.extend([
            ("cores", self.facts.cores.to_string()),
            ("learned_from", self.report.train.len().to_string()),
            ("files", list(files.collect())),
            ("command", quote(&self.facts.command)),
            ("frugl", quote(env!("CARGO_PKG_VERSION"))),
            ("date", quote(&self.facts.date)),
        ]);
        let all: Vec<String> = (all.iter())
            .map(|(name, v)| format!("{}:{v}", quote(name)))
            .collect();
        format!("{{\"page\":{{{}}}}}\n", all.join(","))
    }

    fn in_100(&self) -> usize {
        let n = self.new.len();
        match (self.right as f64 * 100.0 / n as f64).round() as usize {
            // Only none is 0 and only all are 100.
            0 if self.right > 0 => 1,
            100 if self.right < n => 99,
            p => p,
        }
    }

    /// The seconds for a case.
    fn each(&self) -> f64 {
        self.facts.measured.seconds / self.facts.measured.asked as f64
    }

    /// The hours for a million cases.
    fn hours(&self) -> f64 {
        self.each() * 1e6 / 3600.0
    }

    /// The lines of the cases that the training file has too.
    fn seen(&self) -> Vec<usize> {
        let rows = self.report.rows.iter().filter(|r| r.in_training);
        rows.map(|r| r.line).collect()
    }

    /// The lines of the cases that are nearly the same as one of the training
    /// file, and how many of the others are right and how many there are.
    fn near(&self) -> (Vec<usize>, (usize, usize)) {
        let (near, rest): (Vec<&Row>, Vec<&Row>) = self.new.iter().partition(|r| r.near);
        let right = rest.iter().filter(|r| r.is_right(&r.given)).count();
        (near.iter().map(|r| r.line).collect(), (right, rest.len()))
    }

    /// The names of the fields, if each right answer is a JSON object.
    fn names(&self) -> Vec<String> {
        let rights = self.new.iter().map(|r| fields(&r.right));
        let Some(all) = rights.collect::<Option<Vec<_>>>() else {
            return Vec::new();
        };
        let mut names: Vec<String> = Vec::new();
        for (name, _) in all.into_iter().flatten() {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        names
    }

    /// The answers that come again and again, if there are only a few.
    fn kinds(&self) -> Vec<&str> {
        let rights: Vec<&str> = self.new.iter().map(|r| r.right.as_str()).collect();
        if !few(self.report.train, &rights) {
            return Vec::new();
        }
        let mut seen = HashSet::new();
        let all = self.report.train.iter().copied().chain(rights);
        all.filter(|a| seen.insert(meaning(a))).collect()
    }

    fn write(&self, s: &mut String) -> std::fmt::Result {
        let n = self.new.len();
        // No other script runs, whatever the texts hold.
        let mut sum = Sha256::new();
        sum.update(SCRIPT.as_bytes());
        write!(
            s,
            "<!doctype html>\n<html lang=\"en\">\n<meta charset=\"utf-8\">\n<meta \
             name=\"viewport\" content=\"width=device-width\">\n<meta \
             http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src \
             'unsafe-inline'; script-src 'sha256-{}'; base-uri 'none'; form-action 'none'\">\n\
             <title>The AI got {} of {} right</title>\n<style>\n{STYLE}</style>\n<main>\n",
            base64(&sum.bytes()),
            whole(self.right),
            whole(n),
        )?;
        self.write_top(s)?;
        self.write_ways(s)?;
        self.write_lines(s)?;
        self.write_wrong(s)?;
        if self.facts.measured.asked > 0 {
            self.write_time(s)?;
            self.write_cost(s)?;
        }
        self.write_test(s)?;
        write!(s, "</main>\n<script>{SCRIPT}</script>\n</html>\n")
    }

    /// What the AI does and how good it is.
    fn write_top(&self, s: &mut String) -> std::fmt::Result {
        let n = self.new.len();
        writeln!(
            s,
            "<h1>The AI got {} of {} right</h1>",
            whole(self.right),
            whole(n)
        )?;
        let (names, kinds) = (self.names(), self.kinds());
        let some = |all: &mut dyn Iterator<Item = &str>, of: usize| {
            let mut all: Vec<String> = all
                .take(6)
                .map(|a| format!("<b>{}</b>", cut(a, 60)))
                .collect();
            if of > all.len() {
                all.push("others".into());
            }
            crate::list(&all.iter().map(String::as_str).collect::<Vec<_>>())
        };
        let does = if !names.is_empty() {
            let all = some(&mut names.iter().map(String::as_str), names.len());
            format!(
                "It reads a text and fills in {}: {all}",
                plural(names.len(), "field")
            )
        } else if !kinds.is_empty() {
            let all = some(&mut kinds.iter().copied(), kinds.len());
            format!(
                "It reads a text and sorts it into one of {} groups: {all}",
                whole(kinds.len())
            )
        } else {
            "It reads a text and writes the answer".into()
        };
        writeln!(s, "<p class=\"lead\">{does}.</p>")?;
        let good = self.new.iter().filter(|r| r.is_right(&r.given));
        if let Some(r) = good.min_by_key(|r| r.question.chars().count().abs_diff(120)) {
            writeln!(
                s,
                "<div class=\"card\"><p class=\"soft\">One of the texts</p><p class=\"text\">{}</p>\
                 <p class=\"soft\">The AI answered</p>{}</div>",
                cut(&r.question, SHORT),
                answer(r.given.as_deref().unwrap_or(""), SHORT)
            )?;
        }
        let (low, high) = self.range;
        write!(
            s,
            "<p>{} known before. That is {} percent. On many more texts like these expect {low} to {high} \
             percent.",
            match n {
                1 => "This text was kept back from its training and its right answer was".into(),
                n => format!(
                    "These {} texts were kept back from its training and their right answers were",
                    whole(n)
                ),
            },
            self.in_100()
        )?;
        if high - low >= WIDE {
            write!(
                s,
                " That range is wide because the test is small. Test more texts before you decide."
            )?;
        }
        writeln!(s, "</p>")?;
        let seen = self.seen();
        if !seen.is_empty() {
            writeln!(
                s,
                "<p>{} left out here because the AI learned from the same text: {}.</p>",
                match seen.len() {
                    1 => "1 more text of the test file is".into(),
                    k => format!("{} more texts of the test file are", whole(k)),
                },
                named(&seen)
            )?;
        }
        if !self.again.is_empty() {
            writeln!(
                s,
                "<p>{} the same as one before and count{} once: {}.</p>",
                match self.again.len() {
                    1 => "1 more text is".into(),
                    k => format!("{} more texts are", whole(k)),
                },
                if self.again.len() == 1 { "s" } else { "" },
                named(&self.again)
            )?;
        }
        let (near, (right, rest)) = self.near();
        if !near.is_empty() {
            let without = match rest {
                0 => "So the test says little on new ones.".into(),
                _ => format!(
                    "Without {} the AI got {} of {} right.",
                    if near.len() == 1 { "it" } else { "them" },
                    whole(right),
                    whole(rest)
                ),
            };
            writeln!(
                s,
                "<p>{} nearly the same as one that it learned from. {without}</p>",
                match near.len() {
                    1 => "1 text is".into(),
                    k => format!("{} texts are", whole(k)),
                }
            )?;
        }
        if !self.report.compared {
            writeln!(
                s,
                "<p>The texts are too much alike to look for near copies of those that it learned \
                 from.</p>"
            )?;
        }
        if self.report.sentences(&self.new) {
            writeln!(
                s,
                "<p><b>Most answers here are sentences.</b> The same answer in other words counts \
                 as wrong, so read the wrong ones below.</p>"
            )?;
        }
        Ok(())
    }

    fn write_ways(&self, s: &mut String) -> std::fmt::Result {
        let n = self.new.len();
        // The one with the most right answers, and of several the first.
        let no_need = |w: &Way| match w.kind {
            Kind::Plain => " This job may not need an AI.",
            _ => "",
        };
        let best = self.ways.iter().rev().filter(|w| w.kind != Kind::Before);
        let says = match best.max_by_key(|w| w.right) {
            None => "This test does not say. It can also count the answers of the way you \
                     work today. Add them with <code>--other FILE</code>."
                .into(),
            Some(w) if w.lead.0 >= w.lead.1 => format!(
                "Yes. The AI has {} more right than the best other way. That is more than luck.",
                whole(w.lead.0 as usize)
            ),
            Some(w) if w.lead.0 > 0 => format!(
                "Not for sure. The AI has {} more right than the best other way. That can be luck. \
                 A lead of {} or more would rule that out.{}",
                w.lead.0,
                w.lead.1,
                no_need(w)
            ),
            Some(w) if w.lead.0 == 0 => {
                format!("No. The best other way has as many right.{}", no_need(w))
            }
            Some(w) => format!(
                "No. The best other way has {} more right.{}{}",
                whole(w.behind.0 as usize),
                match w.behind.0 >= w.behind.1 {
                    true => "",
                    false => " That can be luck.",
                },
                no_need(w)
            ),
        };
        writeln!(
            s,
            "<section><h2>Is it better than other ways?</h2><p>{says}</p>"
        )?;
        let mut bar = |class: &str, name: &str, right: usize| {
            writeln!(
                s,
                "<div class=\"bar{class}\"><p><span>{}</span><span>{} of {}</span></p><i \
                 style=\"width:{:.1}%\"></i></div>",
                escape(name),
                whole(right),
                whole(n),
                right as f64 * 100.0 / n as f64
            )
        };
        bar(" ai", "This AI", self.right)?;
        for w in &self.ways {
            bar("", &w.name, w.right)?;
        }
        writeln!(s, "</section>")
    }

    fn write_lines(&self, s: &mut String) -> std::fmt::Result {
        if self.lines.is_empty() {
            return Ok(());
        }
        writeln!(
            s,
            "<section><h2>What it can do alone</h2><p>The AI knows how sure it is of each answer. \
             The sure ones can go out alone and a person does the rest. You choose how many of \
             100 new answers that go out alone may be wrong at most.</p><table><tr><th>You accept \
             in 100 new ones<th>The AI does alone<th>Wrong in this test<th>To a person</tr>"
        )?;
        for l in &self.lines {
            write!(s, "<tr><td>up to {} wrong", l.accepted)?;
            match l.alone {
                Ok(c) => writeln!(
                    s,
                    "<td><b>{} of {}</b><td>{}<td>{}</tr>",
                    whole(c.alone),
                    whole(self.tested),
                    whole(c.wrong),
                    whole(self.tested - c.alone)
                )?,
                Err(Some(texts)) => writeln!(
                    s,
                    "<td colspan=\"3\">This test is too small to promise that. It takes about {} \
                     texts.</tr>",
                    whole(texts)
                )?,
                Err(None) => writeln!(
                    s,
                    "<td colspan=\"3\">Nothing. It is wrong too often to promise that.</tr>"
                )?,
            }
        }
        write!(
            s,
            "</table><p class=\"soft\">These are the counts of this test. The limit is a promise \
             for new texts like these and holds in {PROMISED} of 100 such tests. So it is \
             higher than what was wrong in this test."
        )?;
        if self.tested < self.new.len() {
            write!(
                s,
                " The texts that are nearly the same as one that it learned from do not count here."
            )?;
        }
        writeln!(s, "</p></section>")
    }

    fn write_wrong(&self, s: &mut String) -> std::fmt::Result {
        let wrong = self.wrong.len();
        if wrong == 0 {
            return writeln!(
                s,
                "<section><h2>Where it was wrong</h2><p>Nowhere in this test.</p></section>"
            );
        }
        write!(s, "<section><h2>Where it was wrong</h2><p>")?;
        match self.shown == wrong {
            true if wrong == 1 => write!(s, "One wrong answer.")?,
            true => write!(s, "All {} wrong answers.", whole(wrong))?,
            false => write!(
                s,
                "{} of the {} wrong answers. The others have no room on this page.",
                whole(self.shown),
                whole(wrong)
            )?,
        }
        if wrong > 1 && !self.lines.is_empty() {
            write!(s, " Those that the AI was most sure of come first.")?;
        }
        writeln!(s, "</p>")?;
        for (i, r) in self.wrong[..self.shown].iter().enumerate() {
            if i == OPEN {
                writeln!(s, "<details><summary>Show the others</summary>")?;
            }
            write!(
                s,
                "<div class=\"card\"><p class=\"soft\">Line {}</p><p class=\"text\">{}</p>",
                r.line,
                cut(&r.question, self.text)
            )?;
            self.write_mistake(s, r)?;
            writeln!(s, "</div>")?;
        }
        if self.shown > OPEN {
            writeln!(s, "</details>")?;
        }
        writeln!(s, "</section>")
    }

    /// The right answer next to that of the AI, for objects only the fields
    /// that differ.
    fn write_mistake(&self, s: &mut String, r: &Row) -> std::fmt::Result {
        let Some(given) = &r.given else {
            return write!(
                s,
                "<p>The AI was not asked. The text is too long for it or has a sign that it does \
                 not know. Right is</p>{}",
                answer(&r.right, self.text)
            );
        };
        let (Some(want), Some(got)) = (fields(&r.right), fields(given)) else {
            return write!(
                s,
                "<p class=\"soft\">Right is</p>{}<p class=\"soft\">The AI said</p>{}",
                answer(&r.right, self.text),
                answer(given, self.text)
            );
        };
        write!(s, "<table><tr><th>Field<th>Right is<th>The AI said</tr>")?;
        let of = |all: &[(String, Json)], name: &str| {
            all.iter().find(|f| f.0 == name).map(|f| f.1.clone())
        };
        let more = got.iter().filter(|g| of(&want, &g.0).is_none());
        for (name, _) in want.iter().chain(more) {
            let (right, said) = (of(&want, name), of(&got, name));
            if right.as_ref().map(value) == said.as_ref().map(value) {
                continue;
            }
            let show = |v: Option<Json>| match v {
                None => "<i>left out</i>".into(),
                Some(v) => shown(&v, self.text),
            };
            write!(
                s,
                "<tr><td>{}<td>{}<td>{}</tr>",
                cut(name, 60),
                show(right),
                show(said)
            )?;
        }
        write!(s, "</table>")
    }

    fn write_time(&self, s: &mut String) -> std::fmt::Result {
        let m = &self.facts.measured;
        write!(
            s,
            "<section><h2>Time and memory on this computer</h2><p>The AI answered {} in {} \
             seconds",
            plural(m.asked, "text"),
            rounded(m.seconds)
        )?;
        if m.at_once > 1 {
            write!(s, ", {} at a time", m.at_once)?;
        }
        write!(s, ". That is {} seconds for each.", rounded(self.each()))?;
        if let Some(bytes) = m.memory {
            write!(
                s,
                " It took up to {} GB of memory{}.",
                rounded(bytes as f64 / 1e9),
                match self.facts.card {
                    true => " besides that of the graphics card",
                    false => "",
                }
            )?;
        }
        write!(s, "</p><p class=\"soft\">The computer: ")?;
        if let Some(p) = &self.facts.processor {
            write!(s, "{}, ", escape(p))?;
        }
        writeln!(
            s,
            "{}. The texts did not leave it.</p></section>",
            plural(self.facts.cores, "core")
        )
    }

    fn write_cost(&self, s: &mut String) -> std::fmt::Result {
        write!(
            s,
            "<section><h2>What a million texts cost</h2><p>At the speed of this test they take {} \
             hours. Type your prices to see the sums.</p><label>One hour of this computer \
             costs<input id=\"hour\" type=\"number\" min=\"0\" step=\"any\" \
             inputmode=\"decimal\"></label>",
            rounded(self.hours())
        )?;
        let mut lines = (self.lines.iter())
            .filter_map(|l| Some((l.accepted, l.alone.ok()?)))
            .peekable();
        if lines.peek().is_some() {
            write!(
                s,
                "<label>One text done by a person costs<input id=\"person\" type=\"number\" \
                 min=\"0\" step=\"any\" inputmode=\"decimal\"></label><label>You accept in 100 \
                 answers<select id=\"line\">"
            )?;
            for (accepted, cut) in lines {
                let alone = cut.alone as f64 / self.tested as f64;
                write!(
                    s,
                    "<option value=\"{:.0} {:.0}\">up to {accepted} wrong</option>",
                    (1.0 - alone) * 1e6,
                    alone * accepted * 1e4,
                )?;
            }
            write!(s, "</select></label>")?;
        } else {
            write!(
                s,
                "<p>What you save on the work of people is not shown, as this test does not show \
                 how much the AI can do alone.</p>"
            )?;
        }
        writeln!(
            s,
            "<div id=\"cost\" class=\"lead\" data-hours=\"{}\" aria-live=\"polite\"></div><p \
             class=\"soft\">These sums are worked out from this test and your \
             prices.</p></section>",
            self.hours()
        )
    }

    fn write_test(&self, s: &mut String) -> std::fmt::Result {
        let rule = match self.names().is_empty() {
            false => "An answer is right if all its fields are.",
            true => {
                "An answer is right if it is the same text as in the file but for capitals and a \
                 period at its end."
            }
        };
        write!(
            s,
            "<section><h2>How this test was made</h2><p>The AI learned from {} with their right \
             answers. Then it got {} that are not among these. {rule}</p>{}<p>The range at the \
             top is right in {HOLDS} of 100 such tests. What the AI can do alone is the \
             <a href=\"https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm\">exact \
             limit</a> of a statistics handbook, made stricter because several \
             limits are tried.</p>\
             <p>Anybody with these files can repeat it. The date was {} and the program frugl \
             {}.</p><pre><code>{}</code></pre><dl>",
            plural(self.report.train.len(), "text"),
            plural(self.new.len(), "text"),
            match self.near().0 {
                near if near.is_empty() => String::new(),
                near => format!(
                    "<p>Nearly the same as a text that it learned from: {}.</p>",
                    named(&near)
                ),
            },
            escape(&self.facts.date),
            env!("CARGO_PKG_VERSION"),
            cut(&self.facts.command, TEXT)
        )?;
        for (what, name, sum) in &self.facts.files {
            write!(
                s,
                "<dt>{what}</dt><dd>{}<br><code>{sum}</code></dd>",
                cut(name, TEXT)
            )?;
        }
        writeln!(
            s,
            "</dl><p class=\"soft\">The long codes are the SHA-256 of the files. This page loads \
             nothing and sends nothing. It shows texts of the test, so send it only to people who \
             may read them.</p><p class=\"soft\">Made with <a \
             href=\"https://github.com/ambujone/frugl\">frugl</a></p></section>"
        )
    }
}

/// A value of a field, escaped. A text has no quotes.
fn shown(v: &Json, most: usize) -> String {
    match v {
        Json::Str(t) if t.trim().is_empty() => "<i>empty</i>".into(),
        Json::Null => "<i>empty</i>".into(),
        Json::Str(t) => cut(t, most),
        v => cut(&v.tojson(), most),
    }
}

/// An answer as it is shown, an object with a line for each field.
fn answer(text: &str, most: usize) -> String {
    match fields(text) {
        Some(all) => {
            let rows: Vec<String> = (all.iter())
                .map(|(name, v)| format!("<tr><td>{}<td>{}</tr>", cut(name, 60), shown(v, most)))
                .collect();
            format!("<table>{}</table>", rows.concat())
        }
        None if text.trim().is_empty() => "<p><i>nothing</i></p>".into(),
        None => format!("<p class=\"text\"><b>{}</b></p>", cut(text, most)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_range_is_that_of_clopper_and_pearson() {
        // From the F distribution: 5.73 to 43.66, 0 to 3.62 and 96.38 to 100.
        assert_eq!(range(4, 20), (5, 44));
        assert_eq!(range(0, 100), (0, 4));
        assert_eq!(range(100, 100), (96, 100));
        assert_eq!(range(0, 1), (0, 98));
        // Of 5,000 the chance of none is below what a float holds.
        assert_eq!(range(2500, 5000), (48, 52));
    }

    #[test]
    fn a_day_is_that_of_the_calendar() {
        let days = [0, 951_782_400, 1_709_251_199, 1_798_329_600, 4_107_542_400];
        let want = [
            "1970-01-01",
            "2000-02-29",
            "2024-02-29",
            "2026-12-27",
            "2100-03-01",
        ];
        assert_eq!(days.map(day), want);
    }

    #[test]
    fn base64_has_its_padding() {
        let all = ["", "f", "fo", "foo", "foob"].map(|s| base64(s.as_bytes()));
        assert_eq!(all, ["", "Zg==", "Zm8=", "Zm9v", "Zm9vYg=="]);
    }

    /// The page and `--wrong` make the same promise on the same rows.
    #[test]
    fn the_page_promises_what_the_terminal_does() {
        let mut rows: Vec<Row> = (1..=300)
            .map(|i| row(i, &letters(i), "yes", if i > 200 { "no" } else { "yes" }))
            .collect();
        rows[0].near = true;
        let facts = facts();
        let report = report(&rows, &["yes", "no"]);
        let mut page = Page::new(&report, &facts);
        let (said, cut) = crate::score::alone(&rows, 7.5);
        let cut = cut.unwrap();
        assert!(said.contains("at most 7.5 of 100"), "{said}");
        let line = page.lines.iter().find(|l| l.accepted == 7.5).unwrap();
        assert_eq!(line.alone, Ok(cut));
        assert_eq!((page.tested, cut.alone, cut.wrong), (299, 179, 0));
        let html = page.html();
        assert!(
            html.contains("<td><b>179 of 299</b><td>0<td>120</tr>"),
            "{html}"
        );
        // 1 of 100 takes 459 texts without a wrong answer.
        assert!(
            html.contains("up to 1 wrong<td colspan=\"3\">This test is too small"),
            "{html}"
        );
    }

    fn row(line: usize, question: &str, right: &str, given: &str) -> Row {
        Row {
            line,
            question: question.into(),
            right: right.into(),
            given: Some(given.into()),
            untrained: Some("what".into()),
            words: None,
            last: None,
            sure: Some(1.0 / (1.0 + line as f64)),
            other: Some(right.into()),
            in_training: false,
            near: false,
        }
    }

    /// `n` without digits.
    fn letters(n: usize) -> String {
        let digits = n.to_string();
        digits.bytes().map(|b| char::from(b + 49)).collect()
    }

    fn facts() -> Facts {
        Facts {
            command: "frugl score job.frugl --page report.html".into(),
            date: "2026-12-27".into(),
            files: vec![("The texts of the test", "val.jsonl".into(), "0a".repeat(32))],
            measured: Measured {
                seconds: 61.4,
                asked: 143,
                at_once: 16,
                memory: Some(1_234_567_890),
            },
            processor: Some("Chip 9000 at 3.10GHz".into()),
            cores: 12,
            card: false,
            other: Some("rules.csv".into()),
            wrong: Some(7.5),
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
            other: Some("rules.csv".into()),
            skipped: &[],
            longer: None,
            tips: Vec::new(),
        }
    }

    /// The text of a page that a reader sees.
    fn read(html: &str) -> String {
        let body = &html[html.find("<main>").unwrap()..html.find("<script>").unwrap()];
        let mut out = String::new();
        for part in body.split('<') {
            out += part.split_once('>').map_or(part, |p| p.1);
            out.push(' ');
        }
        out
    }

    /// The numbers in `text`, without the commas between thousands.
    fn numbers(text: &str) -> HashSet<String> {
        let mut text: Vec<char> = text.chars().collect();
        let digit = |c: Option<&char>| c.is_some_and(char::is_ascii_digit);
        for i in 1..text.len().saturating_sub(3) {
            if text[i] == ',' && digit(text.get(i - 1)) && (1..4).all(|k| digit(text.get(i + k))) {
                text[i] = '_';
            }
        }
        let text: String = text.into_iter().filter(|c| *c != '_').collect();
        text.split(|c: char| !c.is_ascii_digit() && c != '.')
            .map(|n| n.trim_matches('.').to_string())
            .filter(|n| !n.is_empty())
            .collect()
    }

    #[test]
    fn every_number_on_the_page_is_in_the_json() {
        let objects = [
            r#"{"shop": "a", "sum": "b"}"#,
            r#"{"shop": "a", "sum": "c"}"#,
        ];
        for (labels, answers) in [(true, ["yes", "no"]), (false, objects)] {
            for skip in [0, 1, 7] {
                let mut rows: Vec<Row> = (1..=1400)
                    .filter(|i| i % 9 != skip)
                    .map(|i| {
                        let right = answers[i % 2];
                        let given = answers[(i % 2 + usize::from(i % 11 == skip)) % 2];
                        row(i, &letters(i), right, given)
                    })
                    .collect();
                rows.truncate([rows.len(), 143, 12][skip.min(2)]);
                rows[1].in_training = true;
                rows[2].near = true;
                rows[3].question = rows[0].question.to_uppercase();
                rows[4].given = None;
                rows[4].sure = None;
                let train = answers.repeat(797);
                let (report, facts) = (report(&rows, &train), facts());
                let mut page = Page::new(&report, &facts);
                let text = read(&page.html());
                let json = numbers(&page.json().replace(',', " "));
                let missing: Vec<String> = numbers(&text).difference(&json).cloned().collect();
                assert!(missing.is_empty(), "{labels} {skip}: {missing:?}\n{text}");
                assert!(Json::parse(page.json().as_bytes()).is_ok());
                assert!(text.contains("left out here because"), "{text}");
                assert!(text.contains("nearly the same as one"), "{text}");
                assert!(
                    text.contains("same as one before and counts once"),
                    "{text}"
                );
            }
        }
    }

    #[test]
    fn a_page_says_no_more_than_was_measured() {
        let mut rows: Vec<Row> = (1..=200)
            .map(|i| row(i, &letters(i), "yes", if i == 7 { "no" } else { "yes" }))
            .collect();
        let mut facts = facts();
        let html = Page::new(&report(&rows, &["yes", "no"]), &facts).html();
        assert!(html.contains("got 199 of 200 right"), "{html}");
        assert!(html.contains("That is 99 percent."), "{html}");
        // The same text again is no more proof.
        for r in &mut rows {
            r.question = "the same".into();
        }
        let html = Page::new(&report(&rows, &["yes", "no"]), &facts).html();
        assert!(html.contains("<h1>The AI got 1 of 1 right"), "{html}");
        assert!(html.contains("<p>This text was kept back"), "{html}");
        assert!(
            html.contains("199 more texts are the same as one before"),
            "{html}"
        );
        // Nothing was asked, so there is no time and no cost.
        for r in &mut rows {
            (r.given, r.sure) = (None, None);
        }
        facts.measured.asked = 0;
        let report = report(&rows, &["yes", "no"]);
        let mut page = Page::new(&report, &facts);
        let html = page.html();
        for absent in ["Time and memory", "What a million", "What it can do"] {
            assert!(!html.contains(absent), "{absent}: {html}");
        }
        assert!(!page.json().contains("seconds"), "{}", page.json());
        assert_eq!(
            [0.0, 0.00321, 0.32, 5.04, 61.4].map(rounded),
            ["0", "0.0032", "0.32", "5.0", "61"]
        );
    }

    /// Only a plain method that does as well shows that the job needs no AI.
    #[test]
    fn a_tool_of_today_may_be_an_ai() {
        let rows = [row(1, "a", "yes", "yes"), row(2, "b", "no", "no")];
        let mut facts = facts();
        let need = "This job may not need an AI";
        let html = Page::new(&report(&rows, &["yes", "no"]), &facts).html();
        assert!(html.contains("No. The best other way has as many right.") && !html.contains(need));
        facts.other = None;
        let mut rows = rows;
        for r in &mut rows {
            r.words = Some((meaning(&r.right), 1.0));
        }
        let html = Page::new(&report(&rows, &["yes", "no"]), &facts).html();
        assert!(html.contains(need), "{html}");
        // One more right than that can be luck.
        rows[1].words = Some(("yes".into(), 1.0));
        let html = Page::new(&report(&rows, &["yes", "no"]), &facts).html();
        assert!(
            html.contains("Not for sure. ") && html.contains(need),
            "{html}"
        );
    }

    #[test]
    fn a_text_is_never_a_part_of_the_page() {
        let bad = "\"'><script>alert(document.title)</script><img src=x onerror=alert()>\u{0}";
        let rows = [row(1, bad, bad, bad), row(2, bad, bad, "no")];
        let (report, mut facts) = (report(&rows, &["yes", "no"]), facts());
        facts.command = bad.into();
        facts.other = Some(bad.into());
        facts.files[0].1 = bad.into();
        let html = Page::new(&report, &facts).html();
        assert!(
            !html.contains("<img") && !html.contains("alert()>"),
            "{html}"
        );
        assert_eq!(html.matches("<script").count(), 1);
        assert!(html.contains("&lt;img src=x onerror=alert()&gt;"), "{html}");
        let object = format!("{{\"a\": {}}}", quote(bad));
        let rows = [row(1, "b", &object, &object), row(2, "b", &object, "{}")];
        let html = Page::new(&self::report(&rows, &["yes"]), &facts).html();
        assert!(!html.contains("<img"), "{html}");
    }

    #[test]
    fn a_page_of_many_long_mistakes_is_small() {
        let long = "word ".repeat(400);
        let rows: Vec<Row> = (1..=2000)
            .map(|i| row(i, &(long.clone() + &letters(i)), "yes", &long))
            .collect();
        let (report, facts) = (report(&rows, &["yes", "no"]), facts());
        let mut page = Page::new(&report, &facts);
        let html = page.html();
        assert!((MOST / 2..=MOST).contains(&html.len()), "{}", html.len());
        assert!(html.contains(" of the 2,000 wrong answers. The others"));
    }
}
