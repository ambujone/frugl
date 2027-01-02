//! Two versions of a model on the same questions: which mistakes are gone,
//! which are new and whether the new version is better.
//!
//! Only the questions that one version has right and the other wrong tell the
//! two apart. If both were as good, each of those would go to either by the
//! toss of a coin (the sign test, here with the mid-p of Fagerland, Lydersen
//! and Laake 2013). The highest of many models looks good by luck, so each model
//! that is tried on the same test has to win by more than the one before it.

use super::page::day;
use super::report::{JUDGED, Row, SHOWN, UNASKED, brief, count, quoted, some};
use crate::right::{come_again, fields, meaning, value};
use crate::sha256;
use frugl_train::json::Json;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// The log in the folder of a version: a line for each model that was compared
/// with it. The folder of the new version gets a copy, as the next one has the
/// same test.
const LOG: &str = "compared.txt";

/// What a new log starts with.
const HEAD: &str = "\
# date | version | right answers | result | test | fingerprint of its model
# The highest of many looks good by luck, so each has to win by more than the one before it.
";

/// The name of the test of the rows that `frugl new` kept back.
const KEPT_BACK: &str = "kept-back rows";

/// The chance that a version which is only as good is called better: this for
/// the first model that is tried on a test and [`OTHERS`] / (k (k - 1)) for the
/// k-th, so that it is never more than 10 of 100 for all of them together.
const FIRST: f64 = 0.08;
const OTHERS: f64 = 0.02;

/// The same for one that is as good and called worse.
const WORSE: f64 = 0.05;

/// The gain that is worth a change, as a part of the questions. A new version
/// that cannot have this much is not better.
const GAIN: f64 = 0.03;

/// The fewest questions that tell two versions apart before one is called
/// better. Three of three come by luck in one of eight cases.
const FEWEST: usize = 5;

/// The test that can rule a gain out when fewer than [`FEWEST`] questions tell
/// the versions apart. In a smaller one they can look the same though one is
/// better.
const ENOUGH: usize = 100;

/// The standard deviations below which 95, 92 and 80 of 100 cases are.
const SD_95: f64 = 1.645;
const SD_92: f64 = 1.405;
const SD_80: f64 = 0.84;

/// The most questions that it says would settle the comparison.
const MOST: f64 = 20_000.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Verdict {
    Better,
    NotBetter,
    /// These questions cannot tell. About as many in all would, if both stay
    /// as good as on these.
    Unsure(Option<usize>),
}

/// The chance that one of two models that are as good wins this many of the
/// questions that tell them apart, or more. This many counts half (mid-p).
fn luck(won: usize, lost: usize) -> f64 {
    let n = won + lost;
    let mut chance = -(n as f64) * std::f64::consts::LN_2;
    let mut sum = 0.0;
    for k in (won + 1..=n).rev() {
        sum += chance.exp();
        chance += (k as f64 / (n - k + 1) as f64).ln();
    }
    sum + chance.exp() / 2.0
}

/// A chance as the part of 100 cases.
fn of_100(chance: f64) -> String {
    match 100.0 * chance {
        p if p < 0.01 => "under 0.01".into(),
        p if p < 1.0 => format!("{p:.2}"),
        p => format!("{p:.0}"),
    }
}

/// The chance to call the `tried`-th model on a test better by luck.
fn risk(tried: usize) -> f64 {
    match tried {
        0 | 1 => FIRST,
        k => OTHERS / (k * (k - 1)) as f64,
    }
}

/// Whether the new version is better if `tried` models were tried on this
/// test, with this one.
fn better(won: usize, lost: usize, tried: usize) -> bool {
    won > lost && won + lost >= FEWEST && luck(won, lost) <= risk(tried)
}

/// Whether the new version is worse by more than luck.
fn is_worse(won: usize, lost: usize) -> bool {
    lost > won && luck(lost, won) <= WORSE
}

/// Whether a gain of [`GAIN`] can be ruled out, or the new version is worse.
fn no_gain(won: usize, lost: usize, n: usize) -> bool {
    let shows = n >= ENOUGH || won + lost >= FEWEST;
    let (lead, apart, n) = (won as f64 - lost as f64, (won + lost) as f64, n as f64);
    let error = (apart + 1.0 - lead * lead / n).max(0.0).sqrt();
    shows && (lead + SD_95 * error) / n < GAIN || is_worse(won, lost)
}

/// What `n` questions say of which the new version alone has `won` right and
/// the old one alone `lost`.
fn verdict(won: usize, lost: usize, n: usize, tried: usize) -> Verdict {
    if n == 0 {
        return Verdict::Unsure(None);
    }
    if better(won, lost, tried) {
        return Verdict::Better;
    }
    if no_gain(won, lost, n) {
        return Verdict::NotBetter;
    }
    let (lead, apart) = (won as f64 - lost as f64, (won + lost) as f64);
    let settles = |n_then: f64| {
        let times = n_then / n as f64;
        if lead <= 0.0 {
            let then = |x: usize| (x as f64 * times).round() as usize;
            return no_gain(then(won), then(lost), n_then as usize);
        }
        // In 80 of 100 tests of this size the lead is at least this.
        let apart = apart * times;
        let least = lead * times - SD_80 * (apart - (lead * times).powi(2) / n_then).sqrt();
        let won = ((apart + least) / 2.0).max(0.0);
        better(won as usize, (apart - won).max(0.0).ceil() as usize, tried)
    };
    let mut then = n as f64;
    while then < MOST {
        then *= 1.05;
        if settles(then) {
            return Verdict::Unsure(Some((then as usize).next_multiple_of(10)));
        }
    }
    Verdict::Unsure(None)
}

/// How many more of 100 questions a new version has to get right so that `n`
/// questions show it in 80 of 100 cases. `None` if no gain is large enough.
pub fn sees(n: usize) -> Option<usize> {
    let shows = |gain: f64| {
        let apart = APART.max(gain);
        let need = SD_92 * apart.sqrt() + SD_80 * (apart - gain * gain).sqrt();
        let told = n as f64 * apart;
        let fewest = told - SD_80 * (told * (1.0 - apart)).sqrt();
        gain * (n as f64).sqrt() >= need && fewest >= FEWEST as f64
    };
    (1..=50).find(|&g| shows(g as f64 / 100.0))
}

/// The part of the questions on which one of two versions is right and the
/// other wrong. In the runs of examples/newer-model it is 0.07 to 0.36, with
/// 0.19 in the middle.
const APART: f64 = 0.2;

/// What kind of question `r` is and whether `answer` is right on it: its
/// label, or each field of a JSON object.
fn kinds(r: &Row, answer: Option<&str>) -> Vec<(String, bool)> {
    let Some(right) = fields(&r.right) else {
        return vec![(r.right.clone(), r.is_right(&answer.map(String::from)))];
    };
    let given = answer.and_then(fields).unwrap_or_default();
    let has = |name: &str| given.iter().find(|f| f.0 == name).map(|f| value(&f.1));
    (right.into_iter())
        .map(|(name, v)| (has(&name) == Some(value(&v)), name))
        .map(|(ok, name)| (name, ok))
        .collect()
}

/// The right answer of `r`, the one before and the one now, short enough for a
/// line. Of objects only the fields that differ.
fn differ(r: &Row) -> [String; 3] {
    let given = r.given.as_deref();
    let all = [Some(&r.right[..]), r.last.as_deref(), given];
    if let [Some(right), Some(last), Some(now)] = all.map(|a| a.and_then(fields)) {
        let of = |v: &[(String, Json)], name: &str| {
            let v = v.iter().find(|f| f.0 == name).map(|f| &f.1);
            match v {
                Some(Json::Str(text)) if text.is_empty() => "(nothing)".into(),
                Some(Json::Str(text) | Json::Num(text)) => text.clone(),
                Some(v) => value(v),
                None => "(left out)".into(),
            }
        };
        let same = |v: &[(String, Json)], name: &str| {
            let find = |v: &[(String, Json)]| v.iter().find(|f| f.0 == name).map(|f| value(&f.1));
            find(v) == find(&right)
        };
        let names: Vec<&str> = (right.iter().map(|f| &f.0[..]))
            .filter(|n| !same(&last, n) || !same(&now, n))
            .collect();
        if !names.is_empty() {
            return [&right, &last, &now].map(|v| {
                let parts: Vec<String> = (names.iter())
                    .map(|n| format!("{n} {}", of(v, n)))
                    .collect();
                brief(&parts.join(", "))
            });
        }
    }
    all.map(|a| a.map_or(UNASKED.into(), brief))
}

/// The kinds of questions on which the new version lost some answers, the
/// worst first, with how many it lost and won.
fn worse(both: &[&Row]) -> Vec<(String, usize, usize)> {
    let rights: Vec<&str> = both.iter().map(|r| r.right.as_str()).collect();
    if !rights.iter().all(|r| fields(r).is_some()) && !come_again(&rights) {
        return Vec::new();
    }
    let mut all: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for r in both {
        let now = kinds(r, r.given.as_deref());
        for ((name, is), (_, was)) in now.into_iter().zip(kinds(r, r.last.as_deref())) {
            let of = all.entry(name).or_default();
            of.0 += usize::from(was && !is);
            of.1 += usize::from(is && !was);
        }
    }
    let mut all: Vec<_> = (all.into_iter())
        .filter(|(_, (lost, _))| *lost > 0)
        .map(|(name, (lost, won))| (name, lost, won))
        .collect();
    all.sort_by_key(|(_, lost, won)| *won as isize - *lost as isize);
    all
}

/// The labels with too few questions to say that a version is better on them.
fn thin(both: &[&Row]) -> Vec<String> {
    let rights: Vec<&str> = both.iter().map(|r| r.right.as_str()).collect();
    if !come_again(&rights) {
        return Vec::new();
    }
    let mut all: BTreeMap<String, (&str, usize)> = BTreeMap::new();
    for right in rights {
        all.entry(meaning(right)).or_insert((right, 0)).1 += 1;
    }
    (all.into_values())
        .filter(|(_, n)| *n < JUDGED)
        .map(|(label, _)| quoted(label))
        .collect()
}

/// Compares the version in the folder `new` with the one in `old`, writes the
/// result to the log and gives the text to print. `test` is the file of
/// `--test`, if the questions are not those that both kept back, and `model`
/// the SHA-256 of the file of the new model.
pub fn compare(rows: &[Row], new: &Path, old: &Path, test: Option<&Path>, model: &str) -> String {
    let asked: String = (rows.iter())
        .map(|r| format!("{}\0{}\0", r.question, r.right))
        .collect();
    let kind = if test.is_some() { "file" } else { KEPT_BACK };
    let asked = sha256::text(&asked);
    let test = format!("{kind} {asked:.8}");
    let model = &model[..8];
    let path = old.join(LOG);
    let mut log = std::fs::read_to_string(&path).unwrap_or_default();
    let (tried, logged) = place(&log, &test, model);
    let found = against(rows, &old.display().to_string(), tried);
    if logged || found.of == 0 {
        return found.text;
    }
    let name = |dir: &Path| {
        let dir = dir.canonicalize().unwrap_or(dir.into());
        dir.file_name()
            .map_or(String::new(), |n| n.to_string_lossy().into())
    };
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let [right, before] = found.right;
    if log.is_empty() {
        log += HEAD;
    }
    log += &format!(
        "{} | {} | {right} of {} right, {} has {before} | {} | {test} | {model}\n",
        day(now.map_or(0, |d| d.as_secs())),
        name(new),
        found.of,
        name(old),
        match found.verdict {
            Verdict::Better => "better",
            Verdict::NotBetter => "not better",
            Verdict::Unsure(_) => "cannot tell",
        }
    );
    let mut text = found.text;
    // The log of the new version may know of models that this one does not.
    let copy = new.join(LOG);
    let own = std::fs::read_to_string(&copy).unwrap_or_default();
    let more = own.lines().filter(|l| !log.lines().any(|old| old == *l));
    let all: String = log.lines().chain(more).flat_map(|l| [l, "\n"]).collect();
    let written = std::fs::write(&path, &log).and_then(|()| std::fs::write(&copy, all));
    match written {
        Ok(()) => text += &format!("Each comparison is in {}.\n", path.display()),
        Err(e) => {
            text += &format!(
                "The next model on this test will not know of this one, as frugl cannot write {}: \
                 {e}\n",
                path.display()
            );
        }
    }
    text
}

/// Which model on the test `test` this is, by the log, and whether the log has
/// this very comparison. A model that is scored again keeps its place. The
/// kept-back rows stay one test when rows join them. The files of `--test`
/// count as one too, as a file may have grown.
fn place(log: &str, test: &str, model: &str) -> (usize, bool) {
    let same = |t: &str| t.starts_with(KEPT_BACK) == test.starts_with(KEPT_BACK);
    let (mut tried, mut logged) = (Vec::new(), false);
    for line in log.lines().filter(|l| !l.starts_with('#')) {
        let mut parts = line.rsplit(" | ");
        let (Some(m), Some(t)) = (parts.next(), parts.next()) else {
            continue;
        };
        if same(t) {
            logged |= (t, m) == (test, model);
            if !tried.contains(&m) {
                tried.push(m);
            }
        }
    }
    let at = tried.iter().position(|m| *m == model);
    (at.unwrap_or(tried.len()) + 1, logged)
}

/// What [`against`] found.
struct Compared {
    text: String,
    /// The right answers of the new version and of the old one, and how many
    /// questions neither learned.
    right: [usize; 2],
    of: usize,
    verdict: Verdict,
}

/// The answers of `rows` next to those of the version `dir`: which of its
/// mistakes are gone, which are still there and which are new. This is the
/// `tried`-th model on this test.
fn against(rows: &[Row], dir: &str, tried: usize) -> Compared {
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
        return Compared {
            text: s,
            right: [0, 0],
            of: 0,
            verdict: verdict(0, 0, 0, tried),
        };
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
    let right = [count(&now), count(&before)];
    s += &format!(
        "Next to the last version in {dir}: {} of {n} right now and {} before\n\
         Old mistakes: {} fixed and {} still there. New mistakes: {}.\n",
        right[0],
        right[1],
        fixed.len(),
        still.len(),
        new.len()
    );
    let kinds = worse(&both);
    if !kinds.is_empty() {
        let what = match fields(&both[0].right) {
            Some(_) => "field",
            None => "right answer",
        };
        s += &format!("Where it lost answers, by {what}:\n");
        for (name, lost, won) in kinds.iter().take(SHOWN) {
            s += &format!("  {}: {lost} lost, {won} won\n", brief(name));
        }
        if kinds.len() > SHOWN {
            s += &format!("  and {} more kinds\n", kinds.len() - SHOWN);
        }
    }
    let verdict = verdict(fixed.len(), new.len(), n, tried);
    for (what, some) in [("new", &new), ("still there", &still)] {
        for r in some.iter().take(SHOWN) {
            let [right, before, now] = differ(r);
            s += &format!(
                "  {what}: {}\n    right: {right}, before: {before}, now: {now}\n",
                brief(&r.question)
            );
        }
        if some.len() > SHOWN {
            s += &format!("  and {} more. -o FILE writes all\n", some.len() - SHOWN);
        }
    }
    let lead = right[0] as isize - right[1] as isize;
    s += &match verdict {
        Verdict::Better => {
            format!(
                "Better on the whole test: the new version has {lead} more right. The rule puts \
                 luck in the questions at {} of 100 and says better up to {}.{}\n",
                of_100(luck(fixed.len(), new.len())),
                of_100(risk(tried)),
                match thin(&both) {
                    few if few.is_empty() => String::new(),
                    few => format!(
                        " It cannot tell for {}, with fewer than {JUDGED} questions each.",
                        some(&few)
                    ),
                }
            )
        }
        Verdict::NotBetter => {
            let has = match lead {
                1.. => format!("the new version has {lead} more right"),
                0 => "both have as many right".to_string(),
                _ => format!("the new version has {} fewer right", -lead),
            };
            let why = match is_worse(fixed.len(), new.len()) {
                true => "that is more than luck".to_string(),
                false => format!("the test rules out a gain of {} of 100", of_100(GAIN)),
            };
            format!("Not better: {has} and {why}, so keep {dir}.\n")
        }
        Verdict::Unsure(all) => {
            let so = match lead {
                1.. => format!("{lead} more right can be luck"),
                0 => "both have as many right".to_string(),
                _ => format!("{} fewer right can be luck", -lead),
            };
            let settles = match all {
                Some(all) if lead > 0 => {
                    format!(" A test of about {all} questions would settle it.")
                }
                Some(all) => format!(
                    " A test of about {all} questions would show if it can be better at all."
                ),
                None => " The two are too close for a test to settle it.".to_string(),
            };
            format!("Cannot tell yet: {so}, so keep {dir}.{settles}\n")
        }
    };
    if tried > 1 && !matches!(verdict, Verdict::NotBetter) {
        s += &format!(
            "This is model {tried} on the same test. The highest of many looks good by luck, so each \
             has to win by more than the one before it.\n"
        );
    }
    Compared {
        text: s,
        right,
        of: n,
        verdict,
    }
}

#[cfg(test)]
mod tests {
    use super::super::report::tests::row;
    use super::*;
    use frugl_train::Rng;

    /// `now` and `before` have a letter for each question: `y` for a right
    /// answer, `n` for a wrong one and `-` for a question that was learned.
    fn versions(now: &str, before: &str, tried: usize) -> Compared {
        let rows: Vec<Row> = (now.chars().zip(before.chars()).enumerate())
            .map(|(i, (now, before))| {
                let answer = |c| if c == 'y' { "a" } else { "b" };
                let mut r = row(i + 1, "a", answer(now), "");
                r.last = (before != '-').then(|| answer(before).to_string());
                r
            })
            .collect();
        against(&rows, "old", tried)
    }

    #[test]
    fn says_which_mistakes_are_gone_and_which_are_new() {
        let s = versions("yyyyyyynn", "nnnnnnyyn", 1).text;
        assert_eq!(
            s,
            "Next to the last version in old: 7 of 9 right now and 2 before\n\
             Old mistakes: 6 fixed and 1 still there. New mistakes: 1.\n\
             Where it lost answers, by right answer:\n  a: 1 lost, 6 won\n  \
             new: q8\n    right: a, before: a, now: b\n  \
             still there: q9\n    right: a, before: b, now: b\n\
             Better on the whole test: the new version has 5 more right. The rule puts luck in \
             the questions at 4 of 100 and says better up to 8.\n"
        );
        // It is not said to be better on a label that the test hardly asks.
        let mut rows: Vec<Row> = (1..=20).map(|i| row(i, "a", "a", "")).collect();
        rows[0].right = "rare".into();
        rows.iter_mut().for_each(|r| r.last = Some("b".into()));
        let s = against(&rows, "old", 1).text;
        let end = " up to 8. It cannot tell for \"rare\", with fewer than 5 questions each.\n";
        assert!(
            s.contains("Better on the whole test: ") && s.ends_with(end),
            "{s}"
        );
        let few = versions("yynn", "nnnn", 1).text;
        assert!(few.contains(
            "\nCannot tell yet: 2 more right can be luck, so keep old. A test of about "
        ));
        let worse = versions("nnnnnn", "yyyyyy", 1);
        assert_eq!(worse.verdict, Verdict::NotBetter);
        assert!(worse.text.contains("and 1 more. -o FILE writes all"));
        let end = "Not better: the new version has 6 fewer right and that is more than luck, so keep \
                   old.\n";
        assert!(worse.text.ends_with(end), "{}", worse.text);
        let learned = versions("yy", "-n", 1).text;
        assert!(learned.starts_with("One of the two versions learned 1 of the 2 "));
        assert!(learned.contains(" 1 of 1 right now and 0 before\n"));
        assert!(!versions("yy", "--", 1).text.contains("Next to"));
        let mut again: Vec<Row> = (1..=5).map(|i| row(i, "a", "a", "")).collect();
        for r in &mut again {
            (r.question, r.last) = ("the same".into(), Some("b".into()));
        }
        assert_eq!(against(&again, "old", 1).of, 1);
    }

    /// A field that the new version lost is named, though the whole answer
    /// was wrong before too.
    #[test]
    fn a_field_that_got_worse_is_named() {
        let mut r = row(
            1,
            r#"{"shop":"Aldi","total":3}"#,
            r#"{"shop":"Lidl","total":3}"#,
            "",
        );
        r.last = Some(r#"{"shop":"aldi","total":4}"#.into());
        assert_eq!(worse(&[&r]), [("shop".to_string(), 1, 0)]);
        let s = against(&[r], "old", 1).text;
        assert!(s.contains("Where it lost answers, by field:\n  shop: 1 lost, 0 won\n"));
        let line =
            "right: shop Aldi, total 3, before: shop aldi, total 4, now: shop Lidl, total 3\n";
        assert!(s.contains(line), "{s}");
    }

    #[test]
    fn each_model_on_the_same_test_has_to_win_by_more() {
        assert!((luck(5, 0) - 0.5f64.powi(6)).abs() < 1e-12);
        assert!((luck(4, 4) - 0.5).abs() < 1e-12);
        assert_eq!(verdict(20, 9, 300, 1), Verdict::Better);
        assert!(matches!(verdict(20, 9, 300, 3), Verdict::Unsure(Some(_))));
        // Many questions with a small difference rule a gain out.
        assert_eq!(verdict(10, 10, 1000, 1), Verdict::NotBetter);
        assert!(matches!(verdict(1, 1, 20, 1), Verdict::Unsure(Some(_))));
        assert_eq!(verdict(0, 0, 0, 1), Verdict::Unsure(None));
        let s = versions(&"y".repeat(9), &"n".repeat(9), 2).text;
        assert!(s.contains("This is model 2 on the same test."), "{s}");
        assert!(
            s.contains(" luck in the questions at 0.10 of 100 and says better up to 1.\n"),
            "{s}"
        );
    }

    /// Of equal models each is taken by luck in about 8 of 100 cases and
    /// any of ten in at most 10 of 100.
    #[test]
    fn equal_models_seldom_look_better() {
        let mut rng = Rng(3);
        let (mut first, mut any) = (0, 0);
        const TIMES: usize = 4000;
        for _ in 0..TIMES {
            let taken = (1..=10).position(|tried| {
                let (mut won, mut lost) = (0, 0);
                for _ in 0..300 {
                    let x = rng.uniform();
                    won += usize::from(x < 0.08);
                    lost += usize::from(x > 0.92);
                }
                verdict(won, lost, 300, tried) == Verdict::Better
            });
            first += usize::from(taken == Some(0));
            any += usize::from(taken.is_some());
        }
        assert!(first * 100 <= 9 * TIMES, "{first}");
        assert!(any * 100 <= 11 * TIMES, "{any}");
    }

    /// Few answers that differ show nothing, for or against the new version.
    #[test]
    fn a_few_questions_do_not_decide() {
        for (won, lost, n) in [(3, 0, 3), (4, 0, 15), (0, 0, 55), (0, 0, 99), (1, 2, 60)] {
            let found = verdict(won, lost, n, 1);
            assert!(matches!(found, Verdict::Unsure(_)), "{won} {lost} {n}");
        }
        assert_eq!(verdict(5, 0, 15, 1), Verdict::Better);
        assert_eq!(verdict(0, 0, 100, 1), Verdict::NotBetter);
        assert_eq!(verdict(0, 4, 15, 1), Verdict::NotBetter);
    }

    /// The line says why a version with more right answers is not better.
    #[test]
    fn not_better_says_why() {
        let (won, lost, same) = (20, 12, 968);
        let now = "y".repeat(won) + &"n".repeat(lost) + &"y".repeat(same);
        let before = "n".repeat(won) + &"y".repeat(lost + same);
        let s = versions(&now, &before, 1).text;
        let end = "Not better: the new version has 8 more right and the test rules out a gain of \
                   3 of 100, so keep old.\n";
        assert!(s.ends_with(end), "{s}");
    }

    /// The log counts the models on a test and knows one that is scored again,
    /// also when the file of the test has grown.
    #[test]
    fn the_log_counts_the_models_on_a_test() {
        let line = |test: &str, model: &str| format!("2026-12-31 | a | b | c | {test} | {model}\n");
        let own = |hash: &str| format!("{KEPT_BACK} {hash}");
        assert_eq!(place(HEAD, &own("1"), "x"), (1, false));
        let log =
            HEAD.to_string() + &line(&own("1"), "x") + &line("file 2", "y") + &line(&own("3"), "z");
        assert_eq!(place(&log, &own("4"), "new"), (3, false));
        assert_eq!(place(&log, &own("3"), "z"), (2, true));
        assert_eq!(place(&log, &own("4"), "z"), (2, false));
        assert_eq!(place(&log, "file 2", "new"), (2, false));
        assert_eq!(place(&log, "file 5", "y"), (1, false));
        let log = log + &line("file 5", "y");
        assert_eq!(place(&log, "file 5", "new"), (2, false));
    }

    #[test]
    fn a_larger_test_sees_a_smaller_gain() {
        let gains = [20, 80, 300, 1000].map(|n| sees(n).unwrap());
        assert!(gains.is_sorted_by(|a, b| a > b), "{gains:?}");
        assert_eq!(sees(3), None);
        // At least 5 of the questions have to tell the two apart.
        assert_eq!([12, 20, 40].map(sees), [None, Some(34), Some(16)]);
    }
}
