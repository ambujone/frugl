//! `frugl score --wrong P`: how many texts a model may answer alone if at
//! most P of 100 of those answers may be wrong. The other texts go to a person.
//!
//! The rows kept back show how often the model is wrong above each of
//! [`CUTS`] cut-offs. The exact bound of Clopper and Pearson (1934) turns each
//! count into the most that can be wrong on new texts. Each cut-off gets the
//! same part of the risk (Bonferroni), so all bounds hold together and one
//! may be picked after a look at them.

use super::report::chance;
use std::fmt::Write;

/// The cut-offs: those that let about 10, 20 .. 100 of 100 texts through. More
/// of them would leave less risk for each.
const CUTS: usize = 10;

/// The chance that one of the bounds does not hold.
pub const RISK: f64 = 0.1;

/// The most times as many rows that the report asks for if some were wrong.
const MORE: usize = 50;

/// What a model does on the texts that it is surer of than `above`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    pub above: f64,
    pub alone: usize,
    pub wrong: usize,
    /// The largest share of wrong answers on new texts.
    pub at_most: f64,
}

/// The share of wrong answers that `wrong` of `n` leaves possible: with a
/// larger one so few would come with a chance below a part of [`RISK`].
fn at_most(wrong: usize, n: usize) -> f64 {
    if wrong >= n {
        return 1.0;
    }
    let (mut low, mut high) = (wrong as f64 / n as f64, 1.0);
    for _ in 0..50 {
        let share = (low + high) / 2.0;
        match chance(wrong, n, share) > RISK / CUTS as f64 {
            true => low = share,
            false => high = share,
        }
    }
    high
}

/// The cut-offs for rows with how `sure` the model is of its answer, from 0,
/// and whether that is right. A row of 0 always goes to a person.
pub fn cuts(rows: &[(f64, bool)]) -> Vec<Cut> {
    let mut order: Vec<f64> = rows.iter().map(|r| r.0).collect();
    order.sort_by(|a, b| b.total_cmp(a));
    let mut cuts: Vec<Cut> = Vec::new();
    for part in 1..=CUTS {
        // The row at the cut-off sets it, so it does not count itself.
        let above = match part {
            CUTS => 0.0,
            _ => order.get(rows.len() * part / CUTS).copied().unwrap_or(0.0),
        };
        let over = || rows.iter().filter(|r| r.0 > above);
        let (alone, wrong) = (over().count(), over().filter(|r| !r.1).count());
        if alone > cuts.last().map_or(0, |c| c.alone) {
            cuts.push(Cut {
                above,
                alone,
                wrong,
                at_most: at_most(wrong, alone),
            });
        }
    }
    cuts
}

/// The cut-off that lets the most through with at most `wrong` of 100 wrong.
pub fn best(cuts: &[Cut], wrong: f64) -> Option<Cut> {
    let holds = |c: &&Cut| c.at_most * 100.0 <= wrong;
    cuts.iter().rev().find(holds).copied()
}

/// `part` of `n` in whole parts of 100, never more than it is.
fn of_100(part: usize, n: usize) -> usize {
    part * 100 / n.max(1)
}

/// How many times as many rows would keep the promise if the model stays as
/// good as on these. `None` if it is wrong too often.
pub fn needed(cuts: &[Cut], wrong: f64) -> Option<usize> {
    // The same rows again and again stand for more rows like these.
    // The same as at_most() up to `wrong`, without a search for each.
    let holds = |times: usize| {
        let few = |c: &Cut| chance(c.wrong * times, c.alone * times, wrong / 100.0);
        cuts.iter().any(|c| few(c) <= RISK / CUTS as f64)
    };
    // No wrong answer among m leaves a share p possible until (1 - p)^m is as
    // small as the risk, however many rows that takes.
    let clean = cuts.iter().rfind(|c| c.wrong == 0).map(|c| {
        let rows = (RISK / CUTS as f64).ln() / (1.0 - wrong / 100.0).ln();
        (rows / c.alone as f64).ceil() as usize
    });
    (2..=MORE).find(|&t| holds(t)).or(clean)
}

/// What to do as no cut-off keeps the promise on the `n` rows.
fn not_enough(cuts: &[Cut], n: usize, wrong: f64) -> String {
    if cuts.is_empty() {
        return "Not enough data: none of these rows is one that the model can read and did not \
                learn, so every text goes to a person. Give it new ones with --test FILE."
            .into();
    }
    match needed(cuts, wrong) {
        Some(times) => format!(
            "Not enough data to promise that at most {wrong} of 100 are wrong, so every text goes \
             to a person. If it stays as good as on these {n} rows it takes about {}: --test FILE \
             scores rows of your own.",
            n * times
        ),
        None => format!(
            "It is wrong too often to promise that at most {wrong} of 100 are, even where it is \
             surest, so every text goes to a person. More examples to learn from can change that."
        ),
    }
}

/// The report on the rows of a model and, if words were counted, on the same
/// rows of that plain method. Also the cut-off that keeps the promise.
pub fn report(
    rows: &[(f64, bool)],
    words: Option<&[(f64, bool)]>,
    wrong: f64,
) -> (String, Option<Cut>) {
    let n = rows.len();
    let cuts = cuts(rows);
    let mut s =
        format!("\nWhat it can answer alone, from {n} different rows that it did not learn:\n");
    let best = best(&cuts, wrong);
    // Writing to a string cannot fail.
    let _ = write(&mut s, (&cuts, best), words, n, wrong);
    (s, best)
}

fn write(
    s: &mut String,
    (cuts, best): (&[Cut], Option<Cut>),
    words: Option<&[(f64, bool)]>,
    n: usize,
    wrong: f64,
) -> std::fmt::Result {
    match best {
        Some(c) => {
            let alone = of_100(c.alone, n);
            writeln!(
                s,
                "It answers {alone} of 100 texts alone and at most {wrong} of 100 of those are \
                 wrong. The other {} go to a person.",
                100 - alone
            )?;
            // The next line of the table says what it costs to let more through.
            let next = (cuts.iter())
                .filter(|m| of_100(m.alone, n) > alone)
                .min_by(|a, b| a.at_most.total_cmp(&b.at_most));
            if let Some(m) = next {
                writeln!(
                    s,
                    "With --wrong {} it answers {} more of 100 alone.",
                    (m.at_most * 100.0).ceil(),
                    of_100(m.alone, n) - alone
                )?;
            }
        }
        None => writeln!(s, "{}", not_enough(cuts, n, wrong))?,
    }
    if let Some(words) = words {
        match self::best(&self::cuts(words), wrong) {
            Some(c) => writeln!(
                s,
                "Counting words, without a model: {} of 100 with the same promise.",
                of_100(c.alone, n)
            )?,
            None => writeln!(s, "Counting words, without a model, cannot promise that.")?,
        }
    }
    writeln!(s, "\n  alone      wrong here   at most wrong on new texts")?;
    for c in cuts {
        writeln!(
            s,
            "  {:>3} of 100  {:>11}  {:>5.1} of 100{}",
            of_100(c.alone, n),
            format!("{} of {}", c.wrong, c.alone),
            (c.at_most * 1000.0).ceil() / 10.0,
            match best == Some(*c) {
                true => "  <",
                false => "",
            }
        )?;
    }
    writeln!(
        s,
        "All lines hold together with {:.0}% confidence (Clopper-Pearson bounds with Bonferroni) \
         for new texts of the same kind as these rows. Score your newest rows now and then to \
         see that they still are.",
        (1.0 - RISK) * 100.0
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bounds of scipy.stats.beta.ppf(0.99, wrong + 1, n - wrong).
    #[test]
    fn the_bounds_are_those_of_clopper_and_pearson() {
        for (wrong, n, want) in [
            (0, 90, 0.04988149),
            (3, 200, 0.04934831),
            (28, 900, 0.04735207),
            (700, 5000, 0.15180104),
            (0, 1, 0.99),
            (5, 5, 1.0),
        ] {
            let got = at_most(wrong, n);
            assert!((got - want).abs() < 1e-6, "{wrong} of {n}: {got}");
        }
    }

    #[test]
    fn a_cut_off_lets_the_surest_through() {
        // The 100 least sure of 1,000 are wrong.
        let rows: Vec<(f64, bool)> = (0..1000).map(|i| (1.0 + i as f64, i >= 100)).collect();
        let c = cuts(&rows);
        assert_eq!(c.len(), CUTS);
        assert_eq!((c[0].alone, c[0].above), (100, 900.0));
        assert_eq!((c[8].alone, c[8].wrong), (900, 0));
        assert_eq!((c[9].alone, c[9].wrong), (1000, 100));
        assert_eq!(best(&c, 5.0), Some(c[8]));
        assert_eq!(best(&c, 20.0), Some(c[9]));
        let (text, cut) = report(&rows, Some(&rows), 5.0);
        assert_eq!(cut, Some(c[8]));
        assert!(text.contains("It answers 90 of 100 texts alone"), "{text}");
        assert!(
            text.contains("With --wrong 13 it answers 10 more"),
            "{text}"
        );
        assert!(text.contains("without a model: 90 of 100"), "{text}");
    }

    #[test]
    fn rows_that_say_nothing_promise_nothing() {
        // 20 right answers rule out no more than 1 wrong one in 5.
        let few = report(&[(0.9, true); 20], None, 5.0).0;
        assert!(few.contains("Not enough data"), "{few}");
        assert!(few.contains("it takes about 100: --test"), "{few}");
        let one = report(&[(0.9, true)], None, 5.0).0;
        assert!(one.contains("it takes about 90: --test"), "{one}");
        let bad: Vec<(f64, bool)> = (0..500).map(|i| (1.0 + i as f64, i % 5 > 0)).collect();
        let bad = report(&bad, None, 5.0).0;
        assert!(bad.contains("wrong too often"), "{bad}");
        // Texts that the model cannot read are never answered.
        assert!(cuts(&[(0.0, false); 50]).is_empty());
        assert!(cuts(&[]).is_empty());
        for none in [&[][..], &[(0.0, false); 50]] {
            let (text, cut) = report(none, None, 5.0);
            assert!(
                text.contains("Not enough data: none of these rows"),
                "{text}"
            );
            assert_eq!(cut, None);
        }
    }

    /// A model that is wrong on 6 of 100 whatever it is surer of keeps no
    /// promise of 5. Of 400 files of 300 rows at most 1 in 10 may say so.
    #[test]
    fn the_promise_is_broken_less_often_than_it_says() {
        let mut rng = frugl_train::Rng(7);
        let mut broken = 0;
        for _ in 0..400 {
            let rows: Vec<(f64, bool)> = (0..300)
                .map(|_| (rng.uniform() + 0.001, rng.uniform() >= 0.06))
                .collect();
            broken += usize::from(best(&cuts(&rows), 5.0).is_some());
        }
        assert!(broken <= 40, "{broken} of 400");
    }
}
