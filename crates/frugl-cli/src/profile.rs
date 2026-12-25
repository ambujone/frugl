//! The table of `frugl train --profile`: which lines of the program take the
//! time of a step.
//!
//! A kernel computes the ops of one line or of several. The time of a kernel
//! that joins lines cannot be split, so its row names all of them.

use crate::list;
use frugl_front::line_col;
use frugl_ir::{Phase, Span};
use frugl_train::Spent;
use std::collections::HashMap;
use std::fmt::Write;
use std::time::Duration;

/// The most rows of lines. The rest of the step is one more row.
const ROWS: usize = 10;

/// The times of some lines: forward, backward and update.
type Times = [Duration; 3];

/// The table for the program `src`, whose step takes the times `spent`.
pub fn table(src: &str, spent: &[Spent]) -> String {
    let mut rows: HashMap<Vec<usize>, Times> = HashMap::new();
    let mut outside = Duration::ZERO;
    for s in spent {
        let column = match s.phase {
            None => {
                outside += s.time;
                continue;
            }
            Some(Phase::Forward) => 0,
            Some(Phase::Backward | Phase::Recompute) => 1,
            Some(Phase::Update) => 2,
        };
        let line = |s: &Span| line_col(src, s.lo as usize).0;
        let mut lines: Vec<usize> = s.spans.iter().map(line).collect();
        lines.sort();
        lines.dedup();
        rows.entry(lines).or_default()[column] += s.time;
    }
    let sum = |t: &Times| t.iter().sum::<Duration>();
    let total = outside + rows.values().map(sum).sum::<Duration>();
    // What belongs to no line goes to the rest.
    let mut rest = rows.remove(&Vec::new()).unwrap_or_default();
    let mut rows: Vec<(Vec<usize>, Times)> = rows.into_iter().collect();
    rows.sort_by(|a, b| sum(&b.1).cmp(&sum(&a.1)).then_with(|| a.0.cmp(&b.0)));
    for (_, t) in rows.drain(ROWS.min(rows.len())..) {
        (rest.iter_mut().zip(t)).for_each(|(r, t)| *r += t);
    }
    let ms = |t: Duration| format!("{:.2}", 1000.0 * t.as_secs_f64());
    let share = |t: Duration| {
        let share = t.as_secs_f64() / total.as_secs_f64().max(f64::MIN_POSITIVE);
        format!("{:5.1}%", 100.0 * share)
    };
    let mut out = format!(
        "where the {} ms of a training step go:\n share   forward  backward    update  (ms)\n",
        ms(total)
    );
    let items = items(src);
    let named = rows.iter().map(|(lines, t)| (place(src, &items, lines), t));
    for (place, t) in named.chain([("everything else".to_string(), &rest)]) {
        out += &share(sum(t));
        for t in t {
            let cell = if t.is_zero() { String::new() } else { ms(*t) };
            write!(out, "{cell:>10}").unwrap();
        }
        writeln!(out, "  {place}").unwrap();
    }
    let (share, ms) = (share(outside), ms(outside));
    write!(out, "{share}{:30}  outside the program, {ms} ms", "").unwrap();
    out
}

/// The first line of each item of the program and its name, in order.
fn items(src: &str) -> Vec<(usize, String)> {
    let items = frugl_front::parse(src).map_or(Vec::new(), |p| p.items);
    let names = items.iter().map(|i| i.name());
    names
        .map(|n| (line_col(src, n.span.lo as usize).0, n.name.clone()))
        .collect()
}

/// `line 41, attention: ` and the text of the line, or `lines 33-35 and 39,
/// layernorm and gelu`.
fn place(src: &str, items: &[(usize, String)], lines: &[usize]) -> String {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut names: Vec<&str> = Vec::new();
    for &l in lines {
        match ranges.last_mut() {
            Some((_, end)) if *end + 1 == l => *end = l,
            _ => ranges.push((l, l)),
        }
        let item = items.iter().take_while(|i| i.0 <= l).last();
        if let Some((_, name)) = item
            && !names.contains(&name.as_str())
        {
            names.push(name);
        }
    }
    let names = list(&names);
    if let [l] = lines {
        let text = src.lines().nth(l - 1).unwrap_or_default();
        let code = text.split("//").next().unwrap_or_default();
        let code: Vec<&str> = code.split_whitespace().collect();
        return format!("line {l}, {names}: {}", code.join(" "));
    }
    let range = |&(a, b): &(usize, usize)| match a == b {
        true => a.to_string(),
        false => format!("{a}-{b}"),
    };
    let ranges: Vec<String> = ranges.iter().map(range).collect();
    let ranges: Vec<&str> = ranges.iter().map(String::as_str).collect();
    format!("lines {}, {names}", list(&ranges))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program with `n` functions of two lines each.
    fn program(n: usize) -> String {
        (0..n)
            .map(|i| format!("fn f{i}(x: f32[2]) -> f32[2] {{\n  return x; }} // same\n"))
            .collect()
    }

    /// A kernel of `ms` milliseconds that computes `lines` of `src`.
    fn kernel(src: &str, lines: &[usize], phase: Option<Phase>, ms: u64) -> Spent {
        let start = |l: &usize| {
            let before = src.split_inclusive('\n').take(l - 1);
            let lo = before.map(str::len).sum::<usize>() as u32;
            Span {
                file: 0,
                lo,
                hi: lo + 1,
            }
        };
        Spent {
            spans: lines.iter().map(start).collect(),
            phase,
            time: Duration::from_millis(ms),
        }
    }

    #[test]
    fn joined_lines_share_a_row() {
        let src = program(3);
        let [forward, backward, recompute, update] = [
            Phase::Forward,
            Phase::Backward,
            Phase::Recompute,
            Phase::Update,
        ]
        .map(Some);
        let spent = [
            kernel(&src, &[], forward, 3),
            kernel(&src, &[], None, 2),
            kernel(&src, &[2], forward, 10),
            kernel(&src, &[2], backward, 20),
            kernel(&src, &[2], recompute, 5),
            kernel(&src, &[1, 2, 6], backward, 40),
            kernel(&src, &[3, 4], update, 20),
        ];
        let want = "\
where the 100.00 ms of a training step go:
 share   forward  backward    update  (ms)
 40.0%               40.00            lines 1-2 and 6, f0 and f2
 35.0%     10.00     25.00            line 2, f0: return x; }
 20.0%                         20.00  lines 3-4, f1
  3.0%      3.00                      everything else
  2.0%                                outside the program, 2.00 ms";
        assert_eq!(table(&src, &spent), want);
    }

    #[test]
    fn small_rows_are_one_row() {
        let src = program(15);
        let spent: Vec<Spent> = (1..=15)
            .map(|i| kernel(&src, &[2 * i], Some(Phase::Forward), i as u64))
            .collect();
        let table = table(&src, &spent);
        let rows: Vec<&str> = table.lines().skip(2).collect();
        assert_eq!(rows.len(), ROWS + 2);
        assert!(rows[0].contains("  line 30, f14: "), "{table}");
        assert!(rows[ROWS - 1].contains("  line 12, f5: "), "{table}");
        // The lines of 1 to 5 ms of 120 ms.
        assert!(rows[ROWS].starts_with(" 12.5%     15.00"), "{table}");
    }

    /// The table in the guide names lines of the tiny example.
    #[test]
    fn the_guide_shows_the_example() {
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let guide = include_str!("../../../docs/guide.md");
        let (_, guide) = guide.split_once("ms of a training step go:").unwrap();
        let (table, _) = guide.split_once("everything else").unwrap();
        let mut rows = 0;
        for row in table.lines().filter(|l| l.contains("  line")) {
            let shown = &row[row.find("  line").unwrap() + 2..];
            let numbers = shown.split_once(',').unwrap().0;
            let mut lines = Vec::new();
            for part in numbers.split([' ', ',']) {
                let ends: Vec<usize> = part.split('-').filter_map(|n| n.parse().ok()).collect();
                if let (Some(&first), Some(&last)) = (ends.first(), ends.last()) {
                    lines.extend(first..=last);
                }
            }
            assert_eq!(place(src, &items(src), &lines), shown);
            rows += 1;
        }
        assert!(rows > 1, "{table}");
    }
}
