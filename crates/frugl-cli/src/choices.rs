//! The few plans of a step that are worth having, side by side, each with the
//! options that train with it.

use crate::plan::fit_run;
use crate::serve;
use frugl_ir::Graph;
use frugl_plan::{Cost, Fit, FitError, fmt_bytes, worth};
use frugl_sched::Target;
use frugl_train::{CUDA_RESERVED, Device, Plans, Trainer};

/// The most rows of a table.
const ROWS: usize = 6;

/// A smaller step fits nearly everywhere, so nobody has to choose.
const LEAST: u64 = 1 << 30;

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// The memory that a step may take on this computer.
#[derive(Copy, Clone, Debug, Default)]
pub struct Have {
    /// What is free on the GPU, for a step that runs on one.
    pub card: Option<u64>,
    /// All memory of the computer, if it is the one that the step can run on.
    pub computer: Option<u64>,
}

impl Have {
    pub fn here(device: Device) -> Have {
        let card = match device {
            Device::Cuda => frugl_train::cuda_memory(0).ok().map(|m| m.0),
            _ => None,
        };
        // Without its GPU a plan is for another computer. A card that runs Vulkan
        // can have its own memory, which nobody asks for here.
        let known = match device {
            Device::Cuda => card.is_some(),
            device => device != Device::Vulkan,
        };
        Have {
            card,
            computer: serve::memory_bytes().filter(|_| known),
        }
    }

    /// What the system and a browser leave of the memory of the computer.
    fn room(&self) -> Option<u64> {
        self.computer.map(|m| m / 4 * 3)
    }

    /// The largest budget of a step here.
    fn budget(&self, cuda: bool) -> Option<u64> {
        match cuda {
            true => self.card.map(|c| c.saturating_sub(CUDA_RESERVED)),
            false => self.room(),
        }
    }
}

/// A plan and what to add to `frugl train` to get it.
#[derive(Clone, Debug)]
pub struct Row {
    target: Target,
    pub budget: Option<u64>,
    pub host_memory: Option<u64>,
    /// What the run takes, with what CUDA keeps for itself.
    pub cost: Cost,
    /// Whether it computes a value again, which can change the last digits on
    /// a GPU.
    again: bool,
    /// Whether it stores values in fewer bits.
    fewer_bits: bool,
}

impl Row {
    /// The row of the run whose step `fit` planned, or `None` if the run does
    /// not fit.
    fn of(t: &Trainer, fit: &Fit, budget: Option<u64>, host_memory: Option<u64>) -> Option<Row> {
        let run = fit_run("", budget, t, fit, false).ok()?;
        let own = match fit.target.cuda() {
            true => CUDA_RESERVED,
            false => 0,
        };
        let hosted = fit.hosted.as_ref();
        Some(Row {
            target: fit.target,
            budget,
            host_memory,
            cost: Cost {
                memory: run.plan.total_bytes() + own,
                host: hosted
                    .filter(|_| fit.target.cuda())
                    .map_or(0, |h| h.in_memory()),
                disk: hosted.map_or(0, |h| h.disk),
                time: fit.time(),
            },
            again: fit.target != Target::Cpu && !fit.recompute.is_empty(),
            fewer_bits: fit.lowered.is_some() || fit.quantized.is_some(),
        })
    }

    /// The options that plan and train so.
    pub fn options(&self) -> String {
        let mut s = Vec::new();
        match self.budget {
            None => s.push("--budget none".to_string()),
            // On a processor the memory of the computer is the budget.
            b if self.target == Target::Cpu && b == self.host_memory => {}
            Some(b) => s.push(format!("--budget {}", size(b))),
        }
        s.extend(
            self.host_memory
                .map(|m| format!("--host-memory {}", size(m))),
        );
        s.join(" ")
    }

    /// Whether `have` has the memory for it, if that is known.
    fn fits(&self, have: &Have, cuda: bool) -> Option<bool> {
        let room = have.room().is_none_or(|r| self.cost.host <= r);
        match cuda {
            true if !room => Some(false),
            true => have.card.map(|c| self.cost.memory <= c),
            false => have.room().map(|r| self.cost.memory <= r),
        }
    }
}

/// `bytes`, which are whole KiB, as the options take them.
fn size(bytes: u64) -> String {
    match bytes {
        b if b % (GIB / 8) == 0 => format!("{}GiB", b as f64 / GIB as f64),
        b if b % MIB == 0 => format!("{}MiB", b / MIB),
        b => format!("{}KiB", b >> 10),
    }
}

/// `bytes` in steps of about a twentieth, so that they are easy to read.
fn rounded(bytes: u64, up: bool) -> u64 {
    in_steps(bytes, 4, up)
}

/// The budget of a plan of `bytes` that no other can be much smaller than.
fn tight(bytes: u64) -> u64 {
    in_steps(bytes, 7, true)
}

/// `bytes` in steps of a power of two, `2^fine` to `2^(fine + 1)` of which make
/// `bytes`.
fn in_steps(bytes: u64, fine: u32, up: bool) -> u64 {
    let step = (bytes.max(1).ilog2().saturating_sub(fine)).max(10);
    match up {
        true => bytes.div_ceil(1 << step) << step,
        false => bytes >> step << step,
    }
}

/// `n` sizes between `low` and `high`, each as many times the next.
fn between(low: u64, high: u64, n: u32) -> impl Iterator<Item = u64> {
    let ratio = high as f64 / low.max(1) as f64;
    (1..=n).map(move |i| {
        let part = f64::from(i) / f64::from(n + 1);
        rounded((low as f64 * ratio.powf(part)) as u64, false)
    })
}

/// The plans of the step of `t` that are worth having where a computer has
/// `have`, the fastest first. Empty if there is no choice.
pub fn rows(t: &Trainer, step: &Graph, target: Target, have: &Have) -> Result<Vec<Row>, FitError> {
    let mut plans = t.plans(step, target)?;
    let base = plans.fit(None, None)?;
    let mut rows: Vec<Row> = Row::of(t, &base, None, None).into_iter().collect();
    let most = base.total_bytes();
    let cuda = target.cuda();
    let (small, waiting) = plans.smallest_bytes()?;
    let least = waiting.unwrap_or(small);
    let room = have.budget(cuda);
    // A search for a GPU also schedules copies, which takes longer.
    let n = match cuda {
        true => 1 + u32::from(small < most / 2),
        false => 4,
    };
    let mut budgets: Vec<u64> = between(small, most, n).collect();
    budgets.push(tight(small));
    let here = room.map(|r| rounded(r, false));
    budgets.extend(here);
    let common = here.unwrap_or(COMMON);
    if let Some(least) = waiting {
        match least < common && common < small {
            true => budgets.push(common),
            false => budgets.extend(between(least, small, 1)),
        }
        budgets.push(tight(least));
    }
    // Only a last resort makes a step smaller than `least`.
    if cuda && least > common {
        budgets.push(common);
    }
    budgets.retain(|&b| b < most);
    budgets.sort_unstable_by(|a, b| b.cmp(a));
    // Two that are nearly the same give no choice. The smallest, what fits here
    // and what a common card has stay.
    let mut before = most;
    let last = budgets.last().copied();
    budgets.retain(|&b| {
        let stays = Some(b) == last || Some(b) == here || (cuda && b == common);
        let stays = stays || b as f64 <= 0.9 * before as f64;
        if stays && b < before {
            before = b;
            return true;
        }
        false
    });
    // What the computer has no room for can lie on the disk.
    let waits = if cuda { base.frozen_bytes() } else { least };
    let room = have.room().or(cuda.then_some(COMMON_ROOM));
    let disk = room.filter(|&r| waits > r).map(|r| rounded(r, false));
    for b in budgets {
        let on_disk = disk.filter(|_| cuda && Some(b) == last);
        rows.extend(in_room(t, &mut plans, b, on_disk, have)?);
    }
    if let Some(room) = disk.filter(|_| target == Target::Cpu) {
        rows.extend(row(t, &mut plans, room, Some(room))?);
    }
    Ok(choice(rows, have, cuda))
}

/// Those of `rows` that are a choice where a computer has `have`.
fn choice(rows: Vec<Row>, have: &Have, cuda: bool) -> Vec<Row> {
    // The fastest plan that fits here stays, however little slower it is than
    // one that does not. Of those only faster ones say something then.
    let fits = |r: &Row| r.fits(have, cuda) == Some(true);
    let (here, others): (Vec<Row>, Vec<Row>) = rows.into_iter().partition(fits);
    let here = pick(&here, ROWS);
    let Some(best) = here.first().map(|r| r.cost.time) else {
        return pick(&others, ROWS);
    };
    let faster = others.into_iter().filter(|r| r.cost.time < best);
    let mut rows = pick(&faster.collect::<Vec<_>>(), 2);
    rows.extend(pick(&here, ROWS - rows.len()));
    rows
}

/// At most `most` of `rows` that are worth having, the fastest first.
fn pick(rows: &[Row], most: usize) -> Vec<Row> {
    let costs: Vec<Cost> = rows.iter().map(|r| r.cost).collect();
    let kept = worth(&costs, most);
    kept.into_iter().map(|i| rows[i].clone()).collect()
}

/// The plans nearest to a budget that is too small, the smallest of which takes
/// `least` bytes, for the error that says so. Empty if they are small or if
/// there is none.
fn nearest(t: &Trainer, step: &Graph, target: Target, least: u64, have: &Have) -> Vec<Row> {
    if least < LEAST || !comparable(t) {
        return Vec::new();
    }
    let rows = || -> Result<Vec<Row>, FitError> {
        let mut plans = t.plans(step, target)?;
        let base = plans.fit(None, None)?;
        let mut rows: Vec<Row> = Row::of(t, &base, None, None).into_iter().collect();
        for part in [4, 7] {
            let budget = rounded(least / 4 * part, true);
            if budget >= base.total_bytes() {
                continue;
            }
            // On a processor --host-memory is the budget.
            let host = |m| if target.cuda() { m } else { budget };
            let host = t.host_memory.map(host);
            rows.extend(in_room(t, &mut plans, budget, host, have)?);
        }
        Ok(pick(&rows, ROWS))
    };
    // The error is about the budget, whatever goes wrong here.
    rows().unwrap_or_default()
}

/// Whether the time of a step tells how long a run of `t` takes. With a reward
/// most of it goes to the replies.
fn comparable(t: &Trainer) -> bool {
    t.grpo.is_none() && t.devices == 1
}

/// Which plan of `step` a run without a budget took and what another one would
/// give, if a clearly smaller or faster one exists. `fit` is its plan and
/// `budget` what frugl chose for it. `command` shows all of them.
pub fn taken(
    t: &Trainer,
    step: &Graph,
    fit: &Fit,
    budget: Option<u64>,
    command: &str,
) -> Option<String> {
    if fit.base_bytes < LEAST || !comparable(t) {
        return None;
    }
    let mut plans = t.plans(step, fit.target).ok()?;
    let own = if fit.target.cuda() { CUDA_RESERVED } else { 0 };
    let size = |f: &Fit| fmt_bytes(f.total_bytes() + own);
    let see = format!("To choose: {command} --choices");
    if budget.is_some() {
        let fastest = plans.fit(None, None).ok()?;
        let times = fit.time() / fastest.time();
        return (times >= 1.05).then(|| {
            format!(
                "a step takes about {times:.1} times as long as with the fastest plan, which needs \
                 {}. {see}",
                size(&fastest)
            )
        });
    }
    let lean = plans.leanest().ok()?;
    (lean.total_bytes() as f64 <= 0.9 * fit.total_bytes() as f64).then(|| {
        format!(
            "this is the fastest plan and needs {}. One of {} takes about {:.1} times as long. {see}",
            size(fit),
            size(&lean),
            lean.time() / fit.time()
        )
    })
}

/// The options in `args` that change the step itself, each after a space.
/// `frugl plan` and `frugl train` both take them.
pub fn same(args: &[String]) -> String {
    let of_step = |a: &&[String]| matches!(&a[0][..], "--backend" | "--weights" | "--matmul");
    let each = args.windows(2).filter(of_step);
    each.map(|a| format!(" {} {}", a[0], a[1])).collect()
}

/// What a card of 16 GB has for a step besides what CUDA keeps.
const COMMON: u64 = 14 * GIB;

/// What a computer with 16 GB has for weights that wait.
const COMMON_ROOM: u64 = 12 * GIB;

/// The row of the plan in `budget`, or `None` if none fits.
fn row(
    t: &Trainer,
    plans: &mut Plans,
    budget: u64,
    host_memory: Option<u64>,
) -> Result<Option<Row>, FitError> {
    match plans.fit(Some(budget), host_memory) {
        Ok(fit) => Ok(Row::of(t, &fit, Some(budget), host_memory)),
        Err(FitError::Internal(e)) => Err(FitError::Internal(e)),
        Err(_) => Ok(None),
    }
}

/// As [`row`]. If more would wait in the memory of this computer than it has
/// room for, that memory is the limit and the rest lies on the disk.
fn in_room(
    t: &Trainer,
    plans: &mut Plans,
    budget: u64,
    host_memory: Option<u64>,
    have: &Have,
) -> Result<Option<Row>, FitError> {
    let new = row(t, plans, budget, host_memory)?;
    match (&new, have.room()) {
        (Some(r), Some(room)) if r.cost.host > room && host_memory.is_none() => {
            row(t, plans, budget, Some(rounded(room, false)))
        }
        _ => Ok(new),
    }
}

/// Why the step does not fit: `e`, with the nearest plans that do in place of
/// the smallest budget, if there are any. It starts with `at`, the place it is
/// about.
pub fn refusal(at: &str, e: &FitError, t: &Trainer, step: &Graph, device: Device) -> String {
    let text = format!("{at}: {e}");
    let FitError::TooBig { best, .. } = e else {
        return text;
    };
    let have = Have::here(device);
    let rows = nearest(t, step, best.target, best.total_bytes(), &have);
    let [fastest, near @ ..] = &rows[..] else {
        return text;
    };
    let hint = |(_, last): &(&str, &str)| last.contains("the smallest budget that fits");
    let (true, Some((why, _))) = (!near.is_empty(), text.rsplit_once('\n').filter(hint)) else {
        return text;
    };
    let lines = lines(near, fastest.cost.time, &have, device);
    format!("{why}\n  the nearest plans that fit:\n{}", lines.trim_end())
}

/// The table of `rows`, for `command`, which trains with the options of any of
/// them.
pub fn table(rows: &[Row], command: &str, have: &Have, device: Device) -> String {
    let lines = lines(rows, rows[0].cost.time, have, device);
    match rows {
        [_] => format!("there is nothing to choose, no other plan is clearly smaller\n{lines}"),
        _ => format!(
            "choose between time and memory. Add the options of a row to\n  {command}\n{lines}"
        ),
    }
}

/// `rows` below a line that names their columns. The times are those of the
/// fastest plan, which takes `fastest`, times what is there.
fn lines(rows: &[Row], fastest: f64, have: &Have, device: Device) -> String {
    let cuda = device == Device::Cuda;
    let bytes = |of: fn(&Cost) -> u64| -> Option<Vec<String>> {
        let any = rows.iter().any(|r| of(&r.cost) > 0);
        let cell = |r: &Row| match of(&r.cost) {
            0 => "-".to_string(),
            b => fmt_bytes(b),
        };
        any.then(|| rows.iter().map(cell).collect())
    };
    let time = |r: &Row| {
        let mark = match (r.fewer_bits, r.again) {
            (true, _) => "**",
            (_, true) => "*",
            _ => "",
        };
        format!("{:.1}x{mark:<2}", r.cost.time / fastest)
    };
    let memory = match device {
        Device::Cuda | Device::Vulkan => "graphics card",
        _ => "memory",
    };
    let columns = [
        (memory, bytes(|c| c.memory)),
        ("computer", bytes(|c| c.host)),
        ("disk", bytes(|c| c.disk)),
        ("time of a step  ", Some(rows.iter().map(time).collect())),
    ];
    let columns = columns.into_iter().filter_map(|(name, c)| Some((name, c?)));
    let columns: Vec<(&str, Vec<String>)> = columns.collect();
    let line = |cells: Vec<&str>, options: &str| {
        let cells = cells.iter().zip(&columns).map(|(cell, (name, all))| {
            let width = all.iter().map(String::len).max().unwrap_or(0);
            format!("  {cell:>width$}", width = width.max(name.len()))
        });
        format!("{}  {options}\n", cells.collect::<String>())
    };
    let mut s = line(columns.iter().map(|c| c.0).collect(), "options");
    let best = rows.iter().position(|r| r.fits(have, cuda) == Some(true));
    for (i, r) in rows.iter().enumerate() {
        let cells = columns.iter().map(|c| c.1[i].as_str()).collect();
        let note = match r.fits(have, cuda) {
            _ if best == Some(i) => "  <- the fastest that fits here",
            Some(false) => "  (too much for this computer)",
            _ => "",
        };
        s += &line(cells, &(r.options() + note));
    }
    let notes = [
        (
            true,
            "  the times are estimates, next to that of the fastest plan\n",
        ),
        (
            rows.iter().any(|r| r.again && !r.fewer_bits),
            "  * computes some values again, so the last digits of a loss can differ\n",
        ),
        (
            rows.iter().any(|r| r.fewer_bits),
            "  ** stores some values in fewer bits, which changes the results a little\n",
        ),
        (
            rows.iter().any(|r| r.cost.disk > 0),
            "  a step that reads from the disk is counted at 1 GB a second\n",
        ),
    ];
    s.extend(notes.iter().filter(|n| n.0).map(|n| n.1));
    if cuda {
        let own = fmt_bytes(CUDA_RESERVED);
        s += &format!("  CUDA keeps {own} of the graphics card for itself, beside the budget\n");
    }
    let here: Vec<String> = [
        (have.card, "free on the graphics card"),
        (have.computer, "of memory"),
    ]
    .iter()
    .filter_map(|(b, of)| Some(format!("{} {of}", fmt_bytes((*b)?))))
    .collect();
    if !here.is_empty() {
        s += &format!("  this computer has {}", here.join(" and "));
        if have.computer.is_some() {
            s += ", of which a plan takes at most 3/4";
        }
        s.push('\n');
    } else if cuda {
        s += "  this computer has no NVIDIA GPU that frugl can use, so it can run none of them\n";
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plan of `memory` and `host` in GiB.
    fn plan(memory: f64, host: f64, time: f64) -> Row {
        let bytes = |gib: f64| (gib * GIB as f64) as u64;
        Row {
            target: Target::Cpu,
            budget: Some(bytes(memory)),
            host_memory: None,
            cost: Cost {
                memory: bytes(memory),
                host: bytes(host),
                disk: 0,
                time,
            },
            again: false,
            fewer_bits: false,
        }
    }

    fn table(rows: Vec<Row>, have: &Have, device: Device) -> String {
        let rows = choice(rows, have, device == Device::Cuda);
        super::table(&rows, "frugl train p.frugl", have, device)
    }

    /// The fastest plan that fits stays in the table next to one that is hardly
    /// faster and does not fit, and it has the mark.
    #[test]
    fn the_fastest_plan_that_fits_has_the_mark() {
        let have = Have {
            card: None,
            computer: Some(16 * GIB),
        };
        let rows = [(14.0, 1.0), (11.5, 1.001), (6.0, 1.2)];
        let rows = rows.map(|(memory, time)| plan(memory, 0.0, time)).to_vec();
        let t = table(rows, &have, Device::Cpu);
        let says = |options: &str| t.lines().find(|l| l.contains(options)).expect(&t);
        assert!(
            says("14GiB").ends_with("(too much for this computer)"),
            "{t}"
        );
        assert!(
            says("11.5GiB").ends_with("<- the fastest that fits here"),
            "{t}"
        );
        assert!(says("6GiB").ends_with("--budget 6GiB"), "{t}");
    }

    /// On a GPU both limits stand in the options, also if they are equal.
    #[test]
    fn a_budget_as_large_as_the_host_memory_is_named() {
        let mut row = plan(12.0, 0.0, 1.0);
        row.host_memory = row.budget;
        assert_eq!(row.options(), "--host-memory 12GiB");
        row.target = Target::Cuda;
        assert_eq!(row.options(), "--budget 12GiB --host-memory 12GiB");
    }

    /// Weights that wait need the computer's memory, with or without a GPU.
    #[test]
    fn weights_that_have_no_room_here_are_named() {
        let rows = vec![plan(20.0, 0.0, 1.0), plan(8.0, 14.0, 1.4)];
        for card in [None, Some(24 * GIB)] {
            let computer = Some(16 * GIB);
            let t = table(rows.clone(), &Have { card, computer }, Device::Cuda);
            // With a GPU that has room for the first nobody needs the second.
            let named = t.contains("--budget 8GiB  (too much for this computer)");
            assert_eq!(named, card.is_none(), "{t}");
            assert_eq!(t.contains("<- the fastest"), card.is_some(), "{t}");
        }
    }
}
