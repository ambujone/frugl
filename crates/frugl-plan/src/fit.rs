//! Fitting a training step into a memory budget.

use crate::cut::{Tier, choose};
use crate::remat::{flops, forward, rewrite};
use crate::report::{Report, fmt_bytes};
use crate::{InPlace, Plan, plan, update_in_place, verify};
use frugl_ir::{Graph, Phase};
use frugl_sched::{KernelProgram, schedule};
use std::fmt;

/// What a step recomputes, by group of forward nodes: each unrolled layer,
/// and `None` for the nodes outside the layers.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Recompute {
    /// Groups that recompute cheap ops (see [`Tier::Cheap`]).
    pub cheap: Vec<Option<u16>>,
    /// Groups that recompute every op from their inputs.
    pub all: Vec<Option<u16>>,
}

impl Recompute {
    fn tier(&self, group: Option<u16>) -> Tier {
        if self.all.contains(&group) {
            Tier::All
        } else if self.cheap.contains(&group) {
            Tier::Cheap
        } else {
            Tier::Keep
        }
    }

    pub fn is_empty(&self) -> bool {
        self.cheap.is_empty() && self.all.is_empty()
    }
}

impl fmt::Display for Recompute {
    /// For example `cheap ops in layers 4-11 and outside the layers, every
    /// op in layers 0-3`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("nothing");
        }
        let cheap: Vec<Option<u16>> = self
            .cheap
            .iter()
            .filter(|g| !self.all.contains(g))
            .copied()
            .collect();
        let mut parts = Vec::new();
        if !cheap.is_empty() {
            parts.push(format!("cheap ops {}", groups(&cheap)));
        }
        if !self.all.is_empty() {
            parts.push(format!("every op {}", groups(&self.all)));
        }
        f.write_str(&parts.join(", "))
    }
}

/// `in layers 0-3 and 7`, `outside the layers` or both.
fn groups(gs: &[Option<u16>]) -> String {
    let mut layers: Vec<u16> = gs.iter().flatten().copied().collect();
    layers.sort_unstable();
    let mut runs: Vec<String> = Vec::new();
    let mut i = 0;
    while i < layers.len() {
        let mut j = i;
        while j + 1 < layers.len() && layers[j + 1] == layers[j] + 1 {
            j += 1;
        }
        runs.push(if i == j {
            layers[i].to_string()
        } else {
            format!("{}-{}", layers[i], layers[j])
        });
        i = j + 1;
    }
    let mut s = String::new();
    if !runs.is_empty() {
        let word = if layers.len() == 1 { "layer" } else { "layers" };
        let last = runs.pop().unwrap();
        s = if runs.is_empty() {
            format!("in {word} {last}")
        } else {
            format!("in {word} {} and {last}", runs.join(", "))
        };
    }
    if gs.contains(&None) {
        if !s.is_empty() {
            s.push_str(" and ");
        }
        s.push_str("outside the layers");
    }
    s
}

/// A training step that fits a budget, or the smallest one found.
#[derive(Clone, Debug)]
pub struct Fit {
    /// The step graph, with recomputation and with updates moved up.
    pub graph: Graph,
    /// The scheduled step, with updates in place.
    pub program: KernelProgram,
    pub plan: Plan,
    pub in_place: InPlace,
    pub recompute: Recompute,
    /// Nodes that recompute a forward value.
    pub recomputed: usize,
    /// Floating-point operations of the step, by [`node_flops`](crate::node_flops).
    pub flops: u64,
    /// Floating-point operations of the step without recomputation.
    pub base_flops: u64,
    /// Planned bytes of the step without recomputation.
    pub base_bytes: usize,
}

impl Fit {
    pub fn report(&self) -> Report<'_> {
        Report::new(&self.program, &self.plan)
    }

    /// Persistent plus planned transient bytes.
    pub fn total_bytes(&self) -> usize {
        self.plan.layout.persistent_bytes + self.plan.layout.transient_bytes
    }

    /// The extra floating-point operations of recomputation.
    pub fn extra_flops(&self) -> u64 {
        self.flops - self.base_flops
    }

    /// What was recomputed and what it cost, or `None` if nothing was.
    pub fn describe(&self) -> Option<String> {
        if self.recompute.is_empty() {
            return None;
        }
        Some(format!(
            "recomputed in the backward pass: {}\n  \
             {} values, {} more per step (+{:.2}%), {} planned without recomputation",
            self.recompute,
            self.recomputed,
            fmt_flops(self.extra_flops()),
            100.0 * self.extra_flops() as f64 / self.base_flops.max(1) as f64,
            fmt_bytes(self.base_bytes)
        ))
    }
}

/// Formats a FLOP count with a decimal unit, such as `1.23 GFLOP`.
pub fn fmt_flops(n: u64) -> String {
    const UNITS: [&str; 5] = ["", "k", "M", "G", "T"];
    let mut v = n as f64;
    let mut unit = 0;
    while v >= 1000.0 && unit + 1 < UNITS.len() {
        v /= 1000.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{n} FLOP")
    } else {
        format!("{v:.2} {}FLOP", UNITS[unit])
    }
}

/// Why [`fit`] found no step.
#[derive(Clone, Debug)]
pub enum FitError {
    /// The step cannot be scheduled.
    Schedule(String),
    /// A plan failed its check, which is a bug.
    Internal(String),
    /// No plan fits the budget. `best` is the smallest found.
    TooBig { budget: u64, best: Box<Fit> },
}

impl fmt::Display for FitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FitError::Schedule(m) => f.write_str(m),
            FitError::Internal(m) => write!(f, "internal error: bad memory plan: {m}"),
            FitError::TooBig { budget, best } => {
                let total = best.total_bytes();
                writeln!(
                    f,
                    "training step does not fit: budget {}, smallest plan {}, over by {}",
                    fmt_bytes(*budget as usize),
                    fmt_bytes(total),
                    fmt_bytes(total - *budget as usize)
                )?;
                writeln!(f, "  recomputing {}", best.recompute)?;
                write!(f, "{}", best.report().breakdown(10))
            }
        }
    }
}

impl std::error::Error for FitError {}

/// Plans the training step graph `g` within `budget` bytes, if given.
///
/// The step always gets its optimizer updates moved up (see
/// [`rewrite`]), which costs nothing. If it then does not fit, plans that
/// recompute more and more forward values in the backward pass are tried
/// in order of extra work, and the first that fits is returned:
///
/// 1. cheap ops (see [`Tier::Cheap`]), such as layernorms and bias adds,
///    in layer 0, then layers 0 and 1, and so on through every layer, then
///    also outside the layers,
/// 2. on top of that, every op of layer 0, then layers 0 and 1, and so on,
///    keeping only the values each layer reads from the one before (the
///    residual stream), then also every op outside the layers.
///
/// Each plan is scheduled and packed, and its real planned size is what
/// counts. If none fits, the error holds the smallest plan.
pub fn fit(g: &Graph, budget: Option<u64>) -> Result<Fit, FitError> {
    let fwd = forward(g);
    let mut layers: Vec<u16> = g
        .nodes
        .iter()
        .zip(&fwd)
        .filter_map(|(n, &f)| if f { n.origin.layer } else { None })
        .collect();
    layers.sort_unstable();
    layers.dedup();
    let mut cands = vec![Recompute::default()];
    let mut r = Recompute::default();
    for g in layers.iter().map(|&l| Some(l)).chain([None]) {
        r.cheap.push(g);
        cands.push(r.clone());
    }
    for g in layers.iter().map(|&l| Some(l)).chain([None]) {
        r.all.push(g);
        cands.push(r.clone());
    }

    let (mut base_flops, mut base_bytes) = (0, 0);
    let mut best: Option<Fit> = None;
    let mut last = None;
    for (k, c) in cands.into_iter().enumerate() {
        let marks = choose(g, |grp| c.tier(grp));
        if k > 0 && last.as_ref() == Some(&marks) {
            continue;
        }
        let graph = rewrite(g, &marks);
        let used = |grp: &Option<u16>| {
            (0..g.nodes.len()).any(|i| marks[i] && g.nodes[i].origin.layer == *grp)
        };
        let recompute = Recompute {
            cheap: c.cheap.into_iter().filter(used).collect(),
            all: c.all.into_iter().filter(used).collect(),
        };
        last = Some(marks);
        let mut program = schedule(&graph).map_err(|e| FitError::Schedule(e.0))?;
        let in_place = update_in_place(&mut program);
        let plan = plan(&program);
        verify(&program, &plan.layout).map_err(|e| FitError::Internal(e.0))?;
        let flops = flops(&graph);
        if k == 0 {
            base_flops = flops;
            base_bytes = plan.layout.persistent_bytes + plan.layout.transient_bytes;
        }
        let fit = Fit {
            recomputed: graph
                .nodes
                .iter()
                .filter(|n| n.origin.phase == Phase::Recompute)
                .count(),
            flops,
            graph,
            program,
            plan,
            in_place,
            recompute,
            base_flops,
            base_bytes,
        };
        if budget.is_none_or(|b| fit.total_bytes() as u64 <= b) {
            return Ok(fit);
        }
        if best
            .as_ref()
            .is_none_or(|b| fit.total_bytes() < b.total_bytes())
        {
            best = Some(fit);
        }
    }
    Err(FitError::TooBig {
        budget: budget.unwrap(),
        best: Box::new(best.unwrap()),
    })
}
