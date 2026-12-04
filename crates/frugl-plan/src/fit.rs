//! Fitting a training step into a memory budget.

use crate::cut::{Tier, choose};
use crate::lower::lower;
use crate::remat::{flops, forward, rewrite};
use crate::report::{Report, fmt_bytes};
use crate::{InPlace, Plan, plan, update_in_place, verify};
use frugl_ir::{DType, Graph, Phase};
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

/// What a program's `allow` line lets the planner store in lower
/// precision. Lower-precision storage changes results, so the planner uses
/// it only where it is allowed.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Allow {
    /// The storage type of the forward values the backward pass reads.
    pub activations: Option<DType>,
}

impl Allow {
    /// The permissions of a train block's `allow` line, as storage type and
    /// class, and a note for each one the planner cannot use yet.
    pub fn of(items: &[(DType, String)]) -> (Allow, Vec<String>) {
        let mut allow = Allow::default();
        let mut notes = Vec::new();
        for (d, class) in items {
            match (class.as_str(), d) {
                ("activations", DType::BF16 | DType::F16) => allow.activations = Some(*d),
                _ => {
                    let d = if *d == DType::I8 { "int8" } else { d.name() };
                    notes.push(format!(
                        "`store {d} for {class}` is not supported yet, so it is ignored"
                    ));
                }
            }
        }
        (allow, notes)
    }
}

/// The forward values a step stores in lower precision.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Lowered {
    pub dtype: DType,
    pub values: usize,
    /// Groups the values belong to (see [`Recompute`]).
    pub groups: Vec<Option<u16>>,
    /// Conversions the step adds, one FLOP per element.
    pub flops: u64,
    /// Planned bytes of the same step with the values in f32.
    pub f32_bytes: usize,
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
    /// Forward values stored in lower precision, if any.
    pub lowered: Option<Lowered>,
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

    /// The extra floating-point operations of recomputation and of
    /// conversions to and from lower precision.
    pub fn extra_flops(&self) -> u64 {
        self.flops - self.base_flops
    }

    /// What was recomputed or stored in lower precision and what it cost,
    /// or `None` if nothing was.
    pub fn describe(&self) -> Option<String> {
        let mut s = Vec::new();
        let pct = |n: u64| 100.0 * n as f64 / self.base_flops.max(1) as f64;
        let casts = self.lowered.as_ref().map_or(0, |l| l.flops);
        if !self.recompute.is_empty() {
            let extra = self.extra_flops() - casts;
            s.push(format!(
                "recomputed in the backward pass: {}\n  \
                 {} values, {} more per step (+{:.2}%), {} planned without recomputation",
                self.recompute,
                self.recomputed,
                fmt_flops(extra),
                pct(extra),
                fmt_bytes(self.base_bytes)
            ));
        }
        if let Some(l) = &self.lowered {
            s.push(format!(
                "stored in {} for the backward pass: {} values {}\n  \
                 {} less than in f32, {} of conversions per step (+{:.2}%)",
                l.dtype,
                l.values,
                groups(&l.groups),
                fmt_bytes(l.f32_bytes - self.total_bytes()),
                fmt_flops(l.flops),
                pct(l.flops)
            ));
        }
        (!s.is_empty()).then(|| s.join("\n"))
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
    /// No plan fits the budget. `best` is the smallest found, and `bf16`
    /// what storing activations in bf16 would give if that was not
    /// allowed.
    TooBig {
        budget: u64,
        best: Box<Fit>,
        bf16: Option<Box<Result<Fit, FitError>>>,
    },
}

impl fmt::Display for FitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FitError::Schedule(m) => f.write_str(m),
            FitError::Internal(m) => write!(f, "internal error: bad memory plan: {m}"),
            FitError::TooBig { budget, best, bf16 } => {
                let total = best.total_bytes();
                writeln!(
                    f,
                    "training step does not fit: budget {}, smallest plan {}, over by {}",
                    fmt_bytes(*budget as usize),
                    fmt_bytes(total),
                    fmt_bytes(total - *budget as usize)
                )?;
                writeln!(f, "  recomputing {}", best.recompute)?;
                if let Some(l) = &best.lowered {
                    writeln!(f, "  storing {} values in {}", l.values, l.dtype)?;
                }
                write!(f, "{}", best.report().breakdown(10))?;
                match bf16.as_deref() {
                    Some(Ok(fit)) => write!(
                        f,
                        "\n  with `allow store bf16 for activations` it fits: {}, recomputing {}",
                        fmt_bytes(fit.total_bytes()),
                        fit.recompute
                    ),
                    Some(Err(FitError::TooBig { best, .. })) => write!(
                        f,
                        "\n  with `allow store bf16 for activations` the smallest plan is {}, \
                         still over by {}",
                        fmt_bytes(best.total_bytes()),
                        fmt_bytes(best.total_bytes() - *budget as usize)
                    ),
                    _ => Ok(()),
                }
            }
        }
    }
}

impl std::error::Error for FitError {}

/// Plans the training step graph `g` within `budget` bytes, if given,
/// storing values in lower precision only where `allow` permits it.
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
/// If `allow` gives a type for activations, each of these plans is also
/// tried with every forward value the backward pass reads stored in that
/// type. Its extra work is the recomputation plus one FLOP for each
/// element converted. The two lists are merged by extra work, with the
/// f32 plan first when they tie, so lower precision is used only when no
/// plan that is as cheap fits.
///
/// Each plan is scheduled and packed, and its real planned size is what
/// counts. If none fits, the error holds the smallest plan and, when
/// activations may not be lowered, what storing them in bf16 would give.
pub fn fit(g: &Graph, budget: Option<u64>, allow: Allow) -> Result<Fit, FitError> {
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

    // Each distinct recomputation, made when the search reaches it, with
    // the extra work of keeping its values in f32 and, if allowed, of
    // storing them in lower precision.
    let mut cands = cands.into_iter();
    let mut plans: Vec<(Recompute, Vec<bool>)> = Vec::new();
    let mut work: Vec<(u64, Option<u64>)> = Vec::new();
    let mut more = true;
    let (mut i, mut j) = (0, 0);
    let mut f32_bytes = vec![];
    let mut base_bytes = 0;
    let mut best: Option<Fit> = None;
    loop {
        while more && plans.len() <= i.max(j) {
            let Some(c) = cands.next() else {
                more = false;
                break;
            };
            let marks = choose(g, |grp| c.tier(grp));
            if plans.last().is_some_and(|p| p.1 == marks) {
                continue;
            }
            let used = |grp: &Option<u16>| {
                (0..g.nodes.len()).any(|i| marks[i] && g.nodes[i].origin.layer == *grp)
            };
            let recompute = Recompute {
                cheap: c.cheap.iter().copied().filter(used).collect(),
                all: c.all.iter().copied().filter(used).collect(),
            };
            let graph = rewrite(g, &marks);
            let low = allow.activations.map(|d| flops(&lower(&graph, d).0));
            work.push((flops(&graph), low));
            plans.push((recompute, marks));
            f32_bytes.push(None);
        }
        let f32_work = work.get(i).map(|w| w.0);
        let low_work = work.get(j).and_then(|w| w.1);
        let (k, lowered) = match (f32_work, low_work) {
            (None, None) => break,
            (Some(f), Some(l)) if l < f => (j, true),
            (Some(_), _) => (i, false),
            (None, Some(_)) => (j, true),
        };
        if lowered {
            j += 1;
        } else {
            i += 1;
        }
        let mut fit = make(g, &plans[k], lowered.then_some(allow.activations).flatten())?;
        fit.base_flops = work[0].0;
        if k == 0 && !lowered {
            base_bytes = fit.total_bytes();
        }
        if lowered {
            let f = match f32_bytes[k] {
                Some(b) => b,
                None => make(g, &plans[k], None)?.total_bytes(),
            };
            fit.lowered.as_mut().unwrap().f32_bytes = f;
        } else {
            f32_bytes[k] = Some(fit.total_bytes());
        }
        if budget.is_none_or(|b| fit.total_bytes() as u64 <= b) {
            fit.base_bytes = base_bytes;
            return Ok(fit);
        }
        if best
            .as_ref()
            .is_none_or(|b| fit.total_bytes() < b.total_bytes())
        {
            best = Some(fit);
        }
    }
    let mut best = best.unwrap();
    best.base_bytes = base_bytes;
    let budget = budget.unwrap();
    let bf16 = match allow.activations {
        None => {
            let allow = Allow {
                activations: Some(DType::BF16),
            };
            Some(Box::new(fit(g, Some(budget), allow)))
        }
        Some(_) => None,
    };
    Err(FitError::TooBig {
        budget,
        best: Box::new(best),
        bf16,
    })
}

/// The planned step that recomputes what `marks` marks and, with `dtype`,
/// stores the forward values the backward pass reads in that type.
fn make(
    g: &Graph,
    (recompute, marks): &(Recompute, Vec<bool>),
    dtype: Option<DType>,
) -> Result<Fit, FitError> {
    let mut graph = rewrite(g, marks);
    let recomputed = graph
        .nodes
        .iter()
        .filter(|n| n.origin.phase == Phase::Recompute)
        .count();
    let mut lowered = None;
    if let Some(d) = dtype {
        let f32_flops = flops(&graph);
        let (low, nodes) = lower(&graph, d);
        let mut groups: Vec<Option<u16>> =
            nodes.iter().map(|&i| graph.nodes[i].origin.layer).collect();
        groups.sort_unstable();
        groups.dedup();
        lowered = Some(Lowered {
            dtype: d,
            values: nodes.len(),
            groups,
            flops: flops(&low) - f32_flops,
            f32_bytes: 0,
        });
        graph = low;
    }
    let mut program = schedule(&graph).map_err(|e| FitError::Schedule(e.0))?;
    let in_place = update_in_place(&mut program);
    let plan = plan(&program);
    verify(&program, &plan.layout).map_err(|e| FitError::Internal(e.0))?;
    Ok(Fit {
        recomputed,
        flops: flops(&graph),
        graph,
        program,
        plan,
        in_place,
        recompute: recompute.clone(),
        lowered,
        base_flops: 0,
        base_bytes: 0,
    })
}
