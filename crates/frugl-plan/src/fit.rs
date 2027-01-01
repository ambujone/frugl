//! Fitting a training step into a memory budget.

use crate::bound::Bound;
use crate::cut::{Cuts, Tier, stops, tiers};
use crate::host::{self, Hosted, Waiting};
use crate::inline::inline;
use crate::live::aligned;
use crate::lower::lower;
use crate::pack::Unplaced;
use crate::pieces::{Pieces, pieces, pieces_of};
use crate::quant::{BLOCK, Int8State, quantize};
use crate::remat::{flops, forward, node_flops, rewrite_mapped};
use crate::report::{Report, fmt_bytes};
use crate::rows::{Rows, rows, rows_of};
use crate::tokens::{Tokens, narrow, tokens_of};
use crate::{InPlace, Plan, plan_for, update_in_place, verify, verify_for, verify_order};
use frugl_ir::{DType, Graph, Node, Op, ParamSource, Phase};
use frugl_sched::{
    BufKind, BufferId, DISK_ALIGN, KernelProgram, Layout, Target, fuse_attention, gather, in_parts,
    schedule_for, scores, split,
};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

mod choices;

pub use choices::{Cost, worth};

/// What a step recomputes, by group of forward nodes: each unrolled layer
/// and `None` for the nodes outside the layers.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Recompute {
    /// Groups that recompute cheap ops (see [`Tier::Cheap`]).
    pub cheap: Vec<Option<u16>>,
    /// Groups that recompute the scores of their attention (see
    /// [`frugl_sched::scores`]).
    pub scores: Vec<Option<u16>>,
    /// Groups that recompute the ops that are worth it (see [`Tier::Worth`])
    /// at a price, from the lowest price to the highest. A group takes the
    /// last price that lists it.
    pub worth: Vec<(u64, Vec<Option<u16>>)>,
    /// Groups that recompute every op from their inputs.
    pub all: Vec<Option<u16>>,
    /// Those of `all` that compute the scores of their attention twice: once
    /// for its output, which the rest of the layer needs first, and once for
    /// its own backward pass. One copy for both would be whole while the rest
    /// of the layer runs.
    pub twice: Vec<Option<u16>>,
    /// Those of `all` that recompute a short stretch at a time, such as one
    /// sublayer, and keep the values between the stretches. Empty unless
    /// nothing else fits.
    pub apart: Vec<Option<u16>>,
    /// Which way to cut `apart` into stretches it takes, from the shortest
    /// stretches on.
    pub way: usize,
}

impl Recompute {
    fn tier(&self, group: Option<u16>) -> Tier {
        if self.all.contains(&group) {
            Tier::All
        } else if let Some((price, _)) = self.worth.iter().rfind(|w| w.1.contains(&group)) {
            Tier::Worth(*price)
        } else if self.cheap.contains(&group) {
            Tier::Cheap
        } else {
            Tier::Keep
        }
    }

    pub fn is_empty(&self) -> bool {
        self.cheap.is_empty()
            && self.scores.is_empty()
            && self.worth.is_empty()
            && self.all.is_empty()
    }
}

impl fmt::Display for Recompute {
    /// For example `cheap ops in layers 4-11 and outside the layers, every
    /// op in layers 0-3` or `ops that cost up to 64 FLOP a byte freed in
    /// layers 0-11 and outside the layers`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("nothing");
        }
        // The groups of what comes after `skip` lists of `worth`.
        let later = |skip: usize, g: &Option<u16>| {
            self.all.contains(g) || self.worth.iter().skip(skip).any(|w| w.1.contains(g))
        };
        let mut parts = Vec::new();
        let worth = self.worth.iter().enumerate();
        let worth = worth.map(|(i, (price, of))| {
            (
                format!("ops that cost up to {price} FLOP a byte freed"),
                of,
                i + 1,
            )
        });
        for (what, of, skip) in [
            ("cheap ops".to_string(), &self.cheap, 0),
            ("attention scores".to_string(), &self.scores, 0),
        ]
        .into_iter()
        .chain(worth)
        {
            let some = of.iter().filter(|g| !later(skip, g));
            let some: Vec<Option<u16>> = some.copied().collect();
            if !some.is_empty() {
                parts.push(format!("{what} {}", groups(&some)));
            }
        }
        let short = |g: &&Option<u16>| self.apart.contains(g);
        let (apart, whole): (Vec<&Option<u16>>, _) = self.all.iter().partition(short);
        for (what, of) in [
            ("every op", whole),
            ("every op a short stretch at a time", apart),
        ] {
            if !of.is_empty() {
                let of: Vec<Option<u16>> = of.into_iter().copied().collect();
                parts.push(format!("{what} {}", groups(&of)));
            }
        }
        if !self.twice.is_empty() {
            parts.push(format!("attention scores twice {}", groups(&self.twice)));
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
    /// The storage type of optimizer state: int8 or nothing.
    pub optimizer: Option<DType>,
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
                ("optimizer", DType::I8) => allow.optimizer = Some(*d),
                _ => {
                    notes.push(format!(
                        "`store {} for {class}` is not supported yet, so it is ignored",
                        type_name(*d)
                    ));
                }
            }
        }
        (allow, notes)
    }

    /// The `allow` line, such as `allow store int8 for optimizer`.
    pub fn line(&self) -> String {
        let items: Vec<String> = [
            (self.activations, "activations"),
            (self.optimizer, "optimizer"),
        ]
        .into_iter()
        .filter_map(|(d, class)| Some(format!("store {} for {class}", type_name(d?))))
        .collect();
        format!("allow {}", items.join(", "))
    }
}

/// A storage type as an `allow` line names it.
fn type_name(d: DType) -> &'static str {
    if d == DType::I8 { "int8" } else { d.name() }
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
    pub f32_bytes: u64,
}

/// The optimizer state a step stores in int8.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Quantized {
    pub states: Vec<Int8State>,
    /// Work the step adds to read and store the state, counted as for
    /// other ops.
    pub flops: u64,
    /// Planned bytes of the same step with the state in f32.
    pub f32_bytes: u64,
}

/// A training step that fits a budget, or the smallest one found.
#[derive(Clone, Debug)]
pub struct Fit {
    /// The step graph, with recomputation and with updates moved up.
    pub graph: Graph,
    /// The step scheduled for `target`, with updates in place.
    pub program: KernelProgram,
    pub plan: Plan,
    /// Memory that the step takes outside `plan` (see
    /// [`Planner::counting`]).
    pub outside: u64,
    /// The most working memory that another model of the run takes in the
    /// memory of this step (see [`Planner::beside`]).
    pub others: u64,
    pub in_place: InPlace,
    pub target: Target,
    pub recompute: Recompute,
    /// How the logits are cut (see [`pieces`]), if they are.
    pub pieces: Option<Pieces>,
    /// How the attention is cut (see [`rows`]), if it is.
    pub rows: Option<Rows>,
    /// How the widest values of the layers are cut (see [`narrow`]), if they are.
    pub tokens: Option<Tokens>,
    /// Forward values stored in lower precision, if any.
    pub lowered: Option<Lowered>,
    /// Optimizer state stored in int8, if any.
    pub quantized: Option<Quantized>,
    /// Frozen weights, optimizer states and gradients that wait in host
    /// memory, if any.
    pub hosted: Option<Hosted>,
    /// The bytes of host memory that a faster plan keeps in use, if
    /// [`Planner::spare`] has no room for it.
    pub faster: Option<u64>,
    /// Nodes that recompute a forward value in the groups of `recompute`.
    pub recomputed: usize,
    /// Floating-point operations of the step, by [`node_flops`](crate::node_flops).
    pub flops: u64,
    /// Floating-point operations of the step planned without a budget.
    pub base_flops: u64,
    /// Planned bytes of the step planned without a budget.
    pub base_bytes: u64,
    /// The programs that [`Stages::verify`] compares `program` with, until it
    /// did.
    stages: Option<Stages>,
}

impl Fit {
    /// This plan, checked. A search tries many and checks the one it takes.
    fn checked(mut self) -> Result<Fit, FitError> {
        if let Some(stages) = self.stages.take() {
            stages.verify(&self.program, &self.plan, self.target)?;
        }
        Ok(self)
    }

    /// Whether this plan recomputes a short stretch at a time, keeps values
    /// for the backward pass in host memory, or computes an MLP in pieces of
    /// tokens, as only a step does that fits in no other way.
    pub fn last_resort(&self) -> bool {
        let values = self.hosted.as_ref().is_some_and(|h| h.values > 0);
        values || !self.recompute.apart.is_empty() || self.tokens.is_some()
    }

    /// This plan with every frozen weight that may wait in host memory there,
    /// or `None` if none may.
    pub fn all_waiting(&self) -> Result<Option<Fit>, FitError> {
        let names = host::names(&self.program, &self.graph);
        match self.target.cuda() && !names.is_empty() {
            true => self.clone().waiting(&names, self.others).map(Some),
            false => Ok(None),
        }
    }

    /// This plan with the frozen weights `names` in host memory, where the
    /// other models of the run take `others` bytes of working memory.
    fn waiting(self, names: &[String], others: u64) -> Result<Fit, FitError> {
        let from = self.program.clone();
        let fit = self.try_waiting(names, others);
        check(&fit.program, &fit.plan, &from, fit.target)?;
        Ok(fit)
    }

    /// As [`Fit::waiting`], not checked.
    fn try_waiting(mut self, names: &[String], others: u64) -> Fit {
        let before = self.total_bytes();
        self.others = others;
        host::wait_on_host(&mut self.program, names);
        self.plan = plan_for(&self.program, self.target);
        let saved = before.saturating_sub(self.total_bytes());
        for bytes in (self.lowered.iter_mut().map(|l| &mut l.f32_bytes))
            .chain(self.quantized.iter_mut().map(|q| &mut q.f32_bytes))
        {
            *bytes = bytes.saturating_sub(saved);
        }
        self.hosted = Some(Hosted::of(&self.program));
        self
    }

    /// This plan for the CPU with every frozen weight that may lie on the disk
    /// there, or as much of them as `most` bytes hold. The parts of them in memory
    /// and what frugl itself keeps count as memory outside the plan.
    fn read_in_place(mut self, most: Option<u64>) -> Result<Fit, FitError> {
        let all = host::may_wait(&self.program);
        let all = all.iter().map(|&b| self.program.buffer(b));
        let bytes: u64 = all.clone().map(|b| aligned(b.bytes())).sum();
        let kept = most.map_or(0, |most| bytes.saturating_sub(most));
        let kept = kept.next_multiple_of(DISK_ALIGN);
        let names: Vec<String> = all.map(|b| b.name.clone()).collect();
        self.plan = after(&mut self.program, self.target, |p| {
            host::read_in_place(p, &names, kept)
        })?;
        let hosted = Hosted::read_in_place(&self.program, self.graph.nodes.len());
        let ours = hosted.staged + hosted.own + kept;
        self.outside += ours;
        for bytes in (self.lowered.iter_mut().map(|l| &mut l.f32_bytes))
            .chain(self.quantized.iter_mut().map(|q| &mut q.f32_bytes))
        {
            *bytes = (*bytes + ours).saturating_sub(hosted.disk);
        }
        self.hosted = Some(hosted);
        Ok(self)
    }

    /// This plan with what `most` bytes of host memory, if given, have no room
    /// for on the disk.
    fn within_host(mut self, most: Option<u64>) -> Result<Fit, FitError> {
        let Some(most) = most else {
            return Ok(self);
        };
        let names = host::beyond(&self.program, most).map_err(|least| {
            FitError::Schedule(format!(
                "the step keeps at least {} in the computer's memory. Write --host-memory {}MiB \
                 or more, or a larger --budget, which keeps more on the GPU",
                fmt_bytes(least),
                least.div_ceil(1 << 20)
            ))
        })?;
        self.plan = after(&mut self.program, self.target, |p| {
            host::put_on_disk(p, &names)
        })?;
        self.hosted = Some(Hosted::of(&self.program));
        Ok(self)
    }

    /// The seconds that a step takes at the least, by the operations that
    /// [`frugl_plan::waits`](crate::waits) counts with.
    fn seconds(&self) -> f64 {
        let waits = self.hosted.as_ref().map_or(0.0, |h| h.waits);
        self.flops as f64 / host::GPU + waits
    }

    /// This plan with its copies from host memory moved up, within `budget`,
    /// which it fits in.
    fn started_early(mut self, budget: u64) -> Result<Fit, FitError> {
        // The other models run in the memory of the step, so it may have as
        // much as they take.
        let work = self.plan.layout.transient_bytes.max(self.others);
        let room = budget - self.total_bytes() + work;
        (self.program, self.plan) = started_early(self.program, self.plan, self.target, room)?;
        self.hosted = Some(Hosted::of(&self.program));
        Ok(self)
    }

    /// As [`Fit::started_early`] and [`Fit::within_host`], if anything waits in
    /// host memory.
    fn copies_early(self, budget: Option<u64>, most: Option<u64>) -> Result<Fit, FitError> {
        match budget {
            Some(budget) if self.hosted.is_some() => self.started_early(budget)?.within_host(most),
            _ => Ok(self),
        }
    }

    pub fn report(&self) -> Report<'_> {
        Report::new(&self.program, &self.plan).with_outside(self.outside)
    }

    /// What the budget counts: persistent plus planned transient bytes, or
    /// those of `others` if they are more, and those outside the plan.
    pub fn total_bytes(&self) -> u64 {
        let l = &self.plan.layout;
        let work = l.transient_bytes.max(self.others);
        (l.persistent_bytes.saturating_add(work)).saturating_add(self.outside)
    }

    /// The bytes of the params that the GPU holds. A run on several GPUs, or one
    /// in which nothing waits in host memory, has them in the computer's memory
    /// from their load until the first step.
    pub fn loaded_bytes(&self) -> u64 {
        let p = &self.program;
        let held = p.persistent.iter().filter(|b| !p.host.contains(b));
        let params = held.map(|&b| p.buffer(b));
        let params = params.filter(|b| b.kind == BufKind::Param);
        params.map(|b| b.bytes()).sum()
    }

    /// The most bytes that every plan of the step has live in a kernel of the
    /// updates: the values of the update of that param, those that all the
    /// updates share, the scalars and the outputs.
    fn update_bytes(&self) -> u64 {
        let p = &self.program;
        let live = &self.plan.liveness;
        let mut most = 0;
        for (i, k) in p.kernels.iter().enumerate() {
            if k.origin.phase != Phase::Update {
                continue;
            }
            // A buffer that takes over another's memory may count twice.
            let stays = |b: &usize| {
                let (id, buf) = (BufferId(*b as u32), &p.buffers[*b]);
                let update = buf.origin.phase == Phase::Update
                    && k.origin.scope.starts_with(&buf.origin.scope);
                live.live[*b].is_some_and(|iv| iv.first <= i + 1 && i < iv.last)
                    && !(live.takes[*b].is_some() && live.live[*b].unwrap().first == i + 1)
                    && (update || p.scalars.contains(&id) || p.outputs.iter().any(|o| o.1 == id))
            };
            let bytes = (0..p.buffers.len()).filter(stays);
            most = most.max(bytes.map(|b| aligned(p.buffers[b].bytes())).sum());
        }
        most
    }

    /// The extra floating-point operations of recomputation and of lower
    /// precision. A budget can also choose a plan with a little less work.
    pub fn extra_flops(&self) -> u64 {
        self.flops.saturating_sub(self.base_flops)
    }

    /// The report of a plan that fits `budget`, as `frugl plan` prints it:
    /// the updates in place, the sizes, the largest buffers at the peak,
    /// what the budget leaves to spare and what fitting it cost.
    pub fn plan_text(&self, budget: Option<u64>) -> String {
        let mut s = format!("{}\n{}", self.in_place, self.report().summary(5));
        match budget {
            Some(b) => s.push_str(&format!(
                "budget {}: fits, {} to spare\n",
                fmt_bytes(b),
                fmt_bytes(b - self.total_bytes())
            )),
            None => s.push_str("no budget\n"),
        }
        if let Some(d) = self.describe() {
            s.push_str(&d);
            s.push('\n');
        }
        s
    }

    /// What was recomputed or stored in lower precision and what it cost,
    /// or `None` if nothing was.
    pub fn describe(&self) -> Option<String> {
        let mut s = Vec::new();
        let pct = |n: u64| 100.0 * n as f64 / self.base_flops.max(1) as f64;
        let casts = (self.lowered.as_ref().map_or(0, |l| l.flops))
            .saturating_add(self.quantized.as_ref().map_or(0, |q| q.flops));
        if let Some(p) = &self.pieces {
            s.push(format!("computed in pieces: {p}"));
        }
        if let Some(r) = &self.rows {
            s.push(format!("computed in pieces: {r}"));
        }
        if let Some(t) = &self.tokens {
            s.push(format!("computed in pieces: {t}"));
        }
        if !self.recompute.is_empty() {
            // Pieces that skip what a causal mask hides can do less work
            // than the whole step, recomputation included.
            let work = self.flops - casts;
            let (extra, more, sign) = match work.checked_sub(self.base_flops) {
                Some(n) => (n, "more", '+'),
                None => (self.base_flops - work, "less", '-'),
            };
            s.push(format!(
                "recomputed in the backward pass: {}\n  \
                 {} values, {} {more} per step ({sign}{:.2}%), {} planned without recomputation",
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
                fmt_bytes(l.f32_bytes.saturating_sub(self.total_bytes())),
                fmt_flops(l.flops),
                pct(l.flops)
            ));
        }
        if let Some(q) = &self.quantized {
            s.push(format!(
                "optimizer state stored in int8: {} states, with a scale per block of up to {} values\n  \
                 {} less than in f32, {} more per step to read and store it (+{:.2}%)",
                q.states.len(),
                BLOCK,
                fmt_bytes(q.f32_bytes.saturating_sub(self.total_bytes())),
                fmt_flops(q.flops),
                pct(q.flops)
            ));
        }
        if let Some(h) = &self.hosted {
            s.push(h.to_string());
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
    /// No plan fits the budget. `best` is the smallest found. `more` gives
    /// what each `allow` line the program does not have would give: bf16
    /// activations, int8 optimizer state and, if neither fits alone, both.
    TooBig {
        budget: u64,
        best: Box<Fit>,
        more: Vec<(Allow, Result<Fit, FitError>)>,
    },
}

impl fmt::Display for FitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FitError::Schedule(m) => f.write_str(m),
            FitError::Internal(m) => write!(
                f,
                "internal error: bad memory plan: {m}\n\
                 This is a mistake in frugl and it stopped before the step ran. Please report it \
                 with the program at https://github.com/ambujone/frugl/issues. Another `--budget`, \
                 or none, can give a plan that passes the check"
            ),
            FitError::TooBig { budget, best, more } => {
                let total = best.total_bytes();
                writeln!(
                    f,
                    "training step does not fit: budget {}, smallest plan {}, over by {}",
                    fmt_bytes(*budget),
                    fmt_bytes(total),
                    fmt_bytes(total - *budget)
                )?;
                if best.outside > 0 {
                    writeln!(f, "  with {} outside the arena", fmt_bytes(best.outside))?;
                }
                if best.others > best.plan.layout.transient_bytes {
                    writeln!(
                        f,
                        "  with {} of working memory for what runs beside the step, such as \
                         evaluation, more than the step takes",
                        fmt_bytes(best.others)
                    )?;
                }
                writeln!(f, "  recomputing {}", best.recompute)?;
                if let Some(p) = &best.pieces {
                    writeln!(f, "  computing {p}")?;
                }
                if let Some(r) = &best.rows {
                    writeln!(f, "  computing {r}")?;
                }
                if let Some(t) = &best.tokens {
                    writeln!(f, "  computing {t}")?;
                }
                if let Some(l) = &best.lowered {
                    writeln!(f, "  storing {} values in {}", l.values, l.dtype)?;
                }
                if let Some(q) = &best.quantized {
                    writeln!(f, "  storing {} optimizer states in int8", q.states.len())?;
                }
                if let Some(h) = &best.hosted {
                    writeln!(
                        f,
                        "  with {} of {} in host memory",
                        fmt_bytes(h.bytes),
                        match h.bytes == h.frozen {
                            true => "frozen weights",
                            false => "weights, optimizer states and gradients",
                        }
                    )?;
                }
                write!(f, "{}", best.report().breakdown(10))?;
                for line in self.allow_lines() {
                    write!(f, "\n  {line}")?;
                }
                if more.iter().all(|m| m.1.is_err()) {
                    let lead = match more.is_empty() {
                        true => "the",
                        false => "without a new `allow` line, the",
                    };
                    write!(
                        f,
                        "\n  {lead} smallest budget that fits is {} ({total} bytes)",
                        fmt_bytes(total)
                    )?;
                }
                Ok(())
            }
        }
    }
}

impl FitError {
    /// What each `allow` line that the program does not have would give,
    /// such as ``with `allow store int8 for optimizer` it fits: 7.90 GiB,
    /// recomputing nothing``. Empty unless no plan fits.
    pub fn allow_lines(&self) -> Vec<String> {
        let FitError::TooBig { budget, more, .. } = self else {
            return Vec::new();
        };
        more.iter()
            .filter_map(|(allow, r)| match r {
                Ok(fit) => Some(format!(
                    "with `{}` it fits: {}, recomputing {}",
                    allow.line(),
                    fmt_bytes(fit.total_bytes()),
                    fit.recompute
                )),
                Err(FitError::TooBig { best, .. }) => Some(format!(
                    "with `{}` the smallest plan is {}, still over by {}",
                    allow.line(),
                    fmt_bytes(best.total_bytes()),
                    fmt_bytes(best.total_bytes() - budget)
                )),
                Err(_) => None,
            })
            .collect()
    }
}

impl std::error::Error for FitError {}

/// Plans the training step graph `g` within `budget` bytes, if given,
/// storing values in lower precision only where `allow` permits it.
///
/// The step always gets its optimizer updates moved up (see
/// [`rewrite`]), which costs nothing, and computes again what costs next to
/// nothing (see [`inline`]). If it then does not fit, plans that
/// recompute more and more forward values in the backward pass are tried
/// in order of extra work and the first that fits is returned:
///
/// 1. cheap ops (see [`Tier::Cheap`]), such as layernorms and bias adds,
///    in layer 0, then layers 0 and 1, and so on through every layer, then
///    also outside the layers,
/// 2. on top of that, every op of layer 0, then layers 0 and 1, and so on,
///    keeping only the values each layer reads from the one before (the
///    residual stream), then also every op outside the layers.
///
/// If no plan fits, not even with frozen weights in host memory, plans that
/// recompute the layers a stretch at a time, such as one sublayer, are tried
/// too. They keep the values between the stretches.
///
/// If none of these fits either, large scores of attention are computed for some
/// rows at a time (see [`rows`]). On CUDA the values that the backward pass
/// needs then wait in host memory. This is for long texts and for many of them.
///
/// If the logits are large, each of these plans can also compute the head
/// and the loss in pieces (see [`pieces`]). That takes no more FLOPs, but
/// the products of fewer rows run slower, which counts as extra work here
/// (see [`Pieces::slower`]). The plans in pieces are merged with the others
/// by extra work, so a step that fits with less recomputation than that
/// keeps whole logits.
///
/// If `allow` gives a type for activations, each of these plans is also
/// tried with every forward value the backward pass reads stored in that
/// type. Its extra work is the recomputation plus one FLOP for each
/// element converted. If `allow` gives int8 for the optimizer, each plan
/// is also tried with the optimizer state in int8 (see [`Int8State`]), and
/// with both if both are allowed. Its extra work counts the ops that read
/// and store the state. The lists are merged by extra work, with f32 first
/// when they tie, then bf16 activations, then int8 state, so lower
/// precision is used only when no plan that is as cheap fits.
///
/// Each plan is scheduled for the CPU and packed. Its real planned size
/// is what counts. A plan is skipped only when a lower bound on its size
/// shows that it is over the budget and, if no plan fits, that it is not
/// the smallest. The error then holds the smallest plan and what each
/// permission the program does not have would give.
pub fn fit(g: &Graph, budget: Option<u64>, allow: Allow) -> Result<Fit, FitError> {
    fit_for(g, budget, allow, Target::Cpu)
}

/// As [`fit`], with the step scheduled for `target`, so that the planned
/// sizes are those of the program that `target` runs.
pub fn fit_for(
    g: &Graph,
    budget: Option<u64>,
    allow: Allow,
    target: Target,
) -> Result<Fit, FitError> {
    Planner::new(Cow::Borrowed(g), target).fit(budget, allow)
}

/// Plans `g`, the step of a small copy of the program that `like` is the plan
/// of, in the way of `like`: it recomputes the same kinds of ops in the same
/// share of the layers, cuts the logits in pieces if `like` does and stores
/// the same values in lower precision, however little memory that saves.
pub fn fit_like(g: &Graph, like: &Fit) -> Result<Fit, FitError> {
    let layers = |g: &Graph| {
        let layers = g.nodes.iter().filter_map(|n| n.origin.layer);
        layers.max().map_or(1, |l| l as usize + 1)
    };
    let (few, all) = (layers(g), layers(&like.graph));
    let theirs = |l: Option<u16>| l.map(|l| (l as usize * all / few) as u16);
    // Three pieces have a first, a middle and a last one.
    let cut = (like.pieces).and_then(|p| pieces_of(g, 0, |rows| rows.div_ceil(p.count.min(3))));
    let (g, cut) = match &cut {
        Some((g, p)) => (g, Some(*p)),
        None => (g, None),
    };
    let few_tokens =
        (like.tokens).and_then(|t| tokens_of(g, |rows, _| rows.div_ceil(t.count.min(3))));
    let (g, cut_tokens) = match &few_tokens {
        Some((g, t)) => (g, Some(*t)),
        None => (g, None),
    };
    let few_rows = like
        .rows
        .and_then(|r| rows_of(g, |rows, _| rows.div_ceil(r.count.min(3))));
    let (g, cut_rows) = match &few_rows {
        Some((g, r)) => (g, Some(*r)),
        None => (g, None),
    };
    let r = &like.recompute;
    let inline = inline(g, like.target);
    let scores = match like.target.cuda() && !r.scores.is_empty() {
        true => scores(g),
        false => vec![false; g.nodes.len()],
    };
    let apart = match r.apart.is_empty() {
        true => Vec::new(),
        false => {
            // A small copy may have fewer ways.
            let mut ways = stops_of(g, like.target);
            ways.truncate(r.way + 1);
            let mut stops = ways.pop().unwrap_or_default();
            for (stop, n) in stops.iter_mut().zip(&g.nodes) {
                *stop &= r.apart.contains(&theirs(n.origin.layer));
            }
            stops
        }
    };
    let tiers = tiers(g, |l| r.tier(theirs(l)));
    let mut marks = Cuts::new(g).recomputed(&tiers, &apart);
    for (i, m) in marks.iter_mut().enumerate() {
        let layer = theirs(g.nodes[i].origin.layer);
        *m |= match tiers[i] {
            Tier::Keep => inline[i],
            Tier::Cheap => scores[i] && r.scores.contains(&layer),
            Tier::Worth(_) | Tier::All => false,
        };
    }
    let store = Store {
        activations: like.lowered.as_ref().map(|l| l.dtype),
        int8: like.quantized.is_some(),
    };
    // The scores of attention that a layer computes twice come from products
    // of two batches of matrices.
    let score = |i: usize| {
        let n = &g.nodes[i];
        matches!(n.op, Op::MatMul { .. }) && g.ty(n.args[1]).shape.len() > 2
    };
    let again = |i: usize| r.twice.contains(&theirs(g.nodes[i].origin.layer));
    let twice = (0..marks.len()).map(|i| marks[i] && score(i) && again(i));
    let known = Known {
        pieces: cut.is_some(),
        recompute: r.clone(),
        twice: twice.collect(),
        marks,
        extra: 0,
        short: !r.apart.is_empty() || like.tokens.is_some(),
    };
    let mut fit = make(g, &known, store, like.target)?;
    (fit.pieces, fit.rows, fit.tokens) = (cut, cut_rows, cut_tokens);
    fit.checked()
}

/// The ways to cut the forward pass of `g` into stretches (see [`stops`]).
fn stops_of(g: &Graph, target: Target) -> Vec<Vec<bool>> {
    let parts = match target.cuda() {
        true => in_parts(g),
        false => Vec::new(),
    };
    stops(g, &parts)
}

/// How a plan stores what may be lowered.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
struct Store {
    activations: Option<DType>,
    int8: bool,
}

const F32: Store = Store {
    activations: None,
    int8: false,
};

/// The prices of [`Tier::Worth`] that the search tries, in FLOPs for each
/// byte kept. An f32 product of a GEMM costs half its inner axis in FLOPs for
/// each of its bytes. So at 16 a group recomputes elementwise ops and the
/// products over up to 32 numbers, and at 256 also those over up to 512,
/// such as the scores of heads of 64 values.
const PRICES: [u64; 2] = [16, 256];

/// One recomputation of the step or of the step in pieces.
#[derive(Clone)]
struct Known {
    pieces: bool,
    recompute: Recompute,
    marks: Vec<bool>,
    /// Those of `marks` to compute twice (see [`rewrite_mapped`]).
    twice: Vec<bool>,
    /// The FLOPs of what it recomputes and what the pieces count for.
    extra: u64,
    /// Whether it computes what it recomputes and reads in slices only once (see
    /// [`for_each_reader`](crate::remat::for_each_reader)).
    short: bool,
}

/// What a search gives with more allowed.
type Tried = (Allow, Result<Fit, FitError>);

fn too_big(budget: u64, best: Fit) -> FitError {
    FitError::TooBig {
        budget,
        best: Box::new(best),
        more: Vec::new(),
    }
}

/// The bytes that a planned step takes outside its plan.
type Outside<'a> = Arc<dyn Fn(&KernelProgram) -> u64 + Send + Sync + 'a>;

/// The budget search of [`fit`] for one step graph. It keeps the planned
/// size and the work of each plan it makes, so that a later search of the
/// same step, with another budget or `allow`, makes only the plans it has
/// not seen and the one it returns. Its results are those of [`fit_for`].
#[derive(Clone)]
pub struct Planner<'a> {
    g: Cow<'a, Graph>,
    target: Target,
    /// See [`Planner::counting`].
    outside: Option<Outside<'a>>,
    /// See [`Planner::leave`].
    room: u64,
    /// See [`Planner::beside`].
    others: u64,
    others_waiting: u64,
    /// See [`Planner::on_gpu`].
    on_gpu: bool,
    /// See [`Planner::host_memory`].
    host_memory: Option<u64>,
    /// See [`Planner::spare`].
    spare: Option<u64>,
    /// See [`Planner::disk`].
    disk: Option<u64>,
    /// The values that every plan computes where it reads them.
    inline: Vec<bool>,
    /// The large scores of attention in the step and in the step in pieces,
    /// for a target that can compute them in parts.
    scores: [Vec<bool>; 2],
    /// Those that a layer may compute twice (see [`Recompute::twice`]).
    twice: [Vec<bool>; 2],
    /// The step in pieces (see [`pieces`]) with its `inline`, if its logits
    /// can be cut.
    cut: Option<(Graph, Pieces, Vec<bool>)>,
    /// The cuts of the step and of the step in pieces, once a search needed
    /// them.
    cuts: Arc<[OnceLock<Cuts>; 2]>,
    /// The recomputations of the step still to try, in order, those of the
    /// step in pieces, for each those that compute scores twice and those
    /// that recompute what is worth it at a price.
    /// The last two lists recompute a stretch at a time, in the step and in
    /// the step in pieces, and are empty until a search needs them.
    cands: [std::vec::IntoIter<Recompute>; 8],
    /// The next ones of each, made at once, and the next distinct one.
    ahead: [VecDeque<Known>; 8],
    next: [Option<Known>; 8],
    /// The distinct recomputations reached so far, in order.
    plans: Vec<Known>,
    /// The ways to cut the step and the step in pieces into stretches, and how
    /// many of `plans` recompute whole groups, once a search needed to know.
    stretches: Option<([Vec<Vec<bool>>; 2], usize)>,
    /// Whether the search may recompute a stretch at a time.
    apart: bool,
    /// How the attention of the step is cut, in a planner for long texts.
    rows: Option<Rows>,
    /// How its widest values are cut, if they are.
    tokens: Option<Tokens>,
    /// Whether the values for the backward pass wait in host memory, as they
    /// do in a planner for long texts on CUDA.
    values: bool,
    /// The planners for long texts, that with larger pieces first, if the step has
    /// them, once a search needed them.
    long: [Option<Option<Box<Planner<'a>>>>; 2],
    /// The [`Bound`] of the step and that of the step in pieces.
    bounds: [Option<Arc<Bound>>; 2],
    /// What [`Bound::transient`] gives for each plan with its activations
    /// stored as given.
    transient: HashMap<(usize, Option<DType>), u64>,
    /// What [`Bound::close`] gives for those that this does not rule out.
    close: HashMap<(usize, Option<DType>), u64>,
    /// The most bytes alive at once beside the updates in each plan made with
    /// its state in f32, but for CUDA. Its state in int8 changes only the
    /// updates.
    beside: HashMap<(usize, Option<DType>), u64>,
    /// The persistent bytes with the optimizer state in int8, or `None` if
    /// int8 can store none of it, once a search needed to know.
    int8: Option<Option<u64>>,
    /// What [`Fit::update_bytes`] gives for the first plan with its state in
    /// f32 and in int8. No recomputation changes it.
    updates: [u64; 2],
    /// The extra work of each plan as it is stored, once it was needed.
    work: HashMap<(usize, Store), u64>,
    /// The persistent, the transient and the outside bytes of each plan made,
    /// and those of its values in host memory.
    bytes: HashMap<(usize, Store), [u64; 4]>,
    /// The most bytes of values that a plan may keep in host memory.
    most_values: u64,
    /// The smallest plan that the search made so far, the last on a tie, so
    /// that the search need not make the one it returns again.
    made: Option<(usize, Store, Fit)>,
}

impl<'a> Planner<'a> {
    pub fn new(g: Cow<'a, Graph>, target: Target) -> Planner<'a> {
        let fwd = forward(&g);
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
        // What is worth it at the next price, a quarter of the groups at a
        // time, as each plan takes time.
        let mut worth = Vec::new();
        let mut w = r.clone();
        for price in PRICES {
            w.worth.push((price, Vec::new()));
            for some in r.cheap.chunks(r.cheap.len().div_ceil(4)) {
                w.worth.last_mut().expect("just pushed").1.extend(some);
                worth.push(w.clone());
            }
        }
        let scores_of = |g: &Graph| match target.cuda() {
            true => scores(g),
            false => vec![false; g.nodes.len()],
        };
        let large = scores_of(&g);
        if large.contains(&true) {
            // A quarter of the layers at a time, as each plan takes time.
            for some in r.cheap.clone().chunks(r.cheap.len().div_ceil(4)) {
                r.scores.extend(some);
                cands.push(r.clone());
            }
        }
        let mut again = Vec::new();
        for g in layers.iter().map(|&l| Some(l)).chain([None]) {
            r.all.push(g);
            if !r.scores.is_empty() {
                let twice = r.all.clone();
                again.push(Recompute { twice, ..r.clone() });
                // The scores of the other layers may not pay any more.
                let scores = std::mem::take(&mut r.scores);
                cands.push(r.clone());
                r.scores = scores;
            }
            cands.push(r.clone());
        }
        let cut = pieces(&g).map(|(g, p)| {
            let inline = inline(&g, target);
            (g, p, inline)
        });
        let in_pieces = |cands: &Vec<Recompute>| match cut {
            Some(_) => cands.clone().into_iter(),
            None => Vec::new().into_iter(),
        };
        let twice_of = |g: &Graph| {
            let both = scores_of(g).into_iter().zip(in_parts(g));
            both.map(|(score, part)| score && part).collect()
        };
        Planner {
            inline: inline(&g, target),
            scores: [large, cut.as_ref().map_or(Vec::new(), |c| scores_of(&c.0))],
            twice: [
                twice_of(&g),
                cut.as_ref().map_or(Vec::new(), |c| twice_of(&c.0)),
            ],
            cands: [
                cands.clone().into_iter(),
                in_pieces(&cands),
                again.clone().into_iter(),
                in_pieces(&again),
                worth.clone().into_iter(),
                in_pieces(&worth),
                Vec::new().into_iter(),
                Vec::new().into_iter(),
            ],
            cut,
            cuts: Arc::default(),
            g,
            target,
            outside: None,
            room: 0,
            others: 0,
            others_waiting: 0,
            on_gpu: false,
            host_memory: None,
            spare: None,
            disk: None,
            ahead: std::array::from_fn(|_| VecDeque::new()),
            next: std::array::from_fn(|_| None),
            plans: Vec::new(),
            stretches: None,
            apart: false,
            rows: None,
            values: false,
            tokens: None,
            long: [None, None],
            bounds: [None, None],
            transient: HashMap::new(),
            close: HashMap::new(),
            beside: HashMap::new(),
            int8: None,
            updates: [0; 2],
            work: HashMap::new(),
            bytes: HashMap::new(),
            most_values: u64::MAX,
            made: None,
        }
    }

    /// Counts what `outside` gives for the program of each plan as part of
    /// its size: memory that the backend takes for it outside the plan.
    pub fn counting(mut self, outside: impl Fn(&KernelProgram) -> u64 + Send + Sync + 'a) -> Self {
        self.outside = Some(Arc::new(outside));
        self
    }

    /// Counts at least `room` bytes outside each plan from now on.
    pub fn leave(&mut self, room: u64) {
        self.room = room;
        self.made = None;
    }

    /// As [`Planner::leave`], in `fit` too, the plan that this gave without a
    /// budget.
    pub fn leave_with(&mut self, room: u64, fit: &mut Fit) {
        self.leave(room);
        fit.outside = fit.outside.max(room);
        fit.base_bytes = fit.total_bytes();
    }

    /// Counts at least `others` bytes of working memory in each plan from now
    /// on: what another model of the run takes in the memory of the step. In
    /// a plan with weights in host memory it is `waiting`, as a model that
    /// reads such a weight needs room for a copy of it.
    pub fn beside(&mut self, others: u64, waiting: u64) {
        self.others = others;
        self.others_waiting = waiting;
        self.made = None;
    }

    /// Keeps every weight on the GPU, so no plan lets one wait in host memory.
    pub fn on_gpu(mut self) -> Self {
        self.on_gpu = true;
        self
    }

    /// Keeps at most `most` bytes of host memory in use. The frozen weights
    /// that it has no room for lie on the disk. For the CPU the budget says how
    /// much memory there is, so there this only allows that.
    pub fn host_memory(&mut self, most: Option<u64>) {
        self.host_memory = most;
    }

    /// Takes a plan in which more weights wait than have to only if it keeps at
    /// most `most` bytes of host memory in use. Nothing goes to the disk for it.
    pub fn spare(mut self, most: Option<u64>) -> Self {
        self.spare = most;
        self
    }

    /// Lets at most `most` bytes of the disk hold frozen weights in a step for
    /// the CPU. The rest of them stays in memory, which the budget counts.
    pub fn disk(mut self, most: Option<u64>) -> Self {
        self.disk = most;
        self
    }

    /// The step or the step in pieces, and the values that every plan of it
    /// computes where it reads them.
    fn step(&self, pieces: bool) -> (&Graph, &[bool]) {
        match &self.cut {
            Some((g, _, inline)) if pieces => (g, inline),
            _ => (&self.g, &self.inline),
        }
    }

    /// The step this plans.
    pub fn graph(&self) -> &Graph {
        &self.g
    }

    /// Plans the step as [`Planner::fit`] does. If no plan fits, `more` is
    /// empty: it does not look for what other `allow` lines would give.
    pub fn fit_as_allowed(&mut self, budget: Option<u64>, allow: Allow) -> Result<Fit, FitError> {
        if let Some(budget) = budget.filter(|&b| self.scores_alone() > b) {
            // The comparison with the whole step needs its first plan.
            self.reach();
            if let Ok(fit) = self.fit_longs(budget, allow, None)? {
                return Ok(fit);
            }
        }
        let (budget, best) = match self.search(budget, allow)? {
            Ok(fit) => return fit.copies_early(budget, self.host_memory),
            Err(e) => e,
        };
        let best = match self.with_host(budget, allow, best)? {
            Ok(fit) => return Ok(fit),
            Err(best) => best,
        };
        // Only now, so that a step that fits without them keeps its plan.
        self.cut_apart();
        self.apart = true;
        let fit = self.fit_apart(budget, allow, best);
        self.apart = false;
        let best = match fit? {
            Ok(fit) => return Ok(fit),
            Err(best) => best,
        };
        let fit = self.fit_longs(budget, allow, Some(best))?;
        fit.map_err(|best| too_big(budget, best.expect("a smaller plan or the one given")))
    }

    /// The least bytes that a step on CUDA takes if it computes all rows of a head at
    /// once: its backward pass reads the scores, which a GEMM sums in f32. 0 if no
    /// attention trains or a planner for long texts already cut it. Attention with
    /// a mask from the data does not count, as it may run by tiles, which store no
    /// scores.
    fn scores_alone(&self) -> u64 {
        if !self.target.cuda() || self.rows.is_some() {
            return 0;
        }
        let by_tiles = |n: &Node| {
            let p = self.g.node(n.args[0]);
            p.op == Op::Softmax && self.g.node(p.args[0]).op == Op::Where
        };
        let softmax = |n: &&Node| n.op == Op::SoftmaxBwd && n.ty.rank() > 2 && !by_tiles(n);
        let scores = self.g.nodes.iter().filter(softmax);
        let head = |n: &Node| 4 * n.ty.shape.iter().rev().take(2).product::<usize>() as u64;
        scores.map(head).max().unwrap_or(0)
    }

    /// The step as [`Planner::fit_long`] fits it, with larger pieces if they fit. Else
    /// the smallest plan of those and of `best`.
    fn fit_longs(
        &mut self,
        budget: u64,
        allow: Allow,
        mut best: Option<Fit>,
    ) -> Result<Result<Fit, Option<Fit>>, FitError> {
        for small in [false, true] {
            match self.fit_long(small, budget, allow, best.as_ref())? {
                Some(Ok(fit)) => return Ok(Ok(fit)),
                Some(Err(long)) => {
                    let less = |b: &Fit| long.total_bytes() < b.total_bytes();
                    if best.as_ref().is_none_or(less) {
                        best = Some(long);
                    }
                }
                None => {}
            }
        }
        Ok(Err(best))
    }

    /// Fits the step with its attention in pieces and its values in host memory,
    /// or gives the smallest such plan. With `small` the pieces are smaller and
    /// the widest values of each layer are in pieces too. `None` if the step has
    /// none. The values take up to 1.5 times the budget, as a computer has about
    /// twice the memory of its GPU. If none fits with that, they take as much as
    /// [`Planner::host_memory`] says. Where the attention stays whole, this takes
    /// the time only if `best`, the smallest plan so far, fits or is a quarter
    /// smaller without the values that would wait. All that waits then stays
    /// within [`Planner::host_memory`] or else [`Planner::spare`].
    fn fit_long(
        &mut self,
        small: bool,
        budget: u64,
        allow: Allow,
        best: Option<&Fit>,
    ) -> Result<Option<Result<Fit, Fit>>, FitError> {
        let mut long = match self.long[small as usize].take() {
            Some(long) => long,
            None => self.for_long(small).map(Box::new),
        };
        let whole = long.as_ref().is_some_and(|l| l.rows.is_none());
        let room = self.host_memory.or(self.spare).filter(|_| whole);
        let few = (budget.saturating_mul(3) / 2).min(room.unwrap_or(u64::MAX));
        let most_values = few.max(self.host_memory.unwrap_or(0));
        // No plan is smaller than what one of its kernels reads.
        let pays = match best {
            None => true,
            Some(best) => {
                let total = best.total_bytes();
                let less = total.saturating_sub(host::values_at_peak(&best.program, &best.plan));
                less <= budget || less <= total / 4 * 3 && widest(&best.program) <= budget
            }
        };
        let tries = long.as_mut().filter(|l| l.rows.is_some() || pays);
        let fit = tries.map(|l| {
            (l.room, l.others, l.others_waiting) = (self.room, self.others, self.others_waiting);
            (l.host_memory, l.spare) = (self.host_memory, self.spare);
            let mut within = |most| {
                (l.made, l.most_values) = (None, most);
                l.fit_as_allowed(Some(budget), allow)
            };
            match within(few) {
                Err(FitError::TooBig { .. }) if few < most_values => within(most_values),
                fit => fit,
            }
        });
        self.long[small as usize] = Some(long);
        let mut fit = match fit {
            None => return Ok(None),
            Some(Ok(fit)) => Ok(fit),
            Some(Err(FitError::TooBig { best, .. })) => Err(*best),
            Some(Err(e)) => return Err(e),
        };
        let (Ok(f) | Err(f)) = &mut fit;
        let values = f.hosted.as_ref().map_or(0, |h| h.values);
        let keeps = f.hosted.as_ref().map_or(0, Hosted::in_memory);
        if values > most_values || room.is_some_and(|room| keeps > room) {
            return Ok(None);
        }
        // Compared with the whole step.
        f.base_flops = self.work(0, F32);
        f.base_bytes = self.bytes(0, F32)?;
        Ok(Some(fit))
    }

    /// A planner of the step on a long text or on many: with large attention in
    /// pieces and, on CUDA, with the values for the backward pass in host memory. What it
    /// plans takes long to schedule, so it recomputes a quarter of the layers
    /// more at a time, all with their scores computed twice. With `small` it cuts
    /// as [`narrow`] does, and as only a text too long for the other cut needs that,
    /// it recomputes every layer at once.
    fn for_long(&self, small: bool) -> Option<Planner<'a>> {
        if self.is_long() {
            return None;
        }
        let values = self.target.cuda() && !self.on_gpu;
        let (g, rows, tokens) = match small {
            true => {
                let (g, tokens, rows) = narrow(&self.g)?;
                (Cow::Owned(g), Some(rows), Some(tokens))
            }
            false => match rows(&self.g) {
                Some((g, rows)) => (Cow::Owned(g), Some(rows), None),
                None if values => (self.g.clone(), None, None),
                None => return None,
            },
        };
        let mut long = Planner::new(g, self.target);
        (long.outside, long.on_gpu) = (self.outside.clone(), self.on_gpu);
        (long.rows, long.tokens, long.values) = (rows, tokens, values);
        let groups = long.layers();
        let mut cands = Vec::new();
        for k in if small { 4..=4 } else { 1..=4 } {
            let all = groups[..(groups.len() * k).div_ceil(4)].to_vec();
            cands.push(Recompute {
                cheap: groups.clone(),
                twice: all.clone(),
                all,
                ..Recompute::default()
            });
        }
        // The step as it is comes first, as every plan is compared with it.
        long.cands = std::array::from_fn(|_| Vec::new().into_iter());
        if !small {
            long.cands[0] = vec![Recompute::default()].into_iter();
        }
        let pieces = long.cut.is_some() as usize;
        let scores = long.scores[pieces].contains(&true) as usize;
        long.cands[2 * scores + pieces] = match 2 * scores + pieces {
            0 if !small => [vec![Recompute::default()], cands].concat(),
            _ => cands,
        }
        .into_iter();
        Some(long)
    }

    /// Whether this is a planner that [`Planner::for_long`] gave.
    fn is_long(&self) -> bool {
        self.rows.is_some() || self.values || self.tokens.is_some()
    }

    /// The groups of the forward pass, the nodes outside the layers last.
    fn layers(&self) -> Vec<Option<u16>> {
        let fwd = forward(&self.g);
        let nodes = self.g.nodes.iter().zip(&fwd).filter(|(_, f)| **f);
        let mut groups: Vec<Option<u16>> = nodes.map(|(n, _)| n.origin.layer).collect();
        groups.sort_unstable_by_key(|l| (l.is_none(), *l));
        groups.dedup();
        groups
    }

    /// Fits the step with the plans that recompute a stretch at a time too.
    /// Returns the smallest plan if none fits, which may be `best`.
    fn fit_apart(
        &mut self,
        budget: u64,
        allow: Allow,
        best: Fit,
    ) -> Result<Result<Fit, Fit>, FitError> {
        if self.end() == self.whole() && !self.reach() {
            return Ok(Err(best));
        }
        let small = match self.search(Some(budget), allow)? {
            Ok(fit) => return Ok(Ok(fit.copies_early(Some(budget), self.host_memory)?)),
            Err((_, small)) => small,
        };
        let fit = self.with_host(budget, allow, small)?;
        Ok(fit.map_err(|small| {
            let less = small.total_bytes() < best.total_bytes();
            if less { small } else { best }
        }))
    }

    /// Adds the plans that recompute a stretch at a time, in a quarter of the
    /// groups, then in half of them and so on, once every other plan is known.
    fn cut_apart(&mut self) {
        if self.stretches.is_some() {
            return;
        }
        while self.reach() {}
        let mut steps = vec![&*self.g];
        steps.extend(self.cut.as_ref().map(|c| &c.0));
        let mut ways = each(&steps, |g| stops_of(g, self.target)).into_iter();
        let ways: [Vec<Vec<bool>>; 2] = std::array::from_fn(|_| ways.next().unwrap_or_default());
        let groups = self.layers();
        for (pieces, ways) in ways.iter().enumerate() {
            // A long text needs its logits in pieces and has no memory for scores.
            let long = self.is_long();
            if long && self.cut.is_some() && pieces == 0 {
                continue;
            }
            let mut cands = Vec::new();
            for (k, way) in (1..=4).flat_map(|k| (0..ways.len()).map(move |way| (k, way))) {
                let all = groups[..(groups.len() * k).div_ceil(4)].to_vec();
                let r = Recompute {
                    cheap: groups.clone(),
                    apart: all.clone(),
                    all: all.clone(),
                    way,
                    ..Recompute::default()
                };
                if self.scores[pieces].contains(&true) {
                    let scores = groups.clone();
                    if !long {
                        cands.push(Recompute {
                            scores,
                            ..r.clone()
                        });
                    }
                    cands.push(Recompute {
                        twice: all,
                        ..r.clone()
                    });
                    if long {
                        continue;
                    }
                }
                cands.push(r);
            }
            self.cands[6 + pieces] = cands.into_iter();
        }
        self.stretches = Some((ways, self.plans.len()));
    }

    /// How many of `plans` recompute whole groups.
    fn whole(&self) -> usize {
        (self.stretches.as_ref()).map_or(self.plans.len(), |s| s.1)
    }

    /// How many of `plans` a search may take.
    fn end(&self) -> usize {
        match self.apart {
            true => self.plans.len(),
            false => self.whole(),
        }
    }

    /// As [`Planner::with_few_on_host`], within [`Planner::host_memory`] if
    /// that is given. The plan with every frozen weight in host memory or on the
    /// disk is tried too, as the GPU can have more room for less recomputation
    /// than the copies cost. The faster one is taken if [`Planner::spare`] has
    /// room for it.
    fn with_host(
        &mut self,
        budget: u64,
        allow: Allow,
        best: Fit,
    ) -> Result<Result<Fit, Fit>, FitError> {
        let most = self.host_memory;
        if most.is_some() && self.target == Target::Cpu {
            return self.with_all_on_disk(budget, allow, best);
        }
        let mut few = match self.with_few_on_host(budget, allow, best.clone())? {
            Ok(fit) => fit.within_host(most)?,
            Err(best) => return Ok(Err(best)),
        };
        let mut names = host::names(&best.program, &best.graph);
        let frozen = |n: &String| best.graph.params.iter().any(|p| p.name == *n);
        let given = few.hosted.as_ref().map_or(&[][..], |h| &h.names);
        names.retain(|n| frozen(n) || given.contains(n));
        let every = best.clone().waiting(&names, self.others_waiting)?;
        let mut room = budget + best.total_bytes().saturating_sub(every.total_bytes());
        for _ in 0..40 {
            let Ok(mut plan) = self.search(Some(room), allow)? else {
                break;
            };
            let every = plan.clone().waiting(&names, self.others_waiting)?;
            let over = every.total_bytes().saturating_sub(budget);
            if over == 0 {
                let all = host::by_cost(&every).into_iter();
                let (mut names, states): (Vec<_>, Vec<_>) = all.partition(frozen);
                let weights = names.len();
                names.extend(states);
                // Each try is a copy of the plan and has no use for its graph.
                let graph = std::mem::take(&mut plan.graph);
                let mut less = self.bring_back(&plan, every, &mut names, weights, budget)?;
                less.graph = graph;
                // More weights off the GPU can need more host memory.
                let less = less.started_early(budget)?.within_host(most);
                if let Ok(less) = less
                    && less.seconds() < few.seconds()
                {
                    let keeps = less.hosted.as_ref().map_or(0, Hosted::in_memory);
                    if self.spare.is_none_or(|most| keeps <= most) {
                        return Ok(Ok(less));
                    }
                    few.faster = Some(keeps);
                }
                return Ok(Ok(few));
            }
            room = room.saturating_sub(over);
        }
        Ok(Ok(few))
    }

    /// Fits the step for the CPU in `budget` bytes, which `best`, the smallest
    /// plan, is over, with its frozen weights on the disk. Returns the smallest
    /// plan with them there if none fits.
    fn with_all_on_disk(
        &mut self,
        budget: u64,
        allow: Allow,
        best: Fit,
    ) -> Result<Result<Fit, Fit>, FitError> {
        let before = best.total_bytes();
        let best = best.read_in_place(self.disk)?;
        if best.total_bytes() > budget {
            return Ok(Err(best));
        }
        let mut room = budget + before - best.total_bytes();
        for _ in 0..40 {
            let Ok(fit) = self.search(Some(room), allow)? else {
                break;
            };
            let fit = fit.read_in_place(self.disk)?;
            let over = fit.total_bytes().saturating_sub(budget);
            if over == 0 {
                return Ok(Ok(fit));
            }
            room = room.saturating_sub(over);
        }
        Ok(Ok(best))
    }

    /// Fits `best`, the smallest plan, in `budget` bytes, which it is over,
    /// with frozen weights that wait in host memory. A copy to the GPU takes
    /// about as long as the recomputation that frees as many bytes, or
    /// longer on a fast GPU, so weights wait only if no other plan fits and
    /// then as few as it takes. Returns the smallest plan if none fits.
    fn with_few_on_host(
        &mut self,
        budget: u64,
        allow: Allow,
        best: Fit,
    ) -> Result<Result<Fit, Fit>, FitError> {
        if !self.target.cuda() || self.on_gpu {
            return Ok(Err(best));
        }
        let all = host::names(&best.program, &best.graph);
        if all.is_empty() {
            return Ok(Err(best));
        }
        // Each try is a copy of the plan. They have no use for its graph.
        let mut best = best;
        let graph = std::mem::take(&mut best.graph);
        let waiting = |names: &[String]| best.clone().try_waiting(names, self.others_waiting);
        let every = waiting(&all);
        if every.total_bytes() > budget {
            let small = every.total_bytes() < best.total_bytes();
            let mut fit = if small { every } else { best };
            fit.graph = graph;
            return Ok(Err(fit));
        }
        // Bring back each state and then each weight that the budget has room
        // for, the one that costs the most copying for what it frees first.
        // The states are many, so this finds how many of them have to wait.
        let mut fit = every;
        let weights: HashSet<String> = (fit.program.host.iter())
            .map(|&b| fit.program.buffer(b))
            .filter(|b| b.kind == BufKind::Param)
            .map(|b| b.name.clone())
            .collect();
        let all = host::by_cost(&fit).into_iter();
        let (mut names, mut states): (Vec<_>, Vec<_>) = all.partition(|n| weights.contains(n));
        let mut few = 0;
        while few < states.len() {
            let n = (few + states.len()) / 2;
            let with = waiting(&[&names, &states[..n]].concat());
            if with.total_bytes() <= budget {
                states.truncate(n);
                fit = with;
            } else {
                few = n + 1;
            }
        }
        let left = names.len();
        names.append(&mut states);
        let mut fit = self.bring_back(&best, fit, &mut names, left, budget)?;
        // What the weights free beyond the budget may save recomputation.
        let room = budget + best.total_bytes().saturating_sub(fit.total_bytes());
        if let Ok(less) = self.search(Some(room), allow)? {
            let less = less.waiting(&names, self.others_waiting)?;
            if less.total_bytes() <= budget {
                return Ok(Ok(less.started_early(budget)?));
            }
        }
        fit.graph = graph;
        Ok(Ok(fit.started_early(budget)?))
    }

    /// `fit`, which is `plan` with `names` in host memory, with each of the first
    /// `left` of them back on the GPU that `budget` has room for, the last first.
    /// Removes those from `names`.
    fn bring_back(
        &self,
        plan: &Fit,
        mut fit: Fit,
        names: &mut Vec<String>,
        mut left: usize,
        budget: u64,
    ) -> Result<Fit, FitError> {
        // Most tries end as the one before did. So the next ones run at the
        // same time, each as if all before it end so too.
        let mut fits = true;
        while left > 0 {
            let without = |n: usize| match fits {
                true => [&names[..left - n], &names[left..]].concat(),
                false => [&names[..left - n], &names[left - n + 1..]].concat(),
            };
            let tries: Vec<Vec<String>> = (1..=threads().min(left)).map(without).collect();
            let made = each(&tries, |names| {
                plan.clone().try_waiting(names, self.others_waiting)
            });
            for (some, with) in tries.into_iter().zip(made) {
                left -= 1;
                let as_before = fits;
                fits = with.total_bytes() <= budget;
                if fits {
                    (*names, fit) = (some, with);
                }
                if fits != as_before {
                    break;
                }
            }
        }
        check(&fit.program, &fit.plan, &plan.program, self.target)?;
        Ok(fit)
    }

    /// Plans the step within `budget` bytes, if given, as [`fit_for`] does.
    pub fn fit(&mut self, budget: Option<u64>, allow: Allow) -> Result<Fit, FitError> {
        let (budget, best) = match self.fit_as_allowed(budget, allow) {
            Err(FitError::TooBig { budget, best, .. }) => (budget, best),
            r => return r,
        };
        let has_state = self.int8_bytes().is_some();
        let bf16 = Allow {
            activations: Some(DType::BF16),
            optimizer: None,
        };
        let int8 = Allow {
            activations: None,
            optimizer: Some(DType::I8),
        };
        let mut one = Vec::new();
        if allow.activations.is_none() {
            one.push(bf16);
        }
        if allow.optimizer.is_none() && has_state {
            one.push(int8);
        }
        let mut more = self.fit_with(budget, allow, &one)?;
        if more.len() == 2 && more.iter().all(|m| m.1.is_err()) {
            let both = Allow {
                activations: bf16.activations,
                optimizer: int8.optimizer,
            };
            more.extend(self.fit_with(budget, allow, &[both])?);
        }
        Err(FitError::TooBig { budget, best, more })
    }

    /// What [`Planner::fit_as_allowed`] gives with each of `adds` beside
    /// `allow`, searched for at the same time.
    fn fit_with(
        &mut self,
        budget: u64,
        allow: Allow,
        adds: &[Allow],
    ) -> Result<Vec<Tried>, FitError> {
        let tried = each(adds, |add| {
            let with = Allow {
                activations: allow.activations.or(add.activations),
                optimizer: allow.optimizer.or(add.optimizer),
            };
            let mut own = self.clone();
            let fit = own.fit_as_allowed(Some(budget), with);
            (own, fit)
        });
        let mut fits = Vec::new();
        for (add, (own, fit)) in adds.iter().zip(tried) {
            if let Err(e @ (FitError::Schedule(_) | FitError::Internal(_))) = fit {
                return Err(e);
            }
            self.learn(own);
            fits.push((*add, fit));
        }
        Ok(fits)
    }

    /// Keeps what a copy of this planner found out about its plans. All of
    /// them have the same number in both, as a search that fails reaches every
    /// plan before this makes a copy.
    fn learn(&mut self, copy: Planner) {
        for (mine, new) in self.bounds.iter_mut().zip(copy.bounds) {
            *mine = mine.take().or(new);
        }
        self.transient.extend(copy.transient);
        self.close.extend(copy.close);
        self.beside.extend(copy.beside);
        self.work.extend(copy.work);
        self.bytes.extend(copy.bytes);
        for (mine, new) in self.updates.iter_mut().zip(copy.updates) {
            *mine = new.max(*mine);
        }
    }

    /// Makes one plan that a search with `allow` may try and that no search
    /// has made yet, so that later searches are faster. Returns `false`
    /// when every such plan is known. Plans stored in f32 come first, in
    /// the order the search tries them.
    pub fn warm(&mut self, allow: Allow) -> Result<bool, FitError> {
        for s in self.stores(allow) {
            let mut k = 0;
            while k < self.end() || self.reach() {
                if !self.bytes.contains_key(&(k, s)) {
                    self.make(k, s)?;
                    return Ok(true);
                }
                k += 1;
            }
        }
        Ok(false)
    }

    /// The persistent bytes with the optimizer state in int8, if int8 can
    /// store any of it.
    fn int8_bytes(&mut self) -> Option<u64> {
        *self.int8.get_or_insert_with(|| {
            let (g, states) = quantize(&self.g);
            (!states.is_empty()).then(|| persistent_bytes(&g))
        })
    }

    /// The ways to store each plan, in the order they are preferred on a
    /// tie: f32, then lowered activations, then int8 state, then both.
    fn stores(&mut self, allow: Allow) -> Vec<Store> {
        let mut stores = vec![F32];
        if allow.activations.is_some() {
            stores.push(Store {
                activations: allow.activations,
                ..F32
            });
        }
        if allow.optimizer.is_some() && self.int8_bytes().is_some() {
            let n = stores.len();
            for k in 0..n {
                stores.push(Store {
                    int8: true,
                    ..stores[k]
                });
            }
        }
        stores
    }

    /// Makes the next distinct recomputation into a plan, the one with the
    /// least extra work of those that come next. Returns `false` if none is left.
    fn reach(&mut self) -> bool {
        // A step that fits as it is needs no other plan.
        let lists = match &self.stretches {
            _ if self.plans.is_empty() && self.tokens.is_none() => 1,
            None => 6,
            Some(_) if self.apart => 8,
            Some(_) => return false,
        };
        for i in 0..lists {
            if self.next[i].is_none() {
                self.next[i] = self.distinct(i);
            }
        }
        let some = self.next.iter_mut().filter(|n| n.is_some());
        let next = some.min_by_key(|n| n.as_ref().map(|p| p.extra));
        let next = next.and_then(|n| n.take());
        let some = next.is_some();
        self.plans.extend(next);
        some
    }

    /// The next recomputation of list `list` of `cands` that differs from the
    /// last one of it reached.
    fn distinct(&mut self, list: usize) -> Option<Known> {
        let (pieces, again) = (list % 2 == 1, list / 2 == 1);
        let computes_twice = |p: &Known| p.twice.contains(&true);
        loop {
            if self.ahead[list].is_empty() {
                // A step that fits as it is needs only the first.
                let n = if self.plans.is_empty() {
                    1
                } else {
                    4 * threads()
                };
                let next: Vec<Recompute> = self.cands[list].by_ref().take(n).collect();
                self.ahead[list] = each(&next, |c| self.known(pieces, c)).into();
            }
            let known = self.ahead[list].pop_front()?;
            if again && !computes_twice(&known) {
                continue;
            }
            let same = |p: &&Known| p.pieces == pieces && computes_twice(p) == again;
            if list >= 6 {
                let seen = |p: &Known| {
                    p.pieces == pieces && p.marks == known.marks && p.twice == known.twice
                };
                if self.plans.iter().any(seen) {
                    continue;
                }
                return Some(known);
            }
            let last = self.plans.iter().rfind(same);
            if last.is_none_or(|p| p.marks != known.marks) {
                return Some(known);
            }
        }
    }

    /// What the recomputation `c` of the step, or of the step in pieces,
    /// computes again.
    fn known(&self, pieces: bool, c: &Recompute) -> Known {
        let (g, inline) = self.step(pieces);
        let scores = &self.scores[pieces as usize];
        let mut stops = match &self.stretches {
            Some((stops, _)) if !c.apart.is_empty() => stops[pieces as usize][c.way].clone(),
            _ => Vec::new(),
        };
        for (stop, n) in stops.iter_mut().zip(&g.nodes) {
            *stop &= c.apart.contains(&n.origin.layer);
        }
        let tiers = tiers(g, |grp| c.tier(grp));
        let cuts = self.cuts[pieces as usize].get_or_init(|| Cuts::new(g));
        let mut marks = cuts.recomputed(&tiers, &stops);
        // The cut of a group already recomputes them if it is best.
        for (i, m) in marks.iter_mut().enumerate() {
            let layer = g.nodes[i].origin.layer;
            *m |= match tiers[i] {
                Tier::Keep => inline[i],
                Tier::Cheap => scores[i] && c.scores.contains(&layer),
                Tier::Worth(_) | Tier::All => false,
            };
        }
        let of = |i: usize| c.twice.contains(&g.nodes[i].origin.layer);
        let twice = self.twice[pieces as usize].iter().enumerate();
        let twice: Vec<bool> = twice.map(|(i, &t)| t && marks[i] && of(i)).collect();
        let groups = |marks: &[bool]| -> HashSet<Option<u16>> {
            let marked = g.nodes.iter().zip(marks).filter(|(_, m)| **m);
            let mut layers: Vec<Option<u16>> = marked.map(|(n, _)| n.origin.layer).collect();
            layers.dedup();
            layers.into_iter().collect()
        };
        let (used, large) = (groups(&marks), groups(scores));
        let of = |list: &[Option<u16>], used: &HashSet<Option<u16>>| -> Vec<Option<u16>> {
            list.iter().copied().filter(|l| used.contains(l)).collect()
        };
        let recompute = Recompute {
            cheap: of(&c.cheap, &used),
            scores: of(&c.scores, &large),
            worth: (c.worth.iter())
                .map(|(price, list)| (*price, of(list, &used)))
                .collect(),
            all: of(&c.all, &used),
            twice: of(&c.twice, &groups(&twice)),
            apart: of(&c.apart, &groups(&stops)),
            way: c.way,
        };
        let nodes = g.nodes.iter().zip(marks.iter().zip(&twice));
        let nodes = nodes.filter(|(_, (m, _))| **m);
        let extra = nodes.fold(self.slower(pieces), |sum, (n, (&m, &t))| {
            let times = m as u64 + t as u64;
            sum.saturating_add(node_flops(g, n).saturating_mul(times))
        });
        Known {
            short: !recompute.apart.is_empty() || self.tokens.is_some(),
            pieces,
            recompute,
            marks,
            twice,
            extra,
        }
    }

    /// The FLOPs that a plan counts for in the search because it is in
    /// `pieces`.
    fn slower(&self, pieces: bool) -> u64 {
        let cut = self.cut.as_ref().filter(|_| pieces);
        cut.map_or(0, |c| c.1.slower)
    }

    /// The work of plan `k` stored as `s`, with what its pieces count for.
    fn work(&mut self, k: usize, s: Store) -> u64 {
        if let Some(&work) = self.work.get(&(k, s)) {
            return work;
        }
        let work = self.count(k, s);
        self.work.insert((k, s), work);
        work
    }

    /// Counts the work of the first plan in each of `stores` at the same time.
    fn count_first(&mut self, stores: &[Store]) {
        let new = (stores.iter().copied()).filter(|&s| !self.work.contains_key(&(0, s)));
        let new: Vec<Store> = new.collect();
        let works = each(&new, |&s| self.count(0, s));
        (self.work).extend(new.iter().zip(works).map(|(&s, w)| ((0, s), w)));
    }

    /// Computes what [`Planner::work`] keeps.
    fn count(&self, k: usize, s: Store) -> u64 {
        let p = &self.plans[k];
        let g = self.step(p.pieces).0;
        let mut g = rewrite_mapped(g, &p.marks, &p.twice, p.short, self.target).0;
        if let Some(d) = s.activations {
            g = lower(&g, d).0;
        }
        if s.int8 {
            g = quantize(&g).0;
        }
        flops(&g).saturating_add(self.slower(p.pieces))
    }

    /// Makes plan `k` stored as `s` and keeps its planned bytes.
    fn make(&mut self, k: usize, s: Store) -> Result<Fit, FitError> {
        let fit = self.plan(k, s)?;
        Ok(self.know(k, s, fit))
    }

    /// Plan `k` stored as `s`, without its `base_flops`.
    fn plan(&self, k: usize, s: Store) -> Result<Fit, FitError> {
        let p = &self.plans[k];
        let g = self.step(p.pieces).0;
        let mut fit = make(g, p, s, self.target)?;
        fit.pieces = (self.cut.as_ref()).filter(|_| p.pieces).map(|c| c.1);
        (fit.rows, fit.tokens) = (self.rows, self.tokens);
        if self.values {
            let names = [host::VALUES.to_string()];
            fit.plan = after(&mut fit.program, self.target, |p| {
                host::wait_on_host(p, &names)
            })?;
            let any = !fit.program.host.is_empty();
            fit.hosted = any.then(|| Hosted::of(&fit.program));
        }
        fit.outside = self.outside.as_ref().map_or(0, |f| f(&fit.program));
        Ok(fit)
    }

    /// Keeps the planned bytes of `fit`, plan `k` stored as `s`.
    fn know(&mut self, k: usize, s: Store, mut fit: Fit) -> Fit {
        // The bound is that of before the search made this plan.
        let least = cfg!(debug_assertions).then(|| {
            self.look(&[(k, s)]);
            self.least(k, s)
        });
        let work = (fit.flops).saturating_add(self.slower(self.plans[k].pieces));
        self.work.insert((k, s), work);
        let l = &fit.plan.layout;
        let values = fit.hosted.as_ref().map_or(0, |h| h.values);
        let bytes = [l.persistent_bytes, l.transient_bytes, fit.outside, values];
        self.bytes.insert((k, s), bytes);
        debug_assert!(
            least <= self.total(k, s),
            "bad lower bound of plan {k} stored as {s:?}: {least:?}"
        );
        // On CUDA the kernels of the int8 plan may run in another order, which
        // can take less.
        if !s.int8 && !self.target.cuda() {
            let beside = fit.plan.liveness.beside_updates(&fit.program);
            self.beside.insert((k, s.activations), beside);
        }
        fit.outside = fit.outside.max(self.room);
        fit.others = self.others;
        fit.base_flops = self.work(0, F32);
        fit
    }

    /// The planned bytes of plan `k` stored as `s`, if it was made. The most
    /// there are if it keeps more values in host memory than it may.
    fn total(&self, k: usize, s: Store) -> Option<u64> {
        let [gpu, values] = self.places(k, s)?;
        Some(if values > self.most_values {
            u64::MAX
        } else {
            gpu
        })
    }

    /// The planned bytes of plan `k` stored as `s` on the GPU and those of its
    /// values in host memory, if it was made.
    fn places(&self, k: usize, s: Store) -> Option<[u64; 2]> {
        let [persistent, transient, outside, values] = *self.bytes.get(&(k, s))?;
        let work = persistent.saturating_add(transient.max(self.others));
        Some([work.saturating_add(outside.max(self.room)), values])
    }

    /// The planned bytes of plan `k` stored as `s`.
    fn bytes(&mut self, k: usize, s: Store) -> Result<u64, FitError> {
        if let Some(b) = self.total(k, s) {
            return Ok(b);
        }
        let fit = self.plan(k, s)?;
        Ok(self.bytes_of(k, s, fit))
    }

    /// The planned bytes of `fit`, plan `k` stored as `s`. Keeps the
    /// smallest of these plans whole.
    fn bytes_of(&mut self, k: usize, s: Store, fit: Fit) -> u64 {
        let fit = self.know(k, s, fit);
        let b = self.total(k, s).expect("the plan is known");
        if k == 0 && s.activations.is_none() {
            self.updates[s.int8 as usize] = fit.update_bytes();
        }
        let least = self.made.as_ref().and_then(|m| self.total(m.0, m.1));
        let mut old = Some((k, s, fit));
        if least.is_none_or(|least| b <= least) {
            std::mem::swap(&mut self.made, &mut old);
        }
        // To free a large plan takes a while, and nothing waits for that.
        let _ = std::thread::Builder::new().spawn(move || drop(old));
        b
    }

    /// The least bytes that plan `k` stored as `s` can take, found without
    /// making it.
    fn least(&mut self, k: usize, s: Store) -> u64 {
        let persistent = match s.int8 {
            true => self.int8_bytes().unwrap(),
            false => persistent_bytes(&self.g),
        };
        let beside = match s.int8 {
            true => self.beside.get(&(k, s.activations)).copied(),
            false => None,
        };
        let updates = self.updates[s.int8 as usize].max(beside.unwrap_or(0));
        let close = self.close.get(&(k, s.activations)).copied();
        let transient = self.bound(k, s.activations).max(close.unwrap_or(0));
        let transient = transient.max(updates);
        persistent
            .saturating_add(transient.max(self.others))
            .saturating_add(self.room)
    }

    /// What [`Bound::transient`] gives for plan `k`, without the values that may
    /// wait in host memory.
    fn bound(&mut self, k: usize, activations: Option<DType>) -> u64 {
        if !self.transient.contains_key(&(k, activations)) {
            // The next plans at once, as a search that needs one tends to
            // need them.
            let last = self.end().min(k + 4 * threads());
            let new = (k..last).filter(|&k| !self.transient.contains_key(&(k, activations)));
            let new: Vec<usize> = new.collect();
            // The plans of the step in pieces come right after those of the
            // whole one, so both bounds are made at once.
            let mut steps = vec![false, true];
            steps.retain(|&i| self.bounds[i as usize].is_none() && (!i || self.cut.is_some()));
            let made = each(&steps, |&i| Bound::new(self.step(i).0, self.target));
            for (i, bound) in steps.into_iter().zip(made) {
                self.bounds[i as usize] = Some(Arc::new(bound));
            }
            let least = each(&new, |&k| {
                let bound = self.bounds[self.plans[k].pieces as usize].as_ref();
                let bound = bound.expect("the bound of its step is made");
                let p = &self.plans[k];
                bound.transient(&p.marks, &p.twice, p.short, activations)
            });
            let keys = new.into_iter().map(|k| (k, activations));
            self.transient.extend(keys.zip(least));
        }
        let all = self.transient[&(k, activations)];
        all.saturating_sub(if self.values { self.most_values } else { 0 })
    }

    /// Finds the closer bound of each of `plans` that has none, several at
    /// once.
    fn look(&mut self, plans: &[(usize, Store)]) {
        if self.values {
            let none = plans.iter().map(|&(k, s)| ((k, s.activations), 0));
            return self.close.extend(none);
        }
        let mut new = Vec::new();
        for key in plans.iter().map(|&(k, s)| (k, s.activations)) {
            if !self.close.contains_key(&key) && !new.contains(&key) {
                // This makes the bound of its step.
                self.bound(key.0, key.1);
                new.push(key);
            }
        }
        let close = each(&new, |&(k, activations)| {
            let p = &self.plans[k];
            let bound = self.bounds[p.pieces as usize].as_ref();
            let bound = bound.expect("the bound of its step is made");
            bound.close(&p.marks, &p.twice, p.short, activations, self.target)
        });
        self.close.extend(new.into_iter().zip(close));
    }

    /// Finishes `fit`, plan `k` stored as `s`: what it would take with its
    /// activations or its optimizer state in f32 instead, and the planned
    /// bytes without a budget.
    fn finish(&mut self, fit: &mut Fit, k: usize, s: Store) -> Result<(), FitError> {
        let own = fit.hosted.as_ref().map_or(0, |h| h.values);
        // What lower precision saves in host memory counts too.
        let mut bytes = |k, s| -> Result<u64, FitError> {
            self.bytes(k, s)?;
            let [gpu, values] = self.places(k, s).expect("the plan is known");
            Ok((gpu.saturating_add(values)).saturating_sub(own))
        };
        if let Some(l) = &mut fit.lowered {
            let f32 = Store {
                activations: None,
                ..s
            };
            l.f32_bytes = bytes(k, f32)?;
        }
        if let Some(q) = &mut fit.quantized {
            q.f32_bytes = bytes(k, Store { int8: false, ..s })?;
        }
        // A planner for long texts belongs to one that gives this.
        if self.rows.is_none() {
            fit.base_bytes = self.bytes(0, F32)?;
        }
        Ok(())
    }

    /// The budget search of [`fit`]. Returns the first plan that fits, or
    /// the budget and the smallest plan.
    fn search(
        &mut self,
        budget: Option<u64>,
        allow: Allow,
    ) -> Result<Result<Fit, (u64, Fit)>, FitError> {
        if let Some(fit) = self.first(budget, allow)? {
            return Ok(Ok(fit));
        }
        let stores = self.stores(allow);
        let picks = self.smallest(&stores)?;
        let fit = self.pick(&picks)?;
        Ok(Err((budget.unwrap_or(u64::MAX), fit)))
    }

    /// The plan that [`Planner::fit_as_allowed`] gives, or `None` if no plan
    /// fits, without looking for the smallest.
    pub fn first(&mut self, budget: Option<u64>, allow: Allow) -> Result<Option<Fit>, FitError> {
        let mut picks = Vec::new();
        let stores = self.stores(allow);
        for &s in &stores {
            if !picks.is_empty() {
                self.count_first(&stores);
            }
            // A plan already found may come before every plan stored as `s`.
            let before = |&(k, t): &(usize, Store)| {
                let work = self.work(0, s);
                (0..=k).rev().all(|j| self.work(j, t) <= work)
            };
            if !picks.iter().any(before)
                && let Some(k) = self.first_that_fits(s, budget)?
            {
                picks.push((k, s));
            }
        }
        match picks.is_empty() {
            true => Ok(None),
            false => self.pick(&picks).map(Some),
        }
    }

    /// A plan that fits `budget`, or `None`, for a step that is a smaller copy of
    /// one whose plan takes `share` of its work more than without recomputation.
    ///
    /// [`Planner::first`] makes nearly every plan up to the one that it gives.
    /// This makes about five, for a run that is too short to win that time back.
    /// It looks for a plan that fits from `share` on, in growing strides, and
    /// then halves what is left of the list before it. The plan can take more
    /// work than the first that fits.
    pub fn near(&mut self, budget: u64, allow: Allow, share: f64) -> Result<Option<Fit>, FitError> {
        // Several ways to store a plan are merged by work.
        if self.stores(allow) != [F32] {
            return self.first(Some(budget), allow);
        }
        self.reach();
        if self.bytes(0, F32)? <= budget {
            return self.pick(&[(0, F32)]).map(Some);
        }
        let base = self.work(0, F32);
        let near = (base / 50).max(1);
        let (mut low, mut high) = (0, 1);
        let (mut least, mut stride) = ((base as f64 * share) as u64, near);
        loop {
            while high < self.end() || self.reach() {
                if self.plans[high].extra >= least && self.least(high, F32) <= budget {
                    break;
                }
                high += 1;
            }
            if high == self.end() {
                return self.first(Some(budget), allow);
            }
            if self.bytes(high, F32)? <= budget {
                break;
            }
            low = high;
            least = self.plans[high].extra.saturating_add(stride);
            stride *= 2;
        }
        while high - low > 1 && self.plans[high].extra > self.plans[low].extra + near {
            let mid = low.midpoint(high);
            match self.least(mid, F32) <= budget && self.bytes(mid, F32)? <= budget {
                true => high = mid,
                false => low = mid,
            }
        }
        self.pick(&[(high, F32)]).map(Some)
    }

    /// The plan among `picks` that [`Planner::earliest`] gives.
    fn pick(&mut self, picks: &[(usize, Store)]) -> Result<Fit, FitError> {
        let (k, s) = self.earliest(picks);
        let mut fit = match self.made.take() {
            Some((i, t, fit)) if (i, t) == (k, s) => fit,
            _ => self.make(k, s)?,
        };
        self.finish(&mut fit, k, s)?;
        self.made = None;
        fit.checked()
    }

    /// The first plan stored as `s` that fits `budget`.
    fn first_that_fits(
        &mut self,
        s: Store,
        budget: Option<u64>,
    ) -> Result<Option<usize>, FitError> {
        self.reach();
        let Some(budget) = budget else {
            return Ok(Some(0));
        };
        // The first plan of a long text takes long to make and rarely fits.
        let may = self.rows.is_none() || self.least(0, s) <= budget;
        if s == F32 && may && self.bytes(0, s)? <= budget {
            return Ok(Some(0));
        }
        let mut k = 0;
        loop {
            // The next plans that may fit, as many as run at once.
            let mut next = Vec::new();
            while next.len() < threads() && (k < self.end() || self.reach()) {
                if k > 0 && k + 1 == self.end() {
                    // Bounds are found for several plans at once.
                    let _ = (0..4 * threads()).all(|_| self.reach());
                }
                if self.least(k, s) <= budget {
                    next.push(k);
                }
                k += 1;
            }
            if next.is_empty() {
                return Ok(None);
            }
            let look: Vec<_> = (next.iter().map(|&k| (k, s)))
                .filter(|&(k, s)| self.total(k, s).is_none())
                .collect();
            self.look(&look);
            next.retain(|&k| self.least(k, s) <= budget);
            let known = |k: &usize| self.bytes.contains_key(&(*k, s));
            let new: Vec<usize> = next.iter().copied().filter(|k| !known(k)).collect();
            let mut made = new.iter().zip(each(&new, |&k| self.plan(k, s)));
            for k in next {
                let bytes = match self.total(k, s) {
                    Some(bytes) => bytes,
                    None => {
                        let (_, fit) = made.next().expect("every new plan is made");
                        self.bytes_of(k, s, fit?)
                    }
                };
                if bytes <= budget {
                    return Ok(Some(k));
                }
            }
        }
    }

    /// The smallest plan stored in one of `stores`. If several are as
    /// small, the first stored in each way.
    fn smallest(&mut self, stores: &[Store]) -> Result<Vec<(usize, Store)>, FitError> {
        let f32_least = (0..self.end()).map(|k| self.bound(k, None)).min();
        if f32_least < Some(self.updates[0]) {
            for &s in stores.iter().filter(|s| s.activations.is_none()) {
                self.bytes(0, s)?;
            }
        }
        // The persistent bytes with the state in f32 and in int8.
        let int8 = self.int8_bytes().unwrap_or(0);
        let states = [persistent_bytes(&self.g), int8];
        // The likely smallest first, so that the bound rules out more.
        let mut order = Vec::new();
        for &s in stores.iter().rev() {
            order.extend((0..self.end()).rev().map(|k| (self.least(k, s), k, s)));
        }
        let known = order.iter().filter_map(|&(_, k, s)| self.total(k, s));
        let mut smallest = known.fold(u64::MAX, u64::min);
        order.retain(|&(_, k, s)| self.total(k, s).is_none());
        loop {
            // What the plans made so far take also raises the bound.
            for (least, k, s) in &mut order {
                *least = self.least(*k, *s);
            }
            order.retain(|o| o.0 < smallest);
            order.sort_by_key(|o| o.0);
            let new = |o: &&(u64, usize, Store)| !self.close.contains_key(&(o.1, o.2.activations));
            if order.iter().take(threads()).any(|o| new(&o)) {
                // As many of the next ones as run at once.
                let next = order.iter().take(2 * threads()).filter(new);
                let look: Vec<_> = next.take(threads()).map(|o| (o.1, o.2)).collect();
                self.look(&look);
                continue;
            }
            // A plan with its state in f32 tells what about it takes in int8.
            let about = order.iter().filter(|o| o.2.int8).filter_map(|&(_, k, s)| {
                let f32 = self.total(k, Store { int8: false, ..s })?;
                Some(f32.saturating_sub(states[0]) + states[1])
            });
            let about = about.min().unwrap_or(u64::MAX);
            let near = order.iter().take(threads()).filter(|o| o.0 <= about);
            let n = near.count().max(1).min(order.len());
            let mut new: Vec<_> = order.drain(..n).collect();
            let Some(&(_, k, s)) = new.first() else {
                break;
            };
            // Threads with nothing to do make what a report on the likely
            // smallest plan compares it with.
            let f32 = Store {
                activations: None,
                ..s
            };
            for other in [f32, Store { int8: false, ..s }] {
                let known = new.iter().any(|n| (n.1, n.2) == (k, other));
                if new.len() < threads() && !known && self.total(k, other).is_none() {
                    order.retain(|o| (o.1, o.2) != (k, other));
                    new.push((0, k, other));
                }
            }
            let made = each(&new, |&(_, k, s)| self.plan(k, s));
            for (&(_, k, s), fit) in new.iter().zip(made) {
                smallest = smallest.min(self.bytes_of(k, s, fit?));
            }
        }
        // Many plans can be as small, if the peak is in the updates.
        let mut picks = Vec::new();
        for &s in stores {
            if let Some(k) = self.first_that_fits(s, Some(smallest))? {
                picks.push((k, s));
            }
        }
        Ok(picks)
    }

    /// The plan among `picks`, one for each way to store it in order, that
    /// the lists merged by extra work reach first. The merge reaches a plan
    /// once it has passed all the work that the plans before it in its list
    /// take.
    fn earliest(&mut self, picks: &[(usize, Store)]) -> (usize, Store) {
        if let [one] = picks {
            return *one;
        }
        // Those with the least work of their own first, as they may settle
        // it without the work of the others' lists.
        let mut order: Vec<usize> = (0..picks.len()).collect();
        order.sort_by_key(|&i| self.work(picks[i].0, picks[i].1));
        let mut first = (u64::MAX, 0);
        for i in order {
            let (k, s) = picks[i];
            if self.work(k, s) <= first.0 {
                let new = (0..=k).filter(|&j| !self.work.contains_key(&(j, s)));
                let new: Vec<usize> = new.collect();
                let works = each(&new, |&j| self.count(j, s));
                (self.work).extend(new.iter().zip(works).map(|(&j, w)| ((j, s), w)));
                let work = (0..=k).map(|j| self.work(j, s)).max().unwrap();
                first = first.min((work, i));
            }
        }
        picks[first.1]
    }
}

/// How many threads [`each`] uses. The browser has one. Linux reads a few
/// files for the answer, so it is asked once.
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(8)))
}

/// Threads that [`each`] has started and that have not ended.
static HELPERS: AtomicUsize = AtomicUsize::new(0);

/// Some of [`HELPERS`].
struct Helpers(usize);

impl Helpers {
    /// As many of `n` more as leave no more than [`threads`] at work. An
    /// [`each`] inside another one then starts none while all are busy.
    fn up_to(n: usize) -> Helpers {
        let busy = HELPERS.fetch_add(n, Relaxed);
        let more = n.min((threads() - 1).saturating_sub(busy));
        HELPERS.fetch_sub(n - more, Relaxed);
        Helpers(more)
    }
}

impl Drop for Helpers {
    fn drop(&mut self) {
        HELPERS.fetch_sub(self.0, Relaxed);
    }
}

/// `f` of each of `items`, in order, computed on several threads.
pub fn each<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let more = Helpers::up_to(items.len().saturating_sub(1));
    if more.0 == 0 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let run = || {
        let mut done = Vec::new();
        while let i = next.fetch_add(1, Relaxed)
            && let Some(item) = items.get(i)
        {
            done.push((i, f(item)));
        }
        done
    };
    let mut done: Vec<(usize, R)> = std::thread::scope(|s| {
        // As much stack as the CLI gives its own thread.
        let start = |_| {
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(s, run)
        };
        let helpers: Vec<_> = (0..more.0).filter_map(|i| start(i).ok()).collect();
        let mut done = run();
        for h in helpers {
            done.extend(h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        }
        done
    });
    done.sort_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

/// The bytes of the params and the optimizer state of `g`, or `u64::MAX` if
/// they do not fit in 64 bits. The scheduler then gives an error.
fn persistent_bytes(g: &Graph) -> u64 {
    let roots = (g.params.iter()).filter(|p| matches!(p.source, ParamSource::Init(_)));
    roots
        .map(|p| &p.ty)
        .chain(g.states.iter().map(|s| &s.ty))
        .fold(0, |sum: u64, ty| sum.saturating_add(aligned(ty.bytes())))
}

/// The most bytes of temps that a kernel of `p` reads.
fn widest(p: &KernelProgram) -> u64 {
    let read = |k: &frugl_sched::Kernel| {
        let mut read = k.reads();
        read.sort_unstable();
        read.dedup();
        let temps = read.iter().map(|&b| p.buffer(b));
        let temps = temps.filter(|b| b.kind == BufKind::Temp);
        temps.map(|b| b.bytes()).sum()
    };
    p.kernels.iter().map(|k| read(k)).max().unwrap_or(0)
}

/// The planned step that recomputes what `known` says and stores what `s`
/// says in lower precision, not checked.
fn make(g: &Graph, known: &Known, s: Store, target: Target) -> Result<Fit, FitError> {
    let recompute = &known.recompute;
    let graph = rewrite_mapped(g, &known.marks, &known.twice, known.short, target).0;
    let recomputed = graph
        .nodes
        .iter()
        .filter(|n| {
            n.origin.phase == Phase::Recompute && recompute.tier(n.origin.layer) != Tier::Keep
        })
        .count();
    let f32_flops = flops(&graph);
    let (graph, lowered) = match s.activations {
        Some(dtype) => {
            let (low, nodes, _) = lower(&graph, dtype);
            let mut groups: Vec<Option<u16>> =
                nodes.iter().map(|&i| graph.nodes[i].origin.layer).collect();
            groups.sort_unstable();
            groups.dedup();
            let l = Lowered {
                dtype,
                values: nodes.len(),
                groups,
                flops: flops(&low) - f32_flops,
                f32_bytes: 0,
            };
            (low, Some(l))
        }
        None => (graph, None),
    };
    let low_flops = flops(&graph);
    let (graph, quantized) = match s.int8 {
        true => {
            let (graph, states) = quantize(&graph);
            let q = Quantized {
                states,
                flops: flops(&graph) - low_flops,
                f32_bytes: 0,
            };
            (graph, Some(q))
        }
        false => (graph, None),
    };
    let (program, in_place, plan, stages) = prepare_unchecked(&graph, target)?;
    Ok(Fit {
        recomputed,
        flops: flops(&graph),
        graph,
        program,
        plan,
        outside: 0,
        others: 0,
        in_place,
        target,
        recompute: recompute.clone(),
        pieces: None,
        rows: None,
        tokens: None,
        lowered,
        quantized,
        hosted: None,
        faster: None,
        base_flops: 0,
        base_bytes: 0,
        stages,
    })
}

/// The programs that a scheduled step went through, for the check of the last
/// one.
#[derive(Clone, Debug)]
struct Stages {
    scheduled: KernelProgram,
    /// With its kernels together, if one moved.
    gathered: Option<KernelProgram>,
    /// The program before its updates moved in place.
    from: KernelProgram,
}

impl Stages {
    /// Checks `p` and its plan.
    fn verify(&self, p: &KernelProgram, plan: &Plan, target: Target) -> Result<(), FitError> {
        if let Some(gathered) = &self.gathered {
            verify_order(gathered, &self.scheduled).map_err(|e| FitError::Internal(e.0))?;
        }
        check(p, plan, &self.from, target)
    }
}

/// Schedules `g` for `target`, moves its updates in place, plans its memory
/// and checks that and the order of its kernels. This makes the program that
/// a backend runs and the one whose planned size [`fit`] compares with the
/// budget. On CUDA kernels move together ([`gather`]) and attention runs in
/// parts ([`split`]) if the program then takes no more memory. Nothing checks
/// the parts against the whole. Reading a prompt into an f16 KV cache then
/// computes each attention in one kernel ([`fuse_attention`]), without memory
/// for its scores.
pub fn prepare(g: &Graph, target: Target) -> Result<(KernelProgram, InPlace, Plan), FitError> {
    let (p, in_place, plan, stages) = prepare_unchecked(g, target)?;
    if let Some(stages) = stages {
        stages.verify(&p, &plan, target)?;
    }
    Ok((p, in_place, plan))
}

/// A program, its updates in place, its plan and what is left to check it with.
type Unchecked = (KernelProgram, InPlace, Plan, Option<Stages>);

/// As [`prepare`], with what the caller has to check.
fn prepare_unchecked(g: &Graph, target: Target) -> Result<Unchecked, FitError> {
    let (p, in_place, plan, stages) = prepare_by(g, target, gather, update_in_place)?;
    let mut fused = p.clone();
    if !target.cuda() || !fuse_attention(&mut fused) {
        return Ok((p, in_place, plan, Some(stages)));
    }
    stages.verify(&p, &plan, target)?;
    let plan = plan_for(&fused, target);
    verify(&fused, &plan.layout).map_err(|e| FitError::Internal(e.0))?;
    Ok((fused, in_place, plan, None))
}

/// [`prepare_unchecked`] with the two passes that it runs, so that a test can
/// give it wrong ones.
fn prepare_by(
    g: &Graph,
    target: Target,
    gather: impl Fn(&mut KernelProgram) -> bool + Sync,
    in_place: impl Fn(&mut KernelProgram) -> InPlace + Sync,
) -> Result<(KernelProgram, InPlace, Plan, Stages), FitError> {
    let program = schedule_for(g, target).map_err(|e| FitError::Schedule(e.0))?;
    // The program with its kernels together or in parts, that before it was
    // cut in parts if a kernel moved and that before its updates moved in
    // place. `None` if neither changes a kernel.
    let way = |&(together, parts): &(bool, bool)| {
        let mut from = program.clone();
        let gathered = (together && gather(&mut from)).then(|| from.clone());
        let changed = parts && split(&mut from, g) || gathered.is_some();
        if !changed && (together || parts) {
            return None;
        }
        let mut p = from.clone();
        let in_place = in_place(&mut p);
        let way = Way {
            buffers: Unplaced::of(&p, target),
            program: p,
            in_place,
            layout: None,
        };
        Some((way, gathered, from))
    };
    // The first two always run, so they do at the same time.
    let ways = [(false, false), (true, true), (false, true), (true, false)];
    let (first, rest) = ways.split_at(if target.cuda() { 2 } else { 1 });
    let mut first = each(first, way).into_iter();
    let mut plain = first
        .next()
        .expect("one of each")
        .expect("it always is one");
    let mut better = None;
    let rest = rest.iter().filter(|_| target.cuda()).map(way);
    for new in first.chain(rest) {
        if let Some(mut new) = new
            && new.0.no_larger(&mut plain.0)
        {
            better = Some(new);
            break;
        }
    }
    let (best, gathered, from) = better.unwrap_or(plain);
    let layout = || best.buffers.layout(&best.program);
    let plan = Plan {
        layout: best.layout.unwrap_or_else(layout),
        liveness: best.buffers.liveness,
    };
    let stages = Stages {
        scheduled: program,
        gathered,
        from,
    };
    Ok((best.program, best.in_place, plan, stages))
}

/// A program that may run, with its updates in place.
struct Way {
    program: KernelProgram,
    in_place: InPlace,
    buffers: Unplaced,
    layout: Option<Layout>,
}

impl Way {
    fn transient(&mut self) -> u64 {
        let layout = || self.buffers.layout(&self.program);
        self.layout.get_or_insert_with(layout).transient_bytes
    }

    /// Whether this takes at most the transient memory of `other`. What is
    /// live at once in one of them tells it most often, so that the other
    /// needs no layout.
    fn no_larger(&mut self, other: &mut Way) -> bool {
        let least = [&*self, &*other].map(|w| w.buffers.least());
        match least[0] <= least[1] {
            true if self.transient() <= least[1] => true,
            false if least[0] > other.transient() => false,
            _ => self.transient() <= other.transient(),
        }
    }
}

/// As [`prepare`], with the frozen weights that are `waiting` in host memory,
/// as [`waiting`](crate::waiting) gives them for the program of a [`Fit`].
/// Copies that start early may bring the transient memory up to `room` bytes.
/// With that of a [`Fit`] and its graph this gives the program of the fit.
pub fn prepare_waiting(
    g: &Graph,
    target: Target,
    waiting: &Waiting,
    room: u64,
) -> Result<(KernelProgram, InPlace, Plan), FitError> {
    let (mut program, in_place, mut plan) = prepare(g, target)?;
    if target == Target::Cpu && !waiting.disk.is_empty() {
        plan = after(&mut program, target, |p| {
            host::read_in_place(p, &waiting.disk, waiting.kept)
        })?;
    } else if !waiting.names.is_empty() {
        plan = after(&mut program, target, |p| {
            host::wait_on_host(p, &waiting.names)
        })?;
        (program, plan) = started_early(program, plan, target, room)?;
        if !waiting.disk.is_empty() {
            plan = after(&mut program, target, |p| {
                host::put_on_disk(p, &waiting.disk)
            })?;
        }
    }
    Ok((program, in_place, plan))
}

/// Lets the [`tables`](crate::tables) of `p` with the names `names` wait in
/// host memory while the GPU holds `slots` matrices of each, those used last.
/// On the CPU they stay in the files of the model while the memory holds
/// `slots` of each (see [`KernelProgram::keeps_experts`]).
/// Returns the new plan. A program that picks more than that at once is an
/// error.
pub fn cache_tables(
    p: &mut KernelProgram,
    target: Target,
    names: &[String],
    slots: usize,
) -> Result<Plan, FitError> {
    after(p, target, |p| {
        let mut tables = host::tables(p);
        tables.retain(|t| names.contains(&p.buffer(t.buf).name));
        p.host = tables.iter().map(|t| t.buf).collect();
        p.cache = slots;
        p.disk = if target == Target::Cpu {
            p.host.len()
        } else {
            0
        };
    })
}

/// `p`, which `plan` lays out, with its copies from host memory moved up. It
/// takes `room` transient bytes at most, or as many as before.
fn started_early(
    p: KernelProgram,
    plan: Plan,
    target: Target,
    room: u64,
) -> Result<(KernelProgram, Plan), FitError> {
    let most = room.max(plan.layout.transient_bytes);
    // A layout may have gaps, so copies that start too early can need more
    // than what is live.
    for lead in [8.0, 4.0, 2.0, 1.0] {
        let late = (most as f64 * (1.0 - 0.02 / lead)) as u64;
        let early = host::land_late(&host::start_early(&p, most, lead), late);
        let plan = plan_for(&early, target);
        if plan.layout.transient_bytes <= most {
            check(&early, &plan, &p, target)?;
            return Ok((early, plan));
        }
    }
    Ok((p, plan))
}

/// Runs `pass` on `p` and gives the new plan, checked.
fn after(
    p: &mut KernelProgram,
    target: Target,
    pass: impl FnOnce(&mut KernelProgram),
) -> Result<Plan, FitError> {
    let before = p.clone();
    pass(p);
    let plan = plan_for(p, target);
    check(p, &plan, &before, target)?;
    Ok(plan)
}

/// Checks the memory of `p` and its kernels, which passes made from those of
/// `from`.
fn check(
    p: &KernelProgram,
    plan: &Plan,
    from: &KernelProgram,
    target: Target,
) -> Result<(), FitError> {
    let checked = verify_for(p, &plan.layout, target).and_then(|()| verify_order(p, from));
    checked.map_err(|e| FitError::Internal(e.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_ir::text;

    /// Reads `%b` before the second product is added to it. No kernel then
    /// reads memory that was not written.
    fn wrong(p: &mut KernelProgram) {
        let last = p.kernels.len() - 1;
        p.kernels.swap(last - 1, last);
    }

    /// The scores of a causal mask are the least that a step takes. Those of a mask
    /// from the data are not, as its kernels by tiles store none.
    #[test]
    fn scores_under_a_mask_from_the_data_do_not_count() {
        let step = |masked: &str| {
            let src = format!(
                "input x: f32[2,64,64]\ninput see: bool[2,64,64]\n\
                 %x = input(x) : f32[2,64,64]\n%see = input(see) : bool[2,64,64]\n\
                 %low = const(-inf) : f32[2,64,64]\n%m = {masked} : f32[2,64,64]\n\
                 %p = softmax(%m) : f32[2,64,64]\n%d = softmax_bwd(%p, %x) : f32[2,64,64]\n\
                 output d = %d\n"
            );
            text::parse(&src).unwrap()
        };
        let least = |g| Planner::new(Cow::Owned(g), Target::Cuda).scores_alone();
        assert_eq!(least(step("causal_mask(%x, fill=-inf)")), 4 * 64 * 64);
        assert_eq!(least(step("where(%see, %x, %low)")), 0);
    }

    /// Each place that runs a pass checks the order of what comes out.
    #[test]
    fn a_pass_that_breaks_the_order_is_an_error() {
        let src = "input x: f32[8,8]\n%x = input(x) : f32[8,8]\n%a = matmul(%x, %x) : f32[8,8]\n\
                   %b = matmul_add(%x, %x, %a) : f32[8,8]\n%c = exp(%b) : f32[8,8]\n\
                   output c = %c\n";
        let g = text::parse(src).unwrap();
        let refused = |r: Result<(), FitError>| {
            let e = r.expect_err("a wrong order was accepted").to_string();
            assert!(e.contains("reads other values than in the schedule"), "{e}");
            assert!(e.contains("/issues"), "{e}");
        };
        // A wrong order that takes more memory is not taken, so this gives the
        // check one that was.
        let scheduled = schedule_for(&g, Target::Cuda).unwrap();
        let mut p = scheduled.clone();
        wrong(&mut p);
        let stages = Stages {
            scheduled,
            gathered: Some(p.clone()),
            from: p.clone(),
        };
        refused(stages.verify(&p, &plan_for(&p, Target::Cuda), Target::Cuda));
        for target in [Target::Cpu, Target::Cuda] {
            let in_place = |p: &mut KernelProgram| {
                wrong(p);
                update_in_place(p)
            };
            let made = prepare_by(&g, target, gather, in_place);
            refused(made.and_then(|(p, _, plan, stages)| stages.verify(&p, &plan, target)));
        }
        let (mut p, ..) = prepare(&g, Target::Cuda).unwrap();
        refused(after(&mut p, Target::Cuda, wrong).map(|_| ()));
    }
}
