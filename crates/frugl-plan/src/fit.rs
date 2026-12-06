//! Fitting a training step into a memory budget.

use crate::cut::{Tier, choose};
use crate::lower::lower;
use crate::quant::{BLOCK, Int8State, quantize};
use crate::remat::{flops, forward, rewrite};
use crate::report::{Report, fmt_bytes};
use crate::{InPlace, Plan, plan, update_in_place, verify};
use frugl_ir::{DType, Graph, Phase};
use frugl_sched::{KernelProgram, Target, schedule_for};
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
    fn line(&self) -> String {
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
    pub f32_bytes: usize,
}

/// The optimizer state a step stores in int8.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Quantized {
    pub states: Vec<Int8State>,
    /// Work the step adds to read and store the state, counted as for
    /// other ops.
    pub flops: u64,
    /// Planned bytes of the same step with the state in f32.
    pub f32_bytes: usize,
}

/// A training step that fits a budget, or the smallest one found.
#[derive(Clone, Debug)]
pub struct Fit {
    /// The step graph, with recomputation and with updates moved up.
    pub graph: Graph,
    /// The step scheduled for `target`, with updates in place.
    pub program: KernelProgram,
    pub plan: Plan,
    pub in_place: InPlace,
    pub target: Target,
    pub recompute: Recompute,
    /// Forward values stored in lower precision, if any.
    pub lowered: Option<Lowered>,
    /// Optimizer state stored in int8, if any.
    pub quantized: Option<Quantized>,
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

    /// The extra floating-point operations of recomputation and of lower
    /// precision.
    pub fn extra_flops(&self) -> u64 {
        self.flops - self.base_flops
    }

    /// The report of a plan that fits `budget`, as `frugl plan` prints it:
    /// the updates in place, the sizes, the largest buffers at the peak,
    /// what the budget leaves to spare and what fitting it cost.
    pub fn plan_text(&self, budget: Option<u64>) -> String {
        let mut s = format!("{}\n{}", self.in_place, self.report().summary(5));
        match budget {
            Some(b) => s.push_str(&format!(
                "budget {}: fits, {} to spare\n",
                fmt_bytes(b as usize),
                fmt_bytes(b as usize - self.total_bytes())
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
        let casts = self.lowered.as_ref().map_or(0, |l| l.flops)
            + self.quantized.as_ref().map_or(0, |q| q.flops);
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
        if let Some(q) = &self.quantized {
            s.push(format!(
                "optimizer state stored in int8: {} states, with a scale per block of up to {} values\n  \
                 {} less than in f32, {} more per step to read and store it (+{:.2}%)",
                q.states.len(),
                BLOCK,
                fmt_bytes(q.f32_bytes - self.total_bytes()),
                fmt_flops(q.flops),
                pct(q.flops)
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
            FitError::Internal(m) => write!(f, "internal error: bad memory plan: {m}"),
            FitError::TooBig { budget, best, more } => {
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
                if let Some(q) = &best.quantized {
                    writeln!(f, "  storing {} optimizer states in int8", q.states.len())?;
                }
                write!(f, "{}", best.report().breakdown(10))?;
                for (allow, r) in more {
                    match r {
                        Ok(fit) => write!(
                            f,
                            "\n  with `{}` it fits: {}, recomputing {}",
                            allow.line(),
                            fmt_bytes(fit.total_bytes()),
                            fit.recompute
                        )?,
                        Err(FitError::TooBig { best, .. }) => write!(
                            f,
                            "\n  with `{}` the smallest plan is {}, still over by {}",
                            allow.line(),
                            fmt_bytes(best.total_bytes()),
                            fmt_bytes(best.total_bytes() - *budget as usize)
                        )?,
                        Err(_) => {}
                    }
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
/// element converted. If `allow` gives int8 for the optimizer, each plan
/// is also tried with the optimizer state in int8 (see [`Int8State`]), and
/// with both if both are allowed. Its extra work counts the ops that read
/// and store the state. The lists are merged by extra work, with f32 first
/// when they tie, then bf16 activations, then int8 state, so lower
/// precision is used only when no plan that is as cheap fits.
///
/// Each plan is scheduled for the CPU and packed, and its real planned size
/// is what counts. If none fits, the error holds the smallest plan and what each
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
    let (budget, best) = match search(g, budget, allow, target)? {
        Ok(fit) => return Ok(fit),
        Err(smallest) => smallest,
    };
    let try_with = |add: Allow| -> Result<(Allow, Result<Fit, FitError>), FitError> {
        let with = Allow {
            activations: allow.activations.or(add.activations),
            optimizer: allow.optimizer.or(add.optimizer),
        };
        let r = search(g, Some(budget), with, target)?.map_err(|(budget, best)| FitError::TooBig {
            budget,
            best: Box::new(best),
            more: Vec::new(),
        });
        Ok((add, r))
    };
    let bf16 = Allow {
        activations: Some(DType::BF16),
        optimizer: None,
    };
    let int8 = Allow {
        activations: None,
        optimizer: Some(DType::I8),
    };
    let mut more = Vec::new();
    if allow.activations.is_none() {
        more.push(try_with(bf16)?);
    }
    if allow.optimizer.is_none() && !quantize(g).1.is_empty() {
        more.push(try_with(int8)?);
    }
    if more.len() == 2 && more.iter().all(|m| m.1.is_err()) {
        more.push(try_with(Allow {
            activations: bf16.activations,
            optimizer: int8.optimizer,
        })?);
    }
    Err(FitError::TooBig {
        budget,
        best: Box::new(best),
        more,
    })
}

/// How a plan stores what may be lowered.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
struct Store {
    activations: Option<DType>,
    int8: bool,
}

/// The budget search of [`fit`]. Returns the first plan that fits, or the
/// budget and the smallest plan.
fn search(
    g: &Graph,
    budget: Option<u64>,
    allow: Allow,
    target: Target,
) -> Result<Result<Fit, (u64, Fit)>, FitError> {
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

    // The ways to store each plan, in the order they are preferred on a
    // tie: f32, then lowered activations, then int8 state, then both.
    let f32 = Store {
        activations: None,
        int8: false,
    };
    let mut stores = vec![f32];
    if allow.activations.is_some() {
        stores.push(Store {
            activations: allow.activations,
            ..f32
        });
    }
    if allow.optimizer.is_some() && !quantize(g).1.is_empty() {
        let n = stores.len();
        for k in 0..n {
            stores.push(Store {
                int8: true,
                ..stores[k]
            });
        }
    }

    // Each distinct recomputation, made when the search reaches it, with
    // the extra work of each way to store it, and the planned bytes of
    // those tried.
    let mut cands = cands.into_iter();
    let mut plans: Vec<(Recompute, Vec<bool>)> = Vec::new();
    let mut work: Vec<Vec<u64>> = Vec::new();
    let mut bytes: Vec<Vec<Option<usize>>> = Vec::new();
    let mut more = true;
    let mut next = vec![0; stores.len()];
    let mut base_bytes = 0;
    let mut best: Option<(Fit, usize, usize)> = None;
    loop {
        while more && plans.len() <= *next.iter().max().unwrap() {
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
            work.push(stores.iter().map(|&s| flops(&store(&graph, s).0)).collect());
            bytes.push(vec![None; stores.len()]);
            plans.push((recompute, marks));
        }
        // The cheapest next plan, the earliest way to store it on a tie.
        let Some((v, k)) = (0..stores.len())
            .filter(|&v| next[v] < plans.len())
            .map(|v| (v, next[v]))
            .min_by_key(|&(v, k)| work[k][v])
        else {
            break;
        };
        next[v] += 1;
        let mut fit = make(g, &plans[k], stores[v], target)?;
        fit.base_flops = work[0][0];
        bytes[k][v] = Some(fit.total_bytes());
        if k == 0 && v == 0 {
            base_bytes = fit.total_bytes();
        }
        if budget.is_none_or(|b| fit.total_bytes() as u64 <= b) {
            compare(g, &mut fit, &plans[k], &stores, v, &mut bytes[k], target)?;
            fit.base_bytes = base_bytes;
            return Ok(Ok(fit));
        }
        if best
            .as_ref()
            .is_none_or(|b| fit.total_bytes() < b.0.total_bytes())
        {
            best = Some((fit, k, v));
        }
    }
    let (mut best, k, v) = best.unwrap();
    compare(g, &mut best, &plans[k], &stores, v, &mut bytes[k], target)?;
    best.base_bytes = base_bytes;
    Ok(Err((budget.unwrap(), best)))
}

/// Sets what `fit`, plan `plan` stored as `stores[v]`, would take with its
/// activations or its optimizer state in f32 instead. `bytes` holds the
/// planned bytes of the plan stored each way, where known.
fn compare(
    g: &Graph,
    fit: &mut Fit,
    plan: &(Recompute, Vec<bool>),
    stores: &[Store],
    v: usize,
    bytes: &mut [Option<usize>],
    target: Target,
) -> Result<(), FitError> {
    let s = stores[v];
    let mut bytes_of = |s: Store| -> Result<usize, FitError> {
        let w = stores.iter().position(|&x| x == s).unwrap();
        if let Some(b) = bytes[w] {
            return Ok(b);
        }
        let b = make(g, plan, s, target)?.total_bytes();
        bytes[w] = Some(b);
        Ok(b)
    };
    if let Some(l) = fit.lowered.as_mut() {
        l.f32_bytes = bytes_of(Store {
            activations: None,
            ..s
        })?;
    }
    if let Some(q) = fit.quantized.as_mut() {
        q.f32_bytes = bytes_of(Store { int8: false, ..s })?;
    }
    Ok(())
}

/// `graph` with its activations and optimizer state stored as `s` says,
/// and the values and states it stores in lower precision.
fn store(graph: &Graph, s: Store) -> (Graph, Vec<usize>, Vec<Int8State>) {
    let (graph, nodes) = match s.activations {
        Some(d) => lower(graph, d),
        None => (graph.clone(), Vec::new()),
    };
    match s.int8 {
        true => {
            let (graph, states) = quantize(&graph);
            (graph, nodes, states)
        }
        false => (graph, nodes, Vec::new()),
    }
}

/// The planned step that recomputes what `marks` marks and stores what
/// `s` says in lower precision.
fn make(
    g: &Graph,
    (recompute, marks): &(Recompute, Vec<bool>),
    s: Store,
    target: Target,
) -> Result<Fit, FitError> {
    let graph = rewrite(g, marks);
    let recomputed = graph
        .nodes
        .iter()
        .filter(|n| n.origin.phase == Phase::Recompute)
        .count();
    let f32_flops = flops(&graph);
    let (low, nodes, _) = store(&graph, Store { int8: false, ..s });
    let low_flops = flops(&low);
    let lowered = s.activations.map(|dtype| {
        let mut groups: Vec<Option<u16>> =
            nodes.iter().map(|&i| graph.nodes[i].origin.layer).collect();
        groups.sort_unstable();
        groups.dedup();
        Lowered {
            dtype,
            values: nodes.len(),
            groups,
            flops: low_flops - f32_flops,
            f32_bytes: 0,
        }
    });
    let (graph, quantized) = match s.int8 {
        true => {
            let (graph, states) = quantize(&low);
            let q = Quantized {
                states,
                flops: flops(&graph) - low_flops,
                f32_bytes: 0,
            };
            (graph, Some(q))
        }
        false => (low, None),
    };
    let (program, in_place, plan) = prepare(&graph, target)?;
    Ok(Fit {
        recomputed,
        flops: flops(&graph),
        graph,
        program,
        plan,
        in_place,
        target,
        recompute: recompute.clone(),
        lowered,
        quantized,
        base_flops: 0,
        base_bytes: 0,
    })
}

/// Schedules `g` for `target`, moves its updates in place and plans and
/// checks its memory. This makes the program that a backend runs, and the
/// one whose planned size [`fit`] compares with the budget.
pub fn prepare(g: &Graph, target: Target) -> Result<(KernelProgram, InPlace, Plan), FitError> {
    let mut program = schedule_for(g, target).map_err(|e| FitError::Schedule(e.0))?;
    let in_place = update_in_place(&mut program);
    let plan = plan(&program);
    verify(&program, &plan.layout).map_err(|e| FitError::Internal(e.0))?;
    Ok((program, in_place, plan))
}
