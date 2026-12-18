//! Fitting a training step into a memory budget.

use crate::chunk::{Chunked, chunk_loss, chunk_rows, few_rows, keep_logits};
use crate::cut::{Tier, choose};
use crate::inline::inline;
use crate::live::aligned;
use crate::lower::lower;
use crate::quant::{BLOCK, Int8State, quantize};
use crate::remat::{flops, forward, is_view, rewrite};
use crate::report::{Report, fmt_bytes};
use crate::{InPlace, Plan, plan_for, update_in_place, verify};
use frugl_ir::{DType, Graph, Op, Phase};
use frugl_sched::{KernelProgram, Target, own_buffers, schedule_for};
use std::borrow::Cow;
use std::fmt;
use std::ops::Range;

/// What a step recomputes, by group of forward nodes: each unrolled layer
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
    pub in_place: InPlace,
    pub target: Target,
    pub recompute: Recompute,
    /// Forward values stored in lower precision, if any.
    pub lowered: Option<Lowered>,
    /// Optimizer state stored in int8, if any.
    pub quantized: Option<Quantized>,
    /// The losses that run in chunks of rows.
    pub chunked: Vec<Chunked>,
    /// Nodes that recompute a forward value in the groups of `recompute`.
    pub recomputed: usize,
    /// Floating-point operations of the step, by [`node_flops`](crate::node_flops).
    pub flops: u64,
    /// Floating-point operations of the step planned without a budget.
    pub base_flops: u64,
    /// Planned bytes of the step planned without a budget.
    pub base_bytes: u64,
}

impl Fit {
    pub fn report(&self) -> Report<'_> {
        Report::new(&self.program, &self.plan)
    }

    /// Persistent plus planned transient bytes.
    pub fn total_bytes(&self) -> u64 {
        self.plan.layout.persistent_bytes + self.plan.layout.transient_bytes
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
        let casts = self.lowered.as_ref().map_or(0, |l| l.flops)
            + self.quantized.as_ref().map_or(0, |q| q.flops);
        if !self.recompute.is_empty() {
            let extra = (self.flops - casts).saturating_sub(self.base_flops);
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
        s.extend(self.chunks());
        (!s.is_empty()).then(|| s.join("\n"))
    }

    /// The losses that run in chunks, such as `logits computed in chunks:
    /// 64 of 512 rows at a time`.
    fn chunks(&self) -> Option<String> {
        let rows = |c: &Chunked| format!("{} of {} rows at a time", c.at_once, c.rows);
        let rows: Vec<String> = self.chunked.iter().map(rows).collect();
        (!rows.is_empty()).then(|| format!("logits computed in chunks: {}", rows.join(", ")))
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
                    fmt_bytes(*budget),
                    fmt_bytes(total),
                    fmt_bytes(total - *budget)
                )?;
                writeln!(f, "  recomputing {}", best.recompute)?;
                if let Some(l) = &best.lowered {
                    writeln!(f, "  storing {} values in {}", l.values, l.dtype)?;
                }
                if let Some(q) = &best.quantized {
                    writeln!(f, "  storing {} optimizer states in int8", q.states.len())?;
                }
                if let Some(c) = best.chunks() {
                    writeln!(f, "  {c}")?;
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
        let over = |fit: &Fit| fmt_bytes(fit.total_bytes() - budget);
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
                    over(best)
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
/// A step whose logits are large also has plans that compute them, the
/// loss and its gradient in chunks of rows (see [`chunk_loss`]). That takes
/// no extra work but more and smaller kernels that read the LM head again
/// for each chunk. For [`Target::Cuda`] every plan has them, since its GEMMs
/// also copy the gradient of the logits outside the arena. On the CPU and
/// with Metal only a budget leads to chunks, and a plan that recomputes
/// values to fit has them. If no plan fits, the search goes on with chunks
/// of fewer rows, which read the head more often.
///
/// Each plan is scheduled for the CPU and packed. Its real planned size
/// is what counts. A plan is skipped only when a lower bound on its size
/// shows that it is over the budget and bigger than a plan already made,
/// so that it can be neither the plan that fits nor the smallest. If none
/// fits, the error holds the smallest plan and what each permission the
/// program does not have would give.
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

/// How a plan stores what may be lowered.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
struct Store {
    activations: Option<DType>,
    int8: bool,
    chunks: Chunks,
}

/// How the losses with large logits run.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Chunks {
    Whole,
    /// Chunks of [`chunk_rows`].
    Large,
    /// Chunks of [`few_rows`].
    Small,
}

/// What the search knows about one recomputation.
struct Known {
    recompute: Recompute,
    marks: Vec<bool>,
    /// Each way to store it that a search has needed.
    ways: Vec<Way>,
}

/// One recomputation stored one way.
struct Way {
    store: Store,
    /// The extra work.
    work: u64,
    /// The planned bytes, once the plan was made.
    bytes: Option<u64>,
    /// A lower bound on its planned transient bytes (see
    /// [`transient_floor`]).
    floor: u64,
}

/// The budget search of [`fit`] for one step graph. It keeps the planned
/// size and the work of each plan it makes, so that a later search of the
/// same step, with another budget or `allow`, makes only the plans it has
/// not seen and the one it returns. Its results are those of [`fit_for`].
pub struct Planner<'a> {
    g: Cow<'a, Graph>,
    target: Target,
    /// The values that every plan computes where it reads them.
    inline: Vec<bool>,
    /// The recomputations still to try, in order.
    cands: std::vec::IntoIter<Recompute>,
    /// The distinct recomputations reached so far, in order.
    plans: Vec<Known>,
    /// Whether the step has a loss that can run in [`Chunks::Large`].
    large: bool,
    /// Whether [`Chunks::Small`] splits a loss into more chunks than that.
    small: bool,
    /// Whether the step has optimizer state that int8 can store, once a
    /// search needed to know.
    int8: Option<bool>,
    /// The persistent bytes with the optimizer state in f32 and in int8,
    /// once a plan stored that way was made. Every recomputation has the
    /// same params and states.
    persistent: [Option<u64>; 2],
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
        for g in layers.iter().map(|&l| Some(l)).chain([None]) {
            r.all.push(g);
            cands.push(r.clone());
        }
        let [large, small] = [chunk_rows, few_rows].map(|rows| chunk_loss(&g, rows).1);
        Planner {
            inline: inline(&g),
            large: !large.is_empty(),
            small: small != large,
            g,
            target,
            cands: cands.into_iter(),
            plans: Vec::new(),
            int8: None,
            persistent: [None; 2],
        }
    }

    /// The step this plans.
    pub fn graph(&self) -> &Graph {
        &self.g
    }

    /// Plans the step within `budget` bytes, if given, as [`fit_for`] does.
    pub fn fit(&mut self, budget: Option<u64>, allow: Allow) -> Result<Fit, FitError> {
        let stores = self.stores(allow);
        let (budget, best) = match self.search(budget, &stores)? {
            Ok(fit) => return Ok(fit),
            Err(smallest) => smallest,
        };
        let has_state = self.has_int8_state();
        // The searches below share the rewrites of each plan. A step that
        // does not fit in the smallest chunks does not fit at all.
        let mut least = self.stores(Allow {
            activations: allow.activations.or(Some(DType::BF16)),
            optimizer: Some(DType::I8),
        });
        least.retain(|s| !self.small || s.chunks == Chunks::Small);
        for k in 0..self.plans.len() {
            self.find_work(k, &least);
        }
        let mut try_with = |add: Allow| -> Result<(Allow, Result<Fit, FitError>), FitError> {
            let with = Allow {
                activations: allow.activations.or(add.activations),
                optimizer: allow.optimizer.or(add.optimizer),
            };
            let stores = self.stores(with);
            let small: Vec<Store> = (stores.iter().copied())
                .filter(|s| least.contains(s))
                .collect();
            let mut found = self.search(Some(budget), &small)?;
            if found.is_ok() && small != stores {
                found = self.search(Some(budget), &stores)?;
            }
            let r = found.map_err(|(budget, best)| FitError::TooBig {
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
        if allow.optimizer.is_none() && has_state {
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

    /// Makes one plan that a search with `allow` may try and that no search
    /// has made yet, so that later searches are faster. Returns `false`
    /// when every such plan is known. Plans stored in f32 come first and
    /// those in small chunks last, in the order the search tries them.
    pub fn warm(&mut self, allow: Allow) -> Result<bool, FitError> {
        let stores = self.stores(allow);
        for &s in &stores {
            for k in 0.. {
                if k == self.plans.len() && !self.reach() || !self.tries(k, s) {
                    break;
                }
                self.find_work(k, &stores);
                if self.bytes(k, s).is_none() {
                    self.make_bytes(k, s)?;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Whether the step has optimizer state that int8 can store.
    fn has_int8_state(&mut self) -> bool {
        *self
            .int8
            .get_or_insert_with(|| !quantize(&self.g).1.is_empty())
    }

    /// The way to store a plan that a step without a budget gets.
    fn plain(&self) -> Store {
        Store {
            activations: None,
            int8: false,
            chunks: match self.target {
                Target::Cuda if self.large => Chunks::Large,
                _ => Chunks::Whole,
            },
        }
    }

    /// The ways to store each plan, in the order they are preferred on a
    /// tie: f32, then lowered activations, then int8 state, then both. If a
    /// loss can run in chunks, each of them is whole and then in large
    /// chunks, or only in those for CUDA. The ways with small chunks come
    /// last.
    fn stores(&mut self, allow: Allow) -> Vec<Store> {
        let mut stores = vec![Store {
            activations: None,
            int8: false,
            chunks: Chunks::Whole,
        }];
        if allow.activations.is_some() {
            stores.push(Store {
                activations: allow.activations,
                ..stores[0]
            });
        }
        if allow.optimizer.is_some() && self.has_int8_state() {
            let n = stores.len();
            for k in 0..n {
                stores.push(Store {
                    int8: true,
                    ..stores[k]
                });
            }
        }
        let chunks: &[Chunks] = match self.plain().chunks {
            Chunks::Whole if self.large => &[Chunks::Whole, Chunks::Large],
            Chunks::Whole => &[Chunks::Whole],
            _ => &[Chunks::Large],
        };
        let run = |s: Store, chunks: &[Chunks]| -> Vec<Store> {
            chunks.iter().map(|&chunks| Store { chunks, ..s }).collect()
        };
        let mut ways: Vec<Store> = stores.iter().flat_map(|&s| run(s, chunks)).collect();
        if self.small {
            ways.extend(stores.iter().flat_map(|&s| run(s, &[Chunks::Small])));
        }
        ways
    }

    /// Whether a search tries plan `k` stored as `s`. A step that
    /// recomputes values to fit has its losses in chunks if it can.
    fn tries(&self, k: usize, s: Store) -> bool {
        k < self.plans.len() && (k == 0 || s.chunks != Chunks::Whole || !self.large)
    }

    /// Makes the next distinct recomputation into a plan. Returns `false`
    /// if none is left.
    fn reach(&mut self) -> bool {
        for c in self.cands.by_ref() {
            let g = &*self.g;
            let mut marks = choose(g, |grp| c.tier(grp));
            // The cut of a group already recomputes them if it is best.
            for (i, m) in marks.iter_mut().enumerate() {
                *m |= self.inline[i] && c.tier(g.nodes[i].origin.layer) == Tier::Keep;
            }
            if self.plans.last().is_some_and(|p| p.marks == marks) {
                continue;
            }
            let used = |grp: &Option<u16>| {
                (0..g.nodes.len()).any(|i| marks[i] && g.nodes[i].origin.layer == *grp)
            };
            let recompute = Recompute {
                cheap: c.cheap.iter().copied().filter(used).collect(),
                all: c.all.iter().copied().filter(used).collect(),
            };
            self.plans.push(Known {
                recompute,
                marks,
                ways: Vec::new(),
            });
            return true;
        }
        false
    }

    /// Finds the extra work and the transient floor of plan `k` stored in
    /// each of `stores` that a search tries. Ways share the step's rewrite
    /// and lowering.
    fn find_work(&mut self, k: usize, stores: &[Store]) {
        let mut missing: Vec<Store> = stores
            .iter()
            .copied()
            .filter(|&s| self.tries(k, s) && !self.plans[k].ways.iter().any(|x| x.store == s))
            .collect();
        if missing.is_empty() {
            return;
        }
        missing.sort_by_key(|s| s.chunks);
        let p = &mut self.plans[k];
        let mut step: Option<(Chunks, Graph)> = None;
        let mut low: Option<(DType, Graph)> = None;
        for s in missing {
            if step.as_ref().is_none_or(|x| x.0 != s.chunks) {
                step = Some((
                    s.chunks,
                    rewritten(&self.g, &p.marks, s.chunks, self.target).0,
                ));
                low = None;
            }
            let graph = &step.as_ref().unwrap().1;
            let g = match s.activations {
                None => graph,
                Some(d) => {
                    if low.as_ref().is_none_or(|l| l.0 != d) {
                        low = Some((d, lower(graph, d).0));
                    }
                    &low.as_ref().unwrap().1
                }
            };
            let q;
            let g = match s.int8 {
                true => {
                    q = quantize(g).0;
                    &q
                }
                false => g,
            };
            p.ways.push(Way {
                store: s,
                work: flops(g),
                bytes: None,
                floor: transient_floor(g, self.target),
            });
        }
    }

    /// The extra work of plan `k` stored as `s`.
    fn work(&mut self, k: usize, s: Store) -> u64 {
        self.find_work(k, &[s]);
        self.way(k, s).work
    }

    /// Way `s` of plan `k`, whose work was found.
    fn way(&mut self, k: usize, s: Store) -> &mut Way {
        let ways = &mut self.plans[k].ways;
        ways.iter_mut().find(|x| x.store == s).unwrap()
    }

    /// The planned bytes of plan `k` stored as `s`, if it was made.
    fn bytes(&self, k: usize, s: Store) -> Option<u64> {
        let x = self.plans[k].ways.iter().find(|x| x.store == s)?;
        x.bytes
    }

    /// Makes plan `k` stored as `s` and keeps its planned bytes.
    fn make(&mut self, k: usize, s: Store) -> Result<Fit, FitError> {
        self.find_work(k, &[s]);
        let p = &self.plans[k];
        let mut fit = make(&self.g, &p.recompute, &p.marks, s, self.target)?;
        let way = self.way(k, s);
        way.bytes = Some(fit.total_bytes());
        let layout = &fit.plan.layout;
        debug_assert!(way.floor <= layout.transient_bytes, "bad transient floor");
        let persistent = self.persistent[s.int8 as usize].get_or_insert(layout.persistent_bytes);
        debug_assert_eq!(*persistent, layout.persistent_bytes);
        fit.base_flops = self.work(0, self.plain());
        Ok(fit)
    }

    /// The least planned bytes that plan `k` stored as `s` can take, if
    /// known without making it.
    fn least(&self, k: usize, s: Store) -> Option<u64> {
        let persistent = self.persistent[s.int8 as usize]?;
        let way = self.plans[k].ways.iter().find(|x| x.store == s)?;
        Some(persistent + way.floor)
    }

    /// The planned bytes of the smallest plan made so far that is stored
    /// in one of `stores`.
    fn smallest(&self, stores: &[Store]) -> Option<u64> {
        let ways = self.plans.iter().flat_map(|p| &p.ways);
        ways.filter(|w| stores.contains(&w.store))
            .filter_map(|w| w.bytes)
            .min()
    }

    /// Whether plan `k` stored as `s` is sure to be bigger than `budget`
    /// and than the smallest plan stored in one of `stores`, so that a
    /// search need not make it. The plan that recomputes the most, stored
    /// as `s` but in the smallest chunks, is made first if it may be smaller.
    fn needless(
        &mut self,
        k: usize,
        s: Store,
        budget: Option<u64>,
        stores: &[Store],
    ) -> Result<bool, FitError> {
        let Some(least) = self.least(k, s) else {
            return Ok(false);
        };
        if budget.is_none_or(|b| least <= b) {
            return Ok(false);
        }
        if self.smallest(stores).is_none_or(|u| least <= u) {
            while self.reach() {}
            let last = self.plans.len() - 1;
            let chunks = match self.small {
                true => Chunks::Small,
                false => s.chunks,
            };
            self.make_bytes(last, Store { chunks, ..s })?;
        }
        Ok(self.smallest(stores).is_some_and(|u| least > u))
    }

    fn make_bytes(&mut self, k: usize, s: Store) -> Result<u64, FitError> {
        match self.bytes(k, s) {
            Some(b) => Ok(b),
            None => Ok(self.make(k, s)?.total_bytes()),
        }
    }

    /// Finishes `fit`, plan `k` stored as `s`: what it would take with its
    /// activations or its optimizer state in f32 instead, and the planned
    /// bytes without a budget.
    fn finish(&mut self, fit: &mut Fit, k: usize, s: Store) -> Result<(), FitError> {
        if let Some(l) = &mut fit.lowered {
            l.f32_bytes = self.make_bytes(
                k,
                Store {
                    activations: None,
                    ..s
                },
            )?;
        }
        if let Some(q) = &mut fit.quantized {
            q.f32_bytes = self.make_bytes(k, Store { int8: false, ..s })?;
        }
        fit.base_bytes = self.make_bytes(0, self.plain())?;
        Ok(())
    }

    /// The budget search of [`fit`] over the plans stored in one of
    /// `stores`. Returns the first plan that fits, or the budget and the
    /// smallest plan.
    fn search(
        &mut self,
        budget: Option<u64>,
        stores: &[Store],
    ) -> Result<Result<Fit, (u64, Fit)>, FitError> {
        let small = stores.iter().position(|s| s.chunks == Chunks::Small);
        let small = small.unwrap_or(stores.len());
        let mut more = true;
        let mut next = vec![0; stores.len()];
        // The smallest plan tried so far, made if it was made in this search.
        let mut best: Option<(u64, usize, Store, Option<Fit>)> = None;
        loop {
            while more && self.plans.len() <= *next.iter().max().unwrap() {
                more = self.reach();
            }
            // The cheapest next plan, the earliest way to store it on a tie.
            // Small chunks take time that the extra work does not count, so
            // plans with them wait until no other plan is left.
            let left = |ways: &Range<usize>| -> Vec<(usize, usize)> {
                let heads = ways.clone().map(|v| (v, next[v]));
                heads.filter(|&(v, k)| self.tries(k, stores[v])).collect()
            };
            let mut ways = 0..small;
            let mut heads = left(&ways);
            if heads.is_empty() {
                ways = small..stores.len();
                heads = left(&ways);
            }
            for &(_, k) in &heads {
                self.find_work(k, &stores[ways.clone()]);
            }
            let Some((v, k)) = heads
                .into_iter()
                .min_by_key(|&(v, k)| self.work(k, stores[v]))
            else {
                break;
            };
            next[v] += 1;
            let s = stores[v];
            if self.bytes(k, s).is_none() && self.needless(k, s, budget, stores)? {
                continue;
            }
            let (bytes, made) = match self.bytes(k, s) {
                Some(b) => (b, None),
                None => {
                    let fit = self.make(k, s)?;
                    (fit.total_bytes(), Some(fit))
                }
            };
            if budget.is_none_or(|b| bytes <= b) {
                let mut fit = match made {
                    Some(fit) => fit,
                    None => self.make(k, s)?,
                };
                self.finish(&mut fit, k, s)?;
                return Ok(Ok(fit));
            }
            if best.as_ref().is_none_or(|b| bytes < b.0) {
                best = Some((bytes, k, s, made));
            }
        }
        let (_, k, s, made) = best.unwrap();
        let mut best = match made {
            Some(fit) => fit,
            None => self.make(k, s)?,
        };
        self.finish(&mut best, k, s)?;
        Ok(Err((budget.unwrap(), best)))
    }
}

/// A lower bound on the planned transient bytes of step `g` scheduled for
/// `target`, found without scheduling it. The scheduler makes kernels in
/// node order. Take any node: the values that it and the nodes before it
/// compute into buffers of their own (see [`own_buffers`]) and that a node
/// after it reads are all alive after its kernels. So no layout places them
/// in less than their sizes summed. Values whose buffer may move into a
/// param or state (see [`update_in_place`]) do not count.
fn transient_floor(g: &Graph, target: Target) -> u64 {
    let n = g.nodes.len();
    let own = own_buffers(g, target);
    let mut moves = vec![false; n];
    for u in &g.updates {
        let mut v = u.value.index();
        loop {
            moves[v] = true;
            let node = &g.nodes[v];
            if !is_view(&node.op) && node.op != Op::Cast {
                break;
            }
            v = node.args[0].index();
        }
    }
    // The last reader of each node.
    let mut last = vec![0; n];
    for (j, node) in g.nodes.iter().enumerate() {
        for a in &node.args {
            last[a.index()] = j;
        }
    }
    let mut delta = vec![0i64; n + 1];
    for i in (0..n).filter(|&i| own[i] && !moves[i] && last[i] > i) {
        let b = aligned(g.nodes[i].ty.bytes()) as i64;
        delta[i] += b;
        delta[last[i]] -= b;
    }
    let (mut cur, mut most) = (0, 0);
    for d in delta {
        cur += d;
        most = most.max(cur);
    }
    most as u64
}

/// Step `g` with what `marks` marks recomputed and its losses run as
/// `chunks` says, and the losses that run in chunks.
fn rewritten(g: &Graph, marks: &[bool], chunks: Chunks, target: Target) -> (Graph, Vec<Chunked>) {
    let rows = match chunks {
        Chunks::Whole => return (rewrite(g, marks, target), Vec::new()),
        Chunks::Large => chunk_rows,
        Chunks::Small => few_rows,
    };
    chunk_loss(&rewrite(g, &keep_logits(g, marks, rows), target), rows)
}

/// The planned step that recomputes what `marks` marks, stores what `s`
/// says in lower precision and runs its losses as `s` says.
fn make(
    g: &Graph,
    recompute: &Recompute,
    marks: &[bool],
    s: Store,
    target: Target,
) -> Result<Fit, FitError> {
    let (graph, chunked) = rewritten(g, marks, s.chunks, target);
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
            let (low, nodes) = lower(&graph, dtype);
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
        chunked,
        base_flops: 0,
        base_bytes: 0,
    })
}

/// Schedules `g` for `target`, moves its updates in place and plans and
/// checks its memory. This makes the program that a backend runs and the
/// one whose planned size [`fit`] compares with the budget.
pub fn prepare(g: &Graph, target: Target) -> Result<(KernelProgram, InPlace, Plan), FitError> {
    let mut program = schedule_for(g, target).map_err(|e| FitError::Schedule(e.0))?;
    let in_place = update_in_place(&mut program);
    let plan = plan_for(&program, target);
    verify(&program, &plan.layout).map_err(|e| FitError::Internal(e.0))?;
    Ok((program, in_place, plan))
}
