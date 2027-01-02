//! Steps for batches of short rows.
//!
//! A conversation or a line that is shorter than `T` is padded, which costs
//! as much as real tokens. [`Trainer::add_short_steps`] puts rows of about
//! the same length into one batch and makes further training steps for
//! shorter batches. They have the params and the optimizer state of the
//! program's own step and run in its arena.
//!
//! [`first`] gives the forward graph of such a step, which computes only the
//! first `s` positions of a batch whose rows all end there. It goes from the
//! outputs back to the inputs and notes for each node the axes of which only
//! the first `s` indices are needed. Each op has a rule for what it then
//! needs of its args. So every value of the new graph is a part of the value
//! of the old one. A sum over all `T` positions takes only the first `s`
//! where the rest adds 0:
//!
//! - in the loss, for values that `batch.mask` multiplies, since the mask of
//!   padding is 0, or `batch.adv` or `batch.reward` in GRPO, which are 0 there too,
//! - in an attention, for the weights of a softmax of scores under a causal
//!   mask, which gives later keys a weight of 0.
//!
//! An op without a rule and a value that needs every position of `idx`, such
//! as the scores of an attention without a causal mask, give no graph.

use crate::grpo::reply_budget;
use crate::kv::reshape_axis;
use crate::parts::{GRAD_NORM, logged};
use crate::{ADV, MASK, REWARD, Source, Trainer, replies, step_options};
use frugl_autodiff::{build_template_step_with, count_of_batch};
use frugl_front::Module;
use frugl_ir::{BinaryOp, Graph, Node, NodeId, Op, ReduceOp, dropout};
use frugl_plan::{Allow, Fit, Planner, prepare_waiting, store_params};
use frugl_sched::{KernelProgram, Target};
use std::borrow::Cow;

/// The most steps for short rows that a trainer adds.
pub(crate) const MOST: usize = 8;

/// The most lengths of the rows of a file and the least share of the work
/// that each has to save next to those before it. Each also has to save more
/// than compiling it takes.
const OF_ROWS: (usize, f64) = (MOST, 0.01);

/// As [`OF_ROWS`], for the replies of GRPO. Their lengths only guess at what
/// the model will write.
const OF_REPLIES: (usize, f64) = (REPLY_PARTS.len(), 0.01);

/// How many eighths of the most tokens of a reply the longest reply of a
/// GRPO group is taken to have, each as often. Replies fill it until the
/// model learns to end them and then get shorter by a factor.
const REPLY_PARTS: [usize; 5] = [2, 3, 4, 6, 8];

/// The most lengths for a step on a CPU whose weights lie on the disk. The plan
/// of a model that needs this has a hundred thousand nodes, so each length takes
/// a minute to plan and compile and a hundred MiB of a small memory.
const FROM_DISK: usize = 2;

/// The steps of a run that those for short rows are picked for on a CPU if the
/// plan stores activations in bf16. Such a step can store others than the
/// program's own and give other bits, so it may not depend on how the steps
/// of a run are split into parts.
const RUN: u64 = 1000;

/// What compiling one node of a step for `target` costs, as the
/// floating-point operations that a step runs in that time. A step of
/// Qwen3-0.6B, about 16,000 nodes that run 1 TFLOP a second, takes 10 s more
/// to compile as C and 1 s as Metal on an M4.
///
/// NVRTC compiles only the kernels that no other length has. Planning and
/// compiling a LoRA step of 16,000 nodes for one more length took 0.7 s on a
/// Xeon of 4 cores at 2.1 GHz. A T4 runs about 10 TFLOP a second, so this
/// allows for a computer of half that speed.
///
/// With GCC on a Xeon of 4 cores, which runs 0.2 TFLOP a second, a LoRA step of
/// 31,000 nodes takes 2.2 s and a full step of 16,000 nodes 0.6 s. A CPU may
/// run a few times as many operations meanwhile. Only a step with `same`
/// numbers goes by that: where the plan stores activations in bf16, a step for
/// short rows can store others than the step of `T` tokens.
fn compile_flops(target: Target, same: bool) -> f64 {
    match target {
        Target::Cpu if same && !cfg!(target_os = "macos") => 5e7,
        Target::Cpu | Target::Chip => 5e8,
        Target::Gpu => 1e8,
        Target::Cuda | Target::CudaF16 { .. } => 1e9,
    }
}

impl Trainer {
    /// Sorts the rows of `lines` or conversations into groups by length, so
    /// that a batch takes rows of one group, and adds training steps for
    /// the lengths of the groups. `module` is the program, whose step was
    /// fitted as `fit` says. Gives the lengths of the steps, the program's
    /// `T` last.
    ///
    /// The groups depend only on the program and its data. So a run that
    /// resumes draws the batches that one long run draws. Compiling a step
    /// takes time, so a length gets one only if it saves more in a run of
    /// `steps` steps, or of [`RUN`] steps if the plan stores activations in
    /// bf16. A BLAS and a GPU round each length differently, so every part of a
    /// run needs the same `steps`. A batch runs in the shortest step that holds
    /// it.
    ///
    /// A step computes the logits only where the loss counts, if that is
    /// fewer (see [`replies`]): each step for short rows, and another step
    /// for `T` tokens if it saves more than compiling it takes.
    ///
    /// The replies of GRPO have no lengths before they are drawn. So the
    /// lengths are picked as if the longest reply of a group took from a
    /// quarter to all of the most tokens of a reply. A batch runs in the
    /// shortest step that holds it. If the plan stores activations in bf16 or
    /// f16, every batch runs in the step of `T` tokens. A group whose
    /// replies all score the same has no gradient, and its step only counts
    /// its targets, unless the program has dropout, whose masks go by the
    /// number of the batch.
    ///
    /// The evaluation on lines or conversations computes only the tokens up to
    /// the end of the longest one, and the logits where the loss counts.
    ///
    /// Nothing changes for a step of several graphs, for other data and for the runs of an agent, whose rows
    /// hold any number of replies. Rows of nearly the same length and
    /// a program that needs all `T` positions (see [`first`]) get no steps
    /// for short rows.
    pub fn add_short_steps(
        &mut self,
        module: &Module,
        fit: &Fit,
        steps: u64,
    ) -> Result<Vec<usize>, String> {
        let [b, t] = self.shape;
        // The further graphs of a step read whole rows.
        if !self.parts.is_empty() {
            return Ok(vec![t]);
        }
        // Where the rows end, the most positions that count in a batch whose
        // rows end by a length, and the inputs that are 0 in padding.
        type Most<'a> = Box<dyn Fn(usize) -> usize + 'a>;
        let (ends, pick, most, zero): (Vec<usize>, _, Most, &[&str]) =
            match (&self.sources[0].1, &self.grpo) {
                (Source::Lines(rows) | Source::Chats(crate::Chats { rows, .. }), _) => (
                    (0..rows.len()).map(|r| rows.end(r)).collect(),
                    OF_ROWS,
                    Box::new(move |s| replies::most(rows, b, s)),
                    &[MASK],
                ),
                (Source::Prompts(p), Some(g)) if g.agent.is_none() => {
                    // The tokens of each prompt and the most of a reply to it.
                    let rows: Vec<(usize, usize)> = (p.tokens.iter())
                        .map(|p| (p.len(), reply_budget(g.tokens, p.len(), t)))
                        .collect();
                    let ends = rows
                        .iter()
                        .flat_map(|&(p, n)| REPLY_PARTS.map(|k| p + (n * k).div_ceil(8) - 1));
                    let ends = ends.collect();
                    let most = move |s: usize| {
                        let one = |&(p, n): &(usize, usize)| (s + 1).saturating_sub(p).min(n);
                        replies::positions_of(b, rows.iter().map(one).max().unwrap_or(0))
                    };
                    (ends, OF_REPLIES, Box::new(most), &[MASK, ADV, REWARD])
                }
                _ => return Ok(vec![t]),
            };
        let (Some(train), Some(opt)) = (&module.train, &module.step) else {
            return Err("the program has no training step".into());
        };
        let (template, groups) = crate::templates(opt);
        let same = self.grpo.is_some() || fit.lowered.is_none();
        let compile = compile_flops(fit.target, same) * self.step.nodes.len() as f64;
        let steps = match fit.target {
            Target::Cpu if !same => RUN,
            _ => steps,
        };
        let runs = steps as f64 * self.accumulate as f64;
        // Looking for the plan of least work in a budget takes as long as several
        // hundred steps save by it.
        // The step of a GPU whose weights lie on the disk has so many kernels that
        // the search takes minutes for each length.
        let large = fit.target.cuda() && fit.program.disk > 0;
        let hurry = large || runs * (fit.flops as f64) < 500.0 * compile;
        let share = fit.extra_flops() as f64 / fit.base_flops.max(1) as f64;
        // The step of `fwd`, planned as the program's step was, if it has
        // the same params and states.
        let outside = self.outside(fit.target).map_err(|e| e.0)?;
        let held = self.shorter_eval(fit, &outside);
        let step_of = |fwd: &Graph, s: usize| -> Result<Option<Fit>, String> {
            let options = step_options(train);
            let step = build_template_step_with(fwd, "loss", template, &groups, &options)
                .map_err(|e| format!("cannot build the training step: {e}"))?
                .graph;
            // The params and states are stored as those of the program's
            // step.
            let step = store_params(&step, |p| self.step.params[p].ty.dtype);
            let step = self.halved(Cow::Owned(step), fit.target, s).into_owned();
            let step = match &fit.quantized {
                Some(_) => frugl_plan::quantize(&step).0,
                None => step,
            };
            // A large step for short rows keeps its activations in f32, as each more
            // way to store them takes another search.
            let allow = Allow {
                activations: self.allow.activations.filter(|_| !large),
                optimizer: None,
            };
            let same = |g: &Graph| g.params == self.step.params && g.states == self.step.states;
            // It runs in the arena of the program's step and in the memory
            // that this takes outside it, so neither may be larger. What
            // waits in host memory for that step waits for this one too. On
            // several devices this holds for the part that runs for a batch.
            let more = |p: &KernelProgram| match outside(p) <= fit.outside {
                true => 0,
                false => u64::MAX,
            };
            let arena = fit.total_bytes() - fit.outside;
            let waiting = &frugl_plan::waiting(&fit.program);
            let room = fit.plan.layout.transient_bytes;
            let freed = fit.hosted.as_ref().map_or(0, |h| h.bytes - h.values);
            let mut planner = Planner::new(Cow::Owned(step), fit.target).counting(more);
            let fitted = match hurry {
                true => planner.near(arena + freed, allow, share),
                false => planner.first(Some(arena + freed), allow),
            };
            // Which activations a step stores in bf16 depends on its plan, so
            // a step that stores any would train on other numbers than a step
            // of `T` tokens that stores none, and with GRPO than any.
            let exact = |f: &Fit| match &fit.lowered {
                Some(_) => self.grpo.is_none(),
                None => f.lowered.is_none(),
            };
            let fits = |f: &Fit| {
                let g = self.batch_part(&f.graph, f.target)?;
                let plan = prepare_waiting(&g, f.target, waiting, room);
                Ok::<_, String>(plan.is_ok_and(|(p, _, plan)| {
                    let l = &plan.layout;
                    l.persistent_bytes + l.transient_bytes <= arena && more(&p) == 0
                }))
            };
            match fitted.ok().flatten().filter(|f| same(&f.graph) && exact(f)) {
                Some(f) if fits(&f)? => Ok(Some(f)),
                _ => Ok(None),
            }
        };
        let pick = match fit.target {
            Target::Cpu if fit.program.disk > 0 => (FROM_DISK.min(pick.0), pick.1),
            _ => pick,
        };
        let (mut lengths, mut cuts) = (vec![t], Vec::new());
        for (s, saved) in lengths_of(&ends, t, pick) {
            let Some(fwd) = first(&module.graph, s, zero) else {
                (lengths, cuts) = (Vec::new(), Vec::new());
                break;
            };
            lengths.push(s);
            if runs * saved * (fit.flops as f64) < compile {
                continue;
            }
            // A step for short rows computes only the logits that count
            // if that is fewer, at no further cost.
            let fwd = replies::counted(&fwd, most(s), zero).unwrap_or(fwd);
            cuts.push((s, fwd));
        }
        // The rows that no step for short rows holds run in a step of `T`
        // tokens, which computes only the logits that count if it saves
        // more than compiling another step takes. It is planned beside the
        // others.
        let some = cuts.len();
        let shorter = cuts.iter().map(|c| c.0).max().unwrap_or(0);
        if ends.iter().any(|&end| end > shorter) {
            cuts.extend(replies::counted(&module.graph, most(t), zero).map(|fwd| (t, fwd)));
        }
        let mut fits = frugl_plan::each(&cuts, |(s, fwd)| step_of(fwd, *s));
        let mut whole = fits.split_off(some);
        let mut short = Vec::new();
        for (f, (s, _)) in fits.into_iter().zip(&cuts) {
            short.extend(f?.map(|f| (*s, f.graph)));
        }
        let longest = short.iter().map(|s| s.0).max().unwrap_or(0);
        let long = ends.iter().filter(|&&end| end > longest).count();
        // A step that does not fit leaves its rows to that of `T` tokens too.
        if long > 0 && whole.is_empty() {
            whole
                .extend(replies::counted(&module.graph, most(t), zero).map(|fwd| step_of(&fwd, t)));
        }
        for f in whole {
            let Some(f) = f? else { continue };
            let saved = fit.flops.saturating_sub(f.flops) as f64;
            if runs * saved * long as f64 >= compile * ends.len() as f64 {
                short.push((t, f.graph));
            }
        }
        if self.grpo.is_some()
            && self.accumulate > 1
            && self.ties_teach_nothing()
            // The log has the mean of each `let` over all batches.
            && (logged(&self.step, None).iter()).all(|(_, n)| n == GRAD_NORM)
            && !self.step.scalars.iter().any(|s| s.name == dropout::SEED)
            && let Some(g) = count_of_batch(&self.step)?
        {
            short.push((0, g));
        }
        lengths.sort_unstable();
        short.sort_by_key(|s| s.0);
        self.groups = lengths;
        self.short = short;
        self.held = held;
        let short = self.short.iter().map(|s| s.0).filter(|&s| 0 < s && s < t);
        Ok(short.chain([t]).collect())
    }

    /// What [`Trainer::held`] is, or `None` if the held-out rows need all `T`
    /// tokens and logits. The graph runs in the arena of the step that `fit`
    /// planned and takes no more memory outside it, which `outside` counts.
    fn shorter_eval(
        &self,
        fit: &Fit,
        outside: &dyn Fn(&KernelProgram) -> u64,
    ) -> Option<(usize, Graph)> {
        // Without a KV cache the graph that evaluates writes the text too.
        let writes = self.kv.is_err() && !self.no_text;
        let on = (self.eval.as_ref()).and_then(|e| self.sources.iter().find(|s| s.0 == e.on));
        let (Source::Lines(rows) | Source::Chats(crate::Chats { rows, .. })) = &on?.1 else {
            return None;
        };
        if writes || self.split.is_some() || self.inexact.is_some() {
            return None;
        }
        let [b, t] = self.shape;
        let end = (0..rows.len()).map(|r| rows.end(r)).max().unwrap_or(t);
        let s = end.next_multiple_of(unit(t)).min(t);
        let mut loss = self.fwd.clone();
        loss.outputs.retain(|o| o.name != crate::LOGITS);
        let (s, cut) = match first(&loss, s, &[MASK]) {
            Some(g) => (s, Some(g)),
            None => (t, None),
        };
        let few = replies::counted(
            cut.as_ref().unwrap_or(&loss),
            replies::most(rows, b, s),
            &[MASK],
        );
        let g = few.or(cut)?;
        // As `others` in native.rs: only a step rounds its matmuls to f16.
        let target = match fit.target.cuda() {
            true => Target::Cuda,
            false => fit.target,
        };
        let waiting = &frugl_plan::waiting(&fit.program);
        let room = fit.plan.layout.transient_bytes;
        let fits = prepare_waiting(&g, target, waiting, room).is_ok_and(|(p, _, plan)| {
            plan.layout.transient_bytes <= room && outside(&p) <= fit.outside
        });
        fits.then_some((s, g))
    }
}

/// The lengths of rows are multiples of this.
fn unit(t: usize) -> usize {
    t.div_ceil(16).next_power_of_two()
}

/// The lengths that batches of rows that end at `ends` are cut to, at most
/// `most`, each with the share of the work at `t` tokens that it saves next
/// to those before it, which is at least `least` of what they leave. The
/// first saves the most.
fn lengths_of(ends: &[usize], t: usize, (most, least): (usize, f64)) -> Vec<(usize, f64)> {
    let unit = unit(t);
    // The rows by the number of units they fill.
    let mut filled = vec![0usize; t.div_ceil(unit) + 1];
    for end in ends {
        filled[end.div_ceil(unit)] += 1;
    }
    let work = |lengths: &[usize]| {
        let of = |k: usize| lengths.iter().filter(|&&s| s >= (k * unit).min(t)).min();
        let filled = filled.iter().enumerate();
        let sum: usize = filled.map(|(k, n)| n * of(k).unwrap_or(&t)).sum();
        sum as f64 / (ends.len() * t) as f64
    };
    let (mut lengths, mut found) = (vec![t], Vec::new());
    while found.len() < most {
        let with = |s: usize| work(&[&lengths[..], &[s]].concat());
        let next = (unit..t)
            .step_by(unit)
            .map(|s| (s, work(&lengths) - with(s)));
        let Some((s, saved)) = next.max_by(|a, b| a.1.total_cmp(&b.1)) else {
            break;
        };
        if saved < least * work(&lengths) {
            break;
        }
        lengths.push(s);
        found.push((s, saved));
    }
    found
}

/// The graph that computes the outputs of the forward graph `g` for a batch
/// whose inputs `zero`, such as `mask`, are 0 from position `s` on, from the
/// first `s` tokens and targets of each row. `None` if the outputs need more
/// than those, or for all that this module can tell.
pub(crate) fn first(g: &Graph, s: usize, zero: &[&str]) -> Option<Graph> {
    let t = *g.inputs.first()?.ty.shape.get(1)?;
    if s >= t || g.inputs.iter().any(|i| i.ty.shape.get(1) != Some(&t)) {
        return None;
    }
    // The axes of each node of which only the first `s` indices are needed,
    // or `None` for a node that nothing reads.
    let mut cuts: Vec<Option<Vec<bool>>> = vec![None; g.nodes.len()];
    for o in &g.outputs {
        cuts[o.node.index()] = Some(vec![false; g.ty(o.node).rank()]);
    }
    for (i, n) in g.nodes.iter().enumerate().rev() {
        let Some(cut) = &cuts[i] else { continue };
        for (&a, need) in n.args.iter().zip(args(g, n, t, cut, zero)?) {
            match &cuts[a.index()] {
                Some(old) if *old != need => return None,
                _ => cuts[a.index()] = Some(need),
            }
        }
    }

    let mut out = g.declarations();
    for i in &mut out.inputs {
        i.ty.shape[1] = s;
    }
    let mut map = vec![NodeId(0); g.nodes.len()];
    for (i, (n, cut)) in g.nodes.iter().zip(&cuts).enumerate() {
        let Some(cut) = cut else { continue };
        let mut n = n.clone();
        for a in &mut n.args {
            *a = map[a.index()];
        }
        // All of these are `t`, or less for the values that a shift keeps.
        for (d, _) in n.ty.shape.iter_mut().zip(cut).filter(|x| *x.1) {
            *d = d.checked_sub(t - s).filter(|&d| d > 0)?;
        }
        match &mut n.op {
            Op::Slice { start, end } => {
                for ((e, b), d) in end.iter_mut().zip(start).zip(&n.ty.shape) {
                    *e = *b + d;
                }
            }
            // A param keeps its shape, so its reader gets a slice of it.
            Op::Param(_) if cut.contains(&true) => {
                let param = out.push(n.op.clone(), &[], None, n.origin.clone()).ok()?;
                n.args = vec![param];
                n.op = Op::Slice {
                    start: vec![0; cut.len()],
                    end: n.ty.shape.clone(),
                };
            }
            _ => {}
        }
        out.nodes.push(n);
        map[i] = NodeId(out.nodes.len() as u32 - 1);
    }
    for o in &g.outputs {
        out.add_output(&o.name, map[o.node.index()]);
    }
    out.validate().ok()?;
    Some(out)
}

/// The axes of each arg of node `n` of which the first indices are enough
/// for the first indices of the axes `cut` of `n`, for batches of `t` tokens.
fn args(g: &Graph, n: &Node, t: usize, cut: &[bool], zero: &[&str]) -> Option<Vec<Vec<bool>>> {
    let rank = cut.len();
    let shape = |k: usize| &g.ty(n.args[k]).shape;
    Some(match &n.op {
        // The batch has no more tokens.
        Op::Input(_) => return (cut == [false, true]).then(Vec::new),
        Op::Param(_) | Op::Scalar(_) | Op::Const(_) | Op::Iota { .. } => Vec::new(),
        Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast => vec![cut.to_vec(); n.args.len()],
        Op::Reshape => {
            let mut need = vec![false; shape(0).len()];
            for k in (0..rank).filter(|&k| cut[k]) {
                need[reshape_axis(&n.ty.shape, shape(0), k)?] = true;
            }
            vec![need]
        }
        Op::Permute(p) => {
            let mut need = vec![false; rank];
            for (&from, &c) in p.iter().zip(cut) {
                need[from] = c;
            }
            vec![need]
        }
        Op::Broadcast => {
            let off = rank - shape(0).len();
            let own = shape(0).iter().zip(&n.ty.shape[off..]);
            vec![
                own.zip(&cut[off..])
                    .map(|((a, b), &c)| c && a == b)
                    .collect(),
            ]
        }
        // A slice of a table of positions reads less of the whole table and a
        // shift leaves out the last tokens.
        Op::Slice { start, .. } => {
            let whole = |k: usize| shape(0)[k] == n.ty.shape[k];
            let first = |k: usize| start[k] == 0 && shape(0)[k] == t;
            vec![
                (0..rank)
                    .map(|k| cut[k] && (whole(k) || first(k)))
                    .collect(),
            ]
        }
        // A shift puts zeros before the first tokens and nothing after the last.
        Op::Pad { start } => {
            let ends = |k: usize| start[k] + shape(0)[k] == n.ty.shape[k];
            if (0..rank).any(|k| cut[k] && !ends(k)) {
                return None;
            }
            vec![cut.to_vec()]
        }
        // Each position reads those before it. The keys in `a` and `b` have
        // an axis of their own and `g` has none for the values.
        Op::DecayMul { reverse: false } | Op::DecaySolve { reverse: false } => {
            let key = [&cut[..rank - 1], &[false]].concat();
            vec![key.clone(), key, cut.to_vec(), cut[..rank - 1].to_vec()]
        }
        Op::Concat { axis } if !cut[*axis] => vec![cut.to_vec(); n.args.len()],
        Op::Reduce { op, axes, keep } => {
            let mut kept = cut.iter();
            let mut need = Vec::new();
            for k in 0..shape(0).len() {
                let reduced = axes.contains(&k);
                let c = match reduced && !keep {
                    true => false,
                    false => *kept.next()?,
                };
                need.push(c && !reduced);
            }
            for &k in axes {
                need[k] = *op == ReduceOp::Sum && rest_is_zero(g, n.args[0], k, &need, zero);
            }
            vec![need]
        }
        Op::MatMul { ta, tb } => {
            let (ra, rb) = (shape(0).len(), shape(1).len());
            let [m, k] = if *ta { [1, 2] } else { [2, 1] };
            let [k2, j] = if *tb { [1, 2] } else { [2, 1] };
            let batch = &cut[..rank - 2];
            let side = |r: usize| [if r > 2 { batch } else { &[] }, &[false; 2]].concat();
            let (mut a, mut b) = (side(ra), side(rb));
            a[ra - m] = cut[rank - 2];
            b[rb - j] = cut[rank - 1];
            let rest = rest_is_zero(g, n.args[0], ra - k, &a, zero);
            (a[ra - k], b[rb - k2]) = (rest, rest);
            vec![a, b]
        }
        Op::Gather { axis } => {
            let end = axis + shape(1).len();
            let table = [&cut[..*axis], &[false], &cut[end..]].concat();
            vec![table, cut[*axis..end].to_vec()]
        }
        // The scores that a causal mask leaves out add nothing to the sum.
        Op::Softmax if !cut[rank - 1] || masked(g, n, cut) => vec![cut.to_vec()],
        Op::CausalMask { .. } if cut[rank - 2] == cut[rank - 1] => vec![cut.to_vec()],
        Op::SoftmaxXent { .. } => vec![[cut, &[false]].concat(), cut.to_vec()],
        _ => return None,
    })
}

/// Whether node `x` is 0 past the first positions of axis `k`, where only
/// the first positions of its axes `cut` are computed and the inputs `zero`
/// are 0 there.
fn rest_is_zero(g: &Graph, x: NodeId, k: usize, cut: &[bool], zero: &[&str]) -> bool {
    let n = g.node(x);
    match n.op {
        Op::Input(i) => k == 1 && zero.contains(&&g.inputs[i as usize].name[..]),
        Op::Binary(BinaryOp::Mul) => n.args.iter().any(|&a| rest_is_zero(g, a, k, cut, zero)),
        Op::Binary(BinaryOp::Add | BinaryOp::Sub) => {
            (n.args.iter()).all(|&a| rest_is_zero(g, a, k, cut, zero))
        }
        Op::Softmax => k + 1 == cut.len() && masked(g, n, cut),
        _ => false,
    }
}

/// Whether the softmax `n` is of scores under a causal mask of which only
/// the first queries are computed. They see no key past the first ones.
fn masked(g: &Graph, n: &Node, cut: &[bool]) -> bool {
    let mask = &g.node(n.args[0]).op;
    matches!(mask, Op::CausalMask { fill, .. } if *fill == f64::NEG_INFINITY) && cut[cut.len() - 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUESTIONS: &str = include_str!("../../../examples/questions/questions.frugl");

    fn module(edits: &[(&str, &str)]) -> Module {
        let mut src = QUESTIONS.to_string();
        for &(from, to) in edits {
            assert!(src.contains(from), "questions.frugl no longer has `{from}`");
            src = src.replacen(from, to, 1);
        }
        frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "", &src)))
    }

    /// A graph that may read more than the first tokens is not cut: without
    /// a causal mask, with one that lets later keys in, with dropout, whose
    /// mask depends on `T`, with a value that sums over positions and with a
    /// shift by as many tokens as the cut leaves.
    #[test]
    fn only_a_graph_that_reads_no_later_token_is_cut() {
        let cut = |edits: &[(&str, &str)]| first(&module(edits).graph, 16, &[MASK]);
        let g = cut(&[]).unwrap();
        assert!(g.inputs.iter().all(|i| i.ty.shape == [8, 16]));
        assert_eq!(g.params, module(&[]).graph.params);
        let window = (
            "* (1.0 / sqrt(HEAD_WIDTH)))",
            "* (1.0 / sqrt(HEAD_WIDTH)), window = 4)",
        );
        assert!(cut(&[window]).is_some());
        let shift = "return (norm(x, m.n3) + shift(x, 3, axis = 1)) @ m.head.T;";
        assert!(cut(&[("return norm(x, m.n3) @ m.head.T;", shift)]).is_some());
        let share = "softmax(causal_mask(query @ key.T * (1.0 / sqrt(HEAD_WIDTH))), -1)";
        let logits = "return norm(x, m.n3) @ m.head.T;";
        for (from, to) in [
            (
                share,
                "softmax(query @ key.T * (1.0 / sqrt(HEAD_WIDTH)), -1)",
            ),
            (
                "return join_heads(share @ value)",
                "return join_heads(share.T @ value)",
            ),
            (logits, "return dropout(norm(x, m.n3), 0.1) @ m.head.T;"),
            (
                logits,
                "return (norm(x, m.n3) + mean(x, 1, keep)) @ m.head.T;",
            ),
            (
                logits,
                "return (norm(x, m.n3) + shift(x, 16, axis = 1)) @ m.head.T;",
            ),
        ] {
            assert!(cut(&[(from, to)]).is_none(), "{to}");
        }
        assert!(first(&module(&[]).graph, 64, &[MASK]).is_none());
    }

    #[test]
    fn lengths_save_the_most_padding() {
        let of = |ends: Vec<usize>, t| -> Vec<usize> {
            lengths_of(&ends, t, OF_ROWS).iter().map(|x| x.0).collect()
        };
        // Half of the rows end at 100 and half at 400. A unit is 64 tokens.
        let ends = [[100; 10], [400; 10]].concat();
        let found = lengths_of(&ends, 1024, OF_ROWS);
        let share = |n: usize| n as f64 / 1024.0;
        assert_eq!(found[0], (448, 1.0 - share(448)));
        assert_eq!(found[1], (128, share(448 - 128) / 2.0));
        assert_eq!(found.len(), 2);
        // Rows that nearly fill `T` save too little.
        assert_eq!(of(vec![1000, 1010, 1024], 1024), []);
        assert_eq!(of(vec![1], 1), []);
        assert!(of((1..=1024).collect(), 1024).len() <= OF_ROWS.0);
    }

    fn next_tokens(t: &Trainer, at: &mut crate::Batches) -> crate::Batch {
        match t.next_batch(at) {
            crate::Inputs::Tokens(b, _) => b,
            crate::Inputs::Columns(_) => panic!("not lines"),
        }
    }

    /// A pass takes every row once in batches of one group. Rows that do not
    /// fill a batch go to the next longer group and those left at the end are
    /// filled up with others. The next pass has another order.
    #[test]
    fn a_pass_takes_every_row_once() {
        let m = module(&[]);
        let line = |n: usize| format!("{} > a\n", "b".repeat(n));
        for (n, grouped) in [(48, false), (48, true), (50, true), (3, true)] {
            let text: String = (1..=n).map(line).collect();
            let mut t = Trainer::from_texts(&m, &[&text]).unwrap();
            if grouped {
                let fit = t.fit(None).unwrap();
                t.add_short_steps(&m, &fit, 0).unwrap();
                assert!(t.groups.len() > 1 && t.short.is_empty());
            }
            let b_token = t.vocab.as_ref().unwrap().id('b').unwrap() as f64;
            let batch = |at: &mut crate::Batches| -> Vec<usize> {
                let count = |r: &[f64]| r.iter().filter(|&&x| x == b_token).count();
                next_tokens(&t, at).idx.chunks(64).map(count).collect()
            };
            let per = n.div_ceil(8);
            let mut at = t.batches(5, 0);
            let mut passes = Vec::new();
            for _ in 0..3 {
                let batches: Vec<Vec<usize>> = (0..per).map(|_| batch(&mut at)).collect();
                let mut seen: Vec<usize> = batches.concat();
                // Only the last batch may repeat rows.
                seen.truncate(n);
                seen.sort_unstable();
                assert_eq!(seen, (1..=n).collect::<Vec<_>>());
                let group = |&c: &usize| t.groups.iter().position(|&g| g >= c + 4);
                let mixed = |b: &&Vec<usize>| b.iter().any(|c| group(c) != group(&b[0]));
                let mixed = batches[..n / 8].iter().filter(mixed).count();
                assert!(mixed < t.groups.len().max(1), "{batches:?}");
                passes.push(batches);
            }
            assert_ne!(passes[0], passes[1]);
            // A run that resumes in the middle of a pass goes on there.
            let mut later = t.batches(5, per as u64 + 2);
            let all = passes.concat();
            for want in &all[per + 2..] {
                assert_eq!(batch(&mut later), *want);
            }
        }
    }

    /// Rows 2i and 2i + 1 of paired rows stay together in that order in
    /// every batch of a pass, also when rows of other lengths are grouped,
    /// and each pair comes once. The evaluation batches keep them too.
    #[test]
    fn a_pass_keeps_each_pair_together() {
        let m = module(&[]);
        let line = |n: usize| format!("{} > a\n", "b".repeat(n));
        for (n, grouped) in [(48, false), (48, true), (52, true), (6, false)] {
            let text: String = (1..=n).map(line).collect();
            let mut t = Trainer::from_texts(&m, &[&text]).unwrap();
            if grouped {
                let fit = t.fit(None).unwrap();
                t.add_short_steps(&m, &fit, 0).unwrap();
                assert!(t.groups.len() > 1);
            }
            let Source::Lines(rows) = &mut t.sources[0].1 else {
                panic!("not lines")
            };
            rows.paired = true;
            let b_token = t.vocab.as_ref().unwrap().id('b').unwrap() as f64;
            let count = |r: &[f64]| r.iter().filter(|&&x| x == b_token).count();
            let counts = |b: &crate::Batch| -> Vec<usize> { b.idx.chunks(64).map(count).collect() };
            let mut at = t.batches(5, 0);
            let mut seen = Vec::new();
            for _ in 0..n.div_ceil(8) {
                let rows = counts(&next_tokens(&t, &mut at));
                for pair in rows.chunks(2) {
                    // Line k has k letters, so a pair is an odd count and the next.
                    assert!(pair[0] % 2 == 1 && pair[1] == pair[0] + 1, "{rows:?}");
                }
                seen.extend(rows.into_iter().step_by(2));
            }
            seen.truncate(n / 2);
            seen.sort_unstable();
            assert_eq!(seen, (1..=n).step_by(2).collect::<Vec<_>>());
            let e = frugl_front::Eval {
                every: 1,
                on: "train".into(),
                batches: 2,
            };
            for b in t.eval_batches(&e) {
                let rows = counts(&b);
                assert!(
                    rows.chunks(2).all(|p| p[0] % 2 == 1 && p[1] == p[0] + 1),
                    "{rows:?}"
                );
            }
        }
    }

    /// A state that changes in the graph of the loss changes in every step, also
    /// where all rows are short and nothing else reads it.
    #[test]
    fn a_state_changes_on_short_rows() {
        let text: String = (1..=40)
            .map(|n| format!("{} > a\n", "b".repeat(n)))
            .collect();
        let count = "  state     seen: f32 = zeros;\n  let       one = 1.0 + 0.0 * mean(model.wte[batch.idx]);\n  update    seen = seen + one;\n  steps ";
        let m = module(&[("  steps ", count)]);
        let mut t = Trainer::from_texts(&m, &[&text]).unwrap();
        let fit = t.fit(None).unwrap();
        t.add_short_steps(&m, &fit, u64::MAX).unwrap();
        let at = t.step.states.iter().position(|s| s.name == "seen").unwrap();
        let o = || crate::RunOptions::new(4, 3);
        let run = t.run::<f32>(o(), |_| ()).unwrap();
        assert_eq!(run.env.states[at].data, [4.0]);
        if crate::grpo::tools::have_cc() {
            let c = t
                .build_native(&Default::default(), crate::Device::Cpu, || {})
                .unwrap();
            let run = t.run_c(&c, o(), |_| ()).unwrap();
            assert_eq!(run.env.states[at].data, [4.0]);
        }
    }

    /// The further graphs of a step read rows of `T` tokens, so a program with a
    /// copy of the model has no steps for short rows.
    #[test]
    fn a_step_of_several_graphs_reads_whole_rows() {
        let text: String = (1..=40)
            .map(|n| format!("{} > a\n", "b".repeat(n)))
            .collect();
        let copy = "  state ema = model;\n  update ema = 0.9 * ema + 0.1 * model;\n  steps ";
        for (m, short) in [(module(&[]), true), (module(&[("  steps ", copy)]), false)] {
            let mut t = Trainer::from_texts(&m, &[&text]).unwrap();
            let fit = t.fit(None).unwrap();
            let lengths = t.add_short_steps(&m, &fit, u64::MAX).unwrap();
            assert_eq!((lengths.len() > 1, !t.short.is_empty()), (short, short));
        }
    }
}
