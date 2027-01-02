//! The further graphs of a training step: the `step` blocks of a `train`
//! block after the first one, the `update` clauses of each of them and the
//! start of the copies of the params.
//!
//! Each graph runs on the params and states that the one before it left, in
//! the arena of the program's first step. So they all declare the same root
//! params and the same states in the same order, and [`unite`] makes them do so.

use crate::checkpoint::Params;
use crate::{
    Inputs, LOGITS, Trainer, Weights, dropout, dtypes, set_scalar, step_options, store, templates,
};
use frugl_autodiff::{StepOptions, build_template_step_with};
use frugl_front::{KEEP, LOG, Module, Train, When};
use frugl_interp::{Env, Float};
use frugl_ir::{Graph, NodeId, Op, Persistent, StateInfo};
use frugl_plan::FitError;
use std::collections::HashMap;

/// The most graphs of a run beside its first step.
pub(crate) const MOST: usize = 2 * frugl_front::MOST_STEPS;

/// A graph that runs in some training steps.
#[derive(Clone, Debug)]
pub struct Part {
    /// What errors and plans call it, such as `critic` or `critic.updates`.
    pub name: String,
    /// The steps it runs in, or `None` for what runs once, before the first.
    pub when: Option<When>,
    pub graph: Graph,
    /// Whether it reads the batch and has a loss of its own, which the log
    /// gives by its name.
    pub loss: bool,
    /// Its runtime scalar for the number of the training step.
    pub(crate) t: String,
    /// Values of its other runtime scalars.
    pub(crate) values: Vec<(String, f64)>,
}

impl Part {
    /// Whether it runs in step `k` of a run, counted from 1. Step 0 is before
    /// the run.
    pub(crate) fn runs(&self, k: u64) -> bool {
        match &self.when {
            Some(w) => k > 0 && w.runs(k),
            None => k == 0,
        }
    }

    /// The runtime scalars that it reads in step `k` of a run with `seed`.
    pub(crate) fn scalars(&self, k: u64, seed: u64) -> Vec<(&str, f64)> {
        let given = self.values.iter().map(|(n, v)| (n.as_str(), *v));
        let run = [
            (self.t.as_str(), k as f64),
            (dropout::SEED, dropout::run_seed(seed).into()),
        ];
        given.chain(run).collect()
    }
}

/// The training step of `module` and the further graphs of it, in the order
/// in which they run, each with its weights stored as `weights`. What a new
/// run does before its first step comes last.
pub fn graphs(module: &Module, weights: Weights) -> Result<(Graph, Vec<Part>), String> {
    let (mut step, mut parts) = unstored(module)?;
    let train = module.train.as_ref().ok_or(NO_TRAIN)?;
    let all: Vec<&Graph> = std::iter::once(&step)
        .chain(parts.iter().map(|p| &p.graph))
        .collect();
    let dtypes = dtypes(&all, &step_options(train), weights);
    step = store(step, &dtypes);
    for p in &mut parts {
        p.graph = store(std::mem::take(&mut p.graph), &dtypes);
    }
    Ok((step, parts))
}

/// What a `log grad_norm` line prints.
pub(crate) const GRAD_NORM: &str = "grad_norm";

const NO_TRAIN: &str = "the program has no train block";

/// As [`graphs`], with every param in f32.
pub(crate) fn unstored(module: &Module) -> Result<(Graph, Vec<Part>), String> {
    let train = module.train.as_ref().ok_or(NO_TRAIN)?;
    let options = step_options(train);
    let build = |fwd: &Graph, opt: &frugl_front::Step, o: &StepOptions| {
        let (template, groups) = templates(opt);
        build_template_step_with(fwd, "loss", template, &groups, o)
            .map(|s| s.graph)
            .map_err(|e| format!("cannot build the training step: {e}"))
    };
    let opt = module
        .step
        .as_ref()
        .ok_or("the train block selects no optimizer")?;
    let mut step = build(&module.graph, opt, &options)?;
    let t = |opt: Option<&frugl_front::Step>| {
        opt.map_or("t".to_string(), |o| o.graph.scalars[0].name.clone())
    };
    let called = |name: &str, what: &str| match name {
        "" => what.to_string(),
        name => format!("{name}.{what}"),
    };
    let mut parts = Vec::new();
    parts.extend(module.after.iter().map(|g| Part {
        name: called(&train.when.name, "updates"),
        when: Some(train.when.clone()),
        graph: g.clone(),
        loss: false,
        t: t(Some(opt)),
        values: Vec::new(),
    }));
    for p in &module.more {
        let name = &p.when.name;
        let graph = match &p.step {
            None => p.graph.clone(),
            Some(opt) => {
                let own: Vec<&str> = p.graph.states.iter().map(|s| &*s.name).collect();
                let mut g = build(&p.graph, opt, &options_of(train, p))?;
                // Another step may keep a state of the same name for a param.
                for s in &mut g.states {
                    if !own.contains(&s.name.as_str()) {
                        s.name = format!("{name}.{}", s.name);
                    }
                }
                g
            }
        };
        let t = t(p.step.as_ref());
        if !(graph.updates.is_empty() && graph.outputs.is_empty()) {
            parts.push(Part {
                name: name.clone(),
                when: Some(p.when.clone()),
                graph,
                loss: p.step.is_some(),
                t: t.clone(),
                values: (p.step.as_ref()).map_or(Vec::new(), |s| s.values.clone()),
            });
        }
        parts.extend(p.after.iter().map(|g| Part {
            name: called(name, "updates"),
            when: Some(p.when.clone()),
            graph: g.clone(),
            loss: false,
            t: t.clone(),
            values: Vec::new(),
        }));
    }
    parts.extend(module.start.iter().map(|g| Part {
        name: "start".into(),
        when: None,
        graph: g.clone(),
        loss: false,
        t: "t".into(),
        values: Vec::new(),
    }));
    if !parts.is_empty() {
        let all = std::iter::once(&mut step).chain(parts.iter_mut().map(|p| &mut p.graph));
        unite(all.collect());
    }
    Ok((step, parts))
}

/// How the gradients of `p`, a further `step` block of `train`, reach its
/// optimizer.
pub(crate) fn options_of(train: &Train, p: &frugl_front::Part) -> StepOptions {
    StepOptions {
        kept: p.kept.clone(),
        clip_grad_norm: p.clip_grad_norm,
        clips: p.clips.clone(),
        grad_norm: p.grad_norm.clone(),
        ..step_options(train)
    }
}

/// Gives each of `graphs` the states of all of them, in the same order: those
/// of the first one come first. A state belongs to a param only in the graph
/// whose optimizer keeps it, as the others may not have that param: each
/// graph splits the params that it can.
fn unite(mut graphs: Vec<&mut Graph>) {
    let mut all: Vec<StateInfo> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    for s in graphs.iter().flat_map(|g| &g.states) {
        at.entry(s.name.clone()).or_insert_with(|| {
            all.push(StateInfo {
                param: None,
                ..s.clone()
            });
            all.len() - 1
        });
    }
    for g in &mut graphs {
        let mut states = all.clone();
        let old = std::mem::take(&mut g.states);
        let to: Vec<u32> = old.iter().map(|s| at[&s.name] as u32).collect();
        for (s, &i) in old.iter().zip(&to) {
            states[i as usize].param = s.param;
        }
        g.states = states;
        for n in &mut g.nodes {
            if let Op::State(s) = &mut n.op {
                *s = to[*s as usize];
            }
        }
        for u in &mut g.updates {
            if let Persistent::State(s) = &mut u.target {
                *s = to[*s as usize];
            }
        }
    }
}

/// `g` with the outputs for which `keep` is true and no updates, and without
/// the nodes that only the others need.
pub(crate) fn outputs_of(g: &Graph, keep: impl Fn(&str) -> bool) -> Graph {
    let mut out = g.declarations();
    let outs = || g.outputs.iter().filter(|o| keep(&o.name));
    let needed = crate::kv::needed(g, outs().map(|o| o.node));
    let mut map = vec![NodeId(0); g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate().filter(|(i, _)| needed[*i]) {
        let mut n = n.clone();
        n.args.iter_mut().for_each(|a| *a = map[a.index()]);
        map[i] = NodeId(out.nodes.len() as u32);
        out.nodes.push(n);
    }
    for o in outs() {
        out.add_output(&o.name, map[o.node.index()]);
    }
    out
}

/// `e` without what int8 would give, which a step of several graphs does not
/// store its optimizer state in.
pub(crate) fn without_int8(mut e: FitError) -> FitError {
    if let FitError::TooBig { more, .. } = &mut e {
        more.retain(|(allow, _)| allow.optimizer.is_none());
    }
    e
}

/// Whether the state `name` is one that a `state NAME: TYPE` line declares.
/// Whether `s` only carries a value between the graphs of one step, which writes
/// it before it reads it.
pub(crate) fn is_carried(s: &StateInfo) -> bool {
    s.param.is_none() && s.name.contains(KEEP)
}

/// Whether a checkpoint leaves `s` out, as no step reads what the one before it
/// left there.
pub(crate) fn unsaved(s: &StateInfo) -> bool {
    frugl_autodiff::is_sum(s) || is_carried(s)
}

pub(crate) fn is_own(name: &str) -> bool {
    !name.contains('.')
}

/// The training graph of `module` that `part` names, or the first one, with the
/// weights stored as `weights`.
pub fn graph(module: &Module, weights: Weights, part: Option<&str>) -> Result<Graph, String> {
    let (step, parts) = graphs(module, weights)?;
    let Some(name) = part else { return Ok(step) };
    let mut names = Vec::new();
    for p in parts {
        if p.name == name {
            return Ok(p.graph);
        }
        names.push(format!("`{}`", p.name));
    }
    Err(match &names[..] {
        [] => format!("the program has one graph, so leave out `--part {name}`"),
        all => format!(
            "no part `{name}`, the others of the step are {}",
            all.join(", ")
        ),
    })
}

/// The name in the log of each output of `g` that the log prints, by its
/// place: what a `log` clause names and, for a further step, its loss.
pub(crate) fn logged(g: &Graph, step: Option<&str>) -> Vec<(usize, String)> {
    let name = |o: &str| match (o, step) {
        ("loss", Some(step)) => Some(step.to_string()),
        (o, _) => o.strip_prefix(LOG).map(String::from),
    };
    (g.outputs.iter().enumerate())
        .filter_map(|(i, o)| Some((i, name(&o.name)?)))
        .collect()
}

/// The values that the log prints beside the loss, by name. Those of a step of
/// several batches are their means.
#[derive(Default)]
pub(crate) struct Named(Vec<(String, f64, u32)>);

impl Named {
    pub fn add(&mut self, name: String, v: f64) {
        match self.0.iter_mut().find(|x| x.0 == name) {
            // Each batch adds to the gradient, so that of the last one is whole.
            Some(x) if name == GRAD_NORM => x.1 = v,
            Some(x) => (x.1, x.2) = (x.1 + v, x.2 + 1),
            None => self.0.push((name, v, 1)),
        }
    }

    pub fn take(&mut self) -> Vec<(String, f64)> {
        let all = std::mem::take(&mut self.0).into_iter();
        all.map(|(name, sum, n)| (name, sum / f64::from(n)))
            .collect()
    }
}

impl Trainer {
    /// Whether training step `k` computes the loss of the first `step` block. In
    /// the others the log has its last loss.
    pub fn has_loss(&self, k: u64) -> bool {
        k > 0 && self.when.runs(k)
    }

    /// The states that a `state NAME: TYPE` line declares. Those of an optimizer
    /// and of a copy of the model have a dot in their names.
    pub(crate) fn own_states(&self) -> impl Iterator<Item = &StateInfo> {
        self.step.states.iter().filter(|s| is_own(&s.name))
    }

    /// Calls `f` with the graph of `p` and the values of `env` with what it reads
    /// in step `k` of a run with `seed`, on `batch`.
    pub(crate) fn on_part<F: Float, R>(
        &self,
        p: &Part,
        env: &mut Env<F>,
        (k, seed): (u64, u64),
        batch: Option<&Inputs>,
        f: impl FnOnce(&Graph, &mut Env<F>) -> Result<R, String>,
    ) -> Result<R, String> {
        let (g, whole) = (&p.graph, env.params.len());
        // Each graph has its own slices of the params, without values.
        let mut own = Env {
            params: std::mem::take(&mut env.params),
            states: std::mem::take(&mut env.states),
            inputs: vec![None; g.inputs.len()],
            scalars: vec![None; g.scalars.len()],
        };
        own.params.resize(g.params.len(), None);
        let ran = || {
            for (name, v) in p.scalars(k, seed) {
                set_scalar(g, &mut own, name, v)?;
            }
            if let (true, Some(batch)) = (!g.inputs.is_empty(), batch) {
                self.set_inputs(g, &mut own, batch)?;
            }
            f(g, &mut own)
        };
        let out = ran();
        own.params.resize(whole, None);
        (env.params, env.states) = (own.params, own.states);
        out
    }

    /// `loss`, or the loss of a further `step` block that is NaN or infinite.
    pub(crate) fn worst(&self, loss: f64, named: &[(String, f64)]) -> f64 {
        let block = |n: &&(String, f64)| {
            !n.1.is_finite() && self.parts.iter().any(|p| p.loss && p.name == n.0)
        };
        named.iter().find(block).map_or(loss, |n| n.1)
    }

    /// Whether state `i` of the step is a value of a copy of the model, which a
    /// `state NAME = model` line declares.
    pub(crate) fn is_copy(&self, i: u32) -> bool {
        let starts = self.parts.iter().filter(|p| p.when.is_none());
        let mut updates = starts.flat_map(|p| &p.graph.updates);
        updates.any(|u| u.target == Persistent::State(i))
    }

    /// Whether the state `name` changes by its `update` line and no optimizer
    /// keeps it.
    pub fn has_update(&self, name: &str) -> bool {
        let at = self.step.states.iter().position(|s| s.name == name);
        is_own(name) || at.is_some_and(|i| self.is_copy(i as u32))
    }

    /// The values in `states` of the copies that the file of the names `from`
    /// holds.
    pub(crate) fn copies_in<F: Clone>(&self, states: &[F], from: &[String]) -> Vec<(usize, F)> {
        let held = |i: &usize| from.contains(&self.step.states[*i].name) && self.is_copy(*i as u32);
        let at = (0..self.step.states.len()).filter(held);
        at.map(|i| (i, states[i].clone())).collect()
    }

    /// The states of the `train` block that the logits read.
    pub(crate) fn logit_states(&self) -> Vec<&StateInfo> {
        let g = outputs_of(&self.fwd, |o| o == LOGITS);
        let read = |i: usize| g.nodes.iter().any(|n| n.op == Op::State(i as u32));
        (self.fwd.states.iter().enumerate())
            .filter_map(|(i, s)| read(i).then_some(s))
            .collect()
    }

    /// Fails if the logits read a state that `params` do not come with. Without
    /// any params, as before training, each state has its start value.
    pub fn check_states(&self, params: &Params) -> Result<(), String> {
        let missing =
            |s: &&&StateInfo| !params.has_state(&s.name) && !(params.is_empty() && is_own(&s.name));
        match self.logit_states().iter().find(missing) {
            None => Ok(()),
            Some(s) => Err(format!(
                "the weights come without the state `{}`, which the model reads to write text: \
                 load a checkpoint of a run, such as the one that `--save run.ck` writes",
                s.name
            )),
        }
    }

    /// The further graphs of the training step, in the order in which they
    /// run, and then what a new run does before its first step.
    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// Plans every further graph of the step within `budget` bytes, if given,
    /// for `target`. It comes before the plan of the step, which counts the
    /// memory of them.
    pub fn fit_parts(
        &mut self,
        budget: Option<u64>,
        target: crate::Target,
    ) -> Result<(), FitError> {
        let mut parts = std::mem::take(&mut self.parts);
        // Only the first step rounds its values to f16.
        let f32_values = std::mem::replace(&mut self.f32_values, true);
        let made = frugl_plan::each(&parts, |p| self.plan_for(&p.graph, budget, target));
        let mut failed = Vec::new();
        for (p, made) in parts.iter_mut().zip(made) {
            match made {
                Ok(fit) => p.graph = fit.graph,
                Err(e) => failed.push(e),
            }
        }
        (self.parts, self.f32_values) = (parts, f32_values);
        if failed.is_empty() {
            return Ok(());
        }
        // The largest graph tells the budget that all of them need.
        failed.extend(self.plan_for(&self.step, budget, target).err());
        let needs = |e: &FitError| match e {
            FitError::TooBig { best, .. } => best.total_bytes(),
            _ => u64::MAX,
        };
        let largest = failed.into_iter().max_by_key(needs).expect("one failed");
        Err(without_int8(largest))
    }
}
