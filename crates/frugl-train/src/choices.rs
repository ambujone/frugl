//! Several plans of one step, so that a person can choose between them.

use super::*;
use frugl_plan::{Fit, FitError};
use frugl_sched::KernelProgram;

impl Trainer {
    /// The plan that [`Trainer::fit_for`] makes for `step`, the training step
    /// as it was before any fit, without training it so.
    pub fn plan_for(
        &self,
        step: &Graph,
        budget: Option<u64>,
        target: Target,
    ) -> Result<Fit, FitError> {
        let fit = self.plans(step, target)?.fit(budget, self.host_memory);
        match self.parts.is_empty() {
            true => fit,
            false => fit.map_err(parts::without_int8),
        }
    }

    /// Plans `step` for one budget after another. Each plan is that of
    /// [`Trainer::plan_for`]. What one of them found out makes the next faster.
    pub fn plans<'a>(&'a self, step: &'a Graph, target: Target) -> Result<Plans<'a>, FitError> {
        let step = self.halved(Cow::Borrowed(step), target, self.shape[1]);
        let error = |e: SchedError| FitError::Schedule(e.0);
        let outside = Arc::new(self.outside(target).map_err(error)?);
        // Steps for short rows run in the memory of this step. With only that
        // of a piece outside the arena, they would run in pieces too, which
        // is slower. So a step that may get them leaves room for whole
        // logits if it fits so with every weight on the GPU, as a copy of
        // weights in each step is slower than pieces.
        let short = target.cuda() && self.fwd.inputs.iter().any(|i| i.name == MASK);
        let whole = || match short {
            true => Ok(outside(&schedule_for(&step, target).map_err(error)?)),
            false => Ok(0),
        };
        let plan = || {
            let outside = outside.clone();
            let mut planner = Planner::new(step.clone(), target)
                .counting(move |p: &KernelProgram| outside(p))
                .spare(self.spare)
                .disk(self.disk);
            let fit = planner.fit(None, self.allow)?;
            Ok((planner, fit))
        };
        // Each takes about as long as the other.
        let mut both = frugl_plan::each(&[true, false], |&first| match first {
            true => plan().map(|made| (Some(made), 0)),
            false => whole().map(|whole| (None, whole)),
        });
        let whole = both.pop().expect("one of each")?.1;
        let made = both.pop().expect("one of each")?.0;
        let (mut planner, mut fit) = made.expect("the first makes a plan");
        planner.leave_with(whole, &mut fit);
        Ok(Plans {
            t: self,
            target,
            planner,
            fit,
            beside: None,
            short,
            whole,
        })
    }
}

/// See [`Trainer::plans`].
pub struct Plans<'a> {
    t: &'a Trainer,
    target: Target,
    planner: Planner<'a>,
    /// The plan without a budget.
    fit: Fit,
    beside: Option<(u64, u64)>,
    /// Whether the run may get steps for short rows.
    short: bool,
    /// What whole logits take outside the arena, if it may.
    whole: u64,
}

impl Plans<'_> {
    /// The step within `budget` bytes, if given, and with at most `memory`
    /// bytes of host memory in use, if given.
    ///
    /// On several devices only a part of the step runs for each batch. Its
    /// kernels are fused and laid out anew, so it can take a little more than
    /// the step, and the budget holds for it too.
    pub fn fit(&mut self, budget: Option<u64>, memory: Option<u64>) -> Result<Fit, FitError> {
        self.planner.host_memory(memory);
        let most = budget.unwrap_or(u64::MAX);
        let mut room = budget;
        loop {
            let (fit, more) = match self.step(room) {
                Err(FitError::TooBig { best, more, .. }) => (*best, Some(more)),
                fit => (fit?, None),
            };
            let own = fit.total_bytes();
            match (self.within(fit, most), more) {
                (Err(FitError::TooBig { budget, best, .. }), Some(more)) => {
                    let within = |fit| self.within(fit, most);
                    let more = more.into_iter().map(|(a, fit)| (a, fit.and_then(within)));
                    let more = more.collect();
                    return Err(FitError::TooBig { budget, best, more });
                }
                (Err(FitError::TooBig { best, .. }), None) => {
                    room = Some(own.saturating_sub(best.total_bytes() - most));
                }
                (fit, _) => return fit,
            }
        }
    }

    /// The bytes of the smallest plan without a last resort, with every weight
    /// on the GPU and with all of them in host memory if any may wait there.
    pub fn smallest_bytes(&mut self) -> Result<(u64, Option<u64>), FitError> {
        let (others, wide) = self.beside()?;
        self.planner.beside(others, others);
        self.planner.leave(wide);
        self.planner.smallest_bytes(self.t.allow)
    }

    /// A plan that takes nearly the least memory with every weight on the GPU,
    /// found without a search.
    pub fn leanest(&mut self) -> Result<Fit, FitError> {
        let (others, wide) = self.beside()?;
        self.planner.beside(others, others);
        self.planner.leave(wide);
        self.planner.leanest()
    }

    /// `fit` with what runs for a batch counted, if that is in `most` bytes.
    fn within(&self, mut fit: Fit, most: u64) -> Result<Fit, FitError> {
        // The plan was chosen with the other models of a run whose frozen
        // weights all wait in host memory. They take less if some do not.
        if fit.hosted.is_some() && fit.others > fit.plan.layout.transient_bytes {
            fit.others = self.least_beside(&fit)?.0;
        }
        if let Some((p, plan)) = self.t.batch_of(&fit).map_err(FitError::Schedule)? {
            let outside = self.t.outside(self.target);
            let outside = outside.map_err(|e| FitError::Schedule(e.0))?;
            fit.others = fit.others.max(plan.layout.transient_bytes);
            fit.outside = fit.outside.max(outside(&p));
        }
        match fit.total_bytes() <= most {
            true => Ok(fit),
            false => Err(FitError::TooBig {
                budget: most,
                best: Box::new(fit),
                more: Vec::new(),
            }),
        }
    }

    /// What the other models of the run take at the least beside every plan of
    /// the step, see [`Trainer::least_beside`].
    fn beside(&mut self) -> Result<(u64, u64), FitError> {
        match self.beside {
            Some(known) => Ok(known),
            None => Ok(*self.beside.insert(self.least_beside(&self.fit)?)),
        }
    }

    fn least_beside(&self, fit: &Fit) -> Result<(u64, u64), FitError> {
        self.t.least_beside(fit).map_err(FitError::Schedule)
    }

    /// The plan of the step alone, beside the other models of the run.
    fn step(&mut self, budget: Option<u64>) -> Result<Fit, FitError> {
        let Some(b) = budget else {
            return Ok(self.fit.clone());
        };
        // The budget is for the whole run. No plan of the step makes its
        // other models smaller, so each plan counts them.
        let (others, wide) = self.beside()?;
        self.fit.others = others;
        self.fit.outside = self.fit.outside.max(wide);
        if self.fit.total_bytes() <= b {
            return Ok(self.fit.clone());
        }
        let allow = self.t.allow;
        let planner = &mut self.planner;
        planner.beside(others, others);
        if self.short {
            planner.leave(self.whole.max(wide));
            if let Ok(Some(fit)) = planner.first(budget, allow) {
                return Ok(fit);
            }
        }
        planner.leave(wide);
        if let Some(fit) = planner.first(budget, allow)? {
            return Ok(fit);
        }
        // Weights wait in host memory only if no other plan fits.
        if let Some(fit) = self.fit.all_waiting()? {
            let waiting = self.t.least_beside(&fit);
            let waiting = waiting.map_err(FitError::Schedule)?.0;
            planner.beside(others, waiting);
        }
        let fit = planner.fit(budget, allow)?;
        if fit.hosted.is_none() {
            return Ok(fit);
        }
        // Writing text may need more than a step with weights in host memory.
        // More of them wait if that makes room for it. One or two tries do in
        // most cases. Text is no reason for a plan of last resort.
        let mut more = fit.clone();
        for _ in 0..40 {
            let run = self.t.plan_run(&more, None, true);
            let run = run.map_err(FitError::Schedule)?;
            let over = run.total_bytes().saturating_sub(b);
            if over == 0 {
                return Ok(more);
            }
            let room = more.total_bytes().saturating_sub(over);
            match planner.fit_as_allowed(Some(room), allow) {
                Ok(next) if !next.last_resort() || fit.last_resort() => {
                    more = next;
                }
                _ => break,
            }
        }
        Ok(fit)
    }
}
