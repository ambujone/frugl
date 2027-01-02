//! Fitting a model in memory: `frugl fit`, and the context and the
//! prefill chunk that `frugl serve` picks so that a model fits.

use crate::hub;
use crate::options::count;
use frugl_front::Module;
use frugl_ir::{DType, Graph, ParamSource};
use frugl_plan::{Allow, Fit, FitError, fmt_bytes};
use frugl_sched::Target;
use frugl_train::{
    Device, Lora, NewOptions, Replies, RunPlan, SamplePlan, Trainer, Tune, Weights,
    plan_sampling_by, prefill_chunk,
};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

pub mod biggest;

/// The tokens that `frugl fit` plans for without `--context`, as `frugl
/// chat` and the web page do.
const CONTEXT: usize = 1024;

/// The rank of the LoRA that `frugl fit --task lora` plans, on every
/// linear layer that the model lets LoRA adapt, as `frugl new --lora 16`
/// adds it.
const LORA_RANK: usize = 16;

/// The replies that GRPO draws for each prompt, the rows of its training
/// step, which `frugl fit --task grpo` plans without `--batch`.
const GROUP: usize = 8;

/// The prompts of each GRPO update. Their groups of replies are the most
/// rows that `frugl fit --task grpo` samples at once.
const PROMPTS: usize = 4;

/// What `frugl fit` plans.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Task {
    /// A training step that updates every weight: a full fine-tune, or
    /// training from scratch, which plans the same.
    Full(&'static str),
    Lora,
    /// A rank-16 LoRA step on groups of replies, with the models that
    /// sample them in its arena.
    Grpo,
    Infer,
}

/// `total` bytes and how many of them are over the budget `b`.
fn over(total: u64, b: u64) -> String {
    let (all, more) = (fmt_bytes(total), fmt_bytes(total - b));
    format!("{all}, still over by {more}")
}

/// `frugl fit MODEL`: whether a fine-tune, a training step or generating
/// text with a Hugging Face model fits in `--budget`, or without it in the
/// memory that `frugl serve` takes, and what would make it fit. MODEL is
/// an id, whose config.json alone downloads, a model's directory or its
/// config.json. Fails with the verdict if the model does not fit.
pub fn command(path: &str, args: &[String]) -> Result<(), String> {
    let mut task = Task::Full("a full fine-tune");
    let (mut budget, mut batch, mut context, mut weights) = (None, None, None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--budget" => budget = Some(crate::options::parse_budget(a, rest.next())?),
            "--task" => {
                task = match rest.next().map(String::as_str) {
                    Some("finetune") => Task::Full("a full fine-tune"),
                    Some("train") => Task::Full("training every weight"),
                    Some("lora") => Task::Lora,
                    Some("grpo") => Task::Grpo,
                    Some("infer") => Task::Infer,
                    _ => {
                        return Err("--task needs finetune, lora, grpo, train or infer. \
                         QLoRA is --task lora --weights q4"
                            .into());
                    }
                }
            }
            "--batch" => batch = Some(count(a, rest.next())?),
            "--context" => context = Some(count(a, rest.next())?),
            "--weights" => weights = Some(crate::options::parse_weights(rest.next())?),
            _ => return Err(crate::help::unknown_option("fit", a)),
        }
    }
    let budget = match budget {
        Some(b) => Budget::given(b),
        None => match crate::serve::serve_budget(Device::Cpu) {
            b if b.limit.is_some() => b,
            _ => {
                return Err("frugl cannot tell how much memory this computer has. \
                            Pass --budget SIZE, such as --budget 16GB"
                    .into());
            }
        },
    };
    let limit = budget.limit;
    let planner = Planner::find(path)?;
    let t = context.unwrap_or(CONTEXT);
    // As `frugl new` stores them.
    let own = Weights::of(&planner.program(1, t, Some(planner.lora()), Tune::Text)?);
    if task == Task::Infer {
        if batch.is_some() {
            return Err("--batch is for training, generating text reads one sequence".into());
        }
        let plan = |w: Weights, t: usize, chunk: usize| {
            plan_sampling_by(
                &planner.program(1, t, None, Tune::Text)?.untrained(),
                Target::Cpu,
                w,
                chunk,
                DType::F32,
            )
            .map_err(|e| format!("{path}: {e}"))
        };
        let what = format!("{path}: generating text with {t} tokens of context");
        return infer(&what, &budget, t, weights.unwrap_or(own), plan);
    }
    let lora = matches!(task, Task::Lora | Task::Grpo);
    let user = Step {
        lora,
        weights: weights.unwrap_or(own),
        batch: batch.unwrap_or(if task == Task::Grpo { GROUP } else { 1 }),
        context: t,
        grpo: task == Task::Grpo,
        // The step sums the gradients of the groups of its prompts.
        accumulate: if task == Task::Grpo {
            PROMPTS as u64
        } else {
            1
        },
    };
    let plan = |s: Step| planner.plan(s, limit);
    let what = match task {
        Task::Full(what) => what.to_string(),
        Task::Grpo => format!("a rank-{LORA_RANK} LoRA GRPO step"),
        _ => format!("a rank-{LORA_RANK} LoRA fine-tune"),
    };
    let what = format!("{path}: {what} at batch {} x {t} tokens", user.batch);
    let e = match plan(user)? {
        Ok(fit) => {
            let run = match user.grpo {
                true => {
                    let t = planner.trainer(user)?;
                    Some(crate::plan::fit_run(&what, limit, &t, &fit, false)?)
                }
                false => None,
            };
            let total = (run.as_ref()).map_or(fit.total_bytes(), |run| run.plan.total_bytes());
            println!("{what} {}", budget.fits(total));
            if let Some(d) = fit.describe() {
                println!("  {}", d.replace('\n', "\n  "));
            }
            if let Some(run) = run {
                let inside = match run.plan.rows_bytes <= run.plan.step_bytes {
                    true => ", inside the step's working memory",
                    false => "",
                };
                let bytes = fmt_bytes(run.plan.rows_bytes);
                let (samples, their) = match run.rows.map_or(1, Replies::rows) {
                    1 => ("one reply after another".into(), "its cache"),
                    n => (format!("{n} rows at once"), "their caches"),
                };
                println!("  samples {samples}: {bytes} for {their} and working memory{inside}");
                if let Some(note) = run.note {
                    println!("  {note}");
                }
            }
            return Ok(());
        }
        Err(e) => e,
    };
    let FitError::TooBig {
        budget: b,
        best,
        more,
        ..
    } = &e
    else {
        unreachable!("plan gives the other errors as text");
    };
    let total = best.total_bytes();
    let mut s = format!(
        "{what} does not fit in {}: the smallest plan is {}, over by {}",
        budget.text(*b),
        fmt_bytes(total),
        fmt_bytes(total - b)
    );
    for line in e.allow_lines() {
        s += &format!("\n  {line}");
    }
    let mut fitted = more.iter().any(|m| m.1.is_ok());
    // The cheapest step suggested, which a smaller batch or a shorter
    // context then starts from, and its plans if it is not the user's.
    let mut base = user;
    let mut tried = None;
    // LoRA trains far fewer weights, so it is what to try when no allow
    // line is enough.
    if !user.lora && !fitted {
        base.lora = true;
        let r = plan(base)?;
        let all = plans(r.as_ref());
        // The first allow line that fits, or the smallest plan.
        let line = match all.iter().find(|p| p.1.total_bytes() <= *b) {
            Some((a, fit)) => {
                fitted = true;
                let total = fmt_bytes(fit.total_bytes());
                format!("{} it fits: {total}", base.with(&user, *a))
            }
            None => {
                let (a, fit) = all.iter().min_by_key(|p| p.1.total_bytes()).unwrap();
                let least = over(fit.total_bytes(), *b);
                format!("{} the smallest plan is {least}", base.with(&user, *a))
            }
        };
        s += &format!("\n  {line}");
        tried = Some(r);
    }
    // QLoRA: LoRA with the frozen weights in q8 or q4, which plans the
    // same step with smaller weights. Those of a ternary model stay ternary.
    if task == Task::Lora && !user.weights.dtype().is_quantized() {
        let smaller = match own {
            Weights::Ternary => &[own][..],
            _ => &[Weights::Q8, Weights::Q4],
        };
        for &w in smaller {
            base.weights = w;
            // Only an `allow` line with the smaller weights is of use.
            let r = match w {
                Weights::Q8 => {
                    let (g, allow) = planner.graph(base)?;
                    planner.fit_as_allowed(&g, limit, allow)?
                }
                _ => plan(base)?,
            };
            let total = plans(r.as_ref())[0].1.total_bytes();
            let fits = total <= *b;
            let line = match fits {
                true => format!("it fits: {}", fmt_bytes(total)),
                false => format!("the smallest plan is {}", over(total, *b)),
            };
            s += &format!("\n  {} {line}", base.with(&user, None));
            fitted |= fits;
            tried = Some(r);
            if fits {
                break;
            }
        }
    }
    if fitted {
        return Err(s);
    }
    let tried = tried.as_ref().map(|r| r.as_ref());
    // q4 weights and an allow line may fit where neither does alone.
    if let Some((a, fit)) = tried
        .into_iter()
        .flat_map(plans)
        .find(|p| p.1.total_bytes() <= *b)
    {
        let total = fmt_bytes(fit.total_bytes());
        s += &format!("\n  {} it fits: {total}", base.with(&user, a));
        return Err(s);
    }
    // Then a smaller batch with `accumulate`, which trains the same, or for
    // GRPO smaller groups of replies to as many prompts, and last a shorter
    // context, which changes what the model learns from. Each starts from the
    // user's step, then from the cheapest one, if its params and optimizer
    // state fit, as neither shrinks them.
    let held = |r: Result<&Fit, &FitError>| {
        let least = plans(r)
            .iter()
            .map(|p| p.1.plan.layout.persistent_bytes)
            .min();
        least.is_some_and(|h| h <= *b)
    };
    let mut starts = vec![];
    if held(Err(&e)) {
        starts.push(user);
    }
    if tried.is_some_and(held) {
        starts.push(base);
    }
    // ``with --batch 2 and `accumulate 4` it fits: 9.50 GiB`` for the
    // largest of `steps` that fits without a new allow line, or else the
    // first that fits with one. The plans grow along `steps`, so the
    // only search that fails is the one after it.
    let largest = |steps: Vec<Step>| -> Result<Option<String>, String> {
        let mut line = None;
        for step in steps {
            let r = plan(step)?;
            let plans = plans(r.as_ref());
            let Some((a, fit)) = plans.iter().find(|p| p.1.total_bytes() <= *b) else {
                break;
            };
            if a.is_some() && line.is_some() {
                break;
            }
            let total = fmt_bytes(fit.total_bytes());
            line = Some(format!("{} it fits: {total}", step.with(&user, *a)));
            if a.is_some() {
                break;
            }
        }
        Ok(line)
    };
    for from in &starts {
        // One reply has none to be better than, so a group of 1 learns nothing.
        let fewest = match task {
            Task::Grpo => 2,
            _ => 1,
        };
        let batches = (2..=from.batch / fewest)
            .rev()
            .filter(|n| from.batch % n == 0);
        let batches = batches.map(|n| Step {
            batch: from.batch / n,
            accumulate: match task {
                Task::Grpo => from.accumulate,
                _ => n as u64,
            },
            ..*from
        });
        if let Some(line) = largest(batches.collect())? {
            let groups = match task {
                Task::Grpo => ", training on smaller groups",
                _ => "",
            };
            s += &format!("\n  {line}{groups}");
            return Err(s);
        }
    }
    for from in &starts {
        let shorter = halves(t).into_iter().rev();
        let steps = shorter.map(|context| Step { context, ..*from });
        if let Some(line) = largest(steps.collect())? {
            s += &format!("\n  {line}, training on shorter rows");
            return Err(s);
        }
    }
    if task == Task::Lora {
        // `frugl new` keeps a ternary model as it is.
        let smaller = match own {
            Weights::Ternary => "",
            _ => " --weights q4",
        };
        s += &format!(
            "\n  This counts all weights in one memory. With an NVIDIA card some can wait in the \
             memory of the computer. This says how much each takes, on any computer:\n  \
             frugl new {} --lora {LORA_RANK} --chat{smaller} --batch {} --context {t} -o \
             big.frugl\n  frugl plan big.frugl --backend cuda --budget {}",
            crate::shell_arg(path),
            user.batch,
            crate::job::size(*b)
        );
    }
    Err(s)
}

/// The most replies, up to `most`, that a GRPO run draws at once in the arena
/// of its training step, with the plan of the run: the most that fit in
/// `limit`, or without one all of them. Those are the replies to fewer
/// prompts, or to one prompt a part that divides them, so that all rows of a
/// draw share their prompts. `plan` plans the run for a number of replies. If
/// even one reply does not fit, the plan with one.
pub fn rows(
    limit: Option<u64>,
    most: Replies,
    plan: impl Fn(Replies) -> Result<RunPlan, String>,
) -> Result<Result<(Replies, RunPlan), RunPlan>, String> {
    let fits = |p: &RunPlan| limit.is_none_or(|b| p.total_bytes() <= b);
    let all = plan(most)?;
    if fits(&all) {
        return Ok(Ok((most, all)));
    }
    // The draws in the order of their rows: parts of a group, then groups.
    let each = most.each;
    let parts: Vec<_> = (1..each).filter(|&n| each.is_multiple_of(n)).collect();
    let draw = |i: usize| match parts.get(i) {
        Some(&each) => Replies { prompts: 1, each },
        None => Replies {
            prompts: i - parts.len() + 1,
            each,
        },
    };
    let one = plan(draw(0))?;
    if !fits(&one) {
        return Ok(Err(one));
    }
    // The memory grows with the rows, so the draws that fit are the first.
    let (mut found, mut low) = ((draw(0), one), 0);
    let mut over = parts.len() + most.prompts - 1;
    while low + 1 < over {
        let mid = (low + over) / 2;
        let p = plan(draw(mid))?;
        match fits(&p) {
            true => (found, low) = ((draw(mid), p), mid),
            false => over = mid,
        }
    }
    Ok(Ok(found))
}

/// A Hugging Face model, whose config.json is all that planning reads.
struct Planner {
    /// The model as the user named it.
    name: String,
    file: PathBuf,
    config: Vec<u8>,
}

impl Planner {
    /// The model `name`: an id, whose config.json downloads if it has to,
    /// a directory or a config.json.
    fn find(name: &str) -> Result<Planner, String> {
        if name.ends_with(".frugl") && !Path::new(name).is_dir() {
            return Err(format!(
                "`frugl fit` takes a model and `{name}` is a program. This prints the memory \
                 that it needs:\n  frugl plan {}",
                crate::shell_arg(name)
            ));
        }
        let file = PathBuf::from(hub::config(name)?);
        let config = std::fs::read(&file).map_err(|e| crate::file_error(&file, &e))?;
        Ok(Planner {
            name: name.to_string(),
            file,
            config,
        })
    }

    /// The LoRA that `frugl new --lora 16` adds to the model.
    fn lora(&self) -> Lora {
        Lora::new(LORA_RANK, frugl_train::hf_lora_targets(&self.config))
    }

    /// The program that `frugl new` writes for the model.
    fn program(
        &self,
        batch: usize,
        context: usize,
        lora: Option<Lora>,
        tune: Tune,
    ) -> Result<Module, String> {
        let o = NewOptions {
            batch,
            context,
            file: "model.frugl".into(),
            sharded: false,
            lora,
            tune,
        };
        let src = frugl_train::hf_program(&self.config, &o)
            .map_err(|e| format!("{}: {e}", self.file.display()))?;
        frugl_front::compile(&src).map_err(|errs| {
            let errs = frugl_front::render_all(&errs, "model.frugl", &src);
            format!("the program for {} does not compile:\n{errs}", self.name)
        })
    }

    /// The plan of step `s` in `limit` bytes, or why it does not fit.
    fn plan(&self, s: Step, limit: Option<u64>) -> Result<Result<Fit, FitError>, String> {
        if s.grpo {
            // As `frugl plan` and `frugl train` plan it.
            let t = self.trainer(s)?;
            return self.checked(limit, || t.plan_for(&t.step, limit, Target::Cpu));
        }
        let (g, allow) = self.graph(s)?;
        self.checked(limit, || frugl_plan::fit(&g, limit, allow))
    }

    /// The program whose step is `s`.
    fn module(&self, s: Step) -> Result<Module, String> {
        let lora = s.lora.then(|| self.lora());
        let tune = if s.grpo { Tune::Grpo } else { Tune::Text };
        let mut m = self.program(s.batch, s.context, lora, tune)?;
        if let Some(train) = &mut m.train {
            train.accumulate = s.accumulate;
        }
        Ok(m)
    }

    /// The trainer of step `s`, which plans a run.
    fn trainer(&self, s: Step) -> Result<Trainer, String> {
        let m = self.module(s)?;
        Trainer::for_plan(&m, s.weights).map_err(|e| format!("{}: {e}", self.name))
    }

    /// The graph of step `s` and what its program allows.
    fn graph(&self, s: Step) -> Result<(Graph, Allow), String> {
        let m = self.module(s)?;
        let (g, train, _) = crate::program::training_step(&self.name, m, s.weights, None)?;
        Ok((g, Allow::of(&train.allow).0))
    }

    /// The plan of the step `g` in `limit` bytes, or that it does not fit,
    /// without what a new `allow` line would give.
    fn fit_as_allowed(
        &self,
        g: &Graph,
        limit: Option<u64>,
        allow: Allow,
    ) -> Result<Result<Fit, FitError>, String> {
        let mut planner = frugl_plan::Planner::new(Cow::Borrowed(g), Target::Cpu);
        self.checked(limit, || planner.fit_as_allowed(limit, allow))
    }

    /// What `plan` gives, with any error but that no plan fits as text.
    fn checked(
        &self,
        limit: Option<u64>,
        plan: impl FnOnce() -> Result<Fit, FitError>,
    ) -> Result<Result<Fit, FitError>, String> {
        match crate::plan::noting_slow_plan(limit, plan) {
            r @ (Ok(_) | Err(FitError::TooBig { .. })) => Ok(r),
            Err(e) => Err(format!("{}: {e}", self.name)),
        }
    }
}

/// Whether a LoRA of a model can train in the memory there is.
pub enum Room {
    /// It trains in `bytes` with its frozen weights stored as `weights`.
    Fits { weights: Weights, bytes: u64 },
    /// Every plan is too large. The smallest takes at least `least` bytes.
    TooBig { least: u64 },
}

/// The room for the LoRA of `model` that `frugl fit --task lora` plans in
/// `limit` bytes, with the first of `weights` that fits. The
/// search for the smallest plan of a large model takes seconds, so it is
/// left out where the weights alone are larger than `limit`.
pub fn lora_room(model: &str, limit: Option<u64>, weights: &[Weights]) -> Result<Room, String> {
    let planner = Planner::find(model)?;
    let mut least = u64::MAX;
    for &weights in weights {
        let step = Step {
            lora: true,
            weights,
            batch: 1,
            context: CONTEXT,
            accumulate: 1,
            grpo: false,
        };
        let (g, allow) = planner.graph(step)?;
        let params = stored(&g);
        if limit.is_some_and(|l| params > l) {
            least = least.min(params);
            continue;
        }
        match planner.fit_as_allowed(&g, limit, allow)? {
            Ok(fit) => {
                let bytes = fit.total_bytes();
                return Ok(Room::Fits { weights, bytes });
            }
            Err(FitError::TooBig { best, .. }) => least = least.min(best.total_bytes()),
            Err(_) => unreachable!("plan gives the other errors as text"),
        }
    }
    Ok(Room::TooBig { least })
}

/// The bytes of the params of `g`. Those of each layer are views of one
/// param with all layers. `u64::MAX` if they do not fit in 64 bits.
fn stored(g: &Graph) -> u64 {
    let roots = (g.params.iter()).filter(|p| matches!(p.source, ParamSource::Init(_)));
    roots.fold(0, |sum: u64, p| sum.saturating_add(p.ty.bytes()))
}

/// A training step that `frugl fit` plans.
#[derive(Clone, Copy)]
struct Step {
    lora: bool,
    weights: Weights,
    batch: usize,
    context: usize,
    /// Whether the program is that of `frugl new --grpo`.
    grpo: bool,
    /// The batches that each optimizer step reads, as `accumulate N;`
    /// sets it.
    accumulate: u64,
}

impl Step {
    /// What to change from the step of `user` to this one with `allow`,
    /// such as ``with --batch 2 and `accumulate 4` ``: flags of `frugl
    /// fit` and `frugl new`, and lines of the train block.
    fn with(&self, user: &Step, allow: Option<Allow>) -> String {
        let mut items = Vec::new();
        if self.context != user.context {
            items.push(format!("--context {}", self.context));
        }
        if self.batch != user.batch {
            items.push(format!("--batch {}", self.batch));
        }
        if self.accumulate != user.accumulate {
            items.push(format!("`accumulate {}`", self.accumulate));
        }
        if self.lora != user.lora {
            items.push("--task lora".into());
        }
        if self.weights != user.weights {
            items.push(format!("--weights {}", self.weights.dtype()));
        }
        items.extend(allow.map(|a| format!("`{}`", a.line())));
        let last = items.pop().unwrap_or_default();
        match items.is_empty() {
            true => format!("with {last}"),
            false => format!("with {} and {last}", items.join(", ")),
        }
    }
}

/// Each plan of `r`, with the `allow` line it needs: the plan without a
/// new line, then what each line that the program does not have gives.
fn plans<'a>(r: Result<&'a Fit, &'a FitError>) -> Vec<(Option<Allow>, &'a Fit)> {
    let (best, more) = match r {
        Ok(fit) => return vec![(None, fit)],
        Err(FitError::TooBig { best, more, .. }) => (best, more),
        Err(_) => return Vec::new(),
    };
    let more = more.iter().filter_map(|(a, r)| match r {
        Ok(fit) => Some((Some(*a), fit)),
        Err(FitError::TooBig { best, .. }) => Some((Some(*a), &**best)),
        Err(_) => None,
    });
    [(None, &**best)].into_iter().chain(more).collect()
}

/// The most memory that `frugl serve` leaves free on a CUDA GPU.
const CUDA_SPARE: u64 = 2 << 30;

/// The memory that `frugl fit` and `frugl serve` fit a model in, if any,
/// and where that number comes from when frugl picked it.
pub struct Budget {
    pub limit: Option<u64>,
    pub whence: String,
    /// The largest plan that a budget can make room for, or 0 if the
    /// user set one already.
    pub most: u64,
    /// Whether it is for the model alone, without what `frugl serve` takes
    /// besides it.
    pub alone: bool,
}

impl Budget {
    /// The budget that the user set.
    pub fn given(limit: Option<u64>) -> Budget {
        Budget {
            limit,
            whence: String::new(),
            most: 0,
            alone: false,
        }
    }

    /// All the memory that there is, for a command that takes no budget.
    pub fn whole(self) -> Budget {
        Budget {
            limit: self.limit.map(|_| self.most),
            whence: ", all the memory there is".into(),
            most: 0,
            alone: self.alone,
        }
    }

    /// The memory for a model on a CUDA GPU with `free` bytes free: all
    /// but a tenth, or all but [`CUDA_SPARE`] if that is less. The rest is
    /// for cuBLAS, the code of the kernels and the slices of weights that a
    /// GEMM widens, which do not grow with the weights. GPUs peaked 0.13
    /// to 0.45 GiB above the plan, from Qwen3-0.6B on a T4 to Llama 3.3
    /// 70B on an L40S, and part of that is the CUDA context, which `free`
    /// leaves out.
    pub fn cuda(free: u64) -> Budget {
        let text = fmt_bytes(free);
        let (limit, part) = match free / 10 > CUDA_SPARE {
            true => {
                let part = format!("all but {}", fmt_bytes(CUDA_SPARE));
                (free - CUDA_SPARE, part)
            }
            false => (free / 10 * 9, "9/10".into()),
        };
        Budget {
            limit: Some(limit),
            whence: format!(" ({part} of the {text} free on the GPU)"),
            most: free,
            alone: false,
        }
    }

    /// `b` bytes, with where they come from.
    pub fn text(&self, b: u64) -> String {
        format!("{}{}", fmt_bytes(b), self.whence)
    }

    /// What a plan of `total` bytes that fits says about the budget.
    fn fits(&self, total: u64) -> String {
        match self.limit {
            Some(b) => format!(
                "fits in {}: planned {}, {} to spare",
                self.text(b),
                fmt_bytes(total),
                fmt_bytes(b - total)
            ),
            None => format!("plans {}", fmt_bytes(total)),
        }
    }
}

/// Says whether generating text with `t` tokens of context and the
/// weights stored as `weights` fits in `budget`, as `frugl serve` decides
/// it, with the summary of the plan. If not, it fails with what smaller
/// weights or contexts would give. `plan` plans weights, a context and a
/// prefill chunk. `what` names the model and the task.
fn infer(
    what: &str,
    budget: &Budget,
    t: usize,
    weights: Weights,
    plan: impl Fn(Weights, usize, usize) -> Result<SamplePlan, String>,
) -> Result<(), String> {
    let limit = budget.limit;
    let plan = &plan;
    let bytes = |w, t, chunk| Ok(plan(w, t, chunk)?.chat_bytes());
    let fitted = pick(&[t], limit, |t, chunk| bytes(weights, t, chunk))?;
    let (_, chunk) = fitted.unwrap_or((t, SHORTEST));
    let p = plan(weights, t, chunk)?;
    let (summary, total) = (p.summary(), p.chat_bytes());
    let Some(b) = limit else {
        println!("{what}: {summary}");
        return Ok(());
    };
    if fitted.is_some() {
        println!(
            "{what} fits in {}: {summary}, {} to spare",
            budget.text(b),
            fmt_bytes(b - total)
        );
        return Ok(());
    }
    let s = format!(
        "{what} does not fit in {}: {summary}, over by {}",
        budget.text(b),
        fmt_bytes(total - b)
    );
    Err(s + &smaller(b, t, &halves(t), weights, bytes)?)
}

/// Half of a context of `t` tokens, a quarter and so on, down to
/// [`SHORTEST`].
pub fn halves(t: usize) -> Vec<usize> {
    (1..)
        .map(|k| t >> k)
        .take_while(|&c| c >= SHORTEST)
        .collect()
}

/// What makes generating text fit in `b` bytes when it does not with `t`
/// tokens of context and the weights stored as `weights`, a line for each:
/// the first of `contexts` that fits, smaller weights, or both. `bytes`
/// plans weights, a context and a prefill chunk.
pub fn smaller(
    b: u64,
    t: usize,
    contexts: &[usize],
    weights: Weights,
    bytes: impl Fn(Weights, usize, usize) -> Result<u64, String>,
) -> Result<String, String> {
    let mut s = String::new();
    let find = |contexts: &[usize], w| pick(contexts, Some(b), |t, chunk| bytes(w, t, chunk));
    let alone = find(contexts, weights)?.map(|f| f.0);
    if let Some(c) = alone {
        s += &format!("\n  with --context {c} it fits");
    }
    // Smaller weights, until they fit, then the smallest with a context
    // longer than the one that fits alone.
    let order = [Weights::F32, Weights::Bf16, Weights::Q8, Weights::Q4];
    let mut least = weights;
    // f16 weights take as much as bf16.
    let from = match weights {
        Weights::F16 => Weights::Bf16,
        w => w,
    };
    for &w in order.iter().skip_while(|&&w| w != from).skip(1) {
        least = w;
        let line = match find(&[t], w)? {
            Some((_, chunk)) => format!("it fits: {}", fmt_bytes(bytes(w, t, chunk)?)),
            None => format!("it is {}", over(bytes(w, t, SHORTEST)?, b)),
        };
        s += &format!("\n  with --weights {} {line}", w.dtype());
        if line.starts_with("it fits") {
            return Ok(s);
        }
    }
    if let Some((c, _)) = find(contexts, least)?
        && alone.is_none_or(|a| c > a)
    {
        let w = least.dtype();
        s += &format!("\n  with --context {c} and --weights {w} it fits");
    }
    Ok(s)
}

/// The longest context that `frugl serve` picks by itself. Every token of
/// the context takes memory for its keys and values, used or not, and a
/// chunk of the prefill computes scores for all of them, so at twice the
/// context reading a prompt takes up to twice as long.
pub const LONGEST: usize = 8192;

/// The context that `frugl serve` picks, if it fits, when the config does
/// not say how many tokens the model takes or nothing limits its memory.
pub const UNKNOWN: usize = 1024;

/// The smallest context that `frugl serve` picks or suggests.
pub const SHORTEST: usize = 256;

/// The fewest and the most tokens that a prefill reads at once, if the
/// context has as many.
const CHUNK: (usize, usize) = (256, 2048);

/// The contexts to try for a model that takes up to `longest` tokens, the
/// largest first: `longest` or [`LONGEST`], and below it the powers of two
/// and the sizes halfway between them. There are few, so that a server
/// started again with a little less free memory mostly gets the same one
/// and finds its compiled step in the cache.
pub fn contexts(longest: usize) -> Vec<usize> {
    let top = longest.min(LONGEST);
    let powers = (0..)
        .map(|k| SHORTEST << k)
        .take_while(|&t| t <= LONGEST)
        .flat_map(|t| [t, t / 2 * 3])
        .filter(|&t| t < top);
    let mut all: Vec<usize> = powers.chain([top]).collect();
    all.reverse();
    all
}

/// The first of `contexts` whose plan fits in `limit` bytes and the tokens
/// its prefill reads at once, or `None` if no plan fits. `bytes` plans a
/// context and a chunk.
///
/// A small chunk reads a short message sooner, since a chunk takes the
/// same time however few of its tokens are new. A large one reads a long
/// prompt a little faster. So the chunk is 256 tokens, and more in a long
/// context: a 64th of it, up to 2048, as far as that takes at most half of
/// the memory that the small chunk leaves.
pub fn pick(
    contexts: &[usize],
    limit: Option<u64>,
    bytes: impl FnMut(usize, usize) -> Result<u64, String>,
) -> Result<Option<(usize, usize)>, String> {
    pick_up_to(contexts, limit, |t| t / 64, bytes)
}

/// As [`pick`] for a model whose experts wait in the computer's memory. Each
/// chunk copies the experts that it picks to the GPU and unpacks each once
/// for all of its tokens, so a long one is several times as fast. It may
/// have up to 2048 tokens in any context.
pub fn pick_for_experts(
    contexts: &[usize],
    limit: Option<u64>,
    bytes: impl FnMut(usize, usize) -> Result<u64, String>,
) -> Result<Option<(usize, usize)>, String> {
    pick_up_to(contexts, limit, |t| t, bytes)
}

/// As [`pick`], with chunks of up to `most` tokens for a context.
fn pick_up_to(
    contexts: &[usize],
    limit: Option<u64>,
    most: impl Fn(usize) -> usize,
    mut bytes: impl FnMut(usize, usize) -> Result<u64, String>,
) -> Result<Option<(usize, usize)>, String> {
    let limit = match limit {
        Some(b) => b,
        // Nothing says how much memory a larger chunk may take.
        None => return Ok(contexts.first().map(|&t| (t, t.min(CHUNK.0)))),
    };
    for &t in contexts {
        let small = t.min(CHUNK.0);
        let least = bytes(t, small)?;
        if least <= limit {
            let share = 1 << most(t).max(1).ilog2();
            let mut w = CHUNK.1.min(share).max(small);
            while w > small && bytes(t, w)?.saturating_sub(least) > (limit - least) / 2 {
                w /= 2;
            }
            return Ok(Some((t, w)));
        }
        // The chunk of `frugl sample` is no smaller, but its plan may still
        // pack into less.
        let other = prefill_chunk(t);
        if other != small && bytes(t, other)? <= limit {
            return Ok(Some((t, other)));
        }
    }
    Ok(None)
}

/// Why `frugl serve` picked a context of `t` tokens for a model that takes
/// up to `longest`, if its config says so, with a limit on its memory if
/// `limited`.
pub fn why(t: usize, longest: Option<usize>, limited: bool) -> String {
    match longest {
        Some(n) if t == n => "as many as the model takes".into(),
        Some(n) if t == LONGEST => {
            format!("though the model takes up to {n}, as more needs more memory and time")
        }
        Some(_) if !limited => "the default without a memory limit".into(),
        None if t == UNKNOWN => "the default when config.json does not say the longest".into(),
        _ => "to fit in memory".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_sched::Target;
    use frugl_train::{NewOptions, Weights, hf_program, plan_sampling, plan_sampling_by};

    /// A model with 1000 bytes of weights, whose cache takes a byte a
    /// token and whose prefill takes a byte for 256 scores.
    fn bytes(t: usize, w: usize) -> Result<u64, String> {
        Ok((1000 + t + w * t / 256) as u64)
    }

    /// GRPO draws the most groups that fit in the budget, up to 4, or a part
    /// that divides one: here each row takes 10 bytes, after 100 bytes of
    /// params and beside a step that works in 5.
    #[test]
    fn grpo_samples_the_most_rows_that_fit() {
        let plan = |r: Replies| {
            Ok(RunPlan {
                persistent_bytes: 100,
                step_bytes: 5,
                eval_bytes: 3,
                part_bytes: (0, 0),
                text_bytes: 4,
                rows_bytes: 10 * r.rows() as u64,
                outside: 0,
            })
        };
        let all = Replies {
            prompts: 4,
            each: 8,
        };
        let most = |limit| {
            let found = rows(limit, all, plan).unwrap();
            found.map(|(r, p)| {
                assert_eq!(p.rows_bytes, 10 * r.rows() as u64);
                (r.prompts, r.each)
            })
        };
        assert_eq!(most(None), Ok((4, 8)));
        for (fit, want) in [
            (90, (4, 8)),
            (32, (4, 8)),
            (31, (3, 8)),
            (16, (2, 8)),
            (15, (1, 8)),
            (7, (1, 4)),
            (3, (1, 2)),
            (1, (1, 1)),
        ] {
            assert_eq!(most(Some(100 + 10 * fit + 9)), Ok(want), "{fit} rows");
        }
        assert_eq!(most(Some(109)).map_err(|p| p.total_bytes()), Err(110));
        // One prompt with one reply is all that there is.
        let one = rows(Some(109), 1.into(), plan).unwrap();
        assert_eq!(one.map_err(|p| p.total_bytes()), Err(110));
    }

    fn fit(contexts: &[usize], limit: u64) -> Option<(usize, usize)> {
        pick(contexts, Some(limit), bytes).unwrap()
    }

    /// A CUDA GPU keeps a tenth of its free memory free, but no more than
    /// 2 GiB. The sizes are those of a T4, an L4 and an L40S, and the L40S
    /// runs Llama 3.3 70B with q4 weights, which plans 39.98 GiB.
    #[test]
    fn a_large_gpu_keeps_2_gib_free() {
        let gib = |x: f64| (x * (1u64 << 30) as f64) as u64;
        let t4 = Budget::cuda(gib(14.47));
        assert_eq!(t4.limit, Some(gib(14.47) / 10 * 9));
        assert_eq!(t4.whence, " (9/10 of the 14.47 GiB free on the GPU)");
        let l4 = Budget::cuda(gib(21.9));
        assert_eq!(l4.limit, Some(gib(21.9) - (2 << 30)));
        let l40s = Budget::cuda(gib(44.02));
        assert!(l40s.limit.unwrap() >= gib(39.98) + gib(0.45));
        assert_eq!(
            l40s.whence,
            " (all but 2.00 GiB of the 44.02 GiB free on the GPU)"
        );
        // Never less than 9/10.
        for free in (0..100).map(|n| n << 30) {
            assert!(Budget::cuda(free).limit.unwrap() >= free / 10 * 9);
        }
    }

    /// Only what fits is suggested, and nothing that is set already. Here
    /// a token takes 10 bytes and the weights 100 a bit.
    #[test]
    fn only_changes_that_fit_are_suggested() {
        let bytes = |w: Weights, t: usize, _: usize| {
            let bits = match w {
                Weights::F32 => 32,
                Weights::Bf16 | Weights::F16 => 16,
                Weights::Q8 => 8,
                Weights::Q4 => 4,
                Weights::Ternary => 2,
            };
            Ok(100 * bits + 10 * t as u64)
        };
        let lines = |b, w, contexts: &[usize]| smaller(b, 1024, contexts, w, bytes).unwrap();
        let (bf16, q4) = (Weights::Bf16, Weights::Q4);
        let half = halves(1024);
        assert_eq!(half, [512, 256]);
        // The context alone, or smaller weights alone.
        assert_eq!(
            lines(11_100, bf16, &half),
            "\n  with --context 512 it fits\n  with --weights q8 it fits: 10.78 KiB"
        );
        // f16 takes as much as bf16.
        assert_eq!(
            lines(11_100, Weights::F16, &half),
            lines(11_100, bf16, &half)
        );
        // A longer context with smaller weights than without.
        assert_eq!(
            lines(6000, bf16, &half),
            "\n  with --context 256 it fits\
             \n  with --weights q8 it is 10.78 KiB, still over by 4.92 KiB\
             \n  with --weights q4 it is 10.39 KiB, still over by 4.53 KiB\
             \n  with --context 512 and --weights q4 it fits"
        );
        // q4 is not suggested to who has it, nor a context to a program.
        assert_eq!(lines(6000, q4, &half), "\n  with --context 512 it fits");
        assert_eq!(lines(6000, q4, &[]), "");
        assert_eq!(lines(100, q4, &half), "");
        assert!(!lines(100, bf16, &half).contains("fits"));
    }

    #[test]
    fn contexts_go_down_from_the_longest() {
        let all = [8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256];
        assert_eq!(contexts(8192), all);
        assert_eq!(contexts(131072), all);
        assert_eq!(contexts(1000), [1000, 768, 512, 384, 256]);
        assert_eq!(contexts(256), [256]);
        assert_eq!(contexts(100), [100]);
    }

    /// A context fits in exactly its plan. With a byte less, the next one
    /// is picked, and below the smallest none is.
    #[test]
    fn the_longest_context_that_fits_is_picked() {
        let all = contexts(40960);
        assert_eq!(fit(&all, u64::MAX), Some((8192, 256)));
        for (k, &t) in all.iter().enumerate() {
            let least = bytes(t, 256).unwrap();
            assert_eq!(fit(&all, least), Some((t, 256)));
            let next = all.get(k + 1).map(|&t| (t, 256));
            assert_eq!(fit(&all, least - 1), next);
        }
        assert_eq!(fit(&all, 0), None);
        assert_eq!(fit(&contexts(100), u64::MAX), Some((100, 100)));
    }

    /// With experts in the computer's memory the chunk is as long as the
    /// context, up to 2048, while it takes at most half of the memory left.
    #[test]
    fn the_chunk_is_long_for_experts_that_wait() {
        for (t, w) in [(100, 100), (1024, 1024), (2051, 2048), (32768, 2048)] {
            assert_eq!(
                pick_for_experts(&[t], Some(u64::MAX), bytes),
                Ok(Some((t, w)))
            );
        }
        let least = bytes(2048, 256).unwrap();
        let enough = least + 2 * (bytes(2048, 1024).unwrap() - least);
        let fit = |limit| pick_for_experts(&[2048], Some(limit), bytes).unwrap();
        assert_eq!(fit(enough), Some((2048, 1024)));
        assert_eq!(fit(enough - 1), Some((2048, 512)));
        assert_eq!(fit(least), Some((2048, 256)));
        assert_eq!(fit(least - 1), None);
    }

    /// A context that the user set is taken or refused, never lowered.
    #[test]
    fn a_context_of_the_user_is_not_lowered() {
        let least = bytes(16384, 256).unwrap();
        assert_eq!(fit(&[16384], least), Some((16384, 256)));
        assert_eq!(fit(&[16384], least - 1), None);
        assert_eq!(pick(&[16384], None, bytes), Ok(Some((16384, 256))));
    }

    /// The chunk is a 64th of the context, from 256 to 2048, while it takes
    /// at most half of the memory that a chunk of 256 leaves.
    #[test]
    fn the_chunk_grows_with_the_context_and_the_memory_left() {
        for (t, w) in [
            (128, 128),
            (2048, 256),
            (16384, 256),
            (32768, 512),
            (40960, 512),
            (131072, 2048),
            (1 << 20, 2048),
        ] {
            assert_eq!(fit(&[t], u64::MAX), Some((t, w)));
        }
        let t = 131072;
        let least = bytes(t, 256).unwrap();
        for w in [512, 1024, 2048] {
            let enough = least + 2 * (bytes(t, w).unwrap() - least);
            assert_eq!(fit(&[t], enough), Some((t, w)));
            assert_eq!(fit(&[t], enough - 1), Some((t, w / 2)));
        }
    }

    #[test]
    fn an_error_of_the_planner_is_given() {
        let e = pick(&[512], Some(1), |_, _| Err("no plan".into()));
        assert_eq!(e, Err("no plan".into()));
    }

    /// A model that fits with the chunk of `frugl sample` fits with the one
    /// that is picked, even if the memory is exactly its plan.
    #[test]
    fn what_fits_with_the_usual_chunk_still_fits() {
        let only = |_, w| Ok(if w == 2048 { 10 } else { 20 });
        assert_eq!(pick(&[2048], Some(10), only), Ok(Some((2048, 2048))));

        let config = br#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 576,
            "intermediate_size": 1536, "num_attention_heads": 9, "num_hidden_layers": 4,
            "num_key_value_heads": 3, "tie_word_embeddings": true, "vocab_size": 49152}"#;
        for t in [100, 256, 1000, 2048, 4096, 8192, 32768, 65536] {
            let new = NewOptions {
                batch: 1,
                context: t,
                file: "chat.frugl".into(),
                sharded: false,
                lora: None,
                tune: frugl_train::Tune::Text,
            };
            let m = frugl_front::compile(&hf_program(config, &new).unwrap()).unwrap();
            for target in [Target::Cpu, Target::Gpu, Target::Cuda] {
                for weights in [Weights::Bf16, Weights::Q4] {
                    let usual = plan_sampling(&m, target, weights).unwrap().total_bytes();
                    let by = |_, w| {
                        let plan = plan_sampling_by(&m, target, weights, w, DType::F32)?;
                        Ok(plan.total_bytes())
                    };
                    let (_, w) = pick(&[t], Some(usual), by).unwrap().unwrap();
                    assert!(by(t, w).unwrap() <= usual, "{t} tokens by {w}");
                }
            }
        }
    }

    /// A ternary model is planned as `frugl new` and `frugl chat` store it, without
    /// a hint of weights that they refuse.
    #[test]
    fn a_ternary_model_stays_ternary() {
        let dir = std::env::temp_dir().join(format!("frugl-fit-ternary-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = include_str!("../../frugl-train/tests/qwen3_5_config.json")
            .replace("\"hidden_size\": 16", "\"hidden_size\": 128")
            .replace("intermediate_size\": 24", "intermediate_size\": 128")
            .replace("\"head_dim\": 8", "\"head_dim\": 32")
            .replace("value_head_dim\": 6", "value_head_dim\": 32")
            .replace(
                "text_config\": {",
                "text_config\": {\n    \"hadamard_block_size\": 64,",
            );
        std::fs::write(dir.join("config.json"), config).unwrap();
        let model = dir.to_str().unwrap();
        let small = |task: &str, more: &[&str]| {
            let args = ["--task", task, "--context", "8", "--budget", "1KB"];
            command(
                model,
                &[&args[..], more]
                    .concat()
                    .iter()
                    .map(|a| a.to_string())
                    .collect::<Vec<_>>(),
            )
            .unwrap_err()
        };
        for task in ["lora", "infer"] {
            let e = small(task, &[]);
            assert!(!e.contains("--weights"), "{e}");
            assert_eq!(e, small(task, &["--weights", "ternary"]));
        }
        let e = small("lora", &["--weights", "bf16"]);
        assert!(e.contains("--weights ternary") && !e.contains("q4"), "{e}");

        let planner = Planner::find(model).unwrap();
        let m = planner.program(1, 8, None, Tune::Text).unwrap().untrained();
        let bytes = |w| plan_sampling(&m, Target::Cpu, w).unwrap().total_bytes();
        let [ternary, q4, bf16] = [Weights::Ternary, Weights::Q4, Weights::Bf16].map(bytes);
        assert!(ternary < q4 && q4 < bf16, "{ternary} {q4} {bf16}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_reason_is_what_set_the_context() {
        for (t, longest, limited, want) in [
            (8192, Some(8192), true, "as many as the model takes"),
            (
                8192,
                Some(40960),
                true,
                "though the model takes up to 40960",
            ),
            (3072, Some(8192), true, "to fit in memory"),
            (1024, Some(8192), false, "without a memory limit"),
            (1024, None, true, "config.json does not say"),
            (512, None, true, "to fit in memory"),
        ] {
            let why = why(t, longest, limited);
            assert!(why.contains(want), "{why}");
        }
    }

    /// The models too large for a search are refused without one, and the
    /// answer for every other model stays that of the planner.
    #[test]
    fn weights_that_do_not_fit_are_not_planned() {
        let dir = std::env::temp_dir().join(format!("frugl-fit-room-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 256,
            "intermediate_size": 512, "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_hidden_layers": 3, "vocab_size": 20000, "tie_word_embeddings": true}"#;
        std::fs::write(dir.join("config.json"), config).unwrap();
        let model = dir.to_str().unwrap();
        let planner = Planner::find(model).unwrap();
        let all = [Weights::Bf16, Weights::Q8, Weights::Q4];
        let smallest = all.map(|weights| {
            let step = Step {
                lora: true,
                weights,
                batch: 1,
                context: CONTEXT,
                accumulate: 1,
                grpo: false,
            };
            let (g, _) = planner.graph(step).unwrap();
            let r = planner.plan(step, Some(1)).unwrap();
            let smallest = plans(r.as_ref())[0].1;
            let params = stored(&g);
            // What lasts from step to step is the params, the state of the
            // optimizer and less than 64 bytes of padding for each.
            let states: u64 = g.states.iter().map(|s| s.ty.bytes()).sum();
            let padding = smallest.plan.layout.persistent_bytes - states - params;
            assert!(padding < 64 * (g.params.len() + g.states.len()) as u64);
            (weights, smallest.total_bytes(), params)
        });
        for (_, bytes, params) in smallest {
            assert!(params < bytes);
            for limit in [params - 1, bytes - 1, bytes] {
                let want = smallest.iter().find(|s| s.1 <= limit).map(|s| s.0);
                let got = match lora_room(model, Some(limit), &all).unwrap() {
                    Room::Fits { weights, bytes } => {
                        assert!(bytes <= limit);
                        Some(weights)
                    }
                    Room::TooBig { least } => {
                        assert!(limit < least && least <= smallest[2].1);
                        None
                    }
                };
                assert_eq!(got, want, "{limit}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
