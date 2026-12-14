//! Fitting a model in memory: `frugl fit`, and the context and the
//! prefill chunk that `frugl serve` picks so that a model fits.

use crate::{count, hub};
use frugl_front::Module;
use frugl_ir::DType;
use frugl_plan::{Allow, Fit, FitError, fmt_bytes};
use frugl_sched::Target;
use frugl_train::{
    Device, Lora, NewOptions, RowsPlan, SamplePlan, Trainer, Weights, plan_sampling_by,
    prefill_chunk,
};
use std::path::Path;

/// The tokens that `frugl fit` plans for without `--context`, as `frugl
/// chat` and the web page do.
const CONTEXT: usize = 1024;

/// The rank of the LoRA that `frugl fit --task lora` plans, on every
/// linear layer, as `frugl new --lora 16` adds it.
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
            "--budget" => budget = Some(crate::parse_budget(rest.next())?),
            "--task" => {
                task = match rest.next().map(String::as_str) {
                    Some("finetune") => Task::Full("a full fine-tune"),
                    Some("train") => Task::Full("training every weight"),
                    Some("lora") => Task::Lora,
                    Some("grpo") => Task::Grpo,
                    Some("infer") => Task::Infer,
                    _ => return Err("--task needs finetune, lora, grpo, train or infer".into()),
                }
            }
            "--batch" => batch = Some(count(a, rest.next())?),
            "--context" => context = Some(count(a, rest.next())?),
            "--weights" => weights = Some(crate::parse_weights(rest.next())?),
            _ => return Err(crate::unknown_option("fit", a)),
        }
    }
    let (limit, whence) = match budget {
        Some(b) => (b, String::new()),
        None => match crate::serve_budget(Device::Cpu) {
            (Some(b), whence) => (Some(b), whence),
            (None, _) => {
                return Err("frugl cannot tell how much memory this computer has. \
                            Pass --budget SIZE, such as --budget 16GB"
                    .into());
            }
        },
    };
    let file = hub::local(path, hub::Need::Config)?;
    let file = match Path::new(&file).is_dir() {
        true => Path::new(&file).join("config.json"),
        false => file.into(),
    };
    let config = std::fs::read(&file).map_err(|e| crate::file_error(&file, &e))?;
    // The program that `frugl new` writes for the model.
    let program = |batch: usize, context: usize, lora: Option<Lora>| -> Result<Module, String> {
        let o = NewOptions {
            batch,
            context,
            file: "model.frugl".into(),
            sharded: false,
            lora,
            tune: frugl_train::Tune::Text,
        };
        let src =
            frugl_train::hf_program(&config, &o).map_err(|e| format!("{}: {e}", file.display()))?;
        frugl_front::compile(&src).map_err(|errs| {
            let errs = frugl_front::render_all(&errs, "model.frugl", &src);
            format!("the program for {path} does not compile:\n{errs}")
        })
    };
    let t = context.unwrap_or(CONTEXT);
    let budget = Budget { limit, whence };
    if task == Task::Infer {
        if batch.is_some() {
            return Err("--batch is for training, generating text reads one sequence".into());
        }
        let plan = |w: Weights, t: usize, chunk: usize| {
            plan_sampling_by(&program(1, t, None)?, Target::Cpu, w, chunk, DType::F32)
                .map_err(|e| format!("{path}: {e}"))
        };
        let what = format!("{path}: generating text with {t} tokens of context");
        return infer(&what, &budget, t, weights.unwrap_or_default(), plan);
    }
    let lora = matches!(task, Task::Lora | Task::Grpo);
    let user = Step {
        lora,
        weights: weights.unwrap_or_default(),
        batch: batch.unwrap_or(if task == Task::Grpo { GROUP } else { 1 }),
        context: t,
        accumulate: 1,
    };
    let plan = |s: Step| -> Result<Result<Fit, FitError>, String> {
        let lora = s
            .lora
            .then(|| Lora::new(LORA_RANK, Lora::targets("all").unwrap()));
        let mut m = program(s.batch, s.context, lora)?;
        if let Some(train) = &mut m.train {
            train.accumulate = s.accumulate;
        }
        let (g, train, _) = crate::training_step(path, m, Some(s.weights))?;
        let allow = Allow::of(&train.allow).0;
        match crate::noting_slow_plan(limit, || frugl_plan::fit(&g, limit, allow)) {
            r @ (Ok(_) | Err(FitError::TooBig { .. })) => Ok(r),
            Err(e) => Err(format!("{path}: {e}")),
        }
    };
    let what = match task {
        Task::Full(what) => what.to_string(),
        Task::Grpo => format!("a rank-{LORA_RANK} LoRA GRPO step"),
        _ => format!("a rank-{LORA_RANK} LoRA fine-tune"),
    };
    let what = format!("{path}: {what} at batch {} x {t} tokens", user.batch);
    let e = match plan(user)? {
        Ok(fit) => {
            let rows = match task {
                Task::Grpo => {
                    let lora = Lora::new(LORA_RANK, Lora::targets("all").unwrap());
                    let m = program(user.batch, t, Some(lora))?;
                    let trainer =
                        Trainer::for_plan(&m, user.weights).map_err(|e| format!("{path}: {e}"))?;
                    let plan = |r| {
                        trainer
                            .plan_rows(&fit, r)
                            .map_err(|e| format!("{path}: {e}"))
                    };
                    Some(rows(&what, &budget, user.batch, plan)?)
                }
                _ => None,
            };
            let total = rows
                .as_ref()
                .map_or(fit.total_bytes(), |r| r.1.total_bytes());
            println!("{what} {}", budget.fits(total));
            if let Some(d) = fit.describe() {
                println!("  {}", d.replace('\n', "\n  "));
            }
            if let Some((n, p)) = rows {
                let inside = match p.rows_bytes <= p.step_bytes {
                    true => ", inside the step's working memory",
                    false => "",
                };
                let rows_bytes = fmt_bytes(p.rows_bytes);
                println!(
                    "  samples {n} rows at once: {rows_bytes} for their caches and working memory{inside}"
                );
                if n < user.batch {
                    println!(
                        "  {} rows at once do not fit, and fewer give the same replies, slower",
                        user.batch
                    );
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
    if task != Task::Lora && !fitted {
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
                let total = fit.total_bytes();
                format!(
                    "{} the smallest plan is {}, still over by {}",
                    base.with(&user, *a),
                    fmt_bytes(total),
                    fmt_bytes(total - b)
                )
            }
        };
        s += &format!("\n  {line}");
        tried = Some(r);
    }
    // QLoRA: LoRA with the frozen weights in q8 or q4, which plans the
    // same step with smaller weights.
    if task == Task::Lora && !user.weights.dtype().is_quantized() {
        for w in [Weights::Q8, Weights::Q4] {
            base.weights = w;
            let r = plan(base)?;
            let total = plans(r.as_ref())[0].1.total_bytes();
            let fits = total <= *b;
            let line = match fits {
                true => format!("it fits: {}", fmt_bytes(total)),
                false => format!(
                    "the smallest plan is {}, still over by {}",
                    fmt_bytes(total),
                    fmt_bytes(total - b)
                ),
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
    // Then a smaller batch with `accumulate`, which trains the same, and
    // last a shorter context, which changes what the model learns from.
    // Each starts from the user's step, then from the cheapest one, if
    // its params and optimizer state fit, as neither shrinks them.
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
        let batches = (2..=from.batch).rev().filter(|n| from.batch % n == 0);
        let batches = batches.map(|n| Step {
            batch: from.batch / n,
            accumulate: n as u64,
            ..*from
        });
        if let Some(line) = largest(batches.collect())? {
            s += &format!("\n  {line}");
            return Err(s);
        }
    }
    for from in &starts {
        let mut halves: Vec<Step> = (1..)
            .map(|k| t >> k)
            .take_while(|&c| c >= SHORTEST)
            .map(|context| Step { context, ..*from })
            .collect();
        halves.reverse();
        if let Some(line) = largest(halves)? {
            s += &format!("\n  {line}, training on shorter rows");
            break;
        }
    }
    Err(s)
}

/// The most rows, up to [`PROMPTS`] groups of `group`, that a GRPO run
/// samples at once in the arena of its training step, with the plan of
/// that arena: the most that fit in `budget`, or with no budget, all of
/// them. `plan` plans the arena for a number of rows. Fails if even one
/// row does not fit. `what` names the model and the task.
fn rows(
    what: &str,
    budget: &Budget,
    group: usize,
    plan: impl Fn(usize) -> Result<RowsPlan, String>,
) -> Result<(usize, RowsPlan), String> {
    let most = PROMPTS * group;
    let Some(b) = budget.limit else {
        return Ok((most, plan(most)?));
    };
    // The memory grows with the rows, so the rows that fit are the first.
    let (mut fits, mut over) = (None, most + 1);
    let mut low = 1;
    while low < over {
        let mid = (low + over) / 2;
        let p = plan(mid)?;
        match p.total_bytes() <= b {
            true => (fits, low) = (Some((mid, p)), mid + 1),
            false => over = mid,
        }
    }
    fits.ok_or_else(|| match plan(1) {
        Ok(p) => format!(
            "{what} does not fit in {}: the step fits, but sampling one row at once plans {}, \
             over by {}",
            budget.text(b),
            fmt_bytes(p.total_bytes()),
            fmt_bytes(p.total_bytes() - b)
        ),
        Err(e) => e,
    })
}

/// A training step that `frugl fit` plans.
#[derive(Clone, Copy)]
struct Step {
    lora: bool,
    weights: Weights,
    batch: usize,
    context: usize,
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

/// The memory that `frugl fit` fits a model in, if any, and where that
/// number comes from when frugl picked it.
struct Budget {
    limit: Option<u64>,
    whence: String,
}

impl Budget {
    /// `b` bytes, with where they come from.
    fn text(&self, b: u64) -> String {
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
    let bytes = |w| move |t, chunk| Ok(plan(w, t, chunk)?.total_bytes());
    let fitted = pick(&[t], limit, bytes(weights))?;
    let (_, chunk) = fitted.unwrap_or((t, SHORTEST));
    let p = plan(weights, t, chunk)?;
    let (summary, total) = (p.summary(), p.total_bytes());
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
    let mut s = format!(
        "{what} does not fit in {}: {summary}, over by {}",
        budget.text(b),
        fmt_bytes(total - b)
    );
    // Smaller weights, until they fit, then shorter contexts with the
    // smallest.
    let order = [Weights::F32, Weights::Bf16, Weights::Q8, Weights::Q4];
    let mut least = weights;
    for &w in order.iter().skip_while(|&&w| w != weights).skip(1) {
        least = w;
        let line = match pick(&[t], limit, bytes(w))? {
            Some((_, chunk)) => format!("it fits: {}", fmt_bytes(plan(w, t, chunk)?.total_bytes())),
            None => {
                let total = plan(w, t, SHORTEST)?.total_bytes();
                format!(
                    "it is {}, still over by {}",
                    fmt_bytes(total),
                    fmt_bytes(total - b)
                )
            }
        };
        s += &format!("\n  with --weights {} {line}", w.dtype());
        if line.starts_with("it fits") {
            return Err(s);
        }
    }
    let halves: Vec<usize> = (1..)
        .map(|k| t >> k)
        .take_while(|&c| c >= SHORTEST)
        .collect();
    if let Some((c, _)) = pick(&halves, limit, bytes(least))? {
        let w = match least == weights {
            true => String::new(),
            false => format!(" and --weights {}", least.dtype()),
        };
        s += &format!("\n  with --context {c}{w} it fits");
    }
    Err(s)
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
            let share = 1 << (t / 64).max(1).ilog2();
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

    /// GRPO samples the most rows that fit in the budget, up to 4 groups:
    /// here each row takes 10 bytes, after 100 bytes of params and beside
    /// a step that works in 5.
    #[test]
    fn grpo_samples_the_most_rows_that_fit() {
        let plan = |r: usize| {
            Ok(RowsPlan {
                persistent_bytes: 100,
                step_bytes: 5,
                rows_bytes: 10 * r as u64,
            })
        };
        let most = |limit| {
            let budget = Budget {
                limit,
                whence: String::new(),
            };
            rows("m", &budget, 8, plan).map(|r| r.0)
        };
        assert_eq!(most(None), Ok(32));
        assert_eq!(most(Some(1000)), Ok(32));
        assert_eq!(most(Some(100 + 10 * 20)), Ok(20));
        assert_eq!(most(Some(100 + 10 * 20 + 9)), Ok(20));
        assert_eq!(most(Some(110)), Ok(1));
        let e = "m does not fit in 109 B: the step fits, but sampling one row at once plans \
                 110 B, over by 1 B";
        assert_eq!(most(Some(109)), Err(e.to_string()));
    }

    fn fit(contexts: &[usize], limit: u64) -> Option<(usize, usize)> {
        pick(contexts, Some(limit), bytes).unwrap()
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
            for target in [Target::Cpu, Target::Gpu] {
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
}
