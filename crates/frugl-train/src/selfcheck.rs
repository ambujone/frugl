//! Checks what frugl made of a program before its first step.
//!
//! [`check_program`] shrinks the program to a small copy with the same
//! structure ([`frugl_front::shrink`]) and takes that through the compiler as
//! the program itself went. Each stage is then compared with something that
//! does not share its code:
//!
//! - the gradient of every param with differences of the loss, in f64,
//! - the sums over batches, the clipping and the update of every param with
//!   the program's optimizer step run on single numbers, in f64,
//! - the step with frozen weights stored narrow, and the planned step, with
//!   the step as it was, bit for bit in the interpreter,
//! - the compiled kernels with the interpreter, bit for bit.
//!
//! What only a large size does, such as a split of a large product into tiles,
//! and the matrix library that the step calls are not part of the copy.

use crate::encoder::Values;
use crate::native::{Fnv, compilers, run_alone};
use crate::parts::options_of;
use crate::passed;
use crate::{ADV, COptions, Device, MASK, Weights, build_step, step_options, templates};
use frugl_autodiff::{
    LOSS_SUM, MICRO, StepOptions, Template as StepTemplate, build_template_step_with,
    targets_of_loss,
};
use frugl_front::Step;
use frugl_interp::{
    Env, Float, Rng, Tensor, eval_graph, eval_graph_while, eval_while, persistents, round_values,
};
use frugl_ir::{BinaryOp, DType, Graph, Leaf, Op, ParamSource, Persistent, TensorType, dropout};
use frugl_plan::{Fit, FitError, fit_like};
use frugl_sched::KernelBody;
use std::fmt;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, RecvTimeoutError, sync_channel};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// The operations that one pass of the small copy may take: a few
/// milliseconds in the interpreter.
const WORK: u64 = 300_000;

/// The most that a pass of a copy may take and the most numbers that its
/// params and inputs may hold. Some programs have sizes that do not shrink.
const MOST: u64 = 8 * WORK;

/// How long a run that is ready waits for its check.
const LIMIT: Duration = Duration::from_secs(5);

/// Optimizer steps that are compared. The second reads the state that the
/// first wrote.
const STEPS: u64 = 2;

/// The most batches of one optimizer step: a first, a middle and a last one.
const BATCHES: u64 = 3;

/// The elements of each param whose update is computed again.
const ELEMS: usize = 24;

/// The step of the differences of the loss. Its square is far below
/// [`CLOSE`] and it leaves ten digits of a loss in f64.
const H: f64 = 1e-4;

/// The relative error that a gradient or an update may have in f64.
const CLOSE: f64 = 1e-6;

/// The error of a loss in f64, relative to the numbers it comes from: about a
/// thousand roundings.
const ROUNDING: f64 = 2e-13;

/// What a check covered.
#[derive(Clone, Copy, Default, Debug)]
pub struct Checked {
    /// The params that train and whose gradient was compared with differences.
    /// Others have a loss with a kink there or one that is too rough for that.
    pub gradients: usize,
    /// All params that train.
    pub trained: usize,
    /// Whether the compiled step was compared with the interpreter.
    pub compiled: bool,
    /// Whether an earlier run made this check, with nothing changed since.
    pub before: bool,
}

/// Why a step is not used.
#[derive(Clone, PartialEq, Debug)]
pub enum Wrong {
    /// The gradient or the update of this param is wrong, in every backend.
    Update { param: String, what: String },
    /// The planned step gives other bits than the step that it was made from.
    Planned { param: String, what: String },
    /// The compiled step gives other bits than the interpreter.
    Compiled { param: String, what: String },
    /// The check itself could not run.
    Unchecked(String),
}

impl Wrong {
    /// The param or output that differs, as the program declares it.
    pub fn param(&self) -> Option<&str> {
        match self {
            Wrong::Update { param, .. }
            | Wrong::Planned { param, .. }
            | Wrong::Compiled { param, .. } => Some(param),
            Wrong::Unchecked(_) => None,
        }
    }
}

impl fmt::Display for Wrong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Wrong::Update { what, .. }
            | Wrong::Planned { what, .. }
            | Wrong::Compiled { what, .. } => f.write_str(what),
            Wrong::Unchecked(e) => f.write_str(e),
        }
    }
}

type Check<T> = Result<T, Wrong>;

fn unchecked(e: impl ToString) -> Wrong {
    Wrong::Unchecked(e.to_string())
}

/// The error `e` of the interpreter on the small copy, such as an index that
/// the program computes in a way that the copy does not keep in range.
fn stopped(e: impl fmt::Display) -> Wrong {
    unchecked(format!("its small copy stops in the interpreter: {e}"))
}

/// When the run is ready for its first step, which gives a check [`LIMIT`] from
/// then on. A check of its own has no such run and all the time it needs.
#[derive(Clone, Default)]
struct Clock(Option<Arc<OnceLock<Instant>>>);

impl Clock {
    fn late(&self) -> bool {
        let ready = self.0.as_ref().and_then(|c| c.get());
        ready.is_some_and(|t| t.elapsed() >= LIMIT)
    }

    fn in_time(&self) -> Check<()> {
        match self.late() {
            true => Err(unchecked(TOO_LONG)),
            false => Ok(()),
        }
    }
}

/// A run waits for such a check each time, so the note says how not to.
const TOO_LONG: &str =
    "it would take more than a few seconds. To start without the wait train with --no-check";

/// A check that runs next to the preparations of a run.
pub struct Checking {
    ready: Arc<OnceLock<Instant>>,
    done: std::io::Result<Receiver<Check<Checked>>>,
    /// Where checks that passed are recorded.
    cache: Option<PathBuf>,
    /// Hashes what the check depends on.
    inputs: Option<Receiver<Option<Fnv>>>,
    /// Where the record is, once the step is there.
    record: Option<PathBuf>,
    /// What an earlier run found, or this one before it looked.
    found: Option<Check<Checked>>,
}

impl Checking {
    /// Starts [`check_program`] on a thread of its own. An error of the run
    /// can end the process meanwhile.
    pub fn start(
        src: &str,
        weights: Weights,
        like: &Fit,
        native: Option<(Device, COptions)>,
    ) -> Checking {
        let ready = Arc::new(OnceLock::new());
        let clock = Clock(Some(ready.clone()));
        let cache = remembers(native.as_ref());
        let all = Arc::new((src.to_string(), like.clone(), native));
        let of = all.clone();
        let (hashed, inputs) = sync_channel(1);
        let hashes = std::thread::Builder::new().spawn(move || {
            let _ = hashed.send(passed::inputs(
                &of.0,
                weights,
                &of.1,
                of.2.as_ref().map(|n| &n.1),
            ));
        });
        let (send, done) = sync_channel(1);
        // The small copy nests as deep as the program.
        let thread = std::thread::Builder::new()
            .name("check".into())
            .stack_size(frugl_front::STACK);
        let started = thread.spawn(move || {
            let (src, like, native) = &*all;
            let native = native.as_ref().map(|(d, c)| (*d, c));
            let _ = send.send(program(src, weights, like, native, &clock));
        });
        Checking {
            ready,
            done: started.map(|_| done),
            cache,
            inputs: hashes.ok().map(|_| inputs),
            record: None,
            found: None,
        }
    }

    /// Ends the check if an earlier run with the same step made it and it
    /// passed. A mistake that this run found by now counts more: the record is
    /// then deleted. `code` is [`crate::Compiled::code`], or 0 without a compiled step.
    pub fn look_up(&mut self, code: u64) {
        // A compiler that hangs does not hold up the run.
        let inputs = self.inputs.take();
        let inputs = inputs.and_then(|job| job.recv_timeout(LIMIT).ok()?);
        if let (Some(cache), Some(key)) = (&self.cache, inputs) {
            let record = passed::record(cache, key, code);
            self.found = passed::find(&record).map(|passed| {
                let now = self.done.as_ref().ok().and_then(|d| d.try_recv().ok());
                match now {
                    Some(Err(wrong)) if wrong.param().is_some() => {
                        let _ = std::fs::remove_file(&record);
                        Err(wrong)
                    }
                    _ => Ok(passed),
                }
            });
            self.record = Some(record);
        }
        if self.found.is_some() {
            self.end();
        }
    }

    /// Lets the check stop where it is.
    fn end(&self) -> bool {
        let past = Instant::now().checked_sub(LIMIT);
        self.ready.set(past.unwrap_or_else(Instant::now)).is_ok()
    }

    /// What the check found, once the run is ready for its first step. Waits a
    /// few seconds at most.
    pub fn wait(&self) -> Result<Checked, Wrong> {
        if let Some(found) = &self.found {
            return found.clone();
        }
        let _ = self.ready.set(Instant::now());
        let done = self.done.as_ref().map_err(unchecked)?;
        let checked = done.recv_timeout(LIMIT).unwrap_or_else(|e| {
            Err(unchecked(match e {
                RecvTimeoutError::Timeout => TOO_LONG,
                RecvTimeoutError::Disconnected => {
                    "the check itself failed, which is a bug in frugl"
                }
            }))
        });
        if let (Ok(c), Some(record)) = (&checked, &self.record) {
            passed::keep(record, c);
        }
        checked
    }
}

/// Where a check that passed is recorded. One that ran on a graphics card
/// through Vulkan is made again each time, since the record does not know the
/// driver of every card.
fn remembers(native: Option<&(Device, COptions)>) -> Option<PathBuf> {
    match native {
        Some((Device::Vulkan, _)) => None,
        Some((_, o)) => o.cache.clone(),
        None => crate::default_cache(),
    }
}

impl Drop for Checking {
    /// A run that ends before its first step ends the check too and gives it a
    /// moment to end its compiler and remove its files. So does one that did not
    /// need the check.
    fn drop(&mut self) {
        if (self.end() || self.found.is_some())
            && let Ok(done) = &self.done
        {
            let _ = done.recv_timeout(Duration::from_secs(1));
        }
    }
}

/// Checks the compiler on a small copy of the program `src`, whose step is
/// planned as `like` with frozen params stored as `weights`. `native` says what
/// runs it, the processor or a graphics card through Vulkan, and how its C
/// compiles. Without it only the interpreter does.
pub fn check_program(
    src: &str,
    weights: Weights,
    like: &Fit,
    native: Option<(Device, &COptions)>,
) -> Check<Checked> {
    program(src, weights, like, native, &Clock::default())
}

fn program(
    src: &str,
    weights: Weights,
    like: &Fit,
    native: Option<(Device, &COptions)>,
    clock: &Clock,
) -> Check<Checked> {
    let small = frugl_front::shrink(src, WORK, || !clock.late());
    clock.in_time()?;
    let m = small.ok_or_else(|| unchecked("it has no small copy"))?;
    let g = &m.graph;
    let numbers = (g.params.iter().map(|p| &p.ty)).chain(g.inputs.iter().map(|i| &i.ty));
    let numbers = numbers.fold(0u64, |n, ty| n.saturating_add(ty.elems() as u64));
    if frugl_front::work(g).max(numbers) > MOST {
        return Err(unchecked(
            "its smallest copy is too large. Write the sizes as numbers in `const` lines, such \
             as `const C = 768;`, so that frugl can make them smaller",
        ));
    }
    let (Some(train), Some(opt)) = (&m.train, &m.step) else {
        return Err(unchecked("it does not train"));
    };
    let check = |fwd: &Graph, opt: &Step, options: &StepOptions| {
        let plan = |g: &Graph| fit_like(g, like);
        step(fwd, opt, options, weights, native, plan, clock, &|_| {})
    };
    let checked = check(&m.graph, opt, &step_options(train))?;
    for p in &m.more {
        if let Some(opt) = &p.step {
            check(&p.graph, opt, &options_of(train, p))?;
        }
    }
    Ok(checked)
}

/// Checks the training step of the forward graph `fwd` with the optimizer
/// `opt`, planned by `plan`, on random params and batches. `weights` and
/// `native` are as for [`check_program`].
pub fn check_step(
    fwd: &Graph,
    opt: &Step,
    options: &StepOptions,
    weights: Weights,
    native: Option<(Device, &COptions)>,
    plan: impl Fn(&Graph) -> Result<Fit, FitError>,
) -> Check<Checked> {
    step(
        fwd,
        opt,
        options,
        weights,
        native,
        plan,
        &Clock::default(),
        &|_| {},
    )
}

/// What a test does to each step that the compiler builds, to see that the
/// check finds it.
type Alter<'a> = dyn Fn(&mut Graph) + Sync + 'a;

#[allow(clippy::too_many_arguments)]
fn step(
    fwd: &Graph,
    opt: &Step,
    options: &StepOptions,
    weights: Weights,
    native: Option<(Device, &COptions)>,
    plan: impl Fn(&Graph) -> Result<Fit, FitError>,
    clock: &Clock,
    alter: &Alter<'_>,
) -> Check<Checked> {
    let options = StepOptions {
        accumulate: options.accumulate.min(BATCHES),
        // The check clips all gradients by one norm.
        clip_grad_norm: (options.clip_grad_norm).or(options.clips.first().map(|c| c.0)),
        clips: Vec::new(),
        grad_norm: None,
        frozen: [&options.frozen[..], &options.kept].concat(),
        kept: Vec::new(),
        ..options.clone()
    };
    let mut step = build_step(fwd, "loss", opt, &options, weights).map_err(unchecked)?;
    alter(&mut step);
    if let Some(name) = options.frozen.first() {
        nearest(name, weights.dtype())?;
    }
    let c = Small {
        fwd,
        opt,
        options: &options,
        feeds: feeds(fwd, opt, STEPS, options.accumulate),
        roots: roots(&step),
        clock,
        alter,
    };
    let (exact, bits) = std::thread::scope(|s| {
        let exact = s.spawn(|| {
            let done = c.gradients()?;
            c.updates()?;
            Ok(done)
        });
        let bits = c.bits(&step, native, plan);
        let exact = exact.join();
        (exact.unwrap_or_else(|e| std::panic::resume_unwind(e)), bits)
    });
    // What is wrong counts more than what could not be checked.
    match (exact, bits) {
        (Err(Wrong::Unchecked(_)), Err(wrong)) => Err(wrong),
        (exact, bits) => {
            let mut done: Checked = exact?;
            done.compiled = bits?;
            Ok(done)
        }
    }
}

/// The values of the inputs and scalars of one batch, by name.
struct Feed {
    inputs: Vec<(String, Tensor<f64>)>,
    scalars: Vec<(String, f64)>,
}

/// The small copy and what it runs on.
struct Small<'a> {
    fwd: &'a Graph,
    opt: &'a Step,
    options: &'a StepOptions,
    /// The batches of all steps, in order.
    feeds: Vec<Feed>,
    /// The values that each root param starts from.
    roots: Vec<Option<Tensor<f64>>>,
    clock: &'a Clock,
    alter: &'a Alter<'a>,
}

/// Values near those that each param of `g` starts from, but for no value at
/// 0 or 1, where a gradient may have a kink and a wrong factor may not show.
fn roots(g: &Graph) -> Vec<Option<Tensor<f64>>> {
    let mut rng = Rng::new(1);
    let value = |p: &frugl_ir::ParamInfo| match &p.source {
        ParamSource::Init(init) => {
            let float = p.ty.dtype.is_float() || p.ty.dtype.is_quantized();
            let wide = TensorType::new(DType::F32, p.ty.shape.clone());
            let mut t: Tensor<f64> = rng.tensor(&wide, init);
            if float {
                t.data.iter_mut().for_each(|x| *x += 0.1 * rng.normal());
            }
            // As the step stores them, in f64 as in f32.
            let f32s = t.data.iter().map(|&x| x as f32 as f64).collect();
            Some(Tensor::new(t.shape, round_values(p.ty.dtype, f32s)))
        }
        ParamSource::Slice { .. } => None,
    };
    g.params.iter().map(value).collect()
}

/// Fails unless `dtype`, which the frozen param `name` may be stored in, holds
/// a nearest value to each of some random ones. The rows of a small copy may
/// be too short for quantized blocks, which it then stores in bf16.
fn nearest(name: &str, dtype: DType) -> Check<()> {
    let mut rng = Rng::new(4);
    let given: Vec<f64> = (0..256).map(|_| rng.normal() as f32 as f64).collect();
    let stored = round_values(dtype, given.clone());
    for (given, stored) in given
        .chunks(dtype.block())
        .zip(stored.chunks(dtype.block()))
    {
        // The value of the largest size sets the scale of a block.
        let top = (given.iter()).fold(0.0f64, |m, &x| if x.abs() > m.abs() { x } else { m });
        for (&x, &y) in given.iter().zip(stored) {
            let far = match dtype {
                DType::BF16 => x.abs() / 256.0,
                DType::F16 => x.abs() / 2048.0 + 3e-8,
                DType::Q8 => top.abs() / 254.0,
                // The codes go from -8 to 7, so one end is a whole code off.
                DType::Q4 if x * top < 0.0 => top.abs() / 8.0,
                DType::Q4 => top.abs() / 16.0,
                DType::Ternary => top.abs() / 2.0,
                // The scale is at most a 7th of the largest value, and the codes
                // 8 and 12 are 4 apart.
                DType::Fp4 => top.abs() * 2.0 / 7.0,
                _ => 0.0,
            };
            // The scale is rounded too.
            if (x - y).abs() > 1.02 * far {
                return Err(Wrong::Update {
                    param: name.into(),
                    what: format!(
                        "a weight of `{name}` that is {x:?} is stored as {y:?} in {dtype}"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Random batches that `g` can read.
fn feeds(g: &Graph, opt: &Step, steps: u64, batches: u64) -> Vec<Feed> {
    let mut rng = Rng::new(2);
    let mut below = move |n: usize| (rng.normal().abs() * 1e6) as usize % n;
    let mut noise = Rng::new(3);
    let bounds: Vec<usize> = (0..g.inputs.len() as u32).map(|i| bound(g, i)).collect();
    let t = &opt.graph.scalars.first().map(|s| s.name.clone());
    let mut all = Vec::new();
    for k in 1..=steps {
        for j in 1..=batches {
            let inputs = (g.inputs.iter().zip(&bounds)).map(|(i, &bound)| {
                let one = |_| match i.ty.dtype {
                    DType::I32 => below(bound) as f64,
                    DType::Bool => below(2) as f64,
                    _ if i.name == MASK => (below(4) > 0) as u8 as f64,
                    _ if i.name == ADV => 1.0 + 0.5 * noise.normal(),
                    _ => noise.normal() as f32 as f64,
                };
                let data = (0..i.ty.elems()).map(one).collect();
                (i.name.clone(), Tensor::new(i.ty.shape.clone(), data))
            });
            let inputs = inputs.collect();
            let mut scalars = opt.values.clone();
            scalars.extend(t.iter().map(|t| (t.clone(), k as f64)));
            scalars.push((MICRO.into(), j as f64));
            scalars.push((dropout::SEED.into(), (7 * j) as f64));
            all.push(Feed { inputs, scalars });
        }
    }
    all
}

/// One more than the largest number that every use of the integer input
/// `input` as an index allows, also where the program adds a constant to it.
fn bound(g: &Graph, input: u32) -> usize {
    // What was added to the input on the way to each node that reads it.
    let mut added: Vec<Option<f64>> = vec![None; g.nodes.len()];
    let mut konst: Vec<Option<f64>> = vec![None; g.nodes.len()];
    let mut bound = 1 << 16;
    for (i, n) in g.nodes.iter().enumerate() {
        let arg = |k: usize, of: &[Option<f64>]| n.args.get(k).and_then(|a| of[a.index()]);
        let most = (n.args.iter().filter_map(|a| added[a.index()]))
            .fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x))));
        added[i] = match n.op {
            Op::Input(k) if k == input => Some(0.0),
            Op::Binary(BinaryOp::Add) => match (arg(0, &added), arg(1, &added)) {
                (Some(x), None) => Some(x + arg(1, &konst).unwrap_or(0.0)),
                (None, Some(x)) => Some(x + arg(0, &konst).unwrap_or(0.0)),
                _ => most,
            },
            Op::Binary(BinaryOp::Sub) if arg(0, &added).is_some() => {
                Some(arg(0, &added).unwrap_or(0.0) - arg(1, &konst).unwrap_or(0.0))
            }
            Op::Binary(_)
            | Op::Unary(_)
            | Op::Cast
            | Op::Reshape
            | Op::Broadcast
            | Op::Permute(_)
            | Op::Slice { .. } => most,
            _ => None,
        };
        konst[i] = match n.op {
            Op::Const(v) => Some(v),
            Op::Cast | Op::Reshape | Op::Broadcast => arg(0, &konst),
            _ => None,
        };
        let at = arg(1, &added).map(|x| x.max(0.0).ceil() as usize);
        let room = |size: usize| at.map_or(usize::MAX, |at| size.saturating_sub(at));
        match n.op {
            Op::Gather { axis } => bound = bound.min(room(g.ty(n.args[0]).shape[axis])),
            Op::ScatterAdd { axis, .. } | Op::PutAlongAxis { axis } => {
                bound = bound.min(room(n.ty.shape[axis]))
            }
            Op::SoftmaxXent { classes } => bound = bound.min(room(classes)),
            _ => {}
        }
    }
    bound.max(1)
}

/// `g` with bf16 and f16 values kept in f32, so that nothing rounds in f64.
fn widened(g: &Graph) -> Graph {
    let mut g = g.clone();
    let widen = |t: &mut TensorType| {
        if t.dtype != DType::F32 && (t.dtype.is_float() || t.dtype.is_quantized()) {
            t.dtype = DType::F32;
        }
    };
    g.params.iter_mut().for_each(|p| widen(&mut p.ty));
    g.nodes.iter_mut().for_each(|n| widen(&mut n.ty));
    g
}

/// The name of the param that `name`, such as `m.wte.0`, belongs to.
fn declared(fwd: &Graph, name: &str) -> String {
    let parts: Vec<&str> = name.split('.').collect();
    let is = |p: &&&str| fwd.params.iter().any(|q| q.name == ***p);
    parts.iter().rfind(is).map_or(name, |p| p).to_string()
}

impl Small<'_> {
    /// The graph of a step that the compiler built.
    fn built(&self, step: Result<frugl_autodiff::Step, frugl_autodiff::AdError>) -> Check<Graph> {
        let mut g = step.map_err(unchecked)?.graph;
        (self.alter)(&mut g);
        Ok(g)
    }

    /// `g` and its params, with the value of each `stop_gradient` held at the
    /// one it has for `f`, as an input. The slope of its loss is then what
    /// the gradients say, since they send nothing back through those values.
    fn held(&self, g: Graph, f: &Feed) -> Check<(Graph, Env<f64>)> {
        let env = self.env::<f64>(&g);
        let stops: Vec<usize> = (g.nodes.iter().enumerate())
            .filter(|(_, n)| n.op == Op::StopGradient)
            .map(|(i, _)| i)
            .collect();
        if stops.is_empty() {
            return Ok((g, env));
        }
        let mut at = env.clone();
        self.bind(&g, &mut at, f)?;
        let values = self.values(&g, &at)?;
        let mut held = g;
        let mut inputs = Vec::new();
        for &i in &stops {
            let ty = held.nodes[i].ty.clone();
            let k = held.add_input(&format!("held.{i}"), ty);
            held.nodes[i].op = Op::Input(k);
            held.nodes[i].args.clear();
            inputs.push((k as usize, values[i].clone()));
        }
        let mut env = self.env::<f64>(&held);
        for (k, v) in inputs {
            env.inputs[k] = Some(v);
        }
        Ok((held, env))
    }

    /// Gives `env` the inputs and scalars of `f`, if there is time for a run.
    fn bind<F: Float>(&self, g: &Graph, env: &mut Env<F>, f: &Feed) -> Check<()> {
        self.clock.in_time()?;
        for (i, (_, t)) in f.inputs.iter().enumerate() {
            let data = t.data.iter().map(|&v| F::from_f64(v)).collect();
            env.inputs[i] = Some(Tensor::new(t.shape.clone(), data));
        }
        for (i, s) in g.scalars.iter().enumerate() {
            env.scalars[i] = Some(F::from_f64(scalar(&s.name, f)?));
        }
        Ok(())
    }

    /// Runs `g` once on `f` and gives its outputs.
    fn run<F: Float>(&self, g: &Graph, env: &mut Env<F>, f: &Feed) -> Check<Vec<Tensor<F>>> {
        self.bind(g, env, f)?;
        let outs = eval_graph_while(g, env, || !self.clock.late()).map_err(stopped)?;
        outs.ok_or_else(|| unchecked(TOO_LONG))
    }

    /// The value of each node of `g`, as [`Small::run`] gives its outputs.
    fn values<F: Float>(&self, g: &Graph, env: &Env<F>) -> Check<Vec<Tensor<F>>> {
        let values = eval_while(g, env, |_| Ok(!self.clock.late())).map_err(stopped)?;
        self.clock.in_time()?;
        Ok(values)
    }

    fn env<F: Float>(&self, g: &Graph) -> Env<F> {
        let mut env = Env::<F>::new(g, 0);
        for (p, t) in env.params.iter_mut().zip(&self.roots) {
            if let (Some(p), Some(t)) = (p, t) {
                p.data = t.data.iter().map(|&v| F::from_f64(v)).collect();
            }
        }
        env
    }

    /// A step that puts each gradient in the place of its param, so that a run
    /// of it gives the gradients that an optimizer reads, to the last bit. One
    /// that reads their signs needs that also of a gradient near 0.
    fn probe(&self, accumulate: u64) -> Check<Graph> {
        const TAKE: &str =
            "param p: f32[] = zeros\ninput g: f32[]\n%g = input(g) : f32[]\nupdate p = %g\n";
        let take = frugl_ir::text::parse(TAKE).expect("the probe parses");
        let o = StepOptions {
            clip_grad_norm: None,
            accumulate,
            ..self.options.clone()
        };
        let step = build_template_step_with(self.fwd, "loss", StepTemplate::Each(&take), &[], &o);
        Ok(widened(&self.built(step)?))
    }

    /// The gradients that `probe` gives at the params of `env` on `feeds`,
    /// for each root param, and the loss of all batches.
    fn probed(
        &self,
        probe: &Graph,
        env: &Env<f64>,
        feeds: &[Feed],
    ) -> Check<(Vec<Tensor<f64>>, f64)> {
        let mut at = Env::<f64>::new(probe, 0);
        at.params.clone_from(&env.params);
        // The states of the program come first in each graph that is made of it.
        for (to, from) in at
            .states
            .iter_mut()
            .zip(&env.states)
            .take(self.fwd.states.len())
        {
            to.clone_from(from);
        }
        let mut losses = Vec::new();
        for f in feeds {
            let out = self.run(probe, &mut at, f)?;
            losses.push(out[loss(probe)?].data[0]);
        }
        // A param that no update writes still has its value.
        for (i, p) in probe.params.iter().enumerate() {
            let i = i as u32;
            let split = probe.has_slices(i);
            let target = Persistent::Param(i);
            if !split && !probe.updates.iter().any(|u| u.target == target) {
                let none = Tensor::full(p.ty.shape.clone(), 0.0);
                at.set(probe, &p.name, none).map_err(unchecked)?;
            }
        }
        let empty = || Tensor::new([0], Vec::new());
        let grads = at.params.into_iter().map(|p| p.unwrap_or_else(empty));
        let grads = grads.collect();
        let loss = match probe.states.iter().any(|s| s.name == LOSS_SUM) {
            true => losses[losses.len() - 1],
            false => losses.iter().sum::<f64>() / losses.len() as f64,
        };
        Ok((grads, loss))
    }

    /// The size of the numbers whose digits are lost on the way to the loss of
    /// `fwd`: those that a sum or a difference takes away from each other, and
    /// logits that are all large, of which a softmax takes the largest away.
    fn size(&self, fwd: &Graph, env: &mut Env<f64>) -> Check<f64> {
        self.bind(fwd, env, &self.feeds[0])?;
        let values = self.values(fwd, env)?;
        let mut size = 1.0f64;
        let mut lost = |v: f64| size = size.max(if v.is_finite() { v } else { 0.0 });
        for (n, value) in fwd.nodes.iter().zip(&values) {
            let arg = |k: usize| &values[n.args[k].index()].data;
            match n.op {
                Op::Binary(BinaryOp::Add | BinaryOp::Sub) if n.ty.dtype.is_float() => {
                    for ((a, b), c) in arg(0).iter().zip(arg(1)).zip(&value.data) {
                        let large = a.abs().max(b.abs());
                        lost(if c.abs() < 1e-3 * large { large } else { 0.0 });
                    }
                }
                Op::SoftmaxXent { classes } => {
                    let row = fwd.ty(n.args[0]).shape.last().map_or(1, |&n| n.max(1));
                    for row in arg(0).chunks(row) {
                        let row = &row[..classes.min(row.len())];
                        lost(row.iter().fold(f64::INFINITY, |m, v| m.min(v.abs())));
                    }
                }
                _ => {}
            }
        }
        Ok(size)
    }

    /// Compares the gradient of each param with differences of the loss.
    fn gradients(&self) -> Check<Checked> {
        let probe = self.probe(1)?;
        let feed = &self.feeds[..1];
        let (fwd, env) = self.held(widened(self.fwd), &feed[0])?;
        let (grads, value) = self.probed(&probe, &env, feed)?;
        let loss_at = |env: &mut Env<f64>| -> Check<f64> {
            self.bind(&fwd, env, &feed[0])?;
            let node = fwd.output("loss").ok_or_else(|| unchecked("no loss"))?;
            Ok(self.values(&fwd, env)?[node.index()].data[0])
        };
        let alone = loss_at(&mut env.clone())?;
        if !alone.is_finite() {
            return Err(unchecked(
                "the loss of its small copy is not a finite number",
            ));
        }
        let size = self.size(&fwd, &mut env.clone())?;
        if (alone - value).abs() > CLOSE * alone.abs() + ROUNDING * size {
            return Err(Wrong::Update {
                param: "loss".into(),
                what: format!("the step gives the loss {value} where the model gives {alone}"),
            });
        }
        let trained: Vec<usize> = (0..fwd.params.len())
            .filter(|&p| env.params[p].is_some() && fwd.params[p].ty.dtype.is_float())
            .filter(|&p| !self.options.frozen.contains(&fwd.params[p].name))
            .collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || -> Check<usize> {
            let mut done = 0;
            let mut env = env.clone();
            while let Some(&p) =
                trained.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
            {
                let slope = Slope {
                    name: &fwd.params[p].name,
                    seed: p as u64,
                    base: alone,
                    size,
                };
                done += slope.check(&[(p, &grads[p])], &mut env, &loss_at)? as usize;
            }
            Ok(done)
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        let parts: Vec<Check<usize>> = std::thread::scope(|s| {
            let jobs: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
            (jobs.into_iter())
                .map(|j| j.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        let mut done = Checked {
            trained: trained.len(),
            ..Checked::default()
        };
        for part in parts {
            done.gradients += part?;
        }
        Ok(done)
    }

    /// Compares the sums over batches, the clipping and each update with the
    /// same computed here.
    fn updates(&self) -> Check<()> {
        let n = self.options.accumulate as usize;
        let probe = self.probe(n as u64)?;
        let start = self.env::<f64>(&widened(self.fwd));
        if n > 1 {
            let one = self.probe(1)?;
            let same: Vec<Feed> = (1..=n)
                .map(|j| Feed {
                    inputs: self.feeds[0].inputs.clone(),
                    scalars: (self.feeds[0].scalars.iter())
                        .map(|(k, v)| (k.clone(), if k == MICRO { j as f64 } else { *v }))
                        .collect(),
                })
                .collect();
            let (a, loss_a) = self.probed(&one, &start, &self.feeds[..1])?;
            let (b, loss_b) = self.probed(&probe, &start, &same)?;
            // The same batch again and again is that batch alone. A constant
            // that the divisor of the loss adds to the targets of a batch is
            // added once to those of all batches.
            let times = match targets_of_loss(self.fwd, "loss") {
                Some((count, plus)) if plus != 0.0 => {
                    let fwd = widened(self.fwd);
                    let mut env = start.clone();
                    self.bind(&fwd, &mut env, &self.feeds[0])?;
                    let one = self.values(&fwd, &env)?[count.index()].data[0];
                    let all = n as f64;
                    all * (one + plus) / (all * one + plus)
                }
                _ => 1.0,
            };
            // What rounding leaves of a gradient of 0 is another number here.
            let least = 1e-8 * norm_of_all(&a);
            for (p, (a, b)) in a.iter().zip(&b).enumerate() {
                let name = &self.fwd.params[p].name;
                let what = "the gradient over the batches";
                let size = times * norm(a) + least;
                let a: Vec<f64> = a.data.iter().map(|x| x * times).collect();
                close(name, what, &b.data, &a, size)?;
            }
            let what = "the loss over the batches";
            close("loss", what, &[loss_b], &[times * loss_a], loss_a.abs())?;
            // Different ones have the gradient of their loss together.
            // A held value moves with the params in this loss, so its slope
            // is not what the gradients say. The check of each gradient
            // above holds them.
            let held = self.fwd.nodes.iter().any(|n| n.op == Op::StopGradient);
            let (grads, base) = self.probed(&probe, &start, &self.feeds[..n])?;
            let loss_at =
                |env: &mut Env<f64>| self.probed(&probe, env, &self.feeds[..n]).map(|x| x.1);
            let all: Vec<(usize, &Tensor<f64>)> = (grads.iter().enumerate())
                .filter(|(_, g)| !g.data.is_empty())
                .filter(|&(p, _)| self.fwd.params[p].ty.dtype.is_float())
                .filter(|&(p, _)| !self.options.frozen.contains(&self.fwd.params[p].name))
                .collect();
            let slope = Slope {
                name: "loss",
                seed: 99,
                base,
                size: self.size(&widened(self.fwd), &mut start.clone())?,
            };
            if !held {
                slope.check(&all, &mut start.clone(), &loss_at)?;
            }
        }

        let (first, _) = self.probed(&probe, &start, &self.feeds[..n])?;
        // One limit that clips the first gradients and one that does not.
        let limits = match self.options.clip_grad_norm {
            Some(_) => vec![
                Some(0.5 * norm_of_all(&first)),
                Some(2.0 * norm_of_all(&first)),
            ],
            None => vec![None],
        };
        let (template, groups) = templates(self.opt);
        for clip in limits {
            let o = StepOptions {
                clip_grad_norm: clip,
                ..self.options.clone()
            };
            let step = build_template_step_with(self.fwd, "loss", template, &groups, &o);
            let step = widened(&self.built(step)?);
            let mut env = self.env::<f64>(&step);
            for feeds in self.feeds.chunks(n) {
                let (mut grads, _) = self.probed(&probe, &env, feeds)?;
                if let Some(c) = clip {
                    let scale = (c / (norm_of_all(&grads) + 1e-6)).min(1.0);
                    (grads.iter_mut().flat_map(|g| &mut g.data)).for_each(|g| *g *= scale);
                }
                let old = env.clone();
                for f in feeds {
                    self.run(&step, &mut env, f)?;
                }
                let mut at = Env::<f64>::new(&step, 0);
                at.params = grads.into_iter().map(Some).collect();
                for (i, p) in step.params.iter().enumerate() {
                    self.update(&step, i as u32, &p.name, [&old, &at, &env], &feeds[0])?;
                }
            }
        }
        Ok(())
    }

    /// Computes the update of param `i` of `step` again, one number at a time
    /// if its optimizer does so, from the params and states `old` and the
    /// gradients in `grads`, and compares it with `new`.
    fn update(
        &self,
        step: &Graph,
        i: u32,
        name: &str,
        [old, grads, new]: [&Env<f64>; 3],
        feed: &Feed,
    ) -> Check<()> {
        let mut root = i;
        while let ParamSource::Slice { parent, .. } = &step.params[root as usize].source {
            root = *parent;
        }
        let root = &step.params[root as usize].name;
        let split = step.has_slices(i);
        if split || !step.params[i as usize].ty.dtype.is_float() {
            return Ok(());
        }
        let get = |env: &Env<f64>, leaf| env.get(step, leaf).map_err(unchecked);
        let leaf = Leaf::Param(i);
        let (p, q) = (get(old, leaf)?, get(new, leaf)?);
        if self.options.frozen.contains(root) {
            return close(name, "the frozen value", &q.data, &p.data, 0.0);
        }
        let g = get(grads, leaf)?;
        // A param that the loss does not reach keeps its value.
        if !step
            .updates
            .iter()
            .any(|u| u.target == Persistent::Param(i))
        {
            close(
                name,
                "the gradient without an update",
                &g.data,
                &vec![0.0; g.data.len()],
                0.0,
            )?;
            return close(name, "a param without an update", &q.data, &p.data, 0.0);
        }
        let group = self.opt.groups.iter().find(|x| x.params.contains(root));
        let (each, at) = match group {
            Some(x) => (&x.graph, &x.at),
            None => (&self.opt.graph, &self.opt.at),
        };
        let ty = &step.params[i as usize].ty;
        let whole = at.iter().find(|t| t.params[0].ty == *ty);
        if !at.is_empty() && whole.is_none() {
            return Err(unchecked(format!("no step for `{name}`")));
        }
        let template = whole.unwrap_or(each);
        let mut states = Vec::new();
        for s in &template.states {
            let full = format!("{}.{name}", s.name);
            let leaf = step.lookup(&full).ok_or_else(|| Wrong::Update {
                param: name.into(),
                what: format!("the step keeps no state `{}` for `{name}`", s.name),
            })?;
            states.push((full, get(old, leaf)?, get(new, leaf)?));
        }
        let n = p.data.len();
        // Every element in one go, or some elements one at a time.
        let parts: Vec<std::ops::Range<usize>> = match whole {
            Some(_) => std::iter::once(0..n).collect(),
            None => (0..n)
                .step_by(n.div_ceil(ELEMS))
                .chain([n - 1])
                .map(|k| k..k + 1)
                .collect(),
        };
        for r in parts {
            self.clock.in_time()?;
            let shape = &template.params[0].ty.shape;
            let part = |t: &Tensor<f64>| Tensor::new(shape.clone(), t.data[r.clone()].to_vec());
            let mut env = Env::<f64>::new(template, 0);
            env.params[0] = Some(part(&p));
            env.inputs[0] = Some(part(&g));
            for (k, s) in states.iter().enumerate() {
                env.states[k] = part(&s.1);
            }
            for (k, s) in template.scalars.iter().enumerate() {
                let v = feed.scalars.iter().find(|x| x.0 == s.name);
                env.scalars[k] = v.map(|x| x.1);
            }
            eval_graph(template, &mut env).map_err(unchecked)?;
            let all = |t: &Tensor<f64>| t.data[r.clone()].to_vec();
            let made = env.params[0].as_ref().expect("a param");
            let size = norm(made).max(norm(&part(&p))) + 1e-6;
            close(name, "its update", &all(&q), &made.data, size)?;
            for (k, s) in states.iter().enumerate() {
                let made = &env.states[k];
                close(
                    &s.0,
                    "its new state",
                    &all(&s.2),
                    &made.data,
                    norm(made) + 1e-9,
                )?;
            }
        }
        Ok(())
    }

    /// Compares the planned step and the compiled one with `step`. Gives
    /// whether it compiled one.
    fn bits(
        &self,
        step: &Graph,
        native: Option<(Device, &COptions)>,
        plan: impl Fn(&Graph) -> Result<Fit, FitError>,
    ) -> Check<bool> {
        let fit = plan(step).map_err(unchecked)?;
        let run_c = || {
            // The kernels of a Metal plan give the same bits as C. Those of a
            // CUDA plan add in the order that is best for cuBLAS. The GEMM of
            // C reads no f16, which that of a GPU does.
            let f16 = fit
                .program
                .kernels
                .iter()
                .any(|k| matches!(&k.body, KernelBody::Gemm(g) if g.b.dtype == DType::F16));
            let exact = !fit.target.cuda() && !f16;
            let Some(opts) = native.filter(|n| exact || n.0 == Device::Vulkan) else {
                return Ok(None);
            };
            let start = persistent_values(&fit.graph, &self.env::<f32>(&fit.graph));
            let feeds: Vec<_> = self
                .feeds
                .iter()
                .map(|f| native_feed(&fit.graph, f))
                .collect();
            let layout = &fit.plan.layout;
            let clock = self.clock.clone();
            let late = Arc::new(move || clock.late());
            let ran = compilers::until(late, || {
                run_alone(opts, &fit.program, layout, &start, &feeds)
            });
            self.clock.in_time()?;
            ran.map(Some).map_err(unchecked)
        };
        std::thread::scope(|s| {
            let job = s.spawn(run_c);
            self.stored(step)?;
            self.planned(step, &fit)?;
            let (g, mut env) = (&fit.graph, self.env::<f32>(&fit.graph));
            let mut expect = Vec::new();
            for f in &self.feeds {
                let outs = self.run(g, &mut env, f)?;
                expect.push(kept(g, &env, outs));
            }
            let got = job
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e))?;
            let Some(got) = got else { return Ok(false) };
            let names = names(g);
            let alike = match native {
                // What a param in bf16 rounded off is another number as soon as
                // the card gives the next bf16.
                Some((Device::Vulkan, _)) => {
                    |name: &str, got: &[f32], expect: &[f32]| match name.ends_with(".rest") {
                        true => Ok(()),
                        false => near(name, got, expect),
                    }
                }
                _ => |name: &str, got: &[f32], expect: &[f32]| {
                    same("the compiled step", name, got, expect)
                },
            };
            for (got, expect) in got.iter().zip(&expect) {
                for ((name, got), expect) in names.iter().zip(got).zip(expect) {
                    alike(name, got, expect).map_err(|what| self.wrong(name, what, true))?;
                }
            }
            Ok(true)
        })
    }

    /// The error `what` about the param or output `name`.
    fn wrong(&self, name: &str, what: String, compiled: bool) -> Wrong {
        let param = declared(self.fwd, name);
        match compiled {
            true => Wrong::Compiled { param, what },
            false => Wrong::Planned { param, what },
        }
    }

    /// Fails unless the planned step gives the bits of `expect`.
    fn same(&self, name: &str, got: &[f32], expect: &[f32]) -> Check<()> {
        same("the planned step", name, got, expect).map_err(|e| self.wrong(name, e, false))
    }

    /// Compares `step`, which may store frozen params narrow, with the step
    /// that keeps their values in f32.
    fn stored(&self, step: &Graph) -> Check<()> {
        if step.params.iter().all(|p| p.ty.dtype == DType::F32) {
            return Ok(());
        }
        let (template, groups) = templates(self.opt);
        let plain = build_template_step_with(self.fwd, "loss", template, &groups, self.options);
        self.alike(step, &self.built(plain)?)
    }

    /// Compares the runs of `got` and `expect`, which have the same params,
    /// states and outputs.
    fn alike(&self, got: &Graph, expect: &Graph) -> Check<()> {
        let (mut a, mut b) = (self.env::<f32>(got), self.env::<f32>(expect));
        let names = names(expect);
        for f in &self.feeds {
            let (x, y) = (self.run(got, &mut a, f)?, self.run(expect, &mut b, f)?);
            let (x, y) = (kept(got, &a, x), kept(expect, &b, y));
            for ((name, x), y) in names.iter().zip(&x).zip(&y) {
                self.same(name, x, y)?;
            }
        }
        Ok(())
    }

    /// Compares the planned step with `step`. Without the rounding of values
    /// that the plan stores in fewer bits, both compute the same bits.
    fn planned(&self, step: &Graph, fit: &Fit) -> Check<()> {
        let (wide, whole);
        let (got, expect) = match fit.lowered {
            Some(_) => {
                // Only the backward pass reads the values in fewer bits.
                let (mut a, mut b) = (self.env(&fit.graph), self.env(step));
                let feed = &self.feeds[0];
                let (x, y): (Vec<Tensor<f32>>, Vec<_>) = (
                    self.run(&fit.graph, &mut a, feed)?,
                    self.run(step, &mut b, feed)?,
                );
                self.same("loss", &x[loss(&fit.graph)?].data, &y[loss(step)?].data)?;
                (wide, whole) = (widened(&fit.graph), widened(step));
                (&wide, &whole)
            }
            None => (&fit.graph, step),
        };
        let Some(q) = &fit.quantized else {
            return self.alike(got, expect);
        };
        // Each step starts from the values that the codes of the last hold.
        let mut env = self.env::<f32>(got);
        for f in &self.feeds {
            let mut plain = self.env::<f32>(expect);
            plain.params.clone_from(&env.params);
            for (k, s) in expect.states.iter().enumerate() {
                let codes = &env.states[k].data;
                plain.states[k] = match q.states.iter().find(|x| x.codes as usize == k) {
                    Some(x) => {
                        let codes: Vec<i8> = codes.iter().map(|&c| c as i8).collect();
                        let scales = &env.states[x.scales as usize].data;
                        Tensor::new(s.ty.shape.clone(), x.dequantize(&codes, scales))
                    }
                    None => env.states[k].clone(),
                };
            }
            self.run(got, &mut env, f)?;
            self.run(expect, &mut plain, f)?;
            for (p, (a, b)) in (env.params.iter().zip(&plain.params)).enumerate() {
                if let (Some(a), Some(b)) = (a, b) {
                    self.same(&expect.params[p].name, &a.data, &b.data)?;
                }
            }
            for (k, s) in expect.states.iter().enumerate() {
                let (got, made) = (&env.states[k].data, &plain.states[k].data);
                let Some(x) = q.states.iter().find(|x| x.codes as usize == k) else {
                    self.same(&s.name, got, made)?;
                    continue;
                };
                let (codes, scales) = x.quantize(made);
                let codes: Vec<f32> = codes.iter().map(|&c| c as f32).collect();
                self.same(&s.name, got, &codes)?;
                self.same(&s.name, &env.states[x.scales as usize].data, &scales)?;
            }
        }
        Ok(())
    }
}

/// A param, or all of them, whose gradient is compared with differences.
struct Slope<'a> {
    name: &'a str,
    seed: u64,
    /// The loss at the params themselves.
    base: f64,
    /// How large the numbers are that lose digits on the way to it (see
    /// [`Small::size`]).
    size: f64,
}

impl Slope<'_> {
    /// Compares the slope of `loss_at` along a random direction of the params
    /// `grads`, given with their gradients, with that of the gradients. Gives
    /// `false` if the loss is too rough there to say anything.
    ///
    /// The difference over `2 h` is off by `h^2` times a third derivative and
    /// that over `4 h` by 4 times as much, so their distance bounds the error.
    /// A kink shows in the second difference, which halves with `h` for a
    /// smooth loss and does not at a kink.
    fn check(
        &self,
        grads: &[(usize, &Tensor<f64>)],
        env: &mut Env<f64>,
        loss_at: &impl Fn(&mut Env<f64>) -> Check<f64>,
    ) -> Check<bool> {
        let mut rng = Rng::new(self.seed + 11);
        let size = grads.iter().map(|g| norm(g.1).powi(2)).sum::<f64>().sqrt();
        let mut wrong = None;
        for h in [H, H / 4.0, H / 16.0, H / 64.0] {
            let along: Vec<Vec<f64>> = (grads.iter())
                .map(|(_, g)| g.data.iter().map(|_| rng.normal().signum()).collect())
                .collect();
            let old: Vec<Tensor<f64>> = (grads.iter())
                .map(|&(p, _)| env.params[p].clone().expect("a root param"))
                .collect();
            let mut at = |x: f64| {
                for ((&(p, _), old), along) in grads.iter().zip(&old).zip(&along) {
                    let new = old.data.iter().zip(along).map(|(v, d)| v + x * d);
                    let to = env.params[p].as_mut().expect("a root param");
                    to.data.clear();
                    to.data.extend(new);
                }
                loss_at(env)
            };
            let [lo2, lo, hi, hi2] = [at(-2.0 * h)?, at(-h)?, at(h)?, at(2.0 * h)?];
            for (&(p, _), old) in grads.iter().zip(old) {
                env.params[p] = Some(old);
            }
            let (near, far) = ((hi - lo) / (2.0 * h), (hi2 - lo2) / (4.0 * h));
            let slope = (4.0 * near - far) / 3.0;
            let bend = (hi - 2.0 * self.base + lo) / h;
            let bend2 = (hi2 - 2.0 * self.base + lo2) / (2.0 * h);
            let exact: f64 = (grads.iter().zip(&along))
                .flat_map(|((_, g), d)| g.data.iter().zip(d))
                .map(|(g, d)| g * d)
                .sum();
            let scale = size.max(slope.abs());
            let noise = ROUNDING * (self.size + self.base.abs()) / h;
            let bound =
                CLOSE * scale + 3.0 * (near - far).abs() + 3.0 * (2.0 * bend - bend2).abs() + noise;
            // A value such as the square root of 0 has a slope that is not a
            // number, which training shows by itself.
            if !(slope + exact).is_finite() || bound > 1e-2 * scale + 1e-7 {
                continue;
            }
            if (slope - exact).abs() <= bound {
                return Ok(true);
            }
            // A second direction has to say so too.
            if wrong.replace((exact, slope)).is_some() {
                break;
            }
        }
        match wrong {
            Some((exact, slope)) => Err(Wrong::Update {
                param: self.name.into(),
                what: format!(
                    "the gradient of `{}` has the slope {exact:.6e} along a line where the loss \
                     has the slope {slope:.6e}",
                    self.name
                ),
            }),
            None => Ok(false),
        }
    }
}

fn norm(t: &Tensor<f64>) -> f64 {
    t.data.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// The norm of all of `grads` together.
fn norm_of_all(grads: &[Tensor<f64>]) -> f64 {
    grads.iter().map(|g| norm(g).powi(2)).sum::<f64>().sqrt()
}

/// Fails unless each of `got` is within [`CLOSE`] of `size` of `expect`, if
/// that is a number.
fn close(name: &str, what: &str, got: &[f64], expect: &[f64], size: f64) -> Check<()> {
    let off = |(a, b): (&f64, &f64)| {
        let same = a == b || a.is_nan() && b.is_nan();
        let near = (a - b).abs() <= CLOSE * size;
        size.is_finite() && !same && !near
    };
    match got.iter().zip(expect).position(off) {
        None if got.len() == expect.len() => Ok(()),
        i => {
            let i = i.unwrap_or(0);
            Err(Wrong::Update {
                param: name.into(),
                what: format!(
                    "{what} is {:?} for `{name}` and should be {:?}",
                    got.get(i),
                    expect.get(i)
                ),
            })
        }
    }
}

/// Fails if more than a quarter of `got`, what the graphics card gives for
/// `name`, is off by more than 1% of the largest of `expect`. A card rounds in
/// its own way, and Adam turns that into another sign where a gradient is
/// next to nothing.
fn near(name: &str, got: &[f32], expect: &[f32]) -> Result<(), String> {
    let largest = expect.iter().fold(0f32, |m, x| m.max(x.abs()));
    let off = |(a, b): &(&f32, &f32)| {
        let near = a == b || (*a - *b).abs() <= 0.01 * largest;
        !near && !(a.is_nan() && b.is_nan())
    };
    let mut wrong = got.iter().zip(expect).filter(off);
    match (wrong.clone().count() * 4 > expect.len(), wrong.next()) {
        (true, Some((a, b))) => Err(format!(
            "the graphics card gives {a:?} for `{name}` where the interpreter gives {b:?}. Update \
             its driver if there is a newer one"
        )),
        _ => Ok(()),
    }
}

/// Fails unless `got`, what `who` gives for `name`, has the bits of `expect`.
fn same(who: &str, name: &str, got: &[f32], expect: &[f32]) -> Result<(), String> {
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
    let differs = (0..got.len().max(expect.len()))
        .find(|&i| !matches!((got.get(i), expect.get(i)), (Some(&a), Some(&b)) if same(a, b)));
    let Some(i) = differs else { return Ok(()) };
    let show = |v: &[f32]| v.get(i).map_or("nothing".into(), |v| format!("{v:?}"));
    Err(format!(
        "{who} gives {} for `{name}` where the interpreter gives {}",
        show(got),
        show(expect)
    ))
}

/// The names of the f32 outputs and of the persistent tensors of `g`.
fn names(g: &Graph) -> Vec<String> {
    (g.outputs
        .iter()
        .filter(|o| g.ty(o.node).dtype == DType::F32))
    .map(|o| o.name.clone())
    .chain(persistents(g).map(|(p, ..)| match p {
        Persistent::Param(i) => g.params[i as usize].name.clone(),
        Persistent::State(i) => g.states[i as usize].name.clone(),
    }))
    .collect()
}

/// The outputs `outs` of `g` in f32, then its params and states.
fn kept(g: &Graph, env: &Env<f32>, outs: Vec<Tensor<f32>>) -> Vec<Vec<f32>> {
    (outs.into_iter().zip(&g.outputs))
        .filter(|(_, o)| g.ty(o.node).dtype == DType::F32)
        .map(|(t, _)| t.data)
        .chain(persistent_values(g, env))
        .collect()
}

/// The values of the persistent tensors of `g` in `env`, in order.
fn persistent_values(g: &Graph, env: &Env<f32>) -> Vec<Vec<f32>> {
    persistents(g)
        .map(|(p, ..)| match p {
            Persistent::Param(i) => env.params[i as usize]
                .as_ref()
                .expect("a root")
                .data
                .clone(),
            Persistent::State(i) => env.states[i as usize].data.clone(),
        })
        .collect()
}

/// The position of the output `loss`.
fn loss(g: &Graph) -> Check<usize> {
    let at = g.outputs.iter().position(|o| o.name == "loss");
    at.ok_or_else(|| unchecked("the step has no loss"))
}

fn scalar(name: &str, f: &Feed) -> Check<f64> {
    let v = f.scalars.iter().find(|x| x.0 == name).map(|x| x.1);
    v.ok_or_else(|| unchecked(format!("no value for the scalar `{name}`")))
}

/// What the compiled step of `g` reads for `f`.
fn native_feed(g: &Graph, f: &Feed) -> (Vec<Values>, Vec<f32>) {
    let one = |(t, i): (&(String, Tensor<f64>), &frugl_ir::InputInfo)| match i.ty.dtype {
        DType::I32 => Values::I32(t.1.data.iter().map(|&v| v as i32).collect()),
        _ => Values::F32(t.1.data.iter().map(|&v| v as f32).collect()),
    };
    let inputs = f.inputs.iter().zip(&g.inputs).map(one).collect();
    let scalars = g
        .scalars
        .iter()
        .map(|s| scalar(&s.name, f).unwrap_or(0.0) as f32);
    (inputs, scalars.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_storage_type_holds_the_nearest_value() {
        for dtype in [
            DType::F32,
            DType::BF16,
            DType::F16,
            DType::Q8,
            DType::Q4,
            DType::Fp4,
        ] {
            assert_eq!(nearest("w", dtype), Ok(()));
        }
    }

    #[test]
    fn a_check_on_a_card_through_vulkan_is_made_each_time() {
        let options = COptions {
            cache: Some("steps".into()),
            ..COptions::default()
        };
        let on = |device| remembers(Some(&(device, options.clone())));
        assert_eq!(on(Device::Cpu), Some("steps".into()));
        assert_eq!(on(Device::Vulkan), None);
    }

    #[test]
    fn a_card_may_round_but_not_be_wrong() {
        let expect = [1.0, -2.0, 0.0, 4.0, f32::NAN];
        let round = [1.03, -2.0, 0.03, 3.98, f32::NAN];
        assert_eq!(near("w", &round, &expect), Ok(()));
        // One value may have the other sign.
        assert_eq!(near("w", &[1.0, 2.0, 0.0, 4.0, f32::NAN], &expect), Ok(()));
        for wrong in [[0.0; 5], [f32::NAN; 5]] {
            let e = near("w", &wrong, &expect).unwrap_err();
            assert!(e.contains("for `w` where the interpreter gives 1.0"), "{e}");
        }
        assert!(near("loss", &[2.0], &[2.1]).is_err());
    }

    #[test]
    fn a_run_does_not_wait_for_a_check_that_hangs_or_panics() {
        let checking = |done| Checking {
            ready: Arc::new(OnceLock::new()),
            done: Ok(done),
            cache: None,
            inputs: None,
            record: None,
            found: None,
        };
        let (send, done) = sync_channel(1);
        let hangs = checking(done);
        assert_eq!(hangs.wait().unwrap_err(), unchecked(TOO_LONG));
        // Its thread stops too, wherever it is.
        let past = Instant::now().checked_sub(LIMIT).unwrap();
        let clock = Clock(Some(Arc::new(past.into())));
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let like = frugl_plan::fit(&Graph::default(), None, Default::default()).unwrap();
        let late = program(src, Weights::F32, &like, None, &clock);
        assert_eq!(late.unwrap_err(), unchecked(TOO_LONG));
        let (panics, done) = sync_channel(1);
        drop(panics);
        let e = checking(done).wait().unwrap_err();
        assert!(
            matches!(&e, Wrong::Unchecked(e) if e.contains("bug in frugl")),
            "{e}"
        );
        drop(send);
    }

    #[test]
    fn a_mistake_found_now_counts_more_than_a_record() {
        let dir = frugl_codegen_c::new_temp_dir("test").unwrap();
        let passed = Checked {
            gradients: 1,
            trained: 1,
            compiled: true,
            before: false,
        };
        let record = passed::record(&dir, Fnv::default(), 7);
        let wrong = Wrong::Compiled {
            param: "w".into(),
            what: "w differs".into(),
        };
        for (now, counts) in [
            (Some(Err(wrong.clone())), Err(wrong)),
            (Some(Err(unchecked("no compiler"))), Ok(true)),
            (Some(Ok(passed)), Ok(true)),
            (None, Ok(true)),
        ] {
            passed::keep(&record, &passed);
            let (hashed, inputs) = sync_channel(1);
            hashed.send(Some(Fnv::default())).unwrap();
            let (send, done) = sync_channel(1);
            if let Some(now) = now {
                send.send(now).unwrap();
            }
            let mut checking = Checking {
                ready: Arc::new(OnceLock::new()),
                done: Ok(done),
                cache: Some(dir.clone()),
                inputs: Some(inputs),
                record: None,
                found: None,
            };
            checking.look_up(7);
            assert_eq!(checking.wait().map(|c| c.before), counts);
            assert_eq!(record.exists(), counts.is_ok());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The check of a small copy of tiny.frugl with `more` in its train block,
    /// and `alter` changing each update node of a step that the compiler
    /// builds. Fails unless `alter` changed one.
    fn tiny_altered(more: &str, alter: impl Fn(&mut Op) -> bool + Sync) -> Check<Checked> {
        altered(
            include_str!("../../../examples/tiny/tiny.frugl"),
            more,
            alter,
        )
    }

    /// As [`tiny_altered`] for `src`, a tiny.frugl with other lines.
    fn altered(src: &str, more: &str, alter: impl Fn(&mut Op) -> bool + Sync) -> Check<Checked> {
        let line = "  optimizer AdamW(lr = 3e-3, wd = 0.1);";
        assert!(src.contains(line));
        let src = src.replace(line, &format!("{line}\n{more}"));
        let m = frugl_front::shrink(&src, WORK, || true).unwrap();
        let (train, opt) = (m.train.as_ref().unwrap(), m.step.as_ref().unwrap());
        let changed = std::sync::atomic::AtomicBool::new(false);
        let alter = |g: &mut Graph| {
            for n in &mut g.nodes {
                if n.origin.phase == frugl_ir::Phase::Update && alter(&mut n.op) {
                    changed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        };
        let options = step_options(train);
        let plan = |g: &Graph| frugl_plan::fit(g, None, Default::default());
        let done = step(
            &m.graph,
            opt,
            &options,
            Weights::F32,
            None,
            plan,
            &Clock::default(),
            &alter,
        );
        assert!(
            changed.load(std::sync::atomic::Ordering::Relaxed),
            "{more}: nothing changed"
        );
        done
    }

    /// Fails unless the check finds a wrong update.
    fn finds_update(done: Check<Checked>) {
        assert!(matches!(&done, Err(Wrong::Update { .. })), "{done:?}");
    }

    #[test]
    fn the_check_finds_wrong_updates() {
        let right = |_: &mut Op| true;
        tiny_altered("  clip_grad_norm 1.0;\n  accumulate 3;", right).unwrap();
        // Clipping that scales up and does not scale down.
        finds_update(tiny_altered("  clip_grad_norm 1.0;", |op| {
            let min = *op == Op::Binary(BinaryOp::Min);
            if min {
                *op = Op::Binary(BinaryOp::Max);
            }
            min
        }));
        // A sum over 3 batches divided by 2.
        finds_update(tiny_altered("  accumulate 3;", |op| match op {
            Op::Const(v) if *v == 3.0 => {
                *v = 2.0;
                true
            }
            _ => false,
        }));
        // A sum over 3 batches that adds another constant to its targets than
        // the loss of one batch does.
        let mean = "mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V))";
        let tiny = include_str!("../../../examples/tiny/tiny.frugl");
        assert!(tiny.contains(mean));
        let count = "sum(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V) \
                     * batch.mask) / (sum(batch.mask) + 0.7)";
        let counted = tiny.replace(mean, count);
        let plus = |to: f64| {
            altered(&counted, "  accumulate 3;", move |op| match op {
                Op::Const(v) if *v as f32 == 0.7 => {
                    *v = to;
                    true
                }
                _ => false,
            })
        };
        plus(0.7).unwrap();
        finds_update(plus(7.0));
        // The first moment of AdamW that keeps less of its past.
        finds_update(tiny_altered("", |op| match op {
            Op::Const(v) if *v as f32 == 0.9 => {
                *v = 0.8;
                true
            }
            _ => false,
        }));
    }

    #[test]
    fn a_wrong_gradient_has_another_slope() {
        // The loss is the sum of the squares of one param.
        let start = Tensor::new([3], vec![0.5, -1.0, 2.0]);
        let square = |t: &Tensor<f64>| t.data.iter().map(|v| v * v).sum::<f64>();
        let grad = |by: f64| Tensor::new([3], start.data.iter().map(|v| by * v).collect());
        let mut g = Graph::default();
        g.params.push(frugl_ir::ParamInfo {
            name: "w".into(),
            ty: TensorType::new(DType::F32, [3]),
            source: ParamSource::Init(frugl_ir::Init::Zeros),
            stored: None,
        });
        let check = |by: f64| {
            let mut env = Env::<f64>::new(&g, 0);
            env.params[0] = Some(start.clone());
            let slope = Slope {
                name: "w",
                seed: 0,
                base: square(&start),
                size: 1.0,
            };
            let loss = |env: &mut Env<f64>| Ok(square(env.params[0].as_ref().unwrap()));
            slope.check(&[(0, &grad(by))], &mut env, &loss)
        };
        assert_eq!(check(2.0), Ok(true));
        assert_eq!(check(2.001).unwrap_err().param(), Some("w"));
    }
}
