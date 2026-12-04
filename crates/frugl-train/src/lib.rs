//! Training a `.frugl` program in the reference interpreter or with the
//! generated C step.
//!
//! [`Trainer::new`] builds the training step from a compiled [`Module`]: the
//! forward graph, its gradients and the program's own optimizer step for
//! every parameter. It reads the `train` block's data sources as text, one
//! token per character. [`Trainer::run`] then trains for a number of steps
//! on random windows of the first source, and evaluates on the source named
//! in the `eval` clause. [`Trainer::build_c`] and [`Trainer::run_c`] run
//! the same loop with the step compiled to C. A run can start from a
//! [`Checkpoint`] and its result can be saved as one. [`Trainer::sample`]
//! and [`Trainer::sample_c`] generate text with the trained params.

mod checkpoint;
mod data;
mod native;
mod sample;

pub use checkpoint::{Checkpoint, Saved};
pub use data::{Batch, Rng, Vocab, batch, read_text};
pub use native::{COptions, Compiled, default_cache};
pub use sample::Sampling;

use frugl_autodiff::build_template_step;
use frugl_front::{Eval, Module};
use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_ir::{Graph, Leaf, Op, Output};
use std::path::Path;
use std::time::{Duration, Instant};

/// A program ready to train.
pub struct Trainer {
    /// The forward graph, with the outputs `loss` and `logits`, the
    /// logits the loss reads.
    pub fwd: Graph,
    /// The training step: forward, backward and update.
    pub step: Graph,
    pub vocab: Vocab,
    /// The batch shape `[B, T]`.
    pub shape: [usize; 2],
    /// Name and tokens of each data source, the training source first.
    pub sources: Vec<(String, Vec<u32>)>,
    pub eval: Option<Eval>,
    /// The runtime scalar holding the 1-based step number.
    t: String,
    /// Values of the other runtime scalars, such as `lr`.
    values: Vec<(String, f64)>,
    loss: usize,
}

/// The loss after one training step, and the evaluation loss and sample
/// if the step was evaluated.
#[derive(Clone, PartialEq, Debug)]
pub struct Log {
    pub step: u64,
    pub loss: f64,
    pub val: Option<f64>,
    pub sample: Option<String>,
}

/// How to train.
#[derive(Clone, Default, Debug)]
pub struct RunOptions<'a> {
    pub steps: u64,
    /// Seeds the initial params and the batches.
    pub seed: u64,
    /// Start from these params, optimizer state and step instead of the
    /// initial params. The batches continue where that run stopped, so in
    /// f32, training `n` steps and resuming for `m` trains the same as
    /// `n + m`. Checkpoints hold f32, so an f64 run resumes rounded.
    pub resume: Option<&'a Checkpoint>,
    /// Generate text at every evaluation.
    pub sample: Option<&'a Sampling>,
}

impl RunOptions<'_> {
    pub fn new(steps: u64, seed: u64) -> RunOptions<'static> {
        RunOptions {
            steps,
            seed,
            ..RunOptions::default()
        }
    }
}

/// The result of [`Trainer::run`].
pub struct Run<F> {
    pub losses: Vec<f64>,
    /// The trained params and optimizer state.
    pub env: Env<F>,
    /// Time spent in each training step, without evaluation.
    pub times: Vec<Duration>,
}

impl Trainer {
    /// Prepares `module` for training. Data paths are relative to `dir`.
    /// `data` replaces the first data source.
    pub fn new(module: &Module, dir: &Path, data: Option<&Path>) -> Result<Trainer, String> {
        let train = module
            .train
            .as_ref()
            .ok_or("the program has no train block")?;
        let opt = module
            .step
            .as_ref()
            .ok_or("the train block selects no optimizer")?;
        let mut fwd = module.graph.clone();
        let step = build_template_step(&fwd, "loss", &opt.graph)
            .map_err(|e| format!("cannot build the training step: {e}"))?;
        let step = step.graph;
        let loss = step.outputs.iter().position(|o| o.name == "loss").unwrap();
        let t = opt.graph.scalars[0].name.clone();
        for s in &step.scalars {
            if s.name != t && !opt.values.iter().any(|(n, _)| *n == s.name) {
                return Err(format!("no value for the runtime scalar `{}`", s.name));
            }
        }
        let Some(Leaf::Input(i)) = fwd.lookup("idx") else {
            unreachable!("the forward graph reads the batch as `idx`")
        };
        let [b, bt] = fwd.inputs[i as usize].ty.shape[..] else {
            unreachable!("batches are [B, T]")
        };
        let (logits, classes) = fwd
            .nodes
            .iter()
            .filter_map(|n| match n.op {
                Op::SoftmaxXent { classes } => Some((n.args[0], classes)),
                _ => None,
            })
            .min_by_key(|x| x.1)
            .ok_or("the loss has no cross_entropy, so its vocabulary is unknown")?;
        if fwd.outputs.iter().any(|o| o.name == LOGITS) {
            return Err(format!(
                "the forward graph already has an output `{LOGITS}`"
            ));
        }
        fwd.outputs.push(Output {
            name: LOGITS.into(),
            node: logits,
        });

        let mut texts = Vec::new();
        for (k, (name, file)) in train.data.iter().enumerate() {
            let path = match data {
                Some(p) if k == 0 => p.to_path_buf(),
                _ => dir.join(file),
            };
            texts.push((name.clone(), path.display().to_string(), read_text(&path)?));
        }
        let vocab = Vocab::new(texts.iter().map(|x| x.2.as_str()));
        if vocab.len() > classes {
            return Err(format!(
                "the data has {} distinct characters, but the loss has {classes} classes",
                vocab.len()
            ));
        }
        let mut sources = Vec::new();
        for (name, path, text) in texts {
            let tokens = vocab.encode(&text).unwrap();
            if tokens.len() <= bt {
                return Err(format!(
                    "{path}: {} characters, need more than T = {bt}",
                    tokens.len()
                ));
            }
            sources.push((name, tokens));
        }
        Ok(Trainer {
            fwd,
            step,
            vocab,
            shape: [b, bt],
            sources,
            eval: train.eval.clone(),
            t,
            values: opt.values.clone(),
            loss,
        })
    }

    /// Trains in the interpreter for `o.steps` steps from params initialized
    /// with `o.seed` or from a checkpoint, calling `log` after every step.
    /// Batches are random windows of the training text, drawn from a
    /// generator seeded with `o.seed`.
    pub fn run<F: Float>(&self, o: &RunOptions, log: impl FnMut(&Log)) -> Result<Run<F>, String> {
        let env = match o.resume {
            Some(ck) => self.restore(ck)?,
            None => Env::<F>::new(&self.step, o.seed),
        };
        let mut engine = Interp { t: self, env };
        for (name, v) in &self.values {
            set(&self.step, &mut engine.env, name, vec![], &[*v])?;
        }
        let (losses, times) = self.train(&mut engine, o, log)?;
        Ok(Run {
            losses,
            env: engine.env,
            times,
        })
    }

    /// The training loop shared by every engine: the same windows, step
    /// numbers and evaluations for a given seed.
    fn train(
        &self,
        engine: &mut impl Engine,
        o: &RunOptions,
        mut log: impl FnMut(&Log),
    ) -> Result<(Vec<f64>, Vec<Duration>), String> {
        let [b, t] = self.shape;
        let train = &self.sources[0].1;
        let mut rng = Rng(o.seed ^ 0x6A09_E667_F3BC_C908);
        let done = o.resume.map_or(0, |ck| ck.step);
        for _ in 0..done * b as u64 {
            rng.next_u64();
        }
        let mut losses = Vec::new();
        let mut times = Vec::new();
        for k in done + 1..=done + o.steps {
            let starts: Vec<usize> = (0..b).map(|_| rng.below(train.len() - t)).collect();
            let batch = batch(train, t, &starts);
            let start = Instant::now();
            let loss = engine.step(k, &batch)?;
            times.push(start.elapsed());
            losses.push(loss);
            let (val, sample) = match &self.eval {
                Some(e) if k % e.every == 0 => (
                    Some(engine.eval(&self.eval_batches(e))?),
                    o.sample.map(|s| engine.sample(s)).transpose()?,
                ),
                _ => (None, None),
            };
            log(&Log {
                step: k,
                loss,
                val,
                sample,
            });
        }
        Ok((losses, times))
    }

    /// `e.batches` batches of windows spread evenly over the source `e.on`.
    fn eval_batches(&self, e: &Eval) -> Vec<Batch> {
        let [b, t] = self.shape;
        let tokens = &self.sources.iter().find(|s| s.0 == e.on).unwrap().1;
        let rows = e.batches as usize * b;
        (0..e.batches as usize)
            .map(|j| {
                let starts: Vec<usize> = (0..b)
                    .map(|r| (j * b + r) * (tokens.len() - t - 1) / rows)
                    .collect();
                batch(tokens, t, &starts)
            })
            .collect()
    }

    /// The forward graph's environment with the trained params of `env`.
    /// Root params have the same index in the forward and step graphs.
    fn forward_env<F: Float>(&self, env: &Env<F>) -> Env<F> {
        let n = self.fwd.params.len();
        Env {
            params: env.params[..n].to_vec(),
            states: Vec::new(),
            inputs: vec![None; self.fwd.inputs.len()],
            scalars: vec![None; self.fwd.scalars.len()],
        }
    }

    /// Generates text in the interpreter with the trained params of `env`,
    /// the environment of the training step or of the forward graph.
    pub fn sample<F: Float>(&self, env: &Env<F>, s: &Sampling) -> Result<String, String> {
        let g = &self.fwd;
        let shape = self.shape.to_vec();
        let mut fenv = self.forward_env(env);
        let out = g.outputs.iter().position(|o| o.name == LOGITS).unwrap();
        self.decode(s, |batch, pos| {
            set(g, &mut fenv, "idx", shape.clone(), &batch.idx)?;
            set(g, &mut fenv, "tgt", shape.clone(), &batch.tgt)?;
            let outs = eval_graph(g, &mut fenv).map_err(|e| e.0)?;
            let width = *outs[out].shape.last().unwrap();
            Ok(outs[out].data[pos * width..][..width]
                .iter()
                .map(|v| v.to_f64())
                .collect())
        })
    }
}

/// The name of the forward graph's logits output.
const LOGITS: &str = "logits";

/// Runs training steps and evaluations for [`Trainer::train`].
trait Engine {
    /// Runs step `k` (1-based) on `batch` and returns its loss.
    fn step(&mut self, k: u64, batch: &Batch) -> Result<f64, String>;
    /// The mean forward loss over `batches` with the current params.
    fn eval(&mut self, batches: &[Batch]) -> Result<f64, String>;
    /// Text generated with the current params.
    fn sample(&mut self, s: &Sampling) -> Result<String, String>;
}

struct Interp<'a, F> {
    t: &'a Trainer,
    env: Env<F>,
}

impl<F: Float> Engine for Interp<'_, F> {
    fn step(&mut self, k: u64, batch: &Batch) -> Result<f64, String> {
        let (g, env) = (&self.t.step, &mut self.env);
        let shape = self.t.shape.to_vec();
        set(g, env, &self.t.t, vec![], &[k as f64])?;
        set(g, env, "idx", shape.clone(), &batch.idx)?;
        set(g, env, "tgt", shape, &batch.tgt)?;
        let outs = eval_graph(g, env).map_err(|e| e.0)?;
        Ok(outs[self.t.loss].data[0].to_f64())
    }

    fn eval(&mut self, batches: &[Batch]) -> Result<f64, String> {
        let g = &self.t.fwd;
        let shape = self.t.shape.to_vec();
        let mut fenv = self.t.forward_env(&self.env);
        let mut sum = 0.0;
        for batch in batches {
            set(g, &mut fenv, "idx", shape.clone(), &batch.idx)?;
            set(g, &mut fenv, "tgt", shape.clone(), &batch.tgt)?;
            let outs = eval_graph(g, &mut fenv).map_err(|e| e.0)?;
            sum += outs[0].data[0].to_f64();
        }
        Ok(sum / batches.len() as f64)
    }

    fn sample(&mut self, s: &Sampling) -> Result<String, String> {
        self.t.sample(&self.env, s)
    }
}

fn set<F: Float>(
    g: &Graph,
    env: &mut Env<F>,
    name: &str,
    shape: Vec<usize>,
    vals: &[f64],
) -> Result<(), String> {
    env.set(g, name, Tensor::from_f64(shape, vals))
        .map_err(|e| e.0)
}
