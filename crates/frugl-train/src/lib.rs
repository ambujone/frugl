//! Training a `.frugl` program in the reference interpreter or with the
//! generated C step.
//!
//! [`Trainer::new`] builds the training step from a compiled [`Module`]: the
//! forward graph, its gradients and the program's own optimizer step for
//! every parameter. It reads the `train` block's data sources as text, one
//! token per character. [`Trainer::run`] then trains for a number of steps
//! on random windows of the first source, and evaluates on the source named
//! in the `eval` clause. [`Trainer::build_c`] and [`Trainer::run_c`] run
//! the same loop with the step compiled to C.

mod data;
mod native;

pub use data::{Batch, Rng, Vocab, batch, read_text};
pub use native::{COptions, Compiled, default_cache};

use frugl_autodiff::build_template_step;
use frugl_front::{Eval, Module};
use frugl_interp::{Env, Float, Tensor, eval_graph, eval_nodes};
use frugl_ir::{Graph, Leaf, NodeId, Op};
use std::path::Path;
use std::time::{Duration, Instant};

/// A program ready to train.
pub struct Trainer {
    /// The forward graph, with the output `loss`.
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
    /// The logits the loss reads, used for sampling.
    logits: NodeId,
    classes: usize,
}

/// The loss after one training step, and the evaluation loss if the step
/// was evaluated.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Log {
    pub step: u64,
    pub loss: f64,
    pub val: Option<f64>,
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
        let fwd = module.graph.clone();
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
            logits,
            classes,
        })
    }

    /// Trains in the interpreter for `steps` steps from params initialized
    /// with `seed`, calling `log` after every step. Batches are random
    /// windows of the training text, drawn from a generator seeded with
    /// `seed`.
    pub fn run<F: Float>(
        &self,
        steps: u64,
        seed: u64,
        log: impl FnMut(&Log),
    ) -> Result<Run<F>, String> {
        let mut engine = Interp {
            t: self,
            env: Env::<F>::new(&self.step, seed),
        };
        for (name, v) in &self.values {
            set(&self.step, &mut engine.env, name, vec![], &[*v])?;
        }
        let (losses, times) = self.train(&mut engine, steps, seed, log)?;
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
        steps: u64,
        seed: u64,
        mut log: impl FnMut(&Log),
    ) -> Result<(Vec<f64>, Vec<Duration>), String> {
        let [b, t] = self.shape;
        let train = &self.sources[0].1;
        let mut rng = Rng(seed ^ 0x6A09_E667_F3BC_C908);
        let mut losses = Vec::new();
        let mut times = Vec::new();
        for k in 1..=steps {
            let starts: Vec<usize> = (0..b).map(|_| rng.below(train.len() - t)).collect();
            let batch = batch(train, t, &starts);
            let start = Instant::now();
            let loss = engine.step(k, &batch)?;
            times.push(start.elapsed());
            losses.push(loss);
            let val = match &self.eval {
                Some(e) if k % e.every == 0 => Some(engine.eval(&self.eval_batches(e))?),
                _ => None,
            };
            log(&Log { step: k, loss, val });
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

    /// Greedily decodes `n` characters after `prompt` with the trained
    /// params of `env`. The model sees at most the last `T` characters.
    pub fn sample<F: Float>(&self, env: &Env<F>, prompt: &str, n: usize) -> Result<String, String> {
        let g = &self.fwd;
        let [b, t] = self.shape;
        let mut tokens = self
            .vocab
            .encode(prompt)
            .map_err(|c| format!("the prompt has {c:?}, which is not in the vocabulary"))?;
        if tokens.is_empty() {
            return Err("the prompt is empty".into());
        }
        let mut fenv = self.forward_env(env);
        set(g, &mut fenv, "tgt", vec![b, t], &vec![0.0; b * t])?;
        let start = tokens.len();
        for _ in 0..n {
            let ctx = &tokens[tokens.len().saturating_sub(t)..];
            let mut idx = vec![0.0; b * t];
            for (i, &k) in ctx.iter().enumerate() {
                idx[i] = k as f64;
            }
            set(g, &mut fenv, "idx", vec![b, t], &idx)?;
            let vals = eval_nodes(g, &fenv).map_err(|e| e.0)?;
            let logits = &vals[self.logits.index()];
            let width = *logits.shape.last().unwrap();
            let row = &logits.data[(ctx.len() - 1) * width..][..self.classes];
            let best = (0..self.vocab.len())
                .max_by(|&i, &j| row[i].to_f64().total_cmp(&row[j].to_f64()))
                .unwrap();
            tokens.push(best as u32);
        }
        Ok(self.vocab.decode(&tokens[start..]))
    }
}

/// Runs training steps and evaluations for [`Trainer::train`].
trait Engine {
    /// Runs step `k` (1-based) on `batch` and returns its loss.
    fn step(&mut self, k: u64, batch: &Batch) -> Result<f64, String>;
    /// The mean forward loss over `batches` with the current params.
    fn eval(&mut self, batches: &[Batch]) -> Result<f64, String>;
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
