//! Generating text with a trained model.

use crate::{Kv, Rng, Saved, Trainer, forward_model};
use frugl_front::Module;
use frugl_interp::round_values;
use frugl_ir::{DType, Graph, Leaf};
use frugl_plan::{Plan, Report, fmt_bytes, prepare, quantizable, store_params};
use frugl_sched::{BufKind, KernelProgram, Target};
use std::borrow::Cow;

/// How a model stores the params it only reads: every param of the models
/// that sample, and the frozen params of a training step. Every op still
/// computes in f32: a param widens to f32 where it is read.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum Weights {
    /// f32, as training keeps the params it updates.
    F32,
    /// bf16, the default: half the memory and half the bytes each token
    /// reads. A weight from a bf16 file, such as most Hugging Face models,
    /// keeps its exact value. An f32 weight is rounded to nearest even.
    #[default]
    Bf16,
    /// q8: the weights of matmuls and the token embedding in blocks of 32
    /// values along the dim that a matmul sums over, with a bf16 scale
    /// and a code from -127 to 127 for each value, 8.5 bits per value. The
    /// other params, such as norm weights, which are small, are bf16.
    Q8,
    /// q4: as q8, with codes from -8 to 7, 4.5 bits per value.
    Q4,
}

impl Weights {
    /// The dtype the params are stored in: the quantized dtype of q8 and
    /// q4, which store some params in bf16.
    pub fn dtype(self) -> DType {
        match self {
            Weights::F32 => DType::F32,
            Weights::Bf16 => DType::BF16,
            Weights::Q8 => DType::Q8,
            Weights::Q4 => DType::Q4,
        }
    }

    /// The weights that the train block `train` keeps its frozen params
    /// in: those that `store DTYPE for frozen` names, or bf16.
    pub fn frozen(train: &frugl_front::Train) -> Weights {
        match train.frozen_dtype {
            Some(d) => Weights::parse(d.name()).expect("the train block checks the dtype"),
            None => Weights::default(),
        }
    }

    /// The weights that `--weights NAME` asks for: `f32`, `bf16`, `q8` or
    /// `q4`.
    pub fn parse(name: &str) -> Option<Weights> {
        match name {
            "f32" => Some(Weights::F32),
            "bf16" => Some(Weights::Bf16),
            "q8" => Some(Weights::Q8),
            "q4" => Some(Weights::Q4),
            _ => None,
        }
    }

    /// The dtype of each param of `graphs`, which share their params, in
    /// models that sample with these weights. q8 and q4 quantize the
    /// params that every graph can read quantized (see
    /// [`frugl_plan::quantizable`]) and store the others in bf16.
    pub(crate) fn dtypes(self, graphs: &[&Graph]) -> Vec<DType> {
        let d = self.dtype();
        let n = graphs[0].params.len();
        if !d.is_quantized() {
            return vec![d; n];
        }
        let mut ok = vec![true; n];
        for g in graphs {
            for (ok, q) in ok.iter_mut().zip(quantizable(g, false)) {
                *ok &= q;
            }
        }
        ok.into_iter()
            .map(|q| if q { d } else { DType::BF16 })
            .collect()
    }
}

/// What to generate.
#[derive(Clone, PartialEq, Debug)]
pub struct Sampling {
    /// The text to continue. With a tokenizer its tokens are those of
    /// `Tokenizer::prompt`: after end-of-text as in llm.c, or with the
    /// tokens that a `tokenizer.json` puts around it, such as Llama 3's
    /// begin-of-text. The prompt can be empty, and then sampling starts
    /// after the token that starts a document.
    pub prompt: String,
    /// How many tokens to generate: characters for text data. With a
    /// tokenizer, sampling stops early at a token that ends a document,
    /// such as end-of-text, and leaves it out.
    pub tokens: usize,
    /// Divides the logits before the softmax. 0 picks the most likely
    /// token every time.
    pub temperature: f64,
    /// Seeds the draws, so the same seed gives the same text.
    pub seed: u64,
}

impl Trainer {
    /// Rounds the values of `params` as the models that sample with
    /// `weights` store them, so that the interpreter, which runs the f32
    /// forward model, computes on the values that they hold. Params that
    /// the program does not have are left as they are.
    pub fn store_weights(&self, params: &mut [Saved], weights: Weights) {
        let dtypes = stored_dtypes(&self.fwd, &self.kv, weights);
        for s in params {
            let Some(p) = self.fwd.params.iter().position(|p| p.name == s.name) else {
                continue;
            };
            s.data = match dtypes[p] {
                DType::F32 => continue,
                DType::BF16 => std::mem::take(&mut s.data).into_bf16(),
                d => round_values(d, std::mem::take(&mut s.data).into_f32()).into(),
            };
        }
    }

    /// Checks that `s` can generate text, so that a caller can find out
    /// before training.
    pub fn check_sampling(&self, s: &Sampling) -> Result<(), String> {
        self.start(s).map(|_| ())
    }

    /// The tokens sampling starts from and the number of tokens it draws
    /// from.
    fn start(&self, s: &Sampling) -> Result<(Vec<u32>, usize), String> {
        if !(s.temperature >= 0.0 && s.temperature.is_finite()) {
            return Err(format!("bad temperature {}", s.temperature));
        }
        match (&self.vocab, &self.tokenizer) {
            (Some(v), _) => {
                let tokens = v
                    .encode(&s.prompt)
                    .map_err(|c| format!("the prompt has {c:?}, which is not in the vocabulary"))?;
                if tokens.is_empty() {
                    return Err("the prompt is empty".into());
                }
                Ok((tokens, v.len()))
            }
            (None, Some(tk)) => {
                let prompt = tk.prompt(&s.prompt).map_err(|c| {
                    format!("the prompt has {c:?}, which the tokenizer has no token for")
                })?;
                // Gemma 3's tokenizer has an image token past the rows of
                // the text model's embedding.
                if let Some(&k) = prompt.iter().find(|&&k| k as usize >= self.classes) {
                    return Err(format!(
                        "the prompt has token {k} ({:?}), but the model has {} tokens",
                        tk.decode(&[k]),
                        self.classes
                    ));
                }
                Ok((prompt, self.classes.min(tk.len())))
            }
            (None, None) => Err(
                "cannot generate text: the model trains on .bin token files, \
                 and has no tokenizer, such as llm.c's gpt2_tokenizer.bin, \
                 to turn their tokens into text"
                    .into(),
            ),
        }
    }

    /// Generates up to `s.tokens` tokens after `s.prompt`. `logits` runs the
    /// model and returns the logits that follow the tokens it was fed. The
    /// model sees at most the last `T` tokens, from position 0. With
    /// `cache`, the model keeps what it computed for the tokens of the
    /// previous call, so while the context still fits, each new token is
    /// fed alone.
    pub(crate) fn decode(
        &self,
        s: &Sampling,
        cache: bool,
        logits: &mut Logits,
    ) -> Result<String, String> {
        let (mut tokens, n) = self.start(s)?;
        let stops: &[u32] = match (&self.vocab, &self.tokenizer) {
            (None, Some(tk)) => &tk.stops,
            _ => &[],
        };
        let t = self.shape[1];
        let mut rng = Rng(s.seed);
        let start = tokens.len();
        // How many tokens, from position 0, the model has seen.
        let mut seen = 0;
        while tokens.len() - start < s.tokens {
            let len = tokens.len();
            let next = cache && len <= t && seen + 1 == len;
            if next && s.temperature == 0.0 {
                // The tokens until the context is full, each fed alone.
                let steps = (s.tokens - (len - start)).min(t + 1 - len);
                let mut stopped = false;
                logits.greedy(tokens[len - 1], len - 1, n, steps, &mut |k| {
                    stopped = stops.contains(&k);
                    if !stopped {
                        tokens.push(k);
                    }
                    !stopped
                })?;
                if stopped {
                    break;
                }
                seen = tokens.len() - 1;
                continue;
            }
            let row = if next {
                logits.logits(Feed::Next(tokens[len - 1], len - 1))?
            } else {
                logits.logits(Feed::Window(&tokens[len.saturating_sub(t)..], 0))?
            };
            // Once the context is longer than T, every token moves the
            // window and so the position of every token in it.
            seen = if len <= t { len } else { 0 };
            let next = pick(&row[..n], s.temperature, &mut rng) as u32;
            if stops.contains(&next) {
                break;
            }
            tokens.push(next);
        }
        let (prompt, new) = tokens.split_at(start);
        Ok(match (&self.vocab, &self.tokenizer) {
            (Some(v), _) => v.decode(new),
            (None, tk) => tk.as_ref().unwrap().decode_after(prompt, new),
        })
    }
}

impl Trainer {
    /// Generates text for every `Sampling` of `s`, up to `rows` of them at
    /// once, with a model that runs `rows` rows at once, each with its own
    /// KV cache. `logits` runs the model and returns the logits of every
    /// row, one after another. Each text is what [`Trainer::decode`]
    /// generates for its `Sampling` alone, from logits that are the same,
    /// with one difference: a row ends when its context is full, where
    /// one row alone goes on with the last `T` tokens.
    pub(crate) fn decode_rows(
        &self,
        s: &[Sampling],
        rows: usize,
        logits: &mut RowLogits,
    ) -> Result<Vec<String>, String> {
        let stops: &[u32] = match (&self.vocab, &self.tokenizer) {
            (None, Some(tk)) => &tk.stops,
            _ => &[],
        };
        let t = self.shape[1];
        let mut texts = Vec::new();
        for group in s.chunks(rows) {
            let mut starts = Vec::new();
            for s in group {
                starts.push(self.start(s)?);
            }
            let n = starts[0].1;
            let mut tokens: Vec<Vec<u32>> = starts.into_iter().map(|s| s.0).collect();
            let prompts: Vec<usize> = tokens.iter().map(Vec::len).collect();
            // The position of each row's first token in the model's window.
            let first: Vec<usize> = prompts.iter().map(|len| len.saturating_sub(t)).collect();
            let mut rngs: Vec<Rng> = group.iter().map(|s| Rng(s.seed)).collect();
            let mut live: Vec<bool> = group.iter().map(|s| s.tokens > 0).collect();
            if !live.contains(&true) {
                texts.extend(group.iter().map(|_| String::new()));
                continue;
            }
            // A row without a text reads one token and is never live.
            let spare = &tokens[0][..1];
            let windows: Vec<&[u32]> = (0..rows)
                .map(|r| tokens.get(r).map_or(spare, |k| &k[first[r]..]))
                .collect();
            let mut feeds: Vec<(u32, usize)> = windows
                .iter()
                .map(|w| (w[w.len() - 1], w.len() - 1))
                .collect();
            let mut out = logits(Feeds::Windows(&windows))?;
            loop {
                let width = out.len() / rows;
                for r in 0..group.len() {
                    if !live[r] {
                        continue;
                    }
                    let row = &out[r * width..][..n];
                    let next = pick(row, group[r].temperature, &mut rngs[r]) as u32;
                    if stops.contains(&next) {
                        live[r] = false;
                        continue;
                    }
                    tokens[r].push(next);
                    let pos = tokens[r].len() - 1 - first[r];
                    live[r] = tokens[r].len() - prompts[r] < group[r].tokens && pos < t;
                    if live[r] {
                        feeds[r] = (next, pos);
                    }
                }
                if !live.contains(&true) {
                    break;
                }
                // A row that has ended is fed its last token again, which
                // writes the same values into the same slot of its cache.
                out = logits(Feeds::Next(&feeds))?;
            }
            for (tokens, start) in tokens.iter().zip(prompts) {
                let (prompt, new) = tokens.split_at(start);
                texts.push(match (&self.vocab, &self.tokenizer) {
                    (Some(v), _) => v.decode(new),
                    (None, tk) => tk.as_ref().unwrap().decode_after(prompt, new),
                });
            }
        }
        Ok(texts)
    }
}

/// The memory of sampling: the models that generate text, planned as a
/// backend runs them, one at a time in one arena.
pub struct SamplePlan {
    /// What each model computes, and its program and plan: the prefill
    /// and next-token models of [`Kv`], or the whole forward model if
    /// there is no KV cache.
    pub models: Vec<(String, KernelProgram, Plan)>,
    /// Why the model has no KV cache, if it has none.
    pub no_kv: Option<String>,
    /// The tokens the model sees at once, its `T`, which the KV cache
    /// holds.
    pub context: usize,
    /// The tokens that the prefill reads at once, if there is a KV cache.
    pub chunk: Option<usize>,
    /// How the params are stored.
    pub weights: Weights,
}

/// Plans the memory of sampling with the model of `module`, scheduled for
/// `target`, with its params stored as `weights`. It reads no data and no
/// weights.
pub fn plan_sampling(
    module: &Module,
    target: Target,
    weights: Weights,
) -> Result<SamplePlan, String> {
    plan(module, target, weights, None)
}

/// As [`plan_sampling`], with a prefill that reads `chunk` tokens at
/// once, as [`Trainer::set_chunk`] sets it.
pub fn plan_sampling_by(
    module: &Module,
    target: Target,
    weights: Weights,
    chunk: usize,
) -> Result<SamplePlan, String> {
    plan(module, target, weights, Some(chunk))
}

fn plan(
    module: &Module,
    target: Target,
    weights: Weights,
    chunk: Option<usize>,
) -> Result<SamplePlan, String> {
    let (fwd, _, kv) = forward_model(&module.graph, chunk)?;
    plan_models(&fwd, &kv, target, weights)
}

/// The graphs that [`plan_sampling`] plans for the model of `module`,
/// with their params as the program declares them.
pub fn sampling_models(module: &Module) -> Result<Vec<Graph>, String> {
    let (fwd, _, kv) = forward_model(&module.graph, None)?;
    let graphs = sampling_graphs(&fwd, &kv).into_iter();
    Ok(graphs.map(|(_, g)| g.clone()).collect())
}

/// Plans the models that sample with the forward graph `fwd` and its
/// graphs `kv`, scheduled for `target`, with params stored as `weights`.
/// [`Trainer::build_sampler`] compiles the same programs with the same
/// plans.
pub(crate) fn plan_models(
    fwd: &Graph,
    kv: &Result<Kv, String>,
    target: Target,
    weights: Weights,
) -> Result<SamplePlan, String> {
    let dtypes = stored_dtypes(fwd, kv, weights);
    let mut models = Vec::new();
    for (what, g) in sampling_graphs(fwd, kv) {
        let g = stored(g, weights, &dtypes);
        let (p, _, plan) = prepare(&g, target).map_err(|e| e.to_string())?;
        models.push((what, p, plan));
    }
    Ok(SamplePlan {
        models,
        no_kv: kv.as_ref().err().cloned(),
        context: context(fwd)[1],
        chunk: kv.as_ref().ok().map(|kv| kv.chunk),
        weights,
    })
}

/// `g` with each param `p` stored as `dtypes[p]`, for sampling with
/// `weights`.
fn stored<'a>(g: &'a Graph, weights: Weights, dtypes: &[DType]) -> Cow<'a, Graph> {
    match weights {
        Weights::F32 => Cow::Borrowed(g),
        _ => Cow::Owned(store_params(g, |p| dtypes[p])),
    }
}

/// The program and plan of the greedy graph of `kv`, with its params
/// stored as [`plan_models`] stores those of the other models. `None` if
/// there is no such graph or it cannot be scheduled.
pub(crate) fn plan_greedy(
    fwd: &Graph,
    kv: &Result<Kv, String>,
    target: Target,
    weights: Weights,
) -> Option<(KernelProgram, Plan)> {
    plan_extra(fwd, kv, kv.as_ref().ok()?.greedy.as_ref()?, target, weights)
}

/// As [`plan_greedy`], for the short prefill of `kv`.
pub(crate) fn plan_short(
    fwd: &Graph,
    kv: &Result<Kv, String>,
    target: Target,
    weights: Weights,
) -> Option<(KernelProgram, Plan)> {
    plan_extra(fwd, kv, kv.as_ref().ok()?.short.as_ref()?, target, weights)
}

fn plan_extra(
    fwd: &Graph,
    kv: &Result<Kv, String>,
    extra: &Graph,
    target: Target,
    weights: Weights,
) -> Option<(KernelProgram, Plan)> {
    let g = stored(extra, weights, &stored_dtypes(fwd, kv, weights));
    let (p, _, plan) = prepare(&g, target).ok()?;
    Some((p, plan))
}

/// The `[B, T]` of the batches of the forward graph `fwd`.
fn context(fwd: &Graph) -> [usize; 2] {
    let Some(Leaf::Input(i)) = fwd.lookup("idx") else {
        unreachable!("the forward graph reads the batch as `idx`")
    };
    let [b, t] = fwd.inputs[i as usize].ty.shape[..] else {
        unreachable!("batches are [B, T]")
    };
    [b, t]
}

/// The graphs that sample with the forward graph `fwd` and its graphs
/// `kv`, and what each computes: the prefill and next-token models of
/// [`Kv`], or the whole forward model if there is no KV cache.
fn sampling_graphs<'a>(fwd: &'a Graph, kv: &'a Result<Kv, String>) -> Vec<(String, &'a Graph)> {
    let [b, t] = context(fwd);
    match kv {
        Ok(kv) => vec![
            (format!("prefill, {} tokens at once", kv.chunk), &kv.prefill),
            ("next token".to_string(), &kv.step),
        ],
        Err(_) => vec![(format!("whole forward model on {b} x {t} tokens"), fwd)],
    }
}

/// How the models that sample with `fwd` and `kv` store each param with
/// `weights`. The forward graph counts too, so that a param that the
/// prefill gathers a chunk of, such as a position embedding, stays bf16
/// as the forward graph reads it.
fn stored_dtypes(fwd: &Graph, kv: &Result<Kv, String>, weights: Weights) -> Vec<DType> {
    let mut graphs: Vec<&Graph> = sampling_graphs(fwd, kv).into_iter().map(|g| g.1).collect();
    graphs.push(fwd);
    weights.dtypes(&graphs)
}

impl SamplePlan {
    /// The bytes of the arena: the persistent memory, which every model
    /// shares, and the largest transient memory.
    pub fn total_bytes(&self) -> u64 {
        let total = |k| self.report(k).total_bytes();
        (0..self.models.len()).map(total).max().unwrap_or(0)
    }

    /// The report that `frugl plan --sample` prints: what the model
    /// keeps, the transient memory of each model, the total and what
    /// `budget` leaves to spare. Fails with the report if it does not fit.
    pub fn text(&self, budget: Option<u64>) -> Result<String, String> {
        let total = self.total_bytes();
        let about = format!("sampling with {}\n", self.about());
        match budget {
            Some(b) if total > b => {
                let mut s = format!(
                    "sampling does not fit: budget {}, planned {}, over by {}\n",
                    fmt_bytes(b),
                    fmt_bytes(total),
                    fmt_bytes(total - b)
                );
                for line in (about + &self.body()).lines() {
                    s += &format!("  {line}\n");
                }
                s += &format!(
                    "  the smallest budget that fits is {} ({total} bytes)",
                    fmt_bytes(total)
                );
                Err(s)
            }
            Some(b) => Ok(format!(
                "{about}{}budget {}: fits, {} to spare\n",
                self.body(),
                fmt_bytes(b),
                fmt_bytes(b - total)
            )),
            None => Ok(format!("{about}{}no budget\n", self.body())),
        }
    }

    /// One line on the memory of sampling: the weights, the KV cache, the
    /// largest memory a model computes in, with the tokens that the prefill
    /// reads at once, and the total.
    pub fn summary(&self) -> String {
        let first = self.report(0);
        let work = (0..self.models.len())
            .map(|k| self.report(k).transient_bytes())
            .max()
            .unwrap_or(0);
        let kv = match self.no_kv {
            Some(_) => "no KV cache".to_string(),
            None => format!(
                "KV cache {} for {} tokens",
                fmt_bytes(first.states_bytes),
                self.context
            ),
        };
        let chunk = (self.chunk).map_or(String::new(), |w| format!(" to read {w} tokens at once"));
        format!(
            "{} weights {}, {kv}, working memory {}{chunk}, {} in all",
            self.weights.dtype(),
            fmt_bytes(first.params_bytes),
            fmt_bytes(work),
            fmt_bytes(self.total_bytes())
        )
    }

    /// The report of model `k`, in the order of [`SamplePlan::models`].
    /// Its persistent memory is that of every model.
    pub fn report(&self, k: usize) -> Report<'_> {
        let (_, p, plan) = &self.models[k];
        Report::new(p, plan).naming_states("KV cache")
    }

    /// The weights and the KV cache, or why there is none.
    fn about(&self) -> String {
        let weights = self.weights_text();
        match &self.no_kv {
            Some(why) => format!(
                "{weights} and no KV cache, so every token runs the whole forward model: {why}"
            ),
            None => format!(
                "{weights} and a KV cache of {} tokens, {} per token",
                self.context,
                fmt_bytes(self.report(0).states_bytes / self.context as u64)
            ),
        }
    }

    /// The dtype of the params, and for q8 and q4 the params kept in bf16.
    fn weights_text(&self) -> String {
        let d = self.weights.dtype();
        let (_, p, _) = &self.models[0];
        let params: Vec<_> = (p.persistent.iter().map(|&b| p.buffer(b)))
            .filter(|b| b.kind == BufKind::Param)
            .collect();
        let kept: Vec<_> = params.iter().filter(|b| b.dtype == DType::BF16).collect();
        if !d.is_quantized() || kept.is_empty() {
            return format!("{d} weights");
        }
        let bytes: u64 = kept.iter().map(|b| b.bytes()).sum();
        format!(
            "{d} weights, {} of {} params ({}) kept in bf16,",
            kept.len(),
            params.len(),
            fmt_bytes(bytes)
        )
    }

    fn body(&self) -> String {
        let line = |what: &str, n: u64, rest: &str| {
            format!("{what:<20} {:>10}  ({n} bytes){rest}\n", fmt_bytes(n))
        };
        let first = self.report(0);
        let split = match self.no_kv {
            Some(_) => format!("  params {}", fmt_bytes(first.params_bytes)),
            None => first.split(),
        };
        let mut s = line("persistent", first.persistent_bytes(), &split);
        for (k, (what, ..)) in self.models.iter().enumerate() {
            s += &format!("{what}:\n{}\n", self.report(k).transient_breakdown(5));
        }
        s + &line("total planned", self.total_bytes(), "")
    }
}

/// What the model is fed to compute the logits of the next token.
#[derive(Copy, Clone, PartialEq, Debug)]
pub enum Feed<'a> {
    /// At most `T` tokens from position 0, of which a model with a KV
    /// cache already holds the first so many. It reads the rest and keeps
    /// what it computed for them. A model without one reads them all.
    Window(&'a [u32], usize),
    /// One token and its position, after the tokens fed before. Only a
    /// model with a KV cache takes it.
    Next(u32, usize),
}

/// A model that predicts the next token. A function from what the model is
/// fed to the logits is one.
pub trait Predict {
    /// Runs the model on what it is fed and gives the logits of the next
    /// token, one for each of its classes.
    fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String>;

    /// Generates up to `steps` tokens at temperature 0 with a model that
    /// keeps a KV cache: feeds `token` at position `pos`, and then each
    /// new token at the position after. The new token is the first most
    /// likely of the first `classes` tokens. `each` gets every new token
    /// and returns false to stop, as at a token that ends the text.
    ///
    /// A model may feed a new token before `each` has seen it. So when
    /// `each` stops, the cache may hold the token it stopped at, in the
    /// position after the last token that it took. Feeding that position
    /// again writes over it, as every step writes its position before it
    /// reads the cache.
    fn greedy(
        &mut self,
        token: u32,
        pos: usize,
        classes: usize,
        steps: usize,
        each: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(), String> {
        greedy_steps(self, token, pos, classes, steps, each)
    }
}

/// [`Predict::greedy`] for any model: each step waits for the logits and
/// takes the token on the host.
pub(crate) fn greedy_steps<M: Predict + ?Sized>(
    model: &mut M,
    mut token: u32,
    pos: usize,
    classes: usize,
    steps: usize,
    each: &mut dyn FnMut(u32) -> bool,
) -> Result<(), String> {
    for pos in pos..pos + steps {
        let row = model.logits(Feed::Next(token, pos))?;
        token = pick(&row[..classes.min(row.len())], 0.0, &mut Rng(0)) as u32;
        if !each(token) {
            break;
        }
    }
    Ok(())
}

impl<F: FnMut(Feed) -> Result<Vec<f64>, String>> Predict for F {
    fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
        self(feed)
    }
}

/// A model that predicts the next token, as the functions that run one
/// get it.
pub type Logits<'a> = dyn Predict + 'a;

/// What a model that runs several rows at once is fed, one entry for each
/// of its rows.
#[derive(Copy, Clone, PartialEq, Debug)]
pub enum Feeds<'a> {
    /// For each row, at most `T` tokens, from position 0. The model keeps
    /// what it computed for them in the row's KV cache.
    Windows(&'a [&'a [u32]]),
    /// For each row, one token and its position, after the tokens that
    /// the row was fed before. Rows can be at different positions.
    Next(&'a [(u32, usize)]),
}

/// Runs a model on what its rows are fed and gives the logits of each
/// row's next token, one row after another.
pub type RowLogits<'a> = dyn FnMut(Feeds) -> Result<Vec<f64>, String> + 'a;

/// Draws a token from the softmax of `logits / temperature`, or takes the
/// first most likely one at temperature 0.
pub(crate) fn pick(logits: &[f64], temperature: f64, rng: &mut Rng) -> usize {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if temperature == 0.0 {
        return logits.iter().position(|&l| l == max).unwrap_or(0);
    }
    let p: Vec<f64> = logits
        .iter()
        .map(|&l| ((l - max) / temperature).exp())
        .collect();
    let mut u = rng.uniform() * p.iter().sum::<f64>();
    for (i, &p) in p.iter().enumerate() {
        if u < p {
            return i;
        }
        u -= p;
    }
    p.iter().rposition(|&p| p > 0.0).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temperature_zero_takes_the_first_largest() {
        let mut rng = Rng(0);
        assert_eq!(pick(&[1.0, 3.0, 3.0, 2.0], 0.0, &mut rng), 1);
    }

    #[test]
    fn draws_follow_the_softmax() {
        let mut rng = Rng(7);
        let logits = [0.0, 2f64.ln(), f64::NEG_INFINITY];
        let mut counts = [0; 3];
        for _ in 0..30_000 {
            counts[pick(&logits, 1.0, &mut rng)] += 1;
        }
        // Probabilities 1/3, 2/3 and 0.
        assert_eq!(counts[2], 0);
        assert!(
            (counts[1] as f64 / 30_000.0 - 2.0 / 3.0).abs() < 0.01,
            "{counts:?}"
        );
    }
}
