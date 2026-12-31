//! Generating text with a trained model.

use crate::native::in_parallel;
use crate::{
    Draw, Kv, LOGITS, Placed, Rng, Saved, Source, Tokenizer, Trainer, Vocab, forward_model, places,
};
use frugl_front::Module;
use frugl_interp::round_values;
use frugl_ir::{DType, Graph, Leaf, TensorType};
use frugl_plan::{Plan, Report, cache_tables, fmt_bytes, prepare, quantizable, store_params};
use frugl_sched::{ALIGN, BufKind, KernelBody, KernelProgram, Table, Target};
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
    /// f16, for a GPU with tensor cores: cuBLAS multiplies by f16 weights
    /// as they are stored, where it has to unpack bf16 ones first. Every
    /// weight is rounded to nearest even. f16 holds three more bits than
    /// bf16 but only magnitudes from 2^-24 to 65504, so a weight below
    /// 2^-14 keeps fewer bits and one above 65504 does not fit.
    F16,
    /// q8: the weights of matmuls and the token embedding in blocks of 32
    /// values along the dim that a matmul sums over, with a bf16 scale
    /// and a code from -127 to 127 for each value, 8.5 bits per value. The
    /// other params, such as norm weights, which are small, are bf16.
    Q8,
    /// q4: as q8, with codes from -8 to 7, 4.5 bits per value.
    Q4,
    /// ternary: for a model whose weights are 0 and one size with either
    /// sign, in blocks of 128 values with an f16 scale, 2.125 bits per
    /// value. It holds such weights exactly, so the other params stay f32.
    Ternary,
}

impl Weights {
    /// The dtype the params are stored in: the quantized dtype of q8 and
    /// q4, which store some params in bf16.
    pub fn dtype(self) -> DType {
        match self {
            Weights::F32 => DType::F32,
            Weights::Bf16 => DType::BF16,
            Weights::F16 => DType::F16,
            Weights::Q8 => DType::Q8,
            Weights::Q4 => DType::Q4,
            Weights::Ternary => DType::Ternary,
        }
    }

    /// The dtype of the params that quantized weights leave alone.
    pub(crate) fn others(self) -> DType {
        match self {
            Weights::Ternary => DType::F32,
            _ => DType::BF16,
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

    /// The weights of program `module`: those of its train block's `store
    /// DTYPE for frozen`, or bf16. Training stores the frozen params so, and
    /// the models that sample every param, unless `--weights` says
    /// otherwise.
    pub fn of(module: &Module) -> Weights {
        module
            .train
            .as_ref()
            .map_or_else(Weights::default, Weights::frozen)
    }

    /// The weights that `--weights NAME` asks for: `f32`, `bf16`, `f16`,
    /// `q8`, `q4` or `ternary`.
    pub fn parse(name: &str) -> Option<Weights> {
        use Weights::{Bf16, F16, F32, Q4, Q8, Ternary};
        let all = [F32, Bf16, F16, Q8, Q4, Ternary];
        all.into_iter().find(|w| w.dtype().name() == name)
    }

    /// The dtype of each param of `graphs`, which share their params, in
    /// models that sample with these weights. q8, q4 and ternary quantize the
    /// params that every graph can read quantized (see
    /// [`frugl_plan::quantizable`]) and store the others as [`Self::others`].
    /// The params of `fp4 for` are in fp4 with all weights, if every graph can
    /// read them so.
    pub(crate) fn dtypes(self, graphs: &[&Graph]) -> Vec<DType> {
        let d = self.dtype();
        let n = graphs[0].params.len();
        let mut ok = vec![true; n];
        for g in graphs {
            for (ok, q) in ok.iter_mut().zip(quantizable(g, d, false)) {
                *ok &= q;
            }
        }
        (ok.into_iter().zip(&graphs[0].params))
            .map(|(q, p)| match p.stored {
                Some(DType::F32) => DType::F32,
                Some(DType::Fp4) if q => DType::Fp4,
                _ if !d.is_quantized() => d,
                own if q => own.unwrap_or(d),
                _ => self.others(),
            })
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

/// A [`Sampling`] whose prompt is tokens, such as those of a chat
/// template. Sampling reads them as they are and needs no tokenizer.
#[derive(Clone, PartialEq, Debug)]
pub struct TokenSampling {
    /// The tokens to continue: at least one, each below the number of
    /// tokens of the model.
    pub prompt: Vec<u32>,
    /// How many tokens to generate at most.
    pub tokens: usize,
    /// As [`Sampling::temperature`].
    pub temperature: f64,
    /// As [`Sampling::seed`].
    pub seed: u64,
    /// The tokens that end the text: generating stops at the first one it
    /// draws and leaves it out. A reply stops at those of
    /// [`crate::Template::stops`].
    pub stops: Vec<u32>,
    /// Whether to add up how likely each token was, which takes some time.
    pub logprob: bool,
}

/// The tokens generated after a prompt, and why they ended.
#[derive(Clone, PartialEq, Debug)]
pub struct Sampled {
    /// The new tokens, without the token that ended them.
    pub tokens: Vec<u32>,
    /// Why they ended.
    pub stop: Stop,
    /// The sum of the log probabilities of the tokens, before the
    /// temperature, or 0 without [`TokenSampling::logprob`].
    pub logprob: f64,
}

/// Why generating ended.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Stop {
    /// The model drew this token, one of the tokens that end the text.
    Token(u32),
    /// As many tokens as asked for, or the context was full.
    Length,
}

impl Trainer {
    /// Rounds the values of `params` as the models that sample with
    /// `weights` store them, so that the interpreter, which runs the f32
    /// forward model, computes on the values that they hold. Params that
    /// the program does not have are left as they are. Fails at values that
    /// ternary does not hold.
    pub fn store_weights(&self, params: &mut [Saved], weights: Weights) -> Result<(), String> {
        let dtypes = stored_dtypes(&self.fwd, &self.kv, weights);
        for s in params {
            let Some(p) = self.fwd.params.iter().position(|p| p.name == s.name) else {
                continue;
            };
            s.data = match dtypes[p] {
                DType::F32 => continue,
                DType::BF16 => std::mem::take(&mut s.data).into_bf16(),
                d => {
                    let x = std::mem::take(&mut s.data).into_f32();
                    let stored = round_values(d, x.clone());
                    if d == DType::Ternary && stored != x {
                        return Err(crate::checkpoint::not_ternary(&s.name));
                    }
                    stored.into()
                }
            };
        }
        Ok(())
    }

    /// What to continue without a prompt: the question of the first line of
    /// `lines` data or else the first character of a text.
    pub fn first_prompt(&self) -> String {
        match (&self.vocab, &self.sources[0].1) {
            (Some(v), Source::Tokens(k)) => v.decode(&[k.get(0)]),
            (Some(v), Source::Lines(all)) => {
                let (tokens, marks) = &all.rows[0];
                let start = marks.iter().position(|&m| m).unwrap_or(0);
                v.decode(&tokens[..start])
            }
            _ => String::new(),
        }
    }

    /// Checks that `s` can generate text, so that a caller can find out
    /// before training.
    pub fn check_sampling(&self, s: &Sampling) -> Result<(), String> {
        self.start(s).map(|_| ())
    }

    /// Checks that the logits that the loss reads give the token after any
    /// text, which sampling draws from.
    pub fn check_logits(&self) -> Result<(), String> {
        check_logits(&self.fwd, &self.kv)
    }

    /// How many rows lie between the logits of a token and those of the next
    /// in the output of [`Trainer::fwd`], for a program that runs it to
    /// predict. Fails if the logits do not give the next token.
    pub fn logits_stride(&self) -> Result<usize, String> {
        stride(&self.fwd)
    }

    /// The tokens sampling starts from, and what turns the tokens it draws
    /// into text.
    pub(crate) fn start(&self, s: &Sampling) -> Result<(Vec<u32>, Text<'_>), String> {
        self.check_logits()?;
        check_temperature(s.temperature)?;
        match (&self.vocab, &self.tokenizer) {
            (Some(v), _) => {
                let tokens = v
                    .encode(&s.prompt)
                    .map_err(|c| format!("the prompt has {c:?}, which is not in the vocabulary"))?;
                if tokens.is_empty() {
                    return Err("the prompt is empty".into());
                }
                Ok((tokens, Text::Vocab(v)))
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
                Ok((prompt, Text::Tokenizer(tk)))
            }
            (None, None) => Err(
                "cannot generate text: the model trains on .bin token files, \
                 and has no tokenizer, such as llm.c's gpt2_tokenizer.bin, \
                 to turn their tokens into text"
                    .into(),
            ),
        }
    }

    /// Checks that sampling can continue the tokens of `s`.
    fn check_tokens(&self, s: &TokenSampling) -> Result<(), String> {
        check_temperature(s.temperature)?;
        if s.prompt.is_empty() {
            return Err("the prompt has no tokens".into());
        }
        if let Some(&k) = s.prompt.iter().find(|&&k| k as usize >= self.classes) {
            return Err(format!(
                "the prompt has token {k}, but the model has {} tokens",
                self.classes
            ));
        }
        Ok(())
    }

    /// The number of tokens that sampling draws from, and the tokens that
    /// end a document, where it stops.
    pub(crate) fn draws(&self) -> (usize, &[u32]) {
        match (&self.vocab, &self.tokenizer) {
            (Some(v), _) => (v.len(), &self.stops),
            (None, Some(tk)) => (self.classes.min(tk.len()), &tk.stops),
            (None, None) => (self.classes, &[]),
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
        if self.draft.is_some() {
            let (text, n, passes) = self.decode_blocks(s, logits)?;
            eprintln!("note: the model wrote {n} tokens in {passes} passes");
            return Ok(text);
        }
        let (mut tokens, text) = self.start(s)?;
        let (n, stops) = self.draws();
        let t = self.shape[1];
        let mut rng = Rng(s.seed);
        let start = tokens.len();
        // How many tokens, from position 0, the model has seen.
        let mut seen = 0;
        while tokens.len() - start < s.tokens {
            let len = tokens.len();
            let next = cache && len <= t && seen + 1 == len;
            if next {
                // The tokens until the context is full, each fed alone.
                let steps = (s.tokens - (len - start)).min(t + 1 - len);
                let draw = Draw::new(s.temperature, steps);
                let mut stopped = false;
                let last = tokens[len - 1];
                logits.steps(last, len - 1, n, &draw, &mut rng, steps, &mut |k| {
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
            let row = logits.logits(Feed::Window(&tokens[len.saturating_sub(t)..], 0))?;
            // Once the context is longer than T, every token moves the
            // window and so the position of every token in it.
            seen = if len <= t { len } else { 0 };
            check_numbers(&row[..n])?;
            let next = pick(&row[..n], s.temperature, &mut rng) as u32;
            if stops.contains(&next) {
                break;
            }
            tokens.push(next);
        }
        let (prompt, new) = tokens.split_at(start);
        Ok(text.decode(prompt, new))
    }
}

impl Trainer {
    /// Generates tokens for every `TokenSampling` of `s`, up to `rows` of
    /// them at once, with a model that runs `rows` rows at once, each with
    /// its own KV cache. `next` runs the model. Each row draws what
    /// [`Trainer::decode`] draws for its prompt alone, from logits that are
    /// the same, with one difference: a row ends when its context is full,
    /// where one row alone goes on with the last `T` tokens. Gives `each`
    /// the tokens of each group of `rows` rows as soon as they are done, in
    /// the order of `s`, and stops at its first error. The start that a group
    /// shares with the group before it is still in the caches and is not read
    /// again.
    pub(crate) fn decode_rows(
        &self,
        s: &[TokenSampling],
        rows: usize,
        next: &mut RowDraws,
        each: &mut Each,
    ) -> Result<(), String> {
        for s in s {
            self.check_tokens(s)?;
        }
        let n = self.draws().0;
        let t = self.shape[1];
        // A recurrent state and a window of the last tokens cannot go back.
        let recurrent = self.kv.as_ref().is_ok_and(|kv| kv.recurrent);
        let goes_back = !self.in_turn() && !recurrent && !self.has_window();
        // The start of the prompts of the last group, which each cache holds.
        let mut held: &[u32] = &[];
        for group in s.chunks(rows) {
            let start = (group[1..].iter()).fold(&group[0].prompt[..], |start, s| {
                &start[..shared(start, &s.prompt)]
            });
            let shortest = group.iter().map(|s| s.prompt.len()).min().unwrap_or(1);
            let from = shared(held, start).min(shortest - 1);
            let fits = group.iter().all(|s| s.prompt.len() <= t && s.tokens > 0);
            let from = if fits { from } else { 0 };
            held = if fits && goes_back { start } else { &[] };
            let mut tokens: Vec<Vec<u32>> = group.iter().map(|s| s.prompt.clone()).collect();
            let prompts: Vec<usize> = tokens.iter().map(Vec::len).collect();
            // The position of each row's first token in the model's window.
            let first: Vec<usize> = prompts.iter().map(|len| len.saturating_sub(t)).collect();
            let mut rngs: Vec<Rng> = group.iter().map(|s| Rng(s.seed)).collect();
            // The rows that still draw, in order.
            let mut live: Vec<usize> = (0..group.len()).filter(|&r| group[r].tokens > 0).collect();
            let mut stop = vec![Stop::Length; group.len()];
            let mut logprobs = vec![0.0; group.len()];
            if live.is_empty() {
                let empty = |stop| Sampled {
                    tokens: Vec::new(),
                    stop,
                    logprob: 0.0,
                };
                each(stop.into_iter().map(empty).collect())?;
                continue;
            }
            // A row without a prompt reads that of the last row and is never live.
            let windows: Vec<(&[u32], usize)> = (0..rows)
                .map(|r| r.min(group.len() - 1))
                .map(|r| (&tokens[r][first[r]..], from))
                .collect();
            // The draw of the next token of each live row and its temperature.
            // A row at temperature 0 draws nothing.
            let mut uniform = |live: &[usize]| -> Vec<(f64, f64)> {
                let draw = |&r: &usize| match group[r].temperature {
                    0.0 => (0.0, 0.0),
                    t => (rngs[r].uniform(), t),
                };
                live.iter().map(draw).collect()
            };
            let mut draws = uniform(&live);
            let mut out = next(Feeds::Windows(&windows), &[])?;
            // The windows give the logits of every row.
            let mut given: Vec<usize> = live.clone();
            let mut of = rows;
            loop {
                let picked = match &out {
                    Next::Tokens(t) => t.iter().map(|&t| (t, 0.0)).collect(),
                    Next::Logits(out) => {
                        let width = out.len() / of;
                        for &at in &given {
                            check_numbers(&out[at * width..][..n])?;
                        }
                        let mut picked = vec![(0, 0.0); live.len()];
                        let tasks = (picked.iter_mut().zip(&live))
                            .zip(given.iter().zip(&draws))
                            .map(|((p, &r), (&at, &draw))| {
                                (p, &out[at * width..][..n], group[r].logprob, draw)
                            });
                        type Task<'a> = (&'a mut (u32, f64), &'a [f64], bool, (f64, f64));
                        let draw = |(p, row, wants, (u, temperature)): Task| {
                            let next = pick_at(row, temperature, u);
                            let logprob = if wants { logprob(row, next) } else { 0.0 };
                            *p = (next as u32, logprob);
                        };
                        match live.len() * n < PARALLEL {
                            true => tasks.for_each(draw),
                            false => in_parallel(tasks, draw),
                        }
                        picked
                    }
                };
                let mut feeds = Vec::with_capacity(live.len());
                for (&r, (next, logprob)) in live.iter().zip(picked) {
                    if group[r].stops.contains(&next) {
                        stop[r] = Stop::Token(next);
                        continue;
                    }
                    tokens[r].push(next);
                    logprobs[r] += logprob;
                    let pos = tokens[r].len() - 1 - first[r];
                    if tokens[r].len() - prompts[r] < group[r].tokens && pos < t {
                        feeds.push((r, next, pos));
                    }
                }
                if feeds.is_empty() {
                    break;
                }
                live = feeds.iter().map(|f| f.0).collect();
                (given, of) = ((0..live.len()).collect(), live.len());
                draws = uniform(&live);
                // The model draws only what it can: at a temperature above 0
                // and without the probability of the token.
                let draws_all =
                    (live.iter().zip(&draws)).all(|(&r, d)| d.1 > 0.0 && !group[r].logprob);
                let may = if draws_all { &draws[..] } else { &[] };
                out = next(Feeds::Live(&feeds), may)?;
            }
            let ends = stop.into_iter().zip(logprobs);
            let rows = tokens.into_iter().zip(prompts).zip(ends);
            let done = rows.map(|((mut tokens, start), (stop, logprob))| Sampled {
                tokens: tokens.split_off(start),
                stop,
                logprob,
            });
            each(done.collect())?;
        }
        Ok(())
    }

    /// As [`Trainer::decode_rows`], one after another with a model of one
    /// row. Without a `cache` it reads the whole text again for each token.
    pub(crate) fn decode_in_turn(
        &self,
        s: &[TokenSampling],
        cache: bool,
        logits: &mut Logits,
        each: &mut Each,
    ) -> Result<(), String> {
        let mut text = Vec::new();
        let mut row = |feeds: Feeds| {
            let (token, pos) = match feeds {
                Feeds::Windows(w) if cache => {
                    return logits.logits(Feed::Window(w[0].0, w[0].1));
                }
                Feeds::Windows(w) => {
                    text = w[0].0.to_vec();
                    return logits.logits(Feed::Window(&text, 0));
                }
                Feeds::Next(n) => n[0],
                Feeds::Live(l) => (l[0].1, l[0].2),
            };
            if cache {
                return logits.logits(Feed::Next(token, pos));
            }
            text.truncate(pos);
            text.push(token);
            logits.logits(Feed::Window(&text, 0))
        };
        self.decode_rows(s, 1, &mut |f, _| row(f).map(Next::Logits), each)
    }

    /// The texts that `rows` generates for the prompts of `s`, which it
    /// gets as tokens.
    pub(crate) fn texts(
        &self,
        s: &[Sampling],
        rows: impl FnOnce(&[TokenSampling], &mut Each) -> Result<(), String>,
    ) -> Result<Vec<String>, String> {
        let stops = self.draws().1;
        let (mut all, mut texts) = (Vec::new(), Vec::new());
        for s in s {
            let (prompt, text) = self.start(s)?;
            all.push(TokenSampling {
                prompt,
                tokens: s.tokens,
                temperature: s.temperature,
                seed: s.seed,
                stops: stops.to_vec(),
                logprob: false,
            });
            texts.push(text);
        }
        let mut sampled = Vec::new();
        rows(&all, &mut |group| {
            sampled.extend(group);
            Ok(())
        })?;
        let rows = all.iter().zip(texts).zip(sampled);
        Ok(rows
            .map(|((s, text), new)| text.decode(&s.prompt, &new.tokens))
            .collect())
    }
}

impl Trainer {
    /// The model that reads one token at a time in a page and gives the logits
    /// after it, in at most `limit` bytes. It has the params of `step`, the
    /// program that trains there, as that stores them. If they do not fit, the
    /// page holds the experts that it used last.
    pub fn plan_for_page(&self, step: &KernelProgram, limit: u64) -> Result<SamplePlan, String> {
        let kv = self.kv.as_ref().map_err(Clone::clone)?;
        let params: Vec<DType> = (step.persistent.iter().map(|&b| step.buffer(b)))
            .filter(|b| b.kind == BufKind::Param)
            .map(|b| b.dtype)
            .collect();
        let g = store_params(&kv.step, |p| params[p]);
        let (p, _, plan) = prepare(&g, Target::Gpu).map_err(|e| e.to_string())?;
        let whole = SamplePlan {
            models: vec![("next token".into(), p, plan)],
            no_kv: None,
            context: context(&self.fwd)[1],
            classes: 0,
            chunk: None,
            weights: Weights::default(),
            target: Target::Gpu,
        };
        let plan = match whole.total_bytes() <= limit {
            true => whole,
            false => whole.with_tables(limit)?.unwrap_or(whole),
        };
        let p = &plan.models[0].1;
        for t in frugl_plan::tables(p)
            .iter()
            .filter(|t| p.host.contains(&t.buf))
        {
            let b = p.buffer(t.buf);
            let bytes = b.dtype.bytes(t.elems);
            if bytes % 4 != 0 {
                return Err(format!(
                    "a matrix of `{}` has {bytes} bytes and a page copies 4 at a time: give it a \
                     multiple of 64 values",
                    b.name
                ));
            }
        }
        plan.text(Some(limit)).map(|_| plan)
    }
}

/// The memory of sampling: the models that generate text, planned as a
/// backend runs them, one at a time in one arena.
#[derive(Clone)]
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
    /// The tokens that the model gives logits for.
    pub classes: usize,
    /// The tokens that the prefill reads at once, if there is a KV cache.
    pub chunk: Option<usize>,
    /// How the params are stored.
    pub weights: Weights,
    /// What the models are scheduled for.
    pub target: Target,
}

/// Plans the memory of sampling with the model of `module`, scheduled for
/// `target`, with its params stored as `weights`. It reads no data and no
/// weights.
pub fn plan_sampling(
    module: &Module,
    target: Target,
    weights: Weights,
) -> Result<SamplePlan, String> {
    let (fwd, _, kv) = forward_model(module, None, DType::F32)?;
    plan_models(&fwd, &kv, target, weights)
}

/// As [`plan_sampling`], with a prefill that reads `chunk` tokens at
/// once and a KV cache stored as `cache`, as [`Trainer::set_kv`] sets
/// them.
pub fn plan_sampling_by(
    module: &Module,
    target: Target,
    weights: Weights,
    chunk: usize,
    cache: DType,
) -> Result<SamplePlan, String> {
    let (fwd, _, kv) = forward_model(module, Some(chunk), cache)?;
    plan_models(&fwd, &kv, target, weights)
}

/// The experts of a sampler that stay on the disk (see
/// [`Trainer::sampling_memory`]).
#[derive(Copy, Clone, Debug)]
pub struct OnTheDisk {
    /// How many the memory holds, of how many.
    pub held: usize,
    pub of: usize,
    /// The bytes of one.
    pub bytes: u64,
    /// How many each step with a token of each row picks at most.
    pub picks: usize,
}

impl OnTheDisk {
    /// What the step `p` of a sampler leaves there.
    pub(crate) fn of(p: &KernelProgram) -> Option<OnTheDisk> {
        let tables: Vec<Table> = match p.keeps_experts() {
            true => p.host.iter().filter_map(|&b| p.table(b)).collect(),
            false => return None,
        };
        let first = tables.first()?;
        let picks = p.kernels.iter().map(|k| match &k.body {
            KernelBody::Gemm(g) if g.b.buf == first.buf => {
                g.batch.min(g.pick.map_or(0, |i| i.bound))
            }
            _ => 0,
        });
        Some(OnTheDisk {
            held: p.cache,
            of: first.count,
            bytes: (tables.iter().map(|t| p.buffer(t.buf).dtype.bytes(t.elems))).sum(),
            picks: picks.sum(),
        })
    }
}

impl Trainer {
    /// The plan of the models that [`Trainer::build_sampler`] builds for the
    /// CPU, with every weight in memory.
    pub fn sampling_plan(&self, weights: Weights) -> Result<SamplePlan, String> {
        plan_models(&self.fwd, &self.kv, Target::Cpu, weights)
    }
}

/// The graphs that [`plan_sampling`] plans for the model of `module`,
/// with their params as the program declares them.
pub fn sampling_models(module: &Module) -> Result<Vec<Graph>, String> {
    let (fwd, _, kv) = forward_model(module, None, DType::F32)?;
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
    check_logits(fwd, kv)?;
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
        classes: (fwd.output(LOGITS))
            .and_then(|l| fwd.ty(l).shape.last().copied())
            .unwrap_or(0),
        chunk: kv.as_ref().ok().map(|kv| kv.chunk),
        weights,
        target,
    })
}

/// `g` with each param `p` stored as `dtypes[p]`, for sampling with
/// `weights`.
pub(crate) fn stored<'a>(g: &'a Graph, weights: Weights, dtypes: &[DType]) -> Cow<'a, Graph> {
    match weights {
        Weights::F32 => Cow::Borrowed(g),
        _ => Cow::Owned(store_params(g, |p| dtypes[p])),
    }
}

/// The program and plan of the graph `extra` of `kv`, with its params stored
/// as [`plan_models`] stores those of the other models. `None` if there is no
/// such graph or it cannot be scheduled.
pub(crate) fn plan_extra(
    fwd: &Graph,
    kv: &Result<Kv, String>,
    extra: impl Fn(&Kv) -> Option<&Graph>,
    target: Target,
    weights: Weights,
) -> Option<(KernelProgram, Plan)> {
    let extra = extra(kv.as_ref().ok()?)?;
    let g = stored(extra, weights, &stored_dtypes(fwd, kv, weights));
    let (p, _, plan) = prepare(&g, target).ok()?;
    Some((p, plan))
}

/// Checks that sampling can read the logits of the forward graph `fwd`: with
/// the graphs `kv`, or else as [`stride`] says.
fn check_logits(fwd: &Graph, kv: &Result<Kv, String>) -> Result<(), String> {
    match kv {
        Ok(_) => Ok(()),
        Err(_) => stride(fwd).map(|_| ()),
    }
}

/// Why a program that trains on columns has no logits to sample from.
pub const NO_TEXT: &str = "the program reads `columns`, so its model writes no text. \
     `frugl export` writes its params for other programs";

/// How many rows lie between the logits of a token and those of the next in
/// the output of the forward graph `fwd`, as [`places::stride`] finds it.
/// Fails if there is not one row for each token of a batch or if they are in
/// another order.
pub(crate) fn stride(fwd: &Graph) -> Result<usize, String> {
    // A program that reads columns may have a param `idx`.
    if !matches!(fwd.lookup("idx"), Some(Leaf::Input(_))) {
        return Err(NO_TEXT.into());
    }
    let [b, t] = context(fwd);
    let logits = fwd
        .output(LOGITS)
        .expect("the forward graph gives its logits");
    let ty = fwd.ty(logits);
    let why = match rows(ty) == b * t {
        true => match places::stride(fwd, logits, [b, t]) {
            Some(n) => return Ok(n),
            None => "which are not in the order of",
        },
        false => "which are not one row for each of",
    };
    Err(format!(
        "cannot generate text: `cross_entropy` reads logits of shape {:?}, {why} the {b} x {t} \
         tokens of a batch. To write text, let the loss read `[B, T, V]` logits, as in \
         `cross_entropy(forward(model, batch.idx), batch.tgt)`",
        ty.shape
    ))
}

/// How many rows logits of type `ty` have, each with a number for every
/// class.
pub(crate) fn rows(ty: &TensorType) -> usize {
    ty.shape[..ty.rank() - 1].iter().product()
}

/// The `[B, T]` of the batches of the forward graph `fwd`.
pub(crate) fn context(fwd: &Graph) -> [usize; 2] {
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
    match kv {
        Ok(kv) => vec![
            (format!("prefill, {} tokens at once", kv.chunk), &kv.prefill),
            ("next token".to_string(), &kv.step),
        ],
        Err(_) if !matches!(fwd.lookup("idx"), Some(Leaf::Input(_))) => {
            vec![("whole forward model".into(), fwd)]
        }
        Err(_) => {
            let [b, t] = context(fwd);
            vec![(format!("whole forward model on {b} x {t} tokens"), fwd)]
        }
    }
}

/// How the models that sample with `fwd` and `kv` store each param with
/// `weights`. The forward graph counts too, so that a param that the
/// prefill gathers a chunk of, such as a position embedding, stays bf16
/// as the forward graph reads it.
pub(crate) fn stored_dtypes(fwd: &Graph, kv: &Result<Kv, String>, weights: Weights) -> Vec<DType> {
    let mut graphs: Vec<&Graph> = sampling_graphs(fwd, kv).into_iter().map(|g| g.1).collect();
    graphs.push(fwd);
    weights.dtypes(&graphs)
}

impl SamplePlan {
    /// This plan with the experts of a mixture of experts in the computer's
    /// memory and as many of them on the GPU, those used last, as `limit`
    /// bytes leave room for, but at least those that the model picks at once.
    /// On the CPU they are in the files of the model and as many in memory.
    /// `None` if the model has no experts that can wait or runs on another
    /// device.
    pub fn with_experts(&self, limit: u64) -> Result<Option<SamplePlan>, String> {
        match self.target {
            Target::Gpu => Ok(None),
            _ => self.with_tables(limit),
        }
    }

    /// [`SamplePlan::with_experts`] for a backend that can keep them.
    fn with_tables(&self, limit: u64) -> Result<Option<SamplePlan>, String> {
        let (names, tables) = self.expert_tables();
        let Some(count) = tables.first().map(|t| t.1.count) else {
            return Ok(None);
        };
        let least = tables.iter().map(|t| t.1.picks).max().unwrap_or(0);
        let plan = self.caching(&names, least)?;
        let each: u64 = (tables.iter().take(names.len()))
            .map(|(d, t)| d.bytes(t.elems))
            .sum();
        // The places of the tables are aligned.
        let gaps = names.len() as u64 * ALIGN;
        let more = limit.saturating_sub(plan.total_bytes() + gaps) / each.max(1);
        let slots = count.min(least + more as usize);
        self.caching(&names, slots).map(Some)
    }

    /// This plan with as many experts in memory as `limit` bytes leave room for
    /// on the CPU, next to the copies of its states that a chat keeps. A model
    /// `on_rows` keeps none. Fails if the rest of the model takes more.
    pub(crate) fn within(&self, limit: u64, on_rows: bool) -> Result<SamplePlan, String> {
        let copies = if on_rows { 0 } else { self.copied_bytes() };
        let few = self.with_experts(limit.saturating_sub(copies))?;
        let plan = few.unwrap_or_else(|| self.clone());
        match plan.total_bytes() + copies {
            n if n > limit => {
                let small = |t: &(DType, _)| matches!(t.0, DType::Q4 | DType::Fp4);
                let q4 = plan.expert_tables().1.iter().all(small);
                Err(format!(
                    "the model needs {} of memory with its experts on the disk and has {}{}",
                    fmt_bytes(n),
                    fmt_bytes(limit),
                    match (q4, on_rows) {
                        (false, _) => ". It takes less with --weights q4",
                        (true, true) => ". It takes less with fewer --rows",
                        (true, false) => "",
                    }
                ))
            }
            _ => Ok(plan),
        }
    }

    /// The params that every model reads as a [`Table`] of experts, and the
    /// dtype and the table of each in each model, one model after another.
    fn expert_tables(&self) -> (Vec<String>, Vec<(DType, Table)>) {
        let found: Vec<Vec<_>> = (self.models.iter())
            .map(|(_, p, _)| {
                let of = |t: Table| (p.buffer(t.buf).name.clone(), p.buffer(t.buf).dtype, t);
                frugl_plan::tables(p).into_iter().map(of).collect()
            })
            .collect();
        let shared = |name: &String| found.iter().all(|f| f.iter().any(|x| x.0 == *name));
        let names: Vec<String> = found[0].iter().map(|x| x.0.clone()).collect();
        let names: Vec<String> = names.into_iter().filter(shared).collect();
        let tables = (found.iter().flatten())
            .filter(|x| names.contains(&x.0))
            .map(|x| (x.1, x.2))
            .collect();
        (names, tables)
    }

    /// This plan with the tables `names` in the computer's memory and `slots`
    /// matrices of each on the GPU.
    fn caching(&self, names: &[String], slots: usize) -> Result<SamplePlan, String> {
        let mut plan = self.clone();
        for (_, p, plan) in &mut plan.models {
            *plan = cache_tables(p, self.target, names, slots).map_err(|e| e.to_string())?;
        }
        Ok(plan)
    }

    /// This plan with `slots` experts on the GPU, as the plan had that
    /// [`SamplePlan::with_experts`] made. All stay there for 0.
    pub(crate) fn with_slots(self, slots: usize) -> Result<SamplePlan, String> {
        match slots {
            0 => Ok(self),
            n => self.caching(&self.expert_tables().0, n),
        }
    }

    /// The experts that the GPU holds at once while all of them wait in the
    /// computer's memory, or 0 if none waits there.
    pub fn slots(&self) -> usize {
        self.models[0].1.cache
    }

    /// The bytes of the weights that wait in the computer's memory.
    pub fn waiting_bytes(&self) -> u64 {
        let (_, p, _) = &self.models[0];
        p.host.iter().map(|&b| p.buffer(b).bytes()).sum()
    }

    /// The bytes of the arena: the persistent memory, which every model
    /// shares, and the largest transient memory.
    pub fn total_bytes(&self) -> u64 {
        let total = |k| self.report(k).total_bytes();
        (0..self.models.len()).map(total).max().unwrap_or(0)
    }

    /// The copies that a chat keeps of the states that do not hold a value of
    /// every position.
    fn state_copies(&self) -> usize {
        crate::generate::most_saves(self.recurrent())
    }

    fn recurrent(&self) -> bool {
        let (_, p, _) = &self.models[0];
        (p.persistent.iter()).any(|&b| p.buffer(b).name.starts_with(crate::kv::RECURRENT))
    }

    /// The bytes that the copies of the states that do not hold a value of
    /// every position take on top of [`SamplePlan::total_bytes`] once a chat is
    /// cut back further than they reach (see [`crate::Context::window`] and
    /// [`crate::Context::recurrent`]). They are in the computer's memory, also
    /// if the arena is on a GPU.
    pub fn copied_bytes(&self) -> u64 {
        let (_, p, _) = &self.models[0];
        (p.persistent.iter().map(|&b| p.buffer(b)))
            .filter(|b| b.kind != BufKind::Param && crate::kv::saved(&b.name))
            .map(|b| b.bytes())
            .sum::<u64>()
            * self.state_copies() as u64
    }

    /// The bytes that a copy of the cache of a whole conversation takes, or 0
    /// if the caches are not copied, see [`crate::Context::turn`].
    pub fn parked_bytes(&self) -> u64 {
        let (_, p, _) = &self.models[0];
        let mut names = p.buffers.iter().map(|b| &b.name);
        let grams = names.any(|n| n.starts_with(crate::grams::INPUT));
        if self.target != Target::Cpu || self.no_kv.is_some() || grams {
            return 0;
        }
        // Each copy has the saved states of its conversation.
        let saved = match self.recurrent() {
            true => self.copied_bytes(),
            false => 0,
        };
        self.report(0).states_bytes + saved
    }

    /// The most bytes that a chat takes where the model runs:
    /// [`SamplePlan::total_bytes`] and the copies of its states, unless
    /// those are in the computer's memory and the model on a CUDA GPU.
    pub fn chat_bytes(&self) -> u64 {
        match self.target {
            Target::Cuda => self.total_bytes(),
            _ => self.total_bytes() + self.copied_bytes(),
        }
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
        self.summary_with(&[])
    }

    /// As [`SamplePlan::summary`], with what else takes `more` bytes, which
    /// the total counts.
    pub fn summary_with(&self, more: &[(&str, u64)]) -> String {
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
        let copies = match self.copied_bytes() {
            0 => String::new(),
            n if self.target == Target::Cuda => {
                format!(
                    ", copies of the cache in the computer's memory {}",
                    fmt_bytes(n)
                )
            }
            n => format!(", copies of the cache {}", fmt_bytes(n)),
        };
        let (_, p, _) = &self.models[0];
        let experts = match p.host.first().and_then(|&b| p.table(b)) {
            None => String::new(),
            Some(t) => format!(
                ", {} of {} experts {} while all {} with {}",
                p.cache,
                t.count,
                fmt_bytes(p.cache_bytes()),
                match self.target {
                    Target::Cpu => "stay on the disk",
                    _ => "wait in the computer's memory",
                },
                fmt_bytes(self.waiting_bytes())
            ),
        };
        let others: String = (more.iter().filter(|m| m.1 > 0))
            .map(|(what, n)| format!(", {what} {}", fmt_bytes(*n)))
            .collect();
        let total = self.chat_bytes() + more.iter().map(|m| m.1).sum::<u64>();
        format!(
            "{} weights {}{experts}, {kv}, working memory {}{chunk}{copies}{others}, {} in all",
            self.weights.dtype(),
            fmt_bytes(first.params_bytes),
            fmt_bytes(work),
            fmt_bytes(total)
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
        let (_, p, _) = &self.models[0];
        if let Some(of) = p.host.first().and_then(|&b| p.table(b)) {
            let rest = format!(
                "  {} of {} at a time, all stay on the disk",
                p.cache, of.count
            );
            s += &line("experts", p.cache_bytes(), &rest);
        }
        for (k, (what, ..)) in self.models.iter().enumerate() {
            s += &format!("{what}:\n{}\n", self.report(k).transient_breakdown(5));
        }
        s += &line("total planned", self.total_bytes(), "");
        match self.copied_bytes() {
            0 => s,
            n => {
                let what = format!("on top, {} copies", self.state_copies());
                s + &line(&what, n, "  for chats that go back")
            }
        }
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

/// Frees the copies in all slots but `slots`.
pub(crate) fn free_others<T>(copies: &mut [Vec<T>], slots: &[usize]) {
    for (slot, copy) in copies.iter_mut().enumerate() {
        if !slots.contains(&slot) {
            *copy = Vec::new();
        }
    }
}

/// A model that predicts the next token. A function from what the model is
/// fed to the logits is one.
pub trait Predict {
    /// Runs the model on what it is fed and gives the logits of the next
    /// token, one for each of its classes.
    fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String>;

    /// Runs the model of a program with a `draft` clause, which keeps no
    /// cache, on a window of tokens from position 0, and gives every row
    /// of its logits and of its guesses.
    fn window(&mut self, _tokens: &[u32]) -> Result<crate::blocks::Rows, String> {
        Err("internal error: this model gives no guesses".into())
    }

    /// Makes `pictures` those among the tokens that the model is fed from
    /// now on, each at its place in the conversation. At first there are
    /// none.
    fn show(&mut self, pictures: &[Placed]) -> Result<(), String> {
        crate::pictures::show(&mut None, pictures)
    }

    /// Copies the state after the tokens fed so far to `slot`, in place of
    /// what it held. Only a recurrent model with a KV cache has such a
    /// state, and any other gives false. The rest of the cache is not
    /// copied, so a copy is of use as long as the tokens before it stay.
    fn save(&mut self, _slot: usize) -> Result<bool, String> {
        Ok(false)
    }

    /// Puts back the state that [`Predict::save`] copied to `slot`.
    fn restore(&mut self, slot: usize) -> Result<(), String> {
        Err(format!("internal error: no state was saved in slot {slot}"))
    }

    /// Frees the copies of [`Predict::save`] in all slots but `slots`.
    fn keep_saves(&mut self, _slots: &[usize]) {}

    /// The bytes that a copy of the first `n` positions of the KV cache
    /// takes, after the model read `top` tokens, or 0 for a model that cannot
    /// copy its cache.
    fn parks(&self, _n: usize, _top: usize) -> usize {
        0
    }

    /// Copies what the KV cache holds of the positions from `from` to `n`
    /// to `slot`, after the first `from` positions that the slot holds
    /// and in place of the others. A cache that holds only the last
    /// positions, up to `top`, is copied whole each time (see
    /// [`crate::Kv::window`]).
    fn park(&mut self, slot: usize, _from: usize, _n: usize, _top: usize) -> Result<(), String> {
        Err(format!("internal error: no cache to park in slot {slot}"))
    }

    /// Writes the first `n` positions that [`Predict::park`] copied to
    /// `slot` back into the KV cache. The slot keeps its copy.
    fn fetch(&mut self, slot: usize, _n: usize) -> Result<(), String> {
        Err(format!(
            "internal error: no cache was parked in slot {slot}"
        ))
    }

    /// Frees the copy in `slot`, if it holds one.
    fn free(&mut self, _slot: usize) {}

    /// A hash of all that the bytes of its KV cache depend on besides the
    /// tokens: the weights, the code of the kernels, the matrix library, the
    /// context and the build of frugl. `None` for a model that has no [`Predict::held`].
    fn key(&mut self) -> Option<u64> {
        None
    }

    /// The bytes of its KV cache, which a [`crate::Shelf`] writes to a file and
    /// reads back.
    fn held(&mut self) -> Option<crate::Held<'_>> {
        None
    }

    /// As [`Predict::held`] for the copy in `slot` that [`Predict::park`] made.
    fn copy(&mut self, _slot: usize) -> Option<crate::Held<'_>> {
        None
    }

    /// Generates up to `steps` tokens with a model that keeps a KV cache:
    /// feeds `token` at position `pos`, and then each new token at the
    /// position after. Each new token is drawn from the first `classes`
    /// tokens with `draw` and `rng`, as [`Draw::pick`] draws it. `each`
    /// gets every new token and returns false to stop, as at a token that
    /// ends the text. `rng` then gives what it would give after the tokens
    /// that `each` got were drawn on the host.
    ///
    /// A model may feed a new token before `each` has seen it. So when
    /// `each` stops, the cache may hold the token it stopped at, in the
    /// position after the last token that it took. Feeding that position
    /// again writes over it, as every step writes its position before it
    /// reads the cache.
    #[allow(clippy::too_many_arguments)]
    fn steps(
        &mut self,
        token: u32,
        pos: usize,
        classes: usize,
        draw: &Draw,
        rng: &mut Rng,
        steps: usize,
        each: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(), String> {
        host_steps(self, token, pos, classes, draw, rng, steps, each)
    }
}

/// [`Predict::steps`] for any model: each step waits for the logits and
/// draws the token on the host.
#[allow(clippy::too_many_arguments)]
pub(crate) fn host_steps<M: Predict + ?Sized>(
    model: &mut M,
    mut token: u32,
    pos: usize,
    classes: usize,
    draw: &Draw,
    rng: &mut Rng,
    steps: usize,
    each: &mut dyn FnMut(u32) -> bool,
) -> Result<(), String> {
    for pos in pos..pos + steps {
        let row = model.logits(Feed::Next(token, pos))?;
        let row = &row[..classes.min(row.len())];
        check_numbers(row)?;
        token = draw.pick(row, rng) as u32;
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

/// How many tokens `a` and `b` start with that are the same.
pub(crate) fn shared(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// The logits from which rows draw their tokens on several cores at once.
/// Drawing from fewer takes less time than starting the threads.
const PARALLEL: usize = 1 << 17;

/// A model that predicts the next token, as the functions that run one
/// get it.
pub type Logits<'a> = dyn Predict + 'a;

/// What a model that runs several rows at once is fed, one entry for each
/// of its rows.
#[derive(Copy, Clone, PartialEq, Debug)]
pub enum Feeds<'a> {
    /// For each row, at most `T` tokens from position 0, of which the
    /// row's KV cache holds the first so many. The row reads the others,
    /// at least one, and keeps what it computed for them in its cache.
    Windows(&'a [(&'a [u32], usize)]),
    /// For each row, one token and its position, after the tokens that
    /// the row was fed before. Rows can be at different positions.
    Next(&'a [(u32, usize)]),
    /// As `Next` for some of the rows, in order: the row, its token and its
    /// position. The model gives the logits of only these. The caches of all
    /// rows may change places and those of the others are lost, so a row that is
    /// left out reads nothing more until the next windows. Before the position of
    /// the first token fed here, each place still holds what one of the windows
    /// wrote.
    Live(&'a [(usize, u32, usize)]),
}

/// Runs a model on what its rows are fed and gives the logits of each
/// row's next token, one row after another.
pub type RowLogits<'a> = dyn FnMut(Feeds) -> Result<Vec<f64>, String> + 'a;

/// What a model gives for the next token of each row that it was fed.
pub(crate) enum Next {
    /// The logits, one row after another.
    Logits(Vec<f64>),
    /// The tokens that it drew itself.
    Tokens(Vec<u32>),
}

/// As [`RowLogits`], for a model that may draw the next token of each row
/// itself, with the draw in `[0, 1)` and the temperature of each row that it
/// is fed. Without them it gives logits.
pub(crate) type RowDraws<'a> = dyn FnMut(Feeds, &[(f64, f64)]) -> Result<Next, String> + 'a;

/// Takes the tokens of a group of rows that sampling finished, and fails
/// to stop it.
pub(crate) type Each<'a> = dyn FnMut(Vec<Sampled>) -> Result<(), String> + 'a;

/// What turns the tokens that sampling draws into text.
#[derive(Copy, Clone)]
pub(crate) enum Text<'a> {
    /// The characters of text data.
    Vocab(&'a Vocab),
    /// The tokenizer of token files.
    Tokenizer(&'a Tokenizer),
}

impl Text<'_> {
    /// The text of the tokens `new` after the tokens `prompt`.
    pub(crate) fn decode(self, prompt: &[u32], new: &[u32]) -> String {
        match self {
            Text::Vocab(v) => v.decode(new),
            Text::Tokenizer(tk) => tk.decode_after(prompt, new),
        }
    }
}

/// Checks that `temperature` is 0 or a finite positive number.
fn check_temperature(temperature: f64) -> Result<(), String> {
    if !(temperature >= 0.0 && temperature.is_finite()) {
        return Err(format!("bad temperature {temperature}"));
    }
    Ok(())
}

/// The log of the softmax of `logits`: the log of each token's probability.
pub fn log_softmax(logits: &[f64]) -> Vec<f64> {
    let (max, log) = scale(logits);
    logits.iter().map(|&l| l - max - log).collect()
}

/// What [`log_softmax`] takes from each of `logits`: the largest one and the
/// log of the sum of the exponentials of the rest.
fn scale(logits: &[f64]) -> (f64, f64) {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&l| (l - max).exp()).sum();
    (max, sum.ln())
}

/// The log of the probability of token `k`, that of [`log_softmax`].
fn logprob(logits: &[f64], k: usize) -> f64 {
    let (max, log) = scale(logits);
    logits[k] - max - log
}

/// Fails if a model gives NaN, from which no token can be drawn. The text
/// would be token 0 again and again.
pub fn check_numbers(logits: &[f64]) -> Result<(), String> {
    match logits.iter().any(|l| l.is_nan()) {
        false => Ok(()),
        true => Err(NOT_NUMBERS.into()),
    }
}

pub(crate) const NOT_NUMBERS: &str = "the model computes NaN in place of the scores of the next token, so it cannot \
     write. Look for `nan` in what `frugl train` printed and load an earlier save, or \
     take another --weights, such as f32";

/// Draws a token from the softmax of `logits / temperature`, or takes the
/// first most likely one at temperature 0.
pub(crate) fn pick(logits: &[f64], temperature: f64, rng: &mut Rng) -> usize {
    let u = if temperature == 0.0 {
        0.0
    } else {
        rng.uniform()
    };
    pick_at(logits, temperature, u)
}

/// As [`pick`], with `u` from `[0, 1)`: the first token at which the running
/// sum of the probabilities passes `u`. Temperature 0 does not read it.
pub(crate) fn pick_at(logits: &[f64], temperature: f64, u: f64) -> usize {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if temperature == 0.0 {
        return logits.iter().position(|&l| l == max).unwrap_or(0);
    }
    let p: Vec<f64> = logits
        .iter()
        .map(|&l| ((l - max) / temperature).exp())
        .collect();
    let mut u = u * p.iter().sum::<f64>();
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
    fn log_softmax_adds_up_to_one() {
        let sum = |p: &[f64]| p.iter().map(|p| p.exp()).sum::<f64>();
        let p = log_softmax(&[0.0, 2f64.ln(), f64::NEG_INFINITY]);
        assert!((p[1].exp() - 2.0 / 3.0).abs() < 1e-12, "{p:?}");
        assert_eq!(p[2], f64::NEG_INFINITY);
        assert!((sum(&p) - 1.0).abs() < 1e-12);
        // Logits whose exp would overflow.
        let p = log_softmax(&[1000.0, 999.0]);
        assert!((sum(&p) - 1.0).abs() < 1e-12, "{p:?}");
        assert_eq!([0, 1].map(|k| logprob(&[1000.0, 999.0], k)), p[..]);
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
