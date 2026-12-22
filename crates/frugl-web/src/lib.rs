//! frugl in a web page: the interpreter compiled to WebAssembly.
//!
//! [`Web`] compiles a `.frugl` program, trains it in f32 one step at a time
//! and generates text, with the data given as text instead of files.
//! [`Plans`] plans the memory of a training step for any budget and
//! [`Generation`] the memory of generating text. The
//! functions in [`abi`] export it to JavaScript through a C ABI, so the
//! page needs no glue code beyond plain `WebAssembly.instantiate`.

pub mod abi;

use frugl_ir::{DType, Graph, TensorType};
use frugl_plan::{Allow, Fit, FitError, Planner};
use frugl_sched::Target;
use frugl_train::{Log, Lora, SamplePlan, Sampling, Session, Trainer, Weights};
use std::borrow::Cow;

/// A program in training.
pub struct Web {
    pub session: Session<f32>,
    /// The number of steps the `train` block asks for.
    pub steps: Option<u64>,
}

/// The training step of a program, planned for any budget. The planner
/// keeps the size of each plan it makes, so planning the same step again
/// with another budget makes only the plans it has not seen and the one it
/// returns.
pub struct Plans {
    planner: Planner<'static>,
    /// The program's own `budget` and `allow` lines.
    budget: Option<u64>,
    allow: Allow,
    /// Notes on `allow` items the planner ignores.
    notes: Vec<String>,
    optimizer: String,
}

/// Lower-precision storage the page adds to the program's `allow` line:
/// bf16 activations and int8 optimizer state.
pub const ADD_BF16: u32 = 1;
pub const ADD_INT8: u32 = 2;

impl Plans {
    /// Compiles `src` and builds its training step, as `frugl plan` does.
    /// Planning needs no data, so the data files are not read.
    pub fn new(src: &str) -> Result<Plans, String> {
        let m = frugl_front::compile(src)
            .map_err(|e| frugl_front::render_all(&e, "program.frugl", src))?;
        let train = m.train.as_ref().ok_or("the program has no train block")?;
        let opt = m
            .step
            .as_ref()
            .ok_or("the train block selects no optimizer")?;
        let o = frugl_train::step_options(train);
        let weights = frugl_train::Weights::frozen(train);
        let step = frugl_train::build_step(&m.graph, "loss", opt, &o, weights)
            .map_err(|e| format!("cannot build the training step: {e}"))?;
        if let Some(ty) = too_large(&step) {
            return Err(format!(
                "the step has a tensor {ty}, too large for this page. frugl plan on \
                 the command line plans it"
            ));
        }
        let (allow, notes) = Allow::of(&train.allow);
        Ok(Plans {
            planner: Planner::new(Cow::Owned(step), Target::Cpu),
            budget: train.budget,
            allow,
            notes,
            optimizer: opt.optimizer.clone(),
        })
    }

    /// Writes the program that `frugl new` writes for the Hugging Face
    /// `config` at batch `batch` x `context`, with `lora` if given, as
    /// `--lora` adds it. `config` holds the bytes of a `config.json`. The
    /// program is compiled as [`Plans::new`] compiles one. Returns the
    /// planner with the program's source.
    pub fn from_config(
        config: &[u8],
        batch: usize,
        context: usize,
        lora: Option<Lora>,
    ) -> Result<(Plans, String), String> {
        let o = frugl_train::NewOptions {
            batch,
            context,
            file: "model.frugl".into(),
            sharded: false,
            lora,
            tune: frugl_train::Tune::Text,
        };
        let src = frugl_train::hf_program(config, &o)?;
        Ok((Plans::new(&src)?, src))
    }

    /// The program's `allow` line with what `add` adds.
    fn allow(&self, add: u32) -> Allow {
        let bf16 = (add & ADD_BF16 != 0).then_some(DType::BF16);
        let int8 = (add & ADD_INT8 != 0).then_some(DType::I8);
        Allow {
            activations: self.allow.activations.or(bf16),
            optimizer: self.allow.optimizer.or(int8),
        }
    }

    /// Plans the step within `budget`, read as `--budget` is, or within
    /// the program's own budget if it is empty, with the program's `allow`
    /// line and what `add` adds. Returns the plan as a JSON object: the
    /// sizes and costs of the plan that fits, or of the smallest plan and
    /// what each missing `allow` item would give, and the report that
    /// `frugl plan` prints.
    pub fn plan(&mut self, budget: &str, add: u32) -> Result<String, String> {
        let budget = match budget.trim() {
            "" => self.budget,
            b => frugl_front::parse_budget(b).map_err(|e| format!("bad budget `{b}`: {e}"))?,
        };
        let mut report = format!("training step with {}\n", self.optimizer);
        for note in &self.notes {
            report.push_str(note);
            report.push('\n');
        }
        let allow = self.allow(add);
        let layers = self
            .planner
            .graph()
            .nodes
            .iter()
            .filter_map(|n| n.origin.layer)
            .max()
            .map_or(0, |l| l + 1);
        let mut j = format!(
            r#"{{"budget":{},"layers":{layers},"allow":{},"#,
            budget.map_or("null".into(), |b| b.to_string()),
            string(&if allow == Allow::default() {
                String::new()
            } else {
                allow.line()
            }),
        );
        match self.planner.fit(budget, allow) {
            Ok(fit) => {
                report.push_str(&fit.plan_text(budget));
                j.push_str(&format!(
                    r#""fits":true,"plan":{},"more":[],"#,
                    fit_json(&fit)
                ));
            }
            Err(e) => {
                report.push_str(&format!("error: {e}\n"));
                let FitError::TooBig { best, more, .. } = &e else {
                    return Err(report);
                };
                let more: Vec<String> = more
                    .iter()
                    .filter_map(|(add, r)| {
                        let (fits, f) = match r {
                            Ok(f) => (true, f),
                            Err(FitError::TooBig { best, .. }) => (false, &**best),
                            Err(_) => return None,
                        };
                        Some(format!(
                            r#"{{"allow":{},"fits":{fits},"total":{},"recompute":{}}}"#,
                            string(&add.line()),
                            f.total_bytes(),
                            string(&f.recompute.to_string())
                        ))
                    })
                    .collect();
                j.push_str(&format!(
                    r#""fits":false,"plan":{},"more":[{}],"#,
                    fit_json(best),
                    more.join(",")
                ));
            }
        }
        j.push_str(&format!(r#""report":{}}}"#, string(&report)));
        Ok(j)
    }

    /// Makes one plan that a later [`Plans::plan`] may need, so that it is
    /// faster. Returns `false` when there is none left to make.
    pub fn warm(&mut self) -> Result<bool, String> {
        let all = self.allow(ADD_BF16 | ADD_INT8);
        self.planner.warm(all).map_err(|e| e.to_string())
    }
}

/// The first tensor of `g` with more elements than this page can count.
/// Element counts and offsets are `usize` and `isize`, which are 32 bits
/// in WebAssembly, so a larger tensor is refused rather than planned wrong.
/// The limit is the same in a native build, so that tests see what the
/// page does.
fn too_large(g: &Graph) -> Option<&TensorType> {
    let types = (g.params.iter().map(|p| &p.ty))
        .chain(g.states.iter().map(|s| &s.ty))
        .chain(g.nodes.iter().map(|n| &n.ty));
    types.into_iter().find(|ty| {
        let elems = ty
            .shape
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d as u64));
        elems.is_none_or(|n| n > i32::MAX as u64)
    })
}

/// Generating text with a Hugging Face model, planned once. A budget only
/// changes whether it fits.
pub struct Generation {
    plan: SamplePlan,
}

impl Generation {
    /// Writes the program that `frugl new --batch 1 --context CONTEXT`
    /// writes for the Hugging Face `config` and plans generating text with
    /// it as `frugl plan --sample --weights WEIGHTS` does. `weights` is a
    /// name that `--weights` takes. Returns the plan with the program's
    /// source.
    pub fn from_config(
        config: &[u8],
        context: usize,
        weights: &str,
    ) -> Result<(Generation, String), String> {
        let weights =
            Weights::parse(weights).ok_or_else(|| format!("unknown weights `{weights}`"))?;
        let o = frugl_train::NewOptions {
            batch: 1,
            context,
            file: "model.frugl".into(),
            sharded: false,
            lora: None,
            tune: frugl_train::Tune::Text,
        };
        let src = frugl_train::hf_program(config, &o)?;
        let m = frugl_front::compile(&src)
            .map_err(|e| frugl_front::render_all(&e, "model.frugl", &src))?;
        for g in frugl_train::sampling_models(&m)? {
            if let Some(ty) = too_large(&g) {
                return Err(format!(
                    "at {context} tokens the model has a tensor {ty}, too large for this \
                     page. frugl plan --sample on the command line plans it"
                ));
            }
        }
        let plan = frugl_train::plan_sampling(&m, Target::Cpu, weights)?;
        Ok((Generation { plan }, src))
    }

    /// The plan within `budget`, read as `--budget` is, or with no budget
    /// if it is empty or `none`, as a JSON object: the total, its parts
    /// and the report that `frugl plan --sample` prints, or the one it
    /// fails with.
    pub fn plan(&self, budget: &str) -> Result<String, String> {
        let budget = match budget.trim() {
            "" => None,
            b => frugl_front::parse_budget(b).map_err(|e| format!("bad budget `{b}`: {e}"))?,
        };
        let p = &self.plan;
        let r = p.report(0);
        let total = p.total_bytes();
        let persistent = r.persistent_bytes();
        let (Ok(report) | Err(report)) = p.text(budget);
        Ok(format!(
            r#"{{"budget":{},"fits":{},"total":{total},"weights":{},"kv":{},"padding":{},"transient":{},"context":{},"no_kv":{},"report":{}}}"#,
            budget.map_or("null".into(), |b| b.to_string()),
            budget.is_none_or(|b| total <= b),
            r.params_bytes,
            r.states_bytes,
            persistent - r.params_bytes - r.states_bytes,
            total - persistent,
            p.context,
            p.no_kv.as_deref().map_or("null".into(), string),
            string(&report),
        ))
    }
}

/// The sizes and costs of a plan as a JSON object.
fn fit_json(f: &Fit) -> String {
    let r = f.report();
    let groups = |gs: &[Option<u16>]| {
        let v: Vec<String> = gs
            .iter()
            .map(|g| g.map_or("null".into(), |l| l.to_string()))
            .collect();
        format!("[{}]", v.join(","))
    };
    format!(
        r#"{{"total":{},"persistent":{},"params":{},"states":{},"transient":{},"base_bytes":{},"flops":{},"base_flops":{},"recomputed":{},"recompute":{},"cheap":{},"all":{},"lowered":{},"int8_states":{}}}"#,
        f.total_bytes(),
        r.persistent_bytes(),
        r.params_bytes,
        r.states_bytes,
        r.transient_bytes(),
        f.base_bytes,
        f.flops,
        f.base_flops,
        f.recomputed,
        string(&f.recompute.to_string()),
        groups(&f.recompute.cheap),
        groups(&f.recompute.all),
        f.lowered.as_ref().map_or(0, |l| l.values),
        f.quantized.as_ref().map_or(0, |q| q.states.len()),
    )
}

/// `s` as a JSON string.
fn string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl Web {
    /// Compiles `src` and starts training it with params and batches seeded
    /// by `seed`. `texts` holds one text for each data source of the
    /// `train` block, in order.
    pub fn new(src: &str, texts: &[&str], seed: u64) -> Result<Web, String> {
        let m = frugl_front::compile(src)
            .map_err(|e| frugl_front::render_all(&e, "program.frugl", src))?;
        let steps = m.train.as_ref().and_then(|t| t.steps);
        let trainer = Trainer::from_texts(&m, texts)?;
        Ok(Web {
            session: Session::new(trainer, seed)?,
            steps,
        })
    }

    /// Runs one training step, with its evaluation if one is due.
    pub fn step(&mut self) -> Result<Log, String> {
        self.session.step()
    }

    /// Generates `tokens` characters after `prompt`.
    pub fn sample(
        &self,
        prompt: &str,
        tokens: usize,
        temperature: f64,
        seed: u64,
    ) -> Result<String, String> {
        self.session.sample(&Sampling {
            prompt: prompt.to_string(),
            tokens,
            temperature,
            seed,
        })
    }

    /// The size of the model and the run, as a JSON object.
    pub fn info(&self) -> String {
        let t = &self.session.trainer;
        let params: u128 = t.fwd.params.iter().map(|p| p.ty.elems() as u128).sum();
        let [b, bt] = t.shape;
        let opt = |v: Option<u64>| v.map_or("null".to_string(), |v| v.to_string());
        format!(
            r#"{{"params":{params},"vocab":{},"batch":[{b},{bt}],"tokens":{},"steps":{},"eval_every":{}}}"#,
            t.vocab.as_ref().map_or(0, |v| v.len()),
            t.sources[0].1.tokens().map_or(0, |k| k.len()),
            opt(self.steps),
            opt(t.eval.as_ref().map(|e| e.every)),
        )
    }
}
