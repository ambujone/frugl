//! frugl in a web page: the interpreter compiled to WebAssembly.
//!
//! [`Web`] compiles a `.frugl` program, trains it in f32 one step at a time
//! and generates text, with the data given as text instead of files.
//! [`plan`] plans the memory of its training step. The
//! functions in [`abi`] export it to JavaScript through a C ABI, so the
//! page needs no glue code beyond plain `WebAssembly.instantiate`.

pub mod abi;

use frugl_train::{Log, Sampling, Session, Trainer};

/// A program in training.
pub struct Web {
    pub session: Session<f32>,
    /// The number of steps the `train` block asks for.
    pub steps: Option<u64>,
}

/// Plans the memory of the training step of `src`, as `frugl plan` does
/// for the C backend, and returns the report. `budget` is read as
/// `--budget` is, and an empty one means the program's own budget. `texts`
/// holds the data as for [`Web::new`]. When no plan fits the budget, the
/// result is the report that says why.
pub fn plan(src: &str, texts: &[&str], budget: &str) -> Result<String, String> {
    let m =
        frugl_front::compile(src).map_err(|e| frugl_front::render_all(&e, "program.frugl", src))?;
    let mut trainer = Trainer::from_texts(&m, texts)?;
    let train = m.train.as_ref().ok_or("the program has no train block")?;
    let budget = match budget.trim() {
        "" => train.budget,
        b => frugl_front::parse_budget(b).map_err(|e| format!("bad budget `{b}`: {e}"))?,
    };
    // The module addresses 4 GiB, and sizes are counted in its `usize`.
    if budget.is_some_and(|b| usize::try_from(b).is_err()) {
        return Err("this page plans budgets below 4 GiB".into());
    }
    let mut s = String::new();
    if let Some(step) = &m.step {
        s.push_str(&format!("training step with {}\n", step.optimizer));
    }
    for note in frugl_plan::Allow::of(&train.allow).1 {
        s.push_str(&note);
        s.push('\n');
    }
    match trainer.fit(budget) {
        Ok(fit) => s.push_str(&fit.plan_text(budget)),
        Err(e) => s.push_str(&e),
    }
    Ok(s)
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
        let params: usize = t.fwd.params.iter().map(|p| p.ty.elems()).sum();
        let [b, bt] = t.shape;
        let opt = |v: Option<u64>| v.map_or("null".to_string(), |v| v.to_string());
        format!(
            r#"{{"params":{params},"vocab":{},"batch":[{b},{bt}],"tokens":{},"steps":{},"eval_every":{}}}"#,
            t.vocab.as_ref().map_or(0, |v| v.len()),
            t.sources[0].1.len(),
            opt(self.steps),
            opt(t.eval.as_ref().map(|e| e.every)),
        )
    }
}
