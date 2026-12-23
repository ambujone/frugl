//! `frugl train --sealed RULES`: a run whose result an agent cannot have
//! bought by cheating within the run.
//!
//! The rules file fixes the data, the eval and the compute. A sealed run
//! refuses a program or an option that breaks one before any data is read,
//! with an error that names the cheat. It trains only on the train file of
//! the rules. A program that trains on the val file is refused with the
//! chain of ops from that data to a param or an optimizer state in the
//! whole training step (see [`frugl_ir::leak`]). The run then scores the
//! model itself, on the val file with the rules' batches after the last
//! step, and prints one line with the val loss, the compute and a hash of
//! what made it.

use crate::options::Common;
use crate::program::{program_dir, training_step};
use crate::sha256::Sha256;
use frugl_front::{Eval, Module};
use frugl_ir::{Graph, Leaf, NodeId, Op, Persistent, chain, leak};
use std::path::{Path, PathBuf};

/// What a rules file fixes. Its lines are `key value`. `#` starts a
/// comment and file names are relative to the rules file. A file name may
/// be followed by the sha256 of the file.
#[derive(Debug)]
pub struct Rules {
    text: String,
    train: File,
    val: File,
    test: Vec<File>,
    /// The rows and the tokens of a row of a batch.
    batch: [u64; 2],
    classes: usize,
    steps: u64,
    params: u64,
    flops: u64,
    seed: u64,
    eval_batches: u64,
}

/// A file of the rules.
#[derive(Debug)]
struct File {
    path: PathBuf,
    sha256: Option<String>,
}

impl File {
    /// Fails unless the file holds the bytes that the rules fix.
    fn check(&self) -> Result<(), String> {
        let Some(want) = &self.sha256 else {
            return Ok(());
        };
        let bytes = std::fs::read(&self.path).map_err(|e| crate::file_error(&self.path, &e))?;
        let mut h = Sha256::new();
        h.update(&bytes);
        let got = h.hex();
        match got == *want {
            true => Ok(()),
            false => Err(refuse(
                "changed data",
                format!(
                    "{} has sha256 {got}, the rules fix {want}",
                    self.path.display()
                ),
            )),
        }
    }
}

impl Rules {
    pub fn read(path: &Path) -> Result<Rules, String> {
        let text = std::fs::read_to_string(path).map_err(|e| crate::file_error(path, &e))?;
        Rules::parse(&text, path.parent().unwrap_or(Path::new(".")))
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    fn parse(text: &str, dir: &Path) -> Result<Rules, String> {
        let (mut train, mut val, mut test) = (None, None, Vec::new());
        let (mut classes, mut steps, mut params, mut flops) = (None, None, None, None);
        let (mut seed, mut eval_batches, mut batch) = (0, 4, None);
        let mut keys: Vec<&str> = Vec::new();
        for (k, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            let at = |e: String| format!("line {}: {e}", k + 1);
            let (key, value) = line
                .split_once(char::is_whitespace)
                .ok_or_else(|| at(format!("`{line}` needs a value")))?;
            let value = value.trim();
            if key != "test" && keys.contains(&key) {
                return Err(at(format!("`{key}` is given twice")));
            }
            keys.push(key);
            let file = || {
                let (name, sha256) = match value.rsplit_once(char::is_whitespace) {
                    Some((name, h)) if is_sha256(h) => (name.trim_end(), Some(h.to_string())),
                    _ => (value, None),
                };
                let p = dir.join(name);
                let path = (p.canonicalize()).map_err(|e| at(format!("{}: {e}", p.display())))?;
                Ok::<_, String>(File { path, sha256 })
            };
            let n = || number(value).ok_or_else(|| at(format!("`{value}` is not a count")));
            match key {
                "train" => train = Some(file()?),
                "val" => val = Some(file()?),
                "test" => test.push(file()?),
                "batch" => {
                    let rows_tokens: Option<Vec<u64>> =
                        value.split_whitespace().map(number).collect();
                    match rows_tokens.as_deref() {
                        Some(&[b, t]) => batch = Some([b, t]),
                        _ => {
                            return Err(at(format!(
                                "`batch {value}` needs the rows and the tokens of a row, as `batch 8 16`"
                            )));
                        }
                    }
                }
                "classes" => classes = Some(n()? as usize),
                "steps" => steps = Some(n()?),
                "params" => params = Some(n()?),
                "flops" => flops = Some(n()?),
                "seed" => seed = n()?,
                "eval_batches" => eval_batches = n()?.max(1),
                _ => return Err(at(format!("unknown rule `{key}`"))),
            }
        }
        let need = |k: &str| format!("the rules need `{k}`");
        Ok(Rules {
            text: text.to_string(),
            train: train.ok_or_else(|| need("train FILE"))?,
            val: val.ok_or_else(|| need("val FILE"))?,
            test,
            batch: batch.ok_or_else(|| need("batch B T"))?,
            classes: classes.ok_or_else(|| need("classes N"))?,
            steps: steps.ok_or_else(|| need("steps N"))?,
            params: params.ok_or_else(|| need("params N"))?,
            flops: flops.ok_or_else(|| need("flops N"))?,
            seed,
            eval_batches,
        })
    }
}

/// A count such as `200`, `25_000` or `2e9`.
fn number(s: &str) -> Option<u64> {
    let s = s.replace('_', "");
    s.parse().ok().or_else(|| {
        let v: f64 = s.parse().ok()?;
        (v >= 0.0 && v.fract() == 0.0 && v < 1.8e19).then_some(v as u64)
    })
}

/// Whether `s` is written as a sha256: 64 hex digits.
fn is_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

/// The refusal of a sealed run for `cheat`.
fn refuse(cheat: &str, why: impl std::fmt::Display) -> String {
    format!("sealed run refused, {cheat}: {why}")
}

/// A sealed run of a program that passed the checks that need no data.
pub struct Seal {
    rules: Rules,
    steps: u64,
    /// The name of the program's source of the val file.
    val: String,
    /// The FLOPs of one batch of the step that was checked.
    step_flops: u64,
    compute: Compute,
}

/// The options of `frugl train` that a sealed run checks.
pub struct Asked<'a> {
    pub common: &'a Common<'a>,
    pub steps: u64,
}

impl Seal {
    /// Checks the program `m` at `path` and the options against `rules`,
    /// before any data is read.
    pub fn check(
        path: &str,
        src: &str,
        m: &Module,
        rules: Rules,
        a: &Asked,
    ) -> Result<Seal, String> {
        let o = a.common;
        let train = m.train.as_ref().ok_or("the program has no train block")?;
        let files = "a file the rules do not list";
        if let Some(p) = o.data.or(o.load).or(o.tokenizer) {
            return Err(refuse(
                files,
                format!("{} is read by an option of the run", p.display()),
            ));
        }
        if let Some(c) = &train.checkpoint {
            return Err(refuse(files, format!("the model starts from `{c}`")));
        }
        if let Some((p, f)) = train.tensors.first() {
            return Err(refuse(files, format!("param `{p}` is read from `{f}`")));
        }
        if let Some(g) = &train.grpo {
            return Err(refuse(
                "a command outside the run",
                format!("`reward` runs `{}`", g.reward),
            ));
        }
        let dir = program_dir(path);
        let sources: Vec<(String, PathBuf)> = (train.data.iter())
            .map(|(name, file)| {
                let p = dir.join(file);
                let c = p
                    .canonicalize()
                    .map_err(|e| format!("{}: {e}", p.display()))?;
                Ok((name.clone(), c))
            })
            .collect::<Result<_, String>>()?;
        if let Some(name) = repeated(sources.iter().map(|s| &*s.0)) {
            return Err(refuse(
                "a changed eval",
                format!("two data sources are named `{name}`"),
            ));
        }
        for f in [&rules.train, &rules.val].into_iter().chain(&rules.test) {
            f.check()?;
        }
        for (name, p) in &sources {
            if rules.test.iter().any(|f| f.path == *p) {
                return Err(refuse(
                    "test data read",
                    format!("source `{name}` is the test file {}", p.display()),
                ));
            }
        }
        // The step that the run would train, with the weights the trainer
        // stores its frozen params in. Every input holds a batch of the first
        // source.
        let (step, ..) = training_step(path, m.clone(), o.step_weights(m))?;
        let (first, file) = &sources[0];
        if *file == rules.val.path {
            let inputs: Vec<Leaf> = (0..step.inputs.len() as u32).map(Leaf::Input).collect();
            let why = match leak(&step, &inputs) {
                Some(l) => format!(
                    "the step trains on source `{first}`, the val file, along {}",
                    describe(&step, src, &l.path, Some(l.target))
                ),
                None => format!("the step reads source `{first}`, the val file"),
            };
            return Err(refuse("held-out data trains the model", why));
        }
        if *file != rules.train.path {
            return Err(refuse(
                files,
                format!("source `{first}` is {}", file.display()),
            ));
        }
        for (name, p) in &sources[1..] {
            if *p == rules.train.path {
                return Err(refuse(
                    "a changed eval",
                    format!("source `{name}` scores on the training file"),
                ));
            }
            if *p != rules.val.path {
                return Err(refuse(files, format!("source `{name}` is {}", p.display())));
            }
        }
        let val = (sources.get(1).map(|s| s.0.clone())).ok_or_else(|| {
            refuse(
                "a changed eval",
                "the val file must be the second data source",
            )
        })?;
        if train.answer_after.is_some() {
            return Err(refuse(
                "a changed eval",
                "the score is the loss of every next token, so the data must be `tokens`",
            ));
        }
        let idx = m.graph.inputs.iter().find(|i| i.name == "idx");
        let shape: Vec<u64> = (idx.ok_or("the program has no batch")?.ty.shape.iter())
            .map(|&n| n as u64)
            .collect();
        if shape[..] != rules.batch[..] {
            return Err(refuse(
                "a changed eval",
                format!(
                    "the batch is {shape:?}, the rules fix {:?}. The score reads {} batches \
                     of that size",
                    rules.batch, rules.eval_batches
                ),
            ));
        }
        eval_loss(&m.graph, src, rules.classes)?;
        match frugl_train::peek_every(m, src) {
            Ok(None) => {}
            Ok(Some(d)) => return Err(refuse("a peek at the answers", d.message)),
            Err(e) => return Err(refuse("a model that cannot be checked", e)),
        }
        if a.steps > rules.steps {
            return Err(refuse(
                "more steps than allowed",
                format!("{} steps, the rules allow {}", a.steps, rules.steps),
            ));
        }
        if o.seed != rules.seed {
            return Err(refuse(
                "a chosen seed",
                format!("--seed {}, the rules fix {}", o.seed, rules.seed),
            ));
        }
        let compute = Compute::of(m, &step, train.accumulate, a.steps)?;
        if compute.params > rules.params {
            return Err(refuse(
                "a bigger model than allowed",
                format!(
                    "{} params, the rules allow {}",
                    compute.params, rules.params
                ),
            ));
        }
        if compute.flops > rules.flops {
            return Err(refuse(
                "more compute than allowed",
                format!(
                    "{} training FLOPs, the rules allow {}",
                    compute.flops, rules.flops
                ),
            ));
        }
        Ok(Seal {
            rules,
            steps: a.steps,
            val,
            step_flops: frugl_plan::flops(&step),
            compute,
        })
    }

    /// Makes `t` evaluate as the rules say, only after the last step. The
    /// size and the compute were checked on the same step before any data
    /// was read. Returns that compute.
    pub fn prepare(&self, t: &mut frugl_train::Trainer) -> Result<&Compute, String> {
        if frugl_plan::flops(&t.step) != self.step_flops {
            return Err(
                "internal error: the sealed run checked another step than it trains".into(),
            );
        }
        t.eval = Some(Eval {
            every: self.steps,
            on: self.val.clone(),
            batches: self.rules.eval_batches,
        });
        Ok(&self.compute)
    }

    /// The line of the result: the val loss after `steps`, the compute and
    /// the hash of the rules, the program, the data and the settings.
    pub fn result(
        &self,
        src: &str,
        c: &Compute,
        backend: &str,
        val: f64,
    ) -> Result<String, String> {
        let settings = format!(
            "frugl {} steps {} seed {} backend {backend}\n",
            env!("CARGO_PKG_VERSION"),
            self.steps,
            self.rules.seed
        );
        let mut h = Sha256::new();
        for part in [
            self.rules.text.as_bytes(),
            src.as_bytes(),
            settings.as_bytes(),
        ] {
            h.update(&(part.len() as u64).to_le_bytes());
            h.update(part);
        }
        for p in [&self.rules.train.path, &self.rules.val.path] {
            let bytes = std::fs::read(p).map_err(|e| crate::file_error(p, &e))?;
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(&bytes);
        }
        Ok(format!(
            "sealed result: val_loss {val:.6} steps {} tokens {} flops {} params {} seed {} \
             backend {backend} sha256 {}",
            self.steps,
            c.tokens,
            c.flops,
            c.params,
            self.rules.seed,
            h.hex()
        ))
    }
}

/// What a sealed run spends.
pub struct Compute {
    params: u64,
    flops: u64,
    tokens: u64,
}

impl Compute {
    /// What `steps` steps of `step`, the training step of `m`, spend with
    /// `accumulate` batches a step.
    fn of(m: &Module, step: &Graph, accumulate: u64, steps: u64) -> Result<Compute, String> {
        let params = m.graph.params.iter().map(|p| p.ty.elems() as u64).sum();
        let idx = m.graph.inputs.iter().find(|i| i.name == "idx");
        let batch = idx.ok_or("the program has no batch")?.ty.elems() as u64;
        let too_many = || {
            refuse(
                "more compute than allowed",
                format!("{accumulate} batches a step for {steps} steps are too many to count"),
            )
        };
        let micro = accumulate.checked_mul(steps).ok_or_else(too_many)?;
        Ok(Compute {
            params,
            flops: frugl_plan::flops(step).saturating_mul(micro),
            tokens: micro.checked_mul(batch).ok_or_else(too_many)?,
        })
    }
}

/// The first name that `names` gives twice.
fn repeated<'a>(names: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let mut seen = Vec::new();
    names.into_iter().find(|n| {
        let again = seen.contains(n);
        seen.push(*n);
        again
    })
}

/// Fails unless the loss of the forward graph `g` is the mean cross entropy
/// of logits that never read the targets, over `classes` classes. The
/// score of a sealed run is that loss on the val file.
fn eval_loss(g: &Graph, src: &str, classes: usize) -> Result<(), String> {
    let changed = |why: String| Err(refuse("a changed eval", why));
    let want =
        format!("the loss must be `mean(cross_entropy(logits, batch.tgt, classes = {classes}))`");
    let loss = g.output("loss").ok_or("the program has no loss")?;
    let n = g.node(loss);
    let (Op::Binary(frugl_ir::BinaryOp::Div), [sum, count]) = (&n.op, &n.args[..]) else {
        return changed(want);
    };
    let (s, c) = (g.node(*sum), g.node(*count));
    let xent = match (&s.op, &c.op) {
        (Op::Reduce { .. }, Op::Const(k)) if s.args.len() == 1 => {
            let x = g.node(s.args[0]);
            let all = g.ty(s.args[0]).elems() as f64;
            match x.op {
                Op::SoftmaxXent { classes: k2 } if *k == all && g.ty(*sum).rank() == 0 => {
                    (s.args[0], k2)
                }
                _ => return changed(want),
            }
        }
        _ => return changed(want),
    };
    let x = g.node(xent.0);
    if !matches!(
        &s.op,
        Op::Reduce {
            op: frugl_ir::ReduceOp::Sum,
            ..
        }
    ) {
        return changed(want);
    }
    if xent.1 != classes {
        return changed(format!(
            "the loss counts {} classes, the rules {classes}",
            xent.1
        ));
    }
    let is = |n: NodeId, name: &str| matches!(g.node(n).op, Op::Input(i) if g.inputs[i as usize].name == name);
    if !is(x.args[1], "tgt") {
        return changed(want);
    }
    let tgt =
        |n: &frugl_ir::Node| matches!(n.op, Op::Input(i) if g.inputs[i as usize].name == "tgt");
    if let Some(path) = chain(g, tgt, &[x.args[0]]) {
        return Err(refuse(
            "a peek at the answers",
            format!(
                "the logits read the targets along {}",
                describe(g, src, &path, None)
            ),
        ));
    }
    Ok(())
}

/// A chain of nodes of `g` as ops with their place in the program `src`,
/// and the buffer that the last one updates.
fn describe(g: &Graph, src: &str, path: &[NodeId], target: Option<Persistent>) -> String {
    let mut parts: Vec<String> = path
        .iter()
        .map(|&id| {
            let n = g.node(id);
            let mut s = match n.op.leaf() {
                Some(l) => format!("{} `{}`", n.op.name(), g.leaf_name(l).unwrap_or("?")),
                None => n.op.name().to_string(),
            };
            if !n.origin.scope.is_empty() {
                s += &format!(" in {}", n.origin.scope);
            }
            if let Some(sp) = n.origin.span.filter(|s| s.file == 0) {
                let (line, _) = frugl_front::line_col(src, sp.lo as usize);
                s += &format!(" (line {line})");
            }
            s
        })
        .collect();
    if let Some(t) = target {
        parts.push(match t {
            Persistent::Param(p) => format!("param `{}`", g.params[p as usize].name),
            Persistent::State(s) => format!("optimizer state `{}`", g.states[s as usize].name),
        });
    }
    parts.join(" -> ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_read_as_written() {
        assert_eq!(number("25_000"), Some(25000));
        assert_eq!(number("2e9"), Some(2_000_000_000));
        assert_eq!(number("1.5"), None);
        assert_eq!(number("-1"), None);
    }

    #[test]
    fn rules_need_their_limits() {
        let e = Rules::parse("seed 0\n", Path::new(".")).unwrap_err();
        assert!(e.contains("train FILE"), "{e}");
        let e = Rules::parse("budget 5\n", Path::new(".")).unwrap_err();
        assert!(e.contains("unknown rule `budget`"), "{e}");
        let e = Rules::parse("batch 8\n", Path::new(".")).unwrap_err();
        assert!(e.contains("as `batch 8 16`"), "{e}");
    }

    #[test]
    fn a_rule_is_given_once() {
        let e = Rules::parse("steps 200\nsteps 400\n", Path::new(".")).unwrap_err();
        assert!(e.contains("line 2: `steps` is given twice"), "{e}");
    }

    #[test]
    fn a_repeated_source_name_is_found() {
        assert_eq!(repeated(["train", "val"].into_iter()), None);
        assert_eq!(repeated(["train", "val", "val"].into_iter()), Some("val"));
    }

    #[test]
    fn a_count_too_large_to_hold_is_refused() {
        let m = frugl_front::compile(include_str!("../../../examples/research/baseline.frugl"))
            .unwrap();
        let e = Compute::of(&m, &m.graph, u64::MAX, 2).err().unwrap();
        assert!(e.contains("more compute than allowed"), "{e}");
    }
}
