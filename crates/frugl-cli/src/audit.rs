//! `frugl train FILE.frugl --record PARTS` and `frugl audit FILE.frugl`: a
//! training that somebody else can check on another computer.
//!
//! The run writes the folder `FILE.record` next to the program: its state after
//! each part and `record.txt`, which has the SHA-256 of every file that the run
//! read and of every state:
//!
//! ```text
//! frugl record 1
//! frugl 0.5.17
//! file 5f0c... job.frugl
//! file 9a41... train.jsonl
//! tokenizer tokenizer.json
//! option --seed 3
//! steps 200
//! every 10
//! state 77e2... 10
//! ...
//! state 03bd... 200
//! ```
//!
//! The audit draws parts from the bytes of the record and a seed of its own,
//! so nobody knows them before the record is fixed. It trains each from the
//! state before it and compares the SHA-256 of what comes out. This works since
//! a step on a processor with the portable GEMM gives the same bits on every
//! computer.

use crate::hub::megabytes;
use crate::options::{Backend, Common};
use crate::program::program_dir;
use crate::sha256::{self, Sha256};
use crate::{file_error, interrupt, shell_arg};
use frugl_front::Module;
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

const FORMAT: &str = "frugl record 1";
const VERSION: &str = concat!("frugl ", env!("CARGO_PKG_VERSION"));

/// The options of `frugl train` that change the bits of a run, which the record
/// keeps. The tokenizer has a line of its own.
const KEPT: [&str; 3] = ["--seed", "--budget", "--weights"];

/// Those that change none.
const FREE: [&str; 17] = [
    "--record",
    "--steps",
    "--tokenizer",
    "--save",
    "--save-every",
    "--log",
    "--threads",
    "--detach",
    "--sample",
    "--sample-every-eval",
    "--prompt",
    "--temperature",
    "--no-check",
    "--warmup",
    "--profile",
    "--portable-gemm",
    "--backend",
];

/// The folder of the record of the program `path`.
fn folder(path: &str) -> PathBuf {
    Path::new(path).with_extension("record")
}

fn state(dir: &Path, step: u64) -> PathBuf {
    dir.join(format!("step-{step}.ck"))
}

/// The last step of each part of a run of `steps` steps.
fn ends(steps: u64, every: u64) -> Vec<u64> {
    (1..=steps.div_ceil(every))
        .map(|k| every.saturating_mul(k).min(steps))
        .collect()
}

/// Fails if another computer cannot repeat a run of `steps` steps of `m`.
fn repeatable(m: &Module, steps: u64, budget: bool) -> Result<(), String> {
    let train = m.train.as_ref().ok_or("the program has no train block")?;
    // Who reads the program has to see how long the run was.
    if train.steps != Some(steps) {
        return Err(format!(
            "the program does not say the {steps} steps of the run: write `steps {steps};` in its \
             train block"
        ));
    }
    if train.grpo.is_some() {
        return Err(
            "a record is for a program without a `reward` clause, since frugl cannot tell what \
             the command of the reward does"
                .into(),
        );
    }
    if !train.allow.is_empty() && !budget && train.budget.is_none() {
        return Err(
            "the program has an `allow` line, so what it rounds depends on the memory of the \
             computer. Give the run a budget that the next computer has too, such as --budget 4GiB"
                .into(),
        );
    }
    Ok(())
}

/// The files that a run of the program `path` reads, by their names from its
/// folder.
fn files(path: &str, m: &Module, tokenizer: Option<&str>) -> Result<Vec<String>, String> {
    let dir = program_dir(path);
    let train = m.train.as_ref().ok_or("the program has no train block")?;
    let program = Path::new(path).file_name().unwrap_or_default();
    let mut names = vec![program.to_string_lossy().into_owned()];
    names.extend(train.data.iter().map(|(_, file)| file.clone()));
    if let Some(model) = &train.checkpoint {
        names.push(model.clone());
        // An index names the files with the weights.
        if model.ends_with(".json") {
            let at = dir.join(model);
            let index = std::fs::read(&at).map_err(|e| file_error(&at, &e))?;
            let beside = Path::new(model).parent().unwrap_or(Path::new(""));
            let shards = frugl_train::safetensors::index_files(&index)?;
            names.extend(
                (shards.iter()).map(|shard| beside.join(shard).to_string_lossy().into_owned()),
            );
        }
    }
    if let Some(tokenizer) = tokenizer {
        names.push(tokenizer.to_string());
        // The chat template is in one of these.
        let beside = Path::new(tokenizer).parent().unwrap_or(Path::new(""));
        for name in ["chat_template.jinja", "tokenizer_config.json"] {
            let name = beside.join(name);
            if dir.join(&name).is_file() {
                names.push(name.to_string_lossy().into_owned());
            }
        }
    }
    let mut seen = BTreeSet::new();
    names.retain(|n| seen.insert(n.clone()));
    Ok(names)
}

/// The lines of the record that name `files` in the folder `dir`.
fn file_lines(dir: &Path, files: &[String]) -> Result<Vec<String>, String> {
    (files.iter())
        .map(|name| {
            let at = dir.join(name);
            let sum = sha256::file(&at).map_err(|e| file_error(&at, &e))?;
            Ok(format!("file {sum} {name}"))
        })
        .collect()
}

/// A run that writes its record.
pub struct Recorder {
    dir: PathBuf,
    pub every: u64,
    steps: u64,
    /// The lines of the record so far.
    text: RefCell<String>,
    bytes: Cell<u64>,
    last: Cell<u64>,
    failed: RefCell<Option<String>>,
}

impl Recorder {
    /// Looks at a run of `steps` steps of the program `path` with `options`,
    /// each with its value, and hashes the files that it reads.
    pub fn new(
        path: &str,
        m: &Module,
        o: &Common,
        options: &[&[String]],
        (steps, parts): (u64, u64),
    ) -> Result<Recorder, String> {
        let known = |a: &str| KEPT.contains(&a) || FREE.contains(&a);
        if let Some(other) = options.iter().find(|a| !known(&a[0])) {
            return Err(format!(
                "--record is for one run from its first step to its last on a processor, so leave \
                 out {}",
                other[0]
            ));
        }
        if o.backend.is_some_and(|b| b != Backend::C) {
            return Err(
                "--record needs --backend c, whose bits are the same on every computer".into(),
            );
        }
        repeatable(m, steps, options.iter().any(|a| a[0] == "--budget"))?;
        if parts > steps {
            return Err(format!(
                "--record {parts}: the run has {steps} steps, so give it at most as many parts"
            ));
        }
        let dir = folder(path);
        if dir.exists() {
            return Err(format!(
                "{} has the record of an earlier run. Give that another name first",
                dir.display()
            ));
        }
        let home = program_dir(path);
        let tokenizer = match o.tokenizer {
            None => None,
            Some(t) => {
                let full = |p: &Path| p.canonicalize().map_err(|e| file_error(p, &e));
                let (t, home) = (full(t)?, full(home)?);
                let inside = t.strip_prefix(&home).map_err(|_| {
                    format!(
                        "--record: {} is not in the folder of the program, which is what the \
                         next person gets. Copy it and its tokenizer_config.json there",
                        t.display()
                    )
                })?;
                Some(inside.to_string_lossy().into_owned())
            }
        };
        let names = files(path, m, tokenizer.as_deref())?;
        let every = steps.div_ceil(parts);
        let record = Record {
            files: file_lines(home, &names)?,
            tokenizer,
            options: (options.iter())
                .filter(|a| KEPT.contains(&a[0].as_str()))
                .map(|a| a.join(" "))
                .collect(),
            steps,
            every,
            states: vec![],
        };
        Ok(Recorder {
            dir,
            every,
            steps,
            text: record.text().into(),
            bytes: Cell::new(0),
            last: Cell::new(0),
            failed: RefCell::new(None),
        })
    }

    /// Makes the folder. This comes last before the run, so that a run that
    /// does not start leaves none.
    pub fn begin(&self) -> Result<(), String> {
        std::fs::create_dir(&self.dir).map_err(|e| file_error(&self.dir, &e))
    }

    pub fn path(&self, step: u64) -> PathBuf {
        state(&self.dir, step)
    }

    /// Adds the state after `step` to the record.
    pub fn told(&self, step: u64, saved: Result<(), String>) {
        let path = self.path(step);
        let sum = saved.and_then(|()| {
            let sum = sha256::file(&path).map_err(|e| file_error(&path, &e))?;
            let size = path.metadata().map_err(|e| file_error(&path, &e))?.len();
            if self.bytes.replace(self.bytes.get() + size) == 0 {
                let needs = size * (self.steps.div_ceil(self.every) - 1);
                if let Some(free) = frugl_train::free_bytes(&self.dir).filter(|f| *f < needs) {
                    interrupt::tell(&format!(
                        "warning: the record needs {} more of the disk and {} has {} free. Make \
                         room or the run ends without a record",
                        megabytes(needs),
                        self.dir.display(),
                        megabytes(free)
                    ));
                }
            }
            Ok(sum)
        });
        match sum {
            Ok(sum) => {
                *self.text.borrow_mut() += &format!("state {sum} {step}\n");
                self.last.set(step);
            }
            Err(e) => {
                self.failed.borrow_mut().get_or_insert(e);
            }
        }
    }

    /// Writes the record of a run that ended and gives what to do with it.
    pub fn finish(&self, path: &str) -> Result<String, String> {
        let dir = self.dir.display();
        let whole = match self.failed.borrow().as_ref() {
            Some(e) => Err(format!("{e}. The run has no record")),
            None if self.last.get() < self.steps => Err(format!(
                "the run ended before step {}, so it has no record",
                self.steps
            )),
            None => Ok(()),
        };
        whole.map_err(|e| {
            format!("{e}. Start it again without --load once {dir} has another name")
        })?;
        let text = self.text.borrow();
        frugl_train::write_bytes(&self.dir.join("record.txt"), text.as_bytes())?;
        Ok(format!(
            "record of {} parts in {dir}, {}\n\
             its fingerprint: {}\n\
             Publish the fingerprint first and then give away the folder of the program. Anybody \
             can check a part that nobody chose:\n  {}",
            ends(self.steps, self.every).len(),
            megabytes(self.bytes.get()),
            sha256::text(&text),
            command(path)
        ))
    }
}

/// The command that audits the program `path`.
fn command(path: &str) -> String {
    let short = Path::new(path).ends_with(crate::folder::PROGRAM);
    let named = match short {
        true => program_dir(path).display().to_string(),
        false => path.to_string(),
    };
    format!("frugl audit {}", shell_arg(&named))
}

/// What `record.txt` says.
#[derive(Debug, PartialEq)]
struct Record {
    files: Vec<String>,
    tokenizer: Option<String>,
    /// Each with its value, as in `--seed 3`.
    options: Vec<String>,
    steps: u64,
    every: u64,
    /// The SHA-256 of the state after each part.
    states: Vec<String>,
}

impl Record {
    fn text(&self) -> String {
        let mut text = format!("{FORMAT}\n{VERSION}\n");
        for line in &self.files {
            text += &format!("{line}\n");
        }
        if let Some(t) = &self.tokenizer {
            text += &format!("tokenizer {t}\n");
        }
        for option in &self.options {
            text += &format!("option {option}\n");
        }
        text += &format!("steps {}\nevery {}\n", self.steps, self.every);
        for (sum, step) in self.states.iter().zip(ends(self.steps, self.every)) {
            text += &format!("state {sum} {step}\n");
        }
        text
    }

    fn parse(text: &str) -> Result<Record, String> {
        let mut lines = text.lines();
        if lines.next() != Some(FORMAT) {
            return Err(format!("the first line is not `{FORMAT}`"));
        }
        let version = lines.next().unwrap_or_default();
        if version != VERSION {
            let number = version.trim_start_matches("frugl ");
            return Err(format!(
                "the run was recorded with {version} and this is {VERSION}, which may round in \
                 another way. Get the same one, such as with `pip install frugl=={number}`"
            ));
        }
        let mut r = Record {
            files: vec![],
            tokenizer: None,
            options: vec![],
            steps: 0,
            every: 0,
            states: vec![],
        };
        for (k, line) in lines.enumerate() {
            let bad = || format!("line {}: `{line}` is not a line of a record", k + 3);
            let (key, value) = line.split_once(' ').ok_or_else(bad)?;
            let count = |v: &str| v.parse::<u64>().ok().filter(|n| *n > 0).ok_or_else(bad);
            match key {
                "file" => r.files.push(line.to_string()),
                "tokenizer" => r.tokenizer = Some(value.to_string()),
                "option" => {
                    let (name, _) = value.split_once(' ').ok_or_else(bad)?;
                    if !KEPT.contains(&name) {
                        return Err(bad());
                    }
                    r.options.push(value.to_string());
                }
                "steps" => r.steps = count(value)?,
                "every" => r.every = count(value)?,
                "state" => {
                    let (sum, _) = value.split_once(' ').ok_or_else(bad)?;
                    r.states.push(sum.to_string());
                }
                _ => return Err(bad()),
            }
        }
        // The number comes first, since a record can claim any number of steps.
        let parts = r.every > 0 && r.states.len() as u64 == r.steps.div_ceil(r.every);
        if !parts || r.steps == 0 || r.text() != text {
            return Err(
                "it is not as `frugl train --record` writes it, with one state for every part of \
                 the run and nothing twice"
                    .into(),
            );
        }
        Ok(r)
    }
}

/// `k` of `n` parts, drawn from the record `text` and `seed`, in order.
fn draw(text: &str, seed: u64, n: usize, k: usize) -> Vec<usize> {
    let mut left: Vec<usize> = (0..n).collect();
    let mut drawn: Vec<usize> = (0..k)
        .map(|i| {
            let mut h = Sha256::new();
            h.update(text.as_bytes());
            h.update(format!("seed {seed} draw {i}").as_bytes());
            let bytes = h.bytes();
            let number = u64::from_be_bytes(*bytes.first_chunk().expect("32 bytes"));
            left.swap_remove((number % left.len() as u64) as usize)
        })
        .collect();
    drawn.sort_unstable();
    drawn
}

/// The chance that `k` of `n` parts drawn at random hold one of `bad` parts:
/// 1 - C(n - bad, k) / C(n, k).
fn chance(n: usize, bad: usize, k: usize) -> f64 {
    let missed = |i: usize| (n - bad).saturating_sub(i) as f64 / (n - i) as f64;
    1.0 - (0..k).map(missed).product::<f64>()
}

fn percent(chance: f64) -> String {
    let text = format!("{:.1}", chance * 100.0);
    format!("{}%", text.trim_end_matches(".0"))
}

/// `frugl audit FILE.frugl`: repeats parts of a recorded run.
pub fn audit(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let (mut parts, mut seed, mut model) = (Some(1), None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--parts" => {
                let bad = "--parts needs a number of parts or `all`";
                parts = match rest.next().map(String::as_str).ok_or(bad)? {
                    "all" => None,
                    n => Some(n.parse().ok().filter(|n| *n > 0).ok_or(bad)?),
                }
            }
            "--seed" => seed = Some(crate::options::num("--seed", rest.next())?),
            "--load" => model = Some(Path::new(rest.next().ok_or("--load needs a file")?)),
            _ => return Err(crate::help::unknown_option("audit", a)),
        }
    }
    let temp = frugl_codegen_c::new_temp_dir("audit").map_err(|(p, e)| file_error(&p, &e))?;
    let checked = check((path, src, m), (parts, seed, model), &temp);
    let _ = std::fs::remove_dir_all(&temp);
    checked
}

/// Checks the record of the program `path`: `parts` parts or all of them, drawn
/// with `seed`, and whether its model is `model`. `temp` is an empty folder.
fn check(
    (path, src, m): (&str, &str, &Module),
    (parts, seed, model): (Option<usize>, Option<u64>, Option<&Path>),
    temp: &Path,
) -> Result<(), String> {
    let dir = folder(path);
    let at = dir.join("record.txt");
    let text = std::fs::read_to_string(&at).map_err(|e| {
        format!(
            "{}\n`frugl train {} --record 20` writes it when the run ends",
            file_error(&at, &e),
            shell_arg(path)
        )
    })?;
    let r = Record::parse(&text).map_err(|e| format!("{}: {e}", at.display()))?;
    repeatable(
        m,
        r.steps,
        r.options.iter().any(|a| a.starts_with("--budget ")),
    )?;
    println!("fingerprint of the record: {}", sha256::text(&text));

    let home = program_dir(path);
    let names = files(path, m, r.tokenizer.as_deref())?;
    let here = file_lines(home, &names)?;
    if let Some(other) = here.iter().find(|line| !r.files.contains(line)) {
        let name = other.splitn(3, ' ').last().unwrap_or_default();
        return Err(format!(
            "{} is not the file that the record names, so this is not the program or the data of \
             the run",
            home.join(name).display()
        ));
    }
    if here != r.files {
        return Err(format!(
            "{} names files that the run does not read",
            at.display()
        ));
    }
    println!("same files as in the record: {}", names.join(", "));
    if !r.options.is_empty() {
        println!("options of the run: {}", r.options.join(" "));
    }

    let ends = ends(r.steps, r.every);
    let whole = |k: usize| -> Result<PathBuf, String> {
        let file = state(&dir, ends[k]);
        let sum = sha256::file(&file).map_err(|e| {
            let e = file_error(&file, &e);
            format!("{e}\nAsk for this file. The record has its SHA-256")
        })?;
        if sum != r.states[k] {
            return Err(format!(
                "{} is not the state in the record, so somebody changed one of the two",
                file.display()
            ));
        }
        Ok(file)
    };
    let last = whole(ends.len() - 1)?;
    // A run waits for room to save its model, and nobody would see it wait.
    let needs = last.metadata().map_err(|e| file_error(&last, &e))?.len();
    if let Some(free) = frugl_train::free_bytes(temp).filter(|free| *free < needs) {
        return Err(format!(
            "a part needs {} of the disk for its state and {} has {} free. Make room or set TMPDIR \
             to a folder on another disk",
            megabytes(needs),
            temp.display(),
            megabytes(free)
        ));
    }
    match model {
        None => println!("the model of this record: {}", last.display()),
        Some(model) => {
            let sum = |file: &Path| sha256::file(file).map_err(|e| file_error(file, &e));
            let given = sum(model)?;
            if given != r.states[ends.len() - 1] {
                // The run may have saved what it learned under this name.
                let again = temp.join(model.file_name().unwrap_or_default());
                let tokenizer = r.tokenizer.as_ref().map(|t| home.join(t));
                let mut o = Common::default();
                o.tokenizer = tokenizer.as_deref();
                let t = o.trainer(path, src, m, false)?;
                if t.write_learned_of(&last, &again).is_err() || sum(&again)? != given {
                    return Err(format!(
                        "{} is not the model of this record, or no longer as `frugl train` saved it",
                        model.display()
                    ));
                }
            }
            println!("{} is the model of this record", model.display());
        }
    }

    let n = ends.len();
    let k = parts.unwrap_or(n).min(n);
    let seed = match seed {
        Some(seed) => seed,
        None => {
            let bits = crate::app::random_bits()?;
            u64::from(u32::from_be_bytes(*bits.first_chunk().expect("16 bytes")))
        }
    };
    let drawn = draw(&text, seed, n, k);
    println!("{k} of {n} parts drawn with --seed {seed}");
    let mut wrong = vec![];
    for part in drawn {
        let from = part
            .checked_sub(1)
            .map(|p| Ok::<_, String>((ends[p], whole(p)?)));
        let from = from.transpose()?;
        let done = from.as_ref().map_or(0, |f| f.0);
        let to = temp.join("state.ck");
        let load = from.as_ref().map(|f| f.1.as_path());
        train(path, &r, load, ends[part] - done, &to)?;
        let sum = sha256::file(&to).map_err(|e| file_error(&to, &e))?;
        let same = sum == r.states[part];
        let says = if same {
            "the same bits"
        } else {
            "OTHER NUMBERS"
        };
        println!("steps {} to {}: {says}", done + 1, ends[part]);
        if !same {
            wrong.push(format!("{} to {}", done + 1, ends[part]));
        }
    }
    if !wrong.is_empty() {
        return Err(format!(
            "the record is wrong: this program and this data do not give what it has for the steps \
             {}",
            wrong.join(" and ")
        ));
    }
    if k == n {
        println!("every part of the training is as declared");
    } else {
        println!(
            "{k} of {n} parts checked and as declared, {} not checked\n\
             An audit like this finds a change in one part alone in {} of the cases, in half of \
             the parts in {} and in every part always. --parts {} finds more",
            n - k,
            percent(chance(n, 1, k)),
            percent(chance(n, n.div_ceil(2), k)),
            (2 * k).min(n)
        );
    }
    Ok(())
}

/// Trains `steps` steps of the recorded run `r` from the state `from`, or from
/// its start, and saves the state after them to `to`.
fn train(path: &str, r: &Record, from: Option<&Path>, steps: u64, to: &Path) -> Result<(), String> {
    let me = std::env::current_exe().map_err(|e| frugl_train::io_message(&e))?;
    let mut c = Command::new(me);
    c.args(["train", path, "--backend", "c", "--portable-gemm"])
        .args(["--no-check", "--sample", "0", "--steps", &steps.to_string()])
        .args(
            r.options
                .iter()
                .filter_map(|o| o.split_once(' '))
                .flat_map(|(o, v)| [o, v]),
        )
        .arg("--save")
        .arg(to);
    if let Some(tokenizer) = &r.tokenizer {
        c.arg("--tokenizer").arg(program_dir(path).join(tokenizer));
    }
    if let Some(from) = from {
        c.arg("--load").arg(from);
    }
    let out = c.output().map_err(|e| frugl_train::io_message(&e))?;
    match out.status.success() {
        true => Ok(()),
        false => Err(format!(
            "these steps did not run again: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_parts_cover_every_step() {
        assert_eq!(ends(200, 50), [50, 100, 150, 200]);
        assert_eq!(ends(10, 4), [4, 8, 10]);
        assert_eq!(ends(3, 1), [1, 2, 3]);
    }

    #[test]
    fn a_draw_depends_on_the_record_and_the_seed() {
        assert_eq!(draw("a", 1, 20, 20), (0..20).collect::<Vec<_>>());
        let draws = |text| (0..20).map(|s| draw(text, s, 1000, 1)).collect::<Vec<_>>();
        assert_eq!(draws("a"), draws("a"));
        let same = draws("a")
            .into_iter()
            .zip(draws("b"))
            .filter(|(a, b)| a == b);
        assert!(same.count() < 3);
        // Each part comes up about as often as any other.
        let mut counts = [0; 10];
        (0..5000).for_each(|s| counts[draw("a", s, 10, 1)[0]] += 1);
        assert!(counts.iter().all(|c| (400..600).contains(c)), "{counts:?}");
    }

    #[test]
    fn the_chance_is_that_of_the_formula() {
        // 1 - C(n - bad, k) / C(n, k) by hand.
        assert_eq!(percent(chance(20, 1, 1)), "5%");
        assert_eq!(percent(chance(20, 10, 2)), "76.3%");
        assert_eq!(percent(chance(20, 1, 20)), "100%");
        assert_eq!(percent(chance(20, 20, 1)), "100%");
        for (bad, k) in [(1, 2), (3, 4)] {
            let found = (0..4000).filter(|s| draw("a", *s, 20, k).iter().any(|p| *p < bad));
            let measured = found.count() as f64 / 4000.0;
            assert!((measured - chance(20, bad, k)).abs() < 0.03, "{measured}");
        }
    }

    #[test]
    fn a_record_with_a_part_missing_is_refused() {
        let text = |states: &str| format!("{FORMAT}\n{VERSION}\nsteps 4\nevery 2\n{states}");
        let r = Record::parse(&text("state aa 2\nstate bb 4\n")).unwrap();
        assert_eq!(r.states, ["aa", "bb"]);
        for wrong in [
            "state aa 2\n",
            "state aa 4\nstate bb 2\n",
            "state aa 2\nstate bb 4\nstate bb 4\n",
            "state aa 2\nstate bb 4\nsteps 4\n",
            "state aa 2\nstate bb 4\nfile aa unread\n",
            "steps 18446744073709551615\nevery 1\n",
            "option --load x\n",
            "x\n",
        ] {
            Record::parse(&text(wrong)).unwrap_err();
        }
        let old = Record::parse(&format!("{FORMAT}\nfrugl 0.1.0\n")).unwrap_err();
        assert!(old.contains("frugl==0.1.0"), "{old}");
    }
}
