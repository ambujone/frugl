//! `frugl new DATA --job JOB -o FOLDER`: from a file of examples to a folder
//! with all that training needs, for the jobs that people have most. It
//! checks the data first and says what to fix. DATA can also be a folder of
//! pictures with one table of the right answers.

mod rows;
mod tiny;

use crate::datafile::{self, FEWEST, NotText, asked_once, first_few, shuffled};
use crate::export::ollama;
use crate::folder::Columns;
use crate::new::lora_on_gguf;
use crate::options::{parse_budget, parse_weights};
use crate::score::asks;
use crate::table::{self, Bad, Over};
use crate::web::TempDir;
use crate::{hub, pictures, sha256, shell_arg, tune};
use frugl_train::json::Json;
use frugl_train::names::{CONFIG, TOKENIZER, WEIGHTS, model_file, with_names};
use frugl_train::{Conversation, Rng, Role, Weights};
use rows::{Found, Row, Source};
pub use rows::{in_files, is_text_file, of_fields};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// The model that learns a job without `--model`.
const MODEL: &str = "HuggingFaceTB/SmolLM2-135M-Instruct";

/// The model that learns to read pictures without `--model`. Created on
/// December 24, 2026, Apache 2.0.
const READS_PICTURES: &str = "inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1";

/// The folder of the pictures in the folder of a job, and the file with what
/// the model is asked about each.
const PICTURES: &str = "pictures";
const QUESTION: &str = "question.txt";

/// A small model whose chat template writes tools.
const WITH_TOOLS: &str = "Qwen/Qwen3-0.6B";

/// The rows kept back for a score: a tenth, at least the first number if
/// that is no more than a fifth and at most the second.
const KEPT: (usize, usize) = (20, 200);

/// The most lines, and labels, that a message names.
const NAMED: usize = 5;
const LABELS: usize = 20;

/// The most characters of the text in the command that asks the model.
const ASKED: usize = 100;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Job {
    Labels,
    Fields,
    Answers,
    Tiny,
}

const JOBS: [(Job, &str, &str); 4] = [
    (
        Job::Labels,
        "labels",
        "sort texts, each with one label from a list",
    ),
    (
        Job::Fields,
        "fields",
        "pull fields out of texts or pictures, one column for each",
    ),
    (
        Job::Answers,
        "answers",
        "answer questions or chat with an open model",
    ),
    (
        Job::Tiny,
        "tiny",
        "a tiny model from nothing that knows only its file",
    ),
];

impl Job {
    fn name(self) -> &'static str {
        JOBS.iter().find(|j| j.0 == self).map_or("", |j| j.1)
    }

    fn parse(name: &str) -> Option<Job> {
        JOBS.iter().find(|j| j.1 == name).map(|j| j.0)
    }
}

/// The jobs with what each does, a line each.
fn jobs() -> String {
    let job = |j: &(Job, &str, &str)| format!("  --job {:<8} {}", j.1, j.2);
    JOBS.iter().map(job).collect::<Vec<_>>().join("\n")
}

/// What the person asked for.
#[derive(Clone, Debug)]
pub struct Options {
    data: String,
    job: Job,
    out: PathBuf,
    text: Option<String>,
    label: Vec<String>,
    model: Option<String>,
    context: Option<usize>,
    steps: Option<u64>,
    /// How the program stores the weights of the open model, and the memory
    /// that it trains in.
    weights: Option<Weights>,
    budget: Option<u64>,
    skip: bool,
    /// The folder of the version before this one.
    last: Option<PathBuf>,
}

impl Options {
    fn parse(data: &str, args: &[String]) -> Result<Options, String> {
        let (mut job, mut out, mut text, mut label) = (None, None, None, Vec::new());
        let (mut model, mut context, mut steps, mut skip) = (None, None, None, false);
        let (mut weights, mut budget, mut last) = (None, None, None);
        let mut rest = args.iter();
        while let Some(a) = rest.next() {
            let mut value = |what: &str| {
                let v = rest.next().ok_or_else(|| format!("{a} needs {what}"));
                v.cloned()
            };
            match a.as_str() {
                "--job" => {
                    let name = value(&format!("a job:\n{}", jobs()))?;
                    let found = Job::parse(&name);
                    job = Some(found.ok_or_else(|| {
                        format!("there is no job `{name}`. The jobs are:\n{}", jobs())
                    })?);
                }
                "-o" => out = Some(PathBuf::from(value("a folder")?)),
                "--text" if text.is_some() => {
                    return Err(
                        "--job reads one --text column. Put the texts together in one column first"
                            .into(),
                    );
                }
                "--text" => text = Some(value("the name of a column")?),
                "--label" => label.push(value("the name of a column")?),
                "--model" => model = Some(value("a model's id or directory")?),
                "--context" => context = Some(crate::options::count(a, rest.next())?),
                "--steps" => steps = Some(crate::options::count(a, rest.next())? as u64),
                "--weights" => weights = Some(parse_weights(rest.next())?),
                "--budget" => budget = parse_budget(a, rest.next())?,
                "--skip-bad" => skip = true,
                "--last" => last = Some(PathBuf::from(value("the folder of the last version")?)),
                "--batch" | "--lora" | "--lora-targets" | "--lora-alpha" | "--chat" | "--grpo" => {
                    return Err(format!(
                        "{a} does not go with --job, which sets it. To choose it write the program \
                         with `frugl new CONFIG.json`"
                    ));
                }
                _ => return Err(crate::help::unknown_option("new", a)),
            }
        }
        let job = job.ok_or_else(|| choose(data))?;
        // `frugl new cafe.csv` writes the folder `cafe`.
        let own = || PathBuf::from(Path::new(data).file_stem().unwrap_or("my-job".as_ref()));
        let out: PathBuf = out.unwrap_or_else(own);
        // A shell completes a folder with a slash, and errors add to its name.
        let out = out.components().collect();
        let last = last.map(|dir: PathBuf| dir.components().collect());
        if job == Job::Tiny && model.is_some() {
            return Err("--job tiny trains a new model from nothing and takes no --model".into());
        }
        if job == Job::Tiny && (weights.is_some() || budget.is_some()) {
            return Err(
                "--job tiny trains a new model that is small and takes no --weights or --budget"
                    .into(),
            );
        }
        if job == Job::Tiny && last.is_some() {
            return Err(
                "--job tiny learns every row, so there is no test for --last to keep".into(),
            );
        }
        if job != Job::Fields && label.len() > 1 {
            return Err(format!("--job {} takes one --label", job.name()));
        }
        Ok(Options {
            data: data.into(),
            job,
            out,
            text,
            label,
            model,
            context,
            steps,
            weights,
            budget,
            skip,
            last,
        })
    }

    /// Another folder next to the one to write, with `end` after its name.
    fn beside(&self, end: &str) -> PathBuf {
        match self.out.file_name() {
            Some(name) => {
                let name = format!("{}-{end}", name.to_string_lossy());
                self.out.with_file_name(name)
            }
            None => PathBuf::from(format!("my-{}", self.job.name())),
        }
    }

    /// A free name like `name` for the file that a printed command writes and
    /// on the next lines the command that reads it.
    fn written(&self, name: &str) -> String {
        let data = free(name);
        let o = Options {
            data: data.clone(),
            ..self.clone()
        };
        format!("{data}\nThen give frugl that file:\n  {}", o.command())
    }

    /// The name after `--model ollama:`.
    fn in_ollama(&self) -> Option<&str> {
        (self.model.as_deref()?.strip_prefix("ollama:")).filter(|name| !name.is_empty())
    }

    /// The command that asks for this and leaves out the rows with a problem.
    fn skipping(&self) -> String {
        Options {
            skip: true,
            ..self.clone()
        }
        .command()
    }

    /// The command that asks for this.
    fn command(&self) -> String {
        let mut c = format!(
            "frugl new {} --job {}",
            shell_arg(&self.data),
            self.job.name()
        );
        let mut add = |name: &str, value: &str| c += &format!(" {name} {}", shell_arg(value));
        if let Some(t) = &self.text {
            add("--text", t);
        }
        for l in &self.label {
            add("--label", l);
        }
        if let Some(m) = &self.model {
            add("--model", m);
        }
        if let Some(n) = self.context {
            add("--context", &n.to_string());
        }
        if let Some(n) = self.steps {
            add("--steps", &n.to_string());
        }
        if let Some(w) = self.weights {
            add("--weights", w.dtype().name());
        }
        if let Some(b) = self.budget {
            add("--budget", &size(b));
        }
        if let Some(dir) = &self.last {
            add("--last", &dir.display().to_string());
        }
        add("-o", &self.out.display().to_string());
        if self.skip {
            c += " --skip-bad";
        }
        c
    }
}

/// `b` bytes as an option and a program take them, in whole MiB if it is.
pub fn size(b: u64) -> String {
    match b % (1 << 20) {
        0 => format!("{}MiB", b >> 20),
        _ => b.to_string(),
    }
}

/// `name`, or one like it that no file has yet, for a command that writes it.
fn free(name: &str) -> String {
    let path = Path::new(name);
    if !path.exists() {
        return name.into();
    }
    let ext = path.extension().unwrap_or_default().to_string_lossy();
    crate::train::unused(path, &ext).display().to_string()
}

/// Whether the name `path` ends in one of `kinds`. Older programs write the
/// ending in capitals, such as DATA.CSV.
pub fn ends_in(path: &str, kinds: &[&str]) -> bool {
    let ext = Path::new(path).extension().and_then(|e| e.to_str());
    ext.is_some_and(|e| kinds.iter().any(|k| e.eq_ignore_ascii_case(k)))
}

/// Whether `path` is the name of a data file and not of a model's config.
pub fn is_data(path: &str) -> bool {
    ends_in(path, &["csv", "tsv", "xlsx", "jsonl", "txt"])
}

/// Whether `name` is that of a picture. frugl says what to do with a kind that
/// it does not read.
fn is_picture(name: &str) -> bool {
    let kinds = [
        "png", "jpg", "jpeg", "heic", "webp", "gif", "tif", "tiff", "bmp", "pdf",
    ];
    ends_in(name, &kinds)
}

/// `path` for a printed command that is not frugl's own, which would take a
/// leading dash for an option.
fn file_arg(path: &str) -> String {
    match path.starts_with('-') {
        true => shell_arg(&format!("./{path}")),
        false => shell_arg(path),
    }
}

/// The job that the names of `data` ask for, so that an error can name it.
pub fn suggested_job(data: &str) -> &'static str {
    let files = names_in(data);
    match () {
        _ if files.iter().any(|f| is_picture(f)) => "fields",
        _ if files.iter().any(|f| ends_in(f, &["json", "jsonl"])) => "answers",
        _ if ends_in(data, &["json", "jsonl"]) => "answers",
        _ => job_of_table(data).unwrap_or_else(|| match cafe_table(data) {
            true => "answers",
            false => "labels",
        }),
    }
}

/// Whether `data` is the cafe table of the README, also when it cannot be read.
fn cafe_table(data: &str) -> bool {
    Path::new(data)
        .file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case("cafe.csv"))
}

/// `answers` if the table of `data` has a question and its answer. Other
/// tables keep the job that [`choose`] already named.
fn job_of_table(data: &str) -> Option<&'static str> {
    if !ends_in(data, &["csv", "tsv"]) {
        return None;
    }
    let text = std::fs::read_to_string(data).ok()?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let line = text.lines().find(|l| !l.trim().is_empty())?;
    let names: Vec<&str> = line.split([',', ';', '\t', '|']).map(str::trim).collect();
    let has = |list: &[&str]| {
        names
            .iter()
            .any(|n| list.iter().any(|k| n.eq_ignore_ascii_case(k)))
    };
    let asks = ["question", "prompt", "instruction", "query"];
    let replies = ["answer", "response", "completion", "output"];
    (has(&asks) && has(&replies)).then_some("answers")
}

/// The error for data without a job.
pub fn choose(data: &str) -> String {
    let job = suggested_job(data);
    format!(
        "{data} is data, so say with --job what the model has to learn:\n{}\nSuch as:\n  frugl new \
         {} --job {job} -o my-{job}",
        jobs(),
        shell_arg(data)
    )
}

/// The names of the files in the folder `dir`, in order. None if it is no
/// folder.
fn names_in(dir: &str) -> Vec<String> {
    let all = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let mut all: Vec<String> = all
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    all.sort();
    all
}

/// The table in the folder of pictures that `o` names.
fn table_in(o: &Options) -> Result<String, String> {
    let files = names_in(&o.data);
    let path = |name: &str| Path::new(&o.data).join(name).display().to_string();
    // macOS leaves files like ._answers.csv on other disks and Excel ~$answers.xlsx.
    let table =
        |f: &&String| ends_in(f, &["csv", "tsv", "xlsx", "jsonl"]) && !f.starts_with(['.', '~']);
    let tables: Vec<&str> = files.iter().filter(table).map(String::as_str).collect();
    match (&tables[..], files.iter().find(|f| is_picture(f))) {
        ([one], _) => Ok(path(one)),
        ([], None) => match files.iter().find(|f| is_text_file(f)) {
            Some(text) => Err(no_answers(o, text)),
            None => Err(folder(o)),
        },
        ([], Some(picture)) => Err(format!(
            "{} has pictures and no table of the right answers. Write one with the name of each \
             picture and a column for each field, such as {}:\n  file,date,total\n  \
             {picture},2026-12-24,45.50",
            o.data,
            path("answers.csv")
        )),
        ([first, ..], _) => Err(format!(
            "{} has the tables {}. Give frugl the one with the right answers:\n  {}",
            o.data,
            crate::list(&tables),
            Options {
                data: path(first),
                ..o.clone()
            }
            .command()
        )),
    }
}

/// The error for a folder of text files such as `text` without a table of the
/// right answers in it. One next to it may be that.
fn no_answers(o: &Options, text: &str) -> String {
    let dir = Path::new(&o.data).components().collect::<PathBuf>();
    let beside = dir.with_extension("csv").display().to_string();
    let table = Options {
        data: beside.clone(),
        // Without -o the new folder would have the name of this one.
        out: match empty_folder(o) {
            Ok(()) => o.out.clone(),
            Err(_) => o.beside("2"),
        },
        ..o.clone()
    };
    let what = format!("{} has texts and no table of the right answers", o.data);
    match Path::new(&beside).is_file() {
        true => format!(
            "{what}. Give frugl the table next to it:\n  {}",
            table.command()
        ),
        false => format!(
            "{what}. Write one next to the folder with the name of each file and a column for each \
             field, such as {beside}:\n  file,date,total\n  {text},2026-12-24,45.50\nThen give \
             frugl that table:\n  {}",
            table.command()
        ),
    }
}

/// Writes the file `name` in the folder `dir`.
fn write_file(dir: &Path, name: &str, text: &str) -> Result<(), String> {
    let path = dir.join(name);
    std::fs::write(&path, text).map_err(|e| crate::file_error(&path, &e))
}

/// The numbers of the first few of `at`, such as "lines 3, 5 and 9".
pub fn lines(at: &[usize]) -> String {
    let mut shown: Vec<String> = at.iter().take(NAMED).map(usize::to_string).collect();
    if at.len() > NAMED {
        shown.push(format!("{} more", at.len() - NAMED));
    }
    let s = if at.len() == 1 { "" } else { "s" };
    format!("line{s} {}", crate::list(&shown))
}

/// How many rows are on the lines `at`, and which.
pub fn rows_on(at: &[usize]) -> String {
    let s = if at.len() == 1 { "" } else { "s" };
    format!("{} row{s} ({})", at.len(), lines(at))
}

/// The lines of each of the rows left out `at` these lines that takes several,
/// all of them, so that nobody loses the good rows in one without seeing it.
fn whole_lines(at: &[usize], over: &Over) -> String {
    let long: Vec<String> = (at.iter())
        .filter_map(|l| Some(format!("lines {l} to {}", over.get(l)?)))
        .collect();
    match long.is_empty() {
        true => String::new(),
        false => format!(
            " If a quote is missing, good rows went with these: {}.",
            crate::list(&long)
        ),
    }
}

/// What to print once the folder is there, and the commands that come next.
struct Next {
    say: Vec<String>,
    steps: u64,
    open: bool,
    /// Whether the folder has a system.txt.
    system: bool,
    /// What the score is about.
    scored: String,
    /// A text to ask the model, if it answers questions.
    ask: Option<String>,
    /// Whether the texts have several lines.
    lines: bool,
    /// Whether each text is a file of its own.
    files: bool,
    /// Whether the model answers.
    answers: bool,
    /// A picture to ask the model about, a file of the folder.
    picture: Option<String>,
}

/// The error for a folder in place of a file.
fn folder(o: &Options) -> String {
    let what = format!("{} is a folder and frugl reads one file", o.data);
    match o.job {
        Job::Labels => format!(
            "{what} with a text and its label in each row. If the texts are in a folder for each \
             label, this writes it:\n  for f in {}/*/*; do jq -Rsc --arg label \"$(basename \
             \"$(dirname \"$f\")\")\" '{{text: ., label: $label}}' \"$f\"; done > {}",
            file_arg(o.data.trim_end_matches('/')),
            o.written("data.jsonl")
        ),
        Job::Fields => {
            format!(
                "{what}, such as a CSV file with a column for the text and one for each field. It \
                 also reads a folder of text, PNG or JPEG files with such a table that names them"
            )
        }
        Job::Answers => format!(
            "{what}, such as a CSV file with the columns question and answer. If the folder has \
             chats in JSON files, this writes one file with all of them:\n  for f in {}/*; do jq -c \
             'if type == \"array\" then .[] else . end' \"$f\"; done > {}",
            file_arg(o.data.trim_end_matches('/')),
            o.written("data.jsonl")
        ),
        Job::Tiny => {
            format!("{what}, such as a text or a CSV file with the columns question and answer")
        }
    }
}

/// The text of the file `data`, which has `bytes`.
pub fn read_text<'a>(data: &str, bytes: &'a [u8]) -> Result<&'a str, String> {
    // The ending says how to read a file.
    let name = Path::new(data).file_name().unwrap_or_default();
    let utf8 = shell_arg(&free(&format!("utf8-{}", name.to_string_lossy())));
    datafile::text(bytes).map_err(|e| match e {
        NotText::Office => format!(
            "{data} is an Excel or Word file that frugl cannot read here. Open it in Excel or \
             Numbers, save the table as CSV and give frugl that file"
        ),
        NotText::Utf16(name) => format!(
            "{data} is in UTF-16, which Excel calls Unicode Text. Save the file as CSV UTF-8, or \
             run this:\n  iconv -f {name} -t UTF-8 {} > {utf8}",
            file_arg(data)
        ),
        NotText::Line(line) => format!(
            "{data} line {line} has a character that is not UTF-8. Save the file as UTF-8 text. If \
             it is from an older Windows program in Western Europe this may do:\n  iconv -f \
             WINDOWS-1252 -t UTF-8 {} > {utf8}\nFor other languages write another name there: \
             CP932 for Japanese, GB18030 for Chinese, CP949 for Korean, WINDOWS-1250 for Polish or \
             Czech and WINDOWS-1251 for Russian",
            file_arg(data)
        ),
    })
}

pub fn command(data: &str, args: &[String]) -> Result<(), String> {
    let mut o = Options::parse(data, args)?;
    if Path::new(data).is_dir() {
        o.data = match o.job {
            Job::Fields => table_in(&o)?,
            _ => return Err(folder(&o)),
        };
    }
    if is_picture(&o.data) {
        return Err(format!(
            "{data} is one picture. Put your pictures in a folder with a table of the right \
             answers and give frugl the folder"
        ));
    }
    let data = o.data.as_str();
    let bytes = std::fs::read(data).map_err(|e| crate::file_error(Path::new(data), &e))?;
    if let Some(sheet) = table::sheet(&bytes) {
        let sheet = sheet.map_err(|e| format!("{data}: {e}"))?;
        empty_folder(&o)?;
        let found = rows::read(&o, Source::Sheet(sheet))?;
        let next = match o.job {
            Job::Tiny => from_nothing(&o, "", Some(found))?,
            _ => open(&o, found)?,
        };
        report(&o, &next);
        return Ok(());
    }
    let text = read_text(data, &bytes)?;
    if text.trim().is_empty() {
        return Err(format!("{data} is empty"));
    }
    empty_folder(&o)?;
    let table = !matches!(o.job, Job::Tiny) || ends_in(data, &["csv", "tsv", "jsonl", "json"]);
    // A text can start with a word in brackets.
    let list = text.trim_start().strip_prefix('[').map(str::trim_start);
    if table
        && list.is_some_and(|l| l.starts_with('{') || Json::parse(text.trim().as_bytes()).is_ok())
    {
        return Err(format!(
            "{data} is one JSON list and frugl reads one JSON object on each line. This turns it \
             into that:\n  jq -c '.[]' {} > {}",
            file_arg(data),
            o.written("data.jsonl")
        ));
    }
    let next = match o.job {
        Job::Tiny => {
            let found = match table {
                true => Some(rows::read(&o, Source::Text(text))?),
                false => rows::lines(text),
            };
            from_nothing(&o, text, found)?
        }
        _ => open(&o, rows::read(&o, Source::Text(text))?)?,
    };
    report(&o, &next);
    Ok(())
}

/// Fails if the folder to write has files.
fn empty_folder(o: &Options) -> Result<(), String> {
    let shown = o.out.display();
    let other = Options {
        out: o.beside("2"),
        ..o.clone()
    };
    match std::fs::read_dir(&o.out).map(|mut files| files.next()) {
        Ok(None) => Ok(()),
        Ok(_) => Err(format!(
            "the folder {shown} has files in it and frugl does not write over them. Use another \
             one:\n  {}",
            other.command()
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(_) if o.out.is_file() => Err(format!(
            "{shown} is a file and --job writes a folder. Use another name:\n  {}",
            other.command()
        )),
        Err(e) => Err(no_folder(&o.out, &e)),
    }
}

/// The error `e` for the folder `out` that cannot be written.
fn no_folder(out: &Path, e: &std::io::Error) -> String {
    let e = crate::file_error(out, e);
    format!("{e}. Name a folder in another place with -o")
}

/// Creates the folder and fills it with `write`. If that fails there is no
/// half of it.
fn fill(o: &Options, write: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    let out = &o.out;
    let there = out.is_dir();
    std::fs::create_dir_all(out).map_err(|e| no_folder(out, &e))?;
    // Another run may have filled the folder while this one read its rows. Its
    // files stay: only one run can create the program, before all else.
    empty_folder(o)?;
    let program = out.join("job.frugl");
    if let Err(e) = std::fs::File::create_new(&program) {
        empty_folder(o)?;
        return Err(crate::file_error(&program, &e));
    }
    write().inspect_err(|_| {
        let _ = std::fs::remove_dir_all(out);
        if there {
            let _ = std::fs::create_dir(out);
        }
    })
}

/// Takes out of `found` the rows that no job can use, and fails if there are
/// problems that the person has to know first. Gives what to say of it.
fn clean(o: &Options, found: &mut Found) -> Result<Vec<String>, String> {
    let all = found.rows.len() + found.bad.len();
    let s = if all == 1 { "" } else { "s" };
    let mut say = vec![format!("Read {all} row{s} of {}: {}.", o.data, found.from)];
    let texts = (found.rows.iter()).flat_map(|r| [(r.line, &*r.question), (r.line, &*r.answer)]);
    say.extend(table::odd_texts(texts).into_iter().map(|s| s + "."));
    if o.job == Job::Labels {
        say.extend(same_labels(&mut found.rows));
    }
    let mut seen = HashSet::new();
    let mut repeated = Vec::new();
    found.rows.retain(|r| {
        let new = seen.insert((r.key.clone(), r.answer.clone(), r.offered.clone()));
        if !new {
            repeated.push(r.line);
        }
        new
    });
    if !repeated.is_empty() {
        say.push(format!(
            "Left out {} with the same {} as an earlier row, so the model learns each once.{}",
            rows_on(&repeated),
            match o.job {
                Job::Labels => "text and label",
                Job::Fields => "text and fields",
                Job::Answers | Job::Tiny => "question and answer",
            },
            if found.others {
                " The other columns do not count."
            } else {
                ""
            }
        ));
    }
    let mut asked: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, r) in found.rows.iter().enumerate() {
        asked.entry(&r.key).or_default().push(i);
    }
    let mut several: Vec<Bad> = Vec::new();
    for (i, r) in found.rows.iter().enumerate() {
        let same = &asked[r.key.as_str()];
        let Some(&other) = same.iter().find(|&&j| j != i) else {
            continue;
        };
        let other = &found.rows[other];
        let what = match o.job {
            Job::Labels => format!(
                "the same text has the label {:?} here and {:?} on line {}",
                r.answer, other.answer, other.line
            ),
            Job::Fields => format!(
                "the same {} has other fields on line {}",
                if found.pictures { "picture" } else { "text" },
                other.line
            ),
            Job::Answers | Job::Tiny => format!(
                "the same question has another answer on line {}",
                other.line
            ),
        };
        several.push(Bad { line: r.line, what });
    }
    if o.job == Job::Answers {
        // A question may have several good answers.
        if !several.is_empty() {
            let at: Vec<usize> = several.iter().map(|b| b.line).collect();
            say.push(format!(
                "{} ask what another one asks and have another answer or other tools. The \
                 model learns all of them.",
                rows_on(&at)
            ));
        }
    } else {
        let at: HashSet<usize> = several.iter().map(|b| b.line).collect();
        found.rows.retain(|r| !at.contains(&r.line));
        found.bad.extend(several);
    }
    found.bad.sort_by_key(|b| b.line);
    if found.bad.is_empty() {
        return Ok(say);
    }
    say.push(left_out(o, &found.bad, &found.over)?);
    Ok(say)
}

/// What to say of the rows `bad` that --skip-bad leaves out. Without it they
/// are an error.
fn left_out(o: &Options, bad: &[Bad], over: &Over) -> Result<String, String> {
    let at: Vec<usize> = bad.iter().map(|b| b.line).collect();
    if o.skip {
        let long = whole_lines(&at, over);
        return Ok(format!("Left out {} with a problem.{long}", rows_on(&at)));
    }
    let problems = (bad.iter())
        .map(|b| format!("Line {}: {}.", b.line, b.what))
        .collect();
    let (rows, them) = match at.len() {
        1 => ("1 row has".to_string(), "it"),
        n => (format!("{n} rows have"), "them"),
    };
    Err(format!(
        "{rows} a problem in {}, so nothing was written:\n  {}\nRepair {them}, or leave {them} \
         out:\n  {}",
        o.data,
        first_few(problems).join("\n  "),
        o.skipping()
    ))
}

/// What programs write for an empty cell. Each may be a label too.
const NOTHING: [&str; 10] = [
    "null", "nan", "n/a", "na", "nil", "none", "-", "--", "?", "<na>",
];

/// Signs that take no room: a soft hyphen, a break between words, the marks of a
/// direction and the one at the start of a file. Those that join or part letters are
/// not here, as a person sees them in Persian and in an emoji of a family.
const HIDDEN: [char; 5] = ['\u{ad}', '\u{200b}', '\u{200e}', '\u{200f}', '\u{feff}'];

/// The letters of `label` by which it is the same as another one. Capitals,
/// spaces and a hyphen or an underscore between two letters do not count, so
/// `Card arrival` is `card_arrival`. `1-5` is not `15`. What a person cannot see
/// does not count either: the two ways to write é, signs without a width and the
/// other forms that Word gives a quote and a hyphen.
pub fn spelling(label: &str) -> String {
    let label = frugl_train::nfc(label);
    let seen = label
        .chars()
        .filter(|c| !c.is_whitespace() && !HIDDEN.contains(c));
    let all: Vec<char> = seen
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' | '\u{2bc}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '\u{2010}'..='\u{2013}' | '\u{2212}' => '-',
            // The wide letters of a Japanese or Chinese keyboard.
            '\u{ff01}'..='\u{ff5e}' => char::from((c as u32 - 0xff00 + 0x20) as u8),
            c => c,
        })
        .collect();
    let letter = |i: usize| all.get(i).is_some_and(|c| c.is_alphabetic());
    let joins = |i: usize| matches!(all[i], '-' | '_') && i > 0 && letter(i - 1) && letter(i + 1);
    let letters: String = (0..all.len())
        .filter(|&i| !joins(i))
        .map(|i| all[i])
        .collect();
    // The small letter of a Turkish \u{130} has a second dot.
    letters.to_lowercase().replace("i\u{307}", "i")
}

/// `1` for the label `1` or `1.0`. None if it is no whole number.
pub fn whole(label: &str) -> Option<&str> {
    let n = label.strip_suffix(".0").unwrap_or(label);
    let digits = n.strip_prefix('-').unwrap_or(n);
    let plain = digits == "0" || !digits.starts_with('0');
    let number = !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit());
    (plain && number).then_some(n)
}

/// The [`spelling`] of each of `labels`, where `1.0` is `1` if none of the numbers has
/// another fraction. A column of whole numbers with an empty cell comes out of pandas
/// so. Next to `1.1` it says more.
fn spellings<'a>(labels: impl Iterator<Item = &'a str>) -> Vec<String> {
    let all: Vec<String> = labels.map(spelling).collect();
    let number = |l: &str| l.bytes().all(|b| b.is_ascii_digit() || b"-.".contains(&b));
    let number = |l: &str| number(l) && l.bytes().any(|b| b.is_ascii_digit());
    if all.iter().any(|l| number(l) && whole(l).is_none()) {
        return all;
    }
    let one = |l: String| whole(&l).map(String::from).unwrap_or(l);
    all.into_iter().map(one).collect()
}

/// Writes labels with the same [`spelling`] as most rows do. Gives a
/// sentence for each label that it changed.
fn same_labels(rows: &mut [Row]) -> Vec<String> {
    let mut spellings: HashMap<&str, Vec<(String, Vec<usize>)>> = HashMap::new();
    for r in rows.iter_mut() {
        r.answer = datafile::one_line(&r.answer);
    }
    let of = self::spellings(rows.iter().map(|r| &r.answer[..]));
    for (r, spelling) in rows.iter().zip(&of) {
        let all = spellings.entry(spelling).or_default();
        match all.iter_mut().find(|s| s.0 == r.answer) {
            Some(s) => s.1.push(r.line),
            None => all.push((r.answer.clone(), vec![r.line])),
        }
    }
    let mut say = Vec::new();
    for all in spellings.values_mut() {
        // The first one of those that come as often. None that looks the same and has
        // signs that nobody types, as the model would write them too.
        let odd = |l: &str| frugl_train::nfc(l) != l || l.contains(HIDDEN);
        all.sort_by_key(|s| (odd(&s.0), std::cmp::Reverse(s.1.len()), s.1[0]));
        for (label, at) in &all[1..] {
            say.push((
                at[0],
                format!(
                    "The label {label:?} on {} is {:?} now.",
                    lines(at),
                    all[0].0
                ),
            ));
        }
    }
    for (r, spelling) in rows.iter_mut().zip(&of) {
        r.answer.clone_from(&spellings[&spelling[..]][0].0);
    }
    say.sort();
    say.into_iter().map(|s| s.1).collect()
}

/// Fails if there are fewer than `least` rows.
fn enough(o: &Options, rows: &[Row], least: usize) -> Result<(), String> {
    if rows.len() >= least {
        return Ok(());
    }
    let more = match o.job {
        Job::Tiny => "",
        _ => " and a few hundred work better",
    };
    Err(format!(
        "{} has {} different row{} that frugl can use. This job needs at least {least}{more}",
        o.data,
        rows.len(),
        if rows.len() == 1 { "" } else { "s" }
    ))
}

/// The labels of `rows` and the lines of each, the most common first.
fn labels(rows: &[Row]) -> Vec<(&str, Vec<usize>)> {
    let mut all: HashMap<&str, Vec<usize>> = HashMap::new();
    for r in rows {
        all.entry(&r.answer).or_default().push(r.line);
    }
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_by_key(|l| (std::cmp::Reverse(l.1.len()), l.0));
    all
}

/// Fails if the labels of `rows` are not labels to learn.
fn good_labels(o: &Options, rows: &[Row]) -> Result<(), String> {
    let all = labels(rows);
    if let [(only, _)] = &all[..] {
        return Err(format!(
            "every row of {} has the label {only:?}. A model learns to sort from rows with at \
             least two labels, so add rows with another one",
            o.data
        ));
    }
    if all.len() * 2 > rows.len() {
        let answers = Options {
            job: Job::Answers,
            ..o.clone()
        };
        return Err(format!(
            "{} has {} different labels on {} rows, so most come once and cannot be learned. Name \
             the column with the label with --label COLUMN. If the answers are free text use:\n  {}",
            o.data,
            all.len(),
            rows.len(),
            answers.command()
        ));
    }
    Ok(())
}

/// A table of the labels of `rows` and what to know of them.
fn label_table(rows: &[Row]) -> Vec<String> {
    let all = labels(rows);
    let shown = &all[..all.len().min(LABELS)];
    let wide = shown.iter().map(|l| l.0.chars().count()).max().unwrap_or(0);
    let share = |n: usize| (100 * n + rows.len() / 2) / rows.len();
    let mut table = vec!["Rows for each label:".to_string()];
    for (label, at) in shown {
        table.push(format!(
            "  {label:<wide$}  {:>5}  {:>3}%",
            at.len(),
            share(at.len())
        ));
    }
    if let [first, .., last] = &all[shown.len()..] {
        table.push(format!(
            "  and {} more labels with {} to {} rows",
            all.len() - shown.len(),
            first.1.len(),
            last.1.len()
        ));
    } else if let [one] = &all[shown.len()..] {
        table.push(format!("  and {:?} with {}", one.0, one.1.len()));
    }
    let (common, at) = &all[0];
    let mut say = vec![table.join("\n")];
    say.push(format!(
        "Always saying {common:?} is right for {}% of the rows. That is the score to beat.",
        share(at.len())
    ));
    let none = (all.iter()).filter(|l| NOTHING.contains(&&*l.0.to_lowercase()));
    say.extend(none.map(|(label, at)| {
        format!(
            "The label {label:?} on {} may stand for an empty cell. The model learns it as a \
             label. Empty those cells if they have none.",
            lines(at)
        )
    }));
    let few: Vec<_> = all.iter().filter(|l| l.1.len() < FEWEST).collect();
    if !few.is_empty() {
        let mut named: Vec<String> = (few.iter().rev().take(NAMED))
            .map(|(l, at)| format!("{l:?} has {}", rows_on(at)))
            .collect();
        if few.len() > NAMED {
            named.push(format!(
                "{} more labels have under {FEWEST}",
                few.len() - NAMED
            ));
        }
        say.push(format!(
            "Few rows for a label: {}. It learns these too and is right more often with 20 or more \
             rows for each.",
            crate::list(&named)
        ));
    }
    say
}

/// The rows of the last version.
struct Last {
    /// Whether each was kept back, by what it asks with its system message and
    /// without it. Rows that ask the same without it can differ in that. Then
    /// one that was kept back counts.
    kept: HashMap<(Option<String>, String), bool>,
    learned: usize,
    tested: usize,
    /// What each of its rows asks.
    asked: Vec<String>,
}

/// The system message of `c`.
fn system_of(c: &Conversation) -> String {
    let first = c.messages.first().filter(|m| m.role == Role::System);
    first.map_or(String::new(), |m| m.content.clone())
}

impl Last {
    /// Those of the folder `dir`.
    fn read(dir: &Path) -> Result<Last, String> {
        let read = |name: &str| {
            let path = dir.join(name);
            match path.is_file() {
                true => frugl_train::read_chats(&path),
                false => Err(format!(
                    "--last needs the folder of the last version that `frugl new --job` wrote, and \
                     {} is not there",
                    path.display()
                )),
            }
        };
        let (learned, tested) = (read("train.jsonl")?, read("val.jsonl")?);
        let mut kept = HashMap::new();
        for (chats, back) in [(&learned, false), (&tested, true)] {
            for c in chats {
                kept.insert((Some(system_of(c)), asks(&c.messages)), back);
                kept.insert((None, asks(&c.messages)), back);
            }
        }
        Ok(Last {
            kept,
            learned: learned.len(),
            tested: tested.len(),
            asked: (learned.iter().chain(&tested))
                .map(|c| asks(&c.messages))
                .collect(),
        })
    }

    /// Whether the row `c` was kept back or learned, or `None` for a new one. A
    /// chat that goes on after a reply of the last version stays with it, as the
    /// model learns that reply too.
    fn side(&self, c: &Conversation) -> Option<bool> {
        let whole = (Some(system_of(c)), asks(&c.messages));
        self.kept.get(&whole).copied().or_else(|| {
            let replies = (0..c.messages.len()).filter(|&i| c.messages[i].role == Role::Assistant);
            let parts = replies.map(|i| (None, asks(&c.messages[..=i])));
            let sides = parts.filter_map(|p| self.kept.get(&p).copied());
            sides.max()
        })
    }

    /// Which of the rows `chats` to keep back, and what to say of it. A row stays
    /// on its side also with another answer: a model that learned a question of
    /// the test, or was tested on one that the last version learned, cannot be
    /// compared with that one. Of the new rows that ask what no other does the
    /// text alone picks one in ten, so a few at a time have the same chance as
    /// many.
    fn keep_back(
        &self,
        o: &Options,
        chats: &[Conversation],
    ) -> Result<(HashSet<usize>, String), String> {
        let dir = o.last.as_deref().unwrap_or(Path::new("")).display();
        let sides: Vec<Option<bool>> = chats.iter().map(|c| self.side(c)).collect();
        let on = |side: Option<bool>| sides.iter().filter(|s| **s == side).count();
        let (new, learned, tested) = (on(None), on(Some(false)), on(Some(true)));
        if learned == 0 || tested < 2 {
            return Err(format!(
                "{} has {learned} of the {} rows that {dir} learned and {tested} of the {} that it \
                 kept back. Add the new rows to the file that it was made from and give frugl the \
                 whole file, with the same column for the texts. This does not work for a run of \
                 `frugl app` that read several columns",
                o.data, self.learned, self.tested
            ));
        }
        let asked: Vec<String> = chats.iter().map(|c| asks(&c.messages)).collect();
        let once: HashSet<usize> = asked_once(&asked).into_iter().collect();
        let picked = |i: usize| {
            let digits = &sha256::text(&asked[i])[..8];
            once.contains(&i) && u32::from_str_radix(digits, 16).is_ok_and(|n| n % 10 == 0)
        };
        let kept: HashSet<usize> = (0..chats.len())
            .filter(|&i| sides[i].unwrap_or_else(|| picked(i)))
            .collect();
        let more = kept.len() - tested;
        let mut say = format!(
            "{new} rows are new since {dir}: {more} for the score and {} to learn. The others stay \
             where they were, so `--last` can compare the two versions.",
            new - more
        );
        // What the rows ask, also before each earlier reply of a chat that goes on.
        let mut here: HashSet<String> = asked.into_iter().collect();
        for c in chats {
            let replies = (0..c.messages.len()).filter(|&i| c.messages[i].role == Role::Assistant);
            here.extend(replies.map(|i| asks(&c.messages[..=i])));
        }
        let gone = self.asked.iter().filter(|a| !here.contains(*a)).count();
        if gone > 0 {
            say += &format!(
                " {gone} rows of {dir} are not in this version, so the model does not learn them."
            );
        }
        Ok((kept, say))
    }
}

/// What a test of `n` rows can show when a newer model learns the same rows.
fn tells_apart(n: usize) -> Option<String> {
    let gain = crate::score::versions::sees(n)?;
    Some(format!(
        "A test of {n} rows finds most newer models that get {gain} more of 100 right and misses \
         many with a smaller gain."
    ))
}

/// The rows to keep back. One that asks the same as another is never among
/// them, as the model learns the other.
fn keep_back(o: &Options, rows: &[Row]) -> HashSet<usize> {
    let n = rows.len();
    let most = (n / 10).max(KEPT.0.min(n / 5)).min(KEPT.1);
    let once = shuffled(asked_once(rows.iter().map(|r| &r.key)));
    let labels: Vec<&str> = rows.iter().map(|r| &r.answer[..]).collect();
    match o.job {
        Job::Labels => fair_part(once, &labels, most),
        _ => once.into_iter().take(most).collect(),
    }
}

/// About `most` of the rows `once`, which are in a random order. Every row has
/// the same chance, or the score would not be that of new texts: a file can
/// have many labels with a few rows each and the model is often wrong on them.
/// So this takes every k-th row in the order of the `labels`, from a random
/// one of the first k. Each label then has its share, to the next whole row.
fn fair_part(mut once: Vec<usize>, labels: &[&str], most: usize) -> HashSet<usize> {
    let most = most.min(once.len() / 2);
    let mut order: Vec<&str> = once.iter().map(|&i| labels[i]).collect();
    order.sort_unstable();
    let every = once.len() as f64 / most.max(1) as f64;
    // With the 1 the examples of the docs keep the rows of their scores.
    let start = Rng(once.len() as u64 + 1).uniform();
    let mut take: HashMap<&str, usize> = HashMap::new();
    for i in 0..most {
        let at = ((start + i as f64) * every) as usize;
        *take.entry(order[at.min(order.len() - 1)]).or_default() += 1;
    }
    once.retain(|&i| match take.get_mut(labels[i]) {
        Some(left) if *left > 0 => {
            *left -= 1;
            true
        }
        _ => false,
    });
    once.into_iter().collect()
}

/// What the model has to do on rows that do not say it: the system message, or
/// what the user asks about each picture.
fn task(o: &Options, found: &Found) -> Option<String> {
    match o.job {
        Job::Labels => {
            let mut all: Vec<&str> = labels(&found.rows).iter().map(|l| l.0).collect();
            // In an order that does not say which is common.
            all.sort_unstable();
            let between = if all.iter().any(|l| l.contains(',')) {
                "; "
            } else {
                ", "
            };
            Some(format!(
                "Give the text one label. Answer with the label only. The labels: {}.",
                all.join(between)
            ))
        }
        Job::Fields => Some(format!(
            "Read the {what} and give these fields: {}. Answer with one JSON object only. A field \
             that is not in the {what} is \"\".",
            // The name of a column can go over two lines and `frugl chat` reads one.
            (found.fields.iter())
                .map(|f| f.split_whitespace().collect::<Vec<_>>().join(" "))
                .collect::<Vec<_>>()
                .join(", "),
            what = if found.pictures { "picture" } else { "text" }
        )),
        Job::Answers | Job::Tiny => None,
    }
}

/// The error for the rows on the lines `at` with tools, which `model` does
/// not read.
fn no_tools(o: &Options, model: &str, at: &[usize]) -> String {
    let other = Options {
        model: Some(WITH_TOOLS.into()),
        ..o.clone()
    };
    format!(
        "{} has {} with \"tools\", \"tool_calls\" or the role \"tool\", which {model} does not read, \
         so nothing was written. Leave them out:\n  {}\n{WITH_TOOLS} learns them. Then `frugl \
         score` counts a call as right when it has the same tool and the same arguments:\n  {}",
        o.data,
        rows_on(at),
        o.skipping(),
        other.command()
    )
}

/// The names of the pictures in the folder of the job `last` with the hash of
/// each file.
fn pictures_of(last: &Path) -> Result<Vec<(String, String)>, String> {
    let top = last.join(PICTURES);
    let (mut all, mut open) = (Vec::new(), vec![top.clone()]);
    while let Some(dir) = open.pop() {
        let error = |e| crate::file_error(&dir, &e);
        for file in std::fs::read_dir(&dir).map_err(error)? {
            let path = file.map_err(error)?.path();
            if path.is_dir() {
                open.push(path);
                continue;
            }
            let hash = sha256::file(&path).map_err(|e| crate::file_error(&path, &e))?;
            all.push((plain_name(path.strip_prefix(&top).unwrap_or(&path)), hash));
        }
    }
    Ok(all)
}

/// The name of a picture as two versions compare it.
fn plain_name(name: &Path) -> String {
    let parts = name.components().filter_map(|c| match c {
        std::path::Component::Normal(part) => Some(part.to_string_lossy().to_lowercase()),
        _ => None,
    });
    parts.collect::<Vec<_>>().join("/")
}

/// Takes out of `rows` the pictures that are there twice and those that have
/// another name in the last version, and gives why. A model that learned a
/// picture knows it under each name, so its score would be too good.
fn same_pictures(o: &Options, rows: &mut Vec<Row>) -> Result<Vec<Bad>, String> {
    let from = Path::new(&o.data).parent().unwrap_or(Path::new(""));
    let hashes: Vec<String> = (rows.iter())
        .map(|r| {
            let path = from.join(&r.question);
            sha256::file(&path).map_err(|e| crate::file_error(&path, &e))
        })
        .collect::<Result<_, _>>()?;
    let mut same: HashMap<&str, Vec<&Row>> = HashMap::new();
    for (hash, r) in hashes.iter().zip(&*rows) {
        same.entry(hash).or_default().push(r);
    }
    let last = o.last.as_deref().unwrap_or(Path::new(""));
    let old = match &o.last {
        Some(last) if last.join(PICTURES).is_dir() => pictures_of(last)?,
        _ => Vec::new(),
    };
    let last = last.display();
    let mut bad = Vec::new();
    for (hash, r) in hashes.iter().zip(&*rows) {
        let mut twins = same[hash.as_str()].iter();
        // The first of them stays if all have the same answer.
        let twin = twins.find(|t| t.line < r.line || t.answer != r.answer);
        let name = plain_name(Path::new(&r.question));
        let mut known = old.iter().filter(|(_, h)| h == hash).peekable();
        let first = known.peek().map(|k| &k.0);
        let what = if let Some(twin) = twin {
            let fields = if twin.answer == r.answer {
                ""
            } else {
                " with other fields"
            };
            format!(
                "{:?} is the same picture as {:?} on line {}{fields}. Keep one of them",
                r.question, twin.question, twin.line
            )
        } else if let Some(first) = first {
            if known.any(|k| k.0 == name) {
                continue;
            }
            format!(
                "{:?} is the picture {first:?} of {last}. Give it that name again",
                r.question
            )
        } else if old.iter().any(|k| k.0 == name) {
            format!(
                "{:?} is another picture in {last}. Give the new one another name",
                r.question
            )
        } else {
            continue;
        };
        bad.push(Bad { line: r.line, what });
    }
    let at: HashSet<usize> = bad.iter().map(|b| b.line).collect();
    rows.retain(|r| !at.contains(&r.line));
    Ok(bad)
}

/// Reads the pictures that `rows` name, for the model in `dir`.
/// Takes out those that it cannot use and gives why.
fn see(o: &Options, rows: &mut Vec<Row>, model: &str, dir: &Path) -> Result<Vec<Bad>, String> {
    let config = model_file(dir, CONFIG);
    let bytes = std::fs::read(&config).map_err(|e| crate::file_error(&config, &e))?;
    let vision = frugl_train::Vision::new(&bytes).map_err(|e| {
        format!(
            "{} names pictures and {model} reads none: {e}. Leave out --model for \
             {READS_PICTURES}, or name a model that reads pictures",
            o.data
        )
    })?;
    let from = Path::new(&o.data).parent().unwrap_or(Path::new(""));
    let tokens = |name: &str| {
        use std::path::Component;
        let inside = |c| matches!(c, Component::Normal(_) | Component::CurDir);
        if !Path::new(name).components().all(inside) {
            return Err(format!(
                "{name:?} is no name of a file in the folder of the table. Put the picture there \
                 and write its name without the folder"
            ));
        }
        let picture = pictures::read(&from.join(name))?;
        let size = vision.size(&picture, pictures::TOKENS)?;
        Ok(size.iter().map(|n| n / vision.cell()).product())
    };
    let mut unread = Vec::new();
    rows.retain_mut(|r| match tokens(&r.question) {
        Ok(n) => {
            r.picture = n;
            true
        }
        Err(what) => {
            unread.push(Bad { line: r.line, what });
            false
        }
    });
    unread.extend(same_pictures(o, rows)?);
    unread.sort_by_key(|b| b.line);
    Ok(unread)
}

/// The GGUF file that Ollama runs as `name` and a folder with the files that
/// frugl reads of it, for as long as this has it. Fails if the model that `o` asks
/// for could not go back to Ollama.
fn from_ollama(o: &Options, name: &str) -> Result<(PathBuf, TempDir), String> {
    ollama::name_for(&o.out, |_, out| {
        let out = out.into();
        let other = Options { out, ..o.clone() }.command();
        format!("Give yours another name:\n  {other}")
    })?;
    let file = ollama::file(name)?;
    let dir = frugl_codegen_c::new_temp_dir("ollama");
    let dir = TempDir(dir.map_err(|(p, e)| crate::file_error(&p, &e))?);
    let other =
        "Take another one, such as --model ollama:qwen3:0.6b after `ollama pull qwen3:0.6b`";
    frugl_train::import_gguf(&file, &dir.0)
        .map_err(|e| format!("frugl cannot train {name} of Ollama. {other}\nWhy: {e}"))?;
    frugl_train::runs_in_ollama(&dir.0)
        .map_err(|e| format!("frugl cannot give {name} back to Ollama. {other}\nWhy: {e}"))?;
    Ok((file, dir))
}

/// Writes the folder of a job for an open model.
fn open(o: &Options, mut found: Found) -> Result<Next, String> {
    let mut say = clean(o, &mut found)?;
    enough(o, &found.rows, FEWEST)?;
    if o.job == Job::Labels {
        good_labels(o, &found.rows)?;
    }
    let last = o.last.as_deref().map(Last::read).transpose()?;
    if o.job == Job::Fields {
        let empty: usize = (found.rows.iter())
            .map(|r| r.answer.matches(":\"\"").count())
            .sum();
        if empty > 0 {
            say.push(format!("{empty} empty fields are \"\" in the answers."));
        }
    }
    let default = if found.pictures {
        READS_PICTURES
    } else {
        MODEL
    };
    let model = o.model.as_deref().unwrap_or(default);
    // The folder gets these files too. The rows are checked before it is there.
    let gguf = o.in_ollama().map(|name| from_ollama(o, name)).transpose()?;
    let from = match &gguf {
        Some((_, read)) => read.0.display().to_string(),
        None => hub::local(model, hub::Need::Model)?,
    };
    let dir = Path::new(&from);
    if dir.is_file() || !dir.try_exists().unwrap_or(true) {
        let what = if dir.is_file() {
            "is a file"
        } else {
            "is not here"
        };
        let name = Some(model.trim_start_matches("ollama:")).filter(|m| m.contains(':'));
        return Err(format!(
            "--model {model} {what}. Give the folder that has the model's files, a Hugging Face \
             model's id, such as {default}, or a name of `ollama list`, such as ollama:{}",
            name.unwrap_or("qwen3:0.6b")
        ));
    }
    hub::whole(dir, hub::Need::Model)?;
    let reads = crate::serve::longest_context(&from)?;
    if let (Some(t), Some(most)) = (o.context, reads)
        && t > most
    {
        return Err(format!(
            "--context {t} is more than the {most} tokens that {model} reads"
        ));
    }
    if found.pictures {
        let unread = see(o, &mut found.rows, model, dir)?;
        if !unread.is_empty() {
            say.push(left_out(o, &unread, &found.over)?);
            enough(o, &found.rows, FEWEST)?;
        }
    }
    let tools: Vec<usize> = (found.rows.iter())
        .filter(|r| r.tools)
        .map(|r| r.line)
        .collect();
    if !tools.is_empty()
        && !tune::template(&model_file(dir, TOKENIZER))?
            .1
            .writes_tools()
    {
        if !o.skip {
            return Err(no_tools(o, model, &tools));
        }
        found.rows.retain(|r| !r.tools);
        say.push(format!(
            "Left out {} with tools, which {model} does not read.",
            rows_on(&tools)
        ));
        enough(o, &found.rows, FEWEST)?;
    }
    let tokens = |rows: &[Row], system: Option<&str>| {
        let chats: Vec<String> = rows.iter().map(|r| r.line_of(system)).collect();
        let chats = frugl_train::parse_shown_chats(chats.join("\n").as_bytes())
            .map_err(|e| format!("{}{e}", o.data))?;
        let lengths = tune::each_length(&model_file(dir, TOKENIZER), &chats)?;
        // A picture is one token there.
        let whole =
            |(n, r): (Result<usize, String>, &Row)| n.map(|n| n + r.picture.saturating_sub(1));
        Ok::<_, String>(lengths.into_iter().zip(rows).map(whole).collect::<Vec<_>>())
    };
    // Mail and old files have control characters that have no token. The
    // system message can name such a label, so the rows are read without it.
    let read = tokens(&found.rows, None)?;
    let unread: Vec<Bad> = (found.rows.iter().zip(&read))
        .filter_map(|(r, n)| {
            let what = n.as_ref().err()?.clone();
            Some(Bad { line: r.line, what })
        })
        .collect();
    if !unread.is_empty() {
        if unread.len() == found.rows.len() {
            return Err(format!(
                "{model} reads no row of {}: {}",
                o.data, unread[0].what
            ));
        }
        say.push(left_out(o, &unread, &found.over)?);
        let mut reads = read.iter().map(|n| n.is_ok());
        found.rows.retain(|_| reads.next() == Some(true));
    }
    let shared = found.system.take();
    let system = shared.clone().or_else(|| task(o, &found));
    let lengths = tokens(&found.rows, system.as_deref())?;
    let lengths = lengths.into_iter().collect::<Result<Vec<usize>, _>>()?;
    let longest = lengths.iter().copied().max().unwrap_or(0);
    // A picture of a page alone can take more than the most of a text.
    let fits = match found.pictures {
        true => (longest - 1).next_multiple_of(64),
        false => tune::context_of(&lengths).0,
    };
    let context = o.context.unwrap_or(fits.min(reads.unwrap_or(fits)));
    say.push(format!(
        "The longest row has {longest} tokens with the model's chat template. T is {context}."
    ));
    // The end of a row is its answer, so a row that is cut teaches nothing.
    let long: Vec<usize> = (found.rows.iter().zip(&lengths))
        .filter(|(_, n)| **n > context + 1)
        .map(|(r, _)| r.line)
        .collect();
    let mut fits = lengths.iter().map(|n| *n <= context + 1);
    found.rows.retain(|_| fits.next() == Some(true));
    let mut left = String::new();
    if !long.is_empty() {
        let need = (longest - 1).next_power_of_two();
        let need = reads.map_or(need, |most| need.min(most));
        left = format!(
            "Left out {} longer than {context} tokens.{}",
            rows_on(&long),
            whole_lines(&long, &found.over)
        );
        // What was just written is in the way of the same command.
        let out = match found.rows.len() {
            FEWEST.. => o.beside(&need.to_string()),
            _ => o.out.clone(),
        };
        let again = Options {
            context: Some(need),
            out,
            ..o.clone()
        };
        let more = lengths.iter().any(|&n| n > context + 1 && n <= need + 1);
        if more {
            let all = if need + 1 >= longest {
                "them whole"
            } else {
                "more of them"
            };
            left += &format!(" This reads {all}:\n  {}", again.command());
        }
        if need + 1 < longest {
            let which = if more { "the others" } else { "them" };
            left += &format!("\n{model} reads at most {need} tokens, so shorten {which}.");
        }
        say.push(left.clone());
    }
    let short = |e: String| match left.is_empty() {
        true => e,
        false => format!("{e}\n{left}"),
    };
    enough(o, &found.rows, FEWEST).map_err(short)?;
    if o.job == Job::Labels {
        good_labels(o, &found.rows).map_err(short)?;
        say.extend(label_table(&found.rows));
    }

    let kept = match &last {
        Some(last) => {
            // The user asks about a picture, which the system message does for a text.
            let asks = found.pictures.then(|| task(o, &found)).flatten();
            let lines: String = (found.rows.iter())
                .map(|r| r.line_of(asks.as_deref()) + "\n")
                .collect();
            let chats = frugl_train::parse_shown_chats(lines.as_bytes())
                .map_err(|e| format!("{}{e}", o.data))?;
            let (kept, of) = last
                .keep_back(o, &chats)
                .map_err(|e| match found.pictures {
                    true => format!("{e}. Pictures also need the fields of the last version"),
                    false => e,
                })?;
            say.push(of);
            kept
        }
        None => keep_back(o, &found.rows),
    };
    if kept.len() < 2 {
        return Err(format!(
            "most rows of {} ask the same. frugl needs different ones so that it can keep some \
             back for a score",
            o.data
        ));
    }
    // A label that only longer rows had is not one of the task.
    let system = shared.or_else(|| task(o, &found));
    let part = |val: bool| {
        let mine = (found.rows.iter().enumerate()).filter(|(i, _)| kept.contains(i) == val);
        mine.map(|(_, r)| r.line_of(system.as_deref()) + "\n")
            .collect::<String>()
    };
    let (train, val) = (part(false), part(true));
    let learned = found.rows.len() - kept.len();
    say.push(format!(
        "It trains on {learned} rows. {} are kept back in val.jsonl for the score and the model \
         never learns them.",
        kept.len()
    ));
    if o.job != Job::Answers {
        say.extend(tells_apart(kept.len()));
    }
    let words = (!found.pictures).then(|| crate::score::by_words(&train, &val));
    if let Some(words) = words.flatten() {
        let (right, of) = (words.right, words.of);
        let so = match right == of {
            true => "These are easy, so try a small model first.",
            false => "Train a model only if you need more than that.",
        };
        say.push(format!(
            "Counting words, a plain method without a model, gets {right} of these {of} right. {so}"
        ));
        let mixed: Vec<String> = (words.mixed.iter().take(NAMED))
            .map(|(right, given, n)| format!("{given:?} for {right:?} {n} times"))
            .collect();
        if !mixed.is_empty() {
            say.push(format!(
                "It said {}. Read some rows of these labels before you train. Some may have the \
                 wrong label or two labels may mean the same.",
                crate::list(&mixed)
            ));
        }
    }
    if gguf.is_some() {
        // So that no training ends with a model that Ollama does not take.
        frugl_train::modelfile(dir, "", system.as_deref(), 0.0)?;
    }
    let steps = o.steps.unwrap_or_else(|| tune::steps_for(learned));
    fill(o, || {
        match &gguf {
            Some((file, _)) => {
                frugl_train::import_gguf(file, &o.out)?;
                frugl_train::write_untold(&o.out)?
            }
            None => tune::bring_model(dir, &o.out)?,
        }
        if let Some(name) = o.in_ollama() {
            write_file(&o.out, crate::folder::FROM_OLLAMA, &format!("{name}\n"))?;
        }
        write_file(&o.out, "train.jsonl", &train)?;
        write_file(&o.out, "val.jsonl", &val)?;
        if let Some(columns) = &found.columns {
            write_file(&o.out, Columns::FILE, &columns.json())?;
        }
        if let Some(system) = &system {
            // Programs send the file as it is, so it ends where the message does.
            let name = if found.pictures {
                QUESTION
            } else {
                "system.txt"
            };
            write_file(&o.out, name, system)?;
        }
        if found.pictures {
            let from = Path::new(&o.data).parent().unwrap_or(Path::new(""));
            for r in &found.rows {
                let to = o.out.join(PICTURES).join(&r.question);
                let error = |e| crate::file_error(&to, &e);
                std::fs::create_dir_all(to.parent().unwrap_or(&o.out)).map_err(error)?;
                std::fs::copy(from.join(&r.question), &to).map_err(error)?;
            }
        }
        let path = model_file(&o.out, CONFIG);
        // The copy says only how the model reads text.
        let config = match found.pictures {
            true => model_file(dir, CONFIG),
            false => path.clone(),
        };
        let config = std::fs::read(&config).map_err(|e| crate::file_error(&config, &e))?;
        if found.pictures {
            frugl_train::write_own(&path, &config)?;
        }
        let targets = frugl_train::hf_lora_targets(&config);
        let batch = tune::batch(context);
        let new = frugl_train::NewOptions {
            batch,
            context,
            file: "job.frugl".into(),
            sharded: !model_file(&o.out, WEIGHTS).exists(),
            lora: Some(frugl_train::Lora {
                weights: o.weights,
                ..frugl_train::Lora::new(16, targets)
            }),
            tune: frugl_train::Tune::Chat,
        };
        let program = match found.pictures {
            true => frugl_train::hf_image_program,
            false => frugl_train::hf_program,
        };
        let write = |new: &frugl_train::NewOptions| {
            let src = program(&config, new).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok::<_, String>(with_names(src, &o.out))
        };
        let mut src = match gguf {
            Some(_) => frugl_train::beside_gguf(&lora_on_gguf(&o.out, &new, write)?),
            None => write(&new)?,
        };
        if let Some(b) = o.budget {
            let line = format!("\n  budget    {};", size(b));
            tune::swap(&mut src, "the program", "\n  budget    none;", &line)?;
        }
        // At the rate of whole weights the first steps on rounded ones broke the
        // model: Qwen3-0.6B in q8 sorted 106 of 200 reviews right and 180 at this.
        let as_file = src.contains("// as the GGUF file has them");
        if as_file || o.weights.is_some_and(|w| w.dtype().is_quantized()) {
            // A model that starts at a lower rate keeps it.
            src = src.replacen("AdamW(lr = 1e-3)", "AdamW(lr = 3e-4)", 1);
        }
        crate::warn_unseen(&config);
        write_file(&o.out, "job.frugl", &src)?;
        let program = o.out.join("job.frugl").display().to_string();
        tune::set_up(&program, tune::ROWS / batch, steps, kept.len())
    })?;
    let plain = |r: &&Row| {
        let q = &r.question;
        !q.is_empty() && q.chars().count() <= ASKED && !q.contains(['\'', '\\', '\n', '\r'])
    };
    let mut kept_rows = (found.rows.iter().enumerate())
        .filter(|(i, _)| kept.contains(i))
        .map(|(_, r)| r);
    let (ask, picture) = match found.pictures {
        true => (
            None,
            kept_rows
                .next()
                .map(|r| format!("{PICTURES}/{}", r.question)),
        ),
        false => (kept_rows.find(plain).map(|r| r.question.clone()), None),
    };
    Ok(Next {
        say,
        steps,
        open: true,
        system: system.is_some() && !found.pictures,
        scored: format!("the {} rows that it did not learn", kept.len()),
        ask,
        lines: found.rows.iter().any(|r| r.question.contains('\n')),
        files: found.files,
        answers: true,
        picture,
    })
}

/// Writes the folder of a tiny model.
fn from_nothing(o: &Options, text: &str, found: Option<Found>) -> Result<Next, String> {
    let answers = found.is_some();
    let (tiny, say, ask, scored) = match found {
        Some(mut found) => {
            let mut say = clean(o, &mut found)?;
            enough(o, &found.rows, 2)?;
            let tiny = tiny::answers(o, &mut found.rows, &found.over)?;
            let plain = |r: &&Row| !r.question.contains(['\'', '\\']);
            let ask = found.rows.iter().find(plain).map(|r| r.question.clone());
            say.extend(tiny.notes.iter().cloned());
            (tiny, say, ask, "every row that it learned".to_string())
        }
        None => {
            if o.text.is_some() || !o.label.is_empty() {
                return Err("--text and --label name columns, and a text has none".into());
            }
            let tiny = tiny::text(o, text)?;
            let mut say = vec![format!(
                "Read {} as a text to continue. For questions and answers put one question and \
                 its answer on each line with \" > \" between them.",
                o.data
            )];
            say.extend(tiny.notes.iter().cloned());
            (
                tiny,
                say,
                None,
                "the text that it did not learn".to_string(),
            )
        }
    };
    fill(o, || tiny.write(o))?;
    Ok(Next {
        say,
        steps: tiny.steps,
        open: false,
        system: false,
        scored,
        answers,
        ask,
        lines: false,
        files: false,
        picture: None,
    })
}

/// Prints what frugl did and the next commands.
fn report(o: &Options, next: &Next) {
    for s in &next.say {
        println!("{}", crate::for_stdout(s));
    }
    let at = |name: &str| shell_arg(&o.out.join(name).display().to_string());
    println!("Wrote {}.", at("job.frugl"));
    let folder = shell_arg(&o.out.display().to_string());
    let steps = next.steps;
    println!("\nNext, train it for {steps} steps:\n  frugl train {folder}");
    if crate::options::may_have_card() {
        println!("Or try it on the graphics card:\n  frugl train {folder} --backend vulkan");
    }
    if o.in_ollama().is_some() {
        let ask = next.ask.as_deref().unwrap_or("Your question");
        let name = ollama::name_for(&o.out, |_, _| String::new()).unwrap_or_default();
        println!(
            "Then ask it in Ollama:\n  ollama run {name} {}",
            shell_arg(ask)
        );
        println!(
            "Count its right answers on {}:\n  frugl score {folder}",
            next.scored
        );
        return;
    }
    if next.answers && next.picture.is_none() {
        // What a person wants from it comes first.
        match next.files {
            true => println!(
                "Then put new texts in a folder, one in each file. You get a table with a row for \
                 each file and its answers:\n  frugl predict {folder} NEW_FOLDER -o answers.csv"
            ),
            false => println!(
                "Then put new texts in new.txt, one on each line. Or take a table (CSV), with --text \
                 COLUMN if it has several. You get it back with the answers in {}:\n  \
                 frugl predict {folder} new.txt -o answers.csv",
                match o.job {
                    Job::Fields => "one more column and each field in its own",
                    _ => "one more column",
                }
            ),
        }
    }
    println!("Score it on {}:\n  frugl score {folder}", next.scored);
    if let Some(dir) = &o.last {
        let dir = shell_arg(&dir.display().to_string());
        println!(
            "See which mistakes of the last version are gone and which are new:\n  frugl score \
             {folder} --last {dir}"
        );
    }
    // Plain Windows has no --detach.
    let detach = match cfg!(windows) {
        true => format!(
            "The training can outlast the time limit of its shell, so let it run in the \
             background:\n  frugl train {folder}"
        ),
        false => format!(
            "This trains without its shell. Run the second line again as long as it says \
             running:\n  frugl train {folder} --detach\n  frugl status {folder} --wait 60"
        ),
    };
    let agents = format!(
        "\nWork with a coding agent? {detach}\nPut this line in your AGENTS.md or CLAUDE.md:\n{}",
        crate::skill::AGENTS_LINE
    );
    // Its letters are those of the files that it trains on.
    let give = format!(
        "To train it longer run this `frugl new` again with --steps {} and another folder after \
         -o.\nTo give the model to someone send the whole folder {folder}. The program reads all of \
         its files. They need frugl too.",
        steps.saturating_mul(4),
    );
    if !next.answers {
        println!("Then let it write. With --prompt 'TEXT' it goes on with your text:");
        println!("  frugl sample {folder}");
        println!("{give}\n{agents}");
        return;
    }
    let ask = match (&next.ask, next.lines) {
        (Some(q), _) => format!("echo '{q}' | "),
        // Each line is a message, so the model would answer the first one.
        (None, true) => "tr '\\n' ' ' < YOUR_TEXT.txt | ".to_string(),
        (None, false) => String::new(),
    };
    let look = match &next.picture {
        Some(file) => format!(" --image {} < {}", at(file), at(QUESTION)),
        None => String::new(),
    };
    println!("Talk to it:\n  {ask}frugl chat {folder}{look}");
    if !next.open {
        println!("{give}\n{agents}");
        return;
    }
    println!("Or let a program that calls OpenAI's API ask it:");
    let pictures = match &next.picture {
        Some(_) => format!(" --image-tokens {}", pictures::TOKENS),
        None => String::new(),
    };
    println!("  frugl serve {folder}{pictures}");
    print!("Give the program the base URL http://127.0.0.1:8080/v1 and any API key.");
    if next.system {
        print!(" It gets the system message of {}.", at("system.txt"));
    }
    if next.picture.is_some() {
        print!(
            " Send a picture with the text of {}, as the model learned with it.",
            at(QUESTION)
        );
    }
    println!("\n{agents}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cafe table is answers even when the file is missing, and a BOM
    /// does not hide the columns of another table of questions.
    #[test]
    fn a_table_of_questions_is_answers() {
        assert_eq!(suggested_job("cafe.csv"), "answers");
        assert_eq!(suggested_job("no/such/cafe.csv"), "answers");
        let dir = frugl_codegen_c::new_temp_dir("job-bom").unwrap();
        let file = dir.join("asks.csv");
        std::fs::write(&file, "\u{feff}question,answer\nHi?,Hello.\n").unwrap();
        assert_eq!(suggested_job(file.to_str().unwrap()), "answers");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Of two runs into one folder the first keeps its files, whether it is
    /// done or still writes them. A run that fails leaves none.
    #[test]
    fn a_run_never_deletes_the_files_of_another() {
        let base = frugl_codegen_c::new_temp_dir("job-fill").unwrap();
        let out = base.join("out");
        let args = ["--job", "labels", "-o", out.to_str().unwrap()].map(String::from);
        let o = Options::parse("a.csv", &args).unwrap();
        let file = out.join("model.safetensors");
        let e = fill(&o, || {
            std::fs::write(&file, "weights").unwrap();
            let e = fill(&o, || unreachable!()).unwrap_err();
            assert!(e.contains("Use another one:"), "{e}");
            assert!(file.exists());
            Err("stop".into())
        });
        assert_eq!(e, Err("stop".into()));
        assert!(!out.exists());
        fill(&o, || write_file(&out, "model.safetensors", "weights")).unwrap();
        fill(&o, || unreachable!()).unwrap_err();
        assert_eq!(std::fs::read(&file).unwrap(), b"weights");
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// A folder that got a file of someone else while a run read its rows
    /// keeps it.
    #[test]
    fn a_file_that_came_meanwhile_stays() {
        let base = frugl_codegen_c::new_temp_dir("job-mine").unwrap();
        std::fs::write(base.join("mine"), "x").unwrap();
        let args = ["--job", "labels", "-o", base.to_str().unwrap()].map(String::from);
        let o = Options::parse("a.csv", &args).unwrap();
        fill(&o, || unreachable!()).unwrap_err();
        assert_eq!(std::fs::read(base.join("mine")).unwrap(), b"x");
        assert!(!base.join("job.frugl").exists());
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Runs that start at the same moment both find the folder empty. Only
    /// one of them fills it.
    #[test]
    fn one_of_many_runs_fills_a_folder() {
        let base = frugl_codegen_c::new_temp_dir("job-race").unwrap();
        for round in 0..200 {
            let out = base.join(round.to_string());
            let args = ["--job", "labels", "-o", out.to_str().unwrap()].map(String::from);
            let o = Options::parse("a.csv", &args).unwrap();
            let start = std::sync::Barrier::new(4);
            let run = || {
                start.wait();
                fill(&o, || Ok(())).is_ok()
            };
            let filled = std::thread::scope(|s| {
                let runs = [(); 4].map(|()| s.spawn(run));
                runs.map(|r| r.join().unwrap())
            });
            assert_eq!(filled.iter().filter(|ok| **ok).count(), 1, "{round}");
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// The command that an error shows writes next to a full folder and not
    /// into it, also when a slash ends its name.
    #[test]
    fn another_folder_is_next_to_the_full_one() {
        let base = frugl_codegen_c::new_temp_dir("job-next").unwrap();
        std::fs::write(base.join("mine"), "x").unwrap();
        let args = ["--job", "labels", "-o"].map(String::from).to_vec();
        let out = format!("{}/", base.display());
        let o = Options::parse("a.csv", &[args, vec![out]].concat()).unwrap();
        let e = empty_folder(&o).unwrap_err();
        let next = shell_arg(&format!("{}-2", base.display()));
        assert!(e.ends_with(&format!("-o {next}")), "{e}");
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// The labels of `written` after [`same_labels`] and what it says.
    fn same(written: &[&str]) -> (Vec<String>, Vec<String>) {
        let mut rows: Vec<Row> = (written.iter().enumerate())
            .map(|(i, l)| Row::new(i + 2, format!("text {i}"), l.to_string()))
            .collect();
        let say = same_labels(&mut rows);
        (rows.into_iter().map(|r| r.answer).collect(), say)
    }

    /// How many rows of each label are kept back, for labels with that many.
    fn kept(rows: &[(&str, usize)], most: usize) -> HashMap<String, usize> {
        let labels: Vec<&str> = (rows.iter())
            .flat_map(|&(l, n)| std::iter::repeat_n(l, n))
            .collect();
        let mut kept = HashMap::new();
        for i in fair_part(shuffled((0..labels.len()).collect()), &labels, most) {
            *kept.entry(labels[i].to_string()).or_default() += 1;
        }
        kept
    }

    /// 12 of 100 rows have a label with only 20 rows. If none of them were kept
    /// back a model that is wrong on all of them would get a perfect score.
    #[test]
    fn rows_of_rare_labels_are_tested_too() {
        let rare: Vec<String> = (0..60).map(|i| format!("rare {i}")).collect();
        let mut rows: Vec<(&str, usize)> = vec![("a", 5000), ("z", 3800)];
        rows.extend(rare.iter().map(|l| (&l[..], 20)));
        let kept = kept(&rows, 200);
        let common = kept["a"] + kept["z"];
        assert_eq!(kept.values().sum::<usize>(), 200);
        assert!((23..=25).contains(&(200 - common)), "{kept:?}");
    }

    /// The scores in docs/own-your-ai.md and examples/requests are of models
    /// that did not learn these rows.
    #[test]
    fn the_examples_keep_the_same_rows_back() {
        let reviews = kept(&[("happy", 39), ("unhappy", 21)], 12);
        assert_eq!((reviews["happy"], reviews["unhappy"]), (8, 4));
        let rows = [
            ("calendar", 40, 4),
            ("email", 39, 4),
            ("home", 27, 3),
            ("list", 16, 1),
            ("news", 21, 2),
            ("play", 40, 4),
            ("question", 40, 4),
            ("recipe", 12, 1),
            ("weather", 19, 2),
        ];
        let requests = kept(&rows.map(|r| (r.0, r.1)), 25);
        for (label, _, want) in rows {
            assert_eq!(requests[label], want, "{label}");
        }
        // Rows that ask the same as others leave few to choose from.
        assert_eq!(kept(&[("a", 2), ("b", 2)], 20).values().sum::<usize>(), 2);
        assert!(kept(&[("a", 1)], 20).is_empty());
    }

    /// Some programs write a word for an empty cell, which may be a label too.
    #[test]
    fn a_label_that_may_be_an_empty_cell_is_named() {
        let rows = |odd: &str| -> Vec<Row> {
            let label = |i: usize| if i == 5 { odd } else { "a" }.to_string();
            (0..30)
                .map(|i| Row::new(i + 2, format!("t {i}"), label(i)))
                .collect()
        };
        let said = |odd: &str| label_table(&rows(odd)).concat();
        let want = "The label \"NULL\" on line 7 may stand for an empty cell.";
        assert!(said("NULL").contains(want), "{}", said("NULL"));
        assert!(!said("b").contains("may stand"));
        let mut two = rows("-");
        two[9].answer = "N/A".into();
        assert_eq!(label_table(&two).concat().matches("may stand").count(), 2);
    }

    #[test]
    fn a_label_written_in_two_ways_is_one() {
        let (now, say) = same(&[
            "card_arrival",
            "Card arrival",
            "card-arrival",
            "card_arrival",
        ]);
        assert_eq!(now, ["card_arrival"; 4]);
        assert_eq!(
            say,
            [
                "The label \"Card arrival\" on line 3 is \"card_arrival\" now.",
                "The label \"card-arrival\" on line 4 is \"card_arrival\" now."
            ]
        );
        // A Mac writes the é in two parts, Word has quotes and hyphens of its own
        // and a web page leaves signs that nobody sees.
        for [a, b] in [
            ["r\u{e9}clamation", "re\u{301}clamation"],
            ["can't log in", "can\u{2019}t log in"],
            ["follow-up", "follow\u{2011}up"],
            ["refund", "refund\u{200b}"],
            ["A1", "\u{ff21}\u{ff11}"],
            ["\u{130}ade", "iade"],
        ] {
            assert_eq!(same(&[a, a, b]).0, [a; 3]);
            if frugl_train::nfc(b) != b || b.contains(HIDDEN) {
                assert_eq!(same(&[b, b, a]).0, [a; 3]);
            }
        }
        // pandas writes whole numbers so, but a version has other fractions.
        let now = ["-1", "-1", "-1", "0.0", "n/a"];
        assert_eq!(same(&["-1", "-1", "-1.0", "0.0", "n/a"]).0, now);
        for other in [
            ["1", "1.0", "1.1"],
            ["007", "007.0", "1"],
            ["7", "7.00", "a"],
        ] {
            assert_eq!(same(&other).0, other);
        }
        // Persian and an emoji need the signs that join or part letters.
        let joined = [
            "\u{1f468}\u{200d}\u{1f469}",
            "\u{1f468}\u{1f469}",
            "A\u{2014}B",
            "AB",
        ];
        assert_eq!(same(&joined).0, joined);
        // A sign that is not between two letters can be all that tells two
        // labels apart.
        let signs = ["1-5", "15", "-1", "1", "A-", "A", "C++", "C"];
        assert_eq!(same(&signs), (signs.map(String::from).to_vec(), vec![]));
    }
}
